//! Runs blocks on the golden emulator's inputs and compares every tapped activation with its dump.
//!
//! `cargo run --release -p nemochonk --example golden -- <golden dir> [first] [last] [--chain | --core]`
//!
//! Each block runs alone from the golden streams before it, unless `--chain` runs the whole range as one graph from
//! the golden streams before `first`; `--core` runs only the GDP recurrent kernel on each block's golden inputs.
//! Reports, per tensor: bit-equal fraction, max abs error, relative RMS error, and the error's component along the
//! golden tensor (a gain) beside the spread rounding noise alone would give it.
mod common;

use std::error::Error;
use std::ops::Range;
use std::path::PathBuf;
use std::time::Instant;

use checkpoint::{Checkpoint, Dtype};
use common::golden;
use half::bf16;
use hpu::{Device, DeviceBuffer, Graph, Stream, Transfer};
use nemochonk::forward::{CONTEXT_STEP, STATE_SLOTS, pages};
use nemochonk::{
    CACHE_TILE, Config, Forward, Pool, Resident, StepShape, Taps, load_blocks, load_caches, reset_sequence,
};
use yage_kernels::gdp::ALPHA;
use yage_kernels::{smqa, wide};

/// Tokens per bucket of [`by_position`].
const BUCKET: usize = 512;

/// `[a, b, c]` → `[b, a, c]`.
fn swap01(x: &[f32], a: usize, b: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for i in 0..a {
        for j in 0..b {
            out[(j * a + i) * c..][..c].copy_from_slice(&x[(i * b + j) * c..][..c]);
        }
    }
    out
}

/// `[n, r, c]` → `[n, c, r]`.
fn transpose_last(x: &[f32], n: usize, r: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for k in 0..n {
        for i in 0..r {
            for j in 0..c {
                out[(k * c + j) * r + i] = x[(k * r + i) * c + j];
            }
        }
    }
    out
}

fn report(name: &str, got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "{name}: sizes differ");
    let equal = got.iter().zip(want).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
    let max = got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    let norm: f64 = want.iter().map(|b| f64::from(*b).powi(2)).sum();
    let rel = common::rel_rms(got.iter().copied(), want.iter().copied());
    // The error's component along the golden tensor: a systematic gain shows here while rounding noise averages
    // out, to about `spread` if the errors are independent.
    let along: f64 = got.iter().zip(want).map(|(a, b)| f64::from(a - b) * f64::from(*b)).sum();
    let spread: f64 = got.iter().zip(want).map(|(a, b)| (f64::from(a - b) * f64::from(*b)).powi(2)).sum();
    println!(
        "  {name:<28} {:>7.3}% equal  max abs {max:<10.3e} rel rms {rel:.3e}  gain {:+.2e} (spread {:.1e})",
        100.0 * equal as f64 / want.len() as f64,
        along / norm.max(f64::MIN_POSITIVE),
        spread.sqrt() / norm.max(f64::MIN_POSITIVE)
    );
    rel
}

/// Checks an e4m3 cache (bytes in device order, scales) against a golden byte dump: per row, `g` groups of
/// [`smqa::GROUP`] e4m3fn bytes in element order, then `g` f32 group scales. Prints the byte and scale mismatches and
/// returns the dequantized values' relative RMS error.
fn check_fp8_cache(dump: &Checkpoint, dump_name: &str, label: &str, values: &[u8], scales: &[f32]) -> Option<f64> {
    let shape = dump.info(dump_name).ok()?.shape.clone();
    let golden: Vec<u8> = dump.read(dump_name, Dtype::U8).ok()?;
    let (stride, groups) = (shape[1] as usize, shape[1] as usize / (smqa::GROUP + size_of::<f32>()));
    let width = smqa::GROUP * groups;
    let (mut got, mut want) = (Vec::new(), Vec::new());
    let (mut bytes_differ, mut zero_sign, mut scales_differ) = (0, 0, 0);
    for (t, row) in golden.chunks(stride).enumerate() {
        let (golden_values, golden_scales) = row.split_at(width);
        let golden_scales: Vec<f32> =
            golden_scales.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let device = smqa::to_device_order(golden_values);
        for (&a, &b) in values[t * width..][..width].iter().zip(&device) {
            match (a, b) {
                _ if a == b => {}
                (0x00, 0x80) | (0x80, 0x00) => zero_sign += 1,
                _ => bytes_differ += 1,
            }
        }
        let row_scales = &scales[t * groups..][..groups];
        scales_differ += row_scales.iter().zip(&golden_scales).filter(|(a, b)| a != b).count();
        let mut row_got = vec![0f32; width];
        for (j, &byte) in values[t * width..][..width].iter().enumerate() {
            let e = smqa::cache_element_at(j, width);
            row_got[e] = smqa::e4m3_value(byte) * row_scales[e / smqa::GROUP];
        }
        got.extend(row_got);
        want.extend(
            golden_values.iter().enumerate().map(|(e, &b)| smqa::e4m3_value(b) * golden_scales[e / smqa::GROUP]),
        );
    }
    println!(
        "  {label:<28} bytes: {bytes_differ} of {} differ ({zero_sign} more only in the sign of zero); scales: \
         {scales_differ} of {} differ",
        golden.len() / stride * width,
        golden.len() / stride * groups
    );
    Some(report(label, &got, &want))
}

/// For long sequences: where along the tokens a token-major tensor differs, as the token of the largest error and the
/// relative RMS error per [`BUCKET`] tokens.
fn by_position(got: &[f32], want: &[f32], tokens: usize) {
    if tokens < 1024 || !want.len().is_multiple_of(tokens) {
        return;
    }
    let row = want.len() / tokens;
    let (worst, _) = got
        .iter()
        .zip(want)
        .enumerate()
        .fold((0, 0f32), |(i, m), (j, (a, b))| if (a - b).abs() > m { (j, (a - b).abs()) } else { (i, m) });
    let buckets: Vec<String> = (0..tokens)
        .step_by(BUCKET)
        .map(|t0| {
            let range = t0 * row..(t0 + BUCKET).min(tokens) * row;
            format!("{:.1e}", common::rel_rms(got[range.clone()].iter().copied(), want[range].iter().copied()))
        })
        .collect();
    println!("  {:<28} worst at token {}; per {BUCKET} tokens: {}", "", worst / row, buckets.join(" "));
}

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytemuck::cast_slice::<u8, bf16>(bytes).iter().map(|v| v.to_f32()).collect()
}

/// Compares one downloaded tensor with its golden counterpart, if there is one.
fn compare(dump: &Checkpoint, cfg: &Config, name: &str, bytes: &[u8], tokens: usize) -> Option<f64> {
    let (d, g, a) = (cfg.dim, cfg.gdp, cfg.attention);
    if dump.info(name).is_ok_and(|info| info.dtype == Dtype::I32) {
        let want: Vec<i32> = dump.read(name, Dtype::I32).ok()?;
        let got: &[i32] = bytemuck::cast_slice(bytes);
        let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!("  {name:<28} {wrong} of {} differ", want.len());
        return Some(if wrong == 0 { 0.0 } else { 1.0 });
    }
    if name.ends_with(".streams") || name.ends_with(".streams_mid") {
        let want = swap01(&golden(dump, name)?, wide::STREAMS, tokens, d);
        let got = bf16_bytes_to_f32(bytes);
        let rel = report(name, &got, &want);
        by_position(&got, &want, tokens);
        return Some(rel);
    }
    if let Some(prefix) = name.strip_suffix(".gdp.proj") {
        let want = golden(dump, &format!("{prefix}.gdp.gate"))?;
        let got = bf16_bytes_to_f32(bytes);
        let (c, gw) = (g.conv_channels(), g.gate_channels());
        let gate: Vec<f32> = got.chunks(got.len() / tokens).flat_map(|row| row[c..c + gw].to_vec()).collect();
        let rel = report(&format!("{prefix}.gdp.gate"), &gate, &want);
        by_position(&gate, &want, tokens);
        return Some(rel);
    }
    if let Some(prefix) = name.strip_suffix(".gdp.gates") {
        let got: &[f32] = bytemuck::cast_slice(bytes);
        let log_decay = golden(dump, &format!("{prefix}.gdp.g"))?;
        let beta = golden(dump, &format!("{prefix}.gdp.beta"))?;
        let alpha_want: Vec<f32> = log_decay.iter().map(|v| v.exp()).collect();
        let rows: Vec<&[f32]> = got.chunks(yage_kernels::gdp::GATES).collect();
        let alpha: Vec<f32> = rows.iter().flat_map(|r| r[ALPHA..ALPHA + g.heads].to_vec()).collect();
        let betas: Vec<f32> = rows.iter().flat_map(|r| r[g.heads..g.heads * (1 + g.householder)].to_vec()).collect();
        report(&format!("{prefix}.gdp.alpha"), &alpha, &alpha_want);
        return Some(report(&format!("{prefix}.gdp.beta"), &betas, &beta));
    }
    if let Some(prefix) = name.strip_suffix(".smqa.kv") {
        let k = golden(dump, &format!("{prefix}.smqa.k"))?;
        let v = golden(dump, &format!("{prefix}.smqa.v"))?;
        let want: Vec<f32> =
            k.chunks(k.len() / tokens).zip(v.chunks(v.len() / tokens)).flat_map(|(k, v)| [k, v].concat()).collect();
        report(&format!("{prefix}.smqa.k|v"), &bf16_bytes_to_f32(bytes), &want);
    }
    if let Some(prefix) = name.strip_suffix(".idx.q") {
        let q8 = golden(dump, &format!("{prefix}.idx.q8"))?;
        let scale = golden(dump, &format!("{prefix}.idx.q_scale"))?;
        let want: Vec<f32> = q8.iter().enumerate().map(|(i, v)| v * scale[i / a.index_head_dim]).collect();
        return Some(report(&format!("{prefix}.idx.q8 * q_scale"), &bf16_bytes_to_f32(bytes), &want));
    }
    if let Some(prefix) = name.strip_suffix(".idx.weights") {
        // w_eff = (w * s_q) * 2^-4.5 from our head weights and the golden query scales.
        let scale = golden(dump, &format!("{prefix}.idx.q_scale"))?;
        let want = golden(dump, &format!("{prefix}.idx.w_eff"))?;
        let c = ((a.index_head_dim as f64).powf(-0.5) * (a.index_heads as f64).powf(-0.5)) as f32;
        let got: Vec<f32> = bf16_bytes_to_f32(bytes).iter().zip(&scale).map(|(w, s)| (w * s) * c).collect();
        return Some(report(&format!("{prefix}.idx.w_eff"), &got, &want));
    }
    if name.ends_with(".idx.count") {
        let got: &[i32] = bytemuck::cast_slice(bytes);
        let dense = got.iter().enumerate().all(|(t, &n)| n == t as i32 + 1);
        println!("  {name:<28} {got:?}{}", if dense { " (all positions)" } else { "" });
        return None;
    }
    let want = golden(dump, name)?;
    let got =
        if bytes.len() == want.len() * 4 { bytemuck::cast_slice(bytes).to_vec() } else { bf16_bytes_to_f32(bytes) };
    let rel = report(name, &got, &want);
    by_position(&got, &want, tokens);
    Some(rel)
}

/// Runs the GDP recurrent kernel alone on block `b`'s golden q|k|v, gate and gates; returns the relative RMS error
/// of the final state, which isolates the kernel from upstream differences.
fn core_only(run: &Run, b: usize) -> Result<f64, Box<dyn Error>> {
    use yage_kernels::gdp::{self, GATES, Recurrent};
    let Run { cfg, ckpt, dump, tokens, device, stream, .. } = run;
    let tokens = *tokens;
    let g = cfg.gdp;
    let (c, gw, t) = (g.conv_channels(), g.gate_channels(), tokens as u64);
    let missing = |what: &str| format!("block {b}: golden {what} missing");
    let qkv = golden(dump, &format!("block.{b}.gdp.qkv")).ok_or_else(|| missing("qkv"))?;
    let gate = golden(dump, &format!("block.{b}.gdp.gate")).ok_or_else(|| missing("gate"))?;
    let log_decay = golden(dump, &format!("block.{b}.gdp.g")).ok_or_else(|| missing("g"))?;
    let beta = golden(dump, &format!("block.{b}.gdp.beta")).ok_or_else(|| missing("beta"))?;
    let state_want = golden(dump, &format!("block.{b}.gdp.state")).ok_or_else(|| missing("state"))?;
    let norm = nemochonk::weights::BlockTensors::new(ckpt, &cfg.blocks[b]).bf16("attention.o_norm.weight")?;

    let qkv: Vec<bf16> = qkv.into_iter().map(bf16::from_f32).collect();
    // The gate in a proj row of its own width plus the columns the kernel's vector reads run past it.
    let pad = 64;
    let width = gw + pad;
    let proj: Vec<bf16> = gate
        .chunks(gw)
        .flat_map(|row| row.iter().copied().chain(std::iter::repeat_n(0.0, pad)))
        .map(bf16::from_f32)
        .collect();
    let mut gates = vec![0f32; tokens * GATES];
    for i in 0..tokens {
        for h in 0..g.heads {
            gates[i * GATES + ALPHA + h] = log_decay[i * g.heads + h].exp();
            for j in 0..g.householder {
                gates[i * GATES + g.heads + h * g.householder + j] = beta[(i * g.heads + h) * g.householder + j];
            }
        }
    }

    let mut graph = Graph::new(device);
    let core = Recurrent {
        qkv: graph.external("qkv", hpu::DType::BF16, &[1, t, c as u64])?,
        proj: graph.external("proj", hpu::DType::BF16, &[1, t, width as u64])?,
        gate_col: 0,
        gates: graph.external("gates", hpu::DType::F32, &[1, t, GATES as u64])?,
        norm: graph.external("norm", hpu::DType::BF16, &[gw as u64])?,
        eps: cfg.norm_eps,
        slots: graph.external("slots", hpu::DType::I32, &[1, 2])?,
        state: graph.external("state", hpu::DType::F32, &[1, g.heads as u64, g.qk_dim as u64, g.v_dim as u64])?,
        snapshots: 1,
        out: graph.external("out", hpu::DType::BF16, &[1, t, gw as u64])?,
    };
    gdp::recurrent(&mut graph, &core)?;
    let recipe = graph.compile(&format!("golden_core_t{tokens}"))?;
    let result = recipe.run_on_host(
        stream,
        &[
            ("qkv", bytemuck::cast_slice(&qkv)),
            ("proj", bytemuck::cast_slice(&proj)),
            ("gates", bytemuck::cast_slice(&gates)),
            ("norm", bytemuck::cast_slice(&norm)),
            ("slots", bytemuck::cast_slice(&[0i32, 0])),
        ],
    )?;
    let state: &[f32] = bytemuck::cast_slice(&result[recipe.index("state").unwrap()]);
    let want = transpose_last(&state_want, g.heads, g.v_dim, g.qk_dim);
    let rel = report(&format!("block.{b}.gdp.state (core only)"), state, &want);

    // The output after the gated RMSNorm, from the golden core output (gdp.py `gated_rms_norm`, eps 1e-5).
    if let Some(core_out) = golden(dump, &format!("block.{b}.gdp.core_out")) {
        let mut want = Vec::with_capacity(core_out.len());
        for (x, z) in core_out.chunks(g.v_dim).zip(gate.chunks(g.v_dim)) {
            let y: Vec<f32> =
                x.iter().zip(z).map(|(x, z)| x * (z * (1.0 / (1.0 + (-f64::from(*z)).exp()) as f32))).collect();
            let rstd = (1.0 / ((y.iter().map(|v| v * v).sum::<f32>() / g.v_dim as f32 + 1e-5) as f64).sqrt()) as f32;
            let base = want.len() % gw;
            want.extend(y.iter().enumerate().map(|(i, v)| bf16::from_f32(v * rstd * norm[base + i].to_f32()).to_f32()));
        }
        let got = bf16_bytes_to_f32(&result[recipe.index("out").unwrap()]);
        report(&format!("block.{b}.gdp.normed (core only)"), &got, &want);
        by_position(&got, &want, tokens);
    }
    Ok(rel)
}

/// The model, the dump and the device objects every block range runs with.
struct Run {
    cfg: Config,
    ckpt: Checkpoint,
    dump: Checkpoint,
    /// Tokens of the dump's prompt, and the context of their step.
    tokens: usize,
    context: usize,
    device: Device,
    stream: Stream,
    transfer: Transfer,
    resident: Resident,
}

/// The worst relative RMS error over the tensors compared.
#[derive(Default)]
struct Tally {
    worst: f64,
    compared: usize,
}

impl Tally {
    fn add(&mut self, rel: f64) {
        self.worst = self.worst.max(rel);
        self.compared += 1;
    }
}

/// The streams entering block `first`, `[T, 3, D]`: the embedding in each, or the dump's streams after the block before.
fn streams_before(dump: &Checkpoint, cfg: &Config, first: usize, tokens: usize) -> Result<Vec<bf16>, Box<dyn Error>> {
    if first == 0 {
        let embed = golden(dump, "embed").ok_or("embed missing")?;
        Ok(embed.chunks(cfg.dim).flat_map(|row| row.repeat(wide::STREAMS)).map(bf16::from_f32).collect())
    } else {
        let s = golden(dump, &format!("block.{}.streams", first - 1)).ok_or("input streams missing")?;
        Ok(swap01(&s, wide::STREAMS, tokens, cfg.dim).into_iter().map(bf16::from_f32).collect())
    }
}

impl Run {
    /// Runs `range` as one graph from the golden streams before it and compares its tapped activations, cache rows and
    /// final GDP states with the dump.
    fn blocks(&mut self, range: Range<usize>, tally: &mut Tally) -> Result<(), Box<dyn Error>> {
        let Run { cfg, ckpt, dump, tokens, context, device, stream, transfer, resident } = self;
        let (tokens, context) = (*tokens, *context);
        let started = Instant::now();
        let pool = Pool { slots: 1, pages: pages(context) };
        load_blocks(cfg, ckpt, range.clone(), pool, transfer, stream, resident)?;
        load_caches(cfg, range.clone(), pool, stream, resident)?;
        // Fresh sequence: zero the recurrent state of the range (cache rows are written before they are read).
        reset_sequence(range.clone(), pool, 0, stream, resident)?;
        let loaded = started.elapsed();
        let mut fwd = Forward::new(cfg, Graph::new(device), StepShape::single(tokens, context), pool, Taps::All)?;
        fwd.blocks(range.clone())?;
        let name = format!("golden_{}_{}_t{tokens}", range.start, range.end);
        let recipe = fwd.into_graph().compile(&name)?;

        let streams_in = streams_before(dump, cfg, range.start, tokens)?;
        let scratch = common::scratch(device, &recipe, resident)?;
        transfer.upload(stream, bytemuck::cast_slice(&streams_in), &scratch["streams_in"], 0)?;
        // Sequence 0 at position 0 with every page of the context; GDP reads state slot 0 and writes from slot 0.
        if let Some(seqs) = scratch.get("seqs") {
            stream.zero(seqs, 0, seqs.size())?;
            let row: Vec<i32> = smqa::seqs_row(0, 0..pages(context)).collect();
            transfer.upload(stream, bytemuck::cast_slice(&row), seqs, 0)?;
        }
        if let Some(slots) = scratch.get("slots") {
            stream.zero(slots, 0, slots.size())?;
        }
        let bindings = common::bindings(&recipe, resident, &scratch);
        let workspace = DeviceBuffer::new(device, recipe.workspace_bytes().max(1))?;
        let run = Instant::now();
        recipe.launch(stream, Some(&workspace), &bindings)?;
        stream.synchronize()?;
        println!(
            "blocks {range:?}: load {:.1} s, compile {:.1} s, run {:.2} ms",
            loaded.as_secs_f64(),
            recipe.compile_time().as_secs_f64(),
            run.elapsed().as_secs_f64() * 1e3
        );

        for spec in recipe.tensors() {
            if let Some(buf) = scratch.get(&spec.name).filter(|_| spec.name != "streams_in") {
                let mut bytes = vec![0u8; spec.bytes() as usize];
                transfer.download(stream, buf, 0, &mut bytes)?;
                if let Some(rel) = compare(dump, cfg, &spec.name, &bytes, tokens) {
                    tally.add(rel);
                }
            }
        }
        for b in range.clone() {
            self.kv_cache(b, tally)?;
            self.index_cache(b, tally)?;
        }
        for b in range {
            self.gdp_state(b, tally)?;
        }
        Ok(())
    }

    /// Compares the K/V cache rows of block `b`, if it has them, with the dump's.
    fn kv_cache(&mut self, b: usize, tally: &mut Tally) -> Result<(), Box<dyn Error>> {
        let (values, scales) = (format!("b{b}.smqa.kv_cache"), format!("b{b}.smqa.kv_scales"));
        let (Some(values), Some(scales)) = (self.resident.get(&values), self.resident.get(&scales)) else {
            return Ok(());
        };
        let width = 2 * self.cfg.attention.head_dim;
        let mut v = vec![0u8; self.tokens * width];
        self.transfer.download(&self.stream, values, 0, &mut v)?;
        let mut s = vec![0u8; self.tokens * (width / smqa::GROUP) * size_of::<f32>()];
        self.transfer.download(&self.stream, scales, 0, &mut s)?;
        let label = format!("b{b}.smqa.kv_cache rows");
        let dump_name = format!("block.{b}.smqa.kv_rows");
        if let Some(rel) = check_fp8_cache(&self.dump, &dump_name, &label, &v, bytemuck::cast_slice(&s)) {
            tally.add(rel);
        }
        Ok(())
    }

    /// Compares the index cache rows of block `b`, if it has them, with the dump's.
    fn index_cache(&mut self, b: usize, tally: &mut Tally) -> Result<(), Box<dyn Error>> {
        let (values, scales) = (format!("b{b}.smqa.index_cache"), format!("b{b}.smqa.index_scales"));
        let (Some(values), Some(scales)) = (self.resident.get(&values), self.resident.get(&scales)) else {
            return Ok(());
        };
        // The device holds tiles `[GROUP, CACHE_TILE]`, a channel after another: back to a row per token.
        let (tokens, group, tile) = (self.tokens, smqa::GROUP, CACHE_TILE);
        let mut raw = vec![0u8; tokens.div_ceil(tile) * group * tile];
        self.transfer.download(&self.stream, values, 0, &mut raw)?;
        let mut v = vec![0u8; tokens * group];
        for t in 0..tokens {
            let (blk, pib) = (t / tile, t % tile);
            for d in 0..group {
                v[t * group + d] = raw[(blk * group + d) * tile + pib];
            }
        }
        let mut s = vec![0u8; tokens * size_of::<f32>()];
        self.transfer.download(&self.stream, scales, 0, &mut s)?;
        let label = format!("b{b}.smqa.index_cache rows");
        let dump_name = format!("block.{b}.idx.k_rows");
        if let Some(rel) = check_fp8_cache(&self.dump, &dump_name, &label, &v, bytemuck::cast_slice(&s)) {
            tally.add(rel);
        }
        Ok(())
    }

    /// Compares the GDP state of block `b` after the last token, if both sides have it.
    fn gdp_state(&mut self, b: usize, tally: &mut Tally) -> Result<(), Box<dyn Error>> {
        let Some(buf) = self.resident.get(&format!("b{b}.gdp.state")) else { return Ok(()) };
        let Some(want) = golden(&self.dump, &format!("block.{b}.gdp.state")) else { return Ok(()) };
        // The step wrote its last min(tokens, STATE_SLOTS) states from slot 0.
        let each = buf.size() / STATE_SLOTS as u64;
        let last = self.tokens.min(STATE_SLOTS) as u64 - 1;
        let mut bytes = vec![0u8; each as usize];
        self.transfer.download(&self.stream, buf, last * each, &mut bytes)?;
        let g = self.cfg.gdp;
        let want = transpose_last(&want, g.heads, g.v_dim, g.qk_dim);
        tally.add(report(&format!("block.{b}.gdp.state"), bytemuck::cast_slice(&bytes), &want));
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let chain = args.iter().any(|a| a == "--chain");
    let core = args.iter().any(|a| a == "--core");
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let dump_dir =
        PathBuf::from(positional.first().ok_or("usage: golden <dump dir> [first] [last] [--chain | --core]")?);
    let first: usize = positional.get(1).map_or(Ok(0), |s| s.parse())?;
    let last: usize = positional.get(2).map_or(Ok(first + 1), |s| s.parse())?;

    let model = common::model_dir()?;
    let cfg = Config::load(&model)?;
    let ckpt = Checkpoint::open(&model)?;
    let dump = Checkpoint::open(&dump_dir)?;
    let tokens = match dump.info("tokens") {
        Ok(info) => info.shape[0] as usize,
        Err(_) => dump.info("embed")?.shape[0] as usize,
    };
    let context = tokens.next_multiple_of(CONTEXT_STEP);
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    let transfer = common::transfer(&device)?;
    let mut run = Run { cfg, ckpt, dump, tokens, context, device, stream, transfer, resident: Resident::new() };
    if core {
        for b in first..last {
            core_only(&run, b)?;
        }
        return Ok(());
    }
    println!("{tokens} tokens, blocks {first}..{last}{}", if chain { " chained" } else { "" });

    let ranges: Vec<Range<usize>> =
        if chain { std::iter::once(first..last).collect() } else { (first..last).map(|b| b..b + 1).collect() };
    let mut tally = Tally::default();
    for range in ranges {
        run.blocks(range, &mut tally)?;
    }
    if tally.compared == 0 {
        return Err("the dump holds none of the tensors to compare".into());
    }
    println!("worst relative RMS error: {:.3e}", tally.worst);
    Ok(())
}
