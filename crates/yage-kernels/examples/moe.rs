//! Device test of the MoE kernels (router, MXFP4 expert GEMVs) and RMSNorm against the CPU references, at
//! NemoChonk's geometry with random weights. Run on the Gaudi host:
//! `cargo run --release -p yage-kernels --example moe [tokens]`, or `... -- bench` for kernel timings.
mod common;

use std::error::Error;
use std::time::Instant;

use common::model::CLAMP;
use common::model::moe::{EXPERTS, HIDDEN, LATENT, SCALE, SLOTS};
use common::{Rng, bytes, compare, ulps};
use half::bf16;
use hpu::{DType, Device, Graph, Recipe, Stream};
use yage_kernels::{moe, mxfp4, norm};

const EPS: f32 = 1e-5;
/// Experts with weights in the GEMV tests (ids are drawn from these).
const LOADED: usize = 12;

/// `LOADED` random experts `[n, k]`: in device layout (`[E, k/2, n]`, `[E, k/32, n]`) and dequantized by the reference.
struct Weights {
    packed: Vec<u8>,
    scales: Vec<u8>,
    dequant: Vec<Vec<bf16>>,
}

impl Weights {
    fn random(rng: &mut Rng, n: usize, k: usize) -> Weights {
        let (mut packed, mut scales) = (vec![0u8; LOADED * n * k / 2], vec![0u8; LOADED * n * k / 32]);
        let mut dequant = Vec::new();
        for e in 0..LOADED {
            // Checkpoint layout (`[n, k/2]`, `[n, k/32]`), scales around 2^-7.
            let weight: Vec<u8> = (0..n * k / 2).map(|_| rng.next() as u8).collect();
            let scale: Vec<u8> = (0..n * k / mxfp4::BLOCK).map(|_| 117 + (rng.next() % 6) as u8).collect();
            let (p, s) = (&mut packed[e * n * k / 2..][..n * k / 2], &mut scales[e * n * k / 32..][..n * k / 32]);
            mxfp4::pack(&weight, &scale, n, k, p, s).expect("scales in range");
            dequant.push(mxfp4::dequant_reference(&weight, &scale, n, k));
        }
        Weights { packed, scales, dequant }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    if args.iter().any(|a| a == "bench") {
        return bench(&device, &stream);
    }
    let tokens: usize = args.first().map_or(Ok(5), |s| s.parse())?;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);

    let mut failed = route(&device, &stream, &mut rng, tokens)?;
    // A prompt's router, with a last group of three tokens.
    failed |= route(&device, &stream, &mut rng, 131)?;
    let w1 = Weights::random(&mut rng, HIDDEN, LATENT);
    let w2 = Weights::random(&mut rng, LATENT, HIDDEN);
    failed |= experts(&device, &stream, &mut rng, tokens, &w1, &w2, false)?;
    failed |= experts(&device, &stream, &mut rng, tokens, &w1, &w2, true)?;
    for (mme_tokens, tile_rows) in [(tokens, 16), (tokens, 64), (64, 16), (64, 64)] {
        failed |= mme(&device, &stream, &mut rng, mme_tokens, tile_rows, &w1, &w2)?;
    }
    if failed {
        return Err("moe: device results outside tolerance".into());
    }
    println!("moe: all checks passed");
    Ok(())
}

/// The router, with forced ties: in token 0, 40 experts share the largest key (sigmoid(30) = 1 in f32, bias 0.5), so
/// its ids must be the first 10 of them in ascending order.
fn route(device: &Device, stream: &Stream, rng: &mut Rng, tokens: usize) -> Result<bool, Box<dyn Error>> {
    let mut logits: Vec<f32> = (0..tokens * EXPERTS).map(|_| rng.normal() * 2.0).collect();
    let bias: Vec<f32> = (0..EXPERTS).map(|_| bf16::from_f32(rng.normal() * 0.05).to_f32()).collect();
    let bias_ties: Vec<f32> = bias.iter().enumerate().map(|(e, &b)| if e % 8 == 3 { 0.5 } else { b }).collect();
    for e in (3..EXPERTS).step_by(8).take(40) {
        logits[e] = 30.0;
    }
    // The latent input beside the logits, in the column order of `moe::gate_down`, with values that round both ways.
    let latent: Vec<f32> = (0..tokens * LATENT).map(|_| rng.normal() * 3.0).collect();
    let width = EXPERTS + LATENT;
    let mut pre = vec![0f32; tokens * width];
    for tok in 0..tokens {
        pre[tok * width..][..EXPERTS].copy_from_slice(&logits[tok * EXPERTS..][..EXPERTS]);
        for c in 0..LATENT {
            pre[tok * width + EXPERTS + moe::latent_column(c)] = latent[tok * LATENT + c];
        }
    }
    let mut graph = Graph::new(device);
    let t = tokens as u64;
    let lg = graph.external("pre", DType::F32, &[t, width as u64])?;
    let bs = graph.external("bias", DType::F32, &[EXPERTS as u64])?;
    let ids_t = graph.external("ids", DType::I32, &[t, SLOTS as u64])?;
    let wt = graph.external("weights", DType::F32, &[t, SLOTS as u64])?;
    let zt = graph.external("z", DType::BF16, &[t, LATENT as u64])?;
    let lv = graph.external("live", DType::I32, &[1])?;
    moe::route(&mut graph, lg, bs, lv, ids_t, wt, zt, SCALE, 1)?;
    let recipe = graph.compile("moe_route_test")?;
    // Each token is a sequence here, and the last one of several is padding.
    let live = if tokens > 1 { tokens - 1 } else { tokens };
    let count = [live as i32];
    let inputs = [("pre", bytes(&pre)), ("bias", bytes(&bias_ties)), ("live", bytes(&count))];
    let out = common::run(&recipe, stream, &inputs)?;
    let (ids, weights, z) = (out.get::<i32>("ids"), out.get::<f32>("weights"), out.get::<bf16>("z"));
    let z_errors = z.iter().zip(&latent).filter(|&(a, &b)| a.to_bits() != bf16::from_f32(b).to_bits()).count();
    let (mut id_errors, mut weight_ulps) = (0, 0u32);
    for tok in 0..tokens {
        let (mut want_ids, mut want_w) =
            moe::route_reference(&logits[tok * EXPERTS..][..EXPERTS], &bias_ties, SLOTS, SCALE);
        if tok >= live {
            (want_ids, want_w) = (vec![-1; SLOTS], vec![0.0; SLOTS]);
        }
        id_errors += ids[tok * SLOTS..][..SLOTS].iter().zip(&want_ids).filter(|(a, b)| a != b).count();
        for (a, b) in weights[tok * SLOTS..][..SLOTS].iter().zip(&want_w) {
            weight_ulps = weight_ulps.max(a.to_bits().abs_diff(b.to_bits()));
        }
    }
    println!(
        "route: {tokens} tokens, ids wrong {id_errors}, weights max {weight_ulps} f32 ulps, latent input wrong \
         {z_errors} of {}; token 0 ids {:?}",
        z.len(),
        &ids[..SLOTS]
    );
    let tie_ids: Vec<i32> = (3..).step_by(8).take(SLOTS).collect();
    Ok(id_errors != 0 || weight_ulps > 4 || z_errors != 0 || ids[..SLOTS] != tie_ids[..])
}

/// Largest ULP distance of `got` from `want`, rows of `LATENT`. Where a sum of weighted expert outputs cancels (below
/// a quarter of its row's rms), an output one ulp apart is many ulps of the sum: those values must be within
/// `rms / slack` instead (2^-7 of the rms is one bf16 ulp of a typical term), or the result is `u16::MAX`.
fn cancelling_ulps(got: &[bf16], want: &[bf16], slack: f32) -> u16 {
    let mut worst = 0;
    for (got, want) in got.chunks(LATENT).zip(want.chunks(LATENT)) {
        let rms = (want.iter().map(|v| v.to_f32().powi(2)).sum::<f32>() / LATENT as f32).sqrt();
        for (g, w) in got.iter().zip(want) {
            if w.to_f32().abs() >= rms / 4.0 {
                worst = worst.max(ulps(*g, *w));
            } else if (g.to_f32() - w.to_f32()).abs() > rms / slack {
                worst = u16::MAX;
            }
        }
    }
    worst
}

fn experts(
    device: &Device,
    stream: &Stream,
    rng: &mut Rng,
    tokens: usize,
    w1: &Weights,
    w2: &Weights,
    paired: bool,
) -> Result<bool, Box<dyn Error>> {
    let z = rng.bf16s(tokens * LATENT, 1.0);
    let mut ids = vec![0i32; tokens * SLOTS];
    let mut weights = vec![0f32; tokens * SLOTS];
    for tok in 0..tokens {
        for j in 0..SLOTS {
            // Distinct experts per token, one padding slot in the last token.
            ids[tok * SLOTS + j] = ((tok + 3 * j) % LOADED) as i32;
            weights[tok * SLOTS + j] = 0.05 + rng.uniform() * 0.5;
        }
    }
    ids[tokens * SLOTS - 1] = -1;

    let mut graph = Graph::new(device);
    let (t, l, f, e) = (tokens as u64, LATENT as u64, HIDDEN as u64, LOADED as u64);
    let zt = graph.external("z", DType::BF16, &[t, l])?;
    let it = graph.external("ids", DType::I32, &[t, SLOTS as u64])?;
    let wtt = graph.external("weights", DType::F32, &[t, SLOTS as u64])?;
    let w1t = graph.external("w1", DType::U8, &[e, l / 2, f])?;
    let s1t = graph.external("s1", DType::U8, &[e, l / 32, f])?;
    let w2t = graph.external("w2", DType::U8, &[e, f / 2, l])?;
    let s2t = graph.external("s2", DType::U8, &[e, f / 32, l])?;
    let at = graph.external("a", DType::BF16, &[t, SLOTS as u64, f])?;
    let yt = graph.external("y", DType::BF16, &[t, l])?;
    let normw = graph.external("norm", DType::BF16, &[l])?;
    let nt = graph.external("normed", DType::BF16, &[t, l])?;
    if paired {
        let plan = moe::pair(&mut graph, it, LOADED, "pair_plan")?;
        moe::up_paired(&mut graph, zt, plan, w1t, s1t, at, CLAMP)?;
        let total = moe::down_chunks(f);
        let partial = moe::down_partial_paired_slice(&mut graph, at, plan, w2t, s2t, yt, 0, total, total, "")?;
        moe::combine(&mut graph, partial, it, wtt, yt)?;
    } else {
        moe::up(&mut graph, zt, it, w1t, s1t, at, CLAMP)?;
        moe::down(&mut graph, at, it, wtt, w2t, s2t, yt)?;
    }
    norm::rms_norm(&mut graph, yt, normw, nt, EPS)?;
    let recipe = graph.compile(if paired { "moe_experts_paired_test" } else { "moe_experts_test" })?;
    let norm_w = rng.bf16s(LATENT, 0.3);
    let started = Instant::now();
    let out = common::run(
        &recipe,
        stream,
        &[
            ("z", bytes(&z)),
            ("ids", bytes(&ids)),
            ("weights", bytes(&weights)),
            ("w1", &w1.packed),
            ("s1", &w1.scales),
            ("w2", &w2.packed),
            ("s2", &w2.scales),
            ("norm", bytes(&norm_w)),
        ],
    )?;
    println!(
        "experts: {tokens} tokens x {SLOTS} slots, device round trip {:.1} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
    let (a, y, normed) = (out.get::<bf16>("a"), out.get::<bf16>("y"), out.get::<bf16>("normed"));

    let (mut a_want, mut y_want) = (Vec::new(), Vec::new());
    for tok in 0..tokens {
        let zt = &z[tok * LATENT..][..LATENT];
        let mut outputs = Vec::new();
        for j in 0..SLOTS {
            let id = ids[tok * SLOTS + j];
            if id < 0 {
                a_want.extend(std::iter::repeat_n(bf16::ZERO, HIDDEN));
                outputs.push(vec![bf16::ZERO; LATENT]);
                continue;
            }
            let h = moe::gemv_reference(&w1.dequant[id as usize], zt, HIDDEN, LATENT);
            a_want.extend(h.iter().map(|&v| moe::routed_activation(v, CLAMP)));
            // GEMM 2 from the device's own activations, to test it in isolation.
            let a_dev = &a[(tok * SLOTS + j) * HIDDEN..][..HIDDEN];
            outputs.push(moe::gemv_reference(&w2.dequant[id as usize], a_dev, LATENT, HIDDEN));
        }
        y_want.extend(moe::combine_reference(&outputs, &weights[tok * SLOTS..][..SLOTS]));
    }
    let (a_diff, _) = compare(a, &a_want);
    // Where h nearly cancels (|h| ~ 1e-7 against terms ~ 1), any two summation orders differ in many ulps of the
    // tiny a = c²: hold only a >= 2^-20 (|c| >= 2^-10) to the ulp bound.
    let a_ulps = a
        .iter()
        .zip(&a_want)
        .filter(|(g, w)| g.to_f32().max(w.to_f32()) >= 2f32.powi(-20))
        .fold(0, |m, (g, w)| m.max(ulps(*g, *w)));
    let (y_diff, _) = compare(y, &y_want);
    let y_ulps = cancelling_ulps(y, &y_want, 128.0);
    let (n_diff, n_ulps) = compare(normed, &norm::reference(y, &norm_w, EPS));
    println!("  up:   {a_diff} of {} differ, max {a_ulps} ulps", a.len());
    println!("  down: {y_diff} of {} differ, max {y_ulps} ulps", y.len());
    println!("  norm: {n_diff} of {} differ, max {n_ulps} ulps", normed.len());
    // An h one ulp off (summation order) moves a = c² by up to about 3 ulps.
    Ok(a_ulps > 4 || y_ulps > 1 || n_ulps > 1 || a_diff * 1000 > a.len() || y_diff * 100 > y.len())
}

fn mme_graph(device: &Device, name: &str, tokens: u64, experts: u64, tile_rows: u64) -> hpu::Result<Recipe> {
    let (l, f, j) = (LATENT as u64, HIDDEN as u64, SLOTS as u64);
    let mut graph = Graph::new(device);
    let zt = graph.external("z", DType::BF16, &[tokens, l])?;
    let it = graph.external("ids", DType::I32, &[tokens, j])?;
    let wt = graph.external("weights", DType::F32, &[tokens, j])?;
    let w1t = graph.external("w1", DType::U8, &[experts, l / 2, f])?;
    let s1t = graph.external("s1", DType::U8, &[experts, l / 32, f])?;
    let w2t = graph.external("w2", DType::U8, &[experts, f / 2, l])?;
    let s2t = graph.external("s2", DType::U8, &[experts, f / 32, l])?;
    let yt = graph.external("y", DType::BF16, &[tokens, l])?;
    moe::experts_mme_tiled(&mut graph, zt, it, wt, w1t, s1t, w2t, s2t, yt, CLAMP, tile_rows)?;
    graph.compile(name)
}

fn mme(
    device: &Device,
    stream: &Stream,
    rng: &mut Rng,
    tokens: usize,
    tile_rows: u64,
    w1: &Weights,
    w2: &Weights,
) -> Result<bool, Box<dyn Error>> {
    let z = rng.bf16s(tokens * LATENT, 1.0);
    let mut ids = vec![0i32; tokens * SLOTS];
    let mut weights = vec![0f32; tokens * SLOTS];
    for tok in 0..tokens {
        for j in 0..SLOTS {
            // Leave expert 5 empty and skew expert 0 heavy so it spans multiple tiles.
            let mut ex = if j == 0 { 0 } else { (tok + 3 * j) % LOADED };
            if ex == 5 {
                ex = 6;
            }
            ids[tok * SLOTS + j] = ex as i32;
            weights[tok * SLOTS + j] = 0.05 + rng.uniform() * 0.5;
        }
    }
    ids[tokens * SLOTS - 1] = -1;
    ids[0] = -1;

    let name = format!("moe_mme_test_t{tokens}_r{tile_rows}");
    let recipe = mme_graph(device, &name, tokens as u64, LOADED as u64, tile_rows)?;
    let out = common::run(
        &recipe,
        stream,
        &[
            ("z", bytes(&z)),
            ("ids", bytes(&ids)),
            ("weights", bytes(&weights)),
            ("w1", &w1.packed),
            ("s1", &w1.scales),
            ("w2", &w2.packed),
            ("s2", &w2.scales),
        ],
    )?;
    let y: &[bf16] = out.get("y");
    let mut y_want = Vec::with_capacity(tokens * LATENT);
    for tok in 0..tokens {
        let zrow = &z[tok * LATENT..][..LATENT];
        let mut outputs = Vec::new();
        for j in 0..SLOTS {
            let id = ids[tok * SLOTS + j];
            if id < 0 {
                outputs.push(vec![bf16::ZERO; LATENT]);
                continue;
            }
            let h = moe::gemv_reference(&w1.dequant[id as usize], zrow, HIDDEN, LATENT);
            let act: Vec<bf16> = h.iter().map(|&v| moe::routed_activation(v, CLAMP)).collect();
            outputs.push(moe::gemv_reference(&w2.dequant[id as usize], &act, LATENT, HIDDEN));
        }
        y_want.extend(moe::combine_reference(&outputs, &weights[tok * SLOTS..][..SLOTS]));
    }
    let (diff, _) = compare(y, &y_want);
    let worst = cancelling_ulps(y, &y_want, 64.0);
    println!(
        "  mme T={tokens:<2} R={tile_rows:<2}: {diff} of {} differ, max {worst} ulps (ws {:.1} MB)",
        y.len(),
        recipe.workspace_bytes() as f64 / 1e6,
    );
    Ok(worst > 2 || diff * 50 > y.len())
}

/// `SLOTS` distinct experts per token, drawn uniformly from all 512.
fn random_ids(rng: &mut Rng, tokens: u64) -> Vec<i32> {
    let mut ids = Vec::new();
    for _ in 0..tokens {
        let mut chosen: Vec<i32> = Vec::new();
        while chosen.len() < SLOTS {
            let e = (rng.next() % EXPERTS as u64) as i32;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        ids.extend(chosen);
    }
    ids
}

fn bench(device: &Device, stream: &Stream) -> Result<(), Box<dyn Error>> {
    let reps = 20;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (l, f, e, j) = (LATENT as u64, HIDDEN as u64, EXPERTS as u64, SLOTS as u64);
    // The router as a chain of 16 nodes on the same logits (one recipe launch for all).
    for tokens in [1u64, 16] {
        let mut graph = Graph::new(device);
        let lg = graph.external("pre", DType::F32, &[tokens, e + l])?;
        let bs = graph.external("bias", DType::F32, &[e])?;
        let lv = graph.external("live", DType::I32, &[1])?;
        for i in 0..16 {
            let ids = graph.external(&format!("ids{i}"), DType::I32, &[tokens, j])?;
            let wt = graph.external(&format!("weights{i}"), DType::F32, &[tokens, j])?;
            let z = graph.external(&format!("z{i}"), DType::BF16, &[tokens, l])?;
            moe::route(&mut graph, lg, bs, lv, ids, wt, z, SCALE, 1)?;
        }
        let logits: Vec<f32> =
            (0..tokens as usize * (EXPERTS + LATENT)).map(|_| (rng.next() % 2000) as f32 / 100.0 - 10.0).collect();
        let live = [tokens as i32];
        let inputs = [("pre", bytes(&logits)), ("live", bytes(&live))];
        let time = graph.compile(&format!("moe_route_bench_t{tokens}"))?.benchmark_with(stream, reps, &inputs)?;
        println!("T={tokens:>3}: route {:>7.2} us per node (16 nodes)", time.as_secs_f64() * 1e6 / 16.0);
    }
    for tokens in [1u64, 8, 16, 32, 64] {
        let ids = random_ids(&mut rng, tokens);
        let inputs = [("ids", bytes(&ids))];
        let mut graph = Graph::new(device);
        let zt = graph.external("z", DType::BF16, &[tokens, l])?;
        let it = graph.external("ids", DType::I32, &[tokens, j])?;
        let w1t = graph.external("w1", DType::U8, &[e, l / 2, f])?;
        let s1t = graph.external("s1", DType::U8, &[e, l / 32, f])?;
        let at = graph.external("a", DType::BF16, &[tokens, j, f])?;
        moe::up(&mut graph, zt, it, w1t, s1t, at, CLAMP)?;
        let up = graph.compile(&format!("moe_up_bench_t{tokens}"))?.benchmark_with(stream, reps, &inputs)?;

        let mut graph = Graph::new(device);
        let at = graph.external("a", DType::BF16, &[tokens, j, f])?;
        let it = graph.external("ids", DType::I32, &[tokens, j])?;
        let wt = graph.external("weights", DType::F32, &[tokens, j])?;
        let w2t = graph.external("w2", DType::U8, &[e, f / 2, l])?;
        let s2t = graph.external("s2", DType::U8, &[e, f / 32, l])?;
        let yt = graph.external("y", DType::BF16, &[tokens, l])?;
        moe::down(&mut graph, at, it, wt, w2t, s2t, yt)?;
        let down = graph.compile(&format!("moe_down_bench_t{tokens}"))?.benchmark_with(stream, reps, &inputs)?;
        println!("T={tokens:>3}: up {:>9.1} us, down {:>9.1} us", up.as_secs_f64() * 1e6, down.as_secs_f64() * 1e6);
    }

    println!("\n--- MME tiled routed experts (1 layer, x28 layers) ---");
    for (tokens, tile_list) in [
        (16u64, &[64u64][..]),
        (32, &[64][..]),
        (64, &[64][..]),
        (512, &[64][..]),
        (2048, &[64, 128][..]),
        (4096, &[64, 128, 256][..]),
        (8192, &[128, 256][..]),
    ] {
        let ids = random_ids(&mut rng, tokens);
        let inputs = [("ids", bytes(&ids))];
        for &rows in tile_list {
            let recipe = mme_graph(device, &format!("moe_mme_bench_t{tokens}_r{rows}"), tokens, e, rows)?;
            let ms = recipe.benchmark_with(stream, 10, &inputs)?.as_secs_f64() * 1e3;
            println!(
                "MME T={tokens:>4} R={rows:>3}: {ms:>7.3} ms/layer ({:>6.1} ms x28 = {:>6.0} tok/s), ws {:>6.1} MB",
                ms * 28.0,
                tokens as f64 / (ms * 28.0 * 1e-3),
                recipe.workspace_bytes() as f64 / 1e6
            );
        }
    }
    Ok(())
}
