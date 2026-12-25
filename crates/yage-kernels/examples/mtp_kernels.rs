//! Device test of the MTP draft layer's kernels against their CPU references: residual add + RMSNorm with two and
//! three terms, the MTP input (embedding and hidden state, each normed, side by side) and the greedy argmax, with
//! ties. Run on the Gaudi host: `cargo run --release -p yage-kernels --example mtp_kernels`.
mod common;

use std::error::Error;

use common::{Rng, bytes};
use half::bf16;
use hpu::{DType, Device, Graph, Stream};
use yage_kernels::{fp8_gemm, mtp, norm, sample, smqa};

const D: usize = 3072;
const T: usize = 5;
const V: usize = 4096;
const EPS: f32 = 1e-5;

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut failed = false;
    for check in [add_rms_norm, input, projection, argmax, logits_filter, fp8_gemm_test] {
        failed |= check(&device, &stream, &mut rng)?;
    }
    if failed {
        return Err("mismatch beyond tolerance".into());
    }
    println!("mtp kernels: all checks passed");
    Ok(())
}

/// [`common::report`] with zeros of either sign and subnormals (which the TPC flushes) counted as equal. True when a
/// value is more than 1 ulp off.
fn report(name: &str, got: &[bf16], want: &[bf16]) -> bool {
    let tiny = |v: bf16| v.to_f32().abs() < f32::MIN_POSITIVE;
    let flush = |(&a, &b): (&bf16, &bf16)| if tiny(a) && tiny(b) { (bf16::ZERO, bf16::ZERO) } else { (a, b) };
    let (got, want): (Vec<bf16>, Vec<bf16>) = got.iter().zip(want).map(flush).unzip();
    common::report(&format!("  {name}"), &got, &want).worst > 1
}

fn add_rms_norm(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let (t, d) = (T as u64, D as u64);
    let mut failed = false;
    for terms in [2usize, 3] {
        let mut g = Graph::new(device);
        let ids: Vec<_> =
            (0..terms).map(|i| g.external(&format!("x{i}"), DType::BF16, &[t, d])).collect::<Result<_, _>>()?;
        let w = g.external("w", DType::BF16, &[d])?;
        let sum = g.external("sum", DType::BF16, &[t, d])?;
        let out = g.external("out", DType::BF16, &[t, d])?;
        norm::add_rms_norm(&mut g, &ids, w, sum, out, EPS)?;
        let recipe = g.compile(&format!("example_add_rms_norm_{terms}"))?;
        let xs: Vec<Vec<bf16>> = (0..terms).map(|i| rng.uniform_bf16s(T * D, 1.0 + i as f32)).collect();
        let wv = rng.uniform_bf16s(D, 2.0);
        let names: Vec<String> = (0..terms).map(|i| format!("x{i}")).collect();
        let mut inputs: Vec<(&str, &[u8])> = names.iter().zip(&xs).map(|(n, x)| (n.as_str(), bytes(x))).collect();
        inputs.push(("w", bytes(&wv)));
        let result = common::run(&recipe, stream, &inputs)?;
        let refs: Vec<&[bf16]> = xs.iter().map(Vec::as_slice).collect();
        let (want_sum, want_out) = norm::add_rms_norm_reference(&refs, &wv, EPS);
        println!("add_rms_norm, {terms} terms:");
        failed |= report("sum", result.get("sum"), &want_sum);
        failed |= report("out", result.get("out"), &want_out);
    }
    Ok(failed)
}

fn input(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let (t, d, v) = (T as u64, D as u64, V as u64);
    let mut g = Graph::new(device);
    let i = mtp::Input {
        ids: g.external("ids", DType::I32, &[t])?,
        table: g.external("table", DType::BF16, &[v, d])?,
        hidden: g.external("hidden", DType::BF16, &[t, d])?,
        norm_e: g.external("norm_e", DType::BF16, &[d])?,
        norm_h: g.external("norm_h", DType::BF16, &[d])?,
        out: g.external("out", DType::BF16, &[t, 2 * d])?,
    };
    mtp::input(&mut g, &i, EPS)?;
    let recipe = g.compile("example_mtp_input")?;
    let ids: Vec<i32> = (0..T).map(|i| (i * 977 % V) as i32).collect();
    let (table, hidden) = (rng.uniform_bf16s(V * D, 0.05), rng.uniform_bf16s(T * D, 4.0));
    let (norm_e, norm_h) = (rng.uniform_bf16s(D, 1.5), rng.uniform_bf16s(D, 1.5));
    let result = common::run(
        &recipe,
        stream,
        &[
            ("ids", bytes(&ids)),
            ("table", bytes(&table)),
            ("hidden", bytes(&hidden)),
            ("norm_e", bytes(&norm_e)),
            ("norm_h", bytes(&norm_h)),
        ],
    )?;
    let want: Vec<bf16> = (0..T)
        .flat_map(|i| {
            let e = &table[ids[i] as usize * D..][..D];
            mtp::input_reference(e, &hidden[i * D..][..D], &norm_e, &norm_h, EPS)
        })
        .collect();
    println!("mtp_input:");
    Ok(report("out", result.get("out"), &want))
}

/// The FP8 projection of `Forward::mtp`, batched against one row at a time. A zero row (all logits tied) and rows of
/// different magnitude make an accidental batch-wide scale fail.
fn projection(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let d = D as u64;
    let projection = |rows: u64| -> hpu::Result<_> {
        let mut g = Graph::new(device);
        let hidden = g.external("hidden", DType::BF16, &[rows, d])?;
        let packed = g.external("packed", DType::F8E4M3, &[rows, d])?;
        let head = g.external("head", DType::F8E4M3, &[V as u64, d])?;
        let logits = g.external("logits", DType::F32, &[rows, V as u64])?;
        let ids = g.external("ids", DType::I32, &[rows])?;
        mtp::quantize(&mut g, hidden, packed)?;
        g.gemm(packed, head, logits, false, true)?;
        sample::argmax(&mut g, logits, ids)?;
        g.compile(&format!("example_mtp_projection_{rows}"))
    };
    let single = projection(1)?;
    let batch = projection(T as u64)?;
    let values: Vec<_> = (0..T).flat_map(|i| rng.uniform_bf16s(D, (i * i) as f32)).collect();
    let head: Vec<u8> = (0..V * D).map(|_| smqa::e4m3_byte(smqa::fp8_143(480. * rng.uniform() - 240.))).collect();
    let result = common::run(&batch, stream, &[("hidden", bytes(&values)), ("head", &head)])?;
    let packed = result.bytes("packed");
    for (i, row) in values.chunks(D).enumerate() {
        let alone = common::run(&single, stream, &[("hidden", bytes(row)), ("head", &head)])?;
        for (name, size) in [("packed", D), ("logits", 4 * V), ("ids", 4)] {
            if result.bytes(name)[i * size..][..size] != *alone.bytes(name) {
                return Err(format!("MTP FP8 {name} differs between single and batch at row {i}").into());
            }
        }
        let scale = smqa::fp8_143_scale(row.iter().fold(0f32, |m, x| m.max(x.to_f32().abs())));
        let inv = if scale == 0.0 { 0.0 } else { scale.recip() };
        for j in 0..D {
            let want = smqa::fp8_143(row[smqa::cache_element_at(j, D)].to_f32() * inv);
            let got = smqa::e4m3_value(packed[i * D + j]);
            if got != want {
                return Err(format!("MTP quant row {i} lane {j}: {got} vs {want}").into());
            }
        }
    }
    println!("MTP FP8: {} packed lanes match CPU, logits and IDs match isolated rows", packed.len());
    Ok(false)
}

fn argmax(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    const ROWS: usize = 4;
    let vocab = 262_144usize;
    let mut g = Graph::new(device);
    let logits = g.external("logits", DType::F32, &[ROWS as u64, vocab as u64])?;
    let ids = g.external("ids", DType::I32, &[ROWS as u64])?;
    sample::argmax(&mut g, logits, ids)?;
    let recipe = g.compile("example_argmax")?;
    let mut values: Vec<f32> = (0..ROWS * vocab).map(|_| rng.uniform() * 30.0 - 10.0).collect();
    // Row 1: the maximum twice, in different lanes; row 2: twice in one lane; row 3: everything equal.
    values[vocab + 70_001] = 50.0;
    values[vocab + 200_000] = 50.0;
    values[2 * vocab + 1000] = 60.0;
    values[2 * vocab + 1000 + 64 * 9] = 60.0;
    values[3 * vocab..].fill(-1.5);
    let result = common::run(&recipe, stream, &[("logits", bytes(&values))])?;
    let got: &[i32] = result.get("ids");
    let want: Vec<i32> = values.chunks(vocab).map(|row| sample::argmax_reference(row) as i32).collect();
    println!("argmax: got {got:?}, want {want:?}");
    Ok(got != want)
}

fn logits_filter(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    use sample::{SAMPLE_K_MAX, SAMPLE_PARAMS_COLS, SAMPLE_ROW_WORDS};
    const ROWS: usize = 8;
    const VOCAB: usize = 262_144;
    let mut g = Graph::new(device);
    let logits = g.external("logits", DType::F32, &[ROWS as u64, VOCAB as u64])?;
    let params = g.external("params", DType::F32, &[ROWS as u64, SAMPLE_PARAMS_COLS as u64])?;
    let ids = g.external("ids", DType::I32, &[ROWS as u64])?;
    let out = g.external("out", DType::I32, &[ROWS as u64, SAMPLE_ROW_WORDS as u64])?;
    sample::argmax_and_filter(&mut g, logits, params, ids, out)?;
    let recipe = g.compile("example_logits_filter")?;

    let mut values = vec![-25.0f32; ROWS * VOCAB];
    for r in 0..ROWS {
        let row = &mut values[r * VOCAB..(r + 1) * VOCAB];
        if r == 4 {
            // Flat distribution: triggers overflow (> 1024 candidates -> count == -1).
            row.fill(1.0);
        } else {
            for x in row.iter_mut() {
                *x = rng.uniform() * 14.0 - 20.0;
            }
            // Plant 40..120 realistic head tokens near peak ~12.0.
            let n_head = 40 + r * 11;
            for k in 0..n_head {
                let id = (k * 997 + r * 17) % VOCAB;
                row[id] = 12.0 - (k as f32) * 0.08;
            }
            // Plant EOS (id 2) in the head for row 2 (masked_id = 2 test).
            if r == 2 {
                row[2] = 11.5;
            }
        }
    }
    let temps = [0.0f32, 0.7, 0.8, 1.0, 1.0, 0.5, 0.9, 1.2];
    let masked = [-1i32, -1, 2, -1, -1, -1, 2, -1];
    let mut p_in = vec![0.0f32; ROWS * SAMPLE_PARAMS_COLS];
    for r in 0..ROWS {
        if temps[r] > 0.0 {
            p_in[r * 4] = std::f32::consts::LOG2_E / temps[r];
            p_in[r * 4 + 1] = -temps[r] * (1e-5f32.ln() - 1e-3);
            p_in[r * 4 + 2] = f32::from_bits(masked[r] as u32);
        }
    }

    let result = common::run(&recipe, stream, &[("logits", bytes(&values)), ("params", bytes(&p_in))])?;
    let got_ids: &[i32] = result.get("ids");
    let got_out: &[u32] = result.get("out");
    let mut failed = false;
    for r in 0..ROWS {
        let row = &values[r * VOCAB..(r + 1) * VOCAB];
        let want_id = sample::argmax_reference(row) as i32;
        if got_ids[r] != want_id {
            println!("logits_filter row {r}: greedy id {} != {want_id}", got_ids[r]);
            failed = true;
        }
        if temps[r] <= 0.0 {
            continue;
        }
        let words = &got_out[r * SAMPLE_ROW_WORDS..(r + 1) * SAMPLE_ROW_WORDS];
        let g_id = words[0] as i32;
        let g_max = f32::from_bits(words[1]);
        let g_tail = f32::from_bits(words[2]);
        let g_cnt = words[3] as i32;
        let want_max = row[want_id as usize];
        if r == 4 {
            if g_cnt != -1 {
                println!("logits_filter row 4 (overflow): expected -1, got {g_cnt}");
                failed = true;
            }
            continue;
        }
        let floor = want_max - p_in[r * 4 + 1];
        let mut want_head: Vec<(u32, f32)> = Vec::new();
        let mut want_tail = 0.0f64;
        for (id, &l) in row.iter().enumerate() {
            if id as i32 == masked[r] {
                continue;
            }
            if l >= floor {
                want_head.push((id as u32, l));
            } else {
                want_tail += f64::from(((l - want_max) / temps[r]).exp());
            }
        }
        assert!(want_head.len() <= SAMPLE_K_MAX);
        let mut got_head: Vec<(u32, f32)> =
            (0..g_cnt as usize).map(|i| (words[4 + i], f32::from_bits(words[1028 + i]))).collect();
        got_head.sort_unstable_by_key(|c| c.0);
        let tail_rel = (f64::from(g_tail) - want_tail).abs() / want_tail.max(1e-12);
        if g_id != want_id || g_max != want_max || got_head != want_head || tail_rel > 1e-4 {
            println!(
                "logits_filter row {r} MISMATCH: id {g_id}/{want_id}, max {g_max}/{want_max}, cnt {}/{}, tail {g_tail:.6e}/{want_tail:.6e} (rel {tail_rel:.2e})",
                got_head.len(),
                want_head.len()
            );
            failed = true;
        }
    }
    println!(
        "logits_filter B={ROWS} V={VOCAB}: {}",
        if failed { "FAILED" } else { "exact (incl. masked_id + overflow)" }
    );
    Ok(failed)
}

fn fp8_gemm_test(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    const K: usize = 3072;
    const N: usize = 1024;
    let w_bf = rng.uniform_bf16s(N * K, 0.15);
    let mut w_p = vec![0u8; N * K];
    let mut s_w = vec![0f32; N];
    for r in 0..N {
        let row = &w_bf[r * K..(r + 1) * K];
        let peak = row.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
        s_w[r] = if peak == 0.0 { 0.0 } else { peak / 240.0 };
        let inv = if peak == 0.0 { 0.0 } else { 240.0 / peak };
        for (blk, o) in row.as_chunks::<256>().0.iter().zip(w_p[r * K..(r + 1) * K].as_chunks_mut::<256>().0.iter_mut())
        {
            for i in 0..128 {
                o[2 * i] = smqa::e4m3_byte(smqa::fp8_143(blk[i].to_f32() * inv));
                o[2 * i + 1] = smqa::e4m3_byte(smqa::fp8_143(blk[128 + i].to_f32() * inv));
            }
        }
    }

    let mut failed = false;
    // Test both T=4 (fp8_rescale_bf16_small, incl. an all-zero row) and T=20 (2-way unrolled fp8_rescale_bf16).
    for &rows in &[4usize, 20] {
        let mut g = Graph::new(device);
        let x = g.external("x", DType::BF16, &[rows as u64, K as u64])?;
        let w = g.external("w", DType::F8E4M3, &[N as u64, K as u64])?;
        let sw = g.external("sw", DType::F32, &[N as u64])?;
        let x_f8 = g.external("x_f8", DType::F8E4M3, &[rows as u64, K as u64])?;
        let s_x = g.external("s_x", DType::F32, &[rows as u64])?;
        let raw = g.internal("raw", DType::F32, &[rows as u64, N as u64])?;
        let out = g.external("out", DType::BF16, &[rows as u64, N as u64])?;
        fp8_gemm::act_quant(&mut g, x, x_f8, s_x)?;
        g.gemm(x_f8, w, raw, false, true)?;
        fp8_gemm::rescale_bf16(&mut g, raw, s_x, sw, out)?;
        let recipe = g.compile(&format!("example_fp8_gemm_{rows}"))?;

        let xv: Vec<bf16> =
            (0..rows).flat_map(|r| rng.uniform_bf16s(K, if r == 2 { 0.0 } else { 0.5 + (r % 4) as f32 })).collect();
        let res = common::run(&recipe, stream, &[("x", bytes(&xv)), ("w", &w_p), ("sw", bytes(&s_w))])?;
        let got: &[bf16] = res.get("out");
        let got_sx: &[f32] = res.get("s_x");
        let got_xf8 = res.bytes("x_f8");

        let (mut exact_diff2, mut bf16_diff2, mut norm2) = (0.0f64, 0.0f64, 0.0f64);
        let mut xq_diffs = 0usize;
        for r in 0..rows {
            let xrow = &xv[r * K..(r + 1) * K];
            let x_peak = xrow.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            let sx = x_peak / 240.0;
            let ix = if x_peak == 0.0 { 0.0 } else { 240.0 / x_peak };
            if (got_sx[r] - sx).abs() > sx * 1e-5 + 1e-7 {
                failed = true;
            }
            let xq: Vec<f32> = xrow
                .iter()
                .map(|v| smqa::fp8_143(bf16::from_f32((v.to_f32() * ix).clamp(-240.0, 240.0)).to_f32()))
                .collect();
            for (k, &xqv) in xq.iter().enumerate() {
                let j = (k / 256) * 256 + (k % 128) * 2 + ((k / 128) & 1);
                if smqa::e4m3_value(got_xf8[r * K + j]) != xqv {
                    xq_diffs += 1;
                }
            }
            for n in 0..N {
                let (mut s_bf, mut s_q) = (0.0f64, 0.0f64);
                for (k, &xqv) in xq.iter().enumerate() {
                    s_bf += f64::from(xrow[k].to_f32()) * f64::from(w_bf[n * K + k].to_f32());
                    let j = (k / 256) * 256 + (k % 128) * 2 + ((k / 128) & 1);
                    s_q += f64::from(xqv) * f64::from(smqa::e4m3_value(w_p[n * K + j]));
                }
                let want_fp8 = bf16::from_f32((s_q as f32 * sx) * s_w[n]).to_f32();
                let gf = got[r * N + n].to_f32();
                exact_diff2 += f64::from(gf - want_fp8).powi(2);
                bf16_diff2 += (f64::from(gf) - s_bf).powi(2);
                norm2 += s_bf * s_bf;
            }
        }
        let rel_exact = (exact_diff2 / norm2.max(1e-30)).sqrt();
        let rel_bf16 = (bf16_diff2 / norm2.max(1e-30)).sqrt();
        println!(
            "fp8_gemm (T={rows:<2} K={K} N={N}): xq_diffs {xq_diffs}, rel RMS vs CPU-W8A8 {rel_exact:.2e}, vs BF16 {rel_bf16:.4}"
        );
        failed |= xq_diffs > 0 || rel_exact > 5e-3 || rel_bf16 > 0.05;
    }
    Ok(failed)
}
