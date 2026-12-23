//! Device tests of the vision encoder's kernels against their CPU references, and of one attention tile (score GEMM,
//! softmax, P·V GEMM, rescale) against an f64 softmax. Run on the Gaudi host:
//! `cargo run --release -p yage-kernels --example vit`.
mod common;

use std::error::Error;

use common::{Rng, bytes, report};
use half::bf16;
use hpu::{DType, Device, Graph, Stream};
use yage_kernels::{smqa, vit};

const HEADS: usize = 16;
const WIDTH: usize = HEADS * vit::HEAD;

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    let mut rng = Rng(0x5eed_0123_4567_89ab);
    let mut failed = false;
    for check in [rows, rope, attention] {
        failed |= check(&device, &stream, &mut rng)?;
    }
    if failed {
        return Err("vit: kernel checks failed".into());
    }
    println!("vit: all checks passed");
    Ok(())
}

/// Norm, add, SiLU-and-multiply and GELU on `[T, F]`: exact, GELU within 1 ulp.
fn rows(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let (t, f) = (37usize, 6144usize);
    let shape = [t as u64, f as u64];
    let a = rng.bf16s(t * f, 3.0);
    let b = rng.bf16s(t * f, 0.5);
    let x: Vec<bf16> = a[..t * WIDTH].to_vec();
    let w = rng.uniform_bf16s(WIDTH, 2.0);
    let mut g = Graph::new(device);
    let (at, bt) = (g.external("a", DType::BF16, &shape)?, g.external("b", DType::BF16, &shape)?);
    let xt = g.external("x", DType::BF16, &[t as u64, WIDTH as u64])?;
    let wt = g.external("w", DType::BF16, &[WIDTH as u64])?;
    let normed = g.external("normed", DType::BF16, &[t as u64, WIDTH as u64])?;
    let sum = g.external("sum", DType::BF16, &shape)?;
    let act = g.external("act", DType::BF16, &shape)?;
    let gelu = g.external("gelu", DType::BF16, &shape)?;
    vit::norm(&mut g, xt, wt, normed, 1e-5)?;
    vit::add(&mut g, at, bt, sum)?;
    vit::silu_mul(&mut g, at, bt, act)?;
    vit::gelu(&mut g, at, gelu)?;
    let recipe = g.compile("example_vit_rows")?;
    let out = common::run(&recipe, stream, &[("a", bytes(&a)), ("b", bytes(&b)), ("x", bytes(&x)), ("w", bytes(&w))])?;
    let mut failed = report("norm", out.get("normed"), &vit::norm_reference(&x, &w, 1e-5)).differing() > 0;
    failed |= report("add", out.get("sum"), &vit::add_reference(&a, &b)).differing() > 0;
    failed |= report("silu_mul", out.get("act"), &vit::silu_mul_reference(&a, &b)).differing() > 0;
    failed |= report("gelu", out.get("gelu"), &vit::gelu_reference(&a)).worst > 1;
    Ok(failed)
}

/// RoPE into heads: two groups of rows, rotated and copied; exact.
fn rope(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let (groups, rows) = (2usize, 19usize);
    let x = rng.bf16s(groups * rows * WIDTH, 2.0);
    let angles: Vec<f32> = (0..groups * rows * 64).map(|_| rng.uniform() * 700.0).collect();
    let (cos, sin): (Vec<f32>, Vec<f32>) = angles.iter().map(|a| (a.cos(), a.sin())).unzip();
    let mut g = Graph::new(device);
    let xt = g.external("x", DType::BF16, &[groups as u64, rows as u64, WIDTH as u64])?;
    let ct = g.external("cos", DType::F32, &[groups as u64, rows as u64, 64])?;
    let st = g.external("sin", DType::F32, &[groups as u64, rows as u64, 64])?;
    let out_shape = [groups as u64, HEADS as u64, rows as u64, vit::HEAD as u64];
    let (rt, pt) = (g.external("rotated", DType::BF16, &out_shape)?, g.external("plain", DType::BF16, &out_shape)?);
    vit::rope(&mut g, xt, ct, st, rt, true)?;
    vit::rope(&mut g, xt, ct, st, pt, false)?;
    let recipe = g.compile("example_vit_rope")?;
    let out = common::run(&recipe, stream, &[("x", bytes(&x)), ("cos", bytes(&cos)), ("sin", bytes(&sin))])?;
    let mut failed = false;
    for (name, rotate) in [("rotated", true), ("plain", false)] {
        let want: Vec<bf16> = (0..groups)
            .flat_map(|gi| {
                let (xs, an) = (&x[gi * rows * WIDTH..][..rows * WIDTH], gi * rows * 64..(gi + 1) * rows * 64);
                vit::rope_reference(xs, &cos[an.clone()], &sin[an], HEADS, rotate)
            })
            .collect();
        failed |= report(&format!("rope {name}"), out.get(name), &want).differing() > 0;
    }
    Ok(failed)
}

/// One attention tile: queries `[H, Q, 128]`, keys and values `[H, K, 128]`, the first `valid` keys attended. At most
/// one output in 1000 may be more than 1 ulp off.
fn attention(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let (q, k, valid) = (24usize, 512usize, 389usize);
    let scale = (vit::HEAD as f64).sqrt().recip();
    let qs = rng.bf16s(HEADS * q * vit::HEAD, 1.5);
    let ks = rng.bf16s(HEADS * k * vit::HEAD, 1.5);
    let vs = rng.bf16s(HEADS * k * vit::HEAD, 1.0);
    let count = vec![valid as i32; HEADS];
    let mut g = Graph::new(device);
    let (h, qd, kd, d) = (HEADS as u64, q as u64, k as u64, vit::HEAD as u64);
    let qt = g.external("q", DType::BF16, &[h, qd, d])?;
    let kt = g.external("k", DType::BF16, &[h, kd, d])?;
    let vt = g.external("v", DType::BF16, &[h, kd, d])?;
    let ct = g.external("count", DType::I32, &[h])?;
    let scores = g.internal("scores", DType::F32, &[h, qd, kd])?;
    let probs = g.internal("probs", DType::BF16, &[h, qd, kd])?;
    let inv = g.internal("inv_l", DType::F32, &[h, qd])?;
    let pv = g.internal("pv", DType::F32, &[h, qd, d])?;
    let ot = g.external("out", DType::BF16, &[qd, h * d])?;
    g.batch_gemm(qt, kt, scores, false, true)?;
    let params = [((scale * std::f64::consts::LOG2_E) as f32).to_bits(), 0, 0];
    g.node(smqa::SOFTMAX, &[scores, ct], &[probs, inv], bytemuck::cast_slice(&params))?;
    g.batch_gemm(probs, vt, pv, false, false)?;
    vit::normalize(&mut g, pv, inv, ot)?;
    let recipe = g.compile("example_vit_attention")?;
    let inputs = [("q", bytes(&qs)), ("k", bytes(&ks)), ("v", bytes(&vs)), ("count", bytes(&count))];
    let out = common::run(&recipe, stream, &inputs)?;
    let got: &[bf16] = out.get("out");
    let mut want = vec![bf16::ZERO; q * WIDTH];
    for hi in 0..HEADS {
        for qi in 0..q {
            let qrow = &qs[(hi * q + qi) * vit::HEAD..][..vit::HEAD];
            let s: Vec<f64> = (0..valid)
                .map(|ki| {
                    let krow = &ks[(hi * k + ki) * vit::HEAD..][..vit::HEAD];
                    qrow.iter().zip(krow).map(|(a, b)| f64::from(a.to_f32()) * f64::from(b.to_f32())).sum::<f64>()
                        * scale
                })
                .collect();
            let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            // FlashAttention: unnormalized BF16 probabilities into P·V, one rescale at the end.
            let p: Vec<f64> = s.iter().map(|&v| f64::from(bf16::from_f32((v - m).exp() as f32).to_f32())).collect();
            let l: f64 = s.iter().map(|&v| (v - m).exp()).sum();
            for j in 0..vit::HEAD {
                let acc: f64 = (0..valid).map(|ki| p[ki] * f64::from(vs[(hi * k + ki) * vit::HEAD + j].to_f32())).sum();
                want[qi * WIDTH + hi * vit::HEAD + j] = bf16::from_f32((acc / l) as f32);
            }
        }
    }
    Ok(report("attention", got, &want).more > got.len() / 1000)
}
