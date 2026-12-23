//! Device test of the MTP draft layer's kernels against their CPU references: residual add + RMSNorm with two and
//! three terms, the MTP input (embedding and hidden state, each normed, side by side) and the greedy argmax, with
//! ties. Run on the Gaudi host: `cargo run --release -p yage-kernels --example mtp_kernels`.
mod common;

use std::error::Error;

use common::{Rng, bytes};
use half::bf16;
use hpu::{DType, Device, Graph, Stream};
use yage_kernels::{mtp, norm, sample, smqa};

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
    for check in [add_rms_norm, input, projection, argmax] {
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
