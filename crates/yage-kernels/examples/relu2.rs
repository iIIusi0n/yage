//! Device test of the clamped squared ReLU against the f64-tanh reference: every finite BF16 input, then the FFN
//! shape. Run on the Gaudi host: `cargo run --release -p yage-kernels --example relu2`.
mod common;

use std::error::Error;

use common::bytes;
use common::model::CLAMP;
use half::bf16;
use hpu::{DType, Device, Graph, Stream};
use yage_kernels::ffn;

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;

    // Every finite BF16 value, padded to whole rows.
    let mut x: Vec<bf16> = (0..=u16::MAX).map(bf16::from_bits).filter(|v| v.is_finite()).collect();
    x.resize(x.len().next_multiple_of(12288), bf16::ZERO);
    let (tokens, features) = (x.len() / 12288, 12288u64);

    let mut g = Graph::new(&device);
    let input = g.external("x", DType::BF16, &[tokens as u64, features])?;
    let output = g.external("out", DType::BF16, &[tokens as u64, features])?;
    ffn::clamped_relu2(&mut g, input, output, CLAMP)?;
    let recipe = g.compile("example_relu2")?;
    let result = common::run(&recipe, &stream, &[("x", bytes(&x))])?;
    let got: &[bf16] = result.get("out");

    // The TPC flushes subnormal results to zero; a pre-activation below ~1e-19 contributes nothing downstream.
    let want = ffn::reference(&x, CLAMP);
    let (mut flushed, mut off) = (0, Vec::new());
    for ((a, b), v) in got.iter().zip(&want).zip(&x) {
        if a.to_bits() == b.to_bits() {
            continue;
        }
        if a.to_bits() == 0 && b.to_f32().abs() < f32::MIN_POSITIVE {
            flushed += 1;
        } else {
            off.push((*v, *a, *b));
        }
    }
    println!("{} inputs: {flushed} subnormal results flushed to zero, {} other differences", x.len(), off.len());
    for (v, a, b) in off.iter().take(8) {
        println!("  x = {v:e}: device {a:e}, reference {b:e}");
    }
    let worst = off.iter().map(|(_, a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap_or(0);
    if worst > 1 {
        return Err(format!("{worst} ulp difference").into());
    }
    Ok(())
}
