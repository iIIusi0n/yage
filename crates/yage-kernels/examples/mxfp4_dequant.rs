//! Device test of the MXFP4 dequantizer: random expert weights in checkpoint layout are repacked, dequantized on the
//! TPCs and compared bit for bit with the CPU reference (-0 and +0 count as equal, see `mxfp4`), for both NemoChonk
//! expert shapes; then timed. `cargo run --release -p yage-kernels --example mxfp4_dequant [experts]`
mod common;

use std::error::Error;

use common::model::moe::{HIDDEN, LATENT};
use common::{Rng, ulps};
use half::bf16;
use hpu::{DType, Device, Graph, Stream};
use yage_kernels::mxfp4;

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    let library = unsafe { yage_kernels::register()? };
    println!("kernel library {}", library.display());
    let experts: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(4);
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;

    for (label, n, k) in [("w1", HIDDEN, LATENT), ("w2", LATENT, HIDDEN)] {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (n * k) as u64);
        let (half, blocks) = (k / 2, k / mxfp4::BLOCK);
        let mut packed = vec![0u8; experts * n * half];
        let mut scales = vec![0u8; experts * n * blocks];
        let mut want = Vec::with_capacity(experts * n * k);
        for e in 0..experts {
            let weight: Vec<u8> = (0..n * half).map(|_| rng.next() as u8).collect();
            // Realistic exponents, plus the extremes the kernel supports.
            let scale: Vec<u8> = (0..n * blocks)
                .map(|i| match i % 997 {
                    0 => *mxfp4::SCALES.start(),
                    1 => *mxfp4::SCALES.end(),
                    _ => 70 + (rng.next() % 60) as u8,
                })
                .collect();
            let range = |len: usize| e * len..(e + 1) * len;
            mxfp4::pack(&weight, &scale, n, k, &mut packed[range(n * half)], &mut scales[range(n * blocks)])?;
            let w = mxfp4::dequant_reference(&weight, &scale, n, k);
            want.extend((0..k).flat_map(|kk| (0..n).map(move |nn| (kk, nn))).map(|(kk, nn)| w[nn * k + kk]));
        }

        let (e, n64, k64) = (experts as u64, n as u64, k as u64);
        let mut g = Graph::new(&device);
        let p = g.external("packed", DType::U8, &[e, k64 / 2, n64])?;
        let s = g.external("scales", DType::U8, &[e, k64 / mxfp4::BLOCK as u64, n64])?;
        let o = g.external("out", DType::BF16, &[e, k64, n64])?;
        mxfp4::dequant(&mut g, p, s, o)?;
        let recipe = g.compile(&format!("example_mxfp4_{label}_{experts}"))?;

        let inputs = [("packed", &packed[..]), ("scales", &scales[..])];
        let out = common::run(&recipe, &stream, &inputs)?;
        let got: &[bf16] = out.get("out");
        let bad: Vec<usize> = (0..want.len()).filter(|&i| ulps(got[i], want[i]) != 0).collect();
        for &i in bad.iter().take(5) {
            let (ee, kk, nn) = (i / (n * k), i / n % k, i % n);
            println!("  mismatch e{ee} k{kk} n{nn}: got {} want {}", got[i], want[i]);
        }

        let us = recipe.benchmark_with(&stream, 20, &inputs)?.as_secs_f64() * 1e6;
        let traffic = (packed.len() + scales.len() + want.len() * 2) as f64;
        println!(
            "{label} [{experts} x {n} x {k}]: {} of {} values differ; {us:.1} us/launch ({:.0} GB/s, {:.1} us/expert)",
            bad.len(),
            want.len(),
            traffic / us * 1e-3,
            us / experts as f64
        );
        assert!(bad.is_empty());
    }
    Ok(())
}
