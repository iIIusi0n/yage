//! Device time of the pieces of an MME expert path for prefill: dequantizing a layer's MXFP4 experts to BF16, and
//! the two expert GEMMs as batched GEMMs over row tiles of one expert each (`[N, R, L] x [N, L, F]` and
//! `[N, R, F] x [N, F, L]`), at several N and R. `cargo run --release -p yage-kernels --example mme_experts`
mod common;

use std::error::Error;

use common::model::moe::{EXPERTS, HIDDEN, LATENT};
use hpu::{DType, Device, Graph, Stream};
use yage_kernels::mxfp4;

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    let reps = 5;
    let (latent, hidden, experts) = (LATENT as u64, HIDDEN as u64, EXPERTS as u64);

    for (k, n) in [(latent, hidden), (hidden, latent)] {
        let mut graph = Graph::new(&device);
        let w = graph.external("w", DType::U8, &[experts, k / 2, n])?;
        let s = graph.external("s", DType::U8, &[experts, k / 32, n])?;
        let out = graph.external("out", DType::BF16, &[experts, k, n])?;
        mxfp4::dequant(&mut graph, w, s, out)?;
        let time = graph.compile(&format!("mme_experts_dequant_{k}"))?.benchmark(&stream, reps)?;
        let bytes = experts * k * n * 2 + experts * k * n / 2;
        println!(
            "dequant {experts} experts [{k}, {n}]: {:.2} ms, {:.0} GB/s moved",
            time.as_secs_f64() * 1e3,
            bytes as f64 / time.as_secs_f64() / 1e9
        );
    }

    for (tiles, rows) in [(512u64, 64u64), (512, 128), (512, 256), (832, 256), (512, 512)] {
        for (k, n) in [(latent, hidden), (hidden, latent)] {
            let mut graph = Graph::new(&device);
            let x = graph.external("x", DType::BF16, &[tiles, rows, k])?;
            let w = graph.external("w", DType::BF16, &[tiles, k, n])?;
            let out = graph.external("out", DType::BF16, &[tiles, rows, n])?;
            graph.batch_gemm(x, w, out, false, false)?;
            let name = format!("mme_experts_gemm_{tiles}_{rows}_{k}");
            let time = graph.compile(&name)?.benchmark(&stream, reps)?;
            let flops = 2 * tiles * rows * k * n;
            println!(
                "GEMM [{tiles}, {rows}, {k}] x [{tiles}, {k}, {n}]: {:.2} ms, {:.0} TFLOP/s",
                time.as_secs_f64() * 1e3,
                flops as f64 / time.as_secs_f64() / 1e12
            );
        }
    }
    Ok(())
}
