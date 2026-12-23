//! Graph smoke test: a BF16 GEMM on the MME against a CPU reference.
//! Run on the Gaudi host: `cargo run --release -p hpu --example gemm [M K N]`.
use std::path::Path;

use half::bf16;
use hpu::{DType, Device, Graph, Stream};

fn main() -> hpu::Result<()> {
    let dims: Vec<u64> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let [m, k, n] = dims[..].try_into().unwrap_or([64, 512, 384]);
    // SAFETY: no other thread exists yet. Synapse compiles no graph without the SDK's kernel library on the path.
    unsafe { hpu::add_kernel_libraries(&[] as &[&Path]) };
    let device = Device::acquire()?;

    let recipe = {
        let mut g = Graph::new(&device);
        let a = g.external("a", DType::BF16, &[m, k])?;
        let b = g.external("b", DType::BF16, &[n, k])?;
        let c = g.external("c", DType::BF16, &[m, n])?;
        g.gemm(a, b, c, false, true)?;
        g.compile("example_gemm")?
    };
    println!(
        "compiled in {:.1} ms, workspace {} B",
        recipe.compile_time().as_secs_f64() * 1e3,
        recipe.workspace_bytes()
    );

    // Values on a coarse grid keep every product and partial sum exact in FP32.
    let value = |i: u64, salt: u64| bf16::from_f32(((i.wrapping_mul(2654435761) ^ salt) % 17) as f32 / 8.0 - 1.0);
    let a: Vec<bf16> = (0..m * k).map(|i| value(i, 7)).collect();
    let b: Vec<bf16> = (0..n * k).map(|i| value(i, 3)).collect();

    let stream = Stream::new(&device)?;
    let inputs = [("a", bytemuck::cast_slice(&a)), ("b", bytemuck::cast_slice(&b))];
    let out = recipe.run_on_host(&stream, &inputs)?;
    let got: &[bf16] = bytemuck::cast_slice(&out[recipe.index("c").expect("output tensor")]);

    let (m, k, n) = (m as usize, k as usize, n as usize);
    let mut mismatches = 0;
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0f32;
            for p in 0..k {
                acc += a[i * k + p].to_f32() * b[j * k + p].to_f32();
            }
            mismatches += usize::from(got[i * n + j] != bf16::from_f32(acc));
        }
    }
    println!("gemm [{m}, {k}] x [{n}, {k}]^T: {mismatches} of {} outputs differ from the CPU reference", m * n);
    assert_eq!(mismatches, 0);
    Ok(())
}
