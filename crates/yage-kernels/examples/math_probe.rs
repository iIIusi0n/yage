//! Measures TPC math functions against f64 references, in f32 ulps, over the ranges the model uses. Run on the Gaudi
//! host: `cargo run --release -p yage-kernels --example math_probe`, or `... -- clock` / `... -- code` for timings.
mod common;

use std::error::Error;

use common::bytes;
use hpu::{DType, Device, Graph, Stream};
use yage_kernels::probe::{self, FUNCTIONS};

/// Distance in f32 ulps (both finite).
fn ulps(a: f32, b: f32) -> u64 {
    let key = |v: f32| {
        let bits = v.to_bits() as i64;
        if bits & 0x8000_0000 != 0 { -(bits & 0x7fff_ffff) } else { bits }
    };
    key(a).abs_diff(key(b))
}

fn reference(f: &str, x: f64) -> Option<f64> {
    Some(match f {
        "exp_cephes" | "exp" => x.exp(),
        "expm1" => x.exp_m1(),
        "tanh" => x.tanh(),
        "yage_sigmoid" | "gdp_sigmoid" => 1.0 / (1.0 + (-x).exp()),
        "log" if x > 0.0 => x.ln(),
        "yage_log1p" if x > -1.0 => x.ln_1p(),
        "yage_softplus" if x > 20.0 => x,
        "yage_softplus" => x.exp().ln_1p(),
        "reciprocal" if x != 0.0 => 1.0 / x,
        "silu_div" | "yage_silu" => x / (1.0 + (-x).exp()),
        "div3" => x / 3.0,
        "yage_rsqrt" if x > 0.0 => 1.0 / x.sqrt(),
        "sqrt" if x >= 0.0 => x.sqrt(),
        "pow2" | "yage_exp2" => x.exp2(),
        _ => return None,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    match std::env::args().nth(1).as_deref() {
        Some("clock") => clock(&device, &stream),
        Some("code") => code(&device, &stream),
        _ => accuracy(&device, &stream),
    }
}

fn accuracy(device: &Device, stream: &Stream) -> Result<(), Box<dyn Error>> {
    // Dense samples in [-24, 24] plus a log-spaced sweep of magnitudes 1e-6 .. 1e3 of both signs.
    let mut xs: Vec<f32> = (0..1 << 18).map(|i| -24.0 + 48.0 * i as f32 / (1 << 18) as f32).collect();
    for i in 0..1 << 16 {
        let m = 10f32.powf(-6.0 + 9.0 * i as f32 / (1 << 16) as f32);
        xs.extend([m, -m]);
    }
    // The tails where exp(-x) overflows before SiLU underflows, and tiny inputs where scaling the numerator could
    // flush a normal result.
    xs.extend((0..8192).map(|i| -92.0 + i as f32 / 1024.0));
    for x in [2.0 * f32::MIN_POSITIVE, 1e-36, 2f32.powi(-25), 18., 92., f32::MAX] {
        xs.extend([x, -x]);
    }
    xs.resize(xs.len().next_multiple_of(64), 1.0);
    let (n, k) = (xs.len() as u64, FUNCTIONS.len() as u64);

    let mut g = Graph::new(device);
    let x = g.external("x", DType::F32, &[n])?;
    let out = g.external("out", DType::F32, &[k, n])?;
    probe::probe(&mut g, x, out)?;
    let recipe = g.compile("example_math_probe")?;
    let out = common::run(&recipe, stream, &[("x", bytes(&xs))])?;
    let result: &[f32] = out.get("out");

    println!(
        "{:<12} {:>9} {:>9} {:>9} {:>10}  worst input",
        "function", "exact %", "<=1 ulp %", "<=2 ulp %", "max ulp"
    );
    for (f, name) in FUNCTIONS.iter().enumerate() {
        let (mut total, mut exact, mut one, mut two, mut worst) = (0usize, 0usize, 0usize, 0usize, (0u64, 0f32));
        for (i, &xi) in xs.iter().enumerate() {
            let Some(want) = reference(name, f64::from(xi)) else { continue };
            let want = want as f32;
            if !want.is_finite() || want.abs() < f32::MIN_POSITIVE {
                continue;
            }
            let d = ulps(result[f * xs.len() + i], want);
            total += 1;
            exact += usize::from(d == 0);
            one += usize::from(d <= 1);
            two += usize::from(d <= 2);
            if d > worst.0 {
                worst = (d, xi);
            }
        }
        let pct = |c: usize| 100.0 * c as f64 / total as f64;
        println!(
            "{name:<12} {:>9.3} {:>9.3} {:>9.3} {:>10}  x = {:e}",
            pct(exact),
            pct(one),
            pct(two),
            worst.0,
            worst.1
        );
        if matches!(*name, "yage_silu" | "gdp_sigmoid") && worst.0 > 1 {
            return Err(format!("{name} exceeded one ulp at {}", worst.1).into());
        }
    }
    Ok(())
}

/// TPC clock: device time of `tpc/clock_probe.c` (one member per TPC) at two iteration counts; the difference
/// removes the launch cost.
fn clock(device: &Device, stream: &Stream) -> Result<(), Box<dyn Error>> {
    let mut times = Vec::new();
    for iterations in [1u32 << 20, 1 << 22] {
        let mut g = Graph::new(device);
        let x = g.external("x", DType::F32, &[24, 64])?;
        let out = g.external("out", DType::F32, &[24, 64])?;
        probe::clock(&mut g, x, out, iterations)?;
        let time = g.compile(&format!("example_clock_probe_{iterations}"))?.benchmark(stream, 5)?;
        println!("{iterations} iterations: {:.3} ms", time.as_secs_f64() * 1e3);
        times.push((iterations, time.as_secs_f64()));
    }
    let (n0, t0) = times[0];
    let (n1, t1) = times[1];
    println!("{:.4} ns per iteration", (t1 - t0) / f64::from(n1 - n0) * 1e9);
    Ok(())
}

/// Cost of a TPC node against its code size and whether its code is still cached: chains of 16 nodes (each reads
/// the last one's output) alternating two kernels. A and B are two different binaries of 1024 straight-line MACs
/// (54 KB of code each), S of 256 (14 KB).
fn code(device: &Device, stream: &Stream) -> Result<(), Box<dyn Error>> {
    // (name, [(kernel, run its code); 2]): kernel 0 = A, 1 = B, 2 = S, 3 = the tiny clock probe.
    let chains: [(&str, [(usize, bool); 2]); 8] = [
        ("tiny", [(3, false), (3, false)]),
        ("A skipped", [(0, false), (0, false)]),
        ("A run", [(0, true), (0, true)]),
        ("tiny / A run", [(3, false), (0, true)]),
        ("A run / B run", [(0, true), (1, true)]),
        ("A run / B skipped", [(0, true), (1, false)]),
        ("S run", [(2, true), (2, true)]),
        ("A run / S run", [(0, true), (2, true)]),
    ];
    for (name, kinds) in chains {
        let mut g = Graph::new(device);
        let mut x = g.external("x", DType::F32, &[24, 64])?;
        for i in 0..16 {
            let out = if i == 15 {
                g.external("out", DType::F32, &[24, 64])?
            } else {
                g.internal(&format!("x{i}"), DType::F32, &[24, 64])?
            };
            match kinds[i % 2] {
                (3, _) => probe::clock(&mut g, x, out, 1)?,
                (which, run) => probe::code(&mut g, which, x, out, run)?,
            }
            x = out;
        }
        let tag = name.replace([' ', '/'], "_");
        let time = g.compile(&format!("example_code_probe_{tag}"))?.benchmark(stream, 20)?;
        println!("{name:>18}: {:7.2} us per node (16 nodes)", time.as_secs_f64() * 1e6 / 16.0);
    }
    Ok(())
}
