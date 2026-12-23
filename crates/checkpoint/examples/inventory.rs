//! Summarizes a checkpoint: tensor count and bytes per dtype, then reads one small tensor to time a read.
//! `cargo run --release -p checkpoint --example inventory -- <dir> [tensor]`
use std::collections::BTreeMap;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .or_else(|| std::env::var("YAGE_MODEL").ok())
        .ok_or("usage: inventory <checkpoint dir> [tensor] (or set YAGE_MODEL)")?;
    let probe = args.next().unwrap_or_else(|| "norm.weight".into());
    let start = Instant::now();
    let ckpt = checkpoint::Checkpoint::open(&dir)?;
    let mut by_dtype: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for (_, info) in ckpt.tensors() {
        let entry = by_dtype.entry(format!("{:?}", info.dtype)).or_default();
        entry.0 += 1;
        entry.1 += info.bytes();
    }
    println!("{dir}: indexed in {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
    for (dtype, (count, bytes)) in &by_dtype {
        println!("  {dtype:>8}: {count:>6} tensors, {:>7.2} GiB", *bytes as f64 / (1u64 << 30) as f64);
    }
    let info = ckpt.info(&probe)?;
    let start = Instant::now();
    let mut buf = vec![0u8; info.bytes() as usize];
    ckpt.read_into(&probe, &mut buf)?;
    let secs = start.elapsed().as_secs_f64();
    println!("read {probe} {:?} {:?}: {} bytes in {:.1} ms", info.dtype, info.shape, buf.len(), secs * 1e3);
    Ok(())
}
