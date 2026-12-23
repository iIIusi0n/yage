//! Device smoke test: acquire the Gaudi2, round-trip data through HBM, time a copy.
//! Run on the Gaudi host: `cargo run --release -p hpu --example smoke [MiB]`.
use hpu::{Device, DeviceBuffer, Event, HostBuffer, Stream};

fn main() -> hpu::Result<()> {
    let mib: u64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(4);
    let bytes = mib << 20;
    let device = Device::acquire()?;
    let info = device.info()?;
    println!(
        "{} | driver {} | HBM free {:.1} / {:.1} GiB",
        info.name,
        info.driver,
        info.free_bytes as f64 / (1u64 << 30) as f64,
        info.total_bytes as f64 / (1u64 << 30) as f64
    );

    let stream = Stream::new(&device)?;
    let mut src = HostBuffer::new(&device, bytes)?;
    let dst = HostBuffer::new(&device, bytes)?;
    let hbm = DeviceBuffer::new(&device, bytes)?;
    for (i, word) in src.as_mut_slice::<u32>().iter_mut().enumerate() {
        *word = (i as u32).wrapping_mul(2654435761);
    }

    let (start, end) = (Event::new(&device)?, Event::new(&device)?);
    start.record(&stream)?;
    stream.upload(&src, 0, &hbm, 0, bytes)?;
    end.record(&stream)?;
    stream.zero(&hbm, 0, 4096)?;
    stream.download(&hbm, 0, &dst, 0, bytes)?;
    stream.synchronize()?;

    let (got, want) = (dst.as_slice::<u32>(), src.as_slice::<u32>());
    assert!(got[..1024].iter().all(|&w| w == 0), "zeroed head mismatch");
    assert_eq!(&got[1024..], &want[1024..], "round-trip mismatch");
    let ms = Event::elapsed_ms(&start, &end)?;
    println!("round trip of {mib} MiB ok; upload {ms:.3} ms ({:.2} GB/s)", bytes as f64 / ms / 1e6);
    Ok(())
}
