//! Time one GDP + MoE block on checkpoint weights with synthetic residuals.
//! Use HABANA_PROFILE=1 for a single invocation per shape, or time repeated launches without tracing.
mod common;

use std::error::Error;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;

use checkpoint::Checkpoint;
use half::bf16;
use hpu::{Device, DeviceBuffer, Event, Graph, Stream};
use nemochonk::{Config, Forward, Pool, Resident, StepShape, Taps, forward::STATE_SLOTS, load_blocks};

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: registration precedes all device operations and threads.
    unsafe { yage_kernels::register()? };
    let dir = PathBuf::from(std::env::args_os().nth(1).ok_or("usage: bench_block MODEL_DIR")?);
    let cfg = Config::load(&dir)?;
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    let mut transfer = common::transfer(&device)?;
    let mut weights = Resident::new();
    let pool = Pool { slots: 33, pages: 1 };
    let block = 5..6;
    load_blocks(&cfg, &Checkpoint::open(&dir)?, block.clone(), pool, &mut transfer, &stream, &mut weights)?;
    let trace = std::env::var_os("HABANA_PROFILE").is_some();
    for (sequences, window) in [(1, 1), (1, 2), (1, 3), (1, 4), (16, 1), (32, 1), (1, 512)] {
        let shape = StepShape { sequences, window, context: 1024 };
        let mut fwd = Forward::new(&cfg, Graph::new(&device), shape, pool, Taps::None)?;
        let (output, _) = fwd.blocks(block.clone())?;
        let graph = fwd.into_graph();
        let name = graph.spec(output).name.clone();
        let mut recipe = graph.compile(&format!("gdp_moe_b{sequences}_t{window}"))?;
        let scratch = common::scratch(&device, &recipe, &weights)?;
        let bindings = common::bindings(&recipe, &weights, &scratch);
        let buffer = |name: &str| common::buffer(name, &weights, &scratch);
        let workspace = DeviceBuffer::new(&device, recipe.workspace_bytes().max(1))?;
        // Read the untouched zero state at slot 0 and give each sequence a distinct write range.
        let slots: Vec<i32> = (1..=sequences).flat_map(|s| [0, (s * STATE_SLOTS) as i32]).collect();
        let mut seed = 17u32;
        let input: Vec<_> = (0..sequences * window * 3 * cfg.dim)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                bf16::from_f32((seed as i32) as f32 / 2147483648.)
            })
            .collect();
        for (name, data) in
            [("slots", bytemuck::cast_slice::<_, u8>(&slots)), ("streams_in", bytemuck::cast_slice(&input))]
        {
            transfer.upload(&stream, data, buffer(name).ok_or("missing block input")?, 0)?;
        }
        recipe.prepare(&bindings)?;
        let launch = || recipe.launch_prepared(&stream, Some(&workspace), []);
        if trace {
            launch()?;
            stream.synchronize()?;
        } else {
            launch()?;
            let reps = if window > 4 { 10 } else { 100 };
            let start = Event::new(&device)?;
            let end = Event::new(&device)?;
            let mut samples = Vec::new();
            for _ in 0..5 {
                start.record(&stream)?;
                for _ in 0..reps {
                    launch()?;
                }
                end.record(&stream)?;
                end.synchronize()?;
                samples.push(Event::elapsed_ms(&start, &end)? * 1000. / f64::from(reps));
            }
            samples.sort_by(f64::total_cmp);
            let mut result = vec![bf16::ZERO; input.len()];
            let output = buffer(&name).ok_or("missing block output")?;
            transfer.download(&stream, output, 0, bytemuck::cast_slice_mut(&mut result))?;
            assert!(result.iter().all(|x| x.is_finite()));
            let mut hash = DefaultHasher::new();
            bytemuck::cast_slice::<_, u8>(&result).hash(&mut hash);
            let checksum = hash.finish();
            println!(
                "B={sequences:2} W={window:3} median {:.2} us  range {:.2}..{:.2}  {checksum:016x}",
                samples[2], samples[0], samples[4]
            );
        }
    }
    Ok(())
}
