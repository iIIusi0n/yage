//! Decode-step timing: device time per step (back-to-back launches) and the full host loop (`Model::forward` of
//! one token with a logits download and `Model::forward_greedy` with a token ID), per context bucket; the speculative verify step and MTP passes; and
//! prefill chunks.
//!
//! `bench_step <model dir> [--prefill POSITIONS]`: with `--prefill 0,16384,32256`, only the device time of the largest
//! prompt chunk starting at each position (in the context bucket that holds its last token), compiling those recipes
//! alone.

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use engine::{CHUNKS, CONTEXTS, Model};

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: bench_step <model dir> [--prefill POSITIONS]";
    let dir = PathBuf::from(args.get(1).ok_or(usage)?);
    let prefill: Option<Vec<usize>> = match args.get(2).map(String::as_str) {
        None => None,
        Some("--prefill") => Some(args.get(3).ok_or(usage)?.split(',').map(str::parse).collect::<Result<_, _>>()?),
        Some(_) => return Err(usage.into()),
    };
    let mut model = Model::load(&dir, 1, engine::DEFAULT_MAX_CONTEXT, |_, _| {})?;
    if let Some(positions) = prefill {
        let tokens = CHUNKS[0];
        let ids = vec![1000u32; tokens];
        for position in positions {
            let device = model.time_step(&ids, position, 5, false)?;
            let bucket = engine::context_for_step(1, tokens, position + tokens);
            println!(
                "prefill chunk {tokens} at {position:>6} (bucket {bucket:>6}): device {device:.2} ms = {:.0} tok/s, workspace peak {:.1} MiB",
                tokens as f64 / device * 1e3,
                model.workspace_bytes() as f64 / 1048576.
            );
        }
        return Ok(());
    }
    let start = Instant::now();
    model.warm_up(|_| {})?;
    let total = model.recipe_count();
    println!("{total} recipes ready in {:.2} s", start.elapsed().as_secs_f64());
    let depth = model.draft_depth();
    let last = engine::DEFAULT_MAX_CONTEXT;
    for (context, position) in CONTEXTS.into_iter().map(|c| (c, c / 2)).chain([(last, last - 64)]) {
        let device = model.time_step(&[1000], position, 20, false)?;
        let started = Instant::now();
        let reps = 20;
        for i in 0..reps {
            model.forward(0, &[1000], position + i)?;
        }
        let host = started.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let started = Instant::now();
        for i in 0..reps {
            model.forward_greedy(0, &[1000], position + reps + i)?;
        }
        let greedy = started.elapsed().as_secs_f64() * 1e3 / reps as f64;
        println!(
            "decode at {position:>5} (bucket {context:>5}): device {device:.2} ms, host loop {host:.2} ms, greedy {greedy:.2} ms"
        );
        if depth > 0 {
            let verify = model.time_step(&vec![1000; depth + 1], position, 20, true)?;
            let first = model.time_draft(depth + 1, position, 20)?;
            let next = model.time_draft(1, position, 20)?;
            println!(
                "  speculative: verify of {} tokens {verify:.2} ms, MTP pass of {} rows {first:.2} ms, of 1 row {next:.2} ms",
                depth + 1,
                depth + 1
            );
        }
    }
    for &tokens in &CHUNKS[..CHUNKS.len() - 1] {
        let ids = vec![1000u32; tokens];
        let device = model.time_step(&ids, 0, 5, false)?;
        println!("prefill chunk {tokens:>3} at 0: device {device:.2} ms = {:.0} tok/s", tokens as f64 / device * 1e3);
    }
    Ok(())
}
