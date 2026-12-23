//! One launch each of a decode step, a speculative verify step, the MTP passes after a 512-token prompt, a decode
//! step of BATCH sequences with its MTP follow pass and a 512-token prompt step, for the Synapse profiler:
//! `hl-prof-config --gaudi2 -s NAME -o DIR -g 1-12 --invoc json`, then run with `HABANA_PROFILE=1`
//! and group the trace's nodes by recipe. Recipes carry node names only when compiled under the profiler.
//!
//! Usage: profile_steps MODEL_DIR [BATCH] [POSITION]: the single-sequence decode, verify and MTP steps
//! run at POSITION (512 by default), in its context bucket; the batch and prompt steps at fixed positions.

use std::error::Error;
use std::path::PathBuf;

use engine::{Entry, Model};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(args.get(1).ok_or("usage: profile_steps MODEL_DIR [BATCH] [POSITION]")?);
    let batch: usize = args.get(2).map_or(Ok(16), |s| s.parse())?;
    let position: usize = args.get(3).map_or(Ok(512), |s| s.parse())?;
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let mut model = Model::load(&dir, batch, engine::DEFAULT_MAX_CONTEXT, |_, _| {})?;
    model.reset(0)?;
    let prompt: Vec<u32> = (0..512).map(|i| 1000 + (i * 7919) % 50000).collect();
    model.forward(0, &prompt, 0)?;
    let depth = model.draft_depth();
    let step = model.time_step(&[1000], position, 1, false)?;
    let verify = model.time_step(&vec![1000; depth + 1], position, 1, true)?;
    let first = model.time_draft(depth + 1, position, 1)?;
    let next = model.time_draft(1, position, 1)?;
    let entries: Vec<Entry> = (0..batch).map(|seq| Entry { seq, token: 1000, position: 512 }).collect();
    let decode = model.time_decode(&entries, 1, false)?;
    let follow = model.time_decode(&entries, 1, true)?;
    let prefill = model.time_step(&prompt, 1024, 1, false)?;
    println!(
        "step {step:.2} ms, verify {verify:.2} ms, MTP {first:.2} / {next:.2} ms, batch {batch}: {decode:.2} + \
         {follow:.2} ms, prefill 512: {prefill:.2} ms"
    );
    Ok(())
}
