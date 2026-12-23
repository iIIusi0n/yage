//! Measures how far a prompt's next-token logits drift with the way it is split into steps: one step, the engine's
//! chunks, and one token at a time. Then prints a short greedy continuation.
//!
//! `cargo run --release -p engine --example consistency -- <model dir> ["prompt text"]`

use std::error::Error;
use std::path::PathBuf;

use engine::Model;
use tokenizer::Tekken;

mod common;

fn stats(name: &str, logits: &[f32], reference: Option<&[f32]>) {
    let nan = logits.iter().filter(|v| !v.is_finite()).count();
    let (best, max) =
        logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
    let min = logits.iter().copied().fold(f32::INFINITY, f32::min);
    let diff = reference.map(|r| r.iter().zip(logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
    println!("{name:<12} argmax {best:>6} ({max:.3}), min {min:.3}, non-finite {nan}, max |diff| vs one step {diff:?}");
}

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().ok_or("usage: consistency <model dir> [prompt]")?);
    let question = args.next().unwrap_or_else(|| common::SHORT_QUESTION.into());
    let tekken = Tekken::open(dir.join("tekken.json"))?;
    let prompt = common::question(&tekken, &question, Some("low"))?;
    println!("prompt {} tokens", prompt.len());
    let mut model = Model::load(&dir, 1, engine::DEFAULT_MAX_CONTEXT, |_, _| {})?;

    model.reset(0)?;
    let whole = model.forward_whole(0, &prompt, 0)?;
    stats("one step", &whole, None);
    model.reset(0)?;
    let chunked = model.forward(0, &prompt, 0)?;
    stats("chunks", &chunked, Some(&whole));
    model.reset(0)?;
    let mut single = Vec::new();
    for (i, &t) in prompt.iter().enumerate() {
        single = model.forward(0, &[t], i)?;
    }
    stats("per token", &single, Some(&whole));
    // Two halves: the second half at a position > 0.
    model.reset(0)?;
    let half = prompt.len() / 2;
    model.forward_whole(0, &prompt[..half], 0)?;
    let halves = model.forward_whole(0, &prompt[half..], half)?;
    stats("two halves", &halves, Some(&whole));

    model.reset(0)?;
    let mut logits = model.forward(0, &prompt, 0)?;
    let mut out = Vec::new();
    for i in 0..40 {
        let next = common::argmax(&logits);
        out.push(next);
        if next == tokenizer::Special::Eos.id() {
            break;
        }
        logits = model.forward(0, &[next], prompt.len() + i)?;
    }
    println!("greedy: {:?}", tekken.decode(&out, |_| true));
    Ok(())
}
