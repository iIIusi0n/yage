//! Long-context check: a pass key hidden at a depth of a long filler prompt, then a greedy answer that must contain it.
//! Prints the prefill and decode speed at that context.
//!
//! `passkey <model dir> [prompt tokens, e.g. 60000] [depths, e.g. 0.1,0.5,0.9]`
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use engine::Model;
use tokenizer::{Special, Tekken};

mod common;

const FILLER: &str = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. ";

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().ok_or("usage: passkey <model dir> [prompt tokens] [depths]")?);
    let tokens: usize = args.next().map_or(Ok(60000), |a| a.parse())?;
    let depths: Vec<f64> =
        args.next().map_or(Ok(vec![0.5]), |a| a.split(',').map(str::parse).collect::<Result<_, _>>())?;
    let tekken = Tekken::open(dir.join("tekken.json"))?;
    let repeats = tokens / tekken.encode(FILLER)?.len();
    let mut model = Model::load(&dir, 1, engine::DEFAULT_MAX_CONTEXT, |_, _| {})?;
    model.set_draft_depth(0);
    model.warm_up(|_| {})?;
    let prepared = model.recipe_count();
    let mut failed = false;
    for (i, &depth) in depths.iter().enumerate() {
        let key = 31_415 + 7_919 * i as u32;
        let needle = format!("The pass key is {key}. Remember it. {key} is the pass key. ");
        let at = (repeats as f64 * depth) as usize;
        let haystack: String =
            (0..repeats).map(|r| if r == at { needle.clone() + FILLER } else { FILLER.into() }).collect();
        let question = format!(
            "There is a pass key hidden in a lot of irrelevant text. Find it and remember it.\n\n{haystack}\n\nWhat is \
             the pass key? Answer with the number only."
        );
        let prompt = common::question(&tekken, &question, Some("low"))?;

        model.reset(0)?;
        let started = Instant::now();
        let mut next = model.forward_greedy(0, &prompt, 0)?;
        let prefill = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let mut out = vec![next];
        while out.len() < 160 && next != Special::Eos.id() {
            next = model.forward_greedy(0, &[next], prompt.len() + out.len() - 1)?;
            out.push(next);
        }
        let decode = started.elapsed().as_secs_f64();
        let text = tekken.decode(&out, |_| true);
        let found = text.contains(&key.to_string());
        failed |= !found;
        println!(
            "depth {depth}: {} prompt tokens in {prefill:.1} s ({:.0} tok/s), {} generated at {:.1} tok/s; key {key} \
             {}",
            prompt.len(),
            prompt.len() as f64 / prefill,
            out.len(),
            (out.len() - 1) as f64 / decode,
            if found { "found" } else { "MISSING" }
        );
        println!("  answer: {text:?}");
    }
    assert_eq!(model.recipe_count(), prepared, "unexpected recipe after warm-up");
    if failed {
        return Err("a pass key was not recalled".into());
    }
    Ok(())
}
