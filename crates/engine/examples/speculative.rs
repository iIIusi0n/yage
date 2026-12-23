//! Speculative decoding check: greedy generation one token per step and with MTP drafts verified by the target must
//! give the same tokens. Compare greedy device IDs and MTP with an independent host argmax.
//! Report prompt processing separately from generation after the first token.
//!
//! `speculative <model dir> [tokens] [depths, e.g. 1,2,3] [prompt length]`

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use engine::Model;
use tokenizer::Tekken;

mod common;
use common::{QUESTIONS, argmax};

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(args.first().ok_or("usage: speculative <model dir> [tokens] [depths] [prompt length]")?);
    let count: usize = args.get(1).map_or(Ok(200), |s| s.parse())?;
    let depths: Vec<usize> = args.get(2).map_or(Ok(vec![3]), |s| s.split(',').map(str::parse).collect())?;
    let length: Option<usize> = args.get(3).map(|s| s.parse()).transpose()?;
    if count < 2 || length.is_some_and(|n| n > engine::DEFAULT_MAX_CONTEXT) {
        return Err("need at least two output tokens and a prompt within the context".into());
    }
    let tekken = Tekken::open(dir.join("tekken.json"))?;
    let mut model = Model::load(&dir, 1, engine::DEFAULT_MAX_CONTEXT, |_, _| {})?;
    for &depth in &depths {
        model.set_draft_depth(depth);
        if depth == 0 || model.draft_depth() != depth {
            return Err(format!("unsupported draft depth {depth}").into());
        }
        model.warm_up(|_| {})?;
    }
    let prepared = model.recipe_count();

    for question in &QUESTIONS[..2] {
        let mut prompt = common::question(&tekken, question, None)?;
        if let Some(target) = length {
            let pad = target.checked_sub(prompt.len()).ok_or("prompt length shorter than question")?;
            let filler = tekken.encode("The grass is green. The sky is blue. The sun is yellow. ")?;
            let start = prompt.iter().position(|&id| id == tokenizer::Special::Inst.id()).ok_or("missing [INST]")? + 1;
            prompt.splice(start..start, filler.into_iter().cycle().take(pad));
        }
        if prompt.len().saturating_add(count).saturating_add(*depths.iter().max().unwrap_or(&0)) > model.max_context() {
            return Err("decode range exceeds context".into());
        }
        println!("prompt {} tokens: {question}", prompt.len());

        // One token per step.
        model.reset(0)?;
        let mut token = argmax(&model.forward(0, &prompt, 0)?);
        let started = Instant::now();
        let mut plain = vec![token];
        while plain.len() < count {
            token = argmax(&model.forward(0, &[token], prompt.len() + plain.len() - 1)?);
            plain.push(token);
        }
        let plain_time = started.elapsed().as_secs_f64();
        println!(
            "  host argmax: {} decode tokens in {plain_time:.2} s = {:.1} tok/s",
            count - 1,
            (count - 1) as f64 / plain_time
        );
        println!("  text: {:?}", tekken.decode(&plain[..count.min(60)], |_| true));

        model.reset(0)?;
        let started = Instant::now();
        let mut token = model.forward_greedy(0, &prompt, 0)?;
        let pp = started.elapsed().as_secs_f64();
        let started = Instant::now();
        for (i, &expected) in plain.iter().enumerate() {
            if i > 0 {
                token = model.forward_greedy(0, &[token], prompt.len() + i - 1)?;
            }
            if token != expected {
                return Err(format!("device argmax differs from host at token {i}").into());
            }
        }
        let tg = started.elapsed().as_secs_f64();
        println!(
            "  greedy: PP {:.1} tok/s ({pp:.3} s), TG {:.1} tok/s ({tg:.3} s)",
            prompt.len() as f64 / pp,
            (count - 1) as f64 / tg
        );

        for &depth in &depths {
            model.set_draft_depth(depth);
            let spec = speculative(&mut model, &prompt, count)?;
            let same = plain.iter().zip(&spec).take_while(|(a, b)| a == b).count();
            if same < count {
                println!("  speculative text: {:?}", tekken.decode(&spec[..count.min(60)], |_| true));
                return Err(format!("depth {depth}: the token streams differ from token {same}").into());
            }
        }
    }
    assert_eq!(model.recipe_count(), prepared, "unexpected recipe after warm-up");
    println!("same tokens: yes");
    Ok(())
}

/// Greedy generation of `count` tokens after `prompt` with the target verifying the MTP drafts; prints its speed.
fn speculative(model: &mut Model, prompt: &[u32], count: usize) -> Result<Vec<u32>, Box<dyn Error>> {
    let depth = model.draft_depth();
    model.reset(0)?;
    let mut token = argmax(&model.prefill(0, prompt, 0)?);
    let prompt_draft = Instant::now();
    model.draft(0, token)?;
    model.synchronize()?;
    let draft_ms = prompt_draft.elapsed().as_secs_f64() * 1e3;
    let started = Instant::now();
    let mut spec = vec![token];
    let (mut steps, mut accepted_total) = (0, vec![0usize; depth + 1]);
    while spec.len() < count {
        let position = prompt.len() + spec.len() - 1;
        let (drafts, greedy) = model.verify(0, token, position)?;
        let accepted = drafts.iter().zip(&greedy).take_while(|(d, g)| d == g).count();
        spec.extend(&drafts[..accepted]);
        token = greedy[accepted];
        spec.push(token);
        if spec.len() < count {
            model.accept(0, position, &drafts, accepted, token, true)?;
        }
        steps += 1;
        accepted_total[accepted] += 1;
    }
    let time = started.elapsed().as_secs_f64();
    spec.truncate(count);
    println!(
        "  depth {depth}: prompt draft {draft_ms:.1} ms, {} decode tokens in {time:.2} s = {:.1} tok/s, {steps} steps of {:.2} ms, {:.2} tokens per \
         step, accepted drafts per step {accepted_total:?}",
        count - 1,
        (count - 1) as f64 / time,
        time * 1e3 / steps as f64,
        (count - 1) as f64 / steps as f64
    );
    Ok(spec)
}
