//! Batched decoding check and speed. Sequences decoded together must give the same logits and tokens as each alone
//! (every kernel treats a sequence's tokens as its own rows): four prompts of different lengths decode greedily in
//! one batch (padded to a power of two), one joining late and each stopping at a different count, with the MTP layer
//! following every step; the last one left continues speculatively. Then the device time of a decode step and of
//! the MTP pass after it, by batch size.
//!
//! `batch <model dir> [tokens] [sequences]`

use std::error::Error;
use std::path::PathBuf;

use engine::{Entry, Model};
use tokenizer::Tekken;

mod common;
use common::{QUESTIONS, argmax};

/// The step at which the last sequence joins the others.
const JOIN: usize = 6;

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(args.first().ok_or("usage: batch <model dir> [tokens] [sequences]")?);
    let count: usize = args.get(1).map_or(Ok(48), |s| s.parse())?;
    let sequences: usize = args.get(2).map_or(Ok(16), |s| s.parse())?;
    let tekken = Tekken::open(dir.join("tekken.json"))?;
    let mut model = Model::load(&dir, sequences.max(4), engine::DEFAULT_MAX_CONTEXT, |_, _| {})?;
    let prompts: Vec<Vec<u32>> =
        QUESTIONS.iter().map(|q| common::question(&tekken, q, None)).collect::<Result<_, _>>()?;
    // Sequence i stops after `counts[i]` tokens; the last joins at step JOIN.
    let counts: Vec<usize> = (0..prompts.len()).map(|i| count - 8 * i.min(count / 16)).collect();

    // Each alone, one token per step: the tokens, and the logits of the first two.
    let mut alone = Vec::new();
    for (prompt, &n) in prompts.iter().zip(&counts) {
        model.reset(0)?;
        let first = model.forward(0, prompt, 0)?;
        let mut tokens = vec![argmax(&first)];
        let second = model.forward(0, &[tokens[0]], prompt.len())?;
        tokens.push(argmax(&second));
        while tokens.len() < n {
            let logits = model.forward(0, &[*tokens.last().unwrap()], prompt.len() + tokens.len() - 1)?;
            tokens.push(argmax(&logits));
        }
        println!("alone, {} prompt tokens: {:?}", prompt.len(), tekken.decode(&tokens[..n.min(24)], |_| true));
        alone.push((tokens, first, second));
    }

    // Together. Sequence s holds prompt s; `tokens[s]` its generated tokens, the last one not yet run.
    let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); prompts.len()];
    let mut logit_diffs = 0usize;
    // Prefill sequence `s` and take its first token; returns how many logits differ from alone.
    let start = |model: &mut Model, s: usize, tokens: &mut Vec<Vec<u32>>| -> Result<usize, Box<dyn Error>> {
        model.reset(s)?;
        let logits = model.prefill(s, &prompts[s], 0)?;
        tokens[s].push(argmax(&logits));
        model.catch_up(s, tokens[s][0])?;
        Ok(logits.iter().zip(&alone[s].1).filter(|(a, b)| a.to_bits() != b.to_bits()).count())
    };
    let last = prompts.len() - 1;
    for s in 0..last {
        logit_diffs += start(&mut model, s, &mut tokens)?;
    }
    let mut step = 0;
    let mut batch_sizes = Vec::new();
    loop {
        if step == JOIN {
            logit_diffs += start(&mut model, last, &mut tokens)?;
        }
        let active: Vec<usize> =
            (0..prompts.len()).filter(|&s| !tokens[s].is_empty() && tokens[s].len() < counts[s]).collect();
        if active.len() <= 1 && step >= JOIN {
            break;
        }
        let batch: Vec<Entry> = active
            .iter()
            .map(|&s| Entry {
                seq: s,
                token: *tokens[s].last().unwrap(),
                position: prompts[s].len() + tokens[s].len() - 1,
            })
            .collect();
        let greedy = model.decode(&batch)?;
        for (i, &s) in active.iter().enumerate() {
            if tokens[s].len() == 1 {
                let logits = model.logits(i)?;
                logit_diffs += logits.iter().zip(&alone[s].2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            }
            tokens[s].push(greedy[i]);
        }
        batch_sizes.push(active.len());
        let alive: Vec<usize> = active.iter().copied().filter(|&s| tokens[s].len() < counts[s]).collect();
        match alive.as_slice() {
            [s] if step >= JOIN => model.draft(*s, *tokens[*s].last().unwrap())?,
            _ => model.follow(&active.iter().map(|&s| *tokens[s].last().unwrap()).collect::<Vec<_>>())?,
        }
        step += 1;
    }
    // The last one left continues speculatively.
    let mut speculated = 0;
    if let Some(s) = (0..prompts.len()).find(|&s| tokens[s].len() < counts[s]) {
        while tokens[s].len() < counts[s] {
            let position = prompts[s].len() + tokens[s].len() - 1;
            let token = *tokens[s].last().unwrap();
            if !model.has_drafts(s) {
                model.draft(s, token)?;
            }
            let (drafts, greedy) = model.verify(s, token, position)?;
            let accepted = drafts.iter().zip(&greedy).take_while(|(d, g)| d == g).count();
            tokens[s].extend(&drafts[..accepted]);
            tokens[s].push(greedy[accepted]);
            speculated += accepted + 1;
            model.accept(s, position, &drafts, accepted, greedy[accepted], true)?;
        }
    }
    println!("batch sizes by step: {batch_sizes:?}; {speculated} tokens after them speculative");
    let mut same = true;
    for (s, (want, _, _)) in alone.iter().enumerate() {
        let got = &tokens[s][..counts[s]];
        let agree = got.iter().zip(want).take_while(|(a, b)| a == b).count();
        if agree < counts[s] {
            same = false;
            println!(
                "sequence {s}: differs from token {agree}: {:?}",
                tekken.decode(&got[..counts[s].min(24)], |_| true)
            );
        }
    }
    println!("logits that differ from alone (prompt and first decode step): {logit_diffs}");
    println!("same tokens: {}", if same && logit_diffs == 0 { "yes" } else { "NO" });

    // Device time by batch size, every sequence at position 1024 (bucket 4K).
    let mut b = 1;
    while b <= model.sequences() {
        let batch: Vec<Entry> = (0..b).map(|s| Entry { seq: s, token: 1000, position: 1024 }).collect();
        let step = model.time_decode(&batch, 10, false)?;
        let follow = if model.draft_depth() > 0 { model.time_decode(&batch, 10, true)? } else { 0.0 };
        println!(
            "batch {b:>2}: decode step {step:.2} ms, MTP follow {follow:.2} ms: {:.0} tok/s",
            b as f64 * 1e3 / (step + follow)
        );
        b *= 2;
    }
    if !(same && logit_diffs == 0) {
        return Err("batched decoding differs from decoding alone".into());
    }
    Ok(())
}
