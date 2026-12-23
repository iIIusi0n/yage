//! Finds the first activation that depends on how a prompt is split into steps: runs the prompt as one step, then
//! as two (`split` tokens, then the rest at position `split`), each with every activation tapped, and compares the
//! second step's rows with the same rows of the single step, block by block.
//!
//! `split_check <model dir> [split]`

use std::error::Error;
use std::path::PathBuf;

use engine::Model;
use half::bf16;
use nemochonk::Mixer;
use tokenizer::Tekken;

mod common;

fn rows_bf16(bytes: &[u8], rows: usize) -> Vec<Vec<f32>> {
    let values: Vec<f32> = bytemuck::cast_slice::<u8, bf16>(bytes).iter().map(|v| v.to_f32()).collect();
    let width = values.len() / rows;
    values.chunks(width).map(<[f32]>::to_vec).collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().ok_or("usage: split_check <model dir> [split]")?);
    let tekken = Tekken::open(dir.join("tekken.json"))?;
    let prompt = common::question(&tekken, common::SHORT_QUESTION, Some("low"))?;
    let (n, split) = (prompt.len(), args.next().map_or(Ok(prompt.len() / 2), |s| s.parse())?);
    let mut model = Model::load(&dir, 1, engine::DEFAULT_MAX_CONTEXT, |_, _| {})?;
    let blocks = model.config().blocks.clone();

    let mut names = vec!["streams_in".to_string()];
    for b in &blocks {
        match b.mixer {
            Mixer::Gdp => names.extend([format!("block.{}.gdp.qkv", b.index), format!("block.{}.gdp.gates", b.index)]),
            Mixer::SparseMqa => names.extend([
                format!("block.{}.idx.list", b.index),
                format!("block.{}.idx.count", b.index),
                format!("block.{}.smqa.attn_out", b.index),
            ]),
        }
        names.push(format!("block.{}.mixer_out", b.index));
    }
    names.push("final.logits".into());
    model.reset(0)?;
    let whole = model.probe(&prompt, 0, &names)?;
    model.reset(0)?;
    model.probe(&prompt[..split], 0, &names[..1])?;
    let second = model.probe(&prompt[split..], split, &names)?;

    let mut reported = 0;
    for ((name, w), s) in names.iter().zip(&whole).zip(&second) {
        let line = if name.ends_with(".list") || name.ends_with(".count") {
            let (w, s): (&[i32], &[i32]) = (bytemuck::cast_slice(w), bytemuck::cast_slice(s));
            let (wr, sr) = (w.chunks(w.len() / n).skip(split), s.chunks(s.len() / (n - split)));
            let differ = wr.zip(sr).filter(|(a, b)| {
                let mut a = a.to_vec();
                let mut b = b.to_vec();
                a.sort_unstable();
                b.sort_unstable();
                a != b
            });
            let first: Vec<i32> = s.iter().take(8).copied().collect();
            format!(
                "{name:<28} rows differing (as sets) {} / {}; second step starts {first:?}",
                differ.count(),
                n - split
            )
        } else if name.ends_with(".gates") || name == "final.logits" {
            let (w, s): (&[f32], &[f32]) = (bytemuck::cast_slice(w), bytemuck::cast_slice(s));
            let wr = if name == "final.logits" { w } else { &w[split * w.len() / n..] };
            let sr = s;
            let max = wr.iter().zip(sr).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            format!("{name:<28} max |diff| {max:e}, non-finite {}", sr.iter().filter(|v| !v.is_finite()).count())
        } else {
            let (wr, sr) = (rows_bf16(w, n), rows_bf16(s, n - split));
            let mut max = 0f32;
            let mut nonfinite = 0;
            for (a, b) in wr[split..].iter().zip(&sr) {
                for (x, y) in a.iter().zip(b) {
                    nonfinite += usize::from(!y.is_finite());
                    max = max.max((x - y).abs() / x.abs().max(1.0));
                }
            }
            format!("{name:<28} max rel diff {max:e}, non-finite {nonfinite}")
        };
        let same = line.contains("diff 0e0") || line.contains("diff| 0e0") || line.contains("differing (as sets) 0 ");
        if !same || name.starts_with("final") {
            println!("{line}");
            reported += 1;
        }
    }
    println!("{reported} of {} tapped tensors listed (the rest are identical)", names.len());

    // Sequence state after the first part, tapped vs untapped recipes.
    let mut state = Vec::new();
    for b in &blocks {
        let parts: &[&str] = match b.mixer {
            Mixer::Gdp => &["gdp.conv_state", "gdp.state"],
            Mixer::SparseMqa => &["smqa.kv_cache", "smqa.kv_scales", "smqa.index_cache", "smqa.index_scales"],
        };
        state.extend(parts.iter().map(|p| format!("b{}.{p}", b.index)));
    }
    model.reset(0)?;
    model.probe(&prompt[..split], 0, &names[..1])?;
    let tapped_state: Vec<Vec<u8>> = state.iter().map(|n| model.read(n)).collect::<Result<_, _>>()?;
    model.reset(0)?;
    model.forward_whole(0, &prompt[..split], 0)?;
    let plain_state: Vec<Vec<u8>> = state.iter().map(|n| model.read(n)).collect::<Result<_, _>>()?;
    let mut clean = 0;
    for ((name, a), b) in state.iter().zip(&tapped_state).zip(&plain_state) {
        let differ: Vec<usize> = a.iter().zip(b).enumerate().filter(|(_, (x, y))| x != y).map(|(i, _)| i).collect();
        if differ.is_empty() {
            clean += 1;
        } else {
            println!(
                "state {name:<22} {} of {} bytes differ, first at byte {}, last at {}",
                differ.len(),
                a.len(),
                differ[0],
                differ[differ.len() - 1]
            );
        }
    }
    println!("{clean} of {} state tensors identical after the first part", state.len());

    // The same split with the untapped step recipes.
    let logits =
        |v: &[f32]| (v.iter().filter(|x| !x.is_finite()).count(), v.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let tapped: &[f32] = bytemuck::cast_slice(&whole[whole.len() - 1]);
    model.reset(0)?;
    let one = model.forward_whole(0, &prompt, 0)?;
    model.reset(0)?;
    model.forward_whole(0, &prompt[..split], 0)?;
    let two = model.forward_whole(0, &prompt[split..], split)?;
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    println!("untapped one step: (non-finite, max) {:?}, max |diff| vs tapped {}", logits(&one), diff(&one, tapped));
    println!("untapped two steps: (non-finite, max) {:?}, max |diff| vs tapped {}", logits(&two), diff(&two, tapped));
    Ok(())
}
