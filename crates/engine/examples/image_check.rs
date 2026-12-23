//! An image prompt on the device against the emulator (`nemochonk_ref.run --image IMAGE --dump DIR`): the vision
//! encoder's embedding rows against the emulator's `image_rows`, then the prompt's last logits against the
//! emulator's top logits, once with the emulator's rows and once with the device's.
//!
//! Usage: image_check MODEL_DIR DUMP_DIR IMAGE

use std::error::Error;
use std::path::PathBuf;

use checkpoint::{Checkpoint, Dtype};
use engine::{Model, image};
use half::bf16;
use tokenizer::Special;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: image_check MODEL_DIR DUMP_DIR IMAGE";
    let model_dir = PathBuf::from(args.get(1).ok_or(usage)?);
    let dump = Checkpoint::open(args.get(2).ok_or(usage)?)?;
    let pixels = image::load(&std::fs::read(args.get(3).ok_or(usage)?)?)?;
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };

    let tokens: Vec<u32> = dump.read::<i32>("tokens", Dtype::I32)?.iter().map(|&t| t as u32).collect();
    let golden_rows: Vec<bf16> = dump.read("image_rows", Dtype::BF16)?;
    let top_ids: Vec<i32> = dump.read("final.top_ids", Dtype::I32)?;
    let top_logits: Vec<f32> = dump.read("final.top_logits", Dtype::F32)?;
    let top = top_ids.len() / tokens.len();
    let (top_ids, top_logits) = (&top_ids[top_ids.len() - top..], &top_logits[top_logits.len() - top..]);
    let positions: Vec<usize> = (0..tokens.len()).filter(|&i| tokens[i] == Special::Img.id()).collect();
    println!("{} prompt tokens, {} image rows; emulator's next token {}", tokens.len(), positions.len(), top_ids[0]);

    let mut model = Model::load(&model_dir, 1, 16384, |_, _| {})?;
    let started = std::time::Instant::now();
    let rows = model.encode_image(&pixels)?;
    let first = started.elapsed().as_secs_f64();
    let started = std::time::Instant::now();
    let again = model.encode_image(&pixels)?;
    println!(
        "encoder: {} rows in {:.3} s (first call with recipes {first:.1} s), repeat {}",
        pixels.rows(),
        started.elapsed().as_secs_f64(),
        if rows == again { "bit-identical" } else { "DIFFERS" }
    );
    if rows.len() != golden_rows.len() {
        return Err(format!("{} row values, the emulator has {}", rows.len(), golden_rows.len()).into());
    }
    let err: f64 = rows.iter().zip(&golden_rows).map(|(a, b)| f64::from(a.to_f32() - b.to_f32()).powi(2)).sum();
    let norm: f64 = golden_rows.iter().map(|b| f64::from(b.to_f32()).powi(2)).sum();
    let equal = rows.iter().zip(&golden_rows).filter(|(a, b)| a == b).count();
    println!(
        "image rows vs emulator: {:.2}% bit-equal, relative RMS error {:.3e}",
        100.0 * equal as f64 / rows.len() as f64,
        (err / norm).sqrt()
    );

    let mut failed = rows != again;
    for (name, rows) in [("emulator rows", golden_rows), ("device rows", rows)] {
        model.reset(0)?;
        model.reserve(0, tokens.len() + 1)?;
        model.set_image_rows(0, positions.clone(), rows)?;
        let logits = model.forward(0, &tokens, 0)?;
        let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).expect("logits");
        let worst = top_ids.iter().zip(top_logits).map(|(&id, &want)| (logits[id as usize] - want).abs());
        let worst = worst.fold(0.0f32, f32::max);
        println!(
            "{name}: next token {best} ({}), logit {:.4} vs {:.4}; top-{top} logits max abs error {worst:.4}",
            if best == top_ids[0] as usize { "same as the emulator" } else { "DIFFERS" },
            logits[best],
            top_logits[0],
        );
        failed |= best != top_ids[0] as usize;
    }
    if failed {
        return Err("image_check: differences from the emulator".into());
    }
    Ok(())
}
