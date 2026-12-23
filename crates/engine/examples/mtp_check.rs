//! The MTP layer on the device against the emulator (`nemochonk_ref.run --mtp --dump DIR`): the prompt runs as one
//! prefill, the emulator's own `final.hidden` replaces the device's, and one draft pass over every row is compared
//! with the emulator's `mtp.out`. Isolates the layer from the target's rounding differences.
//!
//! Usage: mtp_check MODEL_DIR DUMP_DIR

use std::error::Error;
use std::path::PathBuf;

use checkpoint::{Checkpoint, Dtype};
use engine::Model;
use half::bf16;
use nemochonk::forward::VERIFY_ID_STRIDE;
use yage_kernels::sample::argmax_reference as argmax;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = PathBuf::from(args.get(1).ok_or("usage: mtp_check MODEL_DIR DUMP_DIR")?);
    let dump = Checkpoint::open(args.get(2).ok_or("dump dir")?)?;
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };

    let tokens: Vec<u32> = dump.read::<i32>("tokens", Dtype::I32)?.iter().map(|&t| t as u32).collect();
    let next: Vec<u32> = dump.read::<i32>("mtp.next", Dtype::I32)?.iter().map(|&t| t as u32).collect();
    let hidden: Vec<bf16> = dump.read("final.hidden", Dtype::BF16)?;
    let want: Vec<bf16> = dump.read("mtp.out", Dtype::BF16)?;
    let drafts: Vec<i32> = dump.read("mtp.draft_ids", Dtype::I32)?;
    let rows = tokens.len();
    let dim = hidden.len() / rows;
    println!("{rows} rows, dim {dim}");

    let mut model = Model::load(&model_dir, 1, engine::DEFAULT_MAX_CONTEXT, |_, _| {})?;
    if !engine::CHUNKS.contains(&rows) {
        return Err("mtp_check needs a prompt that fits one exact engine chunk".into());
    }
    model.reset(0)?;
    let logits = model.prefill(0, &tokens, 0)?;
    let greedy = argmax(&logits);
    println!("target greedy after the prompt {greedy}, emulator {}", next[rows - 1]);
    model.write("final.hidden", bytemuck::cast_slice(&hidden))?;
    model.draft_every_row(0, next[rows - 1])?;
    let got: Vec<bf16> = bytemuck::cast_slice(&model.read("mtp.out")?[..rows * dim * 2]).to_vec();

    let mut worst = (0.0f64, 0);
    for row in 0..rows {
        let (g, w) = (&got[row * dim..(row + 1) * dim], &want[row * dim..(row + 1) * dim]);
        let (mut diff, mut norm, mut differ) = (0.0f64, 0.0f64, 0);
        for (a, b) in g.iter().zip(w) {
            let (a, b) = (f64::from(a.to_f32()), f64::from(b.to_f32()));
            diff += (a - b) * (a - b);
            norm += b * b;
            differ += usize::from(a != b);
        }
        let rel = (diff / norm.max(1e-30)).sqrt();
        if !rel.is_finite() {
            return Err(format!("nonfinite MTP output at row {row}").into());
        }
        if rel > worst.0 {
            worst = (rel, row);
        }
        if row < 4 || row + 2 > rows || rel > 0.02 {
            println!("row {row:3}: relative error {rel:.2e}, {differ} of {dim} differ");
        }
    }
    println!("worst row {}: relative error {:.2e}", worst.1, worst.0);
    // The first draft is in row 1 of `verify.ids`.
    let row = 4 * VERIFY_ID_STRIDE;
    let draft = u32::from_le_bytes(model.read("verify.ids")?[row..row + 4].try_into()?);
    println!("last-row draft: device {draft}, emulator {}", drafts[rows - 1]);
    Ok(())
}
