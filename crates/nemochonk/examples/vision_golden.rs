//! Compares the vision path with the reference's golden dumps (`python -m nemochonk_ref.vision`): the pixels of
//! `DIR/image.png` after [`nemochonk::image::load`] against the dump's `pixels`, then (unless `--pixels`) the RoPE
//! angles and the device encoder against a dump of every layer: each layer and the projector run from the dump's
//! input to it, then the whole encoder from the pixels (where rounding differences grow with depth, as they do
//! between two summation orders of the reference).
//!
//! `cargo run --release -p nemochonk --example vision_golden -- [--pixels] <golden dir>...` with `YAGE_MODEL` set.
mod common;

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use checkpoint::{Checkpoint, Dtype};
use half::bf16;
use hpu::{Device, DeviceBuffer, Stream};
use nemochonk::image::{self, MERGE, Pixels};
use nemochonk::{Config, Vision, vision};

/// Equal fraction, largest absolute difference and relative RMS error of `got` against `want`.
fn compare(got: &[f32], want: &[f32]) -> (f64, f32, f64) {
    let equal = got.iter().zip(want).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
    let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let rms = common::rel_rms(got.iter().copied(), want.iter().copied());
    (equal as f64 / got.len().max(1) as f64, worst, rms)
}

/// A run of the encoder against a dump: the embedding rows, the worst layer's relative RMS error, report lines.
type Run = (Vec<bf16>, f64, Vec<String>);

/// Rows of a reference tensor `[patches, width]` (patches row-major) in the encoder's patch order.
fn reorder(reference: &[f32], width: usize, pixels: &Pixels) -> Vec<f32> {
    let cols = pixels.ncols * MERGE;
    vision::patch_order(pixels.ncols, pixels.nrows)
        .into_iter()
        .flat_map(|(row, col)| reference[(row * cols + col) * width..][..width].iter().copied())
        .collect()
}

fn pixels_of(dir: &str, dump: &Checkpoint) -> Result<(Pixels, bool), Box<dyn Error>> {
    let pixels = image::load(&std::fs::read(Path::new(dir).join("image.png"))?)?;
    let want = dump.read::<f32>("pixels", Dtype::F32)?;
    let shape = &dump.info("pixels")?.shape;
    if shape[..] != [3, pixels.height() as u64, pixels.width() as u64] {
        return Err(format!("{dir}: pixels {shape:?}, ours [3, {}, {}]", pixels.height(), pixels.width()).into());
    }
    let same_tokens = dump.read::<i32>("tokens", Dtype::I32)?.iter().map(|&t| t as u32).eq(pixels.tokens());
    let differ = pixels.data.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let worst = pixels.data.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!(
        "{dir}: grid {} x {}, tokens {}, pixels: {differ} of {} differ (max abs {worst:.3e})",
        pixels.ncols,
        pixels.nrows,
        if same_tokens { "same" } else { "DIFFER" },
        want.len()
    );
    Ok((pixels, differ == 0 && same_tokens))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut dirs: Vec<String> = std::env::args().skip(1).collect();
    let pixels_only = dirs.first().is_some_and(|a| a == "--pixels");
    if pixels_only {
        dirs.remove(0);
    }
    if dirs.is_empty() {
        return Err("usage: vision_golden [--pixels] <golden dir>...".into());
    }
    let mut failed = false;
    if pixels_only {
        for dir in &dirs {
            failed |= !pixels_of(dir, &Checkpoint::open(dir)?)?.1;
        }
        return if failed { Err("vision_golden: differences from the reference".into()) } else { Ok(()) };
    }

    // SAFETY: no other threads yet.
    unsafe { yage_kernels::register()? };
    let model = common::model_dir()?;
    let cfg = Config::load(&model)?;
    let ckpt = Checkpoint::open(&model)?;
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    let mut transfer = common::transfer(&device)?;
    let started = Instant::now();
    let mut encoder = Vision::load(&cfg, &ckpt, &mut transfer, &stream)?;
    println!(
        "vision weights and activations: {:.2} GB in {:.1} s",
        encoder.bytes() as f64 / 1e9,
        started.elapsed().as_secs_f64()
    );
    let theta = cfg.vision.ok_or("no vision encoder")?.rope_theta;

    for dir in &dirs {
        let dump = Checkpoint::open(dir)?;
        let (pixels, same) = pixels_of(dir, &dump)?;
        failed |= !same;
        let mut compile = 0.0;
        encoder.prepare(pixels.patches(), |_, seconds| compile += seconds)?;
        if compile > 1.0 {
            println!("  recipes for {} patches: {compile:.1} s", vision::bucket(pixels.patches())?);
        }
        let workspace = DeviceBuffer::new(&device, encoder.workspace_bytes().max(128))?;
        let golden = |name: &str| common::golden(&dump, name);
        if let (Some(cos), Some(sin)) = (golden("rope_cos"), golden("rope_sin")) {
            let (ours_cos, ours_sin) = vision::angles(pixels.ncols, pixels.nrows, theta);
            let (c, s) =
                (compare(&ours_cos, &reorder(&cos, 64, &pixels)), compare(&ours_sin, &reorder(&sin, 64, &pixels)));
            println!(
                "  rope: cos {:.3}% equal (max abs {:.1e}), sin {:.3}% equal (max abs {:.1e})",
                c.0 * 100.0,
                c.1,
                s.0 * 100.0,
                s.1
            );
        }
        let layers = cfg.vision.ok_or("no vision encoder")?.layers;
        let full = golden(&format!("layer.{}", layers - 1)).is_some();
        // Free: every layer from the device's own input. Teacher: every layer from the dump's input.
        let mut run = |teacher: bool| -> Result<Run, Box<dyn Error>> {
            let (mut worst_layer, mut lines) = (0.0f64, Vec::new());
            let mut tap = |name: &str, x: &mut [bf16]| {
                let Some(want) = golden(name) else { return false };
                let want = reorder(&want, x.len() / pixels.patches(), &pixels);
                let got: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
                let (equal, worst, rms) = compare(&got, &want);
                worst_layer = worst_layer.max(rms);
                if ["ln_pre", "layer.0", "layer.14", "layer.29"].contains(&name) {
                    lines
                        .push(format!("{name:9} {:7.3}% equal  max abs {worst:.3e}  rel rms {rms:.3e}", equal * 100.0));
                }
                for (x, want) in x.iter_mut().zip(&want).filter(|_| teacher) {
                    *x = bf16::from_f32(*want);
                }
                teacher
            };
            let embeds = encoder.encode(&stream, &mut transfer, Some(&workspace), &pixels, Some(&mut tap))?;
            Ok((embeds, worst_layer, lines))
        };
        let score = |embeds: &[bf16]| {
            let got: Vec<f32> = embeds.iter().map(|v| v.to_f32()).collect();
            golden("embeds").filter(|_| full).map(|want| compare(&got, &want))
        };
        if full {
            let (embeds, worst_layer, _) = run(true)?;
            let (equal, worst, rms) = score(&embeds).ok_or("the dump has no embeds")?;
            println!("  one layer at a time from the dump: worst layer rel rms {worst_layer:.3e}");
            println!("  projector from the dump: {:.3}% equal  max abs {worst:.3e}  rel rms {rms:.3e}", equal * 100.0);
            failed |= worst_layer > 5e-3 || rms > 5e-3;
            let (embeds, _, lines) = run(false)?;
            for line in lines {
                println!("  {line}");
            }
            let (equal, worst, rms) = score(&embeds).ok_or("the dump has no embeds")?;
            println!("  embeds    {:7.3}% equal  max abs {worst:.3e}  rel rms {rms:.3e}", equal * 100.0);
        }
        let started = Instant::now();
        let embeds = encoder.encode(&stream, &mut transfer, Some(&workspace), &pixels, None)?;
        let seconds = started.elapsed().as_secs_f64();
        let again = encoder.encode(&stream, &mut transfer, Some(&workspace), &pixels, None)?;
        let same_bits = embeds == again;
        let finite = embeds.iter().all(|v| v.to_f32().is_finite());
        println!(
            "  encode {} patches in {seconds:.3} s; repeat {}{}",
            pixels.patches(),
            if same_bits { "bit-identical" } else { "DIFFERS" },
            if finite { "" } else { "; NOT FINITE" }
        );
        failed |= !same_bits || !finite;
    }
    if failed {
        return Err("vision_golden: differences from the reference".into());
    }
    Ok(())
}
