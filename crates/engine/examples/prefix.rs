//! Checks what the prefix cache rests on: a sequence given the cache rows and the recurrent state of a prompt's
//! first tokens ([`Model::upload_rows`], [`Model::resume`]) goes on exactly as the one that ran them, and times the
//! transfers. Each case runs a prompt in two parts, then twice more after another prompt has overwritten the
//! sequence: in two parts again, with the first part restored from host memory, and with it read from the cache
//! pages it was left in ([`Model::lend`]). The logits and the greedy tokens must be the same each time.
//!
//! `prefix <model dir> [cases, e.g. 24576+4096,20000+3000]`
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use engine::{Model, Snapshot};
use nemochonk::forward::PAGE_ROWS;
use tokenizer::{Special, Tekken};

mod common;
use common::argmax;

/// Positions per transfer: within one cache page.
const BLOCK: usize = 4096;

/// The logits after `tokens[first..]` run from position `first`, then the drafts and the target's greedy tokens of
/// one speculative step.
fn finish(model: &mut Model, tokens: &[u32], first: usize) -> engine::Result<(Vec<f32>, Vec<u32>, Vec<u32>)> {
    let logits = model.prefill(0, &tokens[first..], first)?;
    let next = argmax(&logits);
    model.draft(0, next)?;
    let (drafts, greedy) = model.verify(0, next, tokens.len())?;
    Ok((logits, drafts, greedy))
}

fn case(model: &mut Model, tokens: &[u32], prefix: usize) -> Result<bool, Box<dyn Error>> {
    let each = model.row_bytes();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let other: Vec<u32> = tokens.iter().rev().copied().collect();

    // The prompt in two parts, keeping what the first leaves.
    model.reset(0)?;
    model.prefill(0, &tokens[..prefix], 0)?;
    let started = Instant::now();
    let snapshot: Snapshot = model.snapshot(0, true)?;
    let snapshot_ms = ms(started);
    model.catch_up(0, tokens[prefix])?;
    let started = Instant::now();
    let mut blocks = Vec::new();
    for first in (0..prefix).step_by(BLOCK) {
        let rows = first..prefix.min(first + BLOCK);
        let mut block = vec![0u8; model.rows_bytes(rows.len())];
        model.download_rows(0, rows, &mut block)?;
        blocks.push(block);
    }
    let download_ms = ms(started);
    let first = finish(model, tokens, prefix)?;

    // The same again after another prompt has run over the same rows and state: what is left of that prompt past
    // the sequence's position must not matter.
    model.reset(0)?;
    model.prefill(0, &other, 0)?;
    model.reset(0)?;
    model.prefill(0, &tokens[..prefix], 0)?;
    model.catch_up(0, tokens[prefix])?;
    let second = finish(model, tokens, prefix)?;

    // The first part from host memory, again after the other prompt.
    model.reset(0)?;
    model.prefill(0, &other, 0)?;
    model.reset(0)?;
    model.reserve(0, prefix)?;
    let started = Instant::now();
    for (i, block) in blocks.iter().enumerate() {
        model.upload_rows(0, i * BLOCK, block, block.len() / each)?;
    }
    model.synchronize()?;
    let upload_ms = ms(started);
    let started = Instant::now();
    model.resume(0, &snapshot)?;
    model.catch_up(0, tokens[prefix])?;
    model.synchronize()?;
    let resume_ms = ms(started);
    let restored = finish(model, tokens, prefix)?;

    // The first part read where that run left it, as a prompt resumes an entry still on the device: its pages are
    // taken from the sequence and, after the other prompt, those before the last row's are lent back to it and
    // that page's rows copied.
    let held = model.take_pages(0)?;
    model.reset(0)?;
    model.prefill(0, &other, 0)?;
    model.reset(0)?;
    let lent = (prefix - 1) / PAGE_ROWS;
    let started = Instant::now();
    model.lend(0, &held[..lent])?;
    model.reserve(0, prefix)?;
    for first in (lent * PAGE_ROWS..prefix).step_by(BLOCK) {
        let rows = BLOCK.min(prefix - first);
        let mut block = vec![0u8; model.rows_bytes(rows)];
        model.download_page(held[first / PAGE_ROWS], first..first + rows, &mut block)?;
        model.upload_rows(0, first, &block, rows)?;
    }
    model.resume(0, &snapshot)?;
    model.catch_up(0, tokens[prefix])?;
    model.synchronize()?;
    let lend_ms = ms(started);
    let on_device = finish(model, tokens, prefix)?;
    model.reset(0)?;
    model.return_pages(held);

    let megabytes = (prefix * each) as f64 / 1e6;
    println!(
        "{prefix}+{}: snapshot {:.1} MB in {snapshot_ms:.1} ms; rows {megabytes:.0} MB down in {download_ms:.0} ms \
         ({:.0} MB/s), up in {upload_ms:.0} ms ({:.0} MB/s); resume {resume_ms:.1} ms",
        tokens.len() - prefix,
        snapshot.bytes() as f64 / 1e6,
        megabytes / download_ms * 1e3,
        megabytes / upload_ms * 1e3,
    );
    let compare = |name: &str, a: &(Vec<f32>, Vec<u32>, Vec<u32>), b: &(Vec<f32>, Vec<u32>, Vec<u32>)| {
        let differ = a.0.iter().zip(&b.0).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let worst = a.0.iter().zip(&b.0).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let same = differ == 0 && a.2 == b.2;
        println!(
            "  {name}: {differ} of {} logits differ (largest {worst:.3e}), greedy {:?} / {:?}, drafts {:?} / {:?}: {}",
            a.0.len(),
            a.2,
            b.2,
            a.1,
            b.1,
            if same { "same" } else { "DIFFERENT" }
        );
        same
    };
    println!(
        "  on the device: {lent} pages lent, {} rows copied, resumed in {lend_ms:.1} ms",
        prefix - lent * PAGE_ROWS
    );
    let repeats = compare("run again", &first, &second);
    let restored = compare("restored", &second, &restored);
    Ok(compare("on the device", &second, &on_device) && restored && repeats)
}

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().ok_or("usage: prefix <model dir> [cases, e.g. 24576+4096,20000+3000]")?);
    let cases = args.next().unwrap_or_else(|| "24576+4096,20000+3000".into());
    let cases: Vec<(usize, usize)> = cases
        .split(',')
        .map(|c| {
            let (prefix, rest) = c.split_once('+').ok_or("a case is PREFIX+REST")?;
            Ok::<_, Box<dyn Error>>((prefix.parse()?, rest.parse()?))
        })
        .collect::<Result<_, _>>()?;
    let longest = cases.iter().map(|&(prefix, rest)| prefix + rest).max().ok_or("no cases")?;
    let tekken = Tekken::open(dir.join("tekken.json"))?;
    let mut tokens = vec![Special::Bos.id()];
    for line in 0.. {
        if tokens.len() >= longest {
            break;
        }
        let text = format!("Entry {line}: the value recorded at step {} was {}.\n", line * 7 % 113, line * 31 % 1009);
        tekken.encode_into(&text, &mut tokens)?;
    }
    let mut model = Model::load(&dir, 1, engine::DEFAULT_MAX_CONTEXT, |_, _| {})?;
    let mut failed = false;
    for (prefix, rest) in cases {
        failed |= !case(&mut model, &tokens[..prefix + rest], prefix)?;
    }
    if failed {
        return Err("a restored sequence did not go on as the original".into());
    }
    Ok(())
}
