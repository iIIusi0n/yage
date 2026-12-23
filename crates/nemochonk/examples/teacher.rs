//! Teacher-forced comparison of the whole model with an emulator dump: the dump's prompt through every block and the
//! output head as one graph, then per position the top-1 token against the emulator's and the logit error on the
//! emulator's top 16.
//!
//! `cargo run --release -p nemochonk --example teacher -- <golden dir>... [--reps N] [--contexts 64,1024,...] [--windows 512,1024,...] [--tokens 1,2599,...] [--streams] [--exact-selection]`
//!
//! Several dumps share one weight load; the caches are sized for the longest prompt.
//! Each dump uses its own context rounded to 64. Use `--contexts 64,1024,4096` to compare graph shapes
//! with the same inputs. `--windows` gives the prompt in equal-sized chunks at fixed context, one evaluation per
//! listed size that divides the prompt's length; a prompt none of them divides, or without the option, is one chunk.
//! With `--reps N`, compare every logit bitwise across repeats outside the timed launches.
//! `--tokens` replaces the first dump's prompt.
//!
//! `--streams` also reads back every block's output streams and compares them with the dump's `block.<i>.streams`:
//! how the difference grows through the model.
//!
//! `--exact-selection` repeats every evaluation with the indexer's keys ranked by FP32 scores
//! ([`Forward::exact_selection`]). Every evaluation after a prompt's first is also compared with the first: the
//! positions whose top-1 changed, the logit differences and the paired NLL difference, over the whole prompt and
//! over the positions past the first cache page.
//!
//! The dump needs `tokens` (or `--tokens`). With `final.top_ids`, `final.top_logits` and `final.logsumexp`, or the
//! full `final.logits` (`nemochonk_ref.run --dump`), the logits are compared with the emulator's; without them only
//! the NLL and the comparisons between evaluations are reported.
mod common;

use std::collections::HashMap;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use checkpoint::{Checkpoint, Dtype};
use half::bf16;
use hpu::{Device, DeviceBuffer, Graph, Recipe, Stream, Transfer};
use nemochonk::forward::{CONTEXT_STEP, MAX_CONTEXT, PAGE_ROWS, STATE_SLOTS, pages};
use nemochonk::{
    Config, Forward, Logits, Pool, Resident, StepShape, Taps, load_blocks, load_caches, load_head, reset_sequence,
};
use yage_kernels::sample::argmax_reference as argmax;
use yage_kernels::wide;

const TOP: usize = 16;

fn logsumexp(row: &[f32]) -> f64 {
    let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    f64::from(max) + row.iter().map(|&v| f64::from(v - max).exp()).sum::<f64>().ln()
}

/// The `q` quantile of `values` (sorted in place).
fn quantile(values: &mut [f64], q: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * q).round() as usize]
}

/// The emulator's top-16 ids and logits and its logsumexp, per position.
struct GoldenTop {
    ids: Vec<i32>,
    logits: Vec<f32>,
    logsumexp: Vec<f32>,
}

fn golden_top(dump: &Checkpoint) -> Result<Option<GoldenTop>, Box<dyn Error>> {
    if dump.contains("final.top_ids") {
        return Ok(Some(GoldenTop {
            ids: dump.read("final.top_ids", Dtype::I32)?,
            logits: dump.read("final.top_logits", Dtype::F32)?,
            logsumexp: dump.read("final.logsumexp", Dtype::F32)?,
        }));
    }
    if !dump.contains("final.logits") {
        return Ok(None);
    }
    let vocab = dump.info("final.logits")?.shape[1] as usize;
    let logits: Vec<f32> = dump.read("final.logits", Dtype::F32)?;
    let (mut ids, mut values, mut lse) = (Vec::new(), Vec::new(), Vec::new());
    for row in logits.chunks(vocab) {
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        ids.extend(order[..TOP].iter().map(|&i| i as i32));
        values.extend(order[..TOP].iter().map(|&i| row[i]));
        lse.push(logsumexp(row) as f32);
    }
    Ok(Some(GoldenTop { ids, logits: values, logsumexp: lse }))
}

/// What an evaluation keeps for the comparison with the others of its prompt.
struct Outcome {
    label: String,
    /// Per position: the top-1 token, the NLL of the next prompt token (none for the last position) and the logits
    /// of the 16 tokens of `ids`.
    best: Vec<usize>,
    nll: Vec<f64>,
    top: Vec<f32>,
    /// Per position, the 16 tokens whose logits are compared: the emulator's largest, or else the first
    /// evaluation's.
    ids: Vec<i32>,
    /// With `--exact-selection`: per position, the cache rows the first sparse block selected, in ascending order.
    /// The blocks before it select nothing, so two evaluations give it the same input.
    selected: Vec<Vec<i32>>,
}

/// How the first sparse block's selections of `other` differ from `first`'s over the positions from `from`.
fn compare_selections(first: &Outcome, other: &Outcome, from: usize) {
    let mut missing: Vec<f64> = first.selected[from..]
        .iter()
        .zip(&other.selected[from..])
        .map(|(a, b)| a.iter().filter(|row| b.binary_search(row).is_err()).count() as f64)
        .collect();
    if missing.is_empty() {
        return;
    }
    let (n, changed) = (missing.len(), missing.iter().filter(|&&m| m > 0.).count());
    println!(
        "  positions {from}..{}: first sparse block selects other rows at {changed} positions; rows replaced per \
         position: mean {:.2}, median {:.0}, p99 {:.0}, max {:.0}",
        from + n,
        missing.iter().sum::<f64>() / n as f64,
        quantile(&mut missing, 0.5),
        quantile(&mut missing, 0.99),
        quantile(&mut missing, 1.0)
    );
}

/// The differences of `other` from `first` over the positions from `from`.
fn compare(first: &Outcome, other: &Outcome, from: usize) {
    let t = first.best.len();
    let changed = (from..t).filter(|&i| first.best[i] != other.best[i]).count();
    let mut diff: Vec<f64> = (from..t)
        .map(|i| {
            let (a, b) = (&first.top[i * TOP..][..TOP], &other.top[i * TOP..][..TOP]);
            a.iter().zip(b).fold(0f64, |m, (x, y)| m.max(f64::from((x - y).abs())))
        })
        .collect();
    let n = first.nll.len().saturating_sub(from).max(1) as f64;
    let mean = |o: &Outcome| o.nll[from.min(o.nll.len())..].iter().sum::<f64>() / n;
    let delta: Vec<f64> = first.nll.iter().zip(&other.nll).skip(from).map(|(a, b)| b - a).collect();
    let mean_delta = delta.iter().sum::<f64>() / n;
    let deviation = (delta.iter().map(|d| (d - mean_delta).powi(2)).sum::<f64>() / (n - 1.).max(1.)).sqrt();
    println!(
        "  positions {from}..{t}: top-1 differs at {changed}; logit difference median {:.4}, p90 {:.4}, p99 {:.4}, \
         max {:.4}; NLL {:.4} against {:.4}, difference {:+.5} (standard error {:.5})",
        quantile(&mut diff, 0.5),
        quantile(&mut diff, 0.9),
        quantile(&mut diff, 0.99),
        quantile(&mut diff, 1.0),
        mean(other),
        mean(first),
        mean_delta,
        deviation / n.sqrt()
    );
}

struct Options {
    dumps: Vec<PathBuf>,
    reps: u32,
    contexts: Vec<usize>,
    windows: Vec<usize>,
    tokens: Option<Vec<i32>>,
    streams: bool,
    exact_selection: bool,
}

fn options() -> Result<Options, Box<dyn Error>> {
    let mut options = Options {
        dumps: Vec::new(),
        reps: 1,
        contexts: Vec::new(),
        windows: Vec::new(),
        tokens: None,
        streams: false,
        exact_selection: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--reps" => options.reps = args.next().ok_or("--reps needs a count")?.parse()?,
            "--contexts" => {
                let list = args.next().ok_or("--contexts needs a list")?;
                options.contexts = list.split(',').map(str::parse).collect::<Result<_, _>>()?;
            }
            "--windows" => {
                let list = args.next().ok_or("--windows needs a list")?;
                options.windows = list.split(',').map(str::parse).collect::<Result<_, _>>()?;
            }
            "--tokens" => {
                let list = args.next().ok_or("--tokens needs a list")?;
                options.tokens = Some(list.split(',').map(str::parse).collect::<Result<_, _>>()?);
            }
            "--streams" => options.streams = true,
            "--exact-selection" => options.exact_selection = true,
            _ => options.dumps.push(PathBuf::from(arg)),
        }
    }
    if options.reps == 0 || options.windows.contains(&0) {
        return Err("repetitions and windows must be positive".into());
    }
    if options.streams && !options.windows.is_empty() {
        return Err("--streams needs the whole prompt in one window".into());
    }
    if options.dumps.is_empty() {
        return Err(
            "usage: teacher <golden dir>... [--reps N] [--contexts 64,1024,...] [--windows 512,1024,...] [--tokens 1,2599,...] [--streams] [--exact-selection]"
                .into(),
        );
    }
    Ok(options)
}

/// The loaded model and the device objects every evaluation uses.
struct Session {
    cfg: Config,
    device: Device,
    stream: Stream,
    transfer: Transfer,
    resident: Resident,
    pool: Pool,
}

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let options = options()?;
    let model = common::model_dir()?;
    let cfg = Config::load(&model)?;
    let ckpt = Checkpoint::open(&model)?;
    let mut prompts = Vec::new();
    for (i, dir) in options.dumps.iter().enumerate() {
        let dump = Checkpoint::open(dir)?;
        let tokens = match &options.tokens {
            Some(list) if i == 0 => list.clone(),
            _ => dump.read("tokens", Dtype::I32)?,
        };
        prompts.push((dir.clone(), dump, tokens));
    }
    let longest = prompts.iter().map(|(_, _, tokens)| tokens.len()).max().unwrap_or(1);
    if options.contexts.iter().any(|&c| c < longest || c % CONTEXT_STEP != 0 || c > MAX_CONTEXT) {
        return Err("--contexts needs multiples of 64 that fit every prompt and the model".into());
    }
    let max_context = options.contexts.iter().copied().max().unwrap_or(longest);
    let pool = Pool { slots: 1, pages: pages(max_context) };

    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    let mut transfer = common::transfer(&device)?;
    let mut resident = Resident::new();
    let started = Instant::now();
    for b in 0..cfg.blocks.len() {
        load_blocks(&cfg, &ckpt, b..b + 1, pool, &mut transfer, &stream, &mut resident)?;
        load_caches(&cfg, b..b + 1, pool, &stream, &mut resident)?;
        print!(
            "\rloaded block {b:2} ({:.1} GB, {:.0} s)",
            resident.bytes() as f64 / 1e9,
            started.elapsed().as_secs_f64()
        );
        std::io::Write::flush(&mut std::io::stdout())?;
    }
    load_head(&ckpt, &mut transfer, &stream, &mut resident)?;
    println!("\nweights {:.1} GB in {:.0} s", resident.bytes() as f64 / 1e9, started.elapsed().as_secs_f64());

    let mut session = Session { cfg, device, stream, transfer, resident, pool };
    for (dir, dump, tokens) in &prompts {
        println!("\n== {}", dir.display());
        let default = [tokens.len().next_multiple_of(CONTEXT_STEP)];
        let contexts = if options.contexts.is_empty() { &default[..] } else { &options.contexts };
        let t = tokens.len();
        let mut windows: Vec<usize> =
            options.windows.iter().copied().filter(|&window| window <= t && t.is_multiple_of(window)).collect();
        if windows.is_empty() {
            windows.push(t);
        }
        let mut outcomes: Vec<Outcome> = Vec::new();
        for &context in contexts {
            for &window in &windows {
                for exact in [false, true] {
                    if exact && !options.exact_selection {
                        continue;
                    }
                    let ids = outcomes.first().map(|first| first.ids.clone());
                    outcomes.push(evaluate(&mut session, dump, tokens, context, window, exact, ids, &options)?);
                }
            }
        }
        if let [first, others @ ..] = &outcomes[..] {
            for other in others {
                println!("{} against {}", other.label, first.label);
                compare(first, other, 0);
                if t > PAGE_ROWS {
                    compare(first, other, PAGE_ROWS);
                }
                if !first.selected.is_empty() && !other.selected.is_empty() {
                    compare_selections(first, other, 0);
                    if t > PAGE_ROWS {
                        compare_selections(first, other, PAGE_ROWS);
                    }
                }
            }
        }
    }
    Ok(())
}

/// One evaluation's graph, compiled.
fn compile(
    session: &Session,
    window: usize,
    context: usize,
    exact: bool,
    taps: Taps,
) -> Result<Recipe, Box<dyn Error>> {
    let Session { cfg, device, pool, .. } = session;
    let mut fwd = Forward::new(cfg, Graph::new(device), StepShape::single(window, context), *pool, taps)?;
    fwd.exact_selection(exact);
    fwd.model(Logits::All)?;
    let name = format!(
        "teacher_t{window}_l{context}{}{}",
        if exact { "_exact" } else { "" },
        if taps == Taps::Selection { "_lists" } else { "" }
    );
    let recipe = fwd.into_graph().compile(&name)?;
    println!(
        "compile {:.1} s, workspace {:.2} GB",
        recipe.compile_time().as_secs_f64(),
        recipe.workspace_bytes() as f64 / 1e9
    );
    Ok(recipe)
}

/// What the first run of an evaluation reads, per position: an [`Outcome`]'s vectors and the logsumexp.
#[derive(Default)]
struct Readings {
    ids: Vec<i32>,
    best: Vec<usize>,
    nll: Vec<f64>,
    top: Vec<f32>,
    lse: Vec<f64>,
    selected: Vec<Vec<i32>>,
}

impl Readings {
    /// Reads the logits `rows` `[W, vocab]` of the chunk at position `start`. `given` are the 16 tokens to compare
    /// per position: the emulator's largest or an earlier evaluation's; without them, this run's largest.
    fn read(
        &mut self,
        rows: &[f32],
        vocab: usize,
        start: usize,
        tokens: &[i32],
        given: Option<&[i32]>,
    ) -> Result<(), Box<dyn Error>> {
        let window = rows.len() / vocab;
        for (row, pos) in rows.chunks(vocab).zip(start..) {
            if let Some(id) = row.iter().position(|value| !value.is_finite()) {
                return Err(format!("non-finite logit at position {pos}, token ID {id}, window {window}").into());
            }
            match given {
                Some(given) => self.ids.extend_from_slice(&given[pos * TOP..][..TOP]),
                None => {
                    let mut order: Vec<i32> = (0..vocab as i32).collect();
                    order.select_nth_unstable_by(TOP, |&a, &b| row[b as usize].total_cmp(&row[a as usize]));
                    order.truncate(TOP);
                    order.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
                    self.ids.extend_from_slice(&order);
                }
            }
            self.best.push(argmax(row));
            self.top.extend(self.ids[pos * TOP..][..TOP].iter().map(|&id| row[id as usize]));
            self.lse.push(logsumexp(row));
            if let Some(&next) = tokens.get(pos + 1) {
                self.nll.push(self.lse[pos] - f64::from(row[next as usize]));
            }
        }
        Ok(())
    }

    /// Reads the rows the first sparse block selected for a chunk: `list` `[W, K]` and `count` `[W]`.
    fn read_selection(
        &mut self,
        (transfer, stream): (&mut Transfer, &Stream),
        (list, count): (&DeviceBuffer, &DeviceBuffer),
        (window, top_k): (usize, usize),
    ) -> Result<(), Box<dyn Error>> {
        let (mut rows, mut counts) = (vec![0i32; window * top_k], vec![0i32; window]);
        transfer.download(stream, list, 0, bytemuck::cast_slice_mut(&mut rows))?;
        transfer.download(stream, count, 0, bytemuck::cast_slice_mut(&mut counts))?;
        for (row, &n) in rows.chunks(rows.len() / window).zip(&counts) {
            let mut row = row[..n as usize].to_vec();
            row.sort_unstable();
            self.selected.push(row);
        }
        Ok(())
    }
}

/// The byte offset in `logits` where they differ from `expected`, a chunk's logits in the first run.
fn first_change(
    (transfer, stream): (&mut Transfer, &Stream),
    logits: &DeviceBuffer,
    expected: &[u8],
    check: &mut Vec<u8>,
) -> Result<Option<usize>, Box<dyn Error>> {
    /// Bytes compared at a time, whatever the size of the logits.
    const PIECE: usize = 64 << 20;
    for (j, part) in expected.chunks(PIECE).enumerate() {
        check.resize(part.len(), 0);
        transfer.download(stream, logits, (j * PIECE) as u64, check)?;
        if let Some(k) = part.iter().zip(&*check).position(|(a, b)| a != b) {
            return Ok(Some(j * PIECE + k));
        }
    }
    Ok(None)
}

/// Runs the prompt `reps` times in chunks of `window`, timing the launches. The first run is read; the others must
/// reproduce its logits bit for bit.
fn run(
    session: &mut Session,
    recipe: &Recipe,
    scratch: &HashMap<String, DeviceBuffer>,
    tokens: &[i32],
    window: usize,
    given: Option<&[i32]>,
    reps: u32,
) -> Result<Readings, Box<dyn Error>> {
    let Session { cfg, device, stream, transfer, resident, pool, .. } = session;
    let (cfg, stream, resident, pool) = (&*cfg, &*stream, &*resident, *pool);
    let (t, v) = (tokens.len(), cfg.vocab);
    let bindings = common::bindings(recipe, resident, scratch);
    let workspace = DeviceBuffer::new(device, recipe.workspace_bytes().max(1))?;
    // Every logit is kept only to compare repeats; one run needs a chunk's at a time.
    let stride = window * v * 4;
    let mut bytes = vec![0u8; if reps > 1 { t * v * 4 } else { stride }];
    let mut check = Vec::new();
    // The first sparse block's selection, where the graph taps it and counts rows (rather than masking a page).
    let lists = (0..cfg.blocks.len())
        .map(|b| (format!("block.{b}.idx.list"), format!("block.{b}.idx.count")))
        .find(|(list, count)| scratch.contains_key(list) && scratch.contains_key(count));
    let slots = resident.get("slots").expect("loaded with the blocks");
    let seqs = resident.get("seqs").expect("identity page table");
    let logits = &scratch["final.logits"];
    let mut readings = Readings::default();
    for rep in 0..reps {
        reset_sequence(0..cfg.blocks.len(), pool, 0, stream, resident)?;
        let mut seconds = 0.;
        for (i, chunk) in tokens.chunks_exact(window).enumerate() {
            // The identity page table stays in place. Advance its position and read the last GDP snapshot written
            // by the preceding chunk.
            let state = if i == 0 { 0 } else { window.min(STATE_SLOTS) - 1 };
            transfer.upload(stream, bytemuck::cast_slice(&[state as i32, 0]), slots, 0)?;
            transfer.upload(stream, bytemuck::bytes_of(&((i * window) as i32)), seqs, 0)?;
            transfer.upload(stream, bytemuck::cast_slice(chunk), &scratch["ids"], 0)?;
            stream.synchronize()?;
            let started = Instant::now();
            recipe.launch(stream, Some(&workspace), &bindings)?;
            stream.synchronize()?;
            seconds += started.elapsed().as_secs_f64();
            let expected = &mut bytes[if reps > 1 { i * stride } else { 0 }..][..stride];
            if rep == 0 {
                transfer.download(stream, logits, 0, expected)?;
                readings.read(bytemuck::cast_slice(expected), v, i * window, tokens, given)?;
                if let Some((list, count)) = &lists {
                    let top_k = cfg.attention.index_topk;
                    readings.read_selection((transfer, stream), (&scratch[list], &scratch[count]), (window, top_k))?;
                }
            } else if let Some(byte) = first_change((transfer, stream), logits, expected, &mut check)? {
                let index = (i * stride + byte) / 4;
                return Err(format!(
                    "logits changed on repeat {rep} at position {}, token ID {}, window {window}",
                    index / v,
                    index % v
                )
                .into());
            }
        }
        println!("run {rep}: {:.1} ms, {:.0} tokens/s", seconds * 1e3, t as f64 / seconds);
    }
    Ok(readings)
}

/// Compares an evaluation with the emulator's top logits: top-1 agreement, then the logit error on the emulator's top
/// 16 and the logsumexp error, per position.
fn compare_golden(outcome: &Outcome, lse: &[f64], golden: &GoldenTop) {
    let GoldenTop { ids: top_ids, logits: top_logits, logsumexp: golden_lse } = golden;
    let t = outcome.best.len();
    let mut misses = Vec::new();
    let (mut top_err, mut lse_err) = (Vec::with_capacity(t), Vec::with_capacity(t));
    for pos in 0..t {
        let (got, want) = (&outcome.top[pos * TOP..][..TOP], &top_logits[pos * TOP..][..TOP]);
        if outcome.best[pos] != top_ids[pos * TOP] as usize {
            misses.push((pos, outcome.best[pos], top_ids[pos * TOP], want[0] - want[1]));
        }
        top_err.push(got.iter().zip(want).fold(0f64, |m, (g, w)| m.max(f64::from((g - w).abs()))));
        lse_err.push((lse[pos] - f64::from(golden_lse[pos])).abs());
    }
    let agree = t - misses.len();
    println!("top-1 agreement {agree} of {t} ({:.2}%)", 100.0 * agree as f64 / t as f64);
    if t > PAGE_ROWS {
        let late = misses.iter().filter(|(pos, ..)| *pos >= PAGE_ROWS).count();
        println!("  from position {PAGE_ROWS}: {} of {}", t - PAGE_ROWS - late, t - PAGE_ROWS);
    }
    for (pos, got, want, margin) in misses.iter().take(20) {
        println!("  position {pos}: top-1 {got}, emulator {want} (emulator top-2 margin {margin:.4})");
    }
    let mut worst: Vec<usize> = (0..t).collect();
    worst.sort_by(|&a, &b| top_err[b].total_cmp(&top_err[a]));
    for (name, errors) in [("logit error (top 16)", &top_err), ("logsumexp error", &lse_err)] {
        let mut sorted = errors.clone();
        println!(
            "{name}: median {:.4}, p90 {:.4}, p99 {:.4}, max {:.4}",
            quantile(&mut sorted, 0.5),
            quantile(&mut sorted, 0.9),
            quantile(&mut sorted, 0.99),
            quantile(&mut sorted, 1.0)
        );
    }
    let width = if t > 8192 { 4096 } else { 512 };
    let buckets: Vec<String> = top_err
        .chunks(width)
        .enumerate()
        .map(|(i, c)| format!("{}: {:.4}", i * width, c.iter().sum::<f64>() / c.len() as f64))
        .collect();
    println!("mean logit error by position: {}", buckets.join(", "));
    for &pos in worst.iter().take(8) {
        println!(
            "  position {pos}: logit error {:.4}, logsumexp error {:.4}, emulator top-1 logit {:.3}",
            top_err[pos],
            lse_err[pos],
            top_logits[pos * TOP]
        );
    }
}

/// Compares every block's output streams (ours `[T, 3, D]`) with the dump's `block.<i>.streams` (`[3, T, D]`).
fn compare_streams(
    session: &mut Session,
    scratch: &HashMap<String, DeviceBuffer>,
    dump: &Checkpoint,
    t: usize,
) -> Result<(), Box<dyn Error>> {
    println!("block streams against the dump (relative RMS error per stream):");
    let (d, streams) = (session.cfg.dim, wide::STREAMS);
    for b in 0..session.cfg.blocks.len() {
        let name = format!("block.{b}.streams");
        let (Some(buf), true) = (scratch.get(&name), dump.contains(&name)) else { continue };
        let want: Vec<bf16> = dump.read(&name, Dtype::BF16)?;
        let mut bytes = vec![0u8; t * streams * d * 2];
        session.transfer.download(&session.stream, buf, 0, &mut bytes)?;
        let got: &[bf16] = bytemuck::cast_slice(&bytes);
        let per_stream: Vec<String> = (0..streams)
            .map(|s| {
                let g = (0..t).flat_map(|i| got[(i * streams + s) * d..][..d].iter().map(|x| x.to_f32()));
                let w = want[s * t * d..][..t * d].iter().map(|x| x.to_f32());
                format!("{:.2e}", common::rel_rms(g, w))
            })
            .collect();
        println!("  block {b:2}: {}", per_stream.join("  "));
    }
    Ok(())
}

/// Runs one prompt through the whole model and compares the logits with the dump's. `ids` are the 16 tokens per
/// position an earlier evaluation of the prompt compared.
#[expect(clippy::too_many_arguments, reason = "one evaluation's whole description")]
fn evaluate(
    session: &mut Session,
    dump: &Checkpoint,
    tokens: &[i32],
    context: usize,
    window: usize,
    exact: bool,
    ids: Option<Vec<i32>>,
    options: &Options,
) -> Result<Outcome, Box<dyn Error>> {
    let golden = golden_top(dump)?;
    let t = tokens.len();
    let label = format!("context {context}, window {window}{}", if exact { ", exact selection" } else { "" });
    println!("{t} tokens, {label}");

    let taps = match (options.streams, options.exact_selection) {
        (true, _) => Taps::Streams,
        (false, true) => Taps::Selection,
        (false, false) => Taps::None,
    };
    let recipe = compile(session, window, context, exact, taps)?;
    let scratch = common::scratch(&session.device, &recipe, &session.resident)?;
    // The 16 tokens compared per position: the emulator's largest, an earlier evaluation's, or this one's largest.
    let given = golden.as_ref().map(|golden| golden.ids.clone()).or(ids);
    let Readings { ids, best, nll, top, lse, selected } =
        run(session, &recipe, &scratch, tokens, window, given.as_deref(), options.reps)?;
    println!("prompt NLL {:.4} nats/token", nll.iter().sum::<f64>() / nll.len().max(1) as f64);
    let outcome = Outcome { label, best, nll, top, ids, selected };
    if let Some(golden) = &golden {
        compare_golden(&outcome, &lse, golden);
    }
    if options.streams {
        compare_streams(session, &scratch, dump, t)?;
    }
    Ok(outcome)
}
