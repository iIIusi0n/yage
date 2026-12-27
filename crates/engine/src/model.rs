//! The model on the device: resident weights, state for a pool of sequences, and one recipe per step shape
//! (sequences, tokens each, context bucket). Full GDP prefill chunks use Hopper FLA rounding every 64 Householder
//! steps; decode, verification and prompt tails use the token recurrence.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

use checkpoint::Checkpoint;
use half::bf16;
use hpu::{Device, DeviceBuffer, Event, Recipe, Stream, Transfer};
use nemochonk::forward::{MAX_STEP_SEQUENCES, PAGE_ROWS, STATE_SLOTS, VERIFY_ID_STRIDE, pages, seqs_row};
use nemochonk::{
    Config, Pool, Resident, StepShape, Vision, cache_rows, load_blocks, load_caches, load_head, load_mtp, page_bytes,
    reset_sequence,
};

use crate::staging::Staging;
use crate::{Error, Result};

mod bench;
mod decode;
mod image;
mod pages;
mod prompt;
mod recipes;
mod state;

pub use recipes::{Preparing, context_for_step};
pub use state::Snapshot;

/// Token counts a step runs; a prompt is split greedily into these.
pub const CHUNKS: [usize; 8] = [8192, 4096, 2048, 1024, 512, 64, 8, 1];
/// Context sizes the caches are viewed at; a step uses the smallest that holds its last token.
pub const CONTEXTS: [usize; 8] = [1024, 4096, 8192, 16384, 65536, 131072, 262144, 1048576];
/// Finer context buckets for full-chunk (`CHUNKS[0]`) single-sequence prefill steps, which scan fewer pages with them.
pub const PREFILL_CONTEXTS: [usize; 19] = [
    8192, 16384, 32768, 65536, 131072, 196608, 262144, 327680, 393216, 458752, 524288, 589824, 655360, 720896, 786432,
    851968, 917504, 983040, 1048576,
];
/// Sequences held at once unless set otherwise.
pub const DEFAULT_SEQUENCES: usize = 16;
/// The longest sequence unless set otherwise: the longest step context, as the reference serves.
pub const DEFAULT_MAX_CONTEXT: usize = CONTEXTS[CONTEXTS.len() - 1];
/// Tokens drafted per step unless set otherwise (`examples/speculative` measures the choice).
pub const DEFAULT_DRAFT_DEPTH: usize = 2;

/// Device memory left for step activations and workspaces when the cache pages take the rest.
const STEP_MEMORY: u64 = 8 << 30;
/// The workspace of the longest steps, taken at load before scratch allocations fragment device memory.
const LONG_WORKSPACE: u64 = 6 << 30;
/// The cache page the padding sequence holds; page-table entries past a sequence's pages point at it too.
const PAD_PAGE: usize = 0;
/// The second MTP output buffer: draft passes alternate between it and `mtp.out`.
const MTP_OUT_B: &str = "mtp.out.b";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    /// The target: logits and greedy token of each sequence's last token; every activation external when tapped.
    Step { tapped: bool },
    /// The target on one sequence: logits and greedy tokens of every token.
    Verify,
    /// One pass of the MTP layer: with the draft head, or only bringing its caches up to date.
    Mtp { draft: bool },
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Step { tapped: false } => "step",
            Kind::Step { tapped: true } => "probe",
            Kind::Verify => "verify",
            Kind::Mtp { draft: true } => "draft",
            Kind::Mtp { draft: false } => "follow",
        }
    }
}

type Key = (Kind, StepShape);

/// A launch's external tensors bound elsewhere than their own buffers: (tensor, scratch buffer, byte offset).
type Rebound<'s> = [(&'s str, &'s str, u64)];

/// One sequence of a decode step: the token it runs and that token's position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub seq: usize,
    pub token: u32,
    pub position: usize,
}

/// MTP rows waiting for the token after their last one: rows `row..` of the last target step's hidden states.
#[derive(Clone, Debug)]
struct Pending {
    position: usize,
    /// The tokens after each row but the last.
    next: Vec<u32>,
    row: usize,
}

#[derive(Clone, Debug, Default)]
struct Sequence {
    /// Which of the sequence's [`STATE_SLOTS`] GDP states holds the state after its last token.
    state: usize,
    pending: Option<Pending>,
    pages: Vec<usize>,
    /// How many of its first pages are lent to it ([`Model::lend`]): it reads them and neither writes nor frees them.
    lent: usize,
    /// The prompt positions that take an image's embedding row, ascending, and those rows `[positions, D]`.
    image_positions: Vec<usize>,
    image_rows: Vec<bf16>,
}

/// The loaded model and its sequences on one device.
#[derive(Debug)]
pub struct Model {
    cfg: Config,
    stream: Stream,
    evict_stream: Stream,
    evict_ready: Event,
    evict_done: Event,
    transfer: Transfer,
    staging: Option<Staging>,
    evict_staging: Option<Staging>,
    evict_inflight: Option<Vec<(usize, usize)>>,
    resident: Resident,
    serving: bool,
    recipes: HashMap<Key, Recipe>,
    sections: HashMap<[u8; 32], Recipe>,
    prefills: HashMap<Key, Vec<recipes::Invocation>>,
    vision: Option<Vision>,
    /// Activations and outputs a recipe binds outside the resident set, by name, sized for the largest.
    scratch: HashMap<String, DeviceBuffer>,
    workspace: Option<DeviceBuffer>,
    /// The device state: every sequence, then one that padded batch entries use.
    pool: Pool,
    sequences: Vec<Sequence>,
    free_pages: Vec<usize>,
    max_context: usize,
    /// The cache tensors holding a position's rows, with their bytes per position.
    rows: Vec<(String, u64)>,
    /// The entries of the last decode step, padding included, for [`Model::follow`].
    decoded: Vec<Entry>,
    /// How many of a decode step's entries the device takes as live: the value of the buffer `live`.
    live: usize,
    /// Last uploaded `sample.params` rows (`[inv_temp_log2, floor_delta, masked_id_bits, 0]`); zero = skip filter.
    sample_params: [[f32; 4]; MAX_STEP_SEQUENCES],
    /// The sequence whose drafts `verify.ids` holds.
    drafted: Option<usize>,
    depth: usize,
    // Declared last: buffers and recipes above are released before the device.
    device: Device,
}

/// The most tokens the checkpoint's MTP layer drafts per step (GDP keeps the states of at most `STATE_SLOTS` tokens).
fn cfg_depth(cfg: &Config) -> usize {
    cfg.mtp.map_or(0, |m| m.depth.min(STATE_SLOTS - 1))
}

impl Model {
    /// Loads the checkpoint in `dir` with state for `sequences` sequences of up to `max_context` tokens; the cache
    /// pages take the device memory left (but [`STEP_MEMORY`]). `progress` gets (blocks loaded, total).
    pub fn load(dir: &Path, sequences: usize, max_context: usize, progress: impl FnMut(usize, usize)) -> Result<Model> {
        Model::load_within(dir, sequences, max_context, 1.0, progress)
    }

    /// [`Model::load`] with the device memory limited to `memory_utilization` ([`Device::limit_memory`]).
    pub fn load_within(
        dir: &Path,
        sequences: usize,
        max_context: usize,
        memory_utilization: f64,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<Model> {
        if sequences == 0 || sequences > MAX_STEP_SEQUENCES {
            return Err(Error::Request(format!("{sequences} sequences: 1 to {}", MAX_STEP_SEQUENCES)));
        }
        let longest = *CONTEXTS.last().expect("contexts");
        if max_context == 0 || max_context > longest {
            return Err(Error::Request(format!("a context of {max_context} tokens: 1 to {longest}")));
        }
        let cfg = Config::load(dir)?;
        let ckpt = Checkpoint::open(dir)?;
        let device = Device::acquire()?;
        device.limit_memory(memory_utilization)?;
        let stream = Stream::new(&device)?;
        let evict_stream = Stream::new(&device)?;
        let evict_ready = Event::new_sync(&device)?;
        let evict_done = Event::new_sync(&device)?;
        let mut transfer = Transfer::new(&device, 64 << 20)?;
        let mut resident = Resident::new();
        let mut pool = Pool { slots: sequences + 1, pages: 0 };
        let blocks = cfg.blocks.len();
        for b in 0..blocks {
            load_blocks(&cfg, &ckpt, b..b + 1, pool, &mut transfer, &stream, &mut resident)?;
            progress(b + 1, blocks);
        }
        if cfg.mtp.is_some() {
            load_mtp(&cfg, &ckpt, &mut transfer, &stream, &mut resident)?;
        }
        load_head(&ckpt, &mut transfer, &stream, &mut resident)?;
        let vision = match cfg.vision {
            Some(_) => Some(Vision::load(&cfg, &ckpt, &mut transfer, &stream)?),
            None => None,
        };
        stream.synchronize()?;
        let free = device.info()?.free_bytes.saturating_sub(STEP_MEMORY);
        let fit = usize::try_from(free / page_bytes(&cfg)).unwrap_or(usize::MAX);
        pool.pages = fit.min(1 + sequences * pages(max_context));
        if pool.pages < 1 + pages(max_context) {
            return Err(Error::Request(format!(
                "{} GB of device memory left at a utilization of {memory_utilization}: too little for one sequence of \
                 {max_context} tokens",
                free / 1_000_000_000
            )));
        }
        let workspace = if max_context > PAGE_ROWS { Some(DeviceBuffer::new(&device, LONG_WORKSPACE)?) } else { None };
        load_caches(&cfg, 0..blocks + usize::from(cfg.mtp.is_some()), pool, &stream, &mut resident)?;
        let mut scratch = HashMap::new();
        scratch.insert(MTP_OUT_B.to_string(), DeviceBuffer::new(&device, 2 * cfg.dim as u64)?);
        // Draft passes write here before any verify step has run.
        let verify_ids = 4 * (VERIFY_ID_STRIDE * STATE_SLOTS) as u64;
        scratch.insert("verify.ids".to_string(), DeviceBuffer::new(&device, verify_ids)?);
        let rows = cache_rows(&cfg);
        Ok(Model {
            depth: cfg_depth(&cfg).min(DEFAULT_DRAFT_DEPTH),
            cfg,
            stream,
            evict_stream,
            evict_ready,
            evict_done,
            transfer,
            staging: None,
            evict_staging: None,
            evict_inflight: None,
            resident,
            serving: false,
            recipes: HashMap::new(),
            sections: HashMap::new(),
            prefills: HashMap::new(),
            vision,
            scratch,
            workspace,
            pool,
            sequences: (0..pool.slots)
                .map(|seq| Sequence {
                    pages: if seq == pool.slots - 1 { vec![PAD_PAGE] } else { Vec::new() },
                    ..Sequence::default()
                })
                .collect(),
            free_pages: (0..pool.pages).filter(|&p| p != PAD_PAGE).rev().collect(),
            max_context,
            rows,
            decoded: Vec::new(),
            live: MAX_STEP_SEQUENCES,
            sample_params: [[0.0; 4]; MAX_STEP_SEQUENCES],
            drafted: None,
            device,
        })
    }

    pub(super) fn set_sample_params(&mut self, rows: &[[f32; 4]]) -> Result<()> {
        if self.sample_params[..rows.len()] != *rows {
            let buf = self.resident.get("sample.params").expect("loaded with the blocks");
            self.transfer.upload_queued(&self.stream, bytemuck::cast_slice(rows), buf, 0)?;
            self.sample_params[..rows.len()].copy_from_slice(rows);
        }
        Ok(())
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    /// Sequences held at once: `seq` arguments are `0..sequences()`.
    pub fn sequences(&self) -> usize {
        self.pool.slots - 1
    }

    /// Waits for queued device work.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()?;
        Ok(())
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident.bytes() + self.vision.as_ref().map_or(0, Vision::bytes)
    }

    /// Tokens the MTP layer drafts per step; 0 without one.
    pub fn draft_depth(&self) -> usize {
        self.depth
    }

    /// Drafts `depth` tokens per step from now on (0 turns speculation and the MTP layer off), at most the MTP
    /// layer's depth. Call [`Model::warm_up`] after it, and [`Model::reset`] before the next sequences.
    pub fn set_draft_depth(&mut self, depth: usize) {
        self.depth = depth.min(cfg_depth(&self.cfg));
    }

    /// Starts sequence `seq` afresh: no cache pages (freed for others) and zeroed recurrent state.
    pub fn reset(&mut self, seq: usize) -> Result<()> {
        self.release(seq)?;
        let blocks = self.cfg.blocks.len() + usize::from(self.cfg.mtp.is_some());
        reset_sequence(0..blocks, self.pool, seq, &self.stream, &self.resident)?;
        self.sequences[seq] = Sequence::default();
        if self.drafted == Some(seq) {
            self.drafted = None;
        }
        Ok(())
    }

    /// Row `row` of the logits of the last target step: entry `row` of a decode step, token `row` of a verify step.
    pub fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
        self.logits_rows(row..row + 1)
    }

    /// Rows `rows` of the last target step's logits, one after another, in one transfer.
    pub fn logits_rows(&mut self, rows: Range<usize>) -> Result<Vec<f32>> {
        let row_bytes = self.cfg.vocab * 4;
        let mut logits = vec![0f32; self.cfg.vocab * rows.len()];
        let bytes = bytemuck::cast_slice_mut(&mut logits);
        self.transfer.download(&self.stream, &self.scratch["final.logits"], (rows.start * row_bytes) as u64, bytes)?;
        Ok(logits)
    }

    /// Read the first sequence's target ID after a single-sequence step.
    pub(crate) fn greedy_id(&mut self) -> Result<u32> {
        let mut token = 0u32;
        self.transfer.download(&self.stream, &self.scratch["final.ids"], 0, bytemuck::bytes_of_mut(&mut token))?;
        Ok(token)
    }

    /// The sequence padded batch entries run in.
    fn pad(&self) -> usize {
        self.pool.slots - 1
    }

    fn check_seq(&self, seq: usize) -> Result<()> {
        if seq >= self.sequences() {
            return Err(Error::Request(format!("sequence {seq} of {}", self.sequences())));
        }
        Ok(())
    }

    /// Checks that `tokens` at `position` fit sequence `seq`'s context and makes it hold their cache pages.
    fn fit(&mut self, seq: usize, tokens: usize, position: usize) -> Result<()> {
        self.check_seq(seq)?;
        if tokens == 0 || position + tokens > self.max_context() {
            return Err(Error::Request(format!(
                "{tokens} tokens at position {position} do not fit the context of {}",
                self.max_context()
            )));
        }
        self.reserve(seq, position + tokens)
    }

    /// Queues the per-sequence rows `name` (`seqs` or `mtp.seqs`): each entry's position and page table.
    fn queue_seqs(&mut self, name: &str, entries: &[Entry], shape: StepShape) -> Result<()> {
        let rows: Vec<i32> = entries
            .iter()
            .flat_map(|e| {
                let held = &self.sequences[e.seq].pages;
                seqs_row(e.position, (0..pages(shape.context)).map(|i| held.get(i).copied().unwrap_or(PAD_PAGE)))
            })
            .collect();
        let buffer = self.resident.get(name).expect("loaded with the blocks");
        self.transfer.upload_queued(&self.stream, bytemuck::cast_slice(&rows), buffer, 0)?;
        Ok(())
    }

    /// Queues the inputs of a target step: `tokens` in the buffer `ids`, the sequences and their GDP slots (read the
    /// state after the last token, write slots 0, 1, ...; padding reads its slot 0, never written, and writes slot 1).
    fn queue_target(&mut self, entries: &[Entry], tokens: &[u32], ids: &str, shape: StepShape) -> Result<()> {
        self.queue_seqs("seqs", entries, shape)?;
        let slots: Vec<[i32; 2]> = entries
            .iter()
            .map(|e| {
                let first = (e.seq * STATE_SLOTS) as i32;
                if e.seq == self.pad() {
                    [first, first + 1]
                } else {
                    [first + self.sequences[e.seq].state as i32, first]
                }
            })
            .collect();
        let buffer = self.resident.get("slots").expect("loaded with the blocks");
        self.transfer.upload_queued(&self.stream, bytemuck::cast_slice(&slots), buffer, 0)?;
        self.transfer.upload_queued(&self.stream, bytemuck::cast_slice(tokens), &self.scratch[ids], 0)?;
        // A target step overwrites the hidden rows and the drafts' buffer: every sequence loses what it had there.
        for s in &mut self.sequences {
            s.pending = None;
        }
        self.drafted = None;
        Ok(())
    }
}
