//! The text model's forward pass as an `hpu::Graph`: a step of `B` sequences with `W` new tokens each ([`StepShape`];
//! `T = B * W` token rows, sequence by sequence) through a range of blocks.
//!
//! The wide residual advances by fused steps (`yage_kernels::wide`), each at most one write followed by the reads
//! that consume it ([`steps`], which also gives the loader its step coefficients). A block with an FFN is
//! `mixer(xn) → [write attention; read FFN] → ffn(fi) → [write FFN; read next block (+ shortcut) or readout]`.
//!
//! Tensor names: weights `b<i>.<part>`; step coefficients `<step>.coeffs`; GDP state `b<i>.gdp.*`, addressed by
//! `slots` `[B, 2]` (each sequence's state read and first state written); caches
//! `b<i>.smqa.{kv, index}_{cache, scales}`, addressed by `seqs` `[B, 1 + P]` ([`seqs_row`]); activations as in the
//! golden emulator's dumps (`block.<i>.mixer_in`, ...), external where the [`Taps`] select them.

use std::ops::Range;

use hpu::{DType, Graph, TensorId};
use yage_kernels::{embed, ffn, fp8_gemm, gdp, moe, mtp, norm, sample, smqa, wide};

use crate::config::{Config, Ffn, Mixer};
use crate::loader::CACHE_TILE;
use crate::{Error, Result};

pub use yage_kernels::embed::IMAGE_ROW;
pub use yage_kernels::sample::{SAMPLE_K_MAX, SAMPLE_PARAMS_COLS, SAMPLE_ROW_WORDS};
/// Rows per cache page; the pages of a context; a row of the `seqs` and `mtp.seqs` inputs.
pub use yage_kernels::smqa::{PAGE_ROWS, pages, seqs_row};

/// GDP state slots per sequence: a step writes the states after its last `STATE_SLOTS` tokens to consecutive slots, so
/// speculative decoding with up to `STATE_SLOTS - 1` drafts can resume after any accepted token.
pub const STATE_SLOTS: usize = 4;

/// The most sequences one step runs (the room in the `slots` and `seqs` inputs).
pub const MAX_STEP_SEQUENCES: usize = 64;

/// The longest context a step addresses (the room in the `seqs` inputs).
pub const MAX_CONTEXT: usize = 1 << 20;

/// The i32 room of a `seqs` input: [`MAX_STEP_SEQUENCES`] rows of [`seqs_row`].
pub(crate) const SEQS_ROOM: usize = MAX_STEP_SEQUENCES * (1 + MAX_CONTEXT / PAGE_ROWS);

/// A step's context is a multiple of this many cache rows.
pub const CONTEXT_STEP: usize = 64;

/// Tokens per chunk of `gdp::prefill`.
const GDP_CHUNK: usize = 64;

/// The shortest single-sequence window that attends with `smqa::attend_prefill`.
const PREFILL_WINDOW: usize = 64;

/// The longest single-sequence window that always selects with `smqa::dsa_select_fused`.
const SCAN_WINDOW: usize = 16;

/// The tokens of a step: `sequences` windows of `window` consecutive new tokens, whose sparse-MQA caches are scored
/// over their first `context` rows (a multiple of [`CONTEXT_STEP`], past every token's position).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StepShape {
    pub sequences: usize,
    pub window: usize,
    pub context: usize,
}

impl StepShape {
    pub fn single(tokens: usize, context: usize) -> StepShape {
        StepShape { sequences: 1, window: tokens, context }
    }

    pub fn tokens(&self) -> usize {
        self.sequences * self.window
    }

    // Single-row MTP proposals only. The target always uses the full vocabulary and its own DSA.
    fn draft_window(&self) -> Option<u64> {
        match (self.tokens(), self.context) {
            (1, 65536) => Some(1024),
            (1, 131072 | 262144 | 1048576) => Some(128),
            _ => None,
        }
    }

    fn gdp_chunks(&self) -> bool {
        self.sequences == 1 && self.window >= GDP_CHUNK && self.window.is_multiple_of(GDP_CHUNK)
    }

    fn attention_prefill(&self) -> bool {
        self.sequences == 1 && self.window >= PREFILL_WINDOW
    }

    fn selection_prefill(&self) -> bool {
        self.sequences == 1 && self.window > SCAN_WINDOW
    }
}

/// The per-sequence state steps address: [`STATE_SLOTS`] GDP states for each of `slots` sequences, and `pages` pages
/// of [`PAGE_ROWS`] rows in every sparse-MQA cache, which sequences hold as `seqs` lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pool {
    pub slots: usize,
    pub pages: usize,
}

/// Spacing of the token ids of a [`Forward::verify`] graph, in i32: one per 128-byte row, so each draft pass can
/// write its token at an aligned address.
pub const VERIFY_ID_STRIDE: usize = 32;

/// Which tokens [`Forward::model`] computes logits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Logits {
    /// Every token: `final.logits` `[T, V]`.
    All,
    /// The last token of each sequence: `[B, V]`. A step of several sequences has one token each.
    Last,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WritePoint {
    Attention(usize),
    Ffn(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadPoint {
    Attention(usize),
    Shortcut(usize),
    Ffn(usize),
    Readout,
}

impl ReadPoint {
    /// The activation's name, as in the golden dumps.
    pub fn tensor_name(&self) -> String {
        match self {
            ReadPoint::Attention(b) => format!("block.{b}.mixer_in"),
            ReadPoint::Shortcut(b) => format!("block.{b}.shortcut_in"),
            ReadPoint::Ffn(b) => format!("block.{b}.ffn_in"),
            ReadPoint::Readout => "final.hidden".into(),
        }
    }

    pub fn norm_name(&self) -> String {
        match self {
            ReadPoint::Attention(b) => format!("b{b}.attention_norm"),
            ReadPoint::Shortcut(b) => format!("b{b}.shortcut_norm"),
            ReadPoint::Ffn(b) => format!("b{b}.ffn_norm"),
            ReadPoint::Readout => "final.norm".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub write: Option<WritePoint>,
    pub reads: Vec<ReadPoint>,
}

impl Step {
    /// A unique name: what the step writes, or `b<i>.read` for the first step of a range.
    pub fn name(&self) -> String {
        match (self.write, self.reads.first()) {
            (Some(WritePoint::Attention(b)), _) => format!("b{b}.attention_write"),
            (Some(WritePoint::Ffn(b)), _) => format!("b{b}.ffn_write"),
            (None, Some(ReadPoint::Attention(b))) => format!("b{b}.read"),
            (None, _) => "read".into(),
        }
    }

    /// The streams after this step's write, as named in the golden dumps.
    pub fn streams_name(&self, cfg: &Config) -> Option<String> {
        self.write.map(|w| match w {
            WritePoint::Attention(b) if cfg.blocks[b].ffn != Ffn::None => format!("block.{b}.streams_mid"),
            WritePoint::Attention(b) | WritePoint::Ffn(b) => format!("block.{b}.streams"),
        })
    }
}

fn reads_of(cfg: &Config, b: usize) -> Vec<ReadPoint> {
    match cfg.blocks.get(b) {
        None => vec![ReadPoint::Readout],
        Some(block) if block.ffn == Ffn::Moe => vec![ReadPoint::Attention(b), ReadPoint::Shortcut(b)],
        Some(_) => vec![ReadPoint::Attention(b)],
    }
}

/// The steps of `blocks`: the reads opening the first block, then each block's writes with the reads that follow.
pub(crate) fn steps(cfg: &Config, blocks: Range<usize>) -> Vec<Step> {
    let mut steps = vec![Step { write: None, reads: reads_of(cfg, blocks.start) }];
    for b in blocks {
        if cfg.blocks[b].ffn == Ffn::None {
            steps.push(Step { write: Some(WritePoint::Attention(b)), reads: reads_of(cfg, b + 1) });
        } else {
            steps.push(Step { write: Some(WritePoint::Attention(b)), reads: vec![ReadPoint::Ffn(b)] });
            steps.push(Step { write: Some(WritePoint::Ffn(b)), reads: reads_of(cfg, b + 1) });
        }
    }
    steps
}

/// Which activations a graph exposes as external tensors, beyond its inputs and final outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taps {
    None,
    /// The wide-residual streams after every write.
    Streams,
    /// The indexer's selected rows and their counts in every sparse block (`block.<b>.idx.list`, `.count`).
    Selection,
    All,
}

/// Output of read 0 of a wide step: BF16, or fused per-row native `fp8_143` (values + row scales).
#[derive(Clone, Copy, Debug)]
enum StepRead0 {
    Bf16(TensorId),
    Fp8(TensorId, TensorId),
}

impl StepRead0 {
    fn bf16(self) -> TensorId {
        match self {
            StepRead0::Bf16(t) => t,
            StepRead0::Fp8(..) => unreachable!("expected BF16 wide read"),
        }
    }
}

/// The routed experts of one MoE block between `Forward::moe_experts` and `Forward::moe_latent_out`.
struct Experts {
    ids: TensorId,
    weights: TensorId,
    plan: Option<TensorId>,
    rest: ExpertsRest,
    /// `latent_out` (for MME or tapped graphs) or `latent_normed` (when combine + RMSNorm are fused).
    out: TensorId,
}

enum ExpertsRest {
    /// The second GEMM, split across MME stages (`partials` already computed for chunks `0..next_chunk`).
    Down { act: TensorId, w2: TensorId, s2: TensorId, total: u64, next_chunk: u64, partials: Vec<TensorId> },
    /// The second GEMM's combine, from its partial sums.
    Combine(Vec<TensorId>),
    /// Nothing: the MME ran both GEMMs.
    Norm,
}

/// Builds the graph of one step: a window of tokens for each of its sequences.
#[derive(Debug)]
pub struct Forward<'a> {
    cfg: &'a Config,
    graph: Graph,
    shape: StepShape,
    tokens: u64,
    pool: Pool,
    taps: Taps,
    /// The per-sequence positions and cache rows: `seqs`, or `mtp.seqs` in a draft pass.
    seqs: &'static str,
    exact_selection: bool,
}

impl<'a> Forward<'a> {
    pub fn new(cfg: &'a Config, graph: Graph, shape: StepShape, pool: Pool, taps: Taps) -> Result<Forward<'a>> {
        let StepShape { sequences, window, context } = shape;
        let whole = context.is_multiple_of(CONTEXT_STEP);
        if !whole || context < window || context > MAX_CONTEXT || sequences == 0 || window == 0 {
            let limits = format!("a multiple of {CONTEXT_STEP}, from W to {MAX_CONTEXT}");
            return Err(Error::Config(format!("step {shape:?}: context {limits}")));
        }
        let tokens = shape.tokens() as u64;
        Ok(Forward { cfg, graph, shape, tokens, pool, taps, seqs: "seqs", exact_selection: false })
    }

    /// Rank the indexer's keys by their FP32 scores in every shape. Prompt chunks over more than one page otherwise
    /// rank BF16 scores of BF16 dot products ([`smqa::dsa_select_prefill`]).
    pub fn exact_selection(&mut self, exact: bool) {
        self.exact_selection = exact;
    }

    pub fn into_graph(self) -> Graph {
        self.graph
    }

    fn weight(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<TensorId> {
        let shape: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
        Ok(self.graph.external(name, dtype, &shape)?)
    }

    /// The e4m3 cache `<prefix>_cache` / `<prefix>_scales` of `width` values per position, every page.
    fn fp8_cache(&mut self, prefix: &str, width: usize) -> Result<smqa::Fp8Cache> {
        let rows = self.pool.pages * PAGE_ROWS;
        Ok(smqa::Fp8Cache {
            values: self.weight(&format!("{prefix}_cache"), DType::U8, &[rows, width])?,
            scales: self.weight(&format!("{prefix}_scales"), DType::F32, &[rows, width / smqa::GROUP])?,
        })
    }

    /// The transposed block-contiguous fp8_143 index cache `[pages, 64, 128, 256]` and scales `[pages, 16384]`.
    fn index_cache(&mut self, prefix: &str) -> Result<smqa::Fp8Cache> {
        let p = self.pool.pages;
        Ok(smqa::Fp8Cache {
            values: self.weight(
                &format!("{prefix}_cache"),
                DType::F8E4M3,
                &[p, PAGE_ROWS / CACHE_TILE, smqa::GROUP, CACHE_TILE],
            )?,
            scales: self.weight(&format!("{prefix}_scales"), DType::F32, &[p, PAGE_ROWS])?,
        })
    }

    /// An external tensor several layers bind, created on first use.
    fn shared(&mut self, name: &str, dtype: DType, shape: &[u64]) -> Result<TensorId> {
        match self.graph.find(name) {
            Some(id) => Ok(id),
            None => Ok(self.graph.external(name, dtype, shape)?),
        }
    }

    fn activation(&mut self, name: &str, dtype: DType, shape: &[u64], always: bool) -> Result<TensorId> {
        if self.taps == Taps::All || always {
            Ok(self.graph.external(name, dtype, shape)?)
        } else {
            Ok(self.graph.internal(name, dtype, shape)?)
        }
    }

    fn rows(&mut self, name: &str, width: usize, always: bool) -> Result<TensorId> {
        let shape = [self.tokens, width as u64];
        self.activation(name, DType::BF16, &shape, always)
    }

    fn streams(&mut self, name: &str, always: bool) -> Result<TensorId> {
        let shape = [self.tokens, wide::STREAMS as u64, self.cfg.dim as u64];
        self.activation(name, DType::BF16, &shape, always || self.taps == Taps::Streams)
    }

    /// The whole text model on the token ids `ids` i32 `[T, 1]`: embedding (weight `embed` `[V, D]`), every block, and
    /// the output head (weight `lm_head` `[V, D]`). Returns the logits `final.logits` f32 `[T, V]`, never rounded.
    pub fn model(&mut self, logits: Logits) -> Result<TensorId> {
        self.model_from("ids", 1, logits)
    }

    /// The speculative step: [`Forward::model`] with logits of every token, on ids `verify.ids` i32
    /// `[T, VERIFY_ID_STRIDE]` (token `t` at `[t, 0]`), and the greedy token after each, `final.ids` i32 `[T]`.
    pub fn verify(&mut self) -> Result<TensorId> {
        let logits = self.model_from("verify.ids", VERIFY_ID_STRIDE, Logits::All)?;
        self.greedy(logits)
    }

    /// The greedy token of each row of `logits` `[R, V]`: `final.ids` i32 `[R]`, plus on-device candidate filtering
    /// into `final.sample` i32 `[R, SAMPLE_ROW_WORDS]` controlled by `sample.params` f32 `[R, 4]`.
    pub fn greedy(&mut self, logits: TensorId) -> Result<TensorId> {
        let rows = self.graph.spec(logits).shape[0];
        let params = self.shared("sample.params", DType::F32, &[rows, sample::SAMPLE_PARAMS_COLS as u64])?;
        let ids = self.graph.external("final.ids", DType::I32, &[rows])?;
        let sample_out = self.graph.external("final.sample", DType::I32, &[rows, sample::SAMPLE_ROW_WORDS as u64])?;
        sample::argmax_and_filter(&mut self.graph, logits, params, ids, sample_out)?;
        Ok(ids)
    }

    fn model_from(&mut self, ids: &str, stride: usize, logits: Logits) -> Result<TensorId> {
        let (t, d, v) = (self.tokens, self.cfg.dim, self.cfg.vocab);
        let ids = self.graph.external(ids, DType::I32, &[t, stride as u64])?;
        let table = self.weight("embed", DType::BF16, &[v, d])?;
        let image = self.graph.external("image", DType::BF16, &[t, d as u64])?;
        let streams = self.streams("streams_in", false)?;
        embed::embed(&mut self.graph, ids, table, image, streams)?;
        let (_, read0, _) = self.run(streams, 0..self.cfg.blocks.len())?;
        let hidden = read0.bf16();
        let (hidden, rows) = match logits {
            Logits::All => (hidden, t),
            Logits::Last => self.last_rows(hidden, "final.hidden_last")?,
        };
        let head = self.weight("lm_head", DType::BF16, &[v, d])?;
        let logits = self.activation("final.logits", DType::F32, &[rows, v as u64], true)?;
        self.graph.gemm(hidden, head, logits, false, true)?;
        Ok(logits)
    }

    /// Quantizes `x` bf16 `[T, k]` per row to continuous native `fp8_143` `[T, k]` + `f32 [T]`.
    fn quant_fp8(&mut self, x: TensorId, k: usize, name: &str) -> Result<(TensorId, TensorId)> {
        let q = self.graph.internal(&format!("{name}.f8"), DType::F8E4M3, &[self.tokens, k as u64])?;
        let s = self.graph.internal(&format!("{name}.s"), DType::F32, &[self.tokens])?;
        fp8_gemm::act_quant(&mut self.graph, x, q, s)?;
        Ok((q, s))
    }

    /// Per-channel W8A8 FP8 linear `out = bf16((act_f8 @ w.fp8^T) * (s_a * w.scales))`.
    #[expect(clippy::too_many_arguments, reason = "explicit weight, scratch and output names")]
    fn gemm_fp8_bf16(
        &mut self,
        act_f8: TensorId,
        s_a: TensorId,
        weight: &str,
        scratch: &str,
        n: usize,
        k: usize,
        out_name: &str,
    ) -> Result<TensorId> {
        let w8 = self.weight(&format!("{weight}.fp8"), DType::F8E4M3, &[n, k])?;
        let sb = self.weight(&format!("{weight}.scales"), DType::F32, &[n])?;
        let raw = self.graph.internal(&format!("{scratch}.raw"), DType::F32, &[self.tokens, n as u64])?;
        self.graph.gemm(act_f8, w8, raw, false, true)?;
        let out = self.rows(out_name, n, false)?;
        fp8_gemm::rescale_bf16(&mut self.graph, raw, s_a, sb, out)?;
        Ok(out)
    }

    /// The last row of each sequence's window of `rows` `[T, D]`, and their count (B).
    fn last_rows(&mut self, rows: TensorId, name: &str) -> Result<(TensorId, u64)> {
        let StepShape { sequences, window, .. } = self.shape;
        match (sequences, window) {
            (_, 1) => Ok((rows, sequences as u64)),
            (1, w) => {
                let last = self.graph.internal(name, DType::BF16, &[1, self.cfg.dim as u64])?;
                self.graph.slice_rows(rows, last, w as u64 - 1)?;
                Ok((last, 1))
            }
            _ => Err(Error::Config(format!("last rows of {:?}: one sequence, or one token each", self.shape))),
        }
    }

    /// One pass of the MTP draft layer (mtp_tokenizer_api.md §A.3), as block `n = cfg.blocks.len()` with its own
    /// caches: `mtp.hidden` `[T, D]` (the target's final hidden states, or the previous pass's output) paired with the
    /// tokens after them, `mtp.ids` `[T]`, at the positions and cache rows of `mtp.seqs`. With `draft` it returns
    /// `mtp.out` `[T, D]` and each sequence's greedy draft `mtp.draft` i32 `[B]`. Without, it only stores the tokens'
    /// keys and values in the layer's caches, its whole state: no selection, attention or experts.
    ///
    /// ```text
    /// x0 = linear([norm_e(embed(ids)) | norm_h(hidden)]);  r1 = x0 + attention(norm(x0))
    /// out = norm((routed + shared) + r1)  with the MoE router and latent input reading norm(x0), the shared expert norm(r1)
    /// ```
    pub fn mtp(&mut self, draft: bool) -> Result<Option<(TensorId, TensorId)>> {
        if self.cfg.mtp.is_none() {
            return Err(Error::Config("the checkpoint has no MTP layer".into()));
        }
        let b = self.cfg.blocks.len();
        let (t, d, v, eps) = (self.tokens, self.cfg.dim, self.cfg.vocab, self.cfg.norm_eps);
        self.seqs = "mtp.seqs";
        let input = mtp::Input {
            ids: self.graph.external("mtp.ids", DType::I32, &[t])?,
            table: self.weight("embed", DType::BF16, &[v, d])?,
            hidden: self.graph.external("mtp.hidden", DType::BF16, &[t, d as u64])?,
            norm_e: self.weight("mtp.norm_e", DType::BF16, &[d])?,
            norm_h: self.weight("mtp.norm_h", DType::BF16, &[d])?,
            out: self.rows("mtp.input", 2 * d, false)?,
        };
        mtp::input(&mut self.graph, &input, eps)?;
        let linear = self.weight("mtp.linear", DType::BF16, &[d, 2 * d])?;
        let x0 = self.rows("mtp.x0", d, false)?;
        self.graph.gemm(input.out, linear, x0, false, true)?;

        let norm_of = |fwd: &mut Self, point: ReadPoint| fwd.weight(&point.norm_name(), DType::BF16, &[d]);
        if !draft {
            let xn = self.rows(&ReadPoint::Attention(b).tensor_name(), d, false)?;
            let w = norm_of(self, ReadPoint::Attention(b))?;
            norm::rms_norm(&mut self.graph, x0, w, xn, eps)?;
            let seqs = self.mqa_seqs()?;
            let kv_idx = self.project_kv_idx(b, xn)?;
            self.store_projected_kv(b, kv_idx, seqs)?;
            self.store_projected_index(b, kv_idx, seqs)?;
            return Ok(None);
        }
        // Compute both norms of x0 (and q_norm for full-DSA drafts) before starting the routed experts so
        // sparse_mqa's MME projections overlap moe_up, and run moe_down under shared_expert.
        let sc = self.rows(&ReadPoint::Shortcut(b).tensor_name(), d, false)?;
        let w = norm_of(self, ReadPoint::Shortcut(b))?;
        norm::rms_norm(&mut self.graph, x0, w, sc, eps)?;
        let xn = self.rows(&ReadPoint::Attention(b).tensor_name(), d, false)?;
        let w = norm_of(self, ReadPoint::Attention(b))?;
        norm::rms_norm(&mut self.graph, x0, w, xn, eps)?;
        let qn = if self.shape.draft_window().is_some() { None } else { Some(self.index_q_norm(b, xn)?) };
        let mut experts = self.moe_experts(b, sc)?;
        let attention = self.sparse_mqa(b, xn, qn)?;
        let split_down = self.tokens < moe::MME_THRESHOLD
            && self.taps != Taps::All
            && moe::down_chunks(self.cfg.moe.expert_hidden as u64) == 4;
        if split_down {
            // Overlap chunks 0..2 with mixer_out (12.5 us MME).
            self.advance_moe_down(&mut experts, 2, ".a")?;
        }
        let r1 = self.rows(&format!("block.{b}.streams_mid"), d, false)?;
        let fi = self.rows(&ReadPoint::Ffn(b).tensor_name(), d, false)?;
        let w = norm_of(self, ReadPoint::Ffn(b))?;
        norm::add_rms_norm(&mut self.graph, &[attention, x0], w, r1, fi, eps)?;
        let (shared, routed) = if split_down {
            self.shared_and_routed(b, fi, &mut experts, 2)?
        } else {
            let shared = self.shared_expert(b, fi)?;
            let yn = self.moe_latent_out(b, &experts)?;
            (shared, self.latent_up(b, yn)?)
        };
        let sum = self.rows(&format!("block.{b}.streams"), d, false)?;
        let out = self.rows("mtp.out", d, true)?;
        let w = self.weight("mtp.norm", DType::BF16, &[d])?;
        norm::add_rms_norm(&mut self.graph, &[routed, shared, r1], w, sum, out, eps)?;

        let (last, rows) = self.last_rows(out, "mtp.out_last")?;
        // Both scales are constant over a vocabulary row, so the argmax is invariant.
        let quant = self.graph.internal("mtp.last_fp8", DType::F8E4M3, &[rows, d as u64])?;
        mtp::quantize(&mut self.graph, last, quant)?;
        // A contiguous prefix reads 480 MiB instead of 768 MiB per draft without remapping IDs.
        let v = if self.tokens == 1 && self.taps != Taps::All { v.min(163_840) } else { v };
        let head = self.weight("lm_head.fp8", DType::F8E4M3, &[v, d])?;
        let logits = self.graph.internal("mtp.logits", DType::F32, &[rows, v as u64])?;
        self.graph.gemm(quant, head, logits, false, true)?;
        let draft = self.graph.external("mtp.draft", DType::I32, &[rows])?;
        sample::argmax(&mut self.graph, logits, draft)?;
        Ok(Some((out, draft)))
    }

    /// The forward pass of `blocks` from the external tensor `streams_in` `[T, 3, D]`. Returns the final streams and
    /// the last step's reads, which are always external.
    pub fn blocks(&mut self, blocks: Range<usize>) -> Result<(TensorId, Vec<TensorId>)> {
        let streams = self.streams("streams_in", true)?;
        let (out, read0, read1) = self.run(streams, blocks)?;
        let mut reads = vec![read0.bf16()];
        reads.extend(read1);
        Ok((out, reads))
    }

    fn run(&mut self, mut streams: TensorId, blocks: Range<usize>) -> Result<(TensorId, StepRead0, Option<TensorId>)> {
        let steps = steps(self.cfg, blocks.clone());
        let last = steps.len() - 1;
        let (_, mut read0, mut read1) = self.step(&steps[0], streams, None, steps.len() == 1)?;
        let mut next = 1;
        for b in blocks {
            self.graph.boundary();
            let block = &self.cfg.blocks[b];
            // For sparse-MQA + MoE blocks, compute q_norm before moe_up so idx.qi runs alongside wq/wkv_idx.
            let pre_qn = if block.mixer == Mixer::SparseMqa && block.ffn == Ffn::Moe {
                Some(self.index_q_norm(b, read0.bf16())?)
            } else {
                None
            };
            // Split moe_down's 4 input chunks across mixer_out / shared_ffn.w1 / shared_ffn.w2 so those MME GEMMs
            // overlap TPC work. For T>=3 keep moe_down_paired unsplit (single 24-TPC launch overlapping shared.w2)
            // because Synapse SRAM bundles defer earlier splits past shared.w1 anyway.
            let can_split = self.tokens < moe::MME_THRESHOLD
                && self.taps != Taps::All
                && moe::down_chunks(self.cfg.moe.expert_hidden as u64) == 4;
            let (mixer_out_chunks, shared_h_chunks) = match (can_split, self.tokens, block.mixer) {
                (true, 1, Mixer::SparseMqa) => (2u64, 2u64),
                (true, 1, Mixer::Gdp) => (1, 2),
                (true, 2, _) => (1, 1),
                _ => (0, 0),
            };
            // On chunked prefill GDP+MoE blocks, create GDP before routed MoE so GDP's TPC stages (conv/prep/solve/
            // state) overlap MoE's MME batch_gemms instead of serializing behind MoE's TPC kernels in creation order.
            let gdp_first = self.shape.gdp_chunks() && block.mixer == Mixer::Gdp && block.ffn == Ffn::Moe;
            let (mut experts, update) = if gdp_first {
                let update = self.gdp(b, read0)?;
                let sc = read1.expect("an MoE block reads its shortcut");
                (Some(self.moe_experts(b, sc)?), update)
            } else {
                let experts = match (block.ffn, read1) {
                    (Ffn::Moe, Some(sc)) => Some(self.moe_experts(b, sc)?),
                    (Ffn::Moe, None) => unreachable!("an MoE block reads its shortcut"),
                    _ => None,
                };
                let update = match block.mixer {
                    Mixer::Gdp => self.gdp(b, read0)?,
                    Mixer::SparseMqa => self.sparse_mqa(b, read0.bf16(), pre_qn)?,
                };
                (experts, update)
            };
            if let Some(x) = experts.as_mut()
                && mixer_out_chunks > 0
            {
                self.advance_moe_down(x, mixer_out_chunks, ".a")?;
            }
            let (s, r0, r1) = self.step(&steps[next], streams, Some((update, None)), next == last)?;
            (streams, read0, read1, next) = (s.expect("a write step"), r0, r1, next + 1);
            if block.ffn == Ffn::None {
                continue;
            }
            let fi = read0.bf16();
            let update = match (block.ffn, experts.as_mut()) {
                (Ffn::Dense, _) => (self.dense_ffn(b, fi)?, None),
                (Ffn::Moe, Some(x)) if can_split => {
                    let (shared, routed) = self.shared_and_routed(b, fi, x, shared_h_chunks)?;
                    (routed, Some(shared))
                }
                (Ffn::Moe, Some(x)) => {
                    let shared = self.shared_expert(b, fi)?;
                    let yn = self.moe_latent_out(b, x)?;
                    (self.latent_up(b, yn)?, Some(shared))
                }
                _ => unreachable!("routed experts exist exactly for MoE blocks"),
            };
            let (s, r0, r1) = self.step(&steps[next], streams, Some(update), next == last)?;
            (streams, read0, read1, next) = (s.expect("a write step"), r0, r1, next + 1);
        }
        Ok((streams, read0, read1))
    }

    /// One wide-residual step; returns the new streams (if writing), read 0 (BF16 or fused FP8), and optional read 1.
    fn step(
        &mut self,
        step: &Step,
        streams: TensorId,
        update: Option<(TensorId, Option<TensorId>)>,
        last: bool,
    ) -> Result<(Option<TensorId>, StepRead0, Option<TensorId>)> {
        let d = self.cfg.dim;
        let coeffs = self.weight(&format!("{}.coeffs", step.name()), DType::F32, &[wide::COEFFS])?;
        let write = match (step.write, update) {
            (Some(_), Some((update, extra))) => {
                let name = step.streams_name(self.cfg).expect("a write step");
                Some(wide::Write { update, extra, new_streams: self.streams(&name, last)? })
            }
            (None, None) => None,
            _ => unreachable!("a step writes exactly when it has an update"),
        };
        let p0 = step.reads[0];
        let norm0 = self.weight(&p0.norm_name(), DType::BF16, &[d])?;
        let base0 = p0.tensor_name();
        let quant0 = self.taps != Taps::All
            && !last
            && matches!(p0, ReadPoint::Attention(b) if b < self.cfg.blocks.len() && self.cfg.blocks[b].mixer == Mixer::Gdp);
        let (r0_out, step_r0) = if quant0 {
            let f8 = self.graph.internal(&format!("{base0}.f8"), DType::F8E4M3, &[self.tokens, d as u64])?;
            let sc = self.graph.internal(&format!("{base0}.s"), DType::F32, &[self.tokens])?;
            (wide::ReadOut::Fp8 { values: f8, scales: sc }, StepRead0::Fp8(f8, sc))
        } else {
            let bf = self.rows(&base0, d, last)?;
            (wide::ReadOut::Bf16(bf), StepRead0::Bf16(bf))
        };
        let read0 = wide::Read0 { norm: norm0, eps: self.cfg.norm_eps, out: r0_out };
        let read1 = match step.reads.get(1) {
            Some(&p1) => {
                let norm = self.weight(&p1.norm_name(), DType::BF16, &[d])?;
                let out = self.rows(&p1.tensor_name(), d, last)?;
                Some(wide::Read { norm, eps: self.cfg.norm_eps, out })
            }
            None => None,
        };
        wide::step_quant(&mut self.graph, streams, coeffs, write, read0, read1)?;
        Ok((write.map(|w| w.new_streams), step_r0, read1.map(|r| r.out)))
    }

    /// The GDP mixer of block `b` on its normed input `xn`.
    fn gdp(&mut self, b: usize, xn: StepRead0) -> Result<TensorId> {
        let g = self.cfg.gdp;
        let d = self.cfg.dim;
        let (proj_w, conv_w) = (g.proj_channels().next_multiple_of(128), g.conv_channels());
        let w = format!("b{b}.gdp");
        let (xn_f8, s_xn) = match xn {
            StepRead0::Fp8(f8, sc) => (f8, sc),
            StepRead0::Bf16(bf) => self.quant_fp8(bf, d, &format!("block.{b}.gdp.xn"))?,
        };
        let proj = self.gemm_fp8_bf16(
            xn_f8,
            s_xn,
            &format!("{w}.proj"),
            &format!("block.{b}.gdp.proj"),
            proj_w,
            d,
            &format!("block.{b}.gdp.proj"),
        )?;
        let (bs, ws) = (self.shape.sequences as u64, self.shape.window as u64);
        let proj3 = self.graph.internal(&format!("block.{b}.gdp.proj3"), DType::BF16, &[bs, ws, proj_w as u64])?;
        self.graph.reshape(proj, proj3)?;

        let slots = self.shared("slots", DType::I32, &[bs, 2])?;
        let pool = self.pool.slots * STATE_SLOTS;
        let qkv3 = self.activation(&format!("block.{b}.gdp.qkv"), DType::BF16, &[bs, ws, conv_w as u64], false)?;
        let gates =
            self.activation(&format!("block.{b}.gdp.gates"), DType::F32, &[bs, ws, gdp::GATES as u64], false)?;
        let front = gdp::Front {
            proj: proj3,
            logit_col: conv_w + g.gate_channels(),
            weight: self.weight(&format!("{w}.conv"), DType::BF16, &[g.conv, conv_w])?,
            a_log: self.weight(&format!("{w}.a_log"), DType::F32, &[g.heads])?,
            dt_bias: self.weight(&format!("{w}.dt_bias"), DType::F32, &[g.heads])?,
            slots,
            state: self.weight(&format!("{w}.conv_state"), DType::BF16, &[pool, g.conv - 1, conv_w])?,
            snapshots: STATE_SLOTS,
            qkv: qkv3,
            gates,
        };
        gdp::front(&mut self.graph, &front)?;

        let gated = g.gate_channels();
        let core3 = self.graph.internal(&format!("block.{b}.gdp.normed3"), DType::BF16, &[bs, ws, gated as u64])?;
        let recurrent = gdp::Recurrent {
            qkv: qkv3,
            proj: proj3,
            gate_col: conv_w,
            gates,
            norm: self.weight(&format!("{w}.o_norm"), DType::BF16, &[gated])?,
            eps: self.cfg.norm_eps,
            slots,
            state: self.weight(&format!("{w}.state"), DType::F32, &[pool, g.heads, g.qk_dim, g.v_dim])?,
            snapshots: STATE_SLOTS,
            out: core3,
        };
        if self.shape.gdp_chunks() {
            gdp::prefill(&mut self.graph, &recurrent)?;
        } else {
            gdp::recurrent(&mut self.graph, &recurrent)?;
        }
        let core = self.rows(&format!("block.{b}.gdp.normed"), gated, false)?;
        self.graph.reshape(core3, core)?;

        let wo = self.weight(&format!("{w}.wo"), DType::BF16, &[d, gated])?;
        let out = self.rows(&format!("block.{b}.mixer_out"), d, false)?;
        self.graph.gemm(core, wo, out, false, true)?;
        Ok(out)
    }

    /// The sparse-MQA mixer of block `b` on its normed input `xn` (sparse_mqa.md §7). The new tokens' K/V and indexer
    /// keys go into the caches first, so each token attends to its own.
    fn sparse_mqa(&mut self, b: usize, xn: TensorId, pre_qn: Option<TensorId>) -> Result<TensorId> {
        let a = self.cfg.attention;
        let (d, l, width) = (self.cfg.dim, self.shape.context as u64, a.heads * a.head_dim);
        let (w, tap) = (format!("b{b}.smqa"), format!("block.{b}.smqa"));
        let seqs = self.mqa_seqs()?;

        let wq = self.weight(&format!("{w}.wq"), DType::BF16, &[width, d])?;
        let q = self.rows(&format!("{tap}.q"), width, false)?;
        self.graph.gemm(xn, wq, q, false, true)?;
        let kv_idx = self.project_kv_idx(b, xn)?;
        let (list, count) = self.select(b, xn, kv_idx, pre_qn, seqs)?;
        let kv_cache = self.store_projected_kv(b, kv_idx, seqs)?;
        let attn = self.rows(&format!("{tap}.attn_out"), width, false)?;
        let sm_scale_log2 = ((a.head_dim as f64).powf(-0.5) * std::f64::consts::LOG2_E) as f32;
        if self.shape.attention_prefill() {
            smqa::attend_prefill(&mut self.graph, q, kv_cache, seqs, list, count, l as usize, attn, sm_scale_log2)?;
        } else {
            smqa::attend(&mut self.graph, q, kv_cache, list, count, attn, sm_scale_log2)?;
        }
        let wo = self.weight(&format!("{w}.wo"), DType::BF16, &[d, width])?;
        let out = self.rows(&format!("block.{b}.mixer_out"), d, false)?;
        self.graph.gemm(attn, wo, out, false, true)?;
        Ok(out)
    }

    /// The per-sequence positions and cache rows of the step's tokens.
    fn mqa_seqs(&mut self) -> Result<TensorId> {
        let shape = [self.shape.sequences as u64, 1 + pages(self.shape.context) as u64];
        self.shared(self.seqs, DType::I32, &shape)
    }

    /// The new tokens' stacked K, V, indexer K and indexer head weights of block `b`, `[T, 2 DH + DI + HI]`.
    fn project_kv_idx(&mut self, b: usize, xn: TensorId) -> Result<TensorId> {
        let a = self.cfg.attention;
        let (d, width) = (self.cfg.dim, 2 * a.head_dim + a.index_head_dim + a.index_heads);
        let wkv = self.weight(&format!("b{b}.smqa.wkv_idx"), DType::BF16, &[width, d])?;
        let kv = self.rows(&format!("block.{b}.smqa.kv_idx"), width, false)?;
        self.graph.gemm(xn, wkv, kv, false, true)?;
        Ok(kv)
    }

    /// [`Self::project_kv_idx`]'s K/V columns `[0, 2 DH)` into block `b`'s cache. Returns the updated cache.
    fn store_projected_kv(&mut self, b: usize, kv_idx: TensorId, seqs: TensorId) -> Result<smqa::Fp8Cache> {
        let cache = self.fp8_cache(&format!("b{b}.smqa.kv"), 2 * self.cfg.attention.head_dim)?;
        Ok(smqa::fp8_store(&mut self.graph, kv_idx, seqs, cache)?)
    }

    /// LayerNorm of `xn` for the indexer query (`block.<b>.idx.q_norm`).
    fn index_q_norm(&mut self, b: usize, xn: TensorId) -> Result<TensorId> {
        let a = self.cfg.attention;
        let d = self.cfg.dim;
        let (w, itap) = (format!("b{b}.smqa"), format!("block.{b}.idx"));
        let (qn_w, qn_b) = (
            self.weight(&format!("{w}.q_norm.w"), DType::BF16, &[d])?,
            self.weight(&format!("{w}.q_norm.b"), DType::BF16, &[d])?,
        );
        let qn = self.rows(&format!("{itap}.q_norm"), d, false)?;
        norm::layer_norm(&mut self.graph, xn, qn_w, qn_b, qn, a.index_norm_eps)?;
        Ok(qn)
    }

    /// [`Self::project_kv_idx`]'s indexer K columns `[2 DH, 2 DH + DI)` into block `b`'s index cache.
    fn store_projected_index(&mut self, b: usize, kv_idx: TensorId, seqs: TensorId) -> Result<smqa::Fp8Cache> {
        let a = self.cfg.attention;
        let (kv_w, di) = (2 * a.head_dim, a.index_head_dim);
        let (w, itap) = (format!("b{b}.smqa"), format!("block.{b}.idx"));
        let (kn_w, kn_b) = (
            self.weight(&format!("{w}.k_norm.w"), DType::BF16, &[di])?,
            self.weight(&format!("{w}.k_norm.b"), DType::BF16, &[di])?,
        );
        let kn = self.rows(&format!("{itap}.k_norm"), di, false)?;
        norm::layer_norm_slice(&mut self.graph, kv_idx, kv_w, kn_w, kn_b, kn, a.index_norm_eps)?;
        let index_cache = self.index_cache(&format!("{w}.index"))?;
        Ok(smqa::index_store(&mut self.graph, kn, seqs, index_cache)?)
    }

    /// The indexer of block `b`: stores the new tokens' keys and selects each token's cache rows. Returns the rows
    /// `[T, K]` and their counts `[T]`, or instead of the counts the membership mask `[T, L]` of a one-page prefill.
    fn select(
        &mut self,
        b: usize,
        xn: TensorId,
        kv_idx: TensorId,
        pre_qn: Option<TensorId>,
        seqs: TensorId,
    ) -> Result<(TensorId, TensorId)> {
        let a = self.cfg.attention;
        let (t, d, l) = (self.tokens, self.cfg.dim, self.shape.context as u64);
        let (hi, di) = (a.index_heads, a.index_head_dim);
        let (w, itap) = (format!("b{b}.smqa"), format!("block.{b}.idx"));
        // Continue storing the index for subsequent steps that use full DSA.
        let window = (b == self.cfg.blocks.len()).then(|| self.shape.draft_window()).flatten();
        let qi = if window.is_some() {
            None
        } else {
            let qn = match pre_qn {
                Some(qn) => qn,
                None => self.index_q_norm(b, xn)?,
            };
            let wq_b = self.weight(&format!("{w}.wq_b"), DType::BF16, &[hi * di, d])?;
            let qi = self.rows(&format!("{itap}.qi"), hi * di, false)?;
            self.graph.gemm(qn, wq_b, qi, false, true)?;
            Some(qi)
        };
        let index_cache = self.store_projected_index(b, kv_idx, seqs)?;
        let Some(qi) = qi else {
            let list = self.graph.internal("mtp.window", DType::I32, &[1, window.expect("windowed draft")])?;
            let count = self.graph.internal("mtp.count", DType::I32, &[1])?;
            mtp::window(&mut self.graph, seqs, list, count)?;
            return Ok((list, count));
        };

        let weight_scale = ((di as f64).powf(-0.5) * (hi as f64).powf(-0.5)) as f32;
        let iq_f8 = self.graph.internal(&format!("{itap}.iq_f8"), DType::F8E4M3, &[t * hi as u64, di as u64])?;
        let w_eff = self.graph.internal(&format!("{itap}.w_eff"), DType::F32, &[t, hi as u64])?;
        let w_col = 2 * a.head_dim + di;
        smqa::index_q_quant_slice(&mut self.graph, qi, kv_idx, w_col, iq_f8, w_eff, weight_scale)?;
        let selection = self.taps == Taps::Selection;
        let list = self.activation(&format!("{itap}.list"), DType::I32, &[t, a.index_topk as u64], selection)?;
        // The context holds more keys than the indexer keeps.
        let sparse = l > a.index_topk as u64;
        let count = if self.shape.attention_prefill() && sparse && smqa::dense_prefill(l as usize) {
            self.graph.internal(&format!("{itap}.mask"), DType::I32, &[t, l])?
        } else {
            self.activation(&format!("{itap}.count"), DType::I32, &[t], selection)?
        };
        let scan = self.exact_selection && pages(l as usize) > 1;
        if self.shape.selection_prefill() && sparse && !scan {
            smqa::dsa_select_prefill(&mut self.graph, iq_f8, w_eff, index_cache, seqs, l as usize, list, count)?;
        } else {
            smqa::dsa_select_fused(&mut self.graph, iq_f8, w_eff, index_cache, seqs, l as usize, list, count)?;
        }
        Ok((list, count))
    }

    fn dense_ffn(&mut self, b: usize, fi: TensorId) -> Result<TensorId> {
        let (weights, scratch, out) = (format!("b{b}.ffn"), format!("block.{b}.ffn"), format!("block.{b}.ffn_out"));
        self.clamped_relu2_ffn(fi, &weights, &scratch, self.cfg.ffn_hidden, &out)
    }

    /// `w2 · relu2(w1 · x)` with weights `<weights>.w1` `[F, D]` and `<weights>.w2` `[D, F]`; intermediates are named
    /// `<scratch>.*`, the output `out`.
    fn clamped_relu2_ffn(
        &mut self,
        x: TensorId,
        weights: &str,
        scratch: &str,
        f: usize,
        out: &str,
    ) -> Result<TensorId> {
        let d = self.cfg.dim;
        let w1 = self.weight(&format!("{weights}.w1"), DType::BF16, &[f, d])?;
        let h = self.rows(&format!("{scratch}.h"), f, false)?;
        self.graph.gemm(x, w1, h, false, true)?;
        let a = self.rows(&format!("{scratch}.act"), f, false)?;
        ffn::clamped_relu2(&mut self.graph, h, a, self.cfg.clamp_scale)?;
        let w2 = self.weight(&format!("{weights}.w2"), DType::BF16, &[d, f])?;
        let out = self.rows(out, d, false)?;
        self.graph.gemm(a, w2, out, false, true)?;
        Ok(out)
    }

    /// The routed half of the latent MoE of block `b` (moe_quant.md §3) up to the experts' first GEMM.
    fn moe_experts(&mut self, b: usize, sc: TensorId) -> Result<Experts> {
        let m = self.cfg.moe;
        let (t, d) = (self.tokens, self.cfg.dim);
        let (e, j, l, f) = (m.experts, m.experts_per_token, m.latent, m.expert_hidden);
        let w = format!("b{b}.moe");
        let tap = format!("block.{b}.moe");

        // One GEMM yields the router logits and the latent input, which `moe::route` rounds.
        let gate_down = self.weight(&format!("{w}.gate_down"), DType::BF16, &[e + l, d])?;
        let pre = self.graph.internal(&format!("{tap}.pre"), DType::F32, &[t, (e + l) as u64])?;
        self.graph.gemm(sc, gate_down, pre, false, true)?;
        let bias = self.weight(&format!("{w}.bias"), DType::F32, &[e])?;
        let ids = self.activation(&format!("{tap}.router_ids"), DType::I32, &[t, j as u64], false)?;
        let weights = self.activation(&format!("{tap}.router_weights"), DType::F32, &[t, j as u64], false)?;
        let z = self.rows(&format!("{tap}.latent_in"), l, false)?;
        let live = self.shared("live", DType::I32, &[1])?;
        moe::route(&mut self.graph, pre, bias, live, ids, weights, z, m.routed_scale, self.shape.window as u32)?;
        let w1 = self.weight(&format!("{w}.w1"), DType::U8, &[e, l / 2, f])?;
        let s1 = self.weight(&format!("{w}.w1_scales"), DType::U8, &[e, l / 32, f])?;
        let w2 = self.weight(&format!("{w}.w2"), DType::U8, &[e, f / 2, l])?;
        let s2 = self.weight(&format!("{w}.w2_scales"), DType::U8, &[e, f / 32, l])?;
        let fuse_norm = t < moe::MME_THRESHOLD && self.taps != Taps::All;
        let out = self.rows(&format!("{tap}.{}", if fuse_norm { "latent_normed" } else { "latent_out" }), l, false)?;
        let (plan, rest) = if t >= moe::MME_THRESHOLD {
            moe::experts_mme(&mut self.graph, z, ids, weights, w1, s1, w2, s2, out, self.cfg.clamp_scale)?;
            (None, ExpertsRest::Norm)
        } else {
            let act = self.graph.internal(&format!("{tap}.act"), DType::BF16, &[t, j as u64, f as u64])?;
            let plan = if t >= 2 {
                let p = moe::pair(&mut self.graph, ids, e, &format!("{tap}.pair_plan"))?;
                moe::up_paired(&mut self.graph, z, p, w1, s1, act, self.cfg.clamp_scale)?;
                Some(p)
            } else {
                moe::up(&mut self.graph, z, ids, w1, s1, act, self.cfg.clamp_scale)?;
                None
            };
            let total = moe::down_chunks(f as u64);
            (plan, ExpertsRest::Down { act, w2, s2, total, next_chunk: 0, partials: Vec::new() })
        };
        Ok(Experts { ids, weights, plan, rest, out })
    }

    #[expect(clippy::too_many_arguments, reason = "forwards moe_down slice tensors and chunk bounds")]
    fn moe_down_slice(
        &mut self,
        act: TensorId,
        ids: TensorId,
        plan: Option<TensorId>,
        w2: TensorId,
        s2: TensorId,
        out: TensorId,
        s0: u64,
        count: u64,
        total: u64,
        tag: &str,
    ) -> Result<TensorId> {
        Ok(match plan {
            Some(p) => moe::down_partial_paired_slice(&mut self.graph, act, p, w2, s2, out, s0, count, total, tag)?,
            None => moe::down_partial_slice(&mut self.graph, act, ids, w2, s2, out, s0, count, total, tag)?,
        })
    }

    /// Emits `count` more chunks of `moe_down` in creation order right here so they overlap an enclosing MME GEMM.
    fn advance_moe_down(&mut self, x: &mut Experts, count: u64, tag: &str) -> Result<()> {
        let ExpertsRest::Down { act, w2, s2, total, next_chunk, .. } = &x.rest else {
            return Ok(());
        };
        let take = count.min(*total - *next_chunk);
        if take == 0 {
            return Ok(());
        }
        let (act, w2, s2, total, s0) = (*act, *w2, *s2, *total, *next_chunk);
        let partial = self.moe_down_slice(act, x.ids, x.plan, w2, s2, x.out, s0, take, total, tag)?;
        let ExpertsRest::Down { next_chunk, partials, .. } = &mut x.rest else { unreachable!() };
        partials.push(partial);
        *next_chunk += take;
        if *next_chunk == total {
            let done = std::mem::take(partials);
            x.rest = ExpertsRest::Combine(done);
        }
        Ok(())
    }

    /// Interleaves the shared expert (`w1`, `clamped_relu2`, `w2`) with the remaining chunks of `moe_down` and
    /// `moe_combine_norm` so both `shared_ffn.w1` and `shared_ffn.w2` overlap TPC work on the MME.
    fn shared_and_routed(
        &mut self,
        b: usize,
        fi: TensorId,
        x: &mut Experts,
        shared_h_chunks: u64,
    ) -> Result<(TensorId, TensorId)> {
        let (d, f) = (self.cfg.dim, self.cfg.moe.expert_hidden);
        let (weights, scratch) = (format!("b{b}.moe.shared"), format!("block.{b}.moe.shared_ffn"));
        let w1 = self.weight(&format!("{weights}.w1"), DType::BF16, &[f, d])?;
        let h = self.rows(&format!("{scratch}.h"), f, false)?;
        self.graph.gemm(fi, w1, h, false, true)?;
        if shared_h_chunks > 0 {
            self.advance_moe_down(x, shared_h_chunks, ".b")?;
        }
        let a = self.rows(&format!("{scratch}.act"), f, false)?;
        ffn::clamped_relu2(&mut self.graph, h, a, self.cfg.clamp_scale)?;
        let w2 = self.weight(&format!("{weights}.w2"), DType::BF16, &[d, f])?;
        let shared = self.rows(&format!("block.{b}.moe.shared"), d, false)?;
        self.graph.gemm(a, w2, shared, false, true)?;
        let yn = self.moe_latent_out(b, x)?;
        let routed = self.latent_up(b, yn)?;
        Ok((shared, routed))
    }

    /// The rest of the routed half: what is left of the experts' second GEMM and the normed latent output.
    fn moe_latent_out(&mut self, b: usize, x: &Experts) -> Result<TensorId> {
        let l = self.cfg.moe.latent;
        let latent_norm = self.weight(&format!("b{b}.moe.latent_norm"), DType::BF16, &[l])?;
        let fuse_norm = !matches!(x.rest, ExpertsRest::Norm) && self.taps != Taps::All;
        if fuse_norm {
            let partials = match &x.rest {
                ExpertsRest::Down { act, w2, s2, total, next_chunk, partials } => {
                    let mut all = partials.clone();
                    if *next_chunk < *total {
                        let tail = self.moe_down_slice(
                            *act,
                            x.ids,
                            x.plan,
                            *w2,
                            *s2,
                            x.out,
                            *next_chunk,
                            *total - *next_chunk,
                            *total,
                            ".c",
                        )?;
                        all.push(tail);
                    }
                    all
                }
                ExpertsRest::Combine(partials) => partials.clone(),
                ExpertsRest::Norm => unreachable!(),
            };
            debug_assert!(!partials.is_empty() && partials.len() <= 3);
            moe::combine_norm_parts(
                &mut self.graph,
                &partials,
                x.ids,
                x.weights,
                latent_norm,
                x.out,
                self.cfg.norm_eps,
            )?;
            return Ok(x.out);
        }
        match &x.rest {
            ExpertsRest::Down { act, w2, s2, total, .. } => {
                let partial = self.moe_down_slice(*act, x.ids, x.plan, *w2, *s2, x.out, 0, *total, *total, "")?;
                moe::combine(&mut self.graph, partial, x.ids, x.weights, x.out)?;
            }
            ExpertsRest::Combine(partials) => moe::combine(&mut self.graph, partials[0], x.ids, x.weights, x.out)?,
            ExpertsRest::Norm => {}
        }
        let yn = self.rows(&format!("block.{b}.moe.latent_normed"), l, false)?;
        norm::rms_norm(&mut self.graph, x.out, latent_norm, yn, self.cfg.norm_eps)?;
        Ok(yn)
    }

    fn latent_up(&mut self, b: usize, yn: TensorId) -> Result<TensorId> {
        let (d, l) = (self.cfg.dim, self.cfg.moe.latent);
        let up = self.weight(&format!("b{b}.moe.up"), DType::BF16, &[d, l])?;
        let routed = self.rows(&format!("block.{b}.moe.routed"), d, false)?;
        self.graph.gemm(yn, up, routed, false, true)?;
        Ok(routed)
    }

    fn shared_expert(&mut self, b: usize, fi: TensorId) -> Result<TensorId> {
        let tap = format!("block.{b}.moe");
        self.clamped_relu2_ffn(
            fi,
            &format!("b{b}.moe.shared"),
            &format!("{tap}.shared_ffn"),
            self.cfg.moe.expert_hidden,
            &format!("{tap}.shared"),
        )
    }
}
