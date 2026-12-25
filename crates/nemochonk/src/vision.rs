//! The Pixtral vision encoder and its patch-merge projector on the device (`docs/nemochonk/notes/vision.md` §3, §4):
//! an image's normalized pixels become one embedding row per `[IMG]` token.
//!
//! The encoder runs one image at a time, its patches padded to a bucket size. Every layer launches the same recipes
//! ([`Part`]) with its own weights. Padding patches are masked as keys and their rows are never read.
//!
//! Two layouts differ from the checkpoint's so that plain GEMMs and vector kernels suffice. Patches are ordered so
//! that the four of a merged token are adjacent ([`patch_order`]): the patch merge is then a reshape, with the
//! merging layer's columns reordered to match. The query and key projections' rows are reordered so that each head
//! holds its RoPE pairs as `[re × 64 | im × 64]`; a dot product does not depend on that order.

use std::collections::HashMap;

use checkpoint::{Checkpoint, Dtype};
use half::bf16;
use hpu::{Binding, DType, Device, DeviceBuffer, Graph, Recipe, Stream, Transfer};
use yage_kernels::{smqa, vit};

use crate::config::VisionConfig;
use crate::image::{MAX_SIZE, MERGE, PATCH, Pixels};
use crate::{Config, Error, Result};

/// Patch counts the recipes are compiled for; an image runs in the smallest that holds its patches.
pub(crate) const BUCKETS: [usize; 7] = [256, 1024, 2048, 4096, 6144, 8192, 12288];
/// The largest patch grid side: RoPE positions run to `MAX_SIZE / PATCH`.
pub const MAX_GRID: usize = MAX_SIZE / PATCH;
/// Values of a patch: three channels of `PATCH` by `PATCH` pixels.
pub(crate) const PATCH_VALUES: usize = 3 * PATCH * PATCH;
const BLOCK: usize = MERGE * MERGE;
/// RoPE angles of a head.
const ANGLES: usize = vit::HEAD / 2;
const EPS: f32 = 1e-5;
/// Score elements of one attention launch (all heads): bounds its workspace near 0.8 GB.
const SCORE_ELEMENTS: usize = 16 * 2048 * 4096;

/// The recipes of a bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Part {
    /// Patch embedding and `ln_pre`.
    Embed,
    /// A layer's attention norm, projections and RoPE.
    Project,
    /// Attention of one tile of queries.
    Attend,
    /// A layer's output projection, residual adds and FFN.
    Ffn,
    /// The projector: norm, patch merge and adapter.
    Merge,
}

const PARTS: [Part; 5] = [Part::Embed, Part::Project, Part::Attend, Part::Ffn, Part::Merge];

/// One launch: the bucket, the layer whose weights it uses, the query tile, and which buffer holds the residual.
#[derive(Clone, Copy, Debug)]
struct At {
    patches: usize,
    layer: usize,
    tile: usize,
    flip: usize,
}

/// The smallest bucket that holds `patches`.
pub fn bucket(patches: usize) -> Result<usize> {
    BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= patches)
        .ok_or_else(|| Error::Image(format!("{patches} patches: at most {}", BUCKETS[BUCKETS.len() - 1])))
}

/// Queries per attention launch (a tile) in a bucket of `patches`.
fn tile_rows(patches: usize, heads: usize) -> usize {
    let mut rows = patches;
    while heads * rows * patches > SCORE_ELEMENTS && rows.is_multiple_of(2) {
        rows /= 2;
    }
    rows
}

/// Layers to queue at a time in a bucket of `patches` when other work shares the device: about the time of a whole
/// image of [`BUCKETS`]`[2]` patches (attention grows with the square of the patches).
fn piece(layers: usize, patches: usize) -> usize {
    (layers * BUCKETS[2] * BUCKETS[2] / (patches * patches)).clamp(1, layers)
}

/// The patch grid position (row, column) of each patch in encoder order: merged tokens row-major, and the four
/// patches of a token top-left, top-right, bottom-left, bottom-right.
pub fn patch_order(ncols: usize, nrows: usize) -> Vec<(usize, usize)> {
    let mut order = Vec::with_capacity(ncols * nrows * BLOCK);
    for r in 0..nrows {
        for c in 0..ncols {
            for i in 0..MERGE {
                for j in 0..MERGE {
                    order.push((MERGE * r + i, MERGE * c + j));
                }
            }
        }
    }
    order
}

/// The patches of `pixels` in [`patch_order`], bf16 `[N, 588]`: each patch flattened channel, row, column, as the
/// patch convolution's weight is.
pub(crate) fn patches(pixels: &Pixels) -> Vec<bf16> {
    let (width, plane) = (pixels.width(), pixels.width() * pixels.height());
    let mut out = Vec::with_capacity(pixels.patches() * PATCH_VALUES);
    for (row, col) in patch_order(pixels.ncols, pixels.nrows) {
        for c in 0..3 {
            for y in 0..PATCH {
                let start = c * plane + (row * PATCH + y) * width + col * PATCH;
                out.extend(pixels.data[start..start + PATCH].iter().map(|&v| bf16::from_f32(v)));
            }
        }
    }
    out
}

/// cos and sin of the 64 RoPE angles of each patch in [`patch_order`], f32 `[N, 64]` each: 32 from its row at
/// frequencies `theta^(-j/64)` for even `j`, 32 from its column for odd `j`, all in f32 as the reference computes them.
pub fn angles(ncols: usize, nrows: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let freqs: Vec<f32> = (0..ANGLES).map(|j| 1.0 / (theta as f32).powf((2 * j) as f32 / vit::HEAD as f32)).collect();
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for (row, col) in patch_order(ncols, nrows) {
        let rows = freqs.iter().step_by(2).map(|f| row as f32 * f);
        let cols = freqs.iter().skip(1).step_by(2).map(|f| col as f32 * f);
        for angle in rows.chain(cols) {
            cos.push(f64::from(angle).cos() as f32);
            sin.push(f64::from(angle).sin() as f32);
        }
    }
    (cos, sin)
}

/// Rows of a projection `[heads * 128, K]` reordered so each head's pairs are `[re × 64 | im × 64]`.
fn split_pairs(weight: &[bf16], heads: usize) -> Vec<bf16> {
    let k = weight.len() / (heads * vit::HEAD);
    let mut out = Vec::with_capacity(weight.len());
    for h in 0..heads {
        for part in 0..2 {
            for pair in 0..ANGLES {
                out.extend_from_slice(&weight[(h * vit::HEAD + 2 * pair + part) * k..][..k]);
            }
        }
    }
    out
}

/// Columns of the merging layer `[D, 4 D]` reordered from channel-major (`d * 4 + block`) to patch-major
/// (`block * D + d`), the order of four adjacent patch rows.
fn patch_major(weight: &[bf16], hidden: usize) -> Vec<bf16> {
    let mut out = vec![bf16::ZERO; weight.len()];
    for (src, dst) in weight.chunks(BLOCK * hidden).zip(out.chunks_mut(BLOCK * hidden)) {
        for d in 0..hidden {
            for block in 0..BLOCK {
                dst[block * hidden + d] = src[d * BLOCK + block];
            }
        }
    }
    out
}

/// An image partway through the encoder: [`Vision::begin`], [`Vision::advance`], [`Vision::finish`].
#[derive(Debug)]
pub struct Encoding {
    at: At,
    /// Patches and embedding rows of the image.
    count: usize,
    rows: usize,
}

/// Receives a residual by name during [`Vision::encode`]; true makes the encoder go on from the values it left.
pub type Tap<'a> = &'a mut dyn FnMut(&str, &mut [bf16]) -> bool;

/// The encoder's weights, activations and recipes on the device.
#[derive(Debug)]
pub struct Vision {
    cfg: VisionConfig,
    /// The text model's width: the embedding rows'.
    dim: usize,
    device: Device,
    weights: HashMap<String, DeviceBuffer>,
    scratch: HashMap<&'static str, DeviceBuffer>,
    recipes: HashMap<(Part, usize), Recipe>,
}

impl Vision {
    /// Uploads the encoder's weights and allocates its activations for the largest bucket.
    pub fn load(cfg: &Config, ckpt: &Checkpoint, transfer: &mut Transfer, stream: &Stream) -> Result<Vision> {
        let vision = cfg.vision.ok_or_else(|| Error::Config("the checkpoint has no vision encoder".into()))?;
        let device = stream.device().clone();
        let mut weights = HashMap::new();
        let mut put = |name: String, data: Vec<bf16>| -> Result<()> {
            weights.insert(name, transfer.to_device(stream, bytemuck::cast_slice(&data))?);
            Ok(())
        };
        let read = |name: &str| -> Result<Vec<bf16>> { Ok(ckpt.read(name, Dtype::BF16)?) };
        put("vit.patch".into(), read("vision_encoder.patch_conv.weight")?)?;
        put("vit.ln_pre".into(), read("vision_encoder.ln_pre.weight")?)?;
        for l in 0..vision.layers {
            let layer = |name: &str| read(&format!("vision_encoder.transformer.layers.{l}.{name}.weight"));
            put(format!("vit.{l}.norm1"), layer("attention_norm")?)?;
            put(format!("vit.{l}.wq"), split_pairs(&layer("attention.wq")?, vision.heads))?;
            put(format!("vit.{l}.wk"), split_pairs(&layer("attention.wk")?, vision.heads))?;
            put(format!("vit.{l}.wv"), layer("attention.wv")?)?;
            put(format!("vit.{l}.wo"), layer("attention.wo")?)?;
            put(format!("vit.{l}.norm2"), layer("ffn_norm")?)?;
            put(format!("vit.{l}.w1"), layer("feed_forward.w1")?)?;
            put(format!("vit.{l}.w3"), layer("feed_forward.w3")?)?;
            put(format!("vit.{l}.w2"), layer("feed_forward.w2")?)?;
        }
        put("vit.pre_mm".into(), read("pre_mm_projector_norm.weight")?)?;
        put("vit.merge".into(), patch_major(&read("patch_merger.merging_layer.weight")?, vision.hidden))?;
        put("vit.w_in".into(), read("vision_language_adapter.w_in.weight")?)?;
        put("vit.w_out".into(), read("vision_language_adapter.w_out.weight")?)?;

        let largest = BUCKETS[BUCKETS.len() - 1] as u64;
        let (hidden, dim) = (vision.hidden as u64, cfg.dim as u64);
        let mut scratch = HashMap::new();
        for (name, bytes) in [
            ("patches", largest * PATCH_VALUES as u64 * 2),
            ("cos", largest * ANGLES as u64 * 4),
            ("sin", largest * ANGLES as u64 * 4),
            ("count", 128),
            ("x0", largest * hidden * 2),
            ("x1", largest * hidden * 2),
            ("q", largest * hidden * 2),
            ("k", largest * hidden * 2),
            ("v", largest * hidden * 2),
            ("o", largest * hidden * 2),
            ("embeds", largest / BLOCK as u64 * dim * 2),
        ] {
            let buffer = DeviceBuffer::new(&device, bytes)?;
            stream.zero(&buffer, 0, bytes)?;
            scratch.insert(name, buffer);
        }
        stream.synchronize()?;
        Ok(Vision { cfg: vision, dim: cfg.dim, device, weights, scratch, recipes: HashMap::new() })
    }

    pub fn bytes(&self) -> u64 {
        self.weights.values().chain(self.scratch.values()).map(DeviceBuffer::size).sum()
    }

    /// Compiles every bucket's recipes. `progress` gets (recipe name, seconds).
    pub fn warm_up(&mut self, mut progress: impl FnMut(&str, f64)) -> Result<()> {
        for patches in BUCKETS {
            self.prepare(patches, &mut progress)?;
        }
        Ok(())
    }

    /// Compiles the recipes of the bucket of `patches` patches.
    pub fn prepare(&mut self, patches: usize, mut progress: impl FnMut(&str, f64)) -> Result<()> {
        let patches = bucket(patches)?;
        for part in PARTS {
            let started = std::time::Instant::now();
            let name = self.recipe(part, patches)?.name().to_string();
            progress(&name, started.elapsed().as_secs_f64());
        }
        Ok(())
    }

    pub fn recipe_count(&self) -> usize {
        self.recipes.len()
    }

    /// The largest workspace a recipe needs.
    pub fn workspace_bytes(&self) -> u64 {
        self.recipes.values().map(Recipe::workspace_bytes).max().unwrap_or(0)
    }

    fn recipe(&mut self, part: Part, patches: usize) -> Result<&Recipe> {
        if !self.recipes.contains_key(&(part, patches)) {
            let recipe = self.build(part, patches)?.compile(&format!("vit_{part:?}_n{patches}").to_lowercase())?;
            self.recipes.insert((part, patches), recipe);
        }
        Ok(&self.recipes[&(part, patches)])
    }

    fn build(&self, part: Part, patches: usize) -> Result<Graph> {
        let mut g = Graph::new(&self.device);
        let n = patches as u64;
        let rows = tile_rows(patches, self.cfg.heads) as u64;
        match part {
            Part::Embed => self.build_embed(&mut g, n)?,
            Part::Project => self.build_project(&mut g, n, rows)?,
            Part::Attend => self.build_attend(&mut g, n, rows)?,
            Part::Ffn => self.build_ffn(&mut g, n)?,
            Part::Merge => self.build_merge(&mut g, n)?,
        }
        Ok(g)
    }

    fn build_embed(&self, g: &mut Graph, n: u64) -> Result<()> {
        let d = self.cfg.hidden as u64;
        let pixels = g.external("vit.patches", DType::BF16, &[n, PATCH_VALUES as u64])?;
        let weight = g.external("vit.patch", DType::BF16, &[d, PATCH_VALUES as u64])?;
        let embedded = g.internal("vit.patch_embed", DType::BF16, &[n, d])?;
        g.gemm(pixels, weight, embedded, false, true)?;
        let norm = g.external("vit.ln_pre", DType::BF16, &[d])?;
        let x = g.external("vit.x", DType::BF16, &[n, d])?;
        vit::norm(g, embedded, norm, x, EPS)?;
        Ok(())
    }

    /// Queries in tiles of `rows`, each a block the attention recipe binds; keys and values whole.
    fn build_project(&self, g: &mut Graph, n: u64, rows: u64) -> Result<()> {
        let (d, heads, head) = (self.cfg.hidden as u64, self.cfg.heads as u64, vit::HEAD as u64);
        let x = g.external("vit.x", DType::BF16, &[n, d])?;
        let norm = g.external("vit.norm1", DType::BF16, &[d])?;
        let h = g.internal("vit.h", DType::BF16, &[n, d])?;
        vit::norm(g, x, norm, h, EPS)?;
        // One section per buffer: the angles are bound once and reshaped for each projection.
        let cos = g.external("vit.cos", DType::F32, &[n, ANGLES as u64])?;
        let sin = g.external("vit.sin", DType::F32, &[n, ANGLES as u64])?;
        for (name, groups, rotate) in [("q", n / rows, true), ("k", 1, true), ("v", 1, false)] {
            let per = n / groups;
            let weight = g.external(&format!("vit.w{name}"), DType::BF16, &[d, d])?;
            let flat = g.internal(&format!("vit.{name}.flat"), DType::BF16, &[n, d])?;
            g.gemm(h, weight, flat, false, true)?;
            let grouped = g.internal(&format!("vit.{name}.rows"), DType::BF16, &[groups, per, d])?;
            g.reshape(flat, grouped)?;
            let angles = [groups, per, ANGLES as u64];
            let cos_rows = g.internal(&format!("vit.cos.{name}"), DType::F32, &angles)?;
            let sin_rows = g.internal(&format!("vit.sin.{name}"), DType::F32, &angles)?;
            g.reshape(cos, cos_rows)?;
            g.reshape(sin, sin_rows)?;
            let out = g.external(&format!("vit.{name}"), DType::BF16, &[groups, heads, per, head])?;
            vit::rope(g, grouped, cos_rows, sin_rows, out, rotate)?;
        }
        Ok(())
    }

    fn build_attend(&self, g: &mut Graph, n: u64, rows: u64) -> Result<()> {
        let (d, heads, head) = (self.cfg.hidden as u64, self.cfg.heads as u64, vit::HEAD as u64);
        let q = g.external("vit.q.tile", DType::BF16, &[heads, rows, head])?;
        let k = g.external("vit.k.heads", DType::BF16, &[heads, n, head])?;
        let v = g.external("vit.v.heads", DType::BF16, &[heads, n, head])?;
        let count = g.external("vit.count", DType::I32, &[heads])?;
        let scores = g.internal("vit.scores", DType::F32, &[heads, rows, n])?;
        let probs = g.internal("vit.probs", DType::BF16, &[heads, rows, n])?;
        let inv = g.internal("vit.inv_l", DType::F32, &[heads, rows])?;
        let pv = g.internal("vit.pv", DType::F32, &[heads, rows, head])?;
        let out = g.external("vit.o.tile", DType::BF16, &[rows, d])?;
        g.batch_gemm(q, k, scores, false, true)?;
        let scale = ((head as f64).sqrt().recip() * std::f64::consts::LOG2_E) as f32;
        let params = [scale.to_bits(), 0, 0];
        g.node(smqa::SOFTMAX, &[scores, count], &[probs, inv], bytemuck::cast_slice(&params))?;
        g.batch_gemm(probs, v, pv, false, false)?;
        vit::normalize(g, pv, inv, out)?;
        Ok(())
    }

    fn build_ffn(&self, g: &mut Graph, n: u64) -> Result<()> {
        let (d, f) = (self.cfg.hidden as u64, self.cfg.ffn_hidden as u64);
        let o = g.external("vit.o", DType::BF16, &[n, d])?;
        let x = g.external("vit.x", DType::BF16, &[n, d])?;
        let wo = g.external("vit.wo", DType::BF16, &[d, d])?;
        let attended = g.internal("vit.attended", DType::BF16, &[n, d])?;
        g.gemm(o, wo, attended, false, true)?;
        let mid = g.internal("vit.mid", DType::BF16, &[n, d])?;
        vit::add(g, x, attended, mid)?;
        let norm = g.external("vit.norm2", DType::BF16, &[d])?;
        let h = g.internal("vit.h", DType::BF16, &[n, d])?;
        vit::norm(g, mid, norm, h, EPS)?;
        let (w1, w3) = (g.external("vit.w1", DType::BF16, &[f, d])?, g.external("vit.w3", DType::BF16, &[f, d])?);
        let (gate, up) = (g.internal("vit.gate", DType::BF16, &[n, f])?, g.internal("vit.up", DType::BF16, &[n, f])?);
        g.gemm(h, w1, gate, false, true)?;
        g.gemm(h, w3, up, false, true)?;
        let act = g.internal("vit.act", DType::BF16, &[n, f])?;
        vit::silu_mul(g, gate, up, act)?;
        let w2 = g.external("vit.w2", DType::BF16, &[d, f])?;
        let down = g.internal("vit.down", DType::BF16, &[n, d])?;
        g.gemm(act, w2, down, false, true)?;
        let y = g.external("vit.y", DType::BF16, &[n, d])?;
        vit::add(g, mid, down, y)?;
        Ok(())
    }

    fn build_merge(&self, g: &mut Graph, n: u64) -> Result<()> {
        let (d, dim, block) = (self.cfg.hidden as u64, self.dim as u64, BLOCK as u64);
        let x = g.external("vit.x", DType::BF16, &[n, d])?;
        let norm = g.external("vit.pre_mm", DType::BF16, &[d])?;
        let normed = g.internal("vit.normed", DType::BF16, &[n, d])?;
        vit::norm(g, x, norm, normed, EPS)?;
        let blocks = g.internal("vit.blocks", DType::BF16, &[n / block, block * d])?;
        g.reshape(normed, blocks)?;
        let merge = g.external("vit.merge", DType::BF16, &[d, block * d])?;
        let merged = g.internal("vit.merged", DType::BF16, &[n / block, d])?;
        g.gemm(blocks, merge, merged, false, true)?;
        let w_in = g.external("vit.w_in", DType::BF16, &[dim, d])?;
        let inner = g.internal("vit.inner", DType::BF16, &[n / block, dim])?;
        g.gemm(merged, w_in, inner, false, true)?;
        let act = g.internal("vit.gelu", DType::BF16, &[n / block, dim])?;
        vit::gelu(g, inner, act)?;
        let w_out = g.external("vit.w_out", DType::BF16, &[dim, dim])?;
        let out = g.external("vit.embeds", DType::BF16, &[n / block, dim])?;
        g.gemm(act, w_out, out, false, true)?;
        Ok(())
    }

    /// Where the recipe tensor `name` lives for the launch `at`.
    fn binding(&self, name: &str, at: At) -> Result<Binding<'_>> {
        let tile_bytes = (at.tile * tile_rows(at.patches, self.cfg.heads) * self.cfg.hidden * 2) as u64;
        let (scratch, offset) = match name {
            "vit.patches" => ("patches", 0),
            "vit.cos" => ("cos", 0),
            "vit.sin" => ("sin", 0),
            "vit.count" => ("count", 0),
            "vit.x" => (["x0", "x1"][at.flip], 0),
            "vit.y" => (["x1", "x0"][at.flip], 0),
            "vit.q" => ("q", 0),
            "vit.q.tile" => ("q", tile_bytes),
            "vit.k" | "vit.k.heads" => ("k", 0),
            "vit.v" | "vit.v.heads" => ("v", 0),
            "vit.o" => ("o", 0),
            "vit.o.tile" => ("o", tile_bytes),
            "vit.embeds" => ("embeds", 0),
            _ => {
                let suffix = name.strip_prefix("vit.").unwrap_or(name);
                let buffer = self.weights.get(name).or_else(|| self.weights.get(&format!("vit.{}.{suffix}", at.layer)));
                return buffer
                    .map(Binding::from)
                    .ok_or_else(|| Error::Config(format!("the vision encoder has no tensor {name}")));
            }
        };
        Ok(Binding::new(&self.scratch[scratch], offset))
    }

    fn launch(&self, stream: &Stream, workspace: Option<&DeviceBuffer>, part: Part, at: At) -> Result<()> {
        let recipe = self.recipes.get(&(part, at.patches)).ok_or_else(|| {
            Error::Config(format!("vision recipe {part:?} for {} patches is not compiled", at.patches))
        })?;
        let bindings: Vec<Binding<'_>> =
            recipe.tensors().iter().map(|spec| self.binding(&spec.name, at)).collect::<Result<_>>()?;
        Ok(recipe.launch(stream, workspace, &bindings)?)
    }

    /// Starts encoding an image: uploads its patches and angles and queues the patch embedding. `workspace` must hold
    /// [`Vision::workspace_bytes`] and the image's bucket must be compiled. One image is encoded at a time.
    pub fn begin(
        &self,
        stream: &Stream,
        transfer: &mut Transfer,
        workspace: Option<&DeviceBuffer>,
        pixels: &Pixels,
    ) -> Result<Encoding> {
        let count = pixels.patches();
        let n = bucket(count)?;
        let mut rows = patches(pixels);
        rows.resize(n * PATCH_VALUES, bf16::ZERO);
        let (mut cos, mut sin) = angles(pixels.ncols, pixels.nrows, self.cfg.rope_theta);
        cos.resize(n * ANGLES, 0.0);
        sin.resize(n * ANGLES, 0.0);
        let valid = vec![count as i32; self.cfg.heads];
        transfer.upload_many(
            stream,
            &[
                (bytemuck::cast_slice(&rows), &self.scratch["patches"], 0),
                (bytemuck::cast_slice(&cos), &self.scratch["cos"], 0),
                (bytemuck::cast_slice(&sin), &self.scratch["sin"], 0),
                (bytemuck::cast_slice(&valid), &self.scratch["count"], 0),
            ],
        )?;
        let at = At { patches: n, layer: 0, tile: 0, flip: 0 };
        self.launch(stream, workspace, Part::Embed, at)?;
        Ok(Encoding { at, count, rows: pixels.rows() })
    }

    /// Queues up to `layers` more layers of `job`; false once it has passed them all.
    pub fn advance(
        &self,
        stream: &Stream,
        workspace: Option<&DeviceBuffer>,
        job: &mut Encoding,
        layers: usize,
    ) -> Result<bool> {
        let tiles = job.count.div_ceil(tile_rows(job.at.patches, self.cfg.heads));
        for _ in 0..layers.min(self.cfg.layers - job.at.layer) {
            self.launch(stream, workspace, Part::Project, job.at)?;
            for tile in 0..tiles {
                self.launch(stream, workspace, Part::Attend, At { tile, ..job.at })?;
            }
            self.launch(stream, workspace, Part::Ffn, job.at)?;
            job.at.flip ^= 1;
            job.at.layer += 1;
        }
        Ok(job.at.layer < self.cfg.layers)
    }

    /// Layers to queue at a time for `job` when other work shares the device ([`piece`]).
    pub fn piece(&self, job: &Encoding) -> usize {
        piece(self.cfg.layers, job.at.patches)
    }

    /// The embedding rows of `job`'s image once every layer has run: bf16 `[nrows * ncols, D]` in token order.
    pub fn finish(
        &self,
        stream: &Stream,
        transfer: &mut Transfer,
        workspace: Option<&DeviceBuffer>,
        job: &Encoding,
    ) -> Result<Vec<bf16>> {
        if job.at.layer < self.cfg.layers {
            return Err(Error::Image(format!("the encoder has run {} of {} layers", job.at.layer, self.cfg.layers)));
        }
        self.launch(stream, workspace, Part::Merge, job.at)?;
        let mut embeds = vec![bf16::ZERO; job.rows * self.dim];
        transfer.download(stream, &self.scratch["embeds"], 0, bytemuck::cast_slice_mut(&mut embeds))?;
        Ok(embeds)
    }

    /// The embedding rows of an image ([`Vision::begin`] through [`Vision::finish`]). `tap`, if given, receives the
    /// residual after `ln_pre` (`ln_pre`) and after each layer (`layer.N`), `[patches, hidden]` in [`patch_order`].
    pub fn encode(
        &self,
        stream: &Stream,
        transfer: &mut Transfer,
        workspace: Option<&DeviceBuffer>,
        pixels: &Pixels,
        mut tap: Option<Tap<'_>>,
    ) -> Result<Vec<bf16>> {
        let mut read = |transfer: &mut Transfer, name: &str, job: &Encoding| -> Result<()> {
            if let Some(tap) = tap.as_mut() {
                let buffer = &self.scratch[["x0", "x1"][job.at.flip]];
                let mut x = vec![bf16::ZERO; job.count * self.cfg.hidden];
                transfer.download(stream, buffer, 0, bytemuck::cast_slice_mut(&mut x))?;
                if tap(name, &mut x) {
                    transfer.upload(stream, bytemuck::cast_slice(&x), buffer, 0)?;
                }
            }
            Ok(())
        };
        let mut job = self.begin(stream, transfer, workspace, pixels)?;
        read(transfer, "ln_pre", &job)?;
        loop {
            let more = self.advance(stream, workspace, &mut job, 1)?;
            read(transfer, &format!("layer.{}", job.at.layer - 1), &job)?;
            if !more {
                break;
            }
        }
        self.finish(stream, transfer, workspace, &job)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_and_tiles() {
        assert_eq!(bucket(4).unwrap(), 256);
        assert_eq!(bucket(1380).unwrap(), 2048);
        assert_eq!(bucket(MAX_GRID * MAX_GRID).unwrap(), 12288);
        assert!(bucket(12289).is_err());
        for n in BUCKETS {
            let rows = tile_rows(n, 16);
            assert!(n.is_multiple_of(rows) && 16 * rows * n <= SCORE_ELEMENTS, "bucket {n} tile {rows}");
            assert!((rows * 2048 * 2).is_multiple_of(128));
        }
        assert_eq!(tile_rows(2048, 16), 2048);
        assert_eq!(tile_rows(12288, 16), 384);
        assert_eq!(BUCKETS.map(|n| piece(30, n)), [30, 30, 30, 7, 3, 1, 1]);
    }

    #[test]
    fn layouts() {
        // 2 x 1 tokens: patches (0,0) (0,1) (1,0) (1,1) of the first token, then the second token's.
        let order = patch_order(2, 1);
        assert_eq!(order[..4], [(0, 0), (0, 1), (1, 0), (1, 1)]);
        assert_eq!(order[4..], [(0, 2), (0, 3), (1, 2), (1, 3)]);
        let weight: Vec<bf16> = (0..256).map(|v| bf16::from_f32(v as f32)).collect();
        let split = split_pairs(&weight, 2);
        let rows: Vec<f32> = split.iter().map(|v| v.to_f32()).collect();
        assert_eq!(rows[..3], [0.0, 2.0, 4.0]);
        assert_eq!(rows[64..67], [1.0, 3.0, 5.0]);
        assert_eq!(rows[128..130], [128.0, 130.0]);
        let merge: Vec<bf16> = (0..8).map(|v| bf16::from_f32(v as f32)).collect();
        let major: Vec<f32> = patch_major(&merge, 2).iter().map(|v| v.to_f32()).collect();
        assert_eq!(major, [0.0, 4.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0]);
    }
}
