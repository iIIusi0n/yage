//! Makes resident everything a [`Forward`](crate::forward::Forward) graph over a block range binds.

use std::collections::HashSet;
use std::ops::Range;

use checkpoint::Checkpoint;
use half::bf16;
use hpu::{Stream, Transfer};
use yage_kernels::{smqa, wide};

use crate::config::{Config, Ffn, Mixer};
use crate::forward::{
    MAX_CONTEXT, MAX_STEP_SEQUENCES, PAGE_ROWS, Pool, ReadPoint, SEQS_ROOM, STATE_SLOTS, WritePoint, seqs_row, steps,
};
use crate::weights::{
    BlockTensors, DenseWeights, ExpertWeights, GdpWeights, MoeWeights, Reader, Resident, SparseMqaWeights, Writer,
    mxfp8_weights,
};
use crate::{Error, Result};

/// A `seqs` input of [`SEQS_ROOM`] holding one sequence at position 0 in pages 0, 1, ... (any step of one sequence).
fn first_seqs() -> Vec<i32> {
    let mut seqs: Vec<i32> = seqs_row(0, 0..MAX_CONTEXT / PAGE_ROWS).collect();
    seqs.resize(SEQS_ROOM, 0);
    seqs
}

/// Uploads everything a graph over `blocks` binds except the caches ([`load_caches`]): weights, step coefficients,
/// zeroed GDP state for `pool`, and `slots` and `seqs` set for one sequence. Tensors already resident are kept.
pub fn load_blocks(
    cfg: &Config,
    ckpt: &Checkpoint,
    blocks: Range<usize>,
    pool: Pool,
    transfer: &mut Transfer,
    stream: &Stream,
    resident: &mut Resident,
) -> Result<()> {
    let tensors = |b: usize| BlockTensors::new(ckpt, &cfg.blocks[b]);
    let reader = |point: ReadPoint| -> Result<Reader> {
        match point {
            ReadPoint::Attention(b) => Reader::attention(&tensors(b)),
            ReadPoint::Shortcut(b) => Reader::shortcut(&tensors(b)),
            ReadPoint::Ffn(b) => Reader::ffn(&tensors(b)),
            ReadPoint::Readout => Reader::readout(ckpt),
        }
    };

    let mut norms = HashSet::new();
    for step in steps(cfg, blocks.clone()) {
        let name = format!("{}.coeffs", step.name());
        let write = match step.write {
            Some(WritePoint::Attention(b)) => Some(Writer::attention(&tensors(b))?),
            Some(WritePoint::Ffn(b)) => Some(Writer::ffn(&tensors(b))?),
            None => None,
        };
        let readers = step.reads.iter().map(|&p| reader(p)).collect::<Result<Vec<_>>>()?;
        let coeffs =
            wide::coefficients(write.as_ref().map(|w| &w.0), &readers[0].logits, readers.get(1).map(|r| &r.logits));
        if resident.get(&name).is_none() {
            resident.upload(transfer, stream, name, &coeffs)?;
        }
        for (point, r) in step.reads.iter().zip(&readers) {
            let name = point.norm_name();
            if norms.insert(name.clone()) && resident.get(&name).is_none() {
                resident.upload(transfer, stream, name, &r.norm)?;
            }
        }
    }

    for b in blocks.clone() {
        let block = &cfg.blocks[b];
        let t = tensors(b);
        match block.mixer {
            Mixer::Gdp if resident.get(&format!("b{b}.gdp.proj")).is_none() => {
                let w = GdpWeights::load(cfg, &t)?;
                let g = cfg.gdp;
                let p = format!("b{b}.gdp");
                resident.upload(transfer, stream, format!("{p}.proj"), &w.proj)?;
                resident.upload(transfer, stream, format!("{p}.conv"), &w.conv)?;
                resident.upload(transfer, stream, format!("{p}.a_log"), &w.a_log)?;
                resident.upload(transfer, stream, format!("{p}.dt_bias"), &w.dt_bias)?;
                resident.upload(transfer, stream, format!("{p}.o_norm"), &w.o_norm)?;
                resident.upload(transfer, stream, format!("{p}.wo"), &w.wo)?;
                let states = pool.slots * STATE_SLOTS;
                let conv_state = vec![bf16::ZERO; states * (g.conv - 1) * g.conv_channels()];
                resident.upload(transfer, stream, format!("{p}.conv_state"), &conv_state)?;
                let state = vec![0f32; states * g.heads * g.qk_dim * g.v_dim];
                resident.upload(transfer, stream, format!("{p}.state"), &state)?;
            }
            Mixer::Gdp => {}
            Mixer::SparseMqa if resident.get(&format!("b{b}.smqa.wq")).is_none() => {
                upload_sparse_mqa(&t, b, transfer, stream, resident)?;
            }
            Mixer::SparseMqa => {}
        }
        match block.ffn {
            Ffn::Dense if resident.get(&format!("b{b}.ffn.w1")).is_none() => {
                let w = DenseWeights::load(&t, "ffn.ffn.")?;
                resident.upload(transfer, stream, format!("b{b}.ffn.w1"), &w.w1)?;
                resident.upload(transfer, stream, format!("b{b}.ffn.w2"), &w.w2)?;
            }
            Ffn::Moe if resident.get(&format!("b{b}.moe.w1")).is_none() => {
                upload_moe(cfg, &t, b, transfer, stream, resident)?;
            }
            Ffn::Dense | Ffn::Moe | Ffn::None => {}
        }
    }
    if resident.get("slots").is_none() {
        resident.upload(transfer, stream, "slots", &[0i32; 2 * MAX_STEP_SEQUENCES])?;
    }
    if resident.get("live").is_none() {
        resident.upload(transfer, stream, "live", &[MAX_STEP_SEQUENCES as i32])?;
    }
    if resident.get("seqs").is_none() {
        resident.upload(transfer, stream, "seqs", &first_seqs())?;
    }
    Ok(())
}

/// Uploads the MTP draft layer as block `n = cfg.blocks.len()` (`b<n>.*`, caches from [`load_caches`]) with its
/// input and output tensors (`mtp.*`) and the draft head. Tensors already resident are kept.
pub fn load_mtp(
    cfg: &Config,
    ckpt: &Checkpoint,
    transfer: &mut Transfer,
    stream: &Stream,
    resident: &mut Resident,
) -> Result<()> {
    let b = cfg.blocks.len();
    let t = BlockTensors::mtp(ckpt, b);
    if resident.get("lm_head.fp8").is_none() {
        let rows: Vec<bf16> = ckpt.read("output.weight", checkpoint::Dtype::BF16)?;
        if rows.len() != cfg.vocab * cfg.dim || !cfg.dim.is_multiple_of(256) {
            return Err(Error::Weight {
                name: "output.weight".into(),
                reason: "expected [V,D], D divisible by 256".into(),
            });
        }
        // The target and the draft share the checkpoint matrix: both layouts from one read.
        if resident.get("lm_head").is_none() {
            resident.upload(transfer, stream, "lm_head", &rows)?;
        }
        // The head's scale is one factor on every logit: the greedy draft does not need it.
        let (bytes, _) = draft_head(&rows);
        resident.upload(transfer, stream, "lm_head.fp8", &bytes)?;
    }
    if resident.get("mtp.linear").is_none() {
        let linear = mxfp8_weights(ckpt, "mtp_linear.weight", "mtp_linear.qscale_weight")?;
        if linear.len() != 2 * cfg.dim * cfg.dim {
            return Err(Error::Weight { name: "mtp_linear.weight".into(), reason: "expected [D, 2D]".into() });
        }
        resident.upload(transfer, stream, "mtp.linear", &linear)?;
        for (name, tensor) in
            [("mtp.norm_e", "mtp_norm_e.weight"), ("mtp.norm_h", "mtp_norm_h.weight"), ("mtp.norm", "mtp_norm.weight")]
        {
            let weight: Vec<bf16> = ckpt.read(tensor, checkpoint::Dtype::BF16)?;
            resident.upload(transfer, stream, name, &weight)?;
        }
        let norms = [
            (ReadPoint::Attention(b), "attention_norm.weight"),
            (ReadPoint::Ffn(b), "ffn_norm.weight"),
            (ReadPoint::Shortcut(b), "shortcut_moe_pre_norm.weight"),
        ];
        for (point, sub) in norms {
            resident.upload(transfer, stream, point.norm_name(), &t.bf16(sub)?)?;
        }
        upload_sparse_mqa(&t, b, transfer, stream, resident)?;
        upload_moe(cfg, &t, b, transfer, stream, resident)?;
        resident.upload(transfer, stream, "mtp.seqs", &first_seqs())?;
    }
    Ok(())
}

fn upload_sparse_mqa(
    t: &BlockTensors<'_>,
    b: usize,
    transfer: &mut Transfer,
    stream: &Stream,
    resident: &mut Resident,
) -> Result<()> {
    let w = SparseMqaWeights::load(t)?;
    let p = format!("b{b}.smqa");
    resident.upload(transfer, stream, format!("{p}.wq"), &w.wq)?;
    resident.upload(transfer, stream, format!("{p}.wkv"), &w.wkv)?;
    resident.upload(transfer, stream, format!("{p}.wo"), &w.wo)?;
    resident.upload(transfer, stream, format!("{p}.q_norm.w"), &w.q_norm.0)?;
    resident.upload(transfer, stream, format!("{p}.q_norm.b"), &w.q_norm.1)?;
    resident.upload(transfer, stream, format!("{p}.wq_b"), &w.wq_b)?;
    resident.upload(transfer, stream, format!("{p}.index_wk"), &w.index_wk)?;
    resident.upload(transfer, stream, format!("{p}.index_weights"), &w.index_weights)?;
    resident.upload(transfer, stream, format!("{p}.k_norm.w"), &w.k_norm.0)?;
    resident.upload(transfer, stream, format!("{p}.k_norm.b"), &w.k_norm.1)?;
    Ok(())
}

fn upload_moe(
    cfg: &Config,
    t: &BlockTensors<'_>,
    b: usize,
    transfer: &mut Transfer,
    stream: &Stream,
    resident: &mut Resident,
) -> Result<()> {
    let p = format!("b{b}.moe");
    let w = MoeWeights::load(t)?;
    let (d, f) = (cfg.dim, cfg.moe.expert_hidden);
    if w.shared.w1.len() != f * d || w.shared.w2.len() != d * f {
        return Err(Error::Weight { name: format!("{p}.shared"), reason: "expected [F, D] and [D, F]".into() });
    }
    let gate_down = yage_kernels::moe::gate_down(&w.gate, &w.down, d);
    resident.upload(transfer, stream, format!("{p}.gate_down"), &gate_down)?;
    resident.upload(transfer, stream, format!("{p}.bias"), &w.bias)?;
    resident.upload(transfer, stream, format!("{p}.latent_norm"), &w.latent_norm)?;
    resident.upload(transfer, stream, format!("{p}.up"), &w.up)?;
    resident.upload(transfer, stream, format!("{p}.shared.w1"), &w.shared.w1)?;
    resident.upload(transfer, stream, format!("{p}.shared.w2"), &w.shared.w2)?;
    let experts = ExpertWeights::load(cfg, t)?;
    resident.upload(transfer, stream, format!("{p}.w1"), &experts.w1)?;
    resident.upload(transfer, stream, format!("{p}.w1_scales"), &experts.w1_scales)?;
    resident.upload(transfer, stream, format!("{p}.w2"), &experts.w2)?;
    resident.upload(transfer, stream, format!("{p}.w2_scales"), &experts.w2_scales)?;
    Ok(())
}

/// Device bytes of one cache page in every sparse-MQA block, the MTP layer's included.
pub fn page_bytes(cfg: &Config) -> u64 {
    PAGE_ROWS as u64 * cache_rows(cfg).iter().map(|(_, bytes)| bytes).sum::<u64>()
}

/// Whether layer `b` has caches: a sparse-MQA block, or the MTP layer past the blocks.
fn has_caches(cfg: &Config, b: usize) -> bool {
    cfg.blocks.get(b).is_none_or(|block| block.mixer == Mixer::SparseMqa)
}

/// The caches of layer `b`: the values tensor, the scales tensor and the values per position of each.
fn layer_caches(cfg: &Config, b: usize) -> [(String, String, usize); 2] {
    let a = cfg.attention;
    [("kv", 2 * a.head_dim), ("index", a.index_head_dim)]
        .map(|(part, width)| (format!("b{b}.smqa.{part}_cache"), format!("b{b}.smqa.{part}_scales"), width))
}

/// Allocates the zeroed e4m3 caches of the sparse-MQA layers in `blocks` (the MTP layer is `cfg.blocks.len()`) for
/// `pool.pages` pages: a byte per value and an FP32 scale per [`smqa::GROUP`] of them (`smqa::Fp8Cache`). Caches
/// already of that size are kept.
pub fn load_caches(
    cfg: &Config,
    blocks: Range<usize>,
    pool: Pool,
    stream: &Stream,
    resident: &mut Resident,
) -> Result<()> {
    let rows = (pool.pages * PAGE_ROWS) as u64;
    for b in blocks.filter(|&b| has_caches(cfg, b)) {
        for (values, scales, width) in layer_caches(cfg, b) {
            if resident.get(&values).is_none_or(|buf| buf.size() != rows * width as u64) {
                resident.zeroed(stream, values, rows * width as u64)?;
                resident.zeroed(stream, scales, rows * width as u64 / smqa::GROUP as u64 * 4)?;
            }
        }
    }
    Ok(())
}

/// Positions per tile of the index cache: within a tile it holds the channels one after another (each across the
/// tile's positions), so only whole tiles are contiguous in every cache tensor.
pub const CACHE_TILE: usize = 256;

/// The cache tensors of every sparse-MQA layer (the MTP layer's last) with the bytes each holds per position:
/// together a position's cache row. The positions of whole [`CACHE_TILE`]s are contiguous in each.
pub fn cache_rows(cfg: &Config) -> Vec<(String, u64)> {
    let layers = (0..cfg.blocks.len() + usize::from(cfg.mtp.is_some())).filter(|&b| has_caches(cfg, b));
    layers
        .flat_map(|b| layer_caches(cfg, b))
        .flat_map(|(values, scales, width)| [(values, width as u64), (scales, (width / smqa::GROUP * 4) as u64)])
        .collect()
}

/// Per-sequence state of a block, by name after `b<i>.`. Cache rows past a sequence's last token are never read, so
/// its pages need no clearing.
const SEQUENCE_STATE: [&str; 2] = ["gdp.conv_state", "gdp.state"];

/// Where GDP state `state` (of its [`STATE_SLOTS`]) of sequence `slot` of `pool` lives in `blocks`: each buffer with
/// the offset and bytes of that state, in block order.
pub fn state_ranges(
    blocks: Range<usize>,
    pool: Pool,
    slot: usize,
    state: usize,
    resident: &Resident,
) -> Vec<(&hpu::DeviceBuffer, u64, u64)> {
    let parts = blocks.flat_map(|b| SEQUENCE_STATE.map(|part| format!("b{b}.{part}")));
    parts
        .filter_map(|name| {
            let buf = resident.get(&name)?;
            let each = buf.size() / (pool.slots * STATE_SLOTS) as u64;
            Some((buf, (slot * STATE_SLOTS + state) as u64 * each, each))
        })
        .collect()
}

/// Zeroes the state of sequence `slot` of `pool` in `blocks` (queued on `stream`): the start of a new sequence.
pub fn reset_sequence(
    blocks: Range<usize>,
    pool: Pool,
    slot: usize,
    stream: &Stream,
    resident: &Resident,
) -> Result<()> {
    for b in blocks {
        for part in SEQUENCE_STATE {
            if let Some(buf) = resident.get(&format!("b{b}.{part}")) {
                let each = buf.size() / pool.slots as u64;
                stream.zero(buf, slot as u64 * each, each)?;
            }
        }
    }
    Ok(())
}

/// Uploads the token embedding (`embed`) and the output head (`lm_head`), each `[V, D]` BF16.
pub fn load_head(ckpt: &Checkpoint, transfer: &mut Transfer, stream: &Stream, resident: &mut Resident) -> Result<()> {
    for (name, tensor) in [("embed", "tok_embeddings.weight"), ("lm_head", "output.weight")] {
        if resident.get(name).is_none() {
            let rows: Vec<bf16> = ckpt.read(tensor, checkpoint::Dtype::BF16)?;
            resident.upload(transfer, stream, name, &rows)?;
        }
    }
    Ok(())
}

/// Native fp8_143, RNE. Normal numbers drop 20 mantissa bits, subnormals round in units of 2^-9.
fn draft_byte(x: f32) -> u8 {
    let a = x.abs().min(240.);
    let bits = a.to_bits();
    let magnitude = if a < 1. / 64. {
        (a * 512.).round_ties_even() as u8
    } else {
        (((bits + 0x7ffff + ((bits >> 20) & 1)) >> 20) - ((127 - 7) << 3)) as u8
    };
    magnitude | if x.is_sign_negative() { 0x80 } else { 0 }
}

fn draft_head(rows: &[bf16]) -> (Vec<u8>, f32) {
    let peak = rows.iter().map(|x| x.to_f32().abs()).fold(0., f32::max);
    let scale = if peak == 0. { 1. } else { peak / 240. };
    let inv = scale.recip();
    // There are only 65,536 BF16 bit patterns, versus 805 million weights.
    let table: Vec<_> = (0..=u16::MAX).map(|bits| draft_byte(bf16::from_bits(bits).to_f32() * inv)).collect();
    let mut packed = Vec::with_capacity(rows.len());
    let (blocks, tail) = rows.as_chunks::<256>();
    assert!(tail.is_empty());
    for block in blocks {
        for i in 0..128 {
            packed.push(table[block[i].to_bits() as usize]);
            packed.push(table[block[128 + i].to_bits() as usize]);
        }
    }
    (packed, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_head_matches_native_rounding_and_lane_order() {
        for bits in 0..=u16::MAX {
            let x = bf16::from_bits(bits).to_f32();
            if x.is_finite() {
                assert_eq!(draft_byte(x), smqa::e4m3_byte(smqa::fp8_143(x)), "{x}");
            }
        }
        let row: Vec<_> = (0..512).map(|i| bf16::from_f32((i - 256) as f32 / 512.)).collect();
        let (packed, scale) = draft_head(&row);
        for (j, &byte) in packed.iter().enumerate() {
            let x = row[smqa::cache_element_at(j, row.len())].to_f32();
            assert_eq!(smqa::e4m3_value(byte), smqa::fp8_143(x * scale.recip()));
        }
    }
}
