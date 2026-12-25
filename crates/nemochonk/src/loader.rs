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

/// Load-time SmoothQuant exponent balancing RMSNorm `gamma` outliers against `gdp.proj` column peaks.
const SMOOTH_ALPHA: f32 = 0.5;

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
            // GDP attention norms are smoothed against `gdp.proj` and uploaded alongside it below.
            if matches!(*point, ReadPoint::Attention(b) if blocks.contains(&b) && cfg.blocks[b].mixer == Mixer::Gdp) {
                continue;
            }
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
            Mixer::Gdp if resident.get(&format!("b{b}.gdp.proj.fp8")).is_none() => {
                let mut w = GdpWeights::load(cfg, &t)?;
                let g = cfg.gdp;
                let p = format!("b{b}.gdp");
                let proj_pad = g.proj_channels().next_multiple_of(128);
                w.proj.resize(proj_pad * cfg.dim, bf16::ZERO);
                let gamma = Reader::attention(&t)?.norm;
                let (gamma_eff, s_eff) = compute_smooth(&gamma, &w.proj, proj_pad, cfg.dim, SMOOTH_ALPHA);
                resident.upload(transfer, stream, ReadPoint::Attention(b).norm_name(), &gamma_eff)?;
                upload_fp8_scaled(
                    transfer,
                    stream,
                    resident,
                    &format!("{p}.proj"),
                    &w.proj,
                    &s_eff,
                    proj_pad,
                    cfg.dim,
                )?;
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
                upload_sparse_mqa(cfg, &t, b, transfer, stream, resident)?;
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
    if resident.get("sample.params").is_none() {
        resident.upload(
            transfer,
            stream,
            "sample.params",
            &vec![0f32; MAX_STEP_SEQUENCES * yage_kernels::sample::SAMPLE_PARAMS_COLS],
        )?;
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
        upload_sparse_mqa(cfg, &t, b, transfer, stream, resident)?;
        upload_moe(cfg, &t, b, transfer, stream, resident)?;
        resident.upload(transfer, stream, "mtp.seqs", &first_seqs())?;
    }
    Ok(())
}

fn upload_sparse_mqa(
    _cfg: &Config,
    t: &BlockTensors<'_>,
    b: usize,
    transfer: &mut Transfer,
    stream: &Stream,
    resident: &mut Resident,
) -> Result<()> {
    let w = SparseMqaWeights::load(t)?;
    let p = format!("b{b}.smqa");
    resident.upload(transfer, stream, format!("{p}.wq"), &w.wq)?;
    resident.upload(transfer, stream, format!("{p}.wo"), &w.wo)?;
    resident.upload(transfer, stream, format!("{p}.wq_b"), &w.wq_b)?;
    resident.upload(transfer, stream, format!("{p}.wkv_idx"), &w.wkv_idx)?;
    resident.upload(transfer, stream, format!("{p}.q_norm.w"), &w.q_norm.0)?;
    resident.upload(transfer, stream, format!("{p}.q_norm.b"), &w.q_norm.1)?;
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

/// Uploads the token embedding (`embed`, `[V, D]` BF16) and the output head (`lm_head`, `[V, D]` BF16).
pub fn load_head(ckpt: &Checkpoint, transfer: &mut Transfer, stream: &Stream, resident: &mut Resident) -> Result<()> {
    for (name, tensor) in [("embed", "tok_embeddings.weight"), ("lm_head", "output.weight")] {
        if resident.get(name).is_none() {
            let rows: Vec<bf16> = ckpt.read(tensor, checkpoint::Dtype::BF16)?;
            resident.upload(transfer, stream, name, &rows)?;
        }
    }
    if resident.get("sample.params").is_none() {
        resident.upload(
            transfer,
            stream,
            "sample.params",
            &vec![0f32; MAX_STEP_SEQUENCES * yage_kernels::sample::SAMPLE_PARAMS_COLS],
        )?;
    }
    Ok(())
}

/// Computes load-time SmoothQuant factors balancing RMSNorm `gamma` outliers against input-channel weight peaks:
/// `gamma_eff[c] = bf16(gamma[c] / s[c])`, `s_eff[c] = gamma[c] / gamma_eff[c]` (exact in F32 so
/// `gamma_eff[c] * (W[r, c] * s_eff[c]) == gamma[c] * W[r, c]` with zero runtime overhead).
fn compute_smooth(gamma: &[bf16], w: &[bf16], n: usize, k: usize, alpha: f32) -> (Vec<bf16>, Vec<f32>) {
    assert_eq!(gamma.len(), k);
    assert_eq!(w.len(), n * k);
    let mut w_max = vec![0.0f32; k];
    for row in w.chunks_exact(k) {
        for (m, &v) in w_max.iter_mut().zip(row) {
            let a = v.to_f32().abs();
            if a > *m {
                *m = a;
            }
        }
    }
    let mut s = vec![1.0f32; k];
    for c in 0..k {
        let g = gamma[c].to_f32().abs();
        let wm = w_max[c];
        if g > 1e-4 && wm > 1e-5 {
            s[c] = (g.powf(alpha) / wm.powf(1.0 - alpha)).clamp(0.1, 10.0);
        }
    }
    let mean_log = s.iter().map(|v| v.ln()).sum::<f32>() / k as f32;
    let norm_f = (-mean_log).exp();
    for v in &mut s {
        *v *= norm_f;
    }
    let mut gamma_eff = vec![bf16::ZERO; k];
    let mut s_eff = vec![1.0f32; k];
    for c in 0..k {
        let gf = gamma[c].to_f32();
        if gf == 0.0 {
            continue;
        }
        let ge = bf16::from_f32(gf / s[c]);
        if ge.to_f32() == 0.0 {
            gamma_eff[c] = gamma[c];
        } else {
            gamma_eff[c] = ge;
            s_eff[c] = gf / ge.to_f32();
        }
    }
    (gamma_eff, s_eff)
}

#[expect(clippy::too_many_arguments, reason = "explicit scale vector and dimensions")]
fn upload_fp8_scaled(
    transfer: &mut Transfer,
    stream: &Stream,
    resident: &mut Resident,
    name: &str,
    rows: &[bf16],
    col_scale: &[f32],
    n: usize,
    k: usize,
) -> Result<()> {
    let (w8, scales) = pack_per_channel_fp8(rows, col_scale, n, k);
    resident.upload(transfer, stream, format!("{name}.fp8"), &w8)?;
    resident.upload(transfer, stream, format!("{name}.scales"), &scales)?;
    Ok(())
}

/// Per-output-channel native `fp8_143` packing in device byte order along `K` (`K % 256 == 0`) with SmoothQuant
/// column scales `col_scale` (`scale[r] = max_k(|W[r, k] * col_scale[k]|) / 240`), parallelized across 8 threads.
fn pack_per_channel_fp8(rows: &[bf16], col_scale: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(rows.len(), n * k);
    assert_eq!(col_scale.len(), k);
    assert!(k.is_multiple_of(256));
    let mut packed = vec![0u8; n * k];
    let mut scales = vec![0f32; n];
    let threads = if n >= 256 { 8 } else { 1 };
    let per = n.div_ceil(threads);
    std::thread::scope(|scope| {
        for ((src, dst), sc) in rows.chunks(per * k).zip(packed.chunks_mut(per * k)).zip(scales.chunks_mut(per)) {
            scope.spawn(move || {
                for ((row, out), s_out) in src.chunks_exact(k).zip(dst.chunks_exact_mut(k)).zip(sc.iter_mut()) {
                    let peak = row.iter().zip(col_scale).fold(0.0f32, |m, (x, &s)| m.max((x.to_f32() * s).abs()));
                    if peak == 0.0 {
                        continue;
                    }
                    let (scale, inv) = (peak / 240.0, 240.0 / peak);
                    *s_out = scale;
                    for ((blk, cblk), o) in row
                        .as_chunks::<256>()
                        .0
                        .iter()
                        .zip(col_scale.as_chunks::<256>().0.iter())
                        .zip(out.as_chunks_mut::<256>().0.iter_mut())
                    {
                        for i in 0..128 {
                            o[2 * i] = draft_byte(blk[i].to_f32() * cblk[i] * inv);
                            o[2 * i + 1] = draft_byte(blk[128 + i].to_f32() * cblk[128 + i] * inv);
                        }
                    }
                }
            });
        }
    });
    (packed, scales)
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

    #[test]
    fn per_channel_fp8_packs_device_order_and_scales() {
        let (n, k) = (4usize, 512usize);
        let rows: Vec<_> = (0..n)
            .flat_map(|r| {
                let amp = if r == 2 { 0.0 } else { (r + 1) as f32 * 3.5 };
                (0..k).map(move |c| bf16::from_f32(amp * ((c as f32 / k as f32) * 2.0 - 1.0)))
            })
            .collect();
        let col_scale: Vec<f32> = (0..k).map(|c| 0.5 + (c % 17) as f32 * 0.125).collect();
        let (packed, scales) = pack_per_channel_fp8(&rows, &col_scale, n, k);
        for r in 0..n {
            let row = &rows[r * k..(r + 1) * k];
            let out = &packed[r * k..(r + 1) * k];
            let s = scales[r];
            if r == 2 {
                assert_eq!(s, 0.0);
                assert!(out.iter().all(|&b| b == 0));
                continue;
            }
            for (j, &byte) in out.iter().enumerate() {
                let idx = smqa::cache_element_at(j, k);
                let orig = row[idx].to_f32() * col_scale[idx];
                let got = smqa::e4m3_value(byte) * s;
                assert!((got - orig).abs() <= orig.abs() * 0.08 + 1e-4, "r={r} j={j}: {got} vs {orig}");
            }
        }
    }
}
