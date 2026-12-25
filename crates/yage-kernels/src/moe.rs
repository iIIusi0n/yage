//! The latent MoE's TPC kernels (`docs/nemochonk/notes/moe_quant.md` §2–§4): the sigmoid router, and the routed
//! experts from MXFP4 weights in the device layout of [`crate::mxfp4`] (W4A16, exact dequant): per (token, slot)
//! GEMVs on the TPC, or per-expert tiles on the MME for large steps.

use half::bf16;
use hpu::{DType, Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, TPCS, api, expect_sizes as expect};
use crate::{mxfp4, sigmoid};

pub const ROUTE: &str = "yage_moe_route";
pub const ROUTE_MANY: &str = "yage_moe_route_many";
pub const UP: &str = "yage_moe_up";
pub const UP_PAIRED: &str = "yage_moe_up_paired";
pub const DOWN: &str = "yage_moe_down";
pub const DOWN_PAIRED: &str = "yage_moe_down_paired";
pub const PAIR: &str = "yage_moe_pair";
pub const COMBINE: &str = "yage_moe_combine";
pub const COMBINE_NORM: &str = "yage_moe_combine_norm";
pub const COUNT: &str = "yage_moe_count";
pub const PLAN: &str = "yage_moe_plan";
pub const GATHER: &str = "yage_moe_gather";
pub const DEQUANT_TILES: &str = "yage_mxfp4_dequant_tiles";
pub const ACT: &str = "yage_moe_act";
pub const COMBINE_ROWS: &str = "yage_moe_combine_rows";
/// Output columns per expert-kernel member; expert output widths must be multiples.
pub const COLUMNS: usize = 256;
/// Input width granularity of the expert kernels.
pub const INPUT_STEP: usize = 128;
/// The router's limit on the number of experts.
pub const MAX_EXPERTS: usize = 512;
/// The router's limit on the number of slots per token.
pub const MAX_SLOTS: usize = 64;
/// Maximum slots per token for the MME tile path (`YAGE_PAIR_SHIFT = 4` in `tpc/moe_tiles.h`).
const MME_MAX_SLOTS: usize = 16;
/// Minimum tokens in a step to route through the MME tiled path instead of per-slot TPC GEMVs.
pub const MME_THRESHOLD: u64 = 128;
/// Maximum tiles per `batch_gemm` chunk so dequantized BF16 weight tensors stay well under Synapse's 4 GiB
/// SRAM-slicing limit (preventing weight spills to HBM).
const MAX_TILE_CHUNK: u64 = 512;

pub(crate) const KERNELS: [Kernel; 15] = [
    Kernel { guid: ROUTE, elf: elfs::MOE_ROUTE, instantiate: instantiate_route, in_place: &[] },
    Kernel { guid: ROUTE_MANY, elf: elfs::MOE_ROUTE_MANY, instantiate: instantiate_route, in_place: &[] },
    Kernel { guid: PAIR, elf: elfs::MOE_PAIR, instantiate: instantiate_pair, in_place: &[] },
    Kernel { guid: UP, elf: elfs::MOE_UP, instantiate: instantiate_up, in_place: &[] },
    Kernel { guid: UP_PAIRED, elf: elfs::MOE_UP_PAIRED, instantiate: instantiate_up_paired, in_place: &[] },
    Kernel { guid: DOWN, elf: elfs::MOE_DOWN, instantiate: instantiate_down, in_place: &[] },
    Kernel { guid: DOWN_PAIRED, elf: elfs::MOE_DOWN_PAIRED, instantiate: instantiate_down_paired, in_place: &[] },
    Kernel { guid: COMBINE, elf: elfs::MOE_COMBINE, instantiate: instantiate_combine, in_place: &[] },
    Kernel { guid: COMBINE_NORM, elf: elfs::MOE_COMBINE_NORM, instantiate: instantiate_combine_norm, in_place: &[] },
    Kernel { guid: COUNT, elf: elfs::MOE_COUNT, instantiate: instantiate_count, in_place: &[] },
    Kernel { guid: PLAN, elf: elfs::MOE_PLAN, instantiate: instantiate_plan, in_place: &[] },
    Kernel { guid: GATHER, elf: elfs::MOE_GATHER, instantiate: instantiate_gather, in_place: &[] },
    Kernel {
        guid: DEQUANT_TILES,
        elf: elfs::MXFP4_DEQUANT_TILES,
        instantiate: instantiate_dequant_tiles,
        in_place: &[],
    },
    Kernel { guid: ACT, elf: elfs::MOE_ACT, instantiate: instantiate_act, in_place: &[] },
    Kernel { guid: COMBINE_ROWS, elf: elfs::MOE_COMBINE_ROWS, instantiate: instantiate_combine_rows, in_place: &[] },
];

/// Input chunks [`down`] splits each expert GEMV into (enough members for every TPC at decode). Fixed, not chosen by
/// token count: the chunks set the FP32 summation order, and a token's result must not depend on its step's size.
pub fn down_chunks(inputs: u64) -> u64 {
    const CHUNKS: u64 = 4;
    if inputs.is_multiple_of(CHUNKS * INPUT_STEP as u64) { CHUNKS } else { 1 }
}

/// Top-`J` routing and the experts' input, from the one GEMM `pre` f32 `[T, E + L]` against [`gate_down`] weights:
/// its first `E` columns are the router logits, which with `bias` f32 `[E]` give `ids` i32 `[T, J]` (descending key
/// order, ties to the lower expert) and `weights` f32 `[T, J]` (renormalised, times `scale`); the rest round to the
/// latent input `z` bf16 `[T, L]`. One GEMM for both lets the experts start while the MME runs the mixer. The
/// tokens are windows of `window`, one per sequence: the sequences from `live` i32 `[1]` on are padding, whose ids
/// are -1 (the expert kernels skip them). A prompt's tokens go through the selection four at a time.
#[expect(clippy::too_many_arguments, reason = "the router's tensors and its two constants")]
pub fn route(
    graph: &mut Graph,
    pre: TensorId,
    bias: TensorId,
    live: TensorId,
    ids: TensorId,
    weights: TensorId,
    z: TensorId,
    scale: f32,
    window: u32,
) -> hpu::Result<()> {
    let guid = if graph.spec(ids).shape[0] >= MME_THRESHOLD { ROUTE_MANY } else { ROUTE };
    graph.node(guid, &[pre, bias, live], &[ids, weights, z], bytemuck::cast_slice(&[scale.to_bits(), window]))
}

/// The weight of the GEMM [`route`] reads, `[E + L, D]`: the router `gate` `[E, D]`, then the latent projection
/// `down` `[L, D]` with each group of 128 rows as its 64 even rows followed by its 64 odd ones.
pub fn gate_down<T: Copy>(gate: &[T], down: &[T], d: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(gate.len() + down.len());
    out.extend_from_slice(gate);
    for group in down.chunks(128 * d) {
        for parity in 0..2 {
            for row in group.chunks(d).skip(parity).step_by(2) {
                out.extend_from_slice(row);
            }
        }
    }
    out
}

/// Column of `pre` (after the logits) that holds latent channel `c`: see [`gate_down`].
pub fn latent_column(c: usize) -> usize {
    c / 128 * 128 + c % 2 * 64 + c % 128 / 2
}

/// Expert GEMM 1 and the activation: `z` bf16 `[T, L]`, `ids` i32 `[T, J]`, `w` u8 `[E, L/2, F]` and `scales` u8
/// `[E, L/32, F]` into `out` bf16 `[T, J, F]`.
pub fn up(
    graph: &mut Graph,
    z: TensorId,
    ids: TensorId,
    w: TensorId,
    scales: TensorId,
    out: TensorId,
    clamp: f32,
) -> hpu::Result<()> {
    graph.node(UP, &[z, ids, w, scales], &[out], bytemuck::bytes_of(&clamp))
}

/// Builds a 2-token shared-expert pair plan (`[T * J + 1, 4]` i32) from `ids` `[T, J]` for `experts` experts.
pub fn pair(graph: &mut Graph, ids: TensorId, experts: usize, name: &str) -> hpu::Result<TensorId> {
    let &[tokens, slots] = &graph.spec(ids).shape[..] else {
        return Err(hpu::Error::Invalid("moe::pair: ids must be [T, J]".into()));
    };
    let plan = graph.internal(name, DType::I32, &[tokens * slots + 1, 4])?;
    let e = u32::try_from(experts).map_err(|_| hpu::Error::Invalid("moe::pair: experts".into()))?;
    graph.node(PAIR, &[ids], &[plan], bytemuck::bytes_of(&e))?;
    Ok(plan)
}

/// As [`up`], sharing MXFP4 weight loads across duplicate expert pairs planned by [`pair`].
pub fn up_paired(
    graph: &mut Graph,
    z: TensorId,
    plan: TensorId,
    w: TensorId,
    scales: TensorId,
    out: TensorId,
    clamp: f32,
) -> hpu::Result<()> {
    graph.node(UP_PAIRED, &[z, plan, w, scales], &[out], bytemuck::bytes_of(&clamp))
}

/// As [`down_partial_slice`], sharing MXFP4 weight loads across duplicate expert pairs planned by [`pair`].
#[expect(clippy::too_many_arguments, reason = "matches down_partial_slice plus pair plan")]
pub fn down_partial_paired_slice(
    graph: &mut Graph,
    a: TensorId,
    plan: TensorId,
    w: TensorId,
    scales: TensorId,
    out: TensorId,
    s0: u64,
    count: u64,
    total: u64,
    tag: &str,
) -> hpu::Result<TensorId> {
    let (&[tokens, slots, _], &[_, width]) = (&graph.spec(a).shape[..], &graph.spec(out).shape[..]) else {
        return Err(hpu::Error::Invalid("moe::down_paired: a must be [T, J, F] and out [T, L]".into()));
    };
    let name = format!("{}.partial{tag}", graph.spec(out).name);
    let partial = graph.internal(&name, DType::F32, &[tokens, slots, count, width])?;
    let params = [s0 as u32, total as u32];
    graph.node(DOWN_PAIRED, &[a, plan, w, scales], &[partial], bytemuck::cast_slice(&params))?;
    Ok(partial)
}

/// Expert GEMM 2 and the weighted combine: `a` bf16 `[T, J, F]`, `ids` i32 `[T, J]`, `weights` f32 `[T, J]`, `w` u8
/// `[E, F/2, L]` and `scales` u8 `[E, F/32, L]` into `out` bf16 `[T, L]`: [`down_partial`], then [`combine`].
pub fn down(
    graph: &mut Graph,
    a: TensorId,
    ids: TensorId,
    weights: TensorId,
    w: TensorId,
    scales: TensorId,
    out: TensorId,
) -> hpu::Result<()> {
    let partial = down_partial(graph, a, ids, w, scales, out)?;
    combine(graph, partial, ids, weights, out)
}

/// The first kernel of [`down`]: FP32 partial sums over input chunks, the internal `<out>.partial` f32
/// `[T, J, S, L]`. Apart from [`combine`] so that a graph can queue other TPC work between the two.
pub fn down_partial(
    graph: &mut Graph,
    a: TensorId,
    ids: TensorId,
    w: TensorId,
    scales: TensorId,
    out: TensorId,
) -> hpu::Result<TensorId> {
    let inputs = graph.spec(a).shape.get(2).copied().unwrap_or(0);
    let total = down_chunks(inputs);
    down_partial_slice(graph, a, ids, w, scales, out, 0, total, total, "")
}

/// Computes input chunks `s0 .. s0 + count` out of `total` chunks of [`down_partial`] into `<out>.partial<tag>`.
/// Splitting chunks across MME GEMMs preserves the exact FP32 summation order when combined via [`combine_norm_parts`].
#[expect(clippy::too_many_arguments, reason = "matches down_partial plus chunk slice")]
pub fn down_partial_slice(
    graph: &mut Graph,
    a: TensorId,
    ids: TensorId,
    w: TensorId,
    scales: TensorId,
    out: TensorId,
    s0: u64,
    count: u64,
    total: u64,
    tag: &str,
) -> hpu::Result<TensorId> {
    let (&[tokens, slots, _], &[_, width]) = (&graph.spec(a).shape[..], &graph.spec(out).shape[..]) else {
        return Err(hpu::Error::Invalid("moe::down: a must be [T, J, F] and out [T, L]".into()));
    };
    let name = format!("{}.partial{tag}", graph.spec(out).name);
    let partial = graph.internal(&name, DType::F32, &[tokens, slots, count, width])?;
    let params = [s0 as u32, total as u32];
    graph.node(DOWN, &[a, ids, w, scales], &[partial], bytemuck::cast_slice(&params))?;
    Ok(partial)
}

/// The second kernel of [`down`]: the sum of each expert's partials, rounded, and the weighted sum over slots.
pub fn combine(
    graph: &mut Graph,
    partial: TensorId,
    ids: TensorId,
    weights: TensorId,
    out: TensorId,
) -> hpu::Result<()> {
    graph.node(COMBINE, &[partial, ids, weights], &[out], &[])
}

/// Fused [`combine`] + RMSNorm with weight `norm` bf16 `[L]` and `eps`: skips materializing the unnormalized latent
/// sum in HBM and removes a kernel launch + barrier per MoE layer.
pub fn combine_norm(
    graph: &mut Graph,
    partial: TensorId,
    ids: TensorId,
    weights: TensorId,
    norm: TensorId,
    out: TensorId,
    eps: f32,
) -> hpu::Result<()> {
    combine_norm_parts(graph, &[partial], ids, weights, norm, out, eps)
}

/// As [`combine_norm`] over `1..=3` split partial tensors from [`down_partial_slice`], summed in exact order.
pub fn combine_norm_parts(
    graph: &mut Graph,
    partials: &[TensorId],
    ids: TensorId,
    weights: TensorId,
    norm: TensorId,
    out: TensorId,
    eps: f32,
) -> hpu::Result<()> {
    let (p0, p1, p2) = match *partials {
        [p0] => (p0, p0, p0),
        [p0, p1] => (p0, p1, p0),
        [p0, p1, p2] => (p0, p1, p2),
        _ => {
            return Err(hpu::Error::Invalid(format!(
                "moe::combine_norm_parts: {} parts (expected 1..=3)",
                partials.len()
            )));
        }
    };
    let params = [eps.to_bits(), partials.len() as u32];
    graph.node(COMBINE_NORM, &[p0, p1, p2, ids, weights, norm], &[out], bytemuck::cast_slice(&params))
}

/// Default MME tile height `R` for `tokens` tokens and `experts` experts (always `>= 64` so Synapse SRAM-pipelines
/// `mxfp4_dequant_tiles -> batch_gemm`).
pub fn tile_rows(tokens: u64, slots: u64, experts: u64) -> u64 {
    let avg = (tokens * slots) / experts.max(1);
    if avg >= 128 {
        256
    } else if avg >= 64 {
        128
    } else {
        64
    }
}

/// Routed experts on the MME via dynamic per-expert tiles of `rows` rows (power of two):
/// `z` bf16 `[T, L]`, `ids` i32 `[T, J]`, `weights` f32 `[T, J]`, `w1`/`s1` (`[E, L/2, F]` / `[E, L/32, F]`),
/// `w2`/`s2` (`[E, F/2, L]` / `[E, F/32, L]`) into `out` bf16 `[T, L]`. MXFP4 tiles are dequantized straight into
/// SRAM-pipelined `batch_gemm` inputs, so full BF16 weights are never materialized in HBM.
#[expect(clippy::too_many_arguments, reason = "matches the routed expert tensors plus clamp and tile height")]
pub fn experts_mme_tiled(
    graph: &mut Graph,
    z: TensorId,
    ids: TensorId,
    weights: TensorId,
    w1: TensorId,
    s1: TensorId,
    w2: TensorId,
    s2: TensorId,
    out: TensorId,
    clamp: f32,
    rows: u64,
) -> hpu::Result<()> {
    let (&[tokens, l], &[t_ids, slots], &[t_out, l_out]) =
        (&graph.spec(z).shape[..], &graph.spec(ids).shape[..], &graph.spec(out).shape[..])
    else {
        return Err(hpu::Error::Invalid("moe::experts_mme: z/out must be [T, L], ids [T, J]".into()));
    };
    let (e, l1, f) = check_expert_weights(graph, w1, s1)?;
    let (e2, f2, l2) = check_expert_weights(graph, w2, s2)?;
    if t_ids != tokens || t_out != tokens || l1 != l || l2 != l || l_out != l || f2 != f || e2 != e {
        return Err(hpu::Error::Invalid("moe::experts_mme: inconsistent shapes".into()));
    }
    if !rows.is_power_of_two() || rows == 0 || slots == 0 || slots > MME_MAX_SLOTS as u64 || e > MAX_EXPERTS as u64 {
        return Err(hpu::Error::Invalid(format!(
            "moe::experts_mme: rows {rows} (pow2), slots {slots} (<= {MME_MAX_SLOTS}), experts {e} (<= {MAX_EXPERTS})"
        )));
    }
    let shift = rows.trailing_zeros();
    let pairs = tokens * slots;
    let active = e.min(pairs);
    let tiles = active + (pairs - active) / rows;
    let prefix = graph.spec(out).name.clone();

    let ids_flat = graph.internal(&format!("{prefix}.ids_flat"), DType::I32, &[pairs])?;
    graph.reshape(ids, ids_flat)?;
    let block_count = graph.internal(&format!("{prefix}.block_count"), DType::I32, &[TPCS, e])?;
    graph.node(COUNT, &[ids_flat], &[block_count], &[])?;

    let tile_expert = graph.internal(&format!("{prefix}.tile_expert"), DType::I32, &[tiles])?;
    let pair_of_row = graph.internal(&format!("{prefix}.pair_of_row"), DType::I32, &[tiles, rows])?;
    let row_of_flat = graph.internal(&format!("{prefix}.row_of_flat"), DType::I32, &[pairs])?;
    let tile_rows = graph.internal(&format!("{prefix}.tile_rows"), DType::I32, &[tiles])?;
    let plan_params = [slots as u32, shift];
    graph.node(
        PLAN,
        &[ids_flat, block_count],
        &[tile_expert, pair_of_row, row_of_flat, tile_rows],
        bytemuck::cast_slice(&plan_params),
    )?;
    let row_of = graph.internal(&format!("{prefix}.row_of"), DType::I32, &[tokens, slots])?;
    graph.reshape(row_of_flat, row_of)?;

    let num_chunks = tiles.div_ceil(MAX_TILE_CHUNK);
    let chunk_size = tiles.div_ceil(num_chunks);
    let mut y_chunks = Vec::with_capacity(num_chunks as usize);
    let mut tile0 = 0u64;
    let mut chunk_idx = 0usize;
    while tile0 < tiles {
        let count = (tiles - tile0).min(chunk_size);
        let tag = if num_chunks == 1 { String::new() } else { format!(".c{chunk_idx}") };
        let tile0_u32 = tile0 as u32;

        let x = graph.internal(&format!("{prefix}.x{tag}"), DType::BF16, &[count, rows, l])?;
        graph.node(GATHER, &[z, tile_expert, pair_of_row], &[x], bytemuck::bytes_of(&tile0_u32))?;

        let w1_bf16 = graph.internal(&format!("{prefix}.w1_bf16{tag}"), DType::BF16, &[count, l, f])?;
        graph.node(DEQUANT_TILES, &[w1, s1, tile_expert], &[w1_bf16], bytemuck::bytes_of(&tile0_u32))?;
        let h = graph.internal(&format!("{prefix}.h{tag}"), DType::BF16, &[count, rows, f])?;
        graph.batch_gemm(x, w1_bf16, h, false, false)?;

        let a = graph.internal(&format!("{prefix}.a{tag}"), DType::BF16, &[count, rows, f])?;
        let act_params = [clamp.to_bits(), tile0_u32];
        graph.node(ACT, &[tile_rows, h], &[a], bytemuck::cast_slice(&act_params))?;

        let w2_bf16 = graph.internal(&format!("{prefix}.w2_bf16{tag}"), DType::BF16, &[count, f, l])?;
        graph.node(DEQUANT_TILES, &[w2, s2, tile_expert], &[w2_bf16], bytemuck::bytes_of(&tile0_u32))?;
        let y_chunk = graph.internal(&format!("{prefix}.y_tiles{tag}"), DType::BF16, &[count, rows, l])?;
        graph.batch_gemm(a, w2_bf16, y_chunk, false, false)?;
        y_chunks.push(y_chunk);

        tile0 += count;
        chunk_idx += 1;
    }

    let y_tiles = if y_chunks.len() == 1 {
        y_chunks[0]
    } else {
        let joined = graph.internal(&format!("{prefix}.y_tiles"), DType::BF16, &[tiles, rows, l])?;
        graph.concat(&y_chunks, joined, 0)?;
        joined
    };

    graph.node(COMBINE_ROWS, &[y_tiles, row_of, ids, weights], &[out], bytemuck::bytes_of(&shift))
}

/// Routed experts on the MME with automatic tile height [`tile_rows`].
#[expect(clippy::too_many_arguments, reason = "matches the routed expert tensors plus clamp")]
pub fn experts_mme(
    graph: &mut Graph,
    z: TensorId,
    ids: TensorId,
    weights: TensorId,
    w1: TensorId,
    s1: TensorId,
    w2: TensorId,
    s2: TensorId,
    out: TensorId,
    clamp: f32,
) -> hpu::Result<()> {
    let tokens = graph.spec(z).shape[0];
    let slots = graph.spec(ids).shape[1];
    let experts = graph.spec(w1).shape[0];
    let rows = tile_rows(tokens, slots, experts);
    experts_mme_tiled(graph, z, ids, weights, w1, s1, w2, s2, out, clamp, rows)
}

/// CPU reference of [`route`] for one token's `logits`: the expert ids and weights.
pub fn route_reference(logits: &[f32], bias: &[f32], slots: usize, scale: f32) -> (Vec<i32>, Vec<f32>) {
    let scores: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let key = |e: usize| {
        let k = scores[e] + bias[e];
        if k.is_nan() { f32::INFINITY } else { k }
    };
    // Stable sort, descending: equal keys keep ascending expert order.
    order.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
    let chosen = &order[..slots];
    let total: f32 = chosen.iter().map(|&e| f64::from(scores[e])).sum::<f64>() as f32;
    let ids = chosen.iter().map(|&e| e as i32).collect();
    let weights = chosen.iter().map(|&e| scores[e] / total * scale).collect();
    (ids, weights)
}

/// The routed experts' clamped ReLU² with two roundings: `bf16(max(bf16(c·tanh(h/c)), 0)²)`, with f64 `tanh`.
pub fn routed_activation(h: bf16, clamp: f32) -> bf16 {
    let c = bf16::from_f32((f64::from(clamp) * (f64::from(h.to_f32()) / f64::from(clamp)).tanh()) as f32);
    let c = c.to_f32().max(0.0);
    bf16::from_f32(c * c)
}

/// `bf16(W · x)` for `W` `[n, k]` (checkpoint layout, dequantized) with an f64 sum.
pub fn gemv_reference(w: &[bf16], x: &[bf16], n: usize, k: usize) -> Vec<bf16> {
    (0..n)
        .map(|row| {
            let dot: f64 =
                w[row * k..][..k].iter().zip(x).map(|(a, b)| f64::from(a.to_f32()) * f64::from(b.to_f32())).sum();
            bf16::from_f32(dot as f32)
        })
        .collect()
}

/// `bf16(Σ_j fp32(o_j) · weight_j)` in slot order with fused multiply-adds, for `outputs[j]` of one token.
pub fn combine_reference(outputs: &[Vec<bf16>], weights: &[f32]) -> Vec<bf16> {
    let width = outputs.first().map_or(0, Vec::len);
    let mut acc = vec![0f32; width];
    for (o, &w) in outputs.iter().zip(weights) {
        for (a, v) in acc.iter_mut().zip(o) {
            *a = v.to_f32().mul_add(w, *a);
        }
    }
    acc.into_iter().map(bf16::from_f32).collect()
}

fn instantiate_route(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32, T::DATA_F32, T::DATA_I32], &[T::DATA_I32, T::DATA_F32, T::DATA_BF16])?;
    let [scale, window]: [u32; 2] = node.params().ok_or_else(|| Refusal::params("expected [scale, window]"))?;
    let &[width, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("pre must be [T, E + L]")) };
    let &[experts] = node.inputs[1].sizes() else { return Err(Refusal::shape("bias must be [E]")) };
    let &[slots, _] = node.outputs[0].sizes() else { return Err(Refusal::shape("ids must be [T, J]")) };
    let &[latent, _] = node.outputs[2].sizes() else { return Err(Refusal::shape("z must be [T, L]")) };
    if experts % 64 != 0 || experts > MAX_EXPERTS as u64 || slots == 0 || slots > MAX_SLOTS as u64 || slots > experts {
        return Err(Refusal::shape(format!("{experts} experts (64k, <= 512), {slots} slots (<= 64)")));
    }
    expect("live", node.inputs[2].sizes(), &[1])?;
    if window == 0 || tokens % u64::from(window) != 0 {
        return Err(Refusal::shape(format!("{tokens} tokens in windows of {window}")));
    }
    if latent % 128 != 0 || width != experts + latent {
        return Err(Refusal::shape(format!("pre of {width} columns for {experts} experts and {latent} latent (128k)")));
    }
    expect("ids", node.outputs[0].sizes(), &[slots, tokens])?;
    expect("weights", node.outputs[1].sizes(), &[slots, tokens])?;
    expect("z", node.outputs[2].sizes(), &[latent, tokens])?;
    // A prompt's tokens are a work list: the compiler shares the split below out unevenly.
    if tokens >= MME_THRESHOLD {
        return Ok(Instance {
            index_space: vec![TPCS],
            inputs: vec![Access::Whole; 3],
            outputs: vec![Access::Whole; 3],
            scalars: vec![scale, window, TPCS as u32],
        });
    }
    let per_token = |n| Access::Tiled(vec![DimMap::all(n), DimMap::tile(1, 1)]);
    Ok(Instance {
        index_space: vec![2, tokens],
        inputs: vec![per_token(width), Access::Tiled(vec![DimMap::all(experts)]), Access::Tiled(vec![DimMap::all(1)])],
        outputs: vec![per_token(slots), per_token(slots), per_token(latent)],
        scalars: vec![scale, window, 0],
    })
}

/// Checks a weight pair `w` `[N, K/2, E]`, `scales` `[N, K/32, E]` (TPC order); returns (N, K, E).
fn expert_weights(node: &Node<'_>, w: usize) -> Result<(u64, u64, u64), Refusal> {
    let &[n, half, experts] = node.inputs[w].sizes() else { return Err(Refusal::shape("w must be [E, K/2, N]")) };
    let k = 2 * half;
    if n % COLUMNS as u64 != 0 || k % INPUT_STEP as u64 != 0 {
        return Err(Refusal::shape(format!("expert weights [N {n}, K {k}] need N % 256 == 0, K % 128 == 0")));
    }
    expect("scales", node.inputs[w + 1].sizes(), &[n, k / mxfp4::BLOCK as u64, experts])?;
    Ok((n, k, experts))
}

fn instantiate_pair(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_I32], &[T::DATA_I32])?;
    let experts: u32 = node.params().ok_or_else(|| Refusal::params("expected num_experts"))?;
    if experts == 0 || experts > MAX_EXPERTS as u32 {
        return Err(Refusal::params(format!("moe_pair experts {experts} > {MAX_EXPERTS}")));
    }
    let &[slots, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("ids must be [T, J]")) };
    expect("plan", node.outputs[0].sizes(), &[4, slots * tokens + 1])?;
    Ok(Instance {
        index_space: vec![1],
        inputs: vec![Access::Whole],
        outputs: vec![Access::Whole],
        scalars: vec![experts],
    })
}

fn instantiate_up_paired(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_I32, T::DATA_U8, T::DATA_U8], &[T::DATA_BF16])?;
    let clamp: f32 = node.params().ok_or_else(|| Refusal::params("expected the clamp"))?;
    let (f, l, _) = expert_weights(node, 2)?;
    let &[_, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("z must be [T, L]")) };
    expect("z", node.inputs[0].sizes(), &[l, tokens])?;
    let &[_, slots, t_out] = node.outputs[0].sizes() else { return Err(Refusal::shape("out must be [T, J, F]")) };
    if t_out != tokens || f % COLUMNS as u64 != 0 {
        return Err(Refusal::shape("moe_up_paired out shape"));
    }
    expect("out", node.outputs[0].sizes(), &[f, slots, tokens])?;
    expect("plan", node.inputs[1].sizes(), &[4, slots * tokens + 1])?;
    Ok(Instance {
        index_space: vec![TPCS],
        inputs: vec![Access::Whole; 4],
        outputs: vec![Access::Whole],
        scalars: vec![clamp.to_bits(), (1.0 / clamp).to_bits(), TPCS as u32],
    })
}

fn instantiate_down_paired(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_I32, T::DATA_U8, T::DATA_U8], &[T::DATA_F32])?;
    let [s0, total]: [u32; 2] = node.params().ok_or_else(|| Refusal::params("expected [s0, total_chunks]"))?;
    let (l, f, _) = expert_weights(node, 2)?;
    let &[_, slots, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("a must be [T, J, F]")) };
    expect("a", node.inputs[0].sizes(), &[f, slots, tokens])?;
    expect("plan", node.inputs[1].sizes(), &[4, slots * tokens + 1])?;
    let &[_, chunks, _, _] = node.outputs[0].sizes() else {
        return Err(Refusal::shape("partial must be [T, J, S, L]"));
    };
    expect("partial", node.outputs[0].sizes(), &[l, chunks, slots, tokens])?;
    let total64 = u64::from(total);
    if chunks == 0 || total64 == 0 || u64::from(s0) + chunks > total64 || f % (total64 * INPUT_STEP as u64) != 0 {
        return Err(Refusal::shape("moe_down_paired chunks"));
    }
    Ok(Instance {
        index_space: vec![TPCS],
        inputs: vec![Access::Whole; 4],
        outputs: vec![Access::Whole],
        scalars: vec![TPCS as u32, s0, total],
    })
}

fn instantiate_up(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_I32, T::DATA_U8, T::DATA_U8], &[T::DATA_BF16])?;
    let clamp: f32 = node.params().ok_or_else(|| Refusal::params("expected the clamp"))?;
    let (f, l, _) = expert_weights(node, 2)?;
    let &[_, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("z must be [T, L]")) };
    expect("z", node.inputs[0].sizes(), &[l, tokens])?;
    let &[slots, _] = node.inputs[1].sizes() else { return Err(Refusal::shape("ids must be [T, J]")) };
    expect("ids", node.inputs[1].sizes(), &[slots, tokens])?;
    expect("out", node.outputs[0].sizes(), &[f, slots, tokens])?;
    let columns = COLUMNS as u64;
    if f % columns != 0 {
        return Err(Refusal::shape(format!("expert hidden {f} must be a multiple of {columns}")));
    }
    Ok(Instance {
        index_space: vec![TPCS],
        inputs: vec![Access::Whole; 4],
        outputs: vec![Access::Whole],
        scalars: vec![clamp.to_bits(), (1.0 / clamp).to_bits(), TPCS as u32],
    })
}

fn instantiate_down(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_I32, T::DATA_U8, T::DATA_U8], &[T::DATA_F32])?;
    let [s0, total]: [u32; 2] = node.params().ok_or_else(|| Refusal::params("expected [s0, total_chunks]"))?;
    let (l, f, _) = expert_weights(node, 2)?;
    let &[_, slots, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("a must be [T, J, F]")) };
    expect("a", node.inputs[0].sizes(), &[f, slots, tokens])?;
    expect("ids", node.inputs[1].sizes(), &[slots, tokens])?;
    let &[_, chunks, _, _] = node.outputs[0].sizes() else {
        return Err(Refusal::shape("partial must be [T, J, S, L]"));
    };
    expect("partial", node.outputs[0].sizes(), &[l, chunks, slots, tokens])?;
    let total64 = u64::from(total);
    if chunks == 0 || total64 == 0 || u64::from(s0) + chunks > total64 || f % (total64 * INPUT_STEP as u64) != 0 {
        return Err(Refusal::shape(format!("{f} inputs do not split into {s0}..+{chunks} of {total} chunks of 128s")));
    }
    Ok(Instance {
        index_space: vec![TPCS],
        inputs: vec![Access::Whole; 4],
        outputs: vec![Access::Whole],
        scalars: vec![TPCS as u32, s0, total],
    })
}

fn instantiate_combine(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32, T::DATA_I32, T::DATA_F32], &[T::DATA_BF16])?;
    let &[l, chunks, slots, tokens] = node.inputs[0].sizes() else {
        return Err(Refusal::shape("partial must be [T, J, S, L]"));
    };
    if l % COLUMNS as u64 != 0 {
        return Err(Refusal::shape(format!("{l} outputs, not a multiple of {COLUMNS}")));
    }
    expect("ids", node.inputs[1].sizes(), &[slots, tokens])?;
    expect("weights", node.inputs[2].sizes(), &[slots, tokens])?;
    expect("out", node.outputs[0].sizes(), &[l, tokens])?;
    let per_token = |n| Access::Tiled(vec![DimMap::all(n), DimMap::tile(1, 1)]);
    Ok(Instance {
        index_space: vec![l / COLUMNS as u64, tokens],
        inputs: vec![
            Access::Tiled(vec![
                DimMap::tile(0, COLUMNS as u64),
                DimMap::all(chunks),
                DimMap::all(slots),
                DimMap::tile(1, 1),
            ]),
            per_token(slots),
            per_token(slots),
        ],
        outputs: vec![Access::Tiled(vec![DimMap::tile(0, COLUMNS as u64), DimMap::tile(1, 1)])],
        scalars: Vec::new(),
    })
}

fn instantiate_combine_norm(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32, T::DATA_F32, T::DATA_F32, T::DATA_I32, T::DATA_F32, T::DATA_BF16], &[T::DATA_BF16])?;
    let [eps_bits, n_parts]: [u32; 2] = node.params().ok_or_else(|| Refusal::params("expected [eps, n_parts]"))?;
    if !(1..=3).contains(&n_parts) {
        return Err(Refusal::params(format!("n_parts {n_parts} not in 1..=3")));
    }
    let &[l, chunks0, slots, tokens] = node.inputs[0].sizes() else {
        return Err(Refusal::shape("p0 must be [T, J, S0, L]"));
    };
    if l % COLUMNS as u64 != 0 || l > 2048 || slots > MAX_SLOTS as u64 {
        return Err(Refusal::shape(format!("{l} outputs (<= 2048), {slots} slots (<= {MAX_SLOTS})")));
    }
    let &[_, chunks1, _, _] = node.inputs[1].sizes() else { return Err(Refusal::shape("p1 must be [T, J, S1, L]")) };
    let &[_, chunks2, _, _] = node.inputs[2].sizes() else { return Err(Refusal::shape("p2 must be [T, J, S2, L]")) };
    expect("p1", node.inputs[1].sizes(), &[l, chunks1, slots, tokens])?;
    expect("p2", node.inputs[2].sizes(), &[l, chunks2, slots, tokens])?;
    expect("ids", node.inputs[3].sizes(), &[slots, tokens])?;
    expect("weights", node.inputs[4].sizes(), &[slots, tokens])?;
    expect("norm", node.inputs[5].sizes(), &[l])?;
    expect("out", node.outputs[0].sizes(), &[l, tokens])?;
    let per_token = |n| Access::Tiled(vec![DimMap::all(n), DimMap::tile(0, 1)]);
    let part = |ch| Access::Tiled(vec![DimMap::all(l), DimMap::all(ch), DimMap::all(slots), DimMap::tile(0, 1)]);
    Ok(Instance {
        index_space: vec![tokens],
        inputs: vec![
            part(chunks0),
            part(chunks1),
            part(chunks2),
            per_token(slots),
            per_token(slots),
            Access::Tiled(vec![DimMap::all(l)]),
        ],
        outputs: vec![per_token(l)],
        scalars: vec![eps_bits, n_parts],
    })
}

fn instantiate_count(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_I32], &[T::DATA_I32])?;
    let &[_pairs] = node.inputs[0].sizes() else { return Err(Refusal::shape("ids must be flat [P]")) };
    let &[experts, blocks] = node.outputs[0].sizes() else {
        return Err(Refusal::shape("block_count must be [B_cnt, E]"));
    };
    if experts == 0 || experts > MAX_EXPERTS as u64 || blocks == 0 {
        return Err(Refusal::shape(format!("{experts} experts (<= {MAX_EXPERTS}), {blocks} blocks")));
    }
    Ok(Instance {
        index_space: vec![blocks],
        inputs: vec![Access::Whole],
        outputs: vec![Access::Tiled(vec![DimMap::all(experts), DimMap::tile(0, 1)])],
        scalars: Vec::new(),
    })
}

fn instantiate_plan(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_I32, T::DATA_I32], &[T::DATA_I32, T::DATA_I32, T::DATA_I32, T::DATA_I32])?;
    let [slots, shift]: [u32; 2] = node.params().ok_or_else(|| Refusal::params("expected [slots, shift]"))?;
    let &[pairs] = node.inputs[0].sizes() else { return Err(Refusal::shape("ids must be flat [P]")) };
    let &[experts, blocks] = node.inputs[1].sizes() else {
        return Err(Refusal::shape("block_count must be [B_cnt, E]"));
    };
    let &[tiles] = node.outputs[0].sizes() else { return Err(Refusal::shape("tile_expert must be [N]")) };
    let rows = 1u64 << shift;
    if slots == 0 || slots > MME_MAX_SLOTS as u32 || experts == 0 || experts > MAX_EXPERTS as u64 || blocks == 0 {
        return Err(Refusal::shape(format!("slots {slots}, experts {experts}, blocks {blocks}")));
    }
    expect("pair_of_row", node.outputs[1].sizes(), &[rows, tiles])?;
    expect("row_of", node.outputs[2].sizes(), &[pairs])?;
    expect("tile_rows", node.outputs[3].sizes(), &[tiles])?;
    Ok(Instance {
        index_space: vec![blocks],
        inputs: vec![Access::Whole, Access::Whole],
        outputs: vec![Access::Whole; 4],
        scalars: vec![slots, shift],
    })
}

fn instantiate_gather(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_I32, T::DATA_I32], &[T::DATA_BF16])?;
    let tile0: u32 = node.params().ok_or_else(|| Refusal::params("expected tile0"))?;
    let &[l, _tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("z must be [T, L]")) };
    let &[total_tiles] = node.inputs[1].sizes() else { return Err(Refusal::shape("tile_expert must be [N_total]")) };
    let &[rows, n_por] = node.inputs[2].sizes() else { return Err(Refusal::shape("pair_of_row must be [N_total, R]")) };
    let &[lx, rx, count] = node.outputs[0].sizes() else { return Err(Refusal::shape("x must be [N_chunk, R, L]")) };
    if l % INPUT_STEP as u64 != 0
        || rows % 4 != 0
        || n_por != total_tiles
        || lx != l
        || rx != rows
        || u64::from(tile0) + count > total_tiles
    {
        return Err(Refusal::shape(format!(
            "gather: l {l}/{lx}, r {rows}/{rx}, tile0 {tile0}+{count} > {total_tiles}"
        )));
    }
    Ok(Instance {
        index_space: vec![rows / 4, count],
        inputs: vec![
            Access::Whole,
            Access::Tiled(vec![DimMap::all(total_tiles)]),
            Access::Tiled(vec![DimMap::all(rows), DimMap::all(total_tiles)]),
        ],
        outputs: vec![Access::Tiled(vec![DimMap::all(l), DimMap::tile(0, 4), DimMap::tile(1, 1)])],
        scalars: vec![tile0],
    })
}

fn instantiate_dequant_tiles(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_U8, T::DATA_U8, T::DATA_I32], &[T::DATA_BF16])?;
    let tile0: u32 = node.params().ok_or_else(|| Refusal::params("expected tile0"))?;
    let (n_out, k, e) = expert_weights(node, 0)?;
    let &[total_tiles] = node.inputs[2].sizes() else { return Err(Refusal::shape("tile_expert must be [N_total]")) };
    let &[no, ko, count] = node.outputs[0].sizes() else {
        return Err(Refusal::shape("out must be [N_chunk, K, N_out]"));
    };
    if no != n_out || ko != k || u64::from(tile0) + count > total_tiles {
        return Err(Refusal::shape(format!(
            "dequant_tiles: out [{no},{ko},{count}], tile0 {tile0}, total {total_tiles}"
        )));
    }
    Ok(Instance {
        index_space: vec![n_out / mxfp4::GROUP as u64, k / mxfp4::BLOCK as u64, count],
        inputs: vec![
            Access::Tiled(vec![
                DimMap::tile(0, mxfp4::GROUP as u64),
                DimMap::tile(1, mxfp4::BLOCK as u64 / 2),
                DimMap::all(e),
            ]),
            Access::Tiled(vec![DimMap::tile(0, mxfp4::GROUP as u64), DimMap::tile(1, 1), DimMap::all(e)]),
            Access::Tiled(vec![DimMap::all(total_tiles)]),
        ],
        outputs: vec![Access::Tiled(vec![
            DimMap::tile(0, mxfp4::GROUP as u64),
            DimMap::tile(1, mxfp4::BLOCK as u64),
            DimMap::tile(2, 1),
        ])],
        scalars: vec![tile0],
    })
}

fn instantiate_act(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_I32, T::DATA_BF16], &[T::DATA_BF16])?;
    let [clamp_bits, tile0]: [u32; 2] = node.params().ok_or_else(|| Refusal::params("expected [clamp, tile0]"))?;
    let clamp = f32::from_bits(clamp_bits);
    let &[total_tiles] = node.inputs[0].sizes() else { return Err(Refusal::shape("tile_rows must be [N_total]")) };
    let &[f, rows, count] = node.inputs[1].sizes() else { return Err(Refusal::shape("h must be [N_chunk, R, F]")) };
    if f % 512 != 0 || u64::from(tile0) + count > total_tiles {
        return Err(Refusal::shape(format!("moe_act: f {f} (% 512), tile0 {tile0}+{count} > {total_tiles}")));
    }
    expect("out", node.outputs[0].sizes(), &[f, rows, count])?;
    let r_step = rows.min(8);
    if rows % r_step != 0 {
        return Err(Refusal::shape(format!("moe_act: rows {rows} not divisible by {r_step}")));
    }
    let io = Access::Tiled(vec![DimMap::tile(0, 512), DimMap::tile(1, r_step), DimMap::tile(2, 1)]);
    Ok(Instance {
        index_space: vec![f / 512, rows / r_step, count],
        inputs: vec![Access::Tiled(vec![DimMap::all(total_tiles)]), io.clone()],
        outputs: vec![io],
        scalars: vec![clamp_bits, (1.0 / clamp).to_bits(), tile0, r_step as u32],
    })
}

fn instantiate_combine_rows(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_I32, T::DATA_I32, T::DATA_F32], &[T::DATA_BF16])?;
    let shift: u32 = node.params().ok_or_else(|| Refusal::params("expected shift"))?;
    let &[l, rows, _tiles] = node.inputs[0].sizes() else { return Err(Refusal::shape("y_tiles must be [N, R, L]")) };
    if l % COLUMNS as u64 != 0 || rows != (1u64 << shift) {
        return Err(Refusal::shape(format!("moe_combine_rows: l {l}, rows {rows}, shift {shift}")));
    }
    let &[slots, tokens] = node.inputs[1].sizes() else { return Err(Refusal::shape("row_of must be [T, J]")) };
    expect("ids", node.inputs[2].sizes(), &[slots, tokens])?;
    expect("weights", node.inputs[3].sizes(), &[slots, tokens])?;
    expect("out", node.outputs[0].sizes(), &[l, tokens])?;
    let per_token = Access::Tiled(vec![DimMap::all(slots), DimMap::tile(1, 1)]);
    Ok(Instance {
        index_space: vec![l / COLUMNS as u64, tokens],
        inputs: vec![Access::Whole, per_token.clone(), per_token.clone(), per_token],
        outputs: vec![Access::Tiled(vec![DimMap::tile(0, COLUMNS as u64), DimMap::tile(1, 1)])],
        scalars: vec![shift],
    })
}

/// Checks the graph-side shapes of an expert weight pair: `w` u8 `[E, K/2, N]`, `scales` u8 `[E, K/32, N]`.
pub fn check_expert_weights(graph: &Graph, w: TensorId, scales: TensorId) -> hpu::Result<(u64, u64, u64)> {
    let (ws, ss) = (graph.spec(w), graph.spec(scales));
    match ws.shape[..] {
        [e, half, n]
            if ws.dtype == DType::U8
                && ss.dtype == DType::U8
                && n % COLUMNS as u64 == 0
                && (2 * half) % INPUT_STEP as u64 == 0
                && ss.shape == [e, 2 * half / mxfp4::BLOCK as u64, n] =>
        {
            Ok((e, 2 * half, n))
        }
        _ => Err(hpu::Error::Invalid(format!(
            "expert weights u8 [E, K/2, N] {:?} and scales u8 [E, K/32, N] {:?} (N % 256 == 0, K % 128 == 0)",
            ws.shape, ss.shape
        ))),
    }
}
