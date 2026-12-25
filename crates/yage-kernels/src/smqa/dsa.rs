//! DSA indexer cache, fused decode/verify scan, and SRAM-pipelined MME prefill top-K selection.

use half::bf16;
use hpu::{DType, Graph, TensorId};

use super::fp8::Fp8Cache;
use super::{GROUP, INDEX_HEADS, PAGE_ROWS, pages, prefill_mask, seqs_access};
use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, TPCS, api, expect_sizes as expect};

pub const INDEX_STORE: &str = "yage_index_store";
pub const INDEX_Q_QUANT: &str = "yage_index_q_quant";
pub const DSA_SCORE_FUSED: &str = "yage_dsa_score_fused";
pub const DSA_REDUCE: &str = "yage_dsa_reduce";
pub const INDEX_GATHER_PAGE: &str = "yage_index_gather_page";
pub const DSA_PAGE_FIRST: &str = "yage_dsa_page_first";
pub const DSA_REDUCE_BF: &str = "yage_dsa_reduce_bf";
pub const DSA_SCORES_FIRST_BF: &str = "yage_dsa_scores_first_bf";
pub const DSA_SCORES_SQZ_BF: &str = "yage_dsa_scores_sqz_bf";
pub const DSA_SCORES_MERGE4_BF: &str = "yage_dsa_scores_merge4_bf";

pub(crate) const KERNELS: [Kernel; 10] = [
    Kernel {
        guid: INDEX_STORE,
        elf: elfs::INDEX_STORE,
        instantiate: instantiate_index_store,
        in_place: &[(0, 2), (1, 3)],
    },
    Kernel { guid: INDEX_Q_QUANT, elf: elfs::INDEX_Q_QUANT, instantiate: instantiate_index_q_quant, in_place: &[] },
    Kernel {
        guid: DSA_SCORE_FUSED,
        elf: elfs::DSA_SCORE_FUSED,
        instantiate: instantiate_dsa_score_fused,
        in_place: &[],
    },
    Kernel { guid: DSA_REDUCE, elf: elfs::DSA_REDUCE, instantiate: instantiate_dsa_reduce, in_place: &[] },
    Kernel {
        guid: INDEX_GATHER_PAGE,
        elf: elfs::INDEX_GATHER_PAGE,
        instantiate: instantiate_index_gather_page,
        in_place: &[],
    },
    Kernel { guid: DSA_PAGE_FIRST, elf: elfs::DSA_PAGE_FIRST, instantiate: instantiate_dsa_page_first, in_place: &[] },
    Kernel { guid: DSA_REDUCE_BF, elf: elfs::DSA_REDUCE_BF, instantiate: instantiate_dsa_reduce_bf, in_place: &[] },
    Kernel {
        guid: DSA_SCORES_FIRST_BF,
        elf: elfs::DSA_SCORES_FIRST_BF,
        instantiate: instantiate_dsa_scores_first_bf,
        in_place: &[],
    },
    Kernel {
        guid: DSA_SCORES_SQZ_BF,
        elf: elfs::DSA_SCORES_SQZ_BF,
        instantiate: instantiate_dsa_scores_sqz_bf,
        in_place: &[],
    },
    Kernel {
        guid: DSA_SCORES_MERGE4_BF,
        elf: elfs::DSA_SCORES_MERGE4_BF,
        instantiate: instantiate_dsa_scores_merge4_bf,
        in_place: &[],
    },
];

/// Quantizes indexer keys `x` bf16 `[T, 128]` into Gaudi2 native fp8_143 transposed paged `cache` (`values`
/// `F8E4M3 [pages, 64, 128, 256]`, `scales` `F32 [pages, 16384]`) in place, returning the updated cache.
pub fn index_store(graph: &mut Graph, x: TensorId, seqs: TensorId, cache: Fp8Cache) -> hpu::Result<Fp8Cache> {
    let mut stored = |t: TensorId| {
        let name = format!("{}.stored", graph.spec(t).name);
        graph.updated(t, &name)
    };
    let new = Fp8Cache { values: stored(cache.values)?, scales: stored(cache.scales)? };
    graph.node(INDEX_STORE, &[x, seqs, cache.values, cache.scales], &[new.values, new.scales], &[])?;
    Ok(new)
}

/// Quantizes indexer queries `qi` bf16 `[T, 4 * 128]` to `iq_f8` `F8E4M3 [T * 4, 128]` (device byte order) and
/// folds query scales into `w_eff` `F32 [T, 4]`: `w_eff[t, h] = (w[t, h] * weight_scale) * s_q[t, h]`.
pub fn index_q_quant(
    graph: &mut Graph,
    qi: TensorId,
    weights: TensorId,
    iq_f8: TensorId,
    w_eff: TensorId,
    weight_scale: f32,
) -> hpu::Result<()> {
    index_q_quant_slice(graph, qi, weights, 0, iq_f8, w_eff, weight_scale)
}

/// As [`index_q_quant`], reading the 4 head weights from columns `w_col..w_col + 4` of a wider `weights` `[T, W]`.
pub fn index_q_quant_slice(
    graph: &mut Graph,
    qi: TensorId,
    weights: TensorId,
    w_col: usize,
    iq_f8: TensorId,
    w_eff: TensorId,
    weight_scale: f32,
) -> hpu::Result<()> {
    let col = u32::try_from(w_col).map_err(|_| hpu::Error::Invalid("index_q_quant: w_col".into()))?;
    graph.node(INDEX_Q_QUANT, &[qi, weights], &[iq_f8, w_eff], bytemuck::cast_slice(&[weight_scale.to_bits(), col]))
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ReduceParams {
    fan_in: u32,
    log2_out_s: u32,
    log2_unrev: u32,
    is_final: u32,
}

/// Fused paged TPC DSA indexer + hierarchical exact VLM top-K (decode & verify, and dense `context <= top_k` steps):
/// scans `cache` (`[pages, 64, 128, 256]` `F8E4M3`) directly via `mac.f8_143` up to each token's actual position + 1.
#[expect(clippy::too_many_arguments, reason = "shared interface for both DSA graph paths")]
pub fn dsa_select_fused(
    graph: &mut Graph,
    iq_f8: TensorId,
    w_eff: TensorId,
    cache: Fp8Cache,
    seqs: TensorId,
    context: usize,
    list: TensorId,
    count: TensorId,
) -> hpu::Result<()> {
    let slices = pages(context);
    if !slices.is_power_of_two() || slices > 64 {
        return Err(hpu::Error::Invalid(format!(
            "dsa_select_fused: pages({context}) = {slices}, need power of 2 <= 64"
        )));
    }

    let list_spec = graph.spec(list);
    let (prefix, tokens, top_k) = (list_spec.name.clone(), list_spec.shape[0], list_spec.shape[1]);
    // Split pages into 8 slices for small-batch/verify contexts (8K..64K) so all 24 TPCs stay busy.
    // The reduction still visits candidates in position order, including ties across a split.
    let slices = match (slices, tokens) {
        (1, 1..=6) if context > 4096 => 8,
        (2, 1..=6) => 8,
        (4, 1..=3) => 8,
        _ => slices,
    };
    let log2_s = slices.trailing_zeros();
    let (cand_k, cand_r) = if slices == 1 {
        (list, count)
    } else {
        let shape = [tokens * slices as u64, top_k];
        (
            graph.internal(&format!("{prefix}.c1.k"), DType::I32, &shape)?,
            graph.internal(&format!("{prefix}.c1.r"), DType::I32, &shape)?,
        )
    };
    graph.node(
        DSA_SCORE_FUSED,
        &[iq_f8, w_eff, cache.values, cache.scales, seqs],
        &[cand_k, cand_r],
        bytemuck::bytes_of(&log2_s),
    )?;
    if slices == 1 {
        return Ok(());
    }
    if slices <= 8 {
        let p = ReduceParams { fan_in: slices as u32, log2_out_s: 0, log2_unrev: log2_s, is_final: 1 };
        graph.node(DSA_REDUCE, &[cand_k, cand_r, seqs], &[list, count], bytemuck::bytes_of(&p))
    } else {
        let mid_s = slices / 8;
        let log2_mid = mid_s.trailing_zeros();
        let mid_k = graph.internal(&format!("{prefix}.c2.k"), DType::I32, &[tokens * mid_s as u64, top_k])?;
        let mid_r = graph.internal(&format!("{prefix}.c2.r"), DType::I32, &[tokens * mid_s as u64, top_k])?;
        let p1 = ReduceParams { fan_in: 8, log2_out_s: log2_mid, log2_unrev: log2_s, is_final: 0 };
        graph.node(DSA_REDUCE, &[cand_k, cand_r, seqs], &[mid_k, mid_r], bytemuck::bytes_of(&p1))?;
        let p2 = ReduceParams { fan_in: mid_s as u32, log2_out_s: 0, log2_unrev: 0, is_final: 1 };
        graph.node(DSA_REDUCE, &[mid_k, mid_r, seqs], &[list, count], bytemuck::bytes_of(&p2))
    }
}

/// Gathers one index-cache page and emits SRAM-pipelined `GEMM -> dsa_reduce_bf` 16-bit order keys `[tc, l_page]`.
#[expect(clippy::too_many_arguments, reason = "internal graph helper matching dsa_select_prefill tensors")]
fn score_page_bf(
    graph: &mut Graph,
    tag: &str,
    page_idx: u32,
    cache: Fp8Cache,
    seqs: TensorId,
    dep: TensorId,
    iq_c: TensorId,
    we_c: TensorId,
    tc: u64,
    l_page: u64,
) -> hpu::Result<TensorId> {
    let ik = graph.internal(&format!("{tag}.ik"), DType::F8E4M3, &[GROUP as u64, l_page])?;
    let sc = graph.internal(&format!("{tag}.sc"), DType::F32, &[l_page])?;
    let scb = graph.internal(&format!("{tag}.scb"), DType::BF16, &[l_page])?;
    graph.node(
        INDEX_GATHER_PAGE,
        &[cache.values, cache.scales, seqs, dep],
        &[ik, sc, scb],
        bytemuck::bytes_of(&page_idx),
    )?;
    let dots = graph.internal(&format!("{tag}.d"), DType::BF16, &[tc * INDEX_HEADS as u64, l_page])?;
    graph.gemm(iq_c, ik, dots, false, false)?;
    let scores = graph.internal(&format!("{tag}.s"), DType::BF16, &[tc, l_page])?;
    graph.node(DSA_REDUCE_BF, &[dots, scb, we_c], &[scores], &[])?;
    Ok(scores)
}

/// Prefill DSA using native FP8 MME dots. When all keys fit in top-K, [`dsa_select_fused`] skips the GEMM. One page
/// uses exact FP32 scores and can emit the membership `[T, context]` directly for [`super::attend_prefill`]. Several
/// pages keep each page's BF16 dots in SRAM (`GEMM -> dsa_reduce_bf`), squeeze the candidates above the running
/// threshold as paired 16-bit keys and positions and merge up to eight pages at a time into the running top-K.
#[expect(clippy::too_many_arguments, reason = "shared interface for both DSA graph paths")]
pub fn dsa_select_prefill(
    graph: &mut Graph,
    iq_f8: TensorId,
    w_eff: TensorId,
    cache: Fp8Cache,
    seqs: TensorId,
    context: usize,
    list: TensorId,
    count: TensorId,
) -> hpu::Result<()> {
    let list_spec = graph.spec(list);
    let (prefix, tokens, top_k) = (list_spec.name.clone(), list_spec.shape[0], list_spec.shape[1]);
    let direct_mask = prefill_mask(graph, count, tokens, context, top_k)?;
    if context as u64 <= top_k {
        return dsa_select_fused(graph, iq_f8, w_eff, cache, seqs, context, list, count);
    }
    let num_pages = pages(context);
    if num_pages == 1 {
        let l_page = context.next_multiple_of(256) as u64;
        let ik = graph.internal(&format!("{prefix}.p0.ik"), DType::F8E4M3, &[GROUP as u64, l_page])?;
        let sc = graph.internal(&format!("{prefix}.p0.sc"), DType::F32, &[l_page])?;
        let scb = graph.internal(&format!("{prefix}.p0.scb"), DType::BF16, &[l_page])?;
        graph.node(
            INDEX_GATHER_PAGE,
            &[cache.values, cache.scales, seqs, seqs],
            &[ik, sc, scb],
            bytemuck::bytes_of(&0u32),
        )?;
        let dots = graph.internal(&format!("{prefix}.p0.dots"), DType::F32, &[tokens * INDEX_HEADS as u64, l_page])?;
        graph.gemm(iq_f8, ik, dots, false, false)?;
        let threshold = graph.internal(&format!("{prefix}.p0.thr"), DType::I32, &[tokens])?;
        let flag = if direct_mask { 2u32 } else { 1 };
        return graph.node(
            DSA_PAGE_FIRST,
            &[dots, sc, w_eff, seqs],
            &[list, count, threshold],
            bytemuck::cast_slice(&[flag, 0]),
        );
    }
    let l_page = PAGE_ROWS as u64;
    let chunk = 1024u64.min(tokens);
    let mut list_parts = Vec::new();
    let mut count_parts = Vec::new();
    let mut chunk_dep: Option<TensorId> = None;

    for t0 in (0..tokens).step_by(chunk as usize) {
        graph.boundary();
        let tc = (tokens - t0).min(chunk);
        let ctag = if tc == tokens { String::new() } else { format!(".t{t0}") };
        let iq_c = if tc == tokens {
            iq_f8
        } else {
            let s = graph.internal(
                &format!("{prefix}{ctag}.iq"),
                DType::F8E4M3,
                &[tc * INDEX_HEADS as u64, GROUP as u64],
            )?;
            graph.slice_rows(iq_f8, s, t0 * INDEX_HEADS as u64)?;
            s
        };
        let we_c = if tc == tokens {
            w_eff
        } else {
            let s = graph.internal(&format!("{prefix}{ctag}.we"), DType::F32, &[tc, INDEX_HEADS as u64])?;
            graph.slice_rows(w_eff, s, t0)?;
            s
        };
        let list_c = if tc == tokens {
            list
        } else {
            graph.internal(&format!("{prefix}{ctag}.list"), DType::I32, &[tc, top_k])?
        };
        let count_c =
            if tc == tokens { count } else { graph.internal(&format!("{prefix}{ctag}.count"), DType::I32, &[tc])? };

        // Page 0: SRAM-pipelined GEMM + reduce_bf -> 16-bit VLM top-K.
        let scores0 = score_page_bf(
            graph,
            &format!("{prefix}{ctag}.p0"),
            0,
            cache,
            seqs,
            chunk_dep.unwrap_or(seqs),
            iq_c,
            we_c,
            tc,
            l_page,
        )?;
        let mut rk = graph.internal(&format!("{prefix}{ctag}.p0.rk"), DType::I32, &[tc, top_k])?;
        let mut rr = graph.internal(&format!("{prefix}{ctag}.p0.rr"), DType::I32, &[tc, top_k])?;
        let mut rthr = graph.internal(&format!("{prefix}{ctag}.p0.thr"), DType::I32, &[tc])?;
        graph.node(DSA_SCORES_FIRST_BF, &[scores0, seqs], &[rk, rr, rthr], bytemuck::bytes_of(&(t0 as u32)))?;

        // Start p1 after p0's first_bf finishes so Synapse SRAM-bundles p0 (and p1) GEMM+reduce_bf cleanly
        // instead of merging p0.GEMM+p1.GEMM into a shared-A bundle that spills dots to HBM.
        let mut prev_done: [Option<TensorId>; 2] = [Some(rthr), Some(rthr)];
        let mut p = 1usize;
        let mut group_idx = 0usize;
        while p < num_pages {
            let rem_pages = num_pages - p;
            // Eight pages cap the two candidate buffers at 512 MiB for 1024 queries (2 × 8 × 1024 × 8192 i32).
            let g_len = if p == 1 && num_pages >= 4 { 1 } else { rem_pages.min(8) };
            let is_last = p + g_len == num_pages;
            let mut ks = Vec::with_capacity(g_len);
            let mut ps = Vec::with_capacity(g_len);
            let mut metas = Vec::with_capacity(g_len);
            for j in 0..g_len {
                let pj = p + j;
                let pidx = pj as u32;
                let ptag = format!("{prefix}{ctag}.p{pj}");
                let dep = prev_done[0].unwrap_or(chunk_dep.unwrap_or(seqs));
                let scores = score_page_bf(graph, &ptag, pidx, cache, seqs, dep, iq_c, we_c, tc, l_page)?;
                let cand_k = graph.internal(&format!("{ptag}.ck"), DType::I32, &[tc, l_page / 2])?;
                let cand_p = graph.internal(&format!("{ptag}.cp"), DType::I32, &[tc, l_page / 2])?;
                let cand_meta = graph.internal(&format!("{ptag}.cm"), DType::I32, &[tc, 3])?;
                graph.node(
                    DSA_SCORES_SQZ_BF,
                    &[scores, seqs, rthr],
                    &[cand_k, cand_p, cand_meta],
                    bytemuck::cast_slice(&[pidx, t0 as u32]),
                )?;
                prev_done[0] = prev_done[1];
                prev_done[1] = Some(cand_meta);
                let ck3 = graph.internal(&format!("{ptag}.ck3"), DType::I32, &[1, tc, l_page / 2])?;
                let cp3 = graph.internal(&format!("{ptag}.cp3"), DType::I32, &[1, tc, l_page / 2])?;
                let cm3 = graph.internal(&format!("{ptag}.cm3"), DType::I32, &[1, tc, 3])?;
                graph.reshape(cand_k, ck3)?;
                graph.reshape(cand_p, cp3)?;
                graph.reshape(cand_meta, cm3)?;
                ks.push(ck3);
                ps.push(cp3);
                metas.push(cm3);
            }
            let (buf_k, buf_p, buf_meta) = if g_len == 1 {
                (ks[0], ps[0], metas[0])
            } else {
                let bk = graph.internal(
                    &format!("{prefix}{ctag}.g{group_idx}.bk"),
                    DType::I32,
                    &[g_len as u64, tc, l_page / 2],
                )?;
                let bp = graph.internal(
                    &format!("{prefix}{ctag}.g{group_idx}.bp"),
                    DType::I32,
                    &[g_len as u64, tc, l_page / 2],
                )?;
                let bm =
                    graph.internal(&format!("{prefix}{ctag}.g{group_idx}.bm"), DType::I32, &[g_len as u64, tc, 3])?;
                graph.concat(&ks, bk, 0)?;
                graph.concat(&ps, bp, 0)?;
                graph.concat(&metas, bm, 0)?;
                (bk, bp, bm)
            };
            let (out_a, out_b) = if is_last {
                (list_c, count_c)
            } else {
                (
                    graph.internal(&format!("{prefix}{ctag}.g{group_idx}.rk"), DType::I32, &[tc, top_k])?,
                    graph.internal(&format!("{prefix}{ctag}.g{group_idx}.rr"), DType::I32, &[tc, top_k])?,
                )
            };
            let out_thresh = graph.internal(&format!("{prefix}{ctag}.g{group_idx}.thr"), DType::I32, &[tc])?;
            let params = [p as u32, u32::from(is_last), t0 as u32];
            graph.node(
                DSA_SCORES_MERGE4_BF,
                &[buf_k, buf_p, buf_meta, seqs, rk, rr, rthr],
                &[out_a, out_b, out_thresh],
                bytemuck::cast_slice(&params),
            )?;
            rk = out_a;
            rr = out_b;
            rthr = out_thresh;
            p += g_len;
            group_idx += 1;
        }
        chunk_dep = Some(count_c);
        list_parts.push(list_c);
        count_parts.push(count_c);
    }
    graph.boundary();
    if list_parts.len() > 1 {
        graph.concat(&list_parts, list, 0)?;
        graph.concat(&count_parts, count, 0)?;
    }
    Ok(())
}

/// CPU reference of the score of one key: `sum_h (w_h * c) * relu(dot_h)`, rounded products summed in head order.
pub fn score_reference(dots: &[f32], w: &[bf16], c: f32) -> f32 {
    dots.iter().zip(w).fold(0f32, |s, (d, w)| s + d.max(0.0) * (w.to_f32() * c))
}

/// The order key of a score: larger score, larger key; +0 above -0.
pub fn order_key(score: f32) -> u32 {
    let u = score.to_bits();
    if u >= 0x8000_0000 { !u } else { u | 0x8000_0000 }
}

/// CPU reference of the selection for one token: all `0..scores.len()` when at most `k`, else the `k` largest keys
/// with ties to the lower position, in ascending position order.
pub fn select_reference(scores: &[f32], k: usize) -> Vec<i32> {
    if scores.len() <= k {
        return (0..scores.len() as i32).collect();
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| order_key(scores[b]).cmp(&order_key(scores[a])).then(a.cmp(&b)));
    let mut chosen: Vec<i32> = order[..k].iter().map(|&j| j as i32).collect();
    chosen.sort_unstable();
    chosen
}

fn instantiate_index_store(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_I32, T::DATA_F8_143, T::DATA_F32], &[T::DATA_F8_143, T::DATA_F32])?;
    let &[width, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("x must be [T, 128]")) };
    if width != GROUP as u64 {
        return Err(Refusal::shape(format!("index_store width {width}, expected {GROUP}")));
    }
    for i in 0..2 {
        if node.inputs[2 + i].sizes() != node.outputs[i].sizes() {
            return Err(Refusal::shape("the updated index cache must match the cache"));
        }
    }
    let &[blk_pos, dim, blks, total_pages] = node.outputs[0].sizes() else {
        return Err(Refusal::shape("index_cache must be [pages, 64, 128, 256]"));
    };
    if blk_pos != 256 || dim != GROUP as u64 || blks != (PAGE_ROWS / 256) as u64 {
        return Err(Refusal::shape(format!("index_cache [{total_pages}, {blks}, {dim}, {blk_pos}]")));
    }
    expect("index_scales", node.outputs[1].sizes(), &[PAGE_ROWS as u64, total_pages])?;
    let seqs = seqs_access(node.inputs[1].sizes(), tokens)?;
    let sequences = node.inputs[1].sizes()[1];
    let window = tokens / sequences;
    let max_blks = if window == 1 { 1 } else { window.div_ceil(256) + 1 };
    let cache_acc = || {
        Access::Tiled(vec![
            DimMap::all(256),
            DimMap::all(GROUP as u64),
            DimMap::all((PAGE_ROWS / 256) as u64),
            DimMap::all(total_pages),
        ])
    };
    let scale_acc = || Access::Tiled(vec![DimMap::all(PAGE_ROWS as u64), DimMap::all(total_pages)]);
    Ok(Instance {
        index_space: vec![sequences, max_blks],
        inputs: vec![
            Access::Tiled(vec![DimMap::all(GROUP as u64), DimMap::tile(0, window)]),
            seqs,
            cache_acc(),
            scale_acc(),
        ],
        outputs: vec![cache_acc(), scale_acc()],
        scalars: Vec::new(),
    })
}

fn instantiate_index_q_quant(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_BF16], &[T::DATA_F8_143, T::DATA_F32])?;
    let [weight_scale, w_col]: [u32; 2] =
        node.params().ok_or_else(|| Refusal::params("expected weight_scale and w_col"))?;
    let &[w_width, tokens] = node.inputs[1].sizes() else { return Err(Refusal::shape("w must be [T, W]")) };
    let heads = INDEX_HEADS as u64;
    if u64::from(w_col) + heads > w_width {
        return Err(Refusal::shape(format!("index_q_quant w_col {w_col} + {heads} > {w_width}")));
    }
    expect("qi", node.inputs[0].sizes(), &[heads * GROUP as u64, tokens])?;
    expect("iq_f8", node.outputs[0].sizes(), &[GROUP as u64, tokens * heads])?;
    expect("w_eff", node.outputs[1].sizes(), &[heads, tokens])?;
    Ok(Instance {
        index_space: vec![tokens],
        inputs: vec![
            Access::Tiled(vec![DimMap::all(heads * GROUP as u64), DimMap::tile(0, 1)]),
            Access::Tiled(vec![DimMap::all(w_width), DimMap::tile(0, 1)]),
        ],
        outputs: vec![
            Access::Tiled(vec![DimMap::all(GROUP as u64), DimMap::tile(0, heads)]),
            Access::Tiled(vec![DimMap::all(heads), DimMap::tile(0, 1)]),
        ],
        scalars: vec![weight_scale, w_col],
    })
}

fn instantiate_dsa_score_fused(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F8_143, T::DATA_F32, T::DATA_F8_143, T::DATA_F32, T::DATA_I32], &[T::DATA_I32, T::DATA_I32])?;
    let log2_s: u32 = node.params().ok_or_else(|| Refusal::params("expected log2_slices"))?;
    if log2_s > 6 {
        return Err(Refusal::params(format!("log2_slices {log2_s} > 6")));
    }
    let slices = 1u64 << log2_s;
    let &[heads, tokens] = node.inputs[1].sizes() else { return Err(Refusal::shape("w_eff must be [T, 4]")) };
    if heads != INDEX_HEADS as u64 {
        return Err(Refusal::shape(format!("dsa_score_fused heads {heads}, expected {INDEX_HEADS}")));
    }
    expect("iq_f8", node.inputs[0].sizes(), &[GROUP as u64, tokens * heads])?;
    let &[blk_pos, dim, blks, total_pages] = node.inputs[2].sizes() else {
        return Err(Refusal::shape("index_cache must be [pages, 64, 128, 256]"));
    };
    if blk_pos != 256 || dim != GROUP as u64 || blks != (PAGE_ROWS / 256) as u64 {
        return Err(Refusal::shape("index_cache dims"));
    }
    expect("index_scales", node.inputs[3].sizes(), &[PAGE_ROWS as u64, total_pages])?;
    let seqs = seqs_access(node.inputs[4].sizes(), tokens)?;
    let &[top_k, out_rows] = node.outputs[0].sizes() else { return Err(Refusal::shape("out_a must be [T*S, K]")) };
    if top_k == 0 || top_k % 128 != 0 || top_k > 2048 || out_rows != tokens * slices {
        return Err(Refusal::shape(format!("out_a [{out_rows}, {top_k}] for T={tokens}, S={slices}")));
    }
    let out_b_access = if slices == 1 {
        expect("count", node.outputs[1].sizes(), &[tokens])?;
        Access::Tiled(vec![DimMap::tile(0, 1)])
    } else {
        expect("cand_rows", node.outputs[1].sizes(), &[top_k, tokens * slices])?;
        Access::Tiled(vec![DimMap::all(top_k), DimMap::tile(0, 1)])
    };
    let (iq_acc, we_acc) = if slices == 1 {
        (
            Access::Tiled(vec![DimMap::all(GROUP as u64), DimMap::tile(0, heads)]),
            Access::Tiled(vec![DimMap::all(heads), DimMap::tile(0, 1)]),
        )
    } else {
        (
            Access::Tiled(vec![DimMap::all(GROUP as u64), DimMap::all(tokens * heads)]),
            Access::Tiled(vec![DimMap::all(heads), DimMap::all(tokens)]),
        )
    };
    Ok(Instance {
        index_space: vec![tokens * slices],
        inputs: vec![
            iq_acc,
            we_acc,
            Access::Tiled(vec![
                DimMap::all(256),
                DimMap::all(GROUP as u64),
                DimMap::all((PAGE_ROWS / 256) as u64),
                DimMap::all(total_pages),
            ]),
            Access::Tiled(vec![DimMap::all(PAGE_ROWS as u64), DimMap::all(total_pages)]),
            seqs,
        ],
        outputs: vec![Access::Tiled(vec![DimMap::all(top_k), DimMap::tile(0, 1)]), out_b_access],
        scalars: vec![log2_s],
    })
}

fn instantiate_dsa_reduce(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_I32, T::DATA_I32, T::DATA_I32], &[T::DATA_I32, T::DATA_I32])?;
    let p: ReduceParams = node.params().ok_or_else(|| Refusal::params("expected ReduceParams"))?;
    let &[top_k, in_total] = node.inputs[0].sizes() else { return Err(Refusal::shape("in_keys must be [T*in_S, K]")) };
    expect("in_rows", node.inputs[1].sizes(), &[top_k, in_total])?;
    let out_s = 1u64 << p.log2_out_s;
    let in_s = out_s * p.fan_in as u64;
    if p.fan_in == 0 || p.fan_in > 8 || (p.fan_in as u64) * top_k > 16384 || in_total % in_s != 0 {
        return Err(Refusal::shape(format!("dsa_reduce fan_in={} in_total={in_total} in_s={in_s}", p.fan_in)));
    }
    let tokens = in_total / in_s;
    let seqs = seqs_access(node.inputs[2].sizes(), tokens)?;
    expect("out_a", node.outputs[0].sizes(), &[top_k, tokens * out_s])?;
    let out_b_acc = if p.is_final != 0 {
        if out_s != 1 {
            return Err(Refusal::params("is_final requires out_s == 1"));
        }
        expect("count", node.outputs[1].sizes(), &[tokens])?;
        Access::Tiled(vec![DimMap::tile(0, 1)])
    } else {
        expect("out_rows", node.outputs[1].sizes(), &[top_k, tokens * out_s])?;
        Access::Tiled(vec![DimMap::all(top_k), DimMap::tile(0, 1)])
    };
    let in_acc = || Access::Tiled(vec![DimMap::all(top_k), DimMap::all(in_total)]);
    Ok(Instance {
        index_space: vec![tokens * out_s],
        inputs: vec![in_acc(), in_acc(), seqs],
        outputs: vec![Access::Tiled(vec![DimMap::all(top_k), DimMap::tile(0, 1)]), out_b_acc],
        scalars: vec![p.fan_in, p.log2_out_s, p.log2_unrev, p.is_final],
    })
}

fn instantiate_index_gather_page(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(
        &[T::DATA_F8_143, T::DATA_F32, T::DATA_I32, T::DATA_I32],
        &[T::DATA_F8_143, T::DATA_F32, T::DATA_BF16],
    )?;
    let page_idx: u32 = node.params().ok_or_else(|| Refusal::params("expected page_idx"))?;
    let &[blk_pos, dim, blks, total_pages] = node.inputs[0].sizes() else {
        return Err(Refusal::shape("index_cache must be [pages, 64, 128, 256]"));
    };
    if blk_pos != 256 || dim != GROUP as u64 || blks != (PAGE_ROWS / 256) as u64 {
        return Err(Refusal::shape("index_cache dims"));
    }
    expect("index_scales", node.inputs[1].sizes(), &[PAGE_ROWS as u64, total_pages])?;
    let seqs = seqs_access(node.inputs[2].sizes(), 1)?;
    let dep_acc = Access::Tiled(node.inputs[3].sizes().iter().map(|&s| DimMap::all(s)).collect());
    let &[l_page, out_dim] = node.outputs[0].sizes() else {
        return Err(Refusal::shape("ik_page must be [128, L_page]"));
    };
    if out_dim != GROUP as u64 || l_page == 0 || l_page > PAGE_ROWS as u64 || l_page % 256 != 0 {
        return Err(Refusal::shape(format!("ik_page [{out_dim}, {l_page}]")));
    }
    expect("ik_scales", node.outputs[1].sizes(), &[l_page])?;
    expect("ik_scales_bf", node.outputs[2].sizes(), &[l_page])?;
    Ok(Instance {
        index_space: vec![l_page / 256],
        inputs: vec![
            Access::Tiled(vec![
                DimMap::all(256),
                DimMap::all(GROUP as u64),
                DimMap::tile(0, 1),
                DimMap::all(total_pages),
            ]),
            Access::Tiled(vec![DimMap::tile(0, 256), DimMap::all(total_pages)]),
            seqs,
            dep_acc,
        ],
        outputs: vec![
            Access::Whole,
            Access::Tiled(vec![DimMap::tile(0, 256)]),
            Access::Tiled(vec![DimMap::tile(0, 256)]),
        ],
        scalars: vec![page_idx],
    })
}

fn instantiate_dsa_page_first(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32, T::DATA_F32, T::DATA_F32, T::DATA_I32], &[T::DATA_I32, T::DATA_I32, T::DATA_I32])?;
    let [is_last, t0]: [u32; 2] = node.params().ok_or_else(|| Refusal::params("expected [is_last, t0]"))?;
    let &[heads, tokens] = node.inputs[2].sizes() else { return Err(Refusal::shape("w_eff must be [Tc, 4]")) };
    if heads != INDEX_HEADS as u64 {
        return Err(Refusal::shape("dsa_page_first requires 4 heads"));
    }
    let &[l_page, dot_rows] = node.inputs[0].sizes() else { return Err(Refusal::shape("dots must be [Tc*4, L_page]")) };
    if dot_rows != tokens * heads || l_page == 0 || l_page > PAGE_ROWS as u64 || l_page % 64 != 0 {
        return Err(Refusal::shape(format!("dots [{dot_rows}, {l_page}]")));
    }
    expect("ik_scales", node.inputs[1].sizes(), &[l_page])?;
    seqs_access(node.inputs[3].sizes(), 1)?;
    let &[top_k, _] = node.outputs[0].sizes() else { return Err(Refusal::shape("out_a must be [Tc, K]")) };
    if top_k == 0 || top_k % 64 != 0 || top_k > 2048 {
        return Err(Refusal::shape(format!("top_k {top_k}")));
    }
    expect("out_a", node.outputs[0].sizes(), &[top_k, tokens])?;
    match is_last {
        2 => expect("membership", node.outputs[1].sizes(), &[l_page, tokens])?,
        0 => expect("run_rows", node.outputs[1].sizes(), &[top_k, tokens])?,
        _ => expect("count", node.outputs[1].sizes(), &[tokens])?,
    }
    expect("out_thresh", node.outputs[2].sizes(), &[tokens])?;
    // A work list: a token's work grows with its position, so the kernel shares the tokens out by their keys.
    Ok(Instance {
        index_space: vec![TPCS],
        inputs: vec![Access::Whole; 4],
        outputs: vec![Access::Whole; 3],
        scalars: vec![is_last, t0, TPCS as u32],
    })
}

fn instantiate_dsa_reduce_bf(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_BF16, T::DATA_F32], &[T::DATA_BF16])?;
    let &[heads, tokens] = node.inputs[2].sizes() else { return Err(Refusal::shape("w_eff must be [Tc, 4]")) };
    if heads != INDEX_HEADS as u64 {
        return Err(Refusal::shape("dsa_reduce requires 4 heads"));
    }
    let &[l_page, dot_rows] = node.inputs[0].sizes() else { return Err(Refusal::shape("dots must be [Tc*4, L_page]")) };
    if dot_rows != tokens * heads || l_page == 0 || l_page % 512 != 0 {
        return Err(Refusal::shape(format!("dots [{dot_rows}, {l_page}]")));
    }
    expect("ik_scales", node.inputs[1].sizes(), &[l_page])?;
    expect("scores", node.outputs[0].sizes(), &[l_page, tokens])?;
    Ok(Instance {
        index_space: vec![l_page / 512, tokens],
        inputs: vec![
            Access::Tiled(vec![DimMap::tile(0, 512), DimMap::tile(1, heads)]),
            Access::Tiled(vec![DimMap::tile(0, 512)]),
            Access::Tiled(vec![DimMap::all(heads), DimMap::tile(1, 1)]),
        ],
        outputs: vec![Access::Tiled(vec![DimMap::tile(0, 512), DimMap::tile(1, 1)])],
        scalars: Vec::new(),
    })
}

fn instantiate_dsa_scores_first_bf(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_I32], &[T::DATA_I32, T::DATA_I32, T::DATA_I32])?;
    let t0: u32 = node.params().ok_or_else(|| Refusal::params("expected t0"))?;
    let &[l_page, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("scores_bf must be [Tc, L]")) };
    if l_page != PAGE_ROWS as u64 {
        return Err(Refusal::shape(format!("scores_bf [{tokens}, {l_page}]")));
    }
    let seqs = seqs_access(node.inputs[1].sizes(), 1)?;
    let &[top_k, _] = node.outputs[0].sizes() else { return Err(Refusal::shape("run_keys must be [Tc, K]")) };
    if top_k == 0 || top_k % 64 != 0 || top_k > 2048 {
        return Err(Refusal::shape(format!("top_k {top_k}")));
    }
    expect("run_keys", node.outputs[0].sizes(), &[top_k, tokens])?;
    expect("run_rows", node.outputs[1].sizes(), &[top_k, tokens])?;
    expect("out_thr", node.outputs[2].sizes(), &[tokens])?;
    let per_tok_k = || Access::Tiled(vec![DimMap::all(top_k), DimMap::tile(0, 1)]);
    Ok(Instance {
        index_space: vec![tokens],
        inputs: vec![Access::Tiled(vec![DimMap::all(l_page), DimMap::tile(0, 1)]), seqs],
        outputs: vec![per_tok_k(), per_tok_k(), Access::Tiled(vec![DimMap::tile(0, 1)])],
        scalars: vec![t0],
    })
}

fn instantiate_dsa_scores_sqz_bf(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_I32, T::DATA_I32], &[T::DATA_I32, T::DATA_I32, T::DATA_I32])?;
    let [page_idx, t0]: [u32; 2] = node.params().ok_or_else(|| Refusal::params("expected [page_idx, t0]"))?;
    let &[l_page, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("scores_ok must be [Tc, L]")) };
    if l_page != PAGE_ROWS as u64 {
        return Err(Refusal::shape(format!("scores_ok [{tokens}, {l_page}]")));
    }
    let seqs = seqs_access(node.inputs[1].sizes(), 1)?;
    expect("in_thr", node.inputs[2].sizes(), &[tokens])?;
    expect("cand_k", node.outputs[0].sizes(), &[l_page / 2, tokens])?;
    expect("cand_p", node.outputs[1].sizes(), &[l_page / 2, tokens])?;
    expect("cand_meta", node.outputs[2].sizes(), &[3, tokens])?;
    Ok(Instance {
        index_space: vec![tokens],
        inputs: vec![
            Access::Tiled(vec![DimMap::all(l_page), DimMap::tile(0, 1)]),
            seqs,
            Access::Tiled(vec![DimMap::tile(0, 1)]),
        ],
        outputs: vec![
            Access::Tiled(vec![DimMap::all(l_page / 2), DimMap::tile(0, 1)]),
            Access::Tiled(vec![DimMap::all(l_page / 2), DimMap::tile(0, 1)]),
            Access::Tiled(vec![DimMap::all(3), DimMap::tile(0, 1)]),
        ],
        scalars: vec![page_idx, t0],
    })
}

fn instantiate_dsa_scores_merge4_bf(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_I32; 7], &[T::DATA_I32; 3])?;
    let [first_page_idx, is_last, t0]: [u32; 3] =
        node.params().ok_or_else(|| Refusal::params("expected [first_page_idx, is_last, t0]"))?;
    let &[half_l, tokens, group_len] = node.inputs[0].sizes() else {
        return Err(Refusal::shape("buf_k must be [G, Tc, L/2]"));
    };
    if half_l != PAGE_ROWS as u64 / 2 || group_len == 0 || group_len > 8 {
        return Err(Refusal::shape(format!("buf_k [{group_len}, {tokens}, {half_l}]")));
    }
    expect("buf_p", node.inputs[1].sizes(), &[half_l, tokens, group_len])?;
    expect("buf_meta", node.inputs[2].sizes(), &[3, tokens, group_len])?;
    let seqs = seqs_access(node.inputs[3].sizes(), 1)?;
    let &[top_k, _] = node.outputs[0].sizes() else { return Err(Refusal::shape("out_a must be [Tc, K]")) };
    if top_k == 0 || top_k % 64 != 0 || top_k > 2048 {
        return Err(Refusal::shape(format!("top_k {top_k}")));
    }
    expect("in_keys", node.inputs[4].sizes(), &[top_k, tokens])?;
    expect("in_rows", node.inputs[5].sizes(), &[top_k, tokens])?;
    expect("in_thr", node.inputs[6].sizes(), &[tokens])?;
    expect("out_a", node.outputs[0].sizes(), &[top_k, tokens])?;
    let out_b_acc = if is_last != 0 {
        expect("count", node.outputs[1].sizes(), &[tokens])?;
        Access::Tiled(vec![DimMap::tile(0, 1)])
    } else {
        expect("out_rows", node.outputs[1].sizes(), &[top_k, tokens])?;
        Access::Tiled(vec![DimMap::all(top_k), DimMap::tile(0, 1)])
    };
    expect("out_thr", node.outputs[2].sizes(), &[tokens])?;
    let per_tok_k = || Access::Tiled(vec![DimMap::all(top_k), DimMap::tile(0, 1)]);
    let meta_acc = Access::Tiled(vec![DimMap::all(3), DimMap::tile(0, 1), DimMap::all(group_len)]);
    Ok(Instance {
        index_space: vec![tokens],
        inputs: vec![
            Access::Whole,
            Access::Whole,
            meta_acc,
            seqs,
            per_tok_k(),
            per_tok_k(),
            Access::Tiled(vec![DimMap::tile(0, 1)]),
        ],
        outputs: vec![per_tok_k(), out_b_acc, Access::Tiled(vec![DimMap::tile(0, 1)])],
        scalars: vec![first_page_idx, is_last, t0],
    })
}
