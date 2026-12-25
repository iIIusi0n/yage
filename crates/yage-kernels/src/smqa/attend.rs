//! Sparse MQA attention kernels (`tpc/smqa_*.c`): split decode/verify attention and MME prefill attention.

use half::bf16;
use hpu::{DType, Graph, TensorId};

use super::fp8::Fp8Cache;
use super::{GROUP, HEAD_DIM, HEADS, PAGE_ROWS, SPLITS, dense_prefill, prefill_mask, seqs_access};
use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, api, expect_sizes as expect};

pub const ATTEND: &str = "yage_smqa_attend";
pub const MERGE: &str = "yage_smqa_merge";
pub const KV_SPLIT: &str = "yage_smqa_kv_split";
pub const KV_GATHER: &str = "yage_smqa_kv_gather";
const MASK: &str = "yage_smqa_mask";
const NORMALIZE: &str = "yage_smqa_normalize";
pub const SOFTMAX: &str = "yage_smqa_softmax";

/// Heads per attention-kernel member.
const HEAD_GROUP: u64 = 8;
/// Token chunk size for sparse MME prefill attention (keeps gathered K/V tensors SRAM-pipelined).
const ATTEND_PREFILL_CHUNK: u64 = 512;
/// A slice's partial row: 256 values and the log-sum-exp in 64 lanes.
const PARTIAL_ROW: u64 = HEAD_DIM as u64 + 64;

pub(crate) const KERNELS: [Kernel; 7] = [
    Kernel { guid: ATTEND, elf: elfs::SMQA_ATTEND, instantiate: instantiate_attend, in_place: &[] },
    Kernel { guid: MERGE, elf: elfs::SMQA_MERGE, instantiate: instantiate_merge, in_place: &[] },
    Kernel { guid: KV_SPLIT, elf: elfs::SMQA_KV_SPLIT, instantiate: instantiate_kv_split, in_place: &[] },
    Kernel { guid: KV_GATHER, elf: elfs::SMQA_KV_GATHER, instantiate: instantiate_kv_gather, in_place: &[] },
    Kernel { guid: MASK, elf: elfs::SMQA_MASK, instantiate: instantiate_mask, in_place: &[] },
    Kernel { guid: NORMALIZE, elf: elfs::SMQA_NORMALIZE, instantiate: instantiate_normalize, in_place: &[] },
    Kernel { guid: SOFTMAX, elf: elfs::SMQA_SOFTMAX, instantiate: instantiate_softmax, in_place: &[] },
];

/// Attention of `q` bf16 `[T, 16 * 256]` over the `count` rows in `list` of the e4m3 cache `kv` (`[K | V]` rows of
/// 512, [`super::dsa_select_fused`]): [`SPLITS`] slices attended apart into the internal `<out>.partial`, then merged.
pub fn attend(
    graph: &mut Graph,
    q: TensorId,
    kv: Fp8Cache,
    list: TensorId,
    count: TensorId,
    out: TensorId,
    sm_scale_log2: f32,
) -> hpu::Result<()> {
    let tokens = graph.spec(q).shape[0];
    let prefix = graph.spec(out).name.clone();
    let [rows, groups] = graph.spec(kv.scales).shape[..] else {
        return Err(hpu::Error::Invalid("attend: scales must be [L, 4]".into()));
    };
    let scales_bf16 = graph.internal(&format!("{prefix}.scales_bf16"), DType::BF16, &[rows, 2 * groups])?;
    graph.reinterpret(kv.scales, scales_bf16)?;
    let name = format!("{prefix}.partial");
    let partial = graph.internal(&name, DType::F32, &[tokens, HEADS as u64, SPLITS as u64, PARTIAL_ROW])?;
    let inputs = [q, kv.values, scales_bf16, list, count];
    graph.node(ATTEND, &inputs, &[partial], bytemuck::bytes_of(&sm_scale_log2))?;
    graph.node(MERGE, &[partial], &[out], &[])
}

/// Single-sequence prefill. Dense shapes share K/V across queries and mask by physical row
/// membership. Sparse shapes gather the selected rows. Both normalize after the FP32 PV.
#[expect(clippy::too_many_arguments, reason = "matches attend plus seqs and context for dense/sparse dispatch")]
pub fn attend_prefill(
    graph: &mut Graph,
    q: TensorId,
    kv: Fp8Cache,
    seqs: TensorId,
    list: TensorId,
    count: TensorId,
    context: usize,
    out: TensorId,
    sm_scale_log2: f32,
) -> hpu::Result<()> {
    let tokens = graph.spec(q).shape[0];
    let top_k = graph.spec(list).shape[1];
    let prefix = graph.spec(out).name.clone();
    let (h, d) = (HEADS as u64, HEAD_DIM as u64);
    let direct_mask = prefill_mask(graph, count, tokens, context, top_k)?;
    let dense = dense_prefill(context);
    let l = if dense { context as u64 } else { top_k };
    let shared = if dense {
        let k = graph.internal(&format!("{prefix}.k_dense"), DType::BF16, &[l, d])?;
        let v = graph.internal(&format!("{prefix}.v_dense"), DType::BF16, &[l, d])?;
        graph.node(KV_SPLIT, &[kv.values, kv.scales, seqs], &[k, v], &[])?;
        Some((k, v))
    } else {
        None
    };

    // The gather reads the scales as BF16: see smqa_kv_gather.c.
    let scales = if dense {
        kv.scales
    } else {
        let [rows, groups] = graph.spec(kv.scales).shape[..] else {
            return Err(hpu::Error::Invalid("attend_prefill: scales must be [L, 4]".into()));
        };
        let view = graph.internal(&format!("{prefix}.scales_bf16"), DType::BF16, &[rows, 2 * groups])?;
        graph.reinterpret(kv.scales, view)?;
        view
    };
    // Cap each score matrix at 512 MiB, including for an 8192-token prompt.
    let chunk = if dense { (512 << 20) / (4 * h * l) } else { ATTEND_PREFILL_CHUNK };
    let mut parts = Vec::new();
    for t0 in (0..tokens).step_by(chunk as usize) {
        let tc = (tokens - t0).min(chunk);
        let tmp =
            |g: &mut Graph, name: &str, ty, shape: &[u64]| g.internal(&format!("{prefix}.{name}.{t0}"), ty, shape);
        let input = if tc == tokens {
            q
        } else {
            let rows = tmp(graph, "rows", DType::BF16, &[tc, h * d])?;
            graph.slice_rows(q, rows, t0)?;
            rows
        };
        // One pass over the selected rows yields their keys and values.
        let gathered = if dense {
            None
        } else {
            let k = tmp(graph, "k", DType::BF16, &[tc, l, d])?;
            let v = tmp(graph, "v", DType::BF16, &[tc, l, d])?;
            let inputs = [kv.values, scales, list, count];
            graph.node(KV_GATHER, &inputs, &[k, v], bytemuck::bytes_of(&(t0 as u32)))?;
            Some((k, v))
        };
        let scores = tmp(graph, "scores", DType::F32, &[tc, h, l])?;
        if let Some((k, _)) = shared {
            let q2 = tmp(graph, "q2", DType::BF16, &[tc * h, d])?;
            let s2 = tmp(graph, "s2", DType::F32, &[tc * h, l])?;
            graph.reshape(input, q2)?;
            graph.gemm(q2, k, s2, false, true)?;
            graph.reshape(s2, scores)?;
        } else if let Some((k, _)) = gathered {
            let q3 = tmp(graph, "q3", DType::BF16, &[tc, h, d])?;
            graph.reshape(input, q3)?;
            graph.batch_gemm(q3, k, scores, false, true)?;
        }
        let masked = dense && l > top_k;
        let selection = if direct_mask {
            if tc == tokens {
                count
            } else {
                let mask = tmp(graph, "mask", DType::I32, &[tc, l])?;
                graph.slice_rows(count, mask, t0)?;
                mask
            }
        } else if masked {
            let mask = tmp(graph, "mask", DType::I32, &[tc, l])?;
            graph.node(MASK, &[list, count, seqs], &[mask], bytemuck::bytes_of(&(t0 as u32)))?;
            mask
        } else {
            count
        };
        let probs = tmp(graph, "p", DType::BF16, &[tc, h, l])?;
        let inv = tmp(graph, "inv_l", DType::F32, &[tc, h])?;
        let params = [sm_scale_log2.to_bits(), t0 as u32, u32::from(masked)];
        graph.node(SOFTMAX, &[scores, selection], &[probs, inv], bytemuck::cast_slice(&params))?;
        let pv = tmp(graph, "pv", DType::F32, &[tc, h, d])?;
        if let Some((_, v)) = shared {
            let p2 = tmp(graph, "p2", DType::BF16, &[tc * h, l])?;
            let pv2 = tmp(graph, "pv2", DType::F32, &[tc * h, d])?;
            graph.reshape(probs, p2)?;
            graph.gemm(p2, v, pv2, false, false)?;
            graph.reshape(pv2, pv)?;
        } else if let Some((_, v)) = gathered {
            graph.batch_gemm(probs, v, pv, false, false)?;
        }
        let part = if tc == tokens { out } else { tmp(graph, "out", DType::BF16, &[tc, h * d])? };
        graph.node(NORMALIZE, &[pv, inv], &[part], &[])?;
        parts.push(part);
    }
    if parts.len() > 1 {
        graph.concat(&parts, out, 0)?;
    }
    Ok(())
}

/// CPU reference of [`attend`] for one token and head: Hopper's split decode, f64 exponentials and logarithms.
pub fn attend_reference(q: &[bf16], kv: &[bf16], positions: &[i32], sm_scale_log2: f32) -> Vec<bf16> {
    let split_len = positions.len().div_ceil(SPLITS);
    let (mut e_max, mut e_sum, mut acc) = (f32::NEG_INFINITY, 0f32, vec![0f32; HEAD_DIM]);
    for s in 0..SPLITS {
        let begin = (s * split_len).min(positions.len());
        let slice = &positions[begin..(begin + split_len).min(positions.len())];
        let (lse, part) = attend_slice(q, kv, slice, sm_scale_log2, 64);
        let n_max = lse.max(e_max);
        let safe = if n_max == f32::NEG_INFINITY { 0.0 } else { n_max };
        let old = f64::from(e_max - safe).exp() as f32;
        let w = f64::from(lse - safe).exp() as f32;
        for (a, &x) in acc.iter_mut().zip(&part) {
            *a = w.mul_add(x, *a * old);
        }
        e_sum = e_sum.mul_add(old, w);
        e_max = n_max;
    }
    acc.iter().map(|&a| bf16::from_f32(if e_sum > 0.0 { a / e_sum } else { 0.0 })).collect()
}

/// CPU reference for the MME path. Round the numerator relative to the global maximum,
/// accumulate PV in FP32, then divide by the unrounded probability sum.
pub fn attend_prefill_reference(q: &[bf16], kv: &[bf16], positions: &[i32], sm_scale_log2: f32) -> Vec<bf16> {
    let (_, row) = attend_slice(q, kv, positions, sm_scale_log2, positions.len().max(1));
    row.into_iter().map(bf16::from_f32).collect()
}

/// One slice of [`attend_reference`]: the tiled online softmax, as `(lse, acc / l)`.
fn attend_slice(q: &[bf16], kv: &[bf16], positions: &[i32], sm_scale_log2: f32, tile_size: usize) -> (f32, Vec<f32>) {
    let row = 2 * HEAD_DIM;
    let mut m = f32::NEG_INFINITY;
    let mut l = 0f32;
    let mut acc = vec![0f32; HEAD_DIM];
    for tile in positions.chunks(tile_size) {
        let scores: Vec<f32> = tile
            .iter()
            .map(|&p| {
                let k = &kv[p as usize * row..][..HEAD_DIM];
                let dot: f64 = q.iter().zip(k).map(|(a, b)| f64::from(a.to_f32()) * f64::from(b.to_f32())).sum();
                dot as f32 * sm_scale_log2
            })
            .collect();
        let m_new = scores.iter().fold(m, |a, &b| a.max(b));
        let safe = if m_new == f32::NEG_INFINITY { 0.0 } else { m_new };
        let rescale = f64::from(m - safe).exp2() as f32;
        let mut p_sum = 0f32;
        for a in &mut acc {
            *a *= rescale;
        }
        for (&p, &s) in tile.iter().zip(&scores) {
            let pf = f64::from(s - safe).exp2() as f32;
            p_sum += pf;
            let pb = bf16::from_f32(pf).to_f32();
            let v = &kv[p as usize * row + HEAD_DIM..][..HEAD_DIM];
            for (a, x) in acc.iter_mut().zip(v) {
                *a = pb.mul_add(x.to_f32(), *a);
            }
        }
        l = l.mul_add(rescale, p_sum);
        m = m_new;
    }
    if l > 0.0 {
        let lse = ((f64::from(m) + f64::from(l).log2()) * std::f64::consts::LN_2) as f32;
        (lse, acc.iter().map(|&a| a / l).collect())
    } else {
        (f32::NEG_INFINITY, vec![0.0; HEAD_DIM])
    }
}

fn instantiate_attend(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_U8, T::DATA_BF16, T::DATA_I32, T::DATA_I32], &[T::DATA_F32])?;
    let scale: f32 = node.params().ok_or_else(|| Refusal::params("expected sm_scale_log2"))?;
    let width = (HEADS * HEAD_DIM) as u64;
    let &[_, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("q must be [T, 16 * 256]")) };
    expect("q", node.inputs[0].sizes(), &[width, tokens])?;
    let &[row, context] = node.inputs[1].sizes() else { return Err(Refusal::shape("kv must be [L, 512]")) };
    expect("kv", &[row], &[2 * HEAD_DIM as u64])?;
    expect("kv_scales", node.inputs[2].sizes(), &[2 * row / GROUP as u64, context])?;
    let &[top_k, _] = node.inputs[3].sizes() else { return Err(Refusal::shape("list must be [T, K]")) };
    expect("list", node.inputs[3].sizes(), &[top_k, tokens])?;
    expect("count", node.inputs[4].sizes(), &[tokens])?;
    let splits = SPLITS as u64;
    expect("partial", node.outputs[0].sizes(), &[PARTIAL_ROW, splits, HEADS as u64, tokens])?;
    Ok(Instance {
        index_space: vec![tokens, HEADS as u64 / HEAD_GROUP, splits],
        inputs: vec![
            Access::Tiled(vec![DimMap::tile(1, HEAD_GROUP * HEAD_DIM as u64), DimMap::tile(0, 1)]),
            Access::Tiled(vec![DimMap::all(row), DimMap::all(context)]),
            Access::Tiled(vec![DimMap::all(2 * row / GROUP as u64), DimMap::all(context)]),
            Access::Tiled(vec![DimMap::all(top_k), DimMap::tile(0, 1)]),
            Access::Tiled(vec![DimMap::tile(0, 1)]),
        ],
        outputs: vec![Access::Tiled(vec![
            DimMap::all(PARTIAL_ROW),
            DimMap::tile(2, 1),
            DimMap::tile(1, HEAD_GROUP),
            DimMap::tile(0, 1),
        ])],
        scalars: vec![scale.to_bits()],
    })
}

fn instantiate_merge(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32], &[T::DATA_BF16])?;
    let (splits, heads) = (SPLITS as u64, HEADS as u64);
    let &[_, _, _, tokens] = node.inputs[0].sizes() else {
        return Err(Refusal::shape("partial must be [T, 16, SPLITS, 320]"));
    };
    expect("partial", node.inputs[0].sizes(), &[PARTIAL_ROW, splits, heads, tokens])?;
    expect("out", node.outputs[0].sizes(), &[heads * HEAD_DIM as u64, tokens])?;
    Ok(Instance {
        index_space: vec![tokens, heads],
        inputs: vec![Access::Tiled(vec![
            DimMap::all(PARTIAL_ROW),
            DimMap::all(splits),
            DimMap::tile(1, 1),
            DimMap::tile(0, 1),
        ])],
        outputs: vec![Access::Tiled(vec![DimMap::tile(1, HEAD_DIM as u64), DimMap::tile(0, 1)])],
        scalars: Vec::new(),
    })
}

fn instantiate_kv_split(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_U8, T::DATA_F32, T::DATA_I32], &[T::DATA_BF16, T::DATA_BF16])?;
    let &[c, l_cache] = node.inputs[0].sizes() else { return Err(Refusal::shape("values must be [L, 512]")) };
    if c != 2 * HEAD_DIM as u64 {
        return Err(Refusal::shape(format!("kv_split: width {c} != {}", 2 * HEAD_DIM)));
    }
    expect("scales", node.inputs[1].sizes(), &[c / GROUP as u64, l_cache])?;
    let seqs = seqs_access(node.inputs[2].sizes(), 1)?;
    let &[d_k, l] = node.outputs[0].sizes() else { return Err(Refusal::shape("k_out must be [L, 256]")) };
    if d_k != HEAD_DIM as u64 || l == 0 || l > PAGE_ROWS as u64 {
        return Err(Refusal::shape(format!("k_out [{l}, {d_k}]")));
    }
    expect("v_out", node.outputs[1].sizes(), &[HEAD_DIM as u64, l])?;
    let out_acc = Access::Tiled(vec![DimMap::all(HEAD_DIM as u64), DimMap::tile(0, 1)]);
    Ok(Instance {
        index_space: vec![l],
        inputs: vec![Access::Whole, Access::Whole, seqs],
        outputs: vec![out_acc.clone(), out_acc],
        scalars: Vec::new(),
    })
}

fn instantiate_kv_gather(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_U8, T::DATA_BF16, T::DATA_I32, T::DATA_I32], &[T::DATA_BF16; 2])?;
    let t0: u32 = node.params().ok_or_else(|| Refusal::params("expected t0"))?;
    let &[c, l_cache] = node.inputs[0].sizes() else { return Err(Refusal::shape("values must be [L, 512]")) };
    if c != 2 * HEAD_DIM as u64 {
        return Err(Refusal::shape(format!("kv_gather: width {c}")));
    }
    expect("scales", node.inputs[1].sizes(), &[2 * c / GROUP as u64, l_cache])?;
    let &[top_k, tokens] = node.inputs[2].sizes() else { return Err(Refusal::shape("list must be [T, K]")) };
    expect("count", node.inputs[3].sizes(), &[tokens])?;
    let &[d, k_out, tc] = node.outputs[0].sizes() else { return Err(Refusal::shape("k must be [tc, K, 256]")) };
    expect("v", node.outputs[1].sizes(), &[d, k_out, tc])?;
    if d != HEAD_DIM as u64 || k_out != top_k || top_k % 64 != 0 || u64::from(t0) + tc > tokens {
        return Err(Refusal::shape(format!("kv_gather: out [{tc}, {k_out}, {d}], t0 {t0}, tokens {tokens}")));
    }
    Ok(Instance {
        index_space: vec![top_k / 64, tc],
        inputs: vec![Access::Whole, Access::Whole, Access::Whole, Access::Whole],
        outputs: vec![Access::Tiled(vec![DimMap::all(HEAD_DIM as u64), DimMap::tile(0, 64), DimMap::tile(1, 1)]); 2],
        scalars: vec![t0],
    })
}

fn instantiate_mask(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_I32; 3], &[T::DATA_I32])?;
    let t0: u32 = node.params().ok_or_else(|| Refusal::params("missing mask offset"))?;
    let &[_, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("list must be [T,K]")) };
    expect("count", node.inputs[1].sizes(), &[tokens])?;
    let seqs = seqs_access(node.inputs[2].sizes(), 1)?;
    let &[l, tc] = node.outputs[0].sizes() else { return Err(Refusal::shape("mask must be [tc,L]")) };
    if l > PAGE_ROWS as u64 || l % 128 != 0 || u64::from(t0) + tc > tokens {
        return Err(Refusal::shape("invalid mask extent"));
    }
    Ok(Instance {
        index_space: vec![tc],
        inputs: vec![Access::Whole, Access::Whole, seqs],
        outputs: vec![Access::Tiled(vec![DimMap::all(l), DimMap::tile(0, 1)])],
        scalars: vec![t0],
    })
}

fn instantiate_softmax(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32, T::DATA_I32], &[T::DATA_BF16, T::DATA_F32])?;
    let params: [u32; 3] = node.params().ok_or_else(|| Refusal::params("expected [scale, t0, masked]"))?;
    let &[k, h, tc] = node.inputs[0].sizes() else { return Err(Refusal::shape("scores must be [tc,H,K]")) };
    if k == 0 || k % 128 != 0 || k > PAGE_ROWS as u64 {
        return Err(Refusal::shape("invalid softmax width"));
    }
    let selection = if params[2] == 1 {
        expect("mask", node.inputs[1].sizes(), &[k, tc])?;
        Access::Tiled(vec![DimMap::all(k), DimMap::tile(1, 1)])
    } else {
        let &[tokens] = node.inputs[1].sizes() else { return Err(Refusal::shape("count must be [T]")) };
        if u64::from(params[1]) + tc > tokens || params[2] != 0 {
            return Err(Refusal::shape("invalid count extent"));
        }
        Access::Tiled(vec![DimMap::all(tokens)])
    };
    expect("probs", node.outputs[0].sizes(), &[k, h, tc])?;
    expect("inv_l", node.outputs[1].sizes(), &[h, tc])?;
    let io = Access::Tiled(vec![DimMap::all(k), DimMap::tile(0, 1), DimMap::tile(1, 1)]);
    // Keep this output whole: slicing the masked probabilities into the PV GEMM gives intermittent NaNs and logits
    // that differ between identical runs. The kernel keeps its head/token parallelism and the score chunk bound.
    let probs = if params[2] == 1 { Access::Whole } else { io.clone() };
    Ok(Instance {
        index_space: vec![h, tc],
        inputs: vec![io, selection],
        outputs: vec![probs, Access::Tiled(vec![DimMap::tile(0, 1), DimMap::tile(1, 1)])],
        scalars: params.to_vec(),
    })
}

fn instantiate_normalize(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32; 2], &[T::DATA_BF16])?;
    let &[256, h, t] = node.inputs[0].sizes() else { return Err(Refusal::shape("PV must be [T,H,256]")) };
    expect("inv_l", node.inputs[1].sizes(), &[h, t])?;
    expect("out", node.outputs[0].sizes(), &[h * 256, t])?;
    Ok(Instance {
        index_space: vec![h, t],
        inputs: vec![
            Access::Tiled(vec![DimMap::all(256), DimMap::tile(0, 1), DimMap::tile(1, 1)]),
            Access::Tiled(vec![DimMap::tile(0, 1), DimMap::tile(1, 1)]),
        ],
        outputs: vec![Access::Tiled(vec![DimMap::tile(0, 256), DimMap::tile(1, 1)])],
        scalars: vec![],
    })
}
