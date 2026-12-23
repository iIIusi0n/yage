//! The MTP draft layer's input (`tpc/mtp_input.c`): the next token's embedding and the target's final hidden state,
//! each RMS-normed, side by side as the input projection reads them.

use half::bf16;
use hpu::{Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, api};
use crate::norm::{self, MAX_WIDTH};

pub const INPUT: &str = "yage_mtp_input";

pub(crate) const KERNEL: Kernel = Kernel { guid: INPUT, elf: elfs::MTP_INPUT, instantiate, in_place: &[] };

/// Tensors of [`input`].
#[derive(Clone, Copy, Debug)]
pub struct Input {
    /// i32 `[T]`: the token after each hidden state's.
    pub ids: TensorId,
    /// bf16 `[V, D]`: the target's embedding table.
    pub table: TensorId,
    /// bf16 `[T, D]`: the target's final hidden states (after its final norm).
    pub hidden: TensorId,
    /// bf16 `[D]`: the embedding's norm.
    pub norm_e: TensorId,
    /// bf16 `[D]`: the hidden state's norm.
    pub norm_h: TensorId,
    /// bf16 `[T, 2D]`: `[norm_e(embedding) | norm_h(hidden)]`.
    pub out: TensorId,
}

pub fn input(graph: &mut Graph, i: &Input, eps: f32) -> hpu::Result<()> {
    graph.node(INPUT, &[i.ids, i.table, i.hidden, i.norm_e, i.norm_h], &[i.out], bytemuck::bytes_of(&eps))
}

/// CPU reference of [`input`] for one token.
pub fn input_reference(embedding: &[bf16], hidden: &[bf16], norm_e: &[bf16], norm_h: &[bf16], eps: f32) -> Vec<bf16> {
    let mut out = norm::reference(embedding, norm_e, eps);
    out.extend(norm::reference(hidden, norm_h, eps));
    out
}

fn instantiate(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_I32, T::DATA_BF16, T::DATA_BF16, T::DATA_BF16, T::DATA_BF16], &[T::DATA_BF16])?;
    let eps: f32 = node.params().ok_or_else(|| Refusal::params("expected eps"))?;
    let &[tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("ids must be [T]")) };
    let &[dim, vocab] = node.inputs[1].sizes() else { return Err(Refusal::shape("table must be [V, D]")) };
    let ok = dim % 128 == 0
        && dim <= MAX_WIDTH as u64
        && node.inputs[2].sizes() == [dim, tokens]
        && node.inputs[3].sizes() == [dim]
        && node.inputs[4].sizes() == [dim]
        && node.outputs[0].sizes() == [2 * dim, tokens];
    if !ok {
        return Err(Refusal::shape(format!("table [{vocab}, {dim}]: hidden [T, D], norms [D], out [T, 2D]")));
    }
    let vector = || Access::Tiled(vec![DimMap::all(dim)]);
    Ok(Instance {
        index_space: vec![2, tokens],
        inputs: vec![
            Access::Tiled(vec![DimMap::tile(1, 1)]),
            Access::Tiled(vec![DimMap::all(dim), DimMap::all(vocab)]),
            Access::Tiled(vec![DimMap::all(dim), DimMap::tile(1, 1)]),
            vector(),
            vector(),
        ],
        outputs: vec![Access::Tiled(vec![DimMap::tile(0, dim), DimMap::tile(1, 1)])],
        scalars: vec![eps.to_bits()],
    })
}

pub(crate) const QUANT: Kernel =
    Kernel { guid: "yage_mtp_quant", elf: elfs::MTP_QUANT, instantiate: instantiate_quant, in_place: &[] };

/// Quantize only the last hidden rows used for greedy drafts. The FP8 head has matching column order.
pub fn quantize(graph: &mut Graph, x: TensorId, out: TensorId) -> hpu::Result<()> {
    graph.node(QUANT.guid, &[x], &[out], &[])
}

fn instantiate_quant(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16], &[T::DATA_F8_143])?;
    let &[d, t] = node.inputs[0].sizes() else { return Err(Refusal::shape("draft input must be [T,D]")) };
    if d % 256 != 0 || node.outputs[0].sizes() != [d, t] {
        return Err(Refusal::shape("invalid FP8 draft rows"));
    }
    let row = Access::Tiled(vec![DimMap::all(d), DimMap::tile(0, 1)]);
    Ok(Instance { index_space: vec![t], inputs: vec![row.clone()], outputs: vec![row], scalars: vec![] })
}

pub(crate) const WINDOW: Kernel =
    Kernel { guid: "yage_mtp_window", elf: elfs::MTP_WINDOW, instantiate: instantiate_window, in_place: &[] };

/// Single-row draft attention over the first 16 and most recent positions, without overlap.
pub fn window(graph: &mut Graph, seqs: TensorId, list: TensorId, count: TensorId) -> hpu::Result<()> {
    graph.node(WINDOW.guid, &[seqs], &[list, count], &[])
}

fn instantiate_window(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_I32], &[T::DATA_I32, T::DATA_I32])?;
    let &[cols, 1] = node.inputs[0].sizes() else { return Err(Refusal::shape("expected one sequence")) };
    let &[width, 1] = node.outputs[0].sizes() else { return Err(Refusal::shape("expected one draft list")) };
    if cols < 2 || !matches!(width, 128 | 1024) || node.outputs[1].sizes() != [1] {
        return Err(Refusal::shape("expected a page table and a 128- or 1024-row list"));
    }
    Ok(Instance {
        index_space: vec![1],
        inputs: vec![Access::Tiled(vec![DimMap::all(cols), DimMap::all(1)])],
        outputs: vec![Access::Tiled(vec![DimMap::all(width), DimMap::all(1)]), Access::Tiled(vec![DimMap::all(1)])],
        scalars: vec![],
    })
}
