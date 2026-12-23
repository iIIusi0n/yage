//! Token embedding into the wide residual (`tpc/embed.c`): each token's row of the table, or its image embedding,
//! copied into every stream (`residual_streams = h.repeat(1, 3)`, model.py:795-798).

use hpu::{Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, api};

pub const GUID: &str = "yage_embed";

pub(crate) const KERNEL: Kernel = Kernel { guid: GUID, elf: elfs::EMBED, instantiate, in_place: &[] };

/// The id that takes a token's embedding from `image` instead of the table.
pub const IMAGE_ROW: i32 = -1;

/// `streams` bf16 `[T, S, D]` = `table[ids[t, 0]]` for every stream, from `ids` i32 `[T, W]` (the token in column 0)
/// and `table` bf16 `[V, D]`; a token with a negative id ([`IMAGE_ROW`]) takes row `t` of `image` bf16 `[T, D]`.
pub fn embed(graph: &mut Graph, ids: TensorId, table: TensorId, image: TensorId, streams: TensorId) -> hpu::Result<()> {
    graph.node(GUID, &[ids, table, image], &[streams], &[])
}

fn instantiate(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_I32, T::DATA_BF16, T::DATA_BF16], &[T::DATA_BF16])?;
    let &[width, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("ids must be [T, W]")) };
    let &[dim, vocab] = node.inputs[1].sizes() else { return Err(Refusal::shape("table must be [V, D]")) };
    let &[out_dim, copies, out_tokens] = node.outputs[0].sizes() else {
        return Err(Refusal::shape("streams must be [T, S, D]"));
    };
    if dim % 128 != 0 || out_dim != dim || out_tokens != tokens || node.inputs[2].sizes() != [dim, tokens] {
        return Err(Refusal::shape(format!(
            "ids [{tokens}], table [{vocab}, {dim}], image [T, D], streams [{out_tokens}, {copies}, {out_dim}]"
        )));
    }
    Ok(Instance {
        index_space: vec![dim / 128, tokens],
        inputs: vec![
            Access::Tiled(vec![DimMap::all(width), DimMap::tile(1, 1)]),
            Access::Tiled(vec![DimMap::tile(0, 128), DimMap::all(vocab)]),
            Access::Tiled(vec![DimMap::tile(0, 128), DimMap::tile(1, 1)]),
        ],
        outputs: vec![Access::Tiled(vec![DimMap::tile(0, 128), DimMap::all(copies), DimMap::tile(1, 1)])],
        scalars: Vec::new(),
    })
}
