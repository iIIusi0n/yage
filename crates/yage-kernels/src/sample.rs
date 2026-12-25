//! Token choice on the device (`tpc/argmax.c`): greedy tokens, so draft passes chain without a round trip to the host.

use hpu::{DType, Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, api};

pub const ARGMAX: &str = "yage_argmax";

pub(crate) const PARTS: Kernel =
    Kernel { guid: "yage_argmax_parts", elf: elfs::ARGMAX_PARTS, instantiate: instantiate_parts, in_place: &[] };
pub(crate) const KERNEL: Kernel = Kernel { guid: ARGMAX, elf: elfs::ARGMAX, instantiate, in_place: &[] };

/// `ids` i32 `[R]` = the first index of each row's maximum of `logits` f32 `[R, V]` (`V % 64 == 0`).
pub fn argmax(graph: &mut Graph, logits: TensorId, ids: TensorId) -> hpu::Result<()> {
    let &[rows, vocab] = graph.spec(logits).shape.as_slice() else {
        return Err(hpu::Error::Invalid("argmax expects a matrix".into()));
    };
    let prefix = graph.spec(ids).name.clone();
    // Pick parts so `parts * rows` is an exact multiple of 24 TPCs (avoids 2-wave imbalance at B = 16, 32).
    let gcd = |mut a: u64, mut b: u64| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let parts = (crate::glue::TPCS / gcd(rows, crate::glue::TPCS)).min(vocab / 64);
    let shape = [rows, parts, 64];
    let values = graph.internal(&format!("{prefix}.maxima"), DType::F32, &shape)?;
    let indices = graph.internal(&format!("{prefix}.indices"), DType::I32, &shape)?;
    graph.node(PARTS.guid, &[logits], &[values, indices], &[])?;
    graph.node(ARGMAX, &[values, indices], &[ids], &[])
}

/// CPU reference of [`argmax`] for one row (NaN-free).
pub fn argmax_reference(row: &[f32]) -> usize {
    row.iter().enumerate().fold(0, |best, (i, &v)| if v > row[best] { i } else { best })
}

fn instantiate_parts(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32], &[T::DATA_F32, T::DATA_I32])?;
    let &[vocab, rows] = node.inputs[0].sizes() else { return Err(Refusal::shape("logits must be [R,V]")) };
    let &[64, parts, r] = node.outputs[0].sizes() else { return Err(Refusal::shape("invalid maxima")) };
    if r != rows
        || vocab % 64 != 0
        || vocab >= 1 << 24
        || parts == 0
        || parts > vocab / 64
        || node.outputs[1].sizes() != [64, parts, r]
    {
        return Err(Refusal::shape("invalid argmax partitions"));
    }
    Ok(Instance {
        index_space: vec![parts, rows],
        inputs: vec![Access::Tiled(vec![DimMap::all(vocab), DimMap::tile(1, 1)])],
        outputs: vec![Access::Tiled(vec![DimMap::all(64), DimMap::tile(0, 1), DimMap::tile(1, 1)]); 2],
        scalars: vec![],
    })
}

fn instantiate(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32, T::DATA_I32], &[T::DATA_I32])?;
    let &[64, parts, rows] = node.inputs[0].sizes() else { return Err(Refusal::shape("invalid maxima")) };
    if node.inputs[1].sizes() != [64, parts, rows] || node.outputs[0].sizes() != [rows] {
        return Err(Refusal::shape("incompatible argmax rows"));
    }
    Ok(Instance {
        index_space: vec![rows],
        inputs: vec![Access::Tiled(vec![DimMap::all(64), DimMap::all(parts), DimMap::tile(0, 1)]); 2],
        outputs: vec![Access::Tiled(vec![DimMap::tile(0, 1)])],
        scalars: vec![],
    })
}
