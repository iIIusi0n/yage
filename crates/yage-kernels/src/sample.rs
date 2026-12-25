//! Token choice and on-device logits candidate filtering (`tpc/argmax*.c`, `tpc/logits_filter_*.c`).

use hpu::{DType, Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, api};

pub const ARGMAX: &str = "yage_argmax";
pub const ARGMAX_MAX: &str = "yage_argmax_max";
pub const LOGITS_FILTER_PARTS: &str = "yage_logits_filter_parts";
pub const LOGITS_FILTER_MERGE: &str = "yage_logits_filter_merge";

/// Columns of `sample.params` f32 `[R, 4]`: `[inv_temp_log2, floor_delta, masked_id_bits, 0]`.
pub const SAMPLE_PARAMS_COLS: usize = 4;
/// Maximum head candidates emitted per row before falling back to full logits on the host.
pub const SAMPLE_K_MAX: usize = 1024;
/// Words (i32) per row of `final.sample`: 4-word header + 1024 ids + 1024 logits + padding (128-byte aligned).
pub const SAMPLE_ROW_WORDS: usize = 2080;
/// Internal per-partition capacity (64 lanes * 32 hits/lane).
const PART_CAP: u64 = 2048;

pub(crate) const KERNELS: [Kernel; 5] = [
    Kernel { guid: "yage_argmax_parts", elf: elfs::ARGMAX_PARTS, instantiate: instantiate_parts, in_place: &[] },
    Kernel { guid: ARGMAX, elf: elfs::ARGMAX, instantiate, in_place: &[] },
    Kernel { guid: ARGMAX_MAX, elf: elfs::ARGMAX_MAX, instantiate: instantiate_max, in_place: &[] },
    Kernel {
        guid: LOGITS_FILTER_PARTS,
        elf: elfs::LOGITS_FILTER_PARTS,
        instantiate: instantiate_filter_parts,
        in_place: &[],
    },
    Kernel {
        guid: LOGITS_FILTER_MERGE,
        elf: elfs::LOGITS_FILTER_MERGE,
        instantiate: instantiate_filter_merge,
        in_place: &[],
    },
];

fn partition_count(rows: u64, vocab: u64) -> u64 {
    // Pick parts so `parts * rows` is an exact multiple of 24 TPCs (avoids 2-wave imbalance at B = 16, 32).
    let gcd = |mut a: u64, mut b: u64| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    (crate::glue::TPCS / gcd(rows, crate::glue::TPCS)).min(vocab / 64)
}

/// `ids` i32 `[R]` = the first index of each row's maximum of `logits` f32 `[R, V]` (`V % 64 == 0`).
pub fn argmax(graph: &mut Graph, logits: TensorId, ids: TensorId) -> hpu::Result<()> {
    let &[rows, vocab] = graph.spec(logits).shape.as_slice() else {
        return Err(hpu::Error::Invalid("argmax expects a matrix".into()));
    };
    let prefix = graph.spec(ids).name.clone();
    let parts = partition_count(rows, vocab);
    let shape = [rows, parts, 64];
    let values = graph.internal(&format!("{prefix}.maxima"), DType::F32, &shape)?;
    let indices = graph.internal(&format!("{prefix}.indices"), DType::I32, &shape)?;
    graph.node("yage_argmax_parts", &[logits], &[values, indices], &[])?;
    graph.node(ARGMAX, &[values, indices], &[ids], &[])
}

/// Computes greedy `ids` i32 `[R]` AND on-device candidate filtering into `sample_out` i32 `[R, SAMPLE_ROW_WORDS]`
/// controlled at runtime by `params` f32 `[R, SAMPLE_PARAMS_COLS]` (`inv_temp_log2 <= 0` skips filtering).
pub fn argmax_and_filter(
    graph: &mut Graph,
    logits: TensorId,
    params: TensorId,
    ids: TensorId,
    sample_out: TensorId,
) -> hpu::Result<()> {
    let &[rows, vocab] = graph.spec(logits).shape.as_slice() else {
        return Err(hpu::Error::Invalid("argmax_and_filter expects a matrix".into()));
    };
    let prefix = graph.spec(ids).name.clone();
    let parts = partition_count(rows, vocab);
    let shape = [rows, parts, 64];
    let values = graph.internal(&format!("{prefix}.maxima"), DType::F32, &shape)?;
    let indices = graph.internal(&format!("{prefix}.indices"), DType::I32, &shape)?;
    let row_max = graph.internal(&format!("{prefix}.row_max"), DType::F32, &[rows])?;
    graph.node("yage_argmax_parts", &[logits], &[values, indices], &[])?;
    graph.node(ARGMAX_MAX, &[values, indices], &[ids, row_max], &[])?;

    let slots = rows * parts;
    let part_ids = graph.internal(&format!("{prefix}.f.ids"), DType::I32, &[slots, PART_CAP])?;
    let part_logits = graph.internal(&format!("{prefix}.f.logits"), DType::F32, &[slots, PART_CAP])?;
    let part_meta = graph.internal(&format!("{prefix}.f.meta"), DType::I32, &[slots, 4])?;
    let p_u32 = parts as u32;
    graph.node(
        LOGITS_FILTER_PARTS,
        &[logits, row_max, params],
        &[part_ids, part_logits, part_meta],
        bytemuck::bytes_of(&p_u32),
    )?;
    graph.node(
        LOGITS_FILTER_MERGE,
        &[ids, row_max, params, part_ids, part_logits, part_meta],
        &[sample_out],
        bytemuck::bytes_of(&p_u32),
    )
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

fn instantiate_max(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32, T::DATA_I32], &[T::DATA_I32, T::DATA_F32])?;
    let &[64, parts, rows] = node.inputs[0].sizes() else { return Err(Refusal::shape("invalid maxima")) };
    if node.inputs[1].sizes() != [64, parts, rows]
        || node.outputs[0].sizes() != [rows]
        || node.outputs[1].sizes() != [rows]
    {
        return Err(Refusal::shape("incompatible argmax_max rows"));
    }
    Ok(Instance {
        index_space: vec![rows],
        inputs: vec![Access::Tiled(vec![DimMap::all(64), DimMap::all(parts), DimMap::tile(0, 1)]); 2],
        outputs: vec![Access::Tiled(vec![DimMap::tile(0, 1)]); 2],
        scalars: vec![],
    })
}

fn instantiate_filter_parts(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32, T::DATA_F32, T::DATA_F32], &[T::DATA_I32, T::DATA_F32, T::DATA_I32])?;
    let parts: u32 = node.params().ok_or_else(|| Refusal::params("expected parts"))?;
    let &[vocab, rows] = node.inputs[0].sizes() else { return Err(Refusal::shape("logits must be [R,V]")) };
    let slots = rows * u64::from(parts);
    if parts == 0
        || parts > 24
        || vocab % 64 != 0
        || node.inputs[1].sizes() != [rows]
        || node.inputs[2].sizes() != [SAMPLE_PARAMS_COLS as u64, rows]
        || node.outputs[0].sizes() != [PART_CAP, slots]
        || node.outputs[1].sizes() != [PART_CAP, slots]
        || node.outputs[2].sizes() != [4, slots]
    {
        return Err(Refusal::shape("invalid logits_filter_parts shapes"));
    }
    Ok(Instance {
        index_space: vec![slots],
        inputs: vec![Access::Whole; 3],
        outputs: vec![
            Access::Tiled(vec![DimMap::all(PART_CAP), DimMap::tile(0, 1)]),
            Access::Tiled(vec![DimMap::all(PART_CAP), DimMap::tile(0, 1)]),
            Access::Tiled(vec![DimMap::all(4), DimMap::tile(0, 1)]),
        ],
        scalars: vec![parts],
    })
}

fn instantiate_filter_merge(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_I32, T::DATA_F32, T::DATA_F32, T::DATA_I32, T::DATA_F32, T::DATA_I32], &[T::DATA_I32])?;
    let parts: u32 = node.params().ok_or_else(|| Refusal::params("expected parts"))?;
    let &[rows] = node.inputs[0].sizes() else { return Err(Refusal::shape("ids must be [R]")) };
    let slots = rows * u64::from(parts);
    if parts == 0
        || parts > 24
        || node.inputs[1].sizes() != [rows]
        || node.inputs[2].sizes() != [SAMPLE_PARAMS_COLS as u64, rows]
        || node.inputs[3].sizes() != [PART_CAP, slots]
        || node.inputs[4].sizes() != [PART_CAP, slots]
        || node.inputs[5].sizes() != [4, slots]
        || node.outputs[0].sizes() != [SAMPLE_ROW_WORDS as u64, rows]
    {
        return Err(Refusal::shape("invalid logits_filter_merge shapes"));
    }
    Ok(Instance {
        index_space: vec![rows],
        inputs: vec![
            Access::Tiled(vec![DimMap::tile(0, 1)]),
            Access::Tiled(vec![DimMap::tile(0, 1)]),
            Access::Tiled(vec![DimMap::all(SAMPLE_PARAMS_COLS as u64), DimMap::tile(0, 1)]),
            Access::Whole,
            Access::Whole,
            Access::Whole,
        ],
        outputs: vec![Access::Tiled(vec![DimMap::all(SAMPLE_ROW_WORDS as u64), DimMap::tile(0, 1)])],
        scalars: vec![parts],
    })
}
