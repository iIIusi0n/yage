//! Per-row activation quantization and per-channel FP8 MME GEMM rescaling (`tpc/fp8_act_quant.c`,
//! `tpc/fp8_rescale_bf16*.c`).

use hpu::{Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, api, expect_sizes as expect};

pub const ACT_QUANT: &str = "yage_fp8_act_quant";
pub const RESCALE_BF16: &str = "yage_fp8_rescale_bf16";
pub const RESCALE_BF16_SMALL: &str = "yage_fp8_rescale_bf16_small";

pub(crate) const KERNELS: [Kernel; 3] = [
    Kernel { guid: ACT_QUANT, elf: elfs::FP8_ACT_QUANT, instantiate: instantiate_act_quant, in_place: &[] },
    Kernel { guid: RESCALE_BF16, elf: elfs::FP8_RESCALE_BF16, instantiate: instantiate_rescale_bf16, in_place: &[] },
    Kernel {
        guid: RESCALE_BF16_SMALL,
        elf: elfs::FP8_RESCALE_BF16_SMALL,
        instantiate: instantiate_rescale_bf16,
        in_place: &[],
    },
];

/// Quantizes `x` bf16 `[T, K]` (`K % 256 == 0`) per row to continuous native `fp8_143` `out` `[T, K]` (device byte
/// order along `K`) and FP32 row scales `scale` `[T]`.
pub fn act_quant(graph: &mut Graph, x: TensorId, out: TensorId, scale: TensorId) -> hpu::Result<()> {
    graph.node(ACT_QUANT, &[x], &[out, scale], &[])
}

/// Rescales an FP8 MME GEMM output `c` f32 `[T, N]` (`N % 128 == 0`) by `s_a` `[T]` and `s_b` `[N]` into BF16 `out`
/// `[T, N]` (SRAM-pipelinable with the producing GEMM).
pub fn rescale_bf16(graph: &mut Graph, c: TensorId, s_a: TensorId, s_b: TensorId, out: TensorId) -> hpu::Result<()> {
    let guid = if graph.spec(c).shape[0] <= 16 { RESCALE_BF16_SMALL } else { RESCALE_BF16 };
    graph.node(guid, &[c, s_a, s_b], &[out], &[])
}

fn instantiate_act_quant(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16], &[T::DATA_F8_143, T::DATA_F32])?;
    let &[width, rows] = node.inputs[0].sizes() else { return Err(Refusal::shape("x must be [T, K]")) };
    if width == 0 || width % 256 != 0 {
        return Err(Refusal::shape(format!("act_quant width {width} must be a positive multiple of 256")));
    }
    expect("out", node.outputs[0].sizes(), &[width, rows])?;
    expect("scale", node.outputs[1].sizes(), &[rows])?;
    let row_acc = Access::Tiled(vec![DimMap::all(width), DimMap::tile(0, 1)]);
    Ok(Instance {
        index_space: vec![rows],
        inputs: vec![row_acc.clone()],
        outputs: vec![row_acc, Access::Tiled(vec![DimMap::tile(0, 1)])],
        scalars: vec![],
    })
}

fn instantiate_rescale_bf16(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32, T::DATA_F32, T::DATA_F32], &[T::DATA_BF16])?;
    let &[n, rows] = node.inputs[0].sizes() else { return Err(Refusal::shape("c must be [T, N]")) };
    if n == 0 || n % 128 != 0 {
        return Err(Refusal::shape(format!("fp8_rescale N={n} must be a positive multiple of 128")));
    }
    expect("s_a", node.inputs[1].sizes(), &[rows])?;
    expect("s_b", node.inputs[2].sizes(), &[n])?;
    expect("out", node.outputs[0].sizes(), &[n, rows])?;
    let mat = Access::Tiled(vec![DimMap::tile(0, 128), DimMap::tile(1, 1)]);
    Ok(Instance {
        index_space: vec![n / 128, rows],
        inputs: vec![mat.clone(), Access::Tiled(vec![DimMap::tile(1, 1)]), Access::Tiled(vec![DimMap::tile(0, 128)])],
        outputs: vec![mat],
        scalars: vec![],
    })
}
