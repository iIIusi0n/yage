//! Accuracy probe of TPC math functions (`tpc/math_probe.c`), used by `examples/math_probe` to choose which
//! built-ins may feed rounding points.

use hpu::{Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, api};

pub const GUID: &str = "yage_math_probe";
/// The probed functions, in output order.
pub const FUNCTIONS: [&str; 17] = [
    "exp_cephes",
    "exp",
    "expm1",
    "tanh",
    "yage_sigmoid",
    "log",
    "yage_log1p",
    "yage_softplus",
    "reciprocal",
    "div3",
    "yage_rsqrt",
    "sqrt",
    "pow2",
    "yage_exp2",
    "silu_div",
    "yage_silu",
    "gdp_sigmoid",
];

pub(crate) const KERNEL: Kernel = Kernel { guid: GUID, elf: elfs::MATH_PROBE, instantiate, in_place: &[] };

pub const CLOCK_GUID: &str = "yage_clock_probe";
pub(crate) const CLOCK: Kernel =
    Kernel { guid: CLOCK_GUID, elf: elfs::CLOCK_PROBE, instantiate: instantiate_clock, in_place: &[] };

pub const CODE_GUID: &str = "yage_code_probe";
pub(crate) const CODE: Kernel =
    Kernel { guid: CODE_GUID, elf: elfs::CODE_PROBE, instantiate: instantiate_clock, in_place: &[] };
pub const CODE_B_GUID: &str = "yage_code_probe_b";
pub(crate) const CODE_B: Kernel =
    Kernel { guid: CODE_B_GUID, elf: elfs::CODE_PROBE_B, instantiate: instantiate_clock, in_place: &[] };
pub const CODE_S_GUID: &str = "yage_code_probe_s";
pub(crate) const CODE_S: Kernel =
    Kernel { guid: CODE_S_GUID, elf: elfs::CODE_PROBE_S, instantiate: instantiate_clock, in_place: &[] };

/// `out` f32 `[M, 64]`: M members (one per TPC) each run `iterations` of `tpc/clock_probe.c`'s loop; `x` f32
/// `[M, 64]` is unused, except to chain nodes.
pub fn clock(graph: &mut Graph, x: TensorId, out: TensorId, iterations: u32) -> hpu::Result<()> {
    graph.node(CLOCK_GUID, &[x], &[out], bytemuck::bytes_of(&iterations))
}

/// `out = x + 1` f32 `[M, 64]` through `tpc/code_probe{,_b,_s}.c` (`which` 0, 1, 2), which carry 1024, 1024 and 256
/// straight-line MACs of code, run when `big` is set.
pub fn code(graph: &mut Graph, which: usize, x: TensorId, out: TensorId, big: bool) -> hpu::Result<()> {
    let guid = [CODE_GUID, CODE_B_GUID, CODE_S_GUID][which];
    graph.node(guid, &[x], &[out], bytemuck::bytes_of(&u32::from(big)))
}

fn instantiate_clock(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32], &[T::DATA_F32])?;
    let &[64, members] = node.outputs[0].sizes() else { return Err(Refusal::shape("out must be [M, 64]")) };
    if node.inputs[0].sizes() != [64, members] {
        return Err(Refusal::shape("x must be [M, 64]"));
    }
    let scalar: u32 = node.params().ok_or_else(|| Refusal::params("expected one u32"))?;
    let rows = || Access::Tiled(vec![DimMap::all(64), DimMap::tile(0, 1)]);
    Ok(Instance { index_space: vec![members], inputs: vec![rows()], outputs: vec![rows()], scalars: vec![scalar] })
}

/// `x` f32 `[N]` (N % 64 == 0) into `out` f32 `[FUNCTIONS, N]`.
pub fn probe(graph: &mut Graph, x: TensorId, out: TensorId) -> hpu::Result<()> {
    graph.node(GUID, &[x], &[out], &[])
}

fn instantiate(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32], &[T::DATA_F32])?;
    let &[n] = node.inputs[0].sizes() else { return Err(Refusal::shape("x must be [N]")) };
    if n % 64 != 0 || node.outputs[0].sizes() != [n, FUNCTIONS.len() as u64] {
        return Err(Refusal::shape("x [N] with N % 64 == 0, out [N, FUNCTIONS] (TPC order)"));
    }
    Ok(Instance {
        index_space: vec![n / 64],
        inputs: vec![Access::Tiled(vec![DimMap::tile(0, 64)])],
        outputs: vec![Access::Tiled(vec![DimMap::tile(0, 64), DimMap::all(FUNCTIONS.len() as u64)])],
        scalars: Vec::new(),
    })
}
