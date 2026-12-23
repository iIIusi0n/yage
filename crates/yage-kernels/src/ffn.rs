//! The dense and shared FFN activation: `bf16(relu(c · tanh(x / c))²)` with clamp scale `c`
//! (`squared_relu_tanh_clamp_scale`, 16 for NemoChonk), computed in fp32 and rounded once.

use bytemuck::{Pod, Zeroable};
use half::bf16;
use hpu::{Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, api};

pub const GUID: &str = "yage_clamped_relu2";

pub(crate) const KERNEL: Kernel = Kernel { guid: GUID, elf: elfs::RELU2, instantiate, in_place: &[] };

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Params {
    clamp: f32,
}

/// `x` bf16 `[T, F]` (F % 128 == 0) into `out` bf16 `[T, F]`.
pub fn clamped_relu2(graph: &mut Graph, x: TensorId, out: TensorId, clamp: f32) -> hpu::Result<()> {
    graph.node(GUID, &[x], &[out], bytemuck::bytes_of(&Params { clamp }))
}

/// CPU reference, with f64 `tanh` (the device's is within 2 f32 ulps).
pub fn reference(x: &[bf16], clamp: f32) -> Vec<bf16> {
    let inv = 1.0 / clamp;
    x.iter()
        .map(|v| {
            let t = (f64::from(v.to_f32() * inv).tanh() as f32 * clamp).max(0.0);
            bf16::from_f32(t * t)
        })
        .collect()
}

fn instantiate(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16], &[T::DATA_BF16])?;
    let params: Params = node.params().ok_or_else(|| Refusal::params("expected the clamp scale"))?;
    let sizes = node.inputs[0].sizes();
    let &[features, tokens] = sizes else { return Err(Refusal::shape("x must be [T, F]")) };
    if features % 128 != 0 || node.outputs[0].sizes() != sizes {
        return Err(Refusal::shape(format!("x {sizes:?}: F must be a multiple of 128 and out the same shape")));
    }
    let access = || Access::Tiled(vec![DimMap::tile(0, 128), DimMap::tile(1, 1)]);
    Ok(Instance {
        index_space: vec![features / 128, tokens],
        inputs: vec![access()],
        outputs: vec![access()],
        scalars: vec![params.clamp.to_bits(), (1.0 / params.clamp).to_bits()],
    })
}
