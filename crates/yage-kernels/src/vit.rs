//! The vision encoder's TPC kernels (`docs/nemochonk/notes/vision.md`): the two-rounding RMSNorm, the BF16 residual
//! add, 2-D RoPE with the split into heads, the attention's final rescale, SiLU-and-multiply and the adapter's GELU.
//! The softmax between the two attention GEMMs is sparse MQA's ([`crate::smqa::SOFTMAX`]).

use half::bf16;
use hpu::{Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, api, expect_sizes as expect};
use crate::norm::MAX_WIDTH;

pub const NORM: &str = "yage_vit_norm";
pub const ADD: &str = "yage_vit_add";
pub const ROPE: &str = "yage_vit_rope";
pub const NORMALIZE: &str = "yage_vit_normalize";
pub const SILU_MUL: &str = "yage_vit_silu_mul";
pub const GELU: &str = "yage_vit_gelu";

/// Values per attention head.
pub const HEAD: usize = 128;

pub(crate) const KERNELS: [Kernel; 6] = [
    Kernel { guid: NORM, elf: elfs::VIT_NORM, instantiate: instantiate_norm, in_place: &[] },
    Kernel { guid: ADD, elf: elfs::VIT_ADD, instantiate: instantiate_add, in_place: &[] },
    Kernel { guid: ROPE, elf: elfs::VIT_ROPE, instantiate: instantiate_rope, in_place: &[] },
    Kernel { guid: NORMALIZE, elf: elfs::VIT_NORMALIZE, instantiate: instantiate_normalize, in_place: &[] },
    Kernel { guid: SILU_MUL, elf: elfs::VIT_SILU_MUL, instantiate: instantiate_silu_mul, in_place: &[] },
    Kernel { guid: GELU, elf: elfs::VIT_GELU, instantiate: instantiate_gelu, in_place: &[] },
];

/// `out` bf16 `[T, H]` = `bf16(bf16(x · rsqrt(Σx²/H + eps)) · w)` of `x` bf16 `[T, H]` with weight `w` bf16 `[H]`.
pub fn norm(graph: &mut Graph, x: TensorId, w: TensorId, out: TensorId, eps: f32) -> hpu::Result<()> {
    graph.node(NORM, &[x, w], &[out], bytemuck::bytes_of(&eps))
}

/// CPU reference of [`norm`]: the sum of squares in f64, the rest in f32 as on the device.
pub fn norm_reference(x: &[bf16], w: &[bf16], eps: f32) -> Vec<bf16> {
    let width = w.len();
    x.chunks(width)
        .flat_map(|row| {
            let squares: f64 = row.iter().map(|v| f64::from(v.to_f32()).powi(2)).sum();
            let rstd = (1.0 / f64::from((squares as f32) / width as f32 + eps).sqrt()) as f32;
            row.iter().zip(w).map(move |(v, g)| bf16::from_f32(bf16::from_f32(v.to_f32() * rstd).to_f32() * g.to_f32()))
        })
        .collect()
}

/// `sum` bf16 `[T, H]` = `bf16(a + b)`.
pub fn add(graph: &mut Graph, a: TensorId, b: TensorId, sum: TensorId) -> hpu::Result<()> {
    graph.node(ADD, &[a, b], &[sum], &[])
}

pub fn add_reference(a: &[bf16], b: &[bf16]) -> Vec<bf16> {
    a.iter().zip(b).map(|(x, y)| bf16::from_f32(x.to_f32() + y.to_f32())).collect()
}

/// The heads of `x` bf16 `[G, R, 128·H]` as `out` bf16 `[G, H, R, 128]`, rotated by the angles `cos`, `sin` f32
/// `[G, R, 64]` when `rotate` (queries and keys). Each head holds its pairs as `[re × 64 | im × 64]`.
pub fn rope(
    graph: &mut Graph,
    x: TensorId,
    cos: TensorId,
    sin: TensorId,
    out: TensorId,
    rotate: bool,
) -> hpu::Result<()> {
    graph.node(ROPE, &[x, cos, sin], &[out], bytemuck::bytes_of(&u32::from(rotate)))
}

/// CPU reference of [`rope`] for one group: `x` `[R, 128·H]`, `cos`, `sin` `[R, 64]`; the result is `[H, R, 128]`.
pub fn rope_reference(x: &[bf16], cos: &[f32], sin: &[f32], heads: usize, rotate: bool) -> Vec<bf16> {
    let rows = x.len() / (heads * HEAD);
    let mut out = vec![bf16::ZERO; x.len()];
    for r in 0..rows {
        for h in 0..heads {
            let src = &x[(r * heads + h) * HEAD..][..HEAD];
            let dst = &mut out[(h * rows + r) * HEAD..][..HEAD];
            for j in 0..HEAD / 2 {
                let (re, im) = (src[j].to_f32(), src[j + HEAD / 2].to_f32());
                let (c, s) = if rotate { (cos[r * (HEAD / 2) + j], sin[r * (HEAD / 2) + j]) } else { (1.0, 0.0) };
                dst[j] = bf16::from_f32(re * c - im * s);
                dst[j + HEAD / 2] = bf16::from_f32(re * s + im * c);
            }
        }
    }
    out
}

/// `out` bf16 `[R, 128·H]` = `bf16(pv · inv_l)` of `pv` f32 `[H, R, 128]` and `inv_l` f32 `[H, R]`.
pub fn normalize(graph: &mut Graph, pv: TensorId, inv_l: TensorId, out: TensorId) -> hpu::Result<()> {
    graph.node(NORMALIZE, &[pv, inv_l], &[out], &[])
}

/// `out` bf16 `[T, F]` = `bf16(bf16(silu(g)) · u)`.
pub fn silu_mul(graph: &mut Graph, g: TensorId, u: TensorId, out: TensorId) -> hpu::Result<()> {
    graph.node(SILU_MUL, &[g, u], &[out], &[])
}

/// CPU reference of [`silu_mul`], SiLU correctly rounded from f64.
pub fn silu_mul_reference(g: &[bf16], u: &[bf16]) -> Vec<bf16> {
    g.iter()
        .zip(u)
        .map(|(g, u)| {
            let x = f64::from(g.to_f32());
            let silu = bf16::from_f32((x / (1.0 + (-x).exp())) as f32);
            bf16::from_f32(silu.to_f32() * u.to_f32())
        })
        .collect()
}

/// `out` bf16 `[T, F]` = GELU (tanh approximation) of `x`, evaluated as the reference does in FP32.
pub fn gelu(graph: &mut Graph, x: TensorId, out: TensorId) -> hpu::Result<()> {
    graph.node(GELU, &[x], &[out], &[])
}

/// CPU reference of [`gelu`]: the reference's FP32 expression `0.5 x (1 + tanh(beta (x + 0.044715 x^3)))` with a
/// correctly rounded tanh.
pub fn gelu_reference(x: &[bf16]) -> Vec<bf16> {
    let beta = std::f64::consts::FRAC_2_PI.sqrt() as f32;
    x.iter()
        .map(|v| {
            let x = v.to_f32();
            let inner = beta * (x * x * x).mul_add(0.044715, x);
            bf16::from_f32(0.5 * x * (1.0 + f64::from(inner).tanh() as f32))
        })
        .collect()
}

fn elementwise(node: &Node<'_>, inputs: usize) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&vec![T::DATA_BF16; inputs], &[T::DATA_BF16])?;
    let sizes = node.inputs[0].sizes();
    let &[features, tokens] = sizes else { return Err(Refusal::shape("x must be [T, F]")) };
    if features % 128 != 0 || node.inputs.iter().chain(&node.outputs).any(|t| t.sizes() != sizes) {
        return Err(Refusal::shape(format!("x {sizes:?}: F must be a multiple of 128 and every tensor the same")));
    }
    let access = || Access::Tiled(vec![DimMap::tile(0, 128), DimMap::tile(1, 1)]);
    Ok(Instance {
        index_space: vec![features / 128, tokens],
        inputs: (0..inputs).map(|_| access()).collect(),
        outputs: vec![access()],
        scalars: Vec::new(),
    })
}

fn instantiate_add(node: &Node<'_>) -> Result<Instance, Refusal> {
    elementwise(node, 2)
}

fn instantiate_silu_mul(node: &Node<'_>) -> Result<Instance, Refusal> {
    elementwise(node, 2)
}

fn instantiate_gelu(node: &Node<'_>) -> Result<Instance, Refusal> {
    elementwise(node, 1)
}

fn instantiate_norm(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_BF16], &[T::DATA_BF16])?;
    let eps: f32 = node.params().ok_or_else(|| Refusal::params("expected eps"))?;
    let sizes = node.inputs[0].sizes();
    let &[hidden, tokens] = sizes else { return Err(Refusal::shape("x must be [T, H]")) };
    if hidden % 128 != 0 || hidden > MAX_WIDTH as u64 || node.outputs[0].sizes() != sizes {
        return Err(Refusal::shape(format!("x {sizes:?}: H must be a multiple of 128 up to {MAX_WIDTH}")));
    }
    expect("w", node.inputs[1].sizes(), &[hidden])?;
    let rows = || Access::Tiled(vec![DimMap::all(hidden), DimMap::tile(0, 1)]);
    Ok(Instance {
        index_space: vec![tokens],
        inputs: vec![rows(), Access::Tiled(vec![DimMap::all(hidden)])],
        outputs: vec![rows()],
        scalars: vec![eps.to_bits()],
    })
}

fn instantiate_rope(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_F32, T::DATA_F32], &[T::DATA_BF16])?;
    let rotate: u32 = node.params().ok_or_else(|| Refusal::params("expected rotate"))?;
    let &[width, rows, groups] = node.inputs[0].sizes() else { return Err(Refusal::shape("x must be [G, R, 128 H]")) };
    let heads = width / HEAD as u64;
    if width % HEAD as u64 != 0 {
        return Err(Refusal::shape("x rows must hold whole heads"));
    }
    let angles = [HEAD as u64 / 2, rows, groups];
    expect("cos", node.inputs[1].sizes(), &angles)?;
    expect("sin", node.inputs[2].sizes(), &angles)?;
    expect("out", node.outputs[0].sizes(), &[HEAD as u64, rows, heads, groups])?;
    let row = |width: u64| Access::Tiled(vec![DimMap::all(width), DimMap::tile(0, 1), DimMap::tile(1, 1)]);
    Ok(Instance {
        index_space: vec![rows, groups],
        inputs: vec![row(width), row(angles[0]), row(angles[0])],
        outputs: vec![Access::Tiled(vec![
            DimMap::all(HEAD as u64),
            DimMap::tile(0, 1),
            DimMap::all(heads),
            DimMap::tile(1, 1),
        ])],
        scalars: vec![rotate],
    })
}

fn instantiate_normalize(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32; 2], &[T::DATA_BF16])?;
    let &[width, rows, heads] = node.inputs[0].sizes() else { return Err(Refusal::shape("pv must be [H, R, 128]")) };
    if width != HEAD as u64 {
        return Err(Refusal::shape("pv heads must be 128 wide"));
    }
    expect("inv_l", node.inputs[1].sizes(), &[rows, heads])?;
    expect("out", node.outputs[0].sizes(), &[heads * width, rows])?;
    Ok(Instance {
        index_space: vec![heads, rows],
        inputs: vec![
            Access::Tiled(vec![DimMap::all(width), DimMap::tile(1, 1), DimMap::tile(0, 1)]),
            Access::Tiled(vec![DimMap::tile(1, 1), DimMap::tile(0, 1)]),
        ],
        outputs: vec![Access::Tiled(vec![DimMap::tile(0, width), DimMap::tile(1, 1)])],
        scalars: Vec::new(),
    })
}
