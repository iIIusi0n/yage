//! Row norms with one BF16 rounding: RMSNorm (`tpc/rms_norm.c`), `bf16(x · rsqrt(Σx²/H + eps) · w)`, the same after a
//! residual add (`tpc/add_rms_norm.c`), and LayerNorm with weight and bias (`tpc/layer_norm.c`),
//! `bf16((x - mean) · rsqrt(var + eps) · w + b)` with a two-pass variance.

use half::bf16;
use hpu::{Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, api};

pub const GUID: &str = "yage_rms_norm";
pub const LAYER_NORM: &str = "yage_layer_norm";
pub const ADD_RMS_NORM: &str = "yage_add_rms_norm";
/// The widest row the kernel holds.
pub const MAX_WIDTH: usize = 4096;

pub(crate) const KERNELS: [Kernel; 3] = [
    Kernel { guid: GUID, elf: elfs::RMS_NORM, instantiate, in_place: &[] },
    Kernel { guid: LAYER_NORM, elf: elfs::LAYER_NORM, instantiate: instantiate_layer_norm, in_place: &[] },
    Kernel { guid: ADD_RMS_NORM, elf: elfs::ADD_RMS_NORM, instantiate: instantiate_add, in_place: &[] },
];

/// `out` bf16 `[T, H]` = RMSNorm of `x` bf16 `[T, H]` with weight `w` bf16 `[H]`; `H % 128 == 0`, `H <= 4096`.
pub fn rms_norm(graph: &mut Graph, x: TensorId, w: TensorId, out: TensorId, eps: f32) -> hpu::Result<()> {
    graph.node(GUID, &[x, w], &[out], bytemuck::bytes_of(&eps))
}

/// Residual add and RMSNorm (vLLM `RMSNorm(x, residual)` with a preceding add fused in): the FP32 sum `x` of the two
/// or three bf16 `[T, H]` `terms`, `(t0 + t1) + t2`, goes out rounded as `sum`, and normalized with weight `w` as `out`.
pub fn add_rms_norm(
    graph: &mut Graph,
    terms: &[TensorId],
    w: TensorId,
    sum: TensorId,
    out: TensorId,
    eps: f32,
) -> hpu::Result<()> {
    let (inputs, count) = match *terms {
        [a, b] => ([a, b, b, w], 2u32),
        [a, b, c] => ([a, b, c, w], 3),
        _ => return Err(hpu::Error::Invalid(format!("add_rms_norm: {} terms", terms.len()))),
    };
    let params = [eps.to_bits(), count];
    graph.node(ADD_RMS_NORM, &inputs, &[sum, out], bytemuck::cast_slice(&params))
}

/// CPU reference of [`add_rms_norm`]: (sum, out).
pub fn add_rms_norm_reference(terms: &[&[bf16]], w: &[bf16], eps: f32) -> (Vec<bf16>, Vec<bf16>) {
    let width = w.len();
    let x: Vec<f32> = (0..terms[0].len())
        .map(|i| terms[1..].iter().fold(terms[0][i].to_f32(), |acc, t| acc + t[i].to_f32()))
        .collect();
    let sum = x.iter().map(|&v| bf16::from_f32(v)).collect();
    let out = x
        .chunks(width)
        .flat_map(|row| {
            let squares: f64 = row.iter().map(|&v| f64::from(v).powi(2)).sum();
            let rstd = (1.0 / f64::from((squares as f32) / width as f32 + eps).sqrt()) as f32;
            row.iter().zip(w).map(move |(v, g)| bf16::from_f32(v * rstd * g.to_f32()))
        })
        .collect();
    (sum, out)
}

/// `out` bf16 `[T, H]` = LayerNorm of `x` bf16 `[T, H]` with weight `w` and bias `b` bf16 `[H]`.
pub fn layer_norm(
    graph: &mut Graph,
    x: TensorId,
    w: TensorId,
    b: TensorId,
    out: TensorId,
    eps: f32,
) -> hpu::Result<()> {
    layer_norm_slice(graph, x, 0, w, b, out, eps)
}

/// As [`layer_norm`], reading `H` columns starting at `col_offset` of a wider `x` bf16 `[T, W]`.
pub fn layer_norm_slice(
    graph: &mut Graph,
    x: TensorId,
    col_offset: usize,
    w: TensorId,
    b: TensorId,
    out: TensorId,
    eps: f32,
) -> hpu::Result<()> {
    let col = u32::try_from(col_offset).map_err(|_| hpu::Error::Invalid("layer_norm: col_offset".into()))?;
    graph.node(LAYER_NORM, &[x, w, b], &[out], bytemuck::cast_slice(&[eps.to_bits(), col]))
}

/// CPU reference of [`layer_norm`]: sums in f64, the normalisation in f32 as on the device.
pub fn layer_norm_reference(x: &[bf16], w: &[bf16], b: &[bf16], eps: f32) -> Vec<bf16> {
    let width = w.len();
    x.chunks(width)
        .flat_map(|row| {
            let mean = (row.iter().map(|v| f64::from(v.to_f32())).sum::<f64>() as f32) / width as f32;
            let var = row.iter().map(|v| f64::from(v.to_f32() - mean).powi(2)).sum::<f64>() as f32 / width as f32;
            let rstd = (1.0 / f64::from(var + eps).sqrt()) as f32;
            row.iter()
                .zip(w)
                .zip(b)
                .map(move |((v, g), c)| bf16::from_f32((v.to_f32() - mean) * rstd * g.to_f32() + c.to_f32()))
        })
        .collect()
}

/// CPU reference: the sum of squares in f64, the rest in f32 as on the device.
pub fn reference(x: &[bf16], w: &[bf16], eps: f32) -> Vec<bf16> {
    let width = w.len();
    x.chunks(width)
        .flat_map(|row| {
            let squares: f64 = row.iter().map(|v| f64::from(v.to_f32()).powi(2)).sum();
            let variance = (squares as f32) / width as f32;
            let rstd = (1.0 / f64::from(variance + eps).sqrt()) as f32;
            row.iter().zip(w).map(move |(v, g)| bf16::from_f32(v.to_f32() * rstd * g.to_f32()))
        })
        .collect()
}

fn instantiate_layer_norm(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_BF16, T::DATA_BF16], &[T::DATA_BF16])?;
    let [eps, col_offset]: [u32; 2] =
        node.params().ok_or_else(|| Refusal::params("expected eps and col_offset"))?;
    let x = node.inputs[0].sizes();
    let &[in_width, tokens] = x else { return Err(Refusal::shape("x must be [T, W]")) };
    let out = node.outputs[0].sizes();
    let &[width, out_tokens] = out else { return Err(Refusal::shape("out must be [T, H]")) };
    let ok = out_tokens == tokens
        && width % 128 == 0
        && width <= MAX_WIDTH as u64
        && u64::from(col_offset) + width <= in_width
        && node.inputs[1].sizes() == [width]
        && node.inputs[2].sizes() == [width];
    if !ok {
        return Err(Refusal::shape(format!("x {x:?}, col {col_offset}, out {out:?} with w, b [H]")));
    }
    let in_rows = Access::Tiled(vec![DimMap::all(in_width), DimMap::tile(0, 1)]);
    let out_rows = Access::Tiled(vec![DimMap::all(width), DimMap::tile(0, 1)]);
    let vector = || Access::Tiled(vec![DimMap::all(width)]);
    Ok(Instance {
        index_space: vec![tokens],
        inputs: vec![in_rows, vector(), vector()],
        outputs: vec![out_rows],
        scalars: vec![eps, col_offset],
    })
}

fn instantiate_add(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16; 4], &[T::DATA_BF16, T::DATA_BF16])?;
    let [eps, terms]: [u32; 2] = node.params().ok_or_else(|| Refusal::params("expected eps and the term count"))?;
    let x = node.inputs[0].sizes();
    let &[width, tokens] = x else { return Err(Refusal::shape("terms must be [T, H]")) };
    let rows_ok =
        node.inputs[..3].iter().map(|t| t.sizes()).chain(node.outputs.iter().map(|t| t.sizes())).all(|s| s == x);
    if width % 128 != 0 || node.inputs[3].sizes() != [width] || !rows_ok || !(2..=3).contains(&terms) {
        return Err(Refusal::shape(format!("terms {x:?} and w [H]: H % 128 == 0, every row tensor [T, H]")));
    }
    let rows = || Access::Tiled(vec![DimMap::all(width), DimMap::tile(0, 1)]);
    Ok(Instance {
        index_space: vec![tokens],
        inputs: vec![rows(), rows(), rows(), Access::Tiled(vec![DimMap::all(width)])],
        outputs: vec![rows(), rows()],
        scalars: vec![eps, terms],
    })
}

fn instantiate(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_BF16], &[T::DATA_BF16])?;
    let eps: f32 = node.params().ok_or_else(|| Refusal::params("expected eps"))?;
    let x = node.inputs[0].sizes();
    let &[width, tokens] = x else { return Err(Refusal::shape("x must be [T, H]")) };
    if width % 128 != 0 || width > MAX_WIDTH as u64 || node.inputs[1].sizes() != [width] || node.outputs[0].sizes() != x
    {
        return Err(Refusal::shape(format!("x {x:?}, w {:?}: H % 128 == 0, H <= 4096", node.inputs[1].sizes())));
    }
    let rows = || Access::Tiled(vec![DimMap::all(width), DimMap::tile(0, 1)]);
    Ok(Instance {
        index_space: vec![tokens],
        inputs: vec![rows(), Access::Tiled(vec![DimMap::all(width)])],
        outputs: vec![rows()],
        scalars: vec![eps.to_bits()],
    })
}
