//! OCP e4m3fn and Gaudi2 native fp8_143 cache kernels (`tpc/fp8_*.c`) and CPU quantization references.

use half::bf16;
use hpu::{Graph, TensorId};

use super::{E4M3_MAX, FP8_143_MAX, GROUP, PAGE_ROWS, seqs_access};
use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, TPCS, api, expect_sizes as expect};

pub const FP8_ROWS: &str = "yage_fp8_rows";
pub const FP8_STORE: &str = "yage_fp8_store";
/// Tokens from which a step is a prompt's, whose per-token kernels run as work lists.
const WORK_LIST_TOKENS: u64 = 64;
pub const FP8_LOAD: &str = "yage_fp8_load";

pub(crate) const KERNELS: [Kernel; 3] = [
    Kernel { guid: FP8_ROWS, elf: elfs::FP8_ROWS, instantiate: instantiate_fp8_rows, in_place: &[] },
    Kernel { guid: FP8_STORE, elf: elfs::FP8_STORE, instantiate: instantiate_fp8_store, in_place: &[(0, 2), (1, 3)] },
    Kernel { guid: FP8_LOAD, elf: elfs::FP8_LOAD, instantiate: instantiate_fp8_load, in_place: &[] },
];

/// e4m3 quantize-dequantize of `x` bf16 `[T, C]` per group of 128 into `out` bf16 `[T, C]`.
pub fn fp8_rows(graph: &mut Graph, x: TensorId, out: TensorId) -> hpu::Result<()> {
    graph.node(FP8_ROWS, &[x], &[out], &[])
}

/// An e4m3 cache: `values` u8 `[L, C]` (e4m3fn bytes in device order) and `scales` f32 `[L, C / 128]`. `C` is 128
/// or a multiple of 256.
#[derive(Clone, Copy, Debug)]
pub struct Fp8Cache {
    pub values: TensorId,
    pub scales: TensorId,
}

/// Quantizes `x` bf16 `[T, C]` into `cache` (external tensors), in place, each token at its sequence's base row plus
/// its position (`seqs`, see [`super::seqs_row`]), and returns the updated cache ([`Graph::updated`], named
/// `<cache tensor>.stored`): read that one afterwards. The other rows keep their contents.
pub fn fp8_store(graph: &mut Graph, x: TensorId, seqs: TensorId, cache: Fp8Cache) -> hpu::Result<Fp8Cache> {
    let mut stored = |t: TensorId| {
        let name = format!("{}.stored", graph.spec(t).name);
        graph.updated(t, &name)
    };
    let new = Fp8Cache { values: stored(cache.values)?, scales: stored(cache.scales)? };
    graph.node(FP8_STORE, &[x, seqs, cache.values, cache.scales], &[new.values, new.scales], &[])?;
    Ok(new)
}

/// Dequantizes the rows of each sequence's first `R` positions in `cache` into `out` bf16 `[B, R, C]` (exact).
pub fn fp8_load(graph: &mut Graph, cache: Fp8Cache, seqs: TensorId, out: TensorId) -> hpu::Result<()> {
    graph.node(FP8_LOAD, &[cache.values, cache.scales, seqs], &[out], &[])
}

/// The element of a cache row of `width` values that byte `j` holds in device order: within each chunk of 256 (the
/// whole row if narrower), even bytes hold the chunk's first half in order and odd bytes its second half.
pub fn cache_element_at(j: usize, width: usize) -> usize {
    let chunk = width.min(2 * GROUP);
    let (base, k) = (j / chunk * chunk, j % chunk);
    base + k / 2 + chunk / 2 * (k % 2)
}

/// A row of bytes in element order (Hopper's) rearranged into device order.
pub fn to_device_order(row: &[u8]) -> Vec<u8> {
    (0..row.len()).map(|j| row[cache_element_at(j, row.len())]).collect()
}

/// `x` rounded to OCP e4m3fn (RNE, saturating at ±448), returned as f32.
pub fn e4m3(x: f32) -> f32 {
    let y = x.clamp(-E4M3_MAX, E4M3_MAX);
    if y == 0.0 || y.is_nan() {
        return y;
    }
    // Quantum: 2^(e - 3) for |y| in [2^e, 2^(e+1)), e >= -6; 2^-9 below 2^-6 (subnormals).
    let e = (y.abs().log2().floor() as i32).max(-6);
    let quantum = 2f64.powi(e - 3);
    ((f64::from(y) / quantum).round_ties_even() * quantum) as f32
}

/// The power-of-two scale of a group with absolute maximum `amax`: `pow2_ceil(amax / 448)`, 0 for 0.
pub fn pow2_scale(amax: f32) -> f32 {
    let s = amax / E4M3_MAX;
    f32::from_bits((s.to_bits() + 0x7f_ffff) & 0x7f80_0000)
}

/// The power-of-two scale for Gaudi2 native fp8_143 (max 240): `pow2_ceil(amax * (1/240)_up)`, 0 for 0.
pub fn fp8_143_scale(amax: f32) -> f32 {
    let s = amax * 0.004_166_667_f32;
    f32::from_bits((s.to_bits() + 0x7f_ffff) & 0x7f80_0000)
}

/// `x` rounded to Gaudi2 fp8_143 (RNE, saturating at ±240), returned as f32.
pub fn fp8_143(x: f32) -> f32 {
    e4m3(x.clamp(-FP8_143_MAX, FP8_143_MAX))
}

/// CPU reference of `fp8_143` quantization of one 128-element group (index keys or queries):
/// returns `(dequantized f32 values, pow2 scale)`.
pub fn fp8_143_group_reference(group: &[bf16]) -> (Vec<f32>, f32) {
    let amax = group.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
    let scale = fp8_143_scale(amax);
    let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    let vals = group.iter().map(|v| fp8_143(v.to_f32() * inv) * scale).collect();
    (vals, scale)
}

/// The e4m3fn byte of `x`, which must be an e4m3 value (an output of [`e4m3`]); -0 gives 0x80.
pub fn e4m3_byte(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let a = x.abs();
    if a < 2f32.powi(-6) {
        return sign | (a * 512.0) as u8;
    }
    let exponent = a.log2().floor() as i32;
    let mantissa = ((a / 2f32.powi(exponent) - 1.0) * 8.0) as u8;
    sign | (((exponent + 7) as u8) << 3) | mantissa
}

/// The value of an e4m3fn byte (0x7f and 0xff are NaN).
pub fn e4m3_value(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let (exponent, mantissa) = (i32::from((byte >> 3) & 15), f32::from(byte & 7));
    if byte & 0x7f == 0x7f {
        return f32::NAN;
    }
    sign * if exponent == 0 { mantissa * 2f32.powi(-9) } else { (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7) }
}

/// CPU reference of [`fp8_store`] for one row: Gaudi2 native fp8_143 bytes (max 240, -0 flushed to 0x00) in element
/// order (see [`to_device_order`]) and power-of-two group scales.
pub fn fp8_store_reference(x: &[bf16]) -> (Vec<u8>, Vec<f32>) {
    let (mut bytes, mut scales) = (Vec::with_capacity(x.len()), Vec::new());
    for group in x.chunks(GROUP) {
        let amax = group.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
        let scale = fp8_143_scale(amax);
        let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        bytes.extend(group.iter().map(|v| e4m3_byte(fp8_143(v.to_f32() * inv))));
        scales.push(scale);
    }
    (bytes, scales)
}

pub fn fp8_row_reference(x: &[bf16]) -> Vec<bf16> {
    x.chunks(GROUP)
        .flat_map(|group| {
            let amax = group.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            let scale = fp8_143_scale(amax);
            let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            group.iter().map(move |v| bf16::from_f32(fp8_143(v.to_f32() * inv) * scale))
        })
        .collect()
}

fn cache_width(width: u64) -> bool {
    width == GROUP as u64 || (width > 0 && width.is_multiple_of(2 * GROUP as u64))
}

fn instantiate_fp8_rows(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16], &[T::DATA_BF16])?;
    let x = node.inputs[0].sizes();
    let &[width, tokens] = x else { return Err(Refusal::shape("x must be [T, C]")) };
    if width % GROUP as u64 != 0 {
        return Err(Refusal::shape(format!("x [T {tokens}, C {width}]: C % 128 == 0")));
    }
    expect("out", node.outputs[0].sizes(), x)?;
    let rows = || Access::Tiled(vec![DimMap::tile(0, GROUP as u64), DimMap::tile(1, 1)]);
    Ok(Instance {
        index_space: vec![width / GROUP as u64, tokens],
        inputs: vec![rows()],
        outputs: vec![rows()],
        scalars: Vec::new(),
    })
}

fn instantiate_fp8_store(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_BF16, T::DATA_I32, T::DATA_U8, T::DATA_F32], &[T::DATA_U8, T::DATA_F32])?;
    let &[width, tokens] = node.inputs[0].sizes() else { return Err(Refusal::shape("x must be [T, C]")) };
    for i in 0..2 {
        if node.inputs[2 + i].sizes() != node.outputs[i].sizes() {
            return Err(Refusal::shape("the updated cache must match the cache"));
        }
    }
    let &[out_width, rows] = node.outputs[0].sizes() else { return Err(Refusal::shape("values must be [L, C]")) };
    let groups = out_width / GROUP as u64;
    if !cache_width(out_width) || width < out_width {
        return Err(Refusal::shape(format!(
            "x [T {tokens}, C {width}], values [{rows}, {out_width}]: C_out = 128 or 256n <= C_in"
        )));
    }
    expect("scales", node.outputs[1].sizes(), &[groups, rows])?;
    let seqs = seqs_access(node.inputs[1].sizes(), tokens)?;
    // A prompt's tokens are a work list: the compiler runs the split below on two TPCs.
    if tokens >= WORK_LIST_TOKENS {
        return Ok(Instance {
            index_space: vec![TPCS],
            inputs: vec![Access::Whole; 4],
            outputs: vec![Access::Whole; 2],
            scalars: vec![TPCS as u32],
        });
    }
    // Members split tokens; along a row they take 256-value chunks, declared as whole rows (as in the loader). The
    // cache inputs are not read: they are the memory the outputs update.
    Ok(Instance {
        index_space: vec![out_width.div_ceil(2 * GROUP as u64), tokens],
        inputs: vec![
            Access::Tiled(vec![DimMap::all(width), DimMap::tile(1, 1)]),
            seqs,
            Access::Tiled(vec![DimMap::all(out_width), DimMap::all(rows)]),
            Access::Tiled(vec![DimMap::all(groups), DimMap::all(rows)]),
        ],
        outputs: vec![
            Access::Tiled(vec![DimMap::all(out_width), DimMap::all(rows)]),
            Access::Tiled(vec![DimMap::all(groups), DimMap::all(rows)]),
        ],
        scalars: vec![0],
    })
}

fn instantiate_fp8_load(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_U8, T::DATA_F32, T::DATA_I32], &[T::DATA_BF16])?;
    let &[width, rows] = node.inputs[0].sizes() else { return Err(Refusal::shape("values must be [L, C]")) };
    let &[out_width, out_rows, sequences] = node.outputs[0].sizes() else {
        return Err(Refusal::shape("out must be [B, R, C]"));
    };
    let groups = width / GROUP as u64;
    if !cache_width(width) || out_width != width || out_rows > rows {
        return Err(Refusal::shape(format!(
            "values [{rows}, {width}], out [{sequences}, {out_rows}, {out_width}]: C = 128 or 256n"
        )));
    }
    expect("scales", node.inputs[1].sizes(), &[groups, rows])?;
    let seqs = seqs_access(node.inputs[2].sizes(), sequences)?;
    let pages = node.inputs[2].sizes()[0] - 1;
    if node.inputs[2].sizes()[1] != sequences || pages * (PAGE_ROWS as u64) < out_rows {
        return Err(Refusal::shape(format!("seqs {:?} for {sequences} x {out_rows} rows", node.inputs[2].sizes())));
    }
    // Members split the positions of each sequence, whose rows `seqs` gives: the cache is declared whole.
    // Along a row they take 256-value chunks, declared as whole rows (a 128-wide row is half one).
    Ok(Instance {
        index_space: vec![width.div_ceil(2 * GROUP as u64), out_rows, sequences],
        inputs: vec![
            Access::Tiled(vec![DimMap::all(width), DimMap::all(rows)]),
            Access::Tiled(vec![DimMap::all(groups), DimMap::all(rows)]),
            seqs,
        ],
        outputs: vec![Access::Tiled(vec![DimMap::all(width), DimMap::tile(1, 1), DimMap::tile(2, 1)])],
        scalars: Vec::new(),
    })
}
