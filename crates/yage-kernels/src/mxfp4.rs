//! MXFP4 expert weights: repacking into the device layout, the TPC dequantizer, and a CPU reference.
//!
//! Checkpoint format, per expert: `weight` u8 `[N, K/2]` with two E2M1 codes per byte (low nibble = even k) and
//! `weight_scale` u8 `[N, K/32]` with e8m0 block scales (`2^(s - 127)`).
//!
//! Device layout: `packed` u8 `[E, K/2, N]` and `scales` u8 `[E, K/32, N]`, columns interleaved within each group
//! of 256 (see `tpc/mxfp4_dequant.c`). The dequantizer writes BF16 `W^T` as `[E, K, N]`, exactly the checkpoint's
//! values, except that the code for -0 becomes +0 (Gaudi2's FP8 convert drops the sign of zero); GEMMs cannot tell
//! the two apart, as accumulators start at +0.

use half::bf16;
use hpu::{DType, Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, api};

pub const GUID: &str = "yage_mxfp4_dequant";
/// Columns per TPC vector group; `N` must be a multiple.
pub const GROUP: usize = 256;
/// `k` values per e8m0 scale; `K` must be a multiple.
pub const BLOCK: usize = 32;
/// e8m0 scales the dequantizer reproduces exactly. Below 2, small codes would give BF16 subnormals, which the TPC
/// flushes to zero; above 240 the scale's BF16 exponent (`s + 14`) overflows. NemoChonk's scales lie in 74..=124.
pub const SCALES: std::ops::RangeInclusive<u8> = 2..=240;

/// A block scale outside [`SCALES`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("e8m0 scale {0} is outside the exactly supported range 2..=240")]
pub struct ScaleOutOfRange(pub u8);

pub(crate) const KERNEL: Kernel = Kernel { guid: GUID, elf: elfs::MXFP4_DEQUANT, instantiate, in_place: &[] };

const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// Remaps a checkpoint byte `[odd_nibble | even_nibble]` into a disjoint `fp8_152` pair:
/// - `odd` occupies bits `[7, 3, 2, 1]` (`0x8e`), directly representing `E2M1(odd) * 2^-14` in `fp8_152`.
/// - `even` occupies bits `[0, 4, 5, 6]` (`0x71`), whose byte bit-reversal (`brev.u8`) is `0x8e` = `E2M1(even) * 2^-14`.
const REMAP: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        let even = (b as u8) & 0x0f;
        let odd = (b as u8) >> 4;
        let odd_f8 = ((odd & 8) << 4) | ((odd & 7) << 1);
        let even_f8 = ((even & 8) << 4) | ((even & 7) << 1);
        table[b] = odd_f8 | even_f8.reverse_bits();
        b += 1;
    }
    table
};

/// Transpose the two column halves together, transforming each byte with `map`. Keeps at most 32 destination lines
/// active even when consecutive rows are a page apart (N = 4096).
fn transpose_with(src: &[u8], dst: &mut [u8], n: usize, rows: usize, map: impl Fn(u8) -> u8) {
    for g in (0..n).step_by(GROUP) {
        for r in (0..rows).step_by(32) {
            let end = rows.min(r + 32);
            for j in 0..GROUP / 2 {
                let lo = (g + j) * rows;
                let hi = lo + GROUP / 2 * rows;
                for i in r..end {
                    let at = i * n + g + 2 * j;
                    dst[at] = map(src[lo + i]);
                    dst[at + 1] = map(src[hi + i]);
                }
            }
        }
    }
}

fn transpose(src: &[u8], dst: &mut [u8], n: usize, rows: usize) {
    transpose_with(src, dst, n, rows, |b| b);
}

/// Repacks one expert from the checkpoint layout (`weight` `[n, k/2]`, `scale` `[n, k/32]`) into the device layout
/// (`packed` `[k/2, n]`, `scales` `[k/32, n]`). Panics if the slice sizes do not match `n` and `k`.
pub fn pack(
    weight: &[u8],
    scale: &[u8],
    n: usize,
    k: usize,
    packed: &mut [u8],
    scales: &mut [u8],
) -> Result<(), ScaleOutOfRange> {
    assert!(n.is_multiple_of(GROUP) && k.is_multiple_of(BLOCK), "MXFP4 [{n}, {k}] needs N % 256 == 0, K % 32 == 0");
    let (half, blocks) = (k / 2, k / BLOCK);
    assert!(weight.len() == n * half && packed.len() == n * half, "weight sizes");
    assert!(scale.len() == n * blocks && scales.len() == n * blocks, "scale sizes");
    if let Some(&bad) = scale.iter().find(|s| !SCALES.contains(s)) {
        return Err(ScaleOutOfRange(bad));
    }
    transpose_with(weight, packed, n, half, |b| REMAP[b as usize]);
    transpose(scale, scales, n, blocks);
    Ok(())
}

/// `2^(s - 127)` as f32 (`s` = 255, NaN in e8m0, does not occur in checkpoints).
fn e8m0(s: u8) -> f32 {
    if s == 0 { f32::from_bits(0x0040_0000) } else { f32::from_bits(u32::from(s) << 23) }
}

/// CPU reference: checkpoint layout in, `W` `[n, k]` out.
pub fn dequant_reference(weight: &[u8], scale: &[u8], n: usize, k: usize) -> Vec<bf16> {
    let mut out = Vec::with_capacity(n * k);
    for row in 0..n {
        for col in 0..k {
            let byte = weight[row * k / 2 + col / 2];
            let code = if col % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            out.push(bf16::from_f32(E2M1[code as usize] * e8m0(scale[row * (k / BLOCK) + col / BLOCK])));
        }
    }
    out
}

/// Adds the dequantizer to `graph`: `packed` u8 `[E, K/2, N]` and `scales` u8 `[E, K/32, N]` (device layout) into
/// `out` bf16 `[E, K, N]`.
pub fn dequant(graph: &mut Graph, packed: TensorId, scales: TensorId, out: TensorId) -> hpu::Result<()> {
    let (p, s, o) = (graph.spec(packed), graph.spec(scales), graph.spec(out));
    let ok = match p.shape[..] {
        [e, half, n] => {
            let k = 2 * half;
            n % GROUP as u64 == 0
                && k % BLOCK as u64 == 0
                && (p.dtype, s.dtype, o.dtype) == (DType::U8, DType::U8, DType::BF16)
                && s.shape == [e, k / BLOCK as u64, n]
                && o.shape == [e, k, n]
        }
        _ => false,
    };
    if !ok {
        return Err(hpu::Error::Invalid(format!(
            "{GUID}: packed u8 [E, K/2, N] {:?}, scales u8 [E, K/32, N] {:?}, out bf16 [E, K, N] {:?} \
             (N % 256 == 0, K % 32 == 0)",
            p.shape, s.shape, o.shape
        )));
    }
    graph.node(GUID, &[packed, scales], &[out], &[])
}

fn instantiate(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_U8, T::DATA_U8], &[T::DATA_BF16])?;
    let (w, s, o) = (node.inputs[0].sizes(), node.inputs[1].sizes(), node.outputs[0].sizes());
    let &[n, half, e] = w else { return Err(Refusal::shape(format!("packed has sizes {w:?}, expected [N, K/2, E]"))) };
    let k = 2 * half;
    if n % GROUP as u64 != 0 || k % BLOCK as u64 != 0 || s != [n, k / BLOCK as u64, e] || o != [n, k, e] {
        return Err(Refusal::shape(format!(
            "sizes {w:?}, {s:?} -> {o:?} (TPC order) are not [N, K/2, E], [N, K/32, E] -> [N, K, E]"
        )));
    }
    let tiles =
        |k_step| Access::Tiled(vec![DimMap::tile(0, GROUP as u64), DimMap::tile(1, k_step), DimMap::tile(2, 1)]);
    Ok(Instance {
        index_space: vec![n / GROUP as u64, k / BLOCK as u64, e],
        inputs: vec![tiles(BLOCK as u64 / 2), tiles(1)],
        outputs: vec![tiles(BLOCK as u64)],
        scalars: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_interleaves_columns_in_every_group() {
        for rows in [1, 24, 32, 384, 2048] {
            let n = 2 * GROUP;
            let input: Vec<_> = (0..n * rows).map(|i| ((i / rows) * 3 + i % rows) as u8).collect();
            let mut output = vec![0; input.len()];
            transpose(&input, &mut output, n, rows);
            for (r, row) in output.chunks(n).enumerate() {
                for (j, &x) in row.iter().enumerate() {
                    let col = j / GROUP * GROUP + j % GROUP / 2 + GROUP / 2 * (j % 2);
                    assert_eq!(x, input[col * rows + r]);
                }
            }
        }
    }
}
