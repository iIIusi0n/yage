//! MXFP8 trunk weights: the load-time rounding the reference applies (docs/nemochonk/notes/moe_quant.md §5.2).
//!
//! The checkpoint stores these linears as BF16 `W` `[N, K]` plus an F32 power-of-two `qscale_weight` `[N, K/32]`,
//! with `W / qscale` mostly off the E4M3 grid. The reference's kernels compute with the weights rounded at load, and
//! Yage must use the same:
//!
//! ```text
//! q     = e4m3fn_rne(clamp(W / s, ±448))
//! W_eff = q · s                            (exact in BF16)
//! ```

use half::bf16;

/// `k` values per scale.
pub const BLOCK: usize = 32;
/// Largest finite E4M3FN magnitude.
pub const E4M3_MAX: f32 = 448.0;

/// A checkpoint scale that is not a positive normal power of two.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[error("qscale {0:e} is not a positive normal power of two")]
pub struct BadScale(pub f32);

/// Rounds `x` to the nearest E4M3FN value, ties to even, saturating at ±448 (the reference's clamp).
pub fn round_e4m3(x: f32) -> f32 {
    let x = x.clamp(-E4M3_MAX, E4M3_MAX);
    let magnitude = x.abs();
    // E4M3FN: 3 mantissa bits; normals from 2^-6 (quantum 2^(e-3)), subnormals in steps of 2^-9.
    let exponent = if magnitude >= 2f32.powi(-6) { ((magnitude.to_bits() >> 23) as i32) - 127 } else { -6 };
    let quantum = 2f32.powi(exponent - 3);
    // Dividing and multiplying by a power of two is exact, so the only rounding is `round_ties_even`.
    (x / quantum).round_ties_even() * quantum
}

/// The effective BF16 weights `W_eff` `[n, k]` of one MXFP8 linear.
pub fn effective_weights(w: &[bf16], qscale: &[f32], n: usize, k: usize) -> Result<Vec<bf16>, BadScale> {
    assert!(k.is_multiple_of(BLOCK) && w.len() == n * k && qscale.len() == n * k / BLOCK, "MXFP8 [{n}, {k}] sizes");
    if let Some(&bad) = qscale.iter().find(|s| !(s.is_normal() && s.to_bits() & 0x007f_ffff == 0 && **s > 0.0)) {
        return Err(BadScale(bad));
    }
    Ok(w.iter()
        .enumerate()
        .map(|(i, &v)| {
            let s = qscale[i / BLOCK];
            bf16::from_f32(round_e4m3(v.to_f32() / s) * s)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every finite non-negative E4M3FN value, in increasing order.
    fn grid() -> Vec<f32> {
        (0u32..0x7f)
            .map(|code| {
                let (e, m) = (code >> 3, code & 7);
                if e == 0 { m as f32 * 2f32.powi(-9) } else { (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7) }
            })
            .collect()
    }

    #[test]
    fn grid_values_are_fixed_points() {
        for v in grid() {
            assert_eq!(round_e4m3(v), v);
            assert_eq!(round_e4m3(-v), -v);
        }
    }

    #[test]
    fn midpoints_round_to_even_and_neighbours_to_nearest() {
        let grid = grid();
        for (i, pair) in grid.windows(2).enumerate() {
            let (lo, hi) = (pair[0], pair[1]);
            let mid = (lo + hi) / 2.0;
            // Codes alternate even/odd mantissa along the grid, so the even neighbour is the one at an even index.
            let even = if i % 2 == 0 { lo } else { hi };
            assert_eq!(round_e4m3(mid), even, "midpoint of {lo} and {hi}");
            assert_eq!(round_e4m3(f32::from_bits(mid.to_bits() - 1)), lo);
            assert_eq!(round_e4m3(f32::from_bits(mid.to_bits() + 1)), hi);
        }
    }

    #[test]
    fn saturates_at_448() {
        assert_eq!(round_e4m3(460.0), 448.0);
        assert_eq!(round_e4m3(-1e9), -448.0);
    }

    #[test]
    fn effective_weights_scale_back() {
        let s = 2f32.powi(-9);
        let w: Vec<bf16> = (0..32).map(|i| bf16::from_f32((i as f32 - 16.0) * 0.013 * s * 64.0)).collect();
        let eff = effective_weights(&w, &[s], 1, 32).unwrap();
        for (orig, e) in w.iter().zip(&eff) {
            assert_eq!(e.to_f32(), round_e4m3(orig.to_f32() / s) * s);
        }
        assert_eq!(effective_weights(&w, &[3.0], 1, 32), Err(BadScale(3.0)));
    }
}
