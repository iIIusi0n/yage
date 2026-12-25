// Per-row continuous native fp8_143 activation quantization in device byte order along K:
//   scale[t] = max_k(|x[t, k]|) / 240;  out[t, :] = fp8_143(clamp(x[t, :] * (240 / amax), +-240))
// Pairs of 128-element chunks interleave into 256-byte device order, matching per-channel FP8 weights so the MME
// dot product over K is invariant. Up to 96 tiles (K <= 12288, 24 KiB VLM) read x once from HBM.
// Tensors (TPC order): x bf16 [K, T]; out fp8_143 [K, T]; scale f32 [T]. Index space: [T].
#include "fp8.h"

#define MAX_TILES 96

__local__ bfloat128 x_vlm[MAX_TILES];

void main(tensor x, tensor out, tensor scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int width = get_dim_size(x, 0);
    const int tiles = width >> 7;
    const float inv_240 = 1.0f / 240.0f;

    for (int t = start[0]; t < end[0]; ++t) {
        bfloat128 peak_bf = 0;
        for (int v = 0; v < tiles; ++v) {
            const int5 c = {v << 7, t, 0, 0, 0};
            const bfloat128 row = v_bf16_ld_tnsr_b(c, x);
            if (tiles <= MAX_TILES) {
                x_vlm[v] = row;
            }
            peak_bf = v_bf16_max_b(peak_bf, v_bf16_abs_b(row));
        }
        const float128 pf = v_convert_bf16_to_f32_all_b(peak_bf);
        const float64 amax = yage_lane_max(v_f32_max_b(pf.v1, pf.v2));
        const float64 row_scale = amax * inv_240;
        const float64 safe = v_f32_sel_grt_f32_b(amax, 0.0f, amax, 1.0f);
        const float64 inv = v_f32_sel_grt_f32_b(amax, 0.0f, v_div_f32((float64)YAGE_FP8_143_MAX, safe), 0.0f);
        v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, scale, row_scale, 0, 0);

        for (int v = 0; v < tiles; v += 2) {
            const int5 lo = {v << 7, t, 0, 0, 0};
            const int5 hi = {(v + 1) << 7, t, 0, 0, 0};
            float128 a = v_convert_bf16_to_f32_all_b(tiles <= MAX_TILES ? x_vlm[v] : v_bf16_ld_tnsr_b(lo, x));
            float128 b = v_convert_bf16_to_f32_all_b(tiles <= MAX_TILES ? x_vlm[v + 1] : v_bf16_ld_tnsr_b(hi, x));
            a.v1 = v_f32_min_b(v_f32_max_b(a.v1 * inv, -YAGE_FP8_143_MAX), YAGE_FP8_143_MAX);
            a.v2 = v_f32_min_b(v_f32_max_b(a.v2 * inv, -YAGE_FP8_143_MAX), YAGE_FP8_143_MAX);
            b.v1 = v_f32_min_b(v_f32_max_b(b.v1 * inv, -YAGE_FP8_143_MAX), YAGE_FP8_143_MAX);
            b.v2 = v_f32_min_b(v_f32_max_b(b.v2 * inv, -YAGE_FP8_143_MAX), YAGE_FP8_143_MAX);
            bfloat128_pair_t pair;
            pair.v1 = v_convert_f32_to_bf16_all_b(a);
            pair.v2 = v_convert_f32_to_bf16_all_b(b);
            v_f8_st_tnsr(lo, out, v_convert_bf16_to_f8_all_b(pair));
        }
    }
}
