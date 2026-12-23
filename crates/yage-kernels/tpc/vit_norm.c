// The vision encoder's RMSNorm, with two BF16 roundings (vLLM's native rms_norm run eagerly on the Pixtral tower):
//   out = bf16(bf16(x * rsqrt(sum(x^2) / H + eps)) * w), in FP32.
// Tensors (TPC order): x bf16 [H, T]; w bf16 [H]; out bf16 [H, T]. H % 128 == 0, H <= 4096. Scalar: eps.
// Index space: [T].
#include "common.h"

#define MAX_TILES 32

void main(tensor x, tensor w, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int hidden = get_dim_size(x, 0);
    const int tiles = hidden >> 7;
    const float inv_hidden = 1.0f / (float)hidden;
    bfloat128 rows[MAX_TILES];

    for (int t = start[0]; t < end[0]; ++t) {
        float128 squares = {0};
        for (int v = 0; v < tiles; ++v) {
            const int5 c = {v << 7, t, 0, 0, 0};
            const bfloat128 r = v_bf16_ld_tnsr_b(c, x);
            rows[v] = r;
            squares = v_bf16_mac_acc32_b(r, r, squares, (e_no_negation) << 1);
        }
        const float64 variance = yage_div(yage_lane_sum(squares.v1 + squares.v2), (float)hidden, inv_hidden);
        const float64 rstd = yage_rsqrt(variance + eps);
        for (int v = 0; v < tiles; ++v) {
            const int5 wc = {v << 7, 0, 0, 0, 0};
            const int5 c = {v << 7, t, 0, 0, 0};
            const float128 g = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
            float128 y = v_convert_bf16_to_f32_all_b(rows[v]);
            y.v1 = y.v1 * rstd;
            y.v2 = y.v2 * rstd;
            y = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(y));
            y.v1 = y.v1 * g.v1;
            y.v2 = y.v2 * g.v2;
            v_bf16_st_tnsr(c, out, v_convert_f32_to_bf16_all_b(y));
        }
    }
}
