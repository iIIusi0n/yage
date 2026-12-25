// LayerNorm with weight and bias, two-pass biased variance, one BF16 rounding (F.layer_norm in FP32):
//   mean = sum(x) / H;  var = sum((x - mean)^2) / H;  out = bf16((x - mean) * rsqrt(var + eps) * w + b)
// Tensors (TPC order): x bf16 [H, T]; w, b bf16 [H]; out bf16 [H, T]. H % 128 == 0, H <= 4096. Scalar: eps.
// Index space: [T].
#include "common.h"

#define MAX_TILES 32

void main(tensor x, tensor w, tensor b, tensor out, float eps, int col_offset)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int hidden = get_dim_size(out, 0);
    const int tiles = hidden >> 7;
    const float inv_hidden = 1.0f / (float)hidden;
    float128 rows[MAX_TILES];

    for (int t = start[0]; t < end[0]; ++t) {
        float64 sum = 0.0f;
        for (int v = 0; v < tiles; ++v) {
            const int5 c = {col_offset + (v << 7), t, 0, 0, 0};
            const float128 r = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            rows[v] = r;
            sum = sum + (r.v1 + r.v2);
        }
        const float64 mean = yage_div(yage_lane_sum(sum), (float)hidden, inv_hidden);
        float64 squares = 0.0f;
        for (int v = 0; v < tiles; ++v) {
            const float64 d1 = rows[v].v1 - mean;
            const float64 d2 = rows[v].v2 - mean;
            squares = v_f32_mac_b(d1, d1, squares);
            squares = v_f32_mac_b(d2, d2, squares);
        }
        const float64 variance = yage_div(yage_lane_sum(squares), (float)hidden, inv_hidden);
        const float64 rstd = yage_rsqrt(variance + eps);
        for (int v = 0; v < tiles; ++v) {
            const int5 wc = {v << 7, 0, 0, 0, 0};
            const int5 c = {v << 7, t, 0, 0, 0};
            const float128 g = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
            const float128 bias = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, b));
            float128 y;
            y.v1 = ((rows[v].v1 - mean) * rstd) * g.v1 + bias.v1;
            y.v2 = ((rows[v].v2 - mean) * rstd) * g.v2 + bias.v2;
            v_bf16_st_tnsr(c, out, v_convert_f32_to_bf16_all_b(y));
        }
    }
}
