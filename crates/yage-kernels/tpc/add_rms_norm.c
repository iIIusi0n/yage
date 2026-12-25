// Residual add and RMSNorm in FP32: x = (a + b) [+ c];  sum = bf16(x);  out = bf16(x * rsqrt(sum(x^2) / H + eps) * w).
// The norm sees the unrounded sum; only the residual handed on is rounded.
// Tensors (TPC order): a, b, c bf16 [H, T] (c read when terms == 3); w bf16 [H]; sum, out bf16 [H, T]. H % 128 == 0.
// Scalars: eps, terms. Index space: [T].
#include "common.h"

static inline float128 load_row(tensor t, int5 c)
{
    return v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, t));
}

static inline float128 summed(tensor a, tensor b, tensor c, int5 rc, int terms)
{
    const float128 x = load_row(a, rc);
    const float128 y = load_row(b, rc);
    float128 s;
    s.v1 = x.v1 + y.v1;
    s.v2 = x.v2 + y.v2;
    if (terms == 3) {
        const float128 z = load_row(c, rc);
        s.v1 = s.v1 + z.v1;
        s.v2 = s.v2 + z.v2;
    }
    return s;
}

#define MAX_TILES 32

__local__ float128 cached[MAX_TILES];

void main(tensor a, tensor b, tensor c, tensor w, tensor sum, tensor out, float eps, int terms)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int hidden = get_dim_size(a, 0);
    const int tiles = hidden >> 7;
    const float inv_hidden = 1.0f / (float)hidden;

    for (int t = start[0]; t < end[0]; ++t) {
        float64 squares0 = 0.0f, squares1 = 0.0f;
        for (int v = 0; v < tiles; ++v) {
            const int5 rc = {v << 7, t, 0, 0, 0};
            const float128 x = summed(a, b, c, rc, terms);
            if (tiles <= MAX_TILES) {
                cached[v] = x;
            }
            v_bf16_st_tnsr(rc, sum, v_convert_f32_to_bf16_all_b(x));
            squares0 = v_f32_mac_b(x.v1, x.v1, squares0);
            squares1 = v_f32_mac_b(x.v2, x.v2, squares1);
        }
        const float64 variance = yage_div(yage_lane_sum(squares0 + squares1), (float)hidden, inv_hidden);
        const float64 rstd = yage_rsqrt(variance + eps);
        for (int v = 0; v < tiles; ++v) {
            const int5 rc = {v << 7, t, 0, 0, 0};
            const int5 wc = {v << 7, 0, 0, 0, 0};
            const float128 g = load_row(w, wc);
            float128 y = tiles <= MAX_TILES ? cached[v] : summed(a, b, c, rc, terms);
            y.v1 = (y.v1 * rstd) * g.v1;
            y.v2 = (y.v2 * rstd) * g.v2;
            v_bf16_st_tnsr(rc, out, v_convert_f32_to_bf16_all_b(y));
        }
    }
}
