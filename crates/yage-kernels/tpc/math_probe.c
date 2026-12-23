// Accuracy probe of TPC math functions (src/probe.rs): out[f, i] = function f applied to x[i].
// Tensors: x f32 [N], out f32 [N, FUNCTIONS] (TPC order). Index space: [N / 64].
#include "common.h"
#include "silu.h"

void main(tensor x, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int i = start[0]; i < end[0]; ++i) {
        int5 c = {i << 6, 0, 0, 0, 0};
        const float64 v = v_f32_ld_tnsr_b(c, x);
        const float64 results[] = {
            v_exp_cephes_f32(v),
            v_exp_f32(v),
            v_expm1_f32(v),
            v_tanh_f32(v),
            yage_sigmoid(v),
            v_log_f32(v),
            yage_log1p(v),
            yage_softplus(v),
            v_reciprocal_f32(v),
            v_div_f32(v, (float64)3.0f),
            yage_rsqrt(v),
            v_sqrt_f32(v),
            v_pow2_f32(v),
            yage_exp2(v),
            v_div_f32(v, 1.0f + yage_exp(-v)),
            yage_silu(v),
            yage_gdp_sigmoid(v),
        };
#pragma unroll
        for (int f = 0; f < sizeof(results) / sizeof(results[0]); ++f) {
            c[1] = f;
            v_f32_st_tnsr(c, out, results[f]);
        }
    }
}
