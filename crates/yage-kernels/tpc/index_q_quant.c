// Quantizes indexer queries qi BF16 [4*128, T] to Gaudi2 native fp8_143 [128, 4*T] (device byte order) and folds
// each query head's power-of-two scale into the effective head weight w_eff f32 [4, T]: w_eff[h, t] = (w[h, t] * c) * s_q.
// Index space: [T].
#include "fp8.h"

void main(tensor qi, tensor w, tensor iq_f8, tensor w_eff, float c, int w_col)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int heads = get_dim_size(w_eff, 0);

    for (int t = start[0]; t < end[0]; ++t) {
        for (int h = 0; h < heads; ++h) {
            const int5 qc = {h << 7, t, 0, 0, 0};
            const float128 v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, qi));
            const yage_fp8_scale s = yage_fp8_143_group_scale(v);
            float128 q;
            q.v1 = v_f32_min_b(v_f32_max_b(v.v1 * s.inv, -YAGE_FP8_143_MAX), YAGE_FP8_143_MAX);
            q.v2 = v_f32_min_b(v_f32_max_b(v.v2 * s.inv, -YAGE_FP8_143_MAX), YAGE_FP8_143_MAX);
            const bfloat128 qb = v_convert_f32_to_bf16_all_b(q);
            bfloat128_pair_t pair;
            pair.v1 = qb;
            pair.v2 = yage_bf16_upper_half(qb);
            const minifloat256 q8 = v_convert_bf16_to_f8_all_b(pair);
            const int5 oc = {0, t * heads + h, 0, 0, 0};
            v_f8_st_tnsr_partial(oc, iq_f8, q8, 127, 0);

            const int5 wc = {w_col + h, t, 0, 0, 0};
            const int5 ec = {h, t, 0, 0, 0};
            const float wh = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, w));
            v_f32_st_tnsr_partial(ec, w_eff, s.scale * (wh * c), 0, 0);
        }
    }
}
