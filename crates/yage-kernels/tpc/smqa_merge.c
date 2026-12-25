// The merge of smqa_attend.c's slices (sparse_mqa_triton.py _sparse_mqa_merge_kernel, sparse_mqa.md §5.4), per
// token and head in slice order, with natural exponentials:
//   M' = max(M, lse_s);  a = e^(M - M');  w = e^(lse_s - M');  acc = acc * a + w * o_s;  z = z * a + w
// (M' = -inf counting as 0 in the exponents), then out = bf16(acc / z), 0 where z == 0.
// Tensors (TPC order): partial f32 [320, SPLITS, 16, T] (smqa_attend.c); out bf16 [16 * 256, T]. Index space: [T, 16].
#include "common.h"

#define DIM 256
#define SPLITS 16

void main(tensor partial, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float neg_inf = -as_float(0x7f800000);

    for (int t = start[0]; t < end[0]; ++t) {
        for (int h = start[1]; h < end[1]; ++h) {
            float64 e_max = neg_inf;
            float64 e_sum = 0.0f;
            float64 acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < SPLITS; ++s) {
                int5 pc = {256, s, h, t, 0};
                const float64 lse = v_f32_ld_tnsr_b(pc, partial);
                const float64 n_max = v_f32_max_b(lse, e_max);
                const float64 safe = v_f32_sel_eq_f32_b(n_max, neg_inf, 0.0f, n_max);
                const float64 old = v_f32_sel_eq_f32_b(e_max, neg_inf, 0.0f, yage_exp(e_max - safe));
                const float64 w = v_f32_sel_eq_f32_b(lse, neg_inf, 0.0f, yage_exp(lse - safe));
                for (int j = 0; j < 4; ++j) {
                    pc[0] = 64 * j;
                    acc[j] = v_f32_mac_b(w, v_f32_ld_tnsr_b(pc, partial), acc[j] * old);
                }
                e_sum = v_f32_mac_b(e_sum, old, w);
                e_max = n_max;
            }
            const float64 safe_sum = v_f32_sel_grt_f32_b(e_sum, 0.0f, e_sum, 1.0f);
            const float64 inv = v_f32_sel_grt_f32_b(e_sum, 0.0f, v_div_f32((float64)1.0f, safe_sum), 0.0f);
            const float64 q0 = acc[0] * inv;
            const float64 q1 = acc[1] * inv;
            const float64 q2 = acc[2] * inv;
            const float64 q3 = acc[3] * inv;
            float128 lo;
            float128 hi;
            lo.v1 = v_f32_mac_b(v_f32_mac_b(-q0, safe_sum, acc[0]), inv, q0);
            lo.v2 = v_f32_mac_b(v_f32_mac_b(-q1, safe_sum, acc[1]), inv, q1);
            hi.v1 = v_f32_mac_b(v_f32_mac_b(-q2, safe_sum, acc[2]), inv, q2);
            hi.v2 = v_f32_mac_b(v_f32_mac_b(-q3, safe_sum, acc[3]), inv, q3);
            const int5 oc = {h * DIM, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(lo));
            const int5 oc_hi = {h * DIM + 128, t, 0, 0, 0};
            v_bf16_st_tnsr(oc_hi, out, v_convert_f32_to_bf16_all_b(hi));
        }
    }
}
