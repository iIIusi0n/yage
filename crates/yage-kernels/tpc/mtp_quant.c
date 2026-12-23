// One positive scale per draft row, shared by all logits. The greedy id needs no rescaling.
// Interleave the two BF16 halves of each 256 columns, just as the loader packs the draft head.
#include "fp8.h"

void main(tensor x, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int width = get_dim_size(x, 0);
    for (int t = start[0]; t < end[0]; ++t) {
        float128 peak = {0};
        for (int i = 0; i < width; i += 128) {
            const int5 c = {i, t, 0, 0, 0};
            const float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            peak.v1 = v_f32_max_b(peak.v1, v_f32_abs_b(a.v1));
            peak.v2 = v_f32_max_b(peak.v2, v_f32_abs_b(a.v2));
        }
        const float64 inv = yage_fp8_143_group_scale(peak).inv;
        for (int i = 0; i < width; i += 256) {
            bfloat128_pair_t pair;
            const int5 lo = {i, t, 0, 0, 0};
            const int5 hi = {i + 128, t, 0, 0, 0};
            float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(lo, x));
            float128 b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hi, x));
            a.v1 *= inv;
            a.v2 *= inv;
            b.v1 *= inv;
            b.v2 *= inv;
            pair.v1 = v_convert_f32_to_bf16_all_b(a);
            pair.v2 = v_convert_f32_to_bf16_all_b(b);
            v_f8_st_tnsr(lo, out, v_convert_bf16_to_f8_all_b(pair));
        }
    }
}
