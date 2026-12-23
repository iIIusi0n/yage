// Normalize the FP32 P @ V before rounding once to BF16. Index space [heads, tokens].
#include "common.h"

void main(tensor pv, tensor inv_l, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int t = start[1]; t < end[1]; ++t) {
        for (int h = start[0]; h < end[0]; ++h) {
            const int5 ic = {h, t, 0, 0, 0};
            const float64 inv = v_f32_ld_g(gen_addr(ic, inv_l));
            for (int i = 0; i < 256; i += 128) {
                const int5 lo = {i, h, t, 0, 0};
                const int5 hi = {i + 64, h, t, 0, 0};
                const int5 oc = {256 * h + i, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, yage_f32_to_bf16_linear(v_f32_ld_tnsr_b(lo, pv) * inv,
                                                                  v_f32_ld_tnsr_b(hi, pv) * inv));
            }
        }
    }
}
