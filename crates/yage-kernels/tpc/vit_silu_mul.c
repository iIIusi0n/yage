// The vision FFN's activation (vLLM SiluAndMul): out = bf16(bf16(silu(g)) * u), SiLU in FP32.
// Tensors (TPC order): g, u, out bf16 [F, T]. F % 128 == 0. Index space: [F / 128, T].
#include "common.h"
#include "silu.h"

void main(tensor g, tensor u, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int t = start[1]; t < end[1]; ++t) {
        for (int v = start[0]; v < end[0]; ++v) {
            const int5 c = {v << 7, t, 0, 0, 0};
            const float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, g));
            const float128 y = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, u));
            float128 a;
            a.v1 = yage_silu(x.v1);
            a.v2 = yage_silu(x.v2);
            a = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(a));
            a.v1 = a.v1 * y.v1;
            a.v2 = a.v2 * y.v2;
            v_bf16_st_tnsr(c, out, v_convert_f32_to_bf16_all_b(a));
        }
    }
}
