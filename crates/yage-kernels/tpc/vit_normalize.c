// The vision attention's output: the FP32 P @ V of each head times the reciprocal of its row's softmax sum, rounded
// once to BF16, with the heads side by side in a row (FlashAttention's final rescale).
// Tensors (TPC order): pv f32 [128, R, H]; inv_l f32 [R, H]; out bf16 [128 H, R]. Index space: [H, R].
#include "common.h"

void main(tensor pv, tensor inv_l, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int r = start[1]; r < end[1]; ++r) {
        for (int h = start[0]; h < end[0]; ++h) {
            const int5 ic = {r, h, 0, 0, 0};
            const float64 inv = v_f32_ld_g(gen_addr(ic, inv_l));
            const int5 lo = {0, r, h, 0, 0};
            const int5 hi = {64, r, h, 0, 0};
            const int5 oc = {h << 7, r, 0, 0, 0};
            v_bf16_st_tnsr(oc, out,
                           yage_f32_to_bf16_linear(v_f32_ld_tnsr_b(lo, pv) * inv, v_f32_ld_tnsr_b(hi, pv) * inv));
        }
    }
}
