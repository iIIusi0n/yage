// Compact rolled per-row x per-channel rescaling for decode shapes (T <= 16), keeping .text minimal (~1.2 KB)
// so cold instruction-cache fetch never outweighs the few tiles per TPC.
// Tensors (TPC order): c f32 [N, T]; s_a f32 [T]; s_b f32 [N]; out bf16 [N, T]. Index space: [N / 128, T].
#include "common.h"

void main(tensor c, tensor s_a, tensor s_b, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int t = start[1]; t < end[1]; ++t) {
        const float64 sa = v_f32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, s_a));
        for (int g = start[0]; g < end[0]; ++g) {
            const int col = g << 7;
            const float64 c0 = v_f32_ld_tnsr_b((int5){col, t, 0, 0, 0}, c);
            const float64 c1 = v_f32_ld_tnsr_b((int5){col + 64, t, 0, 0, 0}, c);
            const float64 sb0 = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, s_b);
            const float64 sb1 = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, s_b);
            const float64 y0 = (c0 * sa) * sb0;
            const float64 y1 = (c1 * sa) * sb1;
            v_bf16_st_tnsr((int5){col, t, 0, 0, 0}, out, yage_f32_to_bf16_linear(y0, y1));
        }
    }
}
