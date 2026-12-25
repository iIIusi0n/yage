// Per-row x per-channel rescaling of an FP8 MME GEMM's FP32 accumulator into linear BF16:
//   out[t, n] = bf16((c[t, n] * s_a[t]) * s_b[n]).
// Loops g outer (hoisting sb0/sb1 across all T rows to avoid s_b L0D thrashing) and 2-way unrolls over t (or g when
// T == 1) to hide VPU conversion latency. Used for prefill (T > 16); decode uses fp8_rescale_bf16_small.c.
// Tensors (TPC order): c f32 [N, T]; s_a f32 [T]; s_b f32 [N]; out bf16 [N, T]. Index space: [N / 128, T].
#include "common.h"

void main(tensor c, tensor s_a, tensor s_b, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int g0 = start[0], g1 = end[0];
    const int t0 = start[1], t1 = end[1];

    if (t1 - t0 == 1) {
        const float64 sa = v_f32_ld_g(gen_addr((int5){t0, 0, 0, 0, 0}, s_a));
        int g = g0;
        for (; g + 1 < g1; g += 2) {
            const int colA = g << 7;
            const int colB = (g + 1) << 7;
            const float64 cA0 = v_f32_ld_tnsr_b((int5){colA, t0, 0, 0, 0}, c);
            const float64 cA1 = v_f32_ld_tnsr_b((int5){colA + 64, t0, 0, 0, 0}, c);
            const float64 cB0 = v_f32_ld_tnsr_b((int5){colB, t0, 0, 0, 0}, c);
            const float64 cB1 = v_f32_ld_tnsr_b((int5){colB + 64, t0, 0, 0, 0}, c);
            const float64 sbA0 = v_f32_ld_tnsr_b((int5){colA, 0, 0, 0, 0}, s_b);
            const float64 sbA1 = v_f32_ld_tnsr_b((int5){colA + 64, 0, 0, 0, 0}, s_b);
            const float64 sbB0 = v_f32_ld_tnsr_b((int5){colB, 0, 0, 0, 0}, s_b);
            const float64 sbB1 = v_f32_ld_tnsr_b((int5){colB + 64, 0, 0, 0, 0}, s_b);
            const float64 yA0 = (cA0 * sa) * sbA0;
            const float64 yA1 = (cA1 * sa) * sbA1;
            const float64 yB0 = (cB0 * sa) * sbB0;
            const float64 yB1 = (cB1 * sa) * sbB1;
            v_bf16_st_tnsr((int5){colA, t0, 0, 0, 0}, out, yage_f32_to_bf16_linear(yA0, yA1));
            v_bf16_st_tnsr((int5){colB, t0, 0, 0, 0}, out, yage_f32_to_bf16_linear(yB0, yB1));
        }
        if (g < g1) {
            const int col = g << 7;
            const float64 c0 = v_f32_ld_tnsr_b((int5){col, t0, 0, 0, 0}, c);
            const float64 c1 = v_f32_ld_tnsr_b((int5){col + 64, t0, 0, 0, 0}, c);
            const float64 sb0 = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, s_b);
            const float64 sb1 = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, s_b);
            v_bf16_st_tnsr((int5){col, t0, 0, 0, 0}, out, yage_f32_to_bf16_linear((c0 * sa) * sb0, (c1 * sa) * sb1));
        }
        return;
    }

    for (int g = g0; g < g1; ++g) {
        const int col = g << 7;
        const float64 sb0 = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, s_b);
        const float64 sb1 = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, s_b);
        int t = t0;
        for (; t + 1 < t1; t += 2) {
            const float64 saA = v_f32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, s_a));
            const float64 saB = v_f32_ld_g(gen_addr((int5){t + 1, 0, 0, 0, 0}, s_a));
            const float64 cA0 = v_f32_ld_tnsr_b((int5){col, t, 0, 0, 0}, c);
            const float64 cA1 = v_f32_ld_tnsr_b((int5){col + 64, t, 0, 0, 0}, c);
            const float64 cB0 = v_f32_ld_tnsr_b((int5){col, t + 1, 0, 0, 0}, c);
            const float64 cB1 = v_f32_ld_tnsr_b((int5){col + 64, t + 1, 0, 0, 0}, c);
            const float64 yA0 = (cA0 * saA) * sb0;
            const float64 yA1 = (cA1 * saA) * sb1;
            const float64 yB0 = (cB0 * saB) * sb0;
            const float64 yB1 = (cB1 * saB) * sb1;
            v_bf16_st_tnsr((int5){col, t, 0, 0, 0}, out, yage_f32_to_bf16_linear(yA0, yA1));
            v_bf16_st_tnsr((int5){col, t + 1, 0, 0, 0}, out, yage_f32_to_bf16_linear(yB0, yB1));
        }
        if (t < t1) {
            const float64 sa = v_f32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, s_a));
            const float64 c0 = v_f32_ld_tnsr_b((int5){col, t, 0, 0, 0}, c);
            const float64 c1 = v_f32_ld_tnsr_b((int5){col + 64, t, 0, 0, 0}, c);
            v_bf16_st_tnsr((int5){col, t, 0, 0, 0}, out, yage_f32_to_bf16_linear((c0 * sa) * sb0, (c1 * sa) * sb1));
        }
    }
}
