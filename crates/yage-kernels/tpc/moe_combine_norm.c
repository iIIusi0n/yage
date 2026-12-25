// Fused MoE weighted combine + RMSNorm (replaces moe_combine -> barrier -> rms_norm for small steps):
//   o_j = bf16(sum over s = 0.. of partial[s, j, t]);  y_t = bf16(fma over j = 0.. of fp32(o_j) * weight_j)
//   out_t = bf16(y_t * rsqrt(sum(y_t^2) / N + eps) * norm)
// Accepts 1..=3 split partial tensors (p0, p1, p2) summed in exact order s = 0..S0, 0..S1, 0..S2 so moe_down can be
// split across MME stages without changing FP32 summation order. Unused p1/p2 alias p0 and are skipped via n_parts.
// Tensors (TPC order): p0, p1, p2 f32 [N, Si, J, T]; ids i32 [J, T]; weights f32 [J, T]; norm bf16 [N];
// out bf16 [N, T]. N % 256 == 0, N <= 2048. Scalars: eps, n_parts. Index space: [T].
#include "common.h"

#define MAX_VECS 16
#define MAX_SLOTS 64

__local__ bfloat128 y_vlm[MAX_VECS];

#define ACCUM_PART(P, CH)                                                                                              \
    for (int s = 0; s < (CH); ++s) {                                                                                   \
        int5 pc = {c0, s, j, t, 0};                                                                                    \
        o_lo.v1 += v_f32_ld_tnsr_b(pc, (P), SW_L0CS);                                                                  \
        pc[0] = c0 + 64;                                                                                               \
        o_lo.v2 += v_f32_ld_tnsr_b(pc, (P), SW_L0CS);                                                                  \
        pc[0] = c0 + 128;                                                                                              \
        o_hi.v1 += v_f32_ld_tnsr_b(pc, (P), SW_L0CS);                                                                  \
        pc[0] = c0 + 192;                                                                                              \
        o_hi.v2 += v_f32_ld_tnsr_b(pc, (P), SW_L0CS);                                                                  \
    }

void main(tensor p0, tensor p1, tensor p2, tensor ids, tensor weights, tensor norm, tensor out, float eps, int n_parts)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int width = get_dim_size(out, 0);
    const int groups = width >> 8;
    const int chunks0 = get_dim_size(p0, 1);
    const int chunks1 = get_dim_size(p1, 1);
    const int chunks2 = get_dim_size(p2, 1);
    const int slots = get_dim_size(ids, 0);
    const float inv_width = 1.0f / (float)width;

    int slot_j[MAX_SLOTS];
    float slot_w[MAX_SLOTS];

    for (int t = start[0]; t < end[0]; ++t) {
        int n_act = 0;
        for (int j = 0; j < slots; ++j) {
            const int5 ic = {j, t, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, ids));
            if (e < 0) {
                continue;
            }
            slot_j[n_act] = j;
            slot_w[n_act] = s_f32_ld_g((__global__ float*)gen_addr(ic, weights));
            ++n_act;
        }

        float128 squares = {0};
        for (int g = 0; g < groups; ++g) {
            const int c0 = g << 8;
            float128 lo = {0}, hi = {0};
            for (int a = 0; a < n_act; ++a) {
                const int j = slot_j[a];
                const float weight = slot_w[a];
                float128 o_lo = {0}, o_hi = {0};
                ACCUM_PART(p0, chunks0);
                if (n_parts >= 2) {
                    ACCUM_PART(p1, chunks1);
                }
                if (n_parts >= 3) {
                    ACCUM_PART(p2, chunks2);
                }
                o_lo = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(o_lo));
                o_hi = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(o_hi));
                lo.v1 = v_f32_mac_b(o_lo.v1, weight, lo.v1);
                lo.v2 = v_f32_mac_b(o_lo.v2, weight, lo.v2);
                hi.v1 = v_f32_mac_b(o_hi.v1, weight, hi.v1);
                hi.v2 = v_f32_mac_b(o_hi.v2, weight, hi.v2);
            }
            const bfloat128 m_lo = v_convert_f32_to_bf16_all_b(lo);
            const bfloat128 m_hi = v_convert_f32_to_bf16_all_b(hi);
            y_vlm[2 * g] = m_lo;
            y_vlm[2 * g + 1] = m_hi;
            squares = v_bf16_mac_acc32_b(m_lo, m_lo, squares, (e_no_negation) << 1);
            squares = v_bf16_mac_acc32_b(m_hi, m_hi, squares, (e_no_negation) << 1);
        }

        const float64 variance = yage_div(yage_lane_sum(squares.v1 + squares.v2), (float)width, inv_width);
        const float64 rstd = yage_rsqrt(variance + eps);
        const int vecs = groups << 1;
        for (int v = 0; v < vecs; ++v) {
            const int c = v << 7;
            const float128 w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, norm));
            float128 y = v_convert_bf16_to_f32_all_b(y_vlm[v]);
            y.v1 = (y.v1 * rstd) * w.v1;
            y.v2 = (y.v2 * rstd) * w.v2;
            v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, out, v_convert_f32_to_bf16_all_b(y));
        }
    }
}
#undef ACCUM_PART
