// Routed experts, the weighted combine after tpc/moe_down.c (moe_quant.md §4, moe_fused_mul_sum.py:54-75):
//   o_j = bf16(sum over s = 0.. of partial[s, j, t]);  y_t = bf16(fma over j = 0.. of fp32(o_j) * weight_j)
// both in order. Tensors (TPC order): partial f32 [N, S, J, T] (moe_down.c's lane order); ids i32 [J, T];
// weights f32 [J, T]; out y bf16 [N, T]. Negative ids (padding) are skipped.
// Index space: [N / 256, T].
#include "common.h"

void main(tensor partial, tensor ids, tensor weights, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int chunks = get_dim_size(partial, 1);
    const int slots = get_dim_size(ids, 0);

    int slot_j[16];
    float slot_w[16];

    for (int t = start[1]; t < end[1]; ++t) {
        if (slots <= 16) {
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
            for (int g = start[0]; g < end[0]; ++g) {
                const int c0 = g << 8;
                float128 lo = {0}, hi = {0};
                for (int a = 0; a < n_act; ++a) {
                    const int j = slot_j[a];
                    const float weight = slot_w[a];
                    float128 o_lo = {0}, o_hi = {0};
                    for (int s = 0; s < chunks; ++s) {
                        int5 pc = {c0, s, j, t, 0};
                        o_lo.v1 += v_f32_ld_tnsr_b(pc, partial, SW_L0CS);
                        pc[0] = c0 + 64;
                        o_lo.v2 += v_f32_ld_tnsr_b(pc, partial, SW_L0CS);
                        pc[0] = c0 + 128;
                        o_hi.v1 += v_f32_ld_tnsr_b(pc, partial, SW_L0CS);
                        pc[0] = c0 + 192;
                        o_hi.v2 += v_f32_ld_tnsr_b(pc, partial, SW_L0CS);
                    }
                    o_lo = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(o_lo));
                    o_hi = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(o_hi));
                    lo.v1 = v_f32_mac_b(o_lo.v1, weight, lo.v1);
                    lo.v2 = v_f32_mac_b(o_lo.v2, weight, lo.v2);
                    hi.v1 = v_f32_mac_b(o_hi.v1, weight, hi.v1);
                    hi.v2 = v_f32_mac_b(o_hi.v2, weight, hi.v2);
                }
                const int5 oc = {c0, t, 0, 0, 0};
                const int5 oc_hi = {c0 + 128, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(lo));
                v_bf16_st_tnsr(oc_hi, out, v_convert_f32_to_bf16_all_b(hi));
            }
            continue;
        }
        for (int g = start[0]; g < end[0]; ++g) {
            const int c0 = g << 8;
            float128 lo = {0}, hi = {0};
            for (int j = 0; j < slots; ++j) {
                const int5 ic = {j, t, 0, 0, 0};
                const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, ids));
                const float weight = s_f32_ld_g((__global__ float*)gen_addr(ic, weights));
                if (e < 0) {
                    continue;
                }
                float128 o_lo = {0}, o_hi = {0};
                for (int s = 0; s < chunks; ++s) {
                    int5 pc = {c0, s, j, t, 0};
                    o_lo.v1 += v_f32_ld_tnsr_b(pc, partial, SW_L0CS);
                    pc[0] = c0 + 64;
                    o_lo.v2 += v_f32_ld_tnsr_b(pc, partial, SW_L0CS);
                    pc[0] = c0 + 128;
                    o_hi.v1 += v_f32_ld_tnsr_b(pc, partial, SW_L0CS);
                    pc[0] = c0 + 192;
                    o_hi.v2 += v_f32_ld_tnsr_b(pc, partial, SW_L0CS);
                }
                o_lo = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(o_lo));
                o_hi = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(o_hi));
                lo.v1 = v_f32_mac_b(o_lo.v1, weight, lo.v1);
                lo.v2 = v_f32_mac_b(o_lo.v2, weight, lo.v2);
                hi.v1 = v_f32_mac_b(o_hi.v1, weight, hi.v1);
                hi.v2 = v_f32_mac_b(o_hi.v2, weight, hi.v2);
            }
            const int5 oc = {c0, t, 0, 0, 0};
            const int5 oc_hi = {c0 + 128, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(lo));
            v_bf16_st_tnsr(oc_hi, out, v_convert_f32_to_bf16_all_b(hi));
        }
    }
}
