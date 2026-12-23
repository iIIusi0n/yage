// The routed experts' weighted combine on the MME path (moe_combine.c's, the slot outputs already BF16 rows of the
// tile layout, moe_tiles.h): y_t = bf16(fma over j = 0.. of fp32(o_j) * weight_j) in slot order, o_j the row
// row_of[j, t]. Negative ids (padding) are skipped.
// Tensors (TPC order): y_tiles bf16 [L, R, N]; row_of i32 [J, T]; ids i32 [J, T]; weights f32 [J, T];
// out y bf16 [L, T]. Scalar: log2 R. Index space: [L / 256, T].
#include "common.h"

void main(tensor y_tiles, tensor row_of, tensor ids, tensor weights, tensor out, int shift)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int slots = get_dim_size(ids, 0);
    const int mask = (1 << shift) - 1;
    int slot_n[16];
    int slot_r[16];
    float slot_w[16];

    for (int t = start[1]; t < end[1]; ++t) {
        if (slots <= 16) {
            int n_act = 0;
            for (int j = 0; j < slots; ++j) {
                const int5 ic = {j, t, 0, 0, 0};
                if (s_i32_ld_g((__global__ int*)gen_addr(ic, ids)) < 0) {
                    continue;
                }
                const int row = s_i32_ld_g((__global__ int*)gen_addr(ic, row_of));
                slot_n[n_act] = row >> shift;
                slot_r[n_act] = row & mask;
                slot_w[n_act] = s_f32_ld_g((__global__ float*)gen_addr(ic, weights));
                ++n_act;
            }
            for (int g = start[0]; g < end[0]; ++g) {
                const int c0 = g << 8;
                float128 lo = {0}, hi = {0};
                if (n_act > 0) {
                    bfloat128 raw_lo = v_bf16_ld_tnsr_b((int5){c0, slot_r[0], slot_n[0], 0, 0}, y_tiles);
                    bfloat128 raw_hi = v_bf16_ld_tnsr_b((int5){c0 + 128, slot_r[0], slot_n[0], 0, 0}, y_tiles);
                    for (int j = 0; j + 1 < n_act; ++j) {
                        const bfloat128 next_lo =
                            v_bf16_ld_tnsr_b((int5){c0, slot_r[j + 1], slot_n[j + 1], 0, 0}, y_tiles);
                        const bfloat128 next_hi =
                            v_bf16_ld_tnsr_b((int5){c0 + 128, slot_r[j + 1], slot_n[j + 1], 0, 0}, y_tiles);
                        const float weight = slot_w[j];
                        const float128 o_lo = v_convert_bf16_to_f32_all_b(raw_lo);
                        const float128 o_hi = v_convert_bf16_to_f32_all_b(raw_hi);
                        lo.v1 = v_f32_mac_b(o_lo.v1, weight, lo.v1);
                        lo.v2 = v_f32_mac_b(o_lo.v2, weight, lo.v2);
                        hi.v1 = v_f32_mac_b(o_hi.v1, weight, hi.v1);
                        hi.v2 = v_f32_mac_b(o_hi.v2, weight, hi.v2);
                        raw_lo = next_lo;
                        raw_hi = next_hi;
                    }
                    const float weight = slot_w[n_act - 1];
                    const float128 o_lo = v_convert_bf16_to_f32_all_b(raw_lo);
                    const float128 o_hi = v_convert_bf16_to_f32_all_b(raw_hi);
                    lo.v1 = v_f32_mac_b(o_lo.v1, weight, lo.v1);
                    lo.v2 = v_f32_mac_b(o_lo.v2, weight, lo.v2);
                    hi.v1 = v_f32_mac_b(o_hi.v1, weight, hi.v1);
                    hi.v2 = v_f32_mac_b(o_hi.v2, weight, hi.v2);
                }
                v_bf16_st_tnsr((int5){c0, t, 0, 0, 0}, out, v_convert_f32_to_bf16_all_b(lo));
                v_bf16_st_tnsr((int5){c0 + 128, t, 0, 0, 0}, out, v_convert_f32_to_bf16_all_b(hi));
            }
            continue;
        }
        for (int g = start[0]; g < end[0]; ++g) {
            const int c0 = g << 8;
            float128 lo = {0}, hi = {0};
            for (int j = 0; j < slots; ++j) {
                const int5 ic = {j, t, 0, 0, 0};
                if (s_i32_ld_g((__global__ int*)gen_addr(ic, ids)) < 0) {
                    continue;
                }
                const float weight = s_f32_ld_g((__global__ float*)gen_addr(ic, weights));
                const int row = s_i32_ld_g((__global__ int*)gen_addr(ic, row_of));
                const int n = row >> shift;
                const int r = row & mask;
                const int5 yc = {c0, r, n, 0, 0};
                const int5 yc_hi = {c0 + 128, r, n, 0, 0};
                const float128 o_lo = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_tiles));
                const float128 o_hi = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc_hi, y_tiles));
                lo.v1 = v_f32_mac_b(o_lo.v1, weight, lo.v1);
                lo.v2 = v_f32_mac_b(o_lo.v2, weight, lo.v2);
                hi.v1 = v_f32_mac_b(o_hi.v1, weight, hi.v1);
                hi.v2 = v_f32_mac_b(o_hi.v2, weight, hi.v2);
            }
            v_bf16_st_tnsr((int5){c0, t, 0, 0, 0}, out, v_convert_f32_to_bf16_all_b(lo));
            v_bf16_st_tnsr((int5){c0 + 128, t, 0, 0, 0}, out, v_convert_f32_to_bf16_all_b(hi));
        }
    }
}
