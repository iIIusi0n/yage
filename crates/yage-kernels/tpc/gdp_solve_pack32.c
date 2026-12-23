// Chunked GDP prefill (Hopper FLA), stage 3b: packs the 16x16 diagonal inverses and the MME Schur block
// x10 = L_odd^-1 @ A_off @ L_even^-1 into the two 32x32 diagonal inverses b0 (top-left) and b1 (bottom-right).
// Tensors (TPC order): inv_even, inv_odd, x10 f32 [16, 16, 2, C, H]; b0, b1 f32 [32, 32, C, H]. Index space: [C, H].
#include "common.h"

void main(tensor inv_even, tensor inv_odd, tensor x10, tensor b0, tensor b1)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 lane_id = as_int64(read_lane_id_4b_b());

    for (int h = start[1]; h < end[1]; ++h) {
        for (int c = start[0]; c < end[0]; ++c) {
            #pragma unroll 4
            for (int r = 0; r < 16; ++r) {
                const float64 e0 = v_f32_ld_tnsr_b((int5){0, r, 0, c, h}, inv_even);
                const float64 e1 = v_f32_ld_tnsr_b((int5){0, r, 1, c, h}, inv_even);
                v_f32_st_tnsr_partial((int5){0, r, c, h, 0}, b0, v_f32_sel_less_i32_b(lane_id, 16, e0, 0.0f), 31, 0);
                v_f32_st_tnsr_partial((int5){0, r, c, h, 0}, b1, v_f32_sel_less_i32_b(lane_id, 16, e1, 0.0f), 31, 0);

                const float64 o0 = v_f32_ld_tnsr_b((int5){0, r, 0, c, h}, inv_odd);
                const float64 o1 = v_f32_ld_tnsr_b((int5){0, r, 1, c, h}, inv_odd);
                const float64 x0 = -v_f32_ld_tnsr_b((int5){0, r, 0, c, h}, x10);
                const float64 x1 = -v_f32_ld_tnsr_b((int5){0, r, 1, c, h}, x10);
                const float64 o0_hi = v_f32_mov_dual_group_all_b(o0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), o0);
                const float64 o1_hi = v_f32_mov_dual_group_all_b(o1, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), o1);
                v_f32_st_tnsr_partial((int5){0, 16 + r, c, h, 0}, b0, v_f32_sel_less_i32_b(lane_id, 16, x0, o0_hi), 31,
                                      0);
                v_f32_st_tnsr_partial((int5){0, 16 + r, c, h, 0}, b1, v_f32_sel_less_i32_b(lane_id, 16, x1, o1_hi), 31,
                                      0);
            }
        }
    }
}
