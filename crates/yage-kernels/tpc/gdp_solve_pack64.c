// Chunked GDP prefill (Hopper FLA), stage 3c: packs the 32x32 diagonal inverses (b0, b1) and the MME Schur block
// x_bl = b1 @ a_bl @ b0 into the full BF16 64x64 inverse ai = bf16((I + A)^-1).
// Tensors (TPC order): b0, b1, x_bl f32 [32, 32, C, H]; ai bf16 [64, 64, C, H]. Index space: [C, H].
#include "common.h"

void main(tensor b0, tensor b1, tensor x_bl, tensor ai)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 lane_id = as_int64(read_lane_id_4b_b());

    for (int h = start[1]; h < end[1]; ++h) {
        for (int c = start[0]; c < end[0]; ++c) {
            #pragma unroll 4
            for (int r = 0; r < 32; ++r) {
                const float64 top = v_f32_sel_less_i32_b(lane_id, 32, v_f32_ld_tnsr_b((int5){0, r, c, h, 0}, b0), 0.0f);
                v_bf16_st_tnsr_partial((int5){0, r, c, h, 0}, ai, yage_f32_to_bf16_lo64(top), 63, 0);

                const float64 bl = -v_f32_ld_tnsr_b((int5){0, r, c, h, 0}, x_bl);
                const float64 br = v_f32_ld_tnsr_b((int5){0, r, c, h, 0}, b1);
                const float64 br_hi = v_f32_mov_dual_group_all_b(br, 0xffffffff, 0, 1, 0, 1, MkWrA(3, 3, 3, 3), br);
                const float64 bot = v_f32_sel_less_i32_b(lane_id, 32, bl, br_hi);
                v_bf16_st_tnsr_partial((int5){0, 32 + r, c, h, 0}, ai, yage_f32_to_bf16_lo64(bot), 63, 0);
            }
        }
    }
}
