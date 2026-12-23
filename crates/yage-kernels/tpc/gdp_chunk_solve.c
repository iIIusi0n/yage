// Chunked GDP prefill (Hopper FLA), stage 3a: the intra-chunk causal attention matrix
//   Aqk = bf16(tril(QK * exp(gamma_i - gamma_j), 0))
// and the inverses of the four 16x16 diagonal blocks of I + tril(KK * exp(gamma_i - gamma_j) * beta_i, -1), all four
// in one float64 vector (dual group n holds block n). The off-diagonal blocks go to two FP32 MME Schur stages.
// Tensors (TPC order): kk, qk f32 [64, 64, C, H]; gamma, beta_e f32 [64, C, H]; aqk bf16 [64, 64, C, H];
// inv_even f32 [16, 16, 2, C, H] (L00^-1, L22^-1); inv_odd f32 [16, 16, 2, C, H] (L11^-1, L33^-1);
// a10 f32 [16, 16, 2, C, H] (A10, A32); a_bl f32 [32, 32, C, H] (A[32..63, 0..31]). Index space: [C, H].
#include "common.h"

__local__ float64 inv_vlm[16];  // 4 KiB: all 4 16x16 diagonal inverses packed in DG0..DG3

void main(tensor kk, tensor qk, tensor gamma, tensor beta_e, tensor aqk, tensor inv_even, tensor inv_odd, tensor a10,
          tensor a_bl)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 lane_id = as_int64(read_lane_id_4b_b());
    const int64 lane_in_dg = lane_id & 15;

    for (int h = start[1]; h < end[1]; ++h) {
        for (int c = start[0]; c < end[0]; ++c) {
            const float64 g_vec = v_f32_ld_tnsr_b((int5){0, c, h, 0, 0}, gamma);
            __global__ void* gp0 = gen_addr((int5){0, c, h, 0, 0}, gamma);
            __global__ void* gp1 = gen_addr((int5){16, c, h, 0, 0}, gamma);
            __global__ void* gp2 = gen_addr((int5){32, c, h, 0, 0}, gamma);
            __global__ void* gp3 = gen_addr((int5){48, c, h, 0, 0}, gamma);
            __global__ void* bp0 = gen_addr((int5){0, c, h, 0, 0}, beta_e);
            __global__ void* bp1 = gen_addr((int5){16, c, h, 0, 0}, beta_e);
            __global__ void* bp2 = gen_addr((int5){32, c, h, 0, 0}, beta_e);
            __global__ void* bp3 = gen_addr((int5){48, c, h, 0, 0}, beta_e);

            for (int r = 0; r < 16; ++r) {
                inv_vlm[r] = 0.0f;
            }

            for (int r = 0; r < 16; ++r) {
                const int r0 = r;
                const int r1 = 16 + r;
                const int r2 = 32 + r;
                const int r3 = 48 + r;
                const float64 gr0 = v_f32_ld_g_inc_b(&gp0);
                const float64 gr1 = v_f32_ld_g_inc_b(&gp1);
                const float64 gr2 = v_f32_ld_g_inc_b(&gp2);
                const float64 gr3 = v_f32_ld_g_inc_b(&gp3);
                const float64 br0 = v_f32_ld_g_inc_b(&bp0);
                const float64 br1 = v_f32_ld_g_inc_b(&bp1);
                const float64 br2 = v_f32_ld_g_inc_b(&bp2);
                const float64 br3 = v_f32_ld_g_inc_b(&bp3);

                const float64 dg0 = v_f32_sel_leq_i32_b(lane_id, r0, gr0 - g_vec, 0.0f);
                const float64 dg1 = v_f32_sel_leq_i32_b(lane_id, r1, gr1 - g_vec, 0.0f);
                const float64 dg2 = v_f32_sel_leq_i32_b(lane_id, r2, gr2 - g_vec, 0.0f);
                const float64 dg3 = v_f32_sel_leq_i32_b(lane_id, r3, gr3 - g_vec, 0.0f);
                const float64 eg0 = yage_exp(dg0);
                const float64 eg1 = yage_exp(dg1);
                const float64 eg2 = yage_exp(dg2);
                const float64 eg3 = yage_exp(dg3);

                const int5 rc0 = {0, r0, c, h, 0};
                const int5 rc1 = {0, r1, c, h, 0};
                const int5 rc2 = {0, r2, c, h, 0};
                const int5 rc3 = {0, r3, c, h, 0};
                const float64 aqk0 = v_f32_sel_leq_i32_b(lane_id, r0, v_f32_ld_tnsr_b(rc0, qk) * eg0, 0.0f);
                const float64 aqk1 = v_f32_sel_leq_i32_b(lane_id, r1, v_f32_ld_tnsr_b(rc1, qk) * eg1, 0.0f);
                const float64 aqk2 = v_f32_sel_leq_i32_b(lane_id, r2, v_f32_ld_tnsr_b(rc2, qk) * eg2, 0.0f);
                const float64 aqk3 = v_f32_sel_leq_i32_b(lane_id, r3, v_f32_ld_tnsr_b(rc3, qk) * eg3, 0.0f);
                v_bf16_st_tnsr_partial(rc0, aqk, yage_f32_to_bf16_lo64(aqk0), 63, 0);
                v_bf16_st_tnsr_partial(rc1, aqk, yage_f32_to_bf16_lo64(aqk1), 63, 0);
                v_bf16_st_tnsr_partial(rc2, aqk, yage_f32_to_bf16_lo64(aqk2), 63, 0);
                v_bf16_st_tnsr_partial(rc3, aqk, yage_f32_to_bf16_lo64(aqk3), 63, 0);

                const float64 a0 = v_f32_sel_less_i32_b(lane_id, r0, (v_f32_ld_tnsr_b(rc0, kk) * eg0) * br0, 0.0f);
                const float64 a1 = v_f32_sel_less_i32_b(lane_id, r1, (v_f32_ld_tnsr_b(rc1, kk) * eg1) * br1, 0.0f);
                const float64 a2 = v_f32_sel_less_i32_b(lane_id, r2, (v_f32_ld_tnsr_b(rc2, kk) * eg2) * br2, 0.0f);
                const float64 a3 = v_f32_sel_less_i32_b(lane_id, r3, (v_f32_ld_tnsr_b(rc3, kk) * eg3) * br3, 0.0f);

                // Emit off-diagonal blocks for the two MME Schur complement merges.
                v_f32_st_tnsr_partial((int5){0, r, 0, c, h}, a10, a1, 15, 0);
                const float64 a3_dg2 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), a3);
                v_f32_st_tnsr_partial((int5){0, r, 1, c, h}, a10, a3_dg2, 15, 0);
                v_f32_st_tnsr_partial((int5){0, r, c, h, 0}, a_bl, a2, 31, 0);
                v_f32_st_tnsr_partial((int5){0, 16 + r, c, h, 0}, a_bl, a3, 31, 0);

                // Pack all 4 diagonal 16x16 blocks into DG0..DG3 of one float64 vector.
                float64 a_diag = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 0, 1, 0, 0, MkWrA(0, 3, 0, 0), a0);
                a_diag = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 0, 0, 2, 0, MkWrA(0, 0, 3, 0), a_diag);
                a_diag = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 0, 0, 0, 3, MkWrA(0, 0, 0, 3), a_diag);

                float64 acc0 = v_f32_sel_eq_i32_b(lane_in_dg, r, 1.0f, 0.0f);
                float64 acc1 = 0.0f;
                // Diagonal and upper entries of a_diag are 0, so a fixed unrolled pass of 16 entries needs no branches.
                if (r > 0) {
                    #pragma unroll
                    for (int k = 0; k < 16; k += 2) {
                        const uchar256 m = (uchar256)(unsigned char)(0x80 | ((k & 8) << 2) | (k & 7));
                        const float64 ak0 = v_f32_shuffle_b(a_diag, m, 0, a_diag);
                        const float64 ak1 = v_f32_shuffle_b(a_diag, m + (unsigned char)1, 0, a_diag);
                        acc0 = v_f32_mac_b(-ak0, inv_vlm[k], acc0);
                        acc1 = v_f32_mac_b(-ak1, inv_vlm[k + 1], acc1);
                    }
                }
                const float64 inv_r = acc0 + acc1;
                inv_vlm[r] = inv_r;

                v_f32_st_tnsr_partial((int5){0, r, 0, c, h}, inv_even, inv_r, 15, 0);
                const float64 d1 = v_f32_mov_dual_group_all_b(inv_r, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), inv_r);
                const float64 d2 = v_f32_mov_dual_group_all_b(inv_r, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), inv_r);
                const float64 d3 = v_f32_mov_dual_group_all_b(inv_r, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), inv_r);
                v_f32_st_tnsr_partial((int5){0, r, 0, c, h}, inv_odd, d1, 15, 0);
                v_f32_st_tnsr_partial((int5){0, r, 1, c, h}, inv_even, d2, 15, 0);
                v_f32_st_tnsr_partial((int5){0, r, 1, c, h}, inv_odd, d3, 15, 0);
            }
        }
    }
}
