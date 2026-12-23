// Chunked GDP prefill (Hopper FLA), stage 5: sequential state propagation across chunks c = 0..C-1, one head per TPC,
// with the reference's rounding points: Sb = bf16(S), v_new = u - w @ Sb^T, vd = bf16(v_new * exp(g_last - gamma)),
// S = S * exp(g_last) + K^T @ vd. Each output row accumulates in ascending order of the summed index.
// Coefficients are 32-bit LD_G broadcasts of two adjacent BF16 values through FP32 views of the BF16 tensors, read in
// memory order: w transposed ([a][r]) and K as stored ([r][a]).
// Tensors (TPC order): kn32 f32 [64, 64, C, H] (view of kn bf16 [128, 64, C, H]); u bf16 [64, 64, C, H];
// wt32 f32 [32, 128, C, H] (view of w^T bf16 [64, 128, C, H]); gamma, decay f32 [64, C, H]; slots i32 [2, 1];
// state f32 [64, 128, H, S] (the same memory as `updated`); sb_out bf16 [64, 128, C, H] (chunk-start Sb^T) and
// v_new bf16 [64, 64, C, H] for the stage 6 MME; updated f32 [64, 128, H, S] (the final state, in slot
// first + snapshots - 1). Scalar: snapshots. Index space: [H].
#include "common.h"

#define DK 128

__local__ float64 cols[DK];   // 32 KiB: FP32 state S^T [128, 64]
__local__ bfloat128 vd[64];   // 16 KiB: BF16 vd rows, each value in an even/odd lane pair

// bf16(x[j]) in BF16 lanes 2j and 2j + 1.
static inline bfloat128 paired_bf16(float64 x)
{
    float128 pair;
    pair.v1 = x;
    pair.v2 = x;
    return v_convert_f32_to_bf16_all_b(pair);
}

// Eight MACs of the data vector D with the next eight coefficient pairs at P, into accumulators a0..a7.
#define MAC8(D, P)                                                                                                     \
    do {                                                                                                               \
        const bfloat128 c0_ = as_bfloat128(v_f32_ld_g_inc_b(&(P)));                                                    \
        const bfloat128 c1_ = as_bfloat128(v_f32_ld_g_inc_b(&(P)));                                                    \
        const bfloat128 c2_ = as_bfloat128(v_f32_ld_g_inc_b(&(P)));                                                    \
        const bfloat128 c3_ = as_bfloat128(v_f32_ld_g_inc_b(&(P)));                                                    \
        const bfloat128 c4_ = as_bfloat128(v_f32_ld_g_inc_b(&(P)));                                                    \
        const bfloat128 c5_ = as_bfloat128(v_f32_ld_g_inc_b(&(P)));                                                    \
        const bfloat128 c6_ = as_bfloat128(v_f32_ld_g_inc_b(&(P)));                                                    \
        const bfloat128 c7_ = as_bfloat128(v_f32_ld_g_inc_b(&(P)));                                                    \
        a0 = v_bf16_mac_acc32_b((D), c0_, a0, (e_no_negation) << 1);                                                   \
        a1 = v_bf16_mac_acc32_b((D), c1_, a1, (e_no_negation) << 1);                                                   \
        a2 = v_bf16_mac_acc32_b((D), c2_, a2, (e_no_negation) << 1);                                                   \
        a3 = v_bf16_mac_acc32_b((D), c3_, a3, (e_no_negation) << 1);                                                   \
        a4 = v_bf16_mac_acc32_b((D), c4_, a4, (e_no_negation) << 1);                                                   \
        a5 = v_bf16_mac_acc32_b((D), c5_, a5, (e_no_negation) << 1);                                                   \
        a6 = v_bf16_mac_acc32_b((D), c6_, a6, (e_no_negation) << 1);                                                   \
        a7 = v_bf16_mac_acc32_b((D), c7_, a7, (e_no_negation) << 1);                                                   \
    } while (0)

// Rows R and R + 1 of v_new and vd from their accumulated w @ Sb^T. A tensor row holds 64 BF16 values, half a vector.
#define FINISH_ROWS(ACC, R)                                                                                            \
    do {                                                                                                               \
        const int5 r0_ = {0, (R), c, h, 0};                                                                            \
        const int5 r1_ = {0, (R) + 1, c, h, 0};                                                                        \
        const bfloat128 u0_ = v_bf16_ld_tnsr_b(r0_, u);                                                                \
        const bfloat128 u1_ = v_bf16_ld_tnsr_b(r1_, u);                                                                \
        const float128 uf_ = yage_bf16_to_f32_linear(                                                                 \
            v_bf16_mov_dual_group_all_b(u1_, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), u0_));                         \
        const float64 vn0_ = uf_.v1 - (ACC).v1;                                                                        \
        const float64 vn1_ = uf_.v2 - (ACC).v2;                                                                        \
        v_bf16_st_tnsr_partial(r0_, v_new, yage_f32_to_bf16_lo64(vn0_), 63, 0);                                       \
        v_bf16_st_tnsr_partial(r1_, v_new, yage_f32_to_bf16_lo64(vn1_), 63, 0);                                       \
        const float64 e0_ = v_f32_ld_g_inc_b(&dp);                                                                     \
        const float64 e1_ = v_f32_ld_g_inc_b(&dp);                                                                     \
        vd[(R)] = paired_bf16(vn0_ * e0_);                                                                             \
        vd[(R) + 1] = paired_bf16(vn1_ * e1_);                                                                         \
    } while (0)

// State rows A and A + 1 decayed and updated by their accumulated K^T @ vd.
#define UPDATE_ROWS(ACC, A)                                                                                            \
    do {                                                                                                               \
        cols[(A)] = v_f32_mac_b(cols[(A)], exp_gl, (ACC).v1);                                                          \
        cols[(A) + 1] = v_f32_mac_b(cols[(A) + 1], exp_gl, (ACC).v2);                                                  \
    } while (0)

void main(tensor kn32, tensor u, tensor wt32, tensor gamma, tensor decay, tensor slots, tensor state, tensor sb_out,
          tensor v_new, tensor updated, int snapshots)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int chunks = get_dim_size(u, 2);

    const int5 rsc = {0, 0, 0, 0, 0};
    const int read_slot = s_i32_ld_g((__global__ int*)gen_addr(rsc, slots));
    const int5 wsc = {1, 0, 0, 0, 0};
    const int write_slot = s_i32_ld_g((__global__ int*)gen_addr(wsc, slots)) + snapshots - 1;

    for (int h = start[0]; h < end[0]; ++h) {
        for (int k = 0; k < DK; ++k) {
            const int5 sc = {0, k, h, read_slot, 0};
            cols[k] = v_f32_ld_tnsr_b(sc, state);
        }

        for (int c = 0; c < chunks; ++c) {
            const int5 gc_last = {63, c, h, 0, 0};
            const float64 exp_gl = yage_exp(v_f32_ld_g(gen_addr(gc_last, gamma)));

            // Sb in linear order for the output GEMM.
            for (int k = 0; k < DK; ++k) {
                const int5 sbc = {0, k, c, h, 0};
                v_bf16_st_tnsr_partial(sbc, sb_out, yage_f32_to_bf16_lo64(cols[k]), 63, 0);
            }

            // Phase 1: v_new = u - w @ Sb^T and vd, 16 rows per pass over the 128 state rows.
            for (int b = 0; b < 4; ++b) {
                float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, a4 = {0}, a5 = {0}, a6 = {0}, a7 = {0};
                // Each iteration starts from an address and a converted row prepared by the one before it.
                const int5 wc_first = {8 * b, 0, c, h, 0};
                __global__ void* p_next = gen_addr(wc_first, wt32);
                bfloat128 d_next = paired_bf16(cols[0]);
                for (int k = 0; k < DK; k += 8) {
                    __global__ void* p_row = p_next;
                    const bfloat128 d_row = d_next;
                    MAC8(d_row, p_row);
                    #pragma unroll
                    for (int i = 1; i < 8; ++i) {
                        const int5 wc = {8 * b, k + i, c, h, 0};
                        __global__ void* p = gen_addr(wc, wt32);
                        const bfloat128 d = paired_bf16(cols[k + i]);
                        MAC8(d, p);
                    }
                    const int5 wc_next = {8 * b, (k + 8) & (DK - 1), c, h, 0};
                    p_next = gen_addr(wc_next, wt32);
                    d_next = paired_bf16(cols[(k + 8) & (DK - 1)]);
                }
                const int5 dc = {16 * b, c, h, 0, 0};
                __global__ void* dp = gen_addr(dc, decay);
                FINISH_ROWS(a0, 16 * b);
                FINISH_ROWS(a1, 16 * b + 2);
                FINISH_ROWS(a2, 16 * b + 4);
                FINISH_ROWS(a3, 16 * b + 6);
                FINISH_ROWS(a4, 16 * b + 8);
                FINISH_ROWS(a5, 16 * b + 10);
                FINISH_ROWS(a6, 16 * b + 12);
                FINISH_ROWS(a7, 16 * b + 14);
            }

            // Phase 2: S = S * exp(g_last) + K^T @ vd, 16 state rows per pass over the 64 steps.
            for (int b = 0; b < 8; ++b) {
                float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, a4 = {0}, a5 = {0}, a6 = {0}, a7 = {0};
                const int5 kc_first = {8 * b, 0, c, h, 0};
                __global__ void* p_next = gen_addr(kc_first, kn32);
                for (int r = 0; r < 64; r += 8) {
                    __global__ void* p_row = p_next;
                    MAC8(vd[r], p_row);
                    #pragma unroll
                    for (int i = 1; i < 8; ++i) {
                        const int5 kc = {8 * b, r + i, c, h, 0};
                        __global__ void* p = gen_addr(kc, kn32);
                        MAC8(vd[r + i], p);
                    }
                    const int5 kc_next = {8 * b, (r + 8) & 63, c, h, 0};
                    p_next = gen_addr(kc_next, kn32);
                }
                UPDATE_ROWS(a0, 16 * b);
                UPDATE_ROWS(a1, 16 * b + 2);
                UPDATE_ROWS(a2, 16 * b + 4);
                UPDATE_ROWS(a3, 16 * b + 6);
                UPDATE_ROWS(a4, 16 * b + 8);
                UPDATE_ROWS(a5, 16 * b + 10);
                UPDATE_ROWS(a6, 16 * b + 12);
                UPDATE_ROWS(a7, 16 * b + 14);
            }
        }

        for (int k = 0; k < DK; ++k) {
            const int5 uc = {0, k, h, write_slot, 0};
            v_f32_st_tnsr(uc, updated, cols[k]);
        }
    }
}
