// Gathers and dequantizes the selected rows of a chunk of tc tokens into BF16, K and V apart, tiled on K_top (by 64)
// and tc so Synapse SRAM-pipelines them into the batch_gemms. Rows past count[t0 + t] are zeroed to keep the MME inputs
// finite. The row index is the only scalar global load, read four rows ahead of its use and once for both halves.
// The scales are powers of two, so the upper half of an FP32 scale is that scale in BF16: the kernel reads the scales
// through a BF16 view, where LD_G broadcasts them without a conversion.
// Tensors (TPC order): values u8 [512, L_cache]; scales bf16 [8, L_cache] (the view of f32 [4, L_cache]); list i32
// [K_top, T]; count i32 [T]; k, v bf16 [256, K_top, tc]. Scalar: t0. Index space: [K_top / 64, tc].
#include "fp8.h"

// Row ROW of the cache dequantized into output row K.
// The next scale of a row: LD_G reads the 16 bits the address points at, and the FP32 intrinsic steps over the other
// half of the FP32 scale.
#define NEXT_SCALE(SP) (*(bfloat128*)&(float64){v_f32_ld_g_inc_b(&(SP))})

#define GATHER_ROW(ROW, K)                                                                                             \
    do {                                                                                                               \
        const int row_ = (ROW);                                                                                        \
        const int5 kc_ = {0, row_, 0, 0, 0};                                                                           \
        const int5 vc_ = {256, row_, 0, 0, 0};                                                                         \
        const int5 sc_ = {1, row_, 0, 0, 0};                                                                           \
        const int5 o0_ = {0, (K), tl, 0, 0};                                                                           \
        const int5 o1_ = {128, (K), tl, 0, 0};                                                                         \
        __global__ void* sp_ = gen_addr(sc_, scales);                                                                  \
        const bfloat128_pair_t k_ = yage_e4m3_unpack(v_u8_ld_tnsr_b(kc_, values, SW_L0CS));                           \
        const bfloat128 s0_ = NEXT_SCALE(sp_);                                                                         \
        const bfloat128 s1_ = NEXT_SCALE(sp_);                                                                         \
        v_bf16_st_tnsr(o0_, k, k_.v1 * s0_);                                                                           \
        v_bf16_st_tnsr(o1_, k, k_.v2 * s1_);                                                                           \
        const bfloat128_pair_t v_ = yage_e4m3_unpack(v_u8_ld_tnsr_b(vc_, values, SW_L0CS));                           \
        const bfloat128 s2_ = NEXT_SCALE(sp_);                                                                         \
        const bfloat128 s3_ = NEXT_SCALE(sp_);                                                                         \
        v_bf16_st_tnsr(o0_, v, v_.v1 * s2_);                                                                           \
        v_bf16_st_tnsr(o1_, v, v_.v2 * s3_);                                                                           \
    } while (0)

void main(tensor values, tensor scales, tensor list, tensor count, tensor k, tensor v, int t0)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const bfloat128 zero = 0;

    for (int tl = start[1]; tl < end[1]; ++tl) {
        const int t = t0 + tl;
        const int5 cc = {t, 0, 0, 0, 0};
        const int n = s_i32_ld_g((__global__ int*)gen_addr(cc, count));
        for (int kb = start[0]; kb < end[0]; ++kb) {
            const int k_begin = kb << 6;
            const int k_end = k_begin + 64;
            const int active_end = k_end < n ? k_end : n;
            const int5 lc = {k_begin, t, 0, 0, 0};
            __global__ int* lp = (__global__ int*)gen_addr(lc, list);
            if (active_end == k_end) {
                int r0 = s_i32_ld_g_inc(&lp, SW_PD);
                int r1 = s_i32_ld_g_inc(&lp, SW_PD);
                int r2 = s_i32_ld_g_inc(&lp, SW_PD);
                int r3 = s_i32_ld_g_inc(&lp, SW_PD);
                for (int i = k_begin; i < k_end; i += 4) {
                    // The tile's last four rows have no successors to read.
                    const int more = i + 4 < k_end;
                    const int n0 = s_i32_ld_g_inc(&lp, SW_PD, r0, more, 0);
                    const int n1 = s_i32_ld_g_inc(&lp, SW_PD, r1, more, 0);
                    const int n2 = s_i32_ld_g_inc(&lp, SW_PD, r2, more, 0);
                    const int n3 = s_i32_ld_g_inc(&lp, SW_PD, r3, more, 0);
                    GATHER_ROW(r0, i);
                    GATHER_ROW(r1, i + 1);
                    GATHER_ROW(r2, i + 2);
                    GATHER_ROW(r3, i + 3);
                    r0 = n0;
                    r1 = n1;
                    r2 = n2;
                    r3 = n3;
                }
                continue;
            }
            for (int i = k_begin; i < active_end; ++i) {
                GATHER_ROW(s_i32_ld_g_inc(&lp), i);
            }
            for (int i = active_end > k_begin ? active_end : k_begin; i < k_end; ++i) {
                const int5 o0 = {0, i, tl, 0, 0};
                const int5 o1 = {128, i, tl, 0, 0};
                v_bf16_st_tnsr(o0, k, zero);
                v_bf16_st_tnsr(o1, k, zero);
                v_bf16_st_tnsr(o0, v, zero);
                v_bf16_st_tnsr(o1, v, zero);
            }
        }
    }
}
