// Chunked GDP prefill (Hopper FLA), stage 1: expands W tokens (3*W steps, a multiple of 64) into C = 3*W/64 chunks of
// 64 steps per head: L2-normalized BF16 qn (on steps j = 2, zero elsewhere) and kn, kb = bf16((kn*beta)*exp(gamma)),
// vb = bf16(v*beta), the chunk-local cumulative log decay gamma, beta per step and decay = exp(gamma_last - gamma).
// Tensors (TPC order): qkv bf16 [C_conv, W, 1]; gates f32 [192, W, 1]; qn, kn, kb bf16 [128, 64, C, H];
// vb bf16 [64, 64, C, H]; gamma, beta_e, decay f32 [64, C, H]. Index space: [C, H].
#include "common.h"

#define DK 128
#define DV 64
#define QK_EPS 1e-6f
#define LOG_DECAY 160
// Query slots per chunk: 21 or 22 of its steps have j = 2.
#define Q_SLOTS 24

__local__ bfloat128 k_rows[64];        // 16 KiB: the chunk's raw key rows
__local__ bfloat128 q_rows[Q_SLOTS];   // 6 KiB: its raw query rows

static inline float64 undefined_f32(void)
{
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 x;
    return x;
#pragma clang diagnostic pop
}

// All four dual groups of the result hold the sum of the four dual groups of `x`, lane by lane.
static inline float64 fold_dual_groups(float64 x)
{
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), undefined_f32());
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), undefined_f32());
    return x;
}

// Sum of squares of four BF16 rows, added in the order of `yage_lane_sum`: every lane of dual group n holds the sum
// of row n. `fold8`, `fold4`, `fold2` and `fold1` are shuffle masks that read the lane 8, 4, 2 and 1 lanes away inside
// a dual group.
#define SUMSQ4(OUT, X0, X1, X2, X3)                                                                                    \
    do {                                                                                                               \
        const float128 zero_ = {0};                                                                                    \
        const float128 s0_ = v_bf16_mac_acc32_b((X0), (X0), zero_, (e_no_negation) << 1);                              \
        const float128 s1_ = v_bf16_mac_acc32_b((X1), (X1), zero_, (e_no_negation) << 1);                              \
        const float128 s2_ = v_bf16_mac_acc32_b((X2), (X2), zero_, (e_no_negation) << 1);                              \
        const float128 s3_ = v_bf16_mac_acc32_b((X3), (X3), zero_, (e_no_negation) << 1);                              \
        const float64 r0_ = fold_dual_groups(s0_.v1 + s0_.v2);                                                         \
        const float64 r1_ = fold_dual_groups(s1_.v1 + s1_.v2);                                                         \
        const float64 r2_ = fold_dual_groups(s2_.v1 + s2_.v2);                                                         \
        const float64 r3_ = fold_dual_groups(s3_.v1 + s3_.v2);                                                         \
        float64 p_ = v_f32_sel_less_i32_b(lane_id, 48, r2_, r3_);                                                      \
        p_ = v_f32_sel_less_i32_b(lane_id, 32, r1_, p_);                                                               \
        p_ = v_f32_sel_less_i32_b(lane_id, 16, r0_, p_);                                                               \
        p_ += v_f32_shuffle_b(p_, fold8, 0, undefined_f32());                                                          \
        p_ += v_f32_shuffle_b(p_, fold1, 0, undefined_f32());                                                          \
        p_ += v_f32_shuffle_b(p_, fold2, 0, undefined_f32());                                                          \
        p_ += v_f32_shuffle_b(p_, fold4, 0, undefined_f32());                                                          \
        (OUT) = p_;                                                                                                    \
    } while (0)

// The factor of step 4m + N from a vector whose dual groups each hold the factor of one of the four steps.
#define FACTOR(X, N) v_f32_mov_dual_group_all_b((X), 0xffffffff, N, N, N, N, MkWrA(3, 3, 3, 3), undefined_f32())

// Advances (t, j) to the next step without a branch.
#define NEXT_STEP()                                                                                                    \
    do {                                                                                                               \
        const int wrap_ = j == 2;                                                                                      \
        t += wrap_;                                                                                                    \
        j = wrap_ ? 0 : j + 1;                                                                                         \
    } while (0)

// Steps 4m .. 4m + 3 of the chunk, interleaved by phase across all 4 steps so every convert/mul hides latency.
#define KEY_STEP4()                                                                                                    \
    do {                                                                                                               \
        const int t0_ = t, j0_ = j; NEXT_STEP();                                                                       \
        const int t1_ = t, j1_ = j; NEXT_STEP();                                                                       \
        const int t2_ = t, j2_ = j; NEXT_STEP();                                                                       \
        const int t3_ = t, j3_ = j; NEXT_STEP();                                                                       \
        const float64 inv0_ = FACTOR(inv_m, 0);                                                                        \
        const float64 inv1_ = FACTOR(inv_m, 1);                                                                        \
        const float64 inv2_ = FACTOR(inv_m, 2);                                                                        \
        const float64 inv3_ = FACTOR(inv_m, 3);                                                                        \
        const float64 beta0_ = v_f32_ld_g(gen_addr((int5){beta_base + j0_, t0_, 0, 0, 0}, gates));                     \
        const float64 beta1_ = v_f32_ld_g(gen_addr((int5){beta_base + j1_, t1_, 0, 0, 0}, gates));                     \
        const float64 beta2_ = v_f32_ld_g(gen_addr((int5){beta_base + j2_, t2_, 0, 0, 0}, gates));                     \
        const float64 beta3_ = v_f32_ld_g(gen_addr((int5){beta_base + j3_, t3_, 0, 0, 0}, gates));                     \
        float128 kf0_ = v_convert_bf16_to_f32_all_b(k_rows[4 * m + 0]);                                                \
        float128 kf1_ = v_convert_bf16_to_f32_all_b(k_rows[4 * m + 1]);                                                \
        float128 kf2_ = v_convert_bf16_to_f32_all_b(k_rows[4 * m + 2]);                                                \
        float128 kf3_ = v_convert_bf16_to_f32_all_b(k_rows[4 * m + 3]);                                                \
        kf0_.v1 *= inv0_; kf1_.v1 *= inv1_; kf2_.v1 *= inv2_; kf3_.v1 *= inv3_;                                        \
        kf0_.v2 *= inv0_; kf1_.v2 *= inv1_; kf2_.v2 *= inv2_; kf3_.v2 *= inv3_;                                        \
        const bfloat128 kn0_ = v_convert_f32_to_bf16_all_b(kf0_);                                                      \
        const bfloat128 kn1_ = v_convert_f32_to_bf16_all_b(kf1_);                                                      \
        const bfloat128 kn2_ = v_convert_f32_to_bf16_all_b(kf2_);                                                      \
        const bfloat128 kn3_ = v_convert_f32_to_bf16_all_b(kf3_);                                                      \
        const int5 oc0_ = {0, 4 * m + 0, c, h, 0};                                                                     \
        const int5 oc1_ = {0, 4 * m + 1, c, h, 0};                                                                     \
        const int5 oc2_ = {0, 4 * m + 2, c, h, 0};                                                                     \
        const int5 oc3_ = {0, 4 * m + 3, c, h, 0};                                                                     \
        v_bf16_st_tnsr(oc0_, kn, kn0_);                                                                                \
        v_bf16_st_tnsr(oc1_, kn, kn1_);                                                                                \
        v_bf16_st_tnsr(oc2_, kn, kn2_);                                                                                \
        v_bf16_st_tnsr(oc3_, kn, kn3_);                                                                                \
        const float64 eg0_ = FACTOR(eg_m, 0);                                                                          \
        const float64 eg1_ = FACTOR(eg_m, 1);                                                                          \
        const float64 eg2_ = FACTOR(eg_m, 2);                                                                          \
        const float64 eg3_ = FACTOR(eg_m, 3);                                                                          \
        float128 kr0_ = v_convert_bf16_to_f32_all_b(kn0_);                                                             \
        float128 kr1_ = v_convert_bf16_to_f32_all_b(kn1_);                                                             \
        float128 kr2_ = v_convert_bf16_to_f32_all_b(kn2_);                                                             \
        float128 kr3_ = v_convert_bf16_to_f32_all_b(kn3_);                                                             \
        kr0_.v1 *= beta0_; kr1_.v1 *= beta1_; kr2_.v1 *= beta2_; kr3_.v1 *= beta3_;                                    \
        kr0_.v2 *= beta0_; kr1_.v2 *= beta1_; kr2_.v2 *= beta2_; kr3_.v2 *= beta3_;                                    \
        kr0_.v1 *= eg0_;   kr1_.v1 *= eg1_;   kr2_.v1 *= eg2_;   kr3_.v1 *= eg3_;                                      \
        kr0_.v2 *= eg0_;   kr1_.v2 *= eg1_;   kr2_.v2 *= eg2_;   kr3_.v2 *= eg3_;                                      \
        v_bf16_st_tnsr(oc0_, kb, v_convert_f32_to_bf16_all_b(kr0_));                                                   \
        v_bf16_st_tnsr(oc1_, kb, v_convert_f32_to_bf16_all_b(kr1_));                                                   \
        v_bf16_st_tnsr(oc2_, kb, v_convert_f32_to_bf16_all_b(kr2_));                                                   \
        v_bf16_st_tnsr(oc3_, kb, v_convert_f32_to_bf16_all_b(kr3_));                                                   \
        float128 vf0_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){v_base + j0_ * DV, t0_, 0, 0, 0}, qkv));   \
        float128 vf1_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){v_base + j1_ * DV, t1_, 0, 0, 0}, qkv));   \
        float128 vf2_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){v_base + j2_ * DV, t2_, 0, 0, 0}, qkv));   \
        float128 vf3_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){v_base + j3_ * DV, t3_, 0, 0, 0}, qkv));   \
        vf0_.v1 *= beta0_; vf1_.v1 *= beta1_; vf2_.v1 *= beta2_; vf3_.v1 *= beta3_;                                    \
        vf0_.v2 *= beta0_; vf1_.v2 *= beta1_; vf2_.v2 *= beta2_; vf3_.v2 *= beta3_;                                    \
        v_bf16_st_tnsr_partial(oc0_, vb, v_convert_f32_to_bf16_all_b(vf0_), 63, 0);                                    \
        v_bf16_st_tnsr_partial(oc1_, vb, v_convert_f32_to_bf16_all_b(vf1_), 63, 0);                                    \
        v_bf16_st_tnsr_partial(oc2_, vb, v_convert_f32_to_bf16_all_b(vf2_), 63, 0);                                    \
        v_bf16_st_tnsr_partial(oc3_, vb, v_convert_f32_to_bf16_all_b(vf3_), 63, 0);                                    \
        v_bf16_st_tnsr(oc0_, qn, zero);                                                                                \
        v_bf16_st_tnsr(oc1_, qn, zero);                                                                                \
        v_bf16_st_tnsr(oc2_, qn, zero);                                                                                \
        v_bf16_st_tnsr(oc3_, qn, zero);                                                                                \
    } while (0)

// Query slots 4m .. 4m + 3 interleaved by phase.
#define QUERY_STEP4()                                                                                                  \
    do {                                                                                                               \
        const int s0_ = q_first + 3 * (4 * m + 0);                                                                     \
        const int s1_ = q_first + 3 * (4 * m + 1);                                                                     \
        const int s2_ = q_first + 3 * (4 * m + 2);                                                                     \
        const int s3_ = q_first + 3 * (4 * m + 3);                                                                     \
        const float64 inv0_ = FACTOR(inv_m, 0);                                                                        \
        const float64 inv1_ = FACTOR(inv_m, 1);                                                                        \
        const float64 inv2_ = FACTOR(inv_m, 2);                                                                        \
        const float64 inv3_ = FACTOR(inv_m, 3);                                                                        \
        float128 qf0_ = v_convert_bf16_to_f32_all_b(q_rows[4 * m + 0]);                                                \
        float128 qf1_ = v_convert_bf16_to_f32_all_b(q_rows[4 * m + 1]);                                                \
        float128 qf2_ = v_convert_bf16_to_f32_all_b(q_rows[4 * m + 2]);                                                \
        float128 qf3_ = v_convert_bf16_to_f32_all_b(q_rows[4 * m + 3]);                                                \
        qf0_.v1 *= inv0_; qf1_.v1 *= inv1_; qf2_.v1 *= inv2_; qf3_.v1 *= inv3_;                                        \
        qf0_.v2 *= inv0_; qf1_.v2 *= inv1_; qf2_.v2 *= inv2_; qf3_.v2 *= inv3_;                                        \
        v_bf16_st_tnsr((int5){0, s0_, c, h, 0}, qn, v_convert_f32_to_bf16_all_b(qf0_), 0, s0_ < 64, 0);                \
        v_bf16_st_tnsr((int5){0, s1_, c, h, 0}, qn, v_convert_f32_to_bf16_all_b(qf1_), 0, s1_ < 64, 0);                \
        v_bf16_st_tnsr((int5){0, s2_, c, h, 0}, qn, v_convert_f32_to_bf16_all_b(qf2_), 0, s2_ < 64, 0);                \
        v_bf16_st_tnsr((int5){0, s3_, c, h, 0}, qn, v_convert_f32_to_bf16_all_b(qf3_), 0, s3_ < 64, 0);                \
    } while (0)

// Raw key row 4m + N into local memory.
#define LOAD_KEY(N)                                                                                                    \
    do {                                                                                                               \
        const int5 kc_ = {k_base + j * DK, t, 0, 0, 0};                                                                \
        k_rows[4 * m + (N)] = v_bf16_ld_tnsr_b(kc_, qkv);                                                              \
        NEXT_STEP();                                                                                                   \
    } while (0)

// Raw query row of slot 4m + N into local memory (the last chunk's spare slots repeat the last token).
#define LOAD_QUERY(N)                                                                                                  \
    do {                                                                                                               \
        const int token_ = t_start + 4 * m + (N);                                                                      \
        const int5 qc_ = {q_base, token_ < last_token ? token_ : last_token, 0, 0, 0};                                 \
        q_rows[4 * m + (N)] = v_bf16_ld_tnsr_b(qc_, qkv);                                                              \
    } while (0)

void main(tensor qkv, tensor gates, tensor qn, tensor kn, tensor kb, tensor vb, tensor gamma, tensor beta_e,
          tensor decay)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int heads = get_dim_size(qn, 3);
    const int last_token = get_dim_size(qkv, 1) - 1;
    const int k_col = heads * DK;
    const int v_col = heads * DK * 4;
    const bfloat128 zero = 0;
    const int64 lane_id = as_int64(read_lane_id_4b_b());
    const int64 lane_in_dg = lane_id & 15;

    // Shuffle masks: bit 7 enables, bit 5 picks the 8-lane group, bits 0-2 the element.
    const uchar256 lane_b = read_lane_id_1b_b() >> 2;
    const uchar256 own = (unsigned char)0x80 | ((lane_b & (unsigned char)8) << 2) | (lane_b & (unsigned char)7);
    const uchar256 fold8 = own ^ (unsigned char)0x20;
    const uchar256 fold4 = own ^ (unsigned char)4;
    const uchar256 fold2 = own ^ (unsigned char)2;
    const uchar256 fold1 = own ^ (unsigned char)1;

    for (int h = start[1]; h < end[1]; ++h) {
        const int q_base = h * DK;
        const int k_base = k_col + h * 3 * DK;
        const int v_base = v_col + h * 3 * DV;
        const int beta_base = heads + 3 * h;
        for (int c = start[0]; c < end[0]; ++c) {
            const int step0 = c << 6;
            const int t_start = step0 / 3;
            const int j_start = step0 - 3 * t_start;

            // Gates, token by token: gamma and beta in step order, and gamma also in the order of the reciprocal
            // norms. Token n covers steps 3n - j_start + {0, 1, 2}; those outside the chunk match no lane.
            float64 g_acc = 0.0f;
            float64 g_steps = 0.0f;
            float64 g_groups = 0.0f;
            float64 b_steps = 0.0f;
            for (int n = 0; n < 22; ++n) {
                const int token = t_start + n < last_token ? t_start + n : last_token;
                const int i0 = 3 * n - j_start;
                const int5 gc = {LOG_DECAY + h, token, 0, 0, 0};
                const int5 bc = {beta_base, token, 0, 0, 0};
                __global__ void* bp = gen_addr(bc, gates);
                // The chunk may start after a token's first step, whose decay then belongs to the chunk before.
                g_acc = v_f32_add_b(g_acc, v_f32_ld_g(gen_addr(gc, gates)), 0, g_acc, i0 >= 0, 0);
                g_steps = v_f32_sel_less_i32_b(lane_id, i0, g_steps, g_acc);
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const int i = i0 + s;
                    // Lane (i & 3) * 16 + i / 4, or no lane for a step outside the chunk.
                    const int lane = ((i & 3) << 4) | (i >> 2) | ((63 - i) >> 31);
                    g_groups = v_f32_sel_eq_i32_b(lane_id, lane, g_acc, g_groups);
                    b_steps = v_f32_sel_eq_i32_b(lane_id, i, v_f32_ld_g_inc_b(&bp), b_steps);
                }
            }
            const int5 sc = {0, c, h, 0, 0};
            v_f32_st_tnsr(sc, gamma, g_steps);
            v_f32_st_tnsr(sc, beta_e, b_steps);
            v_f32_st_tnsr(sc, decay, yage_exp(g_acc - g_steps));
            const float64 eg = yage_exp(g_groups);

            // Sums of squares of the 64 keys and of the queries: slot n is token t_start + n, whose step j = 2 is
            // q_first + 3n.
            int t = t_start;
            int j = j_start;
            float64 k_sums = 0.0f;
            for (int m = 0; m < 16; ++m) {
                LOAD_KEY(0);
                LOAD_KEY(1);
                LOAD_KEY(2);
                LOAD_KEY(3);
                float64 sums;
                SUMSQ4(sums, k_rows[4 * m], k_rows[4 * m + 1], k_rows[4 * m + 2], k_rows[4 * m + 3]);
                k_sums = v_f32_sel_eq_i32_b(lane_in_dg, m, sums, k_sums);
            }
            const int q_first = 2 - j_start;
            float64 q_sums = 1.0f;
            for (int m = 0; m < Q_SLOTS / 4; ++m) {
                LOAD_QUERY(0);
                LOAD_QUERY(1);
                LOAD_QUERY(2);
                LOAD_QUERY(3);
                float64 sums;
                SUMSQ4(sums, q_rows[4 * m], q_rows[4 * m + 1], q_rows[4 * m + 2], q_rows[4 * m + 3]);
                q_sums = v_f32_sel_eq_i32_b(lane_in_dg, m, sums, q_sums);
            }
            const float64 k_inv = yage_rsqrt(k_sums + QK_EPS);
            const float64 q_inv = yage_rsqrt(q_sums + QK_EPS);

            t = t_start;
            j = j_start;
            for (int m = 0; m < 16; ++m) {
                const uchar256 pick = (uchar256)(unsigned char)(0x80 | ((m & 8) << 2) | (m & 7));
                const float64 inv_m = v_f32_shuffle_b(k_inv, pick, 0, undefined_f32());
                const float64 eg_m = v_f32_shuffle_b(eg, pick, 0, undefined_f32());
                KEY_STEP4();
            }

            for (int m = 0; m < Q_SLOTS / 4; ++m) {
                const uchar256 pick = (uchar256)(unsigned char)(0x80 | ((m & 8) << 2) | (m & 7));
                const float64 inv_m = v_f32_shuffle_b(q_inv, pick, 0, undefined_f32());
                QUERY_STEP4();
            }
        }
    }
}
