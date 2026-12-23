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

// Step 4m + N of the chunk: kn, kb and vb, and a zero query row (the queries are written after the keys).
#define KEY_STEP(N)                                                                                                    \
    do {                                                                                                               \
        const int5 oc_ = {0, 4 * m + (N), c, h, 0};                                                                    \
        const int5 bc_ = {beta_base + j, t, 0, 0, 0};                                                                  \
        const int5 vc_ = {v_base + j * DV, t, 0, 0, 0};                                                                \
        const float64 inv_ = FACTOR(inv_m, N);                                                                         \
        const float64 eg_ = FACTOR(eg_m, N);                                                                           \
        const float64 beta_ = v_f32_ld_g(gen_addr(bc_, gates));                                                        \
        float128 kf_ = v_convert_bf16_to_f32_all_b(k_rows[4 * m + (N)]);                                               \
        kf_.v1 *= inv_;                                                                                                \
        kf_.v2 *= inv_;                                                                                                \
        const bfloat128 kn_ = v_convert_f32_to_bf16_all_b(kf_);                                                        \
        v_bf16_st_tnsr(oc_, kn, kn_);                                                                                  \
        float128 kr_ = v_convert_bf16_to_f32_all_b(kn_);                                                               \
        kr_.v1 = (kr_.v1 * beta_) * eg_;                                                                               \
        kr_.v2 = (kr_.v2 * beta_) * eg_;                                                                               \
        v_bf16_st_tnsr(oc_, kb, v_convert_f32_to_bf16_all_b(kr_));                                                     \
        float128 vf_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(vc_, qkv));                                        \
        vf_.v1 *= beta_;                                                                                               \
        vf_.v2 *= beta_;                                                                                               \
        v_bf16_st_tnsr_partial(oc_, vb, v_convert_f32_to_bf16_all_b(vf_), 63, 0);                                      \
        v_bf16_st_tnsr(oc_, qn, zero);                                                                                 \
        NEXT_STEP();                                                                                                   \
    } while (0)

// Query slot 4m + N: the normalized query of token t_start + 4m + N, at its step. Slots past the chunk store nothing.
#define QUERY_STEP(N)                                                                                                  \
    do {                                                                                                               \
        const int step_ = q_first + 3 * (4 * m + (N));                                                                 \
        const int5 oc_ = {0, step_, c, h, 0};                                                                          \
        const float64 inv_ = FACTOR(inv_m, N);                                                                         \
        float128 qf_ = v_convert_bf16_to_f32_all_b(q_rows[4 * m + (N)]);                                               \
        qf_.v1 *= inv_;                                                                                                \
        qf_.v2 *= inv_;                                                                                                \
        v_bf16_st_tnsr(oc_, qn, v_convert_f32_to_bf16_all_b(qf_), 0, step_ < 64, 0);                                   \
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
                KEY_STEP(0);
                KEY_STEP(1);
                KEY_STEP(2);
                KEY_STEP(3);
            }

            for (int m = 0; m < Q_SLOTS / 4; ++m) {
                const uchar256 pick = (uchar256)(unsigned char)(0x80 | ((m & 8) << 2) | (m & 7));
                const float64 inv_m = v_f32_shuffle_b(q_inv, pick, 0, undefined_f32());
                QUERY_STEP(0);
                QUERY_STEP(1);
                QUERY_STEP(2);
                QUERY_STEP(3);
            }
        }
    }
}
