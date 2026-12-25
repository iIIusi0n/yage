// GDP core, token by token (docs/nemochonk/notes/gdp.md §4-6; design in docs/KERNELS.md), fused with the output gate
// and group RMSNorm. Per head h and token t, with the FP32 state S [64 (v), 128 (k)] and the gates of gdp_conv.c:
//   S *= alpha;  for j in 0..3: k = l2norm(k_j); S += beta_j (v_j - S k) k^T
//   o = bf16(S (l2norm(q) / sqrt(128)))
//   x = o * silu(gate);  out = bf16(x * rsqrt(mean(x^2) + eps) * norm)       (per head, 64 channels)
// l2norm(x) = x * rsqrt(sum(x^2) + 1e-6), applied as a factor after each dot with the raw BF16 key.
// A token's four passes (decay, three updates) share one copy of the code: decode runs this kernel cold. Nothing in
// the token loop is a scalar load (those block for about 45 cycles each).
// Tensors (TPC order): qkv bf16 [C, W, B] (conv output: q at h*128, k_j at 128H + h*384 + j*128, v_j at
// 512H + h*192 + j*64); proj bf16 [P, W, B] (the gate at gate_col + h*64); gates f32 [192, W, B] (alpha at ALPHA + h,
// beta_j at H + 3h + j); norm bf16 [H * 64]; slots i32 [2, B] (the slot read, the first slot written);
// state f32 [64, 128, H, S] (S^T: 64 value lanes per key column; the same memory as `updated`);
// out bf16 [H * 64, W, B]; updated f32 [64, 128, H, S] (the states after each of the window's last
// K = min(W, snapshots) tokens, in slots first, first + 1, ...; a member reads its head before writing).
// Scalars: gate_col, eps, snapshots. Index space: [H, B].
#include "common.h"
#include "silu.h"

#define DK 128
#define DV 64
#define QK_EPS 1e-6f
#define Q_SCALE 0.08838834764831845f
// The column of alpha in the gates (src/gdp.rs ALPHA).
#define ALPHA 128

// The head's state (one row of 64 value lanes per key column), the last pass's key broadcasts,
// and the current token's 4 preloaded keys + batched inv_norms (67 KiB VLM <= 80 KiB).
__local__ float64 cols[DK];
__local__ float64 keys[DK];
__local__ float128 tok_keys[4];
__local__ float64 tok_invs[4];

// A BF16 row of 128 as f32: element 2i + p in lane i of v1 (p = 0) or v2 (p = 1).
static inline float128 row128(tensor t, int e, int w, int b)
{
    const int5 c = {e, w, b, 0, 0};
    return v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, t));
}

// Compute rsqrt(sum(x_j^2) + QK_EPS) for 4 keys in one dual-group fold + one yage_rsqrt (bit-identical to 4x inv_norm).
static inline void batch_inv_norm4(float128 x0, float128 x1, float128 x2, float128 x3, uint64 odd_dual,
                                   uint64 high_dual, uchar256 own)
{
    const float64 s0 = v_f32_mac_b(x0.v2, x0.v2, x0.v1 * x0.v1);
    const float64 s1 = v_f32_mac_b(x1.v2, x1.v2, x1.v1 * x1.v1);
    const float64 s2 = v_f32_mac_b(x2.v2, x2.v2, x2.v1 * x2.v1);
    const float64 s3 = v_f32_mac_b(x3.v2, x3.v2, x3.v1 * x3.v1);
    const float64 k0 = v_f32_sel_eq_u32_b(odd_dual, 0, s0, s1);
    const float64 g0 = v_f32_sel_eq_u32_b(odd_dual, 0, s1, s0);
    const float64 k1 = v_f32_sel_eq_u32_b(odd_dual, 0, s2, s3);
    const float64 g1 = v_f32_sel_eq_u32_b(odd_dual, 0, s3, s2);
    const float64 e0 = k0 + v_f32_mov_dual_group_all_b(g0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), yage_undef_f32());
    const float64 e1 = k1 + v_f32_mov_dual_group_all_b(g1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), yage_undef_f32());
    const float64 kh = v_f32_sel_eq_u32_b(high_dual, 0, e0, e1);
    const float64 gh = v_f32_sel_eq_u32_b(high_dual, 0, e1, e0);
    float64 f = kh + v_f32_mov_dual_group_all_b(gh, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), yage_undef_f32());
    f += v_f32_mov_group_b(f, 0xffffffff, 63, yage_undef_f32());
    f += v_f32_shuffle_b(f, own ^ (unsigned char)1, 0, yage_undef_f32());
    f += v_f32_shuffle_b(f, own ^ (unsigned char)2, 0, yage_undef_f32());
    f += v_f32_shuffle_b(f, own ^ (unsigned char)4, 0, yage_undef_f32());
    const float64 inv4 = yage_rsqrt(f + QK_EPS);
    tok_invs[0] = v_f32_mov_dual_group_all_b(inv4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), yage_undef_f32());
    tok_invs[1] = v_f32_mov_dual_group_all_b(inv4, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), yage_undef_f32());
    tok_invs[2] = v_f32_mov_dual_group_all_b(inv4, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), yage_undef_f32());
    tok_invs[3] = v_f32_mov_dual_group_all_b(inv4, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), yage_undef_f32());
}

// 64 BF16 elements in linear lane order.
static inline float64 row64(tensor t, int e, int w, int b)
{
    const int5 c = {e, w, b, 0, 0};
    return yage_bf16_to_f32_linear(v_bf16_ld_tnsr_b(c, t)).v1;
}

// Element `lane` (0..2) of an f32 row from column e, in every lane, via load-slot LD_G broadcast (0 VPU ops).
static inline float64 f32_at(tensor t, int e, int w, int b, int lane)
{
    const int5 c = {e + lane, w, b, 0, 0};
    return v_f32_ld_g(gen_addr(c, t));
}

// Column i = 2 D + p of an iteration: k = 32 D + 2 l + p, element p of the key's pair 16 D + l.
#define COL(i) (32 * ((i) >> 1) + 2 * l + ((i) & 1))
#define LOAD(i)                                                                                                        \
    float64 c##i = cols[COL(i)];                                                                                       \
    const float64 k##i = keys[COL(i)];
// Split state update and dot across all 4 pairs so the 6-cycle MADD.X2 latency is fully hidden.
#define STATE_PAIR(i, j)                                                                                               \
    float128 p##i;                                                                                                     \
    p##i.v1 = c##i * scale;                                                                                            \
    p##i.v2 = c##j * scale;                                                                                            \
    p##i = v_f32_madd_x2_b(update, k##i, p##i, k##j);                                                                  \
    c##i = p##i.v1;                                                                                                    \
    c##j = p##i.v2;
#define DOT_PAIR(i, j, D)                                                                                              \
    const float64 d##i = v_f32_mov_dual_group_all_b(e0, 0xffffffff, D, D, D, D, MkWrA(3, 3, 3, 3), yage_undef_f32());  \
    const float64 d##j = v_f32_mov_dual_group_all_b(e1, 0xffffffff, D, D, D, D, MkWrA(3, 3, 3, 3), yage_undef_f32());  \
    {                                                                                                                  \
        float128 sums;                                                                                                 \
        sums.v1 = a##i;                                                                                                \
        sums.v2 = a##j;                                                                                                \
        sums = v_f32_madd_x2_b(p##i, d##i, sums, d##j);                                                                \
        a##i = sums.v1;                                                                                                \
        a##j = sums.v2;                                                                                                \
    }
#define STORE_COLS(i) cols[COL(i)] = c##i;
#define STORE_KEYS(i) keys[COL(i)] = d##i;

// One pass over the columns: s = s * scale + u * key[k] with the last pass's key (scale 1, or u = 0 for the decay),
// returns sum_k s * dot_key[k] and keeps dot_key's broadcasts for the next pass.
static inline float64 pass(float128 dot_key, float64 scale, float64 u)
{
    float128 update;
    update.v1 = u;
    update.v2 = u;
    float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int l = 0; l < 16; ++l) {
        const uchar256 mask = (uchar256)(unsigned char)(0x80 | ((l & 8) << 2) | (l & 7));
        LOAD(0) LOAD(1) LOAD(2) LOAD(3) LOAD(4) LOAD(5) LOAD(6) LOAD(7)
        const float64 e0 = v_f32_shuffle_b(dot_key.v1, mask, 0, yage_undef_f32());
        const float64 e1 = v_f32_shuffle_b(dot_key.v2, mask, 0, yage_undef_f32());
        STATE_PAIR(0, 1)
        STATE_PAIR(2, 3)
        STATE_PAIR(4, 5)
        STATE_PAIR(6, 7)
        DOT_PAIR(0, 1, 0)
        DOT_PAIR(2, 3, 1)
        DOT_PAIR(4, 5, 2)
        DOT_PAIR(6, 7, 3)
        STORE_COLS(0) STORE_COLS(1) STORE_COLS(2) STORE_COLS(3) STORE_COLS(4) STORE_COLS(5) STORE_COLS(6) STORE_COLS(7)
        STORE_KEYS(0) STORE_KEYS(1) STORE_KEYS(2) STORE_KEYS(3) STORE_KEYS(4) STORE_KEYS(5) STORE_KEYS(6) STORE_KEYS(7)
    }
    return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

void main(tensor qkv, tensor proj, tensor gates, tensor norm, tensor slots, tensor state, tensor out, tensor updated,
          int gate_col, float eps, int snapshots)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int heads = get_dim_size(norm, 0) / DV;
    const int window = get_dim_size(qkv, 1);
    const int k_col = heads * DK;
    const int v_col = heads * DK * 4;
    const uint64 lane = read_lane_id_4b_b();
    const uint64 odd_dual = lane & 16u;
    const uint64 high_dual = lane & 32u;
    const uchar256 lane_b = read_lane_id_1b_b() >> 2;
    const uchar256 own = (unsigned char)0x80 | ((lane_b & (unsigned char)8) << 2) | (lane_b & (unsigned char)7);

    for (int b = start[1]; b < end[1]; ++b) {
        const int5 bc = {0, b, 0, 0, 0};
        const int slot = s_i32_ld_g((__global__ int*)gen_addr(bc, slots));
        const int5 fc = {1, b, 0, 0, 0};
        const int first = s_i32_ld_g((__global__ int*)gen_addr(fc, slots));
        const int kept = window - (snapshots < window ? snapshots : window);
        for (int h = start[0]; h < end[0]; ++h) {
            const int q = h * DK;
            const int k0 = k_col + h * 3 * DK;
            const int v0 = v_col + h * 3 * DV;
            const int beta0 = heads + 3 * h;
            int5 sc = {0, 0, h, slot, 0};
            for (int k = 0; k < DK; ++k) {
                sc[1] = k;
                cols[k] = v_f32_ld_tnsr_b(sc, state, SW_L0CS);
                keys[k] = 0.0f;
            }
            const int5 nc = {h * DV, 0, 0, 0, 0};
            const float64 weight = yage_bf16_to_f32_linear(v_bf16_ld_tnsr_b(nc, norm)).v1;

            for (int t = 0; t < window; ++t) {
                const float128 rk0 = row128(qkv, k0, t, b);
                const float128 rk1 = row128(qkv, k0 + DK, t, b);
                const float128 rk2 = row128(qkv, k0 + 2 * DK, t, b);
                const float128 rq = row128(qkv, q, t, b);
                tok_keys[0] = rk0;
                tok_keys[1] = rk1;
                tok_keys[2] = rk2;
                tok_keys[3] = rq;
                batch_inv_norm4(rk0, rk1, rk2, rq, odd_dual, high_dual, own);
                float64 u = 0.0f;
                float64 scale = f32_at(gates, ALPHA + h, t, b, 0);
                float64 o = 0.0f;
#pragma nounroll
                for (int j = 0; j < 4; ++j) {
                    const float128 key = tok_keys[j];
                    const float64 inv = tok_invs[j];
                    const float64 dot = pass(key, scale, u);
                    scale = 1.0f;
                    if (j == 3) {
                        o = dot * (inv * Q_SCALE);
                        break;
                    }
                    const float64 beta = f32_at(gates, beta0, t, b, j);
                    // S += beta (v - S k^) k^T = (beta (v - S k^) inv) k^T with the raw key k.
                    u = ((row64(qkv, v0 + j * DV, t, b) - (dot * inv)) * beta) * inv;
                }

                const float64 z = row64(proj, gate_col + h * DV, t, b);
                const float64 x = yage_round_bf16(o) * (z * yage_gdp_sigmoid(z));
                const float64 variance = yage_lane_sum(x * x) * (1.0f / DV);
                const float64 y = (x * yage_rsqrt(variance + eps)) * weight;
                const int5 oc = {h * DV, t, b, 0, 0};
                v_bf16_st_tnsr_partial(oc, out, yage_f32_to_bf16_lo64(y), 63, 0);
                if (t >= kept) {
                    int5 uc = {0, 0, h, first + t - kept, 0};
                    for (int k = 0; k < DK; ++k) {
                        uc[1] = k;
                        v_f32_st_tnsr(uc, updated, cols[k]);
                    }
                }
            }
        }
    }
}
