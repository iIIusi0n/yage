// GDP front: the short convolution and the gates (design in docs/KERNELS.md).
// Convolution, depthwise, width 4, no bias, summed in FP32 in tap order, silu(a) = a / (1 + exp(-a)):
//   out[t, c] = bf16(silu(x[t-3, c] w[0, c] + x[t-2, c] w[1, c] + x[t-1, c] w[2, c] + x[t, c] w[3, c]))
// Rows before the window come from the conv state. The state after each of the window's last K = min(W, snapshots)
// tokens (its last three raw rows) goes to slots first, first + 1, ..., so a sequence can resume after any of them.
// Gates in FP32 from the BF16 logits (decay logits [0, H), beta logits [H, 4H)):
//   gates[ALPHA + h]  = alpha = exp(-exp(A_log[h]) * softplus(decay_logit[h] + dt_bias[h]))   (softplus threshold 20)
//   gates[H + 3h + j] = beta  = sigmoid(beta_logit[3h + j])
// Tensors (TPC order): x bf16 [Cx, W, B] (channels [0, C) are q|k|v, [logit_col, logit_col + 4H) the logits);
// weight bf16 [C, 4] (column 3 multiplies the current token); slots i32 [2, B] (the slot read, the first slot
// written); state bf16 [C, 3, S] (raw rows t-3, t-2, t-1; the same memory as `updated`); a_log, dt_bias f32 [H];
// out bf16 [C, W, B]; gates f32 [192, W, B] (4H <= 128); updated bf16 [C, 3, S]. Scalars: logit_col, snapshots.
// Index space: [C / 128 + 3, ceil(W / TILE), B]: member (g, u, b) convolves channels [128 g, 128 g + 128) of token
// tile u of sequence b, or for g = C / 128 + p computes gate part p. Token tile 0's members read the conv state and
// write the snapshots: the read slot may be among the written ones, so a member's own loads come before its stores.
#include "common.h"
#include "silu.h"

// Two-way interleaved conv_silu with even/odd polynomial split (4 independent MAC chains: hides MAC latency).
static inline float128 conv_silu2(float128 a)
{
    const float64 x0 = a.v1, x1 = a.v2;
    const float64 z0 = v_f32_max_b(v_f32_min_b(-x0, 92.0f), -18.0f);
    const float64 z1 = v_f32_max_b(v_f32_min_b(-x1, 92.0f), -18.0f);
    const float64 rint0 = v_f32_mac_b(z0, 1.4426950408889634f, 12582912.0f);
    const float64 rint1 = v_f32_mac_b(z1, 1.4426950408889634f, 12582912.0f);
    const float64 n0 = rint0 - 12582912.0f;
    const float64 n1 = rint1 - 12582912.0f;
    const float64 r0 = v_f32_mac_b(n0, -0.69314718056f, z0);
    const float64 r1 = v_f32_mac_b(n1, -0.69314718056f, z1);
    const float64 q0 = r0 * r0;
    const float64 q1 = r1 * r1;
    float64 e0 = v_f32_mac_b(q0, 1.0f / 720, 1.0f / 24);
    float64 e1 = v_f32_mac_b(q1, 1.0f / 720, 1.0f / 24);
    float64 o0 = v_f32_mac_b(q0, 1.0f / 5040, 1.0f / 120);
    float64 o1 = v_f32_mac_b(q1, 1.0f / 5040, 1.0f / 120);
    e0 = v_f32_mac_b(q0, e0, 0.5f);
    e1 = v_f32_mac_b(q1, e1, 0.5f);
    o0 = v_f32_mac_b(q0, o0, 1.0f / 6);
    o1 = v_f32_mac_b(q1, o1, 1.0f / 6);
    e0 = v_f32_mac_b(q0, e0, 1.0f);
    e1 = v_f32_mac_b(q1, e1, 1.0f);
    o0 = v_f32_mac_b(q0, o0, 1.0f);
    o1 = v_f32_mac_b(q1, o1, 1.0f);
    const float64 p0 = v_f32_mac_b(r0, o0, e0);
    const float64 p1 = v_f32_mac_b(r1, o1, e1);
    const float64 scale0 = as_float64((as_uint64(rint0) + 119u) << 23);
    const float64 scale1 = as_float64((as_uint64(rint1) + 119u) << 23);
    const float64 d0 = v_f32_mac_b(scale0, p0, 1.0f / 256);
    const float64 d1 = v_f32_mac_b(scale1, p1, 1.0f / 256);
    float64 inv0 = as_float64((int64)0x7ef311c3 - as_int64(d0));
    float64 inv1 = as_float64((int64)0x7ef311c3 - as_int64(d1));
    const float64 t0a = v_f32_mac_b(-d0, inv0, 2.0f);
    const float64 t1a = v_f32_mac_b(-d1, inv1, 2.0f);
    inv0 *= t0a;
    inv1 *= t1a;
    const float64 t0b = v_f32_mac_b(-d0, inv0, 2.0f);
    const float64 t1b = v_f32_mac_b(-d1, inv1, 2.0f);
    inv0 *= t0b;
    inv1 *= t1b;
    const float64 t0c = v_f32_mac_b(-d0, inv0, 2.0f);
    const float64 t1c = v_f32_mac_b(-d1, inv1, 2.0f);
    inv0 *= t0c;
    inv1 *= t1c;
    float128 out;
    out.v1 = v_f32_sel_less_f32_b(x0, -92.0f, 0.0f, (x0 * (1.0f / 256)) * inv0);
    out.v2 = v_f32_sel_less_f32_b(x1, -92.0f, 0.0f, (x1 * (1.0f / 256)) * inv1);
    return out;
}

#define TILE 32
// The column of alpha in the gates (src/gdp.rs ALPHA).
#define ALPHA 128

// Gate part `part` of tokens [t0, t1) of sequence b: 0 alpha, 1 and 2 the sigmoid of logits [0, 64) and [64, 128),
// in linear lane order (lane = logit index).
static inline void gates_of(tensor x, tensor a_log, tensor dt_bias, tensor gates, int logit_col, int part, int t0,
                            int t1, int b)
{
    const int5 hc = {0, 0, 0, 0, 0};
    if (part == 0) {
        // Lanes past H read the tensors' zero padding; their results are discarded.
        const float64 rate = -yage_exp(v_f32_ld_tnsr_b(hc, a_log));
        const float64 bias = v_f32_ld_tnsr_b(hc, dt_bias);
        for (int t = t0; t < t1; ++t) {
            int5 c = {logit_col, t, b, 0, 0};
            const float64 logits = yage_bf16_to_f32_linear(v_bf16_ld_tnsr_b(c, x)).v1;
            const float64 decay = rate * yage_softplus(logits + bias);
            const float64 alpha = yage_exp(decay);
            // Lanes 0..31 (128..159): alpha; lanes 32..63 (160..191): log_decay for chunked prefill.
            const float64 g = v_f32_mov_dual_group_all_b(decay, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), alpha);
            c[0] = ALPHA;
            v_f32_st_tnsr(c, gates, g);
        }
    } else {
        const int from = part == 2 ? 64 : 0;
        for (int t = t0; t < t1; ++t) {
            int5 c = {logit_col + from, t, b, 0, 0};
            const float64 logits = yage_bf16_to_f32_linear(v_bf16_ld_tnsr_b(c, x)).v1;
            const float64 g = yage_gdp_sigmoid(logits);
            c[0] = from;
            v_f32_st_tnsr(c, gates, g);
        }
    }
}

// One output row: silu of the taps' products summed in FP32 in tap order (BF16 products are exact in FP32).
static inline bfloat128 conv_row(bfloat128 r0, bfloat128 r1, bfloat128 r2, bfloat128 r3, bfloat128 w0, bfloat128 w1,
                                 bfloat128 w2, bfloat128 w3)
{
    float128 acc = v_bf16_mul_acc32_b(r0, w0);
    acc = v_bf16_mac_acc32_b(r1, w1, acc, (e_no_negation) << 1);
    acc = v_bf16_mac_acc32_b(r2, w2, acc, (e_no_negation) << 1);
    acc = v_bf16_mac_acc32_b(r3, w3, acc, (e_no_negation) << 1);
    return v_convert_f32_to_bf16_all_b(conv_silu2(acc));
}

static inline bfloat128 load_row(tensor x, int c0, int t, int b)
{
    const int5 c = {c0, t, b, 0, 0};
    return v_bf16_ld_tnsr_b(c, x);
}

#ifdef YAGE_CONV_DECODE
static inline void conv_tile_decode(tensor x, tensor weight, tensor slots, tensor state, tensor out, tensor updated,
                                    int tile, int window, int kept, int b)
{
    const int c0 = tile << 7;
    int5 wc = {c0, 0, 0, 0, 0};
    const bfloat128 w0 = v_bf16_ld_tnsr_b(wc, weight);
    wc[1] = 1;
    const bfloat128 w1 = v_bf16_ld_tnsr_b(wc, weight);
    wc[1] = 2;
    const bfloat128 w2 = v_bf16_ld_tnsr_b(wc, weight);
    wc[1] = 3;
    const bfloat128 w3 = v_bf16_ld_tnsr_b(wc, weight);

    const int5 bc = {0, b, 0, 0, 0};
    const int slot = s_i32_ld_g((__global__ int*)gen_addr(bc, slots));
    const int5 fc = {1, b, 0, 0, 0};
    const int first = s_i32_ld_g((__global__ int*)gen_addr(fc, slots));
    int5 sc = {c0, 0, slot, 0, 0};
    bfloat128 r0 = v_bf16_ld_tnsr_b(sc, state);
    sc[1] = 1;
    bfloat128 r1 = v_bf16_ld_tnsr_b(sc, state);
    sc[1] = 2;
    bfloat128 r2 = v_bf16_ld_tnsr_b(sc, state);
    const bfloat128 s1 = r1, s2 = r2;

    for (int t = 0; t < window; ++t) {
        const bfloat128 r3 = load_row(x, c0, t, b);
        const int5 oc = {c0, t, b, 0, 0};
        v_bf16_st_tnsr(oc, out, conv_row(r0, r1, r2, r3, w0, w1, w2, w3));
        r0 = r1;
        r1 = r2;
        r2 = r3;
    }

    for (int t = kept; t < window; ++t) {
        for (int k = 0; k < 3; ++k) {
            const int row = t - 2 + k;
            const bfloat128 v = row >= 0 ? load_row(x, c0, row, b) : (row == -1 ? s2 : s1);
            const int5 uc = {c0, k, first + t - kept, 0, 0};
            v_bf16_st_tnsr(uc, updated, v);
        }
    }
}

void main(tensor x, tensor weight, tensor slots, tensor state, tensor a_log, tensor dt_bias, tensor out, tensor gates,
          tensor updated, int logit_col, int snapshots, int tpcs)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int window = get_dim_size(x, 1);
    const int batch = get_dim_size(x, 2);
    const int tiles = get_dim_size(out, 0) >> 7;
    const int kept = window - (snapshots < window ? snapshots : window);
    // Weighted work-list across `tpcs`: per sequence, part 0 (alpha: softplus + 2 exp) has weight 4, parts 1..2
    // (beta sigmoids) weight 1 each, and each 128-channel conv tile weight 1. Keeps alpha isolated from full conv
    // loads so every TPC finishes in <= 6 conv-tile equivalents at B=1..8.
    const int seq_w = tiles + 6;
    const int total_w = batch * seq_w;
    for (int m = start[0]; m < end[0]; ++m) {
        const int lo = (m * total_w) / tpcs;
        const int hi = ((m + 1) * total_w) / tpcs;
        if (lo >= hi) {
            continue;
        }
        const int b_lo = lo / seq_w;
        const int b_hi = (hi - 1) / seq_w;
        for (int b = b_lo; b <= b_hi; ++b) {
            const int base = b * seq_w;
            const int l = lo > base ? lo - base : 0;
            const int r = hi < base + seq_w ? hi - base : seq_w;
            if (l == 0 && 0 < r) {
                gates_of(x, a_log, dt_bias, gates, logit_col, 0, 0, window, b);
            }
            if (l <= 4 && 4 < r) {
                gates_of(x, a_log, dt_bias, gates, logit_col, 1, 0, window, b);
            }
            if (l <= 5 && 5 < r) {
                gates_of(x, a_log, dt_bias, gates, logit_col, 2, 0, window, b);
            }
            const int t_lo = l > 6 ? l - 6 : 0;
            const int t_hi = r > 6 ? r - 6 : 0;
            for (int tile = t_lo; tile < t_hi; ++tile) {
                conv_tile_decode(x, weight, slots, state, out, updated, tile, window, kept, b);
            }
        }
    }
}
#else
void main(tensor x, tensor weight, tensor slots, tensor state, tensor a_log, tensor dt_bias, tensor out, tensor gates,
          tensor updated, int logit_col, int snapshots)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int window = get_dim_size(x, 1);
    const int tiles = get_dim_size(out, 0) >> 7;
    const int kept = window - (snapshots < window ? snapshots : window);
    // Spread the 3 gate members evenly across the channel index space so all 3 land on distinct TPCs instead of
    // piling onto the last TPC (which otherwise serialized alpha + both betas on one core).
    const int g_part1 = (tiles + 3) / 3;
    const int g_part2 = (2 * (tiles + 3)) / 3;

    for (int b = start[2]; b < end[2]; ++b) {
        for (int u = start[1]; u < end[1]; ++u) {
            const int t0 = u * TILE;
            const int t1 = t0 + TILE < window ? t0 + TILE : window;
            for (int g = start[0]; g < end[0]; ++g) {
                const int part = (g == 0) ? 0 : (g == g_part1) ? 1 : (g == g_part2) ? 2 : -1;
                if (part >= 0) {
                    gates_of(x, a_log, dt_bias, gates, logit_col, part, t0, t1, b);
                    continue;
                }
                const int tile = g - 1 - (g > g_part1) - (g > g_part2);
                const int c0 = tile << 7;
                int5 wc = {c0, 0, 0, 0, 0};
                const bfloat128 w0 = v_bf16_ld_tnsr_b(wc, weight);
                wc[1] = 1;
                const bfloat128 w1 = v_bf16_ld_tnsr_b(wc, weight);
                wc[1] = 2;
                const bfloat128 w2 = v_bf16_ld_tnsr_b(wc, weight);
                wc[1] = 3;
                const bfloat128 w3 = v_bf16_ld_tnsr_b(wc, weight);

                // Raw rows t0 - 3 .. t0 - 1: the conv state for tile 0 (rows t = -3, -2, -1), else the projection.
                bfloat128 r0, r1, r2;
                int first = 0;
                if (u == 0) {
                    const int5 bc = {0, b, 0, 0, 0};
                    const int slot = s_i32_ld_g((__global__ int*)gen_addr(bc, slots));
                    const int5 fc = {1, b, 0, 0, 0};
                    first = s_i32_ld_g((__global__ int*)gen_addr(fc, slots));
                    int5 sc = {c0, 0, slot, 0, 0};
                    r0 = v_bf16_ld_tnsr_b(sc, state);
                    sc[1] = 1;
                    r1 = v_bf16_ld_tnsr_b(sc, state);
                    sc[1] = 2;
                    r2 = v_bf16_ld_tnsr_b(sc, state);
                } else {
                    r0 = load_row(x, c0, t0 - 3, b);
                    r1 = load_row(x, c0, t0 - 2, b);
                    r2 = load_row(x, c0, t0 - 1, b);
                }
                const bfloat128 s1 = r1, s2 = r2;

                int t = t0;
                for (; t + 3 < t1; t += 4) {
                    const bfloat128 r3 = load_row(x, c0, t, b);
                    const bfloat128 r4 = load_row(x, c0, t + 1, b);
                    const bfloat128 r5 = load_row(x, c0, t + 2, b);
                    const bfloat128 r6 = load_row(x, c0, t + 3, b);

                    float128 a0 = v_bf16_mul_acc32_b(r0, w0);
                    float128 a1 = v_bf16_mul_acc32_b(r1, w0);
                    float128 a2 = v_bf16_mul_acc32_b(r2, w0);
                    float128 a3 = v_bf16_mul_acc32_b(r3, w0);
                    a0 = v_bf16_mac_acc32_b(r1, w1, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(r2, w1, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(r3, w1, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(r4, w1, a3, (e_no_negation) << 1);
                    a0 = v_bf16_mac_acc32_b(r2, w2, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(r3, w2, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(r4, w2, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(r5, w2, a3, (e_no_negation) << 1);
                    a0 = v_bf16_mac_acc32_b(r3, w3, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(r4, w3, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(r5, w3, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(r6, w3, a3, (e_no_negation) << 1);

                    a0 = conv_silu2(a0);
                    a1 = conv_silu2(a1);
                    a2 = conv_silu2(a2);
                    a3 = conv_silu2(a3);

                    v_bf16_st_tnsr((int5){c0, t, b, 0, 0}, out, v_convert_f32_to_bf16_all_b(a0));
                    v_bf16_st_tnsr((int5){c0, t + 1, b, 0, 0}, out, v_convert_f32_to_bf16_all_b(a1));
                    v_bf16_st_tnsr((int5){c0, t + 2, b, 0, 0}, out, v_convert_f32_to_bf16_all_b(a2));
                    v_bf16_st_tnsr((int5){c0, t + 3, b, 0, 0}, out, v_convert_f32_to_bf16_all_b(a3));
                    r0 = r4;
                    r1 = r5;
                    r2 = r6;
                }
                for (; t < t1; ++t) {
                    const bfloat128 r3 = load_row(x, c0, t, b);
                    const int5 oc = {c0, t, b, 0, 0};
                    v_bf16_st_tnsr(oc, out, conv_row(r0, r1, r2, r3, w0, w1, w2, w3));
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                }

                // The conv state after each kept token t: its raw rows t - 2, t - 1, t, into slot first + t - kept.
                if (u == 0) {
                    for (int t = kept; t < window; ++t) {
                        for (int k = 0; k < 3; ++k) {
                            const int row = t - 2 + k;
                            const bfloat128 v = row >= 0 ? load_row(x, c0, row, b) : (row == -1 ? s2 : s1);
                            const int5 uc = {c0, k, first + t - kept, 0, 0};
                            v_bf16_st_tnsr(uc, updated, v);
                        }
                    }
                }
            }
        }
    }
}
#endif
