// Sparse MQA attention over the DSA-selected positions, split as Hopper decodes (sparse_mqa_triton.py
// _sparse_mqa_fp8_split_kernel): a token's `count` listed cache rows are cut into SPLITS contiguous slices of
// ceil(count / SPLITS), and each slice is attended with the online softmax in tiles of 64 from its start:
//   s = (q · k_j) * sm_scale_log2;  m' = max(m, max_tile s);  a = 2^(m - m');  p = 2^(s - m')
//   l = l * a + sum_tile p;  acc = acc * a + sum_tile bf16(p) * v_j
// The denominator uses unrounded p, the numerator BF16-rounded p. Each slice writes the FP32 partial acc / l and
// lse = (m + log2 l) * ln2 (0 and -inf for an empty slice); smqa_merge.c combines them. K and V come from the e4m3
// cache (fp8.h), decoded exactly: each position's row is K | V, 256 bytes each with two group scales.
// Tensors (TPC order): q bf16 [16 * 256, T]; kv u8 [512, L]; kv_scales f32 [4, L]; list i32 [K, T] (cache rows, from
// dsa_reduce.c / dsa_page_first.c); count i32 [T]; partial f32 [320, SPLITS, 16, T]: per head and slice its 256
// values in accumulator lane order, then lse in all 64 lanes. Scalar: sm_scale_log2. Index space: [T, 16 / 8, SPLITS].
// One member takes 8 heads. Their scores share one vector: head h's in the 8 lanes from 16 (h % 4) + 8 (h / 4), the
// order the butterfly in head_sums leaves them in.
#include "fp8.h"

#define HEADS 8
#define DIM 256
#define TILE 64
#define SPLITS 16
#define LN2 0.693147182f
#define LOG2E 1.44269504f

__local__ bfloat128 query[HEADS * 2];
__local__ float128 acc[HEADS * 2];
__local__ float64 head_l[HEADS];
__local__ float64 head_lse[HEADS];
__local__ float64 scores[TILE];
__local__ int positions[TILE + 1];

// Butterfly lane classes: nonzero in odd dual groups, in dual groups 2 and 3, in the upper group of a dual group.
typedef struct {
    uint64 odd_dual;
    uint64 high_dual;
    uint64 upper;
    uchar256 xor4;  // within each group of 8 lanes: lane ^ 4, ^ 2, ^ 1 (a 32-bit lane reads mask bytes 4i..4i+3)
    uchar256 xor2;
    uchar256 xor1;
} lanes_t;

static inline uchar256 xor_mask(uchar256 lane, unsigned char k)
{
    return (unsigned char)0x80 | ((lane & (unsigned char)7) ^ k) | ((lane & (unsigned char)8) << 2);
}

static inline lanes_t lane_classes(void)
{
    const uint64 lane = read_lane_id_4b_b();
    const uchar256 lane_of_byte = read_lane_id_1b_b() >> 2;
    lanes_t c;
    c.odd_dual = lane & 16;
    c.high_dual = lane & 32;
    c.upper = lane & 8;
    c.xor4 = xor_mask(lane_of_byte, 4);
    c.xor2 = xor_mask(lane_of_byte, 2);
    c.xor1 = xor_mask(lane_of_byte, 1);
    return c;
}

// One butterfly step on a pair: where `which` is 0 a's lanes summed with their partners, elsewhere b's.
static inline float64 fold_dual1(float64 a, float64 b, uint64 which)
{
    const float64 keep = v_f32_sel_eq_u32_b(which, 0, a, b);
    const float64 give = v_f32_sel_eq_u32_b(which, 0, b, a);
    return keep + v_f32_mov_dual_group_all_b(give, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
}

static inline float64 fold_dual2(float64 a, float64 b, uint64 which)
{
    const float64 keep = v_f32_sel_eq_u32_b(which, 0, a, b);
    const float64 give = v_f32_sel_eq_u32_b(which, 0, b, a);
    return keep + v_f32_mov_dual_group_all_b(give, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
}

static inline float64 fold_group(float64 a, float64 b, uint64 which)
{
    const float64 keep = v_f32_sel_eq_u32_b(which, 0, a, b);
    const float64 give = v_f32_sel_eq_u32_b(which, 0, b, a);
    return keep + v_f32_mov_group_b(give, 0xffffffff, 63, 0);
}

// The lane sums of d0..d7, dh's in every lane of its group of 8 (see the top).
static inline float64 head_sums(float64 d0, float64 d1, float64 d2, float64 d3, float64 d4, float64 d5, float64 d6,
                                float64 d7, lanes_t c)
{
    const float64 e0 = fold_dual2(fold_dual1(d0, d1, c.odd_dual), fold_dual1(d2, d3, c.odd_dual), c.high_dual);
    const float64 e1 = fold_dual2(fold_dual1(d4, d5, c.odd_dual), fold_dual1(d6, d7, c.odd_dual), c.high_dual);
    float64 f = fold_group(e0, e1, c.upper);
    f += v_f32_shuffle_b(f, c.xor4, 0, f);
    f += v_f32_shuffle_b(f, c.xor2, 0, f);
    f += v_f32_shuffle_b(f, c.xor1, 0, f);
    return f;
}

// Head h's value (lanes 16 (h % 4) + 8 (h / 4) ..) in every lane; h must be a constant.
#define HEAD_VALUE(x, h)                                                                                               \
    v_f32_mov_dual_group_all_b(v_f32_shuffle_b((x), (uchar256)(unsigned char)(0x80 | (((h) / 4) << 5)), 0, (x)),       \
                               0xffffffff, (h) % 4, (h) % 4, (h) % 4, (h) % 4, MkWrA(3, 3, 3, 3), 0)
#define EACH_HEAD(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

// A position's K or V half (byte offset 0 or 256), scaled by its two group scales (lanes `group`, `group` + 1).
static inline bfloat128_pair_t load_half(tensor kv, float64 scales, int pos, int offset, int group)
{
    const int5 c = {offset, pos, 0, 0, 0};
    bfloat128_pair_t x = yage_e4m3_unpack(v_u8_ld_tnsr_b(c, kv));
    x.v1 = x.v1 * yage_fp8_splat(scales, group);
    x.v2 = x.v2 * yage_fp8_splat(scales, group + 1);
    return x;
}

void main(tensor q, tensor kv, tensor kv_scales, tensor list, tensor count, tensor partial, float sm_scale_log2)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float neg_inf = -as_float(0x7f800000);
    const lanes_t lanes = lane_classes();

    for (int t = start[0]; t < end[0]; ++t) {
        const int5 cc = {t, 0, 0, 0, 0};
        const int n = s_i32_ld_g((__global__ int*)gen_addr(cc, count));
        const int split_len = (n + SPLITS - 1) / SPLITS;
        for (int g = start[1]; g < end[1]; ++g) {
            for (int h = 0; h < HEADS; ++h) {
                const int5 qc = {(g * HEADS + h) * DIM, t, 0, 0, 0};
                query[2 * h] = v_bf16_ld_tnsr_b(qc, q);
                const int5 qc_hi = {(g * HEADS + h) * DIM + 128, t, 0, 0, 0};
                query[2 * h + 1] = v_bf16_ld_tnsr_b(qc_hi, q);
            }
            for (int s = start[2]; s < end[2]; ++s) {
                const int begin = s * split_len;
                const int stop = begin + split_len < n ? begin + split_len : n;
                for (int h = 0; h < 2 * HEADS; ++h) {
                    acc[h] = (float128){0};
                }
                float64 m = neg_inf;
                float64 l = 0.0f;

                for (int i0 = begin; i0 < stop; i0 += TILE) {
                    const int tile = stop - i0 < TILE ? stop - i0 : TILE;
                    for (int i = 0; i < tile; ++i) {
                        const int5 lc = {i0 + i, t, 0, 0, 0};
                        positions[i] = s_i32_ld_g((__global__ int*)gen_addr(lc, list));
                    }
                    positions[tile] = positions[tile - 1];

                    // Scores, with the next position's K row and scales in flight.
                    float64 tile_max = neg_inf;
                    float64 scales = yage_fp8_scales(kv_scales, 0, positions[0]);
                    for (int i = 0; i < tile; ++i) {
                        const bfloat128_pair_t k = load_half(kv, scales, positions[i], 0, 0);
                        scales = yage_fp8_scales(kv_scales, 0, positions[i + 1]);
                        float64 d[HEADS];
                        for (int h = 0; h < HEADS; ++h) {
                            float128 dot = {0};
                            dot = v_bf16_mac_acc32_b(query[2 * h], k.v1, dot, (e_no_negation) << 1);
                            dot = v_bf16_mac_acc32_b(query[2 * h + 1], k.v2, dot, (e_no_negation) << 1);
                            d[h] = dot.v1 + dot.v2;
                        }
                        const float64 si = head_sums(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], lanes) * sm_scale_log2;
                        scores[i] = si;
                        tile_max = v_f32_max_b(tile_max, si);
                    }

                    const float64 m_new = v_f32_max_b(m, tile_max);
                    const float64 safe = v_f32_sel_eq_f32_b(m_new, neg_inf, 0.0f, m_new);
                    const float64 rescale = yage_exp2(m - safe);
#define RESCALE(h)                                                                                                     \
    {                                                                                                                  \
        const float64 a = HEAD_VALUE(rescale, h);                                                                      \
        float128 lo = acc[2 * (h)];                                                                                    \
        float128 hi = acc[2 * (h) + 1];                                                                                \
        lo.v1 *= a;                                                                                                    \
        lo.v2 *= a;                                                                                                    \
        hi.v1 *= a;                                                                                                    \
        hi.v2 *= a;                                                                                                    \
        acc[2 * (h)] = lo;                                                                                             \
        acc[2 * (h) + 1] = hi;                                                                                         \
    }
                    EACH_HEAD(RESCALE)

                    float64 p_sum = 0.0f;
                    scales = yage_fp8_scales(kv_scales, 0, positions[0]);
                    for (int i = 0; i < tile; ++i) {
                        const bfloat128_pair_t v = load_half(kv, scales, positions[i], 256, 2);
                        scales = yage_fp8_scales(kv_scales, 0, positions[i + 1]);
                        const float64 p = yage_exp2(scores[i] - safe);
                        p_sum += p;
#define ACCUMULATE(h)                                                                                                  \
    {                                                                                                                  \
        float128 pair;                                                                                                 \
        pair.v1 = HEAD_VALUE(p, h);                                                                                    \
        pair.v2 = pair.v1;                                                                                             \
        const bfloat128 pb = v_convert_f32_to_bf16_all_b(pair);                                                        \
        acc[2 * (h)] = v_bf16_mac_acc32_b(v.v1, pb, acc[2 * (h)], (e_no_negation) << 1);                               \
        acc[2 * (h) + 1] = v_bf16_mac_acc32_b(v.v2, pb, acc[2 * (h) + 1], (e_no_negation) << 1);                       \
    }
                        EACH_HEAD(ACCUMULATE)
                    }
                    l = v_f32_mac_b(l, rescale, p_sum);
                    m = m_new;
                }

                const float64 lse = v_f32_sel_grt_f32_b(l, 0.0f, (m + v_log_f32(l) * LOG2E) * LN2, neg_inf);
                // Each head's l and lse in every lane, then acc / l one head per iteration: the division is long,
                // and decode runs this once per member with its code fetched cold.
#define SPREAD(h)                                                                                                      \
    head_l[h] = HEAD_VALUE(l, h);                                                                                      \
    head_lse[h] = HEAD_VALUE(lse, h);
                EACH_HEAD(SPREAD)
                for (int h = 0; h < HEADS; ++h) {
                    const float64 lh = head_l[h];
                    const float128 lo = acc[2 * h];
                    const float128 hi = acc[2 * h + 1];
                    const float64 parts[4] = {lo.v1, lo.v2, hi.v1, hi.v2};
                    int5 pc = {0, s, g * HEADS + h, t, 0};
#pragma nounroll
                    for (int j = 0; j < 4; ++j) {
                        pc[0] = 64 * j;
                        v_f32_st_tnsr(pc, partial, v_f32_sel_grt_f32_b(lh, 0.0f, v_div_f32(parts[j], lh), 0.0f));
                    }
                    pc[0] = 256;
                    v_f32_st_tnsr(pc, partial, head_lse[h]);
                }
            }
        }
    }
}
