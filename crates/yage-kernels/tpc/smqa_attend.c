// Sparse MQA attention over the DSA-selected positions, split as Hopper decodes (sparse_mqa_triton.py
// _sparse_mqa_fp8_split_kernel): a token's `count` listed cache rows are cut into SPLITS contiguous slices of
// ceil(count / SPLITS), and each slice is attended with the online softmax in tiles of 64 from its start:
//   s = (q · k_j) * sm_scale_log2;  m' = max(m, max_tile s);  a = 2^(m - m');  p = 2^(s - m')
//   l = l * a + sum_tile p;  acc = acc * a + sum_tile bf16(p) * v_j
// The denominator uses unrounded p, the numerator BF16-rounded p. Each slice writes the FP32 partial acc / l and
// lse = (m + log2 l) * ln2 (0 and -inf for an empty slice); smqa_merge.c combines them. K and V come from the e4m3
// cache (fp8.h), decoded exactly: each position's row is K | V, 256 bytes each with two group scales read through a
// BF16 view (scales are powers of two, so LD_G broadcasts without conversion).
// Tensors (TPC order): q bf16 [16 * 256, T]; kv u8 [512, L]; kv_scales bf16 [8, L] (view of f32 [4, L]);
// list i32 [K, T]; count i32 [T]; partial f32 [320, SPLITS, 16, T]. Scalar: sm_scale_log2.
// Index space: [T, 16 / 8, SPLITS]. One member takes 8 heads (halving KV HBM reads and FP8 unpack work vs 4 heads).
// Their scores share one vector: head h's in the 8 lanes from 16 (h % 4) + 8 (h / 4).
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
__local__ float64 head_inv_l[HEADS];
__local__ float64 head_lse[HEADS];
// Shared 16 KiB VLM tile buffer: Loop 1 writes FP32 scores, Loop 2a overwrites in-place with BF16 probabilities.
__local__ union {
    float64 scores[TILE];
    bfloat128 pb[TILE];
} tile_buf;
__local__ int positions[TILE];

// Butterfly lane classes: nonzero in odd dual groups, in dual groups 2 and 3, in the upper group of a dual group.
typedef struct {
    uint64 odd_dual;
    uint64 high_dual;
    uint64 upper;
    uchar256 xor4;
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

static inline float64 fold_dual1(float64 a, float64 b, uint64 which)
{
    const float64 keep = v_f32_sel_eq_u32_b(which, 0, a, b);
    const float64 give = v_f32_sel_eq_u32_b(which, 0, b, a);
    return keep + v_f32_mov_dual_group_all_b(give, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), yage_undef_f32());
}

static inline float64 fold_dual2(float64 a, float64 b, uint64 which)
{
    const float64 keep = v_f32_sel_eq_u32_b(which, 0, a, b);
    const float64 give = v_f32_sel_eq_u32_b(which, 0, b, a);
    return keep + v_f32_mov_dual_group_all_b(give, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), yage_undef_f32());
}

static inline float64 fold_group(float64 a, float64 b, uint64 which)
{
    const float64 keep = v_f32_sel_eq_u32_b(which, 0, a, b);
    const float64 give = v_f32_sel_eq_u32_b(which, 0, b, a);
    return keep + v_f32_mov_group_b(give, 0xffffffff, 63, yage_undef_f32());
}

// The lane sums of d0..d7, dh's in every lane of its group of 8 (16*(h%4) + 8*(h/4)).
static inline float64 head_sums(float64 d0, float64 d1, float64 d2, float64 d3, float64 d4, float64 d5, float64 d6,
                                float64 d7, lanes_t c)
{
    const float64 e0 = fold_dual2(fold_dual1(d0, d1, c.odd_dual), fold_dual1(d2, d3, c.odd_dual), c.high_dual);
    const float64 e1 = fold_dual2(fold_dual1(d4, d5, c.odd_dual), fold_dual1(d6, d7, c.odd_dual), c.high_dual);
    float64 f = fold_group(e0, e1, c.upper);
    f += v_f32_shuffle_b(f, c.xor4, 0, yage_undef_f32());
    f += v_f32_shuffle_b(f, c.xor2, 0, yage_undef_f32());
    f += v_f32_shuffle_b(f, c.xor1, 0, yage_undef_f32());
    return f;
}

// Head h's 32-bit lane (16*(h%4) + 8*(h/4)) broadcast to all 64 lanes; h must be a constant 0..7.
#define HEAD_VALUE(x, h)                                                                                               \
    v_f32_mov_dual_group_all_b(                                                                                        \
        v_f32_shuffle_b((x), (uchar256)(unsigned char)(0x80 | (((h) / 4) << 5)), 0, yage_undef_f32()), 0xffffffff,     \
        (h) % 4, (h) % 4, (h) % 4, (h) % 4, MkWrA(3, 3, 3, 3), yage_undef_f32())
#define EACH_HEAD(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

// Because pack_pb converts (p, p) -> interleaved BF16, each 32-bit word of pb_all holds [bf16(p_k), bf16(p_k)].
// Broadcasting 32-bit lane (16*(h%4) + 8*(h/4)) replicates bf16(p_h) into all 128 BF16 lanes with zero converts.
static inline bfloat128 pack_pb(float64 p)
{
    float128 pair;
    pair.v1 = p;
    pair.v2 = p;
    return v_convert_f32_to_bf16_all_b(pair);
}

#define HEAD_BF16(pb_all, h) (*(bfloat128*)&(float64){HEAD_VALUE(*(float64*)&(pb_all), (h))})

// Next scale of a row through the BF16 view of f32 scales (see smqa_kv_gather.c).
#define NEXT_SCALE(SP) (*(bfloat128*)&(float64){v_f32_ld_g_inc_b(&(SP))})

// A position's K (offset 0, scale_col 1) or V (offset 256, scale_col 5) half, decoded and scaled.
static inline bfloat128_pair_t load_half(tensor kv, tensor kv_scales, int pos, int offset, int scale_col)
{
    const int5 c = {offset, pos, 0, 0, 0};
    const int5 sc = {scale_col, pos, 0, 0, 0};
    __global__ void* sp = gen_addr(sc, kv_scales);
    bfloat128_pair_t x = yage_e4m3_unpack(v_u8_ld_tnsr_b(c, kv, SW_L0CS));
    const bfloat128 s0 = NEXT_SCALE(sp);
    const bfloat128 s1 = NEXT_SCALE(sp);
    x.v1 = x.v1 * s0;
    x.v2 = x.v2 * s1;
    return x;
}

// 4-way interleaved yage_exp2 for non-positive inputs (bit-exact match to yage_exp2(x <= 0)).
#define EXP2_NONPOS4(X0, X1, X2, X3, Y0, Y1, Y2, Y3)                                                                   \
    do {                                                                                                               \
        const float magic_ = 12582912.0f;                                                                              \
        const float64 c0_ = v_f32_max_b((X0), -127.0f);                                                                \
        const float64 c1_ = v_f32_max_b((X1), -127.0f);                                                                \
        const float64 c2_ = v_f32_max_b((X2), -127.0f);                                                                \
        const float64 c3_ = v_f32_max_b((X3), -127.0f);                                                                \
        const float64 r0_ = c0_ + magic_, r1_ = c1_ + magic_, r2_ = c2_ + magic_, r3_ = c3_ + magic_;                  \
        const float64 f0_ = c0_ - (r0_ - magic_), f1_ = c1_ - (r1_ - magic_);                                          \
        const float64 f2_ = c2_ - (r2_ - magic_), f3_ = c3_ - (r3_ - magic_);                                          \
        const float64 sc0_ = as_float64((as_uint64(r0_) + 127u) << 23);                                                \
        const float64 sc1_ = as_float64((as_uint64(r1_) + 127u) << 23);                                                \
        const float64 sc2_ = as_float64((as_uint64(r2_) + 127u) << 23);                                                \
        const float64 sc3_ = as_float64((as_uint64(r3_) + 127u) << 23);                                                \
        const float64 q0_ = f0_ * f0_, q1_ = f1_ * f1_, q2_ = f2_ * f2_, q3_ = f3_ * f3_;                              \
        float64 e0_ = v_f32_mac_b(q0_, 0.000154035304f, 0.009618129108f);                                              \
        float64 e1_ = v_f32_mac_b(q1_, 0.000154035304f, 0.009618129108f);                                              \
        float64 e2_ = v_f32_mac_b(q2_, 0.000154035304f, 0.009618129108f);                                              \
        float64 e3_ = v_f32_mac_b(q3_, 0.000154035304f, 0.009618129108f);                                              \
        float64 o0_ = v_f32_mac_b(q0_, 0.000015252734f, 0.001333355815f);                                              \
        float64 o1_ = v_f32_mac_b(q1_, 0.000015252734f, 0.001333355815f);                                              \
        float64 o2_ = v_f32_mac_b(q2_, 0.000015252734f, 0.001333355815f);                                              \
        float64 o3_ = v_f32_mac_b(q3_, 0.000015252734f, 0.001333355815f);                                              \
        e0_ = v_f32_mac_b(q0_, e0_, 0.24022650696f);                                                                   \
        e1_ = v_f32_mac_b(q1_, e1_, 0.24022650696f);                                                                   \
        e2_ = v_f32_mac_b(q2_, e2_, 0.24022650696f);                                                                   \
        e3_ = v_f32_mac_b(q3_, e3_, 0.24022650696f);                                                                   \
        o0_ = v_f32_mac_b(q0_, o0_, 0.05550410866f);                                                                   \
        o1_ = v_f32_mac_b(q1_, o1_, 0.05550410866f);                                                                   \
        o2_ = v_f32_mac_b(q2_, o2_, 0.05550410866f);                                                                   \
        o3_ = v_f32_mac_b(q3_, o3_, 0.05550410866f);                                                                   \
        o0_ = v_f32_mac_b(q0_, o0_, 0.69314718056f);                                                                   \
        o1_ = v_f32_mac_b(q1_, o1_, 0.69314718056f);                                                                   \
        o2_ = v_f32_mac_b(q2_, o2_, 0.69314718056f);                                                                   \
        o3_ = v_f32_mac_b(q3_, o3_, 0.69314718056f);                                                                   \
        const float64 p0_ = v_f32_mac_b(f0_, e0_, o0_);                                                                \
        const float64 p1_ = v_f32_mac_b(f1_, e1_, o1_);                                                                \
        const float64 p2_ = v_f32_mac_b(f2_, e2_, o2_);                                                                \
        const float64 p3_ = v_f32_mac_b(f3_, e3_, o3_);                                                                \
        (Y0) = v_f32_mac_b(f0_, p0_, 1.0f) * sc0_;                                                                     \
        (Y1) = v_f32_mac_b(f1_, p1_, 1.0f) * sc1_;                                                                     \
        (Y2) = v_f32_mac_b(f2_, p2_, 1.0f) * sc2_;                                                                     \
        (Y3) = v_f32_mac_b(f3_, p3_, 1.0f) * sc3_;                                                                     \
    } while (0)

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
                const int q0 = (g * HEADS + h) * DIM;
                query[2 * h] = v_bf16_ld_tnsr_b((int5){q0, t, 0, 0, 0}, q);
                query[2 * h + 1] = v_bf16_ld_tnsr_b((int5){q0 + 128, t, 0, 0, 0}, q);
            }

            for (int s = start[2]; s < end[2]; ++s) {
                const int begin = s * split_len;
                const int stop = begin + split_len < n ? begin + split_len : n;
                for (int h = 0; h < HEADS * 2; ++h) {
                    acc[h] = (float128){0};
                }
                float64 m = neg_inf;
                float64 l = 0.0f;

                for (int i0 = begin; i0 < stop; i0 += TILE) {
                    const int tile = stop - i0 < TILE ? stop - i0 : TILE;
                    const int5 lc0 = {i0, t, 0, 0, 0};
                    __global__ int* lp = (__global__ int*)gen_addr(lc0, list);
                    for (int i = 0; i < tile; ++i) {
                        positions[i] = s_i32_ld_g_inc(&lp);
                    }

                    // Loop 1: Q·K scores across 8 heads (all 8 lo mul_acc32 then 8 hi mac_acc32 hides MAC latency).
                    float64 tile_max = neg_inf;
                    for (int i = 0; i < tile; ++i) {
                        const bfloat128_pair_t k = load_half(kv, kv_scales, positions[i], 0, 1);
                        float128 d0 = v_bf16_mul_acc32_b(query[0], k.v1);
                        float128 d1 = v_bf16_mul_acc32_b(query[2], k.v1);
                        float128 d2 = v_bf16_mul_acc32_b(query[4], k.v1);
                        float128 d3 = v_bf16_mul_acc32_b(query[6], k.v1);
                        float128 d4 = v_bf16_mul_acc32_b(query[8], k.v1);
                        float128 d5 = v_bf16_mul_acc32_b(query[10], k.v1);
                        float128 d6 = v_bf16_mul_acc32_b(query[12], k.v1);
                        float128 d7 = v_bf16_mul_acc32_b(query[14], k.v1);
                        d0 = v_bf16_mac_acc32_b(query[1], k.v2, d0, (e_no_negation) << 1);
                        d1 = v_bf16_mac_acc32_b(query[3], k.v2, d1, (e_no_negation) << 1);
                        d2 = v_bf16_mac_acc32_b(query[5], k.v2, d2, (e_no_negation) << 1);
                        d3 = v_bf16_mac_acc32_b(query[7], k.v2, d3, (e_no_negation) << 1);
                        d4 = v_bf16_mac_acc32_b(query[9], k.v2, d4, (e_no_negation) << 1);
                        d5 = v_bf16_mac_acc32_b(query[11], k.v2, d5, (e_no_negation) << 1);
                        d6 = v_bf16_mac_acc32_b(query[13], k.v2, d6, (e_no_negation) << 1);
                        d7 = v_bf16_mac_acc32_b(query[15], k.v2, d7, (e_no_negation) << 1);
                        const float64 si = head_sums(d0.v1 + d0.v2, d1.v1 + d1.v2, d2.v1 + d2.v2, d3.v1 + d3.v2,
                                                     d4.v1 + d4.v2, d5.v1 + d5.v2, d6.v1 + d6.v2, d7.v1 + d7.v2, lanes)
                                         * sm_scale_log2;
                        tile_buf.scores[i] = si;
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

                    // Loop 2a: 4-way interleaved exp2 -> p_sum and in-place BF16 probabilities (one convert for 8 heads).
                    float64 p_sum0 = 0.0f, p_sum1 = 0.0f;
                    int i = 0;
                    for (; i + 3 < tile; i += 4) {
                        const float64 s0 = tile_buf.scores[i + 0] - safe;
                        const float64 s1 = tile_buf.scores[i + 1] - safe;
                        const float64 s2 = tile_buf.scores[i + 2] - safe;
                        const float64 s3 = tile_buf.scores[i + 3] - safe;
                        float64 p0, p1, p2, p3;
                        EXP2_NONPOS4(s0, s1, s2, s3, p0, p1, p2, p3);
                        p_sum0 += p0 + p1;
                        p_sum1 += p2 + p3;
                        tile_buf.pb[i + 0] = pack_pb(p0);
                        tile_buf.pb[i + 1] = pack_pb(p1);
                        tile_buf.pb[i + 2] = pack_pb(p2);
                        tile_buf.pb[i + 3] = pack_pb(p3);
                    }
                    for (; i < tile; ++i) {
                        const float64 p = yage_exp2(tile_buf.scores[i] - safe);
                        p_sum0 += p;
                        tile_buf.pb[i] = pack_pb(p);
                    }

                    // Loop 2b: V accumulation across 8 heads with zero per-head BF16 converts.
                    for (int j = 0; j < tile; ++j) {
                        const bfloat128_pair_t v = load_half(kv, kv_scales, positions[j], 256, 5);
                        const bfloat128 pb_all = tile_buf.pb[j];
#define ACCUMULATE(h)                                                                                                  \
    {                                                                                                                  \
        const bfloat128 pb = HEAD_BF16(pb_all, h);                                                                     \
        acc[2 * (h)] = v_bf16_mac_acc32_b(v.v1, pb, acc[2 * (h)], (e_no_negation) << 1);                               \
        acc[2 * (h) + 1] = v_bf16_mac_acc32_b(v.v2, pb, acc[2 * (h) + 1], (e_no_negation) << 1);                       \
    }
                        EACH_HEAD(ACCUMULATE)
                    }
                    l = v_f32_mac_b(l, rescale, p_sum0 + p_sum1);
                    m = m_new;
                }

                // One reciprocal for all 8 heads, then Newton-refined divide per head (avoids 32 v_div_f32 calls).
                const float64 lse = v_f32_sel_grt_f32_b(l, 0.0f, (m + v_log_f32(l) * LOG2E) * LN2, neg_inf);
                const float64 safe_l = v_f32_sel_grt_f32_b(l, 0.0f, l, 1.0f);
                const float64 inv_l = v_f32_sel_grt_f32_b(l, 0.0f, v_div_f32((float64)1.0f, safe_l), 0.0f);
#define SPREAD(h)                                                                                                      \
    head_l[h] = HEAD_VALUE(safe_l, h);                                                                                 \
    head_inv_l[h] = HEAD_VALUE(inv_l, h);                                                                              \
    head_lse[h] = HEAD_VALUE(lse, h);
                EACH_HEAD(SPREAD)
                for (int h = 0; h < HEADS; ++h) {
                    const float64 lh = head_l[h];
                    const float64 invh = head_inv_l[h];
                    const float128 lo = acc[2 * h];
                    const float128 hi = acc[2 * h + 1];
                    int5 pc = {0, s, g * HEADS + h, t, 0};
                    const float64 q0 = lo.v1 * invh;
                    const float64 q1 = lo.v2 * invh;
                    const float64 q2 = hi.v1 * invh;
                    const float64 q3 = hi.v2 * invh;
                    v_f32_st_tnsr(pc, partial, v_f32_mac_b(v_f32_mac_b(-q0, lh, lo.v1), invh, q0));
                    pc[0] = 64;
                    v_f32_st_tnsr(pc, partial, v_f32_mac_b(v_f32_mac_b(-q1, lh, lo.v2), invh, q1));
                    pc[0] = 128;
                    v_f32_st_tnsr(pc, partial, v_f32_mac_b(v_f32_mac_b(-q2, lh, hi.v1), invh, q2));
                    pc[0] = 192;
                    v_f32_st_tnsr(pc, partial, v_f32_mac_b(v_f32_mac_b(-q3, lh, hi.v2), invh, q3));
                    pc[0] = 256;
                    v_f32_st_tnsr(pc, partial, head_lse[h]);
                }
            }
        }
    }
}
