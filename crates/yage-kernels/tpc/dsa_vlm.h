// VLM top-K, integer prefix tie-select and un-interleave helpers shared by the dsa_*.c kernels.
#pragma once
#include "common.h"

// Order key of a valid score: larger score -> larger key (+0 above -0), clamped >= 1u so 0u marks invalid slots.
static inline uint64 yage_order_key_valid(float64 x)
{
    const uint64 u = as_uint64(x);
    const uint64 key = v_u32_sel_geq_u32_b(u, 0x80000000u, ~u, u | 0x80000000u);
    return v_u32_max_b(key, 1u);
}

// 16-bit order key of 128 valid BF16 scores: larger score -> larger key (+0 above -0), clamped >= 1u (0u = invalid).
static inline ushort128 yage_order_key_bf16(bfloat128 x)
{
    const ushort128 u = *((ushort128*)&x);
    const ushort128 key = v_u16_sel_geq_u16_b(u, (unsigned short)0x8000u, ~u, u | (unsigned short)0x8000u);
    return v_u16_max_b(key, (unsigned short)1u);
}

// Reverses the lowest `bits` bits of x (0 <= bits <= 6). Self-inverse bijection used to spread active slices evenly
// across all 24 TPCs at partial context lengths.
static inline int yage_bit_rev(int x, int bits)
{
    int r = 0;
    for (int i = 0; i < bits; ++i) {
        r = (r << 1) | ((x >> i) & 1);
    }
    return r;
}

// Packs two uint64 key vectors (a, b) into one (hi16, lo16) ushort128 pair (lane 2i = a[i], lane 2i+1 = b[i]).
static inline ushort128 yage_pack_hi16(uint64 a, uint64 b)
{
    const uint64 h = (a >> 16) | (b & 0xffff0000u);
    return *((ushort128*)&h);
}

static inline ushort128 yage_pack_lo16(uint64 a, uint64 b)
{
    const uint64 l = (a & 0x0000ffffu) | (b << 16);
    return *((ushort128*)&l);
}

static inline uint64 yage_unpack_a(ushort128 hi, ushort128 lo)
{
    const uint64 h = *((uint64*)&hi);
    const uint64 l = *((uint64*)&lo);
    return (h << 16) | (l & 0x0000ffffu);
}

static inline uint64 yage_unpack_b(ushort128 hi, ushort128 lo)
{
    const uint64 h = *((uint64*)&hi);
    const uint64 l = *((uint64*)&lo);
    return (h & 0xffff0000u) | (l >> 16);
}

// Sums 128 non-negative i16 lane counts (each <= 144) into a broadcast float64 total.
static inline float64 yage_sum_short128(short128 c)
{
    const uint64 cu = *((uint64*)&c);
    const int64 s32 = as_int64((cu & 0x0000ffffu) + (cu >> 16));
    return yage_lane_sum(v_convert_i32_to_f32_b(s32, 0));
}

typedef struct {
    uint64 threshold;
    int64 quota;
} yage_topk_meta;

// Exact 16-bit top_k-th largest key and tie quota over `pairs` ushort128 vectors (128 * pairs >= top_k, pairs <= 256).
static inline yage_topk_meta yage_vlm_topk16_meta(const __local__ ushort128* k_vlm, int pairs, int top_k)
{
    float64 above = 0.0f;
    ushort128 thresh = 0;
    for (int bit = 15; bit >= 0; --bit) {
        const ushort128 cand = thresh | (unsigned short)(1u << bit);
        short128 c[4] = {0};
        int v = 0;
        for (; v < (pairs & -16); v += 16) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                c[i & 3] = v_i16_add_vb(c[i & 3], (short)1, 0, c[i & 3], v_u16_cmp_geq_b(k_vlm[v + i], cand));
            }
        }
        for (; v < pairs; ++v) {
            c[0] = v_i16_add_vb(c[0], (short)1, 0, c[0], v_u16_cmp_geq_b(k_vlm[v], cand));
        }
        const float64 cnt = yage_sum_short128((c[0] + c[1]) + (c[2] + c[3]));
        above = v_f32_sel_less_f32_b(cnt, (float)top_k, cnt, above);
        const uint64 t32 = v_u32_sel_geq_f32_b(cnt, (float)top_k, *((uint64*)&cand), *((uint64*)&thresh));
        thresh = *((ushort128*)&t32);
    }
    yage_topk_meta m;
    m.threshold = *((uint64*)&thresh) & 0x0000ffffu;
    m.quota = (int64)top_k - v_convert_f32_to_i32_b(above, SW_RZ);
    return m;
}

// Exact 32-bit top_k-th largest key and tie quota over `pairs` ushort128 pairs (128 * pairs >= top_k).
static inline yage_topk_meta yage_vlm_topk_meta(const __local__ ushort128* hi_vlm,
                                                  const __local__ ushort128* lo_vlm, int pairs, int top_k)
{
    // A rejected probe becomes the exclusive upper bound; after the last bit it is the threshold + 1, so its count is
    // the number strictly above the threshold (none if no probe is rejected). Keeping it avoids two extra VLM scans.
    float64 above_hi = 0.0f;
    // Pages and merge buffers hold a multiple of 16 pairs: the aligned bound gives a hardware loop with four counters.
    ushort128 hi_thresh = 0;
    for (int bit = 15; bit >= 0; --bit) {
        const ushort128 cand = hi_thresh | (unsigned short)(1u << bit);
        short128 c[4] = {0};
        int v = 0;
        for (; v < (pairs & -16); v += 16) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                c[i & 3] = v_i16_add_vb(c[i & 3], (short)1, 0, c[i & 3], v_u16_cmp_geq_b(hi_vlm[v + i], cand));
            }
        }
        for (; v < pairs; ++v) {
            c[0] = v_i16_add_vb(c[0], (short)1, 0, c[0], v_u16_cmp_geq_b(hi_vlm[v], cand));
        }
        const float64 cnt = yage_sum_short128((c[0] + c[1]) + (c[2] + c[3]));
        above_hi = v_f32_sel_less_f32_b(cnt, (float)top_k, cnt, above_hi);
        const uint64 ht32 = v_u32_sel_geq_f32_b(cnt, (float)top_k, *((uint64*)&cand), *((uint64*)&hi_thresh));
        hi_thresh = *((ushort128*)&ht32);
    }

    const float64 need_lo = (float64)(float)top_k - above_hi;

    // Resolve the low half among keys with hi == hi_thresh.
    float64 above_lo = 0.0f;
    ushort128 lo_thresh = 0;
    const bool128 zero_p = {0};
    for (int bit = 15; bit >= 0; --bit) {
        const ushort128 cand = lo_thresh | (unsigned short)(1u << bit);
        short128 c[4] = {0};
        int v = 0;
        for (; v < (pairs & -16); v += 16) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const bool128 eq = v_u16_cmp_eq_b(hi_vlm[v + i], hi_thresh);
                c[i & 3] = v_i16_add_vb(c[i & 3], (short)1, 0, c[i & 3], v_u16_cmp_geq_vb(lo_vlm[v + i], cand, 0, zero_p, eq));
            }
        }
        for (; v < pairs; ++v) {
            const bool128 eq = v_u16_cmp_eq_b(hi_vlm[v], hi_thresh);
            c[0] = v_i16_add_vb(c[0], (short)1, 0, c[0], v_u16_cmp_geq_vb(lo_vlm[v], cand, 0, zero_p, eq));
        }
        const float64 cnt = yage_sum_short128((c[0] + c[1]) + (c[2] + c[3]));
        above_lo = v_f32_sel_less_f32_b(cnt, need_lo, cnt, above_lo);
        const uint64 lt32 = v_u32_sel_geq_f32_b(cnt, need_lo, *((uint64*)&cand), *((uint64*)&lo_thresh));
        lo_thresh = *((ushort128*)&lt32);
    }

    const float64 greater = above_hi + above_lo;
    yage_topk_meta m;
    m.threshold = (*((uint64*)&hi_thresh) << 16) | (*((uint64*)&lo_thresh) & 0x0000ffffu);
    m.quota = (int64)top_k - v_convert_f32_to_i32_b(greater, SW_RZ);
    return m;
}

// Integer prefix tie-select for pairs of 64-lane key vectors (ka, kb). Shuffles and mov_dg are unconditional and
// full-lane (avoiding tpc-clang income hazards); only the adds are predicated.
typedef struct {
    uchar256 up1;
    uchar256 up2;
    uchar256 up4;
    bool64 p_up1;
    bool64 p_up2;
    bool64 p_up4;
    bool64 p_upper;
    bool64 p_dg123;
    bool64 p_dg23;
} yage_tie_ctx;

typedef struct {
    int64 mask_a;
    int64 mask_b;
    bool256 lanes_a;
    bool256 lanes_b;
    int64 ties_before;
} yage_tie_pair;

static inline uchar256 yage_up_mask(uchar256 lane, unsigned char k)
{
    const uchar256 elem = lane & (unsigned char)7;
    return (unsigned char)0x80 | ((lane & (unsigned char)8) << 2) | v_u8_sel_geq_u8_b(elem, k, elem - k, elem);
}

static inline yage_tie_ctx yage_tie_init(void)
{
    const uint64 lane_id = read_lane_id_4b_b();
    const uint64 elem = lane_id & 7u;
    const uchar256 lane_of_byte = read_lane_id_1b_b() >> 2;
    yage_tie_ctx ctx;
    ctx.up1 = yage_up_mask(lane_of_byte, 1);
    ctx.up2 = yage_up_mask(lane_of_byte, 2);
    ctx.up4 = yage_up_mask(lane_of_byte, 4);
    ctx.p_up1 = v_u32_cmp_geq_b(elem, 1u);
    ctx.p_up2 = v_u32_cmp_geq_b(elem, 2u);
    ctx.p_up4 = v_u32_cmp_geq_b(elem, 4u);
    ctx.p_upper = v_u32_cmp_neq_b(lane_id & 8u, 0u);
    ctx.p_dg123 = v_u32_cmp_geq_b(lane_id, 16u);
    ctx.p_dg23 = v_u32_cmp_geq_b(lane_id, 32u);
    return ctx;
}

static inline yage_tie_pair yage_tie_select_pair(uint64 ka, uint64 kb, yage_topk_meta meta, int64 ties_before,
                                                   yage_tie_ctx ctx)
{
    const bool64 eq_a = v_u32_cmp_eq_b(ka, meta.threshold);
    const bool64 eq_b = v_u32_cmp_eq_b(kb, meta.threshold);
    int64 ra = v_i32_mov_vb(1, 0, (int64)0, eq_a);
    int64 rb = v_i32_mov_vb(1, 0, (int64)0, eq_b);

    ra = v_i32_add_vb(ra, v_i32_shuffle_b(ra, ctx.up1, 0, yage_undef_i32()), 0, ra, ctx.p_up1);
    rb = v_i32_add_vb(rb, v_i32_shuffle_b(rb, ctx.up1, 0, yage_undef_i32()), 0, rb, ctx.p_up1);
    ra = v_i32_add_vb(ra, v_i32_shuffle_b(ra, ctx.up2, 0, yage_undef_i32()), 0, ra, ctx.p_up2);
    rb = v_i32_add_vb(rb, v_i32_shuffle_b(rb, ctx.up2, 0, yage_undef_i32()), 0, rb, ctx.p_up2);
    ra = v_i32_add_vb(ra, v_i32_shuffle_b(ra, ctx.up4, 0, yage_undef_i32()), 0, ra, ctx.p_up4);
    rb = v_i32_add_vb(rb, v_i32_shuffle_b(rb, ctx.up4, 0, yage_undef_i32()), 0, rb, ctx.p_up4);

    ra = v_i32_add_vb(ra, v_i32_shuffle_b(ra, (uchar256)(unsigned char)0x87, 0, yage_undef_i32()), 0, ra, ctx.p_upper);
    rb = v_i32_add_vb(rb, v_i32_shuffle_b(rb, (uchar256)(unsigned char)0x87, 0, yage_undef_i32()), 0, rb, ctx.p_upper);

    const int64 da = v_i32_shuffle_b(ra, (uchar256)(unsigned char)0xa7, 0, yage_undef_i32());
    const int64 db = v_i32_shuffle_b(rb, (uchar256)(unsigned char)0xa7, 0, yage_undef_i32());
    const int64 t1a = v_i32_mov_dual_group_all_b(da, 0xffffffff, 0, 0, 1, 2, MkWrA(3, 3, 3, 3), yage_undef_i32());
    const int64 t1b = v_i32_mov_dual_group_all_b(db, 0xffffffff, 0, 0, 1, 2, MkWrA(3, 3, 3, 3), yage_undef_i32());
    const int64 sa = v_i32_add_vb(da, t1a, 0, da, ctx.p_dg123);
    const int64 sb = v_i32_add_vb(db, t1b, 0, db, ctx.p_dg123);
    ra = v_i32_add_vb(ra, t1a, 0, ra, ctx.p_dg123);
    rb = v_i32_add_vb(rb, t1b, 0, rb, ctx.p_dg123);
    const int64 ca = v_i32_mov_dual_group_all_b(sa, 0xffffffff, 0, 0, 0, 1, MkWrA(3, 3, 3, 3), yage_undef_i32());
    const int64 cb = v_i32_mov_dual_group_all_b(sb, 0xffffffff, 0, 0, 0, 1, MkWrA(3, 3, 3, 3), yage_undef_i32());
    ra = v_i32_add_vb(ra, ca, 0, ra, ctx.p_dg23);
    rb = v_i32_add_vb(rb, cb, 0, rb, ctx.p_dg23);

    const int64 sa_all = v_i32_add_vb(sa, ca, 0, sa, ctx.p_dg23);
    const int64 sb_all = v_i32_add_vb(sb, cb, 0, sb, ctx.p_dg23);
    const int64 tot_a = v_i32_mov_dual_group_all_b(sa_all, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), yage_undef_i32());
    const int64 tot_b = v_i32_mov_dual_group_all_b(sb_all, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), yage_undef_i32());
    const int64 after_a = ties_before + tot_a;

    const int64 ab_a = v_i32_sel_grt_u32_b(ka, meta.threshold, -1, 0);
    const int64 ab_b = v_i32_sel_grt_u32_b(kb, meta.threshold, -1, 0);
    const int64 bits_a = v_i32_sel_leq_i32_vb(ties_before + ra, meta.quota, -1, 0, 0, ab_a, eq_a);
    const int64 bits_b = v_i32_sel_leq_i32_vb(after_a + rb, meta.quota, -1, 0, 0, ab_b, eq_b);

    yage_tie_pair out;
    out.mask_a = bits_a;
    out.mask_b = bits_b;
    out.lanes_a = v_u8_cmp_neq_b(*((uchar256*)&bits_a), (unsigned char)0, 0, (bool256){0});
    out.lanes_b = v_u8_cmp_neq_b(*((uchar256*)&bits_b), (unsigned char)0, 0, (bool256){0});
    out.ties_before = after_a + tot_b;
    return out;
}

// Un-interleaves v_f8_mac_acc32_b output `raw` (raw.v{k+1}[i] = byte 4*i + k) into four contiguous 64-lane vectors.
typedef struct {
    uchar256 mask;
    bool64 p1;
    bool64 p2;
    bool64 p3;
} yage_unint_ctx;

typedef struct {
    float64 v0;
    float64 v1;
    float64 v2;
    float64 v3;
} yage_lin4;

static inline yage_unint_ctx yage_unint_init(void)
{
    const uint64 lane_id = read_lane_id_4b_b();
    const uchar256 idx = read_lane_id_1b_b() >> 4;
    yage_unint_ctx c;
    c.mask = (unsigned char)0x80 | ((idx & (unsigned char)8) << 2) | (idx & (unsigned char)7);
    const uint64 mod4 = lane_id & 3u;
    c.p1 = v_u32_cmp_eq_b(mod4, 1u);
    c.p2 = v_u32_cmp_eq_b(mod4, 2u);
    c.p3 = v_u32_cmp_eq_b(mod4, 3u);
    return c;
}

#define YAGE_UNINT_DG(raw, ctx, dg, dst)                                                                              \
    do {                                                                                                               \
        const float64 t0_ = v_f32_mov_dual_group_all_b((raw).v1, 0xffffffff, (dg), (dg), (dg), (dg),                   \
                                                       MkWrA(3, 3, 3, 3), yage_undef_f32());                           \
        const float64 t1_ = v_f32_mov_dual_group_all_b((raw).v2, 0xffffffff, (dg), (dg), (dg), (dg),                   \
                                                       MkWrA(3, 3, 3, 3), yage_undef_f32());                           \
        const float64 t2_ = v_f32_mov_dual_group_all_b((raw).v3, 0xffffffff, (dg), (dg), (dg), (dg),                   \
                                                       MkWrA(3, 3, 3, 3), yage_undef_f32());                           \
        const float64 t3_ = v_f32_mov_dual_group_all_b((raw).v4, 0xffffffff, (dg), (dg), (dg), (dg),                   \
                                                       MkWrA(3, 3, 3, 3), yage_undef_f32());                           \
        float64 o_ = v_f32_shuffle_b(t0_, (ctx).mask, 0, yage_undef_f32());                                            \
        o_ = v_f32_shuffle_vb(t1_, (ctx).mask, 0, o_, (ctx).p1);                                                       \
        o_ = v_f32_shuffle_vb(t2_, (ctx).mask, 0, o_, (ctx).p2);                                                       \
        o_ = v_f32_shuffle_vb(t3_, (ctx).mask, 0, o_, (ctx).p3);                                                       \
        (dst) = o_;                                                                                                    \
    } while (0)

static inline yage_lin4 yage_uninterleave_4(float256 raw, yage_unint_ctx ctx)
{
    yage_lin4 out;
    YAGE_UNINT_DG(raw, ctx, 0, out.v0);
    YAGE_UNINT_DG(raw, ctx, 1, out.v1);
    YAGE_UNINT_DG(raw, ctx, 2, out.v2);
    YAGE_UNINT_DG(raw, ctx, 3, out.v3);
    return out;
}

// Shuffle mask and odd-lane predicate that widen 64 linear 16-bit elements (two dual groups) to 64 32-bit lanes.
typedef struct {
    uchar256 mask;
    bool64 p_odd;
} yage_unint2_ctx;

static inline yage_unint2_ctx yage_unint2_init(void)
{
    const uint64 lane_id = read_lane_id_4b_b();
    const uchar256 lane_of_byte = read_lane_id_1b_b() >> 2;
    const uchar256 idx = (lane_of_byte & (unsigned char)31) >> 1;
    yage_unint2_ctx c;
    c.mask = (unsigned char)0x80 | ((idx & (unsigned char)8) << 2) | (idx & (unsigned char)7);
    c.p_odd = v_u32_cmp_eq_b(lane_id & 1u, 1u);
    return c;
}
