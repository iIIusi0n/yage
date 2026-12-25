// MXFP4 expert GEMV (W4A16): 256 output columns of one expert against one BF16 input row, with FP32 accumulation.
// Weights in Yage's device layout (src/mxfp4.rs; described in mxfp4_dequant.c). Dequantization and the BF16 products
// are exact in FP32, so a result differs from Hopper's only by summation order.
#pragma once
#include "common.h"

// Accumulators of 256 columns, in the lane order of v_bf16_mac_acc32_b: lo = columns [0, 128), hi = [128, 256).
typedef struct {
    float128 lo;
    float128 hi;
} yage_acc256;

static inline yage_acc256 yage_acc256_zero(void)
{
    yage_acc256 acc;
    acc.lo = (float128){0};
    acc.hi = (float128){0};
    return acc;
}

// Unscaled partial sums of one 32-k block; even and odd inputs accumulate apart to hide the 6-cycle MAC latency.
typedef struct {
    yage_acc256 even;
    yage_acc256 odd;
} yage_part256;

// part += codes · (xe, xo) for one byte row of weights (inputs k, k + 1 of 256 columns), unscaled: the E2M1 codes
// become e4m3 bytes worth code · 2^-6 (exact in BF16).
static inline yage_part256 yage_mxfp4_pair(tensor w, int5 wc, bfloat128 xe, bfloat128 xo, yage_part256 part)
{
    const uchar256 b = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    const char256 bs = *((char256*)&b);
    // Every 16-byte group contains all E2M1 codes in native FP8. Selecting
    // by byte leaves the high nibble free to choose any copy in the dual group.
    const uchar256 i = read_lane_id_1b_b();
    const uchar256 table = ((i & (unsigned char)7) << 2) | ((i & (unsigned char)8) << 4);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    uchar256 unused;
    const uchar256 lo_b = v_u8_shuffle_b(table, b | (unsigned char)0x80, 0, unused);
#pragma clang diagnostic pop
    const char256 hi_s = v_i8_ash_b(bs, (char)-2, 0);
    const uchar256 hi_b = *((uchar256*)&hi_s) & (unsigned char)0x9c;
    const bfloat128_pair_t even = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo_b));
    const bfloat128_pair_t odd = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi_b));
    part.even.lo = v_bf16_mac_acc32_b(even.v1, xe, part.even.lo, (e_no_negation) << 1);
    part.even.hi = v_bf16_mac_acc32_b(even.v2, xe, part.even.hi, (e_no_negation) << 1);
    part.odd.lo = v_bf16_mac_acc32_b(odd.v1, xo, part.odd.lo, (e_no_negation) << 1);
    part.odd.hi = v_bf16_mac_acc32_b(odd.v2, xo, part.odd.hi, (e_no_negation) << 1);
    return part;
}

static inline yage_part256 yage_part256_zero(void)
{
    yage_part256 part;
    part.even = yage_acc256_zero();
    part.odd = yage_acc256_zero();
    return part;
}

// The scales of 32-k block `block` for columns c0 .. c0 + 256 as FP32 factors: the e8m0 scales times 2^6 (undoing the
// codes' 2^-6). Computed before the block's products so that its latency hides behind them.
typedef struct {
    float128 lo;
    float128 hi;
} yage_scale256;

static inline yage_scale256 yage_mxfp4_scales(tensor scales, int c0, int block, int e)
{
    const int5 sc = {c0, block, e, 0, 0};
    const uchar256 sb = v_u8_ld_tnsr_b(sc, scales, SW_L0CS);
    const ushort128 su = *((ushort128*)&sb);
    const ushort128 se = ((su & (unsigned short)0x00ff) + (unsigned short)6) << 7;
    const ushort128 so = ((su >> 8) + (unsigned short)6) << 7;
    yage_scale256 s;
    s.lo = v_convert_bf16_to_f32_all_b(*((bfloat128*)&se));
    s.hi = v_convert_bf16_to_f32_all_b(*((bfloat128*)&so));
    return s;
}

// acc + (even + odd sums) · s for one 32-k block: FP32 and powers of two, so the product is exact and only the
// summation order differs from summing dequantized products.
static inline yage_acc256 yage_mxfp4_scaled(yage_scale256 s, yage_acc256 acc, yage_part256 sums)
{
    yage_acc256 part = sums.even;
    part.lo.v1 += sums.odd.lo.v1;
    part.lo.v2 += sums.odd.lo.v2;
    part.hi.v1 += sums.odd.hi.v1;
    part.hi.v2 += sums.odd.hi.v2;
    acc.lo.v1 = v_f32_mac_b(part.lo.v1, s.lo.v1, acc.lo.v1);
    acc.lo.v2 = v_f32_mac_b(part.lo.v2, s.lo.v2, acc.lo.v2);
    acc.hi.v1 = v_f32_mac_b(part.hi.v1, s.hi.v1, acc.hi.v1);
    acc.hi.v2 = v_f32_mac_b(part.hi.v2, s.hi.v2, acc.hi.v2);
    return acc;
}

// The input element at *xp, in every lane, advancing xp to the next: LD_G to a vector broadcasts in the load slot, so
// inputs cost no VPU work.
#define YAGE_MXFP4_INPUT(xp) v_bf16_ld_g_inc_b(&(xp), 0, (bfloat128){0}, 1, 0)

// Byte rows [FROM, TO) of the current 32-k block of one column group (inputs k, k + 1 per row, read in order from
// xp), even and odd inputs in their own MAC chains.
#define YAGE_MXFP4_ROWS(FROM, TO)                                                                                     \
    _Pragma("unroll") for (int p = (FROM); p < (TO); ++p)                                                              \
    {                                                                                                                  \
        const bfloat128 xe = YAGE_MXFP4_INPUT(xp);                                                                    \
        const bfloat128 xo = YAGE_MXFP4_INPUT(xp);                                                                    \
        int5 wr = wc;                                                                                                  \
        wr[1] += p;                                                                                                    \
        part = yage_mxfp4_pair(w, wr, xe, xo, part);                                                                   \
    }

// 256 columns: W[c0 .. c0 + 256, k0 .. k0 + count] · x[k0 .. k0 + count], k0 and count multiples of 32. One loop
// iteration is one 32-k block of 16 byte rows, straight-line, so the next block's scales load and convert while this
// block's products run.
static inline yage_acc256 yage_mxfp4_gemv256_range(tensor x, int5 xc, tensor w, tensor scales, int c0, int e, int k0,
                                                     int count)
{
    yage_acc256 acc = yage_acc256_zero();
    xc[0] = k0;
    __global__ void* xp = gen_addr(xc, x);
    const int first = k0 >> 5;
    const int last = (k0 + count) >> 5;
    yage_scale256 s = yage_mxfp4_scales(scales, c0, first, e);
    int5 wc = {c0, k0 >> 1, e, 0, 0};
    for (int b = first; b < last; ++b) {
        yage_part256 part = yage_part256_zero();
        YAGE_MXFP4_ROWS(0, 11)
        // Leave five pairs to cover the scale latency.
        const yage_scale256 next = yage_mxfp4_scales(scales, c0, b + 1 < last ? b + 1 : b, e);
        YAGE_MXFP4_ROWS(11, 16)
        acc = yage_mxfp4_scaled(s, acc, part);
        s = next;
        wc[1] += 16;
    }
    return acc;
}
