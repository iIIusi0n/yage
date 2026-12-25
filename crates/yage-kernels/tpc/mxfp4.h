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

// part += codes · (xe, xo) for one byte row of weights (inputs k, k + 1 of 256 columns), unscaled: the load-time
// remapped E2M1 codes unpack to native fp8_152 bytes worth code · 2^-14 (exact in BF16) via `brev.u8` + `and 0x8e`.
static inline yage_part256 yage_mxfp4_pair(tensor w, int5 wc, bfloat128 xe, bfloat128 xo, yage_part256 part)
{
    const uchar256 b = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    const uchar256 hi_b = b & (unsigned char)0x8e;
    const uchar256 r = v_u8_brev_b(b);
    const uchar256 lo_b = r & (unsigned char)0x8e;
    const bfloat128_pair_t even = v_convert_h8_to_bf16_all_b(*((minihalf256*)&lo_b));
    const bfloat128_pair_t odd = v_convert_h8_to_bf16_all_b(*((minihalf256*)&hi_b));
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

// The scales of 32-k block `block` for columns c0 .. c0 + 256 as FP32 factors: the e8m0 scales times 2^14 (undoing the
// codes' 2^-14). Computed before the block's products so that its latency hides behind them.
typedef struct {
    float128 lo;
    float128 hi;
} yage_scale256;

static inline yage_scale256 yage_mxfp4_scales(tensor scales, int c0, int block, int e)
{
    const int5 sc = {c0, block, e, 0, 0};
    const uchar256 sb = v_u8_ld_tnsr_b(sc, scales, SW_L0CS);
    const ushort128 su = *((ushort128*)&sb);
    const ushort128 se = ((su & (unsigned short)0x00ff) + (unsigned short)14) << 7;
    const ushort128 so = ((su >> 8) + (unsigned short)14) << 7;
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

// Two tokens sharing one expert's MXFP4 weights: 256 columns, k0..k0+count (multiples of 32).
// Uses the exact same even/odd partial split as yage_mxfp4_gemv256_range so paired and single-token MoE paths
// are bit-for-bit identical in FP32 summation order (required by batched/speculative equivalence).
typedef struct {
    yage_acc256 a0;
    yage_acc256 a1;
} yage_acc256_pair;

static inline yage_scale256 yage_mxfp4_unpack_scales(uchar256 sb)
{
    const ushort128 su = *((ushort128*)&sb);
    const ushort128 se = ((su & (unsigned short)0x00ff) + (unsigned short)14) << 7;
    const ushort128 so = ((su >> 8) + (unsigned short)14) << 7;
    yage_scale256 s;
    s.lo = v_convert_bf16_to_f32_all_b(*((bfloat128*)&se));
    s.hi = v_convert_bf16_to_f32_all_b(*((bfloat128*)&so));
    return s;
}

#define YAGE_MXFP4_PAIR2_STEP(P)                                                                                       \
    do {                                                                                                               \
        const bfloat128 x0e_ = YAGE_MXFP4_INPUT(xp0);                                                                  \
        const bfloat128 x0o_ = YAGE_MXFP4_INPUT(xp0);                                                                  \
        const bfloat128 x1e_ = YAGE_MXFP4_INPUT(xp1);                                                                  \
        const bfloat128 x1o_ = YAGE_MXFP4_INPUT(xp1);                                                                  \
        int5 wr_ = wc;                                                                                                 \
        wr_[1] += (P);                                                                                                 \
        const uchar256 b_ = v_u8_ld_tnsr_b(wr_, w, SW_L0CS);                                                           \
        const uchar256 hi_b_ = b_ & (unsigned char)0x8e;                                                               \
        const uchar256 r_ = v_u8_brev_b(b_);                                                                           \
        const uchar256 lo_b_ = r_ & (unsigned char)0x8e;                                                               \
        const bfloat128_pair_t even_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&lo_b_));                            \
        const bfloat128_pair_t odd_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&hi_b_));                             \
        p0.even.lo = v_bf16_mac_acc32_b(even_.v1, x0e_, p0.even.lo, (e_no_negation) << 1);                             \
        p0.even.hi = v_bf16_mac_acc32_b(even_.v2, x0e_, p0.even.hi, (e_no_negation) << 1);                             \
        p1.even.lo = v_bf16_mac_acc32_b(even_.v1, x1e_, p1.even.lo, (e_no_negation) << 1);                             \
        p1.even.hi = v_bf16_mac_acc32_b(even_.v2, x1e_, p1.even.hi, (e_no_negation) << 1);                             \
        p0.odd.lo = v_bf16_mac_acc32_b(odd_.v1, x0o_, p0.odd.lo, (e_no_negation) << 1);                                \
        p0.odd.hi = v_bf16_mac_acc32_b(odd_.v2, x0o_, p0.odd.hi, (e_no_negation) << 1);                                \
        p1.odd.lo = v_bf16_mac_acc32_b(odd_.v1, x1o_, p1.odd.lo, (e_no_negation) << 1);                                \
        p1.odd.hi = v_bf16_mac_acc32_b(odd_.v2, x1o_, p1.odd.hi, (e_no_negation) << 1);                                \
    } while (0)

static inline yage_acc256_pair yage_mxfp4_gemv256_pair2_range(tensor x, int5 xc0, int5 xc1, tensor w, tensor scales,
                                                              int c0, int e, int k0, int count)
{
    yage_acc256 acc0 = yage_acc256_zero();
    yage_acc256 acc1 = yage_acc256_zero();
    xc0[0] = k0;
    xc1[0] = k0;
    __global__ void* xp0 = gen_addr(xc0, x);
    __global__ void* xp1 = gen_addr(xc1, x);
    const int first = k0 >> 5;
    const int last = (k0 + count) >> 5;
    uchar256 sb = v_u8_ld_tnsr_b((int5){c0, first, e, 0, 0}, scales, SW_L0CS);
    int5 wc = {c0, k0 >> 1, e, 0, 0};
    for (int b = first; b < last; ++b) {
        yage_part256 p0 = yage_part256_zero();
        yage_part256 p1 = yage_part256_zero();
        #pragma unroll 4
        for (int p = 0; p < 12; ++p) {
            YAGE_MXFP4_PAIR2_STEP(p);
        }
        const uchar256 next_sb = v_u8_ld_tnsr_b((int5){c0, b + 1 < last ? b + 1 : b, e, 0, 0}, scales, SW_L0CS);
        #pragma unroll
        for (int p = 12; p < 16; ++p) {
            YAGE_MXFP4_PAIR2_STEP(p);
        }
        const yage_scale256 s = yage_mxfp4_unpack_scales(sb);
        acc0 = yage_mxfp4_scaled(s, acc0, p0);
        acc1 = yage_mxfp4_scaled(s, acc1, p1);
        sb = next_sb;
        wc[1] += 16;
    }
    yage_acc256_pair out;
    out.a0 = acc0;
    out.a1 = acc1;
    return out;
}
