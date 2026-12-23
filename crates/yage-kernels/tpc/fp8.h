// OCP e4m3fn with power-of-two group scales, as Hopper's caches hold them: s = pow2_ceil(amax / 448) per group of 128
// values (0 for an all-zero group), bytes e4m3_RNE(clamp(x / s, ±448)).
// Gaudi2's FP8 (fp8_143) is e4m3fn except exponent field 15, which it reserves for inf/NaN where e4m3fn keeps the
// values 256..448. That binade goes through the hardware converts one binade lower (value / 2, byte - 0x08) and is
// restored around them, so every value converts exactly. The convert also drops the sign of zero: the store restores
// it for values that round to -0, the decode gives +0. A -0 input still stores as 0x00 where Hopper writes 0x80.
// Device byte order: within each chunk of 256 values of a row (the whole row if it is narrower), byte 2i holds chunk
// value i and byte 2i + 1 holds value half + i, half = chunk / 2: a decoded chunk is two vectors in lane order.
#pragma once
#include "common.h"

#define YAGE_E4M3_MAX 448.0f
// Gaudi2 native fp8_143: max finite magnitude 240; 1/240 rounded up in f32 so amax / scale <= 240 always.
#define YAGE_FP8_143_MAX 240.0f
#define YAGE_INV_FP8_143_MAX 0.004166666883975267f

typedef struct {
    float64 scale;
    float64 inv;  // 1 / scale, 0 for an all-zero group
} yage_fp8_scale;

// The scale of a group of 128 values, v as v_convert_bf16_to_f32_all_b gives them.
static inline yage_fp8_scale yage_fp8_group_scale(float128 v)
{
    const float64 amax = yage_lane_max(v_f32_max_b(v_f32_abs_b(v.v1), v_f32_abs_b(v.v2)));
    const int64 s_bits = (as_int64(v_div_f32(amax, (float64)YAGE_E4M3_MAX)) + 0x7fffff) & 0x7f800000;
    yage_fp8_scale s;
    s.scale = as_float64(s_bits);
    s.inv = v_f32_sel_eq_i32_b(s_bits, 0, 0.0f, as_float64((254 << 23) - s_bits));
    return s;
}

// Power-of-two scale s = pow2_ceil(amax / 240) for Gaudi2 native fp8_143 (0 for an all-zero group).
static inline yage_fp8_scale yage_fp8_143_group_scale(float128 v)
{
    const float64 amax = yage_lane_max(v_f32_max_b(v_f32_abs_b(v.v1), v_f32_abs_b(v.v2)));
    const int64 s_bits = (as_int64(amax * YAGE_INV_FP8_143_MAX) + 0x7fffff) & 0x7f800000;
    yage_fp8_scale s;
    s.scale = as_float64(s_bits);
    s.inv = v_f32_sel_eq_i32_b(s_bits, 0, 0.0f, as_float64((254 << 23) - s_bits));
    return s;
}

// x * inv rounded to e4m3fn (RNE, saturating at ±448, keeping the sign of zero), in FP32.
static inline float64 yage_e4m3_round(float64 x, float64 inv)
{
    const float subnormal_magic = 24576.0f;  // 1.5 * 2^14: ulp 2^-9, the e4m3 subnormal step
    const float min_normal = 0.015625f;      // 2^-6
    const float64 y = v_f32_min_b(v_f32_max_b(x * inv, -YAGE_E4M3_MAX), YAGE_E4M3_MAX);
    const int64 b = as_int64(y);
    const float64 normal = as_float64((b + 0x7ffff + ((b >> 20) & 1)) & (int)0xfff00000);
    // The magic-number rounding gives +0 for small negatives; e4m3fn keeps -0.
    const float64 small = as_float64(as_int64((y + subnormal_magic) - subnormal_magic) | (b & (int)0x80000000));
    return v_f32_sel_less_f32_b(v_f32_abs_b(y), min_normal, small, normal);
}

// e4m3 values of a group as the hardware convert takes them: lane order, the top binade halved, and flags for the
// bytes to fix after the convert: 1 where halved, 2 for -0, else 0 (the two cannot coincide).
typedef struct {
    bfloat128 lowered;
    bfloat128 flags;
} yage_e4m3_lanes;

// The e4m3 values of the group v (as v_convert_bf16_to_f32_all_b gives it) under scale s.
static inline yage_e4m3_lanes yage_e4m3_quantize(float128 v, yage_fp8_scale s)
{
    float128 lowered;
    float128 flags;
    const float64 y1 = yage_e4m3_round(v.v1, s.inv);
    const float64 y2 = yage_e4m3_round(v.v2, s.inv);
    lowered.v1 = v_f32_sel_geq_f32_b(v_f32_abs_b(y1), 256.0f, y1 * 0.5f, y1);
    lowered.v2 = v_f32_sel_geq_f32_b(v_f32_abs_b(y2), 256.0f, y2 * 0.5f, y2);
    const int negative_zero = (int)0x80000000;
    flags.v1 = v_f32_sel_eq_i32_b(as_int64(y1), negative_zero, 2.0f,
                                  v_f32_sel_geq_f32_b(v_f32_abs_b(y1), 256.0f, 1.0f, 0.0f));
    flags.v2 = v_f32_sel_eq_i32_b(as_int64(y2), negative_zero, 2.0f,
                                  v_f32_sel_geq_f32_b(v_f32_abs_b(y2), 256.0f, 1.0f, 0.0f));
    yage_e4m3_lanes out;  // e4m3 values are exact in BF16
    out.lowered = v_convert_f32_to_bf16_all_b(lowered);
    out.flags = v_convert_f32_to_bf16_all_b(flags);
    return out;
}

// Lanes [64, 128) moved to [0, 64): the upper half of a 128-wide row.
static inline bfloat128 yage_bf16_upper_half(bfloat128 x)
{
    bfloat128 out = (bfloat128)0;
    out = v_bf16_mov_dual_group_b(x, 0xFFFFFFFF, 2, 0, MkWr(1, 1), out);
    return v_bf16_mov_dual_group_b(x, 0xFFFFFFFF, 3, 1, MkWr(1, 1), out);
}

// Lanes [0, 64) of x and of upper in one vector: the inverse of yage_bf16_upper_half.
static inline bfloat128 yage_bf16_join_halves(bfloat128 x, bfloat128 upper)
{
    x = v_bf16_mov_dual_group_b(upper, 0xFFFFFFFF, 0, 2, MkWr(1, 1), x);
    return v_bf16_mov_dual_group_b(upper, 0xFFFFFFFF, 1, 3, MkWr(1, 1), x);
}

// e4m3fn bytes: byte 2i from a lane i, byte 2i + 1 from b lane i.
static inline uchar256 yage_e4m3_pack(yage_e4m3_lanes a, yage_e4m3_lanes b)
{
    bfloat128_pair_t values;
    values.v1 = a.lowered;
    values.v2 = b.lowered;
    bfloat128_pair_t flags;
    flags.v1 = a.flags;
    flags.v2 = b.flags;
    minifloat256 v = v_convert_bf16_to_f8_all_b(values);
    minifloat256 f = v_convert_bf16_to_f8_all_b(flags);
    const uchar256 bytes = *((uchar256*)&v);
    const uchar256 fb = *((uchar256*)&f);  // 1.0 = 0x38, 2.0 = 0x40
    const uchar256 raised = v_u8_sel_eq_u8_b(fb, (unsigned char)0x38, bytes + (unsigned char)0x08, bytes);
    return v_u8_sel_eq_u8_b(fb, (unsigned char)0x40, (unsigned char)0x80, raised);
}

// e4m3fn bytes to BF16 values (exact; -0 becomes +0): v1 from bytes 0, 2, 4, ..., v2 from bytes 1, 3, 5, ...
static inline bfloat128_pair_t yage_e4m3_unpack(uchar256 bytes)
{
    const uchar256 exponent = bytes & (unsigned char)0x78;
    uchar256 lowered = v_u8_sel_eq_u8_b(exponent, (unsigned char)0x78, bytes - (unsigned char)0x08, bytes);
    uchar256 factor = v_u8_sel_eq_u8_b(exponent, (unsigned char)0x78, (unsigned char)0x40, (unsigned char)0x38);
    bfloat128_pair_t v = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lowered));
    const bfloat128_pair_t f = v_convert_f8_to_bf16_all_b(*((minifloat256*)&factor));
    v.v1 = v.v1 * f.v1;
    v.v2 = v.v2 * f.v2;
    return v;
}

// The FP32 scales of cache row r from group g on, in lanes 0, 1, ... (one vector load).
static inline float64 yage_fp8_scales(tensor scales, int g, int r)
{
    const int5 c = {g, r, 0, 0, 0};
    return v_f32_ld_tnsr_b(c, scales);
}

// An FP32 scale broadcast by LD_G in every lane of a BF16 vector (exact: scales are powers of two).
static inline bfloat128 yage_fp8_scale_bf16(float64 scale)
{
    float128 pair;
    pair.v1 = scale;
    pair.v2 = scale;
    return v_convert_f32_to_bf16_all_b(pair);
}

// Lane i (< 16) of `scales` in every lane of a BF16 vector (exact: scales are powers of two).
static inline bfloat128 yage_fp8_splat(float64 scales, int i)
{
    float128 pair;
    pair.v1 = v_f32_mov_dual_group_all_b(v_f32_shuffle_b(scales, (uchar256)(unsigned char)(0x80 | i), 0, scales),
                                         0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    pair.v2 = pair.v1;
    return v_convert_f32_to_bf16_all_b(pair);
}
