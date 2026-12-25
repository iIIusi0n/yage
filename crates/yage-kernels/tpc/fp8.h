// Gaudi2 native fp8_143 (max finite magnitude 240, power-of-two group scales) for KV/index caches and per-row
// activations: s = pow2_ceil(amax / 240) per group of 128 values (0 for an all-zero group). Native fp8_143 packs
// and unpacks in one hardware convert instruction (`v_convert_bf16_to_f8_all_b` / `v_convert_f8_to_bf16_all_b`).
// Device byte order: within each chunk of 256 values of a row (the whole row if it is narrower), byte 2i holds chunk
// value i and byte 2i + 1 holds value half + i, half = chunk / 2: a decoded chunk is two vectors in lane order.
#pragma once
#include "common.h"

// Gaudi2 native fp8_143: max finite magnitude 240; 1/240 rounded up in f32 so amax / scale <= 240 always.
#define YAGE_FP8_143_MAX 240.0f
#define YAGE_INV_FP8_143_MAX 0.004166666883975267f

typedef struct {
    float64 scale;
    float64 inv;  // 1 / scale, 0 for an all-zero group
} yage_fp8_scale;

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

// Native Gaudi2 fp8_143 (max 240, pow2 scale): direct 1-instruction hardware pack & unpack.
static inline bfloat128 yage_fp8_143_quant(float128 v, yage_fp8_scale s)
{
    float128 q;
    q.v1 = v_f32_min_b(v_f32_max_b(v.v1 * s.inv, -YAGE_FP8_143_MAX), YAGE_FP8_143_MAX);
    q.v2 = v_f32_min_b(v_f32_max_b(v.v2 * s.inv, -YAGE_FP8_143_MAX), YAGE_FP8_143_MAX);
    return v_convert_f32_to_bf16_all_b(q);
}

static inline uchar256 yage_fp8_143_pack(bfloat128 a, bfloat128 b)
{
    bfloat128_pair_t values;
    values.v1 = a;
    values.v2 = b;
    const minifloat256 packed = v_convert_bf16_to_f8_all_b(values);
    return *((uchar256*)&packed);
}

static inline bfloat128_pair_t yage_fp8_143_unpack(uchar256 bytes)
{
    return v_convert_f8_to_bf16_all_b(*((minifloat256*)&bytes));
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
