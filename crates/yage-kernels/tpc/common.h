// Shared TPC helpers. Accuracy over speed: these feed rounding points that must match the reference.
#pragma once

// Undefined vector incomes for unpredicated shuffles/moves writing every lane (avoids extra income MOVs).
static inline float64 yage_undef_f32(void)
{
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 x;
    return x;
#pragma clang diagnostic pop
}

static inline int64 yage_undef_i32(void)
{
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    int64 x;
    return x;
#pragma clang diagnostic pop
}

static inline bfloat128 yage_undef_bf16(void)
{
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    bfloat128 x;
    return x;
#pragma clang diagnostic pop
}

// 1/sqrt(x) for positive normal x, close to correctly rounded: bit-trick seed, three Newton steps, then a final
// correction that accounts for the rounding of the squared estimate. A one-ulp error would flip BF16 ties.
static inline float64 yage_rsqrt(float64 value)
{
    float64 estimate = as_float64((int64)0x5f375a86 - (as_int64(value) >> 1));
    const float64 half_input = value * 0.5f;
    estimate = estimate * (1.5f - half_input * estimate * estimate);
    estimate = estimate * (1.5f - half_input * estimate * estimate);
    estimate = estimate * (1.5f - half_input * estimate * estimate);
    const float64 square = estimate * estimate;
    const float64 square_error = v_f32_mac_b(estimate, estimate, -square);
    float64 correction = v_f32_mac_b(-value, square, 1.0f);
    correction = v_f32_mac_b(-value, square_error, correction);
    return v_f32_mac_b(estimate * 0.5f, correction, estimate);
}

// Sum of the 64 lanes, broadcast to every lane. The 3-stage XOR butterfly matches ((0+1)+(2+3))+((4+5)+(6+7)) bit-for-bit.
static inline float64 yage_lane_sum(float64 value)
{
    const uchar256 lane_b = read_lane_id_1b_b() >> 2;
    const uchar256 own = (unsigned char)0x80 | ((lane_b & (unsigned char)8) << 2) | (lane_b & (unsigned char)7);
    value += v_f32_mov_dual_group_all_b(value, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), yage_undef_f32());
    value += v_f32_mov_dual_group_all_b(value, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), yage_undef_f32());
    value += v_f32_mov_group_b(value, 0xffffffff, 63, yage_undef_f32());
    value += v_f32_shuffle_b(value, own ^ (unsigned char)1, 0, yage_undef_f32());
    value += v_f32_shuffle_b(value, own ^ (unsigned char)2, 0, yage_undef_f32());
    value += v_f32_shuffle_b(value, own ^ (unsigned char)4, 0, yage_undef_f32());
    return value;
}

// x / d, correctly rounded except in rare double-rounding cases (one Newton correction of x * fl(1/d)).
static inline float64 yage_div(float64 x, float d, float inv_d)
{
    const float64 q = x * inv_d;
    const float64 r = v_f32_mac_b(-q, (float64)d, x);
    return v_f32_mac_b(r, (float64)inv_d, q);
}

static inline float yage_ld_f32(tensor t, int i)
{
    const int5 c = {i, 0, 0, 0, 0};
    return s_f32_ld_g((__global__ void*)gen_addr(c, t));
}

// Math with measured accuracy (examples/math_probe): v_exp_cephes_f32 is within 1 ulp; v_sigmoid_f32 is unusable for
// negative inputs, so sigmoid is built from exp and an accurate division.
static inline float64 yage_exp(float64 x)
{
    return v_exp_cephes_f32(x);
}

// 2^x without LOOKUP. With x = n + f, |f| <= 1/2, 2^n comes from the exponent
// bits and 2^f from the degree-7 Taylor polynomial in f (coefficients ln(2)^i / i!).
// Evaluate even and odd powers independently to hide MAC latency. Masked -inf maps to zero.
static inline float64 yage_exp2(float64 x)
{
    const float magic = 12582912.0f;
    x = v_f32_min_b(v_f32_max_b(x, -127.0f), 128.0f);
    const float64 rounded = x + magic;
    const float64 f = x - (rounded - magic);
    // A rounded exponent of 128 needs a factor of two outside the exponent field.
    const float64 exponent = v_f32_min_b(rounded, magic + 127.0f);
    const float64 scale = as_float64((as_uint64(exponent) + 127u) << 23);
    const float64 f2 = f * f;
    float64 even = v_f32_mac_b(f2, 0.000154035304f, 0.009618129108f);
    float64 odd = v_f32_mac_b(f2, 0.000015252734f, 0.001333355815f);
    even = v_f32_mac_b(f2, even, 0.24022650696f);
    odd = v_f32_mac_b(f2, odd, 0.05550410866f);
    odd = v_f32_mac_b(f2, odd, 0.69314718056f);
    const float64 y = v_f32_mac_b(f, v_f32_mac_b(f, even, odd), 1.0f);
    return v_f32_sel_geq_f32_b(rounded, magic + 128.0f, y + y, y) * scale;
}

static inline float64 yage_sigmoid(float64 x)
{
    return v_div_f32((float64)1.0f, 1.0f + yage_exp(-x));
}

// log(1 + x) without cancellation (Goldberg): log(u) * x / (u - 1) with u = fl(1 + x).
static inline float64 yage_log1p(float64 x)
{
    const float64 u = 1.0f + x;
    const float64 d = u - 1.0f;
    const float64 scaled = v_log_f32(u) * v_div_f32(x, d);
    return v_f32_sel_eq_f32_b(d, 0.0f, x, scaled);
}

// torch.nn.functional.softplus with beta 1, threshold 20.
static inline float64 yage_softplus(float64 x)
{
    return v_f32_sel_grt_f32_b(x, 20.0f, x, yage_log1p(yage_exp(x)));
}

// BF16 <-> F32 in linear lane order, adapted from GaudiInfer (Apache-2.0). The all-lanes converts interleave lanes,
// which suits elementwise math, but not data that meets f32 rows loaded linearly (the GDP state) or 64-wide groups.

// Elements [0, 64) of `input` in v1 and [64, 128) in v2.
static inline float128 yage_bf16_to_f32_linear(bfloat128 input)
{
    bfloat128_pair_t u;
    u.v1 = v_bf16_unpack_b(input, (e_group_0 << 8) | (e_every_second_element << 9) | (e_lower_half_group << 10), u.v1);
    u.v2 = v_bf16_unpack_b(input, (e_group_1 << 8) | (e_every_second_element << 9) | (e_lower_half_group << 10), u.v2);
    const bfloat128 first = u.v1;
    u.v1 = v_bf16_mov_dual_group_b(u.v2, 0xFFFFFFFF, 0, 1, MkWr(1, 1), u.v1);
    u.v1 = v_bf16_mov_dual_group_b(first, 0xFFFFFFFF, 1, 2, MkWr(1, 1), u.v1);
    u.v1 = v_bf16_mov_dual_group_b(u.v2, 0xFFFFFFFF, 1, 3, MkWr(1, 1), u.v1);
    u.v2 = v_bf16_mov_dual_group_b(first, 0xFFFFFFFF, 2, 0, MkWr(1, 1), u.v2);
    u.v2 = v_bf16_mov_dual_group_b(u.v2, 0xFFFFFFFF, 2, 1, MkWr(1, 1), u.v2);
    u.v2 = v_bf16_mov_dual_group_b(first, 0xFFFFFFFF, 3, 2, MkWr(1, 1), u.v2);
    float128 result;
    result.v1 = v_convert_bf16_to_f32_all_b(u.v1).v1;
    result.v2 = v_convert_bf16_to_f32_all_b(u.v2).v1;
    return result;
}

// `x` rounded to BF16 (RHNE) in elements [0, 64); store it with v_bf16_st_tnsr_partial(..., 63, 0).
static inline bfloat128 yage_f32_to_bf16_lo64(float64 x)
{
    const bfloat128 sparse = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, yage_undef_bf16());
    bfloat128 packed = v_bf16_pack_b(sparse, SW_GROUP_0 | SW_STRIDE_2, yage_undef_bf16());
    packed = v_bf16_pack_b(sparse, SW_GROUP_1 | SW_STRIDE_2, packed);
    return v_bf16_mov_dual_group_pack_b(packed, SW_PACK21, yage_undef_bf16());
}

// `lo` in elements [0, 64) and `hi` in [64, 128) rounded to BF16 (RHNE) in linear lane order.
static inline bfloat128 yage_f32_to_bf16_linear(float64 lo, float64 hi)
{
    const bfloat128 a = yage_f32_to_bf16_lo64(lo);
    const bfloat128 b = yage_f32_to_bf16_lo64(hi);
    return v_bf16_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), a);
}

static inline float64 yage_round_bf16(float64 x)
{
    float128 pair;
    pair.v1 = x;
    pair.v2 = x;
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(pair)).v1;
}

// Maximum and minimum of the 64 lanes, broadcast to every lane.
#define YAGE_LANE_REDUCE(name, op)                                                                                    \
    static inline float64 name(float64 value)                                                                          \
    {                                                                                                                  \
        const uchar256 lane_b = read_lane_id_1b_b() >> 2;                                                              \
        const uchar256 own = (unsigned char)0x80 | ((lane_b & (unsigned char)8) << 2) | (lane_b & (unsigned char)7);   \
        value = op(value, v_f32_mov_dual_group_all_b(value, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3),                 \
                                                     yage_undef_f32()));                                               \
        value = op(value, v_f32_mov_dual_group_all_b(value, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3),                 \
                                                     yage_undef_f32()));                                               \
        value = op(value, v_f32_mov_group_b(value, 0xffffffff, 63, yage_undef_f32()));                                 \
        value = op(value, v_f32_shuffle_b(value, own ^ (unsigned char)1, 0, yage_undef_f32()));                        \
        value = op(value, v_f32_shuffle_b(value, own ^ (unsigned char)2, 0, yage_undef_f32()));                        \
        value = op(value, v_f32_shuffle_b(value, own ^ (unsigned char)4, 0, yage_undef_f32()));                        \
        return value;                                                                                                  \
    }
#define YAGE_MAX(a, b) v_f32_max_b((a), (b))
#define YAGE_MIN(a, b) v_f32_min_b((a), (b))
YAGE_LANE_REDUCE(yage_lane_max, YAGE_MAX)
YAGE_LANE_REDUCE(yage_lane_min, YAGE_MIN)

// Lane `lane` (0..127) of a BF16 vector in every lane: a shuffle inside its dual group (32 lanes: bit 5 of the
// selector picks the upper 16-lane group), then a copy of that dual group to all four. `lane >> 5` must be a constant.
#define YAGE_BF16_BROADCAST(v, lane)                                                                                  \
    v_bf16_mov_dual_group_all_b(                                                                                       \
        v_bf16_shuffle_b((v), (uchar256)(unsigned char)(0x80 | (((lane) & 16) << 1) | ((lane) & 15)), 0,               \
                         yage_undef_bf16()),                                                                           \
        0xffffffff, (lane) >> 5, (lane) >> 5, (lane) >> 5, (lane) >> 5, MkWrA(3, 3, 3, 3), yage_undef_bf16())
