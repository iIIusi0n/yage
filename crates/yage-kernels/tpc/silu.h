// FP32 SiLU and sigmoid for GDP. Multiply by the numerator before the final
// correction so SiLU avoids rounding a separate sigmoid.
#pragma once

static inline float64 yage_sigmoid_mul(float64 x, float64 a)
{
    // exp(-x) = 2^n (1 + expm1(r)). Keep the range reduction accurate with a
    // split ln(2). Beyond these bounds SiLU rounds to x or flushes to zero.
    const float64 z = v_f32_max_b(v_f32_min_b(-x, 92.0f), -18.0f);
    const float magic = 12582912.0f;
    const float64 rounded = v_f32_mac_b(z, 1.4426950408889634f, magic);
    const float64 n = rounded - magic;
    float64 r = v_f32_mac_b(n, -0.693145751953125f, z);
    r = v_f32_mac_b(n, -1.428606765330187e-6f, r);
    const float64 r2 = r * r;
    float64 even = v_f32_mac_b(r2, 1.0f / 40320, 1.0f / 720);
    float64 odd = v_f32_mac_b(r2, 1.0f / 5040, 1.0f / 120);
    even = v_f32_mac_b(r2, even, 1.0f / 24);
    odd = v_f32_mac_b(r2, odd, 1.0f / 6);
    even = v_f32_mac_b(r2, even, 0.5f);
    const float64 p = v_f32_mac_b(r2, v_f32_mac_b(r, odd, even), r);

    // Divide both terms by 256 so the denominator and its reciprocal stay
    // normal even in the negative tail. Retain the rounding residual of 1+exp.
    const float unit = 1.0f / 256;
    // The low bits of magic + n encode n modulo 256. Bias the exponent by 127 - 8.
    const float64 scale = as_float64((as_uint64(rounded) + 119u) << 23);
    const float64 base = scale + unit;
    const float64 lost = v_f32_sel_grt_f32_b(scale, unit, (scale - base) + unit, (unit - base) + scale);
    const float64 d = v_f32_mac_b(scale, p, base);
    const float64 lo = v_f32_mac_b(scale, p, base - d) + lost;
    // Reciprocal bit estimate, three Newton steps, then one quotient residual correction.
    float64 inv = as_float64((int64)0x7ef311c3 - as_int64(d));
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        inv *= v_f32_mac_b(-d, inv, 2.0f);
    }
    const float64 num = a * unit;
    const float64 q = num * inv;
    const float64 rem = v_f32_mac_b(-lo, q, v_f32_mac_b(-d, q, num));
    const float64 result = v_f32_mac_b(inv, rem, q);
    // Scaling can flush tiny numerators and the approximate quotient can overflow
    // near FLT_MAX. In these ranges the rounded limits are sufficient.
    const float64 y = v_f32_sel_less_f32_b(v_f32_abs_b(x), 0x1p-25f, a * 0.5f, result);
    return v_f32_sel_less_f32_b(x, -92.0f, 0.0f, v_f32_sel_grt_f32_b(x, 18.0f, a, y));
}

static inline float64 yage_silu(float64 x)
{
    return yage_sigmoid_mul(x, x);
}

static inline float64 yage_gdp_sigmoid(float64 x)
{
    return yage_sigmoid_mul(x, (float64)1.0f);
}
