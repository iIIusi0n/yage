// scores [K,16,tc] -> unnormalized BF16 probabilities and FP32 reciprocal sums [16,tc].
// Selection is either a membership mask [K,tc] or a prefix count [T] for contiguous/gathered keys.
// 4-way interleaved Pass 1 (max) and Pass 2 (non-positive exp2) hides all 4-cycle FMA latencies.
#include "common.h"

__local__ float64 buf[256]; // 64 KiB for 16384 keys, no LOOKUP instructions.

// 1 <= l <= 16384 for nonempty rows. Avoid v_div_f32 (would limit VLM to 16 KiB).
static inline float64 reciprocal(float64 l)
{
    const float64 x = v_f32_max_b(l, 1.0f);
    float64 y = as_float64((int64)0x7ef311c3 - as_int64(x));
    for (int i = 0; i < 3; ++i) {
        y = y * v_f32_mac_b(-x, y, 2.0f);
    }
    y = v_f32_mac_b(y, v_f32_mac_b(-x, y, 1.0f), y);
    return v_f32_sel_grt_f32_b(l, 0.0f, y, 0.0f);
}

// 4-way interleaved yage_exp2 for inputs <= 0 (bit-exact match to yage_exp2(x <= 0), skips +128 clamp/doubling).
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

void main(tensor scores, tensor selection, tensor probs, tensor inv_l, float scale, int t0, int masked)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int vecs = get_dim_size(scores, 0) >> 6;
    const int64 lane = as_int64(read_lane_id_4b_b());
    const float neg_inf = -as_float(0x7f800000);

    for (int t = start[1]; t < end[1]; ++t) {
        int limit = 0;
        if (!masked) {
            const int5 cc = {t0 + t, 0, 0, 0, 0};
            limit = s_i32_ld_g((__global__ int*)gen_addr(cc, selection));
        }
        const int full_prefix = !masked && limit >= (vecs << 6);
        for (int h = start[0]; h < end[0]; ++h) {
            float64 m0 = neg_inf, m1 = neg_inf, m2 = neg_inf, m3 = neg_inf;
            int v = 0;
            if (full_prefix) {
                for (; v + 3 < vecs; v += 4) {
                    const float64 s0 = v_f32_ld_tnsr_b((int5){v << 6, h, t, 0, 0}, scores) * scale;
                    const float64 s1 = v_f32_ld_tnsr_b((int5){(v + 1) << 6, h, t, 0, 0}, scores) * scale;
                    const float64 s2 = v_f32_ld_tnsr_b((int5){(v + 2) << 6, h, t, 0, 0}, scores) * scale;
                    const float64 s3 = v_f32_ld_tnsr_b((int5){(v + 3) << 6, h, t, 0, 0}, scores) * scale;
                    buf[v] = s0;
                    buf[v + 1] = s1;
                    buf[v + 2] = s2;
                    buf[v + 3] = s3;
                    m0 = v_f32_max_b(m0, s0);
                    m1 = v_f32_max_b(m1, s1);
                    m2 = v_f32_max_b(m2, s2);
                    m3 = v_f32_max_b(m3, s3);
                }
            } else if (masked) {
                for (; v + 3 < vecs; v += 4) {
                    const float64 r0 = v_f32_ld_tnsr_b((int5){v << 6, h, t, 0, 0}, scores) * scale;
                    const float64 r1 = v_f32_ld_tnsr_b((int5){(v + 1) << 6, h, t, 0, 0}, scores) * scale;
                    const float64 r2 = v_f32_ld_tnsr_b((int5){(v + 2) << 6, h, t, 0, 0}, scores) * scale;
                    const float64 r3 = v_f32_ld_tnsr_b((int5){(v + 3) << 6, h, t, 0, 0}, scores) * scale;
                    const int64 k0 = v_i32_ld_tnsr_b((int5){v << 6, t, 0, 0, 0}, selection);
                    const int64 k1 = v_i32_ld_tnsr_b((int5){(v + 1) << 6, t, 0, 0, 0}, selection);
                    const int64 k2 = v_i32_ld_tnsr_b((int5){(v + 2) << 6, t, 0, 0, 0}, selection);
                    const int64 k3 = v_i32_ld_tnsr_b((int5){(v + 3) << 6, t, 0, 0, 0}, selection);
                    const float64 s0 = v_f32_sel_eq_i32_b(k0, 0, neg_inf, r0);
                    const float64 s1 = v_f32_sel_eq_i32_b(k1, 0, neg_inf, r1);
                    const float64 s2 = v_f32_sel_eq_i32_b(k2, 0, neg_inf, r2);
                    const float64 s3 = v_f32_sel_eq_i32_b(k3, 0, neg_inf, r3);
                    buf[v] = s0;
                    buf[v + 1] = s1;
                    buf[v + 2] = s2;
                    buf[v + 3] = s3;
                    m0 = v_f32_max_b(m0, s0);
                    m1 = v_f32_max_b(m1, s1);
                    m2 = v_f32_max_b(m2, s2);
                    m3 = v_f32_max_b(m3, s3);
                }
            } else {
                for (; v + 3 < vecs; v += 4) {
                    const float64 r0 = v_f32_ld_tnsr_b((int5){v << 6, h, t, 0, 0}, scores) * scale;
                    const float64 r1 = v_f32_ld_tnsr_b((int5){(v + 1) << 6, h, t, 0, 0}, scores) * scale;
                    const float64 r2 = v_f32_ld_tnsr_b((int5){(v + 2) << 6, h, t, 0, 0}, scores) * scale;
                    const float64 r3 = v_f32_ld_tnsr_b((int5){(v + 3) << 6, h, t, 0, 0}, scores) * scale;
                    const float64 s0 = v_f32_sel_less_i32_b(lane + (v << 6), limit, r0, neg_inf);
                    const float64 s1 = v_f32_sel_less_i32_b(lane + ((v + 1) << 6), limit, r1, neg_inf);
                    const float64 s2 = v_f32_sel_less_i32_b(lane + ((v + 2) << 6), limit, r2, neg_inf);
                    const float64 s3 = v_f32_sel_less_i32_b(lane + ((v + 3) << 6), limit, r3, neg_inf);
                    buf[v] = s0;
                    buf[v + 1] = s1;
                    buf[v + 2] = s2;
                    buf[v + 3] = s3;
                    m0 = v_f32_max_b(m0, s0);
                    m1 = v_f32_max_b(m1, s1);
                    m2 = v_f32_max_b(m2, s2);
                    m3 = v_f32_max_b(m3, s3);
                }
            }
            for (; v < vecs; ++v) {
                const float64 raw = v_f32_ld_tnsr_b((int5){v << 6, h, t, 0, 0}, scores) * scale;
                float64 s;
                if (masked) {
                    s = v_f32_sel_eq_i32_b(v_i32_ld_tnsr_b((int5){v << 6, t, 0, 0, 0}, selection), 0, neg_inf, raw);
                } else {
                    s = v_f32_sel_less_i32_b(lane + (v << 6), limit, raw, neg_inf);
                }
                buf[v] = s;
                m0 = v_f32_max_b(m0, s);
            }
            const float64 m = yage_lane_max(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)));
            const float64 safe = v_f32_sel_eq_f32_b(m, neg_inf, 0.0f, m);

            float64 l0 = 0.0f, l1 = 0.0f;
            v = 0;
            for (; v + 3 < vecs; v += 4) {
                float64 a0, a1, a2, a3;
                EXP2_NONPOS4(buf[v] - safe, buf[v + 1] - safe, buf[v + 2] - safe, buf[v + 3] - safe, a0, a1, a2, a3);
                l0 += a0 + a1;
                l1 += a2 + a3;
                v_bf16_st_tnsr((int5){v << 6, h, t, 0, 0}, probs, yage_f32_to_bf16_linear(a0, a1));
                v_bf16_st_tnsr((int5){(v + 2) << 6, h, t, 0, 0}, probs, yage_f32_to_bf16_linear(a2, a3));
            }
            for (; v < vecs; v += 2) {
                const float64 a = yage_exp2(buf[v] - safe);
                const float64 b = yage_exp2(buf[v + 1] - safe);
                l0 += a + b;
                v_bf16_st_tnsr((int5){v << 6, h, t, 0, 0}, probs, yage_f32_to_bf16_linear(a, b));
            }
            const int5 ic = {h, t, 0, 0, 0};
            v_f32_st_tnsr_partial(ic, inv_l, reciprocal(yage_lane_sum(l0 + l1)), 0, 0);
        }
    }
}
