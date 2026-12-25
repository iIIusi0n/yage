// Wide residual step: an optional write, then one or two read + RMSNorms of each token's 3 BF16 streams, computed as
// the reference's fused kernel does. Compiled once per variant (wide_*.c): WIDE_WRITE writes the update into the
// streams first; WIDE_EXTRA makes the update fp32(update) + fp32(extra), not rounded (routed + shared expert);
// WIDE_READS is 1 or 2.
// Tensors (TPC order; H % 128 == 0, H <= 4096): streams bf16 [H, 3, T]; update bf16 [H, T] (WIDE_WRITE);
// extra bf16 [H, T] (WIDE_EXTRA); coeffs f32 [16]: [0,3) write_s, [3,6) retention_s, [6,9) read_s, [9,12) read2_s
// (src/wide.rs); norm bf16 [H]; norm2 bf16 [H] (WIDE_READS == 2); new_streams bf16 [H, 3, T] (WIDE_WRITE);
// out bf16 [H, T]; out2 bf16 [H, T] (WIDE_READS == 2). Scalars: eps, then eps2 when WIDE_READS == 2. Index space: [T].
//   new_streams: x_s = bf16(fma(update, write_s, x_s * retention_s))
//   out: m = bf16(sum_s fma(read_s, x_s)); out = bf16(m * rsqrt(sum(m^2) / H + eps) * w)

#include "common.h"

#define WIDE_MAX_TILES 32

void main(tensor streams,
#if WIDE_WRITE
          tensor update,
#if WIDE_EXTRA
          tensor extra,
#endif
#endif
          tensor coeffs, tensor norm,
#if WIDE_READS == 2
          tensor norm2,
#endif
#if WIDE_WRITE
          tensor new_streams,
#endif
          tensor out,
#if WIDE_READS == 2
          tensor out2, float eps, float eps2)
#else
          float eps)
#endif
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int hidden = get_dim_size(streams, 0);
    const int tiles = hidden >> 7;
    const float inv_hidden = 1.0f / (float)hidden;

    const float64 cv = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, coeffs);
#define COEFF(I)                                                                                                       \
    v_f32_mov_dual_group_all_b(                                                                                        \
        v_f32_shuffle_b(cv, (uchar256)(unsigned char)(0x80 | (((I) & 8) << 2) | ((I) & 7)), 0, yage_undef_f32()),      \
        0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), yage_undef_f32())
#if WIDE_WRITE
    const float64 write0 = COEFF(0), write1 = COEFF(1), write2 = COEFF(2);
    const float64 keep0 = COEFF(3), keep1 = COEFF(4), keep2 = COEFF(5);
#endif
    const float64 read0 = COEFF(6), read1 = COEFF(7), read2 = COEFF(8);
#if WIDE_READS == 2
    const float64 read2_0 = COEFF(9), read2_1 = COEFF(10), read2_2 = COEFF(11);
    bfloat128 mixed2[WIDE_MAX_TILES];
#endif
#undef COEFF
    bfloat128 mixed[WIDE_MAX_TILES];

    for (int t = start[0]; t < end[0]; ++t) {
        float128 squares = {0};
#if WIDE_READS == 2
        float128 squares2 = {0};
#endif
        for (int v = 0; v < tiles; ++v) {
            const int c = v << 7;
#if WIDE_WRITE
            const int5 uc = {c, t, 0, 0, 0};
            float128 upd = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update));
#if WIDE_EXTRA
            const float128 ex = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, extra));
            upd.v1 = upd.v1 + ex.v1;
            upd.v2 = upd.v2 + ex.v2;
#endif
#endif
            // Load all 3 streams before any new_streams store so ST_TNSR never blocks subsequent stream loads.
            bfloat128 xs0 = v_bf16_ld_tnsr_b((int5){c, 0, t, 0, 0}, streams);
            bfloat128 xs1 = v_bf16_ld_tnsr_b((int5){c, 1, t, 0, 0}, streams);
            bfloat128 xs2 = v_bf16_ld_tnsr_b((int5){c, 2, t, 0, 0}, streams);
            float128 xf0 = v_convert_bf16_to_f32_all_b(xs0);
            float128 xf1 = v_convert_bf16_to_f32_all_b(xs1);
            float128 xf2 = v_convert_bf16_to_f32_all_b(xs2);
#if WIDE_WRITE
            float128 y0, y1, y2;
            y0.v1 = v_f32_mac_b(upd.v1, write0, xf0.v1 * keep0);
            y0.v2 = v_f32_mac_b(upd.v2, write0, xf0.v2 * keep0);
            y1.v1 = v_f32_mac_b(upd.v1, write1, xf1.v1 * keep1);
            y1.v2 = v_f32_mac_b(upd.v2, write1, xf1.v2 * keep1);
            y2.v1 = v_f32_mac_b(upd.v1, write2, xf2.v1 * keep2);
            y2.v2 = v_f32_mac_b(upd.v2, write2, xf2.v2 * keep2);
            xs0 = v_convert_f32_to_bf16_all_b(y0);
            xs1 = v_convert_f32_to_bf16_all_b(y1);
            xs2 = v_convert_f32_to_bf16_all_b(y2);
            v_bf16_st_tnsr((int5){c, 0, t, 0, 0}, new_streams, xs0);
            v_bf16_st_tnsr((int5){c, 1, t, 0, 0}, new_streams, xs1);
            v_bf16_st_tnsr((int5){c, 2, t, 0, 0}, new_streams, xs2);
            xf0 = v_convert_bf16_to_f32_all_b(xs0);
            xf1 = v_convert_bf16_to_f32_all_b(xs1);
            xf2 = v_convert_bf16_to_f32_all_b(xs2);
#endif
            float128 mix = {0};
            mix = v_f32_madd_x2_b(xf0, read0, mix, read0);
            mix = v_f32_madd_x2_b(xf1, read1, mix, read1);
            mix = v_f32_madd_x2_b(xf2, read2, mix, read2);
#if WIDE_READS == 2
            float128 mix2 = {0};
            mix2 = v_f32_madd_x2_b(xf0, read2_0, mix2, read2_0);
            mix2 = v_f32_madd_x2_b(xf1, read2_1, mix2, read2_1);
            mix2 = v_f32_madd_x2_b(xf2, read2_2, mix2, read2_2);
#endif
            const bfloat128 m = v_convert_f32_to_bf16_all_b(mix);
            mixed[v] = m;
            squares = v_bf16_mac_acc32_b(m, m, squares, (e_no_negation) << 1);
#if WIDE_READS == 2
            const bfloat128 m2 = v_convert_f32_to_bf16_all_b(mix2);
            mixed2[v] = m2;
            squares2 = v_bf16_mac_acc32_b(m2, m2, squares2, (e_no_negation) << 1);
#endif
        }

        const float64 variance = yage_div(yage_lane_sum(squares.v1 + squares.v2), (float)hidden, inv_hidden);
        const float64 rstd = yage_rsqrt(variance + eps);
#if WIDE_READS == 2
        const float64 variance2 = yage_div(yage_lane_sum(squares2.v1 + squares2.v2), (float)hidden, inv_hidden);
        const float64 rstd2 = yage_rsqrt(variance2 + eps2);
#endif
        for (int v = 0; v < tiles; ++v) {
            const int c = v << 7;
            const int5 wc = {c, 0, 0, 0, 0};
            const int5 oc = {c, t, 0, 0, 0};
            const float128 w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm));
            float128 y = v_convert_bf16_to_f32_all_b(mixed[v]);
            y.v1 = (y.v1 * rstd) * w.v1;
            y.v2 = (y.v2 * rstd) * w.v2;
            v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(y));
#if WIDE_READS == 2
            const float128 w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm2));
            float128 y2 = v_convert_bf16_to_f32_all_b(mixed2[v]);
            y2.v1 = (y2.v1 * rstd2) * w2.v1;
            y2.v2 = (y2.v2 * rstd2) * w2.v2;
            v_bf16_st_tnsr(oc, out2, v_convert_f32_to_bf16_all_b(y2));
#endif
        }
    }
}
