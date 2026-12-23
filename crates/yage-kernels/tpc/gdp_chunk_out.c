// Chunked GDP prefill (Hopper FLA), stage 6: combines the inter-chunk and intra-chunk outputs of every token's last
// Householder step (3*t + 2), rounds to BF16, applies the SiLU output gate and the per-head RMSNorm.
// Tensors (TPC order): o_state, o_intra f32 [64, 64, C, H]; gamma f32 [64, C, H]; proj bf16 [P, W, 1];
// norm bf16 [H * 64]; out bf16 [H * 64, W, 1]. Scalars: gate_col, eps. Index space: [H, W].
#include "common.h"
#include "silu.h"

#define DV 64
#define Q_SCALE 0.08838834764831845f

void main(tensor o_state, tensor o_intra, tensor gamma, tensor proj, tensor norm, tensor out, int gate_col, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int h = start[0]; h < end[0]; ++h) {
        const int5 nc = {h * DV, 0, 0, 0, 0};
        const float64 weight = yage_bf16_to_f32_linear(v_bf16_ld_tnsr_b(nc, norm)).v1;
        int t = start[1];
        for (; t + 3 < end[1]; t += 4) {
            const int s0 = 3 * t + 2, s1 = s0 + 3, s2 = s0 + 6, s3 = s0 + 9;
            const int c0 = s0 >> 6, i0 = s0 & 63;
            const int c1 = s1 >> 6, i1 = s1 & 63;
            const int c2 = s2 >> 6, i2 = s2 & 63;
            const int c3 = s3 >> 6, i3 = s3 & 63;

            const float64 os0 = v_f32_ld_tnsr_b((int5){0, i0, c0, h, 0}, o_state);
            const float64 os1 = v_f32_ld_tnsr_b((int5){0, i1, c1, h, 0}, o_state);
            const float64 os2 = v_f32_ld_tnsr_b((int5){0, i2, c2, h, 0}, o_state);
            const float64 os3 = v_f32_ld_tnsr_b((int5){0, i3, c3, h, 0}, o_state);
            const float64 oi0 = v_f32_ld_tnsr_b((int5){0, i0, c0, h, 0}, o_intra);
            const float64 oi1 = v_f32_ld_tnsr_b((int5){0, i1, c1, h, 0}, o_intra);
            const float64 oi2 = v_f32_ld_tnsr_b((int5){0, i2, c2, h, 0}, o_intra);
            const float64 oi3 = v_f32_ld_tnsr_b((int5){0, i3, c3, h, 0}, o_intra);

            const float64 eg0 = yage_exp(v_f32_ld_g(gen_addr((int5){i0, c0, h, 0, 0}, gamma)));
            const float64 eg1 = yage_exp(v_f32_ld_g(gen_addr((int5){i1, c1, h, 0, 0}, gamma)));
            const float64 eg2 = yage_exp(v_f32_ld_g(gen_addr((int5){i2, c2, h, 0, 0}, gamma)));
            const float64 eg3 = yage_exp(v_f32_ld_g(gen_addr((int5){i3, c3, h, 0, 0}, gamma)));

            const float64 o0 = yage_round_bf16(os0 * eg0 * Q_SCALE + oi0 * Q_SCALE);
            const float64 o1 = yage_round_bf16(os1 * eg1 * Q_SCALE + oi1 * Q_SCALE);
            const float64 o2 = yage_round_bf16(os2 * eg2 * Q_SCALE + oi2 * Q_SCALE);
            const float64 o3 = yage_round_bf16(os3 * eg3 * Q_SCALE + oi3 * Q_SCALE);

            const float64 z0 = yage_bf16_to_f32_linear(v_bf16_ld_tnsr_b((int5){gate_col + h * DV, t, 0, 0, 0}, proj)).v1;
            const float64 z1 = yage_bf16_to_f32_linear(v_bf16_ld_tnsr_b((int5){gate_col + h * DV, t + 1, 0, 0, 0}, proj)).v1;
            const float64 z2 = yage_bf16_to_f32_linear(v_bf16_ld_tnsr_b((int5){gate_col + h * DV, t + 2, 0, 0, 0}, proj)).v1;
            const float64 z3 = yage_bf16_to_f32_linear(v_bf16_ld_tnsr_b((int5){gate_col + h * DV, t + 3, 0, 0, 0}, proj)).v1;

            const float64 x0 = o0 * (z0 * yage_gdp_sigmoid(z0));
            const float64 x1 = o1 * (z1 * yage_gdp_sigmoid(z1));
            const float64 x2 = o2 * (z2 * yage_gdp_sigmoid(z2));
            const float64 x3 = o3 * (z3 * yage_gdp_sigmoid(z3));

            const float64 v0 = yage_lane_sum(x0 * x0) * (1.0f / DV) + eps;
            const float64 v1 = yage_lane_sum(x1 * x1) * (1.0f / DV) + eps;
            const float64 v2 = yage_lane_sum(x2 * x2) * (1.0f / DV) + eps;
            const float64 v3 = yage_lane_sum(x3 * x3) * (1.0f / DV) + eps;

            const float64 y0 = (x0 * yage_rsqrt(v0)) * weight;
            const float64 y1 = (x1 * yage_rsqrt(v1)) * weight;
            const float64 y2 = (x2 * yage_rsqrt(v2)) * weight;
            const float64 y3 = (x3 * yage_rsqrt(v3)) * weight;

            v_bf16_st_tnsr_partial((int5){h * DV, t, 0, 0, 0}, out, yage_f32_to_bf16_lo64(y0), 63, 0);
            v_bf16_st_tnsr_partial((int5){h * DV, t + 1, 0, 0, 0}, out, yage_f32_to_bf16_lo64(y1), 63, 0);
            v_bf16_st_tnsr_partial((int5){h * DV, t + 2, 0, 0, 0}, out, yage_f32_to_bf16_lo64(y2), 63, 0);
            v_bf16_st_tnsr_partial((int5){h * DV, t + 3, 0, 0, 0}, out, yage_f32_to_bf16_lo64(y3), 63, 0);
        }
        for (; t < end[1]; ++t) {
            const int step = 3 * t + 2;
            const int c = step >> 6;
            const int i = step & 63;
            const int5 oc_in = {0, i, c, h, 0};
            const float64 os = v_f32_ld_tnsr_b(oc_in, o_state);
            const float64 oi = v_f32_ld_tnsr_b(oc_in, o_intra);
            const int5 gc = {i, c, h, 0, 0};
            const float64 eg = yage_exp(v_f32_ld_g(gen_addr(gc, gamma)));
            const float64 o = yage_round_bf16(os * eg * Q_SCALE + oi * Q_SCALE);

            const int5 pc = {gate_col + h * DV, t, 0, 0, 0};
            const float64 z = yage_bf16_to_f32_linear(v_bf16_ld_tnsr_b(pc, proj)).v1;
            const float64 x = o * (z * yage_gdp_sigmoid(z));
            const float64 variance = yage_lane_sum(x * x) * (1.0f / DV);
            const float64 y = (x * yage_rsqrt(variance + eps)) * weight;
            const int5 oc_out = {h * DV, t, 0, 0, 0};
            v_bf16_st_tnsr_partial(oc_out, out, yage_f32_to_bf16_lo64(y), 63, 0);
        }
    }
}
