// The vision encoder's 2-D RoPE and the split into heads (pixtral.py `_apply_rotary_emb_vit_complex`): every
// 128-wide head of a projection row holds its 64 complex pairs as [re x 64 | im x 64] (the loader reorders the
// projection's rows from the checkpoint's interleaved pairs), and
//   out = bf16([re * cos - im * sin | re * sin + im * cos]), each product and sum a separate FP32 operation.
// With rotate == 0 (the value projection) the heads are copied unchanged.
// Tensors (TPC order): x bf16 [128 H, R, G]; cos, sin f32 [64, R, G], the angles of a row's position;
// out bf16 [128, R, H, G]. Scalar: rotate. Index space: [R, G].
#include "common.h"

void main(tensor x, tensor cos, tensor sin, tensor out, int rotate)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int heads = get_dim_size(out, 2);
    for (int g = start[1]; g < end[1]; ++g) {
        for (int r = start[0]; r < end[0]; ++r) {
            const int5 tc = {0, r, g, 0, 0};
            float64 c = 0.0f, s = 0.0f;
            if (rotate) {
                c = v_f32_ld_tnsr_b(tc, cos);
                s = v_f32_ld_tnsr_b(tc, sin);
            }
            for (int h = 0; h < heads; ++h) {
                const int5 ic = {h << 7, r, g, 0, 0};
                const int5 oc = {0, r, h, g, 0};
                const bfloat128 v = v_bf16_ld_tnsr_b(ic, x);
                if (rotate) {
                    const float128 f = yage_bf16_to_f32_linear(v);
                    const float64 rc = f.v1 * c;
                    const float64 is = f.v2 * s;
                    const float64 rs = f.v1 * s;
                    const float64 ic2 = f.v2 * c;
                    const float64 re = rc - is;
                    const float64 im = rs + ic2;
                    v_bf16_st_tnsr(oc, out, yage_f32_to_bf16_linear(re, im));
                } else {
                    v_bf16_st_tnsr(oc, out, v);
                }
            }
        }
    }
}
