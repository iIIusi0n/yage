// New tokens into an e4m3 cache (fp8.h): each token's row (its position's row in its sequence's pages, seqs.h) gets
// its bytes, in device order, and its FP32 group scales. C is 128 or a multiple of 256.
// Tensors (TPC order): x bf16 [C, T]; seqs i32 [1 + P, B]; values_in, scales_in (not read: the memory the outputs
// occupy, see src/glue); out values u8 [C, L]; scales f32 [C / 128, L]. Scalar: members. Index space:
// [ceil(C / 256), T], or for a prompt a work list [members] of equal token ranges (members > 0).
#include "fp8.h"
#include "seqs.h"

void main(tensor x, tensor seqs, tensor values_in, tensor scales_in, tensor values, tensor scales, int members)
{
    int5 start = get_index_space_offset();
    int5 end = start + get_index_space_size();
    const int out_width = get_dim_size(values, 0);
    const int narrow = out_width < 256;
    if (members > 0) {
        const int m = start[0];
        const int tokens = get_dim_size(x, 1);
        start[0] = 0;
        end[0] = (out_width + 255) >> 8;
        start[1] = m * tokens / members;
        end[1] = (m + 1) * tokens / members;
    }
    for (int t = start[1]; t < end[1]; ++t) {
        const yage_token k = yage_token_at(seqs, t, get_dim_size(x, 1));
        const int row = yage_row(seqs, k.sequence, k.position);
        for (int c = start[0]; c < end[0]; ++c) {
            const int5 ac = {c << 8, t, 0, 0, 0};
            const float128 va = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ac, x));
            const yage_fp8_scale sa = yage_fp8_group_scale(va);
            const yage_e4m3_lanes a = yage_e4m3_quantize(va, sa);
            yage_e4m3_lanes b;
            const int5 vc = {c << 8, row, 0, 0, 0};
            const int5 sc = {2 * c, row, 0, 0, 0};
            v_f32_st_tnsr_partial(sc, scales, sa.scale, 0, 0);
            if (narrow) {
                b.lowered = yage_bf16_upper_half(a.lowered);
                b.flags = yage_bf16_upper_half(a.flags);
                v_u8_st_tnsr_partial(vc, values, yage_e4m3_pack(a, b), 127, 0);
            } else {
                const int5 bc = {(c << 8) + 128, t, 0, 0, 0};
                const float128 vb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc, x));
                const yage_fp8_scale sb = yage_fp8_group_scale(vb);
                b = yage_e4m3_quantize(vb, sb);
                v_u8_st_tnsr(vc, values, yage_e4m3_pack(a, b));
                const int5 sc_b = {2 * c + 1, row, 0, 0, 0};
                v_f32_st_tnsr_partial(sc_b, scales, sb.scale, 0, 0);
            }
        }
    }
}
