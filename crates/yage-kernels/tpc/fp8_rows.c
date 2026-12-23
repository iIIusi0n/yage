// e4m3 quantize-dequantize per group of 128 values (fp8.h): the BF16 values of Hopper's e4m3 indexer query.
// Tensors (TPC order): x bf16 [C, T]; out bf16 [C, T]. Index space: [C / 128, T].
#include "fp8.h"

void main(tensor x, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int t = start[1]; t < end[1]; ++t) {
        for (int g = start[0]; g < end[0]; ++g) {
            const int5 c = {g << 7, t, 0, 0, 0};
            const float128 v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            const yage_fp8_scale s = yage_fp8_group_scale(v);
            float128 r;  // e4m3 value * power of two: exact
            r.v1 = yage_e4m3_round(v.v1, s.inv) * s.scale;
            r.v2 = yage_e4m3_round(v.v2, s.inv) * s.scale;
            v_bf16_st_tnsr(c, out, v_convert_f32_to_bf16_all_b(r));
        }
    }
}
