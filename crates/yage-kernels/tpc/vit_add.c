// The vision encoder's residual add: sum = bf16(a + b), the FP32 sum of two BF16 values rounded once.
// Tensors (TPC order): a, b, sum bf16 [H, T]. H % 128 == 0. Index space: [H / 128, T].

void main(tensor a, tensor b, tensor sum)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int t = start[1]; t < end[1]; ++t) {
        for (int v = start[0]; v < end[0]; ++v) {
            const int5 c = {v << 7, t, 0, 0, 0};
            float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, a));
            const float128 y = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, b));
            x.v1 = x.v1 + y.v1;
            x.v2 = x.v2 + y.v2;
            v_bf16_st_tnsr(c, sum, v_convert_f32_to_bf16_all_b(x));
        }
    }
}
