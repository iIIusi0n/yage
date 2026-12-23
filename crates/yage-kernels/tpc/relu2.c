// Clamped squared ReLU of the dense and shared FFNs (mlp.py `_clamped_relu2_kernel`):
//   out = bf16(relu(c * tanh(x * (1/c)))^2), all in fp32, one rounding.
// Tensors (TPC order): x bf16 [F, T], out bf16 [F, T]. Scalars: c, 1/c. Index space: [F / 128, T].
// The loop stays rolled: a decode member runs one iteration, cold, and its code costs more than its arithmetic.

void main(tensor x, tensor out, float clamp, float inv_clamp)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int t = start[1]; t < end[1]; ++t) {
        for (int f = start[0]; f < end[0]; ++f) {
            const int5 c = {f << 7, t, 0, 0, 0};
            float128 v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            v.v1 = v_f32_max_b(v_tanh_f32(v.v1 * inv_clamp) * clamp, 0.0f);
            v.v2 = v_f32_max_b(v_tanh_f32(v.v2 * inv_clamp) * clamp, 0.0f);
            v.v1 = v.v1 * v.v1;
            v.v2 = v.v2 * v.v2;
            v_bf16_st_tnsr(c, out, v_convert_f32_to_bf16_all_b(v));
        }
    }
}
