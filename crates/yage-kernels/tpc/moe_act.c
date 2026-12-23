// The routed experts' activation on the MME path's first GEMM output (moe_up.c's, from h already BF16):
//   c = bf16(clamp * tanh(h / clamp));  a = bf16(max(c, 0)^2)
// Only a tile's rows in use, its first tile_rows[n], are computed. Tiled on F and R so Synapse SRAM-pipelines
// W1 -> it.
// Tensors (TPC order): tile_rows i32 [N_total]; h bf16 [F, R, N_chunk]; out a bf16 [F, R, N_chunk].
// Scalars: clamp, 1 / clamp, tile0, r_step. Index space: [F / 512, R / r_step, N_chunk].
#include "common.h"

void main(tensor tile_rows, tensor h, tensor out, float clamp, float inv_clamp, int tile0, int r_step)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int r_begin = start[1] * r_step;
    const int r_end = end[1] * r_step;

    for (int n = start[2]; n < end[2]; ++n) {
        const int5 nc = {tile0 + n, 0, 0, 0, 0};
        const int used = s_i32_ld_g((__global__ int*)gen_addr(nc, tile_rows));
        const int r_last = r_end < used ? r_end : used;
        for (int r = r_begin; r < r_last; ++r) {
            for (int b = start[0]; b < end[0]; ++b) {
                const int f0 = b << 9;
                const int5 c0 = {f0, r, n, 0, 0};
                const int5 c1 = {f0 + 128, r, n, 0, 0};
                const int5 c2 = {f0 + 256, r, n, 0, 0};
                const int5 c3 = {f0 + 384, r, n, 0, 0};
                float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, h));
                float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, h));
                float128 x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, h));
                float128 x3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c3, h));
                x0.v1 = v_f32_max_b(x0.v1 * inv_clamp, 0.0f);
                x0.v2 = v_f32_max_b(x0.v2 * inv_clamp, 0.0f);
                x1.v1 = v_f32_max_b(x1.v1 * inv_clamp, 0.0f);
                x1.v2 = v_f32_max_b(x1.v2 * inv_clamp, 0.0f);
                x2.v1 = v_f32_max_b(x2.v1 * inv_clamp, 0.0f);
                x2.v2 = v_f32_max_b(x2.v2 * inv_clamp, 0.0f);
                x3.v1 = v_f32_max_b(x3.v1 * inv_clamp, 0.0f);
                x3.v2 = v_f32_max_b(x3.v2 * inv_clamp, 0.0f);
                x0.v1 = v_tanh_fast_f32(x0.v1) * clamp;
                x0.v2 = v_tanh_fast_f32(x0.v2) * clamp;
                x1.v1 = v_tanh_fast_f32(x1.v1) * clamp;
                x1.v2 = v_tanh_fast_f32(x1.v2) * clamp;
                x2.v1 = v_tanh_fast_f32(x2.v1) * clamp;
                x2.v2 = v_tanh_fast_f32(x2.v2) * clamp;
                x3.v1 = v_tanh_fast_f32(x3.v1) * clamp;
                x3.v2 = v_tanh_fast_f32(x3.v2) * clamp;
                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(x0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(x1);
                const bfloat128 b2 = v_convert_f32_to_bf16_all_b(x2);
                const bfloat128 b3 = v_convert_f32_to_bf16_all_b(x3);
                v_bf16_st_tnsr(c0, out, v_bf16_mul_b(b0, b0));
                v_bf16_st_tnsr(c1, out, v_bf16_mul_b(b1, b1));
                v_bf16_st_tnsr(c2, out, v_bf16_mul_b(b2, b2));
                v_bf16_st_tnsr(c3, out, v_bf16_mul_b(b3, b3));
            }
        }
    }
}
