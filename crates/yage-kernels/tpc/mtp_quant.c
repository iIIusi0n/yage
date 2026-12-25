// One positive scale per draft row, shared by all logits. The greedy id needs no rescaling.
// Interleave the two BF16 halves of each 256 columns, just as the loader packs the draft head.
#include "fp8.h"

#define MAX_TILES 32

__local__ bfloat128 x_vlm[MAX_TILES];

void main(tensor x, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int width = get_dim_size(x, 0);
    const int tiles = width >> 7;
    for (int t = start[0]; t < end[0]; ++t) {
        bfloat128 peak_bf = 0;
        for (int v = 0; v < tiles; ++v) {
            const int5 c = {v << 7, t, 0, 0, 0};
            const bfloat128 row = v_bf16_ld_tnsr_b(c, x);
            if (tiles <= MAX_TILES) {
                x_vlm[v] = row;
            }
            peak_bf = v_bf16_max_b(peak_bf, v_bf16_abs_b(row));
        }
        const float64 inv = yage_fp8_143_group_scale(v_convert_bf16_to_f32_all_b(peak_bf)).inv;
        for (int v = 0; v < tiles; v += 2) {
            bfloat128_pair_t pair;
            const int5 lo = {v << 7, t, 0, 0, 0};
            const int5 hi = {(v + 1) << 7, t, 0, 0, 0};
            float128 a = v_convert_bf16_to_f32_all_b(tiles <= MAX_TILES ? x_vlm[v] : v_bf16_ld_tnsr_b(lo, x));
            float128 b = v_convert_bf16_to_f32_all_b(tiles <= MAX_TILES ? x_vlm[v + 1] : v_bf16_ld_tnsr_b(hi, x));
            a.v1 *= inv;
            a.v2 *= inv;
            b.v1 *= inv;
            b.v2 *= inv;
            pair.v1 = v_convert_f32_to_bf16_all_b(a);
            pair.v2 = v_convert_f32_to_bf16_all_b(b);
            v_f8_st_tnsr(lo, out, v_convert_bf16_to_f8_all_b(pair));
        }
    }
}
