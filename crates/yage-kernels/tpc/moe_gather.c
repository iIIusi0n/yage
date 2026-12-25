// The expert inputs in tile layout (moe_tiles.h): row r of chunk tile n (global tile tile0 + n) is z[t] for its
// pair (t, j). Unused rows (pair < 0) and unused tiles (expert < 0) are skipped: moe_act and moe_combine_rows never
// read them. Tiled along rows (in groups of 4) as well as tile n so Synapse SRAM bundles with 1-3 tiles still
// saturate all 24 TPCs.
// Tensors (TPC order): z bf16 [L, T]; tile_expert i32 [N_total]; pair_of_row i32 [R, N_total]; x bf16 [L, R, N_chunk].
// Scalar: tile0. L % 128 == 0, R % 4 == 0. Index space: [R / 4, N_chunk].
#include "moe_tiles.h"

void main(tensor z, tensor tile_expert, tensor pair_of_row, tensor x, int tile0)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int width = get_dim_size(z, 0);
    const int r_begin = start[0] << 2;
    const int r_end = end[0] << 2;

    for (int n = start[1]; n < end[1]; ++n) {
        const int gn = tile0 + n;
        const int5 nc = {gn, 0, 0, 0, 0};
        if (s_i32_ld_g((__global__ int*)gen_addr(nc, tile_expert)) < 0) {
            continue;
        }
        const int5 pc0 = {r_begin, gn, 0, 0, 0};
        __global__ int* pp = (__global__ int*)gen_addr(pc0, pair_of_row);
        for (int r = r_begin; r < r_end; ++r) {
            const int pair = s_i32_ld_g_inc(&pp);
            if (pair < 0) {
                continue;
            }
            const int t = pair >> YAGE_PAIR_SHIFT;
            int c = 0;
            for (; c + 384 < width; c += 512) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c, t, 0, 0, 0}, z);
                const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, t, 0, 0, 0}, z);
                const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c + 256, t, 0, 0, 0}, z);
                const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c + 384, t, 0, 0, 0}, z);
                v_bf16_st_tnsr((int5){c, r, n, 0, 0}, x, v0);
                v_bf16_st_tnsr((int5){c + 128, r, n, 0, 0}, x, v1);
                v_bf16_st_tnsr((int5){c + 256, r, n, 0, 0}, x, v2);
                v_bf16_st_tnsr((int5){c + 384, r, n, 0, 0}, x, v3);
            }
            for (; c < width; c += 128) {
                v_bf16_st_tnsr((int5){c, r, n, 0, 0}, x, v_bf16_ld_tnsr_b((int5){c, t, 0, 0, 0}, z));
            }
        }
    }
}
