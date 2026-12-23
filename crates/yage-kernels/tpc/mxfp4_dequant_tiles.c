// MXFP4 -> BF16 dequantization of a chunk of tiles (moe_tiles.h): out[n] = W[tile_expert[tile0 + n]] in the layout
// of mxfp4_dequant.c; tiles of expert -1 are skipped.
// Tensors (TPC order): w u8 [N_out, K/2, E]; scales u8 [N_out, K/32, E]; tile_expert i32 [N_total];
// out bf16 [N_out, K, N_chunk]. Scalar: tile0. Index space: [N_out / 256, K / 32, N_chunk].
#include "mxfp4_dequant.h"

void main(tensor w, tensor scales, tensor tile_expert, tensor out, int tile0)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int n = start[2]; n < end[2]; ++n) {
        const int5 nc = {tile0 + n, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(nc, tile_expert));
        if (e < 0) {
            continue;
        }
        for (int kb = start[1]; kb < end[1]; ++kb) {
            for (int g = start[0]; g < end[0]; ++g) {
                yage_mxfp4_dequant_block(w, scales, out, g << 8, kb, e, n);
            }
        }
    }
}
