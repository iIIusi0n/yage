// Tile layout of moe_tiles.h from moe_count.c's per-block histograms:
//   tile_expert[n]: expert of tile n, or -1 past every active expert's tiles;
//   pair_of_row[r, n]: t * 16 + j in deterministic ascending pair order, -1 for unused rows of active tiles;
//   row_of[p]: n * R + r for every valid pair p = t * J + j;
//   tile_rows[n]: the rows of tile n in use, its first ones (0 for an unused tile).
// All global writes go through ST_TNSR_S (vector store pipe, coherent across cores) to strictly disjoint elements.
// Tensors (TPC order): ids i32 [P]; block_count i32 [E, B_cnt]; tile_expert i32 [N]; pair_of_row i32 [R, N];
// row_of i32 [P]; tile_rows i32 [N]. Scalars: J, log2 R. Index space: [B_cnt].
#include "moe_tiles.h"

__local__ int total[YAGE_MOE_MAX_EXPERTS];
__local__ int cursor[YAGE_MOE_MAX_EXPERTS];

void main(tensor ids, tensor block_count, tensor tile_expert, tensor pair_of_row, tensor row_of, tensor tile_rows,
          int slots, int shift)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int pairs = get_dim_size(ids, 0);
    const int experts = get_dim_size(block_count, 0);
    const int blocks = get_dim_size(block_count, 1);
    const int rows = 1 << shift;
    const int mask = rows - 1;
    const int tiles = get_dim_size(pair_of_row, 1);
    const int chunk = (pairs + blocks - 1) / blocks;

    for (int b = start[0]; b < end[0]; ++b) {
        for (int e = 0; e < experts; ++e) {
            total[e] = 0;
            cursor[e] = 0;
        }
        for (int k = 0; k < blocks; ++k) {
            const int5 bc = {0, k, 0, 0, 0};
            __global__ int* bp = (__global__ int*)gen_addr(bc, block_count);
            if (k < b) {
                for (int e = 0; e < experts; ++e) {
                    const int c = s_i32_ld_g_inc(&bp);
                    total[e] += c;
                    cursor[e] += c;
                }
            } else {
                for (int e = 0; e < experts; ++e) {
                    total[e] += s_i32_ld_g_inc(&bp);
                }
            }
        }

        int tile = 0;
        int owner = 0;
        for (int e = 0; e < experts; ++e) {
            const int c = total[e];
            const int mine = (c + rows - 1) >> shift;
            cursor[e] += tile << shift;
            if (mine > 0 && owner == b) {
                const int rem = (mine << shift) - c;
                const int last_tile = tile + mine - 1;
                for (int n = tile; n <= last_tile; ++n) {
                    const int5 tc = {n, 0, 0, 0, 0};
                    s_i32_st_tnsr_s(tc, tile_expert, e);
                    s_i32_st_tnsr_s(tc, tile_rows, n == last_tile ? rows - rem : rows);
                }
                for (int r = rows - rem; r < rows; ++r) {
                    const int5 prc = {r, last_tile, 0, 0, 0};
                    s_i32_st_tnsr_s(prc, pair_of_row, -1);
                }
            }
            tile += mine;
            if (++owner == blocks) {
                owner = 0;
            }
        }
        if (b == 0) {
            for (int n = tile; n < tiles; ++n) {
                const int5 tc = {n, 0, 0, 0, 0};
                s_i32_st_tnsr_s(tc, tile_expert, -1);
                s_i32_st_tnsr_s(tc, tile_rows, 0);
            }
        }

        const int p0 = b * chunk;
        const int p1 = p0 + chunk < pairs ? p0 + chunk : pairs;
        if (p0 < p1) {
            int t = p0 / slots;
            int j = p0 - t * slots;
            const int5 ic = {p0, 0, 0, 0, 0};
            __global__ int* ip = (__global__ int*)gen_addr(ic, ids);
            for (int p = p0; p < p1; ++p) {
                const int e = s_i32_ld_g_inc(&ip);
                if (e >= 0) {
                    const int row = cursor[e];
                    cursor[e] = row + 1;
                    const int5 prc = {row & mask, row >> shift, 0, 0, 0};
                    s_i32_st_tnsr_s(prc, pair_of_row, (t << YAGE_PAIR_SHIFT) | j);
                    const int5 roc = {p, 0, 0, 0, 0};
                    s_i32_st_tnsr_s(roc, row_of, row);
                }
                if (++j == slots) {
                    j = 0;
                    ++t;
                }
            }
        }
    }
}
