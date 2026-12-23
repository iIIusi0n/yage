// Per-block expert histogram for moe_plan.c: splits ids[0..P) into B_cnt contiguous slices and counts each expert
// in Gaudi2's 16 KB SLM in a single pass. Each member writes its own row of block_count via the vector store pipe.
// Tensors (TPC order): ids i32 [P]; block_count i32 [E, B_cnt]. Index space: [B_cnt].
#include "moe_tiles.h"

__local__ int hist[YAGE_MOE_MAX_EXPERTS];

void main(tensor ids, tensor block_count)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int pairs = get_dim_size(ids, 0);
    const int experts = get_dim_size(block_count, 0);
    const int blocks = get_dim_size(block_count, 1);
    const int chunk = (pairs + blocks - 1) / blocks;

    for (int b = start[0]; b < end[0]; ++b) {
        for (int e = 0; e < experts; ++e) {
            hist[e] = 0;
        }
        const int p0 = b * chunk;
        const int p1 = p0 + chunk < pairs ? p0 + chunk : pairs;
        if (p0 < p1) {
            const int5 ic = {p0, 0, 0, 0, 0};
            __global__ int* ip = (__global__ int*)gen_addr(ic, ids);
            for (int p = p0; p < p1; ++p) {
                const int e = s_i32_ld_g_inc(&ip);
                if (e >= 0) {
                    hist[e] += 1;
                }
            }
        }
        for (int e = 0; e < experts; ++e) {
            const int5 oc = {e, b, 0, 0, 0};
            s_i32_st_tnsr_s(oc, block_count, hist[e]);
        }
    }
}
