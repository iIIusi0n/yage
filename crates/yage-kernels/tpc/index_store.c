// Stores new indexer keys (BF16 [128, T]) quantized to Gaudi2 native fp8_143 (max 240, pow2 scale) into the
// block-contiguous transposed paged index cache: values fp8_143 [256, 128, 64, pages] (TPC), scales f32 [16384, pages].
// Each 256-pos block is 32 KB contiguous in HBM (zero 16 KB DRAM bank conflicts when scanning d = 0..127).
// Index space: [B, max_blks] where each member owns one disjoint 256-pos block so no two TPCs share a cache line.
#include "fp8.h"
#include "seqs.h"

void main(tensor x, tensor seqs, tensor values_in, tensor scales_in, tensor values, tensor scales)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int tokens = get_dim_size(x, 1);
    const int sequences = get_dim_size(seqs, 1);
    const int window = tokens / sequences;

    for (int b = start[0]; b < end[0]; ++b) {
        const int5 pc = {0, b, 0, 0, 0};
        const int base_pos = s_i32_ld_g((__global__ int*)gen_addr(pc, seqs));
        const int blk_first = base_pos >> 8;
        const int blk_last = (base_pos + window - 1) >> 8;

        for (int bo = start[1]; bo < end[1]; ++bo) {
            const int gblk = blk_first + bo;
            if (gblk > blk_last) {
                continue;
            }
            const int page = yage_page_row(seqs, b, gblk >> 6) >> 14;
            const int blk_in_page = gblk & 63;
            int i_lo = (gblk << 8) - base_pos;
            if (i_lo < 0) {
                i_lo = 0;
            }
            int i_hi = ((gblk + 1) << 8) - base_pos;
            if (i_hi > window) {
                i_hi = window;
            }
            for (int i = i_lo; i < i_hi; ++i) {
                const int t = b * window + i;
                const int pos_in_page = (base_pos + i) & 16383;
                const int pos_in_blk = pos_in_page & 255;
                const int5 xc = {0, t, 0, 0, 0};
                const float128 v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x));
                const yage_fp8_scale s = yage_fp8_143_group_scale(v);
                float128 q;
                q.v1 = v_f32_min_b(v_f32_max_b(v.v1 * s.inv, -YAGE_FP8_143_MAX), YAGE_FP8_143_MAX);
                q.v2 = v_f32_min_b(v_f32_max_b(v.v2 * s.inv, -YAGE_FP8_143_MAX), YAGE_FP8_143_MAX);
                const bfloat128 qb = v_convert_f32_to_bf16_all_b(q);
                bfloat128_pair_t pair;
                pair.v1 = qb;
                pair.v2 = yage_bf16_upper_half(qb);
                const minifloat256 q8 = v_convert_bf16_to_f8_all_b(pair);

                const int5 sc = {pos_in_page, page, 0, 0, 0};
                v_f32_st_tnsr_partial(sc, scales, s.scale, 0, 0);

                int5 vc = {pos_in_blk, 0, blk_in_page, page, 0};
                #pragma unroll 4
                for (int d = 0; d < 128; ++d) {
                    v_f8_st_tnsr_partial(vc, values, q8, 0, (signed char)d);
                    vc[1] += 1;
                }
            }
        }
    }
}
