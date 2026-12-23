// Gathers one page of the block-contiguous fp8_143 index cache (index_store.c) of sequence 0 for the prefill MME
// GEMM. `dep` is an optional ordering dependency that bounds the live workspace across pages.
// Tensors (TPC order): index_cache f8_143 [256, 128, 64, pages]; index_scales f32 [16384, pages]; seqs i32 [1+P, 1];
// dep i32 [...] (not read for data); ik_page f8_143 [L_page, 128]; ik_scales f32 [L_page]; ik_scales_bf bf16 [L_page]
// (the same power-of-two scales, exact in BF16). Scalar: page_idx. Index space: [L_page / 256].
#include "common.h"
#include "seqs.h"

void main(tensor index_cache, tensor index_scales, tensor seqs, tensor dep, tensor ik_page, tensor ik_scales,
          tensor ik_scales_bf, int page_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int page = yage_page_row(seqs, 0, page_idx) >> 14;
    // Reference dep trivially so Synapse keeps the ordering edge without loading meaningful data.
    const int5 dc = {0, 0, 0, 0, 0};
    const int keep = s_i32_ld_g((__global__ int*)gen_addr(dc, dep));
    const int page_dep = page + (keep & 0);

    for (int blk = start[0]; blk < end[0]; ++blk) {
        const int col = blk << 8;
        int5 src = {0, 0, blk, page_dep, 0};
        int5 dst = {col, 0, 0, 0, 0};
        #pragma unroll 4
        for (int d = 0; d < 128; ++d) {
            v_f8_st_tnsr(dst, ik_page, v_f8_ld_tnsr_b(src, index_cache, SW_L0CS));
            src[1] += 1;
            dst[1] += 1;
        }
        const int5 sc0 = {col + 0, page_dep, 0, 0, 0};
        const int5 sc1 = {col + 64, page_dep, 0, 0, 0};
        const int5 sc2 = {col + 128, page_dep, 0, 0, 0};
        const int5 sc3 = {col + 192, page_dep, 0, 0, 0};
        const float64 s0 = v_f32_ld_tnsr_b(sc0, index_scales);
        const float64 s1 = v_f32_ld_tnsr_b(sc1, index_scales);
        const float64 s2 = v_f32_ld_tnsr_b(sc2, index_scales);
        const float64 s3 = v_f32_ld_tnsr_b(sc3, index_scales);
        v_f32_st_tnsr((int5){col + 0, 0, 0, 0, 0}, ik_scales, s0);
        v_f32_st_tnsr((int5){col + 64, 0, 0, 0, 0}, ik_scales, s1);
        v_f32_st_tnsr((int5){col + 128, 0, 0, 0, 0}, ik_scales, s2);
        v_f32_st_tnsr((int5){col + 192, 0, 0, 0, 0}, ik_scales, s3);
        v_bf16_st_tnsr((int5){col + 0, 0, 0, 0, 0}, ik_scales_bf, yage_f32_to_bf16_linear(s0, s1));
        v_bf16_st_tnsr((int5){col + 128, 0, 0, 0, 0}, ik_scales_bf, yage_f32_to_bf16_linear(s2, s3));
    }
}
