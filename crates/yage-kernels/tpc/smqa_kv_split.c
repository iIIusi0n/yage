// Dequantizes the first L rows of sequence 0's e4m3 K/V cache into separate K [L, 256] and V [L, 256] BF16 matrices
// for dense causal MME attention (one page).
// Tensors (TPC order): values u8 [512, L_cache]; scales f32 [4, L_cache]; seqs i32 [1 + P, 1];
// k_out bf16 [256, L]; v_out bf16 [256, L]. Index space: [L].
#include "fp8.h"
#include "seqs.h"

void main(tensor values, tensor scales, tensor seqs, tensor k_out, tensor v_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int page0 = yage_page_row(seqs, 0, 0);

    for (int r = start[0]; r < end[0]; ++r) {
        const int row = page0 + r;
        const float64 sc = yage_fp8_scales(scales, 0, row);

        const int5 kc = {0, row, 0, 0, 0};
        const bfloat128_pair_t k = yage_fp8_143_unpack(v_u8_ld_tnsr_b(kc, values));
        const int5 ok0 = {0, r, 0, 0, 0};
        const int5 ok1 = {128, r, 0, 0, 0};
        v_bf16_st_tnsr(ok0, k_out, k.v1 * yage_fp8_splat(sc, 0));
        v_bf16_st_tnsr(ok1, k_out, k.v2 * yage_fp8_splat(sc, 1));

        const int5 vc = {256, row, 0, 0, 0};
        const bfloat128_pair_t v = yage_fp8_143_unpack(v_u8_ld_tnsr_b(vc, values));
        const int5 ov0 = {0, r, 0, 0, 0};
        const int5 ov1 = {128, r, 0, 0, 0};
        v_bf16_st_tnsr(ov0, v_out, v.v1 * yage_fp8_splat(sc, 2));
        v_bf16_st_tnsr(ov1, v_out, v.v2 * yage_fp8_splat(sc, 3));
    }
}
