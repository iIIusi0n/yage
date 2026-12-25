// The rows of the first R positions of each sequence (seqs.h) in an e4m3 cache (fp8.h) to BF16, exactly: the BF16
// workspace route of the reference's prefill (sparse_mqa.md §5.1). C is 128 or a multiple of 256.
// Tensors (TPC order): values u8 [C, L]; scales f32 [C / 128, L]; seqs i32 [1 + P, B]; out bf16 [C, R, B].
// Index space: [ceil(C / 256), R, B].
#include "fp8.h"
#include "seqs.h"

void main(tensor values, tensor scales, tensor seqs, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int narrow = get_dim_size(values, 0) < 256;
    for (int b = start[2]; b < end[2]; ++b) {
        int page = -1;
        int page_row = 0;
        for (int r = start[1]; r < end[1]; ++r) {
            if (r >> YAGE_PAGE_SHIFT != page) {
                page = r >> YAGE_PAGE_SHIFT;
                page_row = yage_page_row(seqs, b, page);
            }
            const int row = page_row + (r & (YAGE_PAGE_ROWS - 1));
            for (int c = start[0]; c < end[0]; ++c) {
                const int5 vc = {c << 8, row, 0, 0, 0};
                const bfloat128_pair_t v = yage_fp8_143_unpack(v_u8_ld_tnsr_b(vc, values));
                const float64 scale = yage_fp8_scales(scales, 2 * c, row);
                const bfloat128 sa = yage_fp8_splat(scale, 0);
                const int5 oc = {c << 8, r, b, 0, 0};
                if (narrow) {
                    v_bf16_st_tnsr(oc, out, yage_bf16_join_halves(v.v1, v.v2) * sa);
                } else {
                    v_bf16_st_tnsr(oc, out, v.v1 * sa);
                    const int5 hc = {(c << 8) + 128, r, b, 0, 0};
                    v_bf16_st_tnsr(hc, out, v.v2 * yage_fp8_splat(scale, 1));
                }
            }
        }
    }
}
