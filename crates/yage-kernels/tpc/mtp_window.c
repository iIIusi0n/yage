// One draft token. Keep the prompt prefix and a recent suffix, mapping logical positions through the page table.
// The suffix spans at most two pages. Only the first count entries are read by smqa_attend.
#include "seqs.h"

void main(tensor seqs, tensor list, tensor count)
{
    const int length = yage_token_at(seqs, 0, 1).position + 1;
    const int width = get_dim_size(list, 0);
    const int n = length < width ? length : width;
    const int skip = length - n;
    const int first = yage_page_row(seqs, 0, 0);
    const int last = (length - 1) >> YAGE_PAGE_SHIFT;
    const int prev = last > 0 ? last - 1 : 0;
    const int boundary = last << YAGE_PAGE_SHIFT;
    const int before = yage_page_row(seqs, 0, prev) - (prev << YAGE_PAGE_SHIFT);
    const int after = yage_page_row(seqs, 0, last) - boundary;
    const int5 zero = {0};
    s_i32_st_tnsr_s(zero, count, n);
    for (int i = 0; i < n; i += 64) {
        const int64 j = as_int64(read_lane_id_4b_b()) + i;
        const int64 p = j + skip;
        const int64 row = v_i32_sel_less_i32_b(p, boundary, p + before, p + after);
        const int5 c = {i, 0, 0, 0, 0};
        v_i32_st_tnsr(c, list, v_i32_sel_less_i32_b(j, 16, j + first, row));
    }
}
