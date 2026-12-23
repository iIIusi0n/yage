// One physical page per sequence. Build membership once per token in 2 KiB SLM, then expand
// 64 keys per vector for reuse by all 16 heads. Ignore padding after count, including stale rows.
#include "seqs.h"

__local__ unsigned bits[YAGE_PAGE_ROWS / 32];

void main(tensor list, tensor count, tensor seqs, tensor mask, int t0)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int base = yage_page_row(seqs, 0, 0);
    const int width = get_dim_size(mask, 0);
    const int64 lane = as_int64(read_lane_id_4b_b());
    const uint64 bit = v_u32_shl_b((uint64)1u, lane & 31);
    for (int t = start[0]; t < end[0]; ++t) {
        const int5 cc = {t0 + t, 0, 0, 0, 0};
        const int n = s_i32_ld_g((__global__ int*)gen_addr(cc, count));
        const int5 lc = {0, t0 + t, 0, 0, 0};
        __global__ int* src = (__global__ int*)gen_addr(lc, list);
        for (int i = 0; i < width / 32; ++i) {
            bits[i] = 0;
        }
        for (int i = 0; i < n; ++i) {
            const unsigned j = (unsigned)(s_i32_ld_g_inc(&src) - base);
            if (j < (unsigned)width) {
                bits[j >> 5] |= 1u << (j & 31);
            }
        }
        for (int i = 0; i < width / 32; i += 2) {
            const int64 words = v_i32_sel_less_i32_b(lane, 32, (int64)(int)bits[i], (int)bits[i + 1]);
            const int5 mc = {i << 5, t, 0, 0, 0};
            v_i32_st_tnsr(mc, mask, words & as_int64(bit));
        }
    }
}
