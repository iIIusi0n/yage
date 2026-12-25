// Merge contiguous vocabulary partitions in order, then take the lowest winning index.
#include "common.h"

// The smallest lane, in every lane.
static inline int64 lane_min(int64 x)
{
    const uchar256 lane_b = read_lane_id_1b_b() >> 2;
    const uchar256 own = (unsigned char)0x80 | ((lane_b & (unsigned char)8) << 2) | (lane_b & (unsigned char)7);
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), yage_undef_i32()));
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), yage_undef_i32()));
    x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, yage_undef_i32()));
    x = v_i32_min_b(x, v_i32_shuffle_b(x, own ^ (unsigned char)1, 0, yage_undef_i32()));
    x = v_i32_min_b(x, v_i32_shuffle_b(x, own ^ (unsigned char)2, 0, yage_undef_i32()));
    x = v_i32_min_b(x, v_i32_shuffle_b(x, own ^ (unsigned char)4, 0, yage_undef_i32()));
    return x;
}

void main(tensor values, tensor indices, tensor ids
#ifdef YAGE_ARGMAX_WITH_MAX
          , tensor maxima
#endif
)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int parts = get_dim_size(values, 1);
    for (int r = start[0]; r < end[0]; ++r) {
        float64 best = -as_float(0x7f800000);
        int64 at = 0;
        for (int p = 0; p < parts; ++p) {
            const int5 c = {0, p, r, 0, 0};
            const float64 x = v_f32_ld_tnsr_b(c, values);
            at = v_i32_sel_grt_f32_b(x, best, v_i32_ld_tnsr_b(c, indices), at);
            best = v_f32_max_b(x, best);
        }
        const float64 top = yage_lane_max(best);
        const int64 index = lane_min(v_i32_sel_eq_f32_b(best, top, at, 0x7fffffff));
        const int5 oc = {r, 0, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, ids, index, 0, 0);
#ifdef YAGE_ARGMAX_WITH_MAX
        v_f32_st_tnsr_partial(oc, maxima, top, 0, 0);
#endif
    }
}
