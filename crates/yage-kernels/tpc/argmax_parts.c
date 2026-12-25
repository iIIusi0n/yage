// Divide the vocabulary into contiguous groups of vectors. Keep the first maximum per lane.
// Index space [parts, rows]. Outputs [64, parts, rows] in TPC order.
void main(tensor logits, tensor values, tensor indices)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int vectors = get_dim_size(logits, 0) >> 6;
    const int parts = get_dim_size(values, 1);
    const int64 lane = as_int64(read_lane_id_4b_b());
    for (int r = start[1]; r < end[1]; ++r) {
        for (int p = start[0]; p < end[0]; ++p) {
            const int begin = (vectors * p / parts) << 6;
            const int stop = (vectors * (p + 1) / parts) << 6;
            const float neg_inf = -as_float(0x7f800000);
            float64 best0 = neg_inf, best1 = neg_inf, best2 = neg_inf, best3 = neg_inf;
            int64 at0 = lane + begin, at1 = lane + begin, at2 = lane + begin, at3 = lane + begin;
            int v = begin;
            for (; v + 192 < stop; v += 256) {
                const float64 x0 = v_f32_ld_tnsr_b((int5){v, r, 0, 0, 0}, logits, SW_L0CS);
                const float64 x1 = v_f32_ld_tnsr_b((int5){v + 64, r, 0, 0, 0}, logits, SW_L0CS);
                const float64 x2 = v_f32_ld_tnsr_b((int5){v + 128, r, 0, 0, 0}, logits, SW_L0CS);
                const float64 x3 = v_f32_ld_tnsr_b((int5){v + 192, r, 0, 0, 0}, logits, SW_L0CS);
                at0 = v_i32_sel_grt_f32_b(x0, best0, lane + v, at0);
                at1 = v_i32_sel_grt_f32_b(x1, best1, lane + (v + 64), at1);
                at2 = v_i32_sel_grt_f32_b(x2, best2, lane + (v + 128), at2);
                at3 = v_i32_sel_grt_f32_b(x3, best3, lane + (v + 192), at3);
                best0 = v_f32_max_b(x0, best0);
                best1 = v_f32_max_b(x1, best1);
                best2 = v_f32_max_b(x2, best2);
                best3 = v_f32_max_b(x3, best3);
            }
            // Merge in order: higher value wins; on ties, smaller index wins (needed since accumulators interleave).
#define MERGE_BEST(ba, aa, bb, ab)                                                                                     \
    do {                                                                                                               \
        const int64 tie_ = v_i32_sel_eq_f32_b((bb), (ba), v_i32_min_b((aa), (ab)), (aa));                              \
        (aa) = v_i32_sel_grt_f32_b((bb), (ba), (ab), tie_);                                                            \
        (ba) = v_f32_max_b((bb), (ba));                                                                                \
    } while (0)
            MERGE_BEST(best0, at0, best1, at1);
            MERGE_BEST(best2, at2, best3, at3);
            MERGE_BEST(best0, at0, best2, at2);
#undef MERGE_BEST
            for (; v < stop; v += 64) {
                const int5 c = {v, r, 0, 0, 0};
                const float64 x = v_f32_ld_tnsr_b(c, logits, SW_L0CS);
                at0 = v_i32_sel_grt_f32_b(x, best0, lane + v, at0);
                best0 = v_f32_max_b(x, best0);
            }
            const int5 oc = {0, p, r, 0, 0};
            v_f32_st_tnsr(oc, values, best0);
            v_i32_st_tnsr(oc, indices, at0);
        }
    }
}
