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
            float64 best = -as_float(0x7f800000);
            int64 at = lane + begin;
            for (int v = begin; v < stop; v += 64) {
                const int5 c = {v, r, 0, 0, 0};
                const float64 x = v_f32_ld_tnsr_b(c, logits, SW_L0CS);
                at = v_i32_sel_grt_f32_b(x, best, lane + v, at);
                best = v_f32_max_b(x, best);
            }
            const int5 oc = {0, p, r, 0, 0};
            v_f32_st_tnsr(oc, values, best);
            v_i32_st_tnsr(oc, indices, at);
        }
    }
}
