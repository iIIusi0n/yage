// Token embedding into the wide residual: streams[t, s, :] = table[ids[t, 0], :] for each of the S streams. A negative
// id takes row t of `image` instead (the vision encoder's embedding of an [IMG] token).
// Tensors (TPC order): ids i32 [W, T], the token in column 0 (W > 1 spaces the ids out, so other graphs can write
// them at aligned addresses); table bf16 [D, V]; image bf16 [D, T]; streams bf16 [D, S, T]. Index space: [D / 128, T].

void main(tensor ids, tensor table, tensor image, tensor streams)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int copies = get_dim_size(streams, 1);
    for (int t = start[1]; t < end[1]; ++t) {
        const int5 ic = {0, t, 0, 0, 0};
        const int id = s_i32_ld_g((__global__ int*)gen_addr(ic, ids));
        for (int c = start[0]; c < end[0]; ++c) {
            const int5 tc = {c << 7, id, 0, 0, 0};
            const int5 mc = {c << 7, t, 0, 0, 0};
            const bfloat128 row = id < 0 ? v_bf16_ld_tnsr_b(mc, image) : v_bf16_ld_tnsr_b(tc, table);
            for (int s = 0; s < copies; ++s) {
                const int5 sc = {c << 7, s, t, 0, 0};
                v_bf16_st_tnsr(sc, streams, row);
            }
        }
    }
}
