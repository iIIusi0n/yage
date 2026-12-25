// Routed experts, second GEMM, partial sums: for token t, slot j with expert e = ids[j, t], and input chunk s of
// K / S inputs, partial[s, j, t] = W2_e[:, chunk s] · a_{t,j}[chunk s] (FP32). moe_combine.c adds the chunks in
// order; splitting the input gives decode enough members for all 24 TPCs and changes only the FP32 summation order.
// Tensors (TPC order): a bf16 [K, J, T]; ids i32 [J, T]; w u8 [N, K/2, E] and scales u8 [N, K/32, E] (mxfp4.h);
// out partial f32 [N, S, J, T], each 256-column group stored as the accumulator vectors in order (lo.v1, lo.v2,
// hi.v1, hi.v2: even and odd columns of each half). Negative ids (padding) give zeros. Scalar: members.
// Index space: [members], a work list (src/glue): the units (t, j, s, g), 256 columns g of chunk s of one slot of one
// token, g fastest, are dealt out in contiguous ranges, so every TPC gets the same number of units to within one.
#include "mxfp4.h"

static inline void store_partial(tensor out, int c0, int s, int j, int t, yage_acc256 acc)
{
    int5 oc = {c0, s, j, t, 0};
    v_f32_st_tnsr(oc, out, acc.lo.v1);
    oc[0] = c0 + 64;
    v_f32_st_tnsr(oc, out, acc.lo.v2);
    oc[0] = c0 + 128;
    v_f32_st_tnsr(oc, out, acc.hi.v1);
    oc[0] = c0 + 192;
    v_f32_st_tnsr(oc, out, acc.hi.v2);
}

void main(tensor a, tensor ids, tensor w, tensor scales, tensor out, int members, int s0, int total_chunks)
{
    const int m = get_index_space_offset()[0];
    const int groups = get_dim_size(out, 0) >> 8;
    const int chunks = get_dim_size(out, 1);
    const int slots = get_dim_size(ids, 0);
    const int chunk = get_dim_size(a, 0) / total_chunks;
    const int units = groups * chunks * slots * get_dim_size(ids, 1);
    const int u0 = m * units / members;
    const int u1 = (m + 1) * units / members;
    int g = u0 % groups;
    int s = (u0 / groups) % chunks;
    int j = (u0 / groups / chunks) % slots;
    int t = u0 / groups / chunks / slots;

    // Units assigned to a core are contiguous. Reuse the scalar expert id for all its groups.
    int e = -1;
    for (int u = u0; u < u1; ++u) {
        if (u == u0 || (g == 0 && s == 0)) {
            const int5 ic = {j, t, 0, 0, 0};
            e = s_i32_ld_g((__global__ int*)gen_addr(ic, ids));
        }
        const int c0 = g << 8;
        yage_acc256 acc;
        if (e < 0) {
            acc.lo = (float128){0};
            acc.hi = (float128){0};
        } else {
            acc = yage_mxfp4_gemv256_range(a, (int5){0, j, t, 0, 0}, w, scales, c0, e, (s0 + s) * chunk, chunk);
        }
        store_partial(out, c0, s, j, t, acc);
        if (++g == groups) {
            g = 0;
            if (++s == chunks) {
                s = 0;
                if (++j == slots) {
                    j = 0;
                    ++t;
                }
            }
        }
    }
}
