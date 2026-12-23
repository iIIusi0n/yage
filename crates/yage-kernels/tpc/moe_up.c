// Routed experts, first GEMM and activation, for each token t and slot j with expert e = ids[j, t]:
//   h = bf16(W1_e · z_t);  c = bf16(clamp · tanh(h / clamp));  a = bf16(max(c, 0)^2)
// Tensors (TPC order): z bf16 [L, T]; ids i32 [J, T]; w u8 [F, L/2, E] and scales u8 [F, L/32, E] (mxfp4.h);
// out a bf16 [F, J, T]. A negative id (padding) gives a = 0. Scalars: clamp, 1/clamp, members.
// Index space: [members], a work list (src/glue): the units (t, j, g), 256 columns g of one slot of one token, g
// fastest, are dealt out in contiguous ranges, so every TPC gets the same number of units to within one.
#include "mxfp4.h"

void main(tensor z, tensor ids, tensor w, tensor scales, tensor out, float clamp, float inv_clamp, int members)
{
    const int m = get_index_space_offset()[0];
    const int latent = get_dim_size(z, 0);
    const int groups = get_dim_size(out, 0) >> 8;
    const int slots = get_dim_size(ids, 0);
    const int units = groups * slots * get_dim_size(ids, 1);
    const int u0 = m * units / members;
    const int u1 = (m + 1) * units / members;
    int g = u0 % groups;
    int j = (u0 / groups) % slots;
    int t = u0 / groups / slots;

    // Units assigned to a core are contiguous. Reuse the scalar expert id for all its groups.
    int e = -1;
    for (int u = u0; u < u1; ++u) {
        if (u == u0 || g == 0) {
            const int5 ic = {j, t, 0, 0, 0};
            e = s_i32_ld_g((__global__ int*)gen_addr(ic, ids));
        }
        const int c0 = g << 8;
        if (e < 0) {
            for (int q = 0; q < 2; ++q) {
                const int5 oc = {c0 + 128 * q, j, t, 0, 0};
                v_bf16_st_tnsr(oc, out, (bfloat128)0);
            }
        } else {
            const int5 zc = {0, t, 0, 0, 0};
            const yage_acc256 acc = yage_mxfp4_gemv256_range(z, zc, w, scales, c0, e, 0, latent);
            float128 parts[2] = {acc.lo, acc.hi};
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int5 oc = {c0 + 128 * part, j, t, 0, 0};
                float128 h = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(parts[part]));
                h.v1 = v_tanh_f32(h.v1 * inv_clamp) * clamp;
                h.v2 = v_tanh_f32(h.v2 * inv_clamp) * clamp;
                float128 c = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h));
                c.v1 = v_f32_max_b(c.v1, 0.0f);
                c.v2 = v_f32_max_b(c.v2, 0.0f);
                c.v1 = c.v1 * c.v1;
                c.v2 = c.v2 * c.v2;
                v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(c));
            }
        }
        if (++g == groups) {
            g = 0;
            if (++j == slots) {
                j = 0;
                ++t;
            }
        }
    }
}
