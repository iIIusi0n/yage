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
            // Round to BF16, clamp positive half through tanh, square in BF16 (exact vs f32->bf16). Avoid local array
            // indexing so acc.lo and acc.hi stay in VRF without VLM spills.
            float128 h0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(acc.lo));
            float128 h1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(acc.hi));
            h0.v1 = v_tanh_f32(v_f32_max_b(h0.v1 * inv_clamp, 0.0f)) * clamp;
            h0.v2 = v_tanh_f32(v_f32_max_b(h0.v2 * inv_clamp, 0.0f)) * clamp;
            h1.v1 = v_tanh_f32(v_f32_max_b(h1.v1 * inv_clamp, 0.0f)) * clamp;
            h1.v2 = v_tanh_f32(v_f32_max_b(h1.v2 * inv_clamp, 0.0f)) * clamp;
            const bfloat128 c_lo = v_convert_f32_to_bf16_all_b(h0);
            const bfloat128 c_hi = v_convert_f32_to_bf16_all_b(h1);
            v_bf16_st_tnsr((int5){c0, j, t, 0, 0}, out, v_bf16_mul_b(c_lo, c_lo));
            v_bf16_st_tnsr((int5){c0 + 128, j, t, 0, 0}, out, v_bf16_mul_b(c_hi, c_hi));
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
