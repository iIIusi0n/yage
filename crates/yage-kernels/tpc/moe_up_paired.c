// Routed experts, first GEMM and activation, with 2-token shared-expert weight reuse (from moe_pair.c).
// Tensors (TPC order): z bf16 [L, T]; plan i32 [4, T * J + 1]; w u8 [F, L/2, E]; scales u8 [F, L/32, E];
// out a bf16 [F, J, T]. Scalars: clamp, 1/clamp, members. Index space: [members].
#include "mxfp4.h"

static inline void store_act(tensor out, int c0, int j, int t, yage_acc256 acc, float clamp, float inv_clamp)
{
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

void main(tensor z, tensor plan, tensor w, tensor scales, tensor out, float clamp, float inv_clamp, int members)
{
    const int m = get_index_space_offset()[0];
    const int latent = get_dim_size(z, 0);
    const int groups = get_dim_size(out, 0) >> 8;
    const int slots = get_dim_size(out, 1);

    const int n_pairs = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, plan));
    const int n_singles = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 0, 0, 0, 0}, plan));
    const int total = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 0, 0, 0, 0}, plan));

    const int u_p = n_pairs * groups;
    const int u_s = n_singles * groups;
    // Weighted work-list: paired unit = weight 3 (~1.44x), single unit = weight 2. Exact disjoint partition.
    const int p_weight = 3 * u_p;
    const int total_w = p_weight + 2 * u_s;
    const int w0 = m * total_w / members;
    const int w1 = (m + 1) * total_w / members;

    int up0 = (w0 + 2) / 3;
    int up1 = (w1 + 2) / 3;
    if (up0 > u_p) up0 = u_p;
    if (up1 > u_p) up1 = u_p;

    int sw0 = w0 > p_weight ? w0 - p_weight : 0;
    int sw1 = w1 > p_weight ? w1 - p_weight : 0;
    int us0 = (sw0 + 1) >> 1;
    int us1 = (sw1 + 1) >> 1;
    if (us0 > u_s) us0 = u_s;
    if (us1 > u_s) us1 = u_s;

    if (up0 < up1) {
        int task = up0 / groups;
        int g = up0 - task * groups;
        int e = -1, t0 = 0, j0 = 0, t1 = 0, j1 = 0;
        for (int u = up0; u < up1; ++u) {
            if (u == up0 || g == 0) {
                const int row = 1 + task;
                e = s_i32_ld_g((__global__ int*)gen_addr((int5){0, row, 0, 0, 0}, plan));
                const int p0 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, row, 0, 0, 0}, plan));
                const int p1 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, row, 0, 0, 0}, plan));
                t0 = p0 / slots;
                j0 = p0 - t0 * slots;
                t1 = p1 / slots;
                j1 = p1 - t1 * slots;
            }
            const int c0 = g << 8;
            const yage_acc256_pair res = yage_mxfp4_gemv256_pair2_range(
                z, (int5){0, t0, 0, 0, 0}, (int5){0, t1, 0, 0, 0}, w, scales, c0, e, 0, latent);
            store_act(out, c0, j0, t0, res.a0, clamp, inv_clamp);
            store_act(out, c0, j1, t1, res.a1, clamp, inv_clamp);
            if (++g == groups) {
                g = 0;
                ++task;
            }
        }
    }

    if (us0 < us1) {
        int task = us0 / groups;
        int g = us0 - task * groups;
        int e = -1, t0 = 0, j0 = 0;
        for (int u = us0; u < us1; ++u) {
            if (u == us0 || g == 0) {
                const int row = total - task;
                e = s_i32_ld_g((__global__ int*)gen_addr((int5){0, row, 0, 0, 0}, plan));
                const int p0 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, row, 0, 0, 0}, plan));
                t0 = p0 / slots;
                j0 = p0 - t0 * slots;
            }
            const int c0 = g << 8;
            if (e < 0) {
                v_bf16_st_tnsr((int5){c0, j0, t0, 0, 0}, out, (bfloat128)0);
                v_bf16_st_tnsr((int5){c0 + 128, j0, t0, 0, 0}, out, (bfloat128)0);
            } else {
                const yage_acc256 acc =
                    yage_mxfp4_gemv256_range(z, (int5){0, t0, 0, 0, 0}, w, scales, c0, e, 0, latent);
                store_act(out, c0, j0, t0, acc, clamp, inv_clamp);
            }
            if (++g == groups) {
                g = 0;
                ++task;
            }
        }
    }
}
