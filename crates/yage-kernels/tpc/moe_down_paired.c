// Routed experts, second GEMM partial sums, with 2-token shared-expert weight reuse (from moe_pair.c).
// Tensors (TPC order): a bf16 [K, J, T]; plan i32 [4, T * J + 1]; w u8 [N, K/2, E]; scales u8 [N, K/32, E];
// out partial f32 [N, S, J, T]. Scalars: members, s0, total_chunks. Index space: [members].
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

void main(tensor a, tensor plan, tensor w, tensor scales, tensor out, int members, int s0, int total_chunks)
{
    const int m = get_index_space_offset()[0];
    const int groups = get_dim_size(out, 0) >> 8;
    const int chunks = get_dim_size(out, 1);
    const int slots = get_dim_size(out, 2);
    const int chunk = get_dim_size(a, 0) / total_chunks;
    const int per_task = groups * chunks;

    const int n_pairs = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, plan));
    const int n_singles = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 0, 0, 0, 0}, plan));
    const int total = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 0, 0, 0, 0}, plan));

    const int u_p = n_pairs * per_task;
    const int u_s = n_singles * per_task;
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
        int task = up0 / per_task;
        int rem = up0 - task * per_task;
        int s = rem / groups;
        int g = rem - s * groups;
        int e = -1, t0 = 0, j0 = 0, t1 = 0, j1 = 0;
        for (int u = up0; u < up1; ++u) {
            if (u == up0 || (g == 0 && s == 0)) {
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
                a, (int5){0, j0, t0, 0, 0}, (int5){0, j1, t1, 0, 0}, w, scales, c0, e, (s0 + s) * chunk, chunk);
            store_partial(out, c0, s, j0, t0, res.a0);
            store_partial(out, c0, s, j1, t1, res.a1);
            if (++g == groups) {
                g = 0;
                if (++s == chunks) {
                    s = 0;
                    ++task;
                }
            }
        }
    }

    if (us0 < us1) {
        int task = us0 / per_task;
        int rem = us0 - task * per_task;
        int s = rem / groups;
        int g = rem - s * groups;
        int e = -1, t0 = 0, j0 = 0;
        for (int u = us0; u < us1; ++u) {
            if (u == us0 || (g == 0 && s == 0)) {
                const int row = total - task;
                e = s_i32_ld_g((__global__ int*)gen_addr((int5){0, row, 0, 0, 0}, plan));
                const int p0 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, row, 0, 0, 0}, plan));
                t0 = p0 / slots;
                j0 = p0 - t0 * slots;
            }
            const int c0 = g << 8;
            yage_acc256 acc;
            if (e < 0) {
                acc.lo = (float128){0};
                acc.hi = (float128){0};
            } else {
                acc = yage_mxfp4_gemv256_range(a, (int5){0, j0, t0, 0, 0}, w, scales, c0, e, (s0 + s) * chunk, chunk);
            }
            store_partial(out, c0, s, j0, t0, acc);
            if (++g == groups) {
                g = 0;
                if (++s == chunks) {
                    s = 0;
                    ++task;
                }
            }
        }
    }
}
