// Pairs duplicate expert slots across small batches (2 <= T < 128) so moe_up_paired / moe_down_paired share
// MXFP4 weight loads and dequantization across pairs of tokens selecting the same expert.
// Tensors (TPC order): ids i32 [J, T]; plan i32 [4, T * J + 1]:
//   row 0:                       [n_pairs, n_singles, total, 0]
//   rows 1 .. 1 + n_pairs:       [expert, flat_slot0, flat_slot1, 0]
//   rows total down to total - n_singles + 1: [expert, flat_slot0, -1, 0] (includes padding e < 0).
// Scalar: num_experts (<= 512). Index space: [1].
#define MAX_EXPERTS 512

void main(tensor ids, tensor plan, int num_experts)
{
    int waiting[MAX_EXPERTS];
    for (int e = 0; e < num_experts; ++e) {
        waiting[e] = -1;
    }
    const int slots = get_dim_size(ids, 0);
    const int tokens = get_dim_size(ids, 1);
    const int total = slots * tokens;
    int n_pairs = 0;
    int n_singles = 0;

    int flat = 0;
    for (int t = 0; t < tokens; ++t) {
        const int5 ic0 = {0, t, 0, 0, 0};
        __global__ int* ip = (__global__ int*)gen_addr(ic0, ids);
        for (int j = 0; j < slots; ++j) {
            const int e = s_i32_ld_g_inc(&ip);
            if (e < 0) {
                const int row = total - n_singles;
                ++n_singles;
                s_i32_st_tnsr_s((int5){0, row, 0, 0, 0}, plan, -1);
                s_i32_st_tnsr_s((int5){1, row, 0, 0, 0}, plan, flat);
                s_i32_st_tnsr_s((int5){2, row, 0, 0, 0}, plan, -1);
            } else {
                const int prev = waiting[e];
                if (prev < 0) {
                    waiting[e] = flat;
                } else {
                    ++n_pairs;
                    s_i32_st_tnsr_s((int5){0, n_pairs, 0, 0, 0}, plan, e);
                    s_i32_st_tnsr_s((int5){1, n_pairs, 0, 0, 0}, plan, prev);
                    s_i32_st_tnsr_s((int5){2, n_pairs, 0, 0, 0}, plan, flat);
                    waiting[e] = -1;
                }
            }
            ++flat;
        }
    }
    for (int e = 0; e < num_experts; ++e) {
        const int p = waiting[e];
        if (p >= 0) {
            const int row = total - n_singles;
            ++n_singles;
            s_i32_st_tnsr_s((int5){0, row, 0, 0, 0}, plan, e);
            s_i32_st_tnsr_s((int5){1, row, 0, 0, 0}, plan, p);
            s_i32_st_tnsr_s((int5){2, row, 0, 0, 0}, plan, -1);
        }
    }
    s_i32_st_tnsr_s((int5){0, 0, 0, 0, 0}, plan, n_pairs);
    s_i32_st_tnsr_s((int5){1, 0, 0, 0, 0}, plan, n_singles);
    s_i32_st_tnsr_s((int5){2, 0, 0, 0, 0}, plan, total);
}
