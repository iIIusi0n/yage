// Sigmoid router with a score-space bias (moe.py `_sigmoid_bias_topk_kernel`):
//   s = sigmoid(logit); key = s + bias, a NaN key counting as +inf; the J largest keys in descending order, ties to
//   the lower expert; weight_j = s[e_j] / sum_j s[e_j] * scale.
// A second member per token rounds the latent input the same GEMM produced: z = bf16(pre[E ..]), each group of 128
// latent channels laid out as its 64 even channels, then its 64 odd ones (the lane order of the FP32 to BF16 convert).
// The step's T tokens are windows of `window` tokens, one per sequence; the sequences from live[0] on are padding and
// get ids of -1, which the expert kernels skip, and zero weights.
// Tensors (TPC order): pre f32 [E + L, T] (logits, then the latent rows); bias f32 [E]; live i32 [1]; ids i32 [J, T];
// weights f32 [J, T]; z bf16 [L, T]. Scalars: scale, window, members. E % 64 == 0 and E <= 512; J <= 64;
// L % 128 == 0. Index space: [2, T]: member 0 routes, member 1 rounds the latent input; or for a prompt a work list
// [members] of equal token ranges (members > 0), each member doing both.
// Decode runs this cold on one TPC (its code is fetched each time), so the loops stay rolled and keys live in VLM.
// The selection is a chain of lane reductions, each waiting on the last: YAGE_ROUTE_GROUP tokens go through it side by
// side (moe_route_many.c, for prompts), a part's last tokens repeated to fill a group.
#include "common.h"

#ifndef YAGE_ROUTE_GROUP
#define YAGE_ROUTE_GROUP 1
#endif
#define GROUP YAGE_ROUTE_GROUP
#define MAX_VECTORS 8
#define EACH _Pragma("unroll") for (int n = 0; n < GROUP; ++n)

__local__ float64 keys[GROUP * MAX_VECTORS];
__local__ float64 scores[GROUP * MAX_VECTORS];

void main(tensor pre, tensor bias, tensor live, tensor ids, tensor weights, tensor z, float scale, int window,
          int members)
{
    int5 start = get_index_space_offset();
    int5 end = start + get_index_space_size();
    if (members > 0) {
        const int m = start[0];
        const int tokens = get_dim_size(ids, 1);
        start[0] = 0;
        end[0] = 2;
        start[1] = m * tokens / members;
        end[1] = (m + 1) * tokens / members;
    }
    const int vectors = get_dim_size(bias, 0) >> 6;
    const int latent = get_dim_size(z, 0);
    const int slots = get_dim_size(ids, 0);
    const float inf = as_float(0x7f800000);
    const float none = 1.0e9f;
    const uint64 lane_id = read_lane_id_4b_b();
    const float64 lane = v_convert_i32_to_f32_b(*((int64*)&lane_id), 0);

    if (end[0] == 2) {
        for (int t = start[1]; t < end[1]; ++t) {
            for (int c = 0; c < latent; c += 128) {
                int5 pc = {(vectors << 6) + c, t, 0, 0, 0};
                float128 pair;
                pair.v1 = v_f32_ld_tnsr_b(pc, pre);
                pc[0] += 64;
                pair.v2 = v_f32_ld_tnsr_b(pc, pre);
                const int5 zc = {c, t, 0, 0, 0};
                v_bf16_st_tnsr(zc, z, v_convert_f32_to_bf16_all_b(pair));
            }
        }
    }
    if (start[0] != 0) {
        return;
    }
    const int5 first = {0, 0, 0, 0, 0};
    const int padding = s_i32_ld_g((__global__ int*)gen_addr(first, live)) * window;
    for (int t0 = start[1]; t0 < end[1]; t0 += GROUP) {
        int t[GROUP];
        EACH
        {
            t[n] = t0 + n < end[1] ? t0 + n : end[1] - 1;
        }
        if (t0 >= padding) {
            EACH
            {
                const int5 oc = {0, t[n], 0, 0, 0};
                v_i32_st_tnsr(oc, ids, (int64)(-1));
                v_f32_st_tnsr(oc, weights, (float64)0.0f);
            }
            continue;
        }
        // Keys and scores; `best` is the lane-wise maximum key over all vectors.
        float64 best[GROUP];
        EACH
        {
            best[n] = -inf;
        }
        for (int v = 0; v < vectors; ++v) {
            const int5 bc = {v << 6, 0, 0, 0, 0};
            const float64 b = v_f32_ld_tnsr_b(bc, bias);
            EACH
            {
                const int5 lc = {v << 6, t[n], 0, 0, 0};
                const float64 s = yage_sigmoid(v_f32_ld_tnsr_b(lc, pre));
                float64 k = s + b;
                k = v_f32_sel_neq_f32_b(k, k, inf, k);
                keys[n * MAX_VECTORS + v] = k;
                scores[n * MAX_VECTORS + v] = s;
                best[n] = v_f32_max_b(best[n], k);
            }
        }

        float64 chosen[GROUP];
        float64 chosen_score[GROUP];
        EACH
        {
            chosen[n] = 0.0f;
            chosen_score[n] = 0.0f;
        }
#pragma nounroll
        for (int j = 0; j < slots; ++j) {
            // The lowest expert holding the best key.
            float64 id[GROUP];
            float64 s[GROUP];
            EACH
            {
                best[n] = yage_lane_max(best[n]);
                id[n] = none;
            }
            float64 index = lane;
            for (int v = 0; v < vectors; ++v) {
                EACH
                {
                    id[n] = v_f32_min_b(id[n], v_f32_sel_eq_f32_b(keys[n * MAX_VECTORS + v], best[n], index, none));
                }
                index += 64.0f;
            }
            // Take its score, retire its key, and find the next best key.
            EACH
            {
                id[n] = yage_lane_min(id[n]);
                s[n] = 0.0f;
                best[n] = -inf;
            }
            index = lane;
            for (int v = 0; v < vectors; ++v) {
                EACH
                {
                    s[n] = v_f32_sel_eq_f32_b(index, id[n], scores[n * MAX_VECTORS + v], s[n]);
                    const float64 k = v_f32_sel_eq_f32_b(index, id[n], -inf, keys[n * MAX_VECTORS + v]);
                    keys[n * MAX_VECTORS + v] = k;
                    best[n] = v_f32_max_b(best[n], k);
                }
                index += 64.0f;
            }
            EACH
            {
                s[n] = yage_lane_max(s[n]);
                chosen[n] = v_f32_sel_eq_f32_b(lane, (float)j, id[n], chosen[n]);
                chosen_score[n] = v_f32_sel_eq_f32_b(lane, (float)j, s[n], chosen_score[n]);
            }
        }

        EACH
        {
            const float64 total = yage_lane_sum(chosen_score[n]);
            const float64 weight = v_div_f32(chosen_score[n], total) * scale;
            const int live_token = t[n] < padding;
            const int5 oc = {0, t[n], 0, 0, 0};
            v_i32_st_tnsr(oc, ids, live_token ? v_convert_f32_to_i32_b(chosen[n], SW_RZ) : (int64)(-1));
            v_f32_st_tnsr(oc, weights, live_token ? weight : (float64)0.0f);
        }
    }
}
