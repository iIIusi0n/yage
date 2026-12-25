// Pass 3 of on-device logits filtering: merges `parts` partitions of each sampled row into one compact
// `sample_out` row of 2080 i32s (8,320 bytes):
//   [0] greedy_id, [1] max_logit (f32 bits), [2] tail_sum (f32 bits), [3] cand_count (0..=1024, or -1 on overflow),
//   [4..1028] cand_ids, [1028..2052] cand_logits (f32 bits).
// Greedy rows (params[0, r] <= 0) skip immediately.
// Tensors (TPC order): ids i32 [R]; row_max f32 [R]; params f32 [4, R]; part_ids i32 [2048, parts*R];
// part_logits f32 [2048, parts*R]; part_meta i32 [4, parts*R]; sample_out i32 [2080, R].
// Scalar: parts. Index space: [R].
#include "common.h"

#define SAMPLE_K_MAX 1024
#define MAX_PARTS 24

void main(tensor ids, tensor row_max, tensor params, tensor part_ids, tensor part_logits, tensor part_meta,
          tensor sample_out, int parts)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int r = start[0]; r < end[0]; ++r) {
        const float inv_t_log2 = s_f32_ld_g((__global__ void*)gen_addr((int5){0, r, 0, 0, 0}, params));
        if (inv_t_log2 <= 0.0f) {
            continue;
        }
        const int greedy_id = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, ids));
        const float max_val = s_f32_ld_g((__global__ void*)gen_addr((int5){r, 0, 0, 0, 0}, row_max));

        int cnts[MAX_PARTS];
        int bases[MAX_PARTS];
        int offs[MAX_PARTS];
        float tail_sum = 0.0f;
        int total_cnt = 0;
        int overflow = 0;
        for (int p = 0; p < parts; ++p) {
            const int slot = r * parts + p;
            const int c = s_i32_ld_g((__global__ int*)gen_addr((int5){0, slot, 0, 0, 0}, part_meta));
            const float ts = s_f32_ld_g((__global__ void*)gen_addr((int5){1, slot, 0, 0, 0}, part_meta));
            const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){2, slot, 0, 0, 0}, part_meta));
            const int o = s_i32_ld_g((__global__ int*)gen_addr((int5){3, slot, 0, 0, 0}, part_meta));
            cnts[p] = c;
            bases[p] = b;
            offs[p] = o;
            tail_sum += ts;
            if (c < 0) {
                overflow = 1;
            } else {
                total_cnt += c;
                if (total_cnt > SAMPLE_K_MAX) {
                    overflow = 1;
                }
            }
        }

        s_i32_st_tnsr_s((int5){0, r, 0, 0, 0}, sample_out, greedy_id);
        s_i32_st_tnsr_s((int5){1, r, 0, 0, 0}, sample_out, as_int(max_val));
        s_i32_st_tnsr_s((int5){2, r, 0, 0, 0}, sample_out, as_int(tail_sum));
        s_i32_st_tnsr_s((int5){3, r, 0, 0, 0}, sample_out, overflow ? -1 : total_cnt);
        if (overflow || total_cnt == 0) {
            continue;
        }

        int dst = 0;
        for (int p = 0; p < parts; ++p) {
            const int cnt = cnts[p];
            if (cnt == 0) {
                continue;
            }
            const int base = bases[p];
            const int off = offs[p];
            for (int i = 0; i < cnt; i += 64) {
                const int n = cnt - i < 64 ? cnt - i : 64;
                const int lin = off + i;
                const int5 src = {lin & 2047, base + (lin >> 11), 0, 0, 0};
                const int64 v_id = v_i32_ld_tnsr_b(src, part_ids);
                const int64 v_lg = v_i32_ld_tnsr_b(src, part_logits);
                v_i32_st_tnsr_partial((int5){4 + dst + i, r, 0, 0, 0}, sample_out, v_id, n - 1, 0);
                v_i32_st_tnsr_partial((int5){1028 + dst + i, r, 0, 0, 0}, sample_out, v_lg, n - 1, 0);
            }
            dst += cnt;
        }
    }
}
