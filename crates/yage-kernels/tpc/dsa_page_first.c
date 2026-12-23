// Prefill DSA top-K over page 0 from the MME's fp8_143 -> F32 dots [L_page, T*4] (TPC order): split-16-bit VLM top-K
// with tie-select. Also emits each token's threshold order key `out_thresh [T]` for screening later pages.
#include "dsa_vlm.h"
#include "seqs.h"

__local__ ushort128 hi_vlm[128];
__local__ ushort128 lo_vlm[128];

static inline uint64 load_page_key(tensor dots, tensor ik_scales, int t, int off, const float we[4], int len_in_page,
                                   uint64 lane_id)
{
    const int5 d0 = {off, t * 4 + 0, 0, 0, 0};
    const int5 d1 = {off, t * 4 + 1, 0, 0, 0};
    const int5 d2 = {off, t * 4 + 2, 0, 0, 0};
    const int5 d3 = {off, t * 4 + 3, 0, 0, 0};
    float64 raw = v_f32_mul_b(v_f32_max_b(v_f32_ld_tnsr_b(d0, dots, SW_L0CS), 0.0f), we[0]);
    raw = v_f32_add_b(raw, v_f32_mul_b(v_f32_max_b(v_f32_ld_tnsr_b(d1, dots, SW_L0CS), 0.0f), we[1]));
    raw = v_f32_add_b(raw, v_f32_mul_b(v_f32_max_b(v_f32_ld_tnsr_b(d2, dots, SW_L0CS), 0.0f), we[2]));
    raw = v_f32_add_b(raw, v_f32_mul_b(v_f32_max_b(v_f32_ld_tnsr_b(d3, dots, SW_L0CS), 0.0f), we[3]));
    const int5 sc = {off, 0, 0, 0, 0};
    const float64 score = v_f32_mul_b(raw, v_f32_ld_tnsr_b(sc, ik_scales));
    return v_u32_sel_less_u32_b(lane_id + (unsigned)off, (unsigned)len_in_page, yage_order_key_valid(score), 0u);
}

// The first token of member m's share of `tokens` tokens, the first of which sees `base` + 1 keys: a token's work
// grows with the keys it ranks, so the members get equal numbers of keys rather than of tokens.
static inline int share_start(int m, int members, int tokens, int base)
{
    const float target = (float)tokens * (float)(2 * base + tokens + 1) * (float)m;
    int lo = 0;
    int hi = tokens;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if ((float)mid * (float)(2 * base + mid + 1) * (float)members < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

void main(tensor dots, tensor ik_scales, tensor w_eff, tensor seqs, tensor out_a, tensor out_b, tensor out_thresh,
          int is_last, int t0, int members)
{
    // is_last: 0 = more pages, 1 = emit counts, 2 = emit per-key masks alongside the list.
    const int masked = is_last == 2;
    const int l_page = get_dim_size(dots, 0);
    const int top_k = get_dim_size(out_a, 0);
    const int k_vecs = top_k >> 6;
    const int5 pc0 = {0, 0, 0, 0, 0};
    const int base_pos = s_i32_ld_g((__global__ int*)gen_addr(pc0, seqs));
    const int page_row = yage_page_row(seqs, 0, 0);
    const uint64 lane_id = read_lane_id_4b_b();
    const yage_tie_ctx tie_ctx = yage_tie_init();
    const bool256 every = v_u8_cmp_eq_b((uchar256)0, (unsigned char)0, 0, (bool256){0});

    const int m = get_index_space_offset()[0];
    const int tokens = get_dim_size(out_thresh, 0);
    const int t_begin = share_start(m, members, tokens, base_pos + t0);
    const int t_end = share_start(m + 1, members, tokens, base_pos + t0);
    const int5 first_out = {0, t_begin, 0, 0, 0};
    reset_sqz_cntr(0, 0);
    if (!is_last) {
        reset_sqz_cntr(1, 0);
    }

    for (int t = t_begin; t < t_end; ++t) {
        const int length = base_pos + t0 + t + 1;
        const int5 tc = {t, 0, 0, 0, 0};

        if (length <= top_k) {
            if (is_last) {
                for (int v = 0; v < k_vecs; ++v) {
                    const int64 pos = as_int64(lane_id) + (v << 6);
                    const int64 row = v_i32_sel_less_i32_b(pos, length, pos + page_row, -1);
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, row, 0, every);
                }
                if (masked) {
                    for (int j = 0; j < l_page; j += 64) {
                        const int5 dst = {j, t, 0, 0, 0};
                        v_i32_st_tnsr(dst, out_b, v_i32_sel_less_i32_b(as_int64(lane_id) + j, length, -1, 0));
                    }
                } else {
                    s_i32_st_tnsr_s(tc, out_b, length);
                }
            } else {
                const int64 zero = 0;
                const int64 neg1 = -1;
                for (int v = 0; v < k_vecs; ++v) {
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, zero, 0, every);
                    v_i32_st_tnsr_sqz(first_out, out_b, 1, neg1, 0, every);
                }
            }
            s_i32_st_tnsr_s(tc, out_thresh, 0);
            continue;
        }

        int len_in_page = length;
        if (len_in_page > l_page) {
            len_in_page = l_page;
        }
        const int pairs = (len_in_page + 127) >> 7;
        float we[4];
        for (int h = 0; h < 4; ++h) {
            const int5 wc = {h, t, 0, 0, 0};
            we[h] = s_f32_ld_g((__global__ void*)gen_addr(wc, w_eff));
        }
        for (int p = 0; p < pairs; ++p) {
            const int off_a = (p * 2) << 6;
            const int off_b = (p * 2 + 1) << 6;
            const uint64 ka = load_page_key(dots, ik_scales, t, off_a, we, len_in_page, lane_id);
            const uint64 kb =
                off_b < len_in_page ? load_page_key(dots, ik_scales, t, off_b, we, len_in_page, lane_id) : (uint64)0u;
            hi_vlm[p] = yage_pack_hi16(ka, kb);
            lo_vlm[p] = yage_pack_lo16(ka, kb);
        }

        const yage_topk_meta meta = yage_vlm_topk_meta(hi_vlm, lo_vlm, pairs, top_k);
        v_i32_st_tnsr_partial(tc, out_thresh, as_int64(meta.threshold), 0, 0);
        int64 ties_before = 0;
        if (is_last) {
            for (int p = 0; p < pairs; ++p) {
                const ushort128 hi = hi_vlm[p];
                const ushort128 lo = lo_vlm[p];
                const uint64 ka = yage_unpack_a(hi, lo);
                const uint64 kb = yage_unpack_b(hi, lo);
                const yage_tie_pair sel = yage_tie_select_pair(ka, kb, meta, ties_before, tie_ctx);
                ties_before = sel.ties_before;
                const int64 row_a = as_int64(lane_id) + ((p * 2) << 6) + page_row;
                const int64 row_b = as_int64(lane_id) + ((p * 2 + 1) << 6) + page_row;
                if (masked) {
                    const int5 dst_a = {p << 7, t, 0, 0, 0};
                    const int5 dst_b = {(p << 7) + 64, t, 0, 0, 0};
                    v_i32_st_tnsr(dst_a, out_b, sel.mask_a);
                    v_i32_st_tnsr(dst_b, out_b, sel.mask_b);
                }
                v_i32_st_tnsr_sqz(first_out, out_a, 0, row_a, 0, sel.lanes_a);
                v_i32_st_tnsr_sqz(first_out, out_a, 0, row_b, 0, sel.lanes_b);
            }
            if (masked) {
                for (int j = pairs << 7; j < l_page; j += 64) {
                    const int5 dst = {j, t, 0, 0, 0};
                    v_i32_st_tnsr(dst, out_b, (int64)0);
                }
            } else {
                s_i32_st_tnsr_s(tc, out_b, top_k);
            }
        } else {
            for (int p = 0; p < pairs; ++p) {
                const ushort128 hi = hi_vlm[p];
                const ushort128 lo = lo_vlm[p];
                const uint64 ka = yage_unpack_a(hi, lo);
                const uint64 kb = yage_unpack_b(hi, lo);
                const yage_tie_pair sel = yage_tie_select_pair(ka, kb, meta, ties_before, tie_ctx);
                ties_before = sel.ties_before;
                const int64 row_a = as_int64(lane_id) + ((p * 2) << 6) + page_row;
                const int64 row_b = as_int64(lane_id) + ((p * 2 + 1) << 6) + page_row;
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(ka), 0, sel.lanes_a);
                v_i32_st_tnsr_sqz(first_out, out_b, 1, row_a, 0, sel.lanes_a);
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(kb), 0, sel.lanes_b);
                v_i32_st_tnsr_sqz(first_out, out_b, 1, row_b, 0, sel.lanes_b);
            }
        }
    }
}
