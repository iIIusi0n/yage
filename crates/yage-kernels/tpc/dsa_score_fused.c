// Fused paged DSA indexer scorer + split-16-bit VLM top-K for decode & verify (window <= 16 or context <= top_k).
// Scans pairs of 32 KB blocks of index_cache fp8_143 [256, 128, 64, pages] (TPC) via v_f8_mac_acc32_b (256 MACs/cyc),
// masking the last pair at the causal boundary.
#include "dsa_vlm.h"

static inline yage_lin4 yage_weighted_dots(float256 acc0, float256 acc1, float256 acc2, float256 acc3,
                                             const float we[4], yage_unint_ctx ctx)
{
    float256 raw;
    raw.v1 = v_f32_mul_b(v_f32_max_b(acc0.v1, 0.0f), we[0]);
    raw.v2 = v_f32_mul_b(v_f32_max_b(acc0.v2, 0.0f), we[0]);
    raw.v3 = v_f32_mul_b(v_f32_max_b(acc0.v3, 0.0f), we[0]);
    raw.v4 = v_f32_mul_b(v_f32_max_b(acc0.v4, 0.0f), we[0]);

    raw.v1 = v_f32_add_b(raw.v1, v_f32_mul_b(v_f32_max_b(acc1.v1, 0.0f), we[1]));
    raw.v2 = v_f32_add_b(raw.v2, v_f32_mul_b(v_f32_max_b(acc1.v2, 0.0f), we[1]));
    raw.v3 = v_f32_add_b(raw.v3, v_f32_mul_b(v_f32_max_b(acc1.v3, 0.0f), we[1]));
    raw.v4 = v_f32_add_b(raw.v4, v_f32_mul_b(v_f32_max_b(acc1.v4, 0.0f), we[1]));

    raw.v1 = v_f32_add_b(raw.v1, v_f32_mul_b(v_f32_max_b(acc2.v1, 0.0f), we[2]));
    raw.v2 = v_f32_add_b(raw.v2, v_f32_mul_b(v_f32_max_b(acc2.v2, 0.0f), we[2]));
    raw.v3 = v_f32_add_b(raw.v3, v_f32_mul_b(v_f32_max_b(acc2.v3, 0.0f), we[2]));
    raw.v4 = v_f32_add_b(raw.v4, v_f32_mul_b(v_f32_max_b(acc2.v4, 0.0f), we[2]));

    raw.v1 = v_f32_add_b(raw.v1, v_f32_mul_b(v_f32_max_b(acc3.v1, 0.0f), we[3]));
    raw.v2 = v_f32_add_b(raw.v2, v_f32_mul_b(v_f32_max_b(acc3.v2, 0.0f), we[3]));
    raw.v3 = v_f32_add_b(raw.v3, v_f32_mul_b(v_f32_max_b(acc3.v3, 0.0f), we[3]));
    raw.v4 = v_f32_add_b(raw.v4, v_f32_mul_b(v_f32_max_b(acc3.v4, 0.0f), we[3]));

    return yage_uninterleave_4(raw, ctx);
}
#include "seqs.h"

__local__ ushort128 hi_vlm[128];
__local__ ushort128 lo_vlm[128];

static inline void store_scores(tensor index_scales, int page, int base, int blk, int len_in_slice, uint64 lane_id,
                                yage_lin4 lin)
{
    const int off0 = blk << 8;
    const int5 sc0 = {base + off0 + 0, page, 0, 0, 0};
    const int5 sc1 = {base + off0 + 64, page, 0, 0, 0};
    const int5 sc2 = {base + off0 + 128, page, 0, 0, 0};
    const int5 sc3 = {base + off0 + 192, page, 0, 0, 0};
    const uint64 k0 = v_u32_sel_less_u32_b(
        lane_id + (unsigned)(off0 + 0), (unsigned)len_in_slice,
        yage_order_key_valid(v_f32_mul_b(lin.v0, v_f32_ld_tnsr_b(sc0, index_scales))), 0u);
    const uint64 k1 = v_u32_sel_less_u32_b(
        lane_id + (unsigned)(off0 + 64), (unsigned)len_in_slice,
        yage_order_key_valid(v_f32_mul_b(lin.v1, v_f32_ld_tnsr_b(sc1, index_scales))), 0u);
    const uint64 k2 = v_u32_sel_less_u32_b(
        lane_id + (unsigned)(off0 + 128), (unsigned)len_in_slice,
        yage_order_key_valid(v_f32_mul_b(lin.v2, v_f32_ld_tnsr_b(sc2, index_scales))), 0u);
    const uint64 k3 = v_u32_sel_less_u32_b(
        lane_id + (unsigned)(off0 + 192), (unsigned)len_in_slice,
        yage_order_key_valid(v_f32_mul_b(lin.v3, v_f32_ld_tnsr_b(sc3, index_scales))), 0u);
    hi_vlm[blk * 2 + 0] = yage_pack_hi16(k0, k1);
    lo_vlm[blk * 2 + 0] = yage_pack_lo16(k0, k1);
    hi_vlm[blk * 2 + 1] = yage_pack_hi16(k2, k3);
    lo_vlm[blk * 2 + 1] = yage_pack_lo16(k2, k3);
}

void main(tensor iq_f8, tensor w_eff, tensor index_cache, tensor index_scales, tensor seqs,
          tensor out_a, tensor out_b, int log2_s)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int slices = 1 << log2_s;
    const int shift = yage_slice_shift(seqs, slices);
    const int tokens = get_dim_size(w_eff, 1);
    const int top_k = get_dim_size(out_a, 0);
    const int k_vecs = top_k >> 6;
    const uint64 lane_id = read_lane_id_4b_b();
    const yage_tie_ctx tie_ctx = yage_tie_init();
    const yage_unint_ctx unint_ctx = yage_unint_init();
    const bool256 every = v_u8_cmp_eq_b((uchar256)0, (unsigned char)0, 0, (bool256){0});

    const int5 first_out = {0, start[0], 0, 0, 0};
    reset_sqz_cntr(0, 0);
    if (slices > 1) {
        reset_sqz_cntr(1, 0);
    }

    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int t = idx >> log2_s;
        const int m = idx & (slices - 1);
        const int s = yage_bit_rev(m, log2_s);
        const yage_token tok = yage_token_at(seqs, t, tokens);
        const int length = tok.position + 1;
        const int first_pos = s << shift;

        if (length <= top_k) {
            if (slices == 1) {
                const int page_row = yage_page_row(seqs, tok.sequence, 0);
                for (int v = 0; v < k_vecs; ++v) {
                    const int64 pos = as_int64(lane_id) + (v << 6);
                    const int64 row = v_i32_sel_less_i32_b(pos, length, pos + page_row, -1);
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, row, 0, every);
                }
                const int5 cc = {t, 0, 0, 0, 0};
                s_i32_st_tnsr_s(cc, out_b, length);
            } else {
                const int64 zero = 0;
                const int64 neg1 = -1;
                for (int v = 0; v < k_vecs; ++v) {
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, zero, 0, every);
                    v_i32_st_tnsr_sqz(first_out, out_b, 1, neg1, 0, every);
                }
            }
            continue;
        }

        if (first_pos >= length) {
            const int64 zero = 0;
            const int64 neg1 = -1;
            for (int v = 0; v < k_vecs; ++v) {
                v_i32_st_tnsr_sqz(first_out, out_a, 0, zero, 0, every);
                v_i32_st_tnsr_sqz(first_out, out_b, 1, neg1, 0, every);
            }
            continue;
        }

        int len_in_slice = length - first_pos;
        if (len_in_slice > (1 << shift)) {
            len_in_slice = 1 << shift;
        }
        const int num_blks = (len_in_slice + 255) >> 8;
        const int pairs = num_blks << 1;
        const int page_row = yage_row(seqs, tok.sequence, first_pos);
        const int base = first_pos & (YAGE_PAGE_ROWS - 1);
        const int page = page_row >> 14;

        float we[4];
        for (int h = 0; h < 4; ++h) {
            const int5 wc = {h, t, 0, 0, 0};
            we[h] = s_f32_ld_g((__global__ void*)gen_addr(wc, w_eff));
        }
        const int5 qc0 = {0, t * 4 + 0, 0, 0, 0};
        const int5 qc1 = {0, t * 4 + 1, 0, 0, 0};
        const int5 qc2 = {0, t * 4 + 2, 0, 0, 0};
        const int5 qc3 = {0, t * 4 + 3, 0, 0, 0};
        __global__ void* base_qp0 = gen_addr(qc0, iq_f8);
        __global__ void* base_qp1 = gen_addr(qc1, iq_f8);
        __global__ void* base_qp2 = gen_addr(qc2, iq_f8);
        __global__ void* base_qp3 = gen_addr(qc3, iq_f8);

        for (int blk = 0; blk < num_blks; blk += 2) {
            float256 other0 = {0}, other1 = {0}, other2 = {0}, other3 = {0};
            float256 acc0 = {0}, acc1 = {0}, acc2 = {0}, acc3 = {0};
            __global__ void* qp0 = base_qp0;
            __global__ void* qp1 = base_qp1;
            __global__ void* qp2 = base_qp2;
            __global__ void* qp3 = base_qp3;
            int5 kc = {0, 0, (base >> 8) + blk, page, 0};
            // Both blocks are in the same physical page, including an odd partial tail.
            // Keep only the valid pairs in the top-k search below.
            int5 next = {0, 0, (base >> 8) + blk + 1, page, 0};
            // Carry both key blocks and four query broadcasts across iterations. Group all four `k` MACs ahead of
            // all four `other` MACs so `ld_tnsr(other)` overlaps the `k` MACs and `ld_tnsr(k)` + `ld_g(q0..3)` overlap
            // the `other` MACs: 8 bundles per dim, zero NOPs, zero spills.
            minifloat256 k = v_f8_ld_tnsr_b(kc, index_cache, SW_L0CS);
            minifloat256 other = v_f8_ld_tnsr_b(next, index_cache, SW_L0CS);
            minifloat256 q0 = v_f8_ld_g_inc_b(&qp0);
            minifloat256 q1 = v_f8_ld_g_inc_b(&qp1);
            minifloat256 q2 = v_f8_ld_g_inc_b(&qp2);
            minifloat256 q3 = v_f8_ld_g_inc_b(&qp3);
            acc0 = v_f8_mac_acc32_b(k, q0, acc0, 0);
            acc1 = v_f8_mac_acc32_b(k, q1, acc1, 0);
            acc2 = v_f8_mac_acc32_b(k, q2, acc2, 0);
            acc3 = v_f8_mac_acc32_b(k, q3, acc3, 0);
            kc[1] += 1;
            k = v_f8_ld_tnsr_b(kc, index_cache, SW_L0CS);
            other0 = v_f8_mac_acc32_b(other, q0, other0, 0);
            q0 = v_f8_ld_g_inc_b(&qp0);
            other1 = v_f8_mac_acc32_b(other, q1, other1, 0);
            q1 = v_f8_ld_g_inc_b(&qp1);
            other2 = v_f8_mac_acc32_b(other, q2, other2, 0);
            q2 = v_f8_ld_g_inc_b(&qp2);
            other3 = v_f8_mac_acc32_b(other, q3, other3, 0);
            q3 = v_f8_ld_g_inc_b(&qp3);
            next[1] += 1;
            #pragma nounroll
            for (int d = 1; d < 127; ++d) {
                other = v_f8_ld_tnsr_b(next, index_cache, SW_L0CS);
                acc0 = v_f8_mac_acc32_b(k, q0, acc0, 0);
                acc1 = v_f8_mac_acc32_b(k, q1, acc1, 0);
                acc2 = v_f8_mac_acc32_b(k, q2, acc2, 0);
                acc3 = v_f8_mac_acc32_b(k, q3, acc3, 0);
                kc[1] += 1;
                k = v_f8_ld_tnsr_b(kc, index_cache, SW_L0CS);
                other0 = v_f8_mac_acc32_b(other, q0, other0, 0);
                q0 = v_f8_ld_g_inc_b(&qp0);
                other1 = v_f8_mac_acc32_b(other, q1, other1, 0);
                q1 = v_f8_ld_g_inc_b(&qp1);
                other2 = v_f8_mac_acc32_b(other, q2, other2, 0);
                q2 = v_f8_ld_g_inc_b(&qp2);
                other3 = v_f8_mac_acc32_b(other, q3, other3, 0);
                q3 = v_f8_ld_g_inc_b(&qp3);
                next[1] += 1;
            }
            other = v_f8_ld_tnsr_b(next, index_cache, SW_L0CS);
            acc0 = v_f8_mac_acc32_b(k, q0, acc0, 0);
            acc1 = v_f8_mac_acc32_b(k, q1, acc1, 0);
            acc2 = v_f8_mac_acc32_b(k, q2, acc2, 0);
            acc3 = v_f8_mac_acc32_b(k, q3, acc3, 0);
            other0 = v_f8_mac_acc32_b(other, q0, other0, 0);
            other1 = v_f8_mac_acc32_b(other, q1, other1, 0);
            other2 = v_f8_mac_acc32_b(other, q2, other2, 0);
            other3 = v_f8_mac_acc32_b(other, q3, other3, 0);
            const yage_lin4 lin = yage_weighted_dots(acc0, acc1, acc2, acc3, we, unint_ctx);
            store_scores(index_scales, page, base, blk, len_in_slice, lane_id, lin);
            store_scores(index_scales, page, base, blk + 1, len_in_slice, lane_id,
                         yage_weighted_dots(other0, other1, other2, other3, we, unint_ctx));
        }

        if (len_in_slice <= top_k) {
            for (int v = 0; v < k_vecs; ++v) {
                const int pv = v >> 1;
                uint64 key = 0u;
                if (pv < pairs) {
                    key = (v & 1) == 0 ? yage_unpack_a(hi_vlm[pv], lo_vlm[pv])
                                       : yage_unpack_b(hi_vlm[pv], lo_vlm[pv]);
                }
                const int64 p = as_int64(lane_id) + (v << 6);
                const int64 row = v_i32_sel_less_i32_b(p, len_in_slice, p + page_row, -1);
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(key), 0, every);
                v_i32_st_tnsr_sqz(first_out, out_b, 1, row, 0, every);
            }
            continue;
        }

        const yage_topk_meta meta = yage_vlm_topk_meta(hi_vlm, lo_vlm, pairs, top_k);
        int64 ties_before = 0;
        if (slices == 1) {
            int pv = 0;
            for (; pv + 1 < pairs; pv += 2) {
                const ushort128 hi0 = hi_vlm[pv], lo0 = lo_vlm[pv];
                const ushort128 hi1 = hi_vlm[pv + 1], lo1 = lo_vlm[pv + 1];
                const uint64 k0 = yage_unpack_a(hi0, lo0);
                const uint64 k1 = yage_unpack_b(hi0, lo0);
                const uint64 k2 = yage_unpack_a(hi1, lo1);
                const uint64 k3 = yage_unpack_b(hi1, lo1);
                const yage_tie_quad sel = yage_tie_select_quad(k0, k1, k2, k3, meta, ties_before, tie_ctx);
                ties_before = sel.ties_before;
                const int base_row = ((pv * 2) << 6) + page_row;
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(lane_id) + base_row, 0, sel.lanes0);
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(lane_id) + (base_row + 64), 0, sel.lanes1);
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(lane_id) + (base_row + 128), 0, sel.lanes2);
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(lane_id) + (base_row + 192), 0, sel.lanes3);
            }
            for (; pv < pairs; ++pv) {
                const ushort128 hi = hi_vlm[pv];
                const ushort128 lo = lo_vlm[pv];
                const uint64 ka = yage_unpack_a(hi, lo);
                const uint64 kb = yage_unpack_b(hi, lo);
                const yage_tie_pair sel = yage_tie_select_pair(ka, kb, meta, ties_before, tie_ctx);
                ties_before = sel.ties_before;
                const int64 row_a = as_int64(lane_id) + ((pv * 2) << 6) + page_row;
                const int64 row_b = as_int64(lane_id) + ((pv * 2 + 1) << 6) + page_row;
                v_i32_st_tnsr_sqz(first_out, out_a, 0, row_a, 0, sel.lanes_a);
                v_i32_st_tnsr_sqz(first_out, out_a, 0, row_b, 0, sel.lanes_b);
            }
            const int5 cc = {t, 0, 0, 0, 0};
            s_i32_st_tnsr_s(cc, out_b, top_k);
        } else {
            int pv = 0;
            for (; pv + 1 < pairs; pv += 2) {
                const ushort128 hi0 = hi_vlm[pv], lo0 = lo_vlm[pv];
                const ushort128 hi1 = hi_vlm[pv + 1], lo1 = lo_vlm[pv + 1];
                const uint64 k0 = yage_unpack_a(hi0, lo0);
                const uint64 k1 = yage_unpack_b(hi0, lo0);
                const uint64 k2 = yage_unpack_a(hi1, lo1);
                const uint64 k3 = yage_unpack_b(hi1, lo1);
                const yage_tie_quad sel = yage_tie_select_quad(k0, k1, k2, k3, meta, ties_before, tie_ctx);
                ties_before = sel.ties_before;
                const int base_row = ((pv * 2) << 6) + page_row;
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k0), 0, sel.lanes0);
                v_i32_st_tnsr_sqz(first_out, out_b, 1, as_int64(lane_id) + base_row, 0, sel.lanes0);
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k1), 0, sel.lanes1);
                v_i32_st_tnsr_sqz(first_out, out_b, 1, as_int64(lane_id) + (base_row + 64), 0, sel.lanes1);
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k2), 0, sel.lanes2);
                v_i32_st_tnsr_sqz(first_out, out_b, 1, as_int64(lane_id) + (base_row + 128), 0, sel.lanes2);
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k3), 0, sel.lanes3);
                v_i32_st_tnsr_sqz(first_out, out_b, 1, as_int64(lane_id) + (base_row + 192), 0, sel.lanes3);
            }
            for (; pv < pairs; ++pv) {
                const ushort128 hi = hi_vlm[pv];
                const ushort128 lo = lo_vlm[pv];
                const uint64 ka = yage_unpack_a(hi, lo);
                const uint64 kb = yage_unpack_b(hi, lo);
                const yage_tie_pair sel = yage_tie_select_pair(ka, kb, meta, ties_before, tie_ctx);
                ties_before = sel.ties_before;
                const int64 row_a = as_int64(lane_id) + ((pv * 2) << 6) + page_row;
                const int64 row_b = as_int64(lane_id) + ((pv * 2 + 1) << 6) + page_row;
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(ka), 0, sel.lanes_a);
                v_i32_st_tnsr_sqz(first_out, out_b, 1, row_a, 0, sel.lanes_a);
                v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(kb), 0, sel.lanes_b);
                v_i32_st_tnsr_sqz(first_out, out_b, 1, row_b, 0, sel.lanes_b);
            }
        }
    }
}
