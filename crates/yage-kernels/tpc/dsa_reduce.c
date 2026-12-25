// Hierarchical exact top-K reduction over candidate (key, row) slices (dsa_score_fused.c), using split-16-bit VLM
// and branch-free paired integer prefix tie-select.
#include "dsa_vlm.h"
#include "seqs.h"

__local__ ushort128 hi_vlm[128];
__local__ ushort128 lo_vlm[128];

void main(tensor in_keys, tensor in_rows, tensor seqs, tensor out_a, tensor out_b, int fan_in, int log2_out_s,
          int log2_unrev, int is_final)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int top_k = get_dim_size(out_a, 0);
    const int k_vecs = top_k >> 6;
    const int k_pairs = k_vecs >> 1;
    const int out_s = 1 << log2_out_s;
    const int in_s = out_s * fan_in;
    const int tokens = get_dim_size(in_keys, 1) / in_s;
    const uint64 lane_id = read_lane_id_4b_b();
    const yage_tie_ctx tie_ctx = yage_tie_init();
    const bool256 every = v_u8_cmp_eq_b((uchar256)0, (unsigned char)0, 0, (bool256){0});

    const int5 first_out = {0, start[0], 0, 0, 0};
    reset_sqz_cntr(0, 0);
    if (!is_final) {
        reset_sqz_cntr(1, 0);
    }

    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int t = idx >> log2_out_s;
        const int g = idx & (out_s - 1);
        const yage_token tok = yage_token_at(seqs, t, tokens);
        const int length = tok.position + 1;

        // At 256K+1 the 64-page recipe has only 17 live pages. Merge four at a
        // time into five streams instead of scanning eight inputs in both passes.
        // Keep the physical buffer strides and visit contiguous groups in order.
        const int pages = 1 + (tok.position >> YAGE_PAGE_SHIFT);
        const int narrow = pages <= 32;
        int width = fan_in;
        int active = fan_in;
        if (!is_final) {
            if (out_s == 8 && narrow) {
                width = 4;
            }
            const int remaining = pages - g * width;
            active = remaining < width ? remaining : width;
        } else if (log2_unrev == 0) {
            const int shift = in_s == 8 && narrow ? 2 : 3;
            active = 1 + ((pages - 1) >> shift);
        } else {
            active = 1 + (tok.position >> yage_slice_shift(seqs, in_s));
        }

        if (length <= top_k || active <= 0) {
            if (is_final) {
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

        for (int k = 0; k < active; ++k) {
            const int s = g * width + k;
            const int m = log2_unrev > 0 ? yage_bit_rev(s, log2_unrev) : s;
            const int slot = t * in_s + m;
            for (int p = 0; p < k_pairs; ++p) {
                const int5 c0 = {(p * 2) << 6, slot, 0, 0, 0};
                const int5 c1 = {(p * 2 + 1) << 6, slot, 0, 0, 0};
                const uint64 ka = as_uint64(v_i32_ld_tnsr_b(c0, in_keys));
                const uint64 kb = as_uint64(v_i32_ld_tnsr_b(c1, in_keys));
                hi_vlm[k * k_pairs + p] = yage_pack_hi16(ka, kb);
                lo_vlm[k * k_pairs + p] = yage_pack_lo16(ka, kb);
            }
        }

        const int pairs = active * k_pairs;
        const yage_topk_meta meta = yage_vlm_topk_meta(hi_vlm, lo_vlm, pairs, top_k);

        int64 ties_before = 0;
        if (is_final) {
            for (int k = 0; k < active; ++k) {
                const int s = g * width + k;
                const int m = log2_unrev > 0 ? yage_bit_rev(s, log2_unrev) : s;
                const int slot = t * in_s + m;
                int p = 0;
                for (; p + 1 < k_pairs; p += 2) {
                    const ushort128 hi0 = hi_vlm[k * k_pairs + p], lo0 = lo_vlm[k * k_pairs + p];
                    const ushort128 hi1 = hi_vlm[k * k_pairs + p + 1], lo1 = lo_vlm[k * k_pairs + p + 1];
                    const uint64 k0 = yage_unpack_a(hi0, lo0);
                    const uint64 k1 = yage_unpack_b(hi0, lo0);
                    const uint64 k2 = yage_unpack_a(hi1, lo1);
                    const uint64 k3 = yage_unpack_b(hi1, lo1);
                    const yage_tie_quad sel = yage_tie_select_quad(k0, k1, k2, k3, meta, ties_before, tie_ctx);
                    ties_before = sel.ties_before;
                    const int col = (p * 2) << 6;
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b((int5){col, slot, 0, 0, 0}, in_rows), 0, sel.lanes0);
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b((int5){col + 64, slot, 0, 0, 0}, in_rows), 0, sel.lanes1);
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b((int5){col + 128, slot, 0, 0, 0}, in_rows), 0, sel.lanes2);
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b((int5){col + 192, slot, 0, 0, 0}, in_rows), 0, sel.lanes3);
                }
                for (; p < k_pairs; ++p) {
                    const ushort128 hi = hi_vlm[k * k_pairs + p];
                    const ushort128 lo = lo_vlm[k * k_pairs + p];
                    const uint64 ka = yage_unpack_a(hi, lo);
                    const uint64 kb = yage_unpack_b(hi, lo);
                    const yage_tie_pair sel = yage_tie_select_pair(ka, kb, meta, ties_before, tie_ctx);
                    ties_before = sel.ties_before;
                    const int5 r0 = {(p * 2) << 6, slot, 0, 0, 0};
                    const int5 r1 = {(p * 2 + 1) << 6, slot, 0, 0, 0};
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b(r0, in_rows), 0, sel.lanes_a);
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b(r1, in_rows), 0, sel.lanes_b);
                }
            }
            const int5 cc = {t, 0, 0, 0, 0};
            s_i32_st_tnsr_s(cc, out_b, top_k);
        } else {
            for (int k = 0; k < active; ++k) {
                const int s = g * width + k;
                const int m = log2_unrev > 0 ? yage_bit_rev(s, log2_unrev) : s;
                const int slot = t * in_s + m;
                int p = 0;
                for (; p + 1 < k_pairs; p += 2) {
                    const ushort128 hi0 = hi_vlm[k * k_pairs + p], lo0 = lo_vlm[k * k_pairs + p];
                    const ushort128 hi1 = hi_vlm[k * k_pairs + p + 1], lo1 = lo_vlm[k * k_pairs + p + 1];
                    const uint64 k0 = yage_unpack_a(hi0, lo0);
                    const uint64 k1 = yage_unpack_b(hi0, lo0);
                    const uint64 k2 = yage_unpack_a(hi1, lo1);
                    const uint64 k3 = yage_unpack_b(hi1, lo1);
                    const yage_tie_quad sel = yage_tie_select_quad(k0, k1, k2, k3, meta, ties_before, tie_ctx);
                    ties_before = sel.ties_before;
                    const int col = (p * 2) << 6;
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k0), 0, sel.lanes0);
                    v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b((int5){col, slot, 0, 0, 0}, in_rows), 0, sel.lanes0);
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k1), 0, sel.lanes1);
                    v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b((int5){col + 64, slot, 0, 0, 0}, in_rows), 0, sel.lanes1);
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k2), 0, sel.lanes2);
                    v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b((int5){col + 128, slot, 0, 0, 0}, in_rows), 0, sel.lanes2);
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k3), 0, sel.lanes3);
                    v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b((int5){col + 192, slot, 0, 0, 0}, in_rows), 0, sel.lanes3);
                }
                for (; p < k_pairs; ++p) {
                    const ushort128 hi = hi_vlm[k * k_pairs + p];
                    const ushort128 lo = lo_vlm[k * k_pairs + p];
                    const uint64 ka = yage_unpack_a(hi, lo);
                    const uint64 kb = yage_unpack_b(hi, lo);
                    const yage_tie_pair sel = yage_tie_select_pair(ka, kb, meta, ties_before, tie_ctx);
                    ties_before = sel.ties_before;
                    const int5 r0 = {(p * 2) << 6, slot, 0, 0, 0};
                    const int5 r1 = {(p * 2 + 1) << 6, slot, 0, 0, 0};
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(ka), 0, sel.lanes_a);
                    v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b(r0, in_rows), 0, sel.lanes_a);
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(kb), 0, sel.lanes_b);
                    v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b(r1, in_rows), 0, sel.lanes_b);
                }
            }
        }
    }
}
