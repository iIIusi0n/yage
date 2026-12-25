// Prefill DSA page 0 top-K from the SRAM-reduced 16-bit order keys, with a 16-bit-only VLM top-K.
// Tensors (TPC order): scores_ok bf16 [L_page, Tc] (raw 16-bit order keys); seqs i32 [1+P, 1]; run_keys, run_rows
// i32 [K, Tc]; out_thr i32 [Tc]. Scalar: t0. Index space: [Tc].
#include "dsa_vlm.h"
#include "seqs.h"

__local__ ushort128 k_vlm[128];

void main(tensor scores_ok, tensor seqs, tensor run_keys, tensor run_rows, tensor out_thr, int t0)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int l_page = get_dim_size(scores_ok, 0);
    const int top_k = get_dim_size(run_keys, 0);
    const int k_vecs = top_k >> 6;
    const int5 pc0 = {0, 0, 0, 0, 0};
    const int base_pos = s_i32_ld_g((__global__ int*)gen_addr(pc0, seqs));
    const int page_row = yage_page_row(seqs, 0, 0);
    const uint64 lane_id = read_lane_id_4b_b();
    const ushort128 lane_2b = read_lane_id_2b_b();
    const yage_tie_ctx tie_ctx = yage_tie_init();
    const yage_unint2_ctx u2 = yage_unint2_init();
    const bool256 every = v_u8_cmp_eq_b((uchar256)0, (unsigned char)0, 0, (bool256){0});

    const int5 first_out = {0, start[0], 0, 0, 0};
    reset_sqz_cntr(0, 0);
    reset_sqz_cntr(1, 0);

    for (int t = start[0]; t < end[0]; ++t) {
        const int length = base_pos + t0 + t + 1;
        const int5 tc = {t, 0, 0, 0, 0};
        if (length <= top_k) {
            const int64 zero = 0;
            const int64 neg1 = -1;
            for (int v = 0; v < k_vecs; ++v) {
                v_i32_st_tnsr_sqz(first_out, run_keys, 0, zero, 0, every);
                v_i32_st_tnsr_sqz(first_out, run_rows, 1, neg1, 0, every);
            }
            s_i32_st_tnsr_s(tc, out_thr, 0);
            continue;
        }

        int len_in_page = length;
        if (len_in_page > l_page) {
            len_in_page = l_page;
        }
        const int pairs = (len_in_page + 127) >> 7;
        if (len_in_page == l_page) {
            #pragma unroll 4
            for (int p = 0; p < 128; ++p) {
                const bfloat128 raw = v_bf16_ld_tnsr_b((int5){p << 7, t, 0, 0, 0}, scores_ok, SW_L0CS);
                k_vlm[p] = yage_order_key_bf16(raw);
            }
        } else {
            for (int p = 0; p < pairs; ++p) {
                const int off = p << 7;
                const bfloat128 raw_b = v_bf16_ld_tnsr_b((int5){off, t, 0, 0, 0}, scores_ok, SW_L0CS);
                const ushort128 raw = yage_order_key_bf16(raw_b);
                k_vlm[p] = v_u16_sel_less_u16_b(lane_2b + (unsigned short)off, (unsigned short)len_in_page, raw,
                                                (unsigned short)0u);
            }
        }

        const yage_topk_meta meta = yage_vlm_topk16_meta(k_vlm, pairs, top_k);
        v_i32_st_tnsr_partial(tc, out_thr, as_int64(meta.threshold), 0, 0);

        int64 ties_before = 0;
        int p = 0;
        for (; p + 1 < pairs; p += 2) {
            const uint64 ua = *((uint64*)&k_vlm[p]);
            const uint64 ub = *((uint64*)&k_vlm[p + 1]);
            const uint64 v0 = v_u32_mov_dual_group_all_b(ua, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
            const uint64 v1 = v_u32_mov_dual_group_all_b(ua, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
            const uint64 v2 = v_u32_mov_dual_group_all_b(ub, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
            const uint64 v3 = v_u32_mov_dual_group_all_b(ub, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
            const uint64 s0 = v_u32_shuffle_b(v0, u2.mask, 0, v0);
            const uint64 s1 = v_u32_shuffle_b(v1, u2.mask, 0, v1);
            const uint64 s2 = v_u32_shuffle_b(v2, u2.mask, 0, v2);
            const uint64 s3 = v_u32_shuffle_b(v3, u2.mask, 0, v3);
            const uint64 k0 = v_u32_shr_vb(s0, 16u, 0, s0 & 0x0000ffffu, u2.p_odd);
            const uint64 k1 = v_u32_shr_vb(s1, 16u, 0, s1 & 0x0000ffffu, u2.p_odd);
            const uint64 k2 = v_u32_shr_vb(s2, 16u, 0, s2 & 0x0000ffffu, u2.p_odd);
            const uint64 k3 = v_u32_shr_vb(s3, 16u, 0, s3 & 0x0000ffffu, u2.p_odd);
            const yage_tie_quad sel = yage_tie_select_quad(k0, k1, k2, k3, meta, ties_before, tie_ctx);
            ties_before = sel.ties_before;
            const int base_row = (p << 7) + page_row;
            v_i32_st_tnsr_sqz(first_out, run_keys, 0, as_int64(k0), 0, sel.lanes0);
            v_i32_st_tnsr_sqz(first_out, run_rows, 1, as_int64(lane_id) + base_row, 0, sel.lanes0);
            v_i32_st_tnsr_sqz(first_out, run_keys, 0, as_int64(k1), 0, sel.lanes1);
            v_i32_st_tnsr_sqz(first_out, run_rows, 1, as_int64(lane_id) + (base_row + 64), 0, sel.lanes1);
            v_i32_st_tnsr_sqz(first_out, run_keys, 0, as_int64(k2), 0, sel.lanes2);
            v_i32_st_tnsr_sqz(first_out, run_rows, 1, as_int64(lane_id) + (base_row + 128), 0, sel.lanes2);
            v_i32_st_tnsr_sqz(first_out, run_keys, 0, as_int64(k3), 0, sel.lanes3);
            v_i32_st_tnsr_sqz(first_out, run_rows, 1, as_int64(lane_id) + (base_row + 192), 0, sel.lanes3);
        }
        for (; p < pairs; ++p) {
            // Unpack the linear ushort128 (lanes 0..127) into ka (0..63) and kb (64..127).
            const uint64 u = *((uint64*)&k_vlm[p]);
            const uint64 u0 = v_u32_mov_dual_group_all_b(u, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
            const uint64 u1 = v_u32_mov_dual_group_all_b(u, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
            const uint64 s0 = v_u32_shuffle_b(u0, u2.mask, 0, u0);
            const uint64 s1 = v_u32_shuffle_b(u1, u2.mask, 0, u1);
            const uint64 ka = v_u32_shr_vb(s0, 16u, 0, s0 & 0x0000ffffu, u2.p_odd);
            const uint64 kb = v_u32_shr_vb(s1, 16u, 0, s1 & 0x0000ffffu, u2.p_odd);
            const yage_tie_pair sel = yage_tie_select_pair(ka, kb, meta, ties_before, tie_ctx);
            ties_before = sel.ties_before;
            const int off = p << 7;
            const int64 row_a = as_int64(lane_id) + (off + page_row);
            const int64 row_b = as_int64(lane_id) + (off + 64 + page_row);
            v_i32_st_tnsr_sqz(first_out, run_keys, 0, as_int64(ka), 0, sel.lanes_a);
            v_i32_st_tnsr_sqz(first_out, run_rows, 1, row_a, 0, sel.lanes_a);
            v_i32_st_tnsr_sqz(first_out, run_keys, 0, as_int64(kb), 0, sel.lanes_b);
            v_i32_st_tnsr_sqz(first_out, run_rows, 1, row_b, 0, sel.lanes_b);
        }
    }
}
