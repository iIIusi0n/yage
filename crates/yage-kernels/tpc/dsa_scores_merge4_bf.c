// 16-bit sparse VLM top-K merge of 1..8 pages squeezed by dsa_scores_sqz_bf.c. Up to 128 new pairs are cached in
// k_vlm + p_vlm (64 KiB VLM) so buf_p is read once, in parallel with buf_k.
// Tensors (TPC order): buf_k, buf_p i32 [L_page/2, Tc, G] and buf_meta i32 [3, Tc, G] (zero-copy LogicalConcat);
// seqs i32 [1+P, 1]; in_keys, in_rows i32 [K, Tc]; in_thr i32 [Tc]; out_a i32 [K, Tc]; out_b i32 [K, Tc], or [Tc]
// when is_last; out_thr i32 [Tc]. Scalars: first_page_idx, is_last, t0. Index space: [Tc].
#include "dsa_vlm.h"
#include "seqs.h"

#define MAX_GROUP 8
#define K_VLM_CAP 160
#define P_VLM_CAP 96

__local__ ushort128 k_vlm[K_VLM_CAP];   // 40 KiB: up to 20,480 keys
__local__ ushort128 p_vlm[P_VLM_CAP];   // 24 KiB: up to 12,288 positions (cached in VLM on common sparse path!)

static inline ushort128 load_pairs(tensor tns, int page_j, int base, int lin)
{
    const int64 v = v_i32_ld_tnsr_b((int5){lin & 8191, base + (lin >> 13), page_j, 0, 0}, tns);
    return *((ushort128*)&v);
}

static inline int64 emit_quad_u16(ushort128 k16_0, ushort128 p16_0, ushort128 k16_1, ushort128 p16_1, int page_row,
                                  yage_topk_meta meta, int64 ties_before, yage_tie_ctx tie_ctx, yage_unint2_ctx u2,
                                  int5 first_out, tensor out_a, tensor out_b, int is_last)
{
    const uint64 ku_a = *((uint64*)&k16_0), ku_b = *((uint64*)&k16_1);
    const uint64 ku0 = v_u32_mov_dual_group_all_b(ku_a, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const uint64 ku1 = v_u32_mov_dual_group_all_b(ku_a, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
    const uint64 ku2 = v_u32_mov_dual_group_all_b(ku_b, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const uint64 ku3 = v_u32_mov_dual_group_all_b(ku_b, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
    const uint64 ks0 = v_u32_shuffle_b(ku0, u2.mask, 0, ku0);
    const uint64 ks1 = v_u32_shuffle_b(ku1, u2.mask, 0, ku1);
    const uint64 ks2 = v_u32_shuffle_b(ku2, u2.mask, 0, ku2);
    const uint64 ks3 = v_u32_shuffle_b(ku3, u2.mask, 0, ku3);
    const uint64 k0 = v_u32_shr_vb(ks0, 16u, 0, ks0 & 0x0000ffffu, u2.p_odd);
    const uint64 k1 = v_u32_shr_vb(ks1, 16u, 0, ks1 & 0x0000ffffu, u2.p_odd);
    const uint64 k2 = v_u32_shr_vb(ks2, 16u, 0, ks2 & 0x0000ffffu, u2.p_odd);
    const uint64 k3 = v_u32_shr_vb(ks3, 16u, 0, ks3 & 0x0000ffffu, u2.p_odd);
    const yage_tie_quad sel = yage_tie_select_quad(k0, k1, k2, k3, meta, ties_before, tie_ctx);

    const uint64 pu_a = *((uint64*)&p16_0), pu_b = *((uint64*)&p16_1);
    const uint64 pu0 = v_u32_mov_dual_group_all_b(pu_a, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const uint64 pu1 = v_u32_mov_dual_group_all_b(pu_a, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
    const uint64 pu2 = v_u32_mov_dual_group_all_b(pu_b, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const uint64 pu3 = v_u32_mov_dual_group_all_b(pu_b, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
    const uint64 ps0 = v_u32_shuffle_b(pu0, u2.mask, 0, pu0);
    const uint64 ps1 = v_u32_shuffle_b(pu1, u2.mask, 0, pu1);
    const uint64 ps2 = v_u32_shuffle_b(pu2, u2.mask, 0, pu2);
    const uint64 ps3 = v_u32_shuffle_b(pu3, u2.mask, 0, pu3);
    const int64 r0 = as_int64(v_u32_shr_vb(ps0, 16u, 0, ps0 & 0x0000ffffu, u2.p_odd)) + page_row;
    const int64 r1 = as_int64(v_u32_shr_vb(ps1, 16u, 0, ps1 & 0x0000ffffu, u2.p_odd)) + page_row;
    const int64 r2 = as_int64(v_u32_shr_vb(ps2, 16u, 0, ps2 & 0x0000ffffu, u2.p_odd)) + page_row;
    const int64 r3 = as_int64(v_u32_shr_vb(ps3, 16u, 0, ps3 & 0x0000ffffu, u2.p_odd)) + page_row;
    if (is_last) {
        v_i32_st_tnsr_sqz(first_out, out_a, 0, r0, 0, sel.lanes0);
        v_i32_st_tnsr_sqz(first_out, out_a, 0, r1, 0, sel.lanes1);
        v_i32_st_tnsr_sqz(first_out, out_a, 0, r2, 0, sel.lanes2);
        v_i32_st_tnsr_sqz(first_out, out_a, 0, r3, 0, sel.lanes3);
    } else {
        v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k0), 0, sel.lanes0);
        v_i32_st_tnsr_sqz(first_out, out_b, 1, r0, 0, sel.lanes0);
        v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k1), 0, sel.lanes1);
        v_i32_st_tnsr_sqz(first_out, out_b, 1, r1, 0, sel.lanes1);
        v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k2), 0, sel.lanes2);
        v_i32_st_tnsr_sqz(first_out, out_b, 1, r2, 0, sel.lanes2);
        v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k3), 0, sel.lanes3);
        v_i32_st_tnsr_sqz(first_out, out_b, 1, r3, 0, sel.lanes3);
    }
    return sel.ties_before;
}

static inline int64 emit_running_k(int k_pairs, int t, tensor in_rows, yage_topk_meta meta, yage_tie_ctx tie_ctx,
                                   int5 first_out, tensor out_a, tensor out_b, int is_last)
{
    int64 ties_before = 0;
    int p = 0;
    for (; p + 1 < k_pairs; p += 2) {
        const uint64 pk0 = *((uint64*)&k_vlm[p]);
        const uint64 pk1 = *((uint64*)&k_vlm[p + 1]);
        const uint64 k0 = pk0 & 0x0000ffffu, k1 = pk0 >> 16;
        const uint64 k2 = pk1 & 0x0000ffffu, k3 = pk1 >> 16;
        const yage_tie_quad sel = yage_tie_select_quad(k0, k1, k2, k3, meta, ties_before, tie_ctx);
        ties_before = sel.ties_before;
        const int col = (p * 2) << 6;
        if (is_last) {
            v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b((int5){col, t, 0, 0, 0}, in_rows), 0, sel.lanes0);
            v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b((int5){col + 64, t, 0, 0, 0}, in_rows), 0, sel.lanes1);
            v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b((int5){col + 128, t, 0, 0, 0}, in_rows), 0, sel.lanes2);
            v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b((int5){col + 192, t, 0, 0, 0}, in_rows), 0, sel.lanes3);
        } else {
            v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k0), 0, sel.lanes0);
            v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b((int5){col, t, 0, 0, 0}, in_rows), 0, sel.lanes0);
            v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k1), 0, sel.lanes1);
            v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b((int5){col + 64, t, 0, 0, 0}, in_rows), 0, sel.lanes1);
            v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k2), 0, sel.lanes2);
            v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b((int5){col + 128, t, 0, 0, 0}, in_rows), 0, sel.lanes2);
            v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(k3), 0, sel.lanes3);
            v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b((int5){col + 192, t, 0, 0, 0}, in_rows), 0, sel.lanes3);
        }
    }
    for (; p < k_pairs; ++p) {
        const uint64 pk = *((uint64*)&k_vlm[p]);
        const uint64 ka = pk & 0x0000ffffu;
        const uint64 kb = pk >> 16;
        const yage_tie_pair sel = yage_tie_select_pair(ka, kb, meta, ties_before, tie_ctx);
        ties_before = sel.ties_before;
        const int5 r0 = {(p * 2) << 6, t, 0, 0, 0};
        const int5 r1 = {(p * 2 + 1) << 6, t, 0, 0, 0};
        if (is_last) {
            v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b(r0, in_rows), 0, sel.lanes_a);
            v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b(r1, in_rows), 0, sel.lanes_b);
        } else {
            v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(ka), 0, sel.lanes_a);
            v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b(r0, in_rows), 0, sel.lanes_a);
            v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(kb), 0, sel.lanes_b);
            v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b(r1, in_rows), 0, sel.lanes_b);
        }
    }
    return ties_before;
}

static inline int64 emit_pair_u16(ushort128 k16, ushort128 p16, int page_row, yage_topk_meta meta, int64 ties_before,
                                  yage_tie_ctx tie_ctx, yage_unint2_ctx u2, int5 first_out, tensor out_a,
                                  tensor out_b, int is_last)
{
    const uint64 ku = *((uint64*)&k16);
    const uint64 ku0 = v_u32_mov_dual_group_all_b(ku, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const uint64 ku1 = v_u32_mov_dual_group_all_b(ku, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
    const uint64 ks0 = v_u32_shuffle_b(ku0, u2.mask, 0, ku0);
    const uint64 ks1 = v_u32_shuffle_b(ku1, u2.mask, 0, ku1);
    const uint64 ka = v_u32_shr_vb(ks0, 16u, 0, ks0 & 0x0000ffffu, u2.p_odd);
    const uint64 kb = v_u32_shr_vb(ks1, 16u, 0, ks1 & 0x0000ffffu, u2.p_odd);
    const yage_tie_pair sel = yage_tie_select_pair(ka, kb, meta, ties_before, tie_ctx);

    const uint64 pu = *((uint64*)&p16);
    const uint64 pu0 = v_u32_mov_dual_group_all_b(pu, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const uint64 pu1 = v_u32_mov_dual_group_all_b(pu, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
    const uint64 ps0 = v_u32_shuffle_b(pu0, u2.mask, 0, pu0);
    const uint64 ps1 = v_u32_shuffle_b(pu1, u2.mask, 0, pu1);
    const int64 row_a = as_int64(v_u32_shr_vb(ps0, 16u, 0, ps0 & 0x0000ffffu, u2.p_odd)) + page_row;
    const int64 row_b = as_int64(v_u32_shr_vb(ps1, 16u, 0, ps1 & 0x0000ffffu, u2.p_odd)) + page_row;
    if (is_last) {
        v_i32_st_tnsr_sqz(first_out, out_a, 0, row_a, 0, sel.lanes_a);
        v_i32_st_tnsr_sqz(first_out, out_a, 0, row_b, 0, sel.lanes_b);
    } else {
        v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(ka), 0, sel.lanes_a);
        v_i32_st_tnsr_sqz(first_out, out_b, 1, row_a, 0, sel.lanes_a);
        v_i32_st_tnsr_sqz(first_out, out_a, 0, as_int64(kb), 0, sel.lanes_b);
        v_i32_st_tnsr_sqz(first_out, out_b, 1, row_b, 0, sel.lanes_b);
    }
    return sel.ties_before;
}

void main(tensor buf_k, tensor buf_p, tensor buf_meta, tensor seqs, tensor in_keys, tensor in_rows, tensor in_thr,
          tensor out_a, tensor out_b, tensor out_thr, int first_page_idx, int is_last, int t0)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int group_len = get_dim_size(buf_k, 2);
    const int top_k = get_dim_size(out_a, 0);
    const int k_vecs = top_k >> 6;
    const int k_pairs = k_vecs >> 1;
    const int5 pc0 = {0, 0, 0, 0, 0};
    const int base_pos = s_i32_ld_g((__global__ int*)gen_addr(pc0, seqs));
    int pr_arr[MAX_GROUP];
    for (int j = 0; j < group_len; ++j) {
        pr_arr[j] = yage_page_row(seqs, 0, first_page_idx + j);
    }
    const uint64 lane_id = read_lane_id_4b_b();
    const yage_tie_ctx tie_ctx = yage_tie_init();
    const yage_unint2_ctx u2 = yage_unint2_init();
    const bool256 every = v_u8_cmp_eq_b((uchar256)0, (unsigned char)0, 0, (bool256){0});

    const int5 first_out = {0, start[0], 0, 0, 0};
    reset_sqz_cntr(0, 0);
    if (!is_last) {
        reset_sqz_cntr(1, 0);
    }

    int b_arr[MAX_GROUP];
    int s_arr[MAX_GROUP];
    int v_arr[MAX_GROUP];

    for (int t = start[0]; t < end[0]; ++t) {
        const int length = base_pos + t0 + t + 1;
        const int5 tc = {t, 0, 0, 0, 0};

        if (length <= top_k) {
            if (is_last) {
                const int page_row = yage_page_row(seqs, 0, 0);
                for (int v = 0; v < k_vecs; ++v) {
                    const int64 pos = as_int64(lane_id) + (v << 6);
                    const int64 row = v_i32_sel_less_i32_b(pos, length, pos + page_row, -1);
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, row, 0, every);
                }
                s_i32_st_tnsr_s(tc, out_b, length);
            } else {
                const int64 zero = 0;
                const int64 neg1 = -1;
                for (int v = 0; v < k_vecs; ++v) {
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, zero, 0, every);
                    v_i32_st_tnsr_sqz(first_out, out_b, 1, neg1, 0, every);
                }
            }
            s_i32_st_tnsr_s(tc, out_thr, 0);
            continue;
        }

        // All three metadata loads of a page are unconditional, so the scalar HBM loads overlap.
        int total_vecs = 0;
        for (int j = 0; j < group_len; ++j) {
            const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){0, t, j, 0, 0}, buf_meta));
            const int s = s_i32_ld_g((__global__ int*)gen_addr((int5){1, t, j, 0, 0}, buf_meta));
            const int n = s_i32_ld_g((__global__ int*)gen_addr((int5){2, t, j, 0, 0}, buf_meta));
            const int vecs = (n + 63) >> 6;
            b_arr[j] = b;
            s_arr[j] = s;
            v_arr[j] = vecs;
            total_vecs += vecs;
        }

        if (total_vecs == 0) {
            if (is_last) {
                for (int v = 0; v < k_vecs; ++v) {
                    const int5 ic = {v << 6, t, 0, 0, 0};
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b(ic, in_rows), 0, every);
                }
                s_i32_st_tnsr_s(tc, out_b, top_k);
                s_i32_st_tnsr_s(tc, out_thr, 0);
            } else {
                for (int v = 0; v < k_vecs; ++v) {
                    const int5 ic = {v << 6, t, 0, 0, 0};
                    v_i32_st_tnsr_sqz(first_out, out_a, 0, v_i32_ld_tnsr_b(ic, in_keys), 0, every);
                    v_i32_st_tnsr_sqz(first_out, out_b, 1, v_i32_ld_tnsr_b(ic, in_rows), 0, every);
                }
                const int thr = s_i32_ld_g((__global__ int*)gen_addr(tc, in_thr));
                s_i32_st_tnsr_s(tc, out_thr, thr);
            }
            continue;
        }

        for (int p = 0; p < k_pairs; ++p) {
            const uint64 ka = as_uint64(v_i32_ld_tnsr_b((int5){(p * 2) << 6, t, 0, 0, 0}, in_keys));
            const uint64 kb = as_uint64(v_i32_ld_tnsr_b((int5){(p * 2 + 1) << 6, t, 0, 0, 0}, in_keys));
            const uint64 pk = ka | (kb << 16);
            k_vlm[p] = *((ushort128*)&pk);
        }

        if (total_vecs <= P_VLM_CAP) {
            int dst_k = k_pairs;
            int dst_p = 0;
            for (int j = 0; j < group_len; ++j) {
                const int vecs = v_arr[j];
                const int bj = b_arr[j];
                const int sj = s_arr[j];
                for (int p = 0; p < vecs; ++p) {
                    const int off = sj + (p << 6);
                    k_vlm[dst_k++] = load_pairs(buf_k, j, bj, off);
                    p_vlm[dst_p++] = load_pairs(buf_p, j, bj, off);
                }
            }

            const yage_topk_meta meta = yage_vlm_topk16_meta(k_vlm, k_pairs + total_vecs, top_k);
            v_i32_st_tnsr_partial(tc, out_thr, as_int64(meta.threshold), 0, 0);

            int64 ties_before = emit_running_k(k_pairs, t, in_rows, meta, tie_ctx, first_out, out_a, out_b, is_last);
            int src_k = k_pairs;
            int src_p = 0;
            for (int j = 0; j < group_len; ++j) {
                const int vecs = v_arr[j];
                const int pr = pr_arr[j];
                int p = 0;
                for (; p + 1 < vecs; p += 2) {
                    ties_before = emit_quad_u16(k_vlm[src_k], p_vlm[src_p], k_vlm[src_k + 1], p_vlm[src_p + 1], pr,
                                                meta, ties_before, tie_ctx, u2, first_out, out_a, out_b, is_last);
                    src_k += 2;
                    src_p += 2;
                }
                for (; p < vecs; ++p) {
                    ties_before = emit_pair_u16(k_vlm[src_k++], p_vlm[src_p++], pr, meta, ties_before, tie_ctx, u2,
                                                first_out, out_a, out_b, is_last);
                }
            }
        } else if (k_pairs + total_vecs <= K_VLM_CAP) {
            int dst_k = k_pairs;
            for (int j = 0; j < group_len; ++j) {
                const int vecs = v_arr[j];
                const int bj = b_arr[j];
                const int sj = s_arr[j];
                for (int p = 0; p < vecs; ++p) {
                    k_vlm[dst_k++] = load_pairs(buf_k, j, bj, sj + (p << 6));
                }
            }

            const yage_topk_meta meta = yage_vlm_topk16_meta(k_vlm, k_pairs + total_vecs, top_k);
            v_i32_st_tnsr_partial(tc, out_thr, as_int64(meta.threshold), 0, 0);

            int64 ties_before = emit_running_k(k_pairs, t, in_rows, meta, tie_ctx, first_out, out_a, out_b, is_last);
            int src_k = k_pairs;
            for (int j = 0; j < group_len; ++j) {
                const int vecs = v_arr[j];
                const int bj = b_arr[j];
                const int sj = s_arr[j];
                const int pr = pr_arr[j];
                int p = 0;
                for (; p + 1 < vecs; p += 2) {
                    const ushort128 p16_0 = load_pairs(buf_p, j, bj, sj + (p << 6));
                    const ushort128 p16_1 = load_pairs(buf_p, j, bj, sj + ((p + 1) << 6));
                    ties_before = emit_quad_u16(k_vlm[src_k], p16_0, k_vlm[src_k + 1], p16_1, pr, meta, ties_before,
                                                tie_ctx, u2, first_out, out_a, out_b, is_last);
                    src_k += 2;
                }
                for (; p < vecs; ++p) {
                    const ushort128 p16 = load_pairs(buf_p, j, bj, sj + (p << 6));
                    ties_before = emit_pair_u16(k_vlm[src_k++], p16, pr, meta, ties_before, tie_ctx, u2, first_out,
                                                out_a, out_b, is_last);
                }
            }
        } else {
            const uchar256 own = yage_lane_own();
            ushort128 thresh = 0;
            int64 above = 0;
            for (int bit = 15; bit >= 0; --bit) {
                const ushort128 cand = thresh | (unsigned short)(1u << bit);
                short128 c = 0;
                for (int p = 0; p < k_pairs; ++p) {
                    c = v_i16_add_vb(c, (short)1, 0, c, v_u16_cmp_geq_b(k_vlm[p], cand));
                }
                for (int j = 0; j < group_len; ++j) {
                    const int vecs = v_arr[j];
                    const int bj = b_arr[j];
                    const int sj = s_arr[j];
                    for (int p = 0; p < vecs; ++p) {
                        const ushort128 k = load_pairs(buf_k, j, bj, sj + (p << 6));
                        c = v_i16_add_vb(c, (short)1, 0, c, v_u16_cmp_geq_b(k, cand));
                    }
                }
                const int64 cnt = yage_sum_short128_i32(c, own);
                above = v_i32_sel_less_i32_b(cnt, top_k, cnt, above);
                const int64 t32 = v_i32_sel_geq_i32_b(cnt, top_k, *((int64*)&cand), *((int64*)&thresh));
                thresh = *((ushort128*)&t32);
            }
            yage_topk_meta meta;
            meta.threshold = *((uint64*)&thresh) & 0x0000ffffu;
            meta.quota = (int64)top_k - above;
            v_i32_st_tnsr_partial(tc, out_thr, as_int64(meta.threshold), 0, 0);

            int64 ties_before = emit_running_k(k_pairs, t, in_rows, meta, tie_ctx, first_out, out_a, out_b, is_last);
            for (int j = 0; j < group_len; ++j) {
                const int vecs = v_arr[j];
                const int bj = b_arr[j];
                const int sj = s_arr[j];
                const int pr = pr_arr[j];
                int p = 0;
                for (; p + 1 < vecs; p += 2) {
                    const int off0 = sj + (p << 6), off1 = sj + ((p + 1) << 6);
                    ties_before = emit_quad_u16(load_pairs(buf_k, j, bj, off0), load_pairs(buf_p, j, bj, off0),
                                                load_pairs(buf_k, j, bj, off1), load_pairs(buf_p, j, bj, off1), pr,
                                                meta, ties_before, tie_ctx, u2, first_out, out_a, out_b, is_last);
                }
                for (; p < vecs; ++p) {
                    const int off = sj + (p << 6);
                    ties_before = emit_pair_u16(load_pairs(buf_k, j, bj, off), load_pairs(buf_p, j, bj, off), pr, meta,
                                                ties_before, tie_ctx, u2, first_out, out_a, out_b, is_last);
                }
            }
        }
        if (is_last) {
            s_i32_st_tnsr_s(tc, out_b, top_k);
        }
    }
}
