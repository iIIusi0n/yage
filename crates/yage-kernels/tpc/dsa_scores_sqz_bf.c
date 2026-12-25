// Streaming threshold filter over the SRAM-reduced 16-bit order keys, squeezed in pairs: ST_TNSR_SQZ always squeezes
// at 4-byte granularity (bit 4*i of bool256), so a pair of adjacent keys (2i, 2i+1) is kept when either exceeds
// thr_v, with a non-passing half zeroed (0u is the merge kernel's sentinel). The squeeze counters are reset once
// before the token loop and each token is padded to 64 pairs (256 B), so every stream drains and starts aligned.
// Tensors (TPC order): scores_ok bf16 [L_page, Tc] (raw 16-bit order keys); seqs i32 [1+P, 1]; in_thr i32 [Tc];
// cand_k, cand_p i32 [L_page/2, Tc] (packed pairs of 16-bit keys / pos_in_page); cand_meta i32 [3, Tc] (tpc_base,
// start_off_pairs (64-aligned), n_pairs). Scalars: page_idx, t0. Index space: [Tc].
#include "dsa_vlm.h"
#include "seqs.h"

void main(tensor scores_ok, tensor seqs, tensor in_thr, tensor cand_k, tensor cand_p, tensor cand_meta, int page_idx,
          int t0)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int l_page = get_dim_size(scores_ok, 0);
    const int total_chunks = l_page >> 7;
    const int first_pos = page_idx << 14;
    const int5 pc0 = {0, 0, 0, 0, 0};
    const int base_pos = s_i32_ld_g((__global__ int*)gen_addr(pc0, seqs));
    const uint64 lane_id = read_lane_id_4b_b();
    const ushort128 lane_2b = read_lane_id_2b_b();
    const int64 zero = 0;

    if (first_pos >= base_pos + t0 + end[0]) {
        for (int t = start[0]; t < end[0]; ++t) {
            s_i32_st_tnsr_s((int5){0, t, 0, 0, 0}, cand_meta, start[0]);
            s_i32_st_tnsr_s((int5){1, t, 0, 0, 0}, cand_meta, 0);
            s_i32_st_tnsr_s((int5){2, t, 0, 0, 0}, cand_meta, 0);
        }
        return;
    }

    const int5 first_out = {0, start[0], 0, 0, 0};
    reset_sqz_cntr(0, 0);
    reset_sqz_cntr(1, 0);
    int64 running_off = 0;

    for (int t = start[0]; t < end[0]; ++t) {
        const int length = base_pos + t0 + t + 1;
        const int5 tc = {t, 0, 0, 0, 0};
        const int5 m0 = {0, t, 0, 0, 0};
        const int5 m1 = {1, t, 0, 0, 0};
        const int5 m2 = {2, t, 0, 0, 0};
        s_i32_st_tnsr_s(m0, cand_meta, start[0]);
        v_i32_st_tnsr_partial(m1, cand_meta, running_off, 0, 0);

        if (first_pos >= length) {
            s_i32_st_tnsr_s(m2, cand_meta, 0);
            continue;
        }

        int len_in_page = length - first_pos;
        if (len_in_page > l_page) {
            len_in_page = l_page;
        }
        const unsigned short thr_u = (unsigned short)s_i32_ld_g((__global__ int*)gen_addr(tc, in_thr));
        const ushort128 thr_v = (ushort128)thr_u;
        int64 cnt0 = 0;
        int64 cnt1 = 0;

        if (len_in_page == l_page && thr_u >= 0x8000u) {
            // Fast path: raw BF16 bits compared as signed i16 against (thr_u & 0x7fff). Every passing lane has sign
            // bit 0, so its bit-exact 16-bit order key is (raw_u | 0x8000); non-passing lanes mask to sentinel 0u.
            const short128 thr_pos = (short128)(short)(thr_u & 0x7fffu);
            #pragma unroll 4
            for (int c = 0; c < total_chunks; ++c) {
                const int off = c << 7;
                const bfloat128 raw = v_bf16_ld_tnsr_b((int5){off, t, 0, 0, 0}, scores_ok, SW_L0CS);
                const short128 keep = v_i16_sel_grt_i16_b(*((short128*)&raw), thr_pos, (short)-1, (short)0);
                const ushort128 key_m = (*((ushort128*)&raw) | (unsigned short)0x8000u) & *((ushort128*)&keep);
                const int64 kp32 = v_i32_sel_neq_u32_b(*((uint64*)&keep), 0u, -1, 0);
                if (c & 1) {
                    cnt1 -= kp32;
                } else {
                    cnt0 -= kp32;
                }
                const bool256 bp = v_u8_cmp_neq_b(*((uchar256*)&kp32), (unsigned char)0, 0, (bool256){0});
                const ushort128 pos = lane_2b + (unsigned short)off;
                v_i32_st_tnsr_sqz(first_out, cand_k, 0, *((int64*)&key_m), 0, bp);
                v_i32_st_tnsr_sqz(first_out, cand_p, 1, *((int64*)&pos), 0, bp);
            }
        } else if (len_in_page == l_page) {
            #pragma unroll 4
            for (int c = 0; c < total_chunks; ++c) {
                const int off = c << 7;
                const bfloat128 raw = v_bf16_ld_tnsr_b((int5){off, t, 0, 0, 0}, scores_ok, SW_L0CS);
                const ushort128 key = yage_order_key_bf16(raw);
                const short128 keep = v_i16_sel_grt_u16_b(key, thr_v, (short)-1, (short)0);
                const ushort128 key_m = key & *((ushort128*)&keep);
                const int64 kp32 = v_i32_sel_neq_u32_b(*((uint64*)&keep), 0u, -1, 0);
                if (c & 1) {
                    cnt1 -= kp32;
                } else {
                    cnt0 -= kp32;
                }
                const bool256 bp = v_u8_cmp_neq_b(*((uchar256*)&kp32), (unsigned char)0, 0, (bool256){0});
                const ushort128 pos = lane_2b + (unsigned short)off;
                v_i32_st_tnsr_sqz(first_out, cand_k, 0, *((int64*)&key_m), 0, bp);
                v_i32_st_tnsr_sqz(first_out, cand_p, 1, *((int64*)&pos), 0, bp);
            }
        } else {
            const int chunks = (len_in_page + 127) >> 7;
            for (int c = 0; c < chunks; ++c) {
                const int off = c << 7;
                const bfloat128 raw_b = v_bf16_ld_tnsr_b((int5){off, t, 0, 0, 0}, scores_ok, SW_L0CS);
                const ushort128 key = v_u16_sel_less_u16_b(lane_2b + (unsigned short)off, (unsigned short)len_in_page,
                                                           yage_order_key_bf16(raw_b), (unsigned short)0u);
                const short128 keep = v_i16_sel_grt_u16_b(key, thr_v, (short)-1, (short)0);
                const ushort128 key_m = key & *((ushort128*)&keep);
                const int64 kp32 = v_i32_sel_neq_u32_b(*((uint64*)&keep), 0u, -1, 0);
                cnt0 -= kp32;
                const bool256 bp = v_u8_cmp_neq_b(*((uchar256*)&kp32), (unsigned char)0, 0, (bool256){0});
                const ushort128 pos = lane_2b + (unsigned short)off;
                v_i32_st_tnsr_sqz(first_out, cand_k, 0, *((int64*)&key_m), 0, bp);
                v_i32_st_tnsr_sqz(first_out, cand_p, 1, *((int64*)&pos), 0, bp);
            }
        }

        const int64 n_pairs = v_convert_f32_to_i32_b(yage_lane_sum(v_convert_i32_to_f32_b(cnt0 + cnt1, 0)), SW_RZ);
        // Pad to the 64-pair boundary (see the top).
        const int64 rem = (64 - (n_pairs & 63)) & 63;
        const int64 pad32 = v_i32_sel_less_u32_b(lane_id, as_uint64(rem), -1, 0);
        const bool256 pad_p = v_u8_cmp_neq_b(*((uchar256*)&pad32), (unsigned char)0, 0, (bool256){0});
        v_i32_st_tnsr_sqz(first_out, cand_k, 0, zero, 0, pad_p);
        v_i32_st_tnsr_sqz(first_out, cand_p, 1, zero, 0, pad_p);
        v_i32_st_tnsr_partial(m2, cand_meta, n_pairs, 0, 0);
        running_off += n_pairs + rem;
    }
}
