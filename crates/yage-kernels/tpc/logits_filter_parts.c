// Pass 2 of on-device logits filtering: for each sampled row (params[0, r] = inv_temp_log2 > 0), scans vocabulary
// vectors strided across `parts` TPCs to (1) sum tail probabilities exp((x - max) / T) for non-masked tokens below
// floor_logit = max - floor_delta, and (2) squeeze (id, logit) pairs for head tokens >= floor_logit.
// Per-lane hit cap (PART_MAX_PER_LANE = 32 -> PART_CAP = 2048) makes buffer overflow mathematically impossible; if
// any lane exceeds the cap, part_meta[0] records -1 so the merge marks the row for host fallback.
// Greedy rows (inv_temp_log2 <= 0) skip immediately with zero HBM traffic.
// Tensors (TPC order): logits f32 [V, R]; row_max f32 [R]; params f32 [4, R] (inv_temp_log2, floor_delta,
// masked_id_bits, reserved); part_ids i32 [2048, parts*R]; part_logits f32 [2048, parts*R];
// part_meta i32 [4, parts*R] (count_or_neg1, tail_sum_bits, tpc_base_slot, start_off_elems).
// Scalar: parts. Index space: [parts * R].
#include "dsa_vlm.h"

#define PART_MAX_PER_LANE 32

// 4-way interleaved 2^x for non-positive inputs (same 1-ulp polynomial as smqa_attend.c; x <= -127 flushes to 0).
#define EXP2_NONPOS4(X0, X1, X2, X3, Y0, Y1, Y2, Y3)                                                                   \
    do {                                                                                                               \
        const float magic_ = 12582912.0f;                                                                              \
        const float64 c0_ = v_f32_max_b((X0), -127.0f);                                                                \
        const float64 c1_ = v_f32_max_b((X1), -127.0f);                                                                \
        const float64 c2_ = v_f32_max_b((X2), -127.0f);                                                                \
        const float64 c3_ = v_f32_max_b((X3), -127.0f);                                                                \
        const float64 r0_ = c0_ + magic_, r1_ = c1_ + magic_, r2_ = c2_ + magic_, r3_ = c3_ + magic_;                  \
        const float64 f0_ = c0_ - (r0_ - magic_), f1_ = c1_ - (r1_ - magic_);                                          \
        const float64 f2_ = c2_ - (r2_ - magic_), f3_ = c3_ - (r3_ - magic_);                                          \
        const float64 sc0_ = as_float64((as_uint64(r0_) + 127u) << 23);                                                \
        const float64 sc1_ = as_float64((as_uint64(r1_) + 127u) << 23);                                                \
        const float64 sc2_ = as_float64((as_uint64(r2_) + 127u) << 23);                                                \
        const float64 sc3_ = as_float64((as_uint64(r3_) + 127u) << 23);                                                \
        const float64 q0_ = f0_ * f0_, q1_ = f1_ * f1_, q2_ = f2_ * f2_, q3_ = f3_ * f3_;                              \
        float64 e0_ = v_f32_mac_b(q0_, 0.000154035304f, 0.009618129108f);                                              \
        float64 e1_ = v_f32_mac_b(q1_, 0.000154035304f, 0.009618129108f);                                              \
        float64 e2_ = v_f32_mac_b(q2_, 0.000154035304f, 0.009618129108f);                                              \
        float64 e3_ = v_f32_mac_b(q3_, 0.000154035304f, 0.009618129108f);                                              \
        float64 o0_ = v_f32_mac_b(q0_, 0.000015252734f, 0.001333355815f);                                              \
        float64 o1_ = v_f32_mac_b(q1_, 0.000015252734f, 0.001333355815f);                                              \
        float64 o2_ = v_f32_mac_b(q2_, 0.000015252734f, 0.001333355815f);                                              \
        float64 o3_ = v_f32_mac_b(q3_, 0.000015252734f, 0.001333355815f);                                              \
        e0_ = v_f32_mac_b(q0_, e0_, 0.24022650696f);                                                                   \
        e1_ = v_f32_mac_b(q1_, e1_, 0.24022650696f);                                                                   \
        e2_ = v_f32_mac_b(q2_, e2_, 0.24022650696f);                                                                   \
        e3_ = v_f32_mac_b(q3_, e3_, 0.24022650696f);                                                                   \
        o0_ = v_f32_mac_b(q0_, o0_, 0.05550410866f);                                                                   \
        o1_ = v_f32_mac_b(q1_, o1_, 0.05550410866f);                                                                   \
        o2_ = v_f32_mac_b(q2_, o2_, 0.05550410866f);                                                                   \
        o3_ = v_f32_mac_b(q3_, o3_, 0.05550410866f);                                                                   \
        o0_ = v_f32_mac_b(q0_, o0_, 0.69314718056f);                                                                   \
        o1_ = v_f32_mac_b(q1_, o1_, 0.69314718056f);                                                                   \
        o2_ = v_f32_mac_b(q2_, o2_, 0.69314718056f);                                                                   \
        o3_ = v_f32_mac_b(q3_, o3_, 0.69314718056f);                                                                   \
        const float64 p0_ = v_f32_mac_b(f0_, e0_, o0_);                                                                \
        const float64 p1_ = v_f32_mac_b(f1_, e1_, o1_);                                                                \
        const float64 p2_ = v_f32_mac_b(f2_, e2_, o2_);                                                                \
        const float64 p3_ = v_f32_mac_b(f3_, e3_, o3_);                                                                \
        (Y0) = v_f32_mac_b(f0_, p0_, 1.0f) * sc0_;                                                                     \
        (Y1) = v_f32_mac_b(f1_, p1_, 1.0f) * sc1_;                                                                     \
        (Y2) = v_f32_mac_b(f2_, p2_, 1.0f) * sc2_;                                                                     \
        (Y3) = v_f32_mac_b(f3_, p3_, 1.0f) * sc3_;                                                                     \
    } while (0)

#define EMIT_HEAD(X, ID, IN_HEAD)                                                                                      \
    do {                                                                                                               \
        const bool64 em_ = v_i32_cmp_less_vb(lane_hits, PART_MAX_PER_LANE, 0, zero_p, (IN_HEAD));                      \
        lane_hits = v_i32_add_vb(lane_hits, 1, 0, lane_hits, (IN_HEAD));                                               \
        const int64 mask_ = v_i32_mov_vb(-1, 0, (int64)0, em_);                                                        \
        const bool256 bp_ = v_u8_cmp_neq_b(*((uchar256*)&mask_), (unsigned char)0, 0, (bool256){0});                   \
        v_i32_st_tnsr_sqz(first_out, part_ids, 0, (ID), 0, bp_);                                                       \
        v_i32_st_tnsr_sqz(first_out, part_logits, 1, as_int64((X)), 0, bp_);                                           \
    } while (0)

void main(tensor logits, tensor row_max, tensor params, tensor part_ids, tensor part_logits, tensor part_meta, int parts)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int vectors = get_dim_size(logits, 0) >> 6;
    const int64 lane = as_int64(read_lane_id_4b_b());
    const uchar256 own = yage_lane_own();
    const bool64 zero_p = {0};
    const int64 zero = 0;

    const int5 first_out = {0, start[0], 0, 0, 0};
    reset_sqz_cntr(0, 0);
    reset_sqz_cntr(1, 0);
    int64 running_off = 0;

    for (int slot = start[0]; slot < end[0]; ++slot) {
        const int r = slot / parts;
        const int p = slot - r * parts;
        const float inv_t_log2 = s_f32_ld_g((__global__ void*)gen_addr((int5){0, r, 0, 0, 0}, params));
        if (inv_t_log2 <= 0.0f) {
            continue;
        }
        const float floor_delta = s_f32_ld_g((__global__ void*)gen_addr((int5){1, r, 0, 0, 0}, params));
        const int masked_id = s_i32_ld_g((__global__ int*)gen_addr((int5){2, r, 0, 0, 0}, params));
        const float max_val = s_f32_ld_g((__global__ void*)gen_addr((int5){r, 0, 0, 0, 0}, row_max));
        const float64 max_v = (float64)max_val;
        const float64 floor_v = (float64)(max_val - floor_delta);
        const float64 inv_v = (float64)inv_t_log2;

        float64 tail0 = 0.0f, tail1 = 0.0f, tail2 = 0.0f, tail3 = 0.0f;
        int64 lane_hits = 0;
        const int step4 = parts * 4;
        int blk = p;
        for (; blk + parts * 3 < vectors; blk += step4) {
            const int v0 = blk << 6;
            const int v1 = (blk + parts) << 6;
            const int v2 = (blk + parts * 2) << 6;
            const int v3 = (blk + parts * 3) << 6;
            const float64 x0 = v_f32_ld_tnsr_b((int5){v0, r, 0, 0, 0}, logits, SW_L0CS);
            const float64 x1 = v_f32_ld_tnsr_b((int5){v1, r, 0, 0, 0}, logits, SW_L0CS);
            const float64 x2 = v_f32_ld_tnsr_b((int5){v2, r, 0, 0, 0}, logits, SW_L0CS);
            const float64 x3 = v_f32_ld_tnsr_b((int5){v3, r, 0, 0, 0}, logits, SW_L0CS);
            const int64 id0 = lane + v0;
            const int64 id1 = lane + v1;
            const int64 id2 = lane + v2;
            const int64 id3 = lane + v3;
            const bool64 ok0 = v_i32_cmp_neq_b(id0, masked_id);
            const bool64 ok1 = v_i32_cmp_neq_b(id1, masked_id);
            const bool64 ok2 = v_i32_cmp_neq_b(id2, masked_id);
            const bool64 ok3 = v_i32_cmp_neq_b(id3, masked_id);
            float64 w0, w1, w2, w3;
            EXP2_NONPOS4((x0 - max_v) * inv_v, (x1 - max_v) * inv_v, (x2 - max_v) * inv_v, (x3 - max_v) * inv_v, w0,
                         w1, w2, w3);
            const bool64 h0 = v_f32_cmp_geq_vb(x0, floor_v, 0, zero_p, ok0);
            const bool64 h1 = v_f32_cmp_geq_vb(x1, floor_v, 0, zero_p, ok1);
            const bool64 h2 = v_f32_cmp_geq_vb(x2, floor_v, 0, zero_p, ok2);
            const bool64 h3 = v_f32_cmp_geq_vb(x3, floor_v, 0, zero_p, ok3);
            const bool64 t0 = v_f32_cmp_less_vb(x0, floor_v, 0, zero_p, ok0);
            const bool64 t1 = v_f32_cmp_less_vb(x1, floor_v, 0, zero_p, ok1);
            const bool64 t2 = v_f32_cmp_less_vb(x2, floor_v, 0, zero_p, ok2);
            const bool64 t3 = v_f32_cmp_less_vb(x3, floor_v, 0, zero_p, ok3);
            tail0 = v_f32_add_vb(tail0, w0, 0, tail0, t0);
            tail1 = v_f32_add_vb(tail1, w1, 0, tail1, t1);
            tail2 = v_f32_add_vb(tail2, w2, 0, tail2, t2);
            tail3 = v_f32_add_vb(tail3, w3, 0, tail3, t3);
            EMIT_HEAD(x0, id0, h0);
            EMIT_HEAD(x1, id1, h1);
            EMIT_HEAD(x2, id2, h2);
            EMIT_HEAD(x3, id3, h3);
        }
        for (; blk < vectors; blk += parts) {
            const int v0 = blk << 6;
            const float64 x0 = v_f32_ld_tnsr_b((int5){v0, r, 0, 0, 0}, logits, SW_L0CS);
            const int64 id0 = lane + v0;
            const bool64 ok0 = v_i32_cmp_neq_b(id0, masked_id);
            const float64 w0 = yage_exp2((x0 - max_v) * inv_v);
            const bool64 h0 = v_f32_cmp_geq_vb(x0, floor_v, 0, zero_p, ok0);
            const bool64 t0 = v_f32_cmp_less_vb(x0, floor_v, 0, zero_p, ok0);
            tail0 = v_f32_add_vb(tail0, w0, 0, tail0, t0);
            EMIT_HEAD(x0, id0, h0);
        }

        const int64 total_hits = yage_lane_sum_i32(lane_hits, own);
        const int64 over = yage_lane_sum_i32(v_i32_sel_grt_i32_b(lane_hits, PART_MAX_PER_LANE, 1, 0), own);
        const int64 emitted = yage_lane_sum_i32(v_i32_min_b(lane_hits, PART_MAX_PER_LANE), own);
        const int64 out_cnt = v_i32_sel_grt_i32_b(over, 0, -1, total_hits);
        const float64 tail_total = yage_lane_sum((tail0 + tail1) + (tail2 + tail3));

        // Pad squeeze streams to 64 elements so every subsequent slot on this TPC starts 256-byte aligned.
        const int64 rem = (64 - (emitted & 63)) & 63;
        const int64 pad32 = v_i32_sel_less_u32_b(as_uint64(lane), as_uint64(rem), -1, 0);
        const bool256 pad_p = v_u8_cmp_neq_b(*((uchar256*)&pad32), (unsigned char)0, 0, (bool256){0});
        v_i32_st_tnsr_sqz(first_out, part_ids, 0, zero, 0, pad_p);
        v_i32_st_tnsr_sqz(first_out, part_logits, 1, zero, 0, pad_p);

        v_i32_st_tnsr_partial((int5){0, slot, 0, 0, 0}, part_meta, out_cnt, 0, 0);
        v_i32_st_tnsr_partial((int5){1, slot, 0, 0, 0}, part_meta, as_int64(tail_total), 0, 0);
        s_i32_st_tnsr_s((int5){2, slot, 0, 0, 0}, part_meta, start[0]);
        v_i32_st_tnsr_partial((int5){3, slot, 0, 0, 0}, part_meta, running_off, 0, 0);
        running_off += emitted + rem;
    }
}
