// The MTP layer's input (mtp.py:273-288, megatron norm strategy): for token t,
//   out[t, 0:D]  = RMSNorm(table[ids[t]], w_e)    (norm_e of the target's embedding of the next token)
//   out[t, D:2D] = RMSNorm(hidden[t], w_h)         (norm_h of the target's final hidden state)
// each with one BF16 rounding as tpc/rms_norm.c, concatenated as the input projection reads them.
// Tensors (TPC order): ids i32 [T]; table bf16 [D, V]; hidden bf16 [D, T]; w_e, w_h bf16 [D]; out bf16 [2D, T].
// D % 128 == 0, D <= 4096. Scalar: eps. Index space: [2, T] (part, token).
#include "common.h"

#define MAX_TILES 32

void main(tensor ids, tensor table, tensor hidden, tensor w_e, tensor w_h, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int dim = get_dim_size(hidden, 0);
    const int tiles = dim >> 7;
    const float inv_dim = 1.0f / (float)dim;
    bfloat128 rows[MAX_TILES];

    for (int t = start[1]; t < end[1]; ++t) {
        for (int part = start[0]; part < end[0]; ++part) {
            float128 squares = {0};
            if (part == 0) {
                const int5 ic = {t, 0, 0, 0, 0};
                const int id = s_i32_ld_g((__global__ int*)gen_addr(ic, ids));
                for (int v = 0; v < tiles; ++v) {
                    const int5 c = {v << 7, id, 0, 0, 0};
                    rows[v] = v_bf16_ld_tnsr_b(c, table);
                    squares = v_bf16_mac_acc32_b(rows[v], rows[v], squares, (e_no_negation) << 1);
                }
            } else {
                for (int v = 0; v < tiles; ++v) {
                    const int5 c = {v << 7, t, 0, 0, 0};
                    rows[v] = v_bf16_ld_tnsr_b(c, hidden);
                    squares = v_bf16_mac_acc32_b(rows[v], rows[v], squares, (e_no_negation) << 1);
                }
            }
            const float64 variance = yage_div(yage_lane_sum(squares.v1 + squares.v2), (float)dim, inv_dim);
            const float64 rstd = yage_rsqrt(variance + eps);
            for (int v = 0; v < tiles; ++v) {
                const int5 wc = {v << 7, 0, 0, 0, 0};
                const bfloat128 wv = part == 0 ? v_bf16_ld_tnsr_b(wc, w_e) : v_bf16_ld_tnsr_b(wc, w_h);
                const float128 g = v_convert_bf16_to_f32_all_b(wv);
                float128 y = v_convert_bf16_to_f32_all_b(rows[v]);
                y.v1 = (y.v1 * rstd) * g.v1;
                y.v2 = (y.v2 * rstd) * g.v2;
                const int5 oc = {part * dim + (v << 7), t, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(y));
            }
        }
    }
}
