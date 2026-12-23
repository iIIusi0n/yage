// MXFP4 -> BF16 exact dequantization of expert weights, in Yage's device layout (src/mxfp4.rs).
// Tensors (TPC order): w u8 [N, K/2, E], two E2M1 codes per byte (low nibble = even k, high nibble = odd k);
// scales u8 [N, K/32, E], e8m0 block scales 2^(s - 127), one per 32 consecutive k; out bf16 [N, K, E]:
// out[n, k, e] = E2M1 * 2^(s - 127), the transposed weight W^T. Inside each 256-column group of w and scales, byte j
// holds column j/2 + 128*(j%2), so the even/odd byte split of v_convert_f8_to_bf16_all_b yields columns [0, 128) and
// [128, 256). Index space: [N / 256, K / 32, E]; a member converts one 256-column x 32-k block of one expert.
// Exactness: a code s e1 e0 m is placed as the Gaudi2 fp8_143 byte s 0 0 e1 e0 m 0 0, whose value is E2M1 * 2^-6
// (exponent bias 7; code 0b001 becomes the fp8 subnormal 2^-7). The scale is built as the BF16 2^(s - 121) with
// exponent field s + 6, so the product is E2M1 * 2^(s - 127) exactly for 2 <= s <= 248 (below 2 some results are
// BF16 subnormals, which the multiply flushes to zero). The -0 code converts to +0.

#include "mxfp4_dequant.h"

void main(tensor w, tensor scales, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int e = start[2]; e < end[2]; ++e) {
        for (int kb = start[1]; kb < end[1]; ++kb) {
            for (int g = start[0]; g < end[0]; ++g) {
                yage_mxfp4_dequant_block(w, scales, out, g << 8, kb, e, e);
            }
        }
    }
}
