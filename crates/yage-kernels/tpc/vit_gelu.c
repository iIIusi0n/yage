// The vision-language adapter's activation, GELU with the tanh approximation, as the reference's FP32 expression
//   0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))
// rounded once to BF16. In FP32, `1 + tanh(u)` below 0.5 is a multiple of 2^-24 (tanh(u) is in (-1, -0.5], where
// floats are 2^-24 apart, and the sum is exact), so the negative tail is quantized and ends at -0.
// Tensors (TPC order): x, out bf16 [F, T]. F % 128 == 0. Index space: [F / 128, T].
#include "common.h"
#include "silu.h"

static inline float64 gelu_tanh(float64 x)
{
    const float64 cube = (x * x) * x;
    const float64 inner = v_f32_mac_b(cube, 0.044715f, x);
    // 1 + tanh(u) = 2 sigmoid(2 u).
    const float64 s = yage_sigmoid_mul(inner * 1.5957691216057308f, (float64)2.0f);
    // Round to a multiple of 2^-24: adding 2^23 to s 2^24 < 2^23 leaves an integer.
    const float64 lifted = v_f32_mac_b(s, 16777216.0f, 8388608.0f);
    const float64 grid = (lifted - 8388608.0f) * (1.0f / 16777216.0f);
    return (x * 0.5f) * v_f32_sel_less_f32_b(s, 0.5f, grid, s);
}

void main(tensor x, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int t = start[1]; t < end[1]; ++t) {
        for (int v = start[0]; v < end[0]; ++v) {
            const int5 c = {v << 7, t, 0, 0, 0};
            float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            a.v1 = gelu_tanh(a.v1);
            a.v2 = gelu_tanh(a.v2);
            v_bf16_st_tnsr(c, out, v_convert_f32_to_bf16_all_b(a));
        }
    }
}
