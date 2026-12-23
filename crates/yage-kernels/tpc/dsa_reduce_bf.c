// DSA 4-head ReLU + weighted sum + scale: BF16 dots -> 16-bit order keys in BF16 storage. Tiled on N (by 512) and on
// M (by 4) directly over the GEMM output (no reshape), so Synapse pipelines GEMM -> this kernel through SRAM.
// Tensors (TPC order): dots_bf bf16 [L_page, Tc*4]; ik_scales_bf bf16 [L_page]; w_eff f32 [4, Tc];
// scores_ok bf16 [L_page, Tc] (raw 16-bit order keys). Index space: [L_page/512, Tc].
#include "dsa_vlm.h"

__local__ bfloat128 sc_bf_vlm[128];

static inline bfloat128 splat_f32_bf16(float w)
{
    float128 pair;
    pair.v1 = (float64)w;
    pair.v2 = (float64)w;
    return v_convert_f32_to_bf16_all_b(pair);
}

static inline bfloat128 ok_bf(bfloat128 x)
{
    const ushort128 k = yage_order_key_bf16(x);
    return *((bfloat128*)&k);
}

void main(tensor dots_bf, tensor ik_scales_bf, tensor w_eff, tensor scores_ok)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const bfloat128 zero_bf = 0;

    for (int b = start[0]; b < end[0]; ++b) {
        const int base = b << 9;
        const int v0 = b << 2;
        sc_bf_vlm[v0 + 0] = v_bf16_ld_tnsr_b((int5){base + 0, 0, 0, 0, 0}, ik_scales_bf);
        sc_bf_vlm[v0 + 1] = v_bf16_ld_tnsr_b((int5){base + 128, 0, 0, 0, 0}, ik_scales_bf);
        sc_bf_vlm[v0 + 2] = v_bf16_ld_tnsr_b((int5){base + 256, 0, 0, 0, 0}, ik_scales_bf);
        sc_bf_vlm[v0 + 3] = v_bf16_ld_tnsr_b((int5){base + 384, 0, 0, 0, 0}, ik_scales_bf);
    }

    for (int t = start[1]; t < end[1]; ++t) {
        const bfloat128 wb0 = splat_f32_bf16(s_f32_ld_g((__global__ void*)gen_addr((int5){0, t, 0, 0, 0}, w_eff)));
        const bfloat128 wb1 = splat_f32_bf16(s_f32_ld_g((__global__ void*)gen_addr((int5){1, t, 0, 0, 0}, w_eff)));
        const bfloat128 wb2 = splat_f32_bf16(s_f32_ld_g((__global__ void*)gen_addr((int5){2, t, 0, 0, 0}, w_eff)));
        const bfloat128 wb3 = splat_f32_bf16(s_f32_ld_g((__global__ void*)gen_addr((int5){3, t, 0, 0, 0}, w_eff)));
        const int row0 = t * 4;

        for (int b = start[0]; b < end[0]; ++b) {
            const int base = b << 9;
            const int v0 = b << 2;

            const bfloat128 h00 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 0, row0 + 0, 0, 0, 0}, dots_bf), zero_bf);
            const bfloat128 h01 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 128, row0 + 0, 0, 0, 0}, dots_bf), zero_bf);
            const bfloat128 h02 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 256, row0 + 0, 0, 0, 0}, dots_bf), zero_bf);
            const bfloat128 h03 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 384, row0 + 0, 0, 0, 0}, dots_bf), zero_bf);
            float128 r0 = v_bf16_mul_acc32_b(h00, wb0);
            float128 r1 = v_bf16_mul_acc32_b(h01, wb0);
            float128 r2 = v_bf16_mul_acc32_b(h02, wb0);
            float128 r3 = v_bf16_mul_acc32_b(h03, wb0);

            const bfloat128 h10 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 0, row0 + 1, 0, 0, 0}, dots_bf), zero_bf);
            const bfloat128 h11 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 128, row0 + 1, 0, 0, 0}, dots_bf), zero_bf);
            const bfloat128 h12 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 256, row0 + 1, 0, 0, 0}, dots_bf), zero_bf);
            const bfloat128 h13 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 384, row0 + 1, 0, 0, 0}, dots_bf), zero_bf);
            r0 = v_bf16_mac_acc32_b(h10, wb1, r0, (e_no_negation) << 1);
            r1 = v_bf16_mac_acc32_b(h11, wb1, r1, (e_no_negation) << 1);
            r2 = v_bf16_mac_acc32_b(h12, wb1, r2, (e_no_negation) << 1);
            r3 = v_bf16_mac_acc32_b(h13, wb1, r3, (e_no_negation) << 1);

            const bfloat128 h20 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 0, row0 + 2, 0, 0, 0}, dots_bf), zero_bf);
            const bfloat128 h21 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 128, row0 + 2, 0, 0, 0}, dots_bf), zero_bf);
            const bfloat128 h22 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 256, row0 + 2, 0, 0, 0}, dots_bf), zero_bf);
            const bfloat128 h23 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 384, row0 + 2, 0, 0, 0}, dots_bf), zero_bf);
            r0 = v_bf16_mac_acc32_b(h20, wb2, r0, (e_no_negation) << 1);
            r1 = v_bf16_mac_acc32_b(h21, wb2, r1, (e_no_negation) << 1);
            r2 = v_bf16_mac_acc32_b(h22, wb2, r2, (e_no_negation) << 1);
            r3 = v_bf16_mac_acc32_b(h23, wb2, r3, (e_no_negation) << 1);

            const bfloat128 h30 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 0, row0 + 3, 0, 0, 0}, dots_bf), zero_bf);
            const bfloat128 h31 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 128, row0 + 3, 0, 0, 0}, dots_bf), zero_bf);
            const bfloat128 h32 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 256, row0 + 3, 0, 0, 0}, dots_bf), zero_bf);
            const bfloat128 h33 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){base + 384, row0 + 3, 0, 0, 0}, dots_bf), zero_bf);
            r0 = v_bf16_mac_acc32_b(h30, wb3, r0, (e_no_negation) << 1);
            r1 = v_bf16_mac_acc32_b(h31, wb3, r1, (e_no_negation) << 1);
            r2 = v_bf16_mac_acc32_b(h32, wb3, r2, (e_no_negation) << 1);
            r3 = v_bf16_mac_acc32_b(h33, wb3, r3, (e_no_negation) << 1);

            // The key scale is a power of two, so the BF16 multiply after the rounding is exact.
            const bfloat128 o0 = ok_bf(v_bf16_mul_b(v_convert_f32_to_bf16_all_b(r0), sc_bf_vlm[v0 + 0]));
            const bfloat128 o1 = ok_bf(v_bf16_mul_b(v_convert_f32_to_bf16_all_b(r1), sc_bf_vlm[v0 + 1]));
            const bfloat128 o2 = ok_bf(v_bf16_mul_b(v_convert_f32_to_bf16_all_b(r2), sc_bf_vlm[v0 + 2]));
            const bfloat128 o3 = ok_bf(v_bf16_mul_b(v_convert_f32_to_bf16_all_b(r3), sc_bf_vlm[v0 + 3]));

            v_bf16_st_tnsr((int5){base + 0, t, 0, 0, 0}, scores_ok, o0);
            v_bf16_st_tnsr((int5){base + 128, t, 0, 0, 0}, scores_ok, o1);
            v_bf16_st_tnsr((int5){base + 256, t, 0, 0, 0}, scores_ok, o2);
            v_bf16_st_tnsr((int5){base + 384, t, 0, 0, 0}, scores_ok, o3);
        }
    }
}
