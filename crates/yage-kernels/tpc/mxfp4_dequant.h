// MXFP4 -> BF16 exact dequantization shared by mxfp4_dequant.c (layout, exactness) and mxfp4_dequant_tiles.c.
#pragma once

// Converts the 256-column x 32-k block (n0, kb) of expert e into out[o] (the out coordinate's expert index).
static inline void yage_mxfp4_dequant_block(tensor w, tensor scales, tensor out, int n0, int kb, int e, int o)
{
    const int5 sc = {n0, kb, e, 0, 0};
    const uchar256 sb = v_u8_ld_tnsr_b(sc, scales);
    const ushort128 su = *((ushort128*)&sb);
    const ushort128 even = ((su & (unsigned short)0x00ff) + (unsigned short)6) << 7;
    const ushort128 odd = ((su >> 8) + (unsigned short)6) << 7;
    const bfloat128 s_lo = *((bfloat128*)&even);
    const bfloat128 s_hi = *((bfloat128*)&odd);

    int5 wc = {n0, kb << 4, e, 0, 0};
    int5 o_lo = {n0, kb << 5, o, 0, 0};
    int5 o_hi = {n0 + 128, kb << 5, o, 0, 0};
    #pragma unroll 4
    for (int p = 0; p < 16; ++p) {
        const uchar256 b = v_u8_ld_tnsr_b(wc, w);
        wc[1] += 1;
        const char256 bs = *((char256*)&b);
        const char256 lo_s = v_i8_ash_b(bs << 4, (char)-2, 0);
        const char256 hi_s = v_i8_ash_b(bs, (char)-2, 0);
        const uchar256 lo = *((uchar256*)&lo_s) & (unsigned char)0x9c;
        const uchar256 hi = *((uchar256*)&hi_s) & (unsigned char)0x9c;
        const bfloat128_pair_t vl = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo));
        const bfloat128_pair_t vh = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi));
        v_bf16_st_tnsr(o_lo, out, vl.v1 * s_lo);
        v_bf16_st_tnsr(o_hi, out, vl.v2 * s_hi);
        o_lo[1] += 1;
        o_hi[1] += 1;
        v_bf16_st_tnsr(o_lo, out, vh.v1 * s_lo);
        v_bf16_st_tnsr(o_hi, out, vh.v2 * s_hi);
        o_lo[1] += 1;
        o_hi[1] += 1;
    }
}
