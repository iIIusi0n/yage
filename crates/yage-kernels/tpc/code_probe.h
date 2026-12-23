// Code-size probe (examples/math_probe code): a member stores x + 1, and with `big` set first runs CODE_PROBE_MACS
// straight-line MACs (four chains); with `big` clear that code is present but never executed. Index space [M].
// code_probe.c and code_probe_b.c are the same code with different constants (identical binaries are loaded once, so
// B must differ to evict A from the instruction cache); code_probe_s.c has a quarter of it.

#ifndef CODE_PROBE_STEP
#define CODE_PROBE_STEP 1.0e-6f
#endif

#define CODE_PROBE_MAC4                                                                                                \
    a = v_f32_mac_b(a, 1.0f + 1 * CODE_PROBE_STEP, b);                                                                 \
    b = v_f32_mac_b(b, 1.0f + 2 * CODE_PROBE_STEP, cc);                                                                \
    cc = v_f32_mac_b(cc, 1.0f + 3 * CODE_PROBE_STEP, d);                                                               \
    d = v_f32_mac_b(d, 1.0f + 4 * CODE_PROBE_STEP, a);
#define CODE_PROBE_X4(m) m m m m
#define CODE_PROBE_X16(m) CODE_PROBE_X4(CODE_PROBE_X4(m))

void main(tensor x, tensor out, int big)
{
    const int5 start = get_index_space_offset();
    const int5 c = {0, start[0], 0, 0, 0};
    float64 a = v_f32_ld_tnsr_b(c, x), b = a + 1.0f, cc = a + 2.0f, d = a + 3.0f;
    if (big) {
#if CODE_PROBE_MACS == 1024
        CODE_PROBE_X16(CODE_PROBE_X16(CODE_PROBE_MAC4))
#elif CODE_PROBE_MACS == 256
        CODE_PROBE_X4(CODE_PROBE_X16(CODE_PROBE_MAC4))
#else
#error "CODE_PROBE_MACS must be 1024 or 256"
#endif
    }
    v_f32_st_tnsr(c, out, (a + b) + (cc + d));
}
