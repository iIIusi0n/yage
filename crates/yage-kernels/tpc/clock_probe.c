// Clock probe (examples/math_probe clock): n iterations of four independent FP32 add chains; the sum is stored so the
// loop stays. Index space [M], one member per TPC; x is unused (a node needs an input).
void main(tensor x, tensor out, int n)
{
    const int5 start = get_index_space_offset();
    float64 a = 0.0f, b = 1.0f, c = 2.0f, d = 3.0f;
    for (int i = 0; i < n; ++i) {
        a = a + 1.0f;
        b = b + 1.0f;
        c = c + 1.0f;
        d = d + 1.0f;
    }
    const int5 oc = {0, start[0], 0, 0, 0};
    v_f32_st_tnsr(oc, out, (a + b) + (c + d));
}
