// Per-sequence inputs of a batched step (src/smqa/mod.rs): seqs i32 [1 + P, B] in TPC order holds, for each of the B
// sequences, the position of its first token in the step, then the first cache row of each of its P pages: page i
// holds positions i * 16384 .. i * 16384 + 16383 at consecutive rows. A step's T tokens are B windows of W = T / B
// consecutive tokens, sequence by sequence.
#pragma once

#define YAGE_PAGE_SHIFT 14
#define YAGE_PAGE_ROWS (1 << YAGE_PAGE_SHIFT)

typedef struct {
    int sequence; // its index in seqs
    int position; // of the token in its sequence
} yage_token;

// Token t of a step of `tokens` tokens. One scalar load (about 45 cycles): call once per token.
static inline yage_token yage_token_at(tensor seqs, int t, int tokens)
{
    const int window = tokens / get_dim_size(seqs, 1);
    yage_token k;
    k.sequence = t / window;
    const int5 pc = {0, k.sequence, 0, 0, 0};
    k.position = s_i32_ld_g((__global__ int*)gen_addr(pc, seqs)) + (t - k.sequence * window);
    return k;
}

// The first cache row of page `page` of sequence `sequence`. One scalar load.
static inline int yage_page_row(tensor seqs, int sequence, int page)
{
    const int5 c = {1 + page, sequence, 0, 0, 0};
    return s_i32_ld_g((__global__ int*)gen_addr(c, seqs));
}

static inline int yage_row(tensor seqs, int sequence, int position)
{
    return yage_page_row(seqs, sequence, position >> YAGE_PAGE_SHIFT) + (position & (YAGE_PAGE_ROWS - 1));
}

// Fused DSA assigns one page per slice, or splits each page into 2, 4 or 8 sub-slices for better TPC utilization.
static inline int yage_slice_shift(tensor seqs, int slices)
{
    const int pages = get_dim_size(seqs, 0) - 1;
    int shift = YAGE_PAGE_SHIFT;
    for (int p = pages; p < slices; p <<= 1) {
        --shift;
    }
    return shift;
}
