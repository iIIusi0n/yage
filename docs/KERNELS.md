# TPC kernels

All custom kernels live in `crates/yage-kernels`. Each kernel's source header (`tpc/<name>.c`) is its contract:
the math, tensors in TPC order (dim 0 fastest), scalars and index space. This page is the catalogue and the design
choices behind the hot ones. Hardware facts they rely on are in [GAUDI2.md](GAUDI2.md).

## 1. Conventions

- **Pieces of a kernel:** the TPC-C source; its glue (`Kernel { guid, elf, instantiate, in_place }` in
  `src/<module>.rs` or `src/smqa/`: how the index space maps onto tensors, which outputs update an input in place);
  a graph builder; a CPU reference; a device test in `examples/`. `src/lib.rs` registers the kernel. `build.rs`
  compiles every `tpc/*.c` and embeds the ELFs in the library.
- **Shared headers:** `common.h` (BF16/F32 conversions, `yage_sigmoid`, `yage_exp2`), `fp8.h` (exact e4m3 encode
  and decode), `mxfp4.h` (expert unpacking), `seqs.h` (position to cache row through the page table), `silu.h` (GDP
  gates and vision SiLU), `dsa_vlm.h` (score keys, order statistics and tie selection), `wide.h` (the wide-residual
  variants).
- **Members:** small kernels use a natural index space (one token, one 128-channel group). Kernels whose decode work
  must spread evenly over all 24 TPCs use a **work list** (GAUDI2.md §3): index space `[24]`, every tensor whole,
  scalar `members`, and member m takes units `m·U/24 .. (m+1)·U/24`.
- **Decode cost model:** at one token, most members run one or two loop iterations with their code not cached, so
  code size costs more than arithmetic (about 0.28 µs per KB): loops stay rolled and repeated passes share code.
- **Checks** compare packed data, routing, selected rows, activation rounding and state updates separately. Prompt
  and decode reductions differ, so the tests also compare complete token streams and teacher metrics.
- **FP8 ranges:** the indexer uses native 240-range codes; Hopper K/V keeps e4m3fn with maximum 448.

## 2. Catalogue

Kernel `yage_<name>` is `tpc/<name>.c` (`yage_clamped_relu2` is `relu2.c`); the module in each group title holds
its glue, builder and CPU reference. Members are the index space. Check names the device example in `examples/`
and its result against the CPU reference.

| Kernel | Computes | Members | Check |
|---|---|---|---|
| **Residual stream and norms** (`wide.rs`, `norm.rs`, `embed.rs`, `mtp.rs`, `sample.rs`) | | | |
| `yage_wide_{r1,r2,w_r1,w_r2,we_r1,we_r2}` | fused wide-residual step: optional write (`we`: routed + shared in FP32), 1–2 reads with RMSNorm | `[T]` | streams bit-exact; outputs ≤ 1 ulp, 0–8 of 614,400 differ from an exact-sum reference (`wide`) |
| `yage_rms_norm` | RMSNorm, one rounding (`routed_expert_norm`) | `[T]` | exact (`moe`) |
| `yage_layer_norm` | LayerNorm with bias, two-pass variance (indexer norms) | `[T]` | exact (`smqa`) |
| `yage_add_rms_norm` | residual add (2–3 terms) + RMSNorm (MTP layer) | `[T]` | exact (`mtp_kernels`) |
| `yage_mtp_input` | `[norm_e(embed(x)) \| norm_h(h)]` | `[2, T]` | exact (`mtp_kernels`) |
| `yage_embed` | token rows into the 3 streams; an id of −1 takes the token's row of the `image` input | `[D/128, T]` | exact (`smqa`) |
| `yage_mtp_quant` | per-row power-of-two scale, native FP8 in the draft weight lane order | `[T]` | 15,360 lanes exact, in one batch and row by row (`mtp_kernels`) |
| `yage_argmax_parts`, `yage_argmax` | up to 24 contiguous vocabulary partitions, then the lowest winning ID | `[parts, R]`, `[R]` | exact including ties (`mtp_kernels`) |
| **FFN and MoE** (`ffn.rs`, `moe.rs`, `mxfp4.rs`) | | | |
| `yage_clamped_relu2` | `bf16(relu(16·tanh(x/16))²)`, dense and shared FFN | `[F/128, T]` | every finite BF16 input exact, except 511 subnormal results flushed to 0 (`relu2`) |
| `yage_moe_route`, `yage_moe_route_many` | sigmoid + score-space bias, top-10 (ties to the lower id), renormalise × 3.16; rounds the latent input; padding sequences get id -1. Prompts (128 tokens or more) use the second, four tokens at a time | `[2, T]`; prompts `[24]` | ids and latent input exact, weights ≤ 3 f32 ulps (`moe`) |
| `yage_moe_up` | MXFP4 GEMV `W1_e·z`, then the activation with its two roundings | work list over (token, slot, 256 columns) | 6 of 204,800 differ, all small values (`moe`) |
| `yage_moe_down` | MXFP4 GEMV `W2_e·a` as FP32 partial sums over 4 fixed input chunks | work list over (token, slot, chunk, 256 columns) | with combine: 1 of 3,840 differs, 1 ulp (`moe`) |
| `yage_moe_combine` | chunks summed in order, each slot rounded to BF16, FMA-combined in slot order | `[N/256, T]` | as down |
| `yage_mxfp4_dequant` | MXFP4 → BF16 `Wᵀ` for MME expert GEMMs (prefill work) | `[N/256, K/32, E]` | exact (`mxfp4_dequant`) |
| `yage_moe_count`, `yage_moe_plan`, `yage_moe_gather`, `yage_mxfp4_dequant_tiles`, `yage_moe_act`, `yage_moe_combine_rows` | the MME expert path of prefill: histograms, tile assignments and each tile's rows in use; each group of up to 512 tiles gathered, dequantized, W1, activation, W2 (both products on the MME); token and slot order restored. At 16 and 32 tokens the TPC path is faster | | |
| **GDP** (`gdp.rs`; the chunked prefill kernels are under [GDP prefill](#gdp-prefill)) | | | |
| `yage_gdp_conv`, `yage_gdp_conv_decode` | depthwise conv (width 4) + SiLU, conv-state snapshots in place; gates alpha and beta | `[C/128 + 3, ⌈W/32⌉, B]` | conv ≤ 1 ulp, state exact, gates ≤ 4e-6 relative (`gdp`) |
| `yage_gdp_recurrent` | decay + 3 Householder steps per token, BF16 core output, gate, group RMSNorm; state snapshots in place | `[H, B]` | outputs ≤ 1 ulp except 34 of 1.57M at W = 512 (max 7.8e-3 abs, f64 reference); state ≤ 1.2e-7 relative (`gdp`) |
| **Sparse MQA and DSA indexer** (`smqa/fp8.rs`, `smqa/dsa.rs`, `smqa/attend.rs`; all checked by `smqa`) | | | |
| `yage_fp8_rows` | e4m3 quantize-dequantize per 128 (reference probe) | `[C/128, T]` | exact, e4m3 subnormals and zero groups included |
| `yage_fp8_store` | new tokens' e4m3 bytes and scales into their cache rows, in place | `[⌈C/256⌉, T]`; prompts `[24]` | bytes and scales equal the reference's, other rows kept (also `inplace`) |
| `yage_fp8_load` | cache rows to BF16 (reference probe) | `[⌈C/256⌉, R, B]` | all 254 non-NaN codes exact |
| `yage_index_store`, `yage_index_q_quant` | native FP8 index keys and queries, query scales folded into head weights | per block, per token | |
| `yage_dsa_score_fused`, `yage_dsa_reduce` | decode and verify: preload two key blocks and four query broadcasts per dimension, reduce up to eight lists per stage | token × page | |
| `yage_index_gather_page`, `yage_dsa_page_first` | one-page prefill with FP32 MME dots | page blocks; `[24]`, shares equal in keys | |
| `yage_dsa_reduce_bf`, `yage_dsa_scores_first_bf`, `yage_dsa_scores_sqz_bf`, `yage_dsa_scores_merge4_bf` | multi-page prefill: BF16 dots to scores in SRAM, candidates above the running threshold, top-K merge of up to eight pages | page blocks, tokens | |
| `yage_smqa_kv_split`, `yage_smqa_kv_gather` | shared or gathered K/V expansion for prefill (the gather yields K and V in one pass) | key tiles | |
| `yage_smqa_mask`, `yage_smqa_softmax`, `yage_smqa_normalize` | selected probabilities, reciprocal sums and final normalization | rows and heads | |
| `yage_smqa_attend` | Hopper's split decode: 16 slices of ⌈n/16⌉, each a base-2 online softmax in tiles of 64 over e4m3 K/V decoded in the kernel, `bf16(p)` in the numerator | `[T, 2, 16]` | 4 of 24,576 differ, ≤ 5 ulps |
| `yage_smqa_merge` | natural-exp merge of the slices in order | `[T, 16]` | with attend |
| **Vision encoder** (`vit.rs`, on BF16 rows; checked by `vit`; attention also uses `yage_smqa_softmax`) | | | |
| `yage_vit_norm` | RMSNorm with two roundings: `bf16(bf16(x · rsqrt(mean(x²) + eps)) · w)` | `[T]` | exact |
| `yage_vit_add` | `bf16(a + b)` | `[H/128, T]` | exact |
| `yage_vit_rope` | rows `[G, R, 128·H]` into heads `[G, H, R, 128]`; with `rotate`, each head's `[re \| im]` halves turned by the row's 64 angles in FP32 | `[R, G]` | exact |
| `yage_vit_normalize` | attention output: `bf16(pv · inv_l)` from heads `[H, R, 128]` back to rows `[R, 128·H]` | `[H, R]` | 15 of 49,152 at 1 ulp against an f64 FlashAttention reference of the whole tile |
| `yage_vit_silu_mul` | `bf16(bf16(silu(g)) · u)` | `[F/128, T]` | exact |
| `yage_vit_gelu` | GELU's tanh form as the reference evaluates it in FP32, `0.5 x (1 + tanh(…))`: below 0.5 the sum is a multiple of 2⁻²⁴, so the negative tail is quantized and ends at −0 | `[F/128, T]` | exact |
| **Probes, not used by the model** (`probe.rs`, `examples/math_probe.rs`) | | | |
| `yage_math_probe`, `yage_clock_probe`, `yage_code_probe{,_b,_s}` | math built-ins against f64; the TPC clock; the instruction cache | | |

## 3. Design of the hot kernels

### Routed experts (`moe_up`, `moe_down`)

- **Unit:** 256 output columns of one (token, slot), and for down one of 4 input chunks of 1,024. Units are dealt
  out by work list, so decode (10 slots × 16 groups for up, 10 × 4 × 3 for down) keeps all 24 TPCs equally busy.
- **Inputs** are broadcast one element at a time by `LD_G` in the load slot, so members share nothing and the VPU
  only unpacks and multiplies.
- **Weights:** each 32-k block's codes are unpacked to BF16 through the FP8 convert (`mxfp4.h`), multiplied into
  unscaled accumulators, then scaled once by the block's power of two. Even and odd inputs feed two accumulator
  chains (MAC latency).
- **Unpacking:** the low nibble uses an in-register `SHUFFLE`: each dual group carries repeated copies of the 16
  exact E2M1 values encoded in FP8, and the selector's enable bit leaves the upper bits free to select any copy.
  The high nibble uses an arithmetic shift and mask.
- **Scales:** load the next block's scales after 11 of 16 byte rows; the remaining five pairs hide the scale
  conversion and shorten the live range of the converted vectors. With tpc-clang 2.7.33 the down loop is 190 VLIW
  bundles and the up loop 186.
- **Does not work:** grouping the (token, slot) pairs of one expert so a member unpacks a row once for two tokens
  is slower at every batch (uniform routing leaves few groups, the two-token path spills); unrolling a 128-k chunk
  overflows the instruction cache.

### GDP recurrence (`gdp_recurrent`)

- One member per (head, sequence). The 64 value rows are the vector lanes; the head's FP32 state is 128 key columns
  in VLM, so the decay and each Householder step are multiply-adds with a broadcast key element and no lane
  reductions.
- A token is four passes over the columns (decay + dot k₀ | update k₀, dot k₁ | update k₁, dot k₂ | update k₂, dot
  q), all one copy of the code: the first pass is an update with u = 0 scaled by alpha.
- A pass iteration covers 8 columns with explicit load, update and store phases (the compiler will not hoist VLM
  loads over VLM stores). Pairs of FP32 columns use `v_f32_madd_x2_b`.
- Key elements are broadcast by shuffle plus `mov_dual_group_all`; each pass keeps its broadcasts in VLM for the next
  pass's update.

### GDP front (`gdp_conv`)

- Members take 128 channels of a tile of 32 tokens; three more members per tile compute the gates (alpha, and the
  sigmoid of logits [0, 64) and [64, 128)), which cost several times a channel group. Gates are laid out
  `[192, W, B]` with alpha at 128 (`gdp::ALPHA`) and log decay at 160 (`gdp::LOG_DECAY`).
- The convolution evaluates SiLU with a degree-seven approximation of the reduced exponential and three
  Newton updates before rounding to BF16. The beta and output gates retain the compensated FP32 sigmoid.
  The output gate keeps the separate FP32 multiply by the logit in both the
  recurrence and chunked prefill. The MoE router uses `yage_sigmoid`.
- The steady loop takes four rows per iteration (`gdp_conv.c`), so the VPU works on independent SiLU chains; a
  remainder loop takes single rows. Windows of one to three tokens dispatch to `yage_gdp_conv_decode`,
  which compiles only the single-row loop to reduce instruction fetches.

### GDP prefill

A single sequence with a positive multiple of 64 tokens expands to three Householder steps per token and runs
Hopper's chunked recurrence with its rounding points: per 64-step chunk `Sb = bf16(S)`, `v_new = u - w @ Sb^T`,
`vd = bf16(v_new * exp(g_last - gamma))` and `S = S * exp(g_last) + K^T @ vd`.

| Stage | Where | Computes |
|---|---|---|
| `gdp_chunk_prep` | TPC `[C, H]` | normalized keys and queries, `kb`, `vb`, cumulative log decay, beta and `exp(g_last - gamma)` |
| KK, QK | MME | FP32 Gram matrices of each chunk |
| `gdp_chunk_solve` | TPC `[C, H]` | causal QK and the four 16×16 diagonal blocks of the unit lower triangular inverse |
| `gdp_solve_pack32`, `gdp_solve_pack64` | MME + TPC | two FP32 Schur merges (16 → 32 → 64) into the BF16 inverse |
| u, w^T | MME | the inverse applied to scaled V and K; w is produced transposed |
| `gdp_chunk_state` | TPC `[H]` | the recurrence over the chunks, in order; chunk-start `Sb` and `v_new` |
| output products | MME | `q @ Sb` and `aqk @ v_new` |
| `gdp_chunk_out` | TPC `[H, W]` | step `3t + 2` of each token, SiLU gate and RMSNorm |

- `gdp_chunk_prep` loads a chunk's 64 keys into VLM and computes their reciprocal norms together: the sums of
  squares of four rows collect in one vector, added in the order of `yage_lane_sum`, and one `rsqrt` serves the
  chunk. A step's factors then cost one shuffle shared by four steps and a dual-group move. Gates come from `LD_G`
  broadcasts, never from scalar loads.
- `gdp_chunk_state` keeps one head's FP32 state in 32 KiB of VLM and the chunk's 64 `vd` rows in 16 KiB. Both
  products are BF16 MACs with FP32 accumulation whose coefficients are broadcast from memory: a 32-bit `LD_G`
  through an FP32 view of the BF16 tensor (a Synapse `reinterpret_cast`) puts two adjacent coefficients in the even
  and odd BF16 lanes, so one MAC serves two output rows and costs no VPU work besides itself. The data vector holds
  each of its 64 values in an even/odd lane pair (`convert.f32 all_lanes`). Eight accumulators run per pass; a pass
  of 64 MACs takes 100 bundles for `w @ Sb^T` and 90 for `K^T @ vd`, and a chunk needs 8,192 MACs. Only the final
  state is written, into the resume slot.
- An affine prefix scan over the chunks cannot replace the sequential recurrence: it cannot honour the BF16
  rounding of `vd` and of the chunk-start state (its state was off by up to 2.7e-3 of the maximum at 512 tokens).
- Workspace is 487 MiB at 4,096 tokens and 974 MiB at 8,192. `gdp 1 4 19 64 512` checks both numeric paths;
  `gdp bench` measures core and front independently.

### Sparse attention (`smqa_attend`)

Each member takes 8 heads of one token and one of the 16 slices. The 8 heads' scores share one vector (the order a
butterfly reduction leaves them in). The epilogue spreads l and lse to VLM and finishes heads in a loop, which keeps
the code at 24.6 KB.

### Router (`moe_route`)

Two members per token. The first keeps 512 sigmoid scores in VLM; each of the 10 slots takes the lane maximum,
finds its first lane, and retires it. The loops stay rolled: decode runs it once per MoE layer, cold. The second
rounds the latent input, which the same FP32 GEMM produces beside the logits, to BF16 on another TPC. The GEMM's
weight (`moe::gate_down`) holds the latent rows of each 128 as even rows, then odd rows, the lane order of the
FP32 to BF16 convert. On random weights of the model's sizes, the MME gave each row of this GEMM the same bits
at every row count from 1 to 512; the rounded latent input equalled a BF16 GEMM's, and the logits equalled those
of a 512-row router GEMM (a separate router GEMM of fewer rows sums in another order).

The selection is a chain of lane reductions that each wait for the last, so more than half of its bundles are
empty. `moe_route_many` (the same source with `YAGE_ROUTE_GROUP 4`) takes four tokens through the chain side by
side, as a work list over the prompt's tokens. In a padded batch the sequences from `live` on get id -1 and weight
0, which the expert kernels skip.

### DSA selection

A page holds 16,384 keys in 64 blocks of 256.

- **Scores (decode and verify):** one query component is broadcast to two adjacent blocks, which always fit inside
  the physical page. The last pair uses the causal mask, and the reduction reads only pairs of vectors belonging
  to the original block count. Each block accumulates its 128 FP8 products in dimension order with FP32
  accumulators.
- **Registers:** keeping all 12 FP8 verification heads live would need 48 accumulator registers (there are 40).
  The per-query scan shares one broadcast between two blocks with 32 accumulators and takes two dimensions per
  iteration: 21 bundles with no VLM traffic in the MAC loop (tpc-clang 2.7.33). Four dimensions cause six VLM
  stores and six reloads in 51 bundles, and staging a block in VLM is slower (three-token DSA at 1M: 5.73 against
  4.64 ms across eight layers).
- **Top-k:** the high and low 16-bit halves of the FP32 order keys fit together in VLM. For each half, the last
  rejected threshold probe counts entries strictly above the final threshold, which saves two scans for the tie
  quota. The scans use four independent counters over groups of 16 vectors; full pages (128 vectors) and prefill
  merges (144 vectors) fit this grouping, and a remainder loop handles partial pages. An integer prefix count
  keeps the earliest ties. Without the 16-vector counts and block pairing the 1M decode scan takes 238.9 µs per
  layer instead of 203.0.
- **Page order:** a bit-reversed page order balances partially filled contexts; the reduction restores logical
  order.
- **Prefill** gathers one page at a time and uses native FP8 MME dots. One page keeps FP32 dots and can emit the
  membership mask directly. With several pages the BF16 dots of a page stay in SRAM between the GEMM and
  `dsa_reduce_bf`, which writes one BF16 score per key; `dsa_scores_sqz_bf` squeezes the candidates above the
  running threshold as pairs of keys and positions. `dsa_scores_merge4_bf` merges up to eight pages into the
  running top-K. BF16 dots and scores move about 12 of the 2,048 selected rows per query against the FP32 ranking
  (measured effect in [STATUS.md](STATUS.md)).
- **Check:** `smqa` compares every list and count of the fused TPC and prefill MME paths with the CPU reference,
  including queries crossing a 256-key block boundary on the last page of a reversed 64-page mapping.

### MME attention

- Within a page, DSA can emit membership directly from the same lanes as the compacted list. The list-only
  interface can reconstruct the mask with `smqa_mask`, accounting for a nonzero physical page and a partial count.
  For aligned contexts shorter than one page, QK and PV share one expanded copy of K and V. At 16,384
  positions and above, attention gathers selected rows per token. The one-page indexer still uses FP32 dots.
- The masked softmax declares its probability output `Access::Whole` to prevent Synapse slicing it for the PV
  GEMM; head and token parallelism stay in the TPC index space. Sliced, the same input gave differing and at times
  non-finite logits; whole, repeated runs agree, and the `teacher` comparison checks every row. The constraint
  costs about 5% of isolated 4,096-query attention time.
- `smqa_kv_gather` expands each token's selected rows for the QK and PV GEMMs, tiled by 64 rows so the outputs
  stay in SRAM. One pass yields K and V: a row costs two vector loads of its bytes and four `LD_G` broadcasts of
  its scales wherever it lies in the cache, and the row index is the only scalar global load, read four rows ahead
  ([scalar loads](GAUDI2.md)). The scales are powers of two, so the kernel reads them through a BF16 view, where the
  upper half of each FP32 scale is that scale in BF16 and needs no conversion: 97 bundles per four rows.
- Softmax stores `bf16(exp2(s - max))` and an FP32 inverse sum; the PV product stays FP32 through normalization.
- `smqa` reports mean and maximum absolute error divided by each head's peak magnitude over 128, alongside the
  split decode comparison: a relative error metric, not a count of adjacent BF16 values.
