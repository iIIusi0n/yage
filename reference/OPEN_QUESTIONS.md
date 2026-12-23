# Open questions and deviations

This file lists every place where the specs were ambiguous or wrong, or where the emulator makes a choice the
reference does not pin down. Fork paths are relative to the root of Mistral's vLLM fork (Mistral5-NemoChonk-Preview, commit 16916ca); `NV/` means
`vllm/models/mistral/mistral_large5/nvidia/`, and `FLA/` means `vllm/third_party/flash_linear_attention/ops/`.

## Settled from the source or the weights

### 1. Wide-residual read rounds twice before the norm

REFERENCE.md §2 states this and the emulator implements it. The fused kernel does three things:
- It rounds each read factor to the stream dtype: `factor.to(x.dtype)`, `NV/wide_residual.py:192-196`.
- It rounds the mix before the norm: `mix.to(w.dtype)`, `NV/wide_residual.py:77`.
- It applies `bf16(m · rsqrt(div_rn(Σm², D) + eps) · w)`.

The unfused fallback rounds at the same points: `read()` casts the factors to the stream dtype and runs a bf16 matmul
(`NV/wide_residual.py:441-447`).

### 2. FLA chunk state update uses the unrounded v_new

gdp.md §0.1 step 6 and its §9 pseudo-code round v_new to bf16 and then multiply by `exp(γ_last − γ)`. In the kernel,
`v_new` is stored to memory as bf16 for `chunk_fwd_o` (`FLA/chunk_delta_h.py:224-228`). The fp32 register value goes on
to the decay (`:236-239`) and is rounded once, after the multiply (`:290`), before the `k̂ᵀ v` update.

The emulator follows the kernel. The output path uses `bf16(v_new)`; the state path uses `bf16(v_new_fp32 · decay)`
(`gdp.py`, `core_chunked`). gdp.md §0.1 step 6 should be corrected.

### 3. RMSNorm single vs double rounding (moe_quant.md U2): single

In the text model only `routed_expert_norm` is affected; every other norm is the fused wide-read kernel. The emulator
rounds once. The reasoning:

1. At TP=1 the latent epilogue (`routed_expert_norm` + `routed_expert_up_proj`) runs inside the compiled decoder graph,
   on both the plain path (`NV/moe.py:450-451`) and the overlap path (`NV/model.py:637`). The overlap's side-stream
   epilogue only runs with an all-reduce to hide, and there is none at TP=1 (`NV/routed_moe_overlap.py:440-442`). The
   reference serve command does not pass `--enforce-eager`, so the graph is Inductor-compiled.
2. Under Inductor, CUDA's IR priority for `rms_norm` is `["native"]` (`vllm/platforms/cuda.py:773-800`). The native op
   is `x.to(bf16) * w` followed by `.to(bf16)` (`vllm/ir/ops/layernorm.py:10-21`), which is traced into a fused Triton
   kernel.
3. Inductor's Triton `to_dtype` emits the compute type, fp32, for an intermediate bf16 cast. The cast therefore
   disappears unless `emulate_precision_casts` is set: `torch/_inductor/codegen/triton.py`, `TritonOverrides.to_dtype`,
   `out_dtype = triton_compute_type(dtype)`, read in torch 2.16. The fork sets `emulate_precision_casts` nowhere (grep).
4. Without Inductor, the `vllm_c` kernel runs instead and also rounds once (`csrc/layernorm_kernels.cu:94`).

Residual risk: the fork pins torch 2.14, and the Inductor code read was 2.16. The elision has been the default since
`emulate_precision_casts` was introduced, so no difference is expected.

### 4. MXFP4 nibble order (moe_quant.md U1, REFERENCE.md §5 item 1): low nibble = even K index, confirmed on weights

Test: for each expert, correlate each hidden unit's input norm `‖W1[i,:]‖` (an N index, independent of the packing)
with its output norm `‖W2[:,i]‖` (a K index, permuted pairwise by the wrong nibble order).

- With low-nibble-first, the correlation is 0.35–0.99 over 4096 units. Sampled: 21 experts across blocks 3–33,
  highest in early layers.
- With high-nibble-first, it is −0.03 to +0.04, which is noise: the null standard deviation is 1/√4096 ≈ 0.016.

Trained MLPs keep per-unit input and output norms balanced, so only the correct order preserves this. The test
used `Checkpoint.tensors` and `dequant_mxfp4(..., low_nibble_first)` on experts 0, 137 and 400 of every fourth MoE
block; its script is not in the package.

End to end, on the raw prompt "The capital of France is", low-nibble-first gives a prompt NLL of 4.604 nats/token
and top-1 " Paris" (p = 0.75); high-nibble-first gives 5.516 and " a" (p = 0.18). `run.py --nibble-order` repeats
the comparison.

### 5. MXFP8 `qscale_weight` rule

On every load the emulator checks two things:
- every scale is a positive power of two (an error otherwise);
- `qscale == 2^ceil(log2(amax_block/448))` (counted and reported).

A full forward pass loads all 104 MXFP8 tensors, 38,535,168 scale blocks, and finds 0 mismatches. So the trainer's
quantizer rule holds for every block, all-zero blocks excluded, and `|W/s| ≤ 448` everywhere: the load-time clamp never
fires.

### 6. Checkpoint dtypes the specs left open

These were read from the shard headers:
- The read, write and retention logits, `A_log` and `dt_bias` are BF16. vLLM holds them as fp32 parameters, which is
  an exact upcast.
- `router_biases` and `qscale_weight` are F32.
- All norm weights and biases are BF16, including the indexer's `q_input_norm`/`k_norm` (sparse_mqa.md U7).
- The indexer amax floors and the KV-cache scale floor are absent from `params.json`, so they are 0.0
  (`vllm/transformers_utils/configs/mistral.py:607-615`; sparse_mqa.md U8).

### 7. Router slot order and ties

`_sigmoid_bias_topk_kernel` (`NV/moe.py:50-100`) ranks by a packed key, `(ordered bits of s + bias) << 32 | (E−1−id)`.
- Ties go to the lower expert id.
- A NaN key becomes +inf.
- Slots come out in descending key order, on both the bitonic and the iterative path.

Slot order fixes the FMA order of the combine. The weights are `sigmoid(logit) / Σ · routed_scale` over the selected
slots; only the lane order of that sum is unreproducible.

## Choices where the reference is not deterministic or not reproducible

### 8. Top-k ties and order (sparse_mqa.md U3)

For contexts longer than 2048, the emulator keeps the 2048 highest scores. Ties at the cutoff go to the lower position,
and the selected positions are attended in ascending order. On the GPU both the tie winners and the output order are
atomic-order dependent (`csrc/attention/dsa/topk/top_k_per_row.cu:229-283, 370-371`). The order matters only through
the online softmax's per-tile max and the bf16 rounding of p. Contexts of 2048 or less are dense in position order,
which matches the GPU exactly.

### 9. GDP prefill chunk boundaries (gdp.md §0.1)

The emulator treats the prompt as one scheduled piece, so 64-step chunks start at the first token. The server restarts
chunks at every scheduled prefill piece: chunked-prefill budget and prefix-cache split points. Long prompts, or prompts
with cached prefixes, therefore differ from the server in the last bits. `--gdp-prefill recurrent` gives the
split-independent FP32 result.

For scale, here is the chunk path against the recurrence on the 6-token raw prompt (`nemochonk_ref.compare`):
- Streams after block 0 are 71% bit-equal; after block 39, 9%.
- Logits differ by 3.9% relative RMS, with KL 2.1e-3 and the same top-1 at every position.

A legitimate kernel-path choice therefore moves the logits by about this much.

### 10. Decode kernels

- **GDP.** Decode uses the FLA `fused_recurrent` op order. Hopper probably runs FlashInfer Cake instead
  (`NV/gdp.py:910-928`). Cake does the same fp32 math with approximate intrinsics and a width-dependent reduction split
  (gdp.md U1).
- **Sparse attention.** Prefill and decode both use the dequantized-K/V form with one split. The real decode kernel
  sums the two 128-wide halves of q·K separately, each scaled by its own power of two (`NV/sparse_mqa_triton.py:185-197`).
  It also splits the index list over SMs, depending on batch size (sparse_mqa.md §5.4). Both are summation-order effects.
- **Batching.** With MTP, generated tokens are verified in 4-token windows through the decode kernels. The emulator
  decodes one token at a time. The per-token math is the same.

### 11. Transcendentals, divides and FMA

- Triton's `exp2`, `rsqrt`, `sigmoid` and `tanh`, Humming's `tanhf`, and `div.full.f32` are approximate on the GPU. The
  emulator uses torch's CPU implementations.
- `pow2_ceil_scale` divides with IEEE division. It differs from the GPU only when `amax` has mantissa exactly 1.75
  (sparse_mqa.md U4).
- The GPU contracts the MoE combine to FMA (Triton `enable_fp_fusion` defaults to on), and the wide-residual kernel
  calls `tl.fma` explicitly. The emulator computes them in fp64 (exact product, one fp64 sum) and rounds to fp32.
  That equals a true fp32 FMA except in rare double-rounding ties.

## Not implemented

- **MTP drafting.** `run.py --mtp` runs the MTP layer teacher-forced over the prompt, but the emulator does not
  decode speculatively: accepted tokens follow the target distribution whatever the drafts are (REFERENCE.md §4).
- **The llguidance grammar.** The server applies it to every chat request (REFERENCE.md §5 item 6). Unconstrained
  greedy decoding can therefore differ from the server around `[THINK]`/EOS.
- **Sampling.** Only greedy decoding.
