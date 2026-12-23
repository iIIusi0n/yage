# NemoChonk-Nano-95B-A7B: what the reference does

A one-page summary of how Mistral's reference vLLM fork serves the model, and the numeric contract Yage must
reproduce.

- **Reference code:** Mistral's vLLM fork (Mistral5-NemoChonk-Preview), commit 16916ca, read only. Nano runs through
  `vllm/models/mistral/mistral_large5/nvidia/`.
- **Ground truth:** the fork's **Hopper (SM90, H100/H200, TP=1)** path.
- **Details and file:line citations:** the five specs in `notes/`.

| Spec | Covers |
|---|---|
| [notes/gdp.md](notes/gdp.md) | GDP linear attention: projections, conv, gates, DeltaProduct recurrence, FLA chunk prefill rounding |
| [notes/sparse_mqa.md](notes/sparse_mqa.md) | Sparse MQA, DSA indexer, FP8 KV/indexer caches, top-k |
| [notes/moe_quant.md](notes/moe_quant.md) | Router, latent MoE, dense/shared FFN, MXFP4/MXFP8 formats, precision of every linear, lm_head |
| [notes/mtp_tokenizer_api.md](notes/mtp_tokenizer_api.md) | MTP drafter, verification/rollback, tekken tokenizer, chat format, reasoning/tool parsers, API defaults |
| [notes/vision.md](notes/vision.md) | Pixtral encoder, image preprocessing, image token layout, projector |

## 1. The model at a glance

| Item | Value |
|---|---|
| Parameters | 95.2B total, 6.7B active per token (5.95B of them in matmuls, 0.81B in lm_head) |
| Checkpoint | 58.9 GiB, Mistral consolidated format (`params.json`, `tekken.json`, 4 safetensors shards) |
| Blocks | 72 sublayers → 40 blocks. Mixers: 32 GDP + 8 sparse MQA (blocks 3,7,12,17,22,27,32,36). FFNs: 28 latent MoE + 4 dense (blocks 0,1,38,39) + 8 none |
| Hidden | 3072, with 3 BF16 "wide residual" streams |
| GDP | 24 heads, qk 128, v 64, 3 Householder steps per token, conv 4, state [24,64,128] FP32 |
| Sparse MQA | 16 q heads × 256, 1 KV head, no positional encoding, scale 1/16. Indexer: 4 heads × 128, top-2048 |
| MoE | 512 experts, top-10, sigmoid + score-space bias, renormalised × 3.16. Experts run in a 768 latent (down → norm → experts → up), hidden 4096, clamped ReLU² (tanh clamp 16), no gate. Plus 1 shared expert (3072→4096→3072) |
| Vocab | 262,144 (tekken v15), untied embedding and head, fp32 logits |
| MTP | 1 sparse-MQA + MoE layer applied 3 times (3 draft tokens), shares embedding and lm_head |
| Vision | Pixtral, 30 layers × 2048, patch 14, 2×2 merge, images up to 1540 px |
| Context | 1,048,576 tokens |

### Block dataflow

All of this is in `model.py:306-690`. `read`/`write` act on the 3 streams; the logits are per block.

```
xn  = RMSNorm_in( Σ_s σ(read_s)·x_s )                       # mixer input
sc  = RMSNorm_sc( Σ_s σ(read'_s)·x_s )                      # MoE blocks only: shortcut read, taken BEFORE the mixer
u   = Mixer(xn)                                             # GDP or sparse MQA
x_s = bf16( x_s·(1 − 0.1·σ(−ret_s)) + u·2σ(write_s) )       # attention write
fi  = RMSNorm_ffn( Σ_s σ(read''_s)·x_s )
u   = Shared(fi) + Routed(sc)        (MoE)   |   Dense(fi)
x_s = bf16( x_s·retention + u·write )                       # ffn write; routed+shared summed in fp32
...
h   = RMSNorm( Σ_s σ(readout_s)·x_s ) ;  logits = fp32( h_bf16 · W_outᵀ )
```

The streams start as the token embedding repeated 3 times. Image rows replace the `[IMG]` embeddings before that.

## 2. Numeric contract (Hopper path)

Every Hopper matrix multiply is **BF16 × BF16 with FP32 accumulation**. The weights are dequantized exactly to BF16 inside the
kernel. **No activation is quantized, apart from the indexer and the attention KV cache.** Blackwell differs: it uses MXFP8
activations, W8A8/W4A8. Do not copy Blackwell code paths.

| Op | Weight in HBM | Effective weight | Output |
|---|---|---|---|
| Routed experts w1/w2 | MXFP4: e2m1, low nibble = even index, e8m0 per 32 along K | exact BF16 | BF16 per (token, expert) |
| MXFP8 linears: sparse-MQA qkv/o, indexer `wq_b`, shared expert, dense FFN, MTP linears | stored BF16 plus an F32 power-of-two scale per 1×32 | **`e4m3_rne(W/s)·s`, rounded at load.** About 94% of the stored BF16 values are *not* on that grid | BF16 |
| GDP projections, latent down/up, indexer `wk`+`weights_proj`, vision | BF16 | BF16 | BF16 |
| Router gate | BF16 | BF16 | **FP32**, never rounded |
| lm_head | BF16 | BF16 | **FP32** |

Rounding points that must be reproduced:

- **Routed experts:** `h=bf16(W1·z)`, `c=bf16(16·tanh(h/16))`, `a=bf16(max(c,0)²)`, `o=bf16(W2·a)`, then
  `y=bf16(Σ_k fp32(o_k)·w_k)` in slot order.
- **Shared/dense FFN:** a single rounding, `a=bf16(relu(16·tanh(h/16))²)`.
- **Router:** `s=σ(logit)` in fp32; selection uses `key=s+bias`, with ties going to the lower expert id. Weights are
  `w=s/Σs·3.16` and use the bias-free s.
- **Wide residual** (fused kernel, `wide_residual.py:58-237`): a read rounds twice. The factor `bf16(σ(l_s))` and the mix
  `m = bf16(Σ_s fma(factor_s, x_s))` are rounded; then `bf16(m·rsqrt(Σm²/H + eps)·w)` in fp32. A write is
  `bf16(fma(update, 2σ(w), x·fma(σ(−r), −0.1, 1)))` with fp32 factors. `update = fp32(routed) + fp32(shared)` and is not
  rounded.
- **GDP:**
  - Conv: fp32 products, then BF16 + SiLU.
  - Normalisation: L2 norm with eps 1e-6 on the sum of squares; q is scaled by 128^-½; β = σ, with no ×2.
  - Decay: `g = −exp(A_log)·softplus(x+dt_bias)`.
  - Recurrence per token: decay the state once, then apply 3 Householder delta steps.
  - Output: `o·silu(gate)`, then RMSNorm per 64-channel group, then BF16.
  - Prefill on Hopper is FLA's `chunk_gated_delta_rule` over 64-*step* chunks, with BF16 intermediates (q̂, k̂, (I+A)⁻¹, chunk
    states). Decode is an FP32 recurrence. See `notes/gdp.md` §0.1.
- **Sparse MQA:** K and V are written to the FP8 cache before attention, so prefill also attends to quantized K/V.
  - Cache row: 528 B per token per layer. K and V are e4m3, with one fp32 power-of-two scale per 128 values
    (`2^ceil(log2(amax/448))`).
  - Attention: online softmax in base 2. P is rounded to BF16 for the P·V product; the denominator stays FP32.
- **Indexer:**
  - `q = wq_b(LayerNorm(xn))`; `k = LayerNorm(wk·xn)` rounded to BF16.
  - Both are quantized to e4m3 with power-of-two scales: per (token, head) for q, per token for k.
  - `score = Σ_h w_h·s_q·2^-4.5·relu(q8·k8)·s_k` in FP32. It is causal and includes the token itself.
  - Contexts of 2048 tokens or fewer are dense. This is the **only real FP8 matmul on Hopper**.

What "exact" can and cannot mean:

- **Reproducible:** every quantization and rounding *point* above.
- **Not reproducible:** fp32 accumulation order in tensor-core GEMMs, Triton's approximate exp/rsqrt/div, `tanhf` ulps, top-k
  ties at the cutoff, and FLA chunk boundaries, which depend on the reference scheduler's prefill splits.
- **So exactness is judged by:** op-level bit-exactness against an emulator wherever the op is elementwise, and
  tolerance/agreement metrics for GEMM chains (see `docs/ARCHITECTURE.md` §7).

## 3. State per sequence

| Item | Size |
|---|---|
| Sparse-MQA KV (8 layers, fp8 + scales) | 528 B/token/layer |
| Indexer K cache (8 layers, e4m3 + fp32 scale) | 132 B/token/layer |
| Total at 1M tokens | **4.9 GiB** |
| MTP layer cache | +0.5–0.6 GiB at 1M (dtype unverified) |
| GDP | FP32 state 24 MiB/sequence + BF16 conv tail (last 3 + speculative rows). The reference keeps 4 snapshots for MTP rollback |

## 4. Serving behaviour to match

- **Reference command:** `vllm serve ... --tokenizer-mode mistral --config-format mistral --load-format mistral`
  `--speculative-config '{"method":"mtp","num_speculative_tokens":3}' --reasoning-parser mistral --tool-call-parser mistral`
  `--enable-auto-tool-choice --max-model-len 1048576`.
- **reasoning_effort:** low, high or max, **default "high"** (the model card is right; the fork README's "low" is wrong). It is
  sent as JSON inside `[MODEL_SETTINGS]` before the first `[INST]`. No default system prompt.
- **Sampling defaults:** temperature 1, top_p 1, min_p 0. The client must send the recommended `min_p=0.005`.
- **Output:** reasoning goes in `[THINK]...[/THINK]` and is returned as `message.reasoning`. Tool calls use `[TOOL_CALLS]`; ids
  are 9 alphanumerics. An llguidance grammar is applied to every chat request (not implemented in Yage).
- **MTP:** drafts are greedy. A draft is accepted when `p_target(d) > u`; on rejection the token is resampled with d masked out.
  The output distribution does not depend on the drafter, so the drafter may be approximated freely.
- **Images:**
  - Resize: aspect-preserving downscale to ≤1540, then `cv2.INTER_AREA` to multiples of 28 (mistral-common ≥ 2.0.0rc1).
  - Normalisation: CLIP mean/std.
  - Tokens: `([IMG]*cols + [IMG_BREAK])*rows`, with the last token replaced by `[IMG_END]`.

## 5. Settled and open items

Settled (details in `reference/OPEN_QUESTIONS.md`):

1. **MXFP4 nibble order:** the low nibble is the even K index, confirmed on the weights.
2. **Gaudi2 FP8 range:** `fp8_143` saturates at 240, not 448. Yage keeps the K/V caches' raw e4m3 bytes and decodes
   them exactly in the TPC (`tpc/fp8.h`); the indexer's keys and queries are native `fp8_143` with power-of-two
   scales, scored with FP32 dots, or BF16 dots for prompt steps over several cache pages (`ARCHITECTURE.md` §2).
3. **RMSNorm rounding:** one rounding for `routed_expert_norm`, the only text-model norm outside the fused wide-read
   kernel. The vision norms round twice (the eager form, `notes/vision.md` §3.2 and §9).
4. **MTP caches:** `fp8_ds_mla` like the target's, following the shared `cache_config` (`notes/mtp_tokenizer_api.md`
   §A.5); not observed at runtime, and drafts do not change the output distribution either way.

Open:

5. Whether Hopper decodes GDP with FlashInfer "Cake" or FLA's recurrent kernel. Both are FP32 recurrences that differ
   only in summation order and intrinsics.
6. The llguidance grammar applied to chat requests (not implemented in Yage).
