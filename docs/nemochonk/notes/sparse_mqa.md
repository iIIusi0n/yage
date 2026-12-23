# Sparse MQA attention + DSA indexer: implementable spec for Mistral 5 Nano (NemoChonk-Nano-95B-A7B)

Reference: Mistral's vLLM fork (Mistral5-NemoChonk-Preview, commit 16916ca). Read-only
analysis, nothing was run. All paths are relative to the repo root. Short names used below:

| alias | path |
|---|---|
| `smqa.py` | `vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py` |
| `smqa_triton.py` | `vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_triton.py` |
| `smqa_fp8.py` | `vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py` |
| `indexer.py` | `vllm/models/mistral/mistral_large5/nvidia/indexer.py` |
| `model.py` | `vllm/models/mistral/mistral_large5/nvidia/model.py` |
| `wide_residual.py` | `vllm/models/mistral/mistral_large5/nvidia/wide_residual.py` |
| `sai.py` | `vllm/model_executor/layers/sparse_attn_indexer.py` |
| `topk.py` | `vllm/model_executor/layers/indexer_topk.py` |
| `idx_backend.py` | `vllm/v1/attention/backends/mla/indexer.py` |
| `sparse_utils.py` | `vllm/v1/attention/backends/mla/sparse_utils.py` |
| `cfg_mistral.py` | `vllm/transformers_utils/configs/mistral.py` |
| `cfg_models.py` | `vllm/model_executor/models/config.py` |
| `lin_init.py` | `vllm/model_executor/kernels/linear/__init__.py` |
| `deep_gemm.py` | `vllm/utils/deep_gemm.py` |
| `attn_layer.py` | `vllm/model_executor/layers/attention/attention.py` |
| `top_k_per_row.cu` | `csrc/attention/dsa/topk/top_k_per_row.cu` (siblings `cooperative_topk.cuh`, `persistent_topk.cuh`, `sampled_topk.cuh` in the same dir) |
| `dsa_cache.py` | `vllm/models/kimi_k3/common/dsa_cache.py` (the ML5 indexer cache uses `KimiK3IndexerBackend`, `indexer.py:26-27, 564-567, 639`) |
| `layer_pattern.py` | `vllm/models/mistral/common/layer_pattern.py` |
| `fp8_scales.py` | `vllm/models/mistral/mistral_large5/nvidia/fp8_scales.py` |
| `mxfp8/*.py` | `vllm/model_executor/kernels/linear/mxfp8/` |
| `humming/*.py` | `vllm/model_executor/layers/quantization/utils/humming/` |
| `mxfp8_utils.py`, `quant_utils.py`, `marlin_utils_fp8.py` | `vllm/model_executor/layers/quantization/utils/` |
| `fused_mqa_topk.py` | `vllm/model_executor/kernels/attention/dsa/fused_mqa_topk.py` |
| `mtp.py` | `vllm/models/mistral/mistral_large5/nvidia/mtp.py` |

Nano constants used by this mixer (params.json → HF config, `cfg_mistral.py:598-634`):

| symbol | value | where |
|---|---|---|
| D | 3072 | hidden_size |
| H (query heads) | 16 | n_heads |
| Hkv | 1 (MQA) | n_kv_heads; asserted in `smqa.py:456-457` |
| dh (q/k/v head dim) | 256 | head_dim; `smqa.py:90, 463-464` |
| softmax scale | 256^-0.5 = 0.0625 exactly | `smqa.py:757`, passed to `Attention` at `smqa.py:780-791` |
| indexer heads Hi | 4 (padded with zero heads to 32 for DeepGEMM) | dsa.n_heads; `indexer.py:585, 589-591, 82-89` |
| indexer head dim di | 128 | dsa.head_dim; asserted `indexer.py:186, 388` |
| top-k | 2048 | dsa.topk; `indexer.py:587` |
| indexer LayerNorm eps | 1e-6 | dsa.norm_eps → `indexer_norm_eps`; `indexer.py:606` |
| indexer q/k amax floors | 0.0 | `cfg_mistral.py:610-615` (`or 0.0` when the key is absent; these override the 1e-10 defaults in `indexer.py:55-56, 592-605`) |
| KV-cache scale floor | 0.0 | `cfg_mistral.py:607-609`; `smqa.py:500-503` |
| sparse blocks | 3,7,12,17,22,27,32,36 (8 of 40 blocks, each with its own indexer, sharing "full") | given in the task brief (from params.json, not re-read here); parsed into `index_topk_pattern` by `cfg_mistral.py:618-634`; "F" → own indexer, `layer_pattern.py:105-108` |

Keys `dsa.rope_head_dim`, `dsa.match_nope`, `dsa.ssmax_scaling` are either never read by the ML5 path
(`cfg_mistral.py:598-617` reads only topk/n_heads/head_dim/norm_eps/fp8_indexer/fp8_kv_cache/floors/ssmax/sharing) or
stored but never consumed by Nano (`indexer_ssmax_scaling` is read only by the separate `vllm/models/mistral/nvidia/indexer.py:127-131`
model, never under `vllm/models/mistral/mistral_large5/`; grep `ssmax` there: zero hits). The quantization keys
`quantize_attn_projections` and `quantize_kv_a` are read nowhere in `vllm/` (grep: zero hits). `quantize_indexer_q_projection`
is read at `cfg_mistral.py:328-329`. Its default is **False** (which would exclude `wq_b` → BF16), but Nano's params.json
sets it to `true` (quoted in the task brief), so `wq_b` is MXFP8. `nope` must equal `"nope"` (`cfg_mistral.py:522`).

---

## 0. Hopper numerics (the designated ground truth)

The fork serves Nano at TP=1 on one H100/H200 (README.md:82) and on Hopper runs "sparse-MQA through Triton
kernels" (README.md:86, 154-156). MTP with 3 speculative tokens is the recommended launch (README.md:182, 215).
The KV cache defaults to `fp8_ds_mla`, block 64, on every CUDA device, Hopper included (`cfg_models.py:2121-2130`,
README.md:213). On SM90 one sparse-MQA sublayer runs as follows.

| stage | Hopper (SM90) op | precision | cite |
|---|---|---|---|
| mixer input `xn` | BF16 RMSNorm(input_layernorm) of the wide-residual read. **Not pre-quantized**: the read for an indexer-bearing sparse block has no `linear`, so the fused read returns `(normed, normed)` | BF16 | `model.py:430-434, 491, 530`; `wide_residual.py:529-541, 560-576` |
| `qkv_proj` (= cat(wq,wk,wv), [4608, 3072]) | ModelOpt MXFP8 linear method run as **W8A16**: Humming MXFP8 kernel (preferred on SM90 if installed) else Marlin MXFP8. Activations stay BF16; weights are the MXFP8-rounded checkpoint weights | weight = e4m3(W/s)·s with s = 2^e per 1×32; BF16 × BF16, FP32 accumulate, BF16 out | §1.2 |
| q/k norm, RoPE | **none** | — | `smqa.py:796-813` |
| indexer `q_input_norm` | `F.layer_norm` (weight+bias) on `xn` | FP32 math, BF16 out | `indexer.py:608, 658`; `layernorm.py:218-268` |
| indexer `wq_b` [512, 3072] | MXFP8 W8A16 (same kernel choice as qkv_proj) | BF16 out | `indexer.py:609-615`; `cfg_mistral.py:328-329` |
| indexer `wk`‖`weights_proj` [128+4, 3072] | one **unquantized BF16** GEMM on `xn` | BF16 out | `indexer.py:616-623, 661-662`; `model.py:1183-1189` |
| indexer `k_norm` + K quant + cache write | fused Triton kernel: LayerNorm in FP32 → round to BF16 → per-token power-of-two scale → e4m3 | e4m3 + FP32 scale per token | `indexer.py:299-361, 674-682` |
| indexer Q quant + weight fold | fused Triton kernel: per (token, head) power-of-two scale → e4m3; `w_eff = w·s_q·(128^-0.5·4^-0.5)` | e4m3 + FP32 weights | `indexer.py:108-166, 665-672` |
| index scores | DeepGEMM SM90 `fp8_mqa_logits` (prefill) / `fp8_paged_mqa_logits` (decode) | FP8 MMA, **FP32 logits** (Hopper default), FP32 weights, FP32 per-token K scale | `sai.py:1018-1033, 1231-1247`; `cfg_models.py:74-84`; `deep_gemm.py:694-739` |
| top-k | prefill: `top_k_per_row_prefill` (radix select, FP32); decode: `cooperative_topk` (≤64 rows) else `persistent_topk` | exact FP32 ranking; ties at the cutoff implementation-defined | `topk.py:325-342, 432-475`; `top_k_per_row.cu` |
| K/V cache write (before attention) | Triton `write_fp8_rows`: per 128 values, power-of-two scale, e4m3 | 528-byte row | `smqa.py:531-547`; `smqa_fp8.py:21-113` |
| sparse attention, decode (and short prefills over long contexts) | Triton `triton_sparse_mqa_fp8_fwd` directly on FP8 rows | BF16 Q, FP8→BF16 K/V (exact), BF16 MMA FP32 acc, P rounded to BF16, FP32 l, BF16 out | `smqa.py:484-490, 614-629`; `smqa_triton.py:124-215` |
| sparse attention, prefill | dequantize the context rows into a BF16 workspace (exact), then Triton `triton_sparse_mqa_fwd` | same as above (math-identical up to summation order) | `smqa.py:630-643`; `smqa_triton.py:62-120, 678-712` |
| `o_proj` (= wo, [3072, 4096]) | MXFP8 W8A16 | BF16 out | `smqa.py:759-767, 812` |

**Where Blackwell (SM100) differs** (not ground truth, listed so nobody copies it by mistake):
1. MXFP8 linears run true **W8A8**: activations are quantized to MXFP8 (1×32 blocks, E8M0 scale) by FlashInfer
   `mxfp8_quantize` and fed to FlashInfer CuTe-DSL/CUTLASS `mm_mxfp8` (`flashinfer.py:118-150, 208-240` under
   `vllm/model_executor/kernels/linear/mxfp8/`; `mxfp8_utils.py:296-326`). Dense BF16 linears use the FlashInfer
   CuTe-DSL BF16 GEMM (`cfg_models.py:2271-2273`).
2. Sparse attention uses vLLM's FlashMLA SM100 sparse-MQA kernels in a source build, else the same Triton kernels
   (`smqa.py:143-166, 472-490`); prefill crossover is 256 rows/query instead of 160 (`smqa.py:97-111`).
3. Indexer: K-cache scales are stored as four equal packed UE8M0 bytes (same value), head weights are cast to the
   logits dtype, which defaults to **BF16** on SM100 (BF16 reduction and BF16 logits) (`deep_gemm.py:694-739`,
   `cfg_models.py:74-84`); prefill top-k uses DeepSelect on BF16 logits (`topk.py:186-193, 312-323`), and long
   prefill rows (≥64K keys for top-2048) can use the fused MQA+top-k kernel (`fused_mqa_topk.py:29-32, 47-88`).

### 0.1 Why the attention projections are W8A16 on Hopper (not W8A8, not BF16)

1. params.json quantization is OCP MXFP8 (`fp8_e4m3`, BLOCK, (1,32), ue8m0) → ModelOpt `quant_algo: MXFP8` with
   `exclude_modules = ["*lm_head", "*output"]` (+ `*self_attn.indexer.wq_b` only if `quantize_indexer_q_projection`
   is false) (`cfg_mistral.py:277-340`). README.md:212 confirms Nano is served as "MXFP8 trunk + MXFP4 routed experts".
   Sparse-MQA projections have `qscale_weight` tensors, so they are not excluded by
   `exclude_ml5_modules_without_fp8_scales` (which only targets the BF16 DeltaNet/GDP mixers and latent-MoE projections,
   `fp8_scales.py:5, 42-75`; the loader fails if an MXFP8 target lacks its scale, `model.py:1024`).
   Per the checkpoint tensor list in the task brief: `wq/wk/wv/wo` and indexer `wq_b` carry `qscale_weight`
   (`[N, K/32]` F32); indexer `wk` and `weights_proj` do not (I did not reopen the checkpoint myself).
2. The linear spec is `(weight=kMxfp8Static, activation=kMxfp8Dynamic)` (`modelopt.py:3551-3554`), dispatched to
   `init_mxfp8_linear_kernel` (`modelopt.py:3176-3181`).
3. CUDA candidates in order: FlashInferCutedsl, FlashInferCutlass, Marlin, B12x, Emulation, Humming, FlashInferTrtllm,
   Torch (`lin_init.py:611-621`). On SM90 `prioritize_humming` moves Humming directly ahead of Marlin
   (`lin_init.py:465`; `humming/priority.py:11-48`, `_HUMMING_PREFERRED_CAPABILITIES = {90}`). The two FlashInfer kernels
   need SM100 (`mxfp8/flashinfer.py:71-80, 167-177`).
4. Humming on SM90: the requested MXFP8 input schema is groupwise 8-bit but not "mxfp8" (that needs SM≥100), so
   `check_and_fallback_input_schema` returns the default 16-bit input schema: **activations are not quantized**
   (`humming/schema.py:396-420`; executed key read by `mxfp8/humming.py:55-59`). Marlin MXFP8 is "W8A16"
   with executed activation key `None` (`mxfp8/marlin.py:18-44`). Running a requested W8A8 as W8A16 is an allowed
   fallback (warning only) unless `VLLM_STRICT_QUANT_SCHEME=1` (default 0) (`quant_utils.py:366-393`; `envs.py:215`).
5. Weights: the checkpoint BF16 weight W and FP32 `qscale_weight` s (power of two, one per 1×32 block along K) are
   turned into e4m3 values at load: `q = e4m3_RNE(clamp(W.float() / s, ±448))`, scale kept as E8M0
   (`model.py:152-181, 939-975`; power-of-two check `model.py:133-149`). The effective weight in every GEMM is
   `W_eff = q·s`, exactly representable in BF16, so Hopper W8A16 computes `y = bf16(Σ_k x[k]·W_eff[n,k])` with FP32
   accumulation (Humming `use_f16_accum` default false, `humming/linear.py:224-231`, `envs.py:212`).
   UNVERIFIED: Humming is an external package (not in this repo); I could not read its dequant/accumulation code.
   Marlin dequant (`marlin_utils_fp8.py:358-450`) is exact for power-of-two scales barring BF16 under/overflow.

### 0.2 Bit-exactness caveats you cannot engineer away

- GEMM, MMA and DeepGEMM summation orders are kernel-internal; Hopper FP8 WGMMA (used by DeepGEMM for index scores)
  is known to accumulate with reduced internal precision. UNVERIFIED: exact DeepGEMM SM90 accumulation behaviour
  (source not vendored; `cmake/external_projects/deepgemm.cmake` only fetches it).
- Top-k ties at the 2048th value are resolved in atomic/thread order (§4.3): nondeterministic even on Hopper.
- For contexts > 2048 the order of selected rows is unspecified (§4.3), and the attention kernel rounds P to BF16
  relative to a *running* per-64-row-tile max (§5.2), so the output's last bits depend on that order and on the
  split-K count, which depends on batch size and SM count (§5.4).
- Prefill and decode for the same token use different kernels (workspace BF16 kernel vs FP8 kernel; non-paged vs paged
  DeepGEMM logits), and MTP verification tokens take the decode kernels.
- Triton `tl.exp2`, `tl.rsqrt`, `tl.log2` are hardware approximations; Triton FP32 `/` is `div.full.f32`
  (confirmed by the in-repo comment "`div.full.f32`: Triton's FP32 `/`", `vllm/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov_cute.py:302-303`).

So "exact match" is achievable for: dtypes, quantization formats, scale rules, rounding points, selection *rule*;
not for every last bit. Recommended Gaudi policy: IEEE FP32 everywhere the reference is FP32, RNE at the listed
BF16/FP8 rounding points, deterministic tie-break (document the choice).

---

## 1. Attention projections

### 1.1 Structure
- **Fused qkv_proj: yes.** `QKVParallelLinear(hidden=3072, head_dim=256, heads=16, kv_heads=1, bias=False,
  quant_config)` (`smqa.py:740-749`); checkpoint `wq/wk/wv` are stacked as shards "q","k","v"
  (`model.py:1042-1048, 1180-1182`). Output `[T, 4096 | 256 | 256]` split into q `[T,16,256]` (head h = columns
  h·256..h·256+255), k `[T,256]`, v `[T,256]` (`smqa.py:801-802`, `attn_layer.py:597-603`).
- **No q/k norm**, no bias, no gate (`smqa.py:721-813`; the checkpoint has no such tensors).
- **Positional encoding: truly none (NoPE).** The layer's forward takes no `positions` (`smqa.py:796-813`); the class
  docstring says "(NoPE)" (`smqa.py:718-719`); config requires `nope == "nope"` (`cfg_mistral.py:522`). The indexer
  is also NoPE (`indexer.py:571`). No ALiBi, no sliding window (`smqa.py:446-447`).
- **Softmax scale**: `head_dim**-0.5 = 1/16` (`smqa.py:757`). The kernels use `sm_scale_log2 = float(0.0625) * LOG2E`
  (`smqa_triton.py:823`, `LOG2E = 1.4426950408889634` in `vllm/triton_utils/__init__.py:43`), passed as an FP32
  kernel argument, and compute `exp2(qk·sm_scale_log2 − max)`.
- **No sink, no softcap, no temperature/SSMax**: softcap rejected (`smqa.py:448-449`); `attn_sink` must be None
  (`smqa_triton.py:754-756`); `softmax_tanh_gating` only feeds the LM-head logits processor (`model.py:1067-1070`);
  `indexer_ssmax_scaling` is never read.
- **Query is not quantized** before attention: `SparseMQAImpl` leaves `supports_quant_query_input=False`
  (default, `vllm/v1/attention/backend.py:852`), so `Attention.query_quant` stays None (`attn_layer.py:523-546`);
  the Triton kernels assert BF16 q (`smqa_triton.py:761`).
- **o_proj**: `RowParallelLinear(4096 → 3072, bias=False, quant_config)` (`smqa.py:759-767`), called on the BF16
  attention output `[T, 4096]` (`smqa.py:811-812`; `sp_residual.py:92-105` is a plain `linear(x)` outside SP).

### 1.2 Precision
Hopper: MXFP8 weights, BF16 activations (W8A16), FP32 accumulate, BF16 out — for qkv_proj, o_proj and indexer
wq_b (§0.1). Blackwell: true MXFP8 W8A8 with dynamic activation quant per 1×32 block. For reference, the torch
definition of that activation quant (`mxfp8_utils.py:40-87`): `amax = max(|x_block|, FLT_MIN)`,
`e = clamp(ceil(log2(amax/448)) + 127, 0, 254)`, `x_q = e4m3(x / 2^(e−127))`. UNVERIFIED: FlashInfer's CuTe-DSL
`mxfp8_quantize` (what SM100 actually runs) could not be inspected.

---

## 2. KV cache format (`kv_cache_dtype = "fp8_ds_mla"`, default)

### 2.1 Row layout (one row per token, K and V separate halves of one row)
528 bytes per token (`smqa_fp8.py:5-8, 16`; `smqa.py:216-220`):

| bytes | content |
|---|---|
| 0..127 | K[0:128] e4m3fn |
| 128..255 | K[128:256] e4m3fn |
| 256..383 | V[0:128] e4m3fn |
| 384..511 | V[128:256] e4m3fn |
| 512..527 | 4 × FP32 dequant scales `[sK0, sK1, sV0, sV1]` (each a power of two or 0) |

Writer: scale slots `part*2 + group` (`smqa_fp8.py:45, 66`); reader: `+0,+4,+8,+12` after byte 512
(`smqa_triton.py:171-183`). Scale granularity is **per token, per 128-element half of K and of V** (4 scales/token).
Not per-token-global, not per-32.

Paging: rows are grouped in blocks of `block_size` tokens (default 64, must be a multiple of 64,
`cfg_models.py:2129-2130`, `smqa.py:204-209`; hybrid packing with GDP states may enlarge it, `indexer.py:492-519`).
Token at request position p lives at flat row `block_table[p // B] * block_stride_rows + p % B`
(`sparse_utils.py:88-107, 196-205`). Layout only; no numeric effect.

### 2.2 Quantization (`_write_fp8_rows_kernel`, `smqa_fp8.py:36-66`)
For each token and each of the 4 groups g of 128 values (x = BF16 k or v from qkv_proj, converted to FP32):
```
amax  = max(max_i |x_i|, amax_floor)        # amax_floor = 448 * dsa_fp8_kv_cache_scale_floor = 0   (smqa_fp8.py:54, 108)
s     = amax / 448.0                         # FP32; Triton '/' = div.full.f32 (approx), see U4
s     = bits_to_f32((f32_to_bits(s) + 0x7FFFFF) & 0x7F800000)   # round UP to a power of two (smqa_fp8.py:57-59)
inv   = (s == 0) ? 0 : 1.0 / s               # smqa_fp8.py:60
q_i   = e4m3fn_RNE(clamp(x_i * inv, -448, 448))                  # smqa_fp8.py:61 (Triton fp32->fp8e4nv, default RTNE)
store q (bytes) and s (FP32)
```
The bit trick yields the smallest power of two ≥ s (s already a power of two stays; s = 0 stays 0; subnormal s
→ 2^-126). Because s ≥ amax/448, |x·inv| ≤ 448 and the clamp only guards rounding. Floor = 0 (config), so an
all-zero group stores s = 0 and zeros.

### 2.3 Dequantization in attention
- FP8 kernel: loads e4m3 → BF16 (exact), computes `qk = (dot(q[0:128], K0) * sK0 + dot(q[128:256], K1) * sK1) *
  sm_scale_log2` and `acc_half += dot(bf16(p * sV_half), V_half)` (`smqa_triton.py:185-213`). Because scales are
  powers of two this is math-identical to dequantizing first (the docstring says so, `smqa_triton.py:144-150`).
- Workspace path: `bf16(e4m3_value * s)` per element (exact), written to a BF16 `[K|V]` workspace
  (`smqa_triton.py:678-712`), then the BF16 kernel (`smqa_triton.py:62-120`).

### 2.4 Is the current token's K/V quantized before it is attended to? **Yes, in prefill and decode.**
`MistralSparseMQABackend.forward_includes_kv_cache_update = False` (`smqa.py:176`), so `Attention.forward` first
calls `unified_kv_cache_update` → `do_kv_cache_update` → `write_fp8_rows` for all new tokens, and only then
`unified_attention_with_output` (`attn_layer.py:606-640, 843-863`; `smqa.py:531-547`). The attention kernels read
K/V exclusively from the cache (or the workspace dequantized from it, `smqa.py:630-643`); the `key`/`value`
arguments of `forward` are never read (`smqa.py:560-644`). So every attended K/V, including the token's own, is the
FP8-quantized value.

(BF16 cache alternative, `--kv-cache-dtype bfloat16`: rows `[K bf16 | V bf16]`, 1024 B, written by
`reshape_and_cache_flash`, `smqa.py:548-558`. Not the default.)

---

## 3. Indexer

Constructed per sparse layer (`smqa.py:769-778`; `indexer.py:570-655`). Input `hidden_states` = `xn`, the same
BF16 normed tensor that feeds qkv_proj (`smqa.py:803-810`, `model.py:491, 530`). On CUDA with head_dim 128 and no
PCP the fused FP8 path is used (`indexer.py:627-632, 664-683`); formulas below are that path.

### 3.1 Projections
```
qn  = LayerNorm(xn; gamma_q, beta_q, eps=1e-6)          # q_input_norm, D=3072, WITH bias (indexer.py:608, 658)
qi  = wq_b(qn)          -> [T, 4, 128] BF16              # MXFP8 weight, Hopper W8A16 (indexer.py:609-615, 659-660)
kw  = [wk ; weights_proj](xn) -> [T, 132] BF16           # one BF16 GEMM on xn (NOT on qn) (indexer.py:616-623, 661-662)
ki  = kw[:, :128]        # BF16
w   = kw[:, 128:132]     # BF16 head weights (4)
```
- `q_input_norm` is vLLM `LayerNorm(hidden_size, eps)` with `elementwise_affine=True, bias=True` (defaults,
  `layernorm.py:229-248`); forward is `F.layer_norm` in the promoted dtype (BF16 params, BF16 input → PyTorch
  computes mean/var in FP32 and rounds the output to BF16) (`layernorm.py:250-268`). It is applied to the block's
  **normed** input `xn`, not to the raw wide read.
- `wk` has no qscale and `wk_weights_proj` is built with `quant_config=None` → BF16 GEMM, FP32 accumulate, BF16 out.
  `weights_proj` is the same GEMM's last 4 rows (`indexer.py:616-623`; checkpoint mapping `model.py:1183-1189`).
- No Hadamard/rotation anywhere in the ML5 indexer (grep `rotat|hadamard` in `indexer.py`: none).

### 3.2 K path: LayerNorm + FP8 quant + cache write (`_fused_indexer_k_norm_cache_kernel`, `indexer.py:299-361`)
```
x     = float32(ki)                                     # 128 values
mean  = sum(x) / 128
var   = sum((x - mean)^2) / 128                         # two-pass, biased
rstd  = rsqrt(var + 1e-6)                               # tl.rsqrt (approx)
kn    = (x - mean) * rstd * gamma_k + beta_k            # k_norm, 128, WITH bias (indexer.py:624)
kn    = float32(bf16(kn))                               # explicit BF16 rounding (indexer.py:345)
s_k   = pow2_ceil(max(max|kn|, k_amax_floor=0) / 448)   # _ue8m0_scale_from_amax (indexer.py:92-105)
k8    = e4m3_RNE(clamp(kn * inv(s_k), -448, 448))       # indexer.py:276-281
```
One scale per token (granularity = the whole 128-vector), power of two, FP32. Rounding of the scale identical to §2.2.

### 3.3 Q path and head weights (`_fused_indexer_q_quant_scale_kernel`, `indexer.py:108-166`)
For each token t and real head h ∈ {0..3}:
```
s_q[t,h] = pow2_ceil(max(max_d |qi[t,h,d]|, q_amax_floor=0) / 448)
q8[t,h]  = e4m3_RNE(clamp(qi[t,h,:] * inv(s_q[t,h]), -448, 448))      # FP8_MIN/MAX of e4m3fn (indexer.py:127-128, 145-147, 231)
w_eff[t,h] = fp32( fp32(float32(w[t,h]) * s_q[t,h]) * c ),  c = fp32(128**-0.5 * 4**-0.5) = fp32(2**-4.5)
```
(`indexer.py:151-155`; `weights_scale = head_dim**-0.5 * n_heads**-0.5` with the **unpadded** n_heads = 4,
`indexer.py:585, 625`; c is computed in Python double then passed as an FP32 kernel scalar.) Heads 4..31 are padding
with q8 = 0 and w_eff = 0 (`indexer.py:156-159`): they add exact zeros. The same kernel fills the
`topk_indices_buffer` rows with −1 (`indexer.py:161-166`). Cross-check: DeepSeek V3.2 uses the same
`softmax_scale * n_head**-0.5` weight scaling (`vllm/models/deepseek_v32/attention.py:92, 421-422`).

### 3.4 Score
For query token t (absolute position p_t) and every key position j ≤ p_t of the same sequence:
```
score[t, j] = Σ_{h=0..3} w_eff[t,h] * relu( (q8[t,h] · k8[j]) * s_k[j] )        # FP32 on Hopper
```
DeepGEMM computes it (prefill `fp8_fp4_mqa_logits`, decode `fp8_fp4_paged_mqa_logits`, `sai.py:1018-1033,
1231-1247`). The semantic reference is the repo's test oracle: `logits = Σ_h relu(q_h·k_j) · w_h`, with the per-token
k scale folded in, masked to `[ks, ke)` (`tests/kernels/attention/test_deepgemm_attention.py:79-103, 177-224`). Folding
s_q into w is exact because relu commutes with a positive scale (`deep_gemm.py:722-724`).
- Hopper: `mqa_logits_use_mx_scales()` is false (`deep_gemm.py:694-705`) → K scales are FP32 in the cache, weights
  FP32, logits FP32 (`cfg_models.py:74-84`, `sai.py:1436-1438`).
- UNVERIFIED: where DeepGEMM SM90 multiplies `s_k` (inside relu, or after the head sum) and the order of the head
  sum. With power-of-two s_k these are bit-identical choices except for subnormals; the dot-product accumulation
  inside FP8 WGMMA is the real unknown (§0.2).
- `score` uses the **quantized** K of all positions including the current token: the fused K write happens before
  `indexer_op` (`indexer.py:674-683`); prefill re-gathers K from the cache (`sai.py:917-924`), decode reads the paged
  cache.

### 3.5 Indexer key cache layout (per sparse layer)
132 bytes per token (`indexer.py:459-464`; `dsa_cache.py:64-69`), kernel pages of 64 tokens (`dsa_cache.py:126-131`).
Within a page: `[64 × 128 B e4m3 values][64 × 4 B scales]` — value at `page_base + off*128`, scale at
`page_base + 64*128 + off*4` (`indexer.py:283-296`). Hopper stores the scale as FP32; SM100 stores the same power of
two as four equal UE8M0 bytes (`indexer.py:294-295`, `vllm/v1/attention/ops/common.py:158-161`).

---

## 4. Top-k selection

### 4.1 Candidate range (causality)
Each query row ranks key positions `[0, p_t]`, i.e. `L_t = p_t + 1` keys, inclusive of itself.
- Prefill: `cu_seqlen_ks = request start in the gathered K buffer`, `cu_seqlen_ke = ks + (start_pos + 1 + offset)`
  (`idx_backend.py:440-538`, `global_ctx = start_pos + 1 + offset` at :517, compress ratio 1), top-k over `logits[r, 0 : ke−ks]` with indices relative to the
  request start (`sai.py:1024-1033, 1075-1081`; `topk.py:432-475`).
- Decode (incl. MTP verify, `next_n = 1+num_spec`): row r of a request with context length S ranks `[0, S − next_n + r]`
  (`topk.py:507-530`; paged reference `test_deepgemm_attention.py:194-223`). SM90 natively handles next_n ∈ {1,2,4}
  (`deep_gemm.py:792-800`), so MTP=3 (next_n = 4) is native.
- The attention kernel itself applies **no causal mask**; it only drops indices < 0 or ≥ number of cache rows
  (`smqa_triton.py:100, 168`). Causality is entirely the indexer's.

### 4.2 Context shorter than k → dense
If `L_t ≤ 2048` every kernel returns `[0, 1, …, L_t−1]` in ascending order followed by −1
(`top_k_per_row.cu:366-388`; `cooperative_topk.cuh:552-559`; `persistent_topk.cuh:686-693`). So for the first 2048
positions the layer is exactly dense causal attention over FP8-quantized K/V.

### 4.3 Context longer than k
Exactly the 2048 largest FP32 scores (radix select on the full FP32 bit pattern; the "sampled" long-row path is also
exact, `sampled_topk.cuh:4-8`). Properties:
- **Ties**: elements strictly above the 2048th value are all taken; among elements *equal* to the cutoff value the
  winners are chosen in atomicAdd / sort-arrival order (`top_k_per_row.cu:229-283, 440-462`; cooperative tie buffer
  `cooperative_topk.cuh:403-520`): **implementation-defined, not reproducible**. Exact-0 scores are common
  (relu of 4 heads), so a tie at 0 straddling the cutoff is a realistic case. The radix key distinguishes +0.0 from
  −0.0 (+0 ranks higher) (`top_k_per_row.cu:15-34`).
- **Output order** is unspecified (not sorted by score or position) (`top_k_per_row.cu:370-371` comment; atomic slots).
- **Current token is NOT forced in.** There is no local window, sink or "always include self" rule anywhere
  (grep of `indexer.py`, `smqa*.py`); the current token is attended only if it ranks in the top 2048 (always true
  while L_t ≤ 2048).
- Hopper kernels: prefill `top_k_per_row_prefill` (`topk.py:466-475`); decode "auto" = `cooperative_topk` for ≤ 64
  rows else `persistent_topk` (`topk.py:325-342`). DeepSelect/fused MQA-top-k are SM100-only
  (`topk.py:186-193`; `fused_mqa_topk.py:47-54`). All are exact selections with the same tie caveat.

### 4.4 Index conversion before attention
Request-relative indices are mapped to cache rows (decode/FP8 route) or workspace rows (prefill workspace route),
invalid entries (−1, out-of-table) are dropped and the valid ones **compacted to the front in their original order**
with a per-row `valid_count` (`smqa.py:596-611`; `sparse_utils.py:553-697`, `COMPACT_TO_FRONT=return_valid_counts` at
:687-688, stable exclusive prefix sum `tl.cumsum(is_valid) - is_valid` at `sparse_utils.py:234-241`). The attention loops over the first `valid_count` entries
(`smqa_triton.py:253-255, 342-349`).

### 4.5 MTP interaction
- Target verification processes 1 + 3 tokens per request as decode rows with per-row causal ranges (§4.1); each has
  its own independent top-k. K/V and indexer K of all 4 tokens are written before scoring/attention; rejected
  tokens' slots are overwritten later. Numerically, a token verified via MTP uses decode kernels (paged logits,
  FP8 attention kernel), whereas without MTP the same token in a prompt uses prefill kernels.
- `index_share_for_mtp_iteration` is rejected (`cfg_mistral.py:641-644`); the draft MTP layer has its own sparse
  MQA + indexer + caches (`mtp.py:137-146`) and only affects which tokens are proposed, never the target's activations.

---

## 5. Sparse attention over the selected indices

### 5.1 Route selection (FP8 cache)
`SparseMQAMetadataBuilder.build` (`smqa.py:299-352`):
- decodes (query_len ≤ 1 + num_spec) → FP8 kernel (`smqa.py:324-328`);
- prefill requests: `num_fp8_prefills` puts request i on the FP8 kernel when
  `query_len·R − seq_len` favours it, R = 160 on Hopper for ≤32 heads (`smqa.py:97-126, 330-341`). A plain prompt
  (query_len = seq_len) always takes the **workspace** route; a short chunk over a long context (e.g. 512 new tokens
  after 200K) takes the FP8 kernel.
- Workspace route: all context rows `[0, seq_len)` of the chunk's requests are dequantized to BF16 (`smqa.py:630-634,
  696-711`) and the BF16 kernel runs (`smqa.py:635-643`).
Both routes are the same math (§2.3); they differ in summation association (FP8 kernel sums two 128-dim dots
separately, `smqa_triton.py:195-197`).

### 5.2 Kernel computation (Triton, `smqa_triton.py`, identical structure in BF16 and FP8 variants)
Per query token, per group of `BLOCK_H = 16` heads (all 16 heads in one program, `smqa_triton.py:738-739`), over the
compacted index list in tiles of `BLOCK_N = 64` entries in list order (`smqa_triton.py:32, 96-118, 164-213`):
```
m = -inf (per head), l = 0, acc = 0[16,256] (FP32)
for each tile of 64 indices:
    s    = (q_bf16 · K_tile^T) * sm_scale_log2       # BF16 x BF16 MMA, FP32 acc; masked -> -inf
    m'   = max(m, rowmax(s));  safe = (m' == -inf) ? 0 : m'
    a    = exp2(m - safe)                            # tl.exp2 (approx)
    p    = exp2(s - safe)  (masked -> 0)             # FP32
    l    = l * a + rowsum(p)                         # denominator uses UNROUNDED p
    acc  = acc * a + bf16(p) · V_tile                # numerator uses BF16-ROUNDED p (smqa_triton.py:118 / 212-213)
    m    = m'
out = (l > 0) ? acc / l : 0  -> BF16 (RNE)           # smqa_triton.py:277-291
```
(`_online_softmax_update`, `smqa_triton.py:39-58`.) In the FP8 kernel `bf16(p * sV)` multiplies V's FP8 values,
which equals `bf16(p) * sV` exactly for power-of-two sV. Accumulation dtype FP32 throughout; output BF16.

### 5.3 Prefill vs decode
Same kernel family; the only differences are the route (§5.1) and split-K (§5.4). Prefill typically runs one split
(many query rows); decode splits the index list.

### 5.4 Split-K (decode)
`num_splits = _choose_num_kv_splits(num_tokens, head_groups=1, index_topk=2048, sm_count)`, doubling up to 16 while
`num_tokens·splits < sm_count` or (`< 2·sm_count` and `2048/splits > 256`) (`smqa_triton.py:716-735, 812-819`). Each
split covers a contiguous `ceil(valid_count / splits)` slice of the compacted list (`smqa_triton.py:342-349`), writes
an FP32 normalized partial `acc/l` and `lse = (m + log2 l)·ln2` (`smqa_triton.py:371-391`), and the merge kernel
combines with natural `exp`: `out = Σ_s e^{lse_s − M}·o_s / Σ_s e^{lse_s − M}` → BF16 (`smqa_triton.py:585-671`).
The split count depends on batch size and SM count (132 on H100 SXM/H200): a source of batch-dependent last bits.

### 5.5 Which implementation is the numeric ground truth
Per coordinator: Hopper. On Hopper there is no FlashMLA path (`smqa.py:472-490` only probes FlashMLA on family 100),
so the **Triton kernels in `smqa_triton.py` are the ground truth**, with the route choice of §5.1. The Triton
kernels are also the fallback on Blackwell wheels without FlashMLA (`smqa.py:143-166`). UNVERIFIED: FlashMLA SM100
sparse-MQA numerics (not vendored, `vllm/third_party/flashmla/` contains only `__init__.py`).

---

## 6. Memory per token per sparse layer

| cache | bytes/token | cite |
|---|---|---|
| K/V (`fp8_ds_mla`) | 528 = 256 K + 256 V + 16 scale | `smqa_fp8.py:5-8, 16` |
| indexer K | 132 = 128 e4m3 + 4 scale | `indexer.py:459-464` |
| **total** | **660** | |

8 sparse layers → 5,280 B/token → 5.156 GiB per 1,048,576-token sequence (excludes GDP state and block padding).
If the MTP draft layer also uses `fp8_ds_mla` (it shares the global cache dtype; UNVERIFIED, see U9) it adds
660 B/token (draft accounted in `indexer.py:467-489`) → 5,940 B/token ≈ 5.80 GiB at 1M. With
`--kv-cache-dtype bfloat16` the K/V row is 1024 B (→ 1,156 B/token/layer).
Transient: a BF16 prefill workspace of `max_model_len × sparse_mla_prefill_workspace_factor` rows × 1024 B
(`smqa.py:129-133, 491-499`).

---

## 7. Plain-PyTorch FP32 reference (single sequence, prefill and decode)

Simulates every rounding point of the Hopper path in FP32 with explicit BF16/FP8 rounding. Summation orders of
GEMMs/MMAs are not reproduced (impossible to match bit-for-bit, §0.2). `attend()` follows the Triton tile order;
replace with a plain softmax if you only want the ideal math.

```python
import torch
F32, BF16, E4M3 = torch.float32, torch.bfloat16, torch.float8_e4m3fn
LOG2E = 1.4426950408889634
SM_LOG2 = torch.tensor(0.0625 * LOG2E, dtype=F32)          # smqa.py:757, smqa_triton.py:823
C_IDX = torch.tensor(128 ** -0.5 * 4 ** -0.5, dtype=F32)    # indexer.py:625
TOPK, H, DH, HI, DI = 2048, 16, 256, 4, 128

def rbf16(x):  return x.to(BF16).to(F32)                    # RNE
def e4m3(x):   return x.clamp(-448.0, 448.0).to(E4M3).to(F32)  # RNE, saturating clamp first

def pow2_ceil_scale(amax, floor=0.0):
    """smqa_fp8.py:54-60 / indexer.py:92-105. Returns (scale, 1/scale) as FP32; 0 stays 0."""
    s = (torch.clamp(amax.to(F32), min=floor) / 448.0).to(F32)   # GPU: div.full.f32 (U4)
    bits = s.view(torch.int32)
    s = ((bits + 0x7FFFFF) & 0x7F800000).view(F32)
    inv = torch.where(s == 0, torch.zeros_like(s), 1.0 / s)
    return s, inv

# ---------- load time: MXFP8 effective weights (model.py:152-181) ----------
def mxfp8_effective_weight(W_bf16, qscale_f32):              # [N,K] bf16, [N,K/32] fp32 powers of two
    s = qscale_f32.to(F32).repeat_interleave(32, dim=1)
    return e4m3(W_bf16.to(F32) / s) * s                      # exactly representable in bf16

def linear_w8a16(x, W_eff):                                  # Hopper Humming/Marlin: bf16 act, fp32 acc, bf16 out
    return rbf16(x @ W_eff.T)

def linear_bf16(x, W_bf16):                                  # unquantized GEMM
    return rbf16(x @ W_bf16.to(F32).T)

def layernorm_bf16(x, g, b, eps=1e-6):                       # F.layer_norm / fused K-norm; output rounded to bf16
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return rbf16((x - mu) * torch.rsqrt(var + eps) * g.to(F32) + b.to(F32))

class SparseLayerCache:                                       # one per sparse-MQA layer
    def __init__(self, max_len):
        self.k8 = torch.zeros(max_len, 2, 128); self.ks = torch.zeros(max_len, 2)   # K halves + scales
        self.v8 = torch.zeros(max_len, 2, 128); self.vs = torch.zeros(max_len, 2)
        self.ik8 = torch.zeros(max_len, DI);    self.iks = torch.zeros(max_len)     # indexer K + scale

def kv_write(cache, P, k, v, scale_floor=0.0):                # smqa_fp8.py:36-66
    for src, dst8, dsts in ((k, cache.k8, cache.ks), (v, cache.v8, cache.vs)):
        g = src.view(-1, 2, 128)
        s, inv = pow2_ceil_scale(g.abs().amax(-1), 448.0 * scale_floor)
        dst8[P:P + g.shape[0]] = e4m3(g * inv[..., None]); dsts[P:P + g.shape[0]] = s

def indexer_select(cache, P, xn, W, q_floor=0.0, k_floor=0.0):
    """Returns list of LongTensors (selected positions per new token). xn: [T,3072] fp32 values of bf16."""
    T = xn.shape[0]
    qn = layernorm_bf16(xn, W['q_input_norm.w'], W['q_input_norm.b'])            # indexer.py:658
    qi = linear_w8a16(qn, W['wq_b_eff']).view(T, HI, DI)                          # indexer.py:659-660
    kw = linear_bf16(xn, torch.cat([W['wk'], W['weights_proj']]))                 # indexer.py:661-662
    ki, w = kw[:, :DI], kw[:, DI:]
    kn = layernorm_bf16(ki, W['k_norm.w'], W['k_norm.b'])                         # indexer.py:340-345
    s, inv = pow2_ceil_scale(kn.abs().amax(-1), k_floor)
    cache.ik8[P:P + T] = e4m3(kn * inv[:, None]); cache.iks[P:P + T] = s          # written BEFORE scoring
    sq, invq = pow2_ceil_scale(qi.abs().amax(-1), q_floor)                       # [T,4]
    q8 = e4m3(qi * invq[..., None])
    w_eff = ((w * sq).to(F32) * C_IDX).to(F32)                                    # indexer.py:151-155
    sel = []
    for t in range(T):
        L = P + t + 1                                                             # causal, includes self
        if L <= TOPK:
            sel.append(torch.arange(L)); continue                                 # dense, ascending
        dots = q8[t] @ cache.ik8[:L].T                                            # [4,L]  (GPU: FP8 WGMMA)
        score = (w_eff[t][:, None] * torch.relu(dots * cache.iks[:L])).sum(0)     # FP32
        sel.append(torch.topk(score, TOPK).indices)   # GPU: ties at cutoff & output order impl-defined (U3)
    return sel

def attend(cache, q_t, idx, block=64):
    """Triton sparse MQA (smqa_triton.py:39-120 / 124-215), single split. q_t: [16,256] fp32 of bf16."""
    K = (cache.k8[idx] * cache.ks[idx][..., None]).reshape(-1, DH)               # exact dequant
    V = (cache.v8[idx] * cache.vs[idx][..., None]).reshape(-1, DH)
    m = torch.full((H,), float('-inf')); l = torch.zeros(H); acc = torch.zeros(H, DH)
    for st in range(0, K.shape[0], block):
        s = (q_t @ K[st:st + block].T) * SM_LOG2                                 # FP32 (GPU: bf16 MMA)
        m_new = torch.maximum(m, s.max(1).values)
        safe = torch.where(m_new == float('-inf'), torch.zeros_like(m_new), m_new)
        a = torch.exp2(m - safe)
        p = torch.exp2(s - safe[:, None])
        l = l * a + p.sum(1)                                                      # unrounded p
        acc = acc * a[:, None] + rbf16(p) @ V[st:st + block]                      # bf16-rounded p
        m = m_new
    return rbf16(torch.where(l[:, None] > 0, acc / l[:, None], torch.zeros_like(acc)))

def sparse_mqa_forward(cache, P, xn_bf16, W):
    """New tokens at positions P..P+T-1. Prefill: T = prompt chunk; decode: T = 1; MTP verify: T = 1 + n_spec.
    xn_bf16 = input_layernorm(RMSNorm) output of the wide-residual read (BF16, not quantized)."""
    xn = xn_bf16.to(F32)
    T = xn.shape[0]
    qkv = linear_w8a16(xn, W['qkv_eff'])                                          # smqa.py:801
    q = qkv[:, :H * DH].view(T, H, DH); k = qkv[:, H * DH:H * DH + DH]; v = qkv[:, H * DH + DH:]
    sel = indexer_select(cache, P, xn, W)                                         # smqa.py:803-810
    kv_write(cache, P, k, v)                                                      # before attention (attn_layer.py:606-640)
    out = torch.stack([attend(cache, q[t], sel[t]) for t in range(T)])            # [T,16,256] bf16 values
    return linear_w8a16(out.reshape(T, H * DH), W['wo_eff'])                      # smqa.py:812, BF16 [T,3072]

# Decode split-K (smqa_triton.py:307-391, 585-671): split the compacted index list into `ns` contiguous slices of
# ceil(n/ns); per slice run attend()'s loop but keep o_s = acc/l (FP32, unrounded) and lse_s = (m + log2(l))*ln2;
# then M = max lse_s, out = bf16( sum exp(lse_s-M)*o_s / sum exp(lse_s-M) ).
```
Weight prep: `W['qkv_eff'] = mxfp8_effective_weight(cat(wq,wk,wv), cat(qscales))`, likewise `wo_eff`,
`wq_b_eff`; `wk`, `weights_proj`, norm params are used as stored (cast to BF16 as vLLM does).

---

## 8. Uncertainties (all flagged; none guessed)

- U1 UNVERIFIED: Hopper MXFP8 linear kernel is Humming (if the `humming` package is installed, which the README
  implies for Hopper MoE) or Marlin; both are W8A16 with BF16 activations. Humming's internal dequant/accumulation
  could not be read (external package).
- U2 UNVERIFIED: DeepGEMM SM90 `fp8_mqa_logits` / `fp8_paged_mqa_logits` internals (FP8 WGMMA accumulation precision,
  placement of `s_k`, head-sum order). Only the vLLM test oracle (`test_deepgemm_attention.py:79-103`) defines the math.
- U3 Top-k ties at the cutoff and output order are implementation-defined (atomic order); exact-zero scores make
  boundary ties plausible. Any Gaudi rule (e.g. lowest position first) will occasionally pick a different set.
- U4 UNVERIFIED edge: power-of-two scale = round-up of `amax/448` computed with Triton `div.full.f32`. For BF16 inputs
  the only sensitive case is amax with mantissa exactly 1.75 (quotient exactly 2^k): an IEEE divide gives scale 2^k;
  an approximate divide returning 2^k(1+2^-23) would give 2^(k+1). Needs a Hopper probe. Same for `1/scale` (power of
  two; almost certainly exact).
- U5 UNVERIFIED: Triton fp32→fp8e4nv conversion is RNE (Triton's default `fp_downcast_rounding`); values are pre-clamped
  so saturation behaviour does not matter.
- U6 Approximate transcendental ops (`tl.exp2`, `tl.rsqrt`, `tl.log2`, `exp` in the merge) and Inductor-compiled
  `q_input_norm` (vLLM runs under torch.compile by default) differ from IEEE by ulps before BF16 rounding.
- U7 UNVERIFIED: checkpoint dtype of `q_input_norm.weight/bias` and `k_norm.weight/bias` (vLLM holds them in BF16; if
  stored FP32 they are rounded to BF16 at load). I did not open the checkpoint.
- U8 The amax/scale floors are 0.0 only because the quoted params.json has no `fp8_indexer_*_amax_floor` /
  `fp8_kv_cache_scale_floor` keys (`cfg_mistral.py:607-615`); if the real file has them, use those values
  (KV floor enters as `448·floor` on amax, `smqa_fp8.py:108`).
- U9 UNVERIFIED: the MTP draft layer's KV cache dtype. `mtp.dsa.fp8_kv_cache=false` is copied into the draft config
  (`cfg_mistral.py:927-928`) but nothing reads `dsa_fp8_kv_cache`; the global `cache_dtype` (`fp8_ds_mla`) appears to
  apply. Irrelevant to target activations.
- U10 Split-K count and row order (U3) make decode outputs batch-size dependent in the last bits; prefill vs decode
  and workspace vs FP8 route also differ in summation association.
- U11 TP>1 would change o_proj reduction; ground truth should be TP=1 (README.md:82).
- U12 UNVERIFIED: FlashMLA SM100 sparse-MQA and FlashInfer `mxfp8_quantize` numerics (Blackwell only; not vendored).
