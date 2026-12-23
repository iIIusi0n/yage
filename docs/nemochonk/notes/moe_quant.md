# NemoChonk-Nano-95B-A7B: FFN / MoE math and quantization spec

The reference is Mistral's vLLM fork at commit 16916ca. This spec is meant to be enough to re-implement the FFN, MoE and quantization paths from scratch.

## Path abbreviations

| Abbrev. | Location |
|---|---|
| `R/` | `vllm/` in the fork (Mistral5-NemoChonk-Preview) |
| `NV/` | `R/models/mistral/mistral_large5/nvidia/` |
| `Q/` | `R/model_executor/layers/quantization/` |
| `FM/` | `R/model_executor/layers/fused_moe/` |
| `KL/` | `R/model_executor/kernels/linear/` |
| `CFG/` | `R/transformers_utils/configs/mistral.py` |
| `HK/` | humming-kernels 0.1.20 sdist (pinned in `requirements/cuda.txt:33`) |
| `FI/` | flashinfer-python 0.7.6.post1 wheel (pinned in `requirements/cuda.txt:13`) |

`HK/` and `FI/` are external packages, read from the PyPI distributions named above (`pip download --no-deps`).

## Checkpoint and conventions

- Checkpoint: the NemoChonk-Nano-95B-A7B directory, with `params.json` and 4 safetensors shards.
- Statements marked **VERIFIED-ON-WEIGHTS** were checked with read-only struct reads of the shard headers and data.
- Notation: `bf16(x)` means round-to-nearest-even to bfloat16. All "fp32 accumulate" GEMMs take bf16 operands.

---

## 0. Hopper numerics (ground truth: SM90, H100/H200, TP=1)

### Short answer

**Routed experts on Hopper are W4A16, not W4A8.**
- The latent activations go into w1 as BF16. The 4096-wide intermediate goes into w2 as BF16.
- Inside the kernel, MXFP4 weights are dequantized exactly to BF16 (e2m1 × 2^(e8m0−127)).
- The MMA is bf16 × bf16 with fp32 accumulation.
- GEMM1 output is rounded to BF16. The clamped ReLU² rounds twice:
  `a = bf16( max(bf16(16·tanh(h/16)), 0)^2 )`.
- GEMM2 output per (token, expert) is BF16.
- The routing-weighted sum over the 10 experts is done in fp32, then rounded to BF16.

**The MXFP8 trunk linears on Hopper are W8A16, not FP8 GEMMs and not fake-quant.**
- The kernel is Humming `HummingMxfp8LinearKernel`.
- Activations stay BF16 and are **never** MXFP8-quantized.
- Weights are E4M3 values × e8m0 block-32 scales, dequantized exactly to BF16 in-kernel. Accumulation is fp32 and the output is BF16.
- So numerically each trunk MXFP8 linear is a plain BF16 GEMM against `W_eff = e4m3(W/s)·s`.

### Trace: routed experts (SM90)

1. **Quant config.** `params.json` has `converted.PackMxfp4RoutedExperts=true`.
   - That gives `packed_mxfp4_routed_experts=True` (`CFG/:335-336`) and selects `MistralModelOptMxfp4Mxfp8RoutedExpertsConfig`.
   - The config detects this itself at `NV/mxfp4_routed_experts.py:491-495`.
2. **Backend.** `ClampedReLU2RoutedExperts._get_quant_method` (`NV/moe.py:261-267`): on CUDA cc 9.0, with a quant config and `moe_backend=="auto"`, it sets `moe_backend="humming"`.
3. **Quant method.** `MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.get_quant_method` (`NV/mxfp4_routed_experts.py:501-504`): SM90 with packed experts returns `Mxfp4MoEMethod(moe=layer.moe_config)` with **no activation key**.
4. **Activation key.** `Mxfp4MoEMethod.__init__` (`Q/mxfp4.py:531-543`) calls `_resolve_humming_activation_key(_resolve_activation_key(None or moe.qat_activation_key))`.
   - `MistralLatentMoE` passes no `qat_activation_key` to `FusedMoEFactory` (`NV/moe.py:277-381`), so the key is `None`.
   - `_resolve_humming_activation_key(None)` returns `None` (`FM/oracle/mxfp4.py:619-643`).
   - The `kMxfp8Dynamic → kFp8Dynamic128Sym` branch at `:633-642` is **not** taken, because the key is `None` rather than `kMxfp8Dynamic`.
   - `VLLM_HUMMING_INPUT_QUANT_CONFIG` defaults to `None` (`R/envs.py:211,1736`).
5. **Humming config.**
   - `get_humming_moe_quant_config` (`Q/utils/humming/moe.py:125-200`) sets `q_dtype=None` when `a_dtype` is None or 16-bit.
   - `convert_to_humming_moe_kernel_format` (`Q/utils/humming/moe.py:551-660`) maps an input schema of `None` to `HummingInputSchema()`, i.e. BF16 input.
   - In Humming itself, `is_humming_schema_compatible` accepts BF16 input with an MXFP4 weight (`HK/humming/schema/humming.py:470-601`).
6. **Weights.**
   - `HummingExpertsBase.prepare_mxfp4_weights` uses quant config `{"quant_method":"mxfp4"}` (`FM/experts/fused_humming_moe.py:181-215`).
   - `Mxfp4WeightSchema` is `b_dtype=float4e2m1`, `bs_dtype=float8e8m0`, `group=32` (`HK/humming/schema/mxfp4.py:53-58`).
   - Its `_convert_humming` step is a reinterpreting view only: weight bytes viewed as int32, scales viewed as e8m0 (`:71-74`). It does not change values.
7. **Execution.** `HummingIndexedExperts.apply` (`FM/experts/fused_humming_moe.py:957-1063`) runs these steps:
   - **w13 GEMM.** BF16 activations × dequantized MXFP4.
     - The bs scale is applied to the dequantized B tile in bf16 before the MMA (`HK/include/humming/arith/mainloop_arith.cuh:156-235`).
     - Accumulation is fp32; `use_f16_accum=False` (`HK/humming/config.py:505`).
     - The output buffer dtype is `c_dtype = param dtype = bf16` (`HK/humming/transform.py:118`; buffers at `FM/experts/fused_humming_moe.py:664-727`).
   - **`process_input("w2", activation)`** fuses the activation into the w2 input prep (`:360-425`).
     - The activation is `CLAMPED_RELU2_NO_MUL` (`Q/utils/humming/activation.py:97-107`):
       `clamped = __bfloat162float(__float2bfloat16_rn(limit*tanhf(a/limit))); return fmaxf(clamped,0)^2`.
     - The result is stored with `__floats2bfloat162_rn` (`HK/include/humming/kernel/process_input/activation.cuh:76-101`).
     - The w2 input dtype is the w2 `a_dtype`, i.e. bf16 (`quanted_down_input` buffer).
   - **w2 GEMM.** Same scheme as w13, with BF16 output per (token, slot).
   - **`moe_fused_mul_sum`** (`FM/moe_fused_mul_sum.py:54-75`):
     - `acc(fp32) += bf16_out.to(fp32) * w_k(fp32)` over the k = 0..9 slots in order.
     - Then `acc.to(bf16)`.
8. **Gemm type.** `get_humming_moe_gemm_type` returns "indexed" unless EP is on or an env override is set (`FM/experts/fused_humming_moe.py:129-143`). The grouped variant (`:1066-1206`) combines with `moe_unpermute` instead; see U6.

### Trace: MXFP8 trunk linears (SM90)

1. **Spec.** ModelOpt MXFP8 resolves to `QuantSpec(kMxfp8Static, kMxfp8Dynamic)` (`Q/modelopt.py:3551-3554`). Kernel selection goes through `init_mxfp8_linear_kernel` (`Q/modelopt.py:3175-3180`, `KL/__init__.py:1100-1163`).
2. **Kernel order.**
   - The CUDA order is Cutedsl, Cutlass, Marlin, B12x, Emulation, Humming, Trtllm, Torch (`KL/__init__.py:611-621`).
   - On SM90, `prioritize_humming` (`Q/utils/humming/priority.py:10-48`, `_HUMMING_PREFERRED_CAPABILITIES={90}`) moves Humming ahead of Marlin (`KL/__init__.py:449-481`).
   - The two FlashInfer kernels need SM100+ (`KL/mxfp8/flashinfer.py`), so on SM90 the chosen kernel is `HummingMxfp8LinearKernel`.
3. **Executed activation.**
   - `HummingMxfp8LinearKernel.executed_activation_key` returns `humming_executed_input_quant_key(cfg, kMxfp8Dynamic)` (`KL/mxfp8/humming.py:56-60`).
   - That calls `check_and_fallback_input_schema` with `allow_fallback=True` (`Q/utils/humming/schema.py:468-489`, `:298`). `VLLM_STRICT_QUANT_SCHEME` defaults to False (`R/envs.py:215,1878`).
   - Because fallback is allowed, the early "compatible, return as-is" branch (`:397-402`) is skipped.
   - The input is 8-bit and groupwise. `is_mxfp8` requires `sm_version >= 100` (`:408-414`), so it is false on SM90.
   - Result: `return HummingInputSchema()`, i.e. **BF16** (`:416-420`), and the executed key is `None`.
   - `check_activation_quant_fallback` only warns about this (`Q/utils/quant_utils.py:366-393`).
4. **No fused activation quant.** The fused wide-read + RMSNorm kernel quantizes only if the consuming linear's input key is `kMxfp8Dynamic` (`NV/wide_residual.py:529-535`). On Hopper the key is `None`, so it emits BF16.
5. **The GEMM itself.** FP8(e4m3) × e8m0 is dequantized to bf16 exactly: an e4m3 value times 2^k is representable in bf16. Then bf16 MMA, fp32 accumulate, bf16 out. This is the same Humming mainloop as above.

**Caveat.** Running with `VLLM_STRICT_QUANT_SCHEME=1` forbids the fallback (`Q/utils/humming/schema.py:319`), so trunk linears would then take MXFP8 activations on Hopper. That is not the default, and the README serve command (`README.md:175-189`) sets no such env.

### Hopper vs Blackwell

| Item | Hopper SM90 (ground truth) | Blackwell SM100/103 |
|---|---|---|
| Routed expert kernel | Humming W4A16 (`Mxfp4MoEMethod`) | FlashInfer CuTe-DSL `quant_mode="w4a8"` (`MistralMxfp4Mxfp8BF16MoEMethod`, `NV/flashinfer_cutedsl_mxfp4_moe.py`) |
| Expert input (latent 768) | BF16 | MXFP8: e4m3 + e8m0/32. Required input dtype at `NV/flashinfer_cutedsl_mxfp4_moe.py:328-331`. Quantizer rule: U7 |
| 4096 intermediate | BF16, two roundings (see above) | MXFP8 written by the GEMM1 epilogue: `c_dtype="float8_e4m3fn"`, `sf=e8m0`, `sf_vec=32` (`FI/flashinfer/fused_moe/cute_dsl/fused_moe.py:1208-1217`). Epilogue scale rule: U7 |
| Routing weights | Applied after GEMM2 in fp32 (`moe_fused_mul_sum`) | Applied in the fused finalize after GEMM2 (`NV/flashinfer_cutedsl_mxfp4_moe.py:325-327`), alpha=1, bf16 out |
| Trunk MXFP8 linears | Humming W8A16, BF16 activations | CuTe-DSL/CUTLASS MXFP8 W8A8. Activations are MXFP8-quantized (§5.4), either fused into the wide-read RMSNorm or via `mxfp8_e4m3_quantize` |
| BF16 linears (GDP, latent down/up, gate, lm_head, vision) | identical | identical |
| Router, RMSNorms, wide residual | identical | identical |

---

## 1. Checkpoint facts (VERIFIED-ON-WEIGHTS)

**Layout** (`params.json` plus the shard headers):
- 72 checkpoint sublayers, `hybrid_layer_pattern="M-M-M*EMEMEM*…EMEM-M-"`.
- Sublayer indices that hold tensors:
  - Sparse-MQA with indexer: {5, 12, 21, 30, 39, 48, 57, 64}.
  - GDP: the other attention sublayers (32 of them).
  - MoE tensors are stored under the mixer's index: 28 MoE blocks.
  - Dense FFN (`ffn.ffn.*`) has its own index: sublayers {1, 3, 69, 71}.
- Mapping to vLLM names is `NV/model.py:234-303`.

**Dimensions:**
- dim 3072; experts 512; top-k 10; `routed_scale` 3.16; expert hidden 4096; latent 768; 1 shared expert (hidden 4096); dense hidden 12288.
- `norm_eps` 1e-5; `squared_relu_tanh_clamp_scale` 16.0; `unemb_logits_in_fp32` true; vocab 262144; untied embeddings.

**Tensor dtypes and shapes:**

| Tensor | dtype | shape |
|---|---|---|
| `experts.<e>.w1.weight` | U8 | [4096, 384] |
| `experts.<e>.w1.weight_scale` | U8 | [4096, 24] |
| `experts.<e>.w2.weight` | U8 | [768, 2048] |
| `experts.<e>.w2.weight_scale` | U8 | [768, 128] |
| MXFP8 trunk `*.weight` | BF16 | [N, K] |
| MXFP8 trunk `*.qscale_weight` | F32 | [N, K/32] |
| `gate.weight` | BF16 | [512, 3072] |
| `router_biases` | F32 | [512]; range [−0.180, 0.049] |
| `routed_expert_down_proj` | BF16 | [768, 3072], no qscale |
| `routed_expert_up_proj` | BF16 | [3072, 768], no qscale |
| `routed_expert_norm` | BF16 | [768] |
| `output.weight` | BF16 | [262144, 3072] |
| `tok_embeddings` | BF16 | [262144, 3072] |

**Which tensors carry `qscale_weight`:**
- Sparse-MQA `wq`/`wk`/`wv`/`wo` (8 sublayers).
- `indexer.wq_b`.
- `shared_experts.w1`/`w2`.
- Dense `ffn.ffn.w1`/`w2`.
- MTP `mtp_linear`, MTP attention `wq`/`wk`/`wv`/`wo`, MTP `indexer.wq_b`, MTP `shared_experts`.

**No qscale:**
- GDP `wq`/`wk`/`wv`/`wo`/`wo_gate`/`w_beta`/`w_decay`/conv.
- Indexer `wk`/`weights_proj`.
- `gate`, latent `down`/`up` (including MTP), `output`, vision.

**MXFP8 trunk weights are NOT pre-quantized.**
- Sample: 11 tensors, 8,832 blocks, ~282k elements.
- `qscale_weight` is always an exact power of two. Exponent range is [−71, −7]; the very small exponents belong to near-dead blocks.
- For **every** sampled block, `qscale == 2^ceil(log2(amax_block/448))`, where `amax_block` is the max |W| over 32 consecutive input-dim elements of one row. That is 0 mismatches.
- About **94% of `W/qscale` values are not representable in E4M3**, so the stored BF16 is not fp8·scale.
- `max|W/qscale| = 448.0` (one tensor 446), so the load-time clamp never fires.
- The effective weight is therefore produced **at load time** by RNE rounding (§5.2), and our engine must apply the same rounding.

**MXFP4 experts** (sampled L5/e0, L7/e511, L66/e123, w1 and w2):
- `weight_scale` bytes range 74–124, mode 120 (i.e. 2^−7).
- In every sampled 32-element block (16 consecutive bytes along K), the max |code| is 6 or 7, i.e. |q| = 4 or 6.
- That is consistent with scales along K in groups of 32 and an `floor(log2 amax)−2` quantizer.
- All 16 codes occur, including 8 (−0).

---

## 2. Q1: Router

Source: `NV/moe.py:51-118`, `154-192`, `307-313`; `FM/router/gate_linear.py`.

- **Input.** The normed shortcut, `x_sc` (bf16 [T, 3072]).
  - It comes from the shortcut wide-read: `WideRead(shortcut_wide_residual, shortcut_norm, routed_expert_down_proj)` at `NV/model.py:436-444`.
  - That read happens at block input, before attention (`shortcut_moe_pos1`), using `shortcut_moe_reader.read_logit` and `shortcut_moe_pre_norm`.
  - It reaches the MoE at `NV/model.py:650-656` as `block_input[1]`.
- **Logits.** `GateLinear(out_dtype=fp32, force_fp32_compute)` with no quant config (`NV/moe.py:307-313`).
  - On Hopper/Blackwell the weight stays BF16 (`FM/router/gate_linear.py:79-108`).
  - The GEMM is bf16×bf16 with fp32 output: `ll_bf16_gemm` when M≤16 (`:307-317`), otherwise `torch.mm(x, W.T, out_dtype=fp32)` (`:378-384`).
  - **Logits are fp32 and never rounded to bf16.**
- **Scoring.** The kernel `_sigmoid_bias_topk_kernel` asserts fp32 logits and bias (`NV/moe.py:116-118`).
  - `s = sigmoid(logit)` in fp32.
  - `key = s + bias[e]` in fp32. The bias is added in **score space**: `router_bias_space="score"` (`NV/moe.py:74`, `CFG/:579-596`).
  - A NaN key becomes +inf (`:75`).
- **Top-10 selection.**
  - Packing is `(ordered_bits(key)<<32) | (BLOCK_E−1−col)` (`:76-78`), so **on equal keys the lower expert index wins**.
  - Bitonic `tl.topk` is used for ≤256 tokens, an iterative max otherwise (`:83-92`). There is no group-limited routing (`num_expert_groups=1`).
- **Weights.** `w_k = s[e_k]` (sigmoid **without** bias), then `w = w / sum(w) * 3.16` in fp32 (`:94-96`).
  - `RoutedScaleMode.ROUTER` means the scale is applied here only. Blackwell passes `alpha=1`.
- **Padding rows** get id −1 and weight 0.
- **Torch fallback** `sigmoid_bias_routing` (`:154-192`) has the same semantics using `torch.topk`.

---

## 3. Q2: Latent routed path, in order

`MistralLatentMoE.forward` (`NV/moe.py:431-453`), non-overlap path (`NV/model.py:641-667`):

1. `logits = gate(x_sc)`: fp32 [T, 512].
2. `z = routed_expert_down_proj(x_sc)`: **BF16 linear** [3072→768], fp32 accumulate, bf16 out.
   - It is excluded from MXFP8 because it has no qscale (`NV/fp8_scales.py:27,159-172`, wired at `R/model_executor/models/config.py:2078-2088`).
   - So the wide-read never quantizes its input on either arch.
3. `y = experts(z, logits)`: bf16 [T, 768] (§4).
4. `y = routed_expert_norm(y)`: RMSNorm(768, eps=1e-5), fp32 internally, bf16 out. Rounding detail: U2.
5. `routed = routed_expert_up_proj(y)`: **BF16 linear** [768→3072], bf16 out.
6. `shared = shared_experts(ffn_in)`: §6. `ffn_in` comes from the ffn wide-read through `post_attention_layernorm` (= `ffn_norm`), after attention (`NV/model.py:558-568`).
7. **Combine.** The fused write kernel computes `update = fp32(routed) + fp32(shared)` with **no bf16 rounding of the sum** (`NV/wide_residual.py:165-173`).
   - Each stream is then updated: `x_s ← (fma(update, 2σ(write_logit_s), x_s·(1−0.1σ(−retention_logit_s)))).to(bf16)` (`:176-183`).
   - On the unfused path the sum is rounded: `update = routed + shared` in bf16 (`NV/model.py:673-678`, `NV/wide_residual.py:524-525`).
   - On a single GPU every layer has `next_wide_reads` (`NV/model.py:758-768`), so the fused path is the one that runs.

---

## 4. Q3: Expert MLP (per token t, slot k, expert e)

- **Weights:** `W1_e` is [4096, 768] and `W2_e` is [768, 4096], both MXFP4. Non-gated, no bias, one shard (`w13_num_shards=1` for `CLAMPED_RELU2_NO_MUL`).
- **Hopper (ground truth):**
  ```
  h  = bf16( W1_e_deq · z_t )                  # fp32 accumulate
  c  = bf16( 16·tanhf(h/16) )                  # first rounding
  a  = bf16( fmaxf(c, 0)^2 )                   # second rounding
  o  = bf16( W2_e_deq · a )                    # fp32 accumulate
  y_t = bf16( Σ_{k=0..9} fp32(o_k)·w_k )       # fp32, slot order
  ```
  - `fmaxf(NaN, 0) = 0` in Humming, whereas the dense Triton kernel propagates NaN. This only matters for non-finite h.
- **Torch reference fallback** `clamped_relu2` (`NV/moe.py:195-199`) matches this: `clamp_scale*tanh(x.float()/clamp_scale)` → bf16 → `relu().square()` in bf16.
- **Blackwell:**
  - z is MXFP8-quantized before GEMM1, and the intermediate after the activation is MXFP8.
  - FlashInfer computes `relu(L·tanh(x/L))^2` with L=16 in the GEMM1 epilogue. Whether the bf16 rounding of the clamped value happens there is not known (U7).

---

## 5. Q4/Q5: Formats

### 5.1 MXFP4 (routed experts, stored as-is)

- **E2M1 code table**, index = 4-bit code (`Q/utils/mxfp4_utils.py:246-250`):
  `[0, .5, 1, 1.5, 2, 3, 4, 6, -0, -.5, -1, -1.5, -2, -3, -4, -6]`.
  Bit 3 is the sign; bits 2..0 are E2M1 with exponent bias 1.
- **Packing.** Byte j of a row holds element `2j` in the **low** nibble and `2j+1` in the **high** nibble (`Q/utils/mxfp4_utils.py:256-268`; quantizer packs `evens | (odds<<4)` at `:310-400`).
  - Humming views the same bytes as little-endian int32 with element i at bits `4i` (`HK/include/humming/kernel/pack_weight.cuh:3-25`), which is consistent.
  - Not checked against the data (U1).
- **Block.** 32 consecutive elements along **K, the input dim**, i.e. 16 consecutive bytes, share one scale byte.
- **Scale.** `scale = 2^(byte − 127)` (e8m0, bias 127; 255 = NaN, never present). Value = `E2M1[code] · scale`.
- **Layouts.** Transport format at `NV/mxfp4_routed_experts.py:91`; vLLM params at `Q/mxfp4.py:665-765`.

  | Weight | Bytes | Scales | Meaning |
  |---|---|---|---|
  | w1 (vLLM `w13`) | [E, N=4096, K/2=384] | [E, 4096, 24] | y = x·W1ᵀ, K = 768 |
  | w2 | [E, N=768, K/2=2048] | [E, 768, 128] | K = 4096 |

- **Dequantization is exact** in bf16 and fp32: the smallest scale seen is 2^−53.

### 5.2 MXFP8 trunk weights (BF16 + F32 qscale → FP8 at load)

- **Load-time quantization:** `prepare_ml5_weights` (`NV/model.py:910-1031`) calls `quantize_weight_to_mxfp8` (`NV/model.py:152-181`):
  ```
  s       = qscale_weight (fp32 [N, K/32], power of two), block = 1 × 32 along K
  q       = clamp(W_bf16 / s, ±448).to(float8_e4m3fn)     # exact divide, then RNE; satfinite via clamp
  e8m0    = log2(s) + 127                                 # mxfp8_scale_exponents, NV/model.py:133-149
  W_eff   = fp32(q) · s                                   # exactly representable in bf16
  ```
  - `qscale_act` is dropped.
  - Merged modules are stacked: `qkv_proj = [wq; wk; wv]` (`NV/model.py:1042-1048`).
  - Stored BF16 ≠ W_eff (§1), so this rounding step is mandatory.

### 5.3 Precision of every linear (Nano, as served)

| Module | Precision | Why (file:line) |
|---|---|---|
| Embedding `tok_embeddings` | BF16 lookup | `NV/model.py:702-709` |
| GDP `wqkv_gate`, `o_proj`, `w_decay_beta`, `conv1d` (32 layers) | **BF16** | No GDP qscale, so `{prefix}.{i}.self_attn.*` is excluded (`NV/fp8_scales.py:159-168`); `w_decay_beta`/`conv1d` have `quant_config=None` (`NV/gdp.py:742-783`) |
| Sparse-MQA `qkv_proj`, `o_proj` (8 layers) | **MXFP8** | `NV/sparse_mqa.py:740-767` with quant config; qscale present |
| Indexer `wq_b` | **MXFP8** | `NV/indexer.py:609-615`; Nano sets `quantize_indexer_q_projection=true`, so it is not excluded (`CFG/:327-329`) |
| Indexer `wk_weights_proj` (`wk` + `weights_proj`) | BF16 | `quant_config=None`, `NV/indexer.py:616-623` |
| Router `gate` | BF16 weight, fp32 out | `NV/moe.py:307-313` |
| `routed_expert_down_proj` / `up_proj` | **BF16** | Excluded (`NV/fp8_scales.py:27,170-171`) |
| Routed experts w1/w2 | **MXFP4** | §5.1 |
| `shared_experts.w1` / `w2` | **MXFP8** | `NV/mlp.py:87-101` with quant config |
| Dense FFN `w1` / `w2` (sublayers 1, 3, 69, 71) | **MXFP8** | Same class |
| `lm_head` (`output`) | BF16 weight, **fp32 logits** | `exclude_modules=["*lm_head","*output"]` (`CFG/:327,379`, `Q/modelopt.py:251-327`) |
| MTP `eagle_linear` (`mtp_linear`), attention, indexer `wq_b`, shared experts | MXFP8 | `NV/mtp.py:235-242`, `141-165`; draft quant config at `NV/mtp.py:320-348` |
| MTP latent down/up | BF16 | `NV/mtp.py:337` (draft exclusion) |
| MTP gate / experts | BF16→fp32 / MXFP4 | Same classes as the trunk |
| Vision encoder, `patch_merger`, `vision_language_adapter` | BF16 | Built without a quant config (`R/model_executor/models/pixtral.py:672-693`); `MistralLarge5ForConditionalGeneration` subclasses it (`NV/model.py:1217`) |

### 5.4 Dynamic activation quant (Blackwell only; not used on Hopper)

- **Fused into the wide-read RMSNorm** (`NV/wide_residual.py:58-112`), per row, per 32 elements of the bf16 RMSNorm output `y`:
  ```
  t      = amax(|y|) * fp32(1/448)          # fp32; 448*fl(1/448) == 1.0 exactly
  e, m   = exponent and mantissa fields of t
  e8m0   = min(e + ((m != 0) & ((e != 0) | (m > 0x400000))), 254)  # = ceil(log2(amax/448)) for normal t
  inv    = 0 if e8m0 == 0 else 2^(127 - e8m0)
  q      = rtne_e4m3(clamp(y * inv, ±448))
  ```
  - Scales are stored swizzled 128×4. That is layout only.
  - It is applied only when the consuming linear's key is `kMxfp8Dynamic`, the weight is bf16, and H%128==0 (`NV/wide_residual.py:529-535`).
- **Standalone path** (o_proj, w2, …): `mxfp8_e4m3_quantize`.
  - Torch version: `e8m0 = clamp(ceil(log2(max(amax,tiny)/448)) + 127, 0, 254)`, then `x/2^(e−127)` is cast to e4m3 (`Q/utils/mxfp8_utils.py:40-87`).
  - On SM100+ it is FlashInfer `mxfp8_quantize(backend="cute-dsl")` (`:296-326`).
  - FlashInfer's `float_to_ue8m0_fast` uses the same bit rule (`FI/flashinfer/fused_moe/backends/frost_low_latency/quantization.py:70-110`).
  - These agree with the fused rule for all bf16 inputs except denormal amax.
- **Saturation.** No value exceeds 448 by construction. The clamp is only a guard.
- **Accumulation and output.** fp32 accumulation, bf16 output.

---

## 6. Q6: Shared expert and dense FFN

`ClampedReLU2FeedForward` (`NV/mlp.py:72-109`): w1 [H→I], activation, w2 [I→H]. No gate, no bias.
- Shared expert: H=3072, I=4096.
- Dense FFN: I=12288.

**Hopper:**
```
x  = ffn_in (bf16, from ffn wide-read + RMSNorm, single rounding)
h  = bf16( W1_eff · x )                        # Humming W8A16, fp32 accumulate
a  = bf16( relu(16·tanh(h/16))^2 )             # ONE rounding: Triton kernel NV/mlp.py:17-35, all fp32, NaN propagates
out= bf16( W2_eff · a )
```

This is unlike the routed experts, which round the clamped value to bf16 before squaring.

**Blackwell:** x is MXFP8-quantized in the fused wide-read, and a is MXFP8-quantized before w2.

---

## 7. Q7: Embedding and lm_head

- **Embedding.** `embed_tokens` (bf16) lookup, then `residual_streams = h.repeat(1, 3)` (`NV/model.py:795-798`). `residual_in_fp32=False`, so the streams are bf16 (`NV/model.py:213-222,700,796`).
- **Final hidden.** The last block's fused `write_and_read` with `WideRead(wide_residual_readout, norm)` (`NV/model.py:762-768`) returns bf16 normed hidden (`:827-831`).
  - This is the fused RMSNorm: fp32 math, `(x·rsqrt(var+eps)·w).to(bf16)`, `var = div_rn(Σx², H)` (`NV/wide_residual.py:58-112`).
- **lm_head.** `ParallelLMHead(quant_config)` (`NV/model.py:1059-1064`) is excluded, so it uses `UnquantizedLinearMethod` with a BF16 weight.
  - `unemb_logits_in_fp32: true` sets `head_dtype="float32"` (`CFG/:636-637`, `R/config/model.py:2828-2842`).
  - `LogitsProcessor._apply_head` on CUDA: `logits = torch.mm(h_bf16, W_bf16.T, out_dtype=fp32)` (`R/model_executor/layers/logits_processor.py:162-177`).
  - That is a bf16×bf16 GEMM with **fp32 output and no rounding**.
  - The non-CUDA fallback upcasts both operands to fp32 (`:178-182`), which is numerically equivalent apart from accumulation order.
  - No softcap (`softmax_tanh_gating: null`, `NV/model.py:1067-1070`) and scale 1.0.

---

## 8. Q8: Load-time transforms

1. **Config remap.**
   - `drop_trunk_quantization_without_scales` keeps quantization because qscales exist (`CFG/:287-316`; called from `R/transformers_utils/config.py:635-642`).
   - `_remap_mistral_quantization_args` gives ModelOpt MXFP8 with excludes `*lm_head`, `*output` (`CFG/:319-384`).
   - `exclude_ml5_modules_without_fp8_scales` adds `self_attn.*` for GDP layers and `*routed_expert_{down,up}_proj` (`NV/fp8_scales.py:42-172`). It is all-or-none per group (`:175-198`).
2. **Name map** (`NV/model.py:234-303`):
   - `tok_embeddings`→`embed_tokens`, `output`→`lm_head`
   - `ffn_norm`→`post_attention_layernorm`, `shortcut_moe_pre_norm`→`mlp.shortcut_norm`
   - `ffn.ffn.`→`mlp.`; `gate`/`router_biases`/`routed_expert_*`/`shared_experts`/`experts`→`mlp.*`
   - MTP gets its own map (`NV/mtp.py:66-67`).
3. **MXFP8 targets.** BF16 W + `qscale_weight` → `(e4m3 q, e8m0)` via §5.2. `qscale_act` is dropped (`NV/model.py:875-1031`).
   - On Hopper, Humming then holds (fp8, e8m0) and dequantizes in-kernel.
4. **MXFP4 experts.** Passed through as uint8 and stacked to [E, N, K/2] / [E, N, K/32]. `qscale` entries are dropped. Humming conversion is a dtype view only (§0).
5. **BF16 linears** load as-is. They would only be dequantized if FP8 were stored, which is not the case for Nano.
6. **Other tensors.** `router_biases` stays fp32; the gate stays bf16. The sublayer → block mapping follows `R/models/mistral/common/layer_pattern.py:19-52`.

---

## 9. Consequences for GaudiInfer (exact Hopper emulation)

- **Experts.** Keep the packed MXFP4 + e8m0 (4.25 bit). Dequantize to BF16 in TPC, which is exact. Run a BF16 MME GEMM with fp32 accumulation, rounding to BF16 at GEMM1 out, at the two activation steps, and at GEMM2 out. Combine in fp32 and round once.
- **Trunk MXFP8 linears.**
  - Hopper activations are BF16, so the exact path is a BF16 GEMM on `W_eff = e4m3(W/s)·s`.
  - Store either fp8 + e8m0 (dequantize in TPC) or W_eff as BF16 (~1.23B params, ~2.5 GB).
  - An MME FP8 GEMM would not be exact: block-32 K scales do not fit per-tensor or per-channel scales, and activations would also have to be quantized.
- **Linears that must stay BF16:** GDP, latent down/up, `wk_weights_proj`, gate, lm_head.
  - The gate and lm_head need fp32 output, without rounding to bf16.

---

## 10. UNVERIFIED items

- **U1. MXFP4 nibble order:** low nibble = even K index. This comes from code only (vLLM dequant and Humming pack); the bytes alone cannot distinguish it.
- **U2. RMSNorm rounding for `routed_expert_norm`** (and other vLLM `RMSNorm` uses).
  - With Inductor compile, the default IR op is `native`: `x.to(bf16)*w`, then `.to(bf16)` (`R/ir/ops/layernorm.py:14-21`, `R/platforms/cuda.py:773-800`). That is two roundings in eager mode.
  - Inductor with `emulate_precision_casts=False` (not set anywhere in vLLM) probably fuses this to one rounding.
  - The `vllm_c` kernel rounds once: `(scalar_t)(x*s_var*w)` (repo-root `csrc/layernorm_kernels.cu:94`).
  - Best guess: **one rounding**, matching the fused wide-read norm.
- **U3. Accumulation order.** Bit-exact accumulation order in Humming, cuBLAS (gate, lm_head, BF16 linears) and `ll_bf16_gemm` (tiling, split-K) is not reproducible. Only "fp32 accumulate" is established.
- **U4. tanh precision.** `tanhf` in Humming (fast-math flags not checked) vs Triton `libdevice.tanh`: exact ulp behaviour unknown. The same applies to `tl.sigmoid` in the router, which only matters near ties.
- **U5. `moe_fused_mul_sum` details.** Whether Triton contracts the update to FMA is unknown. The slot order is the router's output order, assumed descending key; not confirmed for the iterative-max path.
- **U6. Grouped Humming path** (EP or env): combine order via `moe_unpermute` not traced. Not used at TP=1 without EP.
- **U7. Blackwell only:**
  - Which quantizer produces the MXFP8 expert input.
  - The GEMM1-epilogue MXFP8 scale and rounding rule for the 4096 intermediate.
  - Whether the clamped value is bf16-rounded there.
  - FlashInfer's e4m3 cast mode (assumed RN satfinite).
- **U8. MTP draft quant config.** Assumed to be the same ModelOpt MXFP8 config as the target (`NV/mtp.py:320-348`, `get_draft_quant_config` not read in full).
- **U9. Gaudi2 FP8 E4M3 range.** Gaudi2's FP8 E4M3 is believed to saturate at ±240, not 448; the local `docs/gaudi2-arch` does not state it. If so, MXFP8 weights cannot be held in the native fp8 dtype without rescaling, and the BF16 dequant path avoids the issue.
- **U10. head_dtype GEMM.** `torch.mm(out_dtype=fp32)` is assumed to use cuBLAS fp32 compute with no intermediate bf16. This follows the documented intent at `logits_processor.py:167-172`.

---

## 11. Plain-PyTorch fp32 pseudo-implementation (Hopper semantics)

```python
import torch
F32, BF16 = torch.float32, torch.bfloat16
H, LAT, I_EXP, TOPK, RSCALE, CLAMP, EPS = 3072, 768, 4096, 10, 3.16, 16.0, 1e-5

def bf16(x):                       # RNE to bf16, keep fp32 container
    return x.to(BF16).to(F32)

def e8m0_to_f32(e):                # uint8 -> 2^(e-127); 255 (NaN) never occurs
    return torch.ldexp(torch.ones(e.shape, dtype=F32), e.to(torch.int32) - 127)

# ---------------- MXFP4 dequant (routed experts) ----------------
E2M1 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                     -0., -.5, -1., -1.5, -2., -3., -4., -6.], dtype=F32)

def dequant_mxfp4(packed, scales):
    """packed uint8 [N, K/2], scales uint8 [N, K/32] -> fp32 [N, K] (exact, bf16-representable)."""
    lo = (packed & 0x0F).long()            # element 2j   (UNVERIFIED U1)
    hi = (packed >> 4).long()              # element 2j+1
    codes = torch.stack([lo, hi], dim=-1).reshape(packed.shape[0], -1)
    return E2M1[codes] * e8m0_to_f32(scales).repeat_interleave(32, dim=1)

# ---------------- MXFP8 weights (load time) ----------------
def quantize_weight_mxfp8(w_bf16, qscale_f32):
    """Checkpoint BF16 W [N,K] + fp32 pow2 qscale [N,K/32] -> (e4m3 q, e8m0 uint8)."""
    s = qscale_f32.repeat_interleave(32, dim=1)
    q = (w_bf16.to(F32) / s).clamp(-448., 448.).to(torch.float8_e4m3fn)   # exact divide, RNE
    e8m0 = (torch.log2(qscale_f32).round().to(torch.int32) + 127).to(torch.uint8)
    return q, e8m0

def dequant_mxfp8(q, e8m0):
    """-> fp32 [N,K], exactly representable in bf16 (= the W8A16 effective weight)."""
    return q.to(F32) * e8m0_to_f32(e8m0).repeat_interleave(32, dim=1)

# ---------------- MXFP8 dynamic activation quant (Blackwell W8A8 only) ----------------
def mxfp8_quant_act(y):
    """y: fp32 holding bf16 values [..., K], K % 32 == 0. Returns (e4m3 q, e8m0 uint8, dequant fp32)."""
    yb = y.reshape(*y.shape[:-1], -1, 32)
    t = yb.abs().amax(-1, keepdim=True) * torch.tensor(1 / 448, dtype=F32)
    bits = t.contiguous().view(torch.int32)
    exp, man = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    up = (man != 0) & ((exp != 0) | (man > 0x400000))
    e8m0 = torch.clamp(exp + up.to(torch.int32), max=254)
    inv = torch.where(e8m0 == 0, torch.zeros_like(t),
                      ((254 - e8m0) << 23).view(F32))          # 2^(127-e8m0)
    q = (yb * inv).clamp(-448., 448.).to(torch.float8_e4m3fn)  # RNE
    deq = q.to(F32) * e8m0_to_f32(e8m0.to(torch.uint8))
    return q, e8m0.to(torch.uint8), deq.reshape(y.shape)

# ---------------- building blocks ----------------
def linear(x, W):                  # x: bf16-valued fp32 [T,K]; W: bf16-exact fp32 [N,K]
    return bf16(x @ W.T)           # fp32 accumulate, one rounding (order differs from GPU, U3)

def rmsnorm(x, w, eps=EPS):        # single rounding (U2)
    var = (x * x).sum(-1, keepdim=True) / x.shape[-1]
    return bf16(x * torch.rsqrt(var + eps) * w)

def clamped_relu2_routed(h):       # Humming CLAMPED_RELU2_NO_MUL: two roundings
    c = bf16(CLAMP * torch.tanh(h / CLAMP))
    return bf16(torch.clamp_min(c, 0.0) ** 2)   # fmaxf semantics (NaN->0) differ only for NaN

def clamped_relu2_dense(h):        # NV/mlp.py Triton kernel: one rounding, NaN propagates
    c = CLAMP * torch.tanh(h / CLAMP)
    return bf16(torch.relu(c) ** 2)

def router(x_sc, Wg, bias):
    """x_sc bf16 [T,3072], Wg bf16 [512,3072], bias fp32 [512] -> idx [T,10], w fp32 [T,10]."""
    logits = x_sc @ Wg.T                                  # fp32, NOT rounded
    s = torch.sigmoid(logits)
    key = s + bias                                        # score-space bias
    key = torch.where(torch.isnan(key), torch.full_like(key, float("inf")), key)
    idx = torch.sort(key, dim=-1, descending=True, stable=True).indices[:, :TOPK]  # tie -> lower id
    w = s.gather(-1, idx)                                 # weights exclude bias
    w = w / w.sum(-1, keepdim=True) * RSCALE
    return idx, w

# ---------------- dense FFN / shared expert ----------------
def dense_ffn(x, W1, W2, arch="hopper"):
    """x: bf16 normed input [T,H]; W1 [I,H], W2 [H,I]: dequant_mxfp8(...) effective weights."""
    if arch == "blackwell": x = mxfp8_quant_act(x)[2]
    h = linear(x, W1)
    a = clamped_relu2_dense(h)
    if arch == "blackwell": a = mxfp8_quant_act(a)[2]
    return linear(a, W2)

# ---------------- MoE block ----------------
def moe_block(ffn_in, x_sc, P, arch="hopper"):
    """
    ffn_in: bf16 [T,3072] = ffn_norm(ffn wide-read)          (after attention)
    x_sc  : bf16 [T,3072] = shortcut_norm(shortcut wide-read) (block input)
    P: gate_w bf16[512,3072], router_bias f32[512], down_w bf16[768,3072], up_w bf16[3072,768],
       lat_norm_w bf16[768], w1/w1_s uint8 [512,4096,384]/[512,4096,24],
       w2/w2_s uint8 [512,768,2048]/[512,768,128], sh_w1/sh_w2 MXFP8 effective weights.
    Returns update (fp32) consumed by the wide-residual write.
    """
    idx, w = router(x_sc, P.gate_w, P.router_bias)
    z = linear(x_sc, P.down_w)                            # BF16 latent down, [T,768]
    T = z.shape[0]
    y = torch.empty(T, LAT, dtype=F32)
    for t in range(T):
        zin = z[t] if arch == "hopper" else mxfp8_quant_act(z[t])[2]
        acc = torch.zeros(LAT, dtype=F32)
        for k in range(TOPK):                             # slot order (U5)
            e = int(idx[t, k])
            W1 = dequant_mxfp4(P.w1[e], P.w1_s[e])        # [4096,768]
            W2 = dequant_mxfp4(P.w2[e], P.w2_s[e])        # [768,4096]
            h = bf16(W1 @ zin)
            a = clamped_relu2_routed(h)                   # Blackwell: + MXFP8 intermediate (U7)
            o = bf16(W2 @ a)
            acc = acc + o * w[t, k]                       # fp32 (maybe FMA, U5)
        y[t] = bf16(acc)
    y = rmsnorm(y, P.lat_norm_w)                          # RMSNorm(768)
    routed = linear(y, P.up_w)                            # BF16 latent up, [T,3072]
    shared = dense_ffn(ffn_in, P.sh_w1, P.sh_w2, arch)
    return routed + shared                                # fp32 sum, no bf16 rounding (fused write)

def wide_write(streams, update, write_logit, retention_logit, max_forget=0.1):
    """Context only (residual spec): streams bf16-valued fp32 [3,T,H]."""
    out = []
    for s in range(streams.shape[0]):
        wr = 2.0 * torch.sigmoid(write_logit[s])
        ret = 1.0 - max_forget * torch.sigmoid(-retention_logit[s])
        out.append(bf16(update * wr + streams[s] * ret))  # GPU uses fma(update, wr, x*ret)
    return torch.stack(out)

# ---------------- lm_head ----------------
def lm_head(h_final_bf16, W_out_bf16):
    return h_final_bf16 @ W_out_bf16.T                    # fp32 logits, never rounded to bf16
```
