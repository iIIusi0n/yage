# NemoChonk-Nano-95B-A7B: MTP drafter, tekken v15 prompt format, server behaviour

Reference = Mistral vLLM fork @16916ca, read-only. Checkpoint = the NemoChonk-Nano-95B-A7B directory.
Numeric ground truth = **Hopper (SM90)** path. Where Blackwell differs, it is called out.

Path prefixes used below:
- `R/` = the fork's root (Mistral5-NemoChonk-Preview)
- `MC/` = mistral-common **2.0.0rc1** wheel, package root `mistral_common/`
  (`pip download --no-deps mistral_common==2.0.0rc1`). The fork requires `mistral_common[image] >= 2.0.0rc1`
  (`R/requirements/common.txt:38`, `R/README.md:92`).
- `TF/` = transformers **5.27.1** `transformers/tokenization_mistral_common.py` (fork pins `>=5.18,<5.28`, `R/requirements/common.txt:11`).
- `CKPT:` = files in the checkpoint dir, read on the VM with `python3 -I`.

Checkpoint dir contents: LICENSE.md, README.md, 4 × consolidated safetensors + index, params.json, tekken.json.
It has **no generation_config.json and no SYSTEM_PROMPT.txt**.

---------------------------------------------------------------------------------------------------

## PART A — MTP drafter

### A.1 Config (CKPT:params.json `mtp`)

`mtp = {n_layers: 1, depth: 3, target_activation_layers: "-1", norm_strategy: "megatron", is_moe: true, nope: true(NoPE), shortcut_moe: true, dsa: {topk 2048, n_heads 4, head_dim 128, fp8_indexer true, fp8_kv_cache false, sharing null}}`

How the fork turns this into a draft config:
- `R/vllm/transformers_utils/configs/mistral.py:639-645` routes `mtp` into `mtp_config`.
- `get_mistral_large_5_mtp_config` (`mistral.py:850-937`) builds the draft config.
  - It starts from `copy.deepcopy(text_config)` (`:866`), so `head_dtype="float32"` (from `unemb_logits_in_fp32`, `:636-637`) is inherited.
  - It then sets: model_type `mistral_large5_mtp`, `num_hidden_layers=n_layers(1)`, `n_predict=1`, `mtp_depth=3`, `num_residual_streams=1` (no wide residual), `latent_moe_shortcut=shortcut_moe`, `mtp_norm_strategy`.
  - The MTP's own DSA params are index_topk 2048 / 4 heads / dim 128 / fp8 indexer.
- `R/vllm/config/speculative.py:106` lists `mistral_large5_mtp` in `MTPModelTypes`; `:861-867` call the builder.
- Sequential MTP: a **single layer is re-run `num_speculative_tokens` times**. `R/vllm/v1/worker/gpu/spec_decode/mtp/config.py:94-103` warns that k>1 reuses the same layer.
  - With `num_speculative_tokens=3` = depth 3, the layer is used 3× per decode step.
- `index_share_for_mtp_iteration` → NotImplementedError (`mistral.py:639-645`).
  `share_mtp_topk_indices` stays False, so the MTP indexer computes its own top-k on every pass.

### A.2 Weight names (CKPT tensors → vLLM)

`R/vllm/models/mistral/mistral_large5/nvidia/mtp.py:52-79` (`map_ml5_mtp_weight_name`) and `model.py:234-273` (`_map_ml5_layer_subname`):

| checkpoint | vLLM module | dtype/shape in CKPT |
|---|---|---|
| `mtp_linear.weight` (+`qscale_weight` [3072,192] f32) | `model.eagle_linear` | BF16 [3072, 6144] |
| `mtp_norm_e.weight` | `model.norm_e` (RMSNorm) | BF16 [3072] |
| `mtp_norm_h.weight` | `model.norm_h` | BF16 [3072] |
| `mtp_norm.weight` | `model.norm` (final) | BF16 [3072] |
| `mtp_layers.0.attention_norm` | `layers.72.input_layernorm` | BF16 |
| `mtp_layers.0.ffn_norm` | `layers.72.post_attention_layernorm` | BF16 |
| `mtp_layers.0.shortcut_moe_pre_norm` | `layers.72.mlp.shortcut_norm` | BF16 |
| `mtp_layers.0.attention.wq/wk/wv/wo` (+qscale) | `self_attn.qkv_proj / o_proj` | BF16 wq[4096,3072], wk/wv[256,3072], wo[3072,4096] |
| `…attention.indexer.wq_b` (+qscale) | indexer `wq_b` | BF16 [512,3072] |
| `…indexer.wk`, `…indexer.weights_proj` | indexer `wk_weights_proj` (merged) | BF16 [128,3072], [4,3072], no qscale |
| `…indexer.k_norm.{weight,bias}`, `…indexer.q_input_norm.{weight,bias}` | LayerNorm-with-bias (UNVERIFIED: exact norm type) | BF16 |
| `mtp_layers.0.gate` | `mlp.gate` (GateLinear, fp32 compute) | BF16 [512,3072] |
| `mtp_layers.0.router_biases` | `mlp.router_biases` | F32 [512] |
| `mtp_layers.0.routed_expert_down_proj / _norm / _up_proj` | latent projections | BF16 [768,3072] / [768] / [3072,768], no qscale |
| `mtp_layers.0.experts.N.w1/w2(.weight_scale)` | routed experts, packed MXFP4 | U8 w1 [4096,384]+scale[4096,24]; w2 [768,2048]+scale[768,128] |
| `mtp_layers.0.shared_experts.w1/w2` (+qscale) | shared expert (ClampedReLU2FeedForward) | BF16 [4096,3072]/[3072,4096] |

Layer index = 72 (num target layers) + 0 (`mtp.py:321` `layer_offset`). The draft has **no own embedding or lm_head**:
- `has_own_embed_tokens=False`, `has_own_lm_head=False` (`mtp.py:303-304`).
- `load_eagle_model` shares the target `embed_tokens` and `lm_head` (`R/vllm/v1/worker/gpu/spec_decode/eagle/utils.py:44-76, 87-114, 117-170`).
- It also shares the target `topk_indices_buffer` (`eagle/utils.py:159-168`; placeholder `mtp.py:244-251`).

### A.3 Exact forward (one MTP pass)

**Which target hidden state is used:** the target's **post-final-norm** output, the same tensor that feeds the lm_head.
- `MistralLarge5Model.forward` returns `block_input[0][0]` (`model.py:783-831`). That is the last layer's fused `WideRead(wide_residual_readout, norm)` (`model.py:763-768`), or else `wide_residual_readout.read_normed(residual_streams, self.norm)`.
- `read_normed` computes `norm(read(streams).to(norm.weight.dtype))` (`wide_residual.py:446-447`).
- The runner passes `draft_hidden_states = hidden_states` (`R/vllm/v1/worker/gpu/model_runner.py:2396`).
- ML5 defines no `get_mtp_target_hidden_states`, so the plain hidden states are used (`spec_decode/utils.py:22-38`).
- `target_activation_layers "-1"` = last layer. No aux layers are concatenated (`target_dependent_ar/speculator.py:148-154`).

**Input pairing:** the hidden state `h_P` at target position P is paired with the embedding of token `x_{P+1}`, and drafts the token at P+2.
- Comment at `target_dependent_ar/speculator.py:352-355`.
- Target `input_ids` are shifted left by one (`_prepare_prefill_inputs_kernel`, `speculator.py:442-522`).

Forward, from `mtp.py:273-297` and the decoder layer `mtp.py:167-192`; `positions` is deleted, so the layer is NoPE:

```
e   = norm_e(Embed(x_{P+1}))                    # RMSNorm eps=1e-5 (params norm_eps), mtp.py:226-233
h   = norm_h(h_P)                                # megatron strategy: both normed BEFORE concat
x0  = W_mtp_linear · concat([e, h], -1)          # ORDER = [embedding | hidden], mtp.py:104-117; [3072 x 6144], no bias
# --- single decoder layer (no wide residual: residual=None on entry) ---
a   = SparseMQA( attention_norm(x0) )            # input_layernorm; NoPE DSA; indexer sees the normed input
r1  = x0 + a                                     # fused add+RMSNorm: post_attention_layernorm(a, residual=x0)
f   = ffn_norm(r1)                               #   -> returns (normed f, residual r1)
s   = shortcut_moe_pre_norm(x0)                  # shortcut uses the PRE-attention residual x0
routed = up_proj( routed_expert_norm( Experts( down_proj(s), router_logits=gate(s) ) ) )
shared = shared_experts(f)                       # w2( clamped_relu2( w1 f ) )
out_ffn = routed + shared
y   = mtp_norm( out_ffn + r1 )                   # final fused add+norm, mtp.py:293-296
logits = lm_head_target(y)                       # shared target head, fp32 head (see A.6)
y is ALSO the next step's "hidden" input (single tensor return; _run_model returns same tensor twice)
```

Supporting refs:
- Latent MoE forward (`moe.py:431-453`):
  - `router_logits = gate(router_input)`
  - `routed_input = routed_expert_down_proj(down_proj_input)`
  - `experts(...)` → `routed_expert_norm` → `routed_expert_up_proj`
  - `shared = shared_experts(ffn_input)`
  - The MTP layer calls it as `mlp(normed_ffn, routed_in, routed_in)` (`mtp.py:186`).
- Gate: `GateLinear(out_dtype=fp32, force_fp32_compute=True)` (`moe.py:307-313`).
- Routing (`sigmoid_bias_routing`, `moe.py:154-192`):
  - `scores = sigmoid(logits_fp32)`
  - keys = `scores + router_bias`, because `router_bias_space "score"` (CKPT params `moe`)
  - top-10 by keys; weights = `scores[topk] / sum * routed_scale` (3.16 in params). It always renormalises.
- Expert activation: `CLAMPED_RELU2_NO_MUL`, reference `relu(16·tanh(x/16) → rounded to BF16)²` (`moe.py:195-199`).
- The shared-expert Triton op computes `relu(16·tanh(x/16))²` in fp32 and rounds **after** squaring (`mlp.py:33-35`, used at `mlp.py:103-109`).
  - Note the different rounding points. UNVERIFIED which point the Hopper Humming expert kernel actually uses.
- Clamp scale 16.0 = params `squared_relu_tanh_clamp_scale`.

**Logits soft-cap:** `softmax_tanh_gating: null`, so there is no soft-cap (`mtp.py:367-370`, target `model.py:1067-1070`).

### A.4 Depth 3 = re-running the single layer

TargetDependentAR flow: `R/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`, built on `autoregressive/speculator.py`.

1. **"Prefill" pass** (`_prefill`, `speculator.py:339-389`). It runs on every token the target just processed in this step, after rejection.
   - Inputs:
     - draft `input_ids[i]` = target token at i+1, with the last slot set to the **token just sampled by verification** (`last_sampled`, or `next_prefill_token` in chunked prefill);
     - hidden = target `h_i`;
     - positions and seq_lens are copied from the target;
     - `query_len -= num_rejected` (`_prepare_prefill_inputs_kernel`, `:442-522`).
   - This (re)writes the MTP KV/indexer cache for those positions from *target* hidden states.
   - Draft token 1 = sample from logits at the last token (`:374-383`). Its hidden output y is saved (`:384-387`).
2. **Decode steps 2..k** (`_decode`, `:391-439`; loop `autoregressive/speculator.py:243-275`, fused variant `:322-357`).
   - One token per request:
     - input_id = previous draft token;
     - hidden = the MTP's **own** previous output y (post-`mtp_norm`), **not** a target hidden;
     - position +1, seq_len +1 (`_prepare_decode_inputs_kernel`, `:564-616`; `advance_draft_positions=True`, `autoregressive/speculator.py:113-116`).
   - Each step writes one KV/indexer slot; `_update_draft_inputs_kernel` is at `:619-689`.
   - So depth-d uses the MTP's normalised output as `h` and goes through `norm_h` again.
3. The 3 drafts go to the target verification forward of the next step. Draft slots beyond `num_spec_tokens` are set to −1 (`model_runner.py:2480-2530`).

Weights are identical across the 3 steps (same module, `mtp/config.py:94-103`).

### A.5 MTP caches

- The MTP layer is its own attention layer (index 72). It has its **own paged KV cache plus indexer cache**.
  - Draft rows are packed into the hybrid block: `_draft_row_bytes_per_token` adds attention + indexer bytes per token (`indexer.py:467-489, 512`).
- `cache_config` is shared with the target, because the model config/quant config are only swapped during construction (`mtp.py:347-358`).
- `MistralLarge5ForCausalLMConfig.verify_and_update_config` sets `cache_dtype = "fp8_ds_mla"` when `index_topk` is set and cache_dtype is `auto`, with block_size 64 (`R/vllm/model_executor/models/config.py:2123-2128`).
  - So **MTP KV is stored as fp8_ds_mla** like the target, even though CKPT `mtp.dsa.fp8_kv_cache=false`.
  - The `dsa_fp8_kv_cache` field is read into the config but consumed nowhere (grep).
  - UNVERIFIED at runtime: the inference rests on the shared cache_config.
- KV layout: K/V head size 256 stored as one [K|V] row; fp8_ds_mla row = 528 bytes (`sparse_mqa.py:1-26`); `is_fp8 = kv_cache_dtype=="fp8_ds_mla"` (`sparse_mqa.py:471`).
  - On Hopper, the Triton sparse-MQA kernels are used (`sparse_mqa.py:9`, `:475-503`).
- Indexer cache: fp8, row = `head_dim + head_dim/128*4` = 132 bytes (`indexer.py:459-464`). index_topk 2048.
  - For contexts ≤ 2048 tokens, sparse attention = dense attention.
- Rejected draft positions are simply overwritten: the next prefill pass rewrites KV from the target hidden states at the accepted positions (A.4 step 1).

### A.6 Precision of the MTP linears — **Hopper vs Blackwell**

Quant config resolution:
- `params.quantization` (BLOCK, fp8_e4m3, block 1×32, UE8M0, `qdynamic_act:true`) is remapped to `{"quant_method":"modelopt","quantization":{"quant_algo":"MXFP8","exclude_modules":["*lm_head","*output"],"packed_mxfp4_routed_experts":true}}` (`mistral.py:277-345`).
  - `wq_b` is not excluded because `quantize_indexer_q_projection=true`.
- With packed experts, `MistralModelOptMxfp4Mxfp8RoutedExpertsConfig` is selected (`mxfp4_routed_experts.py:449-509`; README `R/README.md:212`).
- The draft gets its own quant config built from the draft model config (`get_draft_quant_config`, `R/vllm/model_executor/models/utils.py:1204-1226`).
  - Modules without FP8 scales are added to `exclude_modules` (`fp8_scales.py:150-172`; `mtp.py:331-341`).
- The checkpoint stores trunk linears as **BF16 weight + f32 power-of-two `qscale_weight` [N, K/32]**: 112 qscale_weight tensors, **0 qscale_act**.
  - At load, `quantize_weight_to_mxfp8` computes `w_fp8 = clamp(w_bf16 / scale, ±448).to(float8_e4m3fn)` (RNE) and `e8m0 = exponent(scale)` (`model.py:133-189`, `prepare_ml5_weights` `model.py:910-1027`).
- Linear spec for algo MXFP8: weight `kMxfp8Static`, activation **`kMxfp8Dynamic`** (requested W8A8) (`R/vllm/model_executor/layers/quantization/modelopt.py:3551-3554`). The kernel is chosen in `init_mxfp8_linear_kernel` (`kernels/linear/__init__.py:1100-1160`).

CUDA kernel priority (`kernels/linear/__init__.py:611-621`):
1. FlashInferCutedsl — sm100/103 only (`mxfp8/flashinfer.py:167-177`).
2. FlashInferCutlass — ≥sm100 (`:71-80`).
3. **Marlin** — sm75+ (`mxfp8/marlin.py:28-38`; `marlin_utils_fp8.py:29-30`).
4. Then b12x, Emulation, Humming, …

| module (MTP) | Hopper SM90 (ground truth) | Blackwell SM100 |
|---|---|---|
| `mtp_linear` [3072×6144], `wq/wk/wv` (merged qkv), `wo`, `indexer.wq_b`, `shared_experts.w1/w2` | **MXFP8 weight-only, W8A16**: Marlin MXFP8 runs the W8A8 request as A16 (`marlin.py:19,25-26,40-44`). The fallback is allowed with a warning unless `VLLM_STRICT_QUANT_SCHEME=1` (`quant_utils.py:366-393`). **Activations stay BF16, not quantized.** Effective weight = `e4m3(w/2^e)·2^e`, which is exactly representable in BF16. | **W8A8 MXFP8**: FlashInfer CuTe-DSL/CUTLASS with dynamic per-1×32 UE8M0 activation quantization (`flashinfer.py:97,185` return `kMxfp8Dynamic`) |
| `gate` | BF16 weight, fp32 compute/output (`moe.py:307-313`) | same |
| `routed_expert_down_proj`, `routed_expert_up_proj` | **BF16** (no qscale in CKPT → excluded, `fp8_scales.py:158-172`) | same |
| `indexer.wk` + `weights_proj` (`wk_weights_proj`) | **BF16**, `quant_config=None` (`indexer.py:616-622`) | same |
| routed experts (MXFP4 packed) | `Mxfp4MoEMethod` with backend forced to **Humming** (`moe.py:261-266`; `mxfp4_routed_experts.py:500-505`). The activation key resolves to None because ML5 sets no `qat_activation_key` (`quantization/mxfp4.py:531-541`; `oracle/mxfp4.py:521-528`), so it is **W4A16, BF16 activations**. UNVERIFIED: runtime log. | `MistralMxfp4Mxfp8BF16MoEMethod`, **W4A8 MXFP8** activations (`mxfp4_routed_experts.py:165`; README `:54`) |
| lm_head (shared target head) | unquantized BF16 weight, **fp32 output** via `torch.mm(..., out_dtype=fp32)` (`logits_processor.py:146-177`). `head_dtype` comes from the draft config (deepcopy of text config with `head_dtype=float32`, `mistral.py:636-637, 866`; `LogitsProcessor` reads `get_current_vllm_config().model_config.head_dtype`, `logits_processor.py:95-96`). | same |
| norms, router bias | BF16 weights; router biases fp32 | same |

**Hopper bottom line for Gaudi:**
- Dequantize every qscale'd linear once at load to its MXFP8-rounded BF16 value; run BF16 GEMMs with fp32 accumulation.
- Do not quantize activations.
- Experts: MXFP4-dequantized weights × BF16 activations.
- These hold only under default env (no `VLLM_BATCH_INVARIANT`, no `--linear-backend`, no `VLLM_STRICT_QUANT_SCHEME`).
  - UNVERIFIED: under `VLLM_BATCH_INVARIANT` the list is re-prioritised to Humming (`kernels/linear/__init__.py:1135-1141`), which may change activation handling.

### A.7 Draft sampling

- Defaults:
  - `draft_sample_method="greedy"` (`R/vllm/config/speculative.py:696-702`)
  - `rejection_sample_method="standard"` (`:610-617`)
  - `enable_adaptive_verification=False` (`:633`)
  - `draft_temperature_scale=None` (`:704-713`)
- Drafts are `argmax(draft_logits_fp32)` (`spec_decode/speculator.py:614-661`, `greedy_argmax` when `draft_logits is None`).
  - Draft logits are not stored: `use_draft_logits` only applies for probabilistic drafting (`speculator.py:165-285`), so draft probs are one-hot.
  - Drafting ignores top_k/top_p/min_p (`speculator.py:733-738`).

### A.8 Verification / acceptance (rejection sampling)

Per request per step, the target runs on `[last_sampled, d1, d2, d3]` and gets 4 logit rows.
- `RejectionSampler._verify` (`spec_decode/rejection_sampler.py:268-321`) first applies **the same processing as normal sampling** to all rows (`sampler.apply_sampling_params`, `sample/sampler.py:226-287`), in this order:
  1. fp32 copy
  2. logits processors
  3. thinking_budget
  4. **temperature** (in place, skipped if all temps ∈ {0,1}, `sample/states.py:108-119`)
  5. **min_p** (threshold = `max_logit + log(min_p)` on post-temperature fp32 logits, below → −inf; `sample/min_p.py:8-45`)
  6. top_k/top_p
- Kernel `_rejection_kernel` (`rejection_sampler_utils.py:532-806`):
  - **greedy (temp==0)**: accept iff `target_argmax == draft`. On the first mismatch, output the target argmax.
  - **temp>0**: `u = tl_rand32(seed, pos, includes_zero=False)` (`sample/gumbel.py:67-70`); accept iff `target_logprob(d) > log(u) + draft_logprob(d)`.
    - With one-hot drafts `draft_logprob = 0` (`:128-205`), so accept iff **p_target(d) > u**. p_target is the softmax of the processed logits (after temp, min_p, top-k/p).
  - On reject at slot j: resample from the residual.
    - For a one-hot draft the residual is target logits with the rejected token set to −inf, i.e. renormalised p_target without d (`_resample_kernel`, `:843-1080`).
    - General case: log-space `max(p−q,0)`.
    - Sampling is a Gumbel-max seeded by (seed, position) (`_seeded_resample_argmax`, `:807-841`).
  - If all 3 are accepted, the **bonus** token is sampled from the target logits at the 4th row, same kernel.
- Placeholder (−1) drafts are invalid and handled as "sample from target" (`rejection_sampler.py:125-154`).
- The default seed is random per request if none is given (`sample/states.py:57-91`).
- `needs_processing = temp≠0 and (temp≠1 or min_p≠0 or top_k≠V or top_p≠1)` (`states.py:57-91`).
- Exact numeric match with the reference RNG is not reproducible on Gaudi (Triton Philox `tl.rand`).
  - What matters is the distributional equivalence: the output distribution equals target sampling.
- Structured output (Mistral grammar, C.3) also validates spec tokens: drafts are truncated after the first grammar-invalid token (`R/vllm/v1/structured_output/__init__.py:335-351`), and the grammar bitmask is applied to the verify rows.

### A.9 Target GDP (Gated DeltaNet "GDP") rollback on rejection

No copy-back is needed. The target keeps **per-position state snapshots** and the next step starts from the one at the last accepted token.
- Recurrent state: `num_spec+1` (=4) state slots per request; state shape `[v_heads=24, v_dim=64, k_dim=128]`, **fp32** by default (`gdp.py:867-902`).
  - During a verify forward, token t writes its post-update state into window column t (`gdp.py:455-510`).
  - The next window reads `slots[num_accepted-1]` (`cake_window_slots`, `gdp.py:514-522`).
- Conv state length = `conv_kernel-1 + num_spec` = 3+3 (`gdp.py:867-888`). `causal_conv1d_update` starts at `conv_state_token_offset = num_accepted-1` (sliding window; `R/vllm/model_executor/layers/mamba/ops/causal_conv1d.py:860-874`).
  - The spec verify path is at `gdp.py:1290-1340`.
- `num_accepted_tokens` (accepted drafts + 1):
  - initialised to 1 (`v1/worker/gpu/model_states/mamba_hybrid.py:95-97`), reset per new request (`:135`);
  - passed into attn metadata (`:283-296`);
  - updated from `num_sampled` after each step (`postprocess_state`, `:390-414`).
- Attention/indexer KV for rejected positions is not rolled back. `seq_len` excludes them and the next step overwrites them.
- UNVERIFIED edge cases: chunked prefill + spec together, and preemption/resume. See also `gdp.md` in this directory.

---------------------------------------------------------------------------------------------------

## PART B — tekken v15 tokenizer and prompt format

### B.1 tekken.json (CKPT, read-only dump)

- Top-level keys: `config, vocab, special_tokens, image, model_settings_builder`.
- `config`: `version "v15"`, `num_vocab_tokens 262144`, `default_vocab_size 262144`, `default_num_special_tokens 1000`, and `pattern` =
  ```
  [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
  ```
- `vocab`: 261144 BPE entries (ranks 0..261143; ranks 0..255 are the single bytes, rank 0 = `\x00`).
- `special_tokens`: 1000 entries. Named specials (id: token):

| id | token | id | token |
|---|---|---|---|
| 0 | `<unk>` | 14/15/16 | `[PREFIX]` `[MIDDLE]` `[SUFFIX]` |
| **1** | **`<s>` (BOS)** | 17 | `[SYSTEM_PROMPT]` |
| **2** | **`</s>` (EOS)** | 18 | `[/SYSTEM_PROMPT]` |
| 3 | `[INST]` | 19 | `[TOOL_CONTENT]` |
| 4 | `[/INST]` | 24 | `[AUDIO]` |
| 5 | `[AVAILABLE_TOOLS]` | 25 | `[BEGIN_AUDIO]` |
| 6 | `[/AVAILABLE_TOOLS]` | 32 | `[ARGS]` |
| 7 | `[TOOL_RESULTS]` | 33 | `[CALL_ID]` |
| 8 | `[/TOOL_RESULTS]` | **34** | **`[THINK]`** (is_control=False) |
| 9 | `[TOOL_CALLS]` | **35** | **`[/THINK]`** (is_control=False) |
| 10 | `[IMG]` | 36 | `[MODEL_SETTINGS]` |
| 11 | `<pad>` | 37 | `[/MODEL_SETTINGS]` |
| 12 | `[IMG_BREAK]` | 13 | `[IMG_END]` |

  All other ids up to 999 are `<SPECIAL_n>`.
- **There are no reasoning-effort tokens.** Effort is JSON inside `[MODEL_SETTINGS]…[/MODEL_SETTINGS]`.
- `image`: `{image_patch_size 14, max_image_size 1540, spatial_merge_size 2}`. Matches params `vision_encoder` (image_token_id 10, break 12, end 13).
- `model_settings_builder`:
  ```json
  {"reasoning_effort": {"type":"enum","accepts_none":true,"default":"high","values":["low","high","max"]},
   "json_schema":      {"type":"json_schema","accepts_none":false,"default":null}}
  ```
- BOS/EOS lookups are by name `<s>`/`</s>` (`MC/tokens/tokenizers/tekken.py:424-432`).

### B.2 Text encoding (tekken = tiktoken byte-level BPE)

- `Tekkenizer.__init__` (`MC/tokens/tokenizers/tekken.py:185-235`) does three things:
  - it fills missing specials up to 1000;
  - it sets inner vocab = `vocab_size − num_special` = 261144;
  - it builds `tiktoken.Encoding(pat_str=pattern, mergeable_ranks=…, special_tokens={})`.
- `_reload_mergeable_ranks` (`tekken.py:663-697`): `token_bytes` (base64) → rank = index i.
- `encode(s)` = `tiktoken.encode_ordinary(s)` with every id **+1000**, plus optional BOS/EOS (`tekken.py:479-496`). This means:
  - the regex pre-splits the text, then rank-ordered byte-pair merges (standard tiktoken) run inside each piece;
  - **special-token strings in user text are never parsed as specials** (`encode_ordinary`), so a literal "[INST]" is plain text.
- Decode: id<1000 → special, else `mergeable bytes[id−1000]` (`tekken.py:640-660`).
- vLLM decoding with `skip_special_tokens=True` (the default) still keeps `[TOOL_CALLS] [ARGS] [THINK] [/THINK]` (ids 9, 32, 34, 35) and drops the other specials, EOS included (`R/vllm/tokenizers/mistral.py:466-512, 515-560`). The parsers rely on this.

### B.3 Chat → tokens (InstructTokenizerV15)

Pipeline in the reference:
1. OpenAI request → `MistralCommonBackend.apply_chat_template` (`TF:1038-1240`).
   - It calls `ChatCompletionRequest.from_openai(messages, tools, continue_final_message, reasoning_effort, **kwargs)`, then `encode_chat_completion`.
   - `add_generation_prompt` has no effect: nothing is appended after `[/INST]`.
2. Normalisation (`MC/protocol/instruct/normalize.py`):
   - consecutive same-role messages are merged (`:375-419`);
   - tool messages are re-sorted into tool-call order (V13, `:593-608`);
   - settings are built from the tekken `model_settings_builder` (V15, `:610-680`).
3. Validation (V15 validator, `MC/protocol/instruct/validator.py:765-777`):
   - system messages: text/audio only (no images, no think);
   - V13+ assistant: text + think chunks (`:686-700`);
   - `ValidationMode.test` is used by vLLM's tokenizer (`R/vllm/tokenizers/mistral.py`, from_pretrained).
4. Encoding (`MC/tokens/tokenizers/instruct.py`), with the rules below.

Encoding rules:
- **BOS** first (`encode_instruct`, `instruct.py:193-276`).
- **System**: `[SYSTEM_PROMPT]` text `[/SYSTEM_PROMPT]`, encoded **in place** as its own message (V7 `encode_system_message`, `:1004-1020`). Never merged into a user message (asserts at `:1040, 1072`).
- **User** (V2 `encode_user_message` `:518-577`, V7 content `:1022-1046`):
  - only at the **first** user message (V13 position = first, `:1397-1494`): `[AVAILABLE_TOOLS]` + `json.dumps([tool.model_dump(…exclude strict)], ensure_ascii=False)` + `[/AVAILABLE_TOOLS]`, then the settings block;
  - then `[INST]` content `[/INST]`.
- **Settings** (V15 `_encode_settings`, `:1520-1540`):
  - `[MODEL_SETTINGS]` + `json.dumps({k: v for k in sorted(keys)}, ensure_ascii=False)` (exclude_none; only top-level keys sorted) + `[/MODEL_SETTINGS]`;
  - **omitted entirely** if `settings == ModelSettings.none()`. With the tekken default this never happens: effort is always "high" if not given.
  - Test expectation: `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]` (`MC tests/unit/integrations/chat_templates/test_v15.py:77-122`). UNVERIFIED: the test file is from the sdist/git, not the wheel.
  - Order `[SYSTEM_PROMPT] < [AVAILABLE_TOOLS] < [MODEL_SETTINGS] < [INST]` (same test `:160-185`).
- **Assistant** (V7 `:1265-1294`, V13 think/tool calls):
  - content chunks first; a think chunk = `[THINK]` text `[/THINK]` (closed);
  - then each tool call = `[TOOL_CALLS]` name `[ARGS]` `json.dumps(arguments, ensure_ascii=False)`. There is **no call id** in v13+ and each call has its own `[TOOL_CALLS]`;
  - then **EOS (2)**, unless it is a prefix/continue_final_message turn.
  - OpenAI `reasoning`/`reasoning_content` on past assistant messages becomes `ThinkChunk(closed=True)` **prepended** (`MC/protocol/instruct/messages.py:386-450`), so prior reasoning is re-encoded if the client sends it back.
  - UNVERIFIED: end-to-end through vLLM's message conversion; vLLM message field `reasoning` is at `R/vllm/entrypoints/openai/chat_completion/protocol.py:113`, with `reasoning_content` renamed at `:617-633`.
- **Tool result**: `[TOOL_RESULTS]` content `[/TOOL_RESULTS]`, with no id in v13+ (`:1397-1494`). Content may contain chunks/images (V15).
- **Images** (user content):
  - If content = [text…, image] with the image **last** and all others text, the image is **moved first** (`_maybe_put_image_first`, `:842-851`; `force_img_first=True` for user messages, `:233`).
  - Tokens: `([IMG]*w + [IMG_BREAK])*h` with the final `[IMG_BREAK]` replaced by `[IMG_END]` (`MC/tokens/tokenizers/image.py:313-314`).
  - Size (`image.py:279-293`):
    - `ratio = max(H,W)/1540`;
    - if ratio>1, scale H,W by 1/ratio (rounded);
    - `w = (W-1)//28 + 1`, `h = (H-1)//28 + 1` (patch 14 × merge 2);
    - resize to `(w*28, h*28)` with cv2 INTER_AREA on float32;
    - divide by 255;
    - normalise with mean (0.48145466, 0.4578275, 0.40821073) and std (0.26862954, 0.26130258, 0.27577711);
    - convert to CHW;
    - RGBA is composited over white (`image.py:117-118, 170-186, 223-242`).

Example (system + tools + effort default + 2 turns with reasoning + parallel tool calls + tool results + image):

```
<s>[SYSTEM_PROMPT]You are…[/SYSTEM_PROMPT]
[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", …}}][/AVAILABLE_TOOLS]
[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
[INST][IMG][IMG]…[IMG_BREAK]…[IMG][IMG_END]What city is this?[/INST]
[THINK]…prior reasoning (only if client sent it)…[/THINK]It is Paris.</s>
[INST]Weather there and in Lyon?[/INST]
[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_weather[ARGS]{"city": "Lyon"}</s>
[TOOL_RESULTS]{"t": 12}[/TOOL_RESULTS][TOOL_RESULTS]{"t": 14}[/TOOL_RESULTS]
                      ← generation starts here (model emits [THINK]…[/THINK] answer </s>)
```

Line breaks above are for readability only; there are no newline tokens between blocks.

- With `response_format` json_schema/json_object, vLLM passes `response_format` to mistral-common (`R/vllm/renderers/mistral.py:61-70`).
  - The settings then become `{"json_schema": <schema>, "reasoning_effort": "high"}` (sorted keys; builder `MC/tokens/tokenizers/model_settings_builder.py:205-307`; `ResponseFormat.get_schema`, `MC/protocol/instruct/request.py:186-203`).
  - json_object yields `{"anyOf":[{"type":"object"},{"type":"array"}]}` (`request.py:26`).

### B.4 Default system prompt

**None.**
- The mistral-tokenizer path never injects one; no SYSTEM_PROMPT.txt exists in the checkpoint.
- `default_system_prompt` exists only in mistral-common's HF-jinja chat-template *generator* (`MC/integrations/chat_templates/chat_templates.py:31-90,143,202`), which `--tokenizer-mode mistral` does not use.

---------------------------------------------------------------------------------------------------

## PART C — server behaviour

### C.1 reasoning_effort: real default = **"high"**

- OpenAI request `reasoning_effort` defaults to None (`R/vllm/entrypoints/openai/chat_completion/protocol.py:294-303`).
- `resolve_chat_params` only forwards it if not None. It also sets `enable_thinking = effort != "none"` (`R/vllm/renderers/base.py:600-620`). The only default mechanism is the server's `reasoning_effort_map` (`renderers/types.py:107-108`, `params.py:68-76`), which is unset here.
- vLLM pops `enable_thinking` before calling mistral-common (`R/vllm/tokenizers/mistral.py:222-223, 418-419`). It rejects values not in mistral-common's `ReasoningEffort` enum (`mistral.py:177-192`; enum none/minimal/low/medium/high/xhigh/max, `MC/protocol/instruct/request.py:69-92`).
- In mistral-common: `ChatCompletionRequest.reasoning_effort=None` (`request.py:257`) goes to `FieldBuilder._build_from_optional`, which returns the tekken default **"high"** (`model_settings_builder.py:82-96`). The enum builder requires a default (`:180-202`).
- Allowed values for this checkpoint: `low | high | max` (tekken builder).
  - UNVERIFIED: the exact error for "none"/"medium". It is presumably rejected by the enum builder conversion.
- So the **model card ("High (default)", CKPT README:95-111) is correct**. The fork README line 229 ("defaults to low when omitted") is **wrong** for this code and checkpoint.

### C.2 Sampling defaults and stop conditions

- Server fallback defaults (`protocol.py:720-728`): temperature 1.0, top_p 1.0, top_k 0 (off), min_p 0.0, repetition 1.0, presence 0, frequency 0.
  - Precedence: request → server `default_sampling_params` → these (`protocol.py:764-800`).
- CKPT README:95-111 recommends temp 1.0, top_p 1.0, **min_p 0.005**. min_p is **not** a server default (fork README:228); the client must send it.
- `generation_config="auto"` (`R/vllm/config/model.py:388`). With no generation_config.json, `GenerationConfig.from_model_config` is used (`model.py:2122-2155`; `transformers_utils/config.py:1409-1435`).
  - `get_diff_sampling_param` (`model.py:2157-2215`) yields only neutral values. UNVERIFIED that it is empty; the mistral config adapter sets no sampling fields.
- `skip_special_tokens` defaults to True (`protocol.py:739-742`).
- Max tokens: `max_completion_tokens` (or deprecated `max_tokens`, `:271-276, 700-704`). Default = remaining context (UNVERIFIED exact helper).
- Stop: EOS id 2 (`</s>`, unless `ignore_eos`), `stop`/`stop_token_ids` from the request, max tokens, and grammar termination (C.3). There are no other stop ids.
  - UNVERIFIED: no extra eos ids are added from config; grep found none in the mistral adapter.

### C.3 Grammar always applied (llguidance)

For every chat request with a grammar-capable Mistral tokenizer and `--tool-call-parser mistral`, `MistralParser.adjust_request` builds a lark grammar via mistral-common `GrammarFactory`. This happens even with `tool_choice: none` (`R/vllm/renderers/online_renderer.py:911-953`; `R/vllm/parser/mistral.py:359-472`):
- it sets `structured_outputs.grammar` and `_grammar_from_parser=True`;
- it clears `response_format` and folds it into the grammar (`parser/mistral.py:433-435, 457-458`).

Backend and constraint start:
- Lark + Tekken + backend auto → **guidance** backend (`R/vllm/sampling_params.py:1384-1399`).
- `reasoning_ended=True`, so the grammar constrains from the **first** token (`protocol.py:654-672`).

Grammar shape:
- Template `MC/guidance/data/think_grammar.lark.jinja`:
  - no tools / tool_choice none: `start: body; body: think? content; think: <[34]> content <[35]>; content: (/(.|\n)+/)+`;
  - auto + tools: `body: think? (content | fcalls)`, `fcalls: content? fcall`.
- `fcall` = `[TOOL_CALLS] SAFE_WS? name [ARGS] SAFE_WS? %json{schema} SAFE_WS?` (`MC/guidance/grammar_factory.py:101`). It is `(…)+` if parallel calls are allowed (`:220-284`).
  - Non-strict tools: name `/.+/`, args `{"type":"object"}`.
- Specials appear as `<[id]>` (`:334-341`).
- tool_choice default: `auto` if tools are given, else `none` (`protocol.py:991-1002`).
- `required`/named tool choice: `MistralToolParser.supports_required_and_named=False` (`R/vllm/tool_parsers/mistral_tool_parser.py:21-55`). UNVERIFIED: exact handling.
- **Gaudi consequence:** EOS is only allowed where the grammar accepts, i.e. `[THINK]` must be closed before EOS.
  - UNVERIFIED: the exact llguidance token-mask behaviour (EOS handling and lexer greediness around `<[35]>`).

### C.4 Reasoning parser + tool-call parser output

Both `--reasoning-parser mistral` and `--tool-call-parser mistral` are thin adapters over `R/vllm/parser/mistral.py:MistralParser` (`registered_adapters.py:26,143-145`).

State machine (`parser/mistral.py:176-292`):
- Initial state CONTENT. `reasoning_encoding="special_token"` because `[THINK]` is in the vocab (`:295-357`).
- `[THINK]` (id 34) → REASONING. A duplicate `[THINK]` is absorbed.
- `[/THINK]` → CONTENT. A stray `[/THINK]` in CONTENT is absorbed.
- `[TOOL_CALLS]` from REASONING or CONTENT → TOOL_NAME (ends reasoning).
- TOOL_NAME → TOOL_ARGS on `[ARGS]` (consumed) or `{` (kept).
- Another `[TOOL_CALLS]` while in ARGS → closes the current call, starts the next.
- Flags (`parser_engine_config.py:85-145`, `mistral.py:176-292`): `wait_for_reasoning`, `stream_arg_deltas`, `tool_args_json`, `strip_trailing_reasoning_whitespace`, `drop_whitespace_only_content_before_tools`, `strip_content_whitespace_with_tools=True`.

Non-streaming response:
- `message.reasoning` = text between `[THINK]`/`[/THINK]`, rstripped (`parser_engine.py:610-664`).
- `message.content` = the rest (None/whitespace dropped before tool calls).
- `message.tool_calls[] = {id: 9 random alphanumerics (parser/mistral.py:85-100), type:"function", function:{name, arguments: first JSON value of the args text via raw_decode, trailing text dropped ("{}" if empty), :958-975}}`.
- Field name is `reasoning` (`ChatMessage`, `protocol.py:101-113`), not `reasoning_content`.
- finish_reason `tool_calls` when calls are present. UNVERIFIED: line not traced.

Streaming:
- `DeltaMessage{content?, reasoning?, tool_calls?}`; empty `tool_calls` are omitted (`R/vllm/entrypoints/generate/base/protocol.py:357-367`).
- Reasoning text streams as `delta.reasoning`, content as `delta.content`.
- Per tool call:
  - first delta `{index, id, type:"function", function:{name}}`;
  - argument text then streams as `function.arguments` chunks;
  - the opening `{` is re-emitted together with the name so the client sees a valid JSON prefix (`_handle_arg_chunk`, `parser/mistral.py:917-944`).
- `set_prompt_token_ids` only matters when the initial state is REASONING, so it is a no-op for Mistral (`parser_engine.py:291-301`).

---------------------------------------------------------------------------------------------------

## Uncertainties (summary)

1. Hopper linear kernel (Marlin W8A16) is inferred from kernel priority/support code, not a runtime log; `VLLM_BATCH_INVARIANT`/`--linear-backend` would change it.
2. Hopper MTP experts: Humming W4A16 (no activation quant) is inferred; ML5 sets no `qat_activation_key`.
3. MTP KV cache = fp8_ds_mla (shared cache_config) despite `mtp.dsa.fp8_kv_cache=false`. Inferred, not observed.
4. The draft lm_head is fp32 via the inherited `head_dtype` (deepcopy). High confidence, not observed.
5. Expert vs shared-expert clamped-ReLU² rounding point on the Humming path.
6. Exact llguidance masking (EOS placement, `[THINK]` closing) and tool_choice=required/named handling.
7. GDP rollback edge cases (chunked prefill + spec, preemption). The RNG is not bit-reproducible off-CUDA.
8. Whether past-turn `reasoning` survives vLLM's message conversion into mistral-common ThinkChunks.
