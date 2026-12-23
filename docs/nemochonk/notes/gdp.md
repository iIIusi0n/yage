# GDP (Gated DeltaProduct) mixer: implementable spec for Mistral 5 Nano (NemoChonk-Nano-95B-A7B)

Reference: Mistral's vLLM fork (Mistral5-NemoChonk-Preview, commit 16916ca).
All paths below are relative to that repo root. `gdp.py` = `vllm/models/mistral/mistral_large5/nvidia/gdp.py`,
`model.py` = `vllm/models/mistral/mistral_large5/nvidia/model.py`, `FLA/` = `vllm/third_party/flash_linear_attention/ops/`.
Other short names: `gdp_decode_prep.py`, `wide_residual.py`, `fp8_scales.py`, `mxfp4_routed_experts.py` live next to gdp.py;
`causal_conv1d.py` = `vllm/model_executor/layers/mamba/ops/causal_conv1d.py`; `mamba_utils.py` = `vllm/model_executor/layers/mamba/mamba_utils.py`;
`layernorm.py` = `vllm/model_executor/layers/layernorm.py`; `layernorm_guard.py`, `l2norm.py`, `fused_recurrent.py`, `chunk*.py`,
`cumsum.py`, `solve_tril.py`, `wy_fast.py`, `utils.py` = files in `FLA/`; `modelopt.py` = `vllm/model_executor/layers/quantization/modelopt.py`;
`quant_activation.py` = `vllm/model_executor/layers/fusion/quant_activation.py`; `mistral.py` = `vllm/transformers_utils/configs/mistral.py`;
`gdp_recur.py` = `vllm/models/nemotron_shortcut/nvidia/gdp_recur.py`; tests under `tests/models/...` as written.
Read-only analysis: nothing was run. Closed-source kernels (cuDNN "Frost", FlashInfer "Cake") could not be inspected.

Nano GDP constants (params.json `gdp` -> HF config, `vllm/transformers_utils/configs/mistral.py:551-572`):

| symbol | value | config field |
|---|---|---|
| D (hidden) | 3072 | `hidden_size` |
| H (q/k heads = v heads) | 24 | `linear_num_key_heads` = `linear_num_value_heads` (must be equal, mistral.py:556-564) |
| DK (q/k head dim) | 128 | `linear_key_head_dim` |
| DV (v head dim) | 64 | `linear_value_head_dim` |
| NH (Householder steps/token) | 3 | `linear_num_householder` |
| conv kernel | 4 | `linear_conv_kernel_dim` |
| decay lower bound | None (no clamp) | `linear_decay_lower_bound` |
| q_dim / k_dim / v_dim / gate_dim | 3072 / 9216 / 4608 / 1536 | gdp.py:723-726 |
| conv_dim = q+k+v | 16896 | gdp.py:875-877 |
| o_norm eps | 1e-5 (`norm_eps` -> `rms_norm_eps`, mistral.py:228) | gdp.py:794 |
| l2-norm eps | 1e-6 (hard-coded in kernels) | FLA/l2norm.py:139-140, FLA/fused_recurrent.py:133-134 |
| q scale | DK^-0.5 = 1/sqrt(128) | FLA/chunk.py:262-263, FLA/fused_recurrent.py:645-646, gdp.py:344 |
| model dtype | bfloat16 | mistral.py:498-503 |

---

## 0. Hopper numerics (the designated ground truth) — summary

The fork README says Hopper runs "GDP through FLA" (README.md:86) and cuDNN Frost GDP prefill is Blackwell-only
(README.md:85). Nano is served TP=1 on 1x H100/H200 (README.md:82) with MTP `num_speculative_tokens=3`
(README.md:178-187). On SM90 the GDP mixer runs as follows.

| stage | Hopper (SM90) op | precision / output dtype | cite |
|---|---|---|---|
| input | `normed` = input_layernorm output of the wide-residual read | BF16, **not quantized** (wqkv_gate is unquantized, so the fused read emits no MXFP8 copy) | model.py:417-421, 491, 524-527; wide_residual.py:529-541 |
| q,k,v,gate projection | `wqkv_gate` = cat(wq,wk,wv,wo_gate), `UnquantizedLinearMethod` | BF16 x BF16, FP32 accumulate, BF16 out | gdp.py:732-738, 1535-1542; §1 |
| decay/beta projection | `w_decay_beta` = cat(w_decay,w_beta); always unquantized. M<=32 tokens: `ll_bf16_gemm` (enabled on SM90); fused decode: Triton GEMV/GEMM in `gdn_decode_prep`; else cuBLAS | BF16 x BF16, FP32 accumulate, **BF16 out** | gdp.py:739-748, 751-762, 1112-1129, 1625-1636; gdp_decode_prep.py:579 |
| short conv | Triton `causal_conv1d_fn` (prefill) / `causal_conv1d_update` or fused `gdn_decode_prep` (decode); width 4, no bias, SiLU | FP32 products+sum, BF16 out | gdp.py:1416-1437; causal_conv1d.py:356-512 |
| gates | `compute_log_decay` + `sigmoid` in torch | FP32 | gdp.py:672-681, 930-936 |
| prefill core | FLA `chunk_gated_delta_rule` on Householder-expanded steps, `use_qk_l2norm_in_kernel=True`, chunk = 64 **steps** | many BF16 intermediates (see §0.1), state carried FP32 | gdp.py:160-203, 1509-1524; FLA/chunk.py |
| decode core | FlashInfer Cake `cake_gated_delta_product_mtp` if `is_cake_gdp_supported` on SM90 (UNVERIFIED, likely), else FLA `fused_recurrent_gated_delta_rule` on expanded steps | FP32 recurrence, FP32 state, BF16 out | gdp.py:1339-1395, 454-511, 560-639 |
| recurrent state | `[24, 64(DV), 128(DK)]` per sequence | **FP32** (`mamba_ssm_cache_dtype=auto` -> float32) | gdp.py:867-902 |
| conv state | last 3 (+num_spec) **raw pre-conv** q|k|v rows | BF16 (model dtype) | gdp.py:867-902; mamba_utils.py:108-126 |
| gated norm | FLA Triton `layer_norm_fwd_kernel`: RMSNorm over groups of 64 of `o * silu(gate)` | FP32 math, BF16 out | gdp.py:792-798, 1572; layernorm_guard.py:118-165 |
| out projection | `o_proj` (= `wo`), `UnquantizedLinearMethod` | BF16 x BF16, FP32 acc, BF16 out | gdp.py:767-775, 1572 |

**Projection precision is BF16 on every platform**, not MXFP8/FP8 W8A8: see §1. `quantize_attn_projections` in
params.json is read nowhere in the repo (grep: zero hits), so it has no effect on serving.

### 0.1 Hopper prefill rounding points (FLA chunk path)

`gated_delta_net_prefill` (gdp.py:160-203) expands every token into NH=3 consecutive delta-rule "steps"
(`_expand_householder_updates`, gdp.py:122-147): step n = 3t+j, j=0..2; q only on j=2 (zeros elsewhere), log-decay g
only on j=0 (zero elsewhere), k/v/beta of Householder j on step j. Then `chunk_gated_delta_rule(...,
use_qk_l2norm_in_kernel=True)` with default scale and `output_final_state=True`. Inside (FLA/chunk.py:115-142, 39-86),
per sequence, chunks of BT=64 **steps** (FLA/utils.py:32) counted from the sequence's first step (varlen chunk indices):

1. `q̂ = bf16( q * rsqrt(sum(q²) + 1e-6) )`, `k̂ = bf16( k * rsqrt(sum(k²) + 1e-6) )` — FP32 math, **stored BF16**
   (FLA/l2norm.py:92-106 default path `l2norm_fwd_kernel2`; output `empty_like(x)` = BF16, l2norm.py:145-146).
2. `γ = chunk-local inclusive cumsum(g)` in FP32 (FLA/cumsum.py:216-225, output float).
3. `A[i,j] = (k̂_i·k̂_j) * exp(γ_i-γ_j) * β_i` for i>j, else 0; FP32 (FLA/chunk_scaled_dot_kkt.py:83-95; A stored FP32, FLA/chunk.py:49).
4. `Ai = bf16( (I + A)^-1 )` — blockwise 16x16 forward substitution + merges in FP32 ("ieee" dot precision),
   **rounded once to BF16 (RTNE)** (FLA/solve_tril.py:441-514; FLA/chunk.py:51-53 `output_dtype=k.dtype`).
5. `u = bf16( Ai @ bf16(β ⊙ v) )`, `w = bf16( Ai @ bf16(β ⊙ exp(γ) ⊙ k̂) )` (FLA/wy_fast.py:80-96, 118-119).
6. Per chunk, with S = FP32 state at chunk start (FLA/chunk_delta_h.py:113, 178, 208-241, 290-294, 311):
   - `Sb = bf16(S)` (stored `h` is BF16, `k.new_empty`, chunk_delta_h.py:373; dot uses `.to(b_w.dtype)`)
   - `v_new = u - w @ Sbᵀ` in FP32; a BF16 copy `bf16(v_new)` is stored for the output (chunk_delta_h.py:222-227)
   - `S ← S * exp(γ_last) + ( k̂ᵀ @ bf16( v_new ⊙ exp(γ_last - γ) ) )ᵀ` with the **unrounded** v_new, one rounding
     after the gate scaling (chunk_delta_h.py:236-294; FP32 accumulate, state kept FP32)
   - output (FLA/chunk_o.py:114-134): `o_i = scale*exp(γ_i)*(q̂_i @ Sbᵀ) + scale*( bf16(M ⊙ (q̂ k̂ᵀ) ⊙ exp(γ_i-γ_j)) @ v_new )`,
     M = lower-triangular incl. diagonal; stored **BF16**.
7. Final state FP32 (chunk_delta_h.py:374-375) written back to the pool (gdp.py:1524). Token output = output of its
   step j=2 (gdp.py:203), BF16.

Consequences (UNVERIFIED magnitude, tests allow atol 2e-2 vs the exact recurrence, tests/models/nemotron_shortcut/test_gdp_kernels.py:242-245):
- Hopper prefill is NOT bit-equal to Hopper decode for the same tokens; prefill rounds q̂/k̂, Ai, u, w, v_new and the
  chunk-start state to BF16 for the tensor-core dots; decode does none of that.
- Chunk boundaries fall every 64 steps = every 21⅓ tokens of a *scheduled prefill piece*. Where vLLM's scheduler splits a
  prompt (chunked prefill, `max_num_batched_tokens`; on Hopper also prefix-cache split points, since Hopper exports no
  in-kernel checkpoints, gdp.py:437-451) changes the chunking and therefore the bits. UNVERIFIED: the exact split
  policy in a given serving config.
- FLA kernels are `@triton.autotune`d over block sizes (e.g. BK in {32,64,128} for the kkᵀ dot, chunk_scaled_dot_kkt.py:26-33);
  the chosen config changes FP32 summation order, so even Hopper is not run-to-run bit-reproducible across processes.
- Triton fp32 `exp`, `/`, `sqrt`, `rsqrt` lower to approximate PTX (`ex2.approx`, `div.full`, `rsqrt.approx`) unless
  `div_rn`/`sqrt_rn` are used (they are not in these kernels). UNVERIFIED exact lowering for the pinned Triton.

### 0.2 Hopper decode

- Without MTP: one-token windows. With MTP (README default, num_spec=3): verify windows of 4 tokens, each token's state
  snapshot kept in its own slot; next step resumes from the last accepted token's slot (gdp.py:1288-1337, 454-511).
- If FlashInfer Cake supports SM90 for width 1/4 (`_cake_supports_windows`, gdp.py:910-928; nemotron tests run Cake on SM90
  or SM10x, test_gdp_kernels.py:34-39 — so most likely yes, UNVERIFIED for FlashInfer 0.7.6.post1 pinned in
  requirements/cuda.txt:13): Cake computes `log_decay = -exp(A_log)*softplus(decay_logit+dt_bias)` and `sigmoid(beta_logit)`
  in-kernel in FP32 from the **BF16** logits, l2-norms q/k in FP32 (no BF16 rounding), FP32 state, BF16 output
  (gdp.py:575-598). Cake uses approximate intrinsics and flushes denormals; Cake's dot-product lane split depends on the
  window width (8 lanes for T in {1,4,8}, else 4: nemotron_shortcut/nvidia/gdp_recur.py:20-33, 391-395).
- Else FLA `fused_recurrent_gated_delta_rule_fwd_kernel` over expanded steps (FLA/fused_recurrent.py:118-160):
  FP32 everything, `x / sqrt(sum x² + 1e-6)` l2norm, BF16 output.
- With full CUDA graphs and pure decode/verify batches the conv + decay/beta projection run fused in `gdn_decode_prep`
  (gdp.py:1087-1110, 1131-1206); its conv is bitwise the Triton update kernel (gdp_decode_prep.py:100-106).

### 0.3 Where Blackwell (SM100/SM103) differs

- Prefill: cuDNN Frost `run_gdp_fwd` (gdp.py:229-394, 1467-1508) instead of FLA chunk: native Householder product (no
  step expansion), in-kernel q/k l2norm, in-kernel sigmoid of **FP32-cast** beta logits (gdp.py:290-293), in-kernel log
  decay from BF16 decay logits + A_log + dt_bias (`safe_gate`, gdp.py:296-306, 348-354), scale 128^-0.5, state read/written
  directly in the FP32 pool, BF16 output. Internal precision/chunking (64 "updates", gdp.py:443-445) is closed source:
  UNVERIFIED whether it rounds q̂/k̂/intermediates to BF16 like FLA.
- Decode: same Cake call as Hopper (when supported); otherwise the same FLA recurrent fallback.
- Projections, conv, gated norm, o_proj: identical code on both (BF16).

---

## 1. Projections and their precision

Fusion (gdp.py:730-748; weight stacking model.py:1042-1048, 1165-1178):
- `wqkv_gate` = MergedColumnParallelLinear(3072 -> [3072, 9216, 4608, 1536]) = `cat([wq, wk, wv, wo_gate], dim=0)`,
  weight [18432, 3072]. Output split: columns `[0,16896)` = mixed q|k|v ("mixed_qkv"), `[16896,18432)` = gate
  (gdp.py:1535-1542).
- `w_decay_beta` = `cat([w_decay, w_beta], dim=0)`, weight [96, 3072], `quant_config=None` always (gdp.py:739-748).
  Output split: `[:, :24]` decay logits, `[:, 24:96]` beta logits (gdp.py:1553-1555).
- `o_proj` = `wo` [3072, 1536] (model.py `_map_ml5_layer_subname`: `attention.wo.` -> `self_attn.o_proj.`).
- `conv1d` = `cat([q_conv1d, k_conv1d, v_conv1d], dim=0)` [16896, 4], `quant_config=None` (gdp.py:777-785).
- `A_log`, `dt_bias`: FP32 parameters [24] (gdp.py:786-791); BF16 checkpoint values are upcast exactly by
  `default_weight_loader`'s copy.

Precision decision (why BF16, not MXFP8):
1. params.json `quantization` is OCP-MXFP8 (`fp8_e4m3`, BLOCK, (1,32), ue8m0; mistral.py:277-284) -> ModelOpt MXFP8 config,
   excludes only `*lm_head`, `*output` (mistral.py:322-340). Nano's packed MXFP4 experts select the subclass
   `MistralModelOptMxfp4Mxfp8RoutedExpertsConfig` (`mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts`, README.md:212;
   mxfp4_routed_experts.py:449-509), still a `ModelOptMxFp8Config`.
2. `MistralLarge5ForCausalLMConfig.verify_and_update_config` calls `exclude_ml5_modules_without_fp8_scales`
   (vllm/model_executor/models/config.py:2079-2088), which reads safetensors headers and, if the checkpoint has no
   `qscale_weight`/`weight_scale` for `attention.wo_gate`, `attention.w_beta`, `attention.w_decay` (fp8_scales.py:26, 175-198),
   appends `"<prefix>.layers.{i}.self_attn.*"` for **every linear_attention block i** to `exclude_modules`
   (fp8_scales.py:159-172, 107-116). Docstring: "ML5 checkpoints keep DeltaNet mixers and latent-MoE projections in BF16
   without exporting qscale_weight" (fp8_scales.py:3-9). This is platform-independent.
3. Excluded modules get `UnquantizedLinearMethod` (modelopt.py:302-305; fused `wqkv_gate` is excluded when all its shards are,
   modelopt.py:270-272). So `wqkv_gate` and `o_proj` are BF16 GEMMs.
4. Cross-check: had they been MXFP8 targets with BF16 weights and no qscale, loading would assert
   (`prepare_ml5_weights`, model.py:1023-1025) — there is no online scale computation for MXFP8 linears. So with the
   given checkpoint (no GDP qscales) BF16 is the only consistent outcome.
5. `_linear_precision_sets_for_module` (model.py:875-907) only classifies modules *after* construction
   (UnquantizedLinearMethod -> `bf16_linears`), driving the loader: GDP weights are passed through as BF16.

Input: `MistralLarge5DecoderLayer.forward` passes `normed` (BF16 RMSNorm output) as `hidden_states` and
`linear_input` as `qkv_gate_input` (model.py:524-527). The fused wide read only produces an MXFP8 copy when the consuming
linear has input quant key `kMxfp8Dynamic` (wide_residual.py:529-541); `UnquantizedLinearMethod` has none
(quant_activation.py:82-86), so `linear_input` is the same BF16 `normed` tensor. `w_decay_beta` reads `hidden_states`
(= `normed`) too (gdp.py:1544-1552).

Output dtypes: all three GEMMs BF16 out (FP32 accumulation; accumulation order implementation-defined: cuBLAS,
`ll_bf16_gemm` split-K for M<=32 on SM90/SM100 (gdp.py:751-762), or Triton GEMV with BLOCK_K=2048 / split-K GEMM in
`gdn_decode_prep` (gdp_decode_prep.py:233-324, 327-466)). Decay and beta **logits are rounded to BF16** before the gates.

## 2. Layouts (head-major Householder ordering)

From `_split_qkv` (gdp.py:938-959), `_beta_logits` (gdp.py:961-964), confirmed by `_store_split_qkv`
(gdp_decode_prep.py:148-167) and `_out_columns` (gdp_decode_prep.py:223-229):

- mixed_qkv channel c (= wqkv_gate output row, = conv1d weight row, = conv-state channel):
  - q: c in [0, 3072): head h = c // 128, d = c % 128.
  - k: c in [3072, 12288): kc = c-3072; **head h = kc // 384, Householder j = (kc // 128) % 3, d = kc % 128**
    i.e. `k.view(T, 24, 3, 128)` — head-major, then Householder index.
  - v: c in [12288, 16896): vc = c-12288; **h = vc // 192, j = (vc // 64) % 3, d = vc % 64** (`v.view(T, 24, 3, 64)`).
- gate (wo_gate rows): index h*64 + d (matches core output `[T, 24, 64]` flattened, gdp.py:1230-1232).
- w_decay rows: head h (24).
- w_beta rows: **h*3 + j** (`beta.unflatten(-1, (24, 3))`).
- Conv channel order = the above q|k|v order (conv1d weight is the same cat; gdp.py:777-785, model.py:1176-1178).
- Cross-check: nemotron_shortcut uses a different, Householder-major `[tokens, n, heads, ...]` layout and v|k|q channel
  order (test_gdp_kernels.py:96-100, test_gdp_prefill_paths.py:26-28, 116) — do not copy that for ML5.
- UNVERIFIED (cannot check without trainer code): that the trainer's wk/wv row order is head-major; vLLM loads the rows
  with no permutation, so head-major is what the reference computes.

## 3. Short causal conv1d

- Applied to all 16896 q|k|v channels (not the gate, not decay/beta), per channel (depthwise), kernel 4, **no bias**
  (`bias=False`, gdp.py:782; `None` passed, gdp.py:1417-1437), activation **SiLU** on all channels (q, k and v).
- Order: projection (BF16) -> conv -> SiLU -> BF16 store -> split q/k/v -> (q,k l2norm inside the core kernel). v is never
  normalized.
- Arithmetic (causal_conv1d.py:356-512; update kernel 945-1116 identical): `acc = 0 (fp32)`;
  `acc += x[t-3]*w[c,0]; acc += x[t-2]*w[c,1]; acc += x[t-1]*w[c,2]; acc += x[t]*w[c,3]` (products of BF16 values
  upcast to FP32, exact in FP32, so FMA contraction cannot change results), then `acc = acc / (1 + exp(-acc))`,
  stored to a BF16 tensor (`out = empty_like(x)` with x cast to conv-state dtype BF16, causal_conv1d.py:576-577, 768).
  Weight column 3 multiplies the current token.
- Tokens before sequence start are zero when the sequence has no cached state (causal_conv1d.py:174-181).
- Conv state (per sequence): the last `3 + num_spec` **raw (pre-conv, post-projection) BF16** rows of mixed_qkv
  (causal_conv1d.py:189-292; gdp_decode_prep.py:88-99, 115). Shape `[16896, 3+num_spec]` (dim-first) or transposed
  (gdp.py:875-888). With MTP the window offset is `num_accepted_tokens - 1` (gdp_decode_prep.py:81-92).

## 4. q/k normalization, q scale, beta, decay

- q, k: L2 normalization over the 128-dim head vector, `x / sqrt(sum(x²) + 1e-6)` (eps **added to the sum of squares**,
  not the mean), FP32. FLA prefill: `x * rsqrt(sum + 1e-6)` then BF16 (l2norm.py:102-106); FLA recurrent:
  `x / sqrt(sum + 1e-6)` FP32 (fused_recurrent.py:132-134); Cake: `k * rsqrt(|k|² + 1e-6)` (gdp_recur.py:13-14 describes it).
  Each Householder key k_{t,j} is normalized separately.
- q scale: normalized q multiplied by 128^-0.5 (fused_recurrent.py:135; chunk_o.py:134; gdp.py:344).
- beta: `β = sigmoid(beta_logit.float())`, FP32, in (0,1) (gdp.py:930-936). **No ×2** (no negative eigenvalues).
  Comment: "In float32 as in training" (gdp.py:935).
- Decay (gdp.py:672-681): `g = -exp(A_log.float()) * softplus(decay_logit.float() + dt_bias)` in FP32
  (`F.softplus`, beta 1, threshold 20: returns x when x > 20, else log1p(exp(x))). `lower_bound` is None for Nano, so no
  `clamp_min` (gdp.py:679-680; cuDNN in-kernel decay used exactly when lower_bound is None, gdp.py:296).
  `g` is a log-decay; the multiplicative decay is `alpha = exp(g)` in (0,1].
- `decay_logit` = BF16 output of `w_decay` row h; `dt_bias`, `A_log` FP32 (BF16 checkpoint values).

## 5. Recurrence (Gated DeltaProduct, 3 Householder steps per token)

State per head: `S ∈ R^{64×128}` (rows = value dim, cols = key dim), FP32 (gdp.py:883-887, 890-902: "float32 unless
mamba_ssm_cache_dtype says otherwise, as the trainer keeps it"). Per token t (semantics of all paths; plain reference in
tests/models/nemotron_shortcut/test_gdp_kernels.py:65-81 and gdp_recur.py:7-15; expansion gdp.py:129-135):

```
S ← exp(g_t) · S                       # decay ONCE, before the first Householder step
for j = 0, 1, 2:                       # Householder order = j index in the layout of §2
    k̂ = l2norm(k_{t,j})
    r = v_{t,j} − S k̂                  # [64]
    S ← S + β_{t,j} · r k̂ᵀ             # = S (I − β k̂ k̂ᵀ) + β v k̂ᵀ
o_t = S · (l2norm(q_t) · 128^-0.5)     # read AFTER all 3 steps, [64] -> BF16
```

Only the first step gets the decay; the comment says the native model gives the other steps decay logit −inf, i.e.
softplus = 0 (gdp.py:132-134). Fresh sequences start from S = 0 (gdp.py:1509-1510, 1468-1470).

## 6. Output gate, o_norm, wo

`self.o_norm = RMSNormGated(1536, eps=1e-5, group_size=64, norm_before_gate=False, activation="silu")` (gdp.py:792-798),
called as `o_norm(core_out, gate)` then `o_proj` (gdp.py:1572). With `norm_before_gate=False`
(layernorm.py:324-325, 375-393; Triton kernel layernorm_guard.py:118-165):

```
x = core_out.float() * (gate.float() * sigmoid(gate.float()))     # gate FIRST (mamba2 style)
per head (group of 64 channels): rstd = rsqrt(mean(x²) + 1e-5)
y = bf16( x * rstd * o_norm_weight[c].float() )                   # weight is per channel, 1536 entries
out = bf16( y @ wo.T )                                             # [T, 3072], BF16 GEMM
```

Per-channel weight: stride_w_group = group_size for a 1-D weight (layernorm_guard.py:412). `core_out` is the BF16
buffer the core kernels write (gdp.py:1559-1561), so the core output is rounded to BF16 before gating.
UNVERIFIED: `gate*sigmoid(gate)` vs `gate/(1+exp(-gate))` — Triton computes `z * tl.sigmoid(z)`; the torch native path uses
`F.silu`.

## 7. Prefill vs decode, stored state, path matrix

| batch part | conv | core | where |
|---|---|---|---|
| prefill tokens | `causal_conv1d_fn` (reads/writes conv state, `has_initial_state`) | Blackwell+cuDNN: Frost; else FLA chunk (Hopper) | gdp.py:1416-1427, 1456-1524 |
| 1-token decodes (no MTP) | `causal_conv1d_update` or fused `gdn_decode_prep` | Cake (width 1) if supported, else FLA recurrent | gdp.py:1428-1455, 1131-1206, 1339-1395 |
| MTP verify windows (width 4) | `causal_conv1d_update` w/ `num_accepted_tokens` or fused prep | Cake (width 4) if supported & window full, else FLA recurrent with per-token slots | gdp.py:1288-1337 |

Stored per sequence: conv state (BF16 raw rows, §3) + recurrent state `[24, 64, 128]` FP32. With MTP, per-token
snapshot slots (`spec_state_indices_tensor`), conv state length 6.

Numerics differences between paths (all share the BF16 inputs q,k,v (post-conv), BF16 logits, FP32 state, BF16 output):
- FLA recurrent (decode fallback): exact sequential FP32 recurrence over expanded steps (approx exp/div/sqrt).
- Cake (decode): same math, FP32, approximate intrinsics + FTZ, width-dependent reduction split.
- FLA chunk (Hopper prefill): §0.1 BF16 rounding of q̂, k̂, (I+A)^-1, u, w, v_new, chunk-start state and the q·k attention
  matrix before tensor-core dots; chunk = 64 steps.
- cuDNN Frost (Blackwell prefill): closed; UNVERIFIED internal precision.
- Test tolerances: Cake vs FP32 recurrence out atol 2e-3/rtol 2e-2, state atol 2e-4/rtol 2e-3 (test_gdp_kernels.py:139-140);
  chunked prefill vs recurrence out atol 2e-2, state atol 5e-3 (test_gdp_kernels.py:242-245).

Ground truth: per coordinator, Hopper. On Hopper that means FLA-chunk numerics for prompt tokens and Cake (or FLA
recurrent) numerics for generated tokens. The simplest self-consistent formulation of the *math* is the FP32 per-token
recurrence of §5 (= FLA `fused_recurrent`); to match Hopper prefill rounding, emulate §0.1 (code in §9).

## 8. Positions

GDP reads no positions: `del positions` (gdp.py:1532-1534). `"nope": "nope"` only affects sparse-MQA layers
(`nope_layer_flags`, mistral.py:692-695). Order of tokens enters only through the conv and the recurrence.

## 9. Plain-PyTorch pseudo-implementation (single sequence)

```python
import torch, torch.nn.functional as F
H, DK, DV, NH, D = 24, 128, 64, 3, 3072
QD, KD, VD, GD = H*DK, H*NH*DK, H*NH*DV, H*DV        # 3072, 9216, 4608, 1536
CONV = QD + KD + VD                                     # 16896
SCALE = DK ** -0.5
bf16 = lambda x: x.to(torch.bfloat16)
f32 = lambda x: x.to(torch.float32)

# ---- weights (checkpoint names, all BF16 except A_log/dt_bias held in FP32) ----
# W_qkvg = cat([wq, wk, wv, wo_gate]) [18432, 3072]   W_db = cat([w_decay, w_beta]) [96, 3072]
# conv_w = cat([q_conv1d, k_conv1d, v_conv1d]) [16896, 4]   A_log, dt_bias: f32 [24]
# o_norm [1536] bf16   wo [3072, 1536] bf16

def linear_bf16(x, W):                       # BF16 GEMM, FP32 accumulate, one rounding
    return bf16(f32(x) @ f32(W).T)

def front(x_normed, W):                      # x_normed: [T, 3072] bf16 (input_layernorm output)
    y = linear_bf16(x_normed, W.qkvg)        # [T, 18432]
    raw_qkv, gate = y[:, :CONV], y[:, CONV:]
    db = linear_bf16(x_normed, W.db)         # [T, 96]  -> logits are BF16
    T = x_normed.shape[0]
    return raw_qkv, gate, db[:, :H], db[:, H:].reshape(T, H, NH)   # beta index h*3+j

def conv_silu(raw_qkv, conv_state, conv_w):  # conv_state: [3, CONV] bf16 raw rows (zeros for a fresh seq)
    xs = torch.cat([conv_state, raw_qkv], 0) # [3+T, CONV] bf16
    w = f32(conv_w)
    T = raw_qkv.shape[0]
    out = torch.empty(T, CONV)
    for t in range(T):
        acc = f32(xs[t]) * w[:, 0]
        acc = acc + f32(xs[t+1]) * w[:, 1]
        acc = acc + f32(xs[t+2]) * w[:, 2]
        acc = acc + f32(xs[t+3]) * w[:, 3]
        out[t] = acc / (1 + torch.exp(-acc))
    return bf16(out), xs[-3:].clone()        # new conv state = last 3 RAW rows

def split(qkv):                              # qkv: [T, CONV] bf16 (post conv+silu)
    T = qkv.shape[0]
    q = qkv[:, :QD].reshape(T, H, DK)
    k = qkv[:, QD:QD+KD].reshape(T, H, NH, DK)   # head-major, then Householder j
    v = qkv[:, QD+KD:].reshape(T, H, NH, DV)
    return q, k, v

def gates(decay_logit, beta_logit, A_log, dt_bias):
    g = -torch.exp(A_log) * F.softplus(f32(decay_logit) + dt_bias)   # [T,H]   threshold 20
    beta = torch.sigmoid(f32(beta_logit))                             # [T,H,NH]
    return g, beta

def l2n(x):                                  # FP32, eps on the sum of squares
    x = f32(x)
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)

# ---- exact recurrence = decode semantics (FLA fused_recurrent / Cake) ----
def core_step(S, q_t, k_t, v_t, g_t, beta_t):   # S: [H, DV, DK] f32; q_t [H,DK]; k_t [H,NH,DK]; v_t [H,NH,DV]
    S = S * torch.exp(g_t)[:, None, None]
    for j in range(NH):
        kj = l2n(k_t[:, j])                                   # [H, DK]
        r = f32(v_t[:, j]) - torch.einsum('hvk,hk->hv', S, kj)
        S = S + (beta_t[:, j, None] * r)[:, :, None] * kj[:, None, :]
    o = torch.einsum('hvk,hk->hv', S, l2n(q_t) * SCALE)      # [H, DV]
    return S, bf16(o)

def core_recurrent(q, k, v, g, beta, S0):       # prefill done the decode way (math ground truth)
    S, outs = S0.clone(), []
    for t in range(q.shape[0]):
        S, o = core_step(S, q[t], k[t], v[t], g[t], beta[t])
        outs.append(o)
    return torch.stack(outs), S

# ---- Hopper prefill emulation: FLA chunk_gated_delta_rule on expanded steps (§0.1) ----
def core_hopper_prefill(q, k, v, g, beta, S0, BT=64):
    T = q.shape[0]; N = T * NH
    qe = torch.zeros(N, H, DK, dtype=torch.bfloat16); qe[NH-1::NH] = q   # q only on last step
    ke = k.transpose(1, 2).reshape(N, H, DK)                              # step n = 3t + j
    ve = v.transpose(1, 2).reshape(N, H, DV)
    ge = torch.zeros(N, H); ge[0::NH] = g                                 # decay only on first step
    be = beta.transpose(1, 2).reshape(N, H)
    rs = lambda x: f32(x) * torch.rsqrt((f32(x) ** 2).sum(-1, keepdim=True) + 1e-6)
    qn, kn = bf16(rs(qe)), bf16(rs(ke))                                   # BF16-rounded normalized q,k
    S = S0.clone()                                                        # [H, DV, DK] f32
    out = torch.empty(N, H, DV, dtype=torch.bfloat16)
    for c0 in range(0, N, BT):                                            # chunks restart at each scheduled prefill piece
        sl = slice(c0, min(c0 + BT, N)); L = sl.stop - sl.start
        gc = torch.cumsum(ge[sl], 0)                                      # [L,H] f32, inclusive
        for h in range(H):
            K, V, Q, b, gh = f32(kn[sl, h]), f32(ve[sl, h]), f32(qn[sl, h]), be[sl, h], gc[:, h]
            dg = gh[:, None] - gh[None, :]
            A = torch.tril((K @ K.T) * torch.exp(dg) * b[:, None], -1)    # f32
            Ai = f32(bf16(torch.linalg.inv(torch.eye(L) + A)))            # FLA: blockwise f32, one BF16 rounding
            u = f32(bf16(Ai @ f32(bf16(V * b[:, None]))))
            w = f32(bf16(Ai @ f32(bf16((K * b[:, None]) * torch.exp(gh)[:, None]))))   # FLA op order
            Sb = f32(bf16(S[h]))                                          # chunk-start state as BF16 for the dots
            vnew32 = u - w @ Sb.T                                         # [L, DV] f32
            vnew = f32(bf16(vnew32))                                      # stored copy, used by the output
            Aqk = f32(bf16(torch.tril((Q @ K.T) * torch.exp(dg), 0)))
            o = (Q @ Sb.T) * torch.exp(gh)[:, None] * SCALE + (Aqk @ vnew) * SCALE
            out[sl, h] = bf16(o)
            gl = gh[-1]
            vd = f32(bf16(vnew32 * torch.exp(gl - gh)[:, None]))           # unrounded v_new, one rounding
            S[h] = S[h] * torch.exp(gl) + (K.T @ vd).T                    # state stays f32
    return out[NH-1::NH], S                                               # token output = its last step

def out_proj(core_out, gate, o_norm_w, wo):  # core_out [T,24,64] bf16 ; gate [T,1536] bf16
    T = gate.shape[0]
    z = f32(gate)
    x = f32(core_out).reshape(T, GD) * (z * torch.sigmoid(z))
    xg = x.reshape(T, H, DV)
    xg = xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + 1e-5)
    y = bf16(xg.reshape(T, GD) * f32(o_norm_w))
    return linear_bf16(y, wo)                # [T, 3072] bf16 -> wide-residual write

# ---- full mixer ----
def gdp_prefill(x_normed, W, conv_state, S0, hopper_exact=True):
    raw, gate, dl, bl = front(x_normed, W)
    qkv, conv_state = conv_silu(raw, conv_state, W.conv)
    q, k, v = split(qkv)
    g, beta = gates(dl, bl, W.A_log, W.dt_bias)
    core = core_hopper_prefill if hopper_exact else core_recurrent
    o, S = core(q, k, v, g, beta, S0)
    return out_proj(o, gate, W.o_norm, W.wo), conv_state, S

def gdp_decode_step(x_normed_1, W, conv_state, S):      # one token
    raw, gate, dl, bl = front(x_normed_1, W)
    qkv, conv_state = conv_silu(raw, conv_state, W.conv)
    q, k, v = split(qkv)
    g, beta = gates(dl, bl, W.A_log, W.dt_bias)
    S, o = core_step(S, q[0], k[0], v[0], g[0], beta[0])
    return out_proj(o[None], gate, W.o_norm, W.wo), conv_state, S
```

Notes for the Gaudi port: the only rounding points are (1) BF16 GEMM outputs (q|k|v|gate, decay/beta logits, wo),
(2) BF16 conv+SiLU output, (3) BF16 core output, (4) BF16 gated-norm output, plus on the Hopper prefill path the BF16
intermediates of §0.1 (note the state update uses the FP32 v_new). Everything else is FP32.

---

## Uncertainties (UNVERIFIED)

1. Whether FlashInfer 0.7.6.post1's Cake (`is_cake_gdp_supported`) runs on SM90 for widths 1 and 4; if not, Hopper decode
   = FLA `fused_recurrent` (math identical, last-bit differences).
2. cuDNN Frost (Blackwell prefill) and Cake internals are closed source: internal rounding of q̂/k̂, gate math
   (softplus/sigmoid/exp approximations), reduction order unknown.
3. Bit-exact reproduction of any CUDA path is not achievable: Triton approximate exp/div/sqrt/rsqrt, tensor-core
   accumulation order, and autotuned block sizes (run-to-run config choice) change FP32 bits. Only the rounding points
   above are reproducible.
4. Hopper prefill numerics depend on where the scheduler splits a prompt (chunked prefill budget, prefix-cache split
   points), because FLA chunking (64 steps) restarts at each scheduled piece.
5. Trainer conventions not visible here: head-major wk/wv/w_beta row order (vLLM assumes it with no permutation) and
   conv tap order (column 3 = current token) are taken from vLLM, not checked against the trainer.
6. The Nano checkpoint's actual tensors were not inspected here; the BF16 conclusion relies on the stated absence of GDP
   `qscale_weight` (with which the loader would otherwise assert, model.py:1023-1025).
7. o_norm checkpoint key is assumed `attention.o_norm.weight` (maps to `self_attn.o_norm.weight`).
