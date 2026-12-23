# Golden emulator: NemoChonk-Nano-95B-A7B on Hopper numerics

`nemochonk_ref` is a plain-PyTorch CPU emulator of the NemoChonk-Nano forward pass (text model, MTP layer and
vision encoder). It is the ground truth that the Gaudi kernels and the whole Gaudi model are compared against. It
computes in fp32 and rounds explicitly at every point where the reference vLLM fork's **Hopper (SM90, TP=1)** path
rounds. The rounding points come from the specs in `docs/nemochonk/` (REFERENCE.md and `notes/`), checked against
the fork source at commit 16916ca. Where the spec and the source disagree, the emulator follows the source;
[OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) lists those cases.

Correctness and readability come before speed. Weights are read lazily from the checkpoint, one block at a time,
and dropped after use, so the process never holds more than one block's weights. Nothing is kept between forward
calls, so every decode step reads the weights again.

## Setup

The emulator runs on the CPU of any host that can read the checkpoint. `M` is the checkpoint directory, `G` the
golden-dump directory and `VENV` an environment outside the repository:

```bash
uv venv --python 3.12 "$VENV"
VIRTUAL_ENV="$VENV" uv pip install torch --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV="$VENV" uv pip install --prerelease=allow -r requirements.txt
```

Run everything from the `reference` directory, with `YAGE_MODEL="$M"` set or `--checkpoint "$M"` given.

## Run

```bash
PY="$VENV/bin/python"
$PY -m nemochonk_ref.run --prompt "The capital of France is" --raw --generate 12            # BOS + text
$PY -m nemochonk_ref.run --prompt "What is the capital of France?" --effort low --generate 16  # v15 chat template
$PY -m nemochonk_ref.run --prompt "Hi" --raw --blocks 4 --dump "$G/m0"                       # first 4 blocks only
$PY -m nemochonk_ref.compare GOLDEN/prefill.safetensors OTHER/prefill.safetensors           # diff two dumps
$PY -m nemochonk_ref.run --prompt "Describe this image." --image cat.png --effort low --generate 16  # image + text
$PY -m nemochonk_ref.vision cat.png --checkpoint "$M" --dump "$G/vision/cat"                 # vision encoder only
$PY -m nemochonk_ref.vision synthetic:644x420 --checkpoint "$M" --dump "$G/vision/s644x420"
$PY -m pytest -q tests                                                                         # checkpoint-free tests
```

| Option | Meaning |
|---|---|
| `--raw` | Tokens are BOS + the plain text. Without it, the prompt is one user turn of the v15 chat template, built by mistral-common: `<s>[MODEL_SETTINGS]{"reasoning_effort": …}[/MODEL_SETTINGS][INST]…[/INST]` |
| `--effort` | `reasoning_effort` for the chat template: `low`, `high` (the default, as on the server) or `max` |
| `--image FILE` | An image in front of the prompt text (chat template only): its `[IMG]` tokens take the vision encoder's rows, dumped as `image_rows` |
| `--blocks N` | Run only blocks 0..N-1; no logits |
| `--generate K` | Greedy decode of K tokens after the prompt |
| `--mtp` | Run the MTP layer teacher-forced over the prompt (each final hidden state with the next token), report its top-1 accuracy and dump `mtp.*` taps for `engine/examples/mtp_check` |
| `--dump DIR` | Save the prefill activations to `DIR/prefill.safetensors` |
| `--gdp-prefill` | GDP core for the prompt: `chunked` (default, Hopper's FLA chunk path) or `recurrent` (the decode recurrence) |
| `--gemm-f64` | Accumulate every GEMM in FP64, with every rounding where it was. The distance from the plain run is what a GEMM's summation order alone does: the noise floor of any comparison with this emulator ([STATUS.md](../docs/STATUS.md)). `nemochonk_ref.vision` takes it too |
| `--taps REGEX` | Dump only the activations whose name matches, besides the tokens and the top 16 logits |
| `--nibble-order` | MXFP4 nibble order, `low` (correct) or `high`; only for experiments |
| `--threads N` | torch CPU threads (default: all cores). A run is bit-reproducible at one thread count; another count changes the BLAS summation order, and with it the results at the noise floor |
| `--checkpoint DIR` | consolidated checkpoint (default `$YAGE_MODEL`) |
| `--prompt-file FILE` | Read the prompt text from a file instead of `--prompt` |
| `--max-tokens N` | Truncate the tokenized prompt to N tokens |

The run prints the tokens, each block's wall time and the RMS of its 3 streams, the prompt's teacher-forced NLL,
the top-5 next tokens after the prompt and after every decode step, the generated text, timings, checkpoint bytes
read, and the MXFP8 `qscale_weight` rule check.

**Prefill and decode.** Prefill runs the prompt as one scheduled piece. GDP uses the FLA chunk emulation. Sparse
MQA attends over the FP8 cache at the indexer's top-2048 positions, which means every causal position while the
context is ≤ 2048. Each decode step then runs one token against the carried state: the GDP conv tail and FP32
recurrent state, and the sparse-MQA K/V and indexer caches. GDP uses the FP32 recurrence, which is the decode path
on Hopper. Decoding is greedy only; the llguidance grammar is not implemented.

**Vision.** `nemochonk_ref.vision IMAGE --checkpoint "$M" --dump DIR` runs mistral-common's preprocessing, the
30-layer Pixtral encoder, the patch merge and the adapter, and writes `DIR/vision.safetensors`: `pixels` (fp32
`[3, H, W]`), `tokens`, `rope_cos`/`rope_sin` (fp32 `[patches, 64]`) and bf16 taps `patch_embed`, `ln_pre`,
`layer.0`…`layer.29`, `pre_mm_norm` (`[patches, 2048]`, patches row-major), `merged` and `embeds`
(`[rows, 3072]`). `synthetic:WxH` renders a test pattern and saves it as `DIR/image.png`. `--layers N` stops the
encoder after N layers.

### Dump format

The dump holds one safetensors file. A tensor is stored as bf16 when every value is bf16-exact, otherwise as computed
(fp32, int32 ids, or uint8 cache bytes). Its metadata `meta` is JSON with the tokens and options. Shapes use
T = tokens and D = 3072.

| Name | Shape | Content |
|---|---|---|
| `embed` | [T, D] | token embedding (each stream starts as this) |
| `block.<b>.mixer_in` | [T, D] | attention read + `attention_norm` |
| `block.<b>.shortcut_in` | [T, D] | MoE blocks: shortcut read + `shortcut_moe_pre_norm` (taken at block input) |
| `block.<b>.gdp.{qkv,gate,g,beta,core_out,state}` | | GDP: post-conv q\|k\|v, gate, log decay, beta, core output, final FP32 state |
| `block.<b>.smqa.{q,k,v,attn_out}` | | sparse MQA: projections and attention output [T, 4096] |
| `block.<b>.smqa.kv_rows` | [T, 528] uint8 | the new tokens' `fp8_ds_mla` cache rows, byte for byte |
| `block.<b>.idx.{q8,q_scale,w_eff}`, `block.<b>.idx.k_rows` | | indexer: e4m3 q values and scales, folded head weights; key cache bytes [T, 132] (128 e4m3 + fp32 scale) |
| `block.<b>.mixer_out` | [T, D] | mixer output (the attention write's update) |
| `block.<b>.streams_mid` | [3, T, D] | streams after the attention write (blocks with an FFN) |
| `block.<b>.ffn_in` | [T, D] | FFN read + `ffn_norm` |
| `block.<b>.moe.{router_ids,router_weights,latent_in,latent_out,routed,shared}` | | MoE: top-10 ids/weights in slot order, latent z, combined experts before the latent norm, routed and shared outputs |
| `block.<b>.ffn_out` | [T, D] | FFN update (fp32 `routed + shared` for MoE) |
| `block.<b>.streams` | [3, T, D] | streams after the block |
| `final.hidden`, `final.logits` | [T, D], [T, 262144] | final read + `norm`; fp32 logits |
| `final.top_ids`, `final.top_logits`, `final.logsumexp` | [T, 16], [T, 16], [T] | the 16 largest logits per position and the logsumexp of all, always dumped. The head runs over 4,096 positions at a time, so a long prompt needs `final.logits` (1 MiB per position) only when the dump taps it |

## Layout

| File | Contents |
|---|---|
| `numerics.py` | `bf16`, `e4m3`, power-of-two scales, fp32 FMA, GEMMs, RMSNorm, LayerNorm |
| `quant.py` | MXFP8 load-time rounding (+ qscale rule check), MXFP4 dequantization |
| `checkpoint.py` | `params.json` config, layer pattern → blocks, lazy pread reader of the consolidated shards |
| `residual.py` | wide-residual read and write |
| `gdp.py` | GDP mixer: projections, conv, gates, FP32 recurrence, FLA chunk emulation, gated norm |
| `sparse_mqa.py` | FP8 K/V cache, DSA indexer + top-k, base-2 online-softmax attention |
| `ffn.py` | dense FFN / shared expert, router, routed experts, latent MoE |
| `model.py` | block wiring, per-block weight loading, sequence state, lm_head |
| `vision.py` | image preprocessing (mistral-common), the Pixtral encoder and projector, its own CLI and dump |
| `tokenizer.py`, `run.py` | mistral-common tokenization, CLI |
| `compare.py` | dump vs dump: bit-equal fraction, max and relative error per tensor; top-1 agreement and KL of logits |

**Weight access.** Consolidated names are used directly. A block's tensors are found under the checkpoint
`layers.<i>` indices of its sublayers (`hybrid_layer_pattern`, `layer_pattern.py:19-52`). Mixer and MoE tensors
live under the mixer's index; a dense FFN lives under its own index. The vLLM names the fork maps them to are in
`model.py:234-303` of the fork. Reads use `os.pread`, not mmap: over a network share, mmap reads of small expert
tensors are several times slower than one pread per expert.

## Rounding points

Notation: `bf16()` means RNE to bf16. Every GEMM takes bf16 operands, accumulates in fp32, and rounds its output once
to bf16 unless the table says otherwise. fp32 FMAs are emulated with an exact fp64 product.

| Op | Emulated rounding | Spec |
|---|---|---|
| Embedding | bf16 rows, copied into 3 bf16 streams | moe_quant.md §7 |
| Wide read (attention, shortcut, FFN, final) | `f = bf16(σ(l))`, `m = bf16(Σ f_s x_s)`, `bf16(m · rsqrt(Σm²/D + eps) · w)` | REFERENCE.md §2 "Wide residual" (`wide_residual.py:58-237`) |
| Wide write | `bf16(fma(u, 2σ(w), x · fma(σ(−r), −0.1, 1)))`, factors fp32 | REFERENCE.md §2 |
| MXFP8 linears (sparse-MQA wq/wk/wv/wo, indexer wq_b, shared expert, dense FFN) | weight `e4m3_rne(W/s)·s` at load, bf16 activations (W8A16) | moe_quant.md §0, §5.2; sparse_mqa.md §0.1 |
| BF16 linears (GDP, latent down/up, indexer wk + weights_proj) | weight as stored | moe_quant.md §5.3 |
| GDP projections | q, k, v, gate, decay and beta logits are bf16 | gdp.md §1 |
| GDP conv | fp32 products summed in tap order, SiLU `a/(1+e^−a)`, then bf16 | gdp.md §3 |
| GDP gates | `g = −exp(A_log)·softplus(d + dt_bias)` and `β = σ(b)`, fp32 | gdp.md §4 |
| GDP decode core | fp32 state; `x/sqrt(Σx²+1e-6)` l2 norm; decay once, 3 Householder steps; bf16 output | gdp.md §5, §0.2 |
| GDP prefill core (chunks of 64 steps) | bf16: q̂, k̂, (I+A)⁻¹, u, w, chunk-start S, v_new (output), `v_new·e^(γ_last−γ)` (state), masked q̂k̂ᵀ, output; fp32: A, γ, state | gdp.md §0.1; see OPEN_QUESTIONS.md for v_new |
| GDP gated norm | `x = o·z·σ(z)`, RMS over groups of 64, eps 1e-5, bf16 | gdp.md §6 |
| Sparse-MQA K/V cache | e4m3 values, one power-of-two scale per 128 values of K and of V; written before attention | sparse_mqa.md §2 |
| Sparse attention | `s = q·K · fp32(log2e/16)`, base-2 online softmax over 64-row tiles, numerator `bf16(p)·V`, fp32 denominator, `bf16(acc/l)` | sparse_mqa.md §5.2 |
| Indexer | `bf16(LayerNorm)` on q input and k; q, k e4m3 with power-of-two scales (per token-head, per token); `w_eff = (w·s_q)·2^−4.5`; fp32 score `Σ_h w_eff·relu(q8·k8·s_k)`; top-2048 for contexts longer than 2048, dense below | sparse_mqa.md §3 |
| Router | fp32 logits, never rounded; `s = σ`, key `s + bias`, ties to the lower id, slots in descending key order; `w = s/Σs·fp32(3.16)` | moe_quant.md §2 |
| Routed experts | `h = bf16(W1 z)`, `c = bf16(16·tanh(h/16))`, `a = bf16(max(c,0)²)`, `o = bf16(W2 a)`; combine `acc = fma(o_k, w_k, acc)` over slots, then bf16 | moe_quant.md §4 |
| Latent norm | RMSNorm(768), one rounding | moe_quant.md §3, U2 (settled: OPEN_QUESTIONS.md) |
| Shared expert / dense FFN | `a = bf16(relu(16·tanh(h·1/16))²)`, one rounding | moe_quant.md §6 |
| MoE update | `fp32(routed) + fp32(shared)`, not rounded | moe_quant.md §3 step 7 |
| lm_head | fp32 logits of the bf16 hidden state | moe_quant.md §7 |
| Vision RMSNorm | `bf16(bf16(x · rsqrt(Σx²/D + eps)) · w)`, two roundings | vision.md §3.2 |
| Vision RoPE | fp32 `re·c − im·s`, `re·s + im·c`, then bf16 | vision.md §3.3 |
| Vision attention | `bf16((bf16(exp(s − max)) @ v) / Σexp(s − max))` per head, scores `q·k/√128` in fp32 | vision.md §3.4 |
| Vision FFN | `bf16(bf16(silu(g)) · u)` | vision.md §3.5 |
| Adapter GELU | fp32 `0.5·x·(1 + tanh(√(2/π)(x + 0.044715x³)))`, then bf16 | vision.md §4.1, §9 |

**Not reproducible**, and not attempted (REFERENCE.md §2): GEMM and reduction summation orders; Triton's
approximate `exp2`/`rsqrt`/`div`/`tanh` against torch's IEEE-accurate ones; the `div.full.f32` divide in the
power-of-two scale rule; split-K of the decode attention kernel; top-k ties at the cutoff; prefill chunk boundaries
set by the server's scheduler.

## Validation

`pytest tests` runs 12 checkpoint-free tests: rounding primitives; MXFP4/MXFP8 dequantization, including FP8
cache bytes; conv against `F.conv1d`; the GDP chunk path against the FP32 recurrence, at bf16 tolerance and
exactly once its roundings are removed, and the recurrence across splits; online softmax against a plain softmax;
top-k and router tie rules; the indexer's top-k path and its cache continuation.

Golden dumps under `$G`, read by the device examples of the top-level README:

| Dump | Contents | Read by |
|---|---|---|
| `m0` | blocks 0–3 of the raw prompt "Hi" (`--blocks 4`) | |
| `france_chunked` | all 40 blocks plus logits for the raw prompt "The capital of France is": the golden | |
| `france_recurrent` | the same with `--gdp-prefill recurrent`, for calibration (OPEN_QUESTIONS.md §9) | `golden` |
| `mtp64` | a 64-token prompt run with `--mtp` | `teacher`, `mtp_check` |
| `gdp_notes4096` | the first 4,096 tokens of `docs/nemochonk/notes/gdp.md` as a raw prompt, with `--taps '^final.hidden$'` | `teacher` |
| `notes32k` | the first 32,768 tokens of the five notes in one file (`sparse_mqa`, `moe_quant`, `mtp_tokenizer_api`, `vision`, `gdp`), same options | `teacher` |
| `vision/<name>` | `nemochonk_ref.vision` dumps | `vision_golden` |
| `image_s300x200` | an image prompt (`run --image`) | `image_check` |

The noise-floor twin of a teacher reference is the same run with `--gemm-f64` and another `--dump` directory.
