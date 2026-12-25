# Yage status

Measured on one Gaudi2 HL-225 with SynapseAI 1.24.2 and tpc-clang 2.7.33. The
[Development guide](DEVELOPMENT.md#tests-and-benchmarks) lists the commands. The three throughput goals are open.

| Workload | Goal | Measured |
|---|---|---|
| Single greedy stream with MTP | 200+ tok/s through 1M | 208.9–238.9 tok/s at 1K and 207.4–225.1 at 32K with two drafts |
| Batched decode including MTP follow | 800–1,200+ tok/s | 273 tok/s at 2, 414 at 4, 553 at 8 (583 at 16, 651 at 32 on prior BF16 build) |
| Prefill | 20,000+ tok/s | 9,027 tok/s for an 8,192-token device step at position zero, 4,216 at 1M; 5,041–5,111 tok/s cold end to end for a 1,048,417-token prompt |

The examples load the model with one sequence (`batch` with 32) and prepare every serving recipe before they
measure. Device timings use repeated launches; compilation, prompt processing and host sampling are separate costs.

## Quality

Yage is compared with the golden emulator (`reference/`), which rounds where the Hopper path rounds.

- **Kernels.** The device examples `moe`, `smqa`, `wide`, `relu2`, `mtp_kernels`, `inplace`, `mxfp4_dequant`, `vit`
  and `gdp 1 4 19 64 512` pass against their CPU references.
- **Blocks.** `golden france_recurrent 0 5`: `block.4.streams` relative RMS error `3.842e-3` (gain `+2.39e-5`),
  `block.4.moe.routed` `99.41%` bit-equal (`1.371e-4` rel RMS). `mtp_check mtp64`: worst relative row error
  `0.00629`, same target (`6404`) and draft (`1287`) IDs.
- **Whole model, teacher forcing.** With SmoothQuant (`α = 0.5`) native `fp8_143` on `gdp.proj`, native `fp8_143`
  KV/index caches, and BF16 across all FFNs, attention projections, `gdp.wo`, and `lm_head`: 4,096 tokens of the
  GDP notes (`gdp_notes4096`): 3,983 top-1 matches (`97.24%`), `1.7552` nats/token against the emulator's `1.753`
  (median logit error `0.3588`, p90 `0.7374`, p99 `1.9470`; `7,521 tok/s`). 32,768 tokens over two cache pages
  (`notes32k`): 32,001 matches (`97.66%`), `1.3297` against `1.3291` (`+0.0001` nats vs pure BF16 `1.3296`, median
  logit error `0.3976`; `4.95 s = 6,618 tok/s`).
- **Engine.** Batched decoding gives each sequence the logits and tokens it gets alone (`batch 48 8`: 0 logit
  diffs, `same tokens: yes`). Speculative decoding with one to three drafts gives the tokens of plain greedy
  decoding (`speculative` at 1K and 32K). A prompt resumed from the prefix cache, from host memory or from device
  pages, gives the logits of running it, bit for bit (`prefix`: 0 of 262,144 logits differ).
- **Recall.** A pass key halfway through the prompt (`31415`) is returned exactly at 31,506 and 110,706 prompt
  tokens (and at 1,048,410 on the prior BF16 build).

The whole-model comparisons sit at the rounding noise floor below: the device is as far from the emulator as the
emulator is from itself with another summation order. They show no quality loss and cannot show one smaller than
that floor.

### Rounding noise floor

The order in which a GEMM adds its FP32 products belongs to each implementation (cuBLAS, the MME, a CPU BLAS at a
given thread count). `nemochonk_ref.run --gemm-f64` accumulates every GEMM in FP64 and changes nothing else; its
distance from the plain emulator is what summation order alone does. Logit errors are the largest over the
emulator's top 16 tokens of a position.

| 4,096 tokens (`gdp_notes4096`) | Top-1 matches | Logit error, median | p90 | p99 | NLL |
|---|---:|---:|---:|---:|---:|
| Device (SmoothQuant `gdp.proj` + `fp8_143` KV) against the emulator | 3,983 | 0.3588 | 0.7374 | 1.9470 | 1.7552 against 1.753 |
| Device (prior all-BF16 trunk + e4m3fn KV) against the emulator | 4,005 | 0.2875 | 0.5889 | 1.4340 | 1.7525 against 1.753 |
| Device (all-BF16) against the FP64-sum emulator | 3,997 | 0.2893 | 0.5590 | 1.4671 | 1.7525 against 1.754 |
| Emulator against the FP64-sum emulator | 4,011 | 0.2802 | 0.5661 | 1.4737 | 1.753 against 1.754 |

The three runs are equidistant, on the 64-token prompt as well. The differences start as single BF16 ulps and grow
with depth: between the two emulator runs, 95.7% of the stream values are bit-equal after block 0 and 5.6% after
block 39. Device blocks run one at a time on the emulator's streams stay within 3.1e-3 relative RMS of its outputs,
with no gain error above 1.5e-4. Differences of ten top-1 matches or 0.001 nats between builds or prompt splits are
inside this floor.

### Selection over several pages

Prompt chunks over more than one cache page (contexts above 16,384 rows) rank the indexer's keys by BF16 scores
([KERNELS.md](KERNELS.md#dsa-selection)); one page, decode and verification rank FP32 scores, as the emulator does.
`teacher --exact-selection` repeats a prompt with the FP32 ranking in every shape.

| 32,768 tokens (`notes32k`), 4,096-token chunks | Top-1 matches | Logit error, median | p90 | p99 | NLL |
|---|---:|---:|---:|---:|---:|
| Device (SmoothQuant `gdp.proj` + `fp8_143` KV), fast selection | 32,001 | 0.3976 | — | — | 1.3297 against 1.3291 |
| Device (prior all-BF16 trunk), fast selection, against the emulator | 32,154 | 0.3176 | 0.6781 | 1.7686 | 1.3296 against 1.3291 |
| Device (prior all-BF16 trunk), FP32-ranked selection, against the emulator | 32,152 | 0.3162 | 0.6705 | 1.7365 | 1.3291 against 1.3291 |
| Emulator against the FP64-sum emulator | 32,163 | 0.3146 | 0.6793 | 1.7770 | 1.3291 against 1.3292 |

With SmoothQuant `gdp.proj` + native `fp8_143` KV, the 32K prompt runs in 4.95 s (6,618 tok/s, down from 5.95 s)
with NLL 1.3297 (+0.0001 nats vs the all-BF16 trunk). On the all-BF16 baseline, the fast selection replaces 11.9 of
a position's 2,048 rows on average in the first sparse block (36 at most); the paired NLL difference between the
selections is −0.0005 ± 0.0004 (5.95 s vs 6.39 s).

### Prompt split reproducibility

Repeated runs of one prompt split agree bit for bit (`teacher --reps 3`). Different splits round differently, as
different numerical paths of the reference do, and can change generated output:

| Tokens per step | Top-1 matches of 4,096 | NLL | Prompt tok/s |
|---:|---:|---:|---:|
| 512 | 4,006 | 1.7541 | 3,055 |
| 1,024 | 3,992 | 1.7530 | 4,459 |
| 2,048 | 3,998 | 1.7534 | 5,759 |
| 4,096 | 4,005 | 1.7525 | 6,802 |

### Regenerating the references

With the [emulator's dependencies](../reference/README.md) installed and `M`, `G` set as in the README:

```bash
(cd reference && python -m nemochonk_ref.run --checkpoint "$M" \
    --prompt-file ../docs/nemochonk/notes/gdp.md --raw --max-tokens 4096 --threads 10 \
    --gdp-prefill chunked --dump "$G/gdp_notes4096" --taps '^final.hidden$')
YAGE_MODEL="$M" ./target/release/examples/teacher "$G/gdp_notes4096"
```

The noise-floor twin adds `--gemm-f64` and another `--dump` directory; `teacher` takes both dumps. `notes32k` is the
same with `--max-tokens 32768` over the five notes concatenated in the order `sparse_mqa`, `moe_quant`,
`mtp_tokenizer_api`, `vision`, `gdp`. The figures above used a slightly earlier text of the notes, so a new
run can differ.

## Decode and verification

Milliseconds per step (`bench_step`). Decode, verify and draft are device times with synthetic inputs; the logits
loop adds the download of a 1 MiB logit row (sampled requests), the greedy loop that of the 4-byte argmax.

| Position | Bucket | Decode | Logits loop | Greedy loop | Verify 3 | Draft 3 rows | Draft 1 row |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1K | 5.11 | 5.77 | 5.43 | 7.99 | 0.42 | 0.38 |
| 2,048 | 4K | 5.35 | 6.04 | 5.67 | 8.46 | 0.45 | 0.40 |
| 4,096 | 8K | 5.40 | 6.10 | 5.73 | 8.52 | 0.45 | 0.41 |
| 8,192 | 16K | 5.43 | 6.13 | 5.82 | 8.55 | 0.46 | 0.42 |
| 32,768 | 64K | 5.57 | 6.26 | 5.91 | 8.69 | 0.42 | 0.38 |
| 65,536 | 128K | 5.71 | 6.40 | 6.10 | 8.82 | 0.41 | 0.37 |
| 131,072 | 256K | 5.86 | 6.56 | 6.23 | 9.02 | 0.41 | 0.37 |
| 524,288 | 1M | 6.24 | 6.94 | 6.57 | 10.00 | 0.41 | 0.37 |
| 1,048,512 | 1M | 6.67 | 7.36 | 7.03 | 11.28 | 0.41 | 0.37 |

At position 1,048,512, verify and the two draft passes sum to 12.06 ms (down from 14.20 ms). At full acceptance this
gives about 249 tok/s before host costs. On sampled requests without penalties, the server downloads the filtered
`final.sample` row (8.3 KiB) instead of the full 1 MiB logit row.

In isolated DSA benchmarks (`smqa`), the fused 1M index scan across 8 layers takes 1.33 ms at `T = 1` (166.7 µs/layer)
and 2.84 ms at `T = 3` (354.9 µs/layer); at 32K it takes 0.29 ms (`T = 1`) and 0.31 ms (`T = 3`).

### Single-stream prompt processing and token generation

`speculative`, tokens per second. Prompt processing (PP) includes the first token; token generation (TG) is the
remaining 199 tokens at 1K and 99 at 32K. Every generated ID equals host argmax at each depth.

| Prompt | Greedy PP | Host TG | Device greedy TG | 1 draft TG | 2 drafts TG | 3 drafts TG |
|---|---:|---:|---:|---:|---:|---:|
| Explanation, 1,024 | 5,093 | 166.5 | 181.3 | 206.3 | 208.9 | 187.3 |
| Code, 1,024 | 5,092 | 166.7 | 181.3 | 214.4 | 238.9 | 235.1 |
| Explanation, 32,768 | 8,363 | 155.6 | 168.6 | 198.0 | 207.4 | — |
| Code, 32,768 | 8,364 | 155.7 | 168.1 | 204.7 | 225.1 | — |

The two-draft step yields 1.93 and 2.21 tokens on average at 1K (9.25 ms/step) and 2.02 and 2.20 at 32K
(9.75 ms/step).

### Long-context recall

`passkey`, plain greedy, the key halfway through the filler. PP includes the first token.

| Prompt tokens | PP seconds | PP tok/s | Generated tokens | TG tok/s | Key |
|---:|---:|---:|---:|---:|---|
| 31,506 | 4.3 | 7,271 | 26 | 167.2 | 31415 |
| 110,706 | 14.3 | 7,735 | 36 | 163.7 | 31415 |
| 1,048,410 (prior BF16 build) | 239.9 | 4,370 | 68 | 120.0 | 31415 |

The final answer after the reasoning block is exactly `31415` in all runs.

### Batched decode at position 1,024

| Sequences | Target ms | MTP follow ms | Combined tok/s |
|---:|---:|---:|---:|
| 1 | 5.18 | 0.05 | 192 |
| 2 | 7.29 | 0.04 | 273 |
| 4 | 9.61 | 0.04 | 414 |
| 8 | 14.41 | 0.04 | 553 |
| 16 (prior BF16 build) | 26.34 | 1.08 | 583 |
| 32 (prior BF16 build) | 47.21 | 1.97 | 651 |

Batched decode uses the TPC expert path: at 16 rows it takes 0.565 ms per layer against 1.32 ms for the tiled MME
path, at 32 rows 1.118 against 2.35 ms.

## Prefill

Device time of one prompt step (`bench_step`), the 8,192-token step by position, with every step in the context
bucket that holds its last token:

| Tokens | Position | Bucket | Step ms | Device tok/s |
|---:|---:|---:|---:|---:|
| 8,192 | 0 | 8K | 907.54 | 9,027 |
| 8,192 | 57,344 | 64K | 1,021.01 | 8,023 |
| 8,192 | 516,096 | 524K | 1,455.80 | 5,627 |
| 8,192 | 1,040,384 | 1M | 1,942.87 | 4,216 |
| 4,096 | 0 | 4K | 516.15 | 7,936 |
| 2,048 | 0 | 4K | 296.00 | 6,919 |
| 1,024 | 0 | 1K | 189.27 | 5,410 |
| 512 | 0 | 1K | 141.44 | 3,620 |
| 64 | 0 | 1K | 57.73 | 1,109 |
| 8 | 0 | 1K | 12.19 | 656 |

The peak workspace of these shapes is 2,100.0 MiB (down from 2,500.8 MiB); the engine reserves 8 GiB for scratch
and workspace when it allocates the cache pages. Weights take 56.3 GB in HBM (down from 58.1 GB via SmoothQuant
`gdp.proj.fp8`), leaving additional capacity for KV cache pages.

Where an 8,192-token step spends its time, from a profile (slower than unprofiled steps, and taken before the
router and latent projection became one GEMM). Busy is the wall time during which at least one engine of that kind
runs a node of the component; the two kinds overlap.

| Component | TPC busy ms, 64K | MME busy ms, 64K | TPC busy ms, 524K | MME busy ms, 524K |
|---|---:|---:|---:|---:|
| Sparse attention, 8 layers | 337.4 | 55.4 | 337.4 | 55.4 |
| DSA selection, 8 layers | 97.2 | 22.3 | 512.6 | 170.2 |
| GDP, 32 layers | 317.7 | 114.1 | 317.7 | 114.1 |
| Routed experts, 28 layers | 253.2 | 306.0 | 252.0 | 305.9 |
| Trunk and dense FFN | 41.3 | 24.0 | 41.3 | 24.0 |
| All | 1,043.6 | 521.1 | 1,457.9 | 669.0 |

The step is bound by the TPC cores. Per core, the largest kernels at 64K are `smqa_kv_gather` (293 ms),
`gdp_chunk_state` (108 ms), `gdp_conv` (99 ms), `moe_act` (90 ms), `mxfp4_dequant_tiles` (53 ms) and
`gdp_chunk_prep` (48 ms). From 64K to 524K only DSA selection grows: `dsa_reduce_bf` from 21 to 170 ms per core,
`dsa_scores_sqz_bf` from 12 to 138 ms and the MME index products from 50 to 381 ms per engine.

## Images

Measured against the emulator (`reference/nemochonk_ref/vision.py`) on rendered test patterns (`synthetic:WxH`).
The design is in [ARCHITECTURE.md §8](ARCHITECTURE.md#8-images).

- **Preprocessing.** Pixels and tokens equal mistral-common's bit for bit on eight sizes that cover every resize
  path: none (56×56, 644×420, 1540×1540), integer shrink (3080×56), fractional shrink (2000×1300, 1000×3000),
  growth (300×200) and one axis each way (100×1600).
- **Kernels.** The norm, add, RoPE, SiLU-and-multiply and GELU kernels equal their references bit for bit; an
  attention tile differs from an f64 reference in 15 of 49,152 values, by one ulp.
- **Encoder.** Rounding differences grow with depth whatever computes the encoder, so each device layer is also run
  alone on the emulator's input to it (worst of 30 shown), and the projector on the emulator's last layer. Errors
  are relative RMS; the emulator against itself with FP64 sums is shown for scale.
- **Image prompt.** For a 118-token chat prompt with the 88 rows of the 300×200 image (`image_check`) the device
  picks the emulator's next token, with logits at the emulator's top 16 tokens within 0.28.

| Image | Patches (bucket) | Worst layer alone | Projector alone | Whole encoder | Emulator, FP32 vs FP64 sums | Device encode |
|---|---:|---:|---:|---:|---:|---:|
| 56×56 | 16 (256) | 1.45e-3 | 3.2e-4 | 1.9e-2 | 2.5e-2 | 7 ms |
| 300×200 | 352 (1024) | 1.29e-3 | 4.0e-4 | 3.5e-2 | 4.4e-2 | 31 ms |
| 644×420 | 1,380 (2048) | 1.44e-3 | 4.4e-4 | 1.13e-1 | 7.1e-2 | 71 ms |
| 2000×1300 | 7,920 (8192) | 1.26e-3 | 4.5e-4 | 1.22e-1 | | 0.71 s |
| 1540×1540 | 12,100 (12288) | 1.46e-3 | 3.7e-4 | 1.24e-1 | | 1.48 s |

Repeated encodes are bit-identical, also after a larger image has used the same buffers. Encode times include the
patch upload and the download of the rows.

## Serving

Four slots, two drafts, a 1,048,576-token limit, 256 cache pages, the default host budget for the prefix cache
(16.2 GB, a quarter of the host's memory), temperature zero. The design is in
[ARCHITECTURE.md §6](ARCHITECTURE.md#6-engine-and-server).

### Startup and first request

On one Gaudi2 with 16 slots, two drafts and a 1,048,576-token limit, a fresh release process reached
`/health` in **198.17 s**. Weights and caches (93 GB) took 96 s. Preparing all 323 serving step shapes
and the vision encoder took 102.12 s for 640 distinct programs. The server compiles them in memory
before listening. The measurement excludes the binary build and model download. The host filesystem
page cache was left intact.

`python3 scripts/server/startup.py "$M"` requires readiness in under 600 s and exact answers to three
uncached pass-key prompts. Each key appears halfway through its prompt. All three passed.

| Prompt tokens | Prefill | Prompt tokens/s | End to end |
|---:|---:|---:|---:|
| 32,831 | 5.30 s | 6,190 | 5.53 s |
| 262,223 | 49.17 s | 5,333 | 49.70 s |
| 1,048,415 | 272.20 s | 3,852 | 273.04 s |

The earlier four-slot build took 54.5 minutes to start with whole-step compilation. Its largest
8,192-token step alone took 799 s to compile at 1M context. The configurations differ.

### Single stream and small batches

Live `yage` server (16 slots, 2 drafts, 293 cache pages of 16,384 tokens — up from 274 via `gdp.proj.fp8`), 200
generated tokens per request, end to end including prompt processing:

| Concurrency & sampling | Aggregate tok/s | Per-stream tok/s | Notes |
|---|---:|---:|---|
| `B = 1` greedy (`T = 0`) | 197.5 | 197.5 | 2 drafts |
| `B = 1` sampled (`T = 0.7, top_p = 0.95`) | 192.1 | 192.1 | 97.3% of greedy (on-device logits filtering) |
| `B = 4` greedy (`T = 0`) | 351.3 | 87.8 | 91.9–100.9 tok/s server TG |
| `B = 4` sampled (`T = 0.7, top_p = 0.95`) | 350.0 | 87.5 | 99.6% of greedy |
| `B = 8` greedy (`T = 0`) | 464.3 | 58.0 | 60.8–70.5 tok/s server TG |
| `B = 8` sampled (`T = 0.7, top_p = 0.95`) | 461.6 | 57.7 | 99.4% of greedy |

1M-context pass-key recall on the live server (2 drafts, `1,048,417` prompt tokens):

| Mode | Cached tokens | Prompt seconds | PP tok/s | Generated | Server TG tok/s | Answer |
|---|---:|---:|---:|---:|---:|---|
| Cold greedy (`reasoning_effort=low`) | 0 | 207.98 | 5,041 | 80 | 168.4 | 31415 |
| Cold greedy (`reasoning_effort=high`) | 0 | 205.14 | 5,111 | 64 | 141.8 | 31415 |
| Cached sampled (`T = 0.7, top_p = 0.95`) | 1,048,417 | 0.09 | — | 101 | 154.8 | 31415 |

Prior BF16 build `passkey.py` (two drafts, four slots):

| Prompt tokens | Prompt seconds | PP tok/s | Generated | TG tok/s | Answer |
|---:|---:|---:|---:|---:|---|
| 31,506 | 5.55 | 5,676 | 26 | 193.2 | 31415 |
| 115,266 | 20.76 | 5,553 | 31 | 182.0 | 31415 |
| 1,048,410 | 255.78 | 4,099 | 68 | 165.9 | 31415 |

### Prompts beside running requests

`interleave.py`: a greedy stream is running when a prompt the cache holds nothing of arrives. The prompt runs in
1,024-token pieces and the stream has the device after each for as long as the piece took.

| Prompt tokens | Stream alone | Stream beside the prompt | Longest gap between chunks | Prompt beside the stream | Prompt alone |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 165 tok/s | 84 chunks/s | 274 ms | 16.1 s | 5.2 s |
| 151,276 | 166 tok/s | 103 chunks/s | 345 ms | 84.7 s | 26.9 s |

The stream's greedy answer is the one it gives alone. Of several prompts the one with the least left runs first,
and the device finishes one step of a prompt before more is queued: a 1,024-token prompt sent half a second after
a 32,768- or 151,276-token one is answered in 0.85 s (0.21 s of it its own prompt).

### Batches

`batch.py 8000 4 128`: four concurrent requests give the answers they give alone, at 262 tok/s together against
154 tok/s one after another, prompts included.

### Image requests

`image.py`: the answers read the rendered text and name the shapes and colours, with the image before or after
the question (one prompt either way). A remote `image_url`, and `[IMG]` token ids in `/v1/completions`, are refused
with status 400.

| Request | Prompt tokens | Prompt seconds | Generated | TG tok/s |
|---|---:|---:|---:|---:|
| 644×420 PNG and a question | 382 | 0.59 | 113 | 220 |
| 1000×3000 PNG and a question | 1,131 | 0.75 | 100 | 191 |
| The same, arriving while three requests decode | 1,131 | 1.41 | 100 | 88 |
| 644×420 PNG and about 4,500 tokens of notes | 4,894 | 1.25 | 118 | 194 |
| The same prompt again | 4,894 (4,894 resumed) | 0.05 | 118 | 203 |
| The same image and notes, a third question | 4,894 (4,864 resumed) | 0.13 | 60 | 182 |

The three requests decoding beside the image finish their 256 tokens in 3.6 s with the answers they give alone.
The third question resumes at the junction the second left inside the prompt, without encoding the image again.

### Prefix cache

`prefix.py 8000 N` sends a pass-key prompt, the same prompt again, the next turn of that conversation and two
other questions over the same text. Seconds are the server's prompt time through the first token; every answer
names the key, and the repeated prompt gives the same answer. The entries are on the device.

| N | Prompt tokens | New prompt | Same prompt | Next turn (+15 tokens) | Other question | Resumed at | Third question | Resumed at |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,700 | 40,876 | 7.43 s | 0.05 s | 0.12 s | 2.39 s | 32,768 | 0.17 s | 40,832 |
| 6,300 | 151,276 | 26.91 s | 0.03 s | 0.10 s | 4.61 s | 131,072 | 0.17 s | 151,232 |

The other question parts from the first prompt where no snapshot is, so it runs from the snapshot before and
leaves one at the junction; the third question resumes there.

- **Cost of keeping.** Ending a request copies no rows; reading its two snapshots adds about 30 ms. An entry holds
  its cache pages (ten for 151,276 tokens, fewer when it shares the first with another) and 29.5 MB of host memory
  per snapshot.
- **Offload.** When requests need the pages, the entries used longest ago move to host memory: 151K tokens
  (0.9 GB) in 0.44 s at best and up to 6 s beside running requests, which slow down meanwhile. A prompt whose
  entry has moved resumes whole from host memory with the same answer (uploading its rows takes 0.30 s).
- **Exactness.** `prefix $M 20000+3000,16384+2000` goes on from a prompt's first part three ways: run again,
  restored from host memory, and read from the pages it was left in. 0 of 262,144 logits differ and the greedy
  tokens and drafts are the same. A snapshot takes 15 ms, rows come down at 0.8 to 1.2 GB/s and go up at 2.9 GB/s,
  and resuming on the device takes 36 ms (84 ms when the snapshot ends a page, whose 16,384 rows are copied).

### Load and failures

`soak.py 8000 15 3 6300`: three clients for 15 minutes with 151K- to 302K-token texts. Of 200 requests, 31 were
new texts, 75 further turns or other questions over earlier ones, 32 short prompts, 33 streams closed midway and
29 connections dropped during the prompt. Every completed answer named its text's pass key. The server withdrew 42
requests during their prompts, moved 66 entries to host memory as the pages and the 16.2 GB budget filled, and
dropped none; at the end every cache page was free or held by the prefix cache, and the log shows no failed step
or request.

`failure.py`, on a build with the `failpoints` feature (`YAGE_FAIL_STEP=1500`, `--prefix-cache-gb 4.6`):

- **A failing step.** Two streams read a cached 151K-token text's pages when a decode step fails. Both end with an
  error event (after 981 and 1,684 chunks), the failure is logged once, and the server goes on serving: the text
  resumes whole from the cache with the answer it gave before. A request still in its prompt when a step fails is
  not affected.
- **No room in host memory.** With a budget that holds the snapshots but not the rows, 26 further 151K-token
  prompts fill the pages; from the 24th on, the entry used longest ago is dropped instead of moved (four dropped),
  every prompt is served, the newest text resumes whole and no cache page is unaccounted for.
