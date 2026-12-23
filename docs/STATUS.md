# Yage status

Measured on one Gaudi2 HL-225 with SynapseAI 1.24.2 and tpc-clang 2.7.33. The
[Development guide](DEVELOPMENT.md#tests-and-benchmarks) lists the commands. The three throughput goals are open.

| Workload | Goal | Measured |
|---|---|---|
| Single greedy stream with MTP | 200+ tok/s through 1M | 202.1–238.4 tok/s at 1K and 169.6–191.2 at 32K with two drafts |
| Batched decode including MTP follow | 800–1,200+ tok/s | 583 tok/s at 16, 651 at 32 |
| Prefill | 20,000+ tok/s | 7,856 tok/s for an 8,192-token device step at position zero, 3,630 at 1M; 4,370 tok/s end to end for a 1,048,410-token prompt |

The examples load the model with one sequence (`batch` with 32) and prepare every serving recipe before they
measure. Device timings use repeated launches; compilation, prompt processing and host sampling are separate costs.

## Quality

Yage is compared with the golden emulator (`reference/`), which rounds where the Hopper path rounds.

- **Kernels.** The device examples `moe`, `smqa`, `wide`, `relu2`, `mtp_kernels`, `inplace`, `mxfp4_dequant`, `vit`
  and `gdp 1 4 19 64 512` pass against their CPU references.
- **Blocks.** `golden france_recurrent 0 5`: worst relative RMS error 0.002429; router IDs and the KV cache bytes
  and scales match. `mtp_check mtp64`: worst relative row error 0.00629, same draft ID.
- **Whole model, teacher forcing.** 4,096 tokens of the GDP notes: 4,005 top-1 matches (97.78%), 1.7525 nats/token
  against the emulator's 1.753. 64 tokens (`mtp64`): 64 of 64. 32,768 tokens over two cache pages (`notes32k`):
  32,154 matches (98.13%), 1.3296 against 1.3291.
- **Engine.** Batched decoding gives each sequence the logits and tokens it gets alone (`batch`). Speculative
  decoding with one to three drafts gives the tokens of plain greedy decoding (`speculative`). A prompt resumed from
  the prefix cache, from host memory or from device pages, gives the logits of running it, bit for bit (`prefix`).
- **Recall.** A pass key halfway through the prompt is returned at 31,506, 115,266 and 1,048,410 prompt tokens.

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
| Device against the emulator | 4,005 | 0.2875 | 0.5889 | 1.4340 | 1.7525 against 1.753 |
| Device against the FP64-sum emulator | 3,997 | 0.2893 | 0.5590 | 1.4671 | 1.7525 against 1.754 |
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
| Device, fast selection, against the emulator | 32,154 | 0.3176 | 0.6781 | 1.7686 | 1.3296 against 1.3291 |
| Device, FP32-ranked selection, against the emulator | 32,152 | 0.3162 | 0.6705 | 1.7365 | 1.3291 against 1.3291 |
| Emulator against the FP64-sum emulator | 32,163 | 0.3146 | 0.6793 | 1.7770 | 1.3291 against 1.3292 |

Both selections are at the noise floor. The fast selection replaces 11.9 of a position's 2,048 rows on average in
the first sparse block (36 at most); the paired NLL difference between the selections is −0.0005 ± 0.0004. The
prompt takes 5.95 s with the fast selection and 6.39 s with the FP32 one, whose time grows with the context.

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
| 512 | 1K | 5.97 | 6.79 | 6.33 | 8.28 | 0.62 | 0.56 |
| 2,048 | 4K | 6.38 | 7.15 | 6.78 | 9.02 | 0.72 | 0.61 |
| 4,096 | 8K | 6.42 | 7.18 | 6.88 | 9.07 | 0.72 | 0.61 |
| 8,192 | 16K | 6.51 | 7.29 | 6.92 | 9.15 | 0.73 | 0.62 |
| 32,768 | 64K | 6.79 | 7.57 | 7.22 | 9.47 | 0.77 | 0.66 |
| 131,072 | 256K | 7.03 | 7.81 | 7.47 | 9.64 | 0.80 | 0.69 |
| 524,288 | 1M | 7.53 | 8.30 | 7.94 | 10.83 | 0.95 | 0.74 |
| 1,048,512 | 1M | 7.91 | 8.69 | 8.34 | 12.29 | 1.12 | 0.79 |

At position 1,048,512, verify and the two draft passes sum to 14.20 ms. At full acceptance this gives about
211 tok/s before host costs.

In a profiled decode step at position 1,048,512, sparse attention takes 2.1 ms in its 8 blocks: the index scan
1.23 ms (64 pages on 22 TPCs, reading 134 MB), the attention 0.52 ms and the candidate reduce 0.39 ms. In the
three-token verify step the scan takes 3.01 ms.

### Single-stream prompt processing and token generation

`speculative`, tokens per second. Prompt processing (PP) includes the first token; token generation (TG) is the
remaining 199 tokens at 1K and 99 at 32K. Every generated ID equals host argmax at each depth.

| Prompt | Greedy PP | Host TG | Device greedy TG | 1 draft TG | 2 drafts TG | 3 drafts TG |
|---|---:|---:|---:|---:|---:|---:|
| Explanation, 1,024 | 4,739 | 140.8 | 154.3 | 193.8 | 202.1 | 176.5 |
| Code, 1,024 | 4,744 | 140.8 | 153.6 | 212.8 | 238.4 | 218.2 |
| Explanation, 32,768 | 6,740 | 130.6 | 139.6 | 174.3 | 169.6 | 149.9 |
| Code, 32,768 | 6,740 | 130.3 | 140.0 | 176.9 | 191.2 | 166.7 |

The two-draft step yields 2.01 and 2.37 tokens on average at 1K and 1.87 and 2.11 at 32K.

### Long-context recall

`passkey`, plain greedy, the key halfway through the filler. PP includes the first token.

| Prompt tokens | PP seconds | PP tok/s | Generated tokens | TG tok/s | Key |
|---:|---:|---:|---:|---:|---|
| 31,506 | 5.3 | 5,953 | 26 | 139.6 | 31415 |
| 115,266 | 18.7 | 6,165 | 36 | 133.7 | 31415 |
| 1,048,410 | 239.9 | 4,370 | 68 | 120.0 | 31415 |

The longest prompt leaves 166 tokens of the context for generation. The final answer after the reasoning block
is exactly `31415` in all three runs.

### Batched decode at position 1,024

| Sequences | Target ms | MTP follow ms | Combined tok/s |
|---:|---:|---:|---:|
| 1 | 6.09 | 0.23 | 158 |
| 2 | 7.69 | 0.26 | 252 |
| 4 | 10.20 | 0.38 | 378 |
| 8 | 15.61 | 0.61 | 493 |
| 16 | 26.34 | 1.08 | 583 |
| 32 | 47.21 | 1.97 | 651 |

Batched decode uses the TPC expert path: at 16 rows it takes 0.565 ms per layer against 1.32 ms for the tiled MME
path, at 32 rows 1.118 against 2.35 ms.

## Prefill

Device time of one prompt step (`bench_step`), the 8,192-token step by position, with every step in the context
bucket that holds its last token:

| Tokens | Position | Bucket | Step ms | Device tok/s |
|---:|---:|---:|---:|---:|
| 8,192 | 0 | 8K | 1,042.82 | 7,856 |
| 8,192 | 16,384 | 32K | 1,256.14 | 6,522 |
| 8,192 | 57,344 | 64K | 1,298.03 | 6,311 |
| 8,192 | 253,952 | 262K | 1,492.22 | 5,490 |
| 8,192 | 516,096 | 524K | 1,751.79 | 4,676 |
| 8,192 | 1,040,384 | 1M | 2,256.96 | 3,630 |
| 4,096 | 0 | 4K | 571.68 | 7,165 |
| 2,048 | 0 | 4K | 326.37 | 6,275 |
| 1,024 | 0 | 1K | 202.47 | 5,057 |
| 512 | 0 | 1K | 148.57 | 3,446 |
| 64 | 0 | 1K | 72.77 | 880 |
| 8 | 0 | 1K | 13.95 | 574 |

The 1,048,410-token [passkey run](#long-context-recall) averages 1,874 ms per 8,192 tokens end to end. The peak
workspace of these shapes is 2,500.8 MiB; the engine reserves 8 GiB for scratch and workspace when it allocates the
cache pages.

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

### Single stream

`smoke.py`: 218 tok/s greedy and 146 tok/s sampled over 300 tokens after a 34-token prompt, end to end. Greedy
answers repeat and streams end with `[DONE]`. `passkey.py` with the key halfway through the prompt (server times,
two drafts):

| Prompt tokens | Prompt seconds | PP tok/s | Generated | TG tok/s | Answer |
|---:|---:|---:|---:|---:|---|
| 31,506 | 5.55 | 5,676 | 26 | 193.2 | 31415 |
| 115,266 | 20.76 | 5,553 | 31 | 182.0 | 31415 |
| 1,048,410 | 255.78 | 4,099 | 68 | 165.9 | 31415 |

The longest prompt resumed its first 49,152 tokens from the one before, which starts the same way. Its answer ran
at 165.9 tok/s in one run and at 60.9 in another, where a cache entry was moving to host memory beside it.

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
