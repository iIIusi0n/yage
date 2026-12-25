# Gaudi2 for kernel writers

What Yage's kernels and graphs rely on, as measured on the HL-225 with SynapseAI 1.24.2. Intel's Gaudi2
architecture and TPC documentation covers the rest; this page records what it leaves out or what had to be
measured. The probes live in `crates/yage-kernels/examples/math_probe.rs` (`clock`, `code` and the math modes).

## 1. The chip

| Part | Figure |
|---|---|
| HBM2E | 96 GB, 2.45 TB/s peak; large BF16 GEMVs on the MME stream at 2.0–2.4 TB/s |
| SRAM | 48 MiB |
| MME | 2 engines; BF16 with FP32 accumulation; FP8 `fp8_143` tops out at 240 |
| TPC | 24 cores at 1.8 GHz (`clocks.limit.tpc`; the clock probe's 6-bundle loop takes 3.33 ns) |
| Host link | about 3.1 GB/s host to device: weights must stay resident |

The device node `/dev/accel/accel0` is world-accessible, so Yage runs as a normal user; pinned host buffers up to
1 GiB work under the default memlock limit.

## 2. TPC core

- **VLIW bundle** of 32 bytes: load, scalar (SPU), vector (VPU) and store slots. Vectors are 256 bytes: 64 f32 or 128
  BF16 lanes. f32 lanes form dual groups of 16 (each two groups of 8), contiguous.
- **Local memory** uses file-scope `__local__` arrays. SLM is 16 KiB with four-byte alignment. VLM is 80 KiB,
  reduced to 16 KiB when LOOKUP tables are active (the GDP state kernel uses 64 KiB and avoids LOOKUP).
- **Registers:** V0 through V39 hold 40 vectors. Budget accumulators against that: in the DSA scan a wider loop
  that spills to VLM is slower than a narrower one that does not (KERNELS.md, DSA selection).
- **Scalar stores** through `s_i32_st_g` can overwrite other cores' updates to the same 256-byte cache line. Use
  `s_i32_st_tnsr_s` or `s_f32_st_tnsr_s` for shared lines.
- **Vector to scalar:** the compiler cannot extract `vec[0]` into a scalar. Keep thresholds in vectors; a
  single-lane `st_tnsr_partial` can write a result directly.
- **TPC-C identifiers** must avoid `half`, a reserved type name.
- **Scalar global loads** (`s_*_ld_g`, and `i_i32_ld_g` into the IRF) cost about 31 cycles each when an index list
  is read in sequence and about 860 when the line is not in the data cache (`SW_L0CS`, or rows far apart: two scale
  loads per scattered row cost 1,000 cycles per row). `prefetch`, a 64-bit IRF load (`SW_BV64`) and copying a tile
  to scalar local memory first do not help; `SW_PD` saves about 3 cycles. A vector load of an arbitrary row costs
  about 4 cycles and an `LD_G` broadcast into a vector about 6. Keep per-row data on the vector path and leave only
  the index list to scalar loads, read a few rows ahead of their use (`smqa_kv_gather`).
- **`LD_G` broadcasts** (`v_bf16_ld_g_inc_b` and friends) replicate one element from memory across lanes in the load
  slot, free of VPU work. A vector `LD_G` loads the element size of the tensor its address points into, whatever the
  intrinsic: a 32-bit broadcast needs an f32 view of the bytes (a Synapse `reinterpret_cast`). On a BF16 view an
  FP32 intrinsic with increment reads 16 bits and steps 4 bytes, which reads the upper halves of FP32 values.
- **Shuffles:** `v_f32_shuffle_b` lane i reads mask bytes 4i..4i+3 (bit 7 enable, bit 5 group, bits 0–2 element)
  within its own dual group. Enable every lane: with lanes disabled, other lanes read from the wrong group. A shuffle
  reads its destination, so an income tied to the source costs a `mov`; pass an undefined income (`undefined()` in
  `tpc/common.h`). Broadcasting element i to all lanes is a shuffle plus `mov_dual_group_all` with selector
  `0x80 | (i & 16) << 1 | i & 15`; selectors must be literal constants (a non-literal crashes the compiler), so
  write such code with macros.
- **Squeeze stores:** `v_i32_st_tnsr_sqz` appends the lanes whose predicate bytes are set, at the start coordinate
  plus a byte counter (`reset_sqz_cntr`; `st_tnsr_s_hwr` stores it). The reset runs in the scalar pipe ahead of
  pending vector stores: reset once before any store and keep every row the same length.
- **Conversions:** `v_convert_bf16_to_f32_all_b` splits a BF16 vector into even (v1) and odd (v2) elements; code that
  meets linearly loaded f32 data uses `yage_bf16_to_f32_linear` / `yage_f32_to_bf16_lo64` /
  `yage_f32_to_bf16_linear` (`tpc/common.h`). A C `(int)` cast of a float rounds to nearest; truncation needs
  `s_convert_f32_to_i32(x, SW_RZ)`.
- **MAC latency** is 6 cycles: one chain of dependent MACs stalls. Keep two or more independent accumulator chains.

### 2.1 Instruction cache

About 64 KB per TPC, kept across launches. Code that is not cached costs about **0.28 µs per KB** (about 16 cycles a
bundle; NOP bundles count). Identical kernel binaries are loaded once and share the cache. Per node of a chain of
16 dependent nodes (`math_probe code`): a 0.8 KB kernel takes 1.54 µs, a 54 KB kernel 3.84 µs (1.94 with its code
branched over, 2.61 alternating with the 0.8 KB kernel) and a 14 KB kernel 2.41 µs; two different 54 KB kernels
alternating (108 KB) take 19.06 µs, and the 54 KB and 14 KB kernels alternating (69 KB) 10.14 µs.

Decode kernels run one or a few loop iterations per member, so they pay for their code size, not their arithmetic:
keep loops rolled, let passes share one copy of their code, and keep kernels well under 64 KB together with what
runs around them. `tpc-llvm-objdump -h` gives a kernel's `.text` size.

### 2.2 Compiler (tpc-clang)

- Warnings are errors; silence intentional uninitialized values with diagnostic pragmas (`undefined()`).
- The compiler keeps VLM loads behind earlier VLM stores. In loops that read and write VLM, write explicit phases
  (load everything, compute, store everything) so loads can be hoisted.
- `#pragma unroll` multiplies code size; at decode sizes that costs more (§2.1) than it saves.
- Check the schedule with `tpc-clang -O2 -march=gaudi2 -Itpc -S` and `scripts/profile/bundles.py`.

### 2.3 Math built-ins

- Against f64 (`math_probe`): `v_exp_cephes_f32` ≤ 1 ulp; `tanh`, `log`, `reciprocal` ≤ 2; `v_div_f32` exact. None
  of these require lookup tables.
- **`v_sigmoid_f32` is wrong for negative inputs** (8·10⁸ ulps at −18): use `yage_sigmoid` (exp + division).
- The built-in `v_pow2_f32` uses tables. `yage_exp2` splits off the nearest integer exponent and evaluates a
  degree-seven polynomial in the remainder: 94.814% of probe samples exact, maximum error one FP32 ulp. Masked
  negative infinity maps to zero.
- The GDP functions in `silu.h` use a split ln(2) range reduction and independent even and odd polynomials for the
  reduced exponential minus one. Dividing numerator and denominator by 256 keeps the reciprocal normal in the
  negative SiLU tail. A quotient residual corrects the Newton estimate. This uses FP32 MACs and no lookup table.
  On the `math_probe` sweep SiLU matched the rounded f64 result for 97.420% of normal outputs and GDP sigmoid for
  97.510%, both within one FP32 ulp. These are sample bounds; the probe skips subnormal and nonfinite references.
- `yage_rsqrt` has a limitation at `f32::MAX`: squaring the reciprocal estimate can underflow at that magnitude.

### 2.4 Number formats

- Gaudi2's FP8 `fp8_143` is e4m3fn without its top binade (max 240, not 448). Both the KV and index caches, the MTP
  draft head, and SmoothQuant `gdp.proj` use native `fp8_143` directly (1-instruction hardware pack/unpack in
  `tpc/fp8.h` with power-of-two group scales or per-row/per-channel scales).
- `v_convert_f8_to_bf16_all_b` splits a byte vector into two BF16 vectors (even and odd bytes). Device byte order
  follows from it: within each chunk of 256 values, byte 2i holds value i and byte 2i+1 value 128 + i.
- The FP8 → BF16 convert drops the sign of zero, and BF16 multiplies flush subnormals. Neither changes model outputs:
  accumulators start at +0, and the checkpoint's e8m0 scales never produce subnormals.

### 2.5 Engine overlap

- **MME order:** the MME runs its GEMMs in creation order, two at a time, and a control edge
  (`synNodeDependencySet`, soft or hard) does not change the order. A GEMM created after two running ones waits
  for them: a separate latent projection would queue behind the GDP projection and start the experts 40 µs late at
  three tokens, which is why one GEMM yields the router logits and the latent input (ARCHITECTURE.md §4).
- **TPC balance:** in a profiled batch of 16, the work-list kernels `moe_up` and `moe_down` averaged 23.87 and
  23.93 active TPCs out of 24. The work list already spreads this shape evenly, so further gains need fewer cycles
  per unit of work or more overlap with the MME.
- **Measuring:** the [activity script](../scripts/profile/README.md) merges the TPC and MME intervals of one
  SynapseAI invocation into span, per-engine time, overlap and idle time.

## 3. Synapse graph compiler

- **MoE SRAM pipelining** on SynapseAI 1.24.2 required at least 64 rows per tile and a dequantized
  weights tensor under 4 GiB for `mxfp4_dequant_tiles → batch_gemm`. Keep each group at most 512 tiles.
  The measured W2 NN layout avoids a weight transpose. Confirm workspace and spill in traces after changes.
- **FP8** `fp8_143 → F32` MME GEMM is used for the MTP draft head and the 32 SmoothQuant `gdp.proj` projections
  (with compact rolled `fp8_rescale_bf16_small` for decode `T ≤ 16` and unrolled `fp8_rescale_bf16` for prefill
  `T > 16`). All FFNs, sparse-MQA projections, `gdp.wo`, and the target `lm_head` stay BF16 MME (keeping squared-ReLU
  activations and logits free of FP8 quantization bias; SynapseAI SRAM-pipelines FP8→BF16 unpack into BF16 MME,
  but the MME BF16 weight port saturates at ~2.35 TB/s so W8A16 unpack→MME runs at 1.00× BF16).
- **Indexer dots:** BF16 storage for the indexer's dot products flips selections near ties. Decode, verification
  and one-page prefill keep those outputs FP32; only prefill over several pages ranks BF16 dots (KERNELS.md, DSA
  selection).
- **Index-space splitting is uneven.** The compiler may give one TPC twice the members of another, or leave TPCs idle
  (an index space of [3, 4, 10, 1] ran on 15 of 24). Kernels whose members must be balanced use a **work list**:
  index space `[24]`, every tensor accessed whole (`Access::Whole`), and the glue sets `preferredSplitDim = 1`; member
  m takes units `m·U/24 .. (m+1)·U/24` of a flattened unit range (`moe_up.c`, `moe_down.c`; for prompts
  `moe_route.c` and `fp8_store.c`, which the compiler ran on 12 and 2 TPCs, and `dsa_page_first.c`, whose shares
  are equal in keys because a token's work grows with its position).
- **Latency-bound chains:** a loop whose operations each wait for the last leaves most bundles empty (the router's
  selection: 166 of 375). Running independent items side by side in one basic block fills them.
- **Out-of-range tiles are rejected:** an access pattern that maps a member completely outside a tensor fails the
  compile. Map such dimensions as whole.
- **State updated in place must be declared.** The compiler assumes a node writes all of each output: a partly
  written persistent output leaves the rest of its memory free until the node runs, and other intermediates get
  placed there. An output declared in place of a plain persistent input makes the compiler copy the input first, so
  updates are lost. What works: the kernel takes the state as an input and writes an output that
  `hpu::Graph::updated` puts in the same persistent section, declared in place in the kernel's glue
  (`Kernel::in_place`); later readers take the updated tensor. Check with `nemochonk/examples/compile_step` under
  `GRAPH_VISUALIZATION=1`: nothing else may share a state tensor's address, and no `DmaMemcpy` may copy it.
- **External tensors** must be 128-byte aligned.
- **Launch cost:** a one-node recipe costs about 15 µs end to end; inside a recipe, a node costs about 1.5 µs over
  its work.
- **Concurrency:** the compiler overlaps independent MME and TPC nodes, and they share HBM: a GDP projection GEMM
  takes 52 µs alone and 72 µs while expert GEMVs run beside it.
- **TPC order:** every TPC runs its share of the TPC nodes in one order, which follows creation order where the
  data allows, and a node on all 24 TPCs holds back everything behind it. A mixer kernel also started only after
  an expert kernel that was created before it had finished on other TPCs. Create a long TPC node after the
  short ones that the MME is waiting for. The compiler may still move a node whose input comes late.
- **Compiler settings** (`GCFG_*` names in `libSynapse.so`) take effect from the environment or
  `synConfigurationSet` only with `EXP_FLAGS=true`; `synConfigurationGet` always reads them. None of the
  scheduling settings tried made a decode block faster: instruction-cache prefetch is on by default and worth
  15 µs per block, and disabling pipeline management costs 110 µs.
- **Error details:** run with `LOG_LEVEL_ALL=3 ENABLE_CONSOLE=true`.

## 4. Toolchain

- Build with `cargo build --release --all-targets`: Cargo puts `libyage_kernels.so` (the kernel library Synapse
  loads) in `target/release/` only when the library is a requested target, so `--examples` alone runs a stale
  library.
- Kernel objects: `target/release/build/yage-kernels-<hash>/out/*.o`.
- Profiling: `scripts/profile/README.md`.
