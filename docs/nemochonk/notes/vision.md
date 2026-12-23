# Vision path (Pixtral encoder + patch-merge projector): implementable spec for Mistral 5 Nano (NemoChonk-Nano-95B-A7B)

Reference: Mistral's vLLM fork (Mistral5-NemoChonk-Preview, commit 16916ca). Paths below are relative
to that repo root unless absolute. Short names:
`pixtral.py` = `vllm/model_executor/models/pixtral.py`; `model.py` = `vllm/models/mistral/mistral_large5/nvidia/model.py`;
`mistral_cfg.py` = `vllm/transformers_utils/configs/mistral.py`; `proc.py` = `vllm/transformers_utils/processors/pixtral.py`;
`mmattn.py` = `vllm/model_executor/layers/attention/mm_encoder_attention.py`; `vitw.py` = `vllm/v1/attention/ops/vit_attn_wrappers.py`;
`layernorm.py` = `vllm/model_executor/layers/layernorm.py`; `ir_ln.py` = `vllm/ir/ops/layernorm.py`; `ln.cu` = `csrc/layernorm_kernels.cu`;
`act.cu` = `csrc/activation_kernels.cu`; `iface.py` = `vllm/model_executor/models/interfaces.py`; `mutils.py` = `vllm/model_executor/models/utils.py`;
`models_config.py` = `vllm/model_executor/models/config.py`; `cuda.py` = `vllm/platforms/cuda.py`.
mistral-common (the image preprocessing + prompt tokenizer, NOT in the fork) was read from source: tag v2.0.0rc1
(= `main` HEAD c248fdd, Dec 17 2026).
`mc/image.py` = `src/mistral_common/tokens/tokenizers/image.py`, `mc/instruct.py` = `src/mistral_common/tokens/tokenizers/instruct.py`.
OpenCV `modules/imgproc/src/resize.cpp` was read at branch 4.x and tag 4.10.0 (`cv/resize.cpp` below = the 4.x copy).
Read-only analysis: nothing from the repo was run. Checkpoint facts come from `params.json`, `tekken.json`, the safetensors
index and one shard header on the VM.

## 0. Summary of the numeric path (Hopper ground truth)

```
PIL decode -> EXIF transpose -> RGB (alpha over white) -> float32 HWC [0,255]
-> cv2.resize(INTER_AREA) to (ncols*28, nrows*28) -> /255, -mean, /std (float32) -> CHW float32
-> cast BF16 -> 14x14 patchify (row-major) -> GEMM with patch_conv (no bias) -> RMSNorm ln_pre (eps 1e-5)
-> 30 x [ RMSNorm -> QKV -> 2D RoPE (fp32 math) -> per-image non-causal attention (FA3 on H100, scale 1/sqrt(128))
          -> wo -> +residual ; RMSNorm -> w1/w3 -> silu(w1x)*w3x -> w2 -> +residual ]      (all BF16, residual BF16)
-> RMSNorm pre_mm_projector_norm (eps = text norm_eps = 1e-5)
-> 2x2 patch merge (channel-major 8192 vector) -> merging_layer (8192->2048, no bias)
-> w_in (2048->3072) -> GELU(tanh) -> w_out (3072->3072)     (no biases)
-> overwrite the token embeddings at [IMG] positions (no scale) -> repeated into the 3 wide-residual streams like any token.
```
Everything in the vision tower is BF16 weights/activations; no FP8/MXFP8 anywhere on Hopper (Section 5).

## 1. Image preprocessing

### 1.1 Who does it
vLLM delegates all pixel preprocessing to mistral-common's `ImageEncoder`:
- `PixtralProcessingInfo.get_image_processor` wraps `tokenizer.instruct.image_encoder` (pixtral.py:234-235).
- `MistralCommonImageProcessor.__call__` (proc.py:22-38): `self.mm_encoder(ImageChunk(image=to_pil_image(image)))`,
  then `torch.tensor(image_inputs.image)` -> a float32 CHW tensor. No further resizing/normalization by vLLM.
- The encoder config comes from `tekken.json["image"]` = `{"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2}`
  (checked on the VM), special ids from the tokenizer: `[IMG]`=10, `[IMG_BREAK]`=12, `[IMG_END]`=13
  (`tokens/tokenizers/mistral.py:59-81` in mistral-common; tekken special-token ranks 10/12/13 checked on the VM).
- Required mistral-common version: `mistral_common[image] >= 2.0.0rc1` (requirements/common.txt:38).

### 1.2 Decode + RGB conversion (vLLM side, before mistral-common)
`ImageMediaIO.load_bytes` (vllm/multimodal/media/image.py:122-169), default `image_backend="pil"` (line 63), `image_mode="RGB"`:
1. `PIL.Image.open` (header) and `VLLM_MAX_IMAGE_PIXELS` check.
2. `normalize_image` = `ImageOps.exif_transpose(image)` with exceptions suppressed (vllm/multimodal/image.py:90-94).
3. `image.load()`, then `convert_image_mode(image, "RGB", (255,255,255))` (vllm/multimodal/image.py:116-130):
   - if the image has transparency (mode RGBA/LA/PA, or `"transparency"` in `image.info`): convert to RGBA if needed, then
     `rgba_to_rgb`: `Image.new("RGB", size, (255,255,255)).paste(image, mask=alpha)` (image.py:97-105) = Pillow integer alpha blend over white;
   - else if mode != RGB: `image.convert("RGB")` (e.g. L, P, CMYK, I;16 -> Pillow's own conversion);
   - else unchanged.
mistral-common's own `_convert_to_rgb` (mc/image.py:170-185) is then a no-op because the image is already RGB.
For the chat API path vLLM also re-encodes the (EXIF-normalized) PIL image as a PNG data URL only so mistral-common can count
tokens (`vllm/tokenizers/mistral.py:119-133`); PNG is lossless so the pixel data are the same.
UNVERIFIED: JPEG bit-exactness depends on the Pillow/libjpeg-turbo build (Pillow default: ISLOW DCT, fancy upsampling). Use PNG for golden tests.

### 1.3 Target size (token grid) -- `ImageEncoder._image_to_num_tokens` (mc/image.py:279-293)
```python
w, h = img.size                       # after EXIF transpose
ratio = max(h / 1540, w / 1540)       # Python float64
if ratio > 1:                         # only downscale; aspect preserved
    w = max(round(w / ratio), 1)      # Python round(): banker's rounding (x.5 -> even)
    h = max(round(h / ratio), 1)
ncols = (w - 1) // 28 + 1             # 28 = patch_size 14 * spatial_merge_size 2  == ceil(w / 28)
nrows = (h - 1) // 28 + 1
```
Resize target (mc/image.py:315-319): `new_size = (ncols*28, nrows*28)` (width, height). Important:
- The resize goes directly from the ORIGINAL (w, h) to `(ncols*28, nrows*28)`; the rounded (w', h') only decide the grid.
  So the image is always stretched (slightly, non-uniformly) to a multiple of 28 in each axis; small images are upscaled
  (minimum 28x28), never padded.
- Max grid 55x55 (1540/28) -> 1540x1540 pixels, 110x110 patches.

### 1.4 Resampling: `cv2.resize(np.array(rgb, dtype=np.float32), new_size, interpolation=cv2.INTER_AREA)` (mc/image.py:223-243)
- Input: HWC float32 with integer values 0..255 (3 channels, `CV_32FC3`). Output float32 (no clamping/rounding to uint8).
- INTER_AREA is new: mistral-common commit 2542293 "Use cv2.INTER_AREA interpolation in transform_image (#571)" (Dec 16 2026);
  before that (all 1.x and earlier 2.0 dev) it was `cv2.INTER_CUBIC`. The fork pins >= 2.0.0rc1 => INTER_AREA.
  UNVERIFIED: that the Hopper ground-truth environment really had mistral-common >= 2.0.0rc1 installed (if 1.x: INTER_CUBIC).
- OpenCV behaviour for `INTER_AREA` on float32 (cv/resize.cpp; `computeResizeAreaTab` identical in 4.10.0):
  - `cv::resize` (cv/resize.cpp:4007-4051): `inv_scale_x = (double)dst_w/src_w`, `inv_scale_y = (double)dst_h/src_h`;
    **if dst size == src size: plain copy** (line 4044) -> no resampling at all for images already a multiple of 28 and <= 1540.
  - `hal::resize` (cv/resize.cpp:3772-3871): `scale_x = 1./inv_scale_x` (double; not exactly src/dst!), same for y.
    `is_area_fast` = both scales are integers (within DBL_EPSILON).
  - Case A, both axes downscale (`scale_x >= 1 && scale_y >= 1`):
    - A1 integer factors (`is_area_fast`, e.g. 3080x3080 -> 1540x1540): `resizeAreaFast_Invoker` (cv/resize.cpp:2975-3049).
      For float CN=3 the SIMD helper is off (`fast_mode` needs cn 1 or 4, lines 2857-2909), so the scalar loop runs:
      per output element `sum = 0; for k in 0..area step 4: sum += S[ofs[k]]+S[ofs[k+1]]+S[ofs[k+2]]+S[ofs[k+3]]` (left-assoc,
      `CV_ENABLE_UNROLLED`), remaining k one by one, `ofs` = block pixels row-major (sy outer, sx inner);
      `D = sum * (1.f/area)` (float32).
    - A2 otherwise: true area averaging, `computeResizeAreaTab` (cv/resize.cpp:3334-3374) per axis:
      ```
      for dx: fsx1 = dx*scale; fsx2 = fsx1+scale; cellWidth = min(scale, ssize - fsx1)    (double)
              sx1 = ceil(fsx1); sx2 = floor(fsx2); sx2 = min(sx2, ssize-1); sx1 = min(sx1, sx2)
              if sx1 - fsx1 > 1e-3:  (sx1-1, alpha=(float)((sx1-fsx1)/cellWidth))
              for sx in [sx1, sx2):   (sx,    alpha=float(1.0/cellWidth))
              if fsx2 - sx2 > 1e-3:  (sx2,   alpha=(float)(min(min(fsx2-sx2, 1.), cellWidth)/cellWidth))
      ```
      Accumulation `ResizeArea_Invoker` (cv/resize.cpp:3183-3300), all float32: for each contributing source row (ascending):
      `buf[dx] = 0; buf[dx] = buf[dx] + S[sx]*alpha_x` over the x-table in order; then for the first row of an output row
      `sum = beta_y * buf` else `sum = sum + beta_y * buf` (explicit mul then add, `inter_area::mul/muladd`, 3152-3180).
  - Case B, any axis upscales (common: every image <= 1540 whose sides are not multiples of 28, and mixed cases): OpenCV
    "emulates" area with its 2-tap linear resampler using area-mode coefficients (cv/resize.cpp:3877-3990), for BOTH axes:
    ```
    sx = floor(dx*scale_x);  fx = (float)((dx+1) - (sx+1)*inv_scale_x);  fx = fx <= 0 ? 0 : fx - floor(fx)
    clamp: if sx < 0 -> sx=0,fx=0 ; if sx >= src_w-1 -> sx=src_w-1, fx=0 (and columns >= xmax use S[sx] only)
    out_row_tmp[dx] = S[sx]*(1-fx) + S[sx+1]*fx           (HResizeLinear, 1878-1928)
    same for y with rows sy, sy+1 clipped to [0, src_h-1];  out = T0*(1-fy) + T1*fy   (VResizeLinear, 1932-1962)
    ```
    For an integer upscale this is pixel replication (nearest); for non-integer upscales it is nearest with one blended
    pixel at cell boundaries. Rounding detail: the x86 SIMD horizontal pass uses separate mul+add
    (`HResizeLinearVec_X4`, 1644-1700) but the vertical pass uses `v_muladd(S0,b0,S1*b1)` (`VResizeLinearVec_32f`, 1389-1408),
    which is a fused FMA only on FMA-enabled builds/ARM. UNVERIFIED: host CPU of the ground truth (x86 vs Grace aarch64)
    and opencv-python-headless version (>= 4.10.0.84 per mistral-common) -> possible 1-ulp float32 differences in Case B.
  - IPP is not used for INTER_AREA by default (4.10.0 `ipp_resize` returns false for `ippSuper` unless
    `useIPP_NotExact`; 4.x removed the inline IPP call).
  - Recommendation for our engine: run preprocessing on the host with OpenCV itself (opencv crate or a tiny C++ shim,
    same OpenCV version, x86 host) rather than porting; validate against the golden below.
- Golden vector (mistral-common repo, added with #571): `tests/data/expected/chat-v15-released-user-image-downscaled-p15j/`
  on its `main` branch: `images/0.npy` is the float32 (3, 28, 1540) normalized
  output for a synthetic 3850x70 RGB image (generator `_patterned_downscale_image` in `tests/integration/chat_released_cases.py`),
  `expected.json` has the token ids. 3850x70 -> 1540x28 is a downscale by 2.5 on both axes, so it only exercises Case A2;
  make our own Case A1/B goldens with the same OpenCV build.

### 1.5 Normalization (mc/image.py:117-118, 188-220)
```python
DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)   # RGB (CLIP stats)
DATASET_STD  = (0.26862954, 0.26130258, 0.27577711)
a = np.divide(a, np.float32(255.0), dtype=np.float32)   # float32 true division
a -= np.asarray(MEAN, dtype=np.float32)                  # constants rounded to float32 first
a /= np.asarray(STD,  dtype=np.float32)
return a.transpose(2, 0, 1)                              # CHW, float32
```
Each step is a separately rounded float32 op (no fusing). Channel order R,G,B.

### 1.6 dtype into the model
The CHW float32 tensor goes to the GPU unchanged (`group_and_batch_mm_kwargs` does not cast, vllm/multimodal/utils.py:307-342);
the cast to BF16 (round-to-nearest-even) happens at the patch embedding: `patches.to(weight.dtype)` (pixtral.py:1369).

## 2. Prompt token layout

### 2.1 Per image (mc/image.py:313-314; identical vLLM-side placeholder in pixtral.py:363-375)
```python
tokens = ([IMG] * ncols + [IMG_BREAK]) * nrows
tokens[-1] = IMG_END
```
- Counts: `[IMG]` = nrows*ncols, `[IMG_BREAK]` = nrows-1, `[IMG_END]` = 1; total nrows*(ncols+1).
- Only `[IMG]` positions receive image embeddings: `PromptUpdateDetails.select_token_id(tokens, image_token_id)`
  (pixtral.py:375; is_embed = tokens == 10, vllm/multimodal/processing/processor.py:198-205). `[IMG_BREAK]`/`[IMG_END]` keep
  their normal text embeddings.
- Embedding k of an image goes to the k-th `[IMG]` of that image; merged tokens are row-major over the (nrows x ncols)
  merged grid, matching the row-major [IMG] layout.

Examples (ncols x nrows; total tokens; encoder patches = 4*nrows*ncols):
| input WxH | grid | resized to | [IMG] | total tokens | patches | resize case |
|---|---|---|---|---|---|---|
| 1540x1540 | 55x55 | 1540x1540 | 3025 | 3080 | 12100 | copy |
| 4032x3024 | 55x42 (h'=1155) | 1540x1176 | 2310 | 2352 | 9240 | A2 |
| 1024x768 | 37x28 | 1036x784 | 1036 | 1064 | 4144 | B (upscale) |
| 3850x70 | 55x1 | 1540x28 | 55 | 56 | 220 | A2 (golden) |
| 30x4 | 2x1 | 56x28 | 2 | 3 ([IMG][IMG][IMG_END]) | 8 | B |
| 20x20 | 1x1 | 28x28 | 1 | 2 ([IMG][IMG_END]) | 4 | B |

### 2.2 Placement in the chat prompt (mistral-common tokenizer v15, `InstructTokenizerV15`)
- User content chunks are encoded in order; image chunk -> the token block above (mc/instruct.py:820-831, 853-871).
- Compatibility hack, always on for user messages (`force_img_first=True`, mc/instruct.py:233): if the content is
  `[text, ..., text, image]` (exactly one trailing image, everything before it text), the image is moved to the front
  (`_maybe_put_image_first`, mc/instruct.py:843-852). Other orders are kept as given.
- User message wrapper: `[optional AVAILABLE_TOOLS/MODEL_SETTINGS block] [INST] <content tokens> [/INST]` (mc/instruct.py:541-574).
- Verified example (golden expected.json above): `<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]`
  + 55x`[IMG]` + `[IMG_END]` + `Describe this patterned image.` + `[/INST]`.
  UNVERIFIED: that vLLM's `transformers_tokenizer.apply_chat_template` (vllm/tokenizers/mistral.py:407-442) reproduces
  mistral-common's `encode_chat_completion` exactly (it is the transformers mistral-common backend; expected but not read).
- Images are numbered in prompt order across all messages (mc/instruct.py:215-237); mm embeddings are consumed in the same order.

## 3. Vision encoder forward (`VisionTransformer`, pixtral.py:1252-1403)

Config (params.json `vision_encoder` -> `vision_config`, mistral_cfg.py:144-189; `VisionEncoderArgs` pixtral.py:948-961):
D=2048, 16 heads x head_dim 128, FFN 6144, 30 layers, patch 14, `image_size`=1540 (RoPE table 110x110), rope_theta 10000,
3 channels. Arch chosen: `MistralLarge5ForConditionalGeneration` (mistral_cfg.py:171-174) -> Mistral-native `VisionTransformer`
(not the HF `PixtralHFVisionModel`).

### 3.1 Packing and patch embedding
- All images of an encoder batch (possibly from several requests) are packed into ONE sequence (pixtral.py:1382-1403,
  `pack_image_patches` 1824-1859):
  - per image grid (r, c) = (H/14, W/14); patches row-major (`index = row*c + col`);
  - patch vector (588) flattened in conv-weight order `(C, kh, kw)`: `p[c*196 + kh*14 + kw] = img[c, 14*row+kh, 14*col+kw]`.
- `patch_embeds = F.linear(patches.to(bf16), patch_conv.weight.reshape(2048, 588))` (pixtral.py:1366-1370):
  a BF16 GEMM (fp32 accumulate), **no bias** (`Conv2dLayer(..., bias=False)`, pixtral.py:1262-1268).
- `ln_pre` = RMSNorm(2048, eps=1e-5) (pixtral.py:1269), applied to shape (1, N, 2048).
- No absolute position embedding; no CLS token.

### 3.2 RMSNorm numerics (all vision norms: ln_pre, attention_norm, ffn_norm, pre_mm_projector_norm)
`RMSNorm.forward_cuda` -> `forward_native` -> `ir.ops.rms_norm` (layernorm.py:76-118), dispatched by IR priority
(`cuda.py:773-797`): `["native"]` when the LM is compiled with Inductor (vLLM default), `["vllm_c","native"]` when compilation
mode is NONE (`--enforce-eager` sets mode NONE at vllm/config/vllm.py:2078-2080, before `set_platform_defaults` at
vllm/config/vllm.py:2165; the default empty backend = inductor, vllm/config/compilation.py:573-576). Priority is global for the worker
(`vllm/v1/worker/worker_base.py:109`), so it also applies to the (uncompiled) vision tower.
- native (ir_ln.py:10-21): `xf = x.float(); inv = rsqrt(mean(xf^2) + eps); y = (xf*inv).to(bf16) * w` -> **two roundings**
  (bf16 after normalize, bf16 after the weight multiply; the bf16*bf16 product itself is exact in fp32).
- vllm_c (ln.cu:28-99): fp32 sum of squares (block reduce), `rsqrtf(var/hidden + eps)`, `out = bf16(x * s * w)` -> **one rounding**.
UNVERIFIED: which of the two the ground-truth run used (depends on launch flags). Recommend implementing the native
(two-rounding) form by default and making it switchable.

### 3.3 2D RoPE (pixtral.py:964-988, 1301-1315, 1372, 991-1044)
Table (computed once, fp32, shape (110, 110, 64) complex):
```python
freqs = 1.0 / (10000.0 ** (torch.arange(0, 128, 2).float() / 128))   # 64 values, freqs[j] = 10000^(-j/64)
freqs_h = outer(arange(110), freqs[0::2])   # 32: rows,  freq_m = 10000^(-2m/64) = 10000^(-m/32)
freqs_w = outer(arange(110), freqs[1::2])   # 32: cols,  freq_m = 10000^(-(2m+1)/64)
angle[r, c, :] = cat(r * freqs_h (32 values), c * freqs_w (32 values))   # 64 angles
cis = polar(1, angle)  ->  view_as_real  -> (110, 110, 64, 2) = (cos, sin)
```
- Per patch: `freqs_cis = table[row, col]` with (row, col) the patch position inside its own image
  (`_patch_grid_positions`, pixtral.py:120-127; every image starts at (0,0)).
- Pair layout is **interleaved**: complex pair p = (x[2p], x[2p+1]) of each 128-dim head.
  Pairs p = 0..31 rotate by `row * 10000^(-p/32)`; pairs p = 32..63 rotate by `col * 10000^(-(2(p-32)+1)/64)`.
  Same rotation for all 16 heads; applied to q and k only, after the QKV projection, no q/k norm.
- Math (eager path, `_apply_rotary_emb_vit_complex`, pixtral.py:991-1001; encoder compile is off by default,
  `compile_mm_encoder=False` vllm/config/compilation.py:632): `q.float()` viewed as complex64, multiplied by the fp32 complex
  table, `.type_as(q)` -> BF16. I.e. `(a,b) -> (a*cos - b*sin, a*sin + b*cos)` in fp32, rounded to BF16 once.
- UNVERIFIED: the table is built lazily at first forward, probably on CPU (fp32 `pow`, reciprocal, `cos`/`sin`); recompute in
  f64 and round, or dump once from torch, ~1-ulp fp32 differences are possible but vanish after the BF16 rounding of q/k
  in almost all cases.

### 3.4 Attention block (pixtral.py:1087-1164, 1167-1210)
```
h  = attention_norm(x)                               # RMSNorm eps 1e-5
qkv = h @ [wq; wk; wv]^T                             # QKVParallelLinear, no bias; q,k,v = chunk(3) in that order
q,k,v -> (N, 16, 128); q,k = rope(q,k)
o  = attn(q,k,v)  per image, non-causal, scale = 1/sqrt(128) (mmattn.py:399)
o  -> (N, 2048) (heads concatenated in order) @ wo^T  # no bias
x  = x + o                                           # BF16 + BF16 -> BF16 (pixtral.py:1207)
```
- Mask: **block-diagonal across images** (varlen `cu_seqlens` = cumulative patch counts, pixtral.py:136-176, 1326-1350);
  full bidirectional attention inside an image, nothing across images. No padding tokens.
- Backend on Hopper (SM90): `MistralLarge5ForCausalLMConfig.verify_and_update_config` only forces `TORCH_SDPA` on Blackwell
  (capability family 100) (models_config.py:2133-2141; test tests/models/mistral/test_mistral_large5.py:1065-1125 asserts
  Hopper keeps `None`). With `None`, `CudaPlatform.get_vit_attn_backend` (cuda.py:579-614) picks the first supported of
  `[FLASH_ATTN, TRITON_ATTN, TORCH_SDPA, FLASHINFER]` -> **FLASH_ATTN**, and `get_flash_attn_version` picks **FA3** on SM90
  (vllm/v1/attention/backends/fa_utils.py:99-101). Call: `flash_attn_varlen_func(q,k,v, cu_seqlens_q=cu_seqlens_k=cu,
  max_seqlen, causal=False, softmax_scale=1/sqrt(128), dropout 0)` on BF16 (vitw.py:27-89).
  FA3 numerics: S = QK^T fp32 accumulate, online softmax fp32, P cast to BF16 for P@V, fp32 accumulate, output BF16.
- Blackwell default (for reference only): TORCH_SDPA, which loops over images and calls
  `F.scaled_dot_product_attention` per image (vitw.py:281-311, 253-276) — same math, different kernel.
- FP8 ViT attention exists (`mm_encoder_attn_dtype="fp8"`, mmattn.py:437-470) but is off by default
  (vllm/config/multimodal.py:436 default None).
- TP: by default (`mm_encoder_tp_mode="weights"`, vllm/config/multimodal.py:419) the ViT is tensor-parallel: QKV/w13 column
  split by heads/rows, `wo`/`w2` RowParallel with a BF16 all-reduce of partial sums. UNVERIFIED: the TP size of the ground-truth
  run; with TP>1 the `wo`/`w2` outputs are sums of per-rank BF16 partials (different rounding from a TP=1 GEMM).

### 3.5 FFN block (pixtral.py:1047-1084, 1208-1210)
```
h = ffn_norm(x)                                       # RMSNorm eps 1e-5
gu = h @ [w1; w3]^T                                   # gate_up_proj: shard 0 = w1 (gate), shard 1 = w3 (up)  (loader pixtral.py:819-821)
a = silu(gu[:, :6144]) * gu[:, 6144:]                 # SiluAndMul
x = x + a @ w2^T                                      # no biases
```
SiluAndMul numerics: silu computed in fp32 (`x / (1 + exp(-x))`), **rounded to BF16**, then multiplied by `up` in fp32 and
rounded to BF16 (act.cu:28-56, 164-168; native `F.silu(g) * u` gives the same rounding sequence). No fused activation
quant (down_proj is unquantized, so `maybe_fused_act_quant` returns `act_fn(x)`).

Residual stream stays BF16 throughout (two BF16 adds per layer). Output: (N_patches_total, 2048) BF16, split per image.

## 4. Projector and merge into the LM

### 4.1 Steps (`_process_image_input`, pixtral.py:711-737)
1. `pre_mm_projector_norm`: RMSNorm(2048) (pixtral.py:677-681) whose eps is overwritten with the text `rms_norm_eps`
   (model.py:1245-1248) = params `norm_eps` = 1e-5 (same value as the default).
2. Patch merger (`PatchMerger`, pixtral.py:1425-1493, `get_sub_grids` 1496-1530): per image, view features as
   `(r, c, 2048)`, `F.unfold(kernel=2, stride=2)` on `(1, 2048, r, c)`:
   - merged tokens ordered row-major over the (r/2, c/2) block grid;
   - the 8192 input vector is **channel-major**: `v[d*4 + i*2 + j] = feat[2*R + i, 2*C + j, d]` (i = row offset, j = col offset
     in the 2x2 block; i.e. TL, TR, BL, BR interleaved per channel). Same order in the packed path
     (`_make_merge_indices` + `_merge_patches_by_index`, pixtral.py:179-201).
   - `merging_layer`: Linear 8192 -> 2048, no bias (BF16 `[2048, 8192]`).
3. `vision_language_adapter` (pixtral.py:1406-1422): `w_out(gelu(w_in(x)))`, `w_in` [3072,2048], `w_out` [3072,3072],
   no biases (`adapter_bias=false`). GELU is `nn.GELU(approximate="tanh")` (set in model.py:1239-1244 from
   `projector_gelu_tanh_approximate=true`): `0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))` in fp32, rounded to BF16.
4. Output split per image: `(nrows*ncols, 3072)` BF16 each.

### 4.2 Into the text model
- `embed_input_ids` (iface.py:536-570): text embeddings for all ids (id 10 is in-vocab, so it is looked up and then
  overwritten), then `inputs_embeds[is_multimodal] = mm_embeds.to(bf16)` (mutils.py:809-845). `is_multimodal` is set
  only on `[IMG]` positions (vllm/v1/worker/gpu/mm/encoder_runner.py:286-335, 338-349).
- No scaling, no norm, no extra projection. `MistralLarge5Model.forward` (model.py:780-800): `hidden_states = inputs_embeds`,
  (`residual_in_fp32` not set -> stays BF16), `residual_streams = hidden_states.repeat(1, 3)` -> the image row enters the
  3 wide-residual streams exactly like a token embedding (`wide_embedding: false`).
- The MTP speculator also receives the same merged embeddings (vllm/v1/worker/gpu/spec_decode/multi_module_mtp/speculator.py:391).
- Positions are ordinary 1-D positions over the whole prompt (each `[IMG]`, `[IMG_BREAK]`, `[IMG_END]` takes one).

### 4.3 Weight names (checkpoint uses unprefixed names)
Checkpoint tensors: `vision_encoder.{patch_conv,ln_pre}.weight`, `vision_encoder.transformer.layers.N.{attention.wq,wk,wv,wo,
attention_norm,feed_forward.w1,w2,w3,ffn_norm}.weight`, `pre_mm_projector_norm.weight`, `patch_merger.merging_layer.weight`,
`vision_language_adapter.{w_in,w_out}.weight` — all BF16, no `qscale_weight`, no `*fake_quantizer*` (index + shard-3 header).
- `MistralLarge5ForConditionalGeneration._trainer_vision_mapper` (model.py:1226-1235) only matters for trainer-format names:
  strips `mm_embeddings.`, maps `vision_language_projection.0.` -> `vision_language_adapter.w_in.` and
  `vision_language_projection.2` -> `vision_language_adapter.w_out`, drops `image_tokens_fake_quantizer` and `mtp_*`.
  On this checkpoint it is a no-op for vision names (and drops `mtp_*`, which the speculator loads separately).
- `PixtralForConditionalGeneration.load_weights` (pixtral.py:805-923) routes by prefix: `vision_encoder.*` -> tower
  (wq/wk/wv -> qkv_proj shards q/k/v; w1/w3 -> gate_up_proj shards 0/1; wo -> o_proj; w2 -> down_proj), `patch_merger.*`,
  `pre_mm_projector_norm.*`, `vision_language_adapter.*`; everything else -> language model.
- `_VISION_ONLY_PREFIXES` (model.py:125-130, used at model.py:280) are only for the text-only `MistralLarge5ForCausalLM`
  path, to skip trainer-format `mm_embeddings.*` vision tensors.

## 5. Precision / quantization
- Vision tower, merger and adapter are built **without a quant_config**: `VisionTransformer(self.vision_args, prefix=...)`
  (pixtral.py:671-676; its `quant_config` defaults to None), `PatchMerger`/`VisionLanguageAdapter` use `ReplicatedLinear`
  without quant_config -> `UnquantizedLinearMethod` (vllm/model_executor/layers/linear.py:302-303) -> `F.linear` BF16
  (vllm/model_executor/layers/utils.py:702-717). The checkpoint's MXFP8 trunk config (modelopt MXFP8) applies only to
  the language model. **No FP8/MXFP8 in any vision or projector linear on Hopper (or Blackwell).**
- Model dtype BF16: `_remap_mistral_large5_args` turns an inferred float32 into bfloat16 (mistral_cfg.py:500-505) and
  `_resolve_auto_dtype` downcasts fp32 to the platform's first dtype (bf16) anyway (vllm/config/model.py:2730-2771).
- ViT attention FP8 only with `mm_encoder_attn_dtype="fp8"` (default off).
- Trainer had `image_tokens_fake_quantizer` modules; inference drops them (model.py:1227-1229): image embeddings are not
  fake-quantized before the LM (beyond whatever MXFP8 input quantization the first LM layer applies to every token).
- Dtype per step: pixels fp32 -> BF16 cast -> patch GEMM BF16 -> norms (fp32 internal, BF16 out) -> GEMMs BF16 out (fp32 acc;
  PyTorch default allows reduced-precision split-K reduction for BF16 cuBLAS GEMMs, vLLM does not change it) -> RoPE fp32 internal,
  BF16 out -> FA3 BF16 in/out -> residual BF16 -> ... -> adapter output BF16 -> LM.
- Optional paths that are off by default and do not change math: encoder CUDA graphs (`cudagraph_mm_encoder=False`,
  vllm/config/compilation.py:640) which pack into fixed budgets (pixtral.py:386-584); encoder torch.compile (uses the real-valued
  RoPE formula, pixtral.py:1004-1020).

## 6. Multi-image, batching, caching
- Images per prompt: model reports no limit (`{"image": None}`, pixtral.py:243-244); vLLM default `--limit-mm-per-prompt`
  for an unspecified modality = 999 (vllm/config/multimodal.py:742-755). Practically bounded by `max_model_len`
  (max 3080 tokens per image) and the encoder cache budget (must hold >= 3025 embeddings for one max image).
- Profiling/dummy input: one 1540x1540 image per item (pixtral.py:246-250, 253-272).
- Batching: the scheduler groups consecutive image items (possibly from different requests) and calls `embed_multimodal`
  once per group (vllm/v1/worker/gpu/mm/encoder_runner.py:185-211; vllm/multimodal/utils.py:307-342); all images of the group are
  packed into one varlen sequence (block-diagonal attention), per-token ops are batch-independent. Batch composition can
  only change the M dimension of the GEMMs (possible cuBLAS algorithm differences, last-bit level).
- Encoder output cache: `EncoderCacheManager` (vllm/v1/core/encoder_cache_manager.py:26-60) keyed by the mm item hash; outputs
  are shared across requests with the same image and kept while chunked prefill consumes them (an image can be split across
  prefill chunks, `disable_chunked_mm_input=False` by default, vllm/config/scheduler.py:209); the encoder itself always runs on
  the whole image. Preprocessed pixel tensors are also cached (`mm_processor_cache_gb=4`, vllm/config/multimodal.py:388).
  Prefix caching hashes include the image hash.

## 7. Plain-PyTorch reference: PIL image -> embedding rows entering the text model

```python
import numpy as np, cv2, torch, torch.nn.functional as F
from PIL import Image, ImageOps

PATCH, MERGE, MAXSZ = 14, 2, 1540
IMG, BRK, END = 10, 12, 13
MEAN = np.asarray((0.48145466, 0.4578275, 0.40821073), np.float32)
STD  = np.asarray((0.26862954, 0.26130258, 0.27577711), np.float32)
bf16 = torch.bfloat16

# ---------------- preprocessing (host) ----------------
def load_rgb(im: Image.Image) -> Image.Image:              # vLLM ImageMediaIO
    try: im = ImageOps.exif_transpose(im)
    except Exception: pass
    im.load()
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        if im.mode != "RGBA": im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255)); bg.paste(im, mask=im.split()[3]); return bg
    return im if im.mode == "RGB" else im.convert("RGB")

def grid(w, h):                                             # mistral-common _image_to_num_tokens
    ratio = max(h / MAXSZ, w / MAXSZ)
    if ratio > 1:
        w, h = max(round(w / ratio), 1), max(round(h / ratio), 1)
    s = PATCH * MERGE
    return (w - 1) // s + 1, (h - 1) // s + 1                # ncols, nrows

def preprocess(im):
    im = load_rgb(im)
    ncols, nrows = grid(*im.size)
    a = np.array(im, dtype=np.float32)                      # HWC, 0..255
    a = cv2.resize(a, (ncols * 28, nrows * 28), interpolation=cv2.INTER_AREA)
    a = np.divide(a, np.float32(255.0), dtype=np.float32); a -= MEAN; a /= STD
    img = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))   # (3, H, W) float32
    toks = ([IMG] * ncols + [BRK]) * nrows; toks[-1] = END
    return img, toks                                        # toks go where the image chunk sits in the prompt

# ---------------- encoder (device) ----------------
def rms(x, w, eps=1e-5):                                    # vLLM "native" IR rms_norm (two roundings)
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return y.to(bf16) * w                                   # use bf16(xf*inv*w.float()) for the vllm_c variant

def rope_table(n=110, dim=128, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))      # (64,) fp32
    r = torch.arange(n)
    ang = torch.cat([torch.outer(r, freqs[0::2])[:, None, :].expand(n, n, 32),   # rows -> pairs 0..31
                     torch.outer(r, freqs[1::2])[None, :, :].expand(n, n, 32)],  # cols -> pairs 32..63
                    dim=-1)                                                       # (n, n, 64) fp32
    return torch.cos(ang), torch.sin(ang)

COS, SIN = rope_table()

def rope(x, cos, sin):                                      # x (N, 16, 128) bf16; cos/sin (N, 64) fp32
    xf = x.float().unflatten(-1, (64, 2)); re, im = xf[..., 0], xf[..., 1]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.stack((re * c - im * s, re * s + im * c), -1).flatten(-2).to(bf16)

def encode_images(imgs, W):                                 # imgs: list of (3, H, W) float32; W: dict of bf16 tensors
    patches, pos, lens, grids = [], [], [], []
    for img in imgs:
        _, H, Wd = img.shape; r, c = H // PATCH, Wd // PATCH
        p = img.reshape(3, r, PATCH, c, PATCH).permute(1, 3, 0, 2, 4).reshape(r * c, 3 * PATCH * PATCH)
        rr, cc = torch.meshgrid(torch.arange(r), torch.arange(c), indexing="ij")
        patches.append(p); pos.append(torch.stack([rr.flatten(), cc.flatten()], -1))
        lens.append(r * c); grids.append((r, c))
    x = torch.cat(patches).to(bf16) @ W["vision_encoder.patch_conv.weight"].reshape(2048, -1).T   # no bias
    x = rms(x, W["vision_encoder.ln_pre.weight"])
    pos = torch.cat(pos); cos, sin = COS[pos[:, 0], pos[:, 1]], SIN[pos[:, 0], pos[:, 1]]
    N = x.shape[0]
    for l in range(30):
        P = lambda n: W[f"vision_encoder.transformer.layers.{l}.{n}.weight"]
        h = rms(x, P("attention_norm"))
        q = (h @ P("attention.wq").T).view(N, 16, 128)
        k = (h @ P("attention.wk").T).view(N, 16, 128)
        v = (h @ P("attention.wv").T).view(N, 16, 128)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        outs, o0 = [], 0
        for n in lens:                                      # block-diagonal, non-causal, per image
            qi, ki, vi = (t[o0:o0 + n].transpose(0, 1) for t in (q, k, v))   # (16, n, 128)
            s = (qi.float() @ ki.float().transpose(-1, -2)) * 128 ** -0.5
            p = torch.softmax(s, -1)                         # FA3: P rounded to bf16 before P@V (emulate if desired)
            outs.append((p.to(bf16).float() @ vi.float()).to(bf16).transpose(0, 1)); o0 += n
        o = torch.cat(outs).reshape(N, 2048)
        x = x + o @ P("attention.wo").T                     # bf16 residual
        h = rms(x, P("ffn_norm"))
        g, u = h @ P("feed_forward.w1").T, h @ P("feed_forward.w3").T
        a = F.silu(g) * u                                   # silu -> bf16, * u -> bf16
        x = x + a @ P("feed_forward.w2").T

    # ---------------- projector ----------------
    x = rms(x, W["pre_mm_projector_norm.weight"], eps=1e-5)
    merged, o0 = [], 0
    for (r, c) in grids:
        f = x[o0:o0 + r * c].view(r // 2, 2, c // 2, 2, 2048); o0 += r * c
        f = f.permute(0, 2, 4, 1, 3).reshape((r // 2) * (c // 2), 2048 * 4)   # v[d*4 + i*2 + j]
        merged.append(f)
    m = torch.cat(merged) @ W["patch_merger.merging_layer.weight"].T                # (M, 2048)
    y = F.gelu(m @ W["vision_language_adapter.w_in.weight"].T, approximate="tanh")
    y = y @ W["vision_language_adapter.w_out.weight"].T                             # (M, 3072) bf16
    return torch.split(y, [(r // 2) * (c // 2) for r, c in grids])

# ---------------- merge into the LM input ----------------
def lm_input(input_ids, image_embeds, tok_emb):             # tok_emb: tok_embeddings.weight [262144, 3072] bf16
    e = tok_emb[input_ids]                                  # (T, 3072) bf16
    mask = input_ids == IMG                                 # only [IMG]; [IMG_BREAK]/[IMG_END] keep text embeddings
    e[mask] = torch.cat(image_embeds).to(bf16)              # images in prompt order, rows row-major
    return e.repeat(1, 3)                                   # 3 wide-residual streams, identical copies, no scaling
```

## 8. Uncertainties (UNVERIFIED items collected)
1. mistral-common version in the ground-truth env: >= 2.0.0rc1 => `INTER_AREA`; any 1.x => `INTER_CUBIC` (big difference).
2. OpenCV build/CPU arch of the reference host (x86 vs aarch64/Grace; FMA contraction in the area-emulated linear path) ->
   possible 1-ulp float32 pixel differences (Case B in 1.4). Area-true (A1/A2) paths are plain float32 mul/add.
3. RMSNorm variant (native two-rounding vs vllm_c one-rounding) depends on whether the reference ran with Inductor
   compilation (default) or compilation mode NONE / `--enforce-eager`.
4. TP size of the reference run (ViT `wo`/`w2` all-reduce of BF16 partials when TP>1).
5. RoPE table built on CPU vs GPU fp32 (`pow`/`cos`/`sin` ulp differences; normally invisible after BF16).
6. FA3 internal tiling/rounding (P->BF16) is not bit-reproducible by a different kernel; expect BF16-ulp-level drift.
7. Image decoding (Pillow + libjpeg-turbo for JPEG) and transformers' chat-template pass-through to mistral-common
   were not read; the golden `expected.json` covers the mistral-common side only.

## 9. What Yage and the emulator implement

Both follow §1-§4 with these choices where §8 leaves the ground truth open (`reference/nemochonk_ref/vision.py`,
`crates/nemochonk/src/{image,vision}.rs`):

| Item | Choice |
|---|---|
| Resampling (§8.1) | `INTER_AREA`, mistral-common >= 2.0.0rc1. Yage reimplements it; its pixels equal OpenCV 5.1's bit for bit on the golden images (block copy, integer and fractional shrink, growth, mixed axes) |
| Area-emulated linear path (§8.2) | separate float32 multiply and add (no FMA) |
| RMSNorm (§8.3) | native form, two roundings |
| TP size (§8.4) | 1: every GEMM rounds its full FP32 sum once |
| RoPE table (§8.5) | Yage: cos and sin of the float32 angle, correctly rounded. torch's CPU table (the emulator's) differs by one float32 ulp in about 6% of the cos and 3% of the sin entries |
| Attention (§8.6) | FlashAttention over one block of keys: `bf16((bf16(exp(s - max)) @ v) / sum(exp(s - max)))`, FP32 sums |
| GELU (§4.1) | the expression in FP32, as torch's CUDA kernel evaluates it for BF16: `1 + tanh` cancels in the negative tail, which is therefore quantized to multiples of `x · 2^-25` and ends at -0 |
| MTP layer | image positions are embedded as the `[IMG]` token (text table), not the image row |

Depth amplifies rounding differences in this encoder: two runs of the emulator that differ only in GEMM summation
order (FP32 against FP64 accumulation) agree to about 1e-3 relative RMS after one layer and to 2e-2 to 7e-2 in the
embedding rows (16 to 1,380 patches). Device and emulator differ by the same amounts, so the encoder is checked
one layer at a time on the emulator's inputs (`docs/STATUS.md`).
