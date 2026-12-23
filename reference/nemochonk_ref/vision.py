"""Pixtral vision encoder and patch-merge projector on Hopper numerics (docs/nemochonk/notes/vision.md).

`python -m nemochonk_ref.vision IMAGE --dump DIR` preprocesses one image with mistral-common (the reference's own
preprocessor), runs the encoder and writes `DIR/vision.safetensors`: the normalized pixels, the activations after the
patch embedding, `ln_pre`, every layer and the projector, and the embedding rows that replace the `[IMG]` tokens.

Choices the reference does not pin down:
- RMSNorm rounds twice (vLLM's native `rms_norm` run eagerly on the tower, vision.md §3.2).
- Attention follows FlashAttention with one key block: `bf16(exp(s - max))` goes into P·V unnormalized, the fp32
  product is divided by the fp32 row sum and rounded once. FA3's key tiling is not reproduced.
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from PIL import Image

from .checkpoint import Checkpoint
from . import numerics
from .numerics import F32, bf16, linear

PATCH, MERGE, MAX_SIZE = 14, 2, 1540
IMG, IMG_BREAK, IMG_END = 10, 12, 13
HEADS, HEAD = 16, 128
EPS = 1e-5

Tap = Callable[[str, torch.Tensor], None]


def no_tap(name: str, x: torch.Tensor) -> None:
    pass


def preprocess(tekken_json: str | Path, image: Image.Image) -> tuple[torch.Tensor, list[int]]:
    """mistral-common's `ImageEncoder`: normalized pixels [3, H, W] fp32 and the image's tokens."""
    from mistral_common.protocol.instruct.chunk import ImageChunk
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    encoder = MistralTokenizer.from_file(str(tekken_json)).instruct_tokenizer.image_encoder
    encoding = encoder(ImageChunk(image=image))
    return torch.tensor(encoding.image, dtype=F32), list(encoding.tokens)


def synthetic(width: int, height: int) -> Image.Image:
    """A deterministic RGB test pattern: gradients, a checkerboard and blocks, with sharp and smooth regions."""
    import numpy as np

    y, x = np.mgrid[0:height, 0:width].astype(np.int64)
    r = (x * 255 // max(width - 1, 1)) ^ ((y // 7) * 16)
    g = (y * 255 // max(height - 1, 1)) + 40 * (((x // 9) + (y // 9)) % 2)
    b = (x * y + 3 * x + 5 * y) % 251
    rgb = np.stack([r, g, b], axis=-1) % 256
    rgb[height // 4 : height // 2, width // 3 : width // 3 + max(width // 5, 1)] = (250, 20, 30)
    rgb[height // 2 :, : max(width // 6, 1)] = (10, 200, 60)
    return Image.fromarray(rgb.astype(np.uint8), "RGB")


def image_tokens(ncols: int, nrows: int) -> list[int]:
    tokens = ([IMG] * ncols + [IMG_BREAK]) * nrows
    tokens[-1] = IMG_END
    return tokens


def rms_norm2(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """vLLM's native `rms_norm`, eager: `bf16(bf16(x * rsqrt(mean(x²) + eps)) * w)`."""
    return bf16(bf16(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)) * weight)


def rope_table(n: int = MAX_SIZE // PATCH, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of the 64 angles of a patch at (row, col): [n, n, 64] fp32 (pixtral.py:964-988)."""
    freqs = 1.0 / (theta ** (torch.arange(0, HEAD, 2).float() / HEAD))
    r = torch.arange(n)
    rows = torch.outer(r, freqs[0::2])[:, None, :].expand(n, n, HEAD // 4)
    cols = torch.outer(r, freqs[1::2])[None, :, :].expand(n, n, HEAD // 4)
    angles = torch.cat([rows, cols], dim=-1)
    return torch.cos(angles), torch.sin(angles)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [N, 16, 128] with interleaved (re, im) pairs; cos, sin [N, 64]. fp32 products, one bf16 rounding."""
    pairs = x.unflatten(-1, (HEAD // 2, 2))
    re, im = pairs[..., 0], pairs[..., 1]
    c, s = cos[:, None, :], sin[:, None, :]
    return bf16(torch.stack((re * c - im * s, re * s + im * c), -1).flatten(-2))


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """GELU's tanh approximation as torch's CUDA kernel evaluates it for BF16: the expression in FP32, rounded once.

    `1 + tanh` cancels in the negative tail, so results there are multiples of `x * 2^-25` and end at -0.
    """
    x = x.to(F32)
    inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x * x * x))
    return bf16(0.5 * x * (1.0 + torch.tanh(inner)))


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Non-causal attention of one image, q/k/v [N, 16, 128] -> [N, 2048]."""
    out = []
    for h in range(HEADS):
        s = (q[:, h] @ k[:, h].T) * HEAD**-0.5
        e = torch.exp(s - s.max(-1, keepdim=True).values)
        out.append(bf16((bf16(e) @ v[:, h]) / e.sum(-1, keepdim=True)))
    return torch.cat(out, dim=-1)


def encode(ckpt: Checkpoint, pixels: torch.Tensor, tap: Tap = no_tap, layers: int | None = None) -> torch.Tensor:
    """The embedding rows of one image [nrows * ncols, D], merged tokens row-major. `pixels` is [3, H, W] fp32."""
    weight = lambda name: ckpt.tensor(name).to(F32)  # noqa: E731
    _, height, width = pixels.shape
    r, c = height // PATCH, width // PATCH
    n = r * c
    patches = pixels.reshape(3, r, PATCH, c, PATCH).permute(1, 3, 0, 2, 4).reshape(n, 3 * PATCH * PATCH)
    x = linear(bf16(patches), weight("vision_encoder.patch_conv.weight").reshape(-1, 3 * PATCH * PATCH))
    tap("patch_embed", x)
    x = rms_norm2(x, weight("vision_encoder.ln_pre.weight"))
    tap("ln_pre", x)
    rr, cc = torch.meshgrid(torch.arange(r), torch.arange(c), indexing="ij")
    table_cos, table_sin = rope_table()
    cos, sin = table_cos[rr.flatten(), cc.flatten()], table_sin[rr.flatten(), cc.flatten()]
    tap("rope_cos", cos)
    tap("rope_sin", sin)
    count = ckpt.params["vision_encoder"]["num_hidden_layers"]
    for layer in range(count if layers is None else layers):
        p = lambda name, layer=layer: weight(f"vision_encoder.transformer.layers.{layer}.{name}.weight")  # noqa: E731
        h = rms_norm2(x, p("attention_norm"))
        q = rope(linear(h, p("attention.wq")).view(n, HEADS, HEAD), cos, sin)
        k = rope(linear(h, p("attention.wk")).view(n, HEADS, HEAD), cos, sin)
        v = linear(h, p("attention.wv")).view(n, HEADS, HEAD)
        x = bf16(x + linear(attention(q, k, v), p("attention.wo")))
        h = rms_norm2(x, p("ffn_norm"))
        gate, up = linear(h, p("feed_forward.w1")), linear(h, p("feed_forward.w3"))
        x = bf16(x + linear(bf16(bf16(F.silu(gate)) * up), p("feed_forward.w2")))
        tap(f"layer.{layer}", x)
    x = rms_norm2(x, weight("pre_mm_projector_norm.weight"))
    tap("pre_mm_norm", x)
    # 2x2 merge, channel-major: v[d * 4 + i * 2 + j] = x[2R + i, 2C + j, d].
    hidden = x.shape[-1]
    merged = x.view(r // MERGE, MERGE, c // MERGE, MERGE, hidden).permute(0, 2, 4, 1, 3).reshape(-1, hidden * 4)
    merged = linear(merged, weight("patch_merger.merging_layer.weight"))
    tap("merged", merged)
    inner = gelu_tanh(linear(merged, weight("vision_language_adapter.w_in.weight")))
    embeds = linear(inner, weight("vision_language_adapter.w_out.weight"))
    tap("embeds", embeds)
    return embeds


def main() -> None:
    from safetensors.torch import save_file

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", help="an image file, or synthetic:WxH for the test pattern (saved as DIR/image.png)")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--layers", type=int, help="run only the first N encoder layers")
    parser.add_argument("--threads", type=int)
    parser.add_argument(
        "--gemm-f64", action="store_true", help="accumulate GEMMs in float64 (noise-floor run, numerics.GEMM_F64)"
    )
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    numerics.GEMM_F64 = args.gemm_f64
    ckpt = Checkpoint(args.checkpoint)
    args.dump.mkdir(parents=True, exist_ok=True)
    if args.image.startswith("synthetic:"):
        width, height = (int(v) for v in args.image.removeprefix("synthetic:").split("x"))
        image = synthetic(width, height)
        image.save(args.dump / "image.png")
    else:
        image = Image.open(args.image)
    pixels, tokens = preprocess(Path(args.checkpoint) / "tekken.json", image)
    ncols = tokens.index(IMG_BREAK) if IMG_BREAK in tokens else len(tokens) - 1
    nrows = len(tokens) // (ncols + 1)
    assert tokens == image_tokens(ncols, nrows) and tuple(pixels.shape[1:]) == (nrows * 28, ncols * 28)
    print(f"{args.image}: grid {ncols} x {nrows}, {4 * ncols * nrows} patches, {len(tokens)} tokens")
    tensors = {"pixels": pixels.contiguous(), "tokens": torch.tensor(tokens, dtype=torch.int32)}

    def tap(name: str, x: torch.Tensor) -> None:
        tensors[name] = x.contiguous() if name.startswith("rope_") else x.to(torch.bfloat16)

    start = time.perf_counter()
    embeds = encode(ckpt, pixels, tap, args.layers)
    print(f"encoded in {time.perf_counter() - start:.1f}s; embeds {tuple(embeds.shape)}, rms {embeds.pow(2).mean().sqrt():.4f}")
    meta = {"image": str(args.image), "ncols": ncols, "nrows": nrows, "layers": args.layers, "sqrt_head": math.sqrt(HEAD)}
    save_file(tensors, args.dump / "vision.safetensors", metadata={"meta": json.dumps(meta)})
    print(f"dumped {len(tensors)} tensors to {args.dump / 'vision.safetensors'}")
    ckpt.close()


if __name__ == "__main__":
    main()
