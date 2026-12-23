"""Rounding primitives of the Hopper (SM90) path, emulated in fp32 PyTorch.

Every activation is held as an fp32 tensor. `bf16()` and `e4m3()` round to the narrow format and return to fp32, so a
value that has passed through them is exactly representable in that format. Matrix products accumulate in fp32 in
whatever order the CPU BLAS picks: the GPU order is not reproducible (REFERENCE.md §2, "What exact can and cannot
mean").
"""

import torch

F32 = torch.float32
E4M3_MAX = 448.0

# GEMMs (`linear`, `linear_f32`) accumulate in float64 when set: a different summation order with the same roundings,
# to measure how much any implementation's GEMM order moves the results (the noise floor of a comparison).
GEMM_F64 = False


def _gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if GEMM_F64:
        return (x.double() @ w.double().T).to(F32)
    return x @ w.T


def bf16(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest bf16 (ties to even), keeping an fp32 container."""
    return x.to(torch.bfloat16).to(F32)


def e4m3(x: torch.Tensor) -> torch.Tensor:
    """Clamp to ±448, then round to OCP e4m3fn (ties to even), keeping an fp32 container."""
    return x.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).to(F32)


def pow2_ceil_scale(amax: torch.Tensor, floor: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Power-of-two e4m3 scale for a block with absolute maximum `amax`, and its zero-safe reciprocal.

    `s = amax / 448` rounded up to a power of two by the bit trick `(bits + 0x7FFFFF) & 0x7F800000`; 0 stays 0
    (sparse_mqa.md §2.2 and §3.2: `smqa_fp8.py:54-60`, `indexer.py:92-105`). The GPU divides with `div.full.f32`,
    which can differ from this IEEE divide when the quotient is exactly a power of two (sparse_mqa.md U4).
    """
    s = torch.clamp(amax.to(F32), min=floor) / E4M3_MAX
    bits = s.view(torch.int32).to(torch.int64)
    s = ((bits + 0x7FFFFF) & 0x7F800000).to(torch.int32).view(F32)
    inv = torch.where(s == 0, torch.zeros_like(s), 1.0 / s)
    return s, inv


def fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """fp32 fused multiply-add `a*b + c` with one rounding.

    The fp64 product of two fp32 values is exact; the fp64 sum is then rounded to fp32. That double rounding differs
    from a true FMA only in vanishingly rare ties.
    """
    return (a.double() * b.double() + c.double()).to(F32)


def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """BF16 x BF16 GEMM with fp32 accumulation and a bf16 output: `bf16(x @ w.T)`."""
    return bf16(_gemm(x, w))


def linear_f32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """BF16 x BF16 GEMM with an fp32 output that is never rounded (router gate, lm_head)."""
    return _gemm(x, w)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm in fp32 with one bf16 rounding: `bf16(x * rsqrt(mean(x²) + eps) * w)`.

    This is the fused wide-read kernel (`wide_residual.py:58-79`) and, under Inductor, vLLM's `RMSNorm`
    (OPEN_QUESTIONS.md, "RMSNorm rounding").
    """
    variance = (x * x).sum(-1, keepdim=True) / x.shape[-1]
    return bf16(x * torch.rsqrt(variance + eps) * weight)


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """LayerNorm with weight and bias in fp32 (two-pass variance), rounded once to bf16.

    The indexer's `q_input_norm` (F.layer_norm) and its fused `k_norm` (`indexer.py:340-345`), sparse_mqa.md §3.
    """
    mean = x.mean(-1, keepdim=True)
    centered = x - mean
    variance = (centered * centered).mean(-1, keepdim=True)
    return bf16(centered * torch.rsqrt(variance + eps) * weight + bias)
