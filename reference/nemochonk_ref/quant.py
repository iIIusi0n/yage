"""Checkpoint weight formats: MXFP8 trunk weights (rounded at load) and MXFP4 routed experts (moe_quant.md §5)."""

import torch

from .numerics import F32, e4m3, pow2_ceil_scale

MX_BLOCK = 32

E2M1_VALUES = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=F32
)


def e8m0_to_f32(exponents: torch.Tensor) -> torch.Tensor:
    """E8M0 scale bytes to fp32 powers of two, `2^(byte - 127)` (byte 255 = NaN never occurs)."""
    return torch.ldexp(torch.ones(exponents.shape, dtype=F32), exponents.to(torch.int32) - 127)


def dequant_mxfp4(packed: torch.Tensor, scales: torch.Tensor, low_nibble_first: bool = True) -> torch.Tensor:
    """MXFP4 expert weight to fp32 (exact, bf16-representable), moe_quant.md §5.1.

    packed: uint8 [N, K/2], byte j holds elements 2j (low nibble) and 2j+1 (high nibble).
    scales: uint8 [N, K/32], one e8m0 scale per 32 consecutive elements along K.
    `low_nibble_first=False` swaps the nibble order; it exists only to test that order (OPEN_QUESTIONS.md).
    """
    low, high = packed & 0x0F, packed >> 4
    pairs = (low, high) if low_nibble_first else (high, low)
    codes = torch.stack(pairs, dim=-1).flatten(-2)
    return E2M1_VALUES[codes.long()] * e8m0_to_f32(scales).repeat_interleave(MX_BLOCK, dim=-1)


def mxfp8_effective_weight(weight: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """The weight a Hopper W8A16 MXFP8 GEMM multiplies by: `e4m3_rne(W / s) * s` (moe_quant.md §5.2).

    weight: bf16 [N, K] as stored. qscale: fp32 [N, K/32] powers of two (`qscale_weight`), one per 1x32 block.
    The result is exactly representable in bf16 (`model.py:152-181` quantizes, Humming dequantizes exactly).
    """
    bits = qscale.contiguous().view(torch.int32)
    if not bool(((bits & 0x807FFFFF) == 0).all()):
        raise ValueError("qscale_weight must hold positive powers of two")
    scale = qscale.repeat_interleave(MX_BLOCK, dim=-1)
    return e4m3(weight.to(F32) / scale) * scale


def qscale_rule_mismatches(weight: torch.Tensor, qscale: torch.Tensor) -> int:
    """Blocks whose `qscale_weight` is not `2^ceil(log2(amax / 448))` of the block (all-zero blocks are skipped).

    The checkpoint was produced with this rule (moe_quant.md §1); a mismatch would mean the stored scale is not the
    one the trainer's quantizer would pick, which the reference does not care about but our packer might.
    """
    amax = weight.to(F32).abs().unflatten(-1, (-1, MX_BLOCK)).amax(-1)
    expected, _ = pow2_ceil_scale(amax)
    return int(((expected != qscale) & (amax > 0)).sum())
