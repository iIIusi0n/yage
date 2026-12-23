"""Wide residual: 3 bf16 streams with learned read, write and retention logits.

Follows the fused Triton kernel `_fused_wide_read_rms_norm_kernel` (`wide_residual.py:58-237`), which runs every
read and write on a single GPU (moe_quant.md §3 step 7; REFERENCE.md §2 "Wide residual").
Streams are a [S, T, D] fp32 tensor holding bf16 values.
"""

import torch

from .numerics import F32, bf16, fma, rms_norm


def wide_read(streams: torch.Tensor, read_logit: torch.Tensor, norm_weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Mix the streams and RMSNorm the mix: two bf16 roundings before the norm's own.

    factor_s = bf16(1 / (1 + exp(-l_s)))           `.to(x.dtype)` of the factor (wide_residual.py:192-196)
    mix      = bf16(fma(f_2, x_2, fma(f_1, x_1, f_0 * x_0)))   products of bf16 values are exact in fp32
    out      = bf16(mix * rsqrt(sum(mix²) / D + eps) * w)      (wide_residual.py:77-82)
    """
    factors = bf16(1.0 / (1.0 + torch.exp(-read_logit.to(F32))))
    mix = torch.zeros_like(streams[0])
    for factor, x in zip(factors, streams, strict=True):
        mix = mix + factor * x
    return rms_norm(bf16(mix), norm_weight.to(F32), eps)


def wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    """x_s <- bf16(fma(update, 2σ(w_s), x_s * fma(σ(-r_s), -max_forget, 1))), factors fp32 (wide_residual.py:178-183).

    `update` is fp32: a mixer or dense-FFN output (bf16 values), or fp32(routed) + fp32(shared) for MoE blocks.
    The kernel runs with `enable_fp_fusion=False`, so `x_s * retention` is its own rounded fp32 product.
    """
    write = torch.sigmoid(write_logit.to(F32)) * 2.0
    max_forget_f32 = torch.tensor(max_forget, dtype=F32)
    retention = fma(torch.sigmoid(-retention_logit.to(F32)), -max_forget_f32, torch.ones((), dtype=F32))
    out = [bf16(fma(update, write[s], x * retention[s])) for s, x in enumerate(streams)]
    return torch.stack(out)
