"""Dense FFN, shared expert, router and latent routed MoE, moe_quant.md §2-§6."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .numerics import F32, bf16, fma, linear, linear_f32, rms_norm


@dataclass
class DenseFfnWeights:
    """Clamped-ReLU² FFN without gate or bias; MXFP8 effective weights (moe_quant.md §6)."""

    w1: torch.Tensor  # [I, D]
    w2: torch.Tensor  # [D, I]


@dataclass
class MoeWeights:
    """Latent MoE weights except the routed experts, which are read on demand (moe_quant.md §3)."""

    gate: torch.Tensor  # [E, D] bf16 values
    router_bias: torch.Tensor  # [E] fp32
    down: torch.Tensor  # [LAT, D] bf16 values
    latent_norm: torch.Tensor  # [LAT]
    up: torch.Tensor  # [D, LAT] bf16 values
    shared: DenseFfnWeights


# expert id -> (w1 [4096, LAT], w2 [LAT, 4096]) dequantized fp32
ExpertLoader = Callable[[int], tuple[torch.Tensor, torch.Tensor]]


def dense_ffn(x: torch.Tensor, w: DenseFfnWeights, clamp: float) -> torch.Tensor:
    """h = W1 x; a = bf16(relu(c*tanh(h/c))²) with one rounding (Triton kernel `mlp.py:17-35`); out = W2 a."""
    h = linear(x, w.w1)
    clamped = clamp * torch.tanh(h * (1.0 / clamp))
    return linear(bf16(torch.relu(clamped) ** 2), w.w2)


def routed_activation(h: torch.Tensor, clamp: float) -> torch.Tensor:
    """Humming CLAMPED_RELU2_NO_MUL, two roundings (moe_quant.md §4).

    c = bf16(clamp * tanh(h / clamp)); a = bf16(max(c, 0)²).
    """
    c = bf16(clamp * torch.tanh(h / clamp))
    return bf16(torch.clamp_min(c, 0.0) ** 2)


def route(x_sc: torch.Tensor, w: MoeWeights, top_k: int, routed_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Sigmoid router with a score-space bias (`moe.py:51-96`, moe_quant.md §2).

    logits fp32 (never rounded); s = sigmoid(logits); top-k by key = s + bias, ties to the lower expert id, slots in
    descending key order; weights = s / sum(s) * routed_scale, from the bias-free s.
    """
    scores = torch.sigmoid(linear_f32(x_sc, w.gate))
    keys = scores + w.router_bias
    keys = torch.where(torch.isnan(keys), torch.full_like(keys, torch.inf), keys)
    ids = torch.sort(keys, dim=-1, descending=True, stable=True).indices[:, :top_k]
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(-1, keepdim=True) * torch.tensor(routed_scale, dtype=F32)
    return ids, weights


def routed_experts(
    z: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, load: ExpertLoader, clamp: float
) -> torch.Tensor:
    """W4A16 experts on the latent input z [T, LAT] and the weighted combine (moe_quant.md §4).

    Per (token, slot): o = bf16(W2 a(bf16(W1 z))). Combine `acc = fma(o_k, w_k, acc)` in fp32 over slots in order
    (`moe_fused_mul_sum.py:68-74`, Triton contracts to FMA), then bf16. Each expert is loaded once for all its tokens.
    """
    n_tok, top_k = ids.shape
    outputs = torch.empty(n_tok, top_k, z.shape[1], dtype=F32)
    for expert in torch.unique(ids).tolist():
        tok, slot = torch.nonzero(ids == expert, as_tuple=True)
        w1, w2 = load(expert)
        h = linear(z[tok], w1)
        outputs[tok, slot] = linear(routed_activation(h, clamp), w2)
    acc = torch.zeros(n_tok, z.shape[1], dtype=F32)
    for slot in range(top_k):
        acc = fma(outputs[:, slot], weights[:, slot, None], acc)
    return bf16(acc)


def latent_moe(
    ffn_in: torch.Tensor,
    x_sc: torch.Tensor,
    w: MoeWeights,
    load: ExpertLoader,
    top_k: int,
    routed_scale: float,
    clamp: float,
    eps: float,
    tap,
) -> torch.Tensor:
    """Shortcut latent MoE (`moe.py:431-453`). Returns the fp32 update fp32(routed) + fp32(shared), unrounded.

    The router and the latent down projection read the shortcut x_sc (taken at block input); the shared expert reads
    the post-attention ffn_in.
    """
    ids, weights = route(x_sc, w, top_k, routed_scale)
    z = linear(x_sc, w.down)
    y = routed_experts(z, ids, weights, load, clamp)
    routed = linear(rms_norm(y, w.latent_norm, eps), w.up)
    shared = dense_ffn(ffn_in, w.shared, clamp)
    tap("moe.router_ids", ids.to(torch.int32))
    tap("moe.router_weights", weights)
    tap("moe.latent_in", z)
    tap("moe.latent_out", y)
    tap("moe.routed", routed)
    tap("moe.shared", shared)
    return routed + shared
