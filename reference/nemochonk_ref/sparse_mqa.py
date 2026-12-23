"""Sparse MQA (NoPE, 16 query heads x 256, one KV head) with the DSA indexer and FP8 caches, sparse_mqa.md.

Every new token's K/V and indexer key are quantized into the caches before scoring and attention, so a token
attends to its own quantized K/V (sparse_mqa.md §2.4, §3.4).
"""

import math
from dataclasses import dataclass, field

import torch

from .numerics import F32, bf16, e4m3, layer_norm, linear, pow2_ceil_scale

LOG2E = 1.4426950408889634
KV_GROUP = 128  # one power-of-two scale per 128 values of K and of V (528-byte cache row)
ATTN_TILE = 64  # BLOCK_N of the Triton kernels


@dataclass
class SparseMqaWeights:
    """fp32 tensors holding bf16 values; the MXFP8 ones are already `e4m3(W/s)*s` (sparse_mqa.md §0.1)."""

    wq: torch.Tensor  # [H*DH, D] MXFP8
    wk: torch.Tensor  # [DH, D] MXFP8
    wv: torch.Tensor  # [DH, D] MXFP8
    wo: torch.Tensor  # [D, H*DH] MXFP8
    idx_q_norm_w: torch.Tensor  # [D]
    idx_q_norm_b: torch.Tensor  # [D]
    idx_wq_b: torch.Tensor  # [HI*DI, D] MXFP8
    idx_wk: torch.Tensor  # [DI, D] BF16
    idx_weights_proj: torch.Tensor  # [HI, D] BF16
    idx_k_norm_w: torch.Tensor  # [DI]
    idx_k_norm_b: torch.Tensor  # [DI]


@dataclass
class SparseMqaCache:
    """Per-sequence caches of one sparse layer, kept as dequantizable parts (e4m3 values in fp32, fp32 scales).

    Equivalent to the 528-byte `fp8_ds_mla` K/V row and the 132-byte indexer row (sparse_mqa.md §2.1, §3.5).
    """

    k8: torch.Tensor = field(default_factory=lambda: torch.zeros(0, 2, KV_GROUP))
    k_scale: torch.Tensor = field(default_factory=lambda: torch.zeros(0, 2))
    v8: torch.Tensor = field(default_factory=lambda: torch.zeros(0, 2, KV_GROUP))
    v_scale: torch.Tensor = field(default_factory=lambda: torch.zeros(0, 2))
    index_k8: torch.Tensor = field(default_factory=lambda: torch.zeros(0, 128))
    index_k_scale: torch.Tensor = field(default_factory=lambda: torch.zeros(0))

    def __len__(self) -> int:
        return self.k8.shape[0]


def quantize_kv_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[T, 256] -> e4m3 values [T, 2, 128] and power-of-two scales [T, 2], scale floor 0 (`smqa_fp8.py:36-66`)."""
    groups = x.unflatten(-1, (-1, KV_GROUP))
    scale, inv = pow2_ceil_scale(groups.abs().amax(-1))
    return e4m3(groups * inv[..., None]), scale


def fp8_bytes(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Cache bytes per token: e4m3 values [T, ...] then fp32 scales [T, ...], little endian, as uint8 [T, n].

    For K/V this is the 528-byte `fp8_ds_mla` row `[K0 K1 V0 V1 | sK0 sK1 sV0 sV1]` (sparse_mqa.md §2.1); for the
    indexer it is the token's 128 value bytes and its 4 scale bytes (the page interleaving of §3.5 is layout only).
    """
    n_tok = values.shape[0]
    value_bytes = values.to(torch.float8_e4m3fn).view(torch.uint8).reshape(n_tok, -1)
    scale_bytes = scales.to(F32).contiguous().view(torch.uint8).reshape(n_tok, -1)
    return torch.cat([value_bytes, scale_bytes], dim=1)


def indexer_select(
    xn: torch.Tensor, w: SparseMqaWeights, cache: SparseMqaCache, start: int, topk: int, eps: float, tap
) -> list[torch.Tensor]:
    """DSA lightning indexer: writes the new keys to the cache, returns the attended positions per new token.

    q = wq_b(LayerNorm(xn)), k = LayerNorm(wk xn) rounded to bf16, both e4m3 with power-of-two scales (per token
    and head for q, per token for k); score[t, j] = sum_h w_eff[t,h] * relu((q8[t,h] . k8[j]) * s_k[j]) with
    w_eff = (w * s_q) * 2^-4.5 (sparse_mqa.md §3). Positions are causal and include the token itself.
    """
    n_tok = xn.shape[0]
    n_heads, head_dim = w.idx_weights_proj.shape[0], w.idx_wk.shape[0]
    q = linear(layer_norm(xn, w.idx_q_norm_w, w.idx_q_norm_b, eps), w.idx_wq_b).unflatten(1, (n_heads, head_dim))
    kw = linear(xn, torch.cat([w.idx_wk, w.idx_weights_proj]))
    k, head_weights = kw[:, :head_dim], kw[:, head_dim:]

    k_norm = layer_norm(k, w.idx_k_norm_w, w.idx_k_norm_b, eps)
    k_scale, k_inv = pow2_ceil_scale(k_norm.abs().amax(-1))
    cache.index_k8 = torch.cat([cache.index_k8, e4m3(k_norm * k_inv[:, None])])
    cache.index_k_scale = torch.cat([cache.index_k_scale, k_scale])

    q_scale, q_inv = pow2_ceil_scale(q.abs().amax(-1))
    q8 = e4m3(q * q_inv[..., None])
    weight_scale = torch.tensor(head_dim**-0.5 * n_heads**-0.5, dtype=F32)
    w_eff = (head_weights * q_scale) * weight_scale

    tap("idx.q8", q8)
    tap("idx.q_scale", q_scale)
    tap("idx.w_eff", w_eff)
    tap("idx.k_rows", fp8_bytes(cache.index_k8[start:], k_scale))

    selected = []
    for t in range(n_tok):
        length = start + t + 1
        if length <= topk:  # every top-k kernel returns 0..L-1 in order when L <= k (sparse_mqa.md §4.2)
            selected.append(torch.arange(length))
            continue
        dots = q8[t] @ cache.index_k8[:length].T  # [HI, L]; on the GPU an FP8 WGMMA
        score = (w_eff[t][:, None] * torch.relu(dots * cache.index_k_scale[:length])).sum(0)
        selected.append(top_positions(score, topk))
    return selected


def top_positions(score: torch.Tensor, k: int) -> torch.Tensor:
    """The k highest scores; ties go to the lower position, returned in ascending position order.

    The GPU kernels resolve ties at the cutoff and order their output in atomic order (sparse_mqa.md §4.3); this
    deterministic rule is the emulator's choice (OPEN_QUESTIONS.md).
    """
    order = torch.sort(score, descending=True, stable=True).indices
    return torch.sort(order[:k]).values


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Triton sparse MQA for one query token (`smqa_triton.py:39-120`), single split.

    q [H, DH] bf16 values; k, v [L, DH] dequantized cache rows. Base-2 online softmax over tiles of 64 positions in
    list order; the numerator uses bf16(p), the denominator unrounded p; output bf16(acc / denom).
    """
    sm_scale_log2 = torch.tensor(q.shape[-1] ** -0.5 * LOG2E, dtype=F32)
    m = torch.full((q.shape[0],), -math.inf)
    denom = torch.zeros(q.shape[0])
    acc = torch.zeros_like(q)
    for begin in range(0, positions.numel(), ATTN_TILE):
        tile = positions[begin : begin + ATTN_TILE]
        s = (q @ k[tile].T) * sm_scale_log2
        m_new = torch.maximum(m, s.amax(1))
        safe = torch.where(m_new == -math.inf, torch.zeros_like(m_new), m_new)
        rescale = torch.exp2(m - safe)
        p = torch.exp2(s - safe[:, None])
        denom = denom * rescale + p.sum(1)
        acc = acc * rescale[:, None] + bf16(p) @ v[tile]
        m = m_new
    return bf16(torch.where(denom[:, None] > 0, acc / denom[:, None], torch.zeros_like(acc)))


def sparse_mqa_mixer(
    xn: torch.Tensor, w: SparseMqaWeights, cache: SparseMqaCache, topk: int, n_heads: int, index_eps: float, tap
) -> torch.Tensor:
    """Sparse-MQA block mixer for new tokens at positions len(cache).. (prefill: the prompt; decode: one token).

    qkv = W8A16 projection; indexer; K/V written to the FP8 cache; attention over the selected cache rows;
    W8A16 output projection (sparse_mqa.md §7 `sparse_mqa_forward`).
    """
    n_tok, start = xn.shape[0], len(cache)
    q = linear(xn, w.wq).unflatten(1, (n_heads, -1))
    k = linear(xn, w.wk)
    v = linear(xn, w.wv)
    selected = indexer_select(xn, w, cache, start, topk, index_eps, tap)

    k8, k_scale = quantize_kv_rows(k)
    v8, v_scale = quantize_kv_rows(v)
    cache.k8, cache.k_scale = torch.cat([cache.k8, k8]), torch.cat([cache.k_scale, k_scale])
    cache.v8, cache.v_scale = torch.cat([cache.v8, v8]), torch.cat([cache.v_scale, v_scale])
    k_all = (cache.k8 * cache.k_scale[..., None]).flatten(1)  # exact dequantization
    v_all = (cache.v8 * cache.v_scale[..., None]).flatten(1)

    attn = torch.stack([attend(q[t], k_all, v_all, selected[t]) for t in range(n_tok)])
    tap("smqa.q", q)
    tap("smqa.k", k)
    tap("smqa.v", v)
    tap("smqa.kv_rows", fp8_bytes(torch.cat([k8, v8], dim=1), torch.cat([k_scale, v_scale], dim=1)))
    tap("smqa.attn_out", attn)
    return linear(attn.flatten(1), w.wo)
