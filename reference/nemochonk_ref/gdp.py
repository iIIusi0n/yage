"""GDP (Gated DeltaProduct) linear-attention mixer, gdp.md.

Two cores compute the same recurrence with different Hopper rounding:
- `core_recurrent`: FP32 per-token recurrence, the decode path (FLA `fused_recurrent`, Cake), gdp.md §5 and §0.2.
- `core_chunked`: FLA `chunk_gated_delta_rule` on Householder-expanded steps with its bf16 intermediates, the Hopper
  prefill path, gdp.md §0.1. Chunks of 64 steps start at the first token of each scheduled prefill piece; the emulator
  treats the whole prompt as one piece.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .numerics import F32, bf16, linear

L2NORM_EPS = 1e-6
CHUNK_STEPS = 64  # FLA_CHUNK_SIZE, in expanded steps


@dataclass
class GdpWeights:
    """One GDP block's weights, fp32 holding bf16 values (all BF16 on Hopper, gdp.md §1)."""

    wq: torch.Tensor  # [H*DK, D]
    wk: torch.Tensor  # [H*NH*DK, D], rows head-major then Householder index (gdp.md §2)
    wv: torch.Tensor  # [H*NH*DV, D]
    wo_gate: torch.Tensor  # [H*DV, D]
    w_decay: torch.Tensor  # [H, D]
    w_beta: torch.Tensor  # [H*NH, D], row h*NH + j
    conv: torch.Tensor  # [C, 4] for C = q|k|v channels; column 3 multiplies the current token
    a_log: torch.Tensor  # [H]
    dt_bias: torch.Tensor  # [H]
    o_norm: torch.Tensor  # [H*DV]
    wo: torch.Tensor  # [D, H*DV]


@dataclass
class GdpState:
    """Per-sequence state: the last conv-width-1 raw (pre-conv) q|k|v rows, and the FP32 recurrent state."""

    conv: torch.Tensor  # [3, C] bf16 values
    ssm: torch.Tensor  # [H, DV, DK] fp32


@dataclass(frozen=True)
class GdpDims:
    heads: int
    qk_dim: int
    v_dim: int
    householder: int

    @property
    def q_width(self) -> int:
        return self.heads * self.qk_dim

    @property
    def k_width(self) -> int:
        return self.heads * self.householder * self.qk_dim

    def fresh_state(self, conv_width: int) -> GdpState:
        channels = self.q_width + self.k_width + self.heads * self.householder * self.v_dim
        return GdpState(
            conv=torch.zeros(conv_width - 1, channels, dtype=F32),
            ssm=torch.zeros(self.heads, self.v_dim, self.qk_dim, dtype=F32),
        )


def causal_conv_silu(
    raw: torch.Tensor, conv_tail: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv (no bias) + SiLU, gdp.md §3.

    acc = x[t-3]*w0 + x[t-2]*w1 + x[t-1]*w2 + x[t]*w3 summed in that order in fp32 (products of bf16 are exact),
    out = bf16(acc / (1 + exp(-acc))). Returns the output and the new tail (last 3 raw rows).
    """
    width = weight.shape[1]
    xs = torch.cat([conv_tail, raw])
    steps = raw.shape[0]
    acc = torch.zeros_like(raw)
    for tap in range(width):
        acc = acc + xs[tap : tap + steps] * weight[:, tap]
    return bf16(acc / (1.0 + torch.exp(-acc))), xs[-(width - 1) :].clone()


def gates(decay_logit: torch.Tensor, beta_logit: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor):
    """g = -exp(A_log) * softplus(decay_logit + dt_bias) (log decay, no lower bound); beta = sigmoid, gdp.md §4."""
    g = -torch.exp(a_log) * F.softplus(decay_logit + dt_bias)
    return g, torch.sigmoid(beta_logit)


def _l2norm_div(x: torch.Tensor) -> torch.Tensor:
    """x / sqrt(sum(x²) + 1e-6) in fp32 (FLA fused_recurrent, `fused_recurrent.py:132-134`)."""
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + L2NORM_EPS)


def _l2norm_rsqrt(x: torch.Tensor) -> torch.Tensor:
    """x * rsqrt(sum(x²) + 1e-6) in fp32 (FLA `l2norm_fwd_kernel2`); the caller rounds to bf16."""
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + L2NORM_EPS)


def core_recurrent(q, k, v, g, beta, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 recurrence, gdp.md §5, in FLA `fused_recurrent` op order (`fused_recurrent.py:118-150`).

    q [T,H,DK], k [T,H,NH,DK], v [T,H,NH,DV] (bf16 values); g [T,H], beta [T,H,NH] fp32; state [H,DV,DK] fp32.
    Per token: decay once, then NH Householder steps `r = (v - S k̂) * beta; S += r k̂ᵀ`, then read with q̂·DK^-½.
    Returns the bf16 outputs [T,H,DV] and the final state.
    """
    scale = q.shape[-1] ** -0.5
    s = state.clone()
    outputs = []
    for t in range(q.shape[0]):
        s = s * torch.exp(g[t])[:, None, None]
        for j in range(k.shape[2]):
            kn = _l2norm_div(k[t, :, j])
            r = (v[t, :, j] - (s * kn[:, None, :]).sum(-1)) * beta[t, :, j, None]
            s = s + r[:, :, None] * kn[:, None, :]
        qn = _l2norm_div(q[t]) * scale
        outputs.append(bf16((s * qn[:, None, :]).sum(-1)))
    return torch.stack(outputs), s


def core_chunked(q, k, v, g, beta, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FLA `chunk_gated_delta_rule` with `use_qk_l2norm_in_kernel=True` on expanded steps, gdp.md §0.1.

    Each token becomes NH steps n = NH*t + j: k, v, beta of Householder j; the token's decay on j = 0 only; q on
    j = NH-1 only (`gdp.py:122-147`). Rounding points follow the kernels: q̂, k̂ (l2norm.py), (I+A)^-1
    (solve_tril.py), u and w (wy_fast.py), the chunk-start state and v_new (chunk_delta_h.py), the masked q̂k̂ᵀ and
    the output (chunk_o.py). Inputs and outputs as in `core_recurrent`.
    """
    steps_per_token = k.shape[2]
    n_tok, heads = q.shape[:2]
    n_steps = n_tok * steps_per_token
    scale = q.shape[-1] ** -0.5

    q_steps = torch.zeros(n_tok, steps_per_token, heads, q.shape[-1], dtype=F32)
    q_steps[:, -1] = q
    g_steps = torch.zeros(n_tok, steps_per_token, heads, dtype=F32)
    g_steps[:, 0] = g
    # head-major [H, N, ...] layouts for batched matmuls
    qn = bf16(_l2norm_rsqrt(q_steps.flatten(0, 1))).transpose(0, 1)
    kn = bf16(_l2norm_rsqrt(k.transpose(1, 2).flatten(0, 1))).transpose(0, 1)
    vs = v.transpose(1, 2).flatten(0, 1).transpose(0, 1)
    bs = beta.transpose(1, 2).flatten(0, 1).transpose(0, 1)
    gs = g_steps.flatten(0, 1).transpose(0, 1)

    s = state.clone()
    out = torch.empty(heads, n_steps, v.shape[-1], dtype=F32)
    for start in range(0, n_steps, CHUNK_STEPS):
        sl = slice(start, min(start + CHUNK_STEPS, n_steps))
        kc, vc, qc, bc = kn[:, sl], vs[:, sl], qn[:, sl], bs[:, sl]
        gc = torch.cumsum(gs[:, sl], dim=1)  # chunk-local inclusive cumsum (cumsum.py)
        length = kc.shape[1]
        g_diff = gc[:, :, None] - gc[:, None, :]
        strictly_lower = torch.ones(length, length, dtype=torch.bool).tril(-1)
        lower = torch.ones(length, length, dtype=torch.bool).tril(0)

        # chunk_scaled_dot_kkt.py:83-95: A = (k̂ k̂ᵀ) * exp(Δγ) * beta_i, strictly lower
        a = torch.where(strictly_lower, (kc @ kc.transpose(1, 2)) * torch.exp(g_diff) * bc[:, :, None], 0.0)
        # solve_tril.py: (I + A)^-1 in fp32, rounded once to bf16
        eye = torch.eye(length, dtype=F32).expand(heads, length, length)
        a_inv = bf16(torch.linalg.solve_triangular(eye + a, eye, upper=False))
        # wy_fast.py:80-96: u = Ai @ bf16(v*beta), w = Ai @ bf16(k̂*beta*exp(γ)), both stored bf16
        u = bf16(a_inv @ bf16(vc * bc[:, :, None]))
        w = bf16(a_inv @ bf16(kc * bc[:, :, None] * torch.exp(gc)[:, :, None]))
        # chunk_delta_h.py:208-241: chunk-start state as bf16 for the dots; v_new kept fp32 in registers
        s_bf16 = bf16(s)
        v_new = u - w @ s_bf16.transpose(1, 2)
        # chunk_o.py:114-134: o = exp(γ) q̂ Sᵀ * scale + bf16(mask(q̂ k̂ᵀ exp(Δγ))) @ bf16(v_new) * scale
        attn = bf16(torch.where(lower, (qc @ kc.transpose(1, 2)) * torch.exp(g_diff), 0.0))
        o = (qc @ s_bf16.transpose(1, 2)) * torch.exp(gc)[:, :, None] * scale + (attn @ bf16(v_new)) * scale
        out[:, sl] = bf16(o)
        # chunk_delta_h.py:245-294: S <- S exp(γ_last) + (k̂ᵀ bf16(v_new exp(γ_last - γ)))ᵀ, fp32
        g_last = gc[:, -1]
        v_decayed = bf16(v_new * torch.exp(g_last[:, None] - gc)[:, :, None])
        s = s * torch.exp(g_last)[:, None, None] + v_decayed.transpose(1, 2) @ kc
    token_out = out.transpose(0, 1)[steps_per_token - 1 :: steps_per_token]
    return token_out, s


def gated_rms_norm(core_out: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int) -> torch.Tensor:
    """RMSNormGated(norm_before_gate=False, silu), eps 1e-5, groups of `group` channels (gdp.md §6).

    x = core * (z * sigmoid(z)); y = bf16(x * rsqrt(mean_group(x²) + eps) * w).
    """
    x = core_out.flatten(1) * (gate * torch.sigmoid(gate))
    xg = x.unflatten(1, (-1, group))
    xg = xg * torch.rsqrt((xg * xg).sum(-1, keepdim=True) / group + 1e-5)
    return bf16(xg.flatten(1) * weight)


def gdp_mixer(
    xn: torch.Tensor, w: GdpWeights, dims: GdpDims, state: GdpState, chunked: bool, tap
) -> tuple[torch.Tensor, GdpState]:
    """GDP block mixer on normed input xn [T, D] (bf16 values). Returns the bf16 output [T, D] and the new state."""
    n_tok = xn.shape[0]
    raw = torch.cat([linear(xn, w.wq), linear(xn, w.wk), linear(xn, w.wv)], dim=1)
    gate = linear(xn, w.wo_gate)
    decay_logit = linear(xn, w.w_decay)
    beta_logit = linear(xn, w.w_beta).unflatten(1, (dims.heads, dims.householder))

    qkv, conv_tail = causal_conv_silu(raw, state.conv, w.conv)
    q = qkv[:, : dims.q_width].unflatten(1, (dims.heads, dims.qk_dim))
    k = qkv[:, dims.q_width : dims.q_width + dims.k_width].reshape(n_tok, dims.heads, dims.householder, dims.qk_dim)
    v = qkv[:, dims.q_width + dims.k_width :].reshape(n_tok, dims.heads, dims.householder, dims.v_dim)
    g, beta = gates(decay_logit, beta_logit, w.a_log, w.dt_bias)

    core = core_chunked if chunked else core_recurrent
    core_out, ssm = core(q, k, v, g, beta, state.ssm)
    normed = gated_rms_norm(core_out, gate, w.o_norm, dims.v_dim)
    out = linear(normed, w.wo)

    tap("gdp.qkv", qkv)
    tap("gdp.gate", gate)
    tap("gdp.g", g)
    tap("gdp.beta", beta)
    tap("gdp.core_out", core_out)
    tap("gdp.state", ssm)
    return out, GdpState(conv=conv_tail, ssm=ssm)
