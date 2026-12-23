"""Checkpoint-free checks of the emulator's building blocks. Run from `reference/`: `python -m pytest tests`."""

import torch
import torch.nn.functional as F

from nemochonk_ref import gdp
from nemochonk_ref.ffn import MoeWeights, route
from nemochonk_ref.gdp import causal_conv_silu, core_chunked, core_recurrent
from nemochonk_ref.numerics import bf16, e4m3, layer_norm, pow2_ceil_scale
from nemochonk_ref.quant import dequant_mxfp4, mxfp8_effective_weight, qscale_rule_mismatches
from nemochonk_ref.sparse_mqa import (
    SparseMqaCache,
    SparseMqaWeights,
    attend,
    fp8_bytes,
    indexer_select,
    quantize_kv_rows,
    top_positions,
)


def test_rounding_primitives():
    assert bf16(torch.tensor([1 + 2**-8, 1 + 3 * 2**-8])).tolist() == [1.0, 1 + 2**-6]  # ties to even
    assert e4m3(torch.tensor([1.0625, 1.1875, 500.0, 3 * 2**-10])).tolist() == [1.0, 1.25, 448.0, 2**-8]
    s, inv = pow2_ceil_scale(torch.tensor([448.0, 449.0, 0.0, 1.0]))
    assert s.tolist() == [1.0, 2.0, 0.0, 2.0**-8] and inv.tolist() == [1.0, 0.5, 0.0, 256.0]


def test_mxfp4_nibbles_and_scales():
    packed = torch.tensor([[0x71] + [0] * 15], dtype=torch.uint8)  # element 0 = code 1 (0.5), element 1 = code 7 (6)
    scales = torch.tensor([[128]], dtype=torch.uint8)  # 2^1
    w = dequant_mxfp4(packed, scales)
    assert w.shape == (1, 32) and w[0, :2].tolist() == [1.0, 12.0] and w[0, 2:].abs().sum() == 0
    assert dequant_mxfp4(packed, scales, low_nibble_first=False)[0, :2].tolist() == [12.0, 1.0]


def test_mxfp8_effective_weight():
    w = bf16(torch.randn(4, 64) * 0.02)
    amax = w.abs().unflatten(-1, (-1, 32)).amax(-1)
    qscale, _ = pow2_ceil_scale(amax)
    eff = mxfp8_effective_weight(w.to(torch.bfloat16), qscale)
    assert torch.equal(bf16(eff), eff)  # bf16-representable
    assert torch.equal(mxfp8_effective_weight(eff.to(torch.bfloat16), qscale), eff)  # idempotent on the grid
    assert qscale_rule_mismatches(w, qscale) == 0 and qscale_rule_mismatches(w, qscale * 2) == 8


def test_conv_matches_torch_conv1d():
    raw, weight = bf16(torch.randn(7, 6)), bf16(torch.randn(6, 4))
    out, tail = causal_conv_silu(raw, torch.zeros(3, 6), weight)
    expected = F.silu(F.conv1d(F.pad(raw.T[None], (3, 0)), weight[:, None, :], groups=6))[0].T
    torch.testing.assert_close(out, bf16(expected), atol=1e-2, rtol=1e-2)
    assert torch.equal(tail, raw[-3:])


def _gdp_inputs(n_tok, heads=2, dk=16, dv=8, nh=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = bf16(torch.randn(n_tok, heads, dk, generator=g))
    k = bf16(torch.randn(n_tok, heads, nh, dk, generator=g))
    v = bf16(torch.randn(n_tok, heads, nh, dv, generator=g))
    decay = -torch.rand(n_tok, heads, generator=g) * 0.5
    beta = torch.rand(n_tok, heads, nh, generator=g)
    state = torch.randn(heads, dv, dk, generator=g) * 0.1
    return q, k, v, decay, beta, state


def test_gdp_chunked_matches_recurrence():
    """Chunk path vs FP32 recurrence across a chunk boundary (30 tokens = 90 steps), at bf16 precision."""
    args = _gdp_inputs(30)
    out_c, state_c = core_chunked(*args)
    out_r, state_r = core_recurrent(*args)
    torch.testing.assert_close(out_c, out_r, atol=2e-2, rtol=0)
    torch.testing.assert_close(state_c, state_r, atol=1e-2, rtol=2e-2)


def test_gdp_chunked_is_the_recurrence_without_its_roundings(monkeypatch):
    """With every bf16 rounding of the chunk path removed, its WY algebra must reproduce the recurrence in fp32."""
    monkeypatch.setattr(gdp, "bf16", lambda x: x)
    args = _gdp_inputs(30)
    out_c, state_c = gdp.core_chunked(*args)
    out_r, state_r = gdp.core_recurrent(*args)
    torch.testing.assert_close(out_c, out_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(state_c, state_r, atol=1e-4, rtol=1e-4)


def test_gdp_recurrence_splits():
    """Running the recurrence token by token from the carried state equals running it at once."""
    q, k, v, decay, beta, state = _gdp_inputs(5)
    out_all, state_all = core_recurrent(q, k, v, decay, beta, state)
    s = state
    for t in range(5):
        o, s = core_recurrent(q[t : t + 1], k[t : t + 1], v[t : t + 1], decay[t : t + 1], beta[t : t + 1], s)
        assert torch.equal(o[0], out_all[t])
    assert torch.equal(s, state_all)


def test_attend_matches_softmax():
    q = bf16(torch.randn(16, 256))
    k8, k_scale = quantize_kv_rows(bf16(torch.randn(100, 256)))
    v8, v_scale = quantize_kv_rows(bf16(torch.randn(100, 256)))
    k, v = (k8 * k_scale[..., None]).flatten(1), (v8 * v_scale[..., None]).flatten(1)
    out = attend(q, k, v, torch.arange(100))
    expected = torch.softmax(q @ k.T / 16, dim=-1) @ v
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
    assert torch.equal(bf16(out), out)


def test_top_positions_ties_go_low():
    score = torch.tensor([0.0, 1.0, 0.0, 2.0, 0.0])
    assert top_positions(score, 3).tolist() == [0, 1, 3]


def test_router_ties_and_weights():
    gate = torch.zeros(4, 8)
    w = MoeWeights(
        gate=gate, router_bias=torch.tensor([0.0, 0.1, 0.0, 0.1]), down=None, latent_norm=None, up=None, shared=None
    )
    ids, weights = route(torch.ones(1, 8), w, top_k=3, routed_scale=3.16)
    assert ids.tolist() == [[1, 3, 0]]
    torch.testing.assert_close(weights, torch.full((1, 3), 3.16 / 3))


def test_indexer_topk_path_and_cache_continuation():
    """With k smaller than the context, the indexer keeps the k best causal positions by its fp32 score; running the
    tokens in two pieces (prefill, then decode) gives the same caches and selections as one piece."""
    d, heads, head_dim, k = 64, 4, 128, 3
    g = torch.Generator().manual_seed(1)
    rnd = lambda *shape: bf16(torch.randn(*shape, generator=g) * 0.1)  # noqa: E731
    w = SparseMqaWeights(
        wq=None,
        wk=None,
        wv=None,
        wo=None,
        idx_q_norm_w=rnd(d) + 1,
        idx_q_norm_b=rnd(d),
        idx_wq_b=rnd(heads * head_dim, d),
        idx_wk=rnd(head_dim, d),
        idx_weights_proj=rnd(heads, d),
        idx_k_norm_w=rnd(head_dim) + 1,
        idx_k_norm_b=rnd(head_dim),
    )
    xn = rnd(6, d) * 10
    whole = SparseMqaCache()
    sel = indexer_select(xn, w, whole, 0, k, 1e-6, lambda *_: None)
    assert [s.tolist() for s in sel[:3]] == [[0], [0, 1], [0, 1, 2]]
    q = layer_norm(xn, w.idx_q_norm_w, w.idx_q_norm_b, 1e-6) @ w.idx_wq_b.T
    q = bf16(q).unflatten(1, (heads, head_dim))
    q_scale, q_inv = pow2_ceil_scale(q.abs().amax(-1))
    w_eff = bf16(xn @ w.idx_weights_proj.T) * q_scale * (head_dim**-0.5 * heads**-0.5)
    for t in range(3, 6):
        dots = e4m3(q[t] * q_inv[t, :, None]) @ whole.index_k8[: t + 1].T
        score = (w_eff[t][:, None] * torch.relu(dots * whole.index_k_scale[: t + 1])).sum(0)
        assert sel[t].tolist() == sorted(torch.topk(score, k).indices.tolist())
    pieces = SparseMqaCache()
    sel_a = indexer_select(xn[:4], w, pieces, 0, k, 1e-6, lambda *_: None)
    sel_b = indexer_select(xn[4:], w, pieces, 4, k, 1e-6, lambda *_: None)
    assert all(torch.equal(x, y) for x, y in zip(sel, sel_a + sel_b, strict=True))
    assert torch.equal(pieces.index_k8, whole.index_k8) and torch.equal(pieces.index_k_scale, whole.index_k_scale)


def test_kv_row_bytes():
    """1.0 and -2.0 in their 128-groups quantize to ±256 = e4m3 0x78/0xF8 with scales 2^-8 / 2^-7."""
    k8, k_scale = quantize_kv_rows(torch.tensor([[1.0] * 128 + [-2.0] * 128]))
    row = fp8_bytes(torch.cat([k8, k8], dim=1), torch.cat([k_scale, k_scale], dim=1))
    assert row.shape == (1, 528)
    assert set(row[0, :128].tolist()) == {0x78} and set(row[0, 128:256].tolist()) == {0xF8}
    assert row[0, 512:520].tolist() == [0, 0, 0x80, 0x3B, 0, 0, 0, 0x3C]
