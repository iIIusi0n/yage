"""NemoChonk-Nano text forward pass: block wiring, per-block weight loading, sequence state and lm_head.

Block dataflow (REFERENCE.md §1, `model.py:441-690` of the fork):
    xn = read_attn(x)            sc = read_shortcut(x)   (MoE blocks; both read the block input)
    x  = write_attn(x, mixer(xn))
    fi = read_ffn(x)
    x  = write_ffn(x, dense(fi) | shared(fi) + routed(sc))
Weights are read from the checkpoint block by block and dropped after use.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from .checkpoint import BlockSpec, Checkpoint
from .ffn import DenseFfnWeights, MoeWeights, dense_ffn, latent_moe
from .gdp import GdpDims, GdpState, GdpWeights, gdp_mixer
from .numerics import F32, bf16, linear, linear_f32, rms_norm
from .quant import dequant_mxfp4, mxfp8_effective_weight, qscale_rule_mismatches
from .residual import wide_read, wide_write
from .sparse_mqa import SparseMqaCache, SparseMqaWeights, sparse_mqa_mixer

Tap = Callable[[str, torch.Tensor], None]
IMAGE_TOKEN = 10  # [IMG]: its embedding is replaced by an image row
LM_HEAD_ROWS = 16384  # lm_head rows per fp32 matmul chunk (bounds memory, not numerics)


def no_tap(name: str, tensor: torch.Tensor) -> None:
    pass


@dataclass
class SequenceState:
    """Everything a sequence carries between forward calls: GDP states and sparse-MQA caches per block."""

    gdp: dict[int, GdpState] = field(default_factory=dict)
    sparse: dict[int, SparseMqaCache] = field(default_factory=dict)


@dataclass
class LoadStats:
    """Weight-loading counters for the run summary."""

    mxfp8_tensors: int = 0
    qscale_blocks: int = 0
    qscale_mismatches: int = 0
    experts: int = 0


class BlockWeights:
    """Typed access to one block's tensors by consolidated per-sublayer name (`attention.wq.weight`, ...)."""

    def __init__(
        self, ckpt: Checkpoint, block: BlockSpec | None, stats: LoadStats, low_nibble_first: bool, prefix: str = ""
    ) -> None:
        self.ckpt, self.stats = ckpt, stats
        self.names = ckpt.block_names(block) if block is not None else ckpt.prefixed_names(prefix)
        self.low_nibble_first = low_nibble_first

    def f32(self, name: str) -> torch.Tensor:
        return self.ckpt.tensor(self.names[name]).to(F32)

    def mxfp8(self, name: str) -> torch.Tensor:
        """MXFP8 trunk linear: stored BF16 weight + `qscale_weight`, rounded at load (moe_quant.md §5.2)."""
        weight = self.ckpt.tensor(self.names[f"{name}.weight"])
        qscale = self.ckpt.tensor(self.names[f"{name}.qscale_weight"])
        self.stats.mxfp8_tensors += 1
        self.stats.qscale_blocks += qscale.numel()
        self.stats.qscale_mismatches += qscale_rule_mismatches(weight, qscale)
        return mxfp8_effective_weight(weight, qscale)

    def expert(self, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Routed expert e: MXFP4 w1 [4096, LAT] and w2 [LAT, 4096], dequantized (moe_quant.md §5.1)."""
        names = [
            self.names[f"experts.{expert}.{part}"]
            for part in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
        ]
        w1, w1_scale, w2, w2_scale = self.ckpt.tensors(names)
        self.stats.experts += 1
        return (
            dequant_mxfp4(w1, w1_scale, self.low_nibble_first),
            dequant_mxfp4(w2, w2_scale, self.low_nibble_first),
        )

    def gdp(self) -> GdpWeights:
        a = "attention."
        return GdpWeights(
            wq=self.f32(a + "wq.weight"),
            wk=self.f32(a + "wk.weight"),
            wv=self.f32(a + "wv.weight"),
            wo_gate=self.f32(a + "wo_gate.weight"),
            w_decay=self.f32(a + "w_decay.weight"),
            w_beta=self.f32(a + "w_beta.weight"),
            conv=torch.cat([self.f32(a + f"{p}_conv1d.weight") for p in "qkv"]),
            a_log=self.f32(a + "decay.A_log"),
            dt_bias=self.f32(a + "decay.dt_bias"),
            o_norm=self.f32(a + "o_norm.weight"),
            wo=self.f32(a + "wo.weight"),
        )

    def sparse_mqa(self) -> SparseMqaWeights:
        a, i = "attention.", "attention.indexer."
        return SparseMqaWeights(
            wq=self.mxfp8(a + "wq"),
            wk=self.mxfp8(a + "wk"),
            wv=self.mxfp8(a + "wv"),
            wo=self.mxfp8(a + "wo"),
            idx_q_norm_w=self.f32(i + "q_input_norm.weight"),
            idx_q_norm_b=self.f32(i + "q_input_norm.bias"),
            idx_wq_b=self.mxfp8(i + "wq_b"),
            idx_wk=self.f32(i + "wk.weight"),
            idx_weights_proj=self.f32(i + "weights_proj.weight"),
            idx_k_norm_w=self.f32(i + "k_norm.weight"),
            idx_k_norm_b=self.f32(i + "k_norm.bias"),
        )

    def dense_ffn(self, prefix: str) -> DenseFfnWeights:
        return DenseFfnWeights(w1=self.mxfp8(prefix + "w1"), w2=self.mxfp8(prefix + "w2"))

    def moe(self) -> MoeWeights:
        return MoeWeights(
            gate=self.f32("gate.weight"),
            router_bias=self.f32("router_biases"),
            down=self.f32("routed_expert_down_proj.weight"),
            latent_norm=self.f32("routed_expert_norm.weight"),
            up=self.f32("routed_expert_up_proj.weight"),
            shared=self.dense_ffn("shared_experts."),
        )


class Model:
    """The text model over a lazily read checkpoint. Holds no weights between calls."""

    def __init__(self, ckpt: Checkpoint, low_nibble_first: bool = True) -> None:
        self.ckpt = ckpt
        self.cfg = ckpt.config
        self.low_nibble_first = low_nibble_first
        self.gdp_dims = GdpDims(self.cfg.gdp_heads, self.cfg.gdp_qk_dim, self.cfg.gdp_v_dim, self.cfg.gdp_householder)
        self.stats = LoadStats()

    def embed(self, tokens: list[int], image_rows: torch.Tensor | None = None) -> torch.Tensor:
        """Token embedding repeated into the 3 streams: [S, T, D] (`model.py:795-798`).

        `image_rows` [K, D] overwrite the embeddings of the K `[IMG]` tokens, in order (`mutils.py:809-845`).
        """
        rows = torch.cat([self.ckpt.rows("tok_embeddings.weight", t, t + 1) for t in tokens]).to(F32)
        if image_rows is not None:
            rows = rows.clone()
            rows[torch.tensor(tokens) == IMAGE_TOKEN] = image_rows
        return rows.expand(self.cfg.n_streams, -1, -1).clone()

    def block_forward(
        self, block: BlockSpec, streams: torch.Tensor, state: SequenceState, chunked_gdp: bool, tap: Tap
    ) -> torch.Tensor:
        cfg = self.cfg
        w = BlockWeights(self.ckpt, block, self.stats, self.low_nibble_first)
        f32 = w.f32

        xn = wide_read(
            streams, f32("attention_connection.reader.read_logit"), f32("attention_norm.weight"), cfg.norm_eps
        )
        tap("mixer_in", xn)
        if block.ffn == "moe":
            x_sc = wide_read(
                streams, f32("shortcut_moe_reader.read_logit"), f32("shortcut_moe_pre_norm.weight"), cfg.norm_eps
            )
            tap("shortcut_in", x_sc)

        if block.mixer == "gdp":
            gdp_state = state.gdp.get(block.index) or self.gdp_dims.fresh_state(cfg.gdp_conv)
            weights = w.gdp()
            u, state.gdp[block.index] = gdp_mixer(xn, weights, self.gdp_dims, gdp_state, chunked_gdp, tap)
        else:
            cache = state.sparse.setdefault(block.index, SparseMqaCache())
            weights = w.sparse_mqa()
            u = sparse_mqa_mixer(xn, weights, cache, cfg.index_topk, cfg.n_heads, cfg.index_norm_eps, tap)
        del weights
        tap("mixer_out", u)
        streams = wide_write(
            streams,
            u,
            f32("attention_connection.writer.write_logit"),
            f32("attention_connection.writer.discount.retention_logit"),
            cfg.max_forget,
        )
        if block.ffn == "none":
            return streams
        tap("streams_mid", streams)

        fi = wide_read(streams, f32("ffn_connection.reader.read_logit"), f32("ffn_norm.weight"), cfg.norm_eps)
        tap("ffn_in", fi)
        if block.ffn == "dense":
            update = dense_ffn(fi, w.dense_ffn("ffn.ffn."), cfg.clamp_scale)
        else:
            update = latent_moe(
                fi, x_sc, w.moe(), w.expert, cfg.experts_per_token, cfg.routed_scale, cfg.clamp_scale, cfg.norm_eps, tap
            )
        tap("ffn_out", update)
        return wide_write(
            streams,
            update,
            f32("ffn_connection.writer.write_logit"),
            f32("ffn_connection.writer.discount.retention_logit"),
            cfg.max_forget,
        )

    def forward(
        self,
        tokens: list[int],
        state: SequenceState,
        *,
        chunked_gdp: bool,
        n_blocks: int | None = None,
        tap: Tap = no_tap,
        on_block: Callable[[int, torch.Tensor, float], None] | None = None,
        image_rows: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run new tokens through the first `n_blocks` blocks (all by default), updating `state`.

        Prefill: the prompt with `chunked_gdp=True` (Hopper's FLA chunk path). Decode: one token with
        `chunked_gdp=False` (FP32 recurrence). Returns the final normed hidden state [T, D], or None if the run stopped
        early. The streams after every block [S, T, D] go to `tap` and `on_block` and are not kept: they are 36 KiB
        per token and block.
        """
        blocks = self.cfg.blocks[: n_blocks if n_blocks is not None else len(self.cfg.blocks)]
        streams = self.embed(tokens, image_rows)
        tap("embed", streams[0])
        for block in blocks:
            t0 = time.perf_counter()
            block_tap = lambda name, x, b=block.index: tap(f"block.{b}.{name}", x)  # noqa: E731
            streams = self.block_forward(block, streams, state, chunked_gdp, block_tap)
            block_tap("streams", streams)
            if on_block is not None:
                on_block(block.index, streams, time.perf_counter() - t0)
        if len(blocks) < len(self.cfg.blocks):
            return None
        hidden = wide_read(
            streams,
            self.ckpt.tensor("wide_residual_readout.read_logit").to(F32),
            self.ckpt.tensor("norm.weight").to(F32),
            self.cfg.norm_eps,
        )
        tap("final.hidden", hidden)
        return hidden

    def mtp_forward(
        self, hidden: torch.Tensor, next_tokens: list[int], cache: SparseMqaCache, tap: Tap = no_tap
    ) -> torch.Tensor:
        """One pass of the MTP draft layer (mtp_tokenizer_api.md §A.3) on final hidden states [T, D] paired with the
        tokens after them, at positions len(cache)..; returns its output [T, D] (bf16 values), which the target's head
        turns into the draft logits and the next pass reads as its hidden state.

        Megatron norm strategy: the embedding and hidden state are each RMS-normed and concatenated [e | h] for the
        input projection. One decoder layer without the wide residual; vLLM's fused residual adds norm the fp32 sum
        and pass on its bf16 rounding (RMSNorm(x, residual) under Inductor).
        """
        cfg = self.cfg
        w = BlockWeights(self.ckpt, None, self.stats, self.low_nibble_first, prefix="mtp_layers.0.")
        f32 = w.f32
        top = lambda name: self.ckpt.tensor(name).to(F32)  # noqa: E731
        embedded = torch.cat([self.ckpt.rows("tok_embeddings.weight", t, t + 1) for t in next_tokens]).to(F32)
        x_in = torch.cat(
            [
                rms_norm(embedded, top("mtp_norm_e.weight"), cfg.norm_eps),
                rms_norm(hidden, top("mtp_norm_h.weight"), cfg.norm_eps),
            ],
            dim=1,
        )
        linear_w = mxfp8_effective_weight(self.ckpt.tensor("mtp_linear.weight"), self.ckpt.tensor("mtp_linear.qscale_weight"))
        x0 = linear(x_in, linear_w)
        tap("mtp.x0", x0)
        xn = rms_norm(x0, f32("attention_norm.weight"), cfg.norm_eps)
        weights = w.sparse_mqa()
        attn = sparse_mqa_mixer(xn, weights, cache, cfg.index_topk, cfg.n_heads, cfg.index_norm_eps, tap)
        del weights
        tap("mtp.attn", attn)
        s1 = x0 + attn
        r1 = bf16(s1)
        fi = rms_norm(s1, f32("ffn_norm.weight"), cfg.norm_eps)
        sc = rms_norm(x0, f32("shortcut_moe_pre_norm.weight"), cfg.norm_eps)
        update = latent_moe(
            fi, sc, w.moe(), w.expert, cfg.experts_per_token, cfg.routed_scale, cfg.clamp_scale, cfg.norm_eps, tap
        )
        out = rms_norm(update + r1, top("mtp_norm.weight"), cfg.norm_eps)
        tap("mtp.out", out)
        return out

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """fp32 logits of bf16 hidden states, never rounded (`logits_processor.py:162-177`), [T, V]."""
        out = []
        n_rows = self.cfg.vocab_size
        for begin in range(0, n_rows, LM_HEAD_ROWS):
            rows = self.ckpt.rows("output.weight", begin, min(begin + LM_HEAD_ROWS, n_rows))
            out.append(linear_f32(hidden, rows.to(F32)))
        return torch.cat(out, dim=1)
