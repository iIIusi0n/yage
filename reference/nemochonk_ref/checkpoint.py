"""Lazy reader for the Mistral consolidated checkpoint, and the model config taken from `params.json`.

Tensors are read on demand with `os.pread` into fresh buffers and never cached by this process; the OS page cache keeps
recently read data. pread is used instead of safetensors' mmap because on the VM's CIFS share mmap page faults read
small expert tensors at about 23 MB/s, while one pread per expert reaches the link's ~100 MB/s.
"""

import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import torch

_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
_MIXERS = {"M": "gdp", "*": "sparse_mqa"}
_FFNS = {"-": "dense", "E": "moe"}


@dataclass(frozen=True)
class BlockSpec:
    """One decoder block: a mixer and at most one FFN (`layer_pattern.py:19-52`)."""

    index: int
    mixer: str  # "gdp" or "sparse_mqa"
    ffn: str  # "none", "dense" or "moe"
    sublayers: tuple[int, ...]  # checkpoint `layers.<i>` indices that belong to this block


def parse_blocks(pattern: str) -> list[BlockSpec]:
    """Split `hybrid_layer_pattern` into blocks: `M`/`*` open a block, a following `-`/`E` is its FFN."""
    raw: list[tuple[str, str, list[int]]] = []
    for sublayer, symbol in enumerate(pattern):
        if symbol in _MIXERS:
            raw.append((_MIXERS[symbol], "none", [sublayer]))
        elif symbol in _FFNS and raw and raw[-1][1] == "none":
            mixer, _, sublayers = raw[-1]
            raw[-1] = (mixer, _FFNS[symbol], sublayers + [sublayer])
        else:
            raise ValueError(f"unexpected {symbol!r} at {sublayer} in {pattern!r}")
    return [BlockSpec(i, mixer, ffn, tuple(subs)) for i, (mixer, ffn, subs) in enumerate(raw)]


@dataclass(frozen=True)
class Config:
    """The `params.json` values the text forward pass needs."""

    dim: int
    n_streams: int
    norm_eps: float
    vocab_size: int
    max_forget: float
    # sparse MQA and its DSA indexer
    n_heads: int
    head_dim: int
    index_topk: int
    index_n_heads: int
    index_head_dim: int
    index_norm_eps: float
    # GDP
    gdp_heads: int
    gdp_qk_dim: int
    gdp_v_dim: int
    gdp_householder: int
    gdp_conv: int
    # MoE and FFNs
    n_experts: int
    experts_per_token: int
    routed_scale: float
    expert_latent: int
    clamp_scale: float
    blocks: tuple[BlockSpec, ...]

    @classmethod
    def from_params(cls, p: dict) -> "Config":
        dsa, gdp, moe = p["dsa"], p["gdp"], p["moe"]
        blocks = tuple(parse_blocks(p["hybrid_layer_pattern"]))
        sharing = dsa["sharing"].split(",")
        for block in blocks:
            if block.mixer == "sparse_mqa" and sharing[block.sublayers[0]] != "full":
                raise ValueError(f"block {block.index}: sparse layers without their own indexer are not implemented")
        if p["n_kv_heads"] != 1 or p["nope"] != "nope" or moe["router_bias_space"] != "score":
            raise ValueError("params.json differs from the NemoChonk-Nano layout this emulator implements")
        return cls(
            dim=p["dim"],
            n_streams=p["residual"]["wide_residual"]["num_residuals"],
            norm_eps=p["norm_eps"],
            vocab_size=p["vocab_size"],
            max_forget=p["residual"]["wide_residual"]["retention"]["max_forget"],
            n_heads=p["n_heads"],
            head_dim=p["head_dim"],
            index_topk=dsa["topk"],
            index_n_heads=dsa["n_heads"],
            index_head_dim=dsa["head_dim"],
            index_norm_eps=dsa["norm_eps"],
            gdp_heads=gdp["n_qk_heads"],
            gdp_qk_dim=gdp["qk_head_dim"],
            gdp_v_dim=gdp["v_head_dim"],
            gdp_householder=gdp["num_householder"],
            gdp_conv=gdp["conv_kernel_size"],
            n_experts=moe["num_experts"],
            experts_per_token=moe["num_experts_per_tok"],
            routed_scale=moe["routed_scale"],
            expert_latent=moe["expert_latent_dim"],
            clamp_scale=p["squared_relu_tanh_clamp_scale"],
            blocks=blocks,
        )


@dataclass(frozen=True)
class _Entry:
    path: Path
    offset: int
    nbytes: int
    dtype: torch.dtype
    shape: tuple[int, ...]


class Checkpoint:
    """Read-only, lazy access to `consolidated-*.safetensors` by consolidated tensor name."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.params = json.loads((self.root / "params.json").read_text())
        self.config = Config.from_params(self.params)
        weight_map = json.loads((self.root / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self._entries: dict[str, _Entry] = {}
        for shard in sorted(set(weight_map.values())):
            self._index_shard(self.root / shard)
        self._by_sublayer: dict[int, dict[str, str]] = {}
        for name in self._entries:
            if m := re.match(r"layers\.(\d+)\.(.+)$", name):
                self._by_sublayer.setdefault(int(m.group(1)), {})[m.group(2)] = name
        self._fds: dict[Path, int] = {}
        self.bytes_read = 0

    def _index_shard(self, path: Path) -> None:
        with path.open("rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(header_len))
        data_start = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            begin, end = meta["data_offsets"]
            self._entries[name] = _Entry(
                path, data_start + begin, end - begin, _DTYPES[meta["dtype"]], tuple(meta["shape"])
            )

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def _read(self, path: Path, offset: int, nbytes: int) -> bytearray:
        fd = self._fds.get(path)
        if fd is None:
            fd = self._fds[path] = os.open(path, os.O_RDONLY)
        buf = bytearray(nbytes)
        view = memoryview(buf)
        done = 0
        while done < nbytes:
            n = os.preadv(fd, [view[done:]], offset + done)
            if n <= 0:
                raise OSError(f"short read from {path} at {offset + done}")
            done += n
        self.bytes_read += nbytes
        return buf

    @staticmethod
    def _as_tensor(buf: bytearray | memoryview, entry: _Entry) -> torch.Tensor:
        return torch.frombuffer(buf, dtype=entry.dtype).reshape(entry.shape)

    def tensor(self, name: str) -> torch.Tensor:
        e = self._entries[name]
        return self._as_tensor(self._read(e.path, e.offset, e.nbytes), e)

    def tensors(self, names: list[str]) -> list[torch.Tensor]:
        """Several tensors; one read when they are adjacent in one shard (e.g. one expert's four tensors)."""
        entries = [self._entries[n] for n in names]
        lo, hi = min(e.offset for e in entries), max(e.offset + e.nbytes for e in entries)
        if len({e.path for e in entries}) != 1 or hi - lo != sum(e.nbytes for e in entries):
            return [self.tensor(n) for n in names]
        view = memoryview(self._read(entries[0].path, lo, hi - lo))
        return [self._as_tensor(view[e.offset - lo : e.offset - lo + e.nbytes], e) for e in entries]

    def rows(self, name: str, begin: int, end: int) -> torch.Tensor:
        """Rows [begin, end) of a 2-D tensor (token embedding, lm_head), without reading the rest."""
        e = self._entries[name]
        row_bytes = e.nbytes // e.shape[0]
        part = _Entry(e.path, 0, (end - begin) * row_bytes, e.dtype, (end - begin, *e.shape[1:]))
        return self._as_tensor(self._read(e.path, e.offset + begin * row_bytes, part.nbytes), part)

    def block_names(self, block: BlockSpec) -> dict[str, str]:
        """Map the block's per-sublayer names (`attention.wq.weight`, `experts.7.w1.weight`, ...) to full names.

        Mixer tensors and MoE tensors live under the mixer's sublayer, a dense FFN under its own (moe_quant.md §1).
        """
        names: dict[str, str] = {}
        for sublayer in block.sublayers:
            names.update(self._by_sublayer.get(sublayer, {}))
        return names

    def prefixed_names(self, prefix: str) -> dict[str, str]:
        """Map the names under `prefix` (the MTP layer's `mtp_layers.0.`) to full names."""
        return {name[len(prefix) :]: name for name in self._entries if name.startswith(prefix)}

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
