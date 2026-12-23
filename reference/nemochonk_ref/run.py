r"""Command line: tokenize a prompt, prefill, optionally decode greedily, print top-5 per step, dump activations.

python -m nemochonk_ref.run --prompt "The capital of France is" --raw --generate 10
python -m nemochonk_ref.run --prompt "Hi" --raw --blocks 4 --dump ~/yage-data/golden/m0
python -m nemochonk_ref.run --prompt-file text.txt --raw --max-tokens 4096 --gdp-prefill recurrent \
    --dump ~/yage-data/golden/long --taps '^block\.\d+\.streams$'
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from . import numerics
from .checkpoint import Checkpoint
from .model import Model, SequenceState, no_tap
from .numerics import bf16
from .sparse_mqa import SparseMqaCache
from .tokenizer import Tokenizer

HEAD_POSITIONS = 4096  # positions per pass over the output head (bounds memory)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=os.environ.get("YAGE_MODEL"), help="checkpoint directory [$YAGE_MODEL]")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--prompt-file", type=Path, help="read the prompt text from a file")
    p.add_argument("--image", type=Path, help="an image in front of the prompt text (chat template only)")
    p.add_argument("--max-tokens", type=int, help="truncate the tokenized prompt")
    p.add_argument("--raw", action="store_true", help="BOS + plain text instead of the v15 chat template")
    p.add_argument("--effort", default="high", choices=["low", "high", "max"], help="chat template reasoning_effort")
    p.add_argument("--blocks", type=int, help="run only the first N blocks (no logits)")
    p.add_argument("--generate", type=int, default=0, help="greedy decode steps after the prompt")
    p.add_argument(
        "--mtp",
        action="store_true",
        help="run the MTP layer over the prompt (each hidden state with the next token) and report its top-1 accuracy",
    )
    p.add_argument("--dump", type=Path, help="save prefill activations to DIR/prefill.safetensors")
    p.add_argument(
        "--taps",
        help="dump only activations whose name matches this regex; tokens and the top logits are always dumped",
    )
    p.add_argument(
        "--gdp-prefill",
        default="chunked",
        choices=["chunked", "recurrent"],
        help="GDP core for the prompt: Hopper's FLA chunk path, or the FP32 recurrence used for decode",
    )
    p.add_argument(
        "--nibble-order", default="low", choices=["low", "high"], help="MXFP4 element 2j nibble (diagnostic)"
    )
    p.add_argument("--threads", type=int, help="torch CPU threads")
    p.add_argument(
        "--gemm-f64", action="store_true", help="accumulate GEMMs in float64 (noise-floor run, numerics.GEMM_F64)"
    )
    return p.parse_args()


class Recorder:
    """Collects tapped activations for the dump, optionally only those whose name matches `pattern`.

    Stored as bf16 when every value is bf16-exact, else as computed (fp32, int32 ids, uint8 cache bytes).
    """

    def __init__(self, pattern: str | None = None) -> None:
        self.tensors: dict[str, torch.Tensor] = {}
        self.pattern = re.compile(pattern) if pattern else None

    def wants(self, name: str) -> bool:
        return self.pattern is None or self.pattern.search(name) is not None

    def __call__(self, name: str, x: torch.Tensor, always: bool = False) -> None:
        if not always and not self.wants(name):
            return
        x = x.detach()
        if x.is_floating_point() and bool((bf16(x) == x).all()):
            x = x.to(torch.bfloat16)
        self.tensors[name] = x.contiguous().clone()

    def save(self, path: Path, meta: dict) -> None:
        path.mkdir(parents=True, exist_ok=True)
        save_file(self.tensors, path / "prefill.safetensors", metadata={"meta": json.dumps(meta)})


def print_top5(tok: Tokenizer, logits: torch.Tensor) -> None:
    probs = torch.softmax(logits, dim=-1)
    top = torch.topk(logits, 5)
    print(
        "    top-5: "
        + "  ".join(f"{i}:{tok.decode([i])!r} {logits[i]:.3f} (p={probs[i]:.3f})" for i in top.indices.tolist())
    )


def on_block(index: int, streams: torch.Tensor, seconds: float) -> None:
    rms = streams.pow(2).mean(dim=(1, 2)).sqrt().tolist()
    print(f"  block {index:2d}  {seconds:6.1f}s  stream rms " + " ".join(f"{r:9.3f}" for r in rms))


def run_mtp(model: Model, tokens: list[int], hidden: torch.Tensor, after: int, recorder) -> None:
    """The MTP layer teacher-forced over the prompt: row i pairs hidden state i with token i + 1 (`after` for the last)
    and drafts token i + 2; reports how often its argmax is that token."""
    t0 = time.perf_counter()
    nexts = tokens[1:] + [after]
    out = model.mtp_forward(hidden, nexts, SparseMqaCache(), recorder if recorder is not None else no_tap)
    logits = model.logits(out)
    drafts = torch.argmax(logits, dim=-1)
    targets = torch.tensor(tokens[2:] + [after])
    hits = (drafts[: targets.numel()] == targets).float()
    print(
        f"MTP over {len(tokens)} rows in {time.perf_counter() - t0:.1f}s: top-1 accuracy {hits.mean():.3f} "
        f"({int(hits.sum())} of {targets.numel()}), last 32 rows {hits[-32:].mean():.3f}"
    )
    if recorder is not None:
        recorder("mtp.next", torch.tensor(nexts, dtype=torch.int32), always=True)
        recorder("mtp.draft_ids", drafts.to(torch.int32), always=True)


def main() -> None:
    args = parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # progress lines reach a log file as they happen
    if args.threads:
        torch.set_num_threads(args.threads)
    numerics.GEMM_F64 = args.gemm_f64
    t0 = time.perf_counter()
    if not args.checkpoint:
        sys.exit("give --checkpoint DIR or set YAGE_MODEL")
    ckpt = Checkpoint(args.checkpoint)
    tok = Tokenizer(Path(args.checkpoint) / "tekken.json")
    model = Model(ckpt, low_nibble_first=args.nibble_order == "low")
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text()
    image_rows = None
    if args.image is not None:
        from PIL import Image

        from . import vision

        tokens, images = tok.encode_chat_image(Image.open(args.image), prompt, args.effort)
        image_rows = vision.encode(ckpt, torch.tensor(images[0], dtype=torch.float32))
        print(f"image {args.image}: {image_rows.shape[0]} embedding rows")
    else:
        tokens = tok.encode_raw(prompt) if args.raw else tok.encode_chat(prompt, args.effort)
        tokens = tokens[: args.max_tokens]
    print(f"setup {time.perf_counter() - t0:.1f}s; {len(tokens)} prompt tokens: {tokens}")
    print(f"prompt: {tok.decode(tokens)!r}")
    for block in model.cfg.blocks[: args.blocks]:
        print(f"  block {block.index:2d}: {block.mixer:10s} ffn={block.ffn:5s} sublayers={list(block.sublayers)}")

    state = SequenceState()
    recorder = Recorder(args.taps) if args.dump else None
    if recorder is not None:
        recorder("tokens", torch.tensor(tokens, dtype=torch.int32), always=True)
        if image_rows is not None:
            recorder("image_rows", image_rows, always=True)
    t0 = time.perf_counter()
    hidden = model.forward(
        tokens,
        state,
        chunked_gdp=args.gdp_prefill == "chunked",
        n_blocks=args.blocks,
        tap=recorder if recorder is not None else no_tap,
        on_block=on_block,
        image_rows=image_rows,
    )
    prefill_s = time.perf_counter() - t0
    print(f"prefill {prefill_s:.1f}s, {ckpt.bytes_read / 1e9:.2f} GB read, {model.stats.experts} expert loads")

    if hidden is not None:
        # The head over HEAD_POSITIONS positions at a time: a position's logits are 1 MiB, and all of them are kept
        # only for a dump that taps `final.logits`. Afterwards `logits` ends with the last position's row.
        keep = recorder is not None and recorder.wants("final.logits")
        targets = torch.tensor(tokens[1:])
        pieces, top_ids, top_logits, logsumexp, nll = [], [], [], [], 0.0
        for begin in range(0, hidden.shape[0], HEAD_POSITIONS):
            logits = model.logits(hidden[begin : begin + HEAD_POSITIONS])
            top = torch.topk(logits, 16)
            top_ids.append(top.indices.to(torch.int32))
            top_logits.append(top.values)
            logsumexp.append(torch.logsumexp(logits, dim=-1))
            want = targets[begin : begin + logits.shape[0]]
            nll += float(torch.nn.functional.cross_entropy(logits[: len(want)], want, reduction="sum"))
            if keep:
                pieces.append(logits)
        if keep:
            logits = torch.cat(pieces)
        if recorder is not None:
            recorder("final.logits", logits)
            recorder("final.top_ids", torch.cat(top_ids), always=True)
            recorder("final.top_logits", torch.cat(top_logits), always=True)
            recorder("final.logsumexp", torch.cat(logsumexp), always=True)
        if len(tokens) > 1:
            print(f"prompt NLL {nll / (len(tokens) - 1):.3f} nats/token over {len(tokens) - 1} predictions")
        print("next token after the prompt:")
        print_top5(tok, logits[-1])
        if args.mtp:
            run_mtp(model, tokens, hidden, int(torch.argmax(logits[-1])), recorder)

        generated: list[int] = []
        step_times = []
        for _ in range(args.generate):
            next_token = int(torch.argmax(logits[-1]))
            generated.append(next_token)
            if next_token == tok.eos_id:
                break
            t1 = time.perf_counter()
            hidden = model.forward([next_token], state, chunked_gdp=False)
            logits = model.logits(hidden)
            step_times.append(time.perf_counter() - t1)
            print(
                f"  step {len(generated):2d}  {step_times[-1]:6.1f}s  token {next_token} {tok.decode([next_token])!r}"
            )
            print_top5(tok, logits[-1])
        if generated:
            print(f"generated: {tok.decode(generated)!r}")
            print(f"decode: {len(step_times)} steps, {sum(step_times) / max(len(step_times), 1):.1f}s/token")

    stats = model.stats
    print(
        f"MXFP8: {stats.mxfp8_tensors} tensor loads, qscale rule (2^ceil(log2(amax/448))) "
        f"mismatches {stats.qscale_mismatches} of {stats.qscale_blocks} blocks"
    )
    print(f"total checkpoint bytes read {ckpt.bytes_read / 1e9:.2f} GB")
    if recorder is not None:
        meta = {
            "tokens": tokens,
            "prompt": prompt if len(prompt) < 4096 else str(args.prompt_file),
            "raw": args.raw,
            "gdp_prefill": args.gdp_prefill,
            "blocks": args.blocks,
            "gemm_f64": args.gemm_f64,
        }
        recorder.save(args.dump, meta)
        print(f"dumped {len(recorder.tensors)} tensors to {args.dump / 'prefill.safetensors'}")
    ckpt.close()


if __name__ == "__main__":
    main()
