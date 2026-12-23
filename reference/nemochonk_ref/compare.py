"""Compare two activation dumps tensor by tensor (the metrics of docs/ARCHITECTURE.md §7).

    python -m nemochonk_ref.compare GOLDEN/prefill.safetensors OTHER/prefill.safetensors [--filter streams]

For every tensor present in both: fraction of bit-identical values, max |diff|, and relative RMS error
‖a − b‖ / ‖a‖; for wide-residual streams `[3, T, D]` also per stream. For `final.logits`: next-token top-1 agreement
and mean KL(golden ‖ other) over positions; for `final.top_ids`: top-1 agreement.
"""

import argparse

import torch
from safetensors.torch import load_file


def tensor_stats(a: torch.Tensor, b: torch.Tensor) -> str:
    if not a.is_floating_point():
        return f"equal {float((a == b).float().mean()):7.2%}"
    a, b = a.float(), b.float()
    equal = float((a == b).float().mean())
    max_diff = float((a - b).abs().max())
    rel = float((a - b).norm() / a.norm().clamp_min(1e-30))
    return f"bit-equal {equal:7.2%}  max|d| {max_diff:10.3e}  rel-rms {rel:10.3e}"


def logits_stats(a: torch.Tensor, b: torch.Tensor) -> str:
    top1 = float((a.argmax(-1) == b.argmax(-1)).float().mean())
    kl = torch.nn.functional.kl_div(b.log_softmax(-1), a.log_softmax(-1), log_target=True, reduction="none").sum(-1)
    return f"top-1 agreement {top1:7.2%}  mean KL {float(kl.mean()):.3e}  max KL {float(kl.max()):.3e}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("golden")
    p.add_argument("other")
    p.add_argument("--filter", default="", help="only tensors whose name contains this")
    args = p.parse_args()
    golden, other = load_file(args.golden), load_file(args.other)
    for name in sorted(
        golden.keys() & other.keys(), key=lambda n: [int(s) if s.isdigit() else s for s in n.split(".")]
    ):
        if args.filter not in name or golden[name].shape != other[name].shape:
            continue
        print(f"{name:40s} {tensor_stats(golden[name], other[name])}")
        if name.endswith((".streams", ".streams_mid")):
            a, b = golden[name].float(), other[name].float()
            rel = [float((a[i] - b[i]).norm() / a[i].norm().clamp_min(1e-30)) for i in range(a.shape[0])]
            print(f"{'':40s} per stream rel-rms " + "  ".join(f"{r:.2e}" for r in rel))
        if name == "final.top_ids":
            top1 = float((golden[name][:, 0] == other[name][:, 0]).float().mean())
            print(f"{'':40s} top-1 agreement {top1:7.2%}")
        if name == "final.logits":
            print(f"{'':40s} {logits_stats(golden[name].float(), other[name].float())}")


if __name__ == "__main__":
    main()
