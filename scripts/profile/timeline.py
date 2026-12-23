"""Busy/idle analysis of one recipe launch: timeline.py RECIPE. Run inside the trace directory."""
import sys
from synapse_trace import spans
node = {}
for b, e, eng, _ in spans():
    if "TPC" not in eng and "MME" not in eng: continue
    if b["args"].get("Recipe name") != sys.argv[1]: continue
    n = node.setdefault(("MME" if "MME" in eng else "TPC", e["name"]), [b["ts"], e["ts"]])
    n[0] = min(n[0], b["ts"]); n[1] = max(n[1], e["ts"])
def union(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
allv = union([v for v in node.values()])
mme = union([v for (k, _), v in node.items() if k == "MME"])
tpc = union([v for (k, _), v in node.items() if k == "TPC"])
t0 = min(s for s, _ in allv); t1 = max(e for _, e in allv)
busy = sum(e - s for s, e in allv); m = sum(e - s for s, e in mme); t = sum(e - s for s, e in tpc)
print(f"span {(t1 - t0) / 1e3:.3f} ms, any engine busy {busy / 1e3:.3f} ms, idle {(t1 - t0 - busy) / 1e3:.3f} ms")
print(f"MME busy {m / 1e3:.3f} ms, TPC busy {t / 1e3:.3f} ms, overlap {(m + t - busy) / 1e3:.3f} ms")
gaps = [allv[i + 1][0] - allv[i][1] for i in range(len(allv) - 1)]
print(f"{len(gaps)} gaps, mean {sum(gaps) / max(1, len(gaps)):.2f} us, max {max(gaps):.1f} us")
