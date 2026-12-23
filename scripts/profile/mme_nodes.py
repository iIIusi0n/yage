"""MME GEMMs of one recipe grouped by output name, with time and bandwidth: mme_nodes.py RECIPE. Run inside the
trace directory."""
import collections, re, sys
from synapse_trace import spans
node = {}
for b, e, eng, _ in spans():
    if "MME" not in eng: continue
    if b["args"].get("Recipe name") != sys.argv[1]: continue
    n = node.setdefault(e["name"], [b["ts"], e["ts"]])
    n[0] = min(n[0], b["ts"]); n[1] = max(n[1], e["ts"])
groups = collections.defaultdict(lambda: [0.0, 0])
for name, (b, e) in node.items():
    key = re.sub(r"block\.\d+\.", "block.N.", re.sub(r"^[a-z_]+_\d+\.", "", name))
    key = re.sub(r"b\d+\.", "bN.", key)
    groups[key][0] += e - b; groups[key][1] += 1
for k, (t, c) in sorted(groups.items(), key=lambda x: -x[1][0])[:40]:
    print(f"{t / 1000:7.3f} ms {c:4d} x {t / c:6.1f} us  {k[:110]}")
