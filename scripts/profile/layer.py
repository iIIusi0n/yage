"""Node sequence of one block in a recipe: layer.py RECIPE BLOCK_REGEX. Run inside the trace directory."""
import re, sys
from synapse_trace import spans
node = {}
for b, e, eng, _ in spans():
    if "TPC" not in eng and "MME" not in eng: continue
    if b["args"].get("Recipe name") != sys.argv[1]: continue
    n = node.setdefault(e["name"], ["MME" if "MME" in eng else "TPC", b["ts"], e["ts"], set()])
    n[1] = min(n[1], b["ts"]); n[2] = max(n[2], e["ts"]); n[3].add(eng)
sel = [(v[1], v[2], v[0], k, len(v[3])) for k, v in node.items() if re.search(sys.argv[2], k)]
sel.sort()
t0 = sel[0][0]
for s, e, kind, name, engines in sel:
    print(f"{(s - t0):9.1f} {(e - t0):9.1f} {e - s:8.1f} us  {kind} x{engines:2d}  {name}")
