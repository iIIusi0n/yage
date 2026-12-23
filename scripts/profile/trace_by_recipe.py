"""Device time per op type of each recipe in a trace (MME GEMMs grouped): trace_by_recipe.py. Run inside the trace
directory."""
import collections, os, re, sys
from synapse_trace import spans
node = {}
for b, e, eng, _ in spans():
    if "TPC" not in eng and "MME" not in eng: continue
    r = b["args"].get("Recipe name") or b["args"].get("recipe name") or b["args"].get("recipe")
    n = node.setdefault((r, e["name"]), [b["args"].get("op"), eng, b["ts"], e["ts"]])
    n[2] = min(n[2], b["ts"]); n[3] = max(n[3], e["ts"])
recipes = collections.defaultdict(dict)
for (r, name), v in node.items(): recipes[r][name] = v
for r, nodes in recipes.items():
    if r is None or not re.match(sys.argv[1] if len(sys.argv) > 1 else ".", r): continue
    b = min(v[2] for v in nodes.values()); e = max(v[3] for v in nodes.values())
    byop = collections.defaultdict(lambda: [0.0, 0])
    for name, (op, eng, nb, ne) in nodes.items():
        key = ("MME " if "MME" in eng else "") + (op if op and op != "null" else re.sub(r"_\d+.*", "", name))
        byop[key][0] += ne - nb; byop[key][1] += 1
    tot = sum(v[0] for v in byop.values())
    print(f"== {r}: span {(e - b) / 1000:.2f} ms, sum of node spans {tot / 1000:.2f} ms")
    for k, (t, c) in sorted(byop.items(), key=lambda x: -x[1][0])[:int(os.environ.get("TOP", "16"))]:
        print(f"{t / 1000:8.3f} ms  {c:4d} nodes  {t / c:8.1f} us/node  {k}")
