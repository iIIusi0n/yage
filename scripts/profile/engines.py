"""Per-engine busy time of one launch of the nodes matching NODE_REGEX in recipes matching RECIPE_REGEX:
engines.py RECIPE_REGEX NODE_REGEX [LAUNCH]. Run inside the trace directory."""
import collections, re, sys
from synapse_trace import spans
per = collections.defaultdict(list)
for b, e, proc, thread in spans():
    if not re.search(sys.argv[2], e["name"]): continue
    if not re.search(sys.argv[1], b["args"].get("Recipe name", "")): continue
    per[(b["args"].get("Recipe name"), e["name"])].append((b["ts"], e["ts"], proc + "/" + thread))
launch = int(sys.argv[3]) if len(sys.argv) > 3 else 1
for (recipe, name), iv in per.items():
    iv.sort()
    clusters = [[iv[0]]]
    for x in iv[1:]:
        if x[0] - max(e for _, e, _ in clusters[-1]) > 20: clusters.append([x])
        else: clusters[-1].append(x)
    c = clusters[min(launch, len(clusters) - 1)]
    t0 = min(s for s, _, _ in c); t1 = max(e for _, e, _ in c)
    engs = collections.defaultdict(list)
    for s, e, eng in c: engs[eng].append((s - t0, e - t0))
    print(f"== {recipe} {name}: {len(clusters)} launches, launch {launch} span {t1 - t0:.1f} us on {len(engs)} engines")
    for eng, x in sorted(engs.items()):
        busy = sum(e - s for s, e in x)
        print(f"  {eng[-12:]:12s} {len(x):3d} ev busy {busy:7.1f} first {min(s for s, _ in x):6.1f} last {max(e for _, e in x):7.1f}")
