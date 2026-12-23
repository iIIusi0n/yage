"""Counts VLIW bundles and per-slot ops of a TPC assembly range: bundles.py FILE START_LABEL END_LABEL."""
import sys
lines = open(sys.argv[1]).read().split("\n")
start = next(i for i, l in enumerate(lines) if l.startswith(sys.argv[2] + ":"))
end = next(i for i, l in enumerate(lines) if l.startswith(sys.argv[3] + ":"))
bundles = 0; inside = False; counts = {}
for l in lines[start + 1:end]:
    s = l.strip()
    if not s or s.startswith("//") or s.endswith(":"):
        continue
    if s == "{":
        inside = True; bundles += 1; continue
    if s == "}":
        inside = False; continue
    if not inside:
        bundles += 1
    m = s.split()[0]
    counts[m] = counts.get(m, 0) + 1
print("bundles", bundles)
for k, v in sorted(counts.items(), key=lambda x: -x[1]):
    print(f"{v:5d} {k}")
