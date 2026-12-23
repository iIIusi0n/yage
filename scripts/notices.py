#!/usr/bin/env python3
"""Print the license notices of everything compiled into the release binaries. Fail if one is missing."""
import json, re, subprocess
from pathlib import Path

NAME = re.compile(r"(licen[sc]e|copying|notice|copyright|unlicense)", re.I)
HEADER = Path("/usr/include/habanalabs/tpc_kernel_lib_interface.h")  # BSD-2-Clause; its bindings are compiled in

meta = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", "x86_64-unknown-linux-gnu"]))
packages = {p["id"]: p for p in meta["packages"]}
nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
todo = [i for i, p in packages.items() if p["name"] in ("server", "yage-kernels") and not p["source"]]
assert len(todo) == 2, todo
used = set()
while todo:
    i = todo.pop()
    if i not in used:
        used.add(i)
        todo += [d["pkg"] for d in nodes[i]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]

print("Yage is licensed under Apache-2.0 (LICENSE). Its binaries contain the software below.\n"
      "They do not contain Intel Gaudi software, which you must install and which has its own license.")
for p in sorted((packages[i] for i in used if packages[i]["source"]), key=lambda p: (p["name"], p["version"])):
    files = sorted(f for f in Path(p["manifest_path"]).parent.iterdir() if f.is_file() and NAME.match(f.name))
    if not files:
        raise SystemExit(f"{p['name']} {p['version']} has no license file")
    print(f"\n{'=' * 80}\n{p['name']} {p['version']} ({p['license']}) {p['repository'] or ''}")
    for f in files:
        print(f"\n--- {f.name}\n{f.read_text(errors='replace').strip()}")

notice = HEADER.read_text(errors="replace").split("*/")[0]
if "Redistribution and use" not in notice:
    raise SystemExit(f"{HEADER} no longer starts with its license")
print(f"\n{'=' * 80}\n{HEADER.name}\n\n{notice.strip('/* ' + chr(10))}")
