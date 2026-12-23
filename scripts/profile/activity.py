"""Measure TPC/MME activity from SynapseAI 1.24 JSON traces, one file per invocation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def events(path):
    # Decode each event separately. A single prefill trace can exceed a GiB.
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as source:
        buf = source.read(1 << 20)
        pos = buf.index("[", buf.index('"traceEvents"')) + 1
        while True:
            while pos < len(buf) and buf[pos] in " \t\r\n,":
                pos += 1
            if buf[pos : pos + 1] == "]":
                return
            try:
                event, pos = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                chunk = source.read(1 << 20)
                if not chunk:
                    raise
                buf = buf[pos:] + chunk
                pos = 0
                continue
            yield event


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def duration(intervals):
    return sum(end - start for start, end in intervals)


def report(path, limit):
    engines = {}
    pending = {}
    intervals = defaultdict(list)
    recipe = None
    unmatched = 0
    for event in events(path):
        pid, phase = event.get("pid"), event["ph"]
        if phase == "M" and event["name"] == "process_name":
            name = event["args"]["name"].split()[0]
            if name in ("*TPC", "*MME"):
                engines[pid] = name[1:]
        if pid not in engines or phase not in ("B", "E"):
            continue
        args = event["args"]
        if args.get("Recipe name") in (None, "system execution"):
            continue
        if recipe is None:
            recipe = args["Recipe name"]
        elif recipe != args["Recipe name"]:
            raise ValueError(f"{path}: use --invoc json for separate launches")
        key = (pid, event["tid"], event.get("id"), event["name"])
        stamp = event["ts"]
        if phase == "B":
            if key in pending:
                unmatched += 1
            pending[key] = stamp
        elif key in pending:
            start = pending.pop(key)
            if stamp < start:
                raise ValueError(f"{path}: end precedes start for {key}")
            op = args.get("op") or event["name"]
            kind = engines[pid]
            intervals[kind, op].append((start, stamp))
        else:
            unmatched += 1
    if not intervals:
        raise ValueError(f"{path}: no TPC/MME intervals")
    engine = {
        k: union(pair for (kind, _), rows in intervals.items() if kind == k for pair in rows)
        for k in ("TPC", "MME")
    }
    busy = union(engine["TPC"] + engine["MME"])
    span = busy[-1][1] - busy[0][0]
    tpc, mme = duration(engine["TPC"]), duration(engine["MME"])
    print(f"{path.name} {recipe}   unmatched {unmatched + len(pending)}")
    print(f"span {span/1000:.3f} ms   TPC {tpc/1000:.3f}   MME {mme/1000:.3f}   "
          f"overlap {(tpc+mme-duration(busy))/1000:.3f}   idle {(span-duration(busy))/1000:.3f}")
    print(" active ms  alone ms  avg TPCs  op")
    totals = []
    for (kind, op), rows in intervals.items():
        merged = union(rows)
        active = duration(merged)
        other = engine["MME" if kind == "TPC" else "TPC"]
        alone = duration(union(merged + other)) - duration(other)
        # One B/E interval per active TPC. Sum core time before merging simultaneous intervals.
        occupancy = duration(rows) / active if kind == "TPC" and active else None
        totals.append((active, alone, occupancy, op))
    for active, alone, cores, op in sorted(totals, key=lambda item: -item[0])[:limit]:
        count = f"{cores:.2f}" if cores is not None else "-"
        print(f"{active/1000:10.3f} {alone/1000:9.3f} {count:>9}  {op}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--top", type=int, default=15)
    options = parser.parse_args()
    for file in options.files:
        report(file, options.top)
