"""Reading SynapseAI profiler traces for the scripts here: the begin/end event pairs of the JSON files in a directory."""
import json
import os


def spans(directory="."):
    """Yields (begin event, end event, engine name, thread name) for every begin/end pair of the traces."""
    events = []
    for name in sorted(n for n in os.listdir(directory) if n.endswith(".json")):
        with open(os.path.join(directory, name)) as f:
            events += json.load(f)["traceEvents"]
    meta = [e for e in events if e.get("ph") == "M"]
    procs = {e["pid"]: e["args"]["name"] for e in meta if e["name"] == "process_name"}
    threads = {(e["pid"], e["tid"]): e["args"]["name"] for e in meta if e["name"] == "thread_name"}
    began = {}
    for e in events:
        key = (e.get("pid"), e.get("tid"), e.get("id"), e.get("name"))
        if e.get("ph") == "B":
            began[key] = e
        elif e.get("ph") == "E" and key in began:
            yield began.pop(key), e, procs.get(e["pid"], ""), threads.get((e["pid"], e["tid"]), str(e["tid"]))
