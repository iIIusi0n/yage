"""Measure one OpenAI-compatible server: python3 compare.py BASE_URL MODEL OUT.json

Requests are byte-identical for every server: fixed seeds, temperature 0, ignore_eos, a fixed output length. The prompt
format is llm_speedtest's "general" task (random common words, then an essay request). Every prompt is new to the server,
so prefix caches do not help; cached tokens are recorded to prove it.
  prefill = prompt tokens / time to first token
  decode  = (output tokens - 1) / (last token time - first token time)
  total   = output tokens of all streams / time from the first request to the last token
"""
import http.client, json, random, statistics, sys, threading, time
from urllib.parse import urlparse

WORDS = ("a the and of to in is it that for with as on by from this be are or not we you they can will if all one time "
         "world life work data model token text idea mind story light space future human system simple clear reason "
         "change value truth").split()
ESSAY = ("\nBased on the words above, write a short philosophical essay discussing the meaning of existence, the nature of "
         "consciousness, and humanity's place in the universe. Use clear, coherent sentences.")
LENGTHS = [512 << i for i in range(11)]  # 512 ... 524,288
STREAMS = [1, 2, 4, 8]
REPS, OUTPUT = 3, 256


def body(model, words, seed):
    rng = random.Random(seed)
    text = " ".join(rng.choice(WORDS) for _ in range(words - 60)) + ESSAY
    return json.dumps({"model": model, "messages": [{"role": "system", "content": "You are a helpful assistant."},
                                                    {"role": "user", "content": text}],
                       "temperature": 0, "max_tokens": OUTPUT, "ignore_eos": True, "stream": True,
                       "stream_options": {"include_usage": True}})


def request(url, data):
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=900)
    start = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read(300)!r}")
    first = last = usage = None
    text = []
    for line in resp:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        event = json.loads(line[6:])
        if "error" in event:
            raise RuntimeError(event["error"])
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            piece = (delta.get("reasoning") or delta.get("reasoning_content") or "") + (delta.get("content") or "")
            if piece:
                last = time.perf_counter()
                first = first or last
                text.append(piece)
    conn.close()
    out = usage["completion_tokens"]
    if out != OUTPUT:
        raise RuntimeError(f"{out} output tokens, expected {OUTPUT}")
    return {"prompt": usage["prompt_tokens"], "output": out, "start": start, "first": first, "last": last,
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0), "text": "".join(text)}


def together(url, bodies):
    results, errors = [None] * len(bodies), []
    def run(i):
        try:
            results[i] = request(url, bodies[i])
        except Exception as e:
            errors.append(repr(e))
    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(bodies))]
    for t in threads: t.start()
    for t in threads: t.join()
    if errors:
        raise RuntimeError(errors)
    return results


def main():
    url, model, path = urlparse(sys.argv[1]), sys.argv[2], sys.argv[3]
    report = {"server": model, "output_tokens": OUTPUT, "single": [], "streams": []}
    for warm in range(2):
        request(url, body(model, 1024, f"warm-{warm}"))
    for words in LENGTHS:
        reps = 2 if words == LENGTHS[-1] else REPS
        for rep in range(reps):
            r = request(url, body(model, words, f"single-{words}-{rep}"))
            report["single"].append({"words": words, "rep": rep, "prompt": r["prompt"], "cached": r["cached"],
                                     "ttft_s": r["first"] - r["start"], "prefill": r["prompt"] / (r["first"] - r["start"]),
                                     "decode": (r["output"] - 1) / (r["last"] - r["first"]), "text": r["text"]})
        rows = report["single"][-reps:]
        print(f"{words:7} words {rows[0]['prompt']:7} tokens  prefill {statistics.median(x['prefill'] for x in rows):8.0f}"
              f"  decode {statistics.median(x['decode'] for x in rows):6.1f}  cached {max(x['cached'] for x in rows)}", flush=True)
    for n in STREAMS:
        for rep in range(REPS):
            rs = together(url, [body(model, 1024, f"streams-{n}-{rep}-{i}") for i in range(n)])
            wall = max(r["last"] for r in rs) - min(r["start"] for r in rs)
            report["streams"].append({"streams": n, "rep": rep, "total": sum(r["output"] for r in rs) / wall,
                                      "cached": max(r["cached"] for r in rs)})
        print(f"{n} streams  total {statistics.median(x['total'] for x in report['streams'][-REPS:]):6.1f} tok/s", flush=True)
    json.dump(report, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
