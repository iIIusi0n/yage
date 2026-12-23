"""Concurrent requests against a running yage server: each greedy answer must equal the same request served alone,
and the aggregate decode rate is printed. Usage: batch.py [port] [concurrency] [max_tokens]"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from client import content, post, user

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
MAX = int(sys.argv[3]) if len(sys.argv) > 3 else 256
TOPICS = ["a bicycle stays upright", "tides work", "vaccines train the immune system", "rainbows form",
          "a refrigerator cools", "airplanes fly", "compilers optimize loops", "batteries store energy",
          "volcanoes erupt", "the internet routes packets", "photosynthesis works", "earthquakes happen",
          "GPS finds a position", "bread rises", "glaciers move", "magnets attract iron"]


def ask(i):
    messages = user(f"Explain how {TOPICS[i % len(TOPICS)]}, in a few paragraphs.")
    result, _ = post(PORT, {"messages": messages, "max_tokens": MAX, "ignore_eos": True})
    content(result)
    return result


def rate(label, run):
    start = time.monotonic()
    results = run()
    seconds = time.monotonic() - start
    tokens = sum(r["usage"]["completion_tokens"] for r in results)
    print(f"{label}: {N} requests, {tokens} tokens in {seconds:.1f} s = {tokens / seconds:.1f} tok/s end to end")
    return [r["choices"][0]["message"] for r in results]


def main():
    alone = rate("one after another", lambda: [ask(i) for i in range(N)])
    with ThreadPoolExecutor(max_workers=N) as pool:
        together = rate("together", lambda: list(pool.map(ask, range(N))))
    same = [a == b for a, b in zip(alone, together)]
    print("same answers:", all(same), same)
    for i, (a, b) in enumerate(zip(alone, together)):
        if a != b:
            print(i, repr(str(a)[:200]))
            print(i, repr(str(b)[:200]))
    if not all(same):
        sys.exit("concurrent greedy answers changed")


if __name__ == "__main__":
    main()
