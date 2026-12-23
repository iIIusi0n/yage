"""Check that a long prompt shares the device: the rate of an active greedy stream and its longest gap between chunks
while the prompt runs, the prompt's time (the stream is closed when it is done), and that a short prompt sent
after another long one is answered before it.
Usage: interleave.py [port] [prompt tokens]. Run with two or more slots."""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from client import events, open_request, post

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 32768
ACTIVE = {"prompt": "Explain in detail how a bicycle stays upright.", "ignore_eos": True}


def prompt(tokens):
    """A prompt the prefix cache holds none of: no earlier one starts with its first token ids."""
    stamp = time.time_ns()
    return {"prompt": [1000 + stamp % 50000, 1000 + stamp // 50000 % 50000] + [1000] * (tokens - 2), "max_tokens": 1}


def complete(body):
    result, seconds = post(PORT, body, "completions")
    if "choices" not in result:
        sys.exit(f"the server answered {result}")
    return result, seconds


def main():
    alone, seconds = complete({**ACTIVE, "max_tokens": 256})
    reference = alone["choices"][0]["text"]
    print(f"stream alone: {256 / seconds:.1f} tok/s")
    times, pieces, pending = [], [], None
    body = {**ACTIVE, "max_tokens": 200000, "stream": True}
    with ThreadPoolExecutor(max_workers=1) as pool, open_request(PORT, body, "completions") as stream:
        for chunk in events(stream):
            if "error" in chunk:
                sys.exit(f"the stream ended with {chunk['error']}")
            if chunk["choices"][0]["text"]:
                pieces.append(chunk["choices"][0]["text"])
                times.append(time.monotonic())
                if pending is None:
                    pending = pool.submit(complete, prompt(TOKENS))
                elif pending.done():
                    break
        _, prompt_seconds = pending.result()
    text = "".join(pieces)
    if not text.startswith(reference) and not reference.startswith(text):
        sys.exit("the stream's greedy answer changed beside the prompt")
    beside = [t for t in times if t <= times[0] + prompt_seconds]
    gaps = [b - a for a, b in zip(beside, beside[1:])]
    print(f"beside a {TOKENS}-token prompt: {len(gaps) / prompt_seconds:.1f} chunks/s, longest gap "
          f"{max(gaps, default=0) * 1000:.0f} ms; the prompt took {prompt_seconds:.2f} s "
          f"({TOKENS / prompt_seconds:.0f} tok/s)")
    if len(gaps) < 2:
        sys.exit("the stream made no progress while the prompt ran")
    with ThreadPoolExecutor(max_workers=1) as pool:
        start = time.monotonic()
        long = pool.submit(complete, prompt(TOKENS))
        time.sleep(0.5)
        _, short_seconds = complete(prompt(1024))
        answered = time.monotonic() - start
        _, long_seconds = long.result()
    print(f"a 1024-token prompt sent 0.5 s after a {TOKENS}-token one: answered in {short_seconds:.2f} s, "
          f"the long one in {long_seconds:.2f} s")
    if answered >= long_seconds:
        sys.exit("the short prompt waited for the long one")


if __name__ == "__main__":
    main()
