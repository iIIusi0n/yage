"""Failure paths of a yage server built with the `failpoints` feature and started with YAGE_FAIL_STEP=1500 (late
enough for both streams below to be generating) and a `--prefix-cache-gb` that holds the cache's snapshots but not
its rows (4.6 with 256 cache pages and the default 6,300 repetitions):
1. the step fails while two streams read a cached text's pages: both end with an error, the server goes on serving
   and still resumes the cached text whole;
2. new prompts fill the cache pages: entries are dropped instead of moved to host memory, and prompts are served.
The server log must show the failed step once, no other failure and no unaccounted cache page.
Usage: failure.py PORT SERVER_LOG [filler repetitions]"""
import sys
import threading
import time

from client import QUESTION, cached, content, events, haystack, open_request, post, user

PORT, LOG = int(sys.argv[1]), sys.argv[2]
REPEATS = int(sys.argv[3]) if len(sys.argv) > 3 else 6300
STAMP = time.time_ns()


def document(i):
    return haystack(REPEATS, stamp=f"{STAMP}-{i}")


def ask(i):
    result, _ = post(PORT, {"messages": user(document(i) + "\n\n" + QUESTION), "reasoning_effort": "low", "max_tokens": 160})
    answer = content(result)
    if "31415" not in answer:
        sys.exit(f"document {i}: no pass key in {answer!r}")
    return result["usage"]["prompt_tokens"], cached(result), answer


def stream(question, ends, index):
    body = {"messages": user(document(0) + "\n\n" + question), "reasoning_effort": "low", "max_tokens": 4000,
            "ignore_eos": True, "stream": True}
    chunks = 0
    with open_request(PORT, body) as response:
        for chunk in events(response):
            if "error" in chunk:
                ends[index] = f"error after {chunks} chunks"
                return
            chunks += 1
    ends[index] = f"finished after {chunks} chunks"


def log(word):
    with open(LOG) as f:
        return sum(word in line for line in f)


def main():
    prompt, resumed, answer = ask(0)
    print(f"document 0: {prompt} prompt tokens, {resumed} cached")
    ends = [None, None]
    stories = ["Write a very long story about the pass key.", "Write a very long poem about the pass key."]
    threads = [threading.Thread(target=stream, args=(q, ends, i)) for i, q in enumerate(stories)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("two streams over document 0:", ends, "- failed steps in the log:", log("step failed"))
    if not all(end.startswith("error") for end in ends) or log("step failed") != 1:
        sys.exit("the failpoint did not end both streams with an error")
    prompt, resumed, again = ask(0)
    print(f"document 0 again: {resumed} of {prompt} prompt tokens cached, same answer {again == answer}")
    if resumed != prompt or again != answer:
        sys.exit("the cached text was not resumed whole after the failed step")

    i = 1
    while log("dropped") < 2:
        if i == 40 or log("moved"):
            sys.exit("no entry was dropped: the host budget takes the rows, or the snapshots alone exceed it")
        prompt, resumed, _ = ask(i)
        print(f"document {i}: {prompt} prompt tokens, {resumed} cached, {log('dropped')} entries dropped", flush=True)
        i += 1
    prompt, resumed, _ = ask(i - 1)
    print(f"document {i - 1} again: {resumed} of {prompt} prompt tokens cached")
    prompt, resumed, _ = ask(0)
    print(f"document 0, dropped since: {resumed} of {prompt} prompt tokens cached")
    time.sleep(3)
    if log("neither free") or log("request failed") or log("step failed") != 1:
        sys.exit("the server log shows unaccounted cache pages or another failure")
    print("the server log shows one failed step, no other failure and no unaccounted cache page")


if __name__ == "__main__":
    main()
