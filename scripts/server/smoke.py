"""Smoke test of a running yage server: a greedy and a sampled chat answer with reasoning, greedy repeatability and
streaming. Usage: smoke.py [port]"""
import sys

from client import content, open_request, post, user

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
ASK = user("Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation.")


def main():
    for label, extra in [("greedy", {}), ("sampled", {"temperature": 0.7, "top_p": 0.95, "seed": 7})]:
        result, seconds = post(PORT, {"messages": ASK, "max_tokens": 300, **extra})
        text = content(result)
        message, usage = result["choices"][0]["message"], result["usage"]
        print(label, result["choices"][0]["finish_reason"], usage, f"{seconds:.2f}s",
              f"{usage['completion_tokens'] / seconds:.1f} tok/s end to end")
        print("  reasoning:", repr((message.get("reasoning_content") or message.get("reasoning") or "")[:150]))
        print("  content:", repr(text[:200]))
    first, second = [post(PORT, {"messages": ASK, "max_tokens": 120})[0]["choices"][0]["message"] for _ in range(2)]
    print("greedy repeatable:", first == second)
    with open_request(PORT, {"messages": ASK, "max_tokens": 60, "stream": True}) as response:
        lines = [line.strip() for line in response if line.startswith(b"data:")]
    print("stream chunks:", len(lines), lines[-1][:40])
    if first != second or lines[-1] != b"data: [DONE]":
        sys.exit("the greedy answer changed or the stream did not end with [DONE]")


if __name__ == "__main__":
    main()
