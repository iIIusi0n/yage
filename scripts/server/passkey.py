"""Long-context recall through chat completions: a pass key halfway through a long text.
Usage: passkey.py [port] [filler repetitions]"""
import sys

from client import QUESTION, content, haystack, post, user

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
REPEATS = int(sys.argv[2]) if len(sys.argv) > 2 else 36000


def main():
    body = {"messages": user(haystack(REPEATS) + "\n\n" + QUESTION), "reasoning_effort": "low", "max_tokens": 160}
    result, seconds = post(PORT, body)
    answer, usage = content(result), result["usage"]
    print(f"{usage['prompt_tokens']} prompt tokens, {usage['completion_tokens']} generated, "
          f"{seconds:.1f} s end to end, answer {answer!r}")
    if "31415" not in answer:
        sys.exit("pass key missing from the final answer")


if __name__ == "__main__":
    main()
