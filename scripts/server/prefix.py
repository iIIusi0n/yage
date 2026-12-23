"""Prefix cache check of a running yage server: a long prompt, the same prompt again, the next turn of the
conversation, and two other questions over the same text, with the prompt tokens, cached tokens and time of each.
Every answer must name the pass key, which lies in the part that is resumed.
Usage: prefix.py [port] [filler repetitions]"""
import sys
import time

from client import QUESTION, cached, content, haystack, post, user

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
REPEATS = int(sys.argv[2]) if len(sys.argv) > 2 else 1700


def ask(label, messages):
    result, seconds = post(PORT, {"messages": messages, "reasoning_effort": "low", "max_tokens": 160})
    answer, usage = content(result), result["usage"]
    print(f"{label}: {usage['prompt_tokens']} prompt tokens, {cached(result)} cached, "
          f"{usage['completion_tokens']} generated, {seconds:.2f} s, answer {answer!r}")
    if "31415" not in answer:
        sys.exit(f"{label}: pass key missing from the answer")
    return usage["prompt_tokens"], cached(result), answer


def main():
    text = haystack(REPEATS, stamp=time.time_ns())
    first = user(text + "\n\n" + QUESTION)
    prompt, resumed, answer = ask("new prompt", first)
    if resumed != 0:
        sys.exit("a new prompt resumed from the cache")
    _, resumed, again = ask("same prompt", first)
    if resumed != prompt or again != answer:
        sys.exit("the same prompt was not resumed whole, or answered differently")
    turn = first + [{"role": "assistant", "content": answer}] + user("Say the pass key once more, digits only.")
    _, resumed, _ = ask("next turn", turn)
    if resumed < prompt:
        sys.exit("the next turn did not resume after the first prompt")
    _, resumed, _ = ask("other question", user(text + "\n\nWhich number is the pass key? Reply with that number alone."))
    if prompt > 40000 and resumed == 0:
        sys.exit("another question over the same text resumed nothing")
    # The other question left a snapshot where it parted from the first prompt: a third resumes there.
    total, resumed, _ = ask("third question", user(text + "\n\nWhat number is hidden as the pass key? Digits only."))
    if total - resumed > 128:
        sys.exit("a third question over the same text did not resume where the second parted")


if __name__ == "__main__":
    main()
