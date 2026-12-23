"""Image test of a running yage server: a greedy chat answer about an image file (sent as a base64 data URL), the
same question with the image after the text, the refusal of a remote URL, and the prefix cache over a prompt of
the image and a long text: other questions resume after both.
Usage: image.py PORT IMAGE [question]"""
import base64
import mimetypes
import sys
import time

from client import cached, content, post, user

PORT, IMAGE = int(sys.argv[1]), sys.argv[2]
QUESTION = sys.argv[3] if len(sys.argv) > 3 else "Describe this image in one sentence."


def ask(parts):
    return post(PORT, {"messages": user(parts), "max_tokens": 200, "reasoning_effort": "low"})


def text(words):
    return {"type": "text", "text": words}


def main():
    with open(IMAGE, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    kind = mimetypes.guess_type(IMAGE)[0] or "image/png"
    image = {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{data}"}}
    answers = []
    for label, parts in [("image first", [image, text(QUESTION)]), ("text first", [text(QUESTION), image])]:
        result, seconds = ask(parts)
        answers.append(content(result))
        print(label, result["choices"][0]["finish_reason"], result["usage"], f"{seconds:.2f}s")
        print("  content:", repr(answers[-1]))
    # mistral-common moves a trailing image in front of the text, so both orders are one prompt.
    print("same answer for both orders:", answers[0] == answers[1])
    refused, _ = ask([{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}, text(QUESTION)])
    print("remote URL refused:", refused.get("code") == 400, "-", refused.get("message"))
    if answers[0] != answers[1] or refused.get("code") != 400:
        sys.exit("the two orders differ or a remote URL was accepted")

    # A long text after the image: the second question parts from the first after the text and leaves a snapshot
    # there, which the third resumes with the image's rows.
    notes = f"Notes {time.time_ns()}. " + "The grass is green. The sky is blue. The sun is yellow. " * 300

    def over_notes(label, question):
        result, seconds = ask([image, text(notes + question)])
        answer, usage = content(result), result["usage"]
        print(f"{label}: {usage['prompt_tokens']} prompt tokens, {cached(result)} cached, {seconds:.2f}s")
        return usage["prompt_tokens"], cached(result), answer

    total, new, first = over_notes("image and notes", "What does the image show? One sentence.")
    _, _, again = over_notes("the same again", "What does the image show? One sentence.")
    _, second, _ = over_notes("second question", "Which colors are in the image? One sentence.")
    _, third, _ = over_notes("third question", "Is the image a photograph? One sentence.")
    print("same answer when resumed whole:", first == again)
    if new != 0 or first != again or second != 0 or total - third > 128:
        sys.exit("the prefix cache did not resume the image prompt as expected")


if __name__ == "__main__":
    main()
