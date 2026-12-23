"""What the server test scripts share: requests to a yage server on this host and the pass-key text."""
import json
import time
import urllib.error
import urllib.request

FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
QUESTION = "What is the pass key? Answer with the number only."


def encode(body):
    return json.dumps({"model": "x", "temperature": 0, **body}).encode()


def open_request(port, body, path="chat/completions"):
    """Sends a request and returns the open response, for reading a stream."""
    url = f"http://127.0.0.1:{port}/v1/{path}"
    request = urllib.request.Request(url, encode(body), {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=3600)


def post(port, body, path="chat/completions"):
    """The JSON answer (the error body when the server refuses the request) and the seconds it took."""
    start = time.monotonic()
    try:
        with open_request(port, body, path) as response:
            result = json.load(response)
    except urllib.error.HTTPError as e:
        result = json.load(e)
    return result, time.monotonic() - start


def user(content):
    return [{"role": "user", "content": content}]


def content(result):
    """A chat answer's text. Exits with the server's error when it sent one."""
    if "choices" not in result:
        raise SystemExit(f"the server answered {result}")
    return result["choices"][0]["message"]["content"] or ""


def cached(result):
    return result["usage"]["prompt_tokens_details"]["cached_tokens"]


def events(response):
    """The chunks of a streamed answer."""
    for line in response:
        if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
            yield json.loads(line[5:])


def haystack(repeats, key="31415", at=None, stamp=None):
    """`repeats` filler sentences with a pass key among them, halfway unless `at` places it. With a stamp it is a
    text the prefix cache holds nothing of."""
    at = repeats // 2 if at is None else at
    run = "" if stamp is None else f"Run {stamp}. "
    return (f"{run}There is a pass key hidden in a lot of irrelevant text. Find it and remember it.\n\n" + FILLER * at
            + f"The pass key is {key}. Remember it. {key} is the pass key. " + FILLER * (repeats - at))
