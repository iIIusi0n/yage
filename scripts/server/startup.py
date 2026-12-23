"""Start a fresh release server and gate readiness and uncached retrieval through 1M tokens.
Run from the repository root on an idle Gaudi2 with python3 scripts/server/startup.py MODEL_DIR.
"""
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from client import QUESTION, cached, content, haystack, post, user


def check(server, port, started):
    while server.poll() is None and time.monotonic() - started < 600:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1):
                break
        except OSError:
            time.sleep(0.1)
    else:
        raise SystemExit(f"startup failed or timed out (exit status {server.poll()})")
    elapsed = time.monotonic() - started
    print(f"Ready in {elapsed:.2f} s", flush=True)
    if elapsed >= 600:
        raise SystemExit("startup exceeded 600 seconds")

    for repeats, minimum, key in [(1365, 32768, "63091"), (10923, 262144, "55172"), (43681, 1048000, "31415")]:
        prompt = haystack(repeats, key=key, stamp=repeats) + "\n\n" + QUESTION
        body = {"messages": user(prompt), "reasoning_effort": "low", "max_tokens": 128}
        result, seconds = post(port, body)
        answer = content(result).strip()
        tokens = result["usage"]["prompt_tokens"]
        print(f"{tokens} tokens in {seconds:.2f} s, answer {answer!r}", flush=True)
        if tokens < minimum or cached(result) or answer != key:
            raise SystemExit(f"failed uncached retrieval at {minimum} tokens, expected {key}")


def main(model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as cache:
        command = ["target/release/yage", "--model", model, "--host", "127.0.0.1", "--port", str(port)]
        started = time.monotonic()
        with subprocess.Popen(command, env=dict(os.environ, XDG_CACHE_HOME=cache)) as server:
            try:
                check(server, port, started)
            finally:
                server.terminate()
        if any(Path(cache).rglob("*.recipe")):
            raise SystemExit("server persisted compiled recipes")


if __name__ == "__main__":
    main(sys.argv[1])
