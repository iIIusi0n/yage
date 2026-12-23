"""Mixed load on a running yage server for a while: new long prompts, further turns and other questions over
earlier ones, short prompts, streams closed midway and requests dropped during their prompt, from several clients
at once. Every completed answer over a long prompt must name that prompt's pass key. At the end the server must be
idle and healthy; with its log given, the log must show no failed step or request and no unaccounted cache page.
Usage: soak.py [port] [minutes] [clients] [filler repetitions] [server log]"""
import random
import socket
import sys
import threading
import time

from client import QUESTION, content, encode, haystack, post, user

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
MINUTES = float(sys.argv[2]) if len(sys.argv) > 2 else 10
CLIENTS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
REPEATS = int(sys.argv[4]) if len(sys.argv) > 4 else 1700
LOG = sys.argv[5] if len(sys.argv) > 5 else None
QUESTIONS = [QUESTION, "Which number is the pass key? Digits only.", "Tell me the pass key, digits only.",
             "State the hidden pass key and nothing else."]
KINDS = ["new", "turn", "question", "question", "short", "leave stream", "leave prompt"]
lock = threading.Lock()
documents, counts, failures = [], {}, []


def ask(messages, **extra):
    return post(PORT, {"messages": messages, "reasoning_effort": "low", "max_tokens": 160, **extra})[0]


def document(rng):
    key = str(rng.randrange(10000, 99999))
    size = rng.choice([REPEATS // 8, REPEATS, REPEATS, REPEATS * 2])
    return haystack(size, key, rng.randrange(size), time.time_ns()), key


def check(kind, result, key):
    answer = content(result)
    if key not in answer:
        failures.append(f"{kind}: no pass key {key} in {answer!r}")


def drop(messages, after, stream):
    """Sends a request and closes the connection after `after` seconds without reading to the end."""
    data = encode({"messages": messages, "reasoning_effort": "low", "max_tokens": 2000, "stream": stream})
    with socket.create_connection(("127.0.0.1", PORT)) as s:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                  + f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
        s.settimeout(after)
        try:
            deadline = time.monotonic() + after
            while time.monotonic() < deadline and s.recv(65536):
                pass
        except TimeoutError:
            pass


def request(rng):
    """One request of a random kind; returns the kind."""
    with lock:
        known = rng.choice(documents) if documents else None
    kind = rng.choice(KINDS)
    if known is None or kind == "new":
        text, key = document(rng)
        check("new", ask(user(text + "\n\n" + QUESTION)), key)
        with lock:
            documents.append((text, key))
            del documents[:-12]
        return "new"
    text, key = known
    if kind == "short":
        content(ask(user("Name three colors."), max_tokens=rng.randrange(20, 200)))
    elif kind == "turn":
        turn = [{"role": "assistant", "content": key}] + user("Say it once more.")
        check(kind, ask(user(text + "\n\n" + QUESTION) + turn), key)
    elif kind == "question":
        check(kind, ask(user(text + "\n\n" + rng.choice(QUESTIONS))), key)
    elif kind == "leave stream":
        drop(user(text + "\n\nWrite a long story about the pass key."), 1.5, True)
    else:
        drop(user(document(rng)[0] + "\n\n" + QUESTION), rng.uniform(0.3, 3.0), False)
    return kind


def client(seed, until):
    rng = random.Random(seed)
    while time.monotonic() < until and len(failures) < 20:
        try:
            kind = request(rng)
        except (Exception, SystemExit) as e:
            failures.append(f"client {seed}: {e!r}")
            time.sleep(1)
            continue
        with lock:
            counts[kind] = counts.get(kind, 0) + 1


def main():
    until = time.monotonic() + 60 * MINUTES
    threads = [threading.Thread(target=client, args=(seed, until)) for seed in range(CLIENTS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("requests:", ", ".join(f"{count} {kind}" for kind, count in sorted(counts.items())))
    time.sleep(5)
    check("after the load", ask(user("The pass key is 31415. What is the pass key?")), "31415")
    if LOG:
        with open(LOG) as f:
            lines = f.read().splitlines()
        failures.extend(line for line in lines if any(w in line for w in ("failed", "neither free", "no cache pages")))
        print(f"server log: {sum('withdrawn' in line for line in lines)} requests withdrawn during their prompt, "
              f"{sum('moved' in line for line in lines)} entries moved to host memory, "
              f"{sum('dropped' in line for line in lines)} dropped")
    if failures:
        sys.exit("\n".join(failures[:20]))
    print("every answer named its pass key; the server is healthy")


if __name__ == "__main__":
    main()
