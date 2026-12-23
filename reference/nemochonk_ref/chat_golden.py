"""Golden token ids for the Rust tokenizer (crates/tokenizer): tekken text encodings and v15 chat prompts, as
mistral-common produces them (the library vLLM's `--tokenizer-mode mistral` calls).

    python -m nemochonk_ref.chat_golden --out ~/yage-data/golden/chat.jsonl

Each output line is {"text": ..., "tokens": [...]} or {"chat": <OpenAI body>, "tokens": [...] | "error": "..."}.
"""

import argparse
import json
from pathlib import Path

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

TEXTS = [
    "Hello, world!",
    "The capital of France is",
    "  leading and trailing spaces  ",
    "line one\nline two\r\n\n\ttabbed",
    "Numbers: 1 12 123 1234 12345 1234567 3.14159 -42 1e10",
    "camelCase snake_case SCREAMING_CASE MixedUPPERlower",
    "Ünïcödé — “quotes” ‘single’ … naïve café",
    "日本語のテキストと中文文本 한국어 텍스트",
    "Emoji 🎉🚀👍🏽 and symbols ∑∫√∞ ≤≥",
    "def f(x):\n    return x ** 2  # comment\n\n\nprint(f(3))",
    "[INST] literal special strings </s> <s> [THINK]",
    "a" * 300,
    " " * 17 + "x",
    "\n\n\n\n",
    "url: https://example.com/path?query=1&b=2#frag",
    "",
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                "required": ["city"],
            },
        },
    },
    {"type": "function", "function": {"name": "no_params"}},
]

CHATS = [
    {"messages": [{"role": "user", "content": "Hi"}]},
    {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "low"},
    {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "max"},
    {"messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}]},
    {
        "messages": [
            {"role": "system", "content": "First system."},
            {"role": "system", "content": "Second system."},
            {"role": "user", "content": "Hi"},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Part one"},
            {"role": "user", "content": "Part two"},
            {"role": "user", "content": [{"type": "text", "text": "chunk a"}, {"type": "text", "text": "chunk b"}]},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4", "reasoning": "Simple arithmetic."},
            {"role": "user", "content": "And 3+3?"},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "user", "content": "Thanks"},
        ]
    },
    {
        "messages": [{"role": "user", "content": "Weather in Paris and Lyon?"}],
        "tools": TOOLS,
    },
    {
        "messages": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Weather in Paris and Lyon?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "abc123def",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                    },
                    {
                        "id": "xyz789uvw",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Lyon", "unit": "c"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "xyz789uvw", "content": '{"t": 14}'},
            {"role": "tool", "tool_call_id": "abc123def", "content": '{"t":12}'},
        ],
        "tools": TOOLS,
    },
    {
        "messages": [
            {"role": "user", "content": "Call it"},
            {
                "role": "assistant",
                "content": "Calling.",
                "reasoning": "Need the tool.",
                "tool_calls": [
                    {"id": "id0000001", "type": "function", "function": {"name": "no_params", "arguments": ""}},
                ],
            },
            {"role": "tool", "tool_call_id": "id0000001", "content": "done"},
            {"role": "user", "content": "Now summarise."},
        ],
        "tools": TOOLS,
    },
    {
        "messages": [{"role": "user", "content": "Give JSON"}],
        "response_format": {"type": "json_object"},
    },
    {
        "messages": [{"role": "user", "content": "Give JSON"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object", "properties": {"z": {"type": "number"}, "a": {"type": "string"}}},
            },
        },
    },
    {
        "messages": [
            {"role": "user", "content": "Write a haiku"},
            {"role": "assistant", "content": "Autumn moon   "},
        ],
        "continue_final_message": True,
    },
    {
        "messages": [
            {"role": "user", "content": "Unicode ✓ “quotes”"},
            {"role": "assistant", "content": [{"type": "text", "text": "Answer"}]},
            {"role": "user", "content": "again"},
        ]
    },
    {"messages": [{"role": "assistant", "content": "I start."}, {"role": "user", "content": "ok"}]},
    {"messages": [{"role": "user", "content": ""}]},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "medium"},
]


def chat_tokens(tokenizer: MistralTokenizer, body: dict) -> list[int]:
    kwargs = {k: v for k, v in body.items() if k in ("reasoning_effort", "response_format")}
    request = ChatCompletionRequest.from_openai(
        body["messages"],
        tools=body.get("tools"),
        continue_final_message=body.get("continue_final_message", False),
        **kwargs,
    )
    return tokenizer.encode_chat_completion(request).tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tekken", required=True, help="the checkpoint's tekken.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    tokenizer = MistralTokenizer.from_file(args.tekken)
    inner = tokenizer.instruct_tokenizer.tokenizer
    lines = []
    for text in TEXTS:
        lines.append({"text": text, "tokens": inner.encode(text, bos=False, eos=False)})
    for body in CHATS:
        try:
            lines.append({"chat": body, "tokens": chat_tokens(tokenizer, body)})
        except Exception as e:  # noqa: BLE001 - recorded as the expected outcome
            lines.append({"chat": body, "error": f"{type(e).__name__}: {e}"})
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    print(f"{len(lines)} cases to {out}")


if __name__ == "__main__":
    main()
