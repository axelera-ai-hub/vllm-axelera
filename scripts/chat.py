#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""An interactive terminal chat against the Europa-backed vLLM server.

`vllm chat` already does multi-turn streaming, but it cannot pass
`chat_template_kwargs`, so Qwen3 thinks out loud on every turn -- ~100 tokens to
answer "what is the capital of France", most of the wait for a short answer. This is the same REPL with thinking off by default (`/think on` to
get it back), plus history and per-turn TTFT/TPS.

    ARTIFACT=qwen3-8b-2048-dbs8-pbs1 scripts/serve.sh   # other shell
    python scripts/chat.py

Commands: /reset (drop history), /think on|off, /system <text>, /exit.
Ctrl-C interrupts the answer being streamed, Ctrl-D exits.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from openai import OpenAI
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory, History, InMemoryHistory

HISTORY = (
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    / "vllm-axelera"
    / "chat_history"
)


def _history() -> History:
    """Persistent input history, or in-memory if the cache dir is unusable.

    `~/.cache` can be unwritable, e.g. a dangling symlink inside a container, and
    then mkdir fails. Losing scrollback history is a far better outcome than
    refusing to start a chat over it.
    """
    try:
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        return FileHistory(str(HISTORY))
    except OSError as e:
        print(f"(no persistent history: {e})")
        return InMemoryHistory()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="interactive chat against the Europa vLLM server")
    p.add_argument(
        "--base-url", default=os.environ.get("AXELERA_BASE_URL", "http://127.0.0.1:8000/v1")
    )
    p.add_argument("--model", default=None, help="default: whatever the server lists first")
    p.add_argument("--system", default=None, help="system prompt")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument(
        "--think",
        action="store_true",
        help="leave Qwen3's thinking mode on (off by default -- it is slow here)",
    )
    return p.parse_args()


def _stream_turn(client: OpenAI, model: str, messages: list[dict], args, think: bool) -> str:
    """Stream one assistant turn to the terminal; return its text.

    A KeyboardInterrupt mid-stream abandons the rest of the answer and returns
    what arrived, so the turn still lands in history and the conversation stays
    coherent. The server drops the request when the stream closes.
    """
    t0 = time.perf_counter()
    ttft: float | None = None
    parts: list[str] = []
    # Always explicit, never "omit and inherit": serve.sh sets a server-side
    # default of enable_thinking=false, so omitting would make `/think on` a
    # no-op. Request-level kwargs take precedence over the server's default.
    extra = {"chat_template_kwargs": {"enable_thinking": think}}
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        stream=True,
        extra_body=extra,
    )
    try:
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                ttft = time.perf_counter() - t0 if ttft is None else ttft
                parts.append(delta)
                print(delta, end="", flush=True)
    except KeyboardInterrupt:
        stream.close()
        print("\n[interrupted]", end="")
    text = "".join(parts)
    dt = time.perf_counter() - t0
    # Token count is the client's rough view (no usage block on a stream).
    print(f"\n  \033[2m({ttft or dt:.2f}s to first token, {dt:.2f}s total)\033[0m")
    return text


def main() -> int:
    args = _parse_args()
    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    model = args.model or client.models.list().data[0].id
    think = args.think

    messages: list[dict] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    print(f"{model} @ {args.base_url}  (thinking {'on' if think else 'off'})")
    print("/reset  /think on|off  /system <text>  /exit   (Ctrl-D to quit)")

    session: PromptSession[str] = PromptSession(history=_history())

    while True:
        try:
            line = session.prompt("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue

        if line.startswith("/"):
            cmd, _, rest = line[1:].partition(" ")
            if cmd in ("exit", "quit"):
                return 0
            if cmd == "reset":
                # Keep the system prompt; that is the setup, not the conversation.
                messages = [m for m in messages if m["role"] == "system"]
                print("history cleared")
            elif cmd == "think":
                think = rest.strip() != "off"
                print(f"thinking {'on' if think else 'off'}")
            elif cmd == "system":
                messages = [m for m in messages if m["role"] != "system"]
                if rest.strip():
                    messages.insert(0, {"role": "system", "content": rest.strip()})
                print(f"system prompt {'set' if rest.strip() else 'cleared'}")
            else:
                print(f"unknown command {line!r}")
            continue

        messages.append({"role": "user", "content": line})
        print("\nbot> ", end="", flush=True)
        reply = _stream_turn(client, model, messages, args, think)
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    raise SystemExit(main())
