#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Drive the Europa-backed vLLM server through the OpenAI API.

Start the server first (a separate shell, it holds the device until killed):

    ARTIFACT=qwen3-8b-2048-dbs8-pbs1 scripts/serve.sh

then run this against it:

    python scripts/demo_client.py            # everything
    python scripts/demo_client.py chat stream # just those

Five demos, in order: `models`, `chat`, `stream`, `completion`, `concurrent`.
Nothing here imports vllm or vllm_axelera -- it is an ordinary OpenAI client
talking to an ordinary OpenAI endpoint, which is the point.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

BASE_URL = os.environ.get("AXELERA_BASE_URL", "http://127.0.0.1:8000/v1")
MAX_TOKENS = int(os.environ.get("AXELERA_MAX_TOKENS", "48"))

# Qwen3 is a hybrid-reasoning model and its chat template turns thinking on by
# default, which would spend the whole token budget inside <think>...</think>
# before saying anything. vLLM forwards this to the template.
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}

client = OpenAI(base_url=BASE_URL, api_key="EMPTY")


def _model() -> str:
    """Whatever the server is serving -- `--served-model-name` may rename it."""
    return client.models.list().data[0].id


def demo_models() -> None:
    """What the server says it has. Also the cheapest liveness check."""
    print("== GET /v1/models")
    for m in client.models.list().data:
        print(f"   id={m.id!r} owned_by={m.owned_by!r}")


def demo_chat() -> None:
    """The endpoint you actually want: /v1/chat/completions."""
    print("\n== POST /v1/chat/completions")
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=_model(),
        messages=[
            {"role": "system", "content": "Answer in one short sentence."},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        extra_body=NO_THINKING,
    )
    dt = time.perf_counter() - t0
    usage = resp.usage
    print(f"   {resp.choices[0].message.content.strip()!r}")
    print(
        f"   {usage.prompt_tokens} prompt + {usage.completion_tokens} completion "
        f"tokens in {dt:.2f}s ({usage.completion_tokens / dt:.1f} tok/s), "
        f"finish_reason={resp.choices[0].finish_reason}"
    )


def demo_stream() -> None:
    """Same endpoint, token-by-token. TTFT is the prefill on device."""
    print("\n== POST /v1/chat/completions (stream=True)")
    t0 = time.perf_counter()
    ttft = None
    stream = client.chat.completions.create(
        model=_model(),
        messages=[{"role": "user", "content": "Count from one to five."}],
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        stream=True,
        extra_body=NO_THINKING,
    )
    print("   ", end="", flush=True)
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            ttft = ttft if ttft is not None else time.perf_counter() - t0
            print(delta, end="", flush=True)
    print(f"\n   TTFT {ttft:.2f}s, total {time.perf_counter() - t0:.2f}s")


def demo_completion() -> None:
    """The legacy text endpoint, for clients that speak /v1/completions."""
    print("\n== POST /v1/completions")
    resp = client.completions.create(
        model=_model(),
        prompt="The capital of Japan is",
        max_tokens=8,
        temperature=0.0,
    )
    print(f"   {resp.choices[0].text!r}")


def demo_concurrent() -> None:
    """Two clients at once -- continuous batching over the decode KV-cache rows.

    A decode_batch_size=N artifact holds N rows; each client's request is
    admitted into its own free row and decoded alongside the other one, so a
    request that arrives mid-decode joins immediately rather than waiting for
    the first to finish (this is what tests/test_engine_concurrency.py
    asserts). Both answers come back correct, and if the two windows below
    overlap, that's the two rows actually decoding at once.
    """
    print("\n== two overlapping requests")
    prompts = ["The capital of Italy is", "The capital of Spain is"]
    t0 = time.perf_counter()

    def ask(prompt: str) -> tuple[str, str, float, float]:
        started = time.perf_counter() - t0
        resp = client.completions.create(
            model=_model(), prompt=prompt, max_tokens=16, temperature=0.0
        )
        return prompt, resp.choices[0].text.strip(), started, time.perf_counter() - t0

    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        # Submitted together; both should end up decoding concurrently.
        for prompt, text, sent, done in pool.map(ask, prompts):
            print(f"   [{sent:5.2f}s -> {done:5.2f}s] {prompt!r} -> {text!r}")


DEMOS = {
    "models": demo_models,
    "chat": demo_chat,
    "stream": demo_stream,
    "completion": demo_completion,
    "concurrent": demo_concurrent,
}


def main(argv: list[str]) -> int:
    names = argv or list(DEMOS)
    unknown = [n for n in names if n not in DEMOS]
    if unknown:
        print(f"unknown demo(s) {unknown}; pick from {list(DEMOS)}", file=sys.stderr)
        return 2
    print(f"server: {BASE_URL}")
    for name in names:
        DEMOS[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
