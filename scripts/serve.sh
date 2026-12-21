#!/usr/bin/env bash
# Start the vLLM OpenAI-compatible API server on the Europa AIPU, on the host.
# The runtime .so and firmware come from the axelera-runtime / axelera-firmware wheels.
#
# Usage:
#   ARTIFACT=qwen3-8b-2048-dbs8-pbs1 scripts/serve.sh  # one build (a name under the
#                                                      # artifact root, or a path); the
#                                                      # model comes from its pipeline.json
#   MODEL=Qwen/Qwen3-8B scripts/serve.sh               # the widest build of that model
#                                                      # under the artifact root
#
# Either one is required; the rest combine with it (shown with ARTIFACT=... elided):
#   DEVICE_FILTER='europa-*' scripts/serve.sh          # only use the matching devices
#   AXELERA_PYTHON=/path/to/venv/bin/python scripts/serve.sh
#   PORT=8001 scripts/serve.sh
#   SAMPLING=greedy scripts/serve.sh                   # greedy unless a request sets temperature
#   scripts/serve.sh --max-num-seqs 1                  # extra args go to `vllm serve`
#
# Then, in another shell:
#   scripts/demo_client.py
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"          # this checkout
PYTHON="${AXELERA_PYTHON:-$PKG/.venv/bin/python}"   # the package venv (README), else override
[[ -x "$PYTHON" ]] || PYTHON=python3

ARTIFACT="${ARTIFACT:-}"
DEVICE_FILTER="${DEVICE_FILTER:-}"
ARTIFACT_ROOT="${AXELERA_ARTIFACT_ROOT:-$PKG/artifacts}"
ARTIFACT_DIR=""
if [[ -n "$ARTIFACT" ]]; then
    # A bare name is looked up under the artifact root, where vllm-axelera-artifacts pull puts it.
    [[ -d "$ARTIFACT" ]] || ARTIFACT="$ARTIFACT_ROOT/$ARTIFACT"
    [[ -f "$ARTIFACT/pipeline.json" ]] || {
        echo "error: no pipeline.json in $ARTIFACT (pull it with vllm-axelera-artifacts pull)" >&2
        exit 1
    }
    ARTIFACT_DIR="$(cd "$ARTIFACT" && pwd)"
    MODEL="${MODEL:-$("$PYTHON" -c 'import json, sys
print(json.load(open(sys.argv[1] + "/pipeline.json"))["repo_id"])' "$ARTIFACT_DIR")}"
fi
# No default model: which one to serve depends on the builds on hand, so say it.
if [[ -z "${MODEL:-}" ]]; then
    echo "error: set ARTIFACT=<build> (vllm-axelera-artifacts list shows them) or" \
         "MODEL=<Hugging Face repo id> to serve that model's widest build" >&2
    exit 1
fi
PORT="${PORT:-8000}"
# Without ARTIFACT, the plugin picks the build of MODEL under the artifact root with the
# longest context, then the widest batch (see artifact.py::_select). CONTEXT_LEN (minimum
# context) and CHUNK_LEN (exact prefill chunk; 0 = unchunked) narrow that choice when set.
# With ARTIFACT, the build's own pipeline.json decides and neither applies.
CONTEXT_LEN="${CONTEXT_LEN:-}"
CHUNK_LEN="${CHUNK_LEN:-}"
# Qwen3's chat template turns thinking on by default, which spends ~100 tokens --
# most of a turn at this device's throughput -- before answering. Default it off
# server-side so *generic* clients (llm, aichat, curl) get a usable latency
# without knowing about it; request-level chat_template_kwargs still win, so a
# client can opt back in (scripts/chat.py --think). THINKING=on to leave the
# model's own default alone.
THINKING="${THINKING:-off}"
# Sampling runs on the host, once per decode step for the whole batch. The
# model's own defaults (generation_config.json: Qwen3 samples at temperature 0.6
# with top-k 20 / top-p 0.95) cost ~4 ms a step for a batch of 8 with vLLM >= 0.34's
# Triton top-k/top-p, ~20 ms with the torch fallback; greedy costs under 1 ms.
# SAMPLING=greedy makes temperature 0 the server's default; a request that sets
# its own temperature still samples. One that sets only top_p/top_k inherits
# temperature 0, at which vLLM ignores them, so it is greedy.
SAMPLING="${SAMPLING:-model}"
case "$SAMPLING" in
    model | greedy) ;;
    *) echo "error: SAMPLING must be 'model' or 'greedy', not '$SAMPLING'" >&2; exit 1 ;;
esac

# Do NOT set HF_HUB_OFFLINE: it makes vLLM rewrite --model to a local snapshot
# path, and artifact.py matches on the repo id, so resolution would fail.
unset HF_HUB_OFFLINE
# stdlib distutils is gone in py3.12; vllm imports setuptools, which then fails.
unset SETUPTOOLS_USE_DISTUTILS

# Which runtime/firmware pair this run is actually on. Also catches a broken install early: a CDLL
# failure inside _search_library degrades to a lazy stub instead of raising here.
"$PYTHON" -c 'import axelera.runtime.axruntime as a, axelera.runtime.axddr as d
print("libaxruntime:", a.LIBRARY_PATH); print("stage0:    ", d.stage0_path())' || exit 1

EXTRA=()
[[ "$THINKING" == "off" ]] && EXTRA+=(--default-chat-template-kwargs '{"enable_thinking": false}')
[[ "$SAMPLING" == "greedy" ]] && EXTRA+=(--override-generation-config '{"temperature": 0}')

CONFIG=()
if [[ -n "$ARTIFACT_DIR" ]]; then
    CONFIG+=("\"artifact_dir\": \"$ARTIFACT_DIR\"")
else
    [[ -n "$CONTEXT_LEN" ]] && CONFIG+=("\"context_len\": $CONTEXT_LEN")
    [[ -n "$CHUNK_LEN" ]] && CONFIG+=("\"chunk_len\": $CHUNK_LEN")
fi
[[ -n "$DEVICE_FILTER" ]] && CONFIG+=("\"device_filter\": \"$DEVICE_FILTER\"")
ADDITIONAL_CONFIG="{$(IFS=,; echo "${CONFIG[*]:-}")}"

cd "$PKG"
echo "serving $MODEL on http://127.0.0.1:$PORT (artifact: ${ARTIFACT_DIR:-best match under $ARTIFACT_ROOT}," \
     "thinking $THINKING, sampling $SAMPLING)" >&2
exec "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --port "$PORT" \
    --enforce-eager \
    --additional-config "$ADDITIONAL_CONFIG" \
    "${EXTRA[@]}" \
    "$@"
