# vllm-axelera

Out-of-tree vLLM backend for Axelera Europa AI accelerators.

## Disclaimer

This is an **experimental release** for initial evaluation. Stay tuned for a beta release that will follow in early 2027, with
additional performance improvements and model support. As a sneak-peek, the following features are currently in development
and will become available in future releases:

- vLLM paged attention
- Prefix caching
- Multi-device tensor parallelism
- Multi-node routing

## Installation

Requirements: Linux on x86_64 with glibc 2.39 or newer (for example Ubuntu 24.04), which the
pinned vLLM CPU wheel in `requirements-cpu.txt` needs, and an Axelera Europa card.

### Set up the Axelera card

Fit the card and install its kernel driver as described in the
[Voyager SDK](https://github.com/axelera-ai-hub/voyager-sdk) documentation.
The runtime and firmware themselves come from `requirements-device.txt` below.

### Install the Python venv

```bash
uv venv .venv
source .venv/bin/activate
```

The commands below assume the venv is active; activate it again in each new shell.

The following install a venv with which you can launch the vllm server.

```bash
uv pip install --torch-backend cpu -r requirements-cpu.txt
uv pip install -r requirements-device.txt
# with requirements-cpu.txt again: vLLM's CPU wheel depends on triton-cpu by URL, which uv
# accepts only while vLLM itself is a URL requirement of the same command
uv pip install --torch-backend cpu -r requirements-cpu.txt -e .
```

`requirements-device.txt` installs the runtime and firmware from Axelera's package index.

You can optionally install the packages needed to run the client chat apps (`-e` keeps the
package installed from this checkout, where `artifacts/` lives):

```bash
uv pip install --torch-backend cpu -r requirements-cpu.txt -e ".[client]"
```

Verify -- must print `AxeleraPlatform`:

```bash
python -c 'from vllm.platforms import current_platform; print(type(current_platform))'
```

## Quickstart: serve Qwen3-8B

Download the prebuilt build into `artifacts/`, then start the OpenAI-compatible server on it:

```bash
vllm-axelera-artifacts pull qwen3-8b-4k-dbs8
ARTIFACT=qwen3-8b-4k-dbs8 scripts/serve.sh
```

The server listens on `http://localhost:8000` and serves `Qwen/Qwen3-8B` (the `repo_id` in the
build's `pipeline.json`) at the build's context length (2048) and decode batch (8). In a second
shell, with the venv activated, talk to it (needs the client packages, see above):

```bash
python scripts/chat.py
```

## Prebuilt artifacts

Pre-compiled artifacts ready to be deployed are published by Axelera and listed in
[the following artifact index](https://media.axelera.ai/artifacts/vllm/models/index.json), which the command below reads.

Query the list of available artifacts with the following command:

```bash
vllm-axelera-artifacts list
```

To download a specific artifact to your machine's local artifact directory, use the following command:

```bash
vllm-axelera-artifacts pull qwen3-8b-2048-dbs8
```

A build is distributed under the license of the model it was compiled from. Builds that come
with a `license.txt` show it with the following command, before or after pulling:

```bash
vllm-axelera-artifacts license qwen3-8b-2048-dbs8
```

A build's name gives the shape it was compiled for. `qwen3-8b-2048-dbs8` is Qwen3-8B with a
context of up to 2048 tokens, a decode batch of 8 (`dbs8`: up to 8 sequences decode together) and
a prefill batch of 1 (`pbs1`: prompts are ingested one at a time - default). A `-buckets` suffix marks a
build compiled with context buckets, which run faster on sequences shorter than the full context.

### Performance

`vllm-axelera-artifacts list` shows each build's measured output throughput (TOK/S), time to first
token (TTFT) and time per output token (TPOT); `vllm-axelera-artifacts info <name>` shows the full
record. The numbers are measured with vLLM
0.34 on one Europa card (8 cores) with `vllm bench serve`: random prompts of 1024 input / 256
output tokens, 32 prompts at concurrency 8, `--ignore-eos`, greedy decoding (`SAMPLING=greedy`,
see [Sampling settings](#sampling-settings)). Output tok/s is the total over the 8 concurrent
requests; per-user decode speed is 1000 / TPOT. A model's own sampling defaults are slower: see
below.

To reproduce a build's numbers, serve it with greedy sampling and run the benchmark against it,
with `--model` set to the build's MODEL column (Domyn-Edge also needs `--trust-remote-code` on the
server: `ARTIFACT=<build> scripts/serve.sh --trust-remote-code`):

```bash
SAMPLING=greedy ARTIFACT=qwen3-8b-2048-dbs8 scripts/serve.sh
vllm bench serve --backend vllm --base-url http://localhost:8000 \
  --model Qwen/Qwen3-8B --trust-remote-code --dataset-name random \
  --random-input-len 1024 --random-output-len 256 --num-prompts 32 --max-concurrency 8 \
  --ignore-eos
```

### Sampling settings

The device returns logits and the next token is sampled on the host, once per decode step for
the whole batch. Greedy decoding (temperature 0) is the cheapest; top-k/top-p sampling adds host
time to every step.

Without a request's own sampling parameters, vLLM uses the model's `generation_config.json`,
which for most chat models sets temperature, top-k and top-p. To change that:

- **For the whole server:** `SAMPLING=greedy ARTIFACT=qwen3-8b-2048-dbs8 scripts/serve.sh` makes temperature 0
  the default.
  For any other defaults, pass vLLM's own option:
  `ARTIFACT=qwen3-8b-2048-dbs8 scripts/serve.sh --override-generation-config '{"temperature": 0.7, "top_p": 0.9}'`.
- **Per request:** set `temperature`, `top_p` and `top_k` in the request; they take precedence
  over the server's defaults. `top_k` is not part of the OpenAI API, but vLLM accepts it in the
  request body (with the `openai` client: `extra_body={"top_k": 20}`).

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen/Qwen3-8B",
  "messages": [{"role": "user", "content": "Hello"}],
  "temperature": 0.6, "top_p": 0.95, "top_k": 20
}'
```

A request that sets only `top_p`/`top_k` on a `SAMPLING=greedy` server stays greedy: it inherits
temperature 0, at which vLLM ignores `top_p`/`top_k`.

With vLLM >= 0.34, top-k/top-p runs as a Triton kernel on the CPU, with nothing to configure:
the plugin pins Triton to the CPU (`TRITON_DEFAULT_BACKEND=cpu`; on a host with an NVIDIA driver
Triton would otherwise pick the GPU and fail) and compiles the kernels when the engine starts,
about 7 s the first time, then cached in `~/.triton/cache`.

## Serving over the OpenAI API

`scripts/serve.sh` starts vLLM's OpenAI-compatible server on the device (matched
runtime/firmware from the wheels, no container). It is configured through environment
variables; any arguments are passed on to vLLM's server:

| Variable | Default | Meaning |
|---|---|---|
| `ARTIFACT` | – | Build to serve: a name under the artifact root, or a path. The model, context length and batch sizes come from its `pipeline.json`. |
| `MODEL` | the `ARTIFACT`'s `repo_id` | Hugging Face repo id to serve. Without `ARTIFACT`, required: the plugin serves that model's widest build under the artifact root. |
| `CONTEXT_LEN`, `CHUNK_LEN` | unset | Without `ARTIFACT`: narrow which of the model's builds to pick (minimum context, exact prefill chunk). |
| `DEVICE_FILTER` | all devices | Which devices the engine may use (see below). |
| `PORT` | `8000` | Port to listen on. |
| `THINKING` | `off` | `on` leaves Qwen3's thinking mode on by default. |
| `SAMPLING` | `model` | `greedy` makes temperature 0 the default for requests that set none (see [Sampling settings](#sampling-settings)). |
| `AXELERA_PYTHON` | `.venv/bin/python` | Interpreter to run vLLM with. |

```bash
ARTIFACT=qwen3-8b-2048-dbs8 PORT=8001 scripts/serve.sh
MODEL=Qwen/Qwen3-8B scripts/serve.sh                      # widest Qwen3-8B build under artifacts/
```

### Choosing the artifact

Under the hood, `ARTIFACT` becomes `--additional-config '{"artifact_dir": ...}'`, which runs that
build and nothing else. Without it, the plugin looks through every build under `artifacts/` (or
`$AXELERA_ARTIFACT_ROOT`) whose `repo_id` matches the served model and picks the widest one: the
longest context, then the widest batch. `context_len`, `batch` and `chunk_len` in
`additional_config` narrow that choice.

### Choosing devices

The engine drives the first device the runtime lists (with `--data-parallel-size N`, rank *i*
drives the *i*-th). On a host with other cards too, `DEVICE_FILTER` (`additional_config["device_filter"]`)
says which ones it may use: comma-separated device names or shell-style patterns, as the runtime
names them (`europa-0-16-0`, `europa-0-16-1`). The ranks then index the matching devices:

```bash
DEVICE_FILTER='europa-*' ARTIFACT=qwen3-8b-2048-dbs8 scripts/serve.sh
```

## Client demos

With a server running, `scripts/demo_client.py` walks through the API (chat, streaming, ...):

```bash
python scripts/demo_client.py            # all five demos
python scripts/demo_client.py chat stream
```

`scripts/chat.py` is an interactive, streaming multi-turn chat in the terminal (history,
`/reset`, `/think on|off`, `/system <text>`, per-turn TTFT):

```bash
python scripts/chat.py
```

Both talk to `http://localhost:8000` and use whichever model the server lists.
