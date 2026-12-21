# tests/fake_device/ — testing vllm_axelera with no silicon

Test suite for working on the **vLLM** side of the plugin: platform,
scheduler, worker, model runner and the host half of `runtime.py`, with the
Europa device replaced by a fake. Nothing under `vllm_axelera/` is modified or
monkeypatched — the real code runs, the `axelera.runtime` import underneath it
is what changes.

It needs no Axelera card and no Axelera packages: install the venv without them, then run
pytest from the repository root.

```bash
uv venv .venv
uv pip install --torch-backend cpu -r requirements-cpu.txt
# --no-deps: the fake device supplies axelera.runtime, so the device packages are not needed
uv pip install --no-deps -e .

.venv/bin/python -m pytest tests/fake_device -q
.venv/bin/python -m pytest tests/fake_device -k static_batch -s
```

The synthetic artifacts are built automatically on the first run (see below).

## The fake device is a toy language model

`fakes/axelera/runtime/` implements the `Context / device_connect /
load_model_instance / run_graph` seam `AxeleraRuntime` drives. Instead of
returning zeros, it behaves as a deterministic LM:

    next_token = (sum of the token ids the device can see) % vocab_size

"can see" is read off the graph inputs, not assumed: the fake keeps a per-lane KV
cache of token ids (recovered from `inputs_embeds` by inverting the synthetic
embedding table), writes each query at the position `seq_pos` names, and sums
exactly the slots `attn_mask` marks visible. It emits `E[target]` as the hidden
state, and the host's real RMSNorm + tied lm_head sample `target` back out — so
the whole continuation of any prompt is predictable in pure Python
(`conftest.reference_tokens`), and the tests assert exact token ids rather than
"Paris appears somewhere".

Consequences worth knowing:

- A wrong `seq_pos`, a chunk that doesn't thread the KV cache, a lane reading
  another lane's tokens, or a request inheriting the previous one's KV all change
  the ids and fail a test.
- On top of that the fake re-derives the RoPE tables and the causal mask from
  `seq_pos` itself and raises `DeviceContractError` when the host's inputs
  disagree, so host-side input construction is checked against the device
  contract, not just against "did it crash".
- Ragged prompts are left-padded to a common width, and each lane's pad slots are
  masked out of all of its queries.
  The fake stores a non-zero `_PAD_KV` in a pad slot and reads each
  lane's pad width off the mask (then holds `rope_trig` and `inputs_embeds`
  against it), so a lane that attends its own padding, or dates its RoPE from the
  cache slot instead of its own position, fails.


## Synthetic artifacts

`make_artifacts.py` writes the same three files a real build has
(`pipeline.json`, `model.json`, `host_params.npz`) with the shapes
`AxeleraRuntime` declares, ~37 MB each. `conftest.py` builds any that are
missing at session start (they land in `artifacts/`, which is gitignored);
`python make_artifacts.py --force` rebuilds them from scratch.

| artifact | prefill / decode batch | context_len | chunk_len | context buckets |
|---|---|---|---|---|
| `qwen3-0.6b-p1-d1-ctx4096-chunk512` | 1 / 1 | 4096 | 512 | — |
| `qwen3-0.6b-p1-d4-ctx4096-chunk512` | 1 / 4 | 4096 | 512 | — |
| `qwen3-0.6b-p1-d1-ctx4096-nochunk` | 1 / 1 | 4096 | — | — |
| `qwen3-0.6b-p1-d4-ctx4096-chunk512-buckets` | 1 / 4 | 4096 | 512 | 128 … 4096 |
| `qwen3-0.6b-p1-d4-ctx4096-chunk512-decode-buckets` | 1 / 4 | 4096 | 512 | decode only |

`artifact_specs.py` defines them; tests import the specs rather than repeating the names.

They carry the real `repo_id` (`Qwen/Qwen3-0.6B`) and its real vocab size, so the
engine is addressed the normal way (`--model`) and sampled ids stay valid for its
tokenizer. Hidden size is 128 (not 1024) — the model weights are irrelevant here
since the artifact, not PyTorch, is "the model". Only Qwen3's `config.json` and
tokenizer are fetched from HF; no weights are downloaded.

The embedding table is iid normal so that `argmax(E @ RMSNorm(E[t])) == t`, which
is what lets the device steer the host's sampler; `make_artifacts.py` checks that
property with the host's exact arithmetic instead of assuming it.

## What this does not cover

Numerics (the device graph is a toy, not Qwen3), the real `axelera.runtime` ABI,
firmware, sub-device allocation, and anything about performance. The rest of
`tests/` is the on-device suite, which needs a Europa card with the matching runtime and
firmware. `tests/conftest.py` keeps the two suites from being collected into the same run: on
a host with an Axelera device (`/dev/europa-*` or `/dev/metis-*`) and the real runtime,
`pytest tests` runs the on-device tests; anywhere else, these.
