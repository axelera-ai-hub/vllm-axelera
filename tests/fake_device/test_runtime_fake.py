"""Tests AxeleraRuntime against the fake device, useful for exercising
tests when silicon is not available.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from artifact_specs import BUCKETS as BUCKETS_SPEC
from artifact_specs import D1 as D1_SPEC
from artifact_specs import D4 as D4_SPEC
from artifact_specs import DECODE_BUCKETS as DECODE_BUCKETS_SPEC
from artifact_specs import NOCHUNK as NOCHUNK_SPEC
from conftest import artifact_path, reference_tokens

from vllm_axelera.host_functions import make_prefill_mask
from vllm_axelera.pipeline import Pipeline
from vllm_axelera.runtime import AxeleraRuntime, _prefill_chunks

# The `runtime` fixture (and thus `pytest.mark.parametrize`) takes artifact
# *names*, not specs, so the test node ids stay readable; the specs
# themselves stay available under `_SPEC` for assertions that must depend on
# the artifact's actual build parameters rather than restating them.
D1 = D1_SPEC.name
D4 = D4_SPEC.name
NOCHUNK = NOCHUNK_SPEC.name
BUCKETS = BUCKETS_SPEC.name
DECODE_BUCKETS = DECODE_BUCKETS_SPEC.name

PROMPT = [785, 6722, 315, 9625, 374]  # "The capital of France is"
PROMPT_B = [785, 6722, 315, 6323, 374]  # "... of Japan is"


@pytest.fixture
def runtime(request):
    rt = AxeleraRuntime(artifact_path(request.param))
    yield rt
    rt.close()


def generate(rt: AxeleraRuntime, prompt: list[int], count: int, row: int = 0) -> list[int]:
    token = int(np.argmax(rt.prefill_row(prompt, row)))
    out = [token]
    positions = [0] * rt.pipeline.decode_batch_size
    positions[row] = len(prompt)
    for _ in range(count - 1):
        tokens = [None] * rt.pipeline.decode_batch_size
        tokens[row] = token
        token = int(np.argmax(rt.decode(tokens, positions)[row]))
        positions[row] += 1
        out.append(token)
    return out


@pytest.mark.parametrize("runtime", [D1, NOCHUNK], indirect=True)
def test_prefill_decode_matches_reference(runtime):
    assert generate(runtime, PROMPT, 8) == reference_tokens(PROMPT, 8)


@pytest.mark.parametrize("runtime", [D1], indirect=True)
def test_prompt_spanning_multiple_chunks(runtime):
    # 3 chunks + a partial one: exercises the KV threading across prefill calls
    # (a chunk that forgot to advance seq_pos, or masked the previous chunks
    # away, changes the sum and so the tokens).
    prompt = [(i * 7919) % 151936 for i in range(1, 1800)]
    assert runtime.pipeline.chunk_len == 512
    assert generate(runtime, prompt, 4) == reference_tokens(prompt, 4)


@pytest.mark.parametrize("runtime", [D1], indirect=True)
def test_reset_clears_kv_cache(runtime):
    first = generate(runtime, PROMPT, 4)
    runtime.reset()
    assert generate(runtime, PROMPT, 4) == first


@pytest.mark.parametrize("runtime", [D4], indirect=True)
def test_rows_are_independent(runtime):
    """Two sequences in two rows of one decode-batch=4 artifact.

    Each row is admitted with its own `prefill_row` call (no shared position,
    no padding), then advanced together by `decode`; a row leaking into
    another (or into an idle row) would change the sums and diverge here.
    """
    prompts = [PROMPT, PROMPT_B]
    tokens = [int(np.argmax(runtime.prefill_row(p, row))) for row, p in enumerate(prompts)]
    expected = [reference_tokens(p, 4) for p in prompts]
    assert tokens == [e[0] for e in expected]
    for step in range(1, 4):
        tokens_by_row = tokens + [None, None]
        positions = [len(p) + step - 1 for p in prompts] + [0, 0]
        logits = runtime.decode(tokens_by_row, positions)
        tokens = [int(np.argmax(logits[row])) for row in range(2)]
        assert tokens == [e[step] for e in expected]


@pytest.mark.parametrize("runtime", [D4], indirect=True)
def test_admission_and_release_reuse_rows(runtime):
    """A row freed by one sequence is correctly reused by the next admission.

    Exercises the dead-row convention end to end: nothing frees a row, the
    next `prefill_row` into it just starts a fresh sequence from position 0 --
    unaffected by whatever the previous occupant left behind.
    """
    int(np.argmax(runtime.prefill_row(PROMPT, row=0)))
    other = [PROMPT_B, PROMPT_B[:3]]
    tok0 = int(np.argmax(runtime.prefill_row(other[0], row=0)))
    tok1 = int(np.argmax(runtime.prefill_row(other[1], row=1)))
    expected = [reference_tokens(p, 3) for p in other]
    assert [tok0, tok1] == [e[0] for e in expected]
    tokens = [tok0, tok1]
    for step in range(1, 3):
        positions = [len(p) + step - 1 for p in other] + [0, 0]
        logits = runtime.decode(tokens + [None, None], positions)
        tokens = [int(np.argmax(logits[row])) for row in range(2)]
        assert tokens == [e[step] for e in expected]


@pytest.mark.parametrize("runtime", [D1], indirect=True)
def test_device_sees_the_declared_shapes(runtime):
    """The fake counts what it was driven with (chunked prefill + one call/step)."""
    generate(runtime, PROMPT, 3)
    stats = runtime._instance.stats
    assert stats.prefill_calls == 1  # 5 tokens -> a single 512-wide chunk
    assert stats.decode_calls == 2
    assert stats.positions_written == [[0], [5], [6]]


@pytest.mark.parametrize("runtime", [D1], indirect=True)
def test_wrong_decode_batch_size_is_rejected(runtime):
    with pytest.raises(ValueError, match="decode_batch_size=1"):
        runtime.decode([0, 0], [0, 0])


@pytest.mark.parametrize("runtime", [D1], indirect=True)
def test_out_of_range_row_is_rejected(runtime):
    with pytest.raises(ValueError, match="out of range"):
        runtime.prefill_row(PROMPT, row=1)


def _padded_chunk_inputs(runtime: AxeleraRuntime, prompt: list[int], base_pos: int = 0) -> dict:
    """One prefill call's inputs, right-padded to the compiled chunk width --
    what `prefill_row`'s own chunk loop builds internally, exposed here so a
    test can call `runtime._run("prefill", ...)` directly. These artifacts
    carry a single (full-`context_len`) bucket."""
    span = runtime.pipeline.chunk_len or len(prompt)
    real_len = len(prompt)
    ids = list(prompt) + [0] * (span - real_len)
    return runtime._prefill_inputs(ids, real_len, base_pos, runtime.pipeline.context_len)


@pytest.mark.parametrize("runtime", [D1], indirect=True)
def test_rope_and_mask_track_seq_pos(runtime):
    """The contract checks in the fake are live (not silently passing)."""
    from axelera.runtime import DeviceContractError

    inputs = _padded_chunk_inputs(runtime, PROMPT)
    inputs["seq_pos"] = np.full((1, 64), 64, dtype=np.uint64)  # lie about position
    with pytest.raises(DeviceContractError):
        runtime._run("prefill", inputs)


@pytest.mark.parametrize("runtime", [D4], indirect=True)
def test_prefill_slot_graph_lands_on_its_row(runtime):
    """Row r of a split build is ingested by running the artifact's r'th per-row prefill
    graph -- the same inputs for every row, a different graph -- and only row r's cache is
    written."""
    ctx = runtime.pipeline.context_len
    assert [runtime._prefill_graph(r, ctx) for r in range(4)] == [
        f"prefill_slot{r}" for r in range(4)
    ]
    inputs = _padded_chunk_inputs(runtime, PROMPT)

    hidden = runtime._run(runtime._prefill_graph(2, ctx), inputs)
    assert (
        int(np.argmax(runtime._compute_logits_batch(hidden, len(PROMPT) - 1)[0]))
        == (reference_tokens(PROMPT, 1)[0])
    )
    assert runtime._instance.stats.positions_written[-1] == [0]
    # Row 2 (not row 0) actually holds the prompt's KV now.
    assert runtime._instance._written[2, len(PROMPT) - 1]
    assert not runtime._instance._written[0].any()

    # A row the artifact has no graph for is refused on the host, before any device call.
    with pytest.raises(ValueError, match="out of range"):
        runtime.prefill_row(PROMPT, row=9)


@pytest.mark.parametrize("runtime", [D1], indirect=True)
def test_single_row_artifact_prefills_through_its_prefill_graph(runtime):
    """p1-d1 is not split: its one row is ingested through `prefill` itself."""
    assert runtime._prefill_graph(0, runtime.pipeline.context_len) == "prefill"
    assert "prefill" in runtime._spec["graphs"]


def test_lm_head_of_the_rows_width():
    """Prefill hands the head one row, decode eight; each goes to the head of its width, and
    the vocab padding the device head adds (here 8 columns for a 5-token vocab) is dropped."""
    rt = AxeleraRuntime.__new__(AxeleraRuntime)
    rt._graph_inputs = {"lm_head": [], "lm_head_b1": []}
    rt.vocab_size = 5
    ran = []
    rt._run = lambda name, inputs: ran.append(name) or np.zeros((len(inputs["head_hidden"]), 1, 8))
    for rows in (1, 8):
        assert rt._device_lm_head_logits(np.ones((rows, 1, 2, 64)), -1).shape == (rows, 5)
    assert ran == ["lm_head_b1", "lm_head"]


@pytest.mark.parametrize(
    "pos, fused, calls",
    [
        (3, {16, 64}, ["decode_ctx16_lm_head"]),
        (3, set(), ["decode_ctx16", "lm_head"]),
        # The full-context bucket's graphs carry no suffix.
        (40, {16, 64}, ["decode_lm_head"]),
        (40, set(), ["decode", "lm_head"]),
        # A bucket without its fused graph decodes in two calls; the others keep theirs.
        (3, {64}, ["decode_ctx16", "lm_head"]),
        (40, {64}, ["decode_lm_head"]),
    ],
)
def test_decode_runs_the_fused_head_when_built(pos, fused, calls):
    """A bucket whose fused decode+head graph is built decodes in one device call; one
    without, in two. The fused head's logits come padded to 64 columns and are cut back to
    the vocab."""
    rt = AxeleraRuntime.__new__(AxeleraRuntime)
    rt.pipeline = type("P", (), {"decode_batch_size": 2, "context_len": 64})()
    rt._decode_buckets = (16, 64)
    rt.vocab_size = 5
    rt._has_device_lm_head, rt._fused_buckets = True, frozenset(fused)
    rt._graph_inputs = {"lm_head": []}
    rt._decode_inputs = lambda ids, positions, bucket: {}
    ran = []

    def run(name, inputs):
        ran.append(name)
        if name.endswith("_lm_head"):
            return np.zeros((2, 1, 64))
        return np.zeros((2, 1, 2, 64) if name.startswith("decode") else (2, 1, 5))

    rt._run = run
    assert rt.decode([7, None], [pos, 0]).shape == (2, 5)
    assert ran == calls


def test_fused_decode_graph_names():
    """model_axscript names a fused graph `fused_graph_name(graph, tail)`: the tail goes
    after the graph's own (bucketed) name."""
    rt = AxeleraRuntime.__new__(AxeleraRuntime)
    rt.pipeline = type("P", (), {"context_len": 4096})()
    assert rt._decode_graph(128, fused=True) == "decode_ctx128_lm_head"
    assert rt._decode_graph(4096, fused=True) == "decode_lm_head"
    assert rt._decode_graph(128) == "decode_ctx128"


def test_make_prefill_mask_rejects_a_slot_past_context_len():
    with pytest.raises(ValueError, match="context_len"):
        make_prefill_mask(base_pos=60, query_len=8, context_len=64)


@pytest.mark.parametrize(
    "n_tokens, span, expected",
    [
        # The last call takes whatever is left, however short: a carried conv window too.
        (1025, 512, [(0, 512), (512, 1024), (1024, 1025)]),
        (1024, 512, [(0, 512), (512, 1024)]),
        (1, 512, [(0, 1)]),
    ],
)
def test_prefill_chunks(n_tokens, span, expected):
    assert _prefill_chunks(n_tokens, span) == expected


# --- context-length buckets --------------------------------------------------


@pytest.mark.parametrize("runtime", [D1, D4, NOCHUNK], indirect=True)
def test_unbucketed_artifact_resolves_to_the_single_full_bucket(runtime):
    """An unbucketed artifact carries one bucket per phase, the full `context_len`."""
    assert runtime.pipeline.context_buckets == (runtime.pipeline.context_len,)
    assert runtime.pipeline.prefill_context_buckets == (runtime.pipeline.context_len,)
    assert runtime._decode_buckets == (runtime.pipeline.context_len,)
    assert runtime._prefill_buckets == (runtime.pipeline.context_len,)


@pytest.mark.parametrize("runtime", [BUCKETS], indirect=True)
def test_bucket_ladder_read_from_the_manifest(runtime):
    assert runtime.pipeline.context_buckets == BUCKETS_SPEC.context_buckets
    assert runtime.pipeline.prefill_context_buckets == BUCKETS_SPEC.context_buckets
    assert runtime._decode_buckets == BUCKETS_SPEC.context_buckets
    assert runtime._prefill_buckets == BUCKETS_SPEC.context_buckets


@pytest.mark.parametrize("runtime", [BUCKETS, DECODE_BUCKETS], indirect=True)
def test_bucket_for_picks_the_narrowest_covering_bucket(runtime):
    assert runtime._bucket_for(1) == 128
    assert runtime._bucket_for(128) == 128
    assert runtime._bucket_for(129) == 256
    assert runtime._bucket_for(4096) == 4096
    with pytest.raises(ValueError, match="widest compiled bucket"):
        runtime._bucket_for(4097)


@pytest.mark.parametrize("runtime", [BUCKETS], indirect=True)
def test_short_prompt_hits_the_narrowest_bucket_and_matches_reference(runtime):
    """A short prompt into a bucketed artifact runs entirely through the 128
    bucket's graphs, not the full-context_len ones, and still generates the
    same tokens as the reference (masked/unwritten cache past the bucket is
    never read, so the two must agree bit for bit)."""
    assert generate(runtime, PROMPT, 4) == reference_tokens(PROMPT, 4)
    graphs = runtime._instance.stats.graphs_run
    assert graphs[0] == "prefill_ctx128_slot0"
    assert graphs[1:] == ["decode_ctx128"] * 3


@pytest.mark.parametrize("runtime", [BUCKETS], indirect=True)
def test_bucket_widens_as_a_row_crosses_a_boundary(runtime):
    """Decode's bucket is the widest live row's, not row 0's: row 0 stays
    short while row 1 is admitted with a prompt that crosses the 128 boundary,
    and both rows' decode calls must run the wider bucket from then on."""
    long_prompt = list(range(1, 140))  # needs bucket 256, not 128
    tok0 = int(np.argmax(runtime.prefill_row(PROMPT, row=0)))
    tok1 = int(np.argmax(runtime.prefill_row(long_prompt, row=1)))
    graphs = runtime._instance.stats.graphs_run
    assert graphs[0] == "prefill_ctx128_slot0"
    assert graphs[1] == "prefill_ctx256_slot1"

    logits = runtime.decode([tok0, tok1, None, None], [len(PROMPT), len(long_prompt), 0, 0])
    assert graphs[-1] == "decode_ctx256"
    expected0 = reference_tokens(PROMPT, 2)[1]
    expected1 = reference_tokens(long_prompt, 2)[1]
    assert int(np.argmax(logits[0])) == expected0
    assert int(np.argmax(logits[1])) == expected1


@pytest.mark.parametrize("runtime", [DECODE_BUCKETS], indirect=True)
def test_decode_only_buckets_load_with_their_own_prefill_ladder(runtime):
    """A build that buckets decode only (framework `bucket_prefill=False`) compiles
    prefill at the full context alone and records that as `prefill_context_buckets`.
    It loads, with each phase on its own ladder."""
    assert runtime.pipeline.prefill_context_buckets == DECODE_BUCKETS_SPEC.prefill_context_buckets
    assert runtime._prefill_buckets == (runtime.pipeline.context_len,)
    assert runtime._decode_buckets == DECODE_BUCKETS_SPEC.context_buckets


@pytest.mark.parametrize("runtime", [DECODE_BUCKETS], indirect=True)
def test_decode_only_buckets_prefill_full_and_decode_narrow(runtime):
    """A short prompt prefills through the full-context graph, the only one compiled for
    prefill, then decodes in the narrowest bucket, and matches the reference."""
    assert generate(runtime, PROMPT, 4) == reference_tokens(PROMPT, 4)
    graphs = runtime._instance.stats.graphs_run
    assert graphs[0] == "prefill_slot0"
    assert graphs[1:] == ["decode_ctx128"] * 3


@pytest.mark.parametrize("runtime", [BUCKETS, DECODE_BUCKETS], indirect=True)
def test_prompt_crossing_a_bucket_boundary_matches_reference(runtime):
    """A single sequence long enough to outgrow the 128 bucket mid-generation:
    later prefill/decode calls must move up to a wider bucket and still agree
    with the reference token-for-token."""
    prompt = list(range(1, 120))  # 119 tokens: starts inside the 128 bucket
    assert generate(runtime, prompt, 12) == reference_tokens(prompt, 12)


@pytest.mark.parametrize("runtime", [D1, BUCKETS, DECODE_BUCKETS], indirect=True)
def test_prefill_resumed_mid_row_covers_its_padded_chunk(runtime):
    """A prefill resuming at a position that is not a multiple of the graph's
    query width still runs.

    A "resumed" prefill is a second `prefill_row` into a row that already
    holds tokens, e.g. appending a new chat turn without re-ingesting the
    history. The vLLM serving path resumes a row too (chunked prefill), but
    always at a multiple of `chunk_len`: `RowExecutor` only ever sends whole
    `chunk_len` calls before a prompt's end. An unaligned resume is only
    reachable by calling the runtime API directly, which `prefill_row`
    advertises, so this pins that contract.

    Since prompt lengths are arbitrary, the resumed call starts wherever the
    previous one ended, generally mid-way through a query-width window. The
    last (here only) chunk is padded out to the full query width, so the call
    touches positions `base .. base + query_len - 1` -- past the bucket that
    merely covers the real tokens.
    """
    first, rest = PROMPT, [100, 200, 300]
    runtime.prefill_row(first, row=0)
    graph, query_len, bucket = runtime._prefill_plan(0, len(first), len(rest))
    assert len(first) + query_len <= bucket

    logits = runtime.prefill_row(rest, row=0, start_pos=len(first))
    assert runtime._instance.stats.graphs_run[-1] == graph
    assert int(np.argmax(logits)) == reference_tokens(first + rest, 1)[0]


@pytest.mark.parametrize("runtime", [BUCKETS], indirect=True)
def test_prefill_whose_padding_outgrows_every_bucket_is_refused(runtime):
    """Near the top of the context there may be no bucket wide enough to hold
    a resumed chunk's padding, even though the real tokens fit. The host
    refuses it, naming the buckets, rather than letting it fail as a device
    contract error deep in the mask."""
    with pytest.raises(ValueError, match="fits none of the compiled prefill buckets"):
        runtime.prefill_row([1, 2, 3], row=0, start_pos=runtime.pipeline.context_len - 6)


def test_manifest_bucket_ladder_is_sorted_and_checked():
    """`from_json` normalises the ladder, so every reader downstream can walk
    it narrowest-first, and rejects one that stops short of context_len (the
    length requests are admitted against)."""
    manifest = {
        "repo_id": "acme/toy",
        "context_len": 256,
        "num_cores": 1,
        "context_buckets": [256, 128, 128],
    }
    assert Pipeline.from_json(manifest).context_buckets == (128, 256)
    with pytest.raises(ValueError, match="context_buckets"):
        Pipeline.from_json({**manifest, "context_buckets": [128, 192]})
    # An artifact built before the framework could bucket records neither ladder.
    unbucketed = {k: v for k, v in manifest.items() if k != "context_buckets"}
    for unrecorded in [{}, {"context_buckets": None}, {"context_buckets": []}]:
        pipeline = Pipeline.from_json({**unbucketed, **unrecorded})
        assert pipeline.context_buckets == pipeline.prefill_context_buckets == (256,)
    # A malformed ladder is a ValueError naming the manifest, not a bare TypeError, and a
    # bucket the attention masks cannot be laid out for is rejected at load, not mid-step.
    for bad in [256, [128, None, 256], [127.9, 256], [100, 256]]:
        with pytest.raises(ValueError, match=r"pipeline\.json: context_buckets"):
            Pipeline.from_json({**manifest, "context_buckets": bad})


def test_manifest_prefill_ladder_defaults_to_the_decode_ladder_and_is_checked():
    """`prefill_context_buckets` is read and checked like `context_buckets`; a manifest
    that records only `context_buckets` prefills on that ladder, as the framework's own
    reader assumes."""
    manifest = {
        "repo_id": "acme/toy",
        "context_len": 256,
        "num_cores": 1,
        "context_buckets": [128, 256],
    }
    pipeline = Pipeline.from_json(manifest)
    assert pipeline.prefill_context_buckets == (128, 256)
    assert "prefill_context_buckets" not in pipeline.extra

    # What the framework writes for a build that buckets decode only.
    decode_only = Pipeline.from_json({**manifest, "prefill_context_buckets": [256]})
    assert decode_only.prefill_context_buckets == (256,)
    assert decode_only.context_buckets == (128, 256)
    assert "prefill_context_buckets" not in decode_only.extra

    for bad in [256, [128], [128, None, 256], [100, 256]]:
        with pytest.raises(ValueError, match=r"pipeline\.json: prefill_context_buckets"):
            Pipeline.from_json({**manifest, "prefill_context_buckets": bad})


def test_pipeline_normalises_its_bucket_ladder_however_built():
    """The ladder invariant lives on the Pipeline itself, so a hand-built one
    (or a `dataclasses.replace`) gets the same sorting and checks as a manifest."""
    built = Pipeline(repo_id="acme/toy", context_len=256, context_buckets=(256, 128, 128))
    assert built.context_buckets == (128, 256)
    # A ladder left empty is the single full-context bucket, for either phase: a
    # hand-built Pipeline buckets prefill only when given a prefill ladder.
    assert built.prefill_context_buckets == (256,)
    with pytest.raises(ValueError, match="prefill_context_buckets"):
        Pipeline(repo_id="acme/toy", context_len=256, prefill_context_buckets=(128,))
    unbucketed = Pipeline(repo_id="acme/toy", context_len=256)
    assert unbucketed.context_buckets == unbucketed.prefill_context_buckets == (256,)
    for bad in [(0, 256), (128,)]:
        with pytest.raises(ValueError, match="context_buckets"):
            Pipeline(repo_id="acme/toy", context_len=256, context_buckets=bad)
    with pytest.raises(ValueError, match="context_buckets"):
        dataclasses.replace(built, context_len=512)
