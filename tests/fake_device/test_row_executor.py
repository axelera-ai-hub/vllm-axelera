"""`RowExecutor`'s admission/decode ordering and row recycling, driven directly.

Some of what matters here is only reachable with a hand-built ``SchedulerOutput``
rather than through the full engine (``test_engine.py``): the *order* within one
step (decode every running row before admitting anything new), and that an
admitted request's first token comes from its own prefill call rather than from
that step's decode.
"""

from __future__ import annotations

import pytest
from conftest import PROMPTS, finish, new_reqs, reference_tokens, step


def test_admission_joins_a_running_decode_step(executor):
    """A request admitted while another is running: both happen in one step,
    and the new one's first token is its own prefill's, not that step's
    decode call."""
    executor.execute(new_reqs("req-0"))
    output = executor.execute(step("req-1", decode=("req-0",)))

    assert set(output.req_ids) == {"req-0", "req-1"}
    assert executor.runtime._instance.stats.prefill_calls == 2
    assert executor.runtime._instance.stats.decode_calls == 1  # req-0's running step

    expected_first = reference_tokens(PROMPTS["req-1"], 1)[0]
    idx = output.req_ids.index("req-1")
    assert output.sampled_token_ids[idx] == [expected_first]


def test_admits_into_the_lowest_free_row(executor):
    executor.execute(new_reqs("req-0", "req-1"))
    assert set(executor.rows) == {0, 1}
    assert executor.rows[0].req_id == "req-0"
    assert executor.rows[1].req_id == "req-1"


def test_freed_row_is_reused_by_the_next_admission(executor):
    executor.execute(new_reqs("req-0", "req-1"))
    row0 = next(row for row, state in executor.rows.items() if state.req_id == "req-0")

    executor.execute(finish("req-0"))
    assert row0 not in executor.rows

    output = executor.execute(new_reqs("req-2"))
    assert executor.rows[row0].req_id == "req-2"
    expected_first = reference_tokens(PROMPTS["req-2"], 1)[0]
    idx = output.req_ids.index("req-2")
    assert output.sampled_token_ids[idx] == [expected_first]


def test_no_free_row_is_rejected(executor):
    """4 rows all occupied: a 5th concurrent admission has nowhere to go.

    The scheduler should never let this happen (``max_num_seqs`` caps it), so
    this is a defensive guard exercised directly, mirroring the old static
    executor's group-width guard.
    """
    executor.execute(new_reqs("req-0", "req-1", "req-2", "req-3"))
    assert len(executor.rows) == 4
    with pytest.raises(NotImplementedError, match="no free row"):
        executor.execute(new_reqs("req-4"))

    # Nothing half-admitted: the 4 running rows are unaffected.
    assert len(executor.rows) == 4


# Chunked prefill: a long prompt handed over in prefill chunks across steps.

LONG = list(range(1, 1301))  # 2 full 512-wide chunks + a 276-token tail
LONG_PROMPTS = {**PROMPTS, "long": LONG}


def test_chunked_prefill_emits_only_on_its_last_chunk(executor):
    stats = executor.runtime._instance.stats
    outputs = [
        executor.execute(step("long", prefill_chunks={"long": 512}, prompts=LONG_PROMPTS)),
        executor.execute(step(prefill_chunks={"long": 512}, prompts=LONG_PROMPTS)),
        executor.execute(step(prefill_chunks={"long": 276}, prompts=LONG_PROMPTS)),
    ]

    assert [out.sampled_token_ids for out in outputs] == [
        [[]],
        [[]],
        [[reference_tokens(LONG, 1)[0]]],
    ]
    assert stats.prefill_calls == 3
    assert stats.positions_written == [[0], [512], [1024]]


def test_unaligned_prefill_chunks_reach_the_device_as_whole_calls(executor):
    """vLLM may cut a prompt anywhere; only a prompt's last `chunk_len` call
    may be padded, so a prefill chunk that ends mid-call defers that remainder."""
    stats = executor.runtime._instance.stats
    outputs = [
        executor.execute(step("long", prefill_chunks={"long": 300}, prompts=LONG_PROMPTS)),
        executor.execute(step(prefill_chunks={"long": 300}, prompts=LONG_PROMPTS)),
        executor.execute(step(prefill_chunks={"long": 700}, prompts=LONG_PROMPTS)),
    ]

    assert stats.positions_written == [[0], [512], [1024]]
    assert outputs[-1].sampled_token_ids == [[reference_tokens(LONG, 1)[0]]]


def test_decode_during_a_chunked_prefill_leaves_that_row_intact(executor):
    """The lockstep decode graph writes every lane, including the row still
    prefilling; that write must not land on the prompt already in its cache."""
    executor.execute(step("req-0"))
    executor.execute(
        step("long", decode=("req-0",), prefill_chunks={"long": 512}, prompts=LONG_PROMPTS)
    )
    executor.execute(step(decode=("req-0",), prefill_chunks={"long": 512}, prompts=LONG_PROMPTS))
    output = executor.execute(
        step(decode=("req-0",), prefill_chunks={"long": 276}, prompts=LONG_PROMPTS)
    )
    long_tokens = [output.sampled_token_ids[output.req_ids.index("long")][0]]
    req0_tokens = [output.sampled_token_ids[output.req_ids.index("req-0")][0]]
    for _ in range(3):
        output = executor.execute(step(decode=("req-0", "long"), prompts=LONG_PROMPTS))
        long_tokens.append(output.sampled_token_ids[output.req_ids.index("long")][0])
        req0_tokens.append(output.sampled_token_ids[output.req_ids.index("req-0")][0])

    assert long_tokens == reference_tokens(LONG, 4)
    assert req0_tokens == reference_tokens(PROMPTS["req-0"], 7)[3:]


def test_hybrid_row_left_out_of_decode_mid_prompt_is_refused(executor):
    """A hybrid model's decode graph advances every row's carried state (DeltaNet,
    short-conv window), so decoding while a row sits part-ingested would corrupt it."""
    executor.runtime.carries_state = True
    executor.execute(step("req-0"))
    executor.execute(
        step("long", decode=("req-0",), prefill_chunks={"long": 512}, prompts=LONG_PROMPTS)
    )
    with pytest.raises(NotImplementedError, match=r"carried state of \['long'\]"):
        executor.execute(
            step(decode=("req-0",), prefill_chunks={"long": 512}, prompts=LONG_PROMPTS)
        )


def test_hybrid_prompt_ingested_whole_beside_a_decoding_row(executor):
    """How `AxeleraPlatform` schedules a hybrid model: each prompt whole in one step,
    as back-to-back `chunk_len` calls, so no row is ever parked mid-prompt."""
    stats = executor.runtime._instance.stats
    executor.runtime.carries_state = True
    executor.execute(step("req-0"))
    output = executor.execute(step("long", decode=("req-0",), prompts=LONG_PROMPTS))
    long_tokens = [output.sampled_token_ids[output.req_ids.index("long")][0]]
    for _ in range(2):
        output = executor.execute(step(decode=("req-0", "long"), prompts=LONG_PROMPTS))
        long_tokens.append(output.sampled_token_ids[output.req_ids.index("long")][0])

    assert long_tokens == reference_tokens(LONG, 3)
    prefill_calls = [p for p in stats.positions_written if len(p) == 1]  # decode has 4 lanes
    assert prefill_calls == [[0], [0], [512], [1024]]  # req-0, then long in one step


def test_running_row_left_out_of_a_step_does_not_advance(executor):
    """A step's token budget can leave a running request unscheduled; its row
    must not decode (or report a token) that step."""
    executor.execute(step("req-0", "req-1"))
    output = executor.execute(step(decode=("req-1",)))
    assert output.req_ids == ["req-1"]
    assert output.sampled_token_ids == [[reference_tokens(PROMPTS["req-1"], 2)[1]]]

    # req-0 resumes one token behind req-1, which kept going while it was parked.
    output = executor.execute(step(decode=("req-0", "req-1")))
    tokens = {r: output.sampled_token_ids[i] for i, r in enumerate(output.req_ids)}
    assert tokens == {
        "req-0": [reference_tokens(PROMPTS["req-0"], 2)[1]],
        "req-1": [reference_tokens(PROMPTS["req-1"], 3)[2]],
    }
