# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where rollout rows keep model-call payloads (``model_call_payloads``), and the merge's memory in each mode."""

import copy
import gc
import os
import tracemalloc
from pathlib import Path

import orjson
import pytest

from nemo_gym.config.global_config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME
from nemo_gym.models.model_call_capture import CaptureStore
from nemo_gym.rollouts.model_calls import (
    merge_model_call_capture_into_record,
    model_call_payloads_from_config,
    read_available_model_call_records,
    resolve_model_call_payloads,
)
from nemo_gym.rollouts.rollout_collection import _enrich_run_result, enrich_run_result
from nemo_gym.trajectory.trajectory_record import TrajectoryRecord


_POLICY = {"type": "responses_api_models", "name": "policy_model"}


def _exchange(call_id: str, history: list, text: str) -> dict:
    return {
        "model_call_id": call_id,
        "dialect": "responses",
        "model_ref": _POLICY,
        "started_at": float(len(history)),
        "completed_at": float(len(history)) + 0.5,
        "status_code": 200,
        "request": {"model": "policy", "instructions": "Be terse. " * 40, "input": list(history)},
        "response": {
            "id": f"resp-{call_id}",
            "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 10 * len(history), "output_tokens": 3},
        },
    }


def _capture_session(
    store: CaptureStore, rollout_id: str, calls: int, *, item_chars: int = 200, prefix: str = "c"
) -> list[dict]:
    history: list = [{"role": "user", "content": "Solve the task."}]
    written = []
    for index in range(calls):
        history = history + [{"type": "function_call_output", "call_id": f"t{index}", "output": "o" * item_chars}]
        exchange = _exchange(f"{prefix}{index}", history, f"step {index}")
        written.append(orjson.loads(orjson.dumps(exchange)))
        store.record(rollout_id, exchange)
    return written


def _record(calls: int, *, prefix: str = "c") -> dict:
    """A finished rollout whose agent claims every captured call, so turns are built from the capture."""
    return {
        TASK_INDEX_KEY_NAME: 0,
        ROLLOUT_INDEX_KEY_NAME: 0,
        "reward": 1.0,
        "response": {"output": []},
        "ng_agent_observations": {
            "source": "test",
            "records": [
                {
                    "kind": "agent_invocation",
                    "invocation_id": "root",
                    "model_calls": [{"model_call_id": f"{prefix}{index}"} for index in range(calls)],
                }
            ],
        },
    }


def _row() -> dict:
    return {"responses_create_params": {"input": []}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}


def test_the_payload_mode_is_read_from_the_global_config(tmp_path: Path) -> None:
    assert model_call_payloads_from_config({}) == "inline"
    assert model_call_payloads_from_config({"model_call_payloads": "reference"}) == "reference"
    with pytest.raises(ValueError):
        model_call_payloads_from_config({"model_call_payloads": "sometimes"})


@pytest.mark.parametrize("capture_format", ["full", "delta"])
@pytest.mark.parametrize("payloads", ["inline", "reference", "none"])
def test_each_payload_mode_attaches_what_it_promises(tmp_path: Path, capture_format: str, payloads: str) -> None:
    store = CaptureStore(tmp_path, capture_format=capture_format)
    written = _capture_session(store, "0-0", 4)
    record = _record(4)

    merge_model_call_capture_into_record(record, [tmp_path], model_call_payloads=payloads)

    calls = record["ng_model_call_capture"]["calls"]
    assert [call["model_call_id"] for call in calls] == ["c0", "c1", "c2", "c3"]
    assert [call["tokens_in"] for call in calls] == [20, 30, 40, 50]
    for index, (call, exchange) in enumerate(zip(calls, written, strict=True)):
        if payloads == "inline":
            assert call["request"] == exchange["request"] and call["response"] == exchange["response"]
            assert "payload_ref" not in call
        elif payloads == "reference":
            assert "request" not in call and "request_raw" not in call
            assert call["response"] == exchange["response"]
            assert call["payload_ref"] == {
                "capture_file": "0-0.capture.jsonl",
                "call_index": index,
                "model_call_id": f"c{index}",
            }
        else:
            # No payload, but the capture line is named, so a reader that needs the request can read it.
            assert not {"request", "response", "request_raw", "response_raw"} & set(call)
            assert call["payload_ref"] == {
                "capture_file": "0-0.capture.jsonl",
                "call_index": index,
                "model_call_id": f"c{index}",
            }


def test_a_merge_told_only_to_leave_out_payloads_names_no_capture_line(tmp_path: Path) -> None:
    """``include_payloads=False`` without ``model_call_payloads`` keeps call metadata only, as before."""
    _capture_session(CaptureStore(tmp_path, capture_format="delta"), "0-0", 3)
    record = _record(3)

    merge_model_call_capture_into_record(record, [tmp_path], include_payloads=False)

    calls = record["ng_model_call_capture"]["calls"]
    assert not any({"request", "response", "request_raw", "response_raw", "payload_ref"} & set(call) for call in calls)


@pytest.mark.parametrize("schema_version", ["1.0", "2.0"])
async def test_a_none_row_names_each_calls_capture_line_and_no_payload(tmp_path: Path, schema_version: str) -> None:
    """``model_call_payloads: none`` keeps neither request nor response, but each model call keeps its ``payload_ref``
    (turns keep none), so the requests resolve from the capture like a ``reference`` row's."""
    written = _capture_session(CaptureStore(tmp_path, capture_format="delta"), "0-0", 3)
    record = _record(3)

    await enrich_run_result(
        _row(),
        record,
        capture_dirs=[tmp_path],
        observability_enabled=True,
        model_call_payloads="none",
        trajectory_schema_version=schema_version,
    )

    refs = [
        {"capture_file": "0-0.capture.jsonl", "call_index": index, "model_call_id": f"c{index}"} for index in range(3)
    ]
    calls = record["ng_model_call_capture"]["calls"]
    assert not any({"request", "response", "request_raw", "response_raw"} & set(call) for call in calls)
    assert [call["payload_ref"] for call in calls] == refs
    trajectory = record["ng_trajectory"]
    assert all(call.get("request") is None and call.get("response") is None for call in trajectory["model_calls"])
    assert [call["payload_ref"] for call in trajectory["model_calls"]] == refs
    assert not any("payload_ref" in turn for turn in trajectory["turns"])
    resolved = resolve_model_call_payloads(trajectory, [tmp_path])
    assert [call["request"] for call in resolved["model_calls"]] == [exchange["request"] for exchange in written]


async def test_a_none_row_lets_health_compare_conversations_through_the_capture(tmp_path: Path) -> None:
    """An overflow after the model answered in the same conversation is the model's own end. A ``none`` row keeps no
    request, so health reads the conversation's opening from the capture: not flagged with the capture dirs, and
    unobserved without them, never a finding."""
    from nemo_gym.rollouts.rollout_health import run_health_checks

    captures = tmp_path / "model-calls"
    store = CaptureStore(captures, capture_format="delta")
    history = [{"role": "user", "content": "Solve the task."}]
    store.record("0-0", _exchange("c0", history, "step 0"))
    overflow = _exchange("c1", history + [{"type": "function_call_output", "call_id": "t0", "output": "o"}], "")
    overflow.update(
        status_code=400,
        upstream_status_code=400,
        upstream_attempted=True,
        error_category="context_length_exceeded",
        response_source="upstream",
        response={"error": {"code": "context_length_exceeded"}},
    )
    store.record("0-0", overflow)
    record = _record(2)
    await enrich_run_result(
        _row(), record, capture_dirs=[captures], observability_enabled=True, model_call_payloads="none"
    )
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))

    [with_capture] = run_health_checks(rollout_path, workers=1, model_call_capture_dirs=[captures]).rollouts
    [without] = run_health_checks(rollout_path, workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in with_capture.findings}
    assert "rollout_ended_on_failed_model_call" not in with_capture.unobserved
    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in without.findings}
    assert "rollout_ended_on_failed_model_call" in without.unobserved


async def test_a_row_merged_without_payloads_leaves_the_comparison_unobserved(tmp_path: Path) -> None:
    """An overflow after the model answered in the same conversation is the model's own end. A row merged without
    payloads keeps neither request nor ``payload_ref``, so health cannot compare the two conversations: the check is
    unobserved, never a finding."""
    from nemo_gym.rollouts.rollout_health import run_health_checks

    captures = tmp_path / "model-calls"
    store = CaptureStore(captures, capture_format="delta")
    history = [{"role": "user", "content": "Solve the task."}]
    store.record("0-0", _exchange("c0", history, "step 0"))
    overflow = _exchange("c1", history + [{"type": "function_call_output", "call_id": "t0", "output": "o"}], "")
    overflow.update(
        status_code=400,
        upstream_status_code=400,
        upstream_attempted=True,
        error_category="context_length_exceeded",
        response_source="upstream",
        response={"error": {"code": "context_length_exceeded"}},
    )
    store.record("0-0", overflow)
    record = _record(2)
    await enrich_run_result(
        _row(), record, capture_dirs=[captures], observability_enabled=True, include_payloads=False
    )
    assert all(
        call.get("request") is None and call.get("payload_ref") is None
        for call in record["ng_trajectory"]["model_calls"]
    )
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))

    [digest] = run_health_checks(rollout_path, workers=1, model_call_capture_dirs=[captures]).rollouts

    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}
    assert "rollout_ended_on_failed_model_call" in digest.unobserved
    assert digest.ended_on_error is False


@pytest.mark.parametrize("schema_version", ["1.0", "2.0"])
async def test_referenced_rows_resolve_to_the_inline_rows(tmp_path: Path, schema_version: str) -> None:
    """A row that references its requests carries everything else, and the helper restores the rest exactly."""
    store = CaptureStore(tmp_path, capture_format="delta")
    _capture_session(store, "0-0", 5, item_chars=2000)
    inline, referenced = _record(5), _record(5)
    options = dict(capture_dirs=[tmp_path], observability_enabled=True, trajectory_schema_version=schema_version)

    await enrich_run_result(_row(), inline, **options)
    await enrich_run_result(_row(), referenced, model_call_payloads="reference", **options)

    inline_trajectory, referenced_trajectory = inline["ng_trajectory"], referenced["ng_trajectory"]
    assert len(referenced_trajectory["turns"]) == 5
    assert all(call.get("request") is None and call["payload_ref"] for call in referenced_trajectory["model_calls"])
    assert all(turn.get("question") is None and turn["payload_ref"] for turn in referenced_trajectory["turns"])
    # Answers stay on the row: they are each call's own output, and the health checks read them.
    assert [turn["answer"] for turn in referenced_trajectory["turns"]] == [
        turn["answer"] for turn in inline_trajectory["turns"]
    ]
    TrajectoryRecord.model_validate(referenced_trajectory)
    assert len(orjson.dumps(referenced)) * 3 < len(orjson.dumps(inline))

    resolved = resolve_model_call_payloads(referenced_trajectory, [tmp_path])

    def without_refs(trajectory: dict) -> dict:
        trajectory = copy.deepcopy(trajectory)
        for entry in [*trajectory["model_calls"], *trajectory["turns"]]:
            entry.pop("payload_ref", None)
        return trajectory

    assert without_refs(resolved) == inline_trajectory
    # The resolved requests share their common history items.
    first, last = resolved["model_calls"][1]["request"]["input"], resolved["model_calls"][4]["request"]["input"]
    assert first[1] is last[1]


@pytest.mark.parametrize("schema_version", ["1.0", "2.0"])
@pytest.mark.parametrize("model_call_payloads", ["inline", "reference"])
async def test_a_row_without_payloads_names_no_capture_line(
    tmp_path: Path, schema_version: str, model_call_payloads: str
) -> None:
    """``include_payloads=False`` keeps call metadata only, whatever ``model_call_payloads`` says.

    A v2 row reads responses to link tool calls even then, without reading request histories, and keeps neither.
    """
    _capture_session(CaptureStore(tmp_path, capture_format="delta"), "0-0", 3)
    record = _record(3)

    await enrich_run_result(
        _row(),
        record,
        capture_dirs=[tmp_path],
        observability_enabled=True,
        include_payloads=False,
        model_call_payloads=model_call_payloads,
        trajectory_schema_version=schema_version,
    )

    calls = record["ng_model_call_capture"]["calls"]
    assert [call["model_call_id"] for call in calls] == ["c0", "c1", "c2"]
    assert not any({"request", "response", "request_raw", "response_raw", "payload_ref"} & set(call) for call in calls)
    trajectory = record["ng_trajectory"]
    assert all(call.get("request") is None and call.get("response") is None for call in trajectory["model_calls"])
    assert not any("payload_ref" in entry for entry in [*trajectory["model_calls"], *trajectory["turns"]])
    # Turns are built from the responses read: v1 reads none without payloads, v2 reads them for its tool links.
    assert len(trajectory["turns"]) == (3 if schema_version == "2.0" else 0)


async def test_a_reference_to_an_unreadable_line_stays_a_reference(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    _capture_session(store, "0-0", 3)
    record = _record(3)
    await enrich_run_result(
        _row(), record, capture_dirs=[tmp_path], observability_enabled=True, model_call_payloads="reference"
    )
    store.delete("0-0")

    resolved = resolve_model_call_payloads(record["ng_trajectory"], [tmp_path])

    assert resolved == record["ng_trajectory"]


async def test_delete_capture_needs_inline_payloads(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="delete_capture"):
        await enrich_run_result(
            _row(),
            _record(0),
            capture_dirs=[tmp_path],
            observability_enabled=True,
            model_call_payloads="reference",
            delete_capture=True,
        )


def _peak(function) -> int:
    gc.collect()
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_the_merge_holds_one_call_at_a_time_unless_it_keeps_payloads(tmp_path: Path) -> None:
    """The finished-rollout merge reads request histories only when the row keeps them, and shares them when it does.

    The baseline is what the merge used to do: parse every line of the capture into its own objects.
    """
    full, delta = CaptureStore(tmp_path / "full"), CaptureStore(tmp_path / "delta", capture_format="delta")
    _capture_session(full, "0-0", 100, item_chars=4000)
    _capture_session(delta, "0-0", 100, item_chars=4000)
    lines = full.path_for("0-0").read_bytes().splitlines()
    every_line_parsed = _peak(lambda: [orjson.loads(line) for line in lines])
    largest_line_parsed = _peak(lambda: orjson.loads(max(lines, key=len)))

    def merge_peak(directory: Path, payloads: str) -> int:
        return _peak(
            lambda: merge_model_call_capture_into_record(_record(100), [directory], model_call_payloads=payloads)
        )

    for payloads in ("reference", "none"):
        # A full-format line holds its whole history, so one call at a time costs about one parsed line.
        assert merge_peak(tmp_path / "full", payloads) < 2 * largest_line_parsed
        assert merge_peak(tmp_path / "delta", payloads) * 4 < every_line_parsed
    # Keeping the payloads holds the history once, since consecutive calls share their items.
    assert merge_peak(tmp_path / "delta", "inline") * 4 < every_line_parsed


@pytest.fixture
def payload_reads(monkeypatch) -> list[bool]:
    """What each capture read asked for: ``True`` when it read request histories."""
    reads: list[bool] = []
    iter_available = CaptureStore.iter_available

    def recording(self, rollout_id, *, payloads=True):
        reads.append(payloads)
        return iter_available(self, rollout_id, payloads=payloads)

    monkeypatch.setattr(CaptureStore, "iter_available", recording)
    return reads


@pytest.mark.parametrize("capture_format", ["full", "delta"])
@pytest.mark.parametrize(("payloads", "reads_histories"), [("inline", True), ("reference", False), ("none", False)])
def test_only_an_inline_merge_reads_request_histories(
    tmp_path: Path, payload_reads: list[bool], capture_format: str, payloads: str, reads_histories: bool
) -> None:
    _capture_session(CaptureStore(tmp_path, capture_format=capture_format), "0-0", 3)

    merge_model_call_capture_into_record(_record(3), [tmp_path], model_call_payloads=payloads)

    assert payload_reads == [reads_histories]


async def test_a_v2_row_without_payloads_reads_no_request_histories(tmp_path: Path, payload_reads: list[bool]) -> None:
    _capture_session(CaptureStore(tmp_path, capture_format="delta"), "0-0", 3)

    await enrich_run_result(
        _row(),
        _record(3),
        capture_dirs=[tmp_path],
        observability_enabled=True,
        include_payloads=False,
        trajectory_schema_version="2.0",
    )

    assert payload_reads == [False]


async def _referenced_trajectory(
    tmp_path: Path, calls: int = 3, *, prefix: str = "c", capture_format: str = "delta"
) -> dict:
    _capture_session(CaptureStore(tmp_path, capture_format=capture_format), "0-0", calls, prefix=prefix)
    record = _record(calls, prefix=prefix)
    await enrich_run_result(
        _row(), record, capture_dirs=[tmp_path], observability_enabled=True, model_call_payloads="reference"
    )
    return record["ng_trajectory"]


async def test_a_reference_to_a_line_that_now_holds_another_call_is_not_resolved(tmp_path: Path) -> None:
    """A capture rewritten after the row was saved (a rerun of the same rollout) must not fill in another call."""
    trajectory = await _referenced_trajectory(tmp_path)
    store = CaptureStore(tmp_path, capture_format="delta")
    store.delete("0-0")
    for index in range(3):
        store.record(
            "0-0", {"model_call_id": f"other-{index}", "request": {"input": [{"role": "user", "content": "x"}]}}
        )

    resolved = resolve_model_call_payloads(trajectory, [tmp_path])

    assert all(call.get("request") is None for call in resolved["model_calls"])
    assert all(turn.get("question") is None for turn in resolved["turns"])


async def test_resolving_leaves_the_given_trajectory_unchanged(tmp_path: Path) -> None:
    trajectory = await _referenced_trajectory(tmp_path)
    before = copy.deepcopy(trajectory)

    resolved = resolve_model_call_payloads(trajectory, [tmp_path])

    assert resolved["model_calls"][0]["request"] is not None
    assert trajectory == before


@pytest.mark.parametrize("as_given", [str, Path], ids=["str", "path"])
async def test_one_capture_directory_can_be_given_on_its_own(tmp_path: Path, as_given) -> None:
    trajectory = await _referenced_trajectory(tmp_path)

    resolved = resolve_model_call_payloads(trajectory, as_given(tmp_path))

    assert all(call["request"] is not None for call in resolved["model_calls"])


def test_records_read_without_payloads_carry_no_request(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    _capture_session(store, "0-0", 3)

    records, unreadable = read_available_model_call_records(store, "0-0", payloads=False)

    assert unreadable == 0 and [record.model_call_id for record in records] == ["c0", "c1", "c2"]
    assert all(record.request is None and record.request_raw is None for record in records)


@pytest.mark.parametrize("capture_format", ["full", "delta"])
async def test_each_row_resolves_from_the_capture_dir_holding_its_calls(tmp_path: Path, capture_format: str) -> None:
    """Two runs given together (a resubmitted run) each hold ``0-0.capture.jsonl`` for their own calls: a reference
    resolves from the dir whose line holds its call, whatever order the dirs are given in."""
    first = await _referenced_trajectory(tmp_path / "first", prefix="first-", capture_format=capture_format)
    second = await _referenced_trajectory(tmp_path / "second", prefix="second-", capture_format=capture_format)

    for capture_dirs in ([tmp_path / "first", tmp_path / "second"], [tmp_path / "second", tmp_path / "first"]):
        for trajectory in (first, second):
            resolved = resolve_model_call_payloads(trajectory, capture_dirs)
            assert all(call["request"] is not None for call in resolved["model_calls"])
            assert all(turn["question"] is not None for turn in resolved["turns"])


def _two_captures(directory: Path) -> tuple[CaptureStore, dict]:
    """Rollouts ``0-0`` and ``1-0`` captured side by side, and a trajectory referencing two calls of each."""
    store = CaptureStore(directory, capture_format="delta")
    _capture_session(store, "0-0", 2, prefix="a")
    _capture_session(store, "1-0", 2, prefix="b")
    refs = [
        {"capture_file": f"{rollout_id}.capture.jsonl", "call_index": index, "model_call_id": f"{prefix}{index}"}
        for rollout_id, prefix in (("0-0", "a"), ("1-0", "b"))
        for index in range(2)
    ]
    trajectory = {
        "model_calls": [{"model_call_id": ref["model_call_id"], "request": None, "payload_ref": ref} for ref in refs],
        "turns": [{"turn_no": position, "question": None, "payload_ref": ref} for position, ref in enumerate(refs)],
    }
    return store, trajectory


def test_an_unreadable_capture_leaves_only_its_own_references(tmp_path: Path) -> None:
    store, trajectory = _two_captures(tmp_path)
    store.path_for("1-0").chmod(0)
    if os.access(store.path_for("1-0"), os.R_OK):
        pytest.skip("this user reads files without read permission")
    before = copy.deepcopy(trajectory)

    resolved = resolve_model_call_payloads(trajectory, [tmp_path])

    assert [call["request"] is not None for call in resolved["model_calls"]] == [True, True, False, False]
    assert [turn["question"] is not None for turn in resolved["turns"]] == [True, True, False, False]
    assert trajectory == before


def test_a_capture_removed_after_it_was_found_leaves_only_its_own_references(tmp_path: Path, monkeypatch) -> None:
    store, trajectory = _two_captures(tmp_path)
    removed = store.path_for("1-0")
    removed.unlink()
    # As if it went between the lookup and the read: every existence check still finds it, opening it fails.
    exists, is_file = Path.exists, Path.is_file
    monkeypatch.setattr(Path, "exists", lambda self, **kwargs: self == removed or exists(self, **kwargs))
    monkeypatch.setattr(Path, "is_file", lambda self, **kwargs: self == removed or is_file(self, **kwargs))

    resolved = resolve_model_call_payloads(trajectory, [tmp_path])

    assert [call["request"] is not None for call in resolved["model_calls"]] == [True, True, False, False]


@pytest.mark.parametrize("schema_version", ["1.0", "2.0"])
@pytest.mark.parametrize("capture_format", ["full", "delta"])
async def test_a_referenced_row_enriched_again_inline_keeps_nothing_in_the_capture_it_deletes(
    tmp_path: Path, capture_format: str, schema_version: str
) -> None:
    """Enriching a row collected with ``model_call_payloads: reference`` again, inline and deleting the capture,
    leaves no reference to the deleted capture: the turns get their questions back from the copied requests."""
    _capture_session(CaptureStore(tmp_path, capture_format=capture_format), "0-0", 3)
    options = dict(capture_dirs=[tmp_path], observability_enabled=True, trajectory_schema_version=schema_version)
    referenced, inline = _record(3), _record(3)
    await enrich_run_result(_row(), referenced, model_call_payloads="reference", **options)
    await enrich_run_result(_row(), inline, **options)
    assert all(turn.get("payload_ref") for turn in referenced["ng_trajectory"]["turns"])

    snapshot = await _enrich_run_result(_row(), referenced, delete_capture=True, **options)

    trajectory = referenced["ng_trajectory"]
    assert not any("payload_ref" in entry for entry in [*trajectory["model_calls"], *trajectory["turns"]])
    assert [turn["question"] for turn in trajectory["turns"]] == [
        turn["question"] for turn in inline["ng_trajectory"]["turns"]
    ]
    assert snapshot is not None


async def test_a_reference_left_on_a_row_enriched_again_inline_keeps_its_capture(tmp_path: Path) -> None:
    _capture_session(CaptureStore(tmp_path, capture_format="delta"), "0-0", 3)
    options = dict(capture_dirs=[tmp_path], observability_enabled=True)
    record = _record(3)
    await enrich_run_result(_row(), record, model_call_payloads="reference", **options)
    # A turn whose call this capture no longer holds.
    gone = {"capture_file": "0-0.capture.jsonl", "call_index": 7, "model_call_id": "gone"}
    record["ng_trajectory"]["turns"].append(
        {**record["ng_trajectory"]["turns"][-1], "turn_no": 9, "payload_ref": gone}
    )

    snapshot = await _enrich_run_result(_row(), record, delete_capture=True, **options)

    assert snapshot is None
    assert record["ng_trajectory"]["turns"][-1]["payload_ref"] == gone
