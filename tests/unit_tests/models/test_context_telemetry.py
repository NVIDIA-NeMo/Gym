# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import fcntl
import json
import time
from pathlib import Path

from nemo_gym.models.context_telemetry import (
    TELEMETRY_FILENAME,
    ContextTelemetryTracker,
    extract_usage,
    summarize_capture_dir,
)
from nemo_gym.models.model_call_capture import CaptureStore, _record
from nemo_gym.trajectory.model_call_record import build_model_call_record


def _responses_exchange(
    *,
    model: str,
    input_tokens: int,
    output_tokens: int = 200,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
    effort: str | None = None,
    agent_kind: str = "pi",
    error_category: str | None = None,
) -> dict:
    req: dict = {"model": model}
    if effort is not None:
        req["reasoning"] = {"effort": effort}
    return {
        "dialect": "responses",
        "agent_kind": agent_kind,
        "error_category": error_category,
        "request": req,
        "response": {
            "model": model,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "input_tokens_details": {"cached_tokens": cached_tokens},
                "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        },
    }


def test_extract_usage_all_dialects() -> None:
    resp = extract_usage(
        _responses_exchange(model="m", input_tokens=1000, output_tokens=50, cached_tokens=800, reasoning_tokens=20)
    )
    assert resp is not None
    assert (resp.input_tokens, resp.output_tokens, resp.cached_tokens, resp.reasoning_tokens) == (1000, 50, 800, 20)

    chat = extract_usage(
        {
            "response": {
                "usage": {
                    "prompt_tokens": 2000,
                    "completion_tokens": 120,
                    "prompt_tokens_details": {"cached_tokens": 1500},
                    "completion_tokens_details": {"reasoning_tokens": 40},
                }
            }
        }
    )
    assert chat is not None
    assert (chat.input_tokens, chat.output_tokens, chat.cached_tokens, chat.reasoning_tokens) == (2000, 120, 1500, 40)

    anth = extract_usage(
        {
            "response": {
                "usage": {
                    "input_tokens": 300,
                    "cache_read_input_tokens": 900,
                    "cache_creation_input_tokens": 100,
                    "output_tokens": 80,
                }
            }
        }
    )
    assert anth is not None
    assert (anth.input_tokens, anth.output_tokens, anth.cached_tokens) == (1300, 80, 900)


def test_empty_or_failed_calls_report_null_instead_of_zero() -> None:
    tracker = ContextTelemetryTracker(summary_path=None, emit_logs=False)
    tracker.record_exchange(
        "0-0",
        {"dialect": "responses", "status_code": 401, "request": {"model": "model-a"}, "response": None},
    )
    snap = tracker.snapshot()
    assert snap["total_turns"] == 1
    assert snap["total_usage_turns"] == 0
    assert snap["peak_input_tokens_max"] is None
    assert snap["peak_input_tokens_p50"] is None
    assert snap["peak_input_tokens_p95"] is None
    assert snap["cache_hit_rate"] is None
    r0 = snap["rollouts"]["0-0"]
    assert r0["peak_input_tokens"] is None
    assert r0["mean_input_tokens"] is None
    assert r0["cache_hit_rate"] is None
    assert len(r0["timeline"]) == 1
    assert r0["timeline"][0]["status_code"] == 401
    assert r0["timeline"][0]["input_tokens"] is None


def test_context_drop_vs_explicit_compaction_and_model_effort_switch_tracking(tmp_path: Path) -> None:
    summary_path = tmp_path / TELEMETRY_FILENAME
    tracker = ContextTelemetryTracker(
        summary_path=summary_path,
        compaction_min_tokens=10_000,
        compaction_drop_ratio=0.20,
        flush_interval_seconds=0.0,
        emit_logs=False,
    )

    # Rollout 1: grows to 80k, drops heuristically to 32k, switches model and effort, then explicit compaction
    tracker.record_exchange(
        "0-0", _responses_exchange(model="model-a", effort="max", input_tokens=20_000, cached_tokens=10_000)
    )
    tracker.record_exchange(
        "0-0", _responses_exchange(model="model-a", effort="max", input_tokens=80_000, cached_tokens=60_000)
    )
    tracker.record_exchange(
        "0-0", _responses_exchange(model="model-a", effort="max", input_tokens=32_000, cached_tokens=5_000)
    )
    # Separate session (subagent) with small context must not count as a main-session context drop
    subagent_ex = _responses_exchange(model="model-a", effort="max", input_tokens=5_000, cached_tokens=0)
    subagent_ex["client_session_id"] = "subagent-1"
    tracker.record_exchange("0-0", subagent_ex)
    tracker.record_exchange(
        "0-0", _responses_exchange(model="model-b", effort="high", input_tokens=40_000, cached_tokens=20_000)
    )
    explicit_ex = _responses_exchange(model="model-a", effort="max", input_tokens=20_000, cached_tokens=2_000)
    explicit_ex["request"]["input"] = [{"type": "compaction", "id": "cmp_1"}]
    tracker.record_exchange("0-0", explicit_ex)

    # Rollout 2: hits context_length_exceeded
    tracker.record_exchange(
        "1-0",
        _responses_exchange(
            model="model-a",
            effort="max",
            input_tokens=150_000,
            cached_tokens=140_000,
            agent_kind="codex",
            error_category="context_length_exceeded",
        ),
    )

    snap = tracker.snapshot()
    assert snap["rollout_count"] == 2
    assert snap["total_turns"] == 7
    assert snap["peak_input_tokens_max"] == 150_000
    assert snap["total_context_drops"] == 2
    assert snap["total_compactions"] == 1
    assert snap["rollouts_with_compaction"] == 1
    assert snap["total_tokens_reclaimed"] == 20_000
    assert snap["total_context_length_exceeded"] == 1
    assert snap["total_model_switches"] == 2
    assert snap["total_effort_switches"] == 2

    r0 = snap["rollouts"]["0-0"]
    assert r0["peak_input_tokens"] == 80_000
    assert r0["last_input_tokens"] == 20_000
    assert r0["context_drop_count"] == 2
    assert r0["context_drop_events"][0]["turn"] == 3
    assert r0["context_drop_events"][0]["dropped_tokens"] == 48_000
    assert r0["compaction_count"] == 1
    assert r0["compaction_events"][0]["source"] == "responses_compaction_item"
    assert len(r0["timeline"]) == 6
    assert r0["models_used"] == ["model-a", "model-b"]
    assert r0["model_switch_count"] == 2
    assert r0["effort_switch_count"] == 2
    assert r0["by_model"]["model-a"]["turns"] == 5
    assert r0["by_model"]["model-b"]["turns"] == 1

    # Atomic summary file written and valid JSON
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk["total_context_drops"] == 2
    assert on_disk["total_compactions"] == 1
    assert on_disk["by_model"]["model-b"]["turns"] == 1


def test_model_call_capture_record_updates_telemetry_and_offline_summary(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path)
    req1 = json.dumps({"model": "model-a", "reasoning": {"effort": "max"}}).encode("utf-8")
    resp1 = {
        "model": "model-a",
        "usage": {"input_tokens": 50_000, "output_tokens": 300, "input_tokens_details": {"cached_tokens": 40_000}},
    }
    req2 = json.dumps({"model": "model-a", "reasoning": {"effort": "max"}}).encode("utf-8")
    resp2 = {
        "model": "model-a",
        "usage": {"input_tokens": 25_000, "output_tokens": 200, "input_tokens_details": {"cached_tokens": 5_000}},
    }

    _record(
        store,
        "responses",
        "policy_model",
        req1,
        rollout_id="4-0",
        model_call_id="c1",
        started_at=1.0,
        completed_at=2.0,
        response_body=resp1,
        status_code=200,
        error_category=None,
        latency_ms=1000.0,
    )
    _record(
        store,
        "responses",
        "policy_model",
        req2,
        rollout_id="4-0",
        model_call_id="c2",
        started_at=3.0,
        completed_at=4.0,
        response_body=resp2,
        status_code=200,
        error_category=None,
        latency_ms=900.0,
    )
    store.telemetry.flush()

    live_path = tmp_path / TELEMETRY_FILENAME
    assert live_path.exists()
    live = json.loads(live_path.read_text(encoding="utf-8"))
    assert live["total_context_drops"] == 1
    assert live["total_compactions"] == 0
    assert live["rollouts"]["4-0"]["peak_input_tokens"] == 50_000
    assert live["rollouts"]["4-0"]["total_tokens_dropped"] == 25_000
    assert len(live["rollouts"]["4-0"]["timeline"]) == 2

    offline = summarize_capture_dir(tmp_path)
    assert offline["total_context_drops"] == 1
    assert offline["rollouts"]["4-0"]["peak_input_tokens"] == 50_000
    assert offline["rollouts"]["4-0"]["total_tokens_dropped"] == 25_000


def test_compaction_id_deduplication_across_replayed_turns() -> None:
    tracker = ContextTelemetryTracker(summary_path=None, emit_logs=False)

    # Turn 1: model produces a compaction item in response.output
    t1 = _responses_exchange(model="model-a", input_tokens=60_000)
    t1["response"]["output"] = [{"type": "compaction", "id": "cmp_001"}]
    tracker.record_exchange("0-0", t1)

    # Turn 2 & Turn 3: client replays the same compaction item in request.input
    for inp in (25_000, 30_000):
        tx = _responses_exchange(model="model-a", input_tokens=inp)
        tx["request"]["input"] = [{"type": "compaction", "id": "cmp_001"}]
        tracker.record_exchange("0-0", tx)

    snap = tracker.snapshot()
    assert snap["total_compactions"] == 1
    assert snap["rollouts"]["0-0"]["compaction_count"] == 1


def test_gateway_layer_model_switch_and_failed_switch_distinction(tmp_path: Path) -> None:
    summary_path = tmp_path / TELEMETRY_FILENAME
    tracker = ContextTelemetryTracker(
        summary_path=summary_path,
        flush_interval_seconds=60.0,
        emit_logs=False,
    )

    # Gateway routing (gateway router): request.model stays virtual group name,
    # while response.model switches between cheap and strong backend models.
    g1 = {
        "dialect": "responses",
        "status_code": 200,
        "request": {"model": "router/auto", "reasoning": {"effort": "max"}},
        "response": {
            "model": "model-a",
            "usage": {"input_tokens": 12_000, "output_tokens": 100},
        },
    }
    # Failed attempt to strong model (HTTP 401, no response)
    g2_fail = {
        "dialect": "responses",
        "status_code": 401,
        "error_category": "auth_error",
        "request": {"model": "model-b", "reasoning": {"effort": "high"}},
        "response": None,
    }
    # Successful gateway switch to strong model
    g3 = {
        "dialect": "responses",
        "status_code": 200,
        "request": {"model": "router/auto", "reasoning": {"effort": "high"}},
        "response": {
            "model": "model-b",
            "usage": {"input_tokens": 14_000, "output_tokens": 200},
        },
    }
    # Back to cheap model via gateway
    g4 = {
        "dialect": "responses",
        "status_code": 200,
        "request": {"model": "router/auto", "reasoning": {"effort": "max"}},
        "response": {
            "model": "model-a",
            "usage": {"input_tokens": 16_000, "output_tokens": 150},
        },
    }
    for ex in (g1, g2_fail, g3, g4):
        tracker.record_exchange("0-0", ex)

    # Explicit flush persists all 4 calls even when flush_interval_seconds=60
    tracker.flush()
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk["total_turns"] == 4
    # Attempted switches: model-a -> model-b (401) -> model-b (200, same) -> model-a = 2 attempted, 2 successful
    assert on_disk["total_model_switches"] == 2
    assert on_disk["total_successful_model_switches"] == 2
    assert on_disk["total_effort_switches"] == 2
    assert on_disk["total_successful_effort_switches"] == 2
    assert set(on_disk["by_model"].keys()) == {"model-a", "model-b"}
    # Turn 4 (router/auto -> model-a after router/auto -> model-b) is attributed to gateway
    events = on_disk["rollouts"]["0-0"]["model_switch_events"]
    assert events[-1]["routing_layer"] == "gateway"

    # Reverse gateway switch (auto->GPT then auto->auto) must still be attributed to gateway, not harness
    t_rev = ContextTelemetryTracker(summary_path=None, emit_logs=False)
    t_rev.record_exchange("2-0", g3)
    t_rev.record_exchange(
        "2-0",
        {
            "dialect": "responses",
            "status_code": 200,
            "request": {"model": "router/auto"},
            "response": {"model": "router/auto", "usage": {"input_tokens": 15_000, "output_tokens": 50}},
        },
    )
    rev_ev = t_rev.snapshot()["rollouts"]["2-0"]["model_switch_events"][0]
    assert rev_ev["routing_layer"] == "gateway"

    # Now test A(200) -> B(401) -> A(200): 2 attempted switches, 0 successful switches!
    t2 = ContextTelemetryTracker(summary_path=None, emit_logs=False)
    t2.record_exchange("1-0", g1)
    t2.record_exchange("1-0", g2_fail)
    t2.record_exchange("1-0", g4)
    snap2 = t2.snapshot()
    assert snap2["total_model_switches"] == 2
    assert snap2["total_successful_model_switches"] == 0
    assert snap2["total_effort_switches"] == 2
    assert snap2["total_successful_effort_switches"] == 0


def test_subagent_session_isolated_from_main_session_model_switches() -> None:
    tracker = ContextTelemetryTracker(summary_path=None, emit_logs=False)

    m1 = _responses_exchange(model="model-a", effort="max", input_tokens=10_000)
    m1["client_session_id"] = "main"
    c1 = _responses_exchange(model="model-b", effort="low", input_tokens=4_000)
    c1["client_session_id"] = "child-subagent"
    m2 = _responses_exchange(model="model-a", effort="max", input_tokens=12_000)
    m2["client_session_id"] = "main"

    tracker.record_exchange("0-0", m1)
    tracker.record_exchange("0-0", c1)
    tracker.record_exchange("0-0", m2)

    snap = tracker.snapshot()
    assert snap["total_model_switches"] == 0
    assert snap["total_successful_model_switches"] == 0
    assert snap["total_effort_switches"] == 0
    assert snap["total_successful_effort_switches"] == 0
    assert set(snap["by_model"].keys()) == {"model-a", "model-b"}


def test_multiple_capture_stores_merge_without_overwriting(tmp_path: Path) -> None:
    store_a = CaptureStore(tmp_path)
    store_b = CaptureStore(tmp_path)

    req_a = json.dumps({"model": "model-a"}).encode("utf-8")
    resp_a = {"model": "model-a", "usage": {"input_tokens": 12_000, "output_tokens": 100}}
    req_b = json.dumps({"model": "model-b"}).encode("utf-8")
    resp_b = {"model": "model-b", "usage": {"input_tokens": 18_000, "output_tokens": 200}}

    _record(
        store_a,
        "responses",
        "server_a",
        req_a,
        rollout_id="0-0",
        model_call_id="a1",
        started_at=1.0,
        completed_at=2.0,
        response_body=resp_a,
        status_code=200,
        error_category=None,
        latency_ms=500.0,
    )
    _record(
        store_b,
        "responses",
        "server_b",
        req_b,
        rollout_id="1-0",
        model_call_id="b1",
        started_at=2.0,
        completed_at=3.0,
        response_body=resp_b,
        status_code=200,
        error_category=None,
        latency_ms=600.0,
    )
    # Also write a second turn for rollout 0-0 from store_b (simulating multi-worker)
    _record(
        store_b,
        "responses",
        "server_b",
        req_b,
        rollout_id="0-0",
        model_call_id="b2",
        started_at=3.0,
        completed_at=4.0,
        response_body=resp_b,
        status_code=200,
        error_category=None,
        latency_ms=700.0,
    )
    store_b.telemetry.flush()

    on_disk = json.loads((tmp_path / TELEMETRY_FILENAME).read_text(encoding="utf-8"))
    assert set(on_disk["rollouts"].keys()) == {"0-0", "1-0"}
    assert on_disk["rollouts"]["0-0"]["turn_count"] == 2
    assert on_disk["rollouts"]["0-0"]["model_switch_count"] == 1
    assert on_disk["rollouts"]["1-0"]["turn_count"] == 1
    assert on_disk["total_turns"] == 3

    # Flush store_a, then delete the raw capture file and trigger a final flush on store_a
    # (simulating atexit after capture cleanup). Store A must not overwrite the 2-turn merged
    # rollout 0-0 with its partial 1-turn local state.
    store_a.telemetry.flush()
    snap_id = store_b.capture_identity("0-0")
    assert snap_id is not None
    assert store_b.delete_capture_if_unchanged("0-0", snap_id) is True
    assert not (tmp_path / "0-0.capture.jsonl").exists()

    store_a.telemetry.flush()
    after_cleanup = json.loads((tmp_path / TELEMETRY_FILENAME).read_text(encoding="utf-8"))
    assert after_cleanup["rollouts"]["0-0"]["turn_count"] == 2
    assert after_cleanup["rollouts"]["0-0"]["model_switch_count"] == 1
    assert after_cleanup["total_turns"] == 3


def test_extract_usage_mixed_chat_anthropic_and_unknown_cache_matches_model_call_record() -> None:
    mixed_usage = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cache_read_input_tokens": 80,
    }
    mixed_exchange = {
        "dialect": "chat_completions",
        "model_call_id": "m1",
        "request": {"model": "gateway-model"},
        "response": {"model": "gateway-model", "usage": mixed_usage, "choices": []},
    }
    usage = extract_usage(mixed_exchange)
    record = build_model_call_record(mixed_exchange, call_index=0)
    assert usage is not None
    assert usage.input_tokens == record.tokens_in == 100
    assert usage.output_tokens == record.tokens_out == 20
    assert usage.cached_tokens == record.cached_tokens == 80

    # Missing cache fields must remain None (unknown) rather than 0, and must not dilute cache_hit_rate.
    unknown_cache_exchange = {
        "dialect": "responses",
        "request": {"model": "gateway-model"},
        "response": {"model": "gateway-model", "usage": {"input_tokens": 400, "output_tokens": 40}},
    }
    unknown_usage = extract_usage(unknown_cache_exchange)
    assert unknown_usage is not None
    assert unknown_usage.cached_tokens is None

    tracker_unknown = ContextTelemetryTracker(summary_path=None, emit_logs=False)
    tracker_unknown.record_exchange("r-unk", unknown_cache_exchange)
    snap_unk = tracker_unknown.snapshot()
    assert snap_unk["cache_hit_rate"] is None
    assert snap_unk["rollouts"]["r-unk"]["cache_hit_rate"] is None
    assert snap_unk["rollouts"]["r-unk"]["timeline"][0]["cached_tokens"] is None
    assert snap_unk["by_model"]["gateway-model"]["cache_hit_rate"] is None

    # Mixing measured + unmeasured turns computes cache_hit_rate over measured input tokens only.
    tracker_mixed = ContextTelemetryTracker(summary_path=None, emit_logs=False)
    tracker_mixed.record_exchange("r-mix", mixed_exchange)
    tracker_mixed.record_exchange("r-mix", unknown_cache_exchange)
    snap_mix = tracker_mixed.snapshot()
    assert snap_mix["total_input_tokens"] == 500
    assert snap_mix["total_cache_measured_input_tokens"] == 100
    assert snap_mix["total_cached_tokens"] == 80
    assert snap_mix["cache_hit_rate"] == 0.8
    assert snap_mix["rollouts"]["r-mix"]["cache_hit_rate"] == 0.8
    assert snap_mix["by_model"]["gateway-model"]["cache_hit_rate"] == 0.8


def test_verifier_call_isolated_from_policy_switches_and_context_drops() -> None:
    tracker = ContextTelemetryTracker(
        summary_path=None,
        compaction_min_tokens=16_000,
        compaction_drop_ratio=0.20,
        emit_logs=False,
    )
    policy_call = _responses_exchange(model="policy-model", input_tokens=40_000, cached_tokens=30_000, effort="high")
    judge_call = _responses_exchange(model="judge-model", input_tokens=2_000, cached_tokens=0, effort="low")
    judge_call["verifier_invocation_id"] = "ver-1"
    judge_call["agent_kind"] = None

    tracker.record_exchange("r-ver", policy_call)
    tracker.record_exchange("r-ver", judge_call)

    snap = tracker.snapshot()
    rollout = snap["rollouts"]["r-ver"]
    assert rollout["turn_count"] == 2
    assert rollout["total_input_tokens"] == 42_000
    assert set(rollout["by_model"].keys()) == {"policy-model", "judge-model"}
    assert rollout["model_switch_count"] == 0
    assert rollout["successful_model_switch_count"] == 0
    assert rollout["effort_switch_count"] == 0
    assert rollout["context_drop_count"] == 0
    assert [t["call_owner"] for t in rollout["timeline"]] == ["policy", "verifier"]


def test_delta_and_full_capture_formats_produce_identical_telemetry(tmp_path: Path) -> None:
    full_dir = tmp_path / "full"
    delta_dir = tmp_path / "delta"
    store_full = CaptureStore(full_dir, capture_format="full")
    store_delta = CaptureStore(delta_dir, capture_format="delta")

    req1 = json.dumps(
        {
            "model": "model-a",
            "reasoning": {"effort": "high"},
            "input": [{"role": "user", "content": "step 1"}],
        }
    ).encode("utf-8")
    resp1 = {
        "model": "model-a",
        "usage": {"input_tokens": 20_000, "output_tokens": 200, "input_tokens_details": {"cached_tokens": 10_000}},
    }
    req2 = json.dumps(
        {
            "model": "model-a",
            "reasoning": {"effort": "high"},
            "input": [
                {"role": "user", "content": "step 1"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "step 2"},
            ],
        }
    ).encode("utf-8")
    resp2 = {
        "model": "model-a",
        "usage": {"input_tokens": 24_000, "output_tokens": 250, "input_tokens_details": {"cached_tokens": 18_000}},
    }

    for store in (store_full, store_delta):
        _record(
            store,
            "responses",
            "policy_model",
            req1,
            rollout_id="7-0",
            model_call_id="c1",
            started_at=1.0,
            completed_at=2.0,
            response_body=resp1,
            status_code=200,
            error_category=None,
            latency_ms=500.0,
        )
        _record(
            store,
            "responses",
            "policy_model",
            req2,
            rollout_id="7-0",
            model_call_id="c2",
            started_at=3.0,
            completed_at=4.0,
            response_body=resp2,
            status_code=200,
            error_category=None,
            latency_ms=600.0,
        )

    summary_full = summarize_capture_dir(full_dir)
    summary_delta = summarize_capture_dir(delta_dir)
    assert summary_delta["rollouts"]["7-0"]["timeline"] == summary_full["rollouts"]["7-0"]["timeline"]
    assert [t["effort"] for t in summary_delta["rollouts"]["7-0"]["timeline"]] == ["high", "high"]
    assert summary_delta["by_effort"] == summary_full["by_effort"]
    assert summary_delta["by_effort"]["high"]["turns"] == 2
    assert summary_delta["total_effort_switches"] == 0


def test_record_does_not_block_or_hold_claim_when_telemetry_lock_is_held(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path)
    lock_path = tmp_path / f".{TELEMETRY_FILENAME}.lock"
    req = json.dumps({"model": "model-a"}).encode("utf-8")
    resp = {"model": "model-a", "usage": {"input_tokens": 10_000, "output_tokens": 100}}

    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            store.mark_pending("r-lock", "c1")
            t0 = time.monotonic()
            _record(
                store,
                "responses",
                "policy_model",
                req,
                rollout_id="r-lock",
                model_call_id="c1",
                started_at=1.0,
                completed_at=2.0,
                response_body=resp,
                status_code=200,
                error_category=None,
                latency_ms=100.0,
            )
            elapsed = time.monotonic() - t0
            assert elapsed < 0.5
            assert store.has_pending("r-lock") is False
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    store.telemetry.flush()
    on_disk = json.loads((tmp_path / TELEMETRY_FILENAME).read_text(encoding="utf-8"))
    assert on_disk["rollouts"]["r-lock"]["turn_count"] == 1
