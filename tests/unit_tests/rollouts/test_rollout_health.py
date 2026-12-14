# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import gc
import hashlib
import json
import os
import sys
import tracemalloc
from asyncio import Future
from copy import deepcopy
from pathlib import Path
from threading import get_ident

import orjson
import pytest

import nemo_gym.cli.eval as cli_eval
import nemo_gym.cli.main as cli_main
import nemo_gym.rollouts.health.checks as health_checks
import nemo_gym.rollouts.rollout_collection as rollout_collection
import nemo_gym.rollouts.rollout_health as health
from nemo_gym.core.failure_kinds import VERIFIER_ERROR
from nemo_gym.core.responses_api_types import NeMoGymChatCompletion, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.metrics.reward_profile import compute_aggregate_metrics
from nemo_gym.models.capture_format import opening_key
from nemo_gym.models.chat_completions_converter import ChatCompletionsConverter
from nemo_gym.rollouts import trajectory_builder
from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig, RolloutCollectionHelper, _CompletedRollout
from nemo_gym.rollouts.rollout_health import CHECK_REGISTRY, RolloutStore, run_health_checks
from nemo_gym.rollouts.rollout_recovery import RunManifest
from nemo_gym.trajectory.model_call_record import build_model_call_record
from nemo_gym.trajectory.trajectory_record import AgentInvocation, TrajectoryModelCall, TrajectoryRecord


MODEL_CALL_CHECKS = {
    "model_call_zero_completion_tokens",
    "model_call_missing_token_counts",
    "trajectory_capture_mismatch",
    "rollout_token_count_mismatch",
    "model_call_runaway_generation",
}
RUNNER_CHECKS = {"check_execution_error", "record_unreadable"}
# Unlike the bound-call checks, this one reads the captured calls directly, so it
# is unobserved only when no canonical call exists -- not when none of them bind.
NO_CANONICAL_CALL_CHECKS = MODEL_CALL_CHECKS | {"rollout_ended_on_failed_model_call"}


def _record(
    task: int,
    rollout: int,
    *,
    answer: str | None = "ok",
    refs: list[dict] | None = None,
    include_turn: bool = True,
    include_response_output: bool = True,
    usage: dict | None = None,
) -> dict:
    model_refs = refs if refs is not None else [{"model_call_id": "c1"}]
    trajectory = {
        "task_id": str(task),
        "rollout_id": f"{task}-{rollout}",
        "turns": [],
        "model_calls": [],
    }
    if include_turn:
        trajectory["turns"] = [
            {
                "invocation_id": "root",
                "task_id": str(task),
                "rollout_id": f"{task}-{rollout}",
                "turn_no": 1,
                "timestamp": 1.0,
                "answer": answer,
                "step_count": 1,
                "model_calls": model_refs,
            }
        ]
    response = {
        "output": (
            [{"type": "message", "role": "assistant", "content": answer or ""}] if include_response_output else []
        )
    }
    if usage is not None:
        response["usage"] = usage
    return {
        "_ng_task_index": task,
        "_ng_rollout_index": rollout,
        "response": response,
        "ng_trajectory": trajectory,
    }


def _call(**updates) -> dict:
    call = {
        "call_index": 0,
        "model_call_id": "c1",
        "response_id": "r1",
        "status_code": 200,
        "response_status": "completed",
        "finish_reason": "stop",
        "tokens_in": 3,
        "tokens_out": 2,
        "request": {"input": "question"},
        "response": {"output_text": "ok"},
    }
    call.update(updates)
    return call


def _trajectory_call(call: dict) -> dict:
    return {
        "model_call_id": call.get("model_call_id"),
        "client_session_id": call.get("client_session_id"),
        "started_at": call.get("started_at"),
        "request": call.get("request"),
        "response": call.get("response"),
        "response_metadata": {
            "response_id": call.get("response_id"),
            "model_ref": call.get("model_ref"),
            "status_code": call.get("status_code"),
            "response_status": call.get("response_status"),
            "finish_reason": call.get("finish_reason"),
            "error_category": call.get("error_category"),
            "upstream_attempted": call.get("upstream_attempted"),
            "upstream_status_code": call.get("upstream_status_code"),
            "local_response_reason": call.get("local_response_reason"),
        },
        "token_stats": {
            "prompt_tokens": call.get("tokens_in"),
            "completion_tokens": call.get("tokens_out"),
        },
    }


def _write_fixture(root: Path, rows: list[tuple[dict, list[dict]]]) -> Path:
    rollout_path = root / "rollouts.jsonl"
    with rollout_path.open("wb") as rollouts:
        for record, calls in rows:
            stored = deepcopy(record)
            stored["ng_trajectory"]["model_calls"] = [_trajectory_call(call) for call in calls]
            rollouts.write(orjson.dumps(stored, option=orjson.OPT_APPEND_NEWLINE))
    return rollout_path


def test_check_ids_encode_subject_without_replacing_evaluation_scope() -> None:
    assert all(spec.id.startswith(f"{spec.subject.value}_") for spec in CHECK_REGISTRY)
    by_id = {spec.id: spec for spec in CHECK_REGISTRY}
    assert by_id["rollout_ended_on_failed_model_call"].evaluation_scope == health.CheckScope.ROLLOUT
    assert by_id["rollout_ended_on_failed_model_call"].subject == health.CheckSubject.ROLLOUT
    assert by_id["task_consistently_unhealthy"].evaluation_scope == health.CheckScope.TASK
    assert by_id["task_consistently_unhealthy"].subject == health.CheckSubject.TASK
    assert by_id["trajectory_capture_mismatch"].reads == frozenset(
        {health.CheckInput.RECORD, health.CheckInput.TRAJECTORY, health.CheckInput.OWNED_MODEL_CALLS}
    )
    assert by_id["agent_turn_hollow"].reads == frozenset(
        {health.CheckInput.RECORD, health.CheckInput.TRAJECTORY, health.CheckInput.AGENT_TURNS}
    )
    assert by_id["rollout_token_count_mismatch"].reads == frozenset(
        {health.CheckInput.RECORD, health.CheckInput.TRAJECTORY, health.CheckInput.OWNED_MODEL_CALLS}
    )
    with pytest.raises(ValueError, match="cannot read both"):
        health.CheckSpec(
            id="model_call_invalid_binding_inputs",
            evaluation_scope=health.CheckScope.ROLLOUT,
            subject=health.CheckSubject.MODEL_CALL,
            reads=frozenset({health.CheckInput.BOUND_CALLS, health.CheckInput.OWNED_MODEL_CALLS}),
        )


def test_invocation_owned_calls_are_observed_without_turns(tmp_path: Path) -> None:
    record = _record(0, 0, include_turn=False)
    record["ng_trajectory"]["invocations"] = [
        {"kind": "agent_invocation", "invocation_id": "root", "model_calls": [{"model_call_id": "c1"}]}
    ]
    record["ng_trajectory"]["gaps"] = [{"code": "turns_unavailable"}]
    rollout_path = _write_fixture(tmp_path, [(record, [_call()])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    invocation_checks = {
        "model_call_zero_completion_tokens",
        "model_call_missing_token_counts",
        "trajectory_capture_mismatch",
        "model_call_runaway_generation",
    }
    assert not invocation_checks & set(digest.unobserved)
    assert set(digest.unobserved) == {
        "rollout_missing_agent_turns",
        "agent_turn_hollow",
        "rollout_token_count_mismatch",
    }
    assert digest.verdict == "unobserved"


@pytest.mark.parametrize(
    "check,refs,call",
    [
        ("model_call_zero_completion_tokens", [{"model_call_id": "c1"}], _call(tokens_out=0)),
        ("model_call_missing_token_counts", [{"model_call_id": "c1"}], _call(tokens_out=None)),
        ("trajectory_capture_mismatch", [{"model_call_id": "missing"}], _call()),
        ("model_call_runaway_generation", [{"model_call_id": "c1"}], _call(finish_reason="length", response={})),
    ],
)
def test_invocation_owned_call_checks_fire_without_turns(
    tmp_path: Path, check: str, refs: list[dict], call: dict
) -> None:
    record = _record(0, 0, include_turn=False)
    record["ng_trajectory"]["invocations"] = [
        {"kind": "agent_invocation", "invocation_id": "root", "model_calls": refs}
    ]
    record["ng_trajectory"]["gaps"] = [{"code": "turns_unavailable"}]
    rollout_path = _write_fixture(tmp_path, [(record, [call])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert check in {finding.check for finding in digest.findings}
    assert digest.verdict == "unhealthy"


def test_turn_and_invocation_reference_evaluate_one_call(tmp_path: Path) -> None:
    model_ref = {"type": "responses_api_models", "name": "policy_model"}
    record = _record(0, 0, refs=[{"model_ref": model_ref, "response_id": "r1"}])
    record["ng_trajectory"]["invocations"] = [
        {"kind": "agent_invocation", "invocation_id": "root", "model_calls": [{"model_call_id": "c1"}]}
    ]
    rollout_path = _write_fixture(
        tmp_path,
        [(record, [_call(model_ref=model_ref, tokens_out=0, status_code=500)])],
    )

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert [finding.check for finding in digest.findings].count("model_call_zero_completion_tokens") == 1


def test_unbindable_turn_reference_does_not_shadow_invocation_reference(tmp_path: Path) -> None:
    record = _record(0, 0, refs=[{"model_call_id": "c1", "response_id": "stale-response"}])
    record["ng_trajectory"]["invocations"] = [
        {"kind": "agent_invocation", "invocation_id": "root", "model_calls": [{"model_call_id": "c1"}]}
    ]
    rollout_path = _write_fixture(tmp_path, [(record, [_call(tokens_out=0)])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert [finding.check for finding in digest.findings].count("trajectory_capture_mismatch") == 1
    failed = [finding for finding in digest.findings if finding.check == "model_call_zero_completion_tokens"]
    assert len(failed) == 1
    assert failed[0].locator == {"call_id": "c1"}


def test_task_no_successful_model_calls_remains_turn_bound(tmp_path: Path) -> None:
    rows = []
    for rollout_index in range(2):
        record = _record(8, rollout_index, usage={"input_tokens": 3, "output_tokens": 2})
        record["ng_trajectory"]["invocations"] = [
            {
                "kind": "agent_invocation",
                "invocation_id": "root",
                "model_calls": [{"model_call_id": "c1"}, {"model_call_id": "support"}],
            }
        ]
        rows.append(
            (
                record,
                [
                    _call(model_call_id="c1", status_code=500),
                    _call(model_call_id="support", response_id="support-response"),
                ],
            )
        )
    result = run_health_checks(_write_fixture(tmp_path, rows), workers=1)

    assert all(digest.successful_model_calls == 0 for digest in result.rollouts)
    assert "task_no_successful_model_calls" in result.summary["tasks"]["8"]["flags"]


def _scored_despite_failure_events(*kinds: str) -> dict:
    """Saved failure events as a server leaves them where it carried on past a failure, one per kind."""
    return {
        f"event-{index}": {
            "event_id": f"event-{index}",
            "boundary": "resources_server",
            "failure_kind": kind,
            "failure_reason": f"{kind} reason",
            "operation": "scored_despite_failure",
            "stage": "verification",
        }
        for index, kind in enumerate(kinds)
    }


def test_all_registered_semantic_checks_fire_on_synthetic_artifacts(tmp_path: Path) -> None:
    rows = [
        (_record(0, 0, include_turn=False, include_response_output=False), [_call()]),
        (_record(0, 1, include_turn=False, include_response_output=False), [_call()]),
        (_record(1, 0, answer=None), [_call()]),
        (
            _record(2, 0, usage={"input_tokens": 3, "output_tokens": 0}),
            [_call(tokens_out=0, response={"output_text": ""})],
        ),
        (_record(3, 0, usage=None), [_call(tokens_out=None)]),
        (_record(4, 0, refs=[{"model_call_id": "missing"}]), [_call()]),
        (
            _record(5, 0, usage={"input_tokens": 3, "output_tokens": 2}),
            [_call(status_code=500, error_category="upstream")],
        ),
        (_record(6, 0, usage={"input_tokens": 99, "output_tokens": 99}), [_call()]),
        (
            _record(7, 0, usage={"input_tokens": 3, "output_tokens": 2}),
            [_call(finish_reason="length", response={})],
        ),
        (_record(8, 0, usage={"input_tokens": 3, "output_tokens": 2}), [_call(status_code=500)]),
        (_record(8, 1, usage={"input_tokens": 3, "output_tokens": 2}), [_call(status_code=408)]),
    ]
    failed_tool = _record(9, 0)
    failed_tool["ng_trajectory"]["tool_calls"] = [
        {"invocation_id": "root", "tool_call_id": "t1", "output": "ripgrep execution failed: x", "tool_name": "grep"}
    ]
    rows.append((failed_tool, [_call()]))
    scored_despite_failure = _record(10, 0)
    scored_despite_failure["_ng_failure_events"] = _scored_despite_failure_events("judge_failed")
    rows.append((scored_despite_failure, [_call()]))
    verifier_error = _record(11, 0) | {"failure_kind": VERIFIER_ERROR, "mask_sample": True}
    rows.append((verifier_error, [_call()]))
    rows.append(deepcopy(rows[0]))
    rollout_path = _write_fixture(tmp_path, rows)

    result = run_health_checks(rollout_path, workers=2)

    assert set(result.summary["run"]["issues"]) == {spec.id for spec in CHECK_REGISTRY}
    # Run-scope checks judge the run accounting, not records; TestRunExcessiveFailuresCheck covers them.
    record_checks = [spec for spec in CHECK_REGISTRY if spec.evaluation_scope != health.CheckScope.RUN]
    assert all(result.summary["run"]["issues"][spec.id] > 0 for spec in record_checks if spec.id not in RUNNER_CHECKS)
    assert all(result.summary["run"]["issues"][check_id] == 0 for check_id in RUNNER_CHECKS)
    assert result.summary["tasks"]["0"]["flags"] == ["task_consistently_unhealthy"]
    assert "task_no_successful_model_calls" in result.summary["tasks"]["8"]["flags"]
    assert result.summary_path == tmp_path / "quality_summary.json"
    assert result.verdicts_path == tmp_path / "rollout_verdicts.jsonl"

    summary = json.loads(result.summary_path.read_text())
    assert set(summary) == {"run", "tasks"}
    verdict_rows = [json.loads(line) for line in result.verdicts_path.read_text().splitlines()]
    assert [(row["_ng_task_index"], row["_ng_rollout_index"]) for row in verdict_rows] == sorted(
        (record["_ng_task_index"], record["_ng_rollout_index"]) for record, _ in rows
    )
    assert set(verdict_rows[0]) == {
        "_ng_task_index",
        "_ng_rollout_index",
        "rollout_id",
        "verdict",
        "findings",
        "unobserved",
        "responses",
    }


@pytest.mark.parametrize("state", ["missing model calls", "missing bindings"])
def test_each_canonical_model_call_unobserved_state_is_not_unhealthy(tmp_path: Path, state: str) -> None:
    record = _record(0, 0)
    if state == "missing model calls":
        record["ng_trajectory"]["turns"][0]["model_calls"] = []
    else:
        record["ng_trajectory"]["turns"][0]["model_calls"] = []
        record["ng_trajectory"]["model_calls"] = [_trajectory_call(_call())]
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))

    result = run_health_checks(rollout_path, workers=1)

    [digest] = result.rollouts
    assert digest.verdict == "unobserved"
    expected = MODEL_CALL_CHECKS if state == "missing bindings" else NO_CANONICAL_CALL_CHECKS
    assert set(digest.unobserved) == expected
    assert not digest.findings
    assert result.summary["run"]["verdicts"] == {"healthy": 0, "unhealthy": 0, "unobserved": 1}


def test_missing_canonical_trajectory_makes_trajectory_checks_unobserved(tmp_path: Path) -> None:
    record = _record(0, 0)
    record.pop("ng_trajectory")
    record["ng_model_call_capture"] = {"calls": [_call()]}
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert digest.verdict == "unobserved"
    assert set(digest.unobserved) == {spec.id for spec in CHECK_REGISTRY if health.CheckInput.TRAJECTORY in spec.reads}
    assert not digest.capture_observed
    assert digest.model_calls == 0
    assert not digest.findings


async def test_health_on_and_off_leave_collection_and_metrics_byte_identical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    from types import SimpleNamespace
    from uuid import UUID

    from omegaconf import OmegaConf

    import nemo_gym.rollouts.rollout_recovery as recovery

    client = SimpleNamespace(
        global_config_dict=OmegaConf.create({"synthetic-agent": {"responses_api_agents": {"impl": {}}}})
    )
    monkeypatch.setattr(rollout_collection, "setup_server_client_utils", lambda *args, **kwargs: client)
    # Hold run identity fixed while comparing the effect of health checks.
    monkeypatch.setattr(recovery, "uuid4", lambda: UUID(int=1))
    monkeypatch.setattr(rollout_collection, "get_global_config_dict", lambda: {})
    source = {
        "responses_create_params": {"input": []},
        "agent_ref": {"name": "synthetic-agent"},
    }

    class GoldenHelper(RolloutCollectionHelper):
        def _run_examples_with_metadata(self, examples, *args, **kwargs):
            futures = []
            for example in examples:
                future = Future()
                future.set_result(
                    _CompletedRollout(
                        row=example,
                        result={
                            "response": {
                                "output": [
                                    {
                                        "type": "message",
                                        "role": "assistant",
                                        "content": [{"type": "output_text", "text": "ok"}],
                                    }
                                ],
                                "usage": {"input_tokens": 3, "output_tokens": 1},
                            },
                            "reward": 1.0,
                        },
                        rollout_latency_ms=None,
                    )
                )
                futures.append(future)
            return futures

        async def _call_aggregate_metrics(
            self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
        ):
            metrics_path = output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")
            metrics_path.write_bytes(orjson.dumps([{"key_metrics": {"reward": 1.0}}]))
            return metrics_path

    artifacts: dict[bool, dict[str, bytes]] = {}
    for disabled in (False, True):
        run_dir = tmp_path / ("off" if disabled else "on")
        run_dir.mkdir()
        input_path = run_dir / "input.jsonl"
        input_path.write_bytes(orjson.dumps(source, option=orjson.OPT_APPEND_NEWLINE))
        output_path = run_dir / "rollouts.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_path),
            output_jsonl_fpath=str(output_path),
            upload_rollouts=False,
            disable_health_check=disabled,
        )

        await GoldenHelper().run_from_config(config)
        stdout = capsys.readouterr().out

        artifacts[disabled] = {
            "materialized": config.materialized_jsonl_fpath.read_bytes(),
            "rollouts": output_path.read_bytes(),
            "failures": output_path.with_name("rollouts_failures.jsonl").read_bytes(),
            "metrics": output_path.with_name("rollouts_aggregate_metrics.json").read_bytes(),
        }
        summary = json.loads((run_dir / "quality_summary.json").read_text())["run"]["artifacts"]
        assert (summary["state"], summary["healthy"]) == (("disabled", None) if disabled else ("observed", True))
        assert (run_dir / "rollout_verdicts.jsonl").exists() is (not disabled)
        if not disabled:
            assert "Finished rollout collection" in stdout
            assert "Rollout health checks skipped" not in stdout

        if not disabled:
            assert stdout.rstrip().endswith(str(run_dir / "quality_summary.json"))
            assert stdout.index("Finished rollout collection") < stdout.index("run health (failures vs limit)")
            assert not caplog.records

    assert artifacts[False] == artifacts[True]

    failed_run_dir = tmp_path / "health-failure"
    failed_run_dir.mkdir()
    failed_input_path = failed_run_dir / "input.jsonl"
    failed_input_path.write_bytes(orjson.dumps(source, option=orjson.OPT_APPEND_NEWLINE))
    failed_output_path = failed_run_dir / "rollouts.jsonl"
    failed_config = RolloutCollectionConfig(
        input_jsonl_fpath=str(failed_input_path),
        output_jsonl_fpath=str(failed_output_path),
        upload_rollouts=False,
    )

    caller_thread = get_ident()
    health_thread = None

    def broken_health_check(*args, **kwargs):
        nonlocal health_thread
        health_thread = get_ident()
        raise RuntimeError("health failed")

    monkeypatch.setattr(health, "run_health_checks", broken_health_check)
    await GoldenHelper().run_from_config(failed_config)

    assert failed_output_path.exists()
    assert health_thread is not None
    assert health_thread != caller_thread
    assert "Rollout health checks failed after collection" in caplog.text


def test_health_check_cli_accepts_run_dir_workers_and_ignored_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received = {}

    def fake_health_check(
        run_dir,
        *,
        rollout_file=None,
        workers=None,
        ignored_checks=(),
        limits=None,
        json_output=False,
        model_call_capture_dir=None,
    ):
        received.update(
            run_dir=run_dir,
            rollout_file=rollout_file,
            workers=workers,
            ignored_checks=ignored_checks,
            json_output=json_output,
            model_call_capture_dir=model_call_capture_dir,
        )

    monkeypatch.setattr(cli_eval, "health_check_rollouts", fake_health_check)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gym",
            "eval",
            "health-check",
            str(tmp_path),
            "--rollouts-file",
            "evaluator_rollouts.jsonl",
            "--workers",
            "3",
            "--ignore-checks",
            "model_call_missing_token_counts,model_call_zero_completion_tokens",
            "--json",
        ],
    )

    cli_main.main()

    assert received == {
        "run_dir": str(tmp_path),
        "rollout_file": Path("evaluator_rollouts.jsonl"),
        "workers": 3,
        "ignored_checks": ["model_call_missing_token_counts", "model_call_zero_completion_tokens"],
        "json_output": True,
        "model_call_capture_dir": None,
    }


def test_health_check_json_output_is_machine_readable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(_record(0, 0), option=orjson.OPT_APPEND_NEWLINE))

    result = health.health_check_run_dir(tmp_path, workers=1, json_output=True)

    assert json.loads(capsys.readouterr().out) == result.summary


def test_invalid_canonical_trajectory_is_unreadable_without_fallback(tmp_path: Path) -> None:
    record = _record("task-a", "repeat-a")
    record["ng_trajectory"]["turns"] = ["malformed-turn"]
    record["ng_model_call_capture"] = {"calls": [_call()]}
    record["response"]["output"] = [{"role": "assistant", "content": "fallback answer"}]
    rollout_path = tmp_path / "stored.jsonl"
    rollout_path.write_bytes(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))

    result = run_health_checks(rollout_path, workers=1)

    [digest] = result.rollouts
    assert digest.verdict == "unhealthy"
    assert not digest.capture_observed
    assert digest.model_calls == 0
    assert [finding.check for finding in digest.findings] == ["record_unreadable"]
    assert digest.findings[0].detail["reason"] == "canonical trajectory is unreadable"
    assert set(digest.unobserved) == {spec.id for spec in CHECK_REGISTRY if health.CheckInput.TRAJECTORY in spec.reads}
    assert health_checks._nonempty(123) is False
    assert health_checks._call_ref_key({"response_id": "unqualified-response"}) is None
    assert health_checks._item_has_tool_call("bad") is False


def test_current_trajectory_turn_shape_recognizes_reasoning_and_function_calls(tmp_path: Path) -> None:
    trajectory = TrajectoryRecord.model_validate(
        {
            "task_id": "0",
            "rollout_id": "0-0",
            "turns": [
                {
                    "invocation_id": "root",
                    "task_id": "0",
                    "rollout_id": "0-0",
                    "turn_no": 1,
                    "timestamp": 1.0,
                    "answer": [
                        {
                            "type": "function_call",
                            "call_id": "tool-1",
                            "name": "tool",
                            "arguments": "{}",
                        }
                    ],
                    "reasoning_content": [
                        {
                            "type": "reasoning",
                            "id": "reasoning-1",
                            "summary": [{"type": "summary_text", "text": "thinking"}],
                        }
                    ],
                    "step_count": 1,
                    "model_calls": [{"model_call_id": "call-1"}],
                }
            ],
        }
    )
    record = {
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
        "response": {"output": []},
        "ng_trajectory": trajectory.model_dump(mode="json"),
    }
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))

    result = run_health_checks(rollout_path, workers=1)

    steps = health_checks._agent_steps(record["ng_trajectory"])
    assert len(steps) == 1
    assert steps[0].has_message and steps[0].has_tool_calls
    assert not any(finding.check == "agent_turn_hollow" for finding in result.rollouts[0].findings)


@pytest.mark.parametrize("item_type", sorted(health_checks._AGENT_TOOL_CALL_TYPES))
def test_canonical_turn_tool_call_types_count_as_agent_activity(item_type: str) -> None:
    assert health_checks._item_has_tool_call({"type": item_type})


def test_canonical_turn_refusal_counts_as_message_content() -> None:
    assert health_checks._nonempty({"type": "refusal", "refusal": "cannot comply"})


def test_trajectory_projection_failure_makes_trajectory_checks_unobserved(tmp_path: Path) -> None:
    record = _record(0, 0)
    record["ng_trajectory"]["turns"] = []
    record["ng_trajectory"]["gaps"] = [{"code": "trajectory_projection_failed", "detail": "ValidationError"}]
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert digest.verdict == "unobserved"
    assert set(digest.unobserved) == {spec.id for spec in CHECK_REGISTRY if health.CheckInput.TRAJECTORY in spec.reads}
    assert not digest.findings


def test_missing_canonical_turn_evidence_is_unobserved_not_missing(tmp_path: Path) -> None:
    record = _record(0, 0)
    record["ng_trajectory"]["turns"] = []
    record["ng_trajectory"]["gaps"] = [{"code": "turns_unavailable"}]
    rollout_path = _write_fixture(tmp_path, [(record, [])])

    verdict = run_health_checks(rollout_path, workers=1).rollouts[0]

    assert "rollout_missing_agent_turns" in verdict.unobserved
    assert "agent_turn_hollow" in verdict.unobserved
    assert not {"rollout_missing_agent_turns", "agent_turn_hollow"} & {item.check for item in verdict.findings}


def test_incomplete_canonical_model_call_evidence_is_unobserved_not_mismatched(tmp_path: Path) -> None:
    record = _record(0, 0)
    record["ng_trajectory"]["gaps"] = [{"code": "model_calls_unavailable"}]
    rollout_path = _write_fixture(tmp_path, [(record, [])])

    verdict = run_health_checks(rollout_path, workers=1).rollouts[0]

    assert "trajectory_capture_mismatch" in verdict.unobserved
    assert "trajectory_capture_mismatch" not in {item.check for item in verdict.findings}


def test_canonical_reference_contradiction_gap_is_a_finding(tmp_path: Path) -> None:
    record = _record(0, 0)
    record["ng_trajectory"]["turns"][0]["model_calls"] = []
    record["ng_trajectory"]["gaps"] = [
        {
            "code": "model_call_reference_conflict",
            "invocation_id": "inv-0",
            "detail": "call-conflict",
        }
    ]
    rollout_path = _write_fixture(tmp_path, [(record, [_call(model_call_id="call-other")])])

    verdict = run_health_checks(rollout_path, workers=1).rollouts[0]

    finding = next(item for item in verdict.findings if item.check == "trajectory_capture_mismatch")
    assert finding.locator == {"call_id": "call-conflict"}
    assert finding.detail["kind"] == "conflicting_call_ownership"
    assert finding.detail["observation_gap"] == "model_call_reference_conflict"


def test_ignored_check_is_excluded_from_execution_and_verdict(tmp_path: Path) -> None:
    rollout_path = _write_fixture(
        tmp_path,
        [(_record(0, 0, usage={"input_tokens": 3, "output_tokens": 0}), [_call(tokens_out=0)])],
    )

    result = run_health_checks(
        rollout_path,
        ignored_checks=["model_call_zero_completion_tokens"],
        workers=1,
    )

    [digest] = result.rollouts
    assert digest.verdict == "healthy"
    assert digest.unobserved == []
    assert not any(finding.check == "model_call_zero_completion_tokens" for finding in digest.findings)
    assert result.summary["run"]["ignored_checks"] == ["model_call_zero_completion_tokens"]
    assert result.summary["run"]["artifacts"]["coverage"]["model_call_zero_completion_tokens"] == {
        "evaluated": 0,
        "unobserved": 0,
        "ignored": 1,
    }
    assert "(ignored: model_call_zero_completion_tokens)" in health.format_health_report(result)


def test_ignored_failing_and_task_checks_do_not_emit_findings(tmp_path: Path) -> None:
    rollout_path = _write_fixture(
        tmp_path,
        [
            (_record(0, 0, usage={"input_tokens": 3, "output_tokens": 0}), [_call(tokens_out=0)]),
            (_record(0, 1, usage={"input_tokens": 3, "output_tokens": 0}), [_call(tokens_out=0)]),
        ],
    )

    result = run_health_checks(
        rollout_path,
        ignored_checks=["model_call_zero_completion_tokens", "task_consistently_unhealthy"],
        workers=1,
    )

    assert result.summary["run"]["verdicts"] == {"healthy": 2, "unhealthy": 0, "unobserved": 0}
    assert result.summary["run"]["issues"]["model_call_zero_completion_tokens"] == 0
    assert result.summary["tasks"]["0"]["flags"] == []
    assert result.summary["run"]["artifacts"]["coverage"]["task_consistently_unhealthy"] == {
        "evaluated": 0,
        "unobserved": 0,
        "ignored": 1,
    }


def test_noncanonical_embedded_capture_is_ignored(tmp_path: Path) -> None:
    record = _record(0, 0)
    record["ng_trajectory"]["turns"][0]["model_calls"] = []
    record["ng_model_call_capture"] = {"calls": [_call()]}
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))

    result = run_health_checks(rollout_path, workers=1)

    [digest] = result.rollouts
    assert not digest.capture_observed
    assert digest.model_calls == 0
    assert set(digest.unobserved) == NO_CANONICAL_CALL_CHECKS
    assert digest.verdict == "unobserved"


def test_turn_without_a_model_call_reference_is_not_a_token_count_failure(tmp_path: Path) -> None:
    record = _record(0, 0, usage={"input_tokens": 3, "output_tokens": 2})
    record["ng_trajectory"]["turns"].append(
        {
            "invocation_id": "root",
            "task_id": "0",
            "rollout_id": "0-0",
            "turn_no": 2,
            "timestamp": 2.0,
            "answer": "second answer",
            "step_count": 2,
            "model_calls": [],
        }
    )
    rollout_path = _write_fixture(tmp_path, [(record, [_call()])])

    result = run_health_checks(rollout_path, workers=1)

    [digest] = result.rollouts
    assert digest.verdict == "healthy"
    assert digest.unobserved == []
    assert not any(finding.check == "model_call_missing_token_counts" for finding in digest.findings)


def test_bound_call_without_token_counts_is_a_model_call_finding(tmp_path: Path) -> None:
    rollout_path = _write_fixture(tmp_path, [(_record(0, 0), [_call(tokens_out=None)])])

    result = run_health_checks(rollout_path, workers=1)

    findings = [
        finding for finding in result.rollouts[0].findings if finding.check == "model_call_missing_token_counts"
    ]
    assert len(findings) == 1
    assert findings[0].locator == {"call_id": "c1"}
    assert findings[0].detail == {"missing": ["completion_tokens"]}


def test_current_producer_response_reference_binds_to_captured_call_id(tmp_path: Path) -> None:
    model_ref = {"type": "responses_api_models", "name": "openai_model"}
    row = {"_ng_task_index": 0, "_ng_rollout_index": 0}
    response = {
        "output": [{"type": "message", "role": "assistant", "content": "ok"}],
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }
    result = {
        "response": response,
        "ng_trajectory": {
            "task_id": "0",
            "rollout_id": "0-0",
            "turns": [
                {
                    "invocation_id": "root",
                    "task_id": "0",
                    "rollout_id": "0-0",
                    "turn_no": 1,
                    "timestamp": 1.0,
                    "answer": "ok",
                    "step_count": 1,
                    "model_calls": [{"model_ref": model_ref, "response_id": "resp-1"}],
                }
            ],
        },
        "ng_model_call_capture": {
            "calls": [
                {
                    "model_call_id": "capture-uuid",
                    "model_ref": model_ref,
                    "response_id": "resp-1",
                    "status_code": 200,
                    "response_status": "completed",
                    "finish_reason": "stop",
                    "tokens_in": 3,
                    "tokens_out": 2,
                    "response": {"output_text": "ok"},
                }
            ]
        },
    }
    trajectory = trajectory_builder._build_trajectory_record(row, result)
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(
        orjson.dumps(
            {**row, "response": response, "ng_trajectory": trajectory.model_dump(mode="json")},
            option=orjson.OPT_APPEND_NEWLINE,
        )
    )

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert trajectory.turns[0].model_calls[0].model_call_id is None
    assert trajectory.model_calls[0].model_call_id == "capture-uuid"
    assert digest.verdict == "healthy"
    assert digest.findings == []
    assert digest.unobserved == []


def test_correspondence_reports_only_explicit_canonical_contradictions(tmp_path: Path) -> None:
    model_ref = {"type": "responses_api_models", "name": "model"}
    record = _record(
        0,
        0,
        refs=[
            {"model_call_id": "missing"},
            {"model_ref": model_ref, "response_id": "duplicate-response"},
        ],
        usage={"input_tokens": 99, "output_tokens": 99},
    )
    rollout_path = _write_fixture(
        tmp_path,
        [
            (
                record,
                [
                    _call(model_call_id="failed", response_id="failed-response", status_code=500),
                    _call(model_call_id="duplicate-1", model_ref=model_ref, response_id="duplicate-response"),
                    _call(model_call_id="duplicate-2", model_ref=model_ref, response_id="duplicate-response"),
                ],
            )
        ],
    )

    result = run_health_checks(rollout_path, workers=1)

    kinds = {
        finding.detail.get("kind")
        for finding in result.rollouts[0].findings
        if finding.check == "trajectory_capture_mismatch"
    }
    assert kinds == {"missing_captured_call", "duplicated_captured_call"}
    assert {
        "model_call_zero_completion_tokens",
        "model_call_missing_token_counts",
        "rollout_token_count_mismatch",
        "model_call_runaway_generation",
    } <= set(result.rollouts[0].unobserved)
    assert result.summary["run"]["stats"]["duplicated_calls"] == {"replayed": 0, "rollouts": 0}
    assert health_checks._call_identity({"response_id": "loose"}) == "response::loose"
    assert health_checks._call_identity({}) is None


def test_correspondence_deduplicates_findings_for_one_call_identity(tmp_path: Path) -> None:
    record = _record(
        0,
        0,
        refs=[
            {"model_call_id": "c1", "response_id": "stale-1"},
            {"model_call_id": "c1", "response_id": "stale-2"},
        ],
    )
    rollout_path = _write_fixture(tmp_path, [(record, [_call()])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    mismatches = [finding for finding in digest.findings if finding.check == "trajectory_capture_mismatch"]
    assert len(mismatches) == 1
    assert mismatches[0].locator == {"call_id": "c1"}
    assert mismatches[0].detail == {"kind": "missing_captured_call"}


def test_correspondence_uses_bound_calls_and_gym_ids_for_replay(tmp_path: Path) -> None:
    record = _record(0, 0, usage={"input_tokens": 3, "output_tokens": 2})
    rollout_path = _write_fixture(
        tmp_path,
        [
            (
                record,
                [
                    _call(model_call_id="c1", response_id="placeholder"),
                    _call(
                        model_call_id="auxiliary",
                        response_id="placeholder",
                        tokens_in=100,
                        tokens_out=50,
                    ),
                ],
            )
        ],
    )

    result = run_health_checks(rollout_path, workers=1)

    correspondence = [
        finding for finding in result.rollouts[0].findings if finding.check == "trajectory_capture_mismatch"
    ]
    assert not correspondence
    assert result.summary["run"]["stats"]["duplicated_calls"] == {"replayed": 0, "rollouts": 0}


def test_partial_binding_checks_matched_calls_without_claiming_complete_accounting(tmp_path: Path) -> None:
    record = _record(
        0,
        0,
        refs=[{"model_call_id": "c1"}, {"model_call_id": "missing"}],
        usage={"input_tokens": 3, "output_tokens": 2},
    )
    rollout_path = _write_fixture(tmp_path, [(record, [_call()])])

    result = run_health_checks(rollout_path, workers=1)

    [digest] = result.rollouts
    assert any(finding.check == "trajectory_capture_mismatch" for finding in digest.findings)
    assert "rollout_token_count_mismatch" in digest.unobserved
    assert "model_call_missing_token_counts" not in digest.unobserved
    assert not any(finding.check == "model_call_missing_token_counts" for finding in digest.findings)


def test_call_failures_and_token_mismatches_have_separate_check_ids(tmp_path: Path) -> None:
    rollout_path = _write_fixture(
        tmp_path,
        [
            (
                _record(0, 0, usage={"input_tokens": 99, "output_tokens": 99}),
                [_call(status_code=500, error_category="upstream")],
            )
        ],
    )

    result = run_health_checks(rollout_path, workers=1)

    checks = [finding.check for finding in result.rollouts[0].findings]
    assert checks.count("rollout_ended_on_failed_model_call") == 1
    assert checks.count("rollout_token_count_mismatch") == 1
    assert "trajectory_capture_mismatch" not in checks
    failed = next(
        finding for finding in result.rollouts[0].findings if finding.check == "rollout_ended_on_failed_model_call"
    )
    assert failed.detail == {
        "status": 500,
        "error_category": "upstream",
        "model_ref": None,
        "observed_calls": 1,
        "successful_calls": 0,
    }


@pytest.mark.parametrize("gap", [None, "tool_timing_unavailable", "turn_model_call_scope_incomplete"])
def test_turn_call_scope_gap_only_gates_completeness_checks(tmp_path: Path, gap: str | None) -> None:
    # The reported usage includes an invocation-owned helper that is not a task turn.
    record = _record(0, 0, answer=None, usage={"input_tokens": 8, "output_tokens": 5})
    record["ng_trajectory"]["invocations"] = [
        {
            "kind": "agent_invocation",
            "invocation_id": "root",
            "model_calls": [{"model_call_id": "c1"}, {"model_call_id": "helper"}],
        }
    ]
    if gap is not None:
        record["ng_trajectory"]["gaps"] = [{"code": gap, "invocation_id": "root"}]
    rollout_path = _write_fixture(
        tmp_path,
        [
            (
                record,
                [
                    _call(status_code=500, error_category="upstream"),
                    _call(model_call_id="helper", response_id="helper-response", tokens_in=5, tokens_out=3),
                ],
            )
        ],
    )

    result = run_health_checks(rollout_path, workers=1)
    [digest] = result.rollouts
    checks = {finding.check for finding in digest.findings}
    incomplete = gap == "turn_model_call_scope_incomplete"
    assert set(digest.unobserved) == ({"rollout_token_count_mismatch"} if incomplete else set())
    assert "rollout_token_count_mismatch" not in checks
    assert "agent_turn_hollow" in checks
    assert digest.policy_calls_observed is not incomplete
    coverage = result.summary["run"]["artifacts"]["coverage"]["task_no_successful_model_calls"]
    assert coverage == {"evaluated": int(not incomplete), "unobserved": int(incomplete), "ignored": 0}
    assert ("task_no_successful_model_calls" in result.summary["tasks"]["0"]["flags"]) is not incomplete


def test_runs_that_reuse_task_indices_are_not_duplicates(tmp_path: Path) -> None:
    """`gym eval aggregate` merges runs from different environment servers, and each numbers its tasks from 0."""
    paths = []
    for run in ("run1", "run2"):
        (tmp_path / run).mkdir()
        _inventory(tmp_path / run, 1)
        paths.append(
            _write_fixture(tmp_path / run, [(_record(0, 0, usage={"input_tokens": 3, "output_tokens": 2}), [_call()])])
        )

    result = run_health_checks(paths, workers=1)

    assert result.summary["run"]["issues"]["rollout_duplicate_identity"] == 0
    assert all("rollout_duplicate_identity" not in {finding.check for finding in d.findings} for d in result.rollouts)
    artifacts = result.summary["run"]["artifacts"]
    assert (artifacts["expected"], artifacts["missing"], artifacts["healthy"]) == (2, 0, True)


def test_duplicate_rollout_identity_counts_once_at_task_scope(tmp_path: Path) -> None:
    duplicate = _record(7, 0, usage={"input_tokens": 3, "output_tokens": 2})
    rollout_path = _write_fixture(
        tmp_path,
        [
            (duplicate, [_call()]),
            (deepcopy(duplicate), [_call()]),
        ],
    )

    result = run_health_checks(rollout_path, workers=1)

    assert result.summary["run"]["verdicts"] == {"healthy": 0, "unhealthy": 2, "unobserved": 0}
    assert result.summary["run"]["issues"]["rollout_duplicate_identity"] == 2
    assert all(
        [finding.check for finding in digest.findings] == ["rollout_duplicate_identity"]
        and digest.findings[0].detail == {"duplicate_count": 2}
        for digest in result.rollouts
    )
    assert result.summary["tasks"]["7"] == {
        "repeats": 1,
        "healthy": 0,
        "unhealthy": 1,
        "unobserved": 0,
        "flags": [],
    }
    assert result.summary["run"]["artifacts"]["coverage"]["task_consistently_unhealthy"] == {
        "evaluated": 0,
        "unobserved": 1,
        "ignored": 0,
    }

    ignored = run_health_checks(rollout_path, workers=1, ignored_checks=["rollout_duplicate_identity"])
    assert ignored.summary["run"]["verdicts"] == {"healthy": 2, "unhealthy": 0, "unobserved": 0}
    assert ignored.summary["run"]["issues"]["rollout_duplicate_identity"] == 0
    assert ignored.summary["tasks"]["7"]["repeats"] == 1


def test_duplicate_rollout_identity_is_scoped_to_stage(tmp_path: Path) -> None:
    stage_0 = {**_record(7, 0, usage={"input_tokens": 3, "output_tokens": 2}), "stage_index": 0}
    stage_1 = {**deepcopy(stage_0), "stage_index": 1}
    rollout_path = _write_fixture(
        tmp_path,
        [
            (stage_0, [_call()]),
            (stage_1, [_call()]),
            (deepcopy(stage_1), [_call()]),
        ],
    )

    result = run_health_checks(rollout_path, workers=1)

    flagged = {
        digest.stage_index: [finding.check for finding in digest.findings]
        for digest in result.rollouts
        if digest.findings
    }
    assert flagged == {1: ["rollout_duplicate_identity"]}
    assert result.summary["run"]["verdicts"] == {"healthy": 1, "unhealthy": 2, "unobserved": 0}
    assert result.summary["run"]["issues"]["rollout_duplicate_identity"] == 2
    verdict_rows = [json.loads(line) for line in result.verdicts_path.read_text().splitlines()]
    assert [(row["stage_index"], row["verdict"]) for row in verdict_rows] == [
        (0, "healthy"),
        (1, "unhealthy"),
        (1, "unhealthy"),
    ]


def test_zero_token_call_is_flagged_and_nonempty_length_response_is_exempt(tmp_path: Path) -> None:
    rollout_path = _write_fixture(
        tmp_path,
        [
            (
                _record(0, 0, usage={"input_tokens": 3, "output_tokens": 0}),
                [
                    _call(
                        tokens_out=0,
                        finish_reason="length",
                        response={"choices": [{"message": {"content": "kept"}}]},
                    )
                ],
            )
        ],
    )

    result = run_health_checks(rollout_path, workers=1)

    checks = {finding.check for finding in result.rollouts[0].findings}
    assert "model_call_zero_completion_tokens" in checks
    assert "model_call_runaway_generation" not in checks
    assert health_checks._response_has_usable_output("malformed") is False
    assert health_checks._response_has_usable_output({"content": "visible"}) is True


@pytest.mark.parametrize(
    ("response", "expected_reason"),
    [
        (
            {
                "id": "r1",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
            "max_output_tokens",
        ),
        (
            {
                "id": "r1",
                "choices": [{"finish_reason": "length", "message": {"content": ""}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
            "length",
        ),
        (
            {
                "id": "r1",
                "stop_reason": "max_tokens",
                "content": [],
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
            "max_tokens",
        ),
    ],
)
def test_current_capture_length_limit_reasons_trigger_runaway_generation(
    tmp_path: Path, response: dict, expected_reason: str
) -> None:
    call = build_model_call_record(
        {
            "model_call_id": "c1",
            "model_ref": {"type": "responses_api_models", "name": "openai_model"},
            "status_code": 200,
            "response": response,
        },
        call_index=0,
    ).model_dump(mode="json")
    rollout_path = _write_fixture(
        tmp_path,
        [(_record(0, 0, usage={"input_tokens": 3, "output_tokens": 2}), [call])],
    )

    [digest] = run_health_checks(rollout_path, workers=1).rollouts
    [finding] = [item for item in digest.findings if item.check == "model_call_runaway_generation"]

    assert call["finish_reason"] == expected_reason
    assert finding.detail == {"finish_reason": expected_reason}


_REASONING_ONLY = {
    "responses": {"output": [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "partial"}]}]},
    "chat": {"choices": [{"message": {"content": "", "reasoning_content": "partial"}}]},
    "messages": {"content": [{"type": "thinking", "thinking": "partial"}]},
    "messages_redacted": {"content": [{"type": "redacted_thinking", "data": "opaque"}]},
    "messages_signature_only": {"content": [{"type": "thinking", "thinking": "", "signature": "sig"}]},
    # A chat content part typed as thinking is reasoning too, never an answer.
    "chat_thinking_part": {"choices": [{"message": {"content": [{"type": "thinking", "thinking": "partial"}]}}]},
}
_ACTIONABLE = {
    "responses_function_call": {
        "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "partial"}]},
            {"type": "function_call", "call_id": "t1", "name": "run", "arguments": "{}"},
        ]
    },
    "responses_answer": {"output": [{"type": "message", "content": [{"type": "output_text", "text": "cut off"}]}]},
    "chat_tool_call": {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "run", "arguments": ""}}],
                }
            }
        ]
    },
    "messages_tool_use": {"content": [{"type": "thinking", "thinking": "partial"}, {"type": "tool_use", "id": "t1"}]},
}


@pytest.mark.parametrize(
    ("response", "flagged"),
    [
        *((response, True) for response in _REASONING_ONLY.values()),
        *((response, False) for response in _ACTIONABLE.values()),
    ],
    ids=[*_REASONING_ONLY, *_ACTIONABLE],
)
def test_a_length_limited_call_with_only_reasoning_is_a_runaway_generation(
    tmp_path: Path, response: dict, flagged: bool
) -> None:
    """Reasoning gives the agent nothing to act on; an answer or a tool call does. A later call's recovery does not
    erase the clipped one."""
    clipped = _call(
        model_call_id="clipped", response_id="r-clipped", started_at=1.0, finish_reason="length", response=response
    )
    recovered = _call(
        model_call_id="recovered",
        response_id="r-recovered",
        started_at=2.0,
        response={"output": [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}]},
    )
    record = _record(
        0,
        0,
        refs=[{"model_call_id": "clipped"}, {"model_call_id": "recovered"}],
        usage={"input_tokens": 6, "output_tokens": 4},
    )
    rollout_path = _write_fixture(tmp_path, [(record, [clipped, recovered])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    flagged_calls = [f.locator["call_id"] for f in digest.findings if f.check == "model_call_runaway_generation"]
    assert flagged_calls == (["clipped"] if flagged else [])


@pytest.mark.parametrize("dialect", ["chat", "responses"])
@pytest.mark.parametrize(
    ("output_kind", "stop_reason", "runaway", "faulted"),
    [
        *((kind, "repetition_detected", True, True) for kind in ("reasoning", "answer", "tool")),
        ("reasoning", None, False, True),
        ("answer", 0, False, False),
        ("tool", 11, False, False),
        ("answer", "stop_sequence", False, False),
    ],
)
def test_provider_stop_reason_drives_runaway_health_and_response_faults(
    tmp_path: Path,
    output_kind: str,
    dialect: str,
    stop_reason: str | int | None,
    runaway: bool,
    faulted: bool,
) -> None:
    message = {"role": "assistant", "content": None}
    if output_kind == "reasoning":
        message["reasoning"] = "Repeated consideration."
    elif output_kind == "answer":
        message["content"] = "Retained partial answer."
    else:
        message["tool_calls"] = [
            {"id": "tool-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        ]
    response = {
        "id": "stopped",
        "created": 0,
        "object": "chat.completion",
        "model": "test",
        "choices": [{"index": 0, "finish_reason": "stop", "stop_reason": stop_reason, "message": message}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
    if dialect == "responses":
        completion = NeMoGymChatCompletion.model_validate(response)
        if output_kind == "reasoning":
            completion.choices[0].message.content = "<think>Repeated consideration.</think>"
        response = (
            ChatCompletionsConverter(return_token_id_information=False)
            .chat_completion_to_response(
                NeMoGymResponseCreateParamsNonStreaming(model="test", input="question"), completion
            )
            .model_dump(mode="json")
        )
        assert [item["type"] for item in response["output"]] == [
            {"reasoning": "reasoning", "answer": "message", "tool": "function_call"}[output_kind]
        ]
        if output_kind == "reasoning":
            assert response["output"][0]["summary"][0]["text"] == "Repeated consideration."
        elif output_kind == "answer":
            assert response["output"][0]["content"][0]["text"] == "Retained partial answer."
        else:
            assert response["output"][0]["name"] == "lookup"
            assert response["output"][0]["call_id"] == "tool-1"
    call = build_model_call_record(
        {"model_call_id": "c1", "status_code": 200, "response": response, "finish_reason": "stop"},
        call_index=0,
    ).model_dump(mode="json")
    record = _record(0, 0, usage={"input_tokens": 3, "output_tokens": 2})
    rollout_path = _write_fixture(tmp_path, [(record, [call])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    findings = [item for item in digest.findings if item.check == "model_call_runaway_generation"]
    assert [finding.detail for finding in findings] == (
        [{"finish_reason": "stop", "native_stop_reason": "repetition_detected"}] if runaway else []
    )
    assert digest.verdict == ("unhealthy" if runaway else "healthy")
    assert digest.responses == {"selected": ["c1"], "faulted": ["c1"] if faulted else []}
    assert (call["tokens_in"], call["tokens_out"]) == (3, 2)


@pytest.mark.parametrize(
    ("finish_reason", "response", "evidence"),
    [
        (
            "repetition",
            {"choices": [{"finish_reason": "repetition", "message": {"content": "Retained answer."}}]},
            {"native_finish_reason": "repetition"},
        ),
        (
            "stop",
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "native_finish_reason": "repetition",
                        "message": {"content": "Retained answer."},
                    }
                ]
            },
            {"native_finish_reason": "repetition"},
        ),
        (
            "stop",
            {"output_text": "Retained answer.", "native_finish_reason": "repetition"},
            {"native_finish_reason": "repetition"},
        ),
        ("repetition", None, {"native_finish_reason": "repetition"}),
        ("stop", {"output_text": "Retained answer.", "native_finish_reason": "refusal"}, {}),
    ],
    ids=["raw-chat", "normalized-chat", "responses", "missing-body", "refusal-control"],
)
def test_native_repetition_finish_is_health_evidence(
    tmp_path: Path, finish_reason: str, response: dict | None, evidence: dict
) -> None:
    call = _call(finish_reason=finish_reason, response=response)
    record = _record(0, 0, usage={"input_tokens": 3, "output_tokens": 2})
    rollout_path = _write_fixture(tmp_path, [(record, [call])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    findings = [item for item in digest.findings if item.check == "model_call_runaway_generation"]
    assert [finding.detail for finding in findings] == (
        [{"finish_reason": finish_reason, **evidence}] if evidence else []
    )
    assert digest.verdict == ("unhealthy" if evidence else "healthy")
    assert digest.responses == (
        None if response is None else {"selected": ["c1"], "faulted": ["c1"] if evidence else []}
    )


_MESSAGES_TURN_CONTENT = {
    "thinking": ([{"type": "thinking", "thinking": "inspect first", "signature": ""}], False),
    "redacted_thinking": ([{"type": "redacted_thinking", "data": "opaque"}], False),
    "signature_only": ([{"type": "thinking", "thinking": "", "signature": "sig"}], False),
    "text": ([{"type": "text", "text": "Answer: 18"}], False),
    "tool_use": ([{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}], False),
    "no_content": ([], True),
    "empty_thinking": ([{"type": "thinking", "thinking": "", "signature": ""}], True),
    "empty_redacted_thinking": ([{"type": "redacted_thinking", "data": ""}], True),
}


@pytest.mark.parametrize(
    ("content", "hollow"), list(_MESSAGES_TURN_CONTENT.values()), ids=list(_MESSAGES_TURN_CONTENT)
)
def test_a_messages_turn_with_only_thinking_is_not_hollow(tmp_path: Path, content: list[dict], hollow: bool) -> None:
    """A turn built from a captured Anthropic Messages call counts its thinking blocks as content, the way a
    Responses reasoning item counts; only a turn with nothing in it is hollow."""
    response = {"type": "message", "role": "assistant", "content": content, "stop_reason": "end_turn"}
    call = TrajectoryModelCall.model_validate(
        {
            "model_call_id": "c1",
            "started_at": 1.0,
            "request": {"messages": [{"role": "user", "content": "question"}]},
            "response": response,
            "response_metadata": {"response_id": "r1", "status_code": 200, "response_status": "completed"},
        }
    )
    root = AgentInvocation.model_validate({"invocation_id": "root", "model_calls": [{"model_call_id": "c1"}]})
    turns = trajectory_builder._turns_from_model_calls("0", "0-0", [root], [call], resolved=True)
    [turn] = turns
    # The turn keeps the captured blocks: thinking is its reasoning, never its answer.
    thinking = [block for block in content if block["type"] in ("thinking", "redacted_thinking")]
    assert turn.reasoning_content == (thinking or None)
    record = _record(0, 0)
    record["ng_trajectory"]["turns"] = [turn.model_dump(mode="json")]
    rollout_path = _write_fixture(tmp_path, [(record, [_call(response=response, finish_reason="stop")])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert any(finding.check == "agent_turn_hollow" for finding in digest.findings) is hollow


@pytest.mark.parametrize(
    ("finish_reason", "response", "evidence", "runaway"),
    [
        (
            "stop",
            {"output_text": "kept", "native_stop_reason": "repetition_detected"},
            {"native_stop_reason": "repetition_detected"},
            True,
        ),
        (
            "stop",
            {"output_text": "kept", "native_finish_reason": "repetition"},
            {"native_finish_reason": "repetition"},
            True,
        ),
        ("length", {"output": [{"type": "reasoning", "summary": []}]}, {}, True),
        ("stop", {"output_text": "kept"}, {}, False),
    ],
    ids=["explicit-stop", "native-finish", "saved-reasoning-cap", "usable-control"],
)
def test_missing_response_retains_conclusive_runaway_evidence(
    tmp_path: Path, finish_reason: str, response: dict, evidence: dict, runaway: bool
) -> None:
    known = _call(model_call_id="known", response_id="r-known", finish_reason=finish_reason, response=response)
    unknown = _call(
        call_index=1, model_call_id="unknown", response_id="r-unknown", finish_reason="length", response=None
    )
    record = _record(
        0,
        0,
        refs=[{"model_call_id": "known"}, {"model_call_id": "unknown"}],
        usage={"input_tokens": 6, "output_tokens": 4},
    )
    rollout_path = _write_fixture(tmp_path, [(record, [known, unknown])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    findings = [finding for finding in digest.findings if finding.check == "model_call_runaway_generation"]
    assert [finding.locator["call_id"] for finding in findings] == (["known"] if runaway else [])
    assert [finding.detail for finding in findings] == (
        [{"finish_reason": finish_reason, **evidence}] if runaway else []
    )
    assert "model_call_runaway_generation" in digest.unobserved
    assert digest.verdict == ("unhealthy" if runaway else "unobserved")
    assert digest.responses is None


def test_runaway_generation_is_unobserved_without_a_saved_response(tmp_path: Path) -> None:
    rollout_path = _write_fixture(
        tmp_path,
        [
            (
                _record(0, 0, usage={"input_tokens": 3, "output_tokens": 2}),
                [_call(finish_reason="length", response=None)],
            )
        ],
    )

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "model_call_runaway_generation" in digest.unobserved
    assert not any(finding.check == "model_call_runaway_generation" for finding in digest.findings)


def test_malformed_records_and_check_failures_become_findings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    malformed = tmp_path / "malformed.jsonl"
    malformed.write_bytes(b"\n[]\n")
    parsed = run_health_checks(malformed, workers=1)
    [digest] = parsed.rollouts
    assert digest.task_index == "__unreadable_record__:input-0:line-2"
    assert digest.rollout_index == 0
    assert digest.verdict == "unhealthy"
    assert len(digest.findings) == 1
    assert digest.findings[0].check == "record_unreadable"
    assert digest.findings[0].locator == {"source_file": str(malformed), "line": 2}
    assert digest.findings[0].detail["reason"] == "rollout record is unreadable"
    assert set(digest.unobserved) == {
        "check_execution_error",
        "rollout_duplicate_identity",
        "rollout_missing_agent_turns",
        "rollout_ended_on_failed_model_call",
        "agent_turn_hollow",
        "model_call_zero_completion_tokens",
        "model_call_missing_token_counts",
        "trajectory_capture_mismatch",
        "rollout_token_count_mismatch",
        "model_call_runaway_generation",
        "rollout_tool_call_failed",
        "rollout_verifier_error",
        "rollout_scored_despite_failure",
    }

    # A malformed line must not be grouped with a valid rollout whose numeric
    # task index happens to equal the malformed line's global ordinal.
    collision = tmp_path / "collision.jsonl"
    collision.write_bytes(orjson.dumps(_record(1, 0), option=orjson.OPT_APPEND_NEWLINE) + b"[]\n")
    collision_result = run_health_checks(collision, workers=1)
    assert {digest.task_index for digest in collision_result.rollouts} == {
        1,
        "__unreadable_record__:input-0:line-2",
    }
    assert set(collision_result.summary["tasks"]) == {"1", "__unreadable_record__:input-0:line-2"}

    healthy = tmp_path / "healthy.jsonl"
    healthy.write_bytes(orjson.dumps(_record(0, 0), option=orjson.OPT_APPEND_NEWLINE))

    def broken_check(*args, **kwargs):
        raise TypeError("bad shape")

    monkeypatch.setitem(health_checks._ROLLOUT_CHECKS, "rollout_missing_agent_turns", broken_check)
    checked = run_health_checks(healthy, workers=1)
    finding = next(item for item in checked.rollouts[0].findings if item.check == "check_execution_error")
    assert finding.detail == {
        "reason": "check raised an unexpected exception",
        "failed_check": "rollout_missing_agent_turns",
        "error": "TypeError",
    }
    assert "rollout_missing_agent_turns" in checked.rollouts[0].unobserved
    assert not any(item.check == "record_unreadable" for item in checked.rollouts[0].findings)


@pytest.mark.parametrize(
    "phase,error_type",
    [
        ("construction", NotImplementedError),
        ("construction", OSError),
        ("iteration", health.BrokenProcessPool),
        ("iteration", OSError),
    ],
)
def test_process_pool_failure_preserves_serial_health_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, error_type: type[Exception]
) -> None:
    rollout_path = _write_fixture(
        tmp_path,
        [(_record(0, 0), [_call()]), (_record(1, 0, answer=""), [_call(tokens_out=0)])],
    )
    original_rows = rollout_path.read_bytes()
    serial = run_health_checks(rollout_path, workers=1)
    reports = {name: (tmp_path / name).read_bytes() for name in ("quality_summary.json", "rollout_verdicts.jsonl")}
    calls = []

    class FailedPool:
        def __init__(self, *, max_workers):
            assert max_workers == 2
            calls.append("construction")
            if phase == "construction":
                raise error_type("worker pool unavailable")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, function, items, *, chunksize):
            calls.append("iteration")
            yield function(items[0])
            raise error_type("worker pool stopped after one result")

    monkeypatch.setattr(health, "ProcessPoolExecutor", FailedPool)
    with pytest.warns(RuntimeWarning, match="running rollout health checks serially"):
        recovered = run_health_checks(rollout_path, workers=2)

    assert calls == (["construction"] if phase == "construction" else ["construction", "iteration"])
    assert recovered.rollouts == serial.rollouts
    assert recovered.summary == serial.summary
    assert reports == {name: (tmp_path / name).read_bytes() for name in reports}
    assert rollout_path.read_bytes() == original_rows


def test_process_pool_success_path_and_explicit_rollout_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    class InlinePool:
        def __init__(self, *, max_workers):
            assert max_workers == 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, function, items, *, chunksize):
            assert chunksize == 1
            return map(function, items)

    monkeypatch.setattr(health, "ProcessPoolExecutor", InlinePool)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rollout_path = run_dir / "rollouts.jsonl"
    rollout_path.write_bytes(
        b"\n"
        + orjson.dumps(_record(0, 0), option=orjson.OPT_APPEND_NEWLINE)
        + orjson.dumps(_record(1, 0), option=orjson.OPT_APPEND_NEWLINE)
    )

    result = health.health_check_run_dir(run_dir, workers=2)

    assert len(result.rollouts) == 2
    assert "rollout quality: 0 healthy / 2 unhealthy / 0 unobserved" in capsys.readouterr().out

    custom_path = run_dir / "custom-name.jsonl"
    rollout_path.rename(custom_path)
    file_result = health.health_check_run_dir(run_dir, rollout_file="custom-name.jsonl", workers=1)
    assert len(file_result.rollouts) == 2


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("change", ["replace", "append"])
@pytest.mark.parametrize("journal_backed,timing", [(False, "indexed"), (True, "indexed"), (True, "store_read")])
def test_health_rejects_replaced_files_but_allows_append(
    tmp_path, monkeypatch, workers, change, journal_backed, timing
):
    path = tmp_path / "rollouts.jsonl"
    rows = [_record(0, 0), _record(1, 0)]
    if journal_backed:
        inputs = [{"_ng_task_index": i, "_ng_rollout_index": 0} for i in range(2)]
        source = tmp_path / "source.jsonl"
        source.write_text("{}\n")
        manifest = RunManifest.create(source, inputs, {}, {})
        with RolloutStore.start_or_resume(path, lambda: (inputs, manifest), resume=False) as store:
            for row, result in zip(store.pending(3), rows):
                store.record_dispatch(row)
                store.record_outcome(row | result | {"reward": 1.0})
    else:
        path.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))

    def change_source():
        if change == "replace":
            replacement = tmp_path / "replacement.jsonl"
            replacement.write_bytes(path.read_bytes().replace(b'"_ng_task_index":0', b'"_ng_task_index":9'))
            replacement.replace(path)
        else:
            with path.open("ab") as file:
                file.write(orjson.dumps(_record(9, 0)) + b"\n")

    if timing == "indexed":
        index = health._index_jsonl

        def index_then_change(paths, **kwargs):
            result = index(paths, **kwargs)
            change_source()
            return result

        monkeypatch.setattr(health, "_index_jsonl", index_then_change)
    else:
        read = RolloutStore.read

        def read_then_change(*args, **kwargs):
            result = read(*args, **kwargs)
            change_source()
            return result

        monkeypatch.setattr(RolloutStore, "read", read_then_change)
    result = run_health_checks(path, workers=workers, output_dir=tmp_path / "report")
    assert len(result.rollouts) == 2
    assert 9 not in {row.task_index for row in result.rollouts}
    if change == "replace":
        assert result.summary["run"]["issues"]["record_unreadable"] == 2
        assert all("replaced" in finding.detail["error"] for row in result.rollouts for finding in row.findings)
    else:
        assert {row.task_index for row in result.rollouts} == {0, 1}
        assert result.summary["run"]["issues"]["record_unreadable"] == 0


@pytest.mark.parametrize("workers", [1, 2])
def test_journal_health_workers_read_selected_offsets_from_original_shards(tmp_path, monkeypatch, workers):
    paths = []
    selected = []
    for shard in range(2):
        output = tmp_path / f"shard-{shard}.jsonl"
        rows = [{"_ng_task_index": shard * 10 + index, "_ng_rollout_index": 0} for index in range(3)]
        source = tmp_path / f"source-{shard}.jsonl"
        source.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
        manifest = RunManifest.create(source, rows, {}, {})
        with RolloutStore.start_or_resume(output, lambda: (rows, manifest), resume=False) as store:
            for index, row in enumerate(store.pending(3)):
                original = row | _record(row["_ng_task_index"], 0, answer="old 雪")
                store.record_dispatch(original)
                store.record_outcome(original)
                retry = original | {"_ng_attempt_index": 1}
                store.record_dispatch(retry)
                if index == 0:
                    completed = retry | _record(row["_ng_task_index"], 0, answer="new 雪")
                    store.record_outcome(completed)
                    selected.append(completed)
                elif index == 2:
                    store.record_outcome(retry | {"_ng_failure_class": "judge_failed"})
                # Index 1's newer dispatch has no outcome: its old success is stale.
        paths.append(output)
    legacy = tmp_path / "legacy.jsonl"
    legacy_row = _record(100, 0, answer="legacy 雪")
    legacy.write_bytes(b"\n" + orjson.dumps(legacy_row) + b"\n[]\n")
    paths.append(legacy)
    original_bytes = [path.read_bytes() for path in paths]

    selected_method = RolloutStore.selected

    def unexpected_materialization(self, disposition):
        if disposition == "success":
            pytest.fail("Health selection must not materialize a list of completed trajectories")
        return selected_method(self, disposition)

    monkeypatch.setattr(RolloutStore, "selected", unexpected_materialization)
    slices = health._index_jsonl(paths)
    assert [(line.path, line.source_index) for line in slices] == [
        (str(paths[0]), 0),
        (str(paths[1]), 1),
        (str(legacy), 2),
        (str(legacy), 2),
    ]
    for line, expected in zip(slices, [*selected, legacy_row]):
        with open(line.path, "rb") as file:
            file.seek(line.offset)
            assert orjson.loads(file.read(line.length)) == expected
    assert slices[-1].line_number == 3

    report_dir = tmp_path / "reports"
    original_open = Path.open

    def no_trajectory_copies(path, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+"):
            assert path in (report_dir / "quality_summary.json", report_dir / "rollout_verdicts.jsonl")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_trajectory_copies)
    result = run_health_checks(paths, workers=workers, output_dir=report_dir)
    assert result.summary["run"]["artifacts"]["records"] == 4
    assert result.summary["run"]["issues"]["rollout_duplicate_identity"] == 0
    assert result.summary["run"]["issues"]["record_unreadable"] == 1
    assert {digest.task_index for digest in result.rollouts} == {0, 10, 100, "__unreadable_record__:input-2:line-3"}
    assert [path.read_bytes() for path in paths] == original_bytes


@pytest.mark.parametrize(
    ("item_count", "workers", "expected"),
    [
        (1, 8, 1),
        (350, 8, 11),
        (1_600, 8, 50),
        (6_000, 8, 128),
        (30_000, 8, 128),
        (1_600, 16, 25),
    ],
)
def test_process_pool_chunksize(item_count: int, workers: int, expected: int) -> None:
    assert health._process_pool_chunksize(item_count, workers) == expected


def test_input_validation_and_nonstandard_filename_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        run_health_checks([], workers=1)
    with pytest.raises(FileNotFoundError, match="Rollout JSONL"):
        run_health_checks(tmp_path / "missing.jsonl", workers=1)
    with pytest.raises(FileNotFoundError, match="Run directory"):
        health.health_check_run_dir(tmp_path / "missing-run", workers=1)

    run_dir = tmp_path / "nonstandard"
    run_dir.mkdir()
    (run_dir / "a.jsonl").write_text("{}\n")
    (run_dir / "b.jsonl").write_text("{}\n")
    with pytest.raises(FileNotFoundError, match="rollouts.jsonl"):
        health.health_check_run_dir(run_dir, workers=1)
    explicit = health.health_check_run_dir(run_dir, rollout_file="a.jsonl", workers=1)
    assert len(explicit.rollouts) == 1

    one = tmp_path / "one.jsonl"
    one.write_text("{}\n")
    with pytest.raises(ValueError, match="workers"):
        run_health_checks(one, workers=0)
    with pytest.raises(ValueError, match="Unknown rollout health check.*not_a_check"):
        run_health_checks(one, ignored_checks=["not_a_check"], workers=1)


def test_health_check_config_accepts_csv_and_rejects_unknown_ids(tmp_path: Path) -> None:
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(tmp_path / "input.jsonl"),
        output_jsonl_fpath=str(tmp_path / "output.jsonl"),
        upload_rollouts=False,
        health_check_ignored_checks="model_call_missing_token_counts, model_call_zero_completion_tokens",
    )
    assert config.health_check_ignored_checks == [
        "model_call_missing_token_counts",
        "model_call_zero_completion_tokens",
    ]

    with pytest.raises(ValueError, match="Unknown rollout health check.*not_a_check"):
        RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            upload_rollouts=False,
            health_check_ignored_checks=["not_a_check"],
        )


def _unreferenced_failure_record(calls: list[dict]) -> dict:
    """A rollout whose calls failed: nothing references them, because a failed
    call comes back with no response id for a producer to reference."""
    record = _record(0, 0, include_turn=False, include_response_output=False)
    record["ng_trajectory"]["invocations"] = [
        {"kind": "agent_invocation", "invocation_id": "root", "status": "incomplete", "model_calls": []}
    ]
    record["ng_trajectory"]["gaps"] = [{"code": "turns_unavailable"}]
    return record


def test_a_rollout_whose_last_model_call_failed_is_unhealthy(tmp_path: Path) -> None:
    """The case every bound-call check is blind to.

    A 403 carries no response id, so it is absent from `matched_calls` and
    bound-call checks cannot see it. Measured on a real run: six `403 auth`
    rows in the capture reported as `0 healthy, 0 unhealthy, 2 unobserved` with
    reward 0.0 -- indistinguishable from a model that scored zero.
    """
    record = _unreferenced_failure_record([])
    calls = [
        _call(call_index=index, model_call_id=None, response_id=None, status_code=403, error_category="auth")
        for index in range(3)
    ]
    rollout_path = _write_fixture(tmp_path, [(record, calls)])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert digest.verdict == "unhealthy"
    [finding] = [item for item in digest.findings if item.check == "rollout_ended_on_failed_model_call"]
    assert finding.detail["status"] == 403
    assert finding.detail["error_category"] == "auth"
    assert finding.detail["observed_calls"] == 3
    assert finding.detail["successful_calls"] == 0
    assert "rollout_ended_on_failed_model_call" not in digest.unobserved


def test_a_failure_the_client_retried_successfully_stays_healthy(tmp_path: Path) -> None:
    """Positive control for the previous test.

    The capture records every HTTP attempt, so a transient 429 the SDK retried
    appears as its own row. Judging any failed call would turn ordinary retries
    unhealthy; only the rollout ENDING on a failure is the signal.
    """
    record = _unreferenced_failure_record([])
    calls = [
        _call(call_index=0, model_call_id=None, response_id=None, status_code=429, error_category="rate_limit"),
        _call(call_index=1, model_call_id=None, response_id=None),
    ]
    rollout_path = _write_fixture(tmp_path, [(record, calls)])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert not [item for item in digest.findings if item.check == "rollout_ended_on_failed_model_call"]


_NO_GENERATION = {"response_status": None, "finish_reason": None}
FAILED_ATTEMPTS = {
    # Terminus cancels a call at its per-call limit: no status, no body, no usage.
    "cancelled": {"status_code": None, "error_category": "cancelled", "response": None, **_NO_GENERATION},
    # An HTTP error keeps its JSON error body, so "no response" alone would miss it.
    "http_429": {
        "status_code": 429,
        "error_category": "rate_limit",
        "response": {"error": {"code": 429}},
        **_NO_GENERATION,
    },
    "http_500": {
        "status_code": 500,
        "error_category": "upstream_error",
        "response": {"error": {"code": 500}},
        **_NO_GENERATION,
    },
}


def _owned_attempts(*calls: dict) -> dict:
    """A rollout whose turn owns every attempt, with transcript usage from the successful call only."""
    refs = [{"model_call_id": call["model_call_id"]} for call in calls]
    return _record(0, 0, refs=refs, usage={"input_tokens": 3, "output_tokens": 2})


@pytest.mark.parametrize("tokens_out", [None, 0])
@pytest.mark.parametrize("failure", FAILED_ATTEMPTS.values(), ids=FAILED_ATTEMPTS.keys())
def test_a_failed_attempt_followed_by_a_successful_call_is_healthy(tmp_path, failure, tokens_out):
    """A failed attempt has no usable usage, so its counts say nothing about token accounting.

    Measured on a TB2.1 run: 115 rollouts recovered from a Terminus per-call cancel and were
    still unhealthy, only because the cancelled attempt had no token counts.
    """
    failed = _call(model_call_id="attempt", started_at=1.0, tokens_in=None, tokens_out=tokens_out, **failure)
    retried = _call(model_call_id="retry", started_at=2.0)
    rollout_path = _write_fixture(tmp_path, [(_owned_attempts(failed, retried), [failed, retried])])

    result = run_health_checks(rollout_path, workers=1)
    [digest] = result.rollouts

    assert digest.verdict == "healthy"
    assert not digest.findings
    assert not digest.unobserved
    assert digest.model_call_errors == 1
    # The skipped attempt's tokens are counted nowhere else, so the run reports it as unknown usage.
    assert digest.model_call_errors_usage_unknown == 1
    assert result.summary["run"]["stats"]["model_call_errors"]["usage_unknown"] == 1


@pytest.mark.parametrize("failure", FAILED_ATTEMPTS.values(), ids=FAILED_ATTEMPTS.keys())
def test_a_rollout_ending_on_a_failed_attempt_is_unhealthy_for_that_reason_only(tmp_path, failure):
    succeeded = _call(model_call_id="first", started_at=1.0)
    failed = _call(model_call_id="last", started_at=2.0, tokens_in=None, tokens_out=None, **failure)
    rollout_path = _write_fixture(tmp_path, [(_owned_attempts(succeeded, failed), [succeeded, failed])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert digest.verdict == "unhealthy"
    assert {finding.check for finding in digest.findings} == {"rollout_ended_on_failed_model_call"}


# The two shapes a context-length overflow takes in the capture.
CONTEXT_OVERFLOWS = {
    # vLLM answers locally with an empty "length" completion when overflow errors are not propagated.
    "answered_locally": {
        "status_code": 200,
        "upstream_status_code": 400,
        "upstream_attempted": True,
        "error_category": "context_length_exceeded",
        "local_response_reason": "context_length_exceeded",
        "response_source": "local",
        "response_status": None,
        "finish_reason": "length",
    },
    # Propagated to the client as the upstream's own 400.
    "propagated": {
        "status_code": 400,
        "upstream_status_code": 400,
        "upstream_attempted": True,
        "error_category": "context_length_exceeded",
        "response_source": "upstream",
        "response": {"error": {"code": "context_length_exceeded"}},
        **_NO_GENERATION,
    },
}


# The adapter's category when the request's own output budget exceeds the whole window: no prompt fits.
INVALID_OUTPUT_BUDGETS = {
    name: overflow
    | {"error_category": "invalid_output_token_parameter"}
    | ({"local_response_reason": "invalid_output_token_parameter"} if "local_response_reason" in overflow else {})
    for name, overflow in CONTEXT_OVERFLOWS.items()
}


_POLICY_REF = {"type": "responses_api_models", "name": "policy_model"}
# A turn points at its call by the call id, or, as Terminal-Bench 4's turns do, by the model and response id.
TURN_CALL_REFERENCES = {
    "by_call_id": {"model_call_id": "c1"},
    "by_response_id": {"model_ref": _POLICY_REF, "response_id": "r1"},
}


@pytest.mark.parametrize("reference", TURN_CALL_REFERENCES.values(), ids=TURN_CALL_REFERENCES.keys())
@pytest.mark.parametrize("overflow", CONTEXT_OVERFLOWS.values(), ids=CONTEXT_OVERFLOWS.keys())
def test_an_empty_turn_from_a_context_overflow_is_not_hollow(tmp_path, overflow, reference):
    """The model answered, then filled its context: the empty turn is not hollow, and the rollout is not
    unhealthy."""
    answered = _call(model_call_id="c0", response_id="r0", started_at=1.0, model_ref=_POLICY_REF)
    record = _record(
        0,
        0,
        answer=None,
        refs=[{"model_call_id": "c0"}, reference],
        include_response_output=False,
        usage={"input_tokens": 3, "output_tokens": 2},
    )
    overflow_call = _call(
        **(
            {
                "call_index": 1,
                "started_at": 2.0,
                "tokens_in": None,
                "tokens_out": 0,
                "response": {},
                "model_ref": _POLICY_REF,
            }
            | overflow
        )
    )
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, [answered, overflow_call])]), workers=1).rollouts

    assert "agent_turn_hollow" not in {finding.check for finding in digest.findings}
    assert digest.verdict != "unhealthy"


def test_an_empty_turn_from_any_other_call_is_still_hollow(tmp_path):
    record = _record(0, 0, answer=None, include_response_output=False)
    empty_call = _call(tokens_out=0, response={})
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, [empty_call])]), workers=1).rollouts

    assert "agent_turn_hollow" in {finding.check for finding in digest.findings}


@pytest.mark.parametrize("overflow", CONTEXT_OVERFLOWS.values(), ids=CONTEXT_OVERFLOWS.keys())
def test_a_rollout_ending_on_a_context_overflow_is_not_flagged(tmp_path, overflow):
    """The model filled its context: a zero it earned, not an unhealthy rollout."""
    succeeded = _call(model_call_id="first", started_at=1.0)
    last = _call(model_call_id="last", started_at=2.0, tokens_in=None, tokens_out=0, **overflow)
    rollout_path = _write_fixture(tmp_path, [(_owned_attempts(succeeded, last), [succeeded, last])])

    result = run_health_checks(rollout_path, workers=1)
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 0
    # The call is still a failed call in the error counts.
    assert digest.model_call_errors == 1


@pytest.mark.parametrize(
    "refusal",
    [INVALID_OUTPUT_BUDGETS["answered_locally"], CONTEXT_OVERFLOWS["answered_locally"]],
    ids=["invalid-budget", "context-overflow"],
)
@pytest.mark.parametrize("with_clipped", [True, False], ids=["beside-a-clipped-call", "alone"])
def test_a_length_refusal_without_a_saved_body_leaves_runaway_generation_observed(
    tmp_path: Path, refusal: dict, with_clipped: bool
) -> None:
    """The engine refused before generating anything, so a missing body is no missing evidence, and another call's
    runaway generation is still found."""
    calls = [
        _call(
            model_call_id="refusal",
            response_id="r-refusal",
            started_at=1.0,
            tokens_in=None,
            tokens_out=0,
            **(refusal | {"response": None}),
        )
    ]
    refs = [{"model_call_id": "refusal"}]
    if with_clipped:
        reasoning = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "partial"}]}
        calls.append(
            _call(
                model_call_id="clipped",
                response_id="r-clipped",
                started_at=2.0,
                finish_reason="length",
                response={"output": [reasoning]},
            )
        )
        refs.append({"model_call_id": "clipped"})
    record = _record(0, 0, refs=refs, usage={"input_tokens": 6, "output_tokens": 4})
    rollout_path = _write_fixture(tmp_path, [(record, calls)])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "model_call_runaway_generation" not in digest.unobserved
    flagged = [f.locator["call_id"] for f in digest.findings if f.check == "model_call_runaway_generation"]
    assert flagged == (["clipped"] if with_clipped else [])


@pytest.mark.parametrize("invalid", INVALID_OUTPUT_BUDGETS.values(), ids=INVALID_OUTPUT_BUDGETS.keys())
def test_a_budget_larger_than_the_window_still_flags_after_an_answer(tmp_path, invalid):
    """No prompt fits such a budget, so an earlier answer excuses nothing."""
    succeeded = _call(model_call_id="first", started_at=1.0)
    last = _call(model_call_id="last", started_at=2.0, tokens_in=None, tokens_out=0, **invalid)
    rollout_path = _write_fixture(tmp_path, [(_owned_attempts(succeeded, last), [succeeded, last])])

    result = run_health_checks(rollout_path, workers=1)
    [digest] = result.rollouts

    checks = {finding.check for finding in digest.findings}
    assert "rollout_ended_on_failed_model_call" in checks
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 1
    assert digest.model_call_errors == 1
    # The engine generated nothing, so the token checks have nothing to read, as for an overflow.
    assert not checks & {
        "model_call_zero_completion_tokens",
        "model_call_missing_token_counts",
        "model_call_runaway_generation",
    }


@pytest.mark.parametrize("ordered", [True, False], ids=["ordered", "unordered"])
@pytest.mark.parametrize("overflow", CONTEXT_OVERFLOWS.values(), ids=CONTEXT_OVERFLOWS.keys())
def test_an_overflow_before_the_model_ever_answered_still_flags(tmp_path, overflow, ordered):
    """With no answer first, the request never fit the deployment: a budget of 0 or one larger than the window,
    or a prompt too long for it. That is a broken run, not the model filling its context."""
    calls = [
        _call(
            call_index=index,
            model_call_id=None,
            response_id=None,
            tokens_out=0,
            **({"started_at": float(index)} if ordered else {}),
            **overflow,
        )
        for index in range(2)
    ]
    rollout_path = _write_fixture(tmp_path, [(_unreferenced_failure_record([]), calls)])

    result = run_health_checks(rollout_path, workers=1)
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 1


@pytest.mark.parametrize("failure", FAILED_ATTEMPTS.values(), ids=FAILED_ATTEMPTS.keys())
def test_a_failure_after_a_context_overflow_still_flags(tmp_path, failure):
    """Only the last call decides: an overflow earlier in the chain hides nothing that came after it."""
    overflow = _call(model_call_id="first", started_at=1.0, tokens_out=0, **CONTEXT_OVERFLOWS["propagated"])
    failed = _call(model_call_id="last", started_at=2.0, tokens_in=None, tokens_out=None, **failure)
    rollout_path = _write_fixture(tmp_path, [(_owned_attempts(overflow, failed), [overflow, failed])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}


@pytest.mark.parametrize("failure", FAILED_ATTEMPTS.values(), ids=FAILED_ATTEMPTS.keys())
def test_a_context_overflow_after_only_failed_calls_still_flags(tmp_path, failure):
    """Every call failed, so the model never answered: the overflow says the request never fit."""
    failed = _call(model_call_id="first", started_at=1.0, tokens_in=None, tokens_out=None, **failure)
    overflow = _call(model_call_id="last", started_at=2.0, tokens_out=0, **CONTEXT_OVERFLOWS["propagated"])
    rollout_path = _write_fixture(tmp_path, [(_owned_attempts(failed, overflow), [failed, overflow])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}


def test_another_models_answer_does_not_excuse_an_overflow(tmp_path):
    """Judged per model: a judge's answer says nothing of whether the policy's request fit."""
    judge = _call(
        model_call_id="judge", started_at=1.0, model_ref={"type": "responses_api_models", "name": "judge_model"}
    )
    overflow = _call(
        model_call_id="last",
        started_at=2.0,
        tokens_in=None,
        tokens_out=0,
        model_ref=_POLICY_REF,
        **CONTEXT_OVERFLOWS["propagated"],
    )
    rollout_path = _write_fixture(tmp_path, [(_owned_attempts(judge, overflow), [judge, overflow])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}


# A call cancelled when the agent's time budget fired, with the status the capture saw or none at all.
BUDGET_CUT = {"status_code": 200, "error_category": "cancelled", "response": None, **_NO_GENERATION}
BUDGET_CUT_NO_STATUS = BUDGET_CUT | {"status_code": None}
HTTP_503 = {
    "status_code": 503,
    "error_category": "upstream_error",
    "response": {"error": {"code": 503}},
    **_NO_GENERATION,
}
BUDGET_EVENT = {
    "event_id": "agent-budget",
    "limit": "agent_timeout_sec",
    "enforcer": "opencode_agent",
    "evidence": "internal",
    "configured_s": 1800.0,
    "model_outcome": True,
}
BUDGET_EVENT_WITHOUT_THE_KEY = {key: value for key, value in BUDGET_EVENT.items() if key != "model_outcome"}
# Marked cancelled only in the response status, as some clients record an aborted stream.
CANCELLED_STATUS_ONLY = {"status_code": None, "error_category": None, "response": None, "response_status": "cancelled"}


def _ended_on(tmp_path: Path, ending: dict, **typed_events: list[dict]):
    succeeded = _call(model_call_id="first", started_at=1.0)
    last = _call(model_call_id="last", started_at=2.0, tokens_in=None, tokens_out=None, **ending)
    record = _owned_attempts(succeeded, last) | typed_events
    return run_health_checks(_write_fixture(tmp_path, [(record, [succeeded, last])]), workers=1)


def test_only_a_model_outcome_event_dumps_the_model_outcome_key() -> None:
    """Other producers dump their events with ``exclude_none``; a false ``model_outcome`` must not change their wire
    shape, which a reader from before the field rejects (``extra="forbid"``)."""
    from nemo_gym.rollouts.health.timeouts import TimeoutEvent

    plain = {"event_id": "e1", "limit": "model_request", "enforcer": "policy_model", "evidence": "internal"}

    assert TimeoutEvent(**plain, elapsed_s=1.0).model_dump(mode="json", exclude_none=True) == plain | {
        "elapsed_s": 1.0
    }
    assert TimeoutEvent(**BUDGET_EVENT).model_dump(mode="json", exclude_none=True) == BUDGET_EVENT


@pytest.mark.parametrize(
    "ending",
    [BUDGET_CUT, BUDGET_CUT_NO_STATUS, CANCELLED_STATUS_ONLY],
    ids=["status-200", "no-status", "response-status-only"],
)
def test_a_budget_cut_with_a_model_outcome_timeout_is_counted_not_flagged(tmp_path, ending):
    """The producer scored the rollout as the model's own result and said so with a typed event."""
    result = _ended_on(tmp_path, ending, timeouts=[BUDGET_EVENT])
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 0
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_model_outcome"] == 1
    assert result.summary["run"]["stats"]["timeouts"]["timed_out"] == 1
    assert digest.model_call_errors == 1


@pytest.mark.parametrize(
    ("ending", "typed_events"),
    [
        (BUDGET_CUT, {}),
        (BUDGET_CUT, {"timeouts": [BUDGET_EVENT | {"model_outcome": False}]}),
        (BUDGET_CUT, {"timeouts": [BUDGET_EVENT_WITHOUT_THE_KEY]}),
        (HTTP_503, {"timeouts": [BUDGET_EVENT]}),
        (BUDGET_CUT | {"status_code": 503}, {"timeouts": [BUDGET_EVENT]}),
        (BUDGET_CUT_NO_STATUS | {"error_category": "timeout"}, {"timeouts": [BUDGET_EVENT]}),
    ],
    ids=[
        "untyped-cut",
        "timeout-not-a-model-outcome",
        "event-without-the-key",
        "5xx-with-a-model-outcome-timeout",
        "cancelled-with-http-503",
        "timeout-category-without-status",
    ],
)
def test_a_failed_ending_without_a_matching_typed_event_is_still_flagged(tmp_path, ending, typed_events):
    result = _ended_on(tmp_path, ending, **typed_events)
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 1
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_model_outcome"] == 0


def test_a_rollout_with_the_event_and_no_failed_ending_counts_under_neither(tmp_path):
    first = _call(model_call_id="first", started_at=1.0)
    last = _call(model_call_id="last", started_at=2.0, response_id="r2")
    record = _owned_attempts(first, last) | {"timeouts": [BUDGET_EVENT]}
    result = run_health_checks(_write_fixture(tmp_path, [(record, [first, last])]), workers=1)
    [digest] = result.rollouts

    assert digest.ended_on_error is False
    assert digest.ended_on_model_outcome is False
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_model_outcome"] == 0
    assert result.summary["run"]["stats"]["timeouts"]["timed_out"] == 1


@pytest.mark.parametrize(("timeouts", "ended_on_error"), [([], True), ([BUDGET_EVENT], False)])
def test_the_recorded_ended_on_failed_call_agrees_with_the_summary(tmp_path, timeouts, ended_on_error):
    """`_ended_on_failed_call` stays importable at its recorded paths and answers as `ended_on_error` counts."""
    first = _call(model_call_id="p1", started_at=1.0)
    last = _call(model_call_id="p2", started_at=2.0, tokens_in=None, tokens_out=None, **BUDGET_CUT)
    record = _owned_attempts(first, last) | {"timeouts": timeouts}
    owned = health_checks._bind_policy_call_views(record["ng_trajectory"], [first, last])[1]

    assert health._ended_on_failed_call([first, last], record, owned) is ended_on_error
    result = run_health_checks(_write_fixture(tmp_path, [(record, [first, last])]), workers=1)
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == int(ended_on_error)


def test_a_typed_ending_beside_an_untyped_one_counts_once_as_an_error(tmp_path):
    """Two models end on failed calls and the row's event accounts for one: the rollout is flagged, and the run
    counts it under ended_on_error only, never under both."""
    policy = {"model_ref": {"type": "responses_api_models", "name": "policy"}}
    judge = {"model_ref": {"type": "responses_api_models", "name": "judge"}}
    calls = [
        _call(model_call_id="p1", started_at=1.0, **policy),
        _call(model_call_id="p2", started_at=3.0, tokens_in=None, tokens_out=None, **policy, **BUDGET_CUT),
        _call(model_call_id="j1", started_at=2.0, response_id="r2", **judge),
        _call(model_call_id="j2", started_at=4.0, tokens_in=None, tokens_out=None, **judge, **HTTP_503),
    ]
    record = _owned_attempts(*calls) | {"timeouts": [BUDGET_EVENT]}
    result = run_health_checks(_write_fixture(tmp_path, [(record, calls)]), workers=1)
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 1
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_model_outcome"] == 0


def test_the_agents_typed_event_does_not_excuse_another_models_cancelled_ending(tmp_path):
    """The row's timeout event speaks for the agent's own cancelled call: a judge that the agent's turns never called
    and whose last call was cancelled too is still flagged."""
    policy = {"model_ref": {"type": "responses_api_models", "name": "policy"}}
    judge = {"model_ref": {"type": "responses_api_models", "name": "judge"}}
    agent_calls = [
        _call(model_call_id="p1", started_at=1.0, **policy),
        _call(model_call_id="p2", started_at=2.0, tokens_in=None, tokens_out=None, **policy, **BUDGET_CUT),
    ]
    judge_calls = [
        _call(model_call_id="j1", started_at=3.0, response_id="r2", **judge),
        _call(model_call_id="j2", started_at=4.0, tokens_in=None, tokens_out=None, **judge, **BUDGET_CUT),
    ]
    record = _owned_attempts(*agent_calls) | {"timeouts": [BUDGET_EVENT]}
    result = run_health_checks(_write_fixture(tmp_path, [(record, agent_calls + judge_calls)]), workers=1)
    [digest] = result.rollouts

    [finding] = [finding for finding in digest.findings if finding.check == "rollout_ended_on_failed_model_call"]
    assert finding.detail["model_ref"] == "responses_api_models/judge"
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 1
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_model_outcome"] == 0


_JUDGE = {"request": {"input": "grade this answer"}, "client_session_id": "judge"}
_SIMULATOR = {"request": {"input": "you are the user"}, "client_session_id": "simulator"}
_SHARED_OPENING = "You are a careful assistant."


def _another_caller_on_the_agents_server(case: str) -> tuple[list[dict], list[dict], list[dict]]:
    """The agent's calls its turns own, every call on the agent's model server, and the calls a verifier owns."""
    policy = {"model_ref": {"type": "responses_api_models", "name": "policy"}}
    cut = {"tokens_in": None, "tokens_out": None, **BUDGET_CUT}
    if case in ("verifier-judge-with-the-agents-instructions", "verifier-judge-by-response-id"):
        agent = policy | {"request": {"instructions": _SHARED_OPENING, "input": "solve the task"}}
        judge = policy | {"request": {"instructions": _SHARED_OPENING, "input": "grade this answer"}}
        first, last = (
            _call(model_call_id="p1", started_at=1.0, **agent),
            _call(model_call_id="p2", started_at=2.0, **agent, **cut),
        )
        others = [
            _call(model_call_id="j1", started_at=3.0, response_id="r2", **judge),
            _call(model_call_id="j2", started_at=4.0, response_id="r3", **judge, **cut),
        ]
        if case == "verifier-judge-by-response-id":
            return (
                [first, last],
                [first, last, *others],
                [
                    {"model_ref": policy["model_ref"], "response_id": "r2"},
                    {"model_ref": policy["model_ref"], "response_id": "r3"},
                ],
            )
        return [first, last], [first, last, *others], [{"model_call_id": "j1"}, {"model_call_id": "j2"}]
    first = _call(model_call_id="p1", started_at=1.0, **policy)
    others = {
        "judge-cancelled-last": [
            _call(model_call_id="j1", started_at=3.0, response_id="r2", **policy, **_JUDGE),
            _call(model_call_id="j2", started_at=4.0, **policy, **_JUDGE, **cut),
        ],
        "judge-answered-before-the-cut": [
            _call(model_call_id="j1", started_at=2.0, response_id="r2", **policy, **_JUDGE),
        ],
        "judge-503-retried-before-the-cut": [
            _call(model_call_id="j1", started_at=2.0, tokens_in=None, tokens_out=None, **policy, **_JUDGE, **HTTP_503),
            _call(model_call_id="j2", started_at=2.5, response_id="r2", **policy, **_JUDGE),
        ],
        "simulator-overflow-after-an-answer": [
            _call(model_call_id="s1", started_at=2.0, response_id="r2", **policy, **_SIMULATOR),
            _call(
                model_call_id="s2",
                started_at=2.5,
                tokens_in=None,
                tokens_out=None,
                **policy,
                **_SIMULATOR,
                **CONTEXT_OVERFLOWS["propagated"],
            ),
        ],
    }[case]
    last = _call(model_call_id="p2", started_at=3.0 if case != "judge-cancelled-last" else 2.0, **policy, **cut)
    return [first, last], [first, *others, last], []


@pytest.mark.parametrize(
    "case",
    [
        "judge-cancelled-last",
        "judge-answered-before-the-cut",
        "judge-503-retried-before-the-cut",
        "simulator-overflow-after-an-answer",
        "verifier-judge-with-the-agents-instructions",
        "verifier-judge-by-response-id",
    ],
)
def test_another_caller_on_the_agents_model_server_leaves_the_cut_unexcused(tmp_path, case):
    """The event excuses a chain that is all the agent's. When a judge, a user simulator or a verifier-owned call
    shares the agent's model server, the rollout is judged as without the event; the timeout itself still counts."""
    owned, calls, verifier_references = _another_caller_on_the_agents_server(case)
    record = _owned_attempts(*owned) | {"timeouts": [BUDGET_EVENT]}
    if verifier_references:
        record["ng_trajectory"]["verifier_invocations"] = [
            {"invocation_id": "verify-0", "model_calls": verifier_references}
        ]
    result = run_health_checks(_write_fixture(tmp_path, [(record, calls)]), workers=1)
    [digest] = result.rollouts

    [finding] = [finding for finding in digest.findings if finding.check == "rollout_ended_on_failed_model_call"]
    assert finding.detail["error_category"] == "cancelled"
    assert digest.ended_on_error is True
    assert digest.ended_on_model_outcome is False
    assert result.summary["run"]["stats"]["timeouts"]["timed_out"] == 1


_TASK_OPENING = {"instructions": _SHARED_OPENING, "input": "solve the task"}
_SUBAGENT_OPENING = {"instructions": "You summarize a session.", "input": "summarize"}


def _unbound_cut_beside_bound_calls(case: str) -> tuple[list[dict], list[dict]]:
    """The calls the agent's turns bind, and every call on the agent's model server, ending on an unbound cut."""
    policy = {"model_ref": {"type": "responses_api_models", "name": "policy"}}
    cut = {"tokens_in": None, "tokens_out": None, **BUDGET_CUT}
    bound = _call(model_call_id="p1", started_at=1.0, request=_TASK_OPENING, client_session_id="agent", **policy)
    if case == "another-session-with-the-same-opening":
        unbound = _call(model_call_id="u1", started_at=2.0, request=_TASK_OPENING, client_session_id="other", **policy)
        return [bound], [bound, unbound | cut]
    subagent = _call(
        model_call_id="q1",
        started_at=1.5,
        response_id="r2",
        request=_SUBAGENT_OPENING,
        client_session_id="summary",
        **policy,
    )
    unbound = _call(model_call_id="u1", started_at=2.0, request=_TASK_OPENING, client_session_id="agent", **policy)
    return [bound, subagent], [bound, subagent, unbound | cut]


def test_an_unbound_cut_in_another_session_with_the_agents_opening_stays_flagged(tmp_path):
    """Two agents can share instructions: a captured session tells their conversations apart."""
    owned, calls = _unbound_cut_beside_bound_calls("another-session-with-the-same-opening")
    record = _owned_attempts(*owned) | {"timeouts": [BUDGET_EVENT]}
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, calls)]), workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}
    assert digest.ended_on_model_outcome is False


def test_an_unbound_cut_that_continues_a_bound_conversation_is_excused(tmp_path):
    """The chain holds two conversations the agent's turns own; the cut continues one of them without a binding."""
    owned, calls = _unbound_cut_beside_bound_calls("continues-a-bound-conversation")
    record = _owned_attempts(*owned) | {"timeouts": [BUDGET_EVENT]}
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, calls)]), workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}
    assert digest.ended_on_model_outcome is True


def test_an_unbound_chain_saved_without_requests_stays_flagged(tmp_path):
    """No call is bound and no request was saved, so nothing shows the chain is one conversation."""
    policy = {"model_ref": {"type": "responses_api_models", "name": "policy_model"}, "request": None}
    calls = [
        _call(model_call_id="p1", started_at=1.0, **policy),
        _call(model_call_id="p2", started_at=2.0, tokens_in=None, tokens_out=None, **policy, **BUDGET_CUT),
    ]
    record = _record(0, 0, refs=[], include_turn=False) | {
        "ng_policy_model_server": "policy_model",
        "timeouts": [BUDGET_EVENT],
    }
    record["ng_trajectory"]["gaps"] = [{"code": "model_call_ownership_unavailable", "detail": "capture:p1"}]
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, calls)]), workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}
    assert digest.ended_on_model_outcome is False


def test_an_agent_cut_its_turn_binds_is_excused_without_request_payloads(tmp_path):
    """A row saved without request payloads (`enrich_run_result(..., include_payloads=False)`) has no openings to
    compare. The calls a turn of the agent binds are still the agent's own."""
    policy = {"model_ref": {"type": "responses_api_models", "name": "policy"}, "request": None}
    agent_first = _call(model_call_id="p1", started_at=1.0, **policy)
    agent_cut = _call(model_call_id="p2", started_at=3.0, tokens_in=None, tokens_out=None, **policy, **BUDGET_CUT)
    record = _owned_attempts(agent_first, agent_cut) | {"timeouts": [BUDGET_EVENT]}
    result = run_health_checks(_write_fixture(tmp_path, [(record, [agent_first, agent_cut])]), workers=1)
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 0
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_model_outcome"] == 1


@pytest.mark.parametrize("reverse", [False, True], ids=["503-first", "cancelled-first"])
def test_an_unordered_chain_is_excused_only_when_every_failed_call_is_a_cut(tmp_path, reverse):
    """Without timestamps a chain has no known last call, so an HTTP 503 among its failed calls stays a failure
    whatever order the calls were saved in."""
    calls = [
        _call(model_call_id="a", tokens_in=None, tokens_out=None, **HTTP_503),
        _call(model_call_id="b", tokens_in=None, tokens_out=None, **BUDGET_CUT),
    ]
    calls = calls[::-1] if reverse else calls
    record = _owned_attempts(*calls) | {"timeouts": [BUDGET_EVENT]}
    result = run_health_checks(_write_fixture(tmp_path, [(record, calls)]), workers=1)
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 1
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_model_outcome"] == 0


def test_an_unordered_chain_of_cuts_is_excused(tmp_path):
    calls = [
        _call(model_call_id="a", tokens_in=None, tokens_out=None, **BUDGET_CUT),
        _call(model_call_id="b", tokens_in=None, tokens_out=None, **BUDGET_CUT_NO_STATUS),
    ]
    record = _owned_attempts(*calls) | {"timeouts": [BUDGET_EVENT]}
    result = run_health_checks(_write_fixture(tmp_path, [(record, calls)]), workers=1)
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_model_outcome"] == 1


def test_a_typed_event_speaks_for_the_named_policy_server_when_no_turn_owns_a_call(tmp_path):
    """A row may bind no call to a turn (`model_call_ownership_unavailable`): the policy model server the row names
    marks its agent's calls, so the typed event excuses the policy's ending and a judge's stays flagged."""
    policy = {"model_ref": {"type": "responses_api_models", "name": "policy_model"}}
    judge = {"model_ref": {"type": "responses_api_models", "name": "judge"}}
    policy_calls = [
        _call(model_call_id="p1", started_at=1.0, **policy),
        _call(model_call_id="p2", started_at=2.0, tokens_in=None, tokens_out=None, **policy, **BUDGET_CUT),
    ]
    judge_calls = [
        _call(model_call_id="j1", started_at=3.0, response_id="r2", **judge),
        _call(model_call_id="j2", started_at=4.0, tokens_in=None, tokens_out=None, **judge, **BUDGET_CUT),
    ]
    record = _record(0, 0, refs=[], include_turn=False) | {
        "ng_policy_model_server": "policy_model",
        "timeouts": [BUDGET_EVENT],
    }
    record["ng_trajectory"]["gaps"] = [{"code": "model_call_ownership_unavailable", "detail": "capture:p1"}]

    policy_only = run_health_checks(_write_fixture(tmp_path, [(record, policy_calls)]), workers=1)
    [digest] = policy_only.rollouts
    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}
    assert policy_only.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 0
    assert policy_only.summary["run"]["stats"]["model_call_errors"]["ended_on_model_outcome"] == 1

    with_judge = run_health_checks(_write_fixture(tmp_path, [(record, policy_calls + judge_calls)]), workers=1)
    [digest] = with_judge.rollouts
    [finding] = [finding for finding in digest.findings if finding.check == "rollout_ended_on_failed_model_call"]
    assert finding.detail["model_ref"] == "responses_api_models/judge"
    assert with_judge.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 1


def test_the_named_policy_server_does_not_claim_a_chain_without_a_model_ref(tmp_path):
    """A call without a model_ref names no model: the row's policy server name does not make its chain the agent's."""
    unnamed = [
        _call(model_call_id="u1", started_at=1.0),
        _call(model_call_id="u2", started_at=2.0, tokens_in=None, tokens_out=None, **BUDGET_CUT),
    ]
    record = _record(0, 0, refs=[], include_turn=False) | {
        "ng_policy_model_server": "policy_model",
        "timeouts": [BUDGET_EVENT],
    }
    result = run_health_checks(_write_fixture(tmp_path, [(record, unnamed)]), workers=1)
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 1
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_model_outcome"] == 0


@pytest.mark.parametrize("read", ["in memory", "from JSONL"])
@pytest.mark.parametrize("session", [None, "session-1"], ids=["no session", "one session"])
@pytest.mark.parametrize("openings", ["different", "identical"])
def test_referenced_image_openings_compare_as_their_images(tmp_path, openings, session, read):
    """With ``row_media: reference`` a request's images are null in the row. Two conversations that open with
    different images are still two conversations, so an overflow in one is not excused by an answer in the other;
    two that open with the same image are one, as with the images inline."""
    from nemo_gym.rollouts.rollout_health import evaluate_record
    from nemo_gym.trajectory.row_media import NG_ROW_MEDIA_KEY, reference_row_media, rollouts_media_location

    def opening(seed: str) -> dict:
        image = {"type": "input_image", "image_url": "data:image/png;base64," + seed * 2000, "detail": "auto"}
        return {"role": "user", "content": [image]}

    answered = _call(
        model_call_id="first",
        started_at=1.0,
        model_ref=_POLICY_REF,
        client_session_id=session,
        request={"input": [opening("QUFB")]},
    )
    overflow = _call(
        model_call_id="last",
        started_at=2.0,
        tokens_in=None,
        tokens_out=0,
        model_ref=_POLICY_REF,
        client_session_id=session,
        request={"input": [opening("QkJC" if openings == "different" else "QUFB"), {"role": "user", "content": "go"}]},
        **CONTEXT_OVERFLOWS["propagated"],
    )
    inline = _owned_attempts(answered, overflow)
    inline["ng_trajectory"]["model_calls"] = [_trajectory_call(call) for call in (answered, overflow)]
    referenced = deepcopy(inline)
    rollout_path = tmp_path / "rollouts.jsonl"
    assert reference_row_media(referenced, rollouts_media_location(rollout_path, "0-0")).references == 2
    assert referenced["ng_trajectory"]["model_calls"][1]["request"]["input"][0]["content"][0]["image_url"] is None

    def checks(record: dict) -> tuple[set[str], list[str]]:
        if read == "in memory":
            digest = evaluate_record(record, frozenset())
        else:
            rollout_path.write_bytes(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))
            [digest] = run_health_checks(rollout_path, workers=1).rollouts
        return {finding.check for finding in digest.findings}, digest.unobserved

    found, unobserved = checks(referenced)
    assert (found, unobserved) == checks(inline)
    assert ("rollout_ended_on_failed_model_call" in found) is (openings == "different")
    assert "rollout_ended_on_failed_model_call" not in unobserved
    assert NG_ROW_MEDIA_KEY in referenced  # the checks read the row without changing it


def _conversation(dialect: str, opening: str, *messages: str) -> dict:
    """A chat or Responses request whose conversation opens with `opening`."""
    turns = [{"role": "user", "content": message} for message in messages]
    if dialect == "responses":
        return {"instructions": opening, "input": turns}
    return {"messages": [{"role": "system", "content": opening}, *turns]}


@pytest.mark.parametrize("dialect", ["chat", "responses"])
def test_an_overflow_after_an_answer_in_the_same_conversation_is_not_flagged(tmp_path, dialect):
    """A multi-turn agent answered, then its own conversation outgrew the window: its calls open the same way."""
    answered = _call(
        model_call_id="first",
        started_at=1.0,
        model_ref=_POLICY_REF,
        request=_conversation(dialect, "You are an agent.", "task"),
    )
    overflow = _call(
        model_call_id="last",
        started_at=2.0,
        tokens_in=None,
        tokens_out=0,
        model_ref=_POLICY_REF,
        request=_conversation(dialect, "You are an agent.", "task", "next step"),
        **CONTEXT_OVERFLOWS["propagated"],
    )
    rollout_path = _write_fixture(tmp_path, [(_owned_attempts(answered, overflow), [answered, overflow])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}


def _referenced_overflow_fixture(tmp_path: Path, answered_opening: str, *, capture_format: str) -> Path:
    """A rollout written with ``model_call_payloads: reference``: an answer, then a context overflow.

    Its requests are only in the capture; the row names each one's capture line.
    """
    from nemo_gym.models.model_call_capture import CaptureStore

    answered = _call(
        model_call_id="first",
        started_at=1.0,
        model_ref=_POLICY_REF,
        request=_conversation("responses", answered_opening, "task"),
    )
    overflow = _call(
        model_call_id="last",
        call_index=1,
        started_at=2.0,
        tokens_in=None,
        tokens_out=0,
        model_ref=_POLICY_REF,
        request=_conversation("responses", "You are an agent.", "task", "next step"),
        **CONTEXT_OVERFLOWS["propagated"],
    )
    store = CaptureStore(tmp_path / "model-calls", capture_format=capture_format)
    for call in (answered, overflow):
        store.record("0-0", {"model_call_id": call["model_call_id"], "request": call["request"]})
    stored = deepcopy(_owned_attempts(answered, overflow))
    stored["ng_trajectory"]["model_calls"] = [
        {
            **_trajectory_call(call),
            "request": None,
            "payload_ref": {
                "capture_file": "0-0.capture.jsonl",
                "call_index": index,
                "model_call_id": call["model_call_id"],
            },
        }
        for index, call in enumerate((answered, overflow))
    ]
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(stored, option=orjson.OPT_APPEND_NEWLINE))
    return rollout_path


@pytest.mark.parametrize("capture_format", ["full", "delta"])
def test_a_referenced_request_is_read_from_the_capture(tmp_path: Path, capture_format: str) -> None:
    """With ``model_call_payloads: reference`` the checks compare conversations through the capture."""
    rollout_path = _referenced_overflow_fixture(tmp_path, "You are an agent.", capture_format=capture_format)

    result = run_health_checks(rollout_path, workers=1, model_call_capture_dirs=[tmp_path / "model-calls"])
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}
    assert "rollout_ended_on_failed_model_call" not in digest.unobserved
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 0


def test_a_referenced_request_of_another_conversation_still_flags_the_overflow(tmp_path: Path) -> None:
    rollout_path = _referenced_overflow_fixture(tmp_path, "You play the customer.", capture_format="delta")

    [digest] = run_health_checks(rollout_path, workers=1, model_call_capture_dirs=[tmp_path / "model-calls"]).rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}


@pytest.mark.parametrize("captures", ["not given", "deleted", "not readable"])
def test_an_unreadable_referenced_request_leaves_its_check_unobserved(tmp_path: Path, captures: str) -> None:
    """Without the capture the conversations cannot be compared: the check says nothing rather than guess."""
    rollout_path = _referenced_overflow_fixture(tmp_path, "You are an agent.", capture_format="delta")
    capture_dirs = [] if captures == "not given" else [tmp_path / "model-calls"]
    if captures == "deleted":
        (tmp_path / "model-calls" / "0-0.capture.jsonl").unlink()
    if captures == "not readable":
        _make_unreadable(tmp_path / "model-calls" / "0-0.capture.jsonl")

    result = run_health_checks(rollout_path, workers=1, model_call_capture_dirs=capture_dirs)
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}
    assert "rollout_ended_on_failed_model_call" in digest.unobserved
    assert "check_execution_error" not in {finding.check for finding in digest.findings}
    # `ended_on_error` counts what that check would flag; an unobserved check flags nothing, so it is left out.
    assert digest.ended_on_error is False
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 0


def test_a_referenced_line_that_now_holds_another_call_leaves_the_check_unobserved(tmp_path: Path) -> None:
    from nemo_gym.models.model_call_capture import CaptureStore

    rollout_path = _referenced_overflow_fixture(tmp_path, "You are an agent.", capture_format="delta")
    store = CaptureStore(tmp_path / "model-calls", capture_format="delta")
    store.delete("0-0")
    for call_id in ("other-0", "other-1"):
        store.record("0-0", {"model_call_id": call_id, "request": {"instructions": "You are an agent.", "input": []}})

    [digest] = run_health_checks(rollout_path, workers=1, model_call_capture_dirs=[tmp_path / "model-calls"]).rollouts

    assert "rollout_ended_on_failed_model_call" in digest.unobserved


def test_a_referenced_rollout_that_recovered_from_a_failure_needs_no_capture(tmp_path: Path) -> None:
    """Only an overflow compares conversations: a chain that ended on success is judged without reading requests."""
    failed = _call(model_call_id="first", started_at=1.0, model_ref=_POLICY_REF, **FAILED_ATTEMPTS["http_500"])
    answered = _call(model_call_id="last", call_index=1, started_at=2.0, model_ref=_POLICY_REF)
    stored = _owned_attempts(failed, answered)
    stored["ng_trajectory"]["model_calls"] = [
        {
            **_trajectory_call(call),
            "request": None,
            "payload_ref": {
                "capture_file": "0-0.capture.jsonl",
                "call_index": index,
                "model_call_id": call["model_call_id"],
            },
        }
        for index, call in enumerate((failed, answered))
    ]
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(stored, option=orjson.OPT_APPEND_NEWLINE))

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" not in digest.unobserved
    assert digest.ended_on_error is False


def _make_unreadable(path: Path) -> None:
    path.chmod(0)
    if os.access(path, os.R_OK):
        pytest.skip("this user reads files without read permission")


def _referenced_call(call: dict, index: int) -> dict:
    """A trajectory model call whose request the row only references, as ``model_call_payloads: reference`` writes."""
    return {
        **_trajectory_call(call),
        "request": None,
        "payload_ref": {
            "capture_file": "0-0.capture.jsonl",
            "call_index": index,
            "model_call_id": call["model_call_id"],
        },
    }


_SIMULATOR_REF = {"type": "responses_api_models", "name": "user_simulator"}


def test_the_exemption_compares_openings_linearly_on_a_long_unbound_chain(monkeypatch) -> None:
    """A long chain with no bound calls, as a named-policy row has, is judged with a linear number of opening
    comparisons: whether the chain holds one conversation is worked out once, not once per call."""
    from nemo_gym.rollouts.health import checks

    comparisons = []

    class Opening:
        def __init__(self, key: str) -> None:
            self.key = key

        def __eq__(self, other: object) -> bool:
            comparisons.append(1)
            return isinstance(other, Opening) and self.key == other.key

        def __hash__(self) -> int:
            return hash(self.key)

    monkeypatch.setattr(checks, "_conversation_head", lambda call: Opening("agent"))
    chain = [_call(model_call_id=f"c{index}", call_index=index, started_at=float(index)) for index in range(299)]
    chain.append(
        _call(model_call_id="cut", call_index=299, started_at=299.0, tokens_in=None, tokens_out=None, **BUDGET_CUT)
    )

    assert checks._unexcused_ending(chain, True, ()) is None
    assert len(comparisons) <= 4 * len(chain)


def test_a_bound_cut_with_referenced_requests_needs_no_capture(tmp_path: Path) -> None:
    """The agent's turns bind both calls and the row only references their requests. The excused cut needs no
    opening, so it is not flagged when no capture can be read."""
    answered = _call(model_call_id="p1", started_at=1.0, model_ref=_POLICY_REF)
    cut = _call(
        model_call_id="p2",
        call_index=1,
        started_at=2.0,
        tokens_in=None,
        tokens_out=None,
        model_ref=_POLICY_REF,
        **BUDGET_CUT,
    )
    stored = _owned_attempts(answered, cut) | {"timeouts": [BUDGET_EVENT]}
    stored["ng_trajectory"]["model_calls"] = [_referenced_call(answered, 0), _referenced_call(cut, 1)]
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(stored, option=orjson.OPT_APPEND_NEWLINE))

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}
    assert "rollout_ended_on_failed_model_call" not in digest.unobserved
    assert digest.ended_on_error is False
    assert digest.ended_on_model_outcome is True


def test_an_unbound_cut_whose_requests_cannot_be_read_stays_flagged(tmp_path: Path) -> None:
    """The agent's turns do not bind the cancelled call and the row only references the requests, with no capture to
    read them. Nothing shows the call is the agent's, so the rollout is judged as without the event: flagged, and the
    check observed."""
    answered = _call(model_call_id="p1", started_at=1.0, model_ref=_POLICY_REF)
    cut = _call(
        model_call_id="p2",
        call_index=1,
        started_at=2.0,
        tokens_in=None,
        tokens_out=None,
        model_ref=_POLICY_REF,
        **BUDGET_CUT,
    )
    stored = _owned_attempts(answered) | {"timeouts": [BUDGET_EVENT]}
    stored["ng_trajectory"]["model_calls"] = [_referenced_call(answered, 0), _referenced_call(cut, 1)]
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(stored, option=orjson.OPT_APPEND_NEWLINE))

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}
    assert "rollout_ended_on_failed_model_call" not in digest.unobserved
    assert digest.ended_on_error is True
    assert digest.ended_on_model_outcome is False


@pytest.mark.parametrize("judge_last", [True, False], ids=["judge-503-last", "judge-503-before-cut"])
def test_an_unreadable_judge_request_never_hides_its_http_failure(tmp_path: Path, judge_last: bool) -> None:
    """The judge's request is only referenced and no capture holds it. The agent's timeout event never turns the
    judge's HTTP 503 into an unobserved check: a 503 that ends the chain is conclusive without the request, and a
    chain whose conversations cannot be told apart is judged as without the event."""
    agent_first = _call(model_call_id="p1", started_at=1.0, model_ref=_POLICY_REF)
    judge = _call(
        model_call_id="j1",
        call_index=1,
        started_at=4.0 if judge_last else 2.0,
        tokens_in=None,
        tokens_out=None,
        model_ref=_POLICY_REF,
        client_session_id="judge",
        **HTTP_503,
    )
    agent_cut = _call(
        model_call_id="p2",
        call_index=2,
        started_at=3.0,
        tokens_in=None,
        tokens_out=None,
        model_ref=_POLICY_REF,
        **BUDGET_CUT,
    )
    stored = _owned_attempts(agent_first, agent_cut) | {"timeouts": [BUDGET_EVENT]}
    stored["ng_trajectory"]["model_calls"] = [
        _trajectory_call(agent_first),
        _referenced_call(judge, 1),
        _trajectory_call(agent_cut),
    ]
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(stored, option=orjson.OPT_APPEND_NEWLINE))

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}
    assert "rollout_ended_on_failed_model_call" not in digest.unobserved
    assert digest.ended_on_error is True
    assert digest.ended_on_model_outcome is False


def test_an_unavailable_comparison_keeps_another_models_failure(tmp_path: Path) -> None:
    """The policy ended on an HTTP 500; the user simulator ended on an overflow whose conversations cannot be
    compared without the capture. The 500 is conclusive on its own: it is reported and the rollout is unhealthy, and
    only the check's coverage is incomplete."""
    failed = _call(
        model_call_id="policy",
        started_at=2.0,
        tokens_in=None,
        tokens_out=None,
        model_ref=_POLICY_REF,
        **FAILED_ATTEMPTS["http_500"],
    )
    answered = _call(
        model_call_id="simulator-answer",
        call_index=1,
        started_at=1.0,
        model_ref=_SIMULATOR_REF,
        request=_conversation("responses", "You play the customer.", "hi"),
    )
    overflow = _call(
        model_call_id="simulator-overflow",
        call_index=2,
        started_at=3.0,
        tokens_in=None,
        tokens_out=0,
        model_ref=_SIMULATOR_REF,
        request=_conversation("responses", "You play the customer.", "hi", "more"),
        **CONTEXT_OVERFLOWS["propagated"],
    )
    stored = deepcopy(_owned_attempts(failed, answered, overflow))
    stored["ng_trajectory"]["model_calls"] = [
        _trajectory_call(failed),
        _referenced_call(answered, 1),
        _referenced_call(overflow, 2),
    ]
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(stored, option=orjson.OPT_APPEND_NEWLINE))

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    ended = [finding for finding in digest.findings if finding.check == "rollout_ended_on_failed_model_call"]
    assert [finding.detail["model_ref"] for finding in ended] == ["responses_api_models/policy_model"]
    assert digest.verdict == "unhealthy"
    assert "rollout_ended_on_failed_model_call" in digest.unobserved


def test_an_unavailable_comparison_keeps_another_turns_hollow_finding(tmp_path: Path) -> None:
    """Turn 1 ends on an overflow that only a comparison of referenced requests could excuse; turn 2 is empty
    after an ordinary call. Turn 2 is hollow whatever the comparison says."""
    answered = _call(
        model_call_id="c0",
        response_id="r0",
        started_at=1.0,
        model_ref=_POLICY_REF,
        request=_conversation("responses", "You are an agent.", "task"),
    )
    overflow = _call(
        model_call_id="c1",
        response_id="r1",
        call_index=1,
        started_at=2.0,
        tokens_in=None,
        tokens_out=0,
        model_ref=_POLICY_REF,
        request=_conversation("responses", "You are an agent.", "task", "next"),
        **CONTEXT_OVERFLOWS["propagated"],
    )
    empty = _call(model_call_id="c2", response_id="r2", call_index=2, started_at=3.0, tokens_out=0, response={})
    record = _record(0, 0, answer=None, refs=[{"model_call_id": "c1"}], include_response_output=False)
    second_turn = dict(record["ng_trajectory"]["turns"][0])
    second_turn.update(turn_no=2, timestamp=2.0, model_calls=[{"model_call_id": "c2"}])
    record["ng_trajectory"]["turns"].append(second_turn)
    record["ng_trajectory"]["model_calls"] = [
        _referenced_call(answered, 0),
        _referenced_call(overflow, 1),
        _trajectory_call(empty),
    ]
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    hollow = [finding.locator for finding in digest.findings if finding.check == "agent_turn_hollow"]
    assert hollow == [{"turn": 2}]
    assert digest.verdict == "unhealthy"
    assert "agent_turn_hollow" in digest.unobserved


def test_a_referenced_request_is_found_in_whichever_capture_dir_holds_its_call(tmp_path: Path) -> None:
    """A resubmitted run's capture dirs can each hold ``0-0.capture.jsonl`` for other calls; the order they are
    given in must not decide whether the row's call is found."""
    from nemo_gym.models.model_call_capture import CaptureStore

    rollout_path = _referenced_overflow_fixture(tmp_path, "You are an agent.", capture_format="delta")
    other = CaptureStore(tmp_path / "other-run", capture_format="delta")
    for call_id in ("other-0", "other-1"):
        other.record("0-0", {"model_call_id": call_id, "request": _conversation("responses", "You play.", "x")})
    orders = ([tmp_path / "other-run", tmp_path / "model-calls"], [tmp_path / "model-calls", tmp_path / "other-run"])

    digests = [run_health_checks(rollout_path, workers=1, model_call_capture_dirs=dirs).rollouts[0] for dirs in orders]

    for digest in digests:
        assert "rollout_ended_on_failed_model_call" not in digest.unobserved
        assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}
    assert digests[0].verdict == digests[1].verdict and digests[0].findings == digests[1].findings


def _screenshot(seed: int, size: int) -> str:
    payload = hashlib.sha256(str(seed).encode()).digest() * (size // 32)
    return "data:image/png;base64," + base64.b64encode(payload).decode()


def _screenshot_session(directory: Path, calls: int) -> dict:
    """A delta capture of one agent conversation that opens with a screenshot; each call adds a large tool output
    and another screenshot. Returns the conversation's opening message."""
    from nemo_gym.models.model_call_capture import CaptureStore

    store = CaptureStore(directory, capture_format="delta")
    opening = {"role": "user", "content": [{"type": "input_image", "image_url": _screenshot(0, 16_384)}]}
    history: list = [opening]
    for index in range(calls):
        output = [
            {"type": "input_text", "text": f"{index} " + "o" * 65_536},
            {"type": "input_image", "image_url": _screenshot(index + 1, 16_384)},
        ]
        history = history + [{"type": "function_call_output", "call_id": f"t{index}", "output": output}]
        store.record("0-0", {"model_call_id": f"c{index}", "model_ref": _POLICY_REF, "request": {"input": history}})
    return opening


def _traced_peak(function) -> tuple[int, object]:
    gc.collect()
    tracemalloc.start()
    try:
        value = function()
        return tracemalloc.get_traced_memory()[1], value
    finally:
        tracemalloc.stop()


def test_reading_a_referenced_opening_does_not_rebuild_other_histories(tmp_path: Path) -> None:
    """The overflow comparison needs only each call's opening: whether the early or the late call is referenced,
    memory does not grow with the histories and screenshots the capture holds."""
    from nemo_gym.models.model_call_capture import CaptureStore
    from nemo_gym.rollouts.model_calls import iter_capture_requests

    def heads(directory: Path, calls: int) -> tuple[int, object]:
        read = health._referenced_conversation_heads([directory])
        refs = [
            {"capture_file": "0-0.capture.jsonl", "call_index": index, "model_call_id": f"c{index}"}
            for index in (0, calls - 1)
        ]
        return _traced_peak(lambda: [read(ref) for ref in refs])

    def rebuilt(directory: Path) -> int:
        """The baseline: rebuilding every request, as the merge does when the row keeps its payloads."""
        return _traced_peak(lambda: list(iter_capture_requests(CaptureStore(directory), "0-0")))[0]

    opening = _screenshot_session(tmp_path / "short", 40)
    assert _screenshot_session(tmp_path / "long", 80) == opening
    short_peak, short_heads = heads(tmp_path / "short", 40)
    long_peak, long_heads = heads(tmp_path / "long", 80)

    key = opening_key({"input": [opening]})
    assert short_heads == long_heads == [key, key]
    # 40 more calls add about 3.3 MB of history and screenshots; their openings add well under 1% of that.
    history_growth = rebuilt(tmp_path / "long") - rebuilt(tmp_path / "short")
    assert history_growth > 3_000_000
    assert long_peak - short_peak < history_growth / 100


def test_reading_referenced_openings_keeps_none_of_the_first_messages(tmp_path: Path) -> None:
    """Each call opens its own conversation with a large first message and a screenshot, under the same short
    instructions, which are the opening the comparison uses. Scanning the capture keeps only a key per call."""
    from nemo_gym.models.model_call_capture import CaptureStore

    def capture(directory: Path, calls: int) -> None:
        store = CaptureStore(directory, capture_format="delta")
        for index in range(calls):
            first = {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"{index} " + "m" * 131_072},
                    {"type": "input_image", "image_url": _screenshot(index + 1, 16_384)},
                ],
            }
            request = {"instructions": "agent", "input": [first]}
            store.record("0-0", {"model_call_id": f"c{index}", "model_ref": _POLICY_REF, "request": request})

    def heads(directory: Path, calls: int) -> tuple[int, object]:
        read = health._referenced_conversation_heads([directory])
        refs = [
            {"capture_file": "0-0.capture.jsonl", "call_index": index, "model_call_id": f"c{index}"}
            for index in (0, calls - 1)
        ]
        return _traced_peak(lambda: [read(ref) for ref in refs])

    capture(tmp_path / "short", 160)
    capture(tmp_path / "long", 320)
    short_peak, short_heads = heads(tmp_path / "short", 160)
    long_peak, long_heads = heads(tmp_path / "long", 320)

    key = opening_key({"instructions": "agent"})
    assert short_heads == long_heads == [key, key]
    # The 160 more first messages hold over 23 MB; reading their openings adds only their keys.
    assert long_peak - short_peak < 1_000_000


@pytest.mark.parametrize("dialect", ["chat", "responses"])
@pytest.mark.parametrize("opening", ["You play the customer.", None], ids=["another_conversation", "no_request"])
def test_an_answer_outside_the_overflowing_conversation_does_not_excuse_it(tmp_path, dialect, opening):
    """tau2 can serve its user simulator from the policy's own model server, and the simulator speaks first. Its
    answer says nothing of whether the agent's request fit, and neither does an answer whose request was not
    captured."""
    answered = _call(
        model_call_id="simulator",
        started_at=1.0,
        model_ref=_POLICY_REF,
        request=_conversation(dialect, opening, "hello") if opening else None,
    )
    overflow = _call(
        model_call_id="agent",
        started_at=2.0,
        tokens_in=None,
        tokens_out=0,
        model_ref=_POLICY_REF,
        request=_conversation(dialect, "You are an agent.", "task"),
        **CONTEXT_OVERFLOWS["propagated"],
    )
    rollout_path = _write_fixture(tmp_path, [(_unreferenced_failure_record([]), [answered, overflow])])

    result = run_health_checks(rollout_path, workers=1)
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 1


@pytest.mark.parametrize(
    "harness_sessions,flagged",
    [((None, None), True), (("shared", "shared"), False)],
    ids=["two_sessions", "two_activations_of_one_harness_session"],
)
def test_a_session_tells_apart_conversations_that_open_alike(tmp_path, harness_sessions, flagged):
    """Two sessions can share an agent's instructions: one session's answer says nothing of whether the other's first
    request fit. Activations of one harness session continue one conversation."""
    answered = _call(
        model_call_id="first",
        started_at=1.0,
        model_ref=_POLICY_REF,
        client_session_id="s1",
        request=_conversation("chat", "You are an agent.", "task A"),
    )
    overflow = _call(
        model_call_id="second",
        started_at=2.0,
        tokens_in=None,
        tokens_out=0,
        model_ref=_POLICY_REF,
        client_session_id="s2",
        request=_conversation("chat", "You are an agent.", "task B"),
        **CONTEXT_OVERFLOWS["propagated"],
    )
    record = _unreferenced_failure_record([])
    record["ng_trajectory"]["invocations"] = [
        {"kind": "agent_invocation", "invocation_id": session, "status": "completed"}
        | ({"harness_session_id": harness} if harness else {})
        for session, harness in zip(("s1", "s2"), harness_sessions)
    ]
    rollout_path = _write_fixture(tmp_path, [(record, [answered, overflow])])

    result = run_health_checks(rollout_path, workers=1)
    [digest] = result.rollouts

    assert ("rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}) is flagged
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == int(flagged)


def test_an_empty_overflow_turn_stays_hollow_when_no_other_check_accounts_for_it(tmp_path: Path) -> None:
    """Without timestamps, an overflow beside another conversation's answer cannot be ordered, so
    `rollout_ended_on_failed_model_call` says nothing: the empty turn is then the only finding left."""
    answered = _call(model_call_id="aux", model_ref=_POLICY_REF, request={"input": "another conversation"})
    overflow = _call(
        model_ref=_POLICY_REF, tokens_in=None, tokens_out=0, response={}, **CONTEXT_OVERFLOWS["answered_locally"]
    )
    record = _record(0, 0, answer=None, include_response_output=False)
    rollout_path = _write_fixture(tmp_path, [(record, [answered, overflow])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    checks = {finding.check for finding in digest.findings}
    assert "agent_turn_hollow" in checks
    assert "rollout_ended_on_failed_model_call" not in checks
    assert digest.verdict == "unhealthy"


def test_an_unordered_chain_of_an_overflow_and_a_transport_failure_still_flags(tmp_path: Path) -> None:
    calls = [
        _call(call_index=0, model_call_id=None, response_id=None, tokens_out=0, **CONTEXT_OVERFLOWS["propagated"]),
        _call(call_index=1, model_call_id=None, response_id=None, **FAILED_ATTEMPTS["cancelled"]),
    ]
    rollout_path = _write_fixture(tmp_path, [(_unreferenced_failure_record([]), calls)])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}


def test_an_empty_retry_after_a_context_overflow_in_the_same_turn_is_still_hollow(tmp_path: Path) -> None:
    """Only the turn's last call can excuse it: a successful empty retry after an overflow is hollow."""
    overflow = _call(
        model_call_id="overflow",
        response_id="r-overflow",
        started_at=1.0,
        tokens_in=None,
        tokens_out=0,
        model_ref=_POLICY_REF,
        **CONTEXT_OVERFLOWS["propagated"],
    )
    retry = _call(
        model_call_id="retry",
        response_id="r-retry",
        call_index=1,
        started_at=2.0,
        tokens_out=1,
        response={},
        model_ref=_POLICY_REF,
    )
    record = _record(
        0,
        0,
        answer=None,
        refs=[{"model_call_id": "overflow"}, {"model_call_id": "retry"}],
        include_response_output=False,
        usage={"input_tokens": 3, "output_tokens": 1},
    )
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, [overflow, retry])]), workers=1).rollouts

    checks = {finding.check for finding in digest.findings}
    assert "agent_turn_hollow" in checks
    assert "rollout_ended_on_failed_model_call" not in checks
    assert digest.verdict == "unhealthy"


@pytest.mark.parametrize("failure", FAILED_ATTEMPTS.values(), ids=FAILED_ATTEMPTS.keys())
def test_an_empty_turn_ending_on_a_context_overflow_after_a_failed_call_is_not_hollow(tmp_path, failure):
    failed = _call(
        model_call_id="failed", response_id="r-failed", started_at=1.0, tokens_in=None, tokens_out=None, **failure
    )
    overflow = _call(
        model_call_id="overflow",
        response_id="r-overflow",
        call_index=1,
        started_at=2.0,
        tokens_in=None,
        tokens_out=0,
        model_ref=_POLICY_REF,
        **CONTEXT_OVERFLOWS["propagated"],
    )
    record = _record(
        0,
        0,
        answer=None,
        refs=[{"model_call_id": "failed"}, {"model_call_id": "overflow"}],
        include_response_output=False,
    )
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, [failed, overflow])]), workers=1).rollouts

    assert "agent_turn_hollow" not in {finding.check for finding in digest.findings}


def test_an_empty_turn_whose_own_reference_does_not_resolve_is_still_hollow(tmp_path: Path) -> None:
    """Turn 2 names the overflow call with a stale response id, so the call that turn 1 resolved excuses only turn 1."""
    overflow = _call(
        tokens_in=None, tokens_out=0, response={}, model_ref=_POLICY_REF, **CONTEXT_OVERFLOWS["answered_locally"]
    )
    record = _record(0, 0, answer=None, refs=[{"model_call_id": "c1"}], include_response_output=False)
    stale_turn = dict(record["ng_trajectory"]["turns"][0])
    stale_turn.update(turn_no=2, timestamp=2.0, model_calls=[{"model_call_id": "c1", "response_id": "stale"}])
    record["ng_trajectory"]["turns"].append(stale_turn)
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, [overflow])]), workers=1).rollouts

    hollow = [finding.locator for finding in digest.findings if finding.check == "agent_turn_hollow"]
    assert hollow == [{"turn": 2}]
    assert "trajectory_capture_mismatch" in {finding.check for finding in digest.findings}


def test_an_ambiguous_response_reference_is_not_excused_but_an_exact_call_reference_is(tmp_path: Path) -> None:
    """Two overflow calls share one model and response id: the call-id reference resolves, the response-id one
    matches both calls and excuses nothing."""
    shared = {"response_id": "shared", "tokens_in": None, "tokens_out": 0, "response": {}, "model_ref": _POLICY_REF}
    first = _call(model_call_id="c1", **shared, **CONTEXT_OVERFLOWS["answered_locally"])
    second = _call(model_call_id="c2", call_index=1, **shared, **CONTEXT_OVERFLOWS["answered_locally"])
    record = _record(0, 0, answer=None, refs=[{"model_call_id": "c1"}], include_response_output=False)
    ambiguous_turn = dict(record["ng_trajectory"]["turns"][0])
    ambiguous_turn.update(turn_no=2, timestamp=2.0, model_calls=[{"model_ref": _POLICY_REF, "response_id": "shared"}])
    record["ng_trajectory"]["turns"].append(ambiguous_turn)
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, [first, second])]), workers=1).rollouts

    hollow = [finding.locator for finding in digest.findings if finding.check == "agent_turn_hollow"]
    assert hollow == [{"turn": 2}]


def test_an_incomplete_capture_excuses_no_empty_turn(tmp_path: Path) -> None:
    """An incomplete capture leaves `rollout_ended_on_failed_model_call` unobserved: it cannot flag a request that
    never fit, so the empty turn is still hollow."""
    overflow = _call(
        tokens_in=None, tokens_out=0, response={}, model_ref=_POLICY_REF, **CONTEXT_OVERFLOWS["answered_locally"]
    )
    record = _record(0, 0, answer=None, refs=[{"model_call_id": "c1"}], include_response_output=False)
    record["ng_trajectory"]["gaps"] = [{"code": "model_call_capture_incomplete"}]
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, [overflow])]), workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" in digest.unobserved
    assert "agent_turn_hollow" in {finding.check for finding in digest.findings}


def test_a_400_without_the_overflow_category_still_flags(tmp_path: Path) -> None:
    """The overflow is read from the recorded category, never inferred from a 400 alone."""
    succeeded = _call(model_call_id="first", started_at=1.0)
    rejected = _call(
        model_call_id="last",
        started_at=2.0,
        status_code=400,
        upstream_status_code=400,
        upstream_attempted=True,
        error_category="client_error",
        tokens_in=None,
        tokens_out=None,
        **_NO_GENERATION,
    )
    rollout_path = _write_fixture(tmp_path, [(_owned_attempts(succeeded, rejected), [succeeded, rejected])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}


def test_a_body_capture_could_not_parse_still_needs_token_counts(tmp_path: Path) -> None:
    """`capture_parse_error` marks a 2xx call whose body was unreadable: a capture defect, not a failed call."""
    unparsed = _call(
        error_category="capture_parse_error", response=None, tokens_in=None, tokens_out=None, **_NO_GENERATION
    )
    rollout_path = _write_fixture(tmp_path, [(_record(0, 0), [unparsed])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "model_call_missing_token_counts" in {finding.check for finding in digest.findings}
    assert digest.model_call_errors_usage_unknown == 0


def test_the_check_is_unobserved_when_no_calls_were_captured(tmp_path: Path) -> None:
    record = _unreferenced_failure_record([])
    rollout_path = _write_fixture(tmp_path, [(record, [])])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert "rollout_ended_on_failed_model_call" in digest.unobserved


def test_a_producer_reporting_no_turns_is_missing_turns_not_unobserved() -> None:
    """`rollout_missing_agent_turns` exists to catch a rollout with no turns,
    and was skipped in exactly that case: `turns_unavailable` was appended
    whenever the turn list was empty, and the AGENT_TURNS gate then dropped the
    check."""
    result = {
        "ng_trajectory": {
            "task_id": "0",
            "rollout_id": "0-0",
            "invocations": [{"kind": "agent_invocation", "invocation_id": "root", "status": "incomplete"}],
            "turns": [],
        }
    }
    trajectory = trajectory_builder._build_trajectory_record({"_ng_task_index": 0, "_ng_rollout_index": 0}, result)

    assert "turns_unavailable" not in {gap.code for gap in trajectory.gaps}


def test_an_agent_that_publishes_no_trajectory_still_reports_turns_unavailable() -> None:
    """Regression guard: 45 of 47 agents publish no `TrajectoryRecord`. Their
    turns are genuinely unavailable, not empty, and must stay unobserved rather
    than turn the whole fleet unhealthy."""
    trajectory = trajectory_builder._build_trajectory_record({"_ng_task_index": 0, "_ng_rollout_index": 0}, {})

    assert "turns_unavailable" in {gap.code for gap in trajectory.gaps}


def test_the_ended_on_error_statistic_and_the_finding_agree(tmp_path: Path) -> None:
    """The digest already reported `ended_on_error` for this rollout while the
    verdict stayed `unobserved` -- the gate knew and said nothing. Both now read
    one predicate, so they cannot drift apart again."""
    record = _unreferenced_failure_record([])
    calls = [_call(call_index=0, model_call_id=None, response_id=None, status_code=500)]
    rollout_path = _write_fixture(tmp_path, [(record, calls)])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert digest.ended_on_error is True
    assert "rollout_ended_on_failed_model_call" in {finding.check for finding in digest.findings}


def test_an_incomplete_capture_is_not_counted_as_ending_on_an_error(tmp_path: Path) -> None:
    """The check is unobserved on an incomplete capture, so the statistic leaves the rollout out as well."""
    succeeded = _call(model_call_id="first", started_at=1.0)
    failed = _call(
        model_call_id="last", started_at=2.0, tokens_in=None, tokens_out=None, **FAILED_ATTEMPTS["http_500"]
    )
    record = _owned_attempts(succeeded, failed)
    record["ng_trajectory"]["gaps"] = [{"code": "model_call_capture_incomplete"}]

    result = run_health_checks(_write_fixture(tmp_path, [(record, [succeeded, failed])]), workers=1)
    [digest] = result.rollouts

    assert "rollout_ended_on_failed_model_call" in digest.unobserved
    assert "rollout_ended_on_failed_model_call" not in {finding.check for finding in digest.findings}
    assert digest.ended_on_error is False
    assert result.summary["run"]["stats"]["model_call_errors"]["ended_on_error"] == 0


POLICY_REF = {"type": "responses_api_models", "name": "policy_model"}
JUDGE_REF = {"type": "responses_api_models", "name": "genrm_model"}


def _unreferenced(calls_note=None) -> dict:
    record = _record(0, 0, include_turn=False, include_response_output=False)
    record["ng_trajectory"]["invocations"] = [
        {"kind": "agent_invocation", "invocation_id": "root", "status": "incomplete", "model_calls": []}
    ]
    record["ng_trajectory"]["gaps"] = [{"code": "turns_unavailable"}]
    return record


def test_an_auxiliary_call_after_a_failed_policy_call_does_not_hide_it(tmp_path: Path) -> None:
    """A judge request landing after the policy failed is not the policy recovering.

    Judged across every captured call, the judge's 200 was simply last and the
    rollout read as fine.
    """
    calls = [
        _call(
            call_index=0,
            model_call_id=None,
            response_id=None,
            model_ref=POLICY_REF,
            started_at=1.0,
            status_code=403,
            error_category="auth",
        ),
        _call(
            call_index=1, model_call_id=None, response_id=None, model_ref=JUDGE_REF, started_at=2.0, status_code=200
        ),
    ]
    rollout_path = _write_fixture(tmp_path, [(_unreferenced(), calls)])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert digest.verdict == "unhealthy"
    [finding] = [f for f in digest.findings if f.check == "rollout_ended_on_failed_model_call"]
    assert finding.detail["status"] == 403
    assert finding.detail["model_ref"] == "responses_api_models/policy_model"


def test_a_retry_recorded_out_of_order_is_not_reported_as_a_failure(tmp_path: Path) -> None:
    """`call_index` is the merged trajectory position, not chronological.

    `_build_trajectory_record` puts producer-supplied calls first and appends
    unmatched capture rows, so a successful retry can sit BEFORE the attempt it
    retried. Judged on list order that reads as ending on a failure.
    """
    calls = [
        _call(
            call_index=0,
            model_call_id=None,
            response_id="r-retry",
            model_ref=POLICY_REF,
            started_at=2.0,
            status_code=200,
        ),
        _call(
            call_index=1, model_call_id=None, response_id=None, model_ref=POLICY_REF, started_at=1.0, status_code=500
        ),
    ]
    rollout_path = _write_fixture(tmp_path, [(_unreferenced(), calls)])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert not [f for f in digest.findings if f.check == "rollout_ended_on_failed_model_call"]
    assert digest.ended_on_error is False


def test_an_unorderable_chain_is_not_called_a_failure(tmp_path: Path) -> None:
    """Without timestamps a multi-call chain cannot be ordered; stay quiet."""
    calls = [
        _call(call_index=0, model_call_id=None, response_id="r1", model_ref=POLICY_REF, status_code=200),
        _call(call_index=1, model_call_id=None, response_id=None, model_ref=POLICY_REF, status_code=500),
    ]
    rollout_path = _write_fixture(tmp_path, [(_unreferenced(), calls)])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    assert not [f for f in digest.findings if f.check == "rollout_ended_on_failed_model_call"]


def test_each_model_that_ends_on_a_failure_is_reported(tmp_path: Path) -> None:
    calls = [
        _call(
            call_index=0,
            model_call_id=None,
            response_id=None,
            model_ref=POLICY_REF,
            started_at=1.0,
            status_code=403,
            error_category="auth",
        ),
        _call(
            call_index=1, model_call_id=None, response_id=None, model_ref=JUDGE_REF, started_at=2.0, status_code=500
        ),
    ]
    rollout_path = _write_fixture(tmp_path, [(_unreferenced(), calls)])

    [digest] = run_health_checks(rollout_path, workers=1).rollouts

    refs = sorted(f.detail["model_ref"] for f in digest.findings if f.check == "rollout_ended_on_failed_model_call")
    assert refs == ["responses_api_models/genrm_model", "responses_api_models/policy_model"]


@pytest.mark.parametrize("tokens", [None, 0])
@pytest.mark.parametrize("response", [None, {}])
@pytest.mark.parametrize("finish_reason", ["length", "max_output_tokens", "max_tokens"])
def test_recovered_explicit_overflow_does_not_fail_generation_checks(tmp_path, tokens, response, finish_reason):
    record = _record(0, 0, refs=[{"model_call_id": "rejected"}, {"model_call_id": "ok"}])
    rejected = _call(
        model_call_id="rejected",
        started_at=1,
        tokens_in=tokens,
        tokens_out=tokens,
        response=response,
        upstream_attempted=True,
        upstream_status_code=400,
        local_response_reason="context_length_exceeded",
        error_category="context_length_exceeded",
        finish_reason=finish_reason,
    )
    [digest] = run_health_checks(
        _write_fixture(tmp_path, [(record, [rejected, _call(model_call_id="ok", started_at=3)])]), workers=1
    ).rollouts
    assert digest.verdict != "unhealthy"
    assert not digest.findings
    assert digest.model_call_errors == 1
    assert not {
        "rollout_ended_on_failed_model_call",
        "model_call_missing_token_counts",
        "model_call_zero_completion_tokens",
        "model_call_runaway_generation",
    } & set(digest.unobserved)


@pytest.mark.parametrize(
    "mutation",
    [
        {"upstream_attempted": None},
        {"upstream_status_code": None},
        {"upstream_status_code": 500},
        {"local_response_reason": None, "error_category": "timeout"},
        {"local_response_reason": None, "error_category": None, "upstream_status_code": None},
    ],
)
def test_uncertain_or_real_generations_keep_quality_checks(tmp_path, mutation):
    record = _record(0, 0, refs=[{"model_call_id": "earlier"}, {"model_call_id": "ok"}])
    earlier = (
        _call(
            model_call_id="earlier",
            started_at=1,
            tokens_in=None,
            tokens_out=0,
            response={},
            finish_reason="length",
            upstream_attempted=True,
            upstream_status_code=400,
            local_response_reason="context_length_exceeded",
            error_category="context_length_exceeded",
        )
        | mutation
    )
    [digest] = run_health_checks(
        _write_fixture(tmp_path, [(record, [earlier, _call(model_call_id="ok", started_at=3)])]), workers=1
    ).rollouts
    assert {
        "model_call_missing_token_counts",
        "model_call_zero_completion_tokens",
        "model_call_runaway_generation",
    } <= {f.check for f in digest.findings}


def test_old_failed_check_ignore_name_maps_to_new_check(tmp_path):
    assert health.normalize_ignored_checks(["model_call_failed", "rollout_ended_on_failed_model_call"]) == (
        "rollout_ended_on_failed_model_call",
    )
    result = run_health_checks(
        _write_fixture(tmp_path, [(_record(0, 0), [_call(status_code=500)])]),
        workers=1,
        ignored_checks=["model_call_failed"],
    )
    assert result.summary["run"]["ignored_checks"] == ["rollout_ended_on_failed_model_call"]
    assert "rollout_ended_on_failed_model_call" not in {f.check for f in result.rollouts[0].findings}


@pytest.mark.parametrize("final_failed", [False, True])
def test_only_final_failure_affects_health_for_bound_calls(tmp_path, final_failed):
    record = _record(
        0,
        0,
        refs=[{"model_call_id": "first"}, {"model_call_id": "last"}],
        usage={"input_tokens": 6, "output_tokens": 4},
    )
    calls = [
        _call(model_call_id="first", started_at=1, status_code=500),
        _call(model_call_id="last", started_at=2, status_code=500 if final_failed else 200),
    ]
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, calls)]), workers=1).rollouts
    assert {finding.check for finding in digest.findings} == (
        {"rollout_ended_on_failed_model_call"} if final_failed else set()
    )
    assert digest.verdict == ("unhealthy" if final_failed else "healthy")
    assert digest.model_call_errors == (2 if final_failed else 1)


@pytest.mark.parametrize("duplicate_reference", [False, True])
def test_usage_counts_invocation_owned_compaction_once(tmp_path: Path, duplicate_reference: bool) -> None:
    record = _record(0, 0, usage={"input_tokens": 8, "output_tokens": 5})
    refs = [{"model_call_id": "c1"}, {"model_call_id": "summary"}]
    if duplicate_reference:
        refs.append({"model_call_id": "summary"})
    record["ng_trajectory"]["invocations"] = [{"invocation_id": "root", "model_calls": refs}]
    rollout_path = _write_fixture(
        tmp_path,
        [
            (
                record,
                [
                    _call(),
                    _call(model_call_id="summary", response_id="summary-response", tokens_in=5, tokens_out=3),
                    _call(model_call_id="unowned", response_id="unowned-response", tokens_in=100, tokens_out=100),
                ],
            )
        ],
    )
    [digest] = run_health_checks(rollout_path, workers=1).rollouts
    assert not digest.findings
    assert "rollout_token_count_mismatch" not in digest.unobserved


def test_usage_compaction_missing_capture_remains_unobserved(tmp_path: Path) -> None:
    record = _record(0, 0, usage={"input_tokens": 8, "output_tokens": 5})
    record["ng_trajectory"]["invocations"] = [
        {
            "invocation_id": "root",
            "model_calls": [
                {"model_call_id": "c1"},
                {"model_call_id": "missing-summary"},
            ],
        }
    ]
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, [_call()])]), workers=1).rollouts
    assert "rollout_token_count_mismatch" in digest.unobserved
    assert {f.check for f in digest.findings} == {"trajectory_capture_mismatch"}


def test_usage_still_reports_incorrect_invocation_total(tmp_path: Path) -> None:
    record = _record(0, 0, usage={"input_tokens": 8, "output_tokens": 6})
    record["ng_trajectory"]["invocations"] = [
        {
            "invocation_id": "root",
            "model_calls": [
                {"model_call_id": "c1"},
                {"model_call_id": "summary"},
            ],
        }
    ]
    calls = [_call(), _call(model_call_id="summary", response_id="summary-response", tokens_in=5, tokens_out=3)]
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, calls)]), workers=1).rollouts
    [finding] = digest.findings
    assert finding.check == "rollout_token_count_mismatch"
    assert finding.detail == {
        "transcript_prompt": 8,
        "transcript_completion": 6,
        "capture_prompt": 8,
        "capture_completion": 5,
    }


def test_a_rollout_without_response_usage_leaves_the_token_comparison_unobserved(tmp_path: Path) -> None:
    # An agent that cannot determine its usage reports none, along with a gap, rather than a partial sum. The captured
    # calls still have token counts, but there is nothing to compare them against.
    record = _record(0, 0)
    record["ng_trajectory"]["gaps"] = [{"code": "model_call_usage_unavailable", "detail": "msg_2: step stopped"}]
    calls = [_call(), _call(model_call_id="c2", response_id="r2", tokens_in=5, tokens_out=3)]
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, calls)]), workers=1).rollouts
    assert "rollout_token_count_mismatch" not in {finding.check for finding in digest.findings}
    assert "rollout_token_count_mismatch" in digest.unobserved


def test_health_cli_reports_config_error_without_traceback(monkeypatch, capsys):
    from nemo_gym.config.config_types import ConfigError

    def unavailable(*args, **kwargs):
        raise ConfigError("Export selected results with gym eval aggregate.")

    monkeypatch.setattr(cli_eval, "health_check_rollouts", unavailable)
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "health-check", "/tmp/example-run"])
    with pytest.raises(SystemExit) as error:
        cli_main.main()
    assert error.value.code != 0
    output = capsys.readouterr()
    assert "Export selected results" in output.err
    assert "Traceback" not in output.err


def test_summary_counts_expected_failed_and_missing_rollouts(tmp_path: Path) -> None:
    rollout_path = _write_fixture(tmp_path, [(_record(task, 0), [_call()]) for task in range(4)])
    (tmp_path / "rollouts_materialized_inputs.jsonl").write_bytes(
        b"".join(orjson.dumps({"_ng_task_index": task, "_ng_rollout_index": 0}) + b"\n" for task in range(8))
    )
    # Task 0 failed and then landed, so it is not failed; task 4's last attempt is the one that stands.
    failures = [(0, "agent_run_error"), (4, "agent_run_error"), (4, "agent_timeout"), (5, "agent_run_error")]
    failures += [(6, "judge_failed")]
    (tmp_path / "rollouts_failures.jsonl").write_bytes(
        b"".join(
            orjson.dumps({"_ng_task_index": task, "_ng_rollout_index": 0, "_ng_failure_class": kind}) + b"\n"
            for task, kind in failures
        )
        + b'{"_ng_task_index": 7'  # A killed writer's truncated tail is not a failure.
    )

    result = run_health_checks(rollout_path, workers=1)

    artifacts = json.loads(result.summary_path.read_text())["run"]["artifacts"]
    assert artifacts["records"] == 4
    assert artifacts["expected"] == 8
    assert artifacts["failed"] == {
        "total": 3,
        "final": 0,
        "not_final": 3,
        "by_class": {"agent_run_error": 1, "agent_timeout": 1, "judge_failed": 1},
    }
    assert artifacts["missing"] == 1


def _run_with_outcomes(
    root: Path, *, landed: int, not_final: int = 0, final: int = 0, missing: int = 0, **limits: float
) -> dict:
    """Run health on a run of 100 tasks: `landed` scored, then not_final and final failures, the rest owed with no row."""
    assert landed + not_final + final + missing == 100
    rollout_path = _write_fixture(root, [(_record(task, 0), [_call()]) for task in range(landed)])
    (root / "rollouts_materialized_inputs.jsonl").write_bytes(
        b"".join(orjson.dumps({"_ng_task_index": task, "_ng_rollout_index": 0}) + b"\n" for task in range(100))
    )
    failures = [(task, False) for task in range(landed, landed + not_final)]
    failures += [(task, True) for task in range(landed + not_final, landed + not_final + final)]
    (root / "rollouts_failures.jsonl").write_bytes(
        b"".join(
            orjson.dumps(
                {
                    "_ng_task_index": task,
                    "_ng_rollout_index": 0,
                    "_ng_failure_class": "agent_run_error",
                    "_ng_failure_terminal": terminal,
                }
            )
            + b"\n"
            for task, terminal in failures
        )
    )
    from nemo_gym.rollouts.health.types import RunHealthLimits

    result = run_health_checks(rollout_path, workers=1, limits=RunHealthLimits(**limits))
    return json.loads(result.summary_path.read_text())["run"]["artifacts"]


def test_an_agent_deadline_that_kept_its_answer_is_a_final_failure_without_a_store(tmp_path: Path) -> None:
    rollout_path = _write_fixture(tmp_path, [(_record(task, 0), [_call()]) for task in range(97)])
    (tmp_path / "rollouts_materialized_inputs.jsonl").write_bytes(
        b"".join(orjson.dumps({"_ng_task_index": task, "_ng_rollout_index": 0}) + b"\n" for task in range(100))
    )
    answer = {"id": "agent-1", "object": "response", "output": [{"type": "message", "role": "assistant"}]}
    timeout = {"_ng_failure_class": "agent_timeout", "failure_kind": "agent_timeout", "mask_sample": True}
    rows = [
        {"_ng_task_index": 97, "_ng_rollout_index": 0, **timeout, "response": answer},
        {"_ng_task_index": 98, "_ng_rollout_index": 0, **timeout},
        {"_ng_task_index": 99, "_ng_rollout_index": 0, "_ng_failure_class": "agent_run_error", "response": answer},
    ]
    (tmp_path / "rollouts_failures.jsonl").write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))

    result = run_health_checks(rollout_path, workers=1)
    artifacts = json.loads(result.summary_path.read_text())["run"]["artifacts"]

    # Only the answered agent deadline is final, as in the Store's coverage; the others keep their retry.
    assert (artifacts["failed"]["final"], artifacts["failed"]["not_final"]) == (1, 2)


def test_run_is_healthy_when_nothing_is_missing_and_failures_stay_below_the_limits(tmp_path: Path) -> None:
    artifacts = _run_with_outcomes(tmp_path, landed=98, not_final=1, final=1)

    assert (artifacts["failed"]["not_final"], artifacts["failed"]["final"]) == (1, 1)
    assert artifacts["healthy"] is True
    assert artifacts["unhealthy_reasons"] == []


def test_failures_have_no_limit_unless_one_is_configured(tmp_path: Path) -> None:
    """The failure limits are off by default: the counts are written, and only a configured limit judges them."""
    artifacts = _run_with_outcomes(tmp_path, landed=20, not_final=50, final=30)

    assert (artifacts["expected"], artifacts["missing"]) == (100, 0)
    assert (artifacts["failed"]["total"], artifacts["failed"]["not_final"], artifacts["failed"]["final"]) == (
        80,
        50,
        30,
    )
    assert artifacts["failed"]["by_class"] == {"agent_run_error": 80}
    assert artifacts["healthy"] is True
    assert artifacts["unhealthy_reasons"] == []


@pytest.mark.parametrize(
    ("outcomes", "reason"),
    [
        ({"landed": 99, "missing": 1}, "missing 1 of 100"),
        (
            {"landed": 98, "not_final": 2, "max_not_final_failure_fraction": 0.02},
            "not final failures 2 of 100 (2.0%), limit 2%",
        ),
        ({"landed": 97, "final": 3, "max_final_failure_fraction": 0.02}, "final failures 3 of 100 (3.0%), limit 2%"),
        (
            {"landed": 99, "not_final": 1, "max_not_final_failure_fraction": 0.005},
            "not final failures 1 of 100 (1.0%), limit 0.5%",
        ),
    ],
)
def test_run_is_unhealthy_with_one_reason_per_crossed_limit(tmp_path: Path, outcomes: dict, reason: str) -> None:
    artifacts = _run_with_outcomes(tmp_path, **outcomes)

    assert artifacts["healthy"] is False
    assert artifacts["unhealthy_reasons"] == [reason]


def test_summary_leaves_expected_missing_and_healthy_unknown_without_materialized_inputs(tmp_path: Path) -> None:
    rollout_path = _write_fixture(tmp_path, [(_record(0, 0), [_call()])])

    artifacts = run_health_checks(rollout_path, workers=1).summary["run"]["artifacts"]

    assert (artifacts["expected"], artifacts["missing"], artifacts["healthy"]) == (None, None, None)
    assert (artifacts["state"], artifacts["state_reason"]) == ("unavailable", "no inventory of the expected rollouts")
    # The record has no reward: it completed, and nothing was scored.
    assert (artifacts["completed"], artifacts["scored"]) == (1, 0)
    assert artifacts["unhealthy_reasons"] == []
    # No sidecar: nothing was measured, so not a count of 0.
    assert artifacts["failed"] is None


def _all_failed_run(root: Path) -> Path:
    """Eight expected rollouts, eight final failures and no result."""
    rollout_path = _write_fixture(root, [])
    _inventory(root, 8)
    (root / "rollouts_failures.jsonl").write_bytes(
        b"".join(
            orjson.dumps(
                {
                    "_ng_task_index": task,
                    "_ng_rollout_index": 0,
                    "_ng_failure_class": "agent_run_error",
                    "_ng_failure_terminal": True,
                }
            )
            + b"\n"
            for task in range(8)
        )
    )
    return rollout_path


# The coverage a run manifest gives for the same run: no result, eight failures that a resume does not retry.
_ALL_FAILED_COVERAGE = {
    "expected": 8,
    "successful": 0,
    "measured": 0,
    "missing": 0,
    "not_started": 0,
    "intentionally_omitted": 0,
    "failed_final": 8,
    "failed_not_final": 0,
    "failed_by_class": {"agent_run_error": 8},
}


@pytest.mark.parametrize("coverage", [None, _ALL_FAILED_COVERAGE], ids=["sidecar", "manifest"])
def test_a_run_whose_every_rollout_failed_is_unhealthy_and_says_why(tmp_path: Path, coverage: dict | None) -> None:
    """Failures alone judge nothing until a limit is set, but 8 expected, 8 failed and 0 scored is never healthy."""
    rollout_path = _all_failed_run(tmp_path)

    artifacts = run_health_checks(rollout_path, workers=1, run_coverage=[coverage]).summary["run"]["artifacts"]

    assert artifacts["state"] == "observed"
    assert (artifacts["expected"], artifacts["completed"], artifacts["scored"], artifacts["missing"]) == (8, 0, 0, 0)
    assert artifacts["failed"] == {"total": 8, "final": 8, "not_final": 0, "by_class": {"agent_run_error": 8}}
    assert artifacts["healthy"] is False
    assert artifacts["unhealthy_reasons"] == ["none of 8 rollouts completed"]


def test_completed_counts_results_and_scored_counts_only_unmasked_rewards(tmp_path: Path) -> None:
    rows = [
        ({**_record(0, 0), "reward": 1.0}, [_call()]),
        ({**_record(1, 0), "reward": 0.0, "mask_sample": True}, [_call()]),
        (_record(2, 0), [_call()]),
    ]
    rollout_path = _write_fixture(tmp_path, rows)
    _inventory(tmp_path, 4)

    artifacts = run_health_checks(rollout_path, workers=1).summary["run"]["artifacts"]

    assert (artifacts["expected"], artifacts["completed"], artifacts["scored"], artifacts["missing"]) == (4, 3, 1, 1)
    assert artifacts["unhealthy_reasons"] == ["missing 1 of 4"]


def test_a_disabled_check_is_recorded_as_disabled_not_as_a_healthy_run(tmp_path: Path) -> None:
    """Disabling the check stays distinguishable from validating the run: no count, no verdict, and the state."""
    rollout_path = _all_failed_run(tmp_path)
    (tmp_path / "rollout_verdicts.jsonl").write_text("{}\n")  # A report an earlier check left.
    config = RolloutCollectionConfig(input_jsonl_fpath="unused.jsonl", output_jsonl_fpath=str(rollout_path))

    health._health_check_collected_rollouts(rollout_path, config, disabled=True)

    run = json.loads((tmp_path / "quality_summary.json").read_text())["run"]
    assert run["artifacts"]["state"] == "disabled"
    assert run["artifacts"]["state_reason"] == "disable_health_check is set"
    assert run["artifacts"]["healthy"] is None
    assert [run["artifacts"][key] for key in ("expected", "completed", "scored", "failed", "missing")] == [None] * 5
    assert run["artifacts"]["not_evaluated"] == sorted(spec.id for spec in CHECK_REGISTRY)
    assert run["rollouts"] == ["rollouts.jsonl"]
    assert not (tmp_path / "rollout_verdicts.jsonl").exists()


def test_failed_collection_still_writes_quality_summary_with_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_path = tmp_path / "rollouts.jsonl"
    (tmp_path / "rollouts_materialized_inputs.jsonl").write_bytes(
        b"".join(orjson.dumps({"_ng_task_index": task, "_ng_rollout_index": 0}) + b"\n" for task in range(3))
    )
    seen = {}

    async def failing_collection(self, config):
        self._collection_started = True
        seen["disable_health_check"] = config.disable_health_check
        _write_fixture(tmp_path, [(_record(0, 0), [_call()])])
        (tmp_path / "rollouts_failures.jsonl").write_bytes(
            orjson.dumps({"_ng_task_index": 1, "_ng_rollout_index": 0, "_ng_failure_class": "agent_run_error"}) + b"\n"
        )
        raise RuntimeError("EVAL FAILED: 1/3 samples completed.")

    monkeypatch.setattr(RolloutCollectionHelper, "_run_locked_from_config", failing_collection)
    monkeypatch.setattr(
        cli_eval,
        "get_global_config_dict",
        lambda: {"input_jsonl_fpath": str(tmp_path / "input.jsonl"), "output_jsonl_fpath": str(output_path)},
    )
    monkeypatch.setattr("nemo_gym.telemetry.setup.init_telemetry", lambda **kwargs: None)

    with pytest.raises(RuntimeError, match="EVAL FAILED"):
        cli_eval.collect_rollouts()

    artifacts = json.loads((tmp_path / "quality_summary.json").read_text())["run"]["artifacts"]
    assert seen["disable_health_check"] is False
    assert (artifacts["records"], artifacts["expected"], artifacts["missing"]) == (1, 3, 1)
    assert "partial" not in artifacts  # A Python error keeps the full check.
    assert artifacts["failed"] == {"total": 1, "final": 0, "not_final": 1, "by_class": {"agent_run_error": 1}}
    assert artifacts["healthy"] is False
    # No failure limit is configured, so only the missing rollout makes the run unhealthy.
    assert artifacts["unhealthy_reasons"] == ["missing 1 of 3"]


def _inventory(root: Path, tasks: int) -> None:
    (root / "rollouts_materialized_inputs.jsonl").write_bytes(
        b"".join(orjson.dumps({"_ng_task_index": task, "_ng_rollout_index": 0}) + b"\n" for task in range(tasks))
    )


def test_sigterm_during_collection_writes_a_provisional_summary_without_reading_rollouts(tmp_path: Path) -> None:
    """Slurm's scancel, time limit and preemption send SIGTERM; the run accounting is written within KillWait.

    The rollouts file is made unreadable before the signal, so the summary can only come from the keys collection
    holds in memory.
    """
    import signal
    import subprocess
    import time

    _inventory(tmp_path, 3)
    child = f"""
import asyncio
from pathlib import Path
import nemo_gym.cli.eval as cli_eval
from nemo_gym.rollouts import RolloutCollectionHelper

root = Path({str(tmp_path)!r})

async def collection(self, config):
    self._collection_started = True
    (root / "rollouts.jsonl").write_bytes((root / "landed.jsonl").read_bytes())
    self._landed_keys.add((0, 0))
    (root / "rollouts.jsonl").chmod(0)
    (root / "collecting").touch()
    await asyncio.sleep(600)

RolloutCollectionHelper._run_locked_from_config = collection
cli_eval.get_global_config_dict = lambda: {{
    "input_jsonl_fpath": str(root / "input.jsonl"),
    "output_jsonl_fpath": str(root / "rollouts.jsonl"),
}}
import nemo_gym.telemetry.setup as telemetry
telemetry.init_telemetry = lambda **kwargs: None
cli_eval.collect_rollouts()
"""
    (tmp_path / "landed.jsonl").write_bytes(_write_fixture(tmp_path, [(_record(0, 0), [_call()])]).read_bytes())
    (tmp_path / "rollouts.jsonl").unlink()
    process = subprocess.Popen([sys.executable, "-c", child], cwd=Path(__file__).parents[3])
    try:
        deadline = time.monotonic() + 60
        while not (tmp_path / "collecting").exists():
            assert process.poll() is None and time.monotonic() < deadline, "collection never started"
            time.sleep(0.1)
        sent = time.monotonic()
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=30)
        elapsed = time.monotonic() - sent
    finally:
        process.kill()

    summary = json.loads((tmp_path / "quality_summary.json").read_text())
    artifacts = summary["run"]["artifacts"]
    assert (artifacts["partial"], artifacts["expected"], artifacts["missing"]) == (True, 3, 2)
    assert (artifacts["state"], artifacts["state_reason"]) == (
        "unavailable",
        "the run stopped before its rollouts were read",
    )
    assert artifacts["healthy"] is False
    assert artifacts["unhealthy_reasons"] == ["missing 2 of 3"]
    assert "verdicts" not in summary["run"]
    assert process.returncode == 143
    assert elapsed < 30


def test_duplicated_rollout_rows_make_the_run_unhealthy(tmp_path: Path) -> None:
    rollout_path = _write_fixture(tmp_path, [(_record(task, 0), [_call()]) for task in (0, 0, 1)])
    _inventory(tmp_path, 2)

    artifacts = run_health_checks(rollout_path, workers=1).summary["run"]["artifacts"]

    assert artifacts["healthy"] is False
    assert artifacts["unhealthy_reasons"] == ["2 records share a rollout identity"]


def test_a_limit_of_zero_with_no_failures_is_healthy(tmp_path: Path) -> None:
    artifacts = _run_with_outcomes(
        tmp_path, landed=100, max_not_final_failure_fraction=0, max_final_failure_fraction=0
    )

    assert artifacts["healthy"] is True


def test_only_inventory_rows_count_and_non_object_sidecar_lines_are_skipped(tmp_path: Path) -> None:
    rollout_path = _write_fixture(tmp_path, [(_record(task, 0), [_call()]) for task in range(3)])
    with rollout_path.open("ab") as rollouts:
        rollouts.write(b'{"_ng_task_index": 3')  # A killed writer's truncated record.
    _inventory(tmp_path, 4)
    (tmp_path / "rollouts_failures.jsonl").write_bytes(
        b'"x"\n[1]\n'
        + orjson.dumps({"_ng_task_index": 9, "_ng_rollout_index": 0, "_ng_failure_class": "agent_run_error"})
        + b"\n"
    )

    artifacts = run_health_checks(rollout_path, workers=1).summary["run"]["artifacts"]

    assert (artifacts["expected"], artifacts["missing"]) == (4, 1)
    assert artifacts["failed"]["total"] == 0


def test_the_reports_record_the_rollouts_they_were_computed_from(tmp_path: Path) -> None:
    """The reports keep one name per folder whatever the rollouts file is called, so the quality summary names the
    rollouts it was computed from, relative to its own folder (a Harbor run's summary links a report by it)."""
    rollout_path = _write_fixture(tmp_path, [(_record(0, 0), [_call()])])
    result = run_health_checks(rollout_path, workers=1)
    assert json.loads(result.summary_path.read_text())["run"]["rollouts"] == ["rollouts.jsonl"]
    elsewhere = run_health_checks(rollout_path, output_dir=tmp_path / "reports", workers=1)
    assert json.loads(elsewhere.summary_path.read_text())["run"]["rollouts"] == ["../rollouts.jsonl"]
    _inventory(tmp_path, 1)
    provisional = health.write_provisional_summary(rollout_path, {(0, 0)})
    assert json.loads(provisional.read_text())["run"]["rollouts"] == ["rollouts.jsonl"]


def test_a_provisional_summary_without_a_reason_leaves_healthy_unknown(tmp_path: Path) -> None:
    """Duplicates are found only by the per-record pass, so clean accounting does not prove the run healthy."""
    rollout_path = tmp_path / "rollouts.jsonl"
    rollout_path.write_bytes(b"")
    _inventory(tmp_path, 2)
    (tmp_path / "rollout_verdicts.jsonl").write_text("{}\n")

    summary_path = health.write_provisional_summary(rollout_path, {(0, 0), (1, 0)})

    artifacts = json.loads(summary_path.read_text())["run"]["artifacts"]
    assert (artifacts["partial"], artifacts["expected"], artifacts["missing"], artifacts["healthy"]) == (
        True,
        2,
        0,
        None,
    )
    assert not (tmp_path / "rollout_verdicts.jsonl").exists()


class TestOneSourceOfLimits:
    """The run-health limits come from one shared config, are persisted, and a recheck reuses them."""

    @staticmethod
    def _failed_run(root: Path) -> Path:
        # 100 tasks: 98 land, 2 fail for good. 2% is past a 1% limit for final failures.
        rollout_path = _write_fixture(root, [(_record(task, 0), [_call()]) for task in range(98)])
        _inventory(root, 100)
        (root / "rollouts_failures.jsonl").write_bytes(
            b"".join(
                orjson.dumps(
                    {
                        "_ng_task_index": task,
                        "_ng_rollout_index": 0,
                        "_ng_failure_class": "agent_run_error",
                        "_ng_failure_terminal": True,
                    }
                )
                + b"\n"
                for task in (98, 99)
            )
        )
        return rollout_path

    def test_the_effective_limits_are_written_to_the_summary(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.health.types import RunHealthLimits

        result = run_health_checks(
            self._failed_run(tmp_path), workers=1, limits=RunHealthLimits(max_final_failure_fraction=0.01)
        )

        artifacts = json.loads(result.summary_path.read_text())["run"]["artifacts"]
        assert artifacts["limits"] == {
            "max_not_final_failure_fraction": None,
            "max_final_failure_fraction": 0.01,
            "source": {"max_not_final_failure_fraction": "config", "max_final_failure_fraction": "config"},
        }
        assert artifacts["healthy"] is False

    def test_a_recheck_uses_the_runs_persisted_limits(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.health.types import RunHealthLimits

        rollout_path = self._failed_run(tmp_path)
        run_health_checks(rollout_path, workers=1, limits=RunHealthLimits(max_final_failure_fraction=0.01))

        recheck = health.health_check_run_dir(tmp_path, workers=1)

        artifacts = recheck.summary["run"]["artifacts"]
        assert artifacts["healthy"] is False  # The verdict does not flip on a recheck of the same artifacts.
        assert artifacts["limits"] == {
            "max_not_final_failure_fraction": None,
            "max_final_failure_fraction": 0.01,
            "source": {"max_not_final_failure_fraction": "persisted", "max_final_failure_fraction": "persisted"},
        }

    def test_an_explicit_override_wins_and_is_recorded(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.health.types import RunHealthLimits

        rollout_path = self._failed_run(tmp_path)
        run_health_checks(rollout_path, workers=1, limits=RunHealthLimits(max_final_failure_fraction=0.01))

        recheck = health.health_check_run_dir(
            tmp_path, workers=1, limits=RunHealthLimits(max_final_failure_fraction=0.05)
        )

        artifacts = recheck.summary["run"]["artifacts"]
        assert artifacts["healthy"] is True
        assert artifacts["limits"]["max_final_failure_fraction"] == 0.05
        assert artifacts["limits"]["source"] == {
            "max_not_final_failure_fraction": "persisted",
            "max_final_failure_fraction": "override",
        }

    def test_the_provisional_summary_records_its_limits(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.health.types import RunHealthLimits

        rollout_path = tmp_path / "rollouts.jsonl"
        rollout_path.write_bytes(b"")
        _inventory(tmp_path, 2)

        summary_path = health.write_provisional_summary(
            rollout_path, {(0, 0), (1, 0)}, limits=RunHealthLimits(max_not_final_failure_fraction=0.1)
        )

        limits = json.loads(summary_path.read_text())["run"]["artifacts"]["limits"]
        assert limits == {
            "max_not_final_failure_fraction": 0.1,
            "max_final_failure_fraction": None,
            "source": {"max_not_final_failure_fraction": "config", "max_final_failure_fraction": "config"},
        }

    @pytest.mark.parametrize("config_name", ["RolloutCollectionConfig", "RolloutAggregationConfig"])
    def test_every_command_reads_the_limits_from_the_shared_config(self, config_name: str) -> None:
        from nemo_gym.rollouts.health.types import RunHealthConfig, RunHealthLimits

        config_cls = getattr(rollout_collection, config_name)
        assert issubclass(config_cls, RunHealthConfig)
        config = config_cls.model_validate(
            {
                "input_jsonl_fpath": "in.jsonl",
                "input_glob": "in.jsonl",
                "output_jsonl_fpath": "out.jsonl",
                "health_check_max_final_failure_fraction": 0.03,
            }
        )
        assert config.run_health_limits == RunHealthLimits(max_final_failure_fraction=0.03)

    def test_health_check_cli_passes_the_limit_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from nemo_gym.rollouts.health.types import RunHealthLimits

        received = {}
        monkeypatch.setattr(cli_eval, "health_check_rollouts", lambda run_dir, **kwargs: received.update(kwargs))
        monkeypatch.setattr(
            sys,
            "argv",
            ["gym", "eval", "health-check", str(tmp_path), "--health-max-final-failure-fraction", "0.05"],
        )

        cli_main.main()

        assert received["limits"] == RunHealthLimits(max_final_failure_fraction=0.05)


class TestPerFlagLimitOverride:
    """``gym eval health-check``: each limit flag overrides only its own limit; the other keeps the persisted one."""

    @staticmethod
    def _judged_run(root: Path) -> None:
        # 100 tasks: 96 land, 2 fail for good, 2 fail but are retryable. Both 2% shares reach a 1% limit.
        _write_fixture(root, [(_record(task, 0), [_call()]) for task in range(96)])
        _inventory(root, 100)
        (root / "rollouts_failures.jsonl").write_bytes(
            b"".join(
                orjson.dumps(
                    {
                        "_ng_task_index": task,
                        "_ng_rollout_index": 0,
                        "_ng_failure_class": "agent_run_error",
                        "_ng_failure_terminal": task in (96, 97),
                    }
                )
                + b"\n"
                for task in (96, 97, 98, 99)
            )
        )
        from nemo_gym.rollouts.health.types import RunHealthLimits

        run_health_checks(
            root / "rollouts.jsonl",
            workers=1,
            limits=RunHealthLimits(max_not_final_failure_fraction=0.01, max_final_failure_fraction=0.01),
        )

    @staticmethod
    def _recheck(root: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str]) -> dict:
        monkeypatch.setattr(sys, "argv", ["gym", "eval", "health-check", str(root), "--workers", "1", *flags])
        cli_main.main()
        return json.loads((root / "quality_summary.json").read_text())["run"]["artifacts"]

    @pytest.mark.parametrize(
        ("flags", "limits", "unhealthy_groups"),
        [
            pytest.param(
                ["--health-max-final-failure-fraction", "0.05"],
                {
                    "max_not_final_failure_fraction": 0.01,
                    "max_final_failure_fraction": 0.05,
                    "source": {
                        "max_not_final_failure_fraction": "persisted",
                        "max_final_failure_fraction": "override",
                    },
                },
                ["not final"],
                id="only-final-flag",
            ),
            pytest.param(
                ["--health-max-not-final-failure-fraction", "0.05"],
                {
                    "max_not_final_failure_fraction": 0.05,
                    "max_final_failure_fraction": 0.01,
                    "source": {
                        "max_not_final_failure_fraction": "override",
                        "max_final_failure_fraction": "persisted",
                    },
                },
                ["final"],
                id="only-not-final-flag",
            ),
            pytest.param(
                ["--health-max-not-final-failure-fraction", "0.05", "--health-max-final-failure-fraction", "0.05"],
                {
                    "max_not_final_failure_fraction": 0.05,
                    "max_final_failure_fraction": 0.05,
                    "source": {"max_not_final_failure_fraction": "override", "max_final_failure_fraction": "override"},
                },
                [],
                id="both-flags",
            ),
            pytest.param(
                [],
                {
                    "max_not_final_failure_fraction": 0.01,
                    "max_final_failure_fraction": 0.01,
                    "source": {
                        "max_not_final_failure_fraction": "persisted",
                        "max_final_failure_fraction": "persisted",
                    },
                },
                ["not final", "final"],
                id="neither-flag",
            ),
        ],
    )
    def test_each_flag_overrides_only_its_own_limit(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        flags: list[str],
        limits: dict,
        unhealthy_groups: list[str],
    ) -> None:
        self._judged_run(tmp_path)

        artifacts = self._recheck(tmp_path, monkeypatch, flags)

        assert artifacts["limits"] == limits
        assert [reason.split(" failures")[0] for reason in artifacts["unhealthy_reasons"]] == unhealthy_groups
        assert artifacts["healthy"] is (not unhealthy_groups)

    def test_quality_summary_records_the_source_of_each_limit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._judged_run(tmp_path)
        first = json.loads((tmp_path / "quality_summary.json").read_text())["run"]["artifacts"]["limits"]
        assert first["source"] == {"max_not_final_failure_fraction": "config", "max_final_failure_fraction": "config"}

        overridden = self._recheck(tmp_path, monkeypatch, ["--health-max-final-failure-fraction", "0.05"])["limits"]
        assert overridden["source"] == {
            "max_not_final_failure_fraction": "persisted",
            "max_final_failure_fraction": "override",
        }

        # The override is persisted in turn, so a recheck without flags reproduces the overridden verdict.
        again = self._recheck(tmp_path, monkeypatch, [])["limits"]
        assert again == {
            "max_not_final_failure_fraction": 0.01,
            "max_final_failure_fraction": 0.05,
            "source": {"max_not_final_failure_fraction": "persisted", "max_final_failure_fraction": "persisted"},
        }


class TestNoLimitValue:
    """``none`` on a limit flag removes that one limit; a flag that is not given still keeps the persisted one."""

    @pytest.mark.parametrize(
        ("flag", "removed", "kept", "remaining_group"),
        [
            pytest.param(
                "--health-max-final-failure-fraction",
                "max_final_failure_fraction",
                "max_not_final_failure_fraction",
                "not final",
                id="final",
            ),
            pytest.param(
                "--health-max-not-final-failure-fraction",
                "max_not_final_failure_fraction",
                "max_final_failure_fraction",
                "final",
                id="not-final",
            ),
        ],
    )
    def test_none_removes_only_that_limit_and_a_recheck_keeps_it_removed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str, removed: str, kept: str, remaining_group: str
    ) -> None:
        TestPerFlagLimitOverride._judged_run(tmp_path)

        artifacts = TestPerFlagLimitOverride._recheck(tmp_path, monkeypatch, [flag, "none"])

        assert artifacts["limits"] == {
            "max_not_final_failure_fraction": None if removed == "max_not_final_failure_fraction" else 0.01,
            "max_final_failure_fraction": None if removed == "max_final_failure_fraction" else 0.01,
            "source": {removed: "override", kept: "persisted"},
        }
        # Both groups were over their limit; only the one that keeps a limit is still a reason.
        assert [reason.split(" failures")[0] for reason in artifacts["unhealthy_reasons"]] == [remaining_group]

        again = TestPerFlagLimitOverride._recheck(tmp_path, monkeypatch, [])

        assert again["limits"][removed] is None
        assert again["limits"]["source"] == {removed: "persisted", kept: "persisted"}
        assert [reason.split(" failures")[0] for reason in again["unhealthy_reasons"]] == [remaining_group]

    def test_none_on_both_flags_makes_the_run_healthy(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        TestPerFlagLimitOverride._judged_run(tmp_path)

        artifacts = TestPerFlagLimitOverride._recheck(
            tmp_path,
            monkeypatch,
            ["--health-max-final-failure-fraction", "none", "--health-max-not-final-failure-fraction", "none"],
        )

        assert artifacts["healthy"] is True
        assert artifacts["limits"]["max_final_failure_fraction"] is None
        assert artifacts["limits"]["max_not_final_failure_fraction"] is None

    @pytest.mark.parametrize("value", ["none", "None", "NONE", "nOnE"])
    def test_none_is_accepted_in_any_case(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        from nemo_gym.rollouts.health.types import RunHealthLimits

        received = {}
        monkeypatch.setattr(cli_eval, "health_check_rollouts", lambda run_dir, **kwargs: received.update(kwargs))
        monkeypatch.setattr(
            sys, "argv", ["gym", "eval", "health-check", str(tmp_path), "--health-max-final-failure-fraction", value]
        )

        cli_main.main()

        limits = received["limits"]
        assert limits == RunHealthLimits(max_final_failure_fraction=None)
        assert limits.model_fields_set == {"max_final_failure_fraction"}

    def test_a_flag_that_is_not_given_leaves_its_limit_unset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        received = {}
        monkeypatch.setattr(cli_eval, "health_check_rollouts", lambda run_dir, **kwargs: received.update(kwargs))
        monkeypatch.setattr(
            sys,
            "argv",
            ["gym", "eval", "health-check", str(tmp_path), "--health-max-not-final-failure-fraction", "0.2"],
        )

        cli_main.main()

        assert received["limits"].model_fields_set == {"max_not_final_failure_fraction"}
        assert received["limits"].max_not_final_failure_fraction == 0.2

    @pytest.mark.parametrize("value", ["nil", "", "1.5", "-0.1", "nan", "inf"])
    def test_an_invalid_value_is_an_argparse_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        value: str,
    ) -> None:
        monkeypatch.setattr(cli_eval, "health_check_rollouts", lambda run_dir, **kwargs: pytest.fail("must not run"))
        monkeypatch.setattr(
            sys, "argv", ["gym", "eval", "health-check", str(tmp_path), "--health-max-final-failure-fraction", value]
        )

        with pytest.raises(SystemExit) as exc:
            cli_main.main()

        assert exc.value.code == 2
        assert "--health-max-final-failure-fraction" in capsys.readouterr().err

    def test_python_api_explicit_none_removes_and_unset_keeps(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.health.types import RunHealthLimits

        TestPerFlagLimitOverride._judged_run(tmp_path)

        result = health.health_check_run_dir(
            tmp_path, workers=1, limits=RunHealthLimits(max_final_failure_fraction=None)
        )

        limits = result.summary["run"]["artifacts"]["limits"]
        assert limits == {
            "max_not_final_failure_fraction": 0.01,
            "max_final_failure_fraction": None,
            "source": {"max_not_final_failure_fraction": "persisted", "max_final_failure_fraction": "override"},
        }

        unchanged = health.health_check_run_dir(tmp_path, workers=1, limits=RunHealthLimits())

        assert unchanged.summary["run"]["artifacts"]["limits"] == {
            "max_not_final_failure_fraction": 0.01,
            "max_final_failure_fraction": None,
            "source": {"max_not_final_failure_fraction": "persisted", "max_final_failure_fraction": "persisted"},
        }


class TestRunExcessiveFailuresCheck:
    """The run-level failure limits are one check of the suite: findings, coverage, and an ignore switch."""

    @staticmethod
    def _summary(root: Path, *, ignored: tuple[str, ...] = (), **limits: float) -> dict:
        from nemo_gym.rollouts.health.types import RunHealthLimits

        rollout_path = TestOneSourceOfLimits._failed_run(root)
        result = run_health_checks(rollout_path, workers=1, ignored_checks=ignored, limits=RunHealthLimits(**limits))
        return json.loads(result.summary_path.read_text())["run"]

    def test_the_check_is_registered_at_run_scope(self) -> None:
        from nemo_gym.rollouts.health.checks import normalize_ignored_checks
        from nemo_gym.rollouts.health.types import CheckScope

        [spec] = [spec for spec in CHECK_REGISTRY if spec.id == "run_excessive_failures"]
        assert spec.evaluation_scope == CheckScope.RUN
        assert normalize_ignored_checks("run_excessive_failures") == ("run_excessive_failures",)

    def test_a_crossed_limit_is_a_finding_with_coverage(self, tmp_path: Path) -> None:
        run = self._summary(tmp_path, max_final_failure_fraction=0.01)

        assert run["issues"]["run_excessive_failures"] == 1
        assert run["artifacts"]["coverage"]["run_excessive_failures"] == {
            "evaluated": 1,
            "unobserved": 0,
            "ignored": 0,
        }
        [finding] = run["findings"]
        assert finding["check"] == "run_excessive_failures"
        assert finding["detail"] == {"group": "final", "count": 2, "expected": 100, "limit": 0.01}
        assert run["artifacts"]["healthy"] is False

    def test_an_ignored_check_judges_nothing_but_the_counts_stay(self, tmp_path: Path) -> None:
        run = self._summary(tmp_path, ignored=("run_excessive_failures",), max_final_failure_fraction=0.01)

        assert run["artifacts"]["coverage"]["run_excessive_failures"] == {
            "evaluated": 0,
            "unobserved": 0,
            "ignored": 1,
        }
        assert run["issues"]["run_excessive_failures"] == 0
        assert run["findings"] == []
        assert run["artifacts"]["healthy"] is True
        assert run["artifacts"]["failed"]["final"] == 2
        assert "run_excessive_failures" in run["ignored_checks"]

    def test_without_a_limit_the_check_is_not_evaluated(self, tmp_path: Path) -> None:
        run = self._summary(tmp_path)

        assert run["artifacts"]["coverage"]["run_excessive_failures"] == {
            "evaluated": 0,
            "unobserved": 1,
            "ignored": 0,
        }
        assert run["issues"]["run_excessive_failures"] == 0
        assert run["artifacts"]["healthy"] is True

    @pytest.mark.parametrize("ignored", [(), ("run_excessive_failures",)], ids=["evaluated", "ignored"])
    def test_the_provisional_summary_evaluates_only_this_check(self, tmp_path: Path, ignored: tuple) -> None:
        from nemo_gym.rollouts.health.types import RunHealthLimits

        rollout_path = TestOneSourceOfLimits._failed_run(tmp_path)

        summary_path = health.write_provisional_summary(
            rollout_path,
            {(task, 0) for task in range(98)},
            limits=RunHealthLimits(max_final_failure_fraction=0.01),
            ignored_checks=ignored,
        )

        run = json.loads(summary_path.read_text())["run"]
        others = sorted(spec.id for spec in CHECK_REGISTRY if spec.id != "run_excessive_failures")
        assert run["artifacts"]["not_evaluated"] == others
        coverage = run["artifacts"]["coverage"]
        if ignored:
            assert coverage == {"run_excessive_failures": {"evaluated": 0, "unobserved": 0, "ignored": 1}}
            assert run["findings"] == []
            assert run["artifacts"]["healthy"] is None  # The accounting alone proves nothing here.
        else:
            assert coverage == {"run_excessive_failures": {"evaluated": 1, "unobserved": 0, "ignored": 0}}
            assert [finding["check"] for finding in run["findings"]] == ["run_excessive_failures"]
            assert run["artifacts"]["healthy"] is False


class TestFailureGroupsAreNamedByRetry:
    """The two failure groups are split by whether a failure is final; the cause is not known, so not claimed."""

    def test_the_limits_name_final_and_not_final_failures(self) -> None:
        from nemo_gym.rollouts.health.types import RunHealthConfig, RunHealthLimits

        assert set(RunHealthLimits.model_fields) == {"max_final_failure_fraction", "max_not_final_failure_fraction"}
        assert {name for name in RunHealthConfig.model_fields if "failure_fraction" in name} == {
            "health_check_max_final_failure_fraction",
            "health_check_max_not_final_failure_fraction",
        }
        descriptions = " ".join(field.description or "" for field in RunHealthConfig.model_fields.values())
        assert "infra" not in descriptions and "model" not in descriptions

    def test_a_not_final_finding_and_reason_claim_no_cause(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.health.types import RunHealthLimits

        rollout_path = _write_fixture(tmp_path, [(_record(task, 0), [_call()]) for task in range(98)])
        _inventory(tmp_path, 100)
        (tmp_path / "rollouts_failures.jsonl").write_bytes(
            b"".join(
                orjson.dumps({"_ng_task_index": task, "_ng_rollout_index": 0, "_ng_failure_class": "judge_failed"})
                + b"\n"
                for task in (98, 99)
            )
        )

        result = run_health_checks(
            rollout_path, workers=1, limits=RunHealthLimits(max_not_final_failure_fraction=0.01)
        )

        run = json.loads(result.summary_path.read_text())["run"]
        [finding] = run["findings"]
        assert finding["detail"]["group"] == "not_final"
        assert run["artifacts"]["unhealthy_reasons"] == ["not final failures 2 of 100 (2.0%), limit 1%"]
        assert "infra" not in json.dumps(run["artifacts"]["limits"])

    @pytest.mark.parametrize("command", ["run", "aggregate"])
    def test_the_cli_flag_names_the_not_final_group(self, command: str, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.unit_tests.cli.test_cli_main import _dispatch_for

        _, overrides = _dispatch_for(monkeypatch, ["eval", command, "--health-max-not-final-failure-fraction", "0.05"])
        assert overrides == ["+health_check_max_not_final_failure_fraction=0.05"]


def test_the_response_population_judges_faults_from_the_raw_output_by_call_id(tmp_path: Path) -> None:
    # Labelled synthetic data through the real producer: 3 rollouts (trials) carry 4 selected raw responses.
    two = [{"model_call_id": "a1"}, {"model_call_id": "a2"}]
    rows = [
        (
            _record(0, 0, refs=two),
            [_call(model_call_id="a1", response_id="ra1"), _call(model_call_id="a2", call_index=1)],
        ),
        # Zero completion tokens with a usable body: token metadata is not an empty output, so no fault.
        (_record(1, 0, refs=[{"model_call_id": "b1"}]), [_call(model_call_id="b1", tokens_out=0)]),
        # A raw {} is a malformed, unusable output: selected and faulted.
        (_record(2, 0, refs=[{"model_call_id": "d1"}]), [_call(model_call_id="d1", response={})]),
    ]
    result = run_health_checks(_write_fixture(tmp_path, rows), output_dir=tmp_path / "report", workers=1)
    by_rollout = {(d.task_index, d.rollout_index): d.responses for d in result.rollouts}
    assert by_rollout == {
        (0, 0): {"selected": ["a1", "a2"], "faulted": []},
        (1, 0): {"selected": ["b1"], "faulted": []},
        (2, 0): {"selected": ["d1"], "faulted": ["d1"]},
    }
    summary = json.loads(result.summary_path.read_text())
    assert summary["run"]["stats"]["responses"] == {
        "rollouts": 3,
        "unknown": 0,
        "selected": 4,
        "faulted": 1,
        "duplicated": 0,
    }
    rows_written = [json.loads(line) for line in result.verdicts_path.read_text().splitlines()]
    assert [row["responses"] for row in rows_written] == [by_rollout[(t, 0)] for t in range(3)]


def test_a_response_selected_by_two_rollouts_is_a_duplicate_not_two_responses(tmp_path: Path) -> None:
    rows = [(_record(t, 0, refs=[{"model_call_id": "same"}]), [_call(model_call_id="same")]) for t in range(2)]
    result = run_health_checks(_write_fixture(tmp_path, rows), output_dir=tmp_path / "report", workers=1)
    stats = json.loads(result.summary_path.read_text())["run"]["stats"]["responses"]
    assert (stats["selected"], stats["duplicated"]) == (1, 1)


@pytest.mark.parametrize(
    "updates",
    [{"status_code": None}, {"response": None}, {"model_call_id": None, "response_id": None}],
)
def test_an_unverified_selected_call_leaves_the_response_population_unknown(tmp_path: Path, updates: dict) -> None:
    ref = [{"model_call_id": "c1"}] if updates.get("model_call_id", "c1") else None
    rows = [(_record(0, 0, refs=ref), [_call(**updates)])]
    result = run_health_checks(_write_fixture(tmp_path, rows), output_dir=tmp_path / "report", workers=1)
    assert [d.responses for d in result.rollouts] == [None]
    assert json.loads(result.summary_path.read_text())["run"]["stats"]["responses"]["unknown"] == 1


def _assert_report_input_digests(summary: dict, rollout_path: Path) -> None:
    import hashlib

    files = {
        "rollouts_jsonl_fpath": rollout_path,
        "failures_jsonl_fpath": rollout_path.with_name("rollouts_failures.jsonl"),
        "materialized_inputs_jsonl_fpath": rollout_path.with_name("rollouts_materialized_inputs.jsonl"),
        "resolved_config_yaml_fpath": rollout_path.with_name("rollouts_resolved_config.yaml"),
    }
    assert summary["run"]["provenance"].pop("rollout_artifact_digests") == [
        {key: hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None for key, path in files.items()}
    ]


def test_run_provenance_reports_only_what_the_resolved_config_states(tmp_path: Path) -> None:
    rollout_path = _write_fixture(tmp_path, [(_record(0, 0), [_call()])])
    (tmp_path / "rollouts_resolved_config.yaml").write_text(
        "bench_agent:\n"
        "  responses_api_agents:\n"
        "    simple_agent:\n"
        "      resources_server: {type: resources_servers, name: bench_resources}\n"
        "      skip_verification: true\n"
        "other_agent:\n"
        "  responses_api_agents:\n"
        "    simple_agent:\n"
        "      skip_verification: ${oc.env:SKIP}\n"
        "bench_resources:\n"
        "  resources_servers:\n"
        "    scicode: {timeout_secs: 30}\n"
        "bench_environment:\n"
        "  environment_servers:\n"
        "    bench_env: {}\n"
        "output_jsonl_fpath: rollouts.jsonl\n"
    )
    summary = json.loads(run_health_checks(rollout_path, output_dir=tmp_path, workers=1).summary_path.read_text())
    _assert_report_input_digests(summary, rollout_path)
    assert summary["run"]["provenance"] == {
        "resolved_config": "read",
        # Not written, so unknown: never defaulted to the collector's False.
        "route_failures_to_sidecar": None,
        "servers": {
            "bench_agent": {
                "kind": "responses_api_agents",
                "implementation": "simple_agent",
                "resources_server": "bench_resources",
                "skip_verification": True,
            },
            "other_agent": {
                "kind": "responses_api_agents",
                "implementation": "simple_agent",
                "resources_server": None,
                "skip_verification": None,
            },
            "bench_resources": {"kind": "resources_servers", "implementation": "scicode"},
            "bench_environment": {
                "kind": "environment_servers",
                "implementation": "bench_env",
                "agent_server": None,
                "resources_server": None,
            },
        },
        "mlflow": {"configured": False, "tracking_required": None},
    }


@pytest.mark.parametrize(
    "bindings,agent,resources,malformed",
    [
        ({"agent_server": {"name": "policy"}, "resources_server": {"name": "grader"}}, "policy", "grader", False),
        ({"assistant": {"type": "responses_api_agents", "name": "policy"}}, "policy", None, False),
        (
            {
                "agent_server": {"name": "policy"},
                "user": {"type": "responses_api_agents", "name": "user"},
            },
            "policy",
            None,
            False,
        ),
        (
            {
                "assistant": {"type": "responses_api_agents", "name": "policy"},
                "user": {"type": "responses_api_agents", "name": "user"},
            },
            None,
            None,
            False,
        ),
        ({"agent_server": {"type": "resources_servers", "name": "grader"}}, None, None, True),
        ({"agent_server": {"name": 1}}, None, None, True),
        ({"agent_server": {"name": "${oc.env:AGENT}"}}, None, None, True),
        (
            {"agent_server": {"name": "policy"}, "resources_server": {"type": "responses_api_models", "name": "m"}},
            "policy",
            None,
            True,
        ),
        ({"agent_server": None}, None, None, False),
        (
            {"agent_server": None, "assistant": {"type": "responses_api_agents", "name": "policy"}},
            "policy",
            None,
            False,
        ),
        (
            {"agent_server": {"name": "policy"}, "user": {"type": "responses_api_agents", "name": 1}},
            "policy",
            None,
            True,
        ),
        ([], None, None, True),
    ],
    ids=[
        "bound",
        "single-agent",
        "primary-agent",
        "ambiguous",
        "wrong-kind",
        "wrong-name",
        "unresolved",
        "bad-resource",
        "unset-primary",
        "unset-primary-single-agent",
        "bad-auxiliary-agent",
        "bad-settings",
    ],
)
def test_run_provenance_records_only_unambiguous_environment_bindings(tmp_path, bindings, agent, resources, malformed):
    import yaml

    from nemo_gym.rollouts.rollout_health import run_provenance

    rollout_path = tmp_path / "rollouts.jsonl"
    if isinstance(bindings, dict):
        bindings = {**bindings, "prompt": "private prompt", "api_key": "private credential"}
    (tmp_path / "rollouts_resolved_config.yaml").write_text(
        yaml.safe_dump({"environment": {"environment_servers": {"single_agent_turn": bindings}}})
    )
    provenance = run_provenance(rollout_path)
    expected = {
        "kind": "environment_servers",
        "implementation": "single_agent_turn",
        "agent_server": agent,
        "resources_server": resources,
    }
    if malformed:
        expected["bindings_malformed"] = True
    assert provenance["servers"] == {"environment": expected}
    assert "private" not in json.dumps(provenance)


@pytest.mark.parametrize(("content", "state"), [(None, "absent"), ("- a list", "unreadable"), ("a: [", "unreadable")])
def test_run_provenance_without_a_readable_resolved_config_is_not_guessed(tmp_path: Path, content, state) -> None:
    rollout_path = _write_fixture(tmp_path, [(_record(0, 0), [_call()])])
    if content is not None:
        (tmp_path / "rollouts_resolved_config.yaml").write_text(content)
    summary = json.loads(run_health_checks(rollout_path, output_dir=tmp_path, workers=1).summary_path.read_text())
    _assert_report_input_digests(summary, rollout_path)
    assert summary["run"]["provenance"] == {"resolved_config": state}


def test_rows_are_counted_by_their_own_verification_skipped_value(tmp_path: Path) -> None:
    rows = [(_record(t, 0, refs=[{"model_call_id": f"c{t}"}]), [_call(model_call_id=f"c{t}")]) for t in range(3)]
    rows[0][0]["verification_skipped"] = True
    rows[1][0]["verification_skipped"] = False
    result = run_health_checks(_write_fixture(tmp_path, rows), output_dir=tmp_path / "report", workers=1)
    stats = json.loads(result.summary_path.read_text())["run"]["stats"]["model_call_errors"]
    assert stats["verification_skipped"] == {"true": 1, "false": 1, "absent": 1}


def test_rows_are_counted_by_their_own_context_window_step_status(tmp_path: Path) -> None:
    rows = [(_record(t, 0, refs=[{"model_call_id": f"c{t}"}]), [_call(model_call_id=f"c{t}")]) for t in range(4)]
    rows[0][0]["step_usage"] = [{"status": "generated"}, {"status": "context_window_exceeded"}]
    rows[1][0]["step_usage"] = [{"status": "prefilled"}, {"status": "generated"}]
    rows[2][0]["step_usage"] = [{"status": 3}]
    result = run_health_checks(_write_fixture(tmp_path, rows), output_dir=tmp_path / "report", workers=1)
    stats = json.loads(result.summary_path.read_text())["run"]["stats"]["model_call_errors"]
    assert stats["context_window_exceeded"] == {"true": 1, "false": 1, "absent": 2}


@pytest.mark.parametrize(
    ("names", "configured"),
    [
        ({"mlflow_tracking_uri": "https://t", "mlflow_experiment_name": "e", "mlflow_run_name": "r"}, True),
        ({"mlflow_tracking_uri": "https://t", "mlflow_experiment_name": "e"}, False),
        ({}, False),
        ({"mlflow_tracking_uri": "${oc.env:URI}", "mlflow_experiment_name": "e", "mlflow_run_name": "r"}, None),
        ({"mlflow_tracking_uri": 5, "mlflow_experiment_name": "e", "mlflow_run_name": "r"}, None),
    ],
)
def test_run_provenance_reads_mlflow_configuration_from_names_only(tmp_path: Path, names: dict, configured) -> None:
    rollout_path = _write_fixture(tmp_path, [(_record(0, 0), [_call()])])
    lines = "".join(f"{key}: {json.dumps(value)}\n" for key, value in names.items())
    (tmp_path / "rollouts_resolved_config.yaml").write_text(lines + "mlflow_tracking_token: secret\n")
    summary = json.loads(run_health_checks(rollout_path, output_dir=tmp_path, workers=1).summary_path.read_text())
    assert summary["run"]["provenance"]["mlflow"] == {"configured": configured, "tracking_required": None}
    assert "secret" not in result_text(tmp_path)


def result_text(root: Path) -> str:
    return (root / "quality_summary.json").read_text()


@pytest.mark.parametrize(
    ("updates", "expected"),
    [
        # A stream that stopped on its output budget is selected and faulted as truncated.
        (
            {"response_status": "incomplete", "error_category": "incomplete", "finish_reason": "max_output_tokens"},
            {"selected": ["c1"], "faulted": ["c1"]},
        ),
        ({"response_status": "incomplete", "error_category": "incomplete", "finish_reason": "length"}, None),
        # Failed, cancelled and transport-failed calls stay trial matters, not selected responses.
        ({"response_status": "failed", "error_category": "incomplete", "finish_reason": "max_output_tokens"}, []),
        ({"response_status": "cancelled", "finish_reason": "max_output_tokens"}, []),
        ({"status_code": 502, "error_category": "incomplete", "response_status": "incomplete"}, []),
        ({"response_status": "incomplete", "error_category": "incomplete", "finish_reason": "stop"}, []),
    ],
)
def test_an_output_budget_incomplete_stream_is_a_selected_truncated_response(
    tmp_path: Path, updates: dict, expected
) -> None:
    rows = [(_record(0, 0, refs=[{"model_call_id": "c1"}]), [_call(**updates)])]
    result = run_health_checks(_write_fixture(tmp_path, rows), output_dir=tmp_path / "report", workers=1)
    if expected is None:
        expected = {"selected": ["c1"], "faulted": ["c1"]}
    elif expected == []:
        expected = {"selected": [], "faulted": []}
    assert [d.responses for d in result.rollouts] == [expected]


@pytest.mark.parametrize(
    ("message", "finish_reason", "faulted"),
    [
        ({"role": "assistant", "content": None, "refusal": "I can't help with that."}, "stop", []),
        ({"role": "assistant", "content": None, "refusal": "   "}, "stop", ["c1"]),
        ({"role": "assistant", "content": None, "refusal": ""}, "stop", ["c1"]),
        ({"role": "assistant", "content": None, "refusal": "I can't help with that."}, "length", ["c1"]),
    ],
)
def test_a_chat_refusal_is_usable_output(tmp_path: Path, message: dict, finish_reason: str, faulted: list) -> None:
    response = {"choices": [{"finish_reason": finish_reason, "message": message}]}
    rows = [(_record(0, 0, refs=[{"model_call_id": "c1"}]), [_call(response=response, finish_reason=finish_reason)])]
    result = run_health_checks(_write_fixture(tmp_path, rows), output_dir=tmp_path / "report", workers=1)
    assert [d.responses for d in result.rollouts] == [{"selected": ["c1"], "faulted": faulted}]


@pytest.mark.parametrize(
    ("stream_status", "expected_selected", "expected_faulted"),
    [("incomplete", 1, 1), ("completed", 1, 0), ("failed", 0, 0)],
)
def test_raw_responses_stream_capture_preserves_response_population(
    tmp_path, stream_status, expected_selected, expected_faulted
):
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from fastapi.testclient import TestClient

    from nemo_gym.models.model_call_capture import CaptureStore
    from nemo_gym.rollouts.model_calls import read_model_call_records
    from tests.unit_tests.models.test_base_responses_api_model import _install_capture

    app = FastAPI()
    response = {
        "id": "captured-response",
        "status": stream_status,
        "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "partial answer"}]}
        ],
        "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
    }
    if stream_status == "incomplete":
        response["incomplete_details"] = {"reason": "max_output_tokens"}
    raw = (
        b"event: response."
        + stream_status.encode()
        + b"\ndata: "
        + orjson.dumps({"type": "response." + stream_status, "response": response})
        + b"\n\n"
    )

    @app.post("/v1/responses")
    async def responses():
        return StreamingResponse(iter([raw[:17], raw[17:]]), media_type="text/event-stream")

    captures = tmp_path / "capture"
    _install_capture(app, captures)
    received = TestClient(app).post("/ng-rollout/raw-sse/v1/responses", json={"input": "question", "stream": True})
    assert received.status_code == 200 and received.content == raw
    [call] = read_model_call_records(CaptureStore(captures), "raw-sse")
    assert call.response_status == stream_status
    if stream_status == "incomplete":
        assert call.error_category == "incomplete" and call.finish_reason == "max_output_tokens"
    record = _record(0, 0, refs=[{"model_call_id": call.model_call_id}])
    saved = _write_fixture(tmp_path, [(record, [call.model_dump(mode="json")])])
    result = run_health_checks(saved, output_dir=tmp_path / "report", workers=1)
    assert len(result.rollouts[0].responses["selected"]) == expected_selected
    assert len(result.rollouts[0].responses["faulted"]) == expected_faulted


@pytest.mark.parametrize(
    "gap",
    [
        "model_calls_unavailable",
        "model_call_capture_incomplete",
        "model_call_capture_records_unreadable",
        "model_call_capture_unreadable",
        "model_call_capture_pending",
        "model_call_capture_no_records",
    ],
)
def test_response_population_rejects_explicit_capture_gaps(tmp_path: Path, gap: str) -> None:
    record = _record(0, 0)
    record["reward"] = 0.0
    record["ng_trajectory"]["gaps"] = [{"code": gap}]
    path = _write_fixture(tmp_path, [(record, [_call()])])
    before = path.read_bytes()

    result = run_health_checks(path, output_dir=tmp_path / "report", workers=1)

    assert result.rollouts[0].responses is None
    assert json.loads(result.summary_path.read_text())["run"]["stats"]["responses"]["unknown"] == 1
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "response",
    [
        {"output": 1},
        {"choices": 1},
        {"output": [{}]},
        {"output": [{"type": None}]},
        {"output": [{"type": 7}]},
        {"output": [{"type": ""}]},
        {"output": [{"type": "   "}]},
        {"output": [{"type": "function_call", "name": "", "call_id": "", "arguments": ""}]},
        {"output": [{"type": "function_call", "name": " ", "call_id": "call-1", "arguments": "{}"}]},
        {"output": [{"type": "function_call", "name": "lookup", "call_id": "", "arguments": "{}"}]},
        {"output": [{"type": "function_call", "name": "lookup", "call_id": None, "arguments": "{}"}]},
        {"output": [{"type": "function_call", "name": 123, "call_id": "call-1", "arguments": "{}"}]},
    ],
)
def test_response_population_faults_malformed_raw_output(tmp_path: Path, response: dict) -> None:
    path = _write_fixture(tmp_path, [(_record(0, 0), [_call(response=response)])])
    before = path.read_bytes()

    result = run_health_checks(path, output_dir=tmp_path / "report", workers=1)

    assert result.rollouts[0].responses == {"selected": ["c1"], "faulted": ["c1"]}
    stats = json.loads(result.summary_path.read_text())["run"]["stats"]["responses"]
    assert stats["selected"] == 1 and stats["faulted"] == 1 and stats["unknown"] == 0
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "response",
    [
        {"output_text": "ordinary answer"},
        {"output": [{"type": "function_call", "name": "get_weather", "call_id": "call-1", "arguments": "{}"}]},
        {"output": [{"type": "function_call", "name": "no_args", "call_id": "call-2", "arguments": ""}]},
        {"output": [{"type": "custom_tool_call", "name": "custom", "input": "value"}]},
        {"output": [{"type": "web_search_call", "status": "completed"}]},
        {"choices": [{"message": {"content": None, "refusal": "Cannot help with this request"}}]},
    ],
)
def test_response_population_keeps_supported_actionable_output(tmp_path: Path, response: dict) -> None:
    path = _write_fixture(tmp_path, [(_record(0, 0), [_call(response=response)])])
    before = path.read_bytes()

    result = run_health_checks(path, output_dir=tmp_path / "report", workers=1)

    assert result.rollouts[0].responses == {"selected": ["c1"], "faulted": []}
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "calls",
    [
        [{"id": "", "type": "function", "function": {"name": "", "arguments": ""}}],
        [{"id": "call-1", "type": "function"}],
        [{"id": " ", "type": "function", "function": {"name": "lookup"}}],
        [{"id": "call-1", "type": "function", "function": {"name": " "}}],
        [{"id": 1, "type": "custom", "custom": {"name": "lookup"}}],
        [{"id": "call-1", "type": "custom", "custom": {"name": None}}],
        {"id": "call-1"},
        "not-a-list",
        1,
    ],
)
def test_chat_tool_identity_is_required_in_persisted_response_population(tmp_path, calls):
    response = {"choices": [{"finish_reason": "stop", "message": {"content": None, "tool_calls": calls}}]}
    path = _write_fixture(tmp_path, [(_record(0, 0), [_call(response=response, finish_reason="stop")])])
    before = path.read_bytes()
    result = run_health_checks(path, output_dir=tmp_path / "report", workers=1)
    assert result.rollouts[0].responses == {"selected": ["c1"], "faulted": ["c1"]}
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "message",
    [
        {"tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "no_args", "arguments": ""}}]},
        {"tool_calls": [{"id": "call-1", "type": "custom", "custom": {"name": "custom", "input": ""}}]},
        {"content": "ordinary wrong answer"},
        {"refusal": "I cannot help with this request"},
    ],
)
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_chat_actionable_output_and_length_fault_remain_distinct(tmp_path, message, finish_reason):
    response = {"choices": [{"finish_reason": finish_reason, "message": message}]}
    path = _write_fixture(tmp_path, [(_record(0, 0), [_call(response=response, finish_reason=finish_reason)])])
    before = path.read_bytes()
    result = run_health_checks(path, output_dir=tmp_path / "report", workers=1)
    assert result.rollouts[0].responses == {"selected": ["c1"], "faulted": ["c1"] if finish_reason == "length" else []}
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "responses",
    [
        None,
        {"selected": 1600, "faulted": 36, "unknown": 0, "duplicated": 0},
        {"selected": 0, "faulted": 0, "unknown": 2, "duplicated": 1},
    ],
)
def test_console_distinguishes_rollout_checks_from_response_population(responses, tmp_path):
    from copy import deepcopy
    from types import SimpleNamespace

    summary = {"run": {"verdicts": {"healthy": 1599, "unhealthy": 1, "unobserved": 0}, "stats": {}}}
    if responses is not None:
        summary["run"]["stats"]["responses"] = responses
    original = deepcopy(summary)
    report = health.format_health_report(
        SimpleNamespace(summary=summary, summary_path=tmp_path / "quality_summary.json")
    )
    assert "rollout quality: 1599 healthy / 1 unhealthy / 0 unobserved" in report
    assert "run health (failures vs limit): not evaluated; limit final none, not final none" in report
    if responses is None:
        assert "Model responses:" not in report
    else:
        assert f"Model responses: {responses['faulted']}/{responses['selected']} faulted" in report
        assert f"{responses['unknown']} rollout scopes unobserved" in report
        assert f"{responses['duplicated']} duplicate call IDs" in report
    assert summary == original


@pytest.mark.parametrize(
    ("healthy", "reasons", "status"),
    [(True, [], "healthy"), (False, ["final failures 3 of 100 (3.0%), limit 2%"], "UNHEALTHY")],
)
def test_console_reports_failure_counts_and_the_two_limits(healthy, reasons, status, tmp_path):
    from types import SimpleNamespace

    artifacts = {
        "healthy": healthy,
        "expected": 100,
        "failed": {"final": 3, "not_final": 5},
        "limits": {"max_final_failure_fraction": 0.02, "max_not_final_failure_fraction": 0.1},
        "unhealthy_reasons": reasons,
    }
    summary = {
        "run": {"verdicts": {"healthy": 100, "unhealthy": 0, "unobserved": 0}, "stats": {}, "artifacts": artifacts}
    }
    report = health.format_health_report(
        SimpleNamespace(summary=summary, summary_path=tmp_path / "quality_summary.json")
    )
    expected = f"run health (failures vs limit): {status}; failed 3 final, 5 not final of 100 expected; limit final 2%, not final 10%"
    assert expected + ("; " + reasons[0] if reasons else "") in report


@pytest.mark.parametrize("mode", ["enabled", "disabled", "missing", "relative"])
def test_health_capture_configuration_is_optional_and_does_not_create_files(tmp_path, mode):
    capture = tmp_path / "capture"
    config = {"observability_enabled": mode != "disabled"}
    if mode == "enabled":
        config["model_call_capture_dir"] = str(capture)
    elif mode == "relative":
        config["model_call_capture_dir"] = "relative-capture"
    before = list(tmp_path.iterdir())
    assert health.capture_dirs_for_health(config) == ([capture] if mode == "enabled" else [])
    assert list(tmp_path.iterdir()) == before


@pytest.mark.parametrize("error_type", [ValueError, OSError])
def test_provisional_health_failure_preserves_saved_evidence(tmp_path, monkeypatch, capsys, caplog, error_type):
    from types import SimpleNamespace

    output = _write_fixture(tmp_path, [(_record(0, 0), [_call()])])
    report = tmp_path / "quality_summary.json"
    report.write_text("saved summary")
    before = (output.read_bytes(), report.read_bytes())
    config = SimpleNamespace(run_health_limits=health.RunHealthLimits(), health_check_ignored_checks=())
    calls = []

    def unavailable(*args, **kwargs):
        calls.append(args)
        raise error_type("saved history unavailable")

    monkeypatch.setattr(health, "write_provisional_summary", unavailable)
    health._health_check_collected_rollouts(output, config, {(0, 0)}, terminated=True)
    assert len(calls) == 1
    assert (output.read_bytes(), report.read_bytes()) == before
    assert "Writing the provisional quality summary failed" in caplog.text


def test_collected_health_before_output_exists_does_not_create_reports(tmp_path):
    health._health_check_collected_rollouts(tmp_path / "missing.jsonl", None)
    assert list(tmp_path.iterdir()) == []


def test_collected_health_read_failure_preserves_saved_evidence(tmp_path, monkeypatch, caplog):
    from types import SimpleNamespace

    output = _write_fixture(tmp_path, [(_record(0, 0), [_call()])])
    before = output.read_bytes()
    config = SimpleNamespace(
        run_health_limits=health.RunHealthLimits(), health_check_ignored_checks=(), health_check_workers=1
    )

    def unavailable(*args, **kwargs):
        raise OSError("saved history unavailable")

    monkeypatch.setattr(health, "run_health_checks", unavailable)
    health._health_check_collected_rollouts(output, config)
    assert "Rollout health checks failed after collection" in caplog.text
    assert output.read_bytes() == before
    assert not (tmp_path / "quality_summary.json").exists()


@pytest.mark.parametrize(("written", "required"), [("false", False), ("true", True), (None, None), ('"no"', None)])
def test_run_provenance_records_whether_mlflow_tracking_is_required(tmp_path: Path, written, required) -> None:
    rollout_path = _write_fixture(tmp_path, [(_record(0, 0), [_call()])])
    line = f"mlflow_tracking_required: {written}\n" if written is not None else ""
    (tmp_path / "rollouts_resolved_config.yaml").write_text(line + "route_failures_to_sidecar: true\n")
    summary = json.loads(run_health_checks(rollout_path, output_dir=tmp_path, workers=1).summary_path.read_text())
    assert summary["run"]["provenance"]["mlflow"]["tracking_required"] is required


def _tool_call(index: int, output) -> dict:
    return {"invocation_id": "root", "tool_call_id": f"t{index}", "tool_name": "grep", "output": output}


def _tool_call_failed_findings(tmp_path: Path, tool_calls: list[dict], **record_updates) -> tuple[dict, list]:
    record = _record(0, 0)
    record["ng_trajectory"]["tool_calls"] = tool_calls
    record.update(record_updates)
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, [_call()])]), workers=1).rollouts
    return record, [finding for finding in digest.findings if finding.check == "rollout_tool_call_failed"]


def test_tool_outputs_that_report_the_harness_tool_could_not_run_are_one_counted_finding(tmp_path: Path) -> None:
    failed = [_tool_call(i, "ripgrep execution failed: spawn rg ENOENT") for i in range(129)]
    ok = [
        _tool_call(1000, "3 matches") | {"tool_name": "bash"},
        _tool_call(1001, None),
        _tool_call(1002, "the ripgrep execution failed") | {"tool_name": "bash"},
    ]

    record, findings = _tool_call_failed_findings(tmp_path, [*failed, *ok], reward=0.0)

    [finding] = findings
    assert finding.detail["count"] == 129
    assert list(finding.subject.values()) == [0, 0]
    # The finding labels the rollout; the reward the record carries is not read or changed.
    assert record["reward"] == 0.0


def test_a_completed_tool_call_that_prints_the_marker_is_not_a_tool_failure(tmp_path: Path) -> None:
    # A command that ran and succeeded can print the marker, for example when it reads a log.
    completed = _tool_call(1, "ripgrep execution failed: example from a log file") | {
        "tool_name": "bash",
        "status": "completed",
    }
    failed = _tool_call(2, "ripgrep execution failed: spawn rg ENOENT") | {"status": "failed"}
    other_tool = _tool_call(3, "ripgrep execution failed: quoted") | {"tool_name": "bash", "status": "failed"}

    _, findings = _tool_call_failed_findings(tmp_path, [completed])
    assert findings == []

    _, findings = _tool_call_failed_findings(tmp_path, [completed, failed, other_tool])
    [finding] = findings
    assert finding.detail["count"] == 1


def test_a_marked_search_next_to_a_search_that_ran_is_not_a_tool_failure(tmp_path: Path) -> None:
    # OpenCode returns the marker when a search names a path that does not exist; a search that returned
    # output in the same rollout shows ripgrep runs, so the marked call is a model path error.
    bad_path = _tool_call(1, "ripgrep execution failed: no such file or directory") | {"status": "failed"}
    matches = _tool_call(2, "src/app.py:3: def main()") | {"status": "completed"}
    glob_ok = _tool_call(3, "src/app.py") | {"tool_name": "glob", "status": "completed"}

    _, findings = _tool_call_failed_findings(tmp_path, [bad_path])
    assert [finding.detail["count"] for finding in findings] == [1]

    _, findings = _tool_call_failed_findings(tmp_path, [bad_path, matches])
    assert findings == []

    _, findings = _tool_call_failed_findings(tmp_path, [glob_ok, bad_path])
    assert findings == []


@pytest.mark.parametrize("marked_first", [True, False])
@pytest.mark.parametrize(
    "unsuccessful",
    [
        _tool_call(2, "ripgrep: permission denied") | {"status": "failed"},
        _tool_call(2, "Tool execution aborted") | {"status": "cancelled"},
        _tool_call(2, "src/app.py") | {"tool_name": "glob"},
    ],
    ids=["failed", "cancelled", "no-status"],
)
def test_a_search_that_did_not_complete_does_not_show_the_search_tool_runs(
    tmp_path: Path, unsuccessful: dict, marked_first: bool
) -> None:
    # OpenCode keeps the error text of a failed or cancelled call as its output, so only a completed search
    # shows that ripgrep runs.
    marked = _tool_call(1, "ripgrep execution failed: spawn rg ENOENT") | {"status": "failed"}
    calls = [marked, unsuccessful] if marked_first else [unsuccessful, marked]

    _, findings = _tool_call_failed_findings(tmp_path, calls)

    assert [finding.detail["count"] for finding in findings] == [1]


def test_a_search_with_no_output_or_another_tool_does_not_show_the_search_tool_runs(tmp_path: Path) -> None:
    failed = [_tool_call(i, "ripgrep execution failed: spawn rg ENOENT") | {"status": "failed"} for i in range(3)]
    no_output = [_tool_call(10, None), _tool_call(11, "  "), _tool_call(12, {"unrelated": "x"})]
    other_tool = _tool_call(13, "3 matches") | {"tool_name": "bash", "status": "completed"}
    completed_marker = _tool_call(14, "ripgrep execution failed: quoted") | {"status": "completed"}

    _, findings = _tool_call_failed_findings(tmp_path, [*failed, *no_output, other_tool, completed_marker])

    [finding] = findings
    assert finding.detail["count"] == 3


def test_a_trajectory_without_failed_tool_outputs_has_no_tool_call_failed_finding(tmp_path: Path) -> None:
    _, findings = _tool_call_failed_findings(tmp_path, [_tool_call(1, "3 matches"), _tool_call(2, "")])
    assert findings == []
    _, findings = _tool_call_failed_findings(tmp_path, [])
    assert findings == []


def test_a_tool_failure_marker_is_read_from_text_output_shapes(tmp_path: Path) -> None:
    _, findings = _tool_call_failed_findings(
        tmp_path,
        [
            _tool_call(1, "  Ripgrep execution failed: exit 2"),
            _tool_call(2, {"output": "ripgrep execution failed: killed"}),
            _tool_call(3, {"unrelated": "ripgrep execution failed"}),
        ],
    )
    assert [finding.detail["count"] for finding in findings] == [2]


def test_tool_call_failed_leaves_the_verdict_to_the_finding_only(tmp_path: Path) -> None:
    record = _record(0, 0)
    record["ng_trajectory"]["tool_calls"] = [_tool_call(1, "ripgrep execution failed: x")]
    result = run_health_checks(_write_fixture(tmp_path, [(record, [_call()])]), workers=1)
    [digest] = result.rollouts
    assert [finding.check for finding in digest.findings] == ["rollout_tool_call_failed"]
    assert digest.verdict == "unhealthy"


def _missing_turns_finding(tmp_path: Path, **record_updates):
    record = _record(0, 0, include_turn=False)
    record.update(record_updates)
    [digest] = run_health_checks(_write_fixture(tmp_path, [(record, [])]), workers=1).rollouts
    [finding] = [item for item in digest.findings if item.check == "rollout_missing_agent_turns"]
    return finding


def test_missing_agent_turns_names_the_resource_limit_that_ended_the_sandbox(tmp_path: Path) -> None:
    limit = {"resource": "storage", "detail": "Pod entered Failed phase (Evicted)"}

    finding = _missing_turns_finding(tmp_path, sandbox_resource_limit=limit)

    # Still reported: the detail only says why the absence was expected.
    assert finding.detail == {
        "reason": "no agent turn with model activity",
        "expected_absence": "sandbox_resource_limit:storage",
    }


@pytest.mark.parametrize(("error_type", "timed_out"), [("timeout", 1), ("UnknownError", 0), (None, 0)])
def test_opencode_timeout_is_reported_without_changing_grade_or_verdict(
    tmp_path: Path, error_type: str | None, timed_out: int
) -> None:
    record = _record(0, 0, usage={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5})
    record.update(
        reward=0.0,
        opencode_failed=True,
        opencode_finished=False,
        opencode_export_found=True,
        opencode_exit_code=124 if timed_out else 1,
        opencode_error_type=error_type,
    )
    record["ng_trajectory"]["invocations"] = [
        {"kind": "agent_invocation", "invocation_id": "root", "status": "incomplete", "model_calls": []}
    ]
    rollout_path = _write_fixture(tmp_path, [(record, [_call()])])
    saved_rollout = rollout_path.read_bytes()

    result = run_health_checks(rollout_path, workers=1)

    timeouts = result.summary["run"]["stats"]["timeouts"]
    assert timeouts["timed_out"] == timed_out
    assert timeouts["by_evidence"] == {"typed": 0, "legacy": timed_out}
    assert timeouts["by_limit"] == ({"opencode_error_type=timeout": 1} if timed_out else {})
    assert result.summary["run"]["verdicts"] == {"healthy": 1, "unhealthy": 0, "unobserved": 0}
    assert rollout_path.read_bytes() == saved_rollout


@pytest.mark.parametrize("limit", [None, {}, {"detail": "no resource"}, {"resource": ""}, "storage"])
def test_missing_agent_turns_detail_is_unchanged_without_a_named_resource_limit(tmp_path: Path, limit) -> None:
    updates = {} if limit is None else {"sandbox_resource_limit": limit}

    finding = _missing_turns_finding(tmp_path, **updates)

    assert finding.detail == {"reason": "no agent turn with model activity"}


@pytest.mark.parametrize("schema,key", [("1.0", "rollout_id"), ("2.0", "capture_key")])
@pytest.mark.parametrize("outer", [None, "outer"])
def test_health_identity_falls_back_to_schema_capture_identity(schema, key, outer):
    record = {"ng_trajectory": {"schema_version": schema, "task_id": "task", key: "capture"}}
    if outer:
        record[health.ROLLOUT_ID_KEY] = outer
    assert health.evaluate_record(record, frozenset()).rollout_id == (outer or "capture")


@pytest.mark.parametrize("status", ["timeout", "cancelled", "incomplete"])
def test_interrupted_tool_label_preserves_failure_marker_health(tmp_path, status):
    _, findings = _tool_call_failed_findings(
        tmp_path,
        [_tool_call(1, "ripgrep execution failed: spawn rg ENOENT") | {"status": status}],
    )
    assert len(findings) == 1
    assert findings[0].detail["count"] == 1


def test_verifier_error_is_unhealthy_while_its_reward_is_masked(tmp_path: Path) -> None:
    usage = {"input_tokens": 3, "output_tokens": 2}
    passing = _record(0, 0, usage=usage) | {"reward": 1.0}
    scored_zero = _record(0, 1, usage=usage) | {"reward": 0.0}
    verifier_error = _record(0, 2, usage=usage) | {
        "reward": 0.0,
        "mask_sample": True,
        "failure_kind": VERIFIER_ERROR,
        "failure_reason": "reward function raised: check_answer",
    }
    records = [passing, scored_zero, verifier_error]
    rollout_path = _write_fixture(tmp_path, [(record, [_call()]) for record in records])

    metrics = compute_aggregate_metrics(records)
    assert metrics.key_metrics["mean/reward"] == 0.5
    assert metrics.key_metrics["coverage/masked_rollouts"] == 1

    result = run_health_checks(rollout_path, workers=1)
    assert result.summary["run"]["artifacts"]["completed"] == 3
    assert result.summary["run"]["artifacts"]["scored"] == 2

    verdicts = [json.loads(line) for line in result.verdicts_path.read_text().splitlines()]
    assert [row["verdict"] for row in verdicts] == ["healthy", "healthy", "unhealthy"]
    [finding] = verdicts[2]["findings"]
    assert verdicts[2]["_ng_rollout_index"] == 2
    assert finding["check"] == "rollout_verifier_error"
    assert finding["detail"]["failure_reason"] == verifier_error["failure_reason"]


class TestScoredDespiteFailureCheck:
    """`rollout_scored_despite_failure` counts only the events a server recorded while carrying on past a failure."""

    def _findings(self, tmp_path: Path, events) -> list:
        record = _record(0, 0)
        if events is not None:
            record["_ng_failure_events"] = events
        result = run_health_checks(_write_fixture(tmp_path, [(record, [_call()])]), workers=1)
        return [
            finding for finding in result.rollouts[0].findings if finding.check == "rollout_scored_despite_failure"
        ]

    def test_a_recorded_failure_that_was_carried_past_is_a_finding_with_its_detail(self, tmp_path: Path) -> None:
        findings = self._findings(
            tmp_path, _scored_despite_failure_events("judge_failed", "judge_failed", "agent_limit")
        )

        assert len(findings) == 1
        assert findings[0].detail["count"] == 3
        assert findings[0].detail["failure_kinds"] == {"agent_limit": 1, "judge_failed": 2}
        assert findings[0].detail["first_failure_reason"] == "judge_failed reason"

    def test_the_rollout_is_unhealthy_though_its_reward_stands(self, tmp_path: Path) -> None:
        record = _record(0, 0)
        record["_ng_failure_events"] = _scored_despite_failure_events("judge_failed")
        result = run_health_checks(_write_fixture(tmp_path, [(record, [_call()])]), workers=1)

        assert result.rollouts[0].verdict == "unhealthy"

    def test_the_attempts_of_a_model_call_that_a_retry_recovered_are_not_counted(self, tmp_path: Path) -> None:
        recovered_attempt = {
            "attempt-1": {
                "event_id": "attempt-1",
                "boundary": "model",
                "failure_kind": "model_request_error",
                "failure_reason": "HTTP 503 from the model server",
                "operation": "model_request",
            }
        }

        assert self._findings(tmp_path, recovered_attempt) == []

    def test_a_row_without_failure_events_has_no_finding(self, tmp_path: Path) -> None:
        assert self._findings(tmp_path, None) == []

    @pytest.mark.parametrize("events", ["not a mapping", {"a": "not an event"}, {}])
    def test_a_malformed_events_field_is_ignored_rather_than_raised(self, tmp_path: Path, events) -> None:
        assert self._findings(tmp_path, events) == []

    def test_the_check_can_be_ignored_like_any_other(self, tmp_path: Path) -> None:
        record = _record(0, 0)
        record["_ng_failure_events"] = _scored_despite_failure_events("judge_failed")
        result = run_health_checks(
            _write_fixture(tmp_path, [(record, [_call()])]),
            workers=1,
            ignored_checks=("rollout_scored_despite_failure",),
        )

        assert all(finding.check != "rollout_scored_despite_failure" for finding in result.rollouts[0].findings)


@pytest.mark.parametrize("tokens_out", [2, None])
def test_accepted_judge_refusal_preserves_candidate_health_checks(tmp_path, tokens_out):
    from tests.unit_tests.core.test_evaluation_exclusion import REFUSED

    record = _record(0, 0, usage={"input_tokens": 3, "output_tokens": 2}) | REFUSED
    rollout = _write_fixture(tmp_path, [(record, [_call(tokens_out=tokens_out)])])
    [digest] = run_health_checks(rollout, workers=1).rollouts
    if tokens_out is None:
        assert digest.verdict == "unhealthy"
        assert "model_call_missing_token_counts" in {finding.check for finding in digest.findings}
    else:
        assert digest.verdict == "healthy"
