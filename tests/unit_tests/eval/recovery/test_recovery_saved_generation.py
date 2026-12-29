# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from nemo_gym.core.responses_api_types import NeMoGymResponse
from nemo_gym.eval.recovery.evidence import (
    COLLECT_SCRIPT,
    CollectedEvidence,
    select_managed_evidence,
)
from nemo_gym.eval.recovery.planner import decide_from_collected
from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig, RolloutCollectionHelper
from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError
from nemo_gym.rollouts.rollout_store import RolloutStore
from tests.unit_tests.rollouts.test_rollout_collection import FakeResponse, failing_row, install_fake_server_client


async def persist_producer_result(job, monkeypatch, result, *, environment_type=None):
    """Feed an actual producer result through collection, close/reload, stdlib projection and installed reader.

    ``environment_type`` names the type of the environment server that produced it (``legacy_agent`` by default), as
    collection stamps it on the row."""
    artifacts = job / "artifacts"
    artifacts.mkdir(parents=True)
    source = job / "input.jsonl"
    source.write_text(json.dumps(failing_row(0)) + "\n")
    output = artifacts / "rollouts.jsonl"
    post = AsyncMock(side_effect=lambda **kwargs: FakeResponse(200, deepcopy(result)))
    client = install_fake_server_client(monkeypatch, post)
    if environment_type is not None:
        servers = client.global_config_dict.my_environment_server.environment_servers
        servers[environment_type] = servers.pop("legacy_agent")
    monkeypatch.setattr(
        "nemo_gym.rollouts.rollout_collection.get_global_config_dict", lambda: client.global_config_dict
    )
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(output),
        route_failures_to_sidecar=True,
        require_complete=False,
        disable_aggregation=True,
        disable_health_check=True,
    )
    try:
        await RolloutCollectionHelper().run_from_config(config)
    except IncompleteEvaluationError:
        pass
    first_calls = post.await_count
    assert first_calls == 1
    store = RolloutStore.read(output)
    raw = subprocess.run(
        [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(job)], capture_output=True, text=True, check=True
    )
    collected = CollectedEvidence.model_validate_json(raw.stdout)
    selected = select_managed_evidence(collected, job)
    assert selected.managed_reader_error is None
    decision = decide_from_collected(selected, max_infra_retries=3, max_walltime_s=None, live_job=False)
    if not store.pending():
        try:
            await RolloutCollectionHelper().run_from_config(config.model_copy(update={"resume_from_cache": True}))
        except IncompleteEvaluationError:
            pass
        assert post.await_count == first_calls
    return decision, store, collected


def response(output=None):
    """A saved answer: a typed response its producer finished (an empty status-less one is a placeholder)."""
    return NeMoGymResponse(
        id="resp_saved",
        object="response",
        created_at=0,
        model="controlled",
        output=[] if output is None else output,
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
        status="completed",
    ).model_dump(mode="json")


@pytest.mark.parametrize("slot", ["response", "_ng_failure_response", "_ng_failure_partial_response"])
def test_retained_generation_is_structural_not_placeholder_presence(slot):
    from nemo_gym.rollouts.rollout_recovery import has_saved_generation

    assert has_saved_generation({slot: response()})
    for placeholder in (
        {},
        {"error": "failed"},
        {"output": []},
        {"status": "failed", "output": []},
        # A typed response object with no output and no status: an agent that never ran.
        response() | {"status": None},
        response() | {"status": "failed", "error": {"code": "server_error", "message": "diagnostic only"}},
    ):
        assert not has_saved_generation({slot: placeholder})


@pytest.mark.parametrize("kind", ["judge_failed", "judge_unparseable", "provider_credentials_rejected"])
@pytest.mark.parametrize("saved,expected", [(True, "reverify"), (False, "stop")])
async def test_judge_saved_generation_is_not_regenerated(tmp_path, monkeypatch, saved, expected, kind):
    result = {
        "_ng_failure_class": "judge_failed",
        "failure_kind": kind,
        "response": response() if saved else {},
    }
    decision, store, projected = await persist_producer_result(tmp_path, monkeypatch, result)
    assert decision.action.value == expected
    assert store.pending() == []
    assert decision.evidence[0].attempts == 1
    assert "resp_saved" not in json.dumps(projected.model_dump()) or saved


@pytest.mark.parametrize("kind", ["wrong", "final_zero"])
async def test_settled_zeros_are_not_replayed(tmp_path, monkeypatch, kind):
    result = {"response": response(), "reward": 0.0}
    if kind == "final_zero":
        result.update(
            _ng_failure_class="agent_run_error",
            failure_kind="model_context_limit",
            _ng_failure_terminal=True,
            _ng_failure_counts_as_zero=True,
        )
    decision, store, _ = await persist_producer_result(tmp_path, monkeypatch, result)
    assert decision.action.value == "noop"
    assert store.pending() == []


@pytest.mark.parametrize("empty_output", [False, True])
async def test_native_cleanup_partial_response_survives_collection(tmp_path, monkeypatch, empty_output):
    import httpx
    from omegaconf import OmegaConf

    from tests.helpers.single_agent_turn import _environment_server, _request, _Response

    environment, dependencies = _environment_server()
    if empty_output:
        dependencies.responses[2] = _Response(response())
    dependencies.responses = dependencies.responses[:3] + [
        TimeoutError("controlled lost agent cleanup reply"),
        _Response({"resources_session_id": "resource"}),
    ]
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    source = tmp_path / "source.jsonl"
    source.write_text(_request().task.model_dump_json() + "\n")
    output = artifacts / "rollouts.jsonl"
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(output),
        environment_server_routes={"test:source": "environment"},
        route_failures_to_sidecar=True,
        require_complete=False,
        disable_aggregation=True,
        disable_health_check=True,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=environment.setup_webserver()), base_url="http://environment"
    ) as http:

        async def post(**kwargs):
            result = await http.post("/run", json=kwargs["json"])
            assert result.status_code == 200
            return FakeResponse(result.status_code, result.json())

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = OmegaConf.create(
            {"environment": {"environment_servers": {"single_agent_turn": {}}}}
        )
        monkeypatch.setattr(
            "nemo_gym.rollouts.rollout_collection.get_global_config_dict", lambda: client.global_config_dict
        )
        with pytest.raises(IncompleteEvaluationError):
            await RolloutCollectionHelper().run_from_config(config)
        store = RolloutStore.read(output)
        assert store.pending() == []
        failure = store.failures()[0]
        assert "_ng_failure_partial_response" in failure
        assert has_actual_generation(failure)
        raw = subprocess.run(
            [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        selected = select_managed_evidence(CollectedEvidence.model_validate_json(raw.stdout), tmp_path)
        assert selected.managed_reader_error is None
        decision = decide_from_collected(selected, max_infra_retries=3, max_walltime_s=None, live_job=False)
        assert decision.action.value == "stop"
        assert decision.evidence[0].failure_id == failure["_ng_failure_id"]
        assert decision.evidence[0].attempts == 1
        assert decision.evidence[0].max_attempts == 3
        try:
            await RolloutCollectionHelper().run_from_config(config.model_copy(update={"resume_from_cache": True}))
        except IncompleteEvaluationError:
            pass
        assert client.post.await_count == 1
        assert len([call for call in dependencies.calls if call[1].endswith("/v1/responses")]) == 1


def has_actual_generation(row):
    from nemo_gym.rollouts.rollout_recovery import has_saved_generation

    return has_saved_generation(row)


@pytest.mark.parametrize("error_placeholder", [False, True])
async def test_confirmed_preanswer_provider_failure_keeps_its_budget(tmp_path, monkeypatch, error_placeholder):
    from tests.unit_tests.rollouts.test_rollout_recovery import known_pre_answer_provider_failure

    result = known_pre_answer_provider_failure()
    if error_placeholder:
        result["response"] = response() | {
            "status": "failed",
            "error": {"code": "server_error", "message": "diagnostic only"},
        }
    decision, store, projected = await persist_producer_result(tmp_path, monkeypatch, result)
    assert decision.action.value == "resubmit"
    assert len(store.pending()) == 1
    assert (decision.evidence[0].attempts, decision.evidence[0].max_attempts) == (1, 3)
    assert decision.evidence[0].failure_id == "allocation-failure"
    assert store.coverage()["counted_failures"] == 1
    assert "diagnostic only" not in json.dumps(projected.model_dump())


@pytest.mark.parametrize(
    "change,expected",
    [
        ({}, "resubmit"),
        ({"evaluation_completed": True}, "stop"),
        ({"evaluation_completed": None}, "stop"),
        ({"stage": "verification"}, "stop"),
        ({"cause": "provider_command_outcome_unknown"}, "stop"),
        ({"_ng_failure_partial_response": response()}, "stop"),
    ],
    ids=["lost_ungraded", "graded", "grade_unknown", "verification", "other_sandbox_failure", "partial_response"],
)
async def test_transcript_of_a_lost_sandbox_is_not_an_answer_unless_graded(tmp_path, monkeypatch, change, expected):
    """The sandbox was lost during the agent's run: the rollout runs again only when nothing graded it."""
    message = {"id": "m", "type": "message", "role": "assistant", "status": "completed", "content": []}
    change = dict(change)
    events = {
        "run": {"boundary": "harness", "failure_kind": "agent_route_failed", "operation": "harness.run"},
        "status": {
            "boundary": "sandbox",
            "failure_kind": change.pop("cause", "provider_status_unavailable"),
            "operation": "command status",
        },
    }
    events = {key: value | {"event_id": key, "failure_reason": "controlled"} for key, value in events.items()}
    events["run"] |= {"cause_id": "status", "stage": change.pop("stage", "agent")}
    result = {
        "_ng_failure_class": "agent_route_failed",
        "failure_kind": "agent_route_failed",
        "_ng_failure_id": "run",
        "_ng_failure_events": events,
        "_ng_failure_response": response([message]) | {"status": None},
        "evaluation_completed": False,
    } | change
    decision, store, _ = await persist_producer_result(tmp_path, monkeypatch, result)
    assert decision.action.value == expected
    assert len(store.pending()) == (expected == "resubmit")


async def test_current_unrouted_diagnostic_blocks_projected_older_retryable_outcome(tmp_path, monkeypatch):
    from nemo_gym.rollouts.omitted_rollouts import omitted_rollout_record
    from tests.unit_tests.rollouts.test_rollout_recovery import known_pre_answer_provider_failure

    before, reader, _ = await persist_producer_result(tmp_path, monkeypatch, known_pre_answer_provider_failure())
    assert before.action.value == "resubmit"
    output = tmp_path / "artifacts" / "rollouts.jsonl"
    [original] = reader.selected("failure")
    with RolloutStore.start_or_resume(output, lambda: ([], reader.manifest), resume=True) as store:
        store.record_unstarted(
            omitted_rollout_record(original | {"_ng_failure_class": "agent_run_error"})
            | {"_ng_unrouted_run_error": True}
        )
    raw = subprocess.run(
        [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    selected = select_managed_evidence(CollectedEvidence.model_validate_json(raw.stdout), tmp_path)
    assert selected.managed_reader_error is None
    decision = decide_from_collected(selected, max_infra_retries=3, max_walltime_s=None, live_job=False)
    assert decision.action.value == "stop"
    assert decision.evidence[0].attempts == 1
    assert RolloutStore.read(output).selected("failure") == [original]
    assert RolloutStore.read(output).pending() == []


@pytest.mark.parametrize(
    "slot,expected",
    [
        ("response", "reverify"),
        ("_ng_failure_partial_response", "reverify"),
        ("_ng_failure_response", "stop"),
    ],
)
async def test_reverification_requires_the_original_verifier_input_slot(tmp_path, monkeypatch, slot, expected):
    from nemo_gym.config.config_types import ConfigError
    from nemo_gym.eval.rollout_reverification import _rollout_response

    result = {"_ng_failure_class": "judge_failed", "failure_kind": "judge_failed", slot: response()}
    decision, store, projected = await persist_producer_result(tmp_path, monkeypatch, result)
    failure = store.failures()[0]
    assert has_actual_generation(failure)
    assert store.pending() == []
    assert decision.action.value == expected
    assert decision.evidence[0].attempts == 1
    if slot == "_ng_failure_response":
        with pytest.raises(ConfigError, match="no .response."):
            _rollout_response(failure)
    else:
        assert _rollout_response(failure) == response()


@pytest.mark.parametrize(
    "failure_kind,as_event",
    [("judge_failed", False), ("judge_unparseable", False), ("judge_unparseable", True)],
    ids=["judge_failed", "judge_unparseable", "judge_unparseable_event"],
)
@pytest.mark.parametrize("empty_output", [False, True])
async def test_actual_judge_route_saved_input_survives_collection_and_reverification(
    tmp_path, monkeypatch, empty_output, failure_kind, as_event
):
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient
    from omegaconf import OmegaConf

    import nemo_gym.eval.rollout_reverification as reverify
    from nemo_gym.client.server_client import ServerClient
    from nemo_gym.core.failure_records import FailureBoundary
    from nemo_gym.core.typed_exceptions import NgFailureEvent
    from nemo_gym.server_runtime.base_resources_server import (
        BaseResourcesServerConfig,
        BaseVerifyRequest,
        BaseVerifyResponse,
        SimpleResourcesServer,
    )
    from nemo_gym.verification.judge import JudgeError

    state = {"fail": True, "inputs": []}

    class Resources(SimpleResourcesServer):
        async def verify(self, body: BaseVerifyRequest) -> BaseVerifyResponse:
            state["inputs"].append(body.response.model_dump(mode="json"))
            if state["fail"] and as_event:
                raise NgFailureEvent(
                    boundary=FailureBoundary.RESOURCES_SERVER,
                    failure_kind=failure_kind,
                    failure_reason="synthetic judge unavailable",
                )
            if state["fail"]:
                raise JudgeError("synthetic judge unavailable", failure_kind=failure_kind)
            return BaseVerifyResponse(**body.model_dump(), reward=0.0 if empty_output else 1.0)

    original = response(
        []
        if empty_output
        else [
            {
                "id": "saved-message",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "synthetic saved answer", "annotations": []}],
            }
        ]
    )
    resources_client = MagicMock(spec=ServerClient)
    resources_client.global_config_dict = {
        "observability_enabled": True,
        "model_call_capture_dir": str(tmp_path / "captures"),
    }
    resources = Resources(
        config=BaseResourcesServerConfig(name="resources", host="resources", port=8000, entrypoint="app.py"),
        server_client=resources_client,
    )
    http = TestClient(resources.setup_webserver())
    malformed = http.post(
        "/verify",
        json={
            "responses_create_params": {"input": "synthetic task"},
            "response": {"output": [{"type": "message", "content": [{"type": "output_text", "text": "synthetic"}]}]},
        },
    )
    assert malformed.status_code == 422
    assert state["inputs"] == []
    initial = http.post(
        "/ng-rollout/saved-judge/verify",
        json={"responses_create_params": {"input": "synthetic task"}, "response": original},
    )
    assert initial.status_code == 200
    decision, store, projected = await persist_producer_result(tmp_path / "job", monkeypatch, initial.json())
    assert decision.action.value == "reverify"
    assert store.pending() == []
    failure = store.failures()[0]
    before = {path.name: path.read_bytes() for path in (tmp_path / "job" / "artifacts").iterdir() if path.is_file()}
    assert reverify._rollout_response(failure) == original
    assert "synthetic saved answer" not in projected.model_dump_json()
    assert len(state["inputs"]) == 1
    state["fail"] = False

    async def post(**kwargs):
        assert kwargs["url_path"] == "/verify"
        assert kwargs["json"]["response"] == original
        reply = http.post("/verify", json=kwargs["json"])
        return FakeResponse(reply.status_code, reply.json())

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = OmegaConf.create({"resources": {"resources_servers": {"test": {}}}})
    monkeypatch.setattr(reverify, "setup_server_client", lambda: client)
    inputs = json.loads((tmp_path / "job" / "artifacts" / "rollouts_materialized_inputs.jsonl").read_text())
    payload = reverify._build_verify_payload(reverify.InputRolloutPair(input=inputs, rollout=failure))
    futures = reverify._run_verification_payloads([payload])
    _, result = await next(iter(futures))
    assert result["reward"] == (0.0 if empty_output else 1.0)
    assert state["inputs"] == [original, original]
    assert client.post.await_count == 1
    assert before == {
        path.name: path.read_bytes() for path in (tmp_path / "job" / "artifacts").iterdir() if path.is_file()
    }
    assert (decision.evidence[0].attempts, decision.evidence[0].max_attempts) == (1, 3)
    import hashlib

    digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    (tmp_path / "producer-proof.json").write_text(
        json.dumps(
            {
                "empty_output": empty_output,
                "malformed_request_status": malformed.status_code,
                "decision": decision.action.value,
                "attempts": decision.evidence[0].attempts,
                "max_attempts": decision.evidence[0].max_attempts,
                "original_response_sha256": digest(original),
                "actual_verifier_input_sha256": [digest(value) for value in state["inputs"]],
                "reverify_post_calls": client.post.await_count,
                "reverify_route": "/verify",
                "saved_artifact_bytes_unchanged": True,
                "ordinary_resume_pending": len(store.pending()),
                "reverified_reward": result["reward"],
            },
            indent=2,
        )
    )


async def test_diagnostic_generation_blocks_replay_without_becoming_verifier_input(tmp_path, monkeypatch):
    from tests.unit_tests.rollouts.test_rollout_recovery import known_pre_answer_provider_failure

    result = known_pre_answer_provider_failure() | {"_ng_failure_response": response()}
    decision, store, projected = await persist_producer_result(tmp_path, monkeypatch, result)
    assert decision.action.value == "stop"
    assert store.pending() == []
    assert (decision.evidence[0].attempts, decision.evidence[0].max_attempts) == (1, 3)


async def test_unusable_original_response_does_not_fall_back_to_different_partial_input(tmp_path, monkeypatch):
    result = {
        "_ng_failure_class": "judge_failed",
        "failure_kind": "judge_failed",
        "response": {},
        "_ng_failure_partial_response": response(),
    }
    decision, store, projected = await persist_producer_result(tmp_path, monkeypatch, result)
    assert decision.action.value == "stop"
    assert store.pending() == []


def test_persisted_null_original_input_does_not_fall_back_to_partial(tmp_path):
    from nemo_gym.eval.recovery.policy import _saved_answer
    from nemo_gym.eval.rollout_reverification import _rollout_response
    from nemo_gym.rollouts.rollout_recovery import has_saved_generation
    from tests.helpers.recovery_evidence import _judge_failure, collect, write_job_dir

    row = _judge_failure(0, response=None) | {"_ng_failure_partial_response": response()}
    job = write_job_dir(tmp_path / "job", n=1, results=[], failures=[row])
    before = {path.name: path.read_bytes() for path in (job / "artifacts").iterdir()}
    collected = collect(job)
    selected = collected.failures[0]
    assert "response" in selected and selected["response"] is None
    assert has_saved_generation(selected)
    assert not _saved_answer(selected)
    assert _rollout_response(row) is None
    decision = decide_from_collected(collected, max_infra_retries=3, max_walltime_s=None, live_job=False)
    assert decision.action.value == "stop"
    assert {path.name: path.read_bytes() for path in (job / "artifacts").iterdir()} == before


async def test_producer_null_is_omitted_before_saved_native_partial_selection(tmp_path, monkeypatch):
    from nemo_gym.eval.rollout_reverification import _rollout_response

    result = {
        "_ng_failure_class": "judge_failed",
        "failure_kind": "judge_failed",
        "response": None,
        "_ng_failure_partial_response": response(),
    }
    decision, store, projected = await persist_producer_result(tmp_path, monkeypatch, result)
    failure = store.failures()[0]
    assert "response" not in failure
    assert _rollout_response(failure) == response()
    assert decision.action.value == "reverify"
    assert store.pending() == []


def _agent_stage_503(stage_field: str) -> dict:
    """An agent-stage 503 after an earlier tool turn: the failed response keeps that turn's output as diagnostics."""
    failed = response(
        [{"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{}", "status": "completed"}]
    ) | {"status": "failed"}
    row = {
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
        "_ng_failure_class": "agent_run_error",
        "failure_kind": "agent_run_error",
        "_ng_failure_http_status": 503,
        "_ng_failure_max_attempts": 3,
        "response": failed,
    }
    if stage_field == "record":
        row["_ng_failure_record"] = {"source": "environment", "failure": {"stage": "agent", "failure_kind": None}}
    else:
        row["_ng_failure_stage"] = "agent"
    return row


@pytest.mark.parametrize("stage_field", ["record", "legacy"])
def test_an_agent_stage_failed_response_is_diagnostic_in_recovery_as_in_the_store(tmp_path, stage_field):
    from nemo_gym.rollouts.rollout_recovery import has_saved_generation

    row = _agent_stage_503(stage_field)
    # The Store's predicate: the agent outcome policy rejected this response, so it is no saved answer.
    assert not has_saved_generation(row)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "rollouts_materialized_inputs.jsonl").write_text(
        json.dumps({"_ng_task_index": 0, "_ng_rollout_index": 0, "responses_create_params": {"input": "q"}}) + "\n"
    )
    (artifacts / "rollouts.jsonl").write_text("")
    (artifacts / "rollouts_failures.jsonl").write_text(json.dumps(row) + "\n")
    raw = subprocess.run(
        [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(tmp_path)], capture_output=True, text=True, check=True
    )
    collected = CollectedEvidence.model_validate_json(raw.stdout)
    for failures in ([row], collected.failures):
        decision = decide_from_collected(
            collected.model_copy(update={"failures": failures}),
            max_infra_retries=3,
            max_walltime_s=None,
            live_job=False,
        )
        assert decision.counts == {"retryable": 1}, decision.evidence[0]
        assert decision.action.value == "resubmit"
