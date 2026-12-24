# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from aiohttp import ClientConnectionError, ClientPayloadError, ConnectionTimeoutError
from fastapi import HTTPException, Request

from benchmarks.non_agentic_if import rollout_driver
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.global_config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME
from nemo_gym.core import (
    NeMoGymChatCompletion,
    NeMoGymResponseCreateParamsNonStreaming,
    maybe_rollout_id_from_run_body,
)
from nemo_gym.models import ChatCompletionsConverter
from nemo_gym.models.model_call_capture import reconstruct_upstream_chat_completion
from resources_servers.non_agentic_if import judge as judge_runtime
from resources_servers.non_agentic_if.delivery import (
    canonical_bytes,
    canonical_hash,
    policy_request,
    response_params,
    visible_delivery,
)
from resources_servers.non_agentic_if.reporting import aggregate
from resources_servers.non_agentic_if.scoring import validate_review
from resources_servers.non_agentic_if.verifier import Verifier, VerifyRequest
from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig


@pytest.mark.parametrize(
    "field,marker", [("native_finish_reason", "repetition"), ("stop_reason", "repetition_detected")]
)
def test_provider_repetition_is_not_scored_as_a_complete_answer(field: str, marker: str) -> None:
    chunk = {"object": "chat.completion.chunk", "id": "synthetic", "model": "policy", "created": 2026}
    events = [
        chunk | {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Cedar"}, field: marker}]},
        chunk | {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop", field: "other"}]},
    ]
    raw = b"".join(b"data: " + canonical_bytes(event) + b"\n\n" for event in events) + b"data: [DONE]\n\n"
    with pytest.raises(ValueError, match="repetition"):
        visible_delivery(reconstruct_upstream_chat_completion(raw), {})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("conversation", "conv_fixture"),
        ("conversation", {"id": "conv_fixture"}),
        ("conversation", ""),
        ("previous_response_id", "resp_fixture"),
        ("prompt", {"id": "prompt_fixture"}),
        ("instructions", "Use a different system instruction."),
        ("tools", [{"type": "function", "function": {"name": "fixture"}}]),
    ],
)
def test_frozen_policy_fields_reject_provider_context_and_tools(field: str, value: object) -> None:
    messages = [{"role": "user", "content": "Say Cedar."}]
    row = {
        "baseline_request": {"messages": messages, "model": "fixture", field: value},
        "baseline_provenance": {"input_sha256": canonical_hash({"messages": messages})},
    }
    with pytest.raises(ValueError, match="provider-managed context or tool grants"):
        policy_request(row, "test-model")
    del row["baseline_request"][field]
    assert policy_request(row, "test-model") == {"messages": messages, "model": "test-model"}


@pytest.mark.parametrize("unsent", [True, False])
async def test_policy_dispatch_resumes_only_if_known_unsent(tmp_path, monkeypatch, unsent: bool) -> None:
    error_type = ConnectionTimeoutError if unsent else ClientConnectionError
    helper = MagicMock()
    response = AsyncMock(side_effect=[error_type("disconnected"), ({}, {"id": "synthetic"})])
    runs = MagicMock()
    runs.__iter__.side_effect = lambda: iter([response()])
    runs.aclose = AsyncMock()
    helper.run_examples.return_value = runs
    attempt = tmp_path / "attempt"
    request = {"task_id": "synthetic"}
    with pytest.raises(RuntimeError, match="before dispatch" if unsent else "ambiguous policy dispatch"):
        await rollout_driver._completion(helper, request, attempt)
    if unsent:
        assert await rollout_driver._completion(helper, request, attempt) == {"id": "synthetic"}
        assert await rollout_driver._completion(helper, request, attempt) == {"id": "synthetic"}
    else:
        with pytest.raises(RuntimeError, match="ambiguous policy dispatch"):
            await rollout_driver._completion(helper, request, attempt)
    assert helper.run_examples.call_count == runs.aclose.await_count == (2 if unsent else 1)
    for call in helper.run_examples.call_args_list:
        assert call.args == ([request],)
        assert call.kwargs["retry_requests"] is False


async def test_deferred_judge_resumes_without_another_policy_call(tmp_path, monkeypatch):
    helper = MagicMock()
    response = AsyncMock()
    response.raise_for_status = lambda: None
    helper.setup_server_client.return_value.request = AsyncMock(return_value=response)
    monkeypatch.setattr(
        rollout_driver, "get_response_json", AsyncMock(return_value={"status": "graded", "grade": "pass"})
    )
    request = {"task_id": "synthetic"}
    (tmp_path / "request.json").write_bytes(canonical_bytes(request))
    saved = {"status": "judge_deferred", "response": {"id": "answer"}, "ng_trajectory": {"retained": True}}
    (tmp_path / "completion.json").write_bytes(canonical_bytes(saved))
    for _ in range(2):
        result = await rollout_driver._completion(helper, request, tmp_path)
        assert result == saved | {"status": "graded", "grade": "pass"}
    helper.run_examples.assert_not_called()
    verify = helper.setup_server_client.return_value.request
    verify.assert_awaited_once()
    assert verify.call_args.kwargs["url_path"] == "/verify"
    assert verify.call_args.kwargs["json"] == request | {"response": saved["response"]}


@pytest.mark.parametrize("status, model", [(200, judge_runtime.HUB_MODEL), (200, "another-model"), (401, "")])
async def test_hub_preflight_checks_access_without_a_judge_dispatch(monkeypatch, status: int, model: str) -> None:
    monkeypatch.setenv(judge_runtime.HUB_KEY_ENV, "test-token")
    response = AsyncMock(status=status)
    response.read.return_value = canonical_bytes({"data": [{"id": model}]})
    request = AsyncMock(return_value=response)
    monkeypatch.setattr(judge_runtime, "request", request)
    if model == judge_runtime.HUB_MODEL:
        await judge_runtime.check_judge_access(judge_runtime.INFERENCE_HUB_PROFILE)
    else:
        with pytest.raises(ValueError, match="access"):
            await judge_runtime.check_judge_access(judge_runtime.INFERENCE_HUB_PROFILE)
    request.assert_awaited_once()
    assert request.call_args.args[0] == "GET"
    assert request.call_args.args[1].endswith("/v1/models")


async def test_direct_judge_checks_login_before_generation(monkeypatch) -> None:
    start = AsyncMock(return_value=SimpleNamespace(wait=AsyncMock(return_value=1)))
    monkeypatch.setattr(judge_runtime.asyncio, "create_subprocess_exec", start)
    with pytest.raises(ValueError, match="authenticated Codex CLI"):
        await judge_runtime.check_judge_access(judge_runtime.DIRECT_CODEX_PROFILE)
    assert start.call_args.args == ("codex", "login", "status")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"upload_rollouts": True}, "keep rollouts private"),
        ({"task_ids": ["synthetic"]}, "with --limit"),
        ({"task_ids_fpath": "synthetic.txt"}, "with --limit"),
        ({"limit": 0}, "positive --limit"),
    ],
)
async def test_unsafe_run_settings_fail_before_model_setup(overrides: dict, error: str) -> None:
    defaults = {
        "upload_rollouts": False,
        "num_repeats": 1,
        "fan_out": False,
        "responses_create_params": {},
        "task_ids": None,
        "task_ids_fpath": None,
        "limit": None,
    }
    with pytest.raises(ValueError, match=error):
        await rollout_driver.run_rollout_collection(SimpleNamespace(**(defaults | overrides)), {})


@pytest.mark.asyncio
@pytest.mark.parametrize("grade", ["pass", "fail", None])
async def test_first_complete_stream_is_scored_once_and_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grade: str | None
) -> None:
    messages = [{"role": "user", "name": "planner", "content": [{"type": "text", "text": "Say Cedar."}]}]
    baseline = {"model": "frozen-model", "messages": messages, "temperature": 0.7, "seed": 17, "stream": False}
    row = {
        "id": "independent-synthetic-case",
        "baseline_request": baseline,
        "baseline_provenance": {"input_sha256": canonical_hash({"messages": messages})},
        "membership": {"original_split": "train", "reserved_sep4": False, "benchmark_role": "development_exposed"},
    }
    wire = {**baseline, "model": "policy", "max_tokens": 65536, "stream": True}
    event = {
        "id": "chatcmpl-synthetic",
        "object": "chat.completion.chunk",
        "created": 2026,
        "model": "policy",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "Cedar.", "reasoning_content": "Private reasoning."},
                "finish_reason": "stop",
            }
        ],
    }
    raw = b"data: " + canonical_bytes(event) + b"\n\ndata: [DONE]\n\n"
    raw_hash = hashlib.sha256(raw).hexdigest()
    receipt = {"request": wire, "response_sha256": raw_hash}
    capture_hash = canonical_hash(receipt)
    (tmp_path / f"{raw_hash}.sse").write_bytes(raw)
    (tmp_path / f"{capture_hash}.json").write_bytes(canonical_bytes(receipt))
    completion = {
        "id": event["id"],
        "object": "chat.completion",
        "created": 2026,
        "model": "policy",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "<think>Private reasoning.</think>Cedar.",
                    "prompt_token_ids": [1, 2],
                    "generation_token_ids": [3, 4],
                    "generation_log_probs": [-0.1, -0.2],
                },
                "finish_reason": "stop",
            }
        ],
        "metrics": {"upstream_chat_capture_sha256": capture_hash, "upstream_chat_stream_sha256": raw_hash},
    }
    incomplete_event = event | {"choices": [event["choices"][0] | {"finish_reason": "length"}]}
    incomplete_raw = b"data: " + canonical_bytes(incomplete_event) + b"\n\ndata: [DONE]\n\n"
    incomplete_hash = hashlib.sha256(incomplete_raw).hexdigest()
    incomplete_receipt = {"request": wire | {"max_tokens": 32768}, "response_sha256": incomplete_hash}
    incomplete_capture = canonical_hash(incomplete_receipt)
    (tmp_path / f"{incomplete_hash}.sse").write_bytes(incomplete_raw)
    (tmp_path / f"{incomplete_capture}.json").write_bytes(canonical_bytes(incomplete_receipt))
    incomplete = completion | {
        "metrics": {
            "upstream_chat_capture_sha256": incomplete_capture,
            "upstream_chat_stream_sha256": incomplete_hash,
        },
    }
    completions = iter([incomplete, completion])

    work = tmp_path / canonical_hash(row["id"])
    (tmp_path / "requests.jsonl").write_bytes(canonical_bytes(row))
    (tmp_path / "criteria.jsonl").write_bytes(
        canonical_bytes({"id": row["id"], "criteria": [{"criterion_id": "cedar", "mechanical_checks": []}]})
    )
    (tmp_path / "release_manifest.json").write_bytes(b"{}")
    binding = {
        "model": {"id": "policy", "max_model_len": 131072},
        "requested_ids": [row["id"]],
        "release_profile": {"context_bounded_output_caps": [32768, 65536, 131072]},
        "release": canonical_hash({}),
        "judge_profile": judge_runtime.judge_settings(judge_runtime.INFERENCE_HUB_PROFILE),
    }
    (tmp_path / "run-binding.json").write_bytes(canonical_bytes(binding))
    verifier = Verifier(tmp_path, tmp_path, tmp_path, judge_runtime.INFERENCE_HUB_PROFILE)

    async def deliver(_helper, request, directory):
        chat = next(completions)
        params = NeMoGymResponseCreateParamsNonStreaming.model_validate(request["responses_create_params"])
        response = ChatCompletionsConverter(return_token_id_information=True).chat_completion_to_response(
            params.model_copy(update={"model": "policy"}),
            NeMoGymChatCompletion.model_validate(chat),
            preserve_envelope_id=True,
        )
        result = await verifier.verify(VerifyRequest.model_validate(request | {"response": response}))
        directory.mkdir()
        (directory / "request.json").write_bytes(canonical_bytes(request))
        (directory / "completion.json").write_bytes(canonical_bytes(result.model_dump(mode="json")))
        return result.model_dump(mode="json")

    generate = AsyncMock(side_effect=deliver)
    attempt = work / "judge/attempt-1"
    attempt.mkdir(parents=True)
    for name in ("binding.json", "response.json", "http-status", "hub-response.json"):
        (attempt / name).write_bytes(b"original")
    (attempt.parent / "result.json").write_text("{}")
    judge = AsyncMock(return_value={"grade": grade, "status": "graded", "response": {}, "attempt": 1})
    monkeypatch.setattr(rollout_driver, "_completion", generate)
    monkeypatch.setattr(verifier, "evaluate", judge)
    engine = AsyncMock()
    engine.create_tokenize.return_value = {"count": 100}
    kwargs = {
        "judge_profile": judge_runtime.INFERENCE_HUB_PROFILE,
        "helper": MagicMock(),
        "engine": engine,
        "model": "policy",
        "context": 131072,
        "manifest_hash": canonical_hash(binding),
        "caps": [32768, 65536, 131072],
        "rollout": {
            "task_id": row["id"],
            "verifier_metadata": {"task_id": row["id"]},
            TASK_INDEX_KEY_NAME: 7,
            ROLLOUT_INDEX_KEY_NAME: 0,
        },
    }
    if grade is None:
        # A malformed model envelope must leave the answer available for recovery.
        completion["id"] = "another-answer"
        with pytest.raises(RuntimeError, match="saved episode"):
            await rollout_driver._evaluate(row, work, tmp_path, **kwargs)
        assert not (work / "result.json").exists()
        judge.assert_not_awaited()
        return
    result = await rollout_driver._evaluate(row, work, tmp_path, **kwargs)
    resumed = await rollout_driver._evaluate(row, work, tmp_path, **kwargs)

    assert result == resumed
    assert result["reward"] == float(grade == "pass")
    assert result["mask_sample"] is False
    assert result["responses_create_params"]["input"][0]["content"] == [{"type": "input_text", "text": "Say Cedar."}]
    assert result["response"]["id"] == completion["id"]
    assert "Private reasoning." in json.dumps(result["response"])
    assert any(item.get("generation_token_ids") == [3, 4] for item in result["response"]["output"])
    assert any(item.get("generation_log_probs") == [-0.1, -0.2] for item in result["response"]["output"])
    assert [call.args[1]["responses_create_params"]["max_output_tokens"] for call in generate.await_args_list] == [
        32768,
        65536,
    ]
    assert all(
        json.loads(call.args[1]["responses_create_params"]["metadata"]["extra_body"])["seed"] == 17
        for call in generate.await_args_list
    )
    assert [maybe_rollout_id_from_run_body(call.args[1]) for call in generate.await_args_list] == ["7-0", "7-0-a1"]
    judge.assert_awaited_once()
    projection = judge.call_args.args[0]
    assert projection["input_request"]["messages"] == messages
    assert projection["new_response"] == {"content": "Cedar.", "refusal": ""}

    for receipt in attempt.iterdir():
        receipt.write_bytes(b"changed")
        with pytest.raises(ValueError, match="original receipts"):
            await rollout_driver._evaluate(row, work, tmp_path, **kwargs)
        receipt.write_bytes(b"original")

    capture_path = tmp_path / f"{raw_hash}.sse"
    capture_path.write_bytes(raw + b"corruption")
    with pytest.raises(ValueError, match="original receipts"):
        await rollout_driver._evaluate(row, work, tmp_path, **kwargs)
    capture_path.write_bytes(raw)
    saved_path = work / "result.json"
    saved = json.loads(saved_path.read_bytes())
    saved["result"]["output"]["reward"] = 1 - result["reward"]
    saved_path.write_bytes(canonical_bytes(saved))
    with pytest.raises(ValueError, match="original result or run binding"):
        await rollout_driver._evaluate(row, work, tmp_path, **kwargs)
    assert generate.await_count == 2
    judge.assert_awaited_once()


@pytest.mark.asyncio
async def test_hub_judge_validates_and_resumes_with_its_own_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schema = {"type": "object", "required": ["item_id", "criteria"]}
    (tmp_path / "judge.schema.json").write_text(json.dumps(schema))
    (tmp_path / "rubric.md").write_text("Assess the single visible instruction.")
    payload = {
        "item_id": "synthetic",
        "policy_version": "non-agentic-if-strict-response-grading-v2.2",
        "input_request": {"messages": [{"role": "user", "content": "Say Cedar."}]},
        "new_response": {"content": "Cedar.", "refusal": ""},
        "criteria": [{"criterion_id": "cedar", "instruction_anchors": ["Say Cedar."]}],
    }
    review = {
        "item_id": "synthetic",
        "criteria": [
            {
                "criterion_id": "cedar",
                "anchor_index": 0,
                "assessment_status": "decided",
                "grade": "pass",
                "applicability": "active",
                "materiality": "none",
                "evidence_kind": "compliance",
                "response_field": "content",
                "response_quote": "Cedar.",
                "exception_input_quote": "",
                "review_reason": "",
            }
        ],
    }
    envelope = {
        "model": judge_runtime.HUB_MODEL,
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(review)}}],
    }
    response = AsyncMock()
    response.status = 200
    response.read.return_value = canonical_bytes(envelope)
    transport = AsyncMock(return_value=response)
    monkeypatch.setenv(judge_runtime.HUB_KEY_ENV, "test-token")
    monkeypatch.setattr(judge_runtime, "request", transport)
    work = tmp_path / "hub"

    result = await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
    assert result["grade"] == "pass"
    assert result["binding"]["profile"] == judge_runtime.INFERENCE_HUB_PROFILE
    assert await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE) == result
    (work / "result.json").unlink()
    assert await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE) == result
    with pytest.raises(ValueError, match="different input binding"):
        await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.DIRECT_CODEX_PROFILE)
    summary = work / "result.json"
    summary.write_bytes(canonical_bytes({k: v for k, v in result.items() if k != "response"}))
    with pytest.raises(RuntimeError, match="verified attempt"):
        await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
    summary.unlink()
    attempt = work / "attempt-1"
    (attempt / "http-status").write_text("503")
    with pytest.raises(RuntimeError, match="HTTP receipt"):
        await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
    (attempt / "http-status").write_text("200")
    (attempt / "response.json").write_bytes(canonical_bytes(review | {"item_id": "different"}))
    with pytest.raises(RuntimeError, match="Hub receipt"):
        await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
    attempt.rename(work / "attempt-2")
    with pytest.raises(RuntimeError, match="sequence"):
        await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
    transport.assert_awaited_once()
    assert transport.call_args.args == ("POST", judge_runtime.HUB_ENDPOINT)
    assert transport.call_args.kwargs["allow_redirects"] is False
    assert transport.call_args.kwargs["json"]["reasoning_effort"] == "medium"
    assert transport.call_args.kwargs["json"]["response_format"]["json_schema"]["schema"] == schema

    transport.reset_mock(side_effect=True)
    transport.side_effect = ClientConnectionError("ambiguous dispatch")
    work = tmp_path / "disconnect"
    result = await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
    assert result["grade"] is None
    assert result["status"] == "interrupted_assessment"
    assert await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE) == result
    transport.assert_awaited_once()

    transport.reset_mock(side_effect=True)
    invalid = dict(review, criteria=[review["criteria"][0] | {"response_quote": "Pine."}])
    invalid_envelope = dict(
        envelope,
        choices=[{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(invalid)}}],
    )
    response.read.side_effect = [canonical_bytes(invalid_envelope), canonical_bytes(envelope)]
    result = await judge_runtime.assess(
        payload, tmp_path, tmp_path / "invalid", profile=judge_runtime.INFERENCE_HUB_PROFILE
    )
    assert result["grade"] == "pass"
    assert result["attempt"] == 2
    assert transport.await_count == 2

    transport.reset_mock()
    response.read.side_effect = None
    work = tmp_path / "access-recovery"
    for status in (401, 403, 404, 401):
        response.status = status
        response.read.return_value = b"{}"
        with pytest.raises(RuntimeError, match="denied judge access"):
            await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
        assert not (work / "result.json").exists()
    (work / "attempt-4" / "technical-failure").unlink()
    response.status = 200
    response.read.return_value = canonical_bytes(envelope)
    result = await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
    assert result["grade"] == "pass" and result["attempt"] == 5
    assert transport.await_count == 5

    work = tmp_path / "incomplete-success"
    transport.reset_mock()
    response.read.side_effect = ClientPayloadError("truncated")
    for _ in range(2):
        result = await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
        assert result["status"] == "interrupted_assessment"
    transport.assert_awaited_once()
    work = tmp_path / "outage"
    transport.reset_mock()
    response.status = 503
    with pytest.raises(judge_runtime.DeferredJudgeError):
        await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
    assert transport.await_count == 4 and not (work / "result.json").exists()
    assert (work / "attempt-1/http-status").read_text().strip() == "503"
    response.read.side_effect = None
    response.status = 200
    result = await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
    assert result["grade"] == "pass" and result["attempt"] == 5

    for status in (422, 429):
        work = tmp_path / f"quota-{status}"
        response.status = status
        response.read.return_value = canonical_bytes({"error": {"type": "budget_exceeded"}})
        with pytest.raises(RuntimeError, match="quota exhausted"):
            await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
        response.status = 200
        response.read.return_value = canonical_bytes(envelope)
        result = await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
        assert result["grade"] == "pass" and result["attempt"] == 2

    work = tmp_path / "unsent"
    transport.side_effect = [ConnectionTimeoutError(), response]
    with pytest.raises(judge_runtime.DeferredJudgeError):
        await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
    result = await judge_runtime.assess(payload, tmp_path, work, profile=judge_runtime.INFERENCE_HUB_PROFILE)
    assert result["grade"] == "pass" and result["attempt"] == 2


@pytest.mark.parametrize("invalid_quote", [False, True])
def test_independent_failure_survives_an_invalid_criterion(invalid_quote: bool) -> None:
    payload = {
        "item_id": "synthetic",
        "input_request": {"messages": [{"role": "user", "content": "Say Cedar and name its colour."}]},
        "new_response": {"content": "Pine, green.", "refusal": ""},
        "criteria": [
            {"criterion_id": "cedar", "instruction_anchors": ["Say Cedar"]},
            {
                "criterion_id": "colour",
                "instruction_anchors": ["name its colour"],
                "depends_on": [] if invalid_quote else ["cedar"],
            },
        ],
    }
    evidence = {
        "anchor_index": 0,
        "assessment_status": "decided",
        "applicability": "active",
        "response_field": "content",
        "review_reason": "",
    }
    results = validate_review(
        {
            "item_id": "synthetic",
            "criteria": [
                evidence
                | {
                    "criterion_id": "cedar",
                    "grade": "fail",
                    "materiality": "major",
                    "evidence_kind": "direct_conflict",
                    "response_quote": "Pine",
                },
                evidence
                | {
                    "criterion_id": "colour",
                    "grade": "pass",
                    "materiality": "none",
                    "evidence_kind": "compliance",
                    "response_quote": "purple" if invalid_quote else "green",
                },
            ],
        },
        payload,
        {"type": "object"},
    )
    assert results["grade"] == "fail"
    assert results["status"] == "graded"
    assert [criterion["grade"] for criterion in results["criteria"]] == ["fail", None]


@pytest.mark.parametrize("failure", [None, judge_runtime.DeferredJudgeError, RuntimeError])
async def test_run_materializes_selected_tasks_before_dispatch_and_checks_resume(
    tmp_path, monkeypatch, failure
) -> None:
    pin = {"cases": 2, "artifacts": {"release_manifest.json": "a" * 64}}
    asset = tmp_path / "assets"
    asset.mkdir(mode=0o700)
    (asset / "source_manifest.json").write_text(json.dumps(pin))
    (asset / "release_manifest.json").write_text(json.dumps({"profile": {"context_bounded_output_caps": [32768]}}))
    ids = ("first-fictional", "second-fictional")
    prepared = [
        {"task_id": task, "responses_create_params": {"input": []}, "verifier_metadata": {"task_id": task}}
        for task in ids
    ]
    for name, rows in {
        "requests.jsonl": [{"id": task} for task in ids],
        "criteria.jsonl": [{"id": task, "criteria": []} for task in ids],
        "prepared.jsonl": prepared,
    }.items():
        (asset / name).write_bytes(b"".join(canonical_bytes(row) + b"\n" for row in rows))
    output = tmp_path / "run" / "rollouts.jsonl"
    inventory = rollout_driver.materialized_path_for(output)
    config = SimpleNamespace(
        upload_rollouts=False,
        num_repeats=1,
        fan_out=False,
        responses_create_params={},
        task_ids=None,
        task_ids_fpath=None,
        limit=2 if failure else 1,
        resume_from_cache=True,
        num_samples_in_parallel=1,
        disable_aggregation=True,
        input_jsonl_fpath=asset / "prepared.jsonl",
        output_jsonl_fpath=output,
    )
    policy = {
        "base_url": "http://localhost:8000/v1",
        "model": "policy",
        "api_key": "test-token",
        "upstream_chat_stream": True,
        "preserve_chat_message_layout": True,
        "return_token_id_information": True,
        "preserve_reasoning_in_assistant_content": True,
        "forward_request_chat_template_kwargs": True,
        "upstream_chat_capture_dir": str(tmp_path / "captures"),
        "max_num_tries": 1,
        "max_http_attempts": 1,
    }
    monkeypatch.setattr(rollout_driver, "ROOT", asset)
    monkeypatch.setattr(rollout_driver, "digest", lambda _: "b" * 64)
    monkeypatch.setattr(rollout_driver, "fetch_release", lambda *_: asset)
    monkeypatch.setattr(rollout_driver, "prepared_rows", lambda *_: iter(prepared))
    monkeypatch.setattr(rollout_driver, "check_judge_configuration", lambda _: {})
    monkeypatch.setattr(rollout_driver.RolloutCollectionHelper, "setup_server_client", lambda self: None)
    engine = SimpleNamespace(
        create_models=AsyncMock(return_value={"data": [{"id": "policy", "max_model_len": 65536}]})
    )
    monkeypatch.setattr(rollout_driver, "NeMoGymAsyncOpenAI", lambda **_: engine)

    monkeypatch.setattr(rollout_driver, "check_judge_access", AsyncMock())

    async def evaluate(row, *_args, **_kwargs):
        items = list(rollout_driver.records(inventory))
        assert [item["task_id"] for item in items] == list(ids[: config.limit])
        if failure and row["id"] == ids[0]:
            raise failure("judge unavailable")
        return {"task_id": row["id"], "grade": "pass", "reward": 1, "mask_sample": False}

    evaluation = AsyncMock(side_effect=evaluate)
    monkeypatch.setattr(rollout_driver, "_evaluate", evaluation)
    resolved = {"policy_model": {"responses_api_models": {"vllm_model": policy}}}
    resolved["non_agentic_if_resources"] = {
        "resources_servers": {
            "non_agentic_if": {
                "capture_dir": policy["upstream_chat_capture_dir"],
                "receipt_dir": str(output) + ".receipts",
            }
        }
    }
    for override in (
        {"preserve_reasoning_in_assistant_content": False},
        {"chat_template_kwargs": {"reasoning_effort": "max"}},
    ):
        with pytest.raises(ValueError, match="assistant history|frozen reasoning"):
            await rollout_driver.run_rollout_collection(
                config, {"policy_model": {"responses_api_models": {"vllm_model": policy | override}}}
            )
    evaluation.assert_not_awaited()
    if failure:
        with pytest.raises(failure, match="judge unavailable"):
            await rollout_driver.run_rollout_collection(config, resolved)
        expected = [ids[1]] if failure == judge_runtime.DeferredJudgeError else []
        assert [item["task_id"] for item in rollout_driver.records(output)] == expected
        if expected:
            metrics = aggregate(list(rollout_driver.records(output))).agent_metrics
            assert metrics["membership/selected"] == 2
            assert metrics["count/pass"] == 1
            assert metrics["count/missing"] == 1
            assert metrics["count/unattempted"] == 569
        assert evaluation.await_count == 1 + len(expected)
        return
    await rollout_driver.run_rollout_collection(config, resolved)
    (item,) = list(rollout_driver.records(output))
    assert item[TASK_INDEX_KEY_NAME] == 0 and item[ROLLOUT_INDEX_KEY_NAME] == 0
    assert inventory.stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match="Published rollout"):
        await rollout_driver.run_rollout_collection(config, resolved)
    inventory.write_text("{}\n")
    with pytest.raises(ValueError, match="inventory mismatch"):
        await rollout_driver.run_rollout_collection(config, resolved)
    evaluation.assert_awaited_once()


@pytest.mark.parametrize("finish", ["abort", "cancelled", "content_filter", "error", "unknown"])
def test_provider_termination_cannot_be_graded(finish):
    completion = {"choices": [{"finish_reason": finish, "message": {"content": "Cedar"}}]}
    with pytest.raises(ValueError, match="Unsupported finish reason"):
        visible_delivery(completion, {})


def test_staged_output_needs_a_private_root(tmp_path):
    root = tmp_path / "private"
    root.mkdir(mode=0o700)
    staged = root / "artifacts"
    staged.mkdir()
    staged.chmod(0o755)
    with pytest.raises(ValueError, match="owner-only"):
        rollout_driver.private_directory(staged)
    assert rollout_driver.private_directory(staged, allow_private_ancestor=True) == staged
    staged.chmod(0o775)
    with pytest.raises(ValueError, match="owner-only"):
        rollout_driver.private_directory(staged, allow_private_ancestor=True)


@pytest.mark.parametrize("name", ["artifacts", "model-calls"])
def test_slurm_driver_secures_only_its_staged_output(tmp_path, monkeypatch, name):
    mount = tmp_path / "non_agentic_if"
    staged = mount / name
    staged.mkdir(parents=True)
    mount.chmod(0o755)
    staged.chmod(0o755)
    monkeypatch.setenv("NEMO_GYM_BENCH_DIR", str(mount))
    rollout_driver.private_directory(staged, allow_private_ancestor=True)
    assert staged.stat().st_mode & 0o777 == 0o700
    assert mount.stat().st_mode & 0o777 == 0o755
    staged.chmod(0o775)
    with pytest.raises(ValueError, match="Unsafe staged"):
        rollout_driver.private_directory(staged, allow_private_ancestor=True)


def test_benchmark_preserves_literal_reasoning_in_assistant_history(tmp_path):
    config = yaml.safe_load((rollout_driver.ROOT / "config.yaml").read_text())
    policy = config["policy_model"]["responses_api_models"]["vllm_model"]
    policy.update(
        host="localhost",
        port=9000,
        name="policy_model",
        model="fixture",
        api_key="dummy",
        base_url="http://localhost:8000/v1",
        upstream_chat_capture_dir=tmp_path,
    )
    server = VLLMModel(config=VLLMModelConfig(**policy), server_client=MagicMock(spec=ServerClient))
    text = "<think>Fictional note.</think> North shore."
    history = [
        {"role": "assistant", "content": text},
        {"role": "assistant", "content": "Again."},
        {"role": "user", "name": "planner", "content": [{"type": "text", "text": "Continue."}]},
    ]
    request = {
        "messages": history,
        "seed": 17,
        "temperature": 0.7,
        "max_tokens": 32768,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    body = NeMoGymResponseCreateParamsNonStreaming.model_validate(response_params(request))
    chat = server._responses_to_chat_request(body)
    wire = server._preprocess_chat_completion_create_params(
        Request({"type": "http", "headers": []}), chat.model_dump(exclude_unset=True)
    )
    assert {key: wire[key] for key in request} == request
    assert "metadata" not in wire
    for names in ("bad JSON", "[]", '{"3":"unknown"}', '{"0":false}'):
        body.metadata["chat_message_names"] = names
        with pytest.raises(HTTPException) as exc:
            server._responses_to_chat_request(body)
        assert exc.value.status_code == 422
