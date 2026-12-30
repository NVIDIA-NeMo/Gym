# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from nemo_gym.core import FailureBoundary, FailureReportRow, NeMoGymChatCompletion
from nemo_gym.data import apply_prompt_to_row, load_prompt_config
from nemo_gym.trajectory import grading_result_binding
from nemo_gym.verification import JudgeError, exercise_verifier_fixture, judge_failsafe, load_verifier_fixture
from resources_servers.synthetic_hospital_summarization_v2.app import (
    VERIFIER_FIXTURE,
    SyntheticHospitalSummarizationV2VerifyRequest,
)
from resources_servers.synthetic_hospital_summarization_v2.tests.fixture_support import (
    JUDGE_NAME,
    fixture_server,
    make_server,
)
from resources_servers.synthetic_hospital_summarization_v2.verification import (
    EMPTY_ANSWER,
    MISSING,
    NOT_DOCUMENTED,
    OPPOSITE_POLARITY,
    SUPPORTED,
)


SERVER_DIR = Path(__file__).resolve().parents[1]
ROOT = SERVER_DIR.parents[1]
CALL_JUDGE = "resources_servers.synthetic_hospital_summarization_v2.app.call_judge"
FULL_SUMMARY = (
    "A 52-year-old man presented with polyuria and an elevated hemoglobin A1c of 8.4%. "
    "Hypertension persisted at both visits, and albuminuria was found at follow-up."
)


def request(text=None, **fields):
    data = copy.deepcopy(load_verifier_fixture(VERIFIER_FIXTURE.cases_path)[0].request) | fields
    if text is not None:
        data["response"]["output"][0]["content"][0]["text"] = text
    return SyntheticHospitalSummarizationV2VerifyRequest.model_validate(data)


def labels_json(labels):
    return json.dumps({"items": [{"i": idx, "label": label} for idx, label in enumerate(labels, 1)]})


def completion(text=None, completion_id="judge-123"):
    default = labels_json([SUPPORTED, SUPPORTED, SUPPORTED, SUPPORTED])
    return NeMoGymChatCompletion.model_validate(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": 0,
            "model": "openai/gpt-6.2-sol",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": default if text is None else text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
        }
    )


def as_row(result):
    return result.model_dump() if hasattr(result, "model_dump") else json.loads(result.body)


async def test_onboarding_fixture():
    results = await exercise_verifier_fixture(VERIFIER_FIXTURE, reward_range=(0, 1), determinism="stochastic")
    assert [r.kind for r in results] == ["full_reward", "zero_reward", "malformed"]


async def test_four_way_labels_score_supported_fraction_and_record_rates():
    server = make_server()
    reply = completion(labels_json([SUPPORTED, OPPOSITE_POLARITY, NOT_DOCUMENTED, MISSING]), "judge-4way")
    with patch(CALL_JUDGE, AsyncMock(return_value=reply)) as judge:
        result = await server.verify(request(json.dumps({"summary": FULL_SUMMARY})))
    assert judge.await_count == 1
    assert judge.call_args.kwargs["server_name"] == JUDGE_NAME
    assert judge.call_args.kwargs["timeout"].total == 300
    assert result.reward == pytest.approx(0.25)
    assert result.semantic_recall == pytest.approx(0.25)
    assert result.supported_rate == pytest.approx(0.25)
    assert result.opposite_polarity_rate == pytest.approx(0.25)
    assert result.not_documented_rate == pytest.approx(0.25)
    assert result.missing_rate == pytest.approx(0.25)
    assert result.omission_rate == pytest.approx(0.75)
    assert result.findings_supported == 1
    assert result.findings_opposite_polarity == 1
    assert result.findings_not_documented == 1
    assert result.findings_missing == 1
    assert result.findings_total == 4
    assert result.judge_model == "openai/gpt-6.2-sol"
    assert result.judgement_id == "judge-4way"
    assert result.judge_usage["total_tokens"] == 155
    assert result.cap_exceeded is False
    assert result.evaluation_completed and not result.mask_sample and result.failure_kind is None


async def test_sentence_and_word_caps_truncate_text_sent_to_judge():
    server = make_server(max_sentences=2, max_words=12)
    verbose = (
        "Sentence one has polyuria. Sentence two notes elevated A1c. "
        "Sentence three adds albuminuria beyond the sentence cap."
    )
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())) as judge:
        result = await server.verify(request(json.dumps({"summary": verbose})))
    prompt = judge.call_args.kwargs["json"].messages[0]["content"]
    assert "Sentence one" in prompt
    assert "albuminuria beyond the sentence cap" not in prompt
    assert result.summary_sentences == 3
    assert result.capped_sentences <= 2
    assert result.capped_words <= 12
    assert result.sentence_cap_exceeded is True
    assert result.word_cap_exceeded is True
    assert result.cap_exceeded is True


async def test_plain_text_fallback_and_reasoning_stripping():
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())) as judge:
        result = await server.verify(request(f"<think>hidden thoughts</think>{FULL_SUMMARY}"))
    prompt = judge.call_args.kwargs["json"].messages[0]["content"]
    assert "hidden thoughts" not in prompt
    assert FULL_SUMMARY in prompt
    assert result.summary == FULL_SUMMARY


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \n",
        "<think>only reasoning</think>",
        "<think>truncated reasoning",
        '{"summary": "   "}',
        '{"summary": [], "notes": "polyuria and albuminuria"}',
        '{"summary": [" ", "\\n"], "notes": "polyuria and albuminuria"}',
        '{"summary": null, "notes": "polyuria and albuminuria"}',
        '{"summary": {}, "notes": "polyuria and albuminuria"}',
    ],
)
async def test_empty_summary_scores_zero_without_calling_judge(text):
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())) as judge:
        result = await server.verify(request(text))
    assert judge.await_count == 0
    assert result.reward == 0.0
    assert result.semantic_recall == 0.0
    assert result.supported_rate == 0.0
    assert result.missing_rate == 1.0
    assert result.findings_missing == 4
    assert result.summary_words == 0
    assert result.cap_exceeded is False
    assert result.evaluation_completed and not result.mask_sample
    assert result.failure_kind == EMPTY_ANSWER


@pytest.mark.parametrize("reason,truncated", [("max_output_tokens", True), ("content_filter", False), (None, False)])
async def test_cut_off_answer_is_flagged(reason, truncated):
    body = request(json.dumps({"summary": FULL_SUMMARY}))
    if reason is not None:
        data = body.model_dump()
        data["response"]["status"] = "incomplete"
        data["response"]["incomplete_details"] = {"reason": reason}
        body = SyntheticHospitalSummarizationV2VerifyRequest.model_validate(data)
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())):
        result = await server.verify(body)
    assert result.answer_truncated is truncated


async def test_malformed_judge_reply_retries_then_succeeds():
    server = make_server(judge_max_attempts=3)
    replies = [completion("not JSON", "bad-1"), completion(labels_json([SUPPORTED] * 4), "ok-2")]
    with patch(CALL_JUDGE, AsyncMock(side_effect=replies)) as judge:
        result = await server.verify(request(json.dumps({"summary": FULL_SUMMARY})))
    assert judge.await_count == 2
    assert result.reward == 1.0 and result.judgement_id == "ok-2" and not result.mask_sample


@pytest.mark.parametrize("error", [JudgeError("unavailable"), TimeoutError("late")])
async def test_judge_failure_masks_row(error):
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(side_effect=error)):
        row = as_row(await judge_failsafe(server.verify)(request(json.dumps({"summary": FULL_SUMMARY}))))
    assert row["mask_sample"] is True
    assert row["evaluation_completed"] is False
    assert row["failure_kind"] == "judge_failed"
    assert row["semantic_recall"] is None and row["reward"] == 0.0


async def test_non_judge_errors_propagate():
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(side_effect=RuntimeError("unexpected"))):
        with pytest.raises(RuntimeError, match="unexpected"):
            await server.verify(request(json.dumps({"summary": FULL_SUMMARY})))


async def test_reverify_clears_previous_failure_fields():
    data = request(json.dumps({"summary": FULL_SUMMARY})).model_dump() | {
        "reward": 0.0,
        "semantic_recall": None,
        "evaluation_completed": False,
        "mask_sample": True,
        "failure_kind": "judge_failed",
        "failure_reason": "old",
        "_ng_failure_class": "judge_failed",
        "_ng_failure_judge_error": "old",
        "_ng_failure_id": "stale-id",
        "_ng_failure_events": {"stale-id": {"failure_kind": "judge_failed"}},
    }
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())):
        result = await server.verify(SyntheticHospitalSummarizationV2VerifyRequest.model_validate(data))
    dumped = result.model_dump()
    assert result.reward == 1.0 and result.evaluation_completed and not result.mask_sample
    assert result.failure_kind is None
    for stale_key in ("_ng_failure_class", "_ng_failure_judge_error", "_ng_failure_id", "_ng_failure_events"):
        assert stale_key not in dumped


def _judge_http_reply(payload: dict | None = None, *, status: int = 200):
    from aiohttp import ClientResponseError, RequestInfo
    from multidict import CIMultiDict, CIMultiDictProxy
    from yarl import URL

    body = json.dumps(payload or {"error": "judge unavailable"}).encode()
    reply = MagicMock(ok=status < 400, status=status)
    reply.read = AsyncMock(return_value=body)
    reply.content.read = AsyncMock(return_value=body)
    url = URL("http://judge.example.invalid/v1/chat/completions")
    info = RequestInfo(url=url, method="POST", headers=CIMultiDictProxy(CIMultiDict()), real_url=url)
    reply.raise_for_status = MagicMock(side_effect=ClientResponseError(info, (), status=status, message="judge error"))
    return reply


async def _verify_route(server, body):
    server.server_client.global_config_dict = {"observability_enabled": True}
    transport = ASGITransport(app=server.setup_webserver())
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/ng-rollout/shs-v2-test/verify", json=body.model_dump(mode="json"))
    assert response.status_code == 200
    return response.json()


async def test_route_records_bound_llm_judge_grading():
    server = make_server()
    payload = completion(labels_json([SUPPORTED, SUPPORTED, MISSING, OPPOSITE_POLARITY]), "judge-route-1").model_dump(
        mode="json"
    )
    server.server_client.post = AsyncMock(return_value=_judge_http_reply(payload))
    row = await _verify_route(server, request(json.dumps({"summary": FULL_SUMMARY})))
    assert row["reward"] == pytest.approx(0.5)
    [invocation] = row["ng_verifier_invocations"]
    [operation] = invocation["grading_operations"]
    assert operation["kind"] == "llm_judge" and operation["outcome"] == "completed"
    assert operation["result_binding_sha256"] == grading_result_binding(row)
    assert [item["response_id"] for item in operation["dependencies"]] == ["judge-route-1"]


@pytest.mark.parametrize(
    "text",
    [
        " ",
        '{"summary": [], "notes": "polyuria and albuminuria"}',
        '{"summary": [" ", "\\n"], "notes": "polyuria and albuminuria"}',
        '{"summary": null, "notes": "polyuria and albuminuria"}',
        '{"summary": {}, "notes": "polyuria and albuminuria"}',
        '```json {"summary": null, "notes": "polyuria and albuminuria"}```',
    ],
)
async def test_route_empty_answer_has_bound_record_without_judge_call(text):
    server = fixture_server()
    row = await _verify_route(server, request(text))
    assert server.server_client.post.await_count == 0
    assert row["reward"] == 0.0 and row["failure_kind"] == EMPTY_ANSWER and row["mask_sample"] is False
    [invocation] = row["ng_verifier_invocations"]
    assert not invocation.get("grading_operations")
    assert invocation["grading_record"]["result_binding_sha256"] == grading_result_binding(row)


@pytest.mark.parametrize(
    "summary_text,marker_11,marker_12",
    [
        (
            " ".join(f"\u201cSentence {i} notes finding {i}.\u201d" for i in range(1, 13)),
            "Sentence 11",
            "Sentence 12",
        ),
        (
            " ".join(f'("Sentence {i} notes finding {i}.")' for i in range(1, 13)),
            "Sentence 11",
            "Sentence 12",
        ),
        (
            "".join(f"第{i}句记录{i}{['。', '！', '？'][i % 3]}" for i in range(1, 13)),
            "第11句",
            "第12句",
        ),
    ],
)
async def test_route_sentence_cap_handles_unicode_and_nested_closing_punctuation(summary_text, marker_11, marker_12):
    server = make_server()
    payload = completion(labels_json([SUPPORTED] * 4), "judge-cap-unicode").model_dump(mode="json")
    server.server_client.post = AsyncMock(return_value=_judge_http_reply(payload))
    row = await _verify_route(server, request(json.dumps({"summary": summary_text})))
    assert server.server_client.post.await_count == 1
    prompt = server.server_client.post.call_args.kwargs["json"].messages[0]["content"]
    assert row["summary_sentences"] == 12
    assert row["capped_sentences"] == 10
    assert row["sentence_cap_exceeded"] is True
    assert row["cap_exceeded"] is True
    assert marker_11 not in prompt
    assert marker_12 not in prompt


@pytest.mark.parametrize("failure", ["malformed_replies", "local_timeout", "http_401"])
async def test_route_judge_failures_carry_canonical_failure_id(failure):
    if failure == "local_timeout":
        server = make_server(judge_timeout_seconds=0.01)

        async def late(*args, **kwargs):
            await asyncio.sleep(1)

        server.server_client.post = AsyncMock(side_effect=late)
    elif failure == "http_401":
        server = make_server()
        server.server_client.post = AsyncMock(return_value=_judge_http_reply(status=401))
    else:
        server = make_server(judge_max_attempts=2)
        replies = [completion("bad", f"bad-{i}").model_dump(mode="json") for i in range(2)]
        server.server_client.post = AsyncMock(side_effect=[_judge_http_reply(p) for p in replies])
    row = await _verify_route(server, request(json.dumps({"summary": FULL_SUMMARY})))
    assert row["evaluation_completed"] is False and row["mask_sample"] is True
    report = FailureReportRow.report(row)
    assert report.failure_id is not None
    selected = report.events[report.failure_id]
    assert selected.failure_kind == "judge_failed"
    assert selected.boundary == FailureBoundary.RESOURCES_SERVER


async def test_route_aggregate_metrics_excludes_masked_judge_failure_from_means():
    server = make_server()
    ok_payload = completion(labels_json([SUPPORTED] * 4), "judge-ok").model_dump(mode="json")
    server.server_client.post = AsyncMock(side_effect=[_judge_http_reply(ok_payload), _judge_http_reply(status=401)])
    valid_row = await _verify_route(server, request(json.dumps({"summary": FULL_SUMMARY})))
    empty_row = await _verify_route(server, request('{"summary": [], "notes": "polyuria and albuminuria"}'))
    failed_row = await _verify_route(server, request(json.dumps({"summary": FULL_SUMMARY})))
    for task_index, row in enumerate((valid_row, empty_row, failed_row)):
        row["_ng_task_index"] = task_index
        row["_ng_rollout_index"] = 0

    transport = ASGITransport(app=server.setup_webserver())
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/aggregate_metrics", json={"verify_responses": [valid_row, empty_row, failed_row]}
        )
    assert response.status_code == 200
    agg = response.json()
    agent_metrics = agg["agent_metrics"]
    assert agent_metrics["coverage/masked_rollouts"] == 1
    assert agent_metrics["coverage/measured_rollouts"] == 2
    assert agent_metrics["coverage/measured_tasks"] == 2
    assert agent_metrics["coverage/fully_masked_tasks"] == 1
    assert agent_metrics["empty_answer_rate"] == pytest.approx(0.5)
    assert "judge_failed_rate" not in agent_metrics
    assert agent_metrics["mean/semantic_recall"] == pytest.approx(0.5)
    assert agg["key_metrics"]["coverage/masked_rollouts"] == 1


def test_server_metrics_and_invalid_config():
    server = make_server()
    tasks = [
        [{"failure_kind": None, "mask_sample": False}],
        [{"failure_kind": EMPTY_ANSWER, "mask_sample": False}],
        [{"failure_kind": "judge_failed", "mask_sample": True}],
    ]
    assert server.compute_metrics(tasks) == pytest.approx({"empty_answer_rate": 0.5})
    assert server.compute_repeat_metrics(tasks) == pytest.approx({"empty_answer_rate": 0.5})
    assert "judge_failed_rate" not in server.compute_metrics(tasks)
    assert server.get_key_metrics({"mean/semantic_recall": 0.75, "mean/cap_exceeded": 0.1}) == {
        "mean/semantic_recall": 0.75,
        "mean/cap_exceeded": 0.1,
    }
    for bad in ({"max_sentences": 0}, {"max_words": 0}, {"judge_max_attempts": 0}, {"judge_timeout_seconds": 0}):
        with pytest.raises(ValidationError):
            make_server(**bad)


def test_shipped_configs_and_unhinted_examples():
    benchmark = ROOT / "benchmarks" / "synthetic_hospital_summarization_v2"
    config = yaml.safe_load((benchmark / "config.yaml").read_text(encoding="utf-8"))
    assert config["responses_create_params"] == {"temperature": 0.0, "max_output_tokens": 16384}
    manifest = yaml.safe_load((benchmark / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["primary_metric"] == "mean/semantic_recall" and manifest["canonical_split"] == "public"
    server_cfg = yaml.safe_load(
        (SERVER_DIR / "configs" / "synthetic_hospital_summarization_v2.yaml").read_text(encoding="utf-8")
    )
    settings = server_cfg["synthetic_hospital_summarization_v2_resources_server"]["resources_servers"][
        "synthetic_hospital_summarization_v2"
    ]
    assert settings["verified"] is False
    assert settings["max_sentences"] == 10 and settings["max_words"] == 250
    assert settings["judge"]["name"] == JUDGE_NAME

    prompt_config = load_prompt_config(str(benchmark / "prompt.yaml"))
    rows = [
        json.loads(line) for line in (SERVER_DIR / "data" / "example.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 5 and len({row["gt_id"] for row in rows}) == 5
    for row in rows:
        assert "key_findings_hint" not in row and "structured_hints" not in row
        task = {key: value for key, value in row.items() if key != "responses_create_params"}
        assert apply_prompt_to_row(task, prompt_config)["responses_create_params"] == row["responses_create_params"]
        user_msg = row["responses_create_params"]["input"][1]["content"]
        assert user_msg.startswith("CLINICAL QUESTION: ")
        assert "clinically key for this patient" not in user_msg
        assert row["reference_summary"] not in user_msg


@pytest.mark.parametrize("worker", [False, True])
def test_worker_entrypoint_exports_app_only_for_workers(worker):
    env = os.environ.copy()
    env["NEMO_GYM_EXTRA_ROOTS"] = str(ROOT)
    env["IS_NEMO_GYM_FASTAPI_ENTRYPOINT"] = "resources_servers/synthetic_hospital_summarization_v2/app.py"
    env["NEMO_GYM_FASTAPI_NUM_WORKERS"] = "2"
    if worker:
        env["IS_NEMO_GYM_FASTAPI_WORKER"] = "1"
    else:
        env.pop("IS_NEMO_GYM_FASTAPI_WORKER", None)
    code = """
from nemo_gym.server_runtime import SimpleResourcesServer
SimpleResourcesServer.run_webserver = classmethod(lambda cls: 'worker-app')
import resources_servers.synthetic_hospital_summarization_v2.app as module
assert getattr(module, 'app', None) == ('worker-app' if WORKER else None)
""".replace("WORKER", str(worker))
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
