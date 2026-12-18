# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import hashlib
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
from nemo_gym.trajectory import grading_result_binding
from nemo_gym.verification import JudgeError, exercise_verifier_fixture, judge_failsafe, load_verifier_fixture
from resources_servers.aci_bench.app import VERIFIER_FIXTURE, AciBenchVerifyRequest
from resources_servers.aci_bench.tests.fixture_support import JUDGE_NAMES, make_server
from resources_servers.aci_bench.verification import (
    CRITERIA,
    DIALOGUE_HEADING,
    JURY_PROMPT_TEMPLATE,
    new_rouge_scorer,
    parse_json_object,
    parse_ratings,
    rating_score,
    rouge_scores,
)


SERVER_DIR = Path(__file__).resolve().parents[1]
CALL_JUDGE = "resources_servers.aci_bench.app.call_judge"


def request(text="fixture correct", **fields):
    data = load_verifier_fixture(VERIFIER_FIXTURE.cases_path)[0].request | fields
    data["response"]["output"][0]["content"][0]["text"] = text
    return AciBenchVerifyRequest.model_validate(data)


def ratings(accuracy=5, completeness=5, clarity=5):
    scores = {"accuracy": accuracy, "completeness": completeness, "clarity": clarity}
    return json.dumps({criterion: {"score": score, "explanation": "ok"} for criterion, score in scores.items()})


def completion(text=None, completion_id="judge-123"):
    return NeMoGymChatCompletion.model_validate(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": 0,
            "model": "scripted",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": ratings() if text is None else text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        }
    )


def as_row(result):
    return result.model_dump() if hasattr(result, "model_dump") else json.loads(result.body)


async def test_onboarding_fixture():
    results = await exercise_verifier_fixture(VERIFIER_FIXTURE, reward_range=(0, 1), determinism="stochastic")
    assert [r.kind for r in results] == ["full_reward", "zero_reward", "malformed"]


async def test_jury_score_is_the_mean_of_all_nine_ratings():
    server = make_server()
    replies = [
        completion(ratings(5, 4, 5), "gpt-1"),
        completion(ratings(3, 3, 4), "llama-1"),
        completion(ratings(4, 4, 4), "claude-1"),
    ]
    with patch(CALL_JUDGE, AsyncMock(side_effect=replies)) as judge:
        result = await server.verify(request())
    assert judge.await_count == 3
    assert result.jury_score == pytest.approx(36 / 9)
    assert result.reward == pytest.approx((36 / 9 - 1) / 4)
    assert (result.jury_accuracy, result.jury_completeness, result.jury_clarity) == pytest.approx((4, 11 / 3, 13 / 3))
    assert result.judge_scores == pytest.approx(dict(zip(JUDGE_NAMES, (14 / 3, 10 / 3, 4))))
    assert [grade["judge"] for grade in result.grades] == list(JUDGE_NAMES)
    assert [grade["judgement_id"] for grade in result.grades] == ["gpt-1", "llama-1", "claude-1"]
    assert result.grades[0]["accuracy"] == {"score": 5, "explanation": "ok"}
    assert result.grades[0]["model"] == "scripted"
    assert result.grades[0]["usage"]["total_tokens"] == 14
    assert result.evaluation_completed and not result.mask_sample
    assert result.failure_kind is None


@pytest.mark.parametrize("score,reward", [(1, 0.0), (3, 0.5), (5, 1.0)])
async def test_reward_maps_the_one_to_five_scale_onto_zero_to_one(score, reward):
    """A note the jury rates lowest is a genuine zero: scored, unmasked and with no failure kind."""
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion(ratings(score, score, score)))):
        result = await server.verify(request())
    assert result.jury_score == score
    assert result.reward == pytest.approx(reward)
    assert result.evaluation_completed and not result.mask_sample
    assert result.failure_kind is None and len(result.grades) == 3


@pytest.mark.parametrize(
    "text",
    [
        "",
        " \n",
        "<think>only reasoning, no note</think>",
        "<thinking>only reasoning</thinking>  ",
        "<think>reasoning cut off before the note",
        "untagged reasoning</think>",
    ],
)
async def test_empty_answer_takes_the_lowest_rating_without_a_judge_call(text):
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())) as judge:
        result = await server.verify(request(text))
    assert judge.await_count == 0
    assert result.reward == 0
    assert result.jury_score == 1
    assert (result.jury_accuracy, result.jury_completeness, result.jury_clarity) == (1, 1, 1)
    assert result.judge_scores == {}
    assert result.grades == []
    assert (result.rouge_1, result.rouge_2, result.rouge_l) == (0, 0, 0)
    assert result.evaluation_completed and not result.mask_sample
    assert result.failure_kind == "aci_bench:empty_response"


@pytest.mark.parametrize(
    "text",
    [
        "<think>private reasoning</think>HISTORY OF PRESENT ILLNESS",
        "<thinking>private reasoning</thinking>HISTORY OF PRESENT ILLNESS",
        "private reasoning</think>HISTORY OF PRESENT ILLNESS",
        "<think>private reasoning</think><think>private reasoning again</think>HISTORY OF PRESENT ILLNESS",
        "HISTORY OF PRESENT ILLNESS<think>private reasoning, cut off",
    ],
)
async def test_reasoning_left_in_the_answer_is_not_sent_to_the_jury(text):
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())) as judge:
        result = await server.verify(request(text))
    prompt = judge.call_args.kwargs["json"].messages[0]["content"]
    assert "<response>\nHISTORY OF PRESENT ILLNESS\n</response>" in prompt
    assert "private reasoning" not in prompt
    assert result.answer_chars == len("HISTORY OF PRESENT ILLNESS")


def _with_output(output):
    data = request().model_dump()
    data["response"]["output"] = output
    return AciBenchVerifyRequest.model_validate(data)


def _message(content, role="assistant"):
    """An easy message for string content, and a full output message for a list of parts."""
    message = {"type": "message", "role": role, "content": content}
    return message if isinstance(content, str) else message | {"id": "fixture_message", "status": "completed"}


def _part(text):
    return {"type": "output_text", "text": text, "annotations": []}


@pytest.mark.parametrize(
    "output,answer",
    [
        ([_message("Easy message note")], "Easy message note"),
        (
            [_message("prompt echoed back", role="user"), _message([_part("Note after a prompt")])],
            "Note after a prompt",
        ),
        ([_message([_part("Earlier draft")]), _message([_part("Final note")])], "Final note"),
        ([_message([_part("Two "), _part("parts")])], "Two parts"),
        ([_message([_part("  exact whitespace \n")])], "  exact whitespace \n"),
        ([_message([{"type": "refusal", "refusal": "I cannot write this note."}])], "I cannot write this note."),
        (
            [_message([_part("Note. "), {"type": "refusal", "refusal": "Refused the rest."}])],
            "Note. Refused the rest.",
        ),
    ],
)
async def test_last_assistant_message_is_the_answer(output, answer):
    """Every supported message shape is read, and only the last assistant message is the note."""
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())) as judge:
        result = await server.verify(_with_output(output))
    assert judge.await_count == 3
    prompt = judge.call_args.kwargs["json"].messages[0]["content"]
    assert f"<response>\n{answer}\n</response>" in prompt
    assert result.answer_chars == len(answer)
    assert not result.mask_sample and result.failure_kind is None


@pytest.mark.parametrize(
    "output",
    [
        [],
        [_message("only a user message", role="user")],
        [_message([{"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "auto"}])],
    ],
)
async def test_response_without_assistant_text_is_an_empty_answer(output):
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())) as judge:
        result = await server.verify(_with_output(output))
    assert judge.await_count == 0
    assert result.jury_score == 1 and result.failure_kind == "aci_bench:empty_response"


@pytest.mark.parametrize("reason,truncated", [("max_output_tokens", True), ("content_filter", False), (None, False)])
async def test_cut_off_answer_is_rated_and_flagged(reason, truncated):
    body = request()
    if reason is not None:
        data = body.model_dump()
        data["response"]["status"] = "incomplete"
        data["response"]["incomplete_details"] = {"reason": reason}
        body = AciBenchVerifyRequest.model_validate(data)
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())) as judge:
        result = await server.verify(body)
    assert judge.await_count == 3
    assert result.answer_truncated is truncated
    assert result.jury_score == 5


async def test_jury_prompt_fills_the_reference_template_once():
    """Only the template's own markers are substituted: the dialogue, the answer and the reference note are data."""
    body = request(
        "Note quoting {GOLD_RESPONSE} and {QUESTION}",
        dialogue="[doctor] say {RESPONSE}",
        reference_note="Reference with {QUESTION}",
    )
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())) as judge:
        await server.verify(body)
    prompt = judge.call_args.kwargs["json"].messages[0]["content"]
    expected = (
        JURY_PROMPT_TEMPLATE.replace("{QUESTION}", "\0Q")
        .replace("{RESPONSE}", "\0R")
        .replace("{GOLD_RESPONSE}", "\0G")
        .replace("\0Q", DIALOGUE_HEADING + "[doctor] say {RESPONSE}")
        .replace("\0R", "Note quoting {GOLD_RESPONSE} and {QUESTION}")
        .replace("\0G", "Reference with {QUESTION}")
    )
    assert prompt == expected
    assert "<conversation>\nDoctor-patient dialogue:\n\n[doctor] say {RESPONSE}\n</conversation>" in prompt
    assert "<gold_response>\nReference with {QUESTION}\n</gold_response>" in prompt


def test_jury_prompt_file_is_the_reference_template():
    """The file is HELM's ACI-Bench annotator prompt at the revision in prompts/NOTICE, byte for byte."""
    content = (SERVER_DIR / "prompts" / "jury.txt").read_bytes()
    pinned = "15877ca0dfbd744aec29e6c8b0727ced14fa691c5dbfa7a61e1a466eb11bc36e"  # pragma: allowlist secret
    assert hashlib.sha256(content).hexdigest() == pinned
    assert JURY_PROMPT_TEMPLATE == content.decode("utf-8")
    assert [JURY_PROMPT_TEMPLATE.count(marker) for marker in ("{QUESTION}", "{RESPONSE}", "{GOLD_RESPONSE}")] == [
        1
    ] * 3
    for criterion in CRITERIA:
        assert f'"{criterion}": {{' in JURY_PROMPT_TEMPLATE


async def test_judges_are_asked_in_order_with_the_reference_sampling():
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())) as judge:
        await server.verify(request())
    assert [call.kwargs["server_name"] for call in judge.call_args_list] == list(JUDGE_NAMES)
    for call in judge.call_args_list:
        params = call.kwargs["json"]
        assert call.kwargs["url_path"] == "/v1/chat/completions"
        assert call.kwargs["response_model"] is NeMoGymChatCompletion
        assert (params.temperature, params.max_tokens) == (0.0, 4096)
        assert [message["role"] for message in params.messages] == ["user"]
    # The shared template in the config is copied for each call, not filled in place.
    assert server.config.judge_chat_completion_params.messages == []


async def test_a_single_judge_is_a_valid_jury():
    server = make_server(judges=[{"type": "responses_api_models", "name": "only_judge"}])
    with patch(CALL_JUDGE, AsyncMock(return_value=completion(ratings(4, 5, 3)))) as judge:
        result = await server.verify(request())
    assert judge.await_count == 1
    assert result.jury_score == 4
    assert result.judge_scores == {"only_judge": 4}


async def test_malformed_rating_is_asked_again_from_the_same_judge():
    server = make_server()
    replies = [
        completion("not JSON", "rejected"),
        completion(ratings(2, 2, 2), "accepted"),
        completion(),
        completion(),
    ]
    with patch(CALL_JUDGE, AsyncMock(side_effect=replies)) as judge:
        result = await server.verify(request())
    assert judge.await_count == 4
    assert [call.kwargs["server_name"] for call in judge.call_args_list][:2] == [JUDGE_NAMES[0]] * 2
    assert result.grades[0]["judgement_id"] == "accepted"
    assert result.judge_scores[JUDGE_NAMES[0]] == 2
    assert not result.mask_sample


@pytest.mark.parametrize(
    "text",
    [
        "not JSON",
        "[]",
        "{}",
        json.dumps({"accuracy": {"score": 5}, "completeness": {"score": 5}}),
        json.dumps({"accuracy": 5, "completeness": 5, "clarity": 5}),
        json.dumps({criterion: {"score": 5} for criterion in CRITERIA}),
        ratings(0, 5, 5),
        ratings(5, 6, 5),
        ratings(5, 5, 4.5),
        ratings(5, 5, "four"),
        ratings(True, 5, 5),
        ratings(None, 5, 5),
    ],
)
async def test_exhausted_parse_retries_are_masked(text):
    server = make_server(judge_max_attempts=2)
    with patch(CALL_JUDGE, AsyncMock(return_value=completion(text))) as judge:
        result = await judge_failsafe(server.verify)(request())
    row = as_row(result)
    assert judge.await_count == 2
    assert row["mask_sample"] is True
    assert row["evaluation_completed"] is False
    assert row["failure_kind"] == "judge_failed"
    assert row["_ng_failure_class"] == "judge_failed"
    assert "bounded retries" in row["failure_reason"]
    assert row["jury_score"] is None and row["grades"] == []


async def test_reply_without_choices_is_unusable():
    server = make_server(judge_max_attempts=1)
    empty = completion()
    empty.choices = []
    with patch(CALL_JUDGE, AsyncMock(return_value=empty)):
        row = as_row(await judge_failsafe(server.verify)(request()))
    assert row["mask_sample"] is True and row["failure_kind"] == "judge_failed"


@pytest.mark.parametrize("error", [JudgeError("endpoint unavailable"), TimeoutError("late")])
async def test_judge_failure_is_masked(error):
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(side_effect=error)):
        row = as_row(await judge_failsafe(server.verify)(request()))
    assert row["mask_sample"] and row["failure_kind"] == "judge_failed"
    assert row["failure_reason"]
    assert row["evaluation_completed"] is False
    assert row["reward"] == 0 and row["jury_score"] is None


async def test_one_unavailable_judge_masks_the_row_and_no_later_judge_is_asked():
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(side_effect=[completion(), JudgeError("second judge down")])) as judge:
        row = as_row(await judge_failsafe(server.verify)(request()))
    assert judge.await_count == 2
    assert row["mask_sample"] is True
    assert row["judge_scores"] == {} and row["grades"] == []


async def test_errors_that_are_not_judge_failures_propagate():
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(side_effect=RuntimeError("bug"))):
        with pytest.raises(RuntimeError, match="bug"):
            await server.verify(request())


@pytest.mark.parametrize("value,expected", [(4, 4), (4.0, 4), ("4", 4), (" 5 ", 5), (1, 1)])
def test_rating_forms_a_judge_may_write(value, expected):
    assert rating_score(value) == expected


@pytest.mark.parametrize("value", [0, 6, 4.5, "4.5", "four", "", True, None, [4], {"score": 4}])
def test_rating_forms_that_are_rejected(value):
    with pytest.raises(ValueError):
        rating_score(value)


@pytest.mark.parametrize(
    "text",
    [
        ratings(),
        f"```json\n{ratings()}\n```",
        f"```\n{ratings()}\n```",
        f"Here is my evaluation:\n{ratings()}\nThank you.",
        f"  {ratings()}  ",
    ],
)
def test_supported_json_wrappers(text):
    assert parse_ratings(text)["clarity"] == {"score": 5, "explanation": "ok"}


@pytest.mark.parametrize("wrapper", ["{}", "```json\n{}\n```", "Here is my evaluation:\n{}"])
def test_reply_one_closing_brace_short_is_read(wrapper):
    """A judge that closes its last rating and stops leaves the object unclosed; the ratings are all there."""
    unclosed = ratings(4, 3, 2)[:-1]
    assert unclosed.endswith('"explanation": "ok"}')
    parsed = parse_ratings(wrapper.replace("{}", unclosed))
    assert [parsed[criterion]["score"] for criterion in CRITERIA] == [4, 3, 2]


def test_reply_cut_off_inside_a_rating_is_rejected():
    with pytest.raises(ValueError):
        parse_ratings(ratings()[:-20])


@pytest.mark.parametrize("text", ["", "no braces", "{not json}", '"a string"', "[1, 2]"])
def test_invalid_json(text):
    with pytest.raises(ValueError):
        parse_json_object(text)


def test_rating_needs_a_score_and_an_explanation():
    complete = {criterion: {"score": 3, "explanation": "ok"} for criterion in CRITERIA}
    with pytest.raises(ValueError, match="accuracy"):
        parse_ratings(json.dumps(complete | {"accuracy": {"score": 3}}))
    with pytest.raises(ValueError, match="clarity"):
        parse_ratings(json.dumps(complete | {"clarity": {"explanation": "ok"}}))
    empty = parse_ratings(json.dumps({criterion: {"score": 3, "explanation": None} for criterion in CRITERIA}))
    assert empty == {criterion: {"score": 3, "explanation": ""} for criterion in CRITERIA}


async def test_rouge_is_reported_beside_the_jury_score():
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())):
        same = await server.verify(request("Synthetic reference note"))
        stemmed = await server.verify(request("  synthetic references noted  "))
        disjoint = await server.verify(request("unrelated words entirely"))
    assert (same.rouge_1, same.rouge_2, same.rouge_l) == (1, 1, 1)
    assert stemmed.rouge_1 == 1
    assert (disjoint.rouge_1, disjoint.rouge_2, disjoint.rouge_l) == (0, 0, 0)
    assert rouge_scores(new_rouge_scorer(), "the knee hurts", "the right knee hurts")["rouge_2"] == pytest.approx(0.4)


def test_metrics_add_each_judge_and_the_empty_share_and_leave_masked_rows_out():
    server = make_server()
    rated = {"jury_score": 4.0, "judge_scores": {"a": 5.0, "b": 3.0}}
    half_rated = {"jury_score": 2.0, "judge_scores": {"a": 2.0}}
    empty = {"jury_score": 1.0, "judge_scores": {}, "failure_kind": "aci_bench:empty_response"}
    masked = {"jury_score": None, "judge_scores": {}, "mask_sample": True, "failure_kind": "judge_failed"}
    rows = [[rated, masked], [empty], [half_rated]]
    metrics = server.compute_metrics(rows)
    assert metrics == pytest.approx({"jury_score/a": 3.5, "jury_score/b": 3.0, "empty_answer_rate": 1 / 3})
    assert server.compute_repeat_metrics(rows) == metrics
    assert server.compute_metrics([]) == {}
    assert server.compute_metrics([[masked]]) == {}
    assert server.compute_metrics([[{"jury_score": 4.0}]]) == {"empty_answer_rate": 0.0}


def test_key_metrics_are_the_mean_jury_score_and_its_criteria():
    server = make_server()
    means = {
        "mean/jury_score": 4.2,
        "mean/jury_accuracy": 4.4,
        "mean/jury_completeness": 3.9,
        "mean/jury_clarity": 4.3,
    }
    assert server.get_key_metrics(means | {"mean/reward": 0.8, "mean/rouge_l": 0.3, "empty_answer_rate": 0.0}) == means
    assert server.get_key_metrics({"mean/reward": 0.5}) == {}


@pytest.mark.parametrize(
    "overrides",
    [
        {"judges": []},
        {"judges": [{"type": "responses_api_models", "name": "same"}] * 2},
        {"judge_max_attempts": 0},
        {"judge_endpoint_max_concurrency": 0},
        {"judge_timeout_seconds": 0},
        {"judge_timeout_seconds": float("inf")},
    ],
)
def test_invalid_config_fails_before_startup(overrides):
    with pytest.raises(ValidationError):
        make_server(**overrides)


@pytest.mark.parametrize("field", ["encounter_id", "dialogue", "reference_note"])
@pytest.mark.parametrize("value", ["", None])
def test_task_fields_are_required_before_a_judge_call(field, value):
    data = load_verifier_fixture(VERIFIER_FIXTURE.cases_path)[0].request
    with pytest.raises(ValidationError, match=field):
        AciBenchVerifyRequest.model_validate(data | {field: value})


async def test_reverify_clears_previous_failure_fields_and_replaces_scores():
    data = request().model_dump() | {
        "reward": 0.0,
        "jury_score": None,
        "evaluation_completed": False,
        "mask_sample": True,
        "failure_kind": "judge_failed",
        "failure_reason": "old",
        "_ng_failure_class": "judge_failed",
        "_ng_failure_judge_error": "old",
    }
    server = make_server()
    with patch(CALL_JUDGE, AsyncMock(return_value=completion())):
        result = await server.verify(AciBenchVerifyRequest.model_validate(data))
    assert result.reward == 1 and result.jury_score == 5
    assert result.evaluation_completed and not result.mask_sample
    assert result.failure_kind is None and result.failure_reason is None
    assert "_ng_failure_class" not in result.model_dump()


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


def _judge_payload(text: str, completion_id: str) -> dict:
    return completion(text, completion_id).model_dump(mode="json")


async def _verify_route(server, body):
    server.server_client.global_config_dict = {"observability_enabled": True}
    transport = ASGITransport(app=server.setup_webserver())
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/ng-rollout/aci-bench-test/verify", json=body.model_dump(mode="json"))
    assert response.status_code == 200
    return response.json()


async def test_route_records_one_bound_grading_with_every_judge_reply():
    server = make_server()
    payloads = [_judge_payload(ratings(5, 4, 3), f"judge-{index}") for index in (1, 2, 3)]
    server.server_client.post = AsyncMock(side_effect=[_judge_http_reply(payload) for payload in payloads])
    body = request()
    row = await _verify_route(server, body)
    assert row["jury_score"] == 4
    assert row["reward"] == pytest.approx(0.75)
    assert row["response"] == body.response.model_dump(mode="json")
    [invocation] = row["ng_verifier_invocations"]
    [operation] = invocation["grading_operations"]
    assert operation["kind"] == "llm_judge"
    assert operation["outcome"] == "completed"
    assert operation["result_binding_sha256"] == grading_result_binding(row)
    assert [item["response_id"] for item in operation["dependencies"]] == ["judge-1", "judge-2", "judge-3"]
    assert [grade["judgement_id"] for grade in row["grades"]] == ["judge-1", "judge-2", "judge-3"]


@pytest.mark.parametrize("change", ["response", "reward"])
async def test_route_grading_binds_the_response_and_the_score(change):
    """The recorded grading is tied to the graded answer and its reward: a row changed afterwards no longer matches."""
    server = make_server()
    payloads = [_judge_payload(ratings(5, 4, 3), f"judge-{index}") for index in (1, 2, 3)]
    server.server_client.post = AsyncMock(side_effect=[_judge_http_reply(payload) for payload in payloads])
    row = await _verify_route(server, request())
    [operation] = row["ng_verifier_invocations"][0]["grading_operations"]
    assert operation["result_binding_sha256"] == grading_result_binding(row)
    if change == "response":
        row["response"]["output"][0]["content"][0]["text"] = "another note"
    else:
        row["reward"] = 1.0
    assert operation["result_binding_sha256"] != grading_result_binding(row)


async def test_route_malformed_reply_then_valid_records_completed_grade():
    server = make_server()
    payloads = [
        _judge_payload("not JSON", "rejected"),
        _judge_payload(ratings(), "accepted-1"),
        _judge_payload(ratings(), "accepted-2"),
        _judge_payload(ratings(), "accepted-3"),
    ]
    server.server_client.post = AsyncMock(side_effect=[_judge_http_reply(payload) for payload in payloads])
    row = await _verify_route(server, request())
    assert row["jury_score"] == 5
    [operation] = row["ng_verifier_invocations"][0]["grading_operations"]
    assert operation["outcome"] == "completed"
    assert operation["result_binding_sha256"] == grading_result_binding(row)
    assert [item["response_id"] for item in operation["dependencies"]] == [
        "rejected",
        "accepted-1",
        "accepted-2",
        "accepted-3",
    ]
    assert row["grades"][0]["judgement_id"] == "accepted-1"


async def test_route_empty_answer_is_an_unmasked_lowest_score_with_a_bound_record():
    """No judge is asked, so the shared verifier record, not a judge grading, binds the score to the response."""
    server = make_server()
    server.server_client.post = AsyncMock()
    row = await _verify_route(server, request(" "))
    assert server.server_client.post.await_count == 0
    assert row["jury_score"] == 1 and row["reward"] == 0
    assert row["mask_sample"] is False
    assert row["failure_kind"] == "aci_bench:empty_response"
    [invocation] = row["ng_verifier_invocations"]
    assert not invocation.get("grading_operations")
    assert invocation["grading_record"]["score"] == 0
    assert invocation["grading_record"]["result_binding_sha256"] == grading_result_binding(row)


@pytest.mark.parametrize("status,attempts", [(401, 1), (503, 3)])
async def test_route_typed_judge_failures_keep_completion_and_http_cause(status, attempts):
    server = make_server()
    server.server_client.post = AsyncMock(side_effect=[_judge_http_reply(status=status) for _ in range(attempts)])
    with patch("nemo_gym.verification.judge._judge_retry_wait_s", return_value=0):
        body = request()
        row = await _verify_route(server, body)
    assert server.server_client.post.await_count == attempts
    assert row["evaluation_completed"] is False
    assert row["mask_sample"] is True
    assert row["response"] == body.response.model_dump(mode="json")
    report = FailureReportRow.report(row)
    selected = report.events[report.failure_id]
    assert selected.failure_kind == "judge_failed"
    assert selected.http_status == status
    [operation] = row["ng_verifier_invocations"][0]["grading_operations"]
    assert operation["outcome"] == "failed"


@pytest.mark.parametrize("failure", ["malformed_replies", "local_timeout"])
async def test_route_parser_and_timeout_failures_have_a_canonical_failure_id(failure):
    """Judge-only recovery admits a saved failure by the failure ID of its selected event, so a masked parser or local
    timeout failure needs a resources-server `judge_failed` event, as the HTTP failures have."""
    if failure == "local_timeout":
        server = make_server(judge_timeout_seconds=0.01)

        async def late(*args, **kwargs):
            await asyncio.sleep(1)

        server.server_client.post = AsyncMock(side_effect=late)
    else:
        server = make_server()
        replies = [_judge_payload("not JSON", f"bad-{index}") for index in range(3)]
        server.server_client.post = AsyncMock(side_effect=[_judge_http_reply(payload) for payload in replies])
    body = request()
    row = await _verify_route(server, body)
    assert row["evaluation_completed"] is False
    assert row["mask_sample"] is True
    assert row["response"] == body.response.model_dump(mode="json")
    report = FailureReportRow.report(row)
    assert report.failure_id is not None
    selected = report.events[report.failure_id]
    assert selected.failure_kind == "judge_failed"
    assert selected.boundary == FailureBoundary.RESOURCES_SERVER


def test_shipped_config_declares_the_reference_jury_settings():
    config = yaml.safe_load((SERVER_DIR / "configs" / "aci_bench.yaml").read_text())
    settings = config["aci_bench_resources_server"]["resources_servers"]["aci_bench"]
    assert [judge["name"] for judge in settings["judges"]] == list(JUDGE_NAMES)
    assert settings["judge_chat_completion_params"] == {"messages": [], "temperature": 0.0, "max_tokens": 4096}
    make_server(
        **{key: settings[key] for key in ("judges", "judge_chat_completion_params", "judge_max_attempts")},
        judge_timeout_seconds=settings["judge_timeout_seconds"],
        judge_endpoint_max_concurrency=settings["judge_endpoint_max_concurrency"],
    )


def test_example_rows_are_valid_tasks_with_the_benchmark_prompt():
    prompt = yaml.safe_load((SERVER_DIR.parents[1] / "benchmarks" / "aci_bench" / "prompt.yaml").read_text())["user"]
    rows = [json.loads(line) for line in (SERVER_DIR / "data" / "example.jsonl").read_text().splitlines()]
    assert len(rows) == 5
    fixture_request = load_verifier_fixture(VERIFIER_FIXTURE.cases_path)[0].request
    for row in rows:
        AciBenchVerifyRequest.model_validate(fixture_request | row)
        assert row["responses_create_params"]["input"] == [{"role": "user", "content": prompt.format_map(row)}]
        assert row["dialogue"] in row["responses_create_params"]["input"][0]["content"]
        assert row["reference_note"] not in row["responses_create_params"]["input"][0]["content"]
    assert len({row["encounter_id"] for row in rows}) == 5


@pytest.mark.parametrize("worker", [False, True])
def test_worker_entrypoint_exports_app_only_for_workers(worker):
    root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["NEMO_GYM_EXTRA_ROOTS"] = str(root)
    env["IS_NEMO_GYM_FASTAPI_ENTRYPOINT"] = "resources_servers/aci_bench/app.py"
    env["NEMO_GYM_FASTAPI_NUM_WORKERS"] = "2"
    if worker:
        env["IS_NEMO_GYM_FASTAPI_WORKER"] = "1"
    else:
        env.pop("IS_NEMO_GYM_FASTAPI_WORKER", None)
    code = """
from nemo_gym.server_runtime import SimpleResourcesServer
SimpleResourcesServer.run_webserver = classmethod(lambda cls: 'worker-app')
import resources_servers.aci_bench.app as module
assert getattr(module, 'app', None) == ('worker-app' if WORKER else None)
""".replace("WORKER", str(worker))
    result = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
