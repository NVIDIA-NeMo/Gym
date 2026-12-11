# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from app import VERIFIER_FIXTURE, MathCorrectnessLLMJudgeVerifyRequest
from pydantic import ValidationError

from nemo_gym.core import JUDGE_UNPARSEABLE, NeMoGymResponse
from nemo_gym.data.task_data import load_task_data_schema
from nemo_gym.verification import exercise_verifier_fixture, judge_failsafe


def _request(*output: dict) -> MathCorrectnessLLMJudgeVerifyRequest:
    path = Path(__file__).with_name("verifier_cases.jsonl")
    with path.open() as cases:
        body = json.loads(next(cases))["request"]
    if output:
        body["response"]["output"] = list(output)
    return MathCorrectnessLLMJudgeVerifyRequest.model_validate(body)


def _message(text: str, *, phase: str | None = None) -> dict:
    return {
        "id": "message",
        "type": "message",
        "phase": phase,
        "content": [{"type": "output_text", "text": text}],
    }


def _judge_reply(text: str, *, status: str = "completed") -> MagicMock:
    reply = _request(_message(text)).response.model_copy(update={"id": "judge-reply", "status": status})
    return MagicMock(read=AsyncMock(return_value=reply.model_dump_json().encode()))


@pytest.mark.parametrize("field", ["question", "expected_answer"])
def test_task_schema_and_verifier_require_grading_fields(field: str) -> None:
    schema = load_task_data_schema(Path(__file__).resolve().parents[1])
    assert schema is not None
    row = _request().model_dump()
    del row[field]
    for validate in (schema.validate_python, MathCorrectnessLLMJudgeVerifyRequest.model_validate):
        with pytest.raises(ValidationError) as error:
            validate(row)
        assert [(item["loc"], item["type"]) for item in error.value.errors()] == [((field,), "missing")]


@pytest.mark.parametrize("phase", [None, "final_answer"])
@pytest.mark.parametrize(
    "answer",
    [
        r"Let $a=5$. The answer is \boxed{a}.",
        "Let a be 5. The answer is a.",
        "The literal tag `<thought>` is irrelevant. The answer is 5.",
    ],
)
async def test_grade_sends_only_the_complete_final_reply(phase: str | None, answer: str) -> None:
    server = VERIFIER_FIXTURE.server_factory()
    server.server_client.post = AsyncMock(return_value=_judge_reply("<points>1</points>"))
    output = [
        _message("Earlier guess or commentary."),
        {"type": "function_call", "call_id": "call", "name": "compute", "arguments": "{}"},
        _message(f"<think>Hidden reasoning.</think>{answer}", phase=phase),
    ]
    if phase is not None:
        output.append(_message("Later commentary.", phase="commentary"))
    output.append({"type": "message", "role": "user", "content": "Replayed user message."})

    result = await server.verify(_request(*output))

    server.server_client.post.assert_awaited_once()
    params = server.server_client.post.await_args.kwargs["json"]
    (message,) = params.input
    assert message.role == "user"
    assert message.content.endswith(f"## Model response\n{answer}\n")
    assert "Earlier guess" not in message.content
    assert "Hidden reasoning" not in message.content
    assert result.reward == 1.0
    assert isinstance(result.judge_response, NeMoGymResponse)


@pytest.mark.parametrize(
    ("invalid", "status"),
    [
        ("<points>1</points><points>1</points>", "completed"),
        ("<points>2</points>", "completed"),
        ("<points>1.0</points>", "completed"),
        ("Reasoning: <thought><points>1</points>", "completed"),
        ("<points>1</points>", "incomplete"),
    ],
)
async def test_invalid_verdict_is_retried(invalid: str, status: str) -> None:
    server = VERIFIER_FIXTURE.server_factory()
    server.server_client.post = AsyncMock(
        side_effect=[_judge_reply(invalid, status=status), _judge_reply("<POINTS>Final score: 0</POINTS>")]
    )

    result = await server.verify(_request())

    assert server.server_client.post.await_count == 2
    assert result.reward == 0.0
    assert result.mask_sample is False


async def test_missing_verdict_masks_after_three_attempts() -> None:
    server = VERIFIER_FIXTURE.server_factory()
    server.server_client.post = AsyncMock(return_value=_judge_reply("<think><points>1</points></think>"))

    response = await judge_failsafe(server.verify)(_request())

    result = json.loads(response.body)
    assert result["mask_sample"] is True
    assert result["failure_kind"] == JUDGE_UNPARSEABLE
    assert server.server_client.post.await_count == 3


async def test_verifier_fixture() -> None:
    results = await exercise_verifier_fixture(VERIFIER_FIXTURE, reward_range=(0.0, 1.0), determinism="stochastic")
    assert len(results) == 3
