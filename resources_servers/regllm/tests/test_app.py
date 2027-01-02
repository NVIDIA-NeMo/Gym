# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from nemo_gym.client import ServerClient
from nemo_gym.core import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
)
from nemo_gym.server_runtime import ReverifyMode
from nemo_gym.verification import exercise_verifier_fixture

from ..app import (
    VERIFIER_FIXTURE,
    RegllmResourcesServer,
    RegllmResourcesServerConfig,
    RegllmVerifyRequest,
)
from ..task_data import TaskData


EXAMPLE_ROWS = [
    json.loads(line)
    for line in (Path(__file__).parent.parent / "data" / "example.jsonl").read_text(encoding="utf-8").splitlines()
]


def _row(task_type: str, verdict: str = "") -> dict:
    for row in EXAMPLE_ROWS:
        if row["task_type"] == task_type and row["reference"].startswith(verdict):
            return row
    raise AssertionError(f"no {task_type} {verdict} row in data/example.jsonl")


def _response(text: str) -> NeMoGymResponse:
    return NeMoGymResponse(
        id="test",
        created_at=0.0,
        model="test_model",
        object="response",
        output=[
            NeMoGymResponseOutputMessage(
                id="msg",
                content=[NeMoGymResponseOutputText(annotations=[], text=text, type="output_text")],
                role="assistant",
                status="completed",
                type="message",
            )
        ],
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
    )


def _server() -> RegllmResourcesServer:
    config = RegllmResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
    return RegllmResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


async def _verify(row: dict, reply: str):
    fields = {k: v for k, v in row.items() if k != "responses_create_params"}
    body = RegllmVerifyRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(**row["responses_create_params"]),
        response=_response(reply),
        **fields,
    )
    return await _server().verify(body)


def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE,
            reward_range=(0.0, 1.0),
            higher_is_better=True,
            determinism="unknown",
        )
    )


async def test_reverify_mode() -> None:
    assert await _server().get_reverify_mode() == ReverifyMode.STATELESS


def test_example_rows_match_task_data() -> None:
    assert len(EXAMPLE_ROWS) == 5
    assert {row["task_type"] for row in EXAMPLE_ROWS} == {"qa", "definition", "compliance_check", "comparison"}
    for row in EXAMPLE_ROWS:
        TaskData.model_validate({k: v for k, v in row.items() if k not in {"responses_create_params", "agent_ref"}})


@pytest.mark.parametrize("index", range(5))
async def test_reference_answer_scores_full_reward(index: int) -> None:
    row = EXAMPLE_ROWS[index]
    result = await _verify(row, row["reference"])
    assert result.reward == 1.0
    assert result.citation == 1.0 and result.grounding == 1.0
    assert result.verdict == (1.0 if row["task_type"] == "compliance_check" else None)


async def test_compliance_check_components() -> None:
    row = _row("compliance_check", "Yes")
    citation = row["citations"][0]
    # Weights: verdict 0.4, citation 0.3, grounding 0.3. A bare citation has no content words.
    cases = {
        "": (0.0, 0.0, 0.0, 0.0),
        "Yes.": (0.4, 1.0, 0.0, 0.0),
        "No.": (0.0, 0.0, 0.0, 0.0),
        f"Yes. {citation}": (0.7, 1.0, 1.0, 0.0),
        f"No. {citation}": (0.3, 0.0, 1.0, 0.0),
    }
    for reply, (reward, verdict, citation_score, grounding) in cases.items():
        result = await _verify(row, reply)
        assert (result.reward, result.verdict, result.citation, result.grounding) == (
            reward,
            verdict,
            citation_score,
            grounding,
        ), reply


async def test_flipped_verdict_keeps_only_citation_and_grounding() -> None:
    row = _row("compliance_check", "No")
    flipped = "Yes" + row["reference"][2:]
    result = await _verify(row, flipped)
    assert result.verdict == 0.0
    assert result.citation == 1.0
    assert 0.0 < result.reward < 1.0
    assert result.reward == pytest.approx(0.3 + 0.3 * result.grounding)


async def test_non_verdict_task_spreads_weight_over_citation_and_grounding() -> None:
    row = _row("qa")
    cited = await _verify(row, f"See {row['citations'][0]}.")
    assert cited.verdict is None
    assert cited.citation == 1.0
    assert cited.reward == pytest.approx(0.5 + 0.5 * cited.grounding)
    uncited = await _verify(row, row["reference"].replace(row["citations"][0], "the provision"))
    assert uncited.verdict is None
    assert uncited.citation == 0.0
    assert 0.0 < uncited.grounding < 1.0
    assert uncited.reward == pytest.approx(0.5 * uncited.grounding)


async def test_comparison_needs_every_citation() -> None:
    row = _row("comparison")
    assert len(row["citations"]) == 2
    result = await _verify(row, row["citations"][0])
    assert result.citation == 0.5
    assert result.reward == 0.25
