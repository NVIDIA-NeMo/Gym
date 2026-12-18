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
"""Unit tests for the ZeroBench resources server and verifier fixture."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, Field, ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME, AggregateMetricsRequest
from nemo_gym.core import MODEL_CONTEXT_LIMIT, NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.data import TaskDataValidator, load_task_data_schema
from nemo_gym.server_runtime import ReverifyMode
from nemo_gym.verification import exercise_verifier_fixture
from resources_servers.zerobench.app import (
    VERIFIER_FIXTURE,
    ZerobenchResourcesServer,
    ZerobenchResourcesServerConfig,
    ZerobenchVerifierMetadata,
    ZerobenchVerifyRequest,
    extract_candidate_answer,
    extract_curly_brace_answer,
    score_zerobench_answer,
    strip_reasoning_block,
)
from resources_servers.zerobench.verifier_fixture import create_fixture_server, reseed_fixture_server


def _make_server() -> ZerobenchResourcesServer:
    config = ZerobenchResourcesServerConfig(
        host="127.0.0.1",
        port=8080,
        entrypoint="app.py",
        name="zerobench",
    )
    return ZerobenchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def _make_response(
    text: str | list[str] | None = "",
    *,
    metadata: dict[str, str] | None = None,
) -> NeMoGymResponse:
    output = []
    if text is not None:
        parts = [text] if isinstance(text, str) else text
        output.append(
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": part, "annotations": []} for part in parts],
            }
        )
    return NeMoGymResponse(
        id="resp_1",
        created_at=0,
        model="test-model",
        object="response",
        output=output,
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
        metadata=metadata,
    )


def _make_verify_request(
    text: str | list[str] | None,
    *,
    answer: str = "42",
    question_id: str = "1",
    split: str = "zerobench",
    metadata: dict[str, str] | None = None,
) -> ZerobenchVerifyRequest:
    return ZerobenchVerifyRequest(
        task_id=f"{split}_{question_id}",
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            input=[{"role": "user", "content": "What is the answer?"}]
        ),
        response=_make_response(text, metadata=metadata),
        verifier_metadata=ZerobenchVerifierMetadata(
            question_id=question_id,
            question="What is the answer?",
            answer=answer,
            split=split,
            parent_question_id=question_id.split("_", 1)[0],
            num_images=1,
        ),
    )


def _make_aggregate_row(
    *,
    task_index: int,
    rollout_index: int,
    reward: float,
    extracted_answer: str | None,
    no_answer: float = 0.0,
    mask_sample: bool = False,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        TASK_INDEX_KEY_NAME: task_index,
        ROLLOUT_INDEX_KEY_NAME: rollout_index,
        "reward": reward,
        "extracted_answer": extracted_answer,
        "no_answer": no_answer,
    }
    if mask_sample:
        row["mask_sample"] = True
    if input_tokens is not None and output_tokens is not None:
        row["response"] = {
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            }
        }
    return row


class TestTextExtractionAndScoring:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("<think>scratch {99}</think>Final: {42}", "Final: {42}"),
            ("<thinking>chain</thinking>\n{Paris}", "{Paris}"),
            ("<|channel>thought\nstep 1<channel|>{7}", "{7}"),
            ("<think>truncated mid thought {42}", ""),
            ("<thinking>unclosed", ""),
            ("<|channel>thought never closed", ""),
            ("orphan close </think>Answer: {10}", "Answer: {10}"),
            ("plain text {3.5}", "plain text {3.5}"),
        ],
    )
    def test_strip_reasoning_block(self, raw: str, expected: str) -> None:
        assert strip_reasoning_block(raw) == expected

    def test_extract_candidate_answer_variants(self) -> None:
        assert extract_candidate_answer(_make_response("Answer {42}")) == "Answer {42}"
        assert extract_candidate_answer(_make_response("")) == ""
        assert extract_candidate_answer(_make_response("   \n ")) == ""
        assert extract_candidate_answer(_make_response("[error] timeout")) == ""
        assert extract_candidate_answer(_make_response("<think>ok</think>[error] failed")) == ""
        assert extract_candidate_answer(_make_response("<think>cut off {42}")) == ""
        assert extract_candidate_answer(_make_response(None)) == ""

        # Multiple output_text parts concatenate without inserting a separator (matching response.output_text)
        split_resp = _make_response(["Final answer: {", "4}"])
        assert split_resp.output_text == "Final answer: {4}"
        assert extract_candidate_answer(split_resp) == "Final answer: {4}"

        # String content fallback on assistant message item
        fake_response = SimpleNamespace(
            output=[
                SimpleNamespace(type="reasoning", role=None, content="ignored"),
                SimpleNamespace(type="message", role="assistant", content="Result: {15}"),
            ]
        )
        assert extract_candidate_answer(fake_response) == "Result: {15}"  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("The answer is {42}.", "42"),
            ("First {10}, actually {42}", "42"),
            ("Final: {New York}", "new york"),
            ("No braces at all", None),
            ("Empty braces {}", None),
            ("Whitespace braces {   }", None),
            ("Multiline {line1\nline2}", None),
            ("   ", None),
        ],
    )
    def test_extract_curly_brace_answer(self, text: str, expected: str | None) -> None:
        assert extract_curly_brace_answer(text) == expected

    @pytest.mark.parametrize(
        ("candidate", "ground_truth", "expected_reward", "expected_answer"),
        [
            ("Final answer: {42}", "42", 1.0, "42"),
            ("Final answer: {CAMBRIDGE}", "cambridge", 1.0, "cambridge"),
            ("Step {wrong} -> Final {Right}", "  right  ", 1.0, "right"),
            # Upstream exact match does not strip whitespace inside braces.
            ("Final answer: { 42 }", "42", 0.0, " 42 "),
            # Prefix match must fail exact length equality.
            ("Final answer: {420}", "42", 0.0, "420"),
            ("Final answer: {41}", "42", 0.0, "41"),
            ("The answer is 42", "42", 0.0, None),
            ("", "42", 0.0, None),
        ],
    )
    def test_score_zerobench_answer(
        self,
        candidate: str,
        ground_truth: str,
        expected_reward: float,
        expected_answer: str | None,
    ) -> None:
        reward, extracted = score_zerobench_answer(candidate, ground_truth)
        assert reward == expected_reward
        assert extracted == expected_answer


class TestVerifyAndMetrics:
    def test_reverify_mode_is_stateless(self) -> None:
        assert ZerobenchResourcesServerConfig.REVERIFY_MODE == ReverifyMode.STATELESS

    async def test_verify_correct_wrong_and_missing(self) -> None:
        server = _make_server()

        correct = await server.verify(_make_verify_request("<think>{0}</think>Therefore {42}", answer="42"))
        assert correct.reward == 1.0
        assert correct.extracted_answer == "42"
        assert correct.no_answer == 0.0
        assert correct.evaluation_completed is True

        # Re-verifying a previously verified payload (carrying reward/extracted_answer/etc.) succeeds cleanly.
        reverified = await server.verify(ZerobenchVerifyRequest.model_validate(correct.model_dump()))
        assert reverified.reward == 1.0
        assert reverified.extracted_answer == "42"

        wrong = await server.verify(_make_verify_request("Therefore {41}", answer="42"))
        assert wrong.reward == 0.0
        assert wrong.extracted_answer == "41"
        assert wrong.no_answer == 0.0

        missing = await server.verify(_make_verify_request("The answer is 42 without braces", answer="42"))
        assert missing.reward == 0.0
        assert missing.extracted_answer is None
        assert missing.no_answer == 1.0

        truncated = await server.verify(_make_verify_request("<think>still working {42}", answer="42"))
        assert truncated.reward == 0.0
        assert truncated.extracted_answer is None
        assert truncated.no_answer == 1.0

    async def test_verify_preserves_text_across_multiple_output_parts(self) -> None:
        server = _make_server()

        # Provider splits a curly-brace answer across output_text parts: must not inject a newline.
        split_main = await server.verify(_make_verify_request(["Final answer: {", "4}"], answer="4"))
        assert split_main.reward == 1.0
        assert split_main.extracted_answer == "4"
        assert split_main.no_answer == 0.0

        split_sub = await server.verify(
            _make_verify_request(
                ["<think>scratch {0}</think>", "The answer is {", "cam", "bridge}."],
                answer="cambridge",
                question_id="7_2",
                split="zerobench_subquestions",
            )
        )
        assert split_sub.reward == 1.0
        assert split_sub.extracted_answer == "cambridge"
        assert split_sub.no_answer == 0.0

    async def test_verify_context_window_exceeded_marks_model_failure(self) -> None:
        server = _make_server()
        req = _make_verify_request("", metadata={"nemo_gym_context_window_exceeded": "true"})
        res = await server.verify(req)
        assert res.reward == 0.0
        assert res.extracted_answer is None
        assert res.no_answer == 1.0
        assert res.evaluation_completed is True
        assert res.failure_kind == MODEL_CONTEXT_LIMIT
        assert res.failure_reason is not None

    def test_compute_metrics_five_repeats_and_key_metrics(self) -> None:
        server = _make_server()
        # Task 1: 5/5 correct (contributes to pass@5, pass^5, majority@5)
        # Task 2: 2/5 correct (contributes to pass@5, NOT pass^5, NOT majority@5)
        # Task 3: 0/5 correct, 2 missing answers
        tasks = [
            [{"reward": 1.0, "extracted_answer": "a"} for _ in range(5)],
            [
                {"reward": 1.0, "extracted_answer": "b"},
                {"reward": 1.0, "extracted_answer": "b"},
                {"reward": 0.0, "extracted_answer": "x"},
                {"reward": 0.0, "extracted_answer": "x"},
                {"reward": 0.0, "extracted_answer": "x"},
            ],
            [
                {"reward": 0.0, "extracted_answer": None},
                {"reward": 0.0, "extracted_answer": None},
                {"reward": 0.0, "extracted_answer": "z"},
                {"reward": 0.0, "extracted_answer": "z"},
                {"reward": 0.0, "extracted_answer": "z"},
            ],
        ]
        metrics = server.compute_metrics(tasks)

        assert metrics["pass@5/accuracy"] == pytest.approx(200.0 / 3.0)
        assert metrics["pass^5/accuracy"] == pytest.approx(100.0 / 3.0)
        assert metrics["pass@1[avg-of-5]/accuracy"] == pytest.approx((1.0 + 0.4 + 0.0) / 3.0 * 100.0)
        assert metrics["pass^1/accuracy"] == pytest.approx(metrics["pass@1[avg-of-5]/accuracy"])
        assert metrics["majority@5/accuracy"] == pytest.approx(100.0 / 3.0)

        agent_metrics = {
            "mean/reward": 7.0 / 15.0,
            "mean/no_answer": 2.0 / 15.0,
            "mean/input_tokens": 500.0,
            "mean/output_tokens": 250.0,
            **metrics,
        }
        key = server.get_key_metrics(agent_metrics)
        assert set(key) == {
            "mean/reward",
            "mean/no_answer",
            "mean/input_tokens",
            "mean/output_tokens",
            "pass@1[avg-of-5]/accuracy",
            "pass@5/accuracy",
            "pass^5/accuracy",
            "majority@5/accuracy",
        }

    def test_compute_metrics_single_repeat_empty_and_direct_incomplete(self) -> None:
        server = _make_server()
        assert server.compute_metrics([]) == {}
        assert server.compute_metrics([[{"reward": 1.0, "mask_sample": True}]]) == {}

        tasks = [
            [{"reward": 1.0, "extracted_answer": "yes"}],
            [{"reward": 0.0, "extracted_answer": None}],
        ]
        metrics = server.compute_metrics(tasks)
        assert metrics["pass@1/accuracy"] == pytest.approx(50.0)
        assert metrics["pass^1/accuracy"] == pytest.approx(50.0)
        assert metrics["majority@1/accuracy"] == pytest.approx(50.0)

        # Direct call with uneven rollout counts withholds full-run headlines and never drops shorter
        # task groups to compute higher-k metrics.
        uneven = server.compute_metrics(
            [[{"reward": 1.0, "extracted_answer": "a"}] * 2, [{"reward": 0.0, "extracted_answer": "b"}]]
        )
        assert "pass@2/accuracy" not in uneven
        assert "pass^2/accuracy" not in uneven
        assert "partial/pass@2/accuracy" not in uneven
        assert "partial/pass^2/accuracy" not in uneven
        assert "pass@1/accuracy" not in uneven
        assert uneven["partial/pass@1/accuracy"] == pytest.approx(50.0)
        assert uneven["partial/pass^1/accuracy"] == pytest.approx(50.0)

        # Direct call with masked rows excludes them rather than counting them as wrong answers.
        direct_masked = server.compute_metrics(
            [
                [
                    {"reward": 1.0, "extracted_answer": "a"},
                    {"reward": 0.0, "extracted_answer": "x", "mask_sample": True},
                ],
                [{"reward": 1.0, "extracted_answer": "b"}, {"reward": 1.0, "extracted_answer": "b"}],
            ]
        )
        assert "pass@2/accuracy" not in direct_masked
        assert "partial/pass@2/accuracy" not in direct_masked
        assert direct_masked["partial/pass@1/accuracy"] == pytest.approx(100.0)
        assert direct_masked["partial/pass^1/accuracy"] == pytest.approx(100.0)

    async def test_aggregate_metrics_complete_vs_partial_and_fully_masked(self) -> None:
        server = _make_server()

        # Two questions x five attempts: Q0 all correct, Q1 all wrong.
        def build_two_question_rows(
            *, mask_q1_repeats: set[int] | None = None, mask_q0_repeats: set[int] | None = None
        ):
            mask_q1 = mask_q1_repeats or set()
            mask_q0 = mask_q0_repeats or set()
            rows = []
            for repeat in range(5):
                rows.append(
                    _make_aggregate_row(
                        task_index=0,
                        rollout_index=repeat,
                        reward=1.0,
                        extracted_answer="a",
                        mask_sample=repeat in mask_q0,
                    )
                )
                rows.append(
                    _make_aggregate_row(
                        task_index=1,
                        rollout_index=repeat,
                        reward=0.0,
                        extracted_answer="x",
                        mask_sample=repeat in mask_q1,
                    )
                )
            return rows

        # 1. Complete two-question case must publish exact 50% headlines.
        complete = await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=build_two_question_rows()))
        assert complete.agent_metrics["pass@5/accuracy"] == pytest.approx(50.0)
        assert complete.agent_metrics["pass^5/accuracy"] == pytest.approx(50.0)
        assert complete.agent_metrics["pass@1[avg-of-5]/accuracy"] == pytest.approx(50.0)
        assert complete.agent_metrics["majority@5/accuracy"] == pytest.approx(50.0)
        assert complete.key_metrics["pass@5/accuracy"] == pytest.approx(50.0)
        assert complete.key_metrics["pass^5/accuracy"] == pytest.approx(50.0)
        assert complete.key_metrics["mean/reward"] == pytest.approx(0.5)
        assert not any(k.startswith("partial/") for k in complete.agent_metrics)

        # 2. Partially masked task group: mask 1 attempt on the wrong question.
        # Masked sample stays excluded (mean/reward = 5/9), coverage reports 2 measured tasks / 9 attempts,
        # full-run pass@5/pass^5 headlines are withheld, and biased 100% k=5 scores are never emitted.
        partial = await server.aggregate_metrics(
            AggregateMetricsRequest(verify_responses=build_two_question_rows(mask_q1_repeats={4}))
        )
        assert partial.agent_metrics["coverage/measured_tasks"] == 2
        assert partial.agent_metrics["coverage/measured_rollouts"] == 9
        assert partial.agent_metrics["coverage/masked_rollouts"] == 1
        assert partial.agent_metrics["coverage/fully_masked_tasks"] == 0
        assert partial.agent_metrics["mean/reward"] == pytest.approx(5.0 / 9.0)
        for full_key in ("pass@5/accuracy", "pass^5/accuracy", "pass@1[avg-of-5]/accuracy", "majority@5/accuracy"):
            assert full_key not in partial.agent_metrics
            assert full_key not in partial.key_metrics
        assert "partial/pass@5/accuracy" not in partial.agent_metrics
        assert "partial/pass^5/accuracy" not in partial.agent_metrics
        assert partial.agent_metrics["partial/pass@4/accuracy"] == pytest.approx(50.0)
        assert partial.agent_metrics["partial/pass^4/accuracy"] == pytest.approx(50.0)
        assert partial.agent_metrics["partial/pass@1[avg-of-4]/accuracy"] == pytest.approx(50.0)
        assert partial.agent_metrics["partial/majority@4/accuracy"] == pytest.approx(50.0)
        assert not any(k.startswith(("pass@", "pass^", "majority@", "partial/")) for k in partial.key_metrics)

        # 3. Fully masked task group: mask all 5 attempts on the wrong question.
        # Full-run headlines must still be withheld even though remaining measured tasks all have 5 attempts.
        fully_masked_q1 = await server.aggregate_metrics(
            AggregateMetricsRequest(verify_responses=build_two_question_rows(mask_q1_repeats={0, 1, 2, 3, 4}))
        )
        assert fully_masked_q1.agent_metrics["coverage/measured_tasks"] == 1
        assert fully_masked_q1.agent_metrics["coverage/fully_masked_tasks"] == 1
        assert fully_masked_q1.agent_metrics["coverage/masked_rollouts"] == 5
        assert fully_masked_q1.agent_metrics["mean/reward"] == pytest.approx(1.0)
        for full_key in ("pass@5/accuracy", "pass^5/accuracy", "pass@1[avg-of-5]/accuracy", "majority@5/accuracy"):
            assert full_key not in fully_masked_q1.agent_metrics
            assert full_key not in fully_masked_q1.key_metrics
        assert fully_masked_q1.agent_metrics["partial/pass@5/accuracy"] == pytest.approx(100.0)
        assert fully_masked_q1.agent_metrics["partial/pass^5/accuracy"] == pytest.approx(100.0)
        assert not any(k.startswith(("pass@", "pass^", "majority@", "partial/")) for k in fully_masked_q1.key_metrics)

        # 4. Uniformly masked repeat across all tasks (repeat 4 masked on both questions).
        uniform_masked = await server.aggregate_metrics(
            AggregateMetricsRequest(verify_responses=build_two_question_rows(mask_q0_repeats={4}, mask_q1_repeats={4}))
        )
        assert "pass@4/accuracy" not in uniform_masked.agent_metrics
        assert "pass^4/accuracy" not in uniform_masked.agent_metrics
        assert uniform_masked.agent_metrics["partial/pass@4/accuracy"] == pytest.approx(50.0)
        assert uniform_masked.agent_metrics["partial/pass^4/accuracy"] == pytest.approx(50.0)

        # 5. All rollouts masked -> coverage only, no quality metrics.
        all_masked = await server.aggregate_metrics(
            AggregateMetricsRequest(
                verify_responses=build_two_question_rows(
                    mask_q0_repeats={0, 1, 2, 3, 4},
                    mask_q1_repeats={0, 1, 2, 3, 4},
                )
            )
        )
        assert all_masked.agent_metrics["coverage/masked_rollouts"] == 10
        assert all_masked.agent_metrics["coverage/fully_masked_tasks"] == 2
        assert "mean/reward" not in all_masked.agent_metrics
        assert "pass@5/accuracy" not in all_masked.agent_metrics

    async def test_aggregate_metrics_two_row_units_match_documentation(self) -> None:
        server = _make_server()
        rows = [
            _make_aggregate_row(
                task_index=0,
                rollout_index=0,
                reward=1.0,
                extracted_answer="4",
                no_answer=0.0,
                input_tokens=6,
                output_tokens=8,
            ),
            _make_aggregate_row(
                task_index=1,
                rollout_index=0,
                reward=0.0,
                extracted_answer=None,
                no_answer=1.0,
                input_tokens=8,
                output_tokens=10,
            ),
        ]
        result = await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=rows))
        assert result.agent_metrics["mean/reward"] == pytest.approx(0.5)
        assert result.agent_metrics["mean/no_answer"] == pytest.approx(0.5)
        assert result.agent_metrics["mean/input_tokens"] == pytest.approx(7.0)
        assert result.agent_metrics["mean/output_tokens"] == pytest.approx(9.0)
        assert result.agent_metrics["pass@1/accuracy"] == pytest.approx(50.0)
        assert result.agent_metrics["pass^1/accuracy"] == pytest.approx(50.0)
        assert result.agent_metrics["majority@1/accuracy"] == pytest.approx(50.0)

    def test_http_aggregate_metrics_withholds_incomplete_headlines(self) -> None:
        from starlette.testclient import TestClient

        server = _make_server()
        rows = [
            _make_aggregate_row(task_index=0, rollout_index=r, reward=1.0, extracted_answer="a") for r in range(5)
        ] + [
            _make_aggregate_row(task_index=1, rollout_index=r, reward=0.0, extracted_answer="x", mask_sample=(r == 4))
            for r in range(5)
        ]
        client = TestClient(server.setup_webserver())
        response = client.post("/aggregate_metrics", json={"verify_responses": rows})
        assert response.status_code == 200, response.text
        payload = response.json()
        assert "pass@5/accuracy" not in payload["agent_metrics"]
        assert "pass^5/accuracy" not in payload["agent_metrics"]
        assert "pass@5/accuracy" not in payload["key_metrics"]
        assert payload["agent_metrics"]["partial/pass@4/accuracy"] == pytest.approx(50.0)
        assert payload["agent_metrics"]["partial/pass^4/accuracy"] == pytest.approx(50.0)


class TestFixtureAndTaskDataContract:
    async def test_verifier_fixture_passes_all_cases(self) -> None:
        results = await exercise_verifier_fixture(
            VERIFIER_FIXTURE,
            reward_range=(0.0, 1.0),
            determinism="seeded",
        )
        assert len(results) == 6
        kinds = {r.kind for r in results}
        assert {"full_reward", "zero_reward", "determinism", "malformed"} <= kinds

        # Direct coverage of fixture helpers
        fixture_server = create_fixture_server()
        reseed_fixture_server(fixture_server, _make_verify_request("{42}"))

    def test_task_data_schema_validates_prepared_shape(self) -> None:
        from resources_servers.zerobench.task_data import TaskData

        def verifier_contract(model: type[BaseModel]) -> dict[str, object]:
            schema = model.model_json_schema()
            properties = {
                name: {k: v for k, v in prop.items() if k not in ("description", "title")}
                for name, prop in schema.get("properties", {}).items()
                if name != "task_id"
            }
            required = sorted(name for name in schema.get("required", []) if name != "task_id")
            return {
                "extra": model.model_config.get("extra"),
                "additionalProperties": schema.get("additionalProperties"),
                "required": required,
                "properties": properties,
                "fields": {
                    name: (info.annotation, info.is_required(), info.default, tuple(info.metadata))
                    for name, info in model.model_fields.items()
                    if name != "task_id"
                },
                "field_validators": sorted(model.__pydantic_decorators__.field_validators),
                "model_validators": sorted(model.__pydantic_decorators__.model_validators),
            }

        assert verifier_contract(TaskData) == verifier_contract(ZerobenchVerifierMetadata)

        server_dir = Path(__file__).resolve().parents[1]
        adapter = load_task_data_schema(server_dir)
        assert adapter is not None
        loaded_task_data = adapter._type
        assert verifier_contract(loaded_task_data) == verifier_contract(ZerobenchVerifierMetadata)

        # Changing a constraint on either declaration must fail the drift check.
        class StricterRuntimeMetadata(ZerobenchVerifierMetadata):
            answer: str = Field(min_length=2)

        assert verifier_contract(TaskData) != verifier_contract(StricterRuntimeMetadata)
        # Valid one-character reference answer accepted by TaskData & ZerobenchVerifierMetadata,
        # rejected by the drifted runtime probe.
        assert ZerobenchVerifierMetadata(question_id="1", question="Q?", answer="4").answer == "4"
        with pytest.raises(ValidationError):
            StricterRuntimeMetadata(question_id="1", question="Q?", answer="4")

        class StricterTaskData(TaskData):
            num_images: int | None = Field(default=None, ge=2)

        assert verifier_contract(StricterTaskData) != verifier_contract(ZerobenchVerifierMetadata)

        # Valid rows from both splits (with full optional provenance and with optional provenance omitted)
        # validate cleanly under TaskDataValidator AND construct ZerobenchVerifyRequest.
        valid_rows = [
            {
                "task_id": "zerobench_1",
                "responses_create_params": {"input": [{"role": "user", "content": "Q"}]},
                "verifier_metadata": {
                    "question_id": "1",
                    "question": "How many red blocks?",
                    "answer": "4",
                    "split": "zerobench",
                    "parent_question_id": "1",
                    "num_images": 1,
                    "dataset_revision": "8fcdfd9138c802cac52b774b36946e70f738f500",
                },
            },
            {
                "task_id": "zerobench_subquestions_7_2",
                "responses_create_params": {"input": [{"role": "user", "content": "Q sub"}]},
                "verifier_metadata": {
                    "question_id": "7_2",
                    "question": "What city is written on the signpost?",
                    "answer": "cambridge",
                    "split": "zerobench_subquestions",
                },
            },
        ]
        validator = TaskDataValidator("zerobench", adapter, "synthetic.jsonl")
        for idx, row in enumerate(valid_rows):
            validator.validate_row(idx, row)
            req = ZerobenchVerifyRequest(
                **row,
                response=_make_response("{4}"),
            )
            assert req.verifier_metadata.question_id == row["verifier_metadata"]["question_id"]
        assert validator.report.clean, validator.report.summary()

        # Unknown extra fields remain allowed (extra="allow") on both TaskData and ZerobenchVerifyRequest
        # while TaskDataValidator surfaces them as non-error unknown_keys.
        extra_row = {
            "task_id": "zerobench_1",
            "responses_create_params": {"input": [{"role": "user", "content": "Q"}]},
            "verifier_metadata": {
                "question_id": "1",
                "question": "How many red blocks?",
                "answer": "4",
                "split": "zerobench",
                "custom_provenance_field": "kept",
            },
        }
        extra_validator = TaskDataValidator("zerobench", adapter, "extra_fields.jsonl")
        extra_validator.validate_row(0, extra_row)
        assert extra_validator.report.error_rows == 0
        assert extra_validator.report.unknown_keys == {"custom_provenance_field": 1}
        extra_req = ZerobenchVerifyRequest(**extra_row, response=_make_response("{4}"))
        assert extra_req.verifier_metadata.custom_provenance_field == "kept"  # type: ignore[attr-defined]

        # Zero images must be rejected consistently by both TaskDataValidator and ZerobenchVerifyRequest.
        zero_image_row = {
            "task_id": "zerobench_1",
            "responses_create_params": {"input": [{"role": "user", "content": "Q"}]},
            "verifier_metadata": {
                "question_id": "1",
                "question": "How many red blocks?",
                "answer": "4",
                "split": "zerobench",
                "num_images": 0,
            },
        }
        bad_validator = TaskDataValidator("zerobench", adapter, "zero_images.jsonl")
        bad_validator.validate_row(0, zero_image_row)
        assert not bad_validator.report.clean
        with pytest.raises(ValidationError):
            ZerobenchVerifyRequest(**zero_image_row, response=_make_response("{4}"))

    def test_fastapi_verify_records_programmatic_grading_observation(self) -> None:
        from starlette.testclient import TestClient

        server = _make_server()
        server.server_client.global_config_dict = {"observability_enabled": True}
        client = TestClient(server.setup_webserver())
        response = client.post(
            "/ng-rollout/0-0/verify",
            json=_make_verify_request("Final answer: {42}").model_dump(mode="json"),
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["reward"] == 1.0
        invocations = payload.get("ng_verifier_invocations")
        assert isinstance(invocations, list) and len(invocations) == 1
        ops = invocations[0]["grading_operations"]
        assert len(ops) == 1
        assert ops[0]["kind"] == "programmatic_calculation"
        assert ops[0]["outcome"] == "completed"
        assert ops[0]["dependencies"] == []
        assert ops[0]["result_binding_sha256"]
