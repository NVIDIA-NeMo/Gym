# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the ZeroBench resources server and verifier fixture."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nemo_gym.client import ServerClient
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


def _make_response(text: str | None = "", *, metadata: dict[str, str] | None = None) -> NeMoGymResponse:
    output = []
    if text is not None:
        output.append(
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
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
    text: str | None,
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

    def test_compute_metrics_single_repeat_and_empty(self) -> None:
        server = _make_server()
        assert server.compute_metrics([]) == {}

        tasks = [
            [{"reward": 1.0, "extracted_answer": "yes"}],
            [{"reward": 0.0, "extracted_answer": None}],
        ]
        metrics = server.compute_metrics(tasks)
        assert metrics["pass@1/accuracy"] == pytest.approx(50.0)
        assert metrics["pass^1/accuracy"] == pytest.approx(50.0)
        assert metrics["majority@1/accuracy"] == pytest.approx(50.0)

        # Uneven rollout counts skip shorter tasks when computing higher-k pass^k
        uneven = server.compute_metrics(
            [[{"reward": 1.0, "extracted_answer": "a"}] * 2, [{"reward": 1.0, "extracted_answer": "b"}]]
        )
        assert uneven["pass^2/accuracy"] == pytest.approx(100.0)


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

        def verifier_contract(model: type) -> dict[str, object]:
            return {
                "extra": model.model_config.get("extra"),
                "fields": {
                    name: (info.annotation, info.is_required(), info.default)
                    for name, info in model.model_fields.items()
                    if name != "task_id"
                },
            }

        assert verifier_contract(TaskData) == verifier_contract(ZerobenchVerifierMetadata)

        server_dir = Path(__file__).resolve().parents[1]
        adapter = load_task_data_schema(server_dir)
        assert adapter is not None
        validator = TaskDataValidator("zerobench", adapter, "synthetic.jsonl")
        validator.validate_row(
            0,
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
        )
        assert validator.report.clean, validator.report.summary()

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
