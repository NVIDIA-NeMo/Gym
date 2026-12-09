# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import json
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


GYM_ROOT = Path(__file__).resolve().parents[3]
RESOURCE_SERVER_DIR = Path(__file__).resolve().parents[1]
for import_path in (GYM_ROOT, RESOURCE_SERVER_DIR):
    import_path_str = str(import_path)
    if import_path_str not in sys.path:
        sys.path.insert(0, import_path_str)

ccc_eval_stub = types.ModuleType("ccc_eval")


class _StubCCCEvaluator:
    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = kwargs


ccc_eval_stub.CCCEvaluator = _StubCCCEvaluator
sys.modules.setdefault("ccc_eval", ccc_eval_stub)

import resources_servers.competitive_coding_challenges.app as ccc_app
from nemo_gym import PARENT_DIR
from nemo_gym.client import ServerClient
from nemo_gym.core import PROVIDER_UNAVAILABLE, NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.verification import SandboxVerificationError
from resources_servers.competitive_coding_challenges.app import (
    CompetitiveCodingChallengesResourcesServer,
    CompetitiveCodingChallengesResourcesServerConfig,
    CompetitiveCodingChallengesVerifyRequest,
)
from resources_servers.competitive_coding_challenges.ccc_eval import GRADED_ANSWER_KEY, CCCEvaluator
from resources_servers.competitive_coding_challenges.sandbox_evaluator import evaluate_in_sandbox
from resources_servers.competitive_coding_challenges.split_problem_metadata import split_problem_metadata
from resources_servers.competitive_coding_challenges.tests.test_sandbox_evaluator import (
    _TOY_COMPILE,
    _TOY_RUN,
    _toy_metadata,
)


SANDBOX_TARGET = ({"docker": {}}, {"nemo_gym_server": "competitive_coding_challenges"})


def _make_server(**config_overrides) -> CompetitiveCodingChallengesResourcesServer:
    config_overrides.setdefault("sandbox_provider", "sandbox")
    config_overrides.setdefault("sandbox_config", {"image": "ccc-verifier:test", "resources": {"cpu": 8}})
    config = CompetitiveCodingChallengesResourcesServerConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="competitive_coding_challenges",
        **config_overrides,
    )
    server = CompetitiveCodingChallengesResourcesServer(
        config=config,
        server_client=MagicMock(spec=ServerClient),
    )
    # Skip global-config resolution of the `sandbox` block.
    server._sandbox_target = SANDBOX_TARGET
    return server


def _make_verify_request(
    *,
    text: str = "```cpp\nint main() { return 0; }\n```",
    competition_id: str | None = "comp-1",
    problem_id: str = "prob-1",
    subtask: str | None = "samples",
    subtask_score: float | None = None,
) -> CompetitiveCodingChallengesVerifyRequest:
    return CompetitiveCodingChallengesVerifyRequest(
        competition_id=competition_id,
        problem_id=problem_id,
        subtask=subtask,
        subtask_score=subtask_score,
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            input=[{"role": "user", "content": "Solve the problem."}],
        ),
        response=NeMoGymResponse(
            id="resp-1",
            object="response",
            created_at=0.0,
            model="dummy",
            output=[
                {
                    "id": "msg-1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "annotations": [],
                            "text": text,
                        }
                    ],
                }
            ],
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=False,
        ),
    )


@pytest.fixture
def server() -> CompetitiveCodingChallengesResourcesServer:
    return _make_server()


def test_sanity(server: CompetitiveCodingChallengesResourcesServer) -> None:
    assert server.config.name == "competitive_coding_challenges"


def test_setup_webserver_initializes_evaluator(server: CompetitiveCodingChallengesResourcesServer) -> None:
    with patch("resources_servers.competitive_coding_challenges.app.CCCEvaluator") as evaluator_cls:
        app = server.setup_webserver()

    evaluator_cls.assert_called_once_with(
        config={
            "test_file": server.config.test_file,
            "test_batch_size": server.config.test_batch_size,
            "time_scale": server.config.time_scale,
            "run_all_tests": False,
            "grade_all_subtasks": False,
            "partial_credit": False,
        },
        num_parallel_requests=server.config.num_parallel_requests,
    )
    assert app is not None
    assert server._evaluator is evaluator_cls.return_value


def test_setup_webserver_resolves_a_benchmark_test_file_from_the_gym_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    # Benchmark configs (benchmarks/ioi/config.yaml) give repo-relative paths; the server runs from its own dir.
    repo_relative = "resources_servers/competitive_coding_challenges/app.py"
    monkeypatch.chdir(tmp_path)
    server = _make_server(test_file=repo_relative)
    with patch("resources_servers.competitive_coding_challenges.app.CCCEvaluator") as evaluator_cls:
        server.setup_webserver()

    assert evaluator_cls.call_args.kwargs["config"]["test_file"] == str(PARENT_DIR / repo_relative)


def test_setup_webserver_keeps_a_test_file_found_from_the_server_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "test_metadata.jsonl").write_text("{}\n")
    monkeypatch.chdir(tmp_path)
    server = _make_server(test_file="data/test_metadata.jsonl")
    with patch("resources_servers.competitive_coding_challenges.app.CCCEvaluator") as evaluator_cls:
        server.setup_webserver()

    assert evaluator_cls.call_args.kwargs["config"]["test_file"] == "data/test_metadata.jsonl"


@pytest.mark.asyncio
async def test_verify_passes_competition_context_and_defaults_name(
    server: CompetitiveCodingChallengesResourcesServer,
) -> None:
    request = _make_verify_request()
    evaluator = MagicMock()
    server._evaluate_in_sandbox = AsyncMock(
        return_value={
            "test_case_results": {
                "samples": {
                    "score": 10.0,
                    "outputs": [
                        {"score": 1.0, "test_group": "sample"},
                        {"score": 1.0, "test_group": "secret"},
                    ],
                }
            }
        }
    )
    evaluator.get_problem_metadata.return_value = {
        "subtasks": {
            "samples": {
                "score": 10.0,
                "aggregation": "min",
                "test_names": ["sample-1", "secret-1"],
            }
        }
    }
    server._evaluator = evaluator

    response = await server.verify(request)

    assert response.reward == 1.0
    assert response.name == "prob-1"
    server._evaluate_in_sandbox.assert_awaited_once_with(
        {
            "competition_id": "comp-1",
            "name": "prob-1",
            "problem_id": "prob-1",
            "subtask": "samples",
            "generation": "```cpp\nint main() { return 0; }\n```",
        }
    )
    evaluator.get_problem_metadata.assert_called_once_with("prob-1", "comp-1")


@pytest.mark.asyncio
async def test_verify_partial_subtask_score_returns_zero_reward() -> None:
    server = _make_server()
    request = _make_verify_request(subtask="sub1")
    evaluator = MagicMock()
    server._evaluate_in_sandbox = AsyncMock(
        return_value={
            "test_case_results": {
                "sub1": {
                    "score": 3.0,
                    "outputs": [{"score": 0.0, "test_group": "secret"}],
                }
            }
        }
    )
    evaluator.get_problem_metadata.return_value = {
        "subtasks": {
            "sub1": {
                "score": 12.0,
                "aggregation": "min",
                "test_names": ["t1", "t2"],
            }
        }
    }
    server._evaluator = evaluator

    response = await server.verify(request)

    assert response.reward == 0.0
    assert response.mask_sample is False
    assert response.failure_kind is None
    evaluator.get_problem_metadata.assert_called_once_with("prob-1", "comp-1")


@pytest.mark.asyncio
async def test_verify_full_problem_reward_requires_all_subtasks() -> None:
    server = _make_server()
    request = _make_verify_request(subtask=None)
    evaluator = MagicMock()
    server._evaluate_in_sandbox = AsyncMock(
        return_value={
            "test_case_results": {
                "sub1": {
                    "score": 5.0,
                    "outputs": [{"score": 1.0, "test_group": "sample"}],
                },
                "sub2": {
                    "score": 0.0,
                    "outputs": [{"score": 0.0, "test_group": "secret"}],
                },
            }
        }
    )
    evaluator.get_problem_metadata.return_value = {
        "subtasks": {
            "sub1": {"score": 5.0, "aggregation": "min", "test_names": ["t1"]},
            "sub2": {"score": 7.0, "aggregation": "min", "test_names": ["t2"]},
        }
    }
    server._evaluator = evaluator

    response = await server.verify(request)

    assert response.reward == 0.0


def test_setup_webserver_fraction_reward_runs_all_tests() -> None:
    server = _make_server(reward_mode="fraction")
    with patch("resources_servers.competitive_coding_challenges.app.CCCEvaluator") as evaluator_cls:
        server.setup_webserver()

    assert evaluator_cls.call_args.kwargs["config"]["run_all_tests"] is True


@pytest.mark.parametrize(("grade_all_subtasks", "partial_credit"), [(True, False), (False, True)])
def test_setup_webserver_passes_scoring_flags(grade_all_subtasks: bool, partial_credit: bool) -> None:
    server = _make_server(grade_all_subtasks=grade_all_subtasks, partial_credit=partial_credit)
    with patch("resources_servers.competitive_coding_challenges.app.CCCEvaluator") as evaluator_cls:
        server.setup_webserver()

    config = evaluator_cls.call_args.kwargs["config"]
    assert config["grade_all_subtasks"] is grade_all_subtasks
    assert config["partial_credit"] is partial_credit


@pytest.mark.asyncio
async def test_verify_fraction_reward_counts_unique_passed_tests() -> None:
    server = _make_server(reward_mode="fraction")
    request = _make_verify_request(subtask=None)
    evaluator = MagicMock()
    server._evaluate_in_sandbox = AsyncMock(
        return_value={
            "test_case_results": {
                "sub1": {
                    "score": 0.0,
                    "outputs": [
                        {"score": 1.0, "test_name": "t1"},
                        {"score": 0.0, "test_name": "t2"},
                    ],
                },
                "sub2": {
                    "score": 0.0,
                    "outputs": [
                        {"score": 1.0, "test_name": "t1"},
                    ],
                },
            }
        }
    )
    server._evaluator = evaluator

    response = await server.verify(request)

    assert response.reward == 0.5


@pytest.mark.asyncio
async def test_verify_returns_error_details_when_evaluator_fails(
    server: CompetitiveCodingChallengesResourcesServer,
) -> None:
    request = _make_verify_request()
    evaluator = MagicMock()
    server._evaluate_in_sandbox = AsyncMock(side_effect=RuntimeError("boom"))
    server._evaluator = evaluator

    response = await server.verify(request)

    assert response.reward == 0.0
    assert response.details == {"error": "boom"}
    assert response.mask_sample is True
    assert response.failure_kind == "verifier_error"
    assert response.failure_reason == "boom"


@pytest.mark.asyncio
async def test_verify_emits_the_extracted_code_that_aggregation_reads() -> None:
    # compute_metrics counts a missing `extracted_code` as no_answer, so verify must emit it for submitted code.
    server = _make_server()
    evaluator = MagicMock()
    server._evaluate_in_sandbox = AsyncMock(return_value={"test_case_results": {}})
    server._evaluator = evaluator

    response = await server.verify(_make_verify_request())

    assert response.model_dump()["extracted_code"] == "int main() { return 0; }\n"
    metrics = server.compute_metrics([[response.model_dump()]])
    assert metrics["pass@1/no_answer"] == 0.0


@pytest.mark.asyncio
async def test_verify_overwrites_extracted_code_already_on_the_request() -> None:
    # The request model allows extra fields; one carrying `extracted_code` must not collide with the computed value.
    server = _make_server()
    evaluator = MagicMock()
    server._evaluate_in_sandbox = AsyncMock(return_value={"test_case_results": {}})
    server._evaluator = evaluator
    request = CompetitiveCodingChallengesVerifyRequest.model_validate(
        {**_make_verify_request().model_dump(), "extracted_code": "stale"}
    )

    response = await server.verify(request)

    assert response.model_dump()["extracted_code"] == "int main() { return 0; }\n"


@pytest.mark.asyncio
async def test_verify_reports_an_empty_answer_as_no_answer() -> None:
    server = _make_server()
    evaluator = MagicMock()
    server._evaluate_in_sandbox = AsyncMock(return_value={"test_case_results": {}})
    server._evaluator = evaluator

    response = await server.verify(_make_verify_request(text=""))

    assert response.model_dump()["extracted_code"] is None
    assert server.compute_metrics([[response.model_dump()]])["pass@1/no_answer"] == 100.0


@pytest.mark.asyncio
async def test_verify_reports_an_empty_code_block_as_no_answer() -> None:
    server = _make_server()
    evaluator = MagicMock()
    server._evaluate_in_sandbox = AsyncMock(return_value={"test_case_results": {}})
    server._evaluator = evaluator

    response = await server.verify(_make_verify_request(text="Here it is:\n```cpp\n  \n```"))

    assert response.model_dump()["extracted_code"] is None
    assert server.compute_metrics([[response.model_dump()]])["pass@1/no_answer"] == 100.0


@pytest.mark.asyncio
async def test_verify_votes_on_the_answer_the_evaluator_graded() -> None:
    # SIMULATION problems grade the last ```txt block; voting on a ```cpp block or the whole text would split
    # identical answers wrapped in different explanations (review on #5336).
    server = _make_server()
    evaluator = MagicMock()
    server._evaluate_in_sandbox = AsyncMock(
        side_effect=lambda _entry: {"test_case_results": {}, GRADED_ANSWER_KEY: "MOVE\n"}
    )
    server._evaluator = evaluator
    texts = ["First idea.\n```txt\nMOVE\n```", "Another explanation.\n```txt\nMOVE\n```"]

    responses = [(await server.verify(_make_verify_request(text=text))).model_dump() for text in texts]

    assert [r["extracted_code"] for r in responses] == ["MOVE\n", "MOVE\n"]
    assert all(GRADED_ANSWER_KEY not in r["details"] for r in responses)


def _make_local_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[CompetitiveCodingChallengesResourcesServer, AsyncMock]:
    """A server that grades the toy problem with the real runner and evaluator in the unisolated `local` provider.

    Also returns the sandbox dispatch, which records each verification that started a sandbox.
    """
    test_file = tmp_path / "metadata.json"
    test_file.write_text(json.dumps(_toy_metadata(_TOY_COMPILE, _TOY_RUN)))
    split_problem_metadata(str(test_file), tmp_path / "problems")
    server = _make_server(
        sandbox_config={
            "image": "ccc-verifier:test",
            "resources": {"cpu": 8},
            "python": sys.executable,
            "problem_data_dir": str(tmp_path / "problems"),
        }
    )
    server._sandbox_target = ({"local": {}}, {})
    server._evaluator = CCCEvaluator(
        config={
            "test_file": str(test_file),
            "test_batch_size": 2,
            "time_scale": 1.0,
            "run_all_tests": False,
            "grade_all_subtasks": False,
            "partial_credit": False,
        }
    )

    async def _grade_in_tmp_path(entry: dict, **kwargs) -> dict:
        return await evaluate_in_sandbox(entry, **kwargs, work_dir=str(tmp_path / "work"))

    dispatch = AsyncMock(side_effect=_grade_in_tmp_path)
    monkeypatch.setattr(ccc_app, "evaluate_in_sandbox", dispatch)
    return server, dispatch


def _make_toy_request(text: str) -> CompetitiveCodingChallengesVerifyRequest:
    return _make_verify_request(text=text, competition_id="comp", problem_id="toy", subtask="01-a", subtask_score=5.0)


@pytest.mark.asyncio
async def test_verify_scores_code_that_cannot_be_encoded_as_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A lone surrogate in the model's code comes from the model, so masking it would remove its penalty.
    server, dispatch = _make_local_server(tmp_path, monkeypatch)

    response = await server.verify(_make_toy_request("```cpp\n// answer=5 answer=30 \ud800\n```"))

    assert response.reward == 0.0
    assert response.mask_sample is False
    assert response.failure_kind is None
    assert "surrogates not allowed" in response.details["error"]
    dispatch.assert_not_awaited()


@pytest.mark.asyncio
async def test_verify_grades_the_code_when_only_text_outside_it_cannot_be_encoded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, dispatch = _make_local_server(tmp_path, monkeypatch)

    response = await server.verify(_make_toy_request("Pl\ud800an:\n```cpp\n// answer=5 answer=30\n```"))

    assert response.reward == 1.0
    assert response.mask_sample is False
    assert response.details["test_case_results"]["01-a"]["score"] == 5.0
    dispatch.assert_awaited_once()


# ---------------------------------------------------------------------------
# Aggregate-metrics path: _score_fn / _lookup_subtask_cap / compute_metrics /
# get_key_metrics. Bare-instance pattern (model_construct + stub _evaluator)
# avoids spinning up FastAPI for these pure-function checks.
# ---------------------------------------------------------------------------


from types import SimpleNamespace  # noqa: E402


def _make_bare_server() -> CompetitiveCodingChallengesResourcesServer:
    return CompetitiveCodingChallengesResourcesServer.model_construct()


def _make_server_with_evaluator(metadata: dict) -> CompetitiveCodingChallengesResourcesServer:
    server = _make_bare_server()
    server._evaluator = SimpleNamespace(
        get_problem_metadata=lambda problem_id, competition_id: metadata[problem_id],
    )
    return server


def _make_rollout(problem_id: str, subtask: str, tcr: dict, competition_id: str = "ioi24") -> dict:
    return {
        "problem_id": problem_id,
        "competition_id": competition_id,
        "subtask": subtask,
        "extracted_code": "<stub code>",
        "details": {"test_case_results": tcr},
    }


@pytest.fixture
def server_with_two_problems() -> CompetitiveCodingChallengesResourcesServer:
    return _make_server_with_evaluator(
        {
            "nile": {
                "subtasks": {
                    "01-equal": {"score": 6.0},
                    "02-permutation": {"score": 13.0},
                }
            },
            "message": {
                "subtasks": {
                    "01-len64": {"score": 10.0},
                    "02-full": {"score": 90.0},
                }
            },
        }
    )


class TestScoreFn:
    def test_empty_tcr_scores_zero(self) -> None:
        assert CompetitiveCodingChallengesResourcesServer._score_fn({"details": {"test_case_results": {}}}) == {
            "accuracy": 0.0
        }

    def test_missing_details_scores_zero(self) -> None:
        assert CompetitiveCodingChallengesResourcesServer._score_fn({}) == {"accuracy": 0.0}

    def test_any_zero_subtask_blocks_accuracy(self) -> None:
        result = {"details": {"test_case_results": {"a": {"score": 6.0}, "b": {"score": 0.0}}}}
        assert CompetitiveCodingChallengesResourcesServer._score_fn(result) == {"accuracy": 0.0}

    def test_all_positive_subtasks_score_one(self) -> None:
        result = {"details": {"test_case_results": {"a": {"score": 6.0}, "b": {"score": 13.0}}}}
        assert CompetitiveCodingChallengesResourcesServer._score_fn(result) == {"accuracy": 1.0}

    def test_none_score_treated_as_zero(self) -> None:
        result = {"details": {"test_case_results": {"a": {"score": None}}}}
        assert CompetitiveCodingChallengesResourcesServer._score_fn(result) == {"accuracy": 0.0}


class TestLookupSubtaskCap:
    def test_returns_zero_when_no_evaluator(self) -> None:
        server = _make_bare_server()
        server._evaluator = None
        assert server._lookup_subtask_cap("ioi24", "nile", "01-equal") == 0.0

    def test_returns_subtask_score(self) -> None:
        server = _make_server_with_evaluator(
            {"nile": {"subtasks": {"01-equal": {"score": 6.0}, "02-permutation": {"score": 13.0}}}}
        )
        assert server._lookup_subtask_cap("ioi24", "nile", "01-equal") == 6.0
        assert server._lookup_subtask_cap("ioi24", "nile", "02-permutation") == 13.0

    def test_returns_zero_for_unknown_subtask(self) -> None:
        server = _make_server_with_evaluator({"nile": {"subtasks": {"01-equal": {"score": 6.0}}}})
        assert server._lookup_subtask_cap("ioi24", "nile", "unknown") == 0.0

    def test_swallows_evaluator_error(self) -> None:
        def _raise(*_, **__):
            raise ValueError("problem not found")

        server = _make_bare_server()
        server._evaluator = SimpleNamespace(get_problem_metadata=_raise)
        assert server._lookup_subtask_cap("ioi24", "nile", "01-equal") == 0.0

    def test_sum_tests_aggregation_uses_test_count(self) -> None:
        server = _make_server_with_evaluator(
            {"prob": {"subtasks": {"all": {"aggregation": "sum_tests", "test_names": ["t1", "t2", "t3"]}}}}
        )
        assert server._lookup_subtask_cap("comp", "prob", "all") == 3.0


class TestComputeMetrics:
    def test_empty_tasks_returns_zero_total(self, server_with_two_problems) -> None:
        metrics = server_with_two_problems.compute_metrics([])
        assert metrics["total_score"] == 0
        assert metrics["per_problem_subtask_scores"] == {}

    def test_sums_max_per_subtask_across_rollouts(self, server_with_two_problems) -> None:
        # Two rollouts for Nile pool to 6 + 13 = 19 (best subtask hit per row).
        rollout_a = _make_rollout("nile", "01-equal", {"01-equal": {"score": 6.0}, "02-permutation": {"score": 0.0}})
        rollout_b = _make_rollout(
            "nile", "02-permutation", {"01-equal": {"score": 0.0}, "02-permutation": {"score": 13.0}}
        )
        metrics = server_with_two_problems.compute_metrics([[rollout_a], [rollout_b]])
        assert metrics["total_score"] == 19
        per = metrics["per_problem_subtask_scores"]["nile"]
        assert per["total"] == {"score": 19.0, "max_score": 19.0}
        assert per["subtasks"]["01-equal"] == {"score": 6.0, "max_score": 6.0}
        assert per["subtasks"]["02-permutation"] == {"score": 13.0, "max_score": 13.0}

    def test_sums_across_problems(self, server_with_two_problems) -> None:
        nile_rollout = _make_rollout(
            "nile", "01-equal", {"01-equal": {"score": 6.0}, "02-permutation": {"score": 13.0}}
        )
        message_rollout = _make_rollout(
            "message", "01-len64", {"01-len64": {"score": 10.0}, "02-full": {"score": 0.0}}
        )
        metrics = server_with_two_problems.compute_metrics([[nile_rollout], [message_rollout]])
        # Nile 19 + Message 10 = 29
        assert metrics["total_score"] == 29
        assert set(metrics["per_problem_subtask_scores"].keys()) == {"nile", "message"}

    def test_falls_back_to_ioi_id_when_problem_id_missing(self, server_with_two_problems) -> None:
        rollout = {
            "ioi_id": "nile",
            "competition_id": "ioi24",
            "subtask": "01-equal",
            "extracted_code": "x",
            "details": {"test_case_results": {"01-equal": {"score": 6.0}}},
        }
        metrics = server_with_two_problems.compute_metrics([[rollout]])
        assert metrics["total_score"] == 6

    def test_pass_at_1_total_averages_rows_then_keeps_the_best_row(self, server_with_two_problems) -> None:
        # NeMo Skills' pass@1[avg-of-k] total: per row and subtask, the mean over that row's rollouts;
        # per subtask, the best row. Row 1 averages 6 on 01-equal and 0 on 02-permutation; row 2 averages
        # 4.5 and 6.5. Each row is best on a different subtask.
        row_1 = [
            _make_rollout("nile", "01-equal", {"01-equal": {"score": 6.0}, "02-permutation": {"score": 0.0}}),
            _make_rollout("nile", "01-equal", {"01-equal": {"score": 6.0}, "02-permutation": {"score": 0.0}}),
        ]
        row_2 = [
            _make_rollout("nile", "02-permutation", {"01-equal": {"score": 6.0}, "02-permutation": {"score": 13.0}}),
            _make_rollout("nile", "02-permutation", {"01-equal": {"score": 3.0}, "02-permutation": {"score": 0.0}}),
        ]
        metrics = server_with_two_problems.compute_metrics([row_1, row_2])

        assert metrics["pass@1[avg-of-2]/total_score"] == 6.0 + 6.5
        assert metrics["total_score"] == 19

    def test_total_score_keeps_partial_credit(self, server_with_two_problems) -> None:
        rollout = _make_rollout("nile", "01-equal", {"01-equal": {"score": 4.5}, "02-permutation": {"score": 0.0}})
        assert server_with_two_problems.compute_metrics([[rollout]])["total_score"] == 4.5

    def test_skips_rollouts_without_problem_id(self, server_with_two_problems) -> None:
        rollout = {"details": {"test_case_results": {"01-equal": {"score": 6.0}}}}
        metrics = server_with_two_problems.compute_metrics([[rollout]])
        assert metrics["total_score"] == 0


class TestGetKeyMetrics:
    def test_promotes_total_score(self, server_with_two_problems) -> None:
        agent_metrics = {
            "total_score": 123,
            "pass@1[avg-of-2]/accuracy": 0.5,
            "pass@1[avg-of-2]/total_score": 98.5,
            "pass@2/accuracy": 1.0,
        }
        key = server_with_two_problems.get_key_metrics(agent_metrics)
        assert key["total_score"] == 123
        assert key["pass@1[avg-of-2]/total_score"] == 98.5

    def test_omits_total_score_when_absent(self, server_with_two_problems) -> None:
        key = server_with_two_problems.get_key_metrics({})
        assert "total_score" not in key


class TestSandboxPath:
    """verify() wiring for the provider sandbox; the sandbox path itself is covered in test_sandbox_evaluator.py."""

    _EVALUATOR_CONFIG = {
        "test_batch_size": 4,
        "time_scale": 2.0,
        "run_all_tests": False,
        "grade_all_subtasks": True,
        "partial_credit": True,
    }

    def _sandbox_server(self) -> CompetitiveCodingChallengesResourcesServer:
        server = _make_server()
        evaluator = MagicMock()
        evaluator.load_metadata = AsyncMock()
        evaluator.config = {**self._EVALUATOR_CONFIG, "test_file": "metadata.json"}
        server._evaluator = evaluator
        return server

    def test_sandbox_provider_is_required(self) -> None:
        with pytest.raises(ValueError, match="sandbox_provider"):
            CompetitiveCodingChallengesResourcesServerConfig(
                host="0.0.0.0",
                port=8080,
                entrypoint="",
                name="competitive_coding_challenges",
                sandbox_config={"image": "x", "resources": {"cpu": 8}},
            )

    def test_sandbox_provider_requires_image(self) -> None:
        with pytest.raises(ValueError, match="sandbox_config.image is required"):
            _make_server(sandbox_config={"resources": {"cpu": 8}})

    def test_sandbox_provider_requires_cpu(self) -> None:
        with pytest.raises(ValueError, match="sandbox_config.resources.cpu is required"):
            _make_server(sandbox_config={"image": "x"})

    def test_setup_fails_for_an_unknown_sandbox_provider(self, monkeypatch) -> None:
        # verify() would otherwise score every sample 0.0 unmasked: the error is not a SandboxVerificationError.
        monkeypatch.setattr(ccc_app, "get_global_config_dict", lambda: {})
        server = _make_server(sandbox_provider={"opensandboxx": {}})
        server._sandbox_target = None
        with pytest.raises(ValueError, match="Unknown sandbox provider"):
            server.setup_webserver()

    def test_test_batch_size_must_fit_the_sandbox_cpus(self) -> None:
        with pytest.raises(ValueError, match="must not exceed sandbox_config.resources.cpu"):
            _make_server(sandbox_config={"image": "x", "resources": {"cpu": 4}}, test_batch_size=32)

    async def test_sandbox_results_are_scored(self, monkeypatch) -> None:
        calls = []

        async def _evaluate(entry, **kwargs):
            calls.append((entry, kwargs))
            return {"test_case_results": {"samples": {"score": 5.0, "outputs": []}}, "num_tests_run": 3}

        monkeypatch.setattr(ccc_app, "evaluate_in_sandbox", _evaluate)
        response = await self._sandbox_server().verify(_make_verify_request(subtask="samples", subtask_score=5.0))

        assert response.reward == 1.0 and not response.mask_sample
        assert response.num_tests_run == 3
        entry, kwargs = calls[0]
        assert (entry["competition_id"], entry["problem_id"], entry["subtask"]) == ("comp-1", "prob-1", "samples")
        assert kwargs["evaluator_config"] == self._EVALUATOR_CONFIG
        assert kwargs["metadata"] == {"nemo_gym_server": "competitive_coding_challenges"}

    async def test_infrastructure_failure_masks_the_sample(self, monkeypatch) -> None:
        async def _fail(entry, **kwargs):
            raise SandboxVerificationError(PROVIDER_UNAVAILABLE, "sandbox start failed: no capacity")

        monkeypatch.setattr(ccc_app, "evaluate_in_sandbox", _fail)
        response = await self._sandbox_server().verify(_make_verify_request())

        assert response.mask_sample is True
        assert response.failure_kind == PROVIDER_UNAVAILABLE
        assert response.failure_reason == "sandbox start failed: no capacity"
        assert response.reward == 0.0

    async def test_missing_provider_sdk_fails_loudly(self, monkeypatch) -> None:
        # A venv without nemo-gym[sandbox] must not score every sample 0.0.
        async def _fail(entry, **kwargs):
            raise ModuleNotFoundError("OpenSandbox SDK is required")

        monkeypatch.setattr(ccc_app, "evaluate_in_sandbox", _fail)
        with pytest.raises(ModuleNotFoundError, match="OpenSandbox SDK is required"):
            await self._sandbox_server().verify(_make_verify_request())

    async def test_row_without_competition_reads_its_problem_from_the_competition(self, monkeypatch) -> None:
        entries = []

        async def _evaluate(entry, **kwargs):
            entries.append(entry)
            return {"test_case_results": {"samples": {"score": 5.0, "outputs": []}}}

        monkeypatch.setattr(ccc_app, "evaluate_in_sandbox", _evaluate)
        server = self._sandbox_server()
        server._evaluator.problem_index = {"prob-1": {"comp-1": {}}}
        response = await server.verify(_make_verify_request(competition_id=None, subtask_score=5.0))

        assert response.reward == 1.0 and not response.mask_sample
        assert entries[0]["competition_id"] == "comp-1"

    async def test_unknown_problem_fails_before_any_sandbox(self, monkeypatch) -> None:
        async def _must_not_run(entry, **kwargs):
            raise AssertionError("no sandbox should be created for an unknown problem")

        monkeypatch.setattr(ccc_app, "evaluate_in_sandbox", _must_not_run)
        server = self._sandbox_server()
        server._evaluator.get_problem_metadata.side_effect = ValueError("Problem 'prob-1' not found in metadata.")
        response = await server.verify(_make_verify_request())

        assert response.reward == 0.0 and response.mask_sample
        assert response.failure_kind == "verifier_error"
        assert response.details == {"error": "Problem 'prob-1' not found in metadata."}


def test_log_appends_wait_for_another_workers_lock(tmp_path) -> None:
    """With several workers appending to one debug log, an append waits for a lock another process holds."""
    import fcntl
    import json
    import threading
    import time

    server = _make_server()
    log = tmp_path / "log.jsonl"
    other_worker = open(log, "a")
    fcntl.flock(other_worker, fcntl.LOCK_EX)
    released_at: list[float] = []

    def release() -> None:
        time.sleep(0.3)
        released_at.append(time.monotonic())
        other_worker.close()

    releaser = threading.Thread(target=release)
    releaser.start()
    asyncio.run(
        server._append_log_jsonl(
            log_path=str(log),
            competition_id="comp-1",
            problem_id="prob-1",
            subtask=None,
            generated_sequence="g",
            reward=1.0,
            details={},
        )
    )
    appended_at = time.monotonic()
    releaser.join()

    assert appended_at >= released_at[0]
    assert json.loads(log.read_text())["reward"] == 1.0


def test_log_appends_without_file_locks_still_write_the_record(tmp_path, monkeypatch) -> None:
    """A filesystem without file locks makes flock raise; the record is written anyway."""
    import errno
    import fcntl
    import json

    def no_locks(*args) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", no_locks)
    server = _make_server()
    log = tmp_path / "log.jsonl"
    asyncio.run(
        server._append_log_jsonl(
            log_path=str(log),
            competition_id="comp-1",
            problem_id="prob-1",
            subtask=None,
            generated_sequence="g",
            reward=1.0,
            details={},
        )
    )

    assert json.loads(log.read_text())["reward"] == 1.0
