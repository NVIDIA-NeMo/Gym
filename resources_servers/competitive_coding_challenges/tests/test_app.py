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
import gc
import json
import logging
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from omegaconf import OmegaConf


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
from environment_servers.single_agent_turn_legacy.app import SingleAgentTurnLegacyEnvironmentServerConfig
from nemo_gym import PARENT_DIR
from nemo_gym.client import ServerClient
from nemo_gym.config import AggregateMetricsRequest, GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.core import (
    PROVIDER_UNAVAILABLE,
    VERIFIER_ERROR,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.sandbox import AsyncSandbox, SandboxAccess, SandboxSpec
from nemo_gym.server_runtime import NG_SANDBOX_ACCESS_KEY, ResourcesSeedSessionRequest, ReverifyMode, SandboxGroupSpec
from nemo_gym.verification import SandboxVerificationError
from resources_servers.competitive_coding_challenges.app import (
    CompetitiveCodingChallengesResourcesServer,
    CompetitiveCodingChallengesResourcesServerConfig,
    CompetitiveCodingChallengesVerifyRequest,
)
from resources_servers.competitive_coding_challenges.ccc_eval import GRADED_ANSWER_KEY, SANDBOX_KILLS_KEY, CCCEvaluator
from resources_servers.competitive_coding_challenges.split_problem_metadata import split_problem_metadata


_SANDBOX_CONFIG = {
    "sandbox_provider": "sandbox",
    "sandbox_config": {"image": "ccc-verifier:test", "resources": {"cpu": 8}},
}


def _make_server(**config_overrides) -> CompetitiveCodingChallengesResourcesServer:
    config = CompetitiveCodingChallengesResourcesServerConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="competitive_coding_challenges",
        **{**_SANDBOX_CONFIG, **config_overrides},
    )
    server = CompetitiveCodingChallengesResourcesServer(
        config=config,
        server_client=MagicMock(spec=ServerClient),
    )
    return server


@pytest.fixture(autouse=True)
def configured_test_provider(monkeypatch):
    monkeypatch.setattr(ccc_app, "get_global_config_dict", lambda: {"sandbox": {"e2b": {}}})


def _grade_with(evaluator: MagicMock, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Return ``evaluator.eval_single``'s result from verify()'s sandbox call, as the in-sandbox evaluator would."""
    evaluator.load_metadata = AsyncMock()
    evaluator.config = {
        "test_batch_size": 4,
        "time_scale": 2.0,
        "run_all_tests": False,
        "grade_all_subtasks": False,
        "partial_credit": False,
    }

    async def _evaluate(entry, **kwargs):
        return await evaluator.eval_single(entry)

    monkeypatch.setattr(ccc_app, "evaluate_in_sandbox", _evaluate)
    return evaluator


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
    assert server.config.sandbox_provider == "sandbox"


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
    server: CompetitiveCodingChallengesResourcesServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _make_verify_request()
    evaluator = MagicMock()
    evaluator.eval_single = AsyncMock(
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
    server._evaluator = _grade_with(evaluator, monkeypatch)

    response = await server.verify(request)

    assert response.reward == 1.0
    assert response.name == "prob-1"
    evaluator.eval_single.assert_awaited_once_with(
        {
            "competition_id": "comp-1",
            "name": "prob-1",
            "problem_id": "prob-1",
            "subtask": "samples",
            "generation": "```cpp\nint main() { return 0; }\n```",
        }
    )
    # Once to find the problem before any sandbox starts, once for the subtask's points.
    assert [c.args for c in evaluator.get_problem_metadata.call_args_list] == [("prob-1", "comp-1")] * 2


@pytest.mark.asyncio
async def test_verify_partial_subtask_score_returns_zero_reward(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _make_server()
    request = _make_verify_request(subtask="sub1")
    evaluator = MagicMock()
    evaluator.eval_single = AsyncMock(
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
    server._evaluator = _grade_with(evaluator, monkeypatch)

    response = await server.verify(request)

    assert response.reward == 0.0
    assert response.mask_sample is False
    assert response.failure_kind is None
    # Once to find the problem before any sandbox starts, once for the subtask's points.
    assert [c.args for c in evaluator.get_problem_metadata.call_args_list] == [("prob-1", "comp-1")] * 2


@pytest.mark.asyncio
async def test_verify_full_problem_reward_requires_all_subtasks(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _make_server()
    request = _make_verify_request(subtask=None)
    evaluator = MagicMock()
    evaluator.eval_single = AsyncMock(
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
    server._evaluator = _grade_with(evaluator, monkeypatch)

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
async def test_verify_fraction_reward_counts_unique_passed_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _make_server(reward_mode="fraction")
    request = _make_verify_request(subtask=None)
    evaluator = MagicMock()
    evaluator.eval_single = AsyncMock(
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
    server._evaluator = _grade_with(evaluator, monkeypatch)

    response = await server.verify(request)

    assert response.reward == 0.5


@pytest.mark.asyncio
async def test_verify_returns_error_details_when_evaluator_fails(
    server: CompetitiveCodingChallengesResourcesServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _make_verify_request()
    evaluator = MagicMock()
    evaluator.eval_single = AsyncMock(side_effect=RuntimeError("boom"))
    server._evaluator = _grade_with(evaluator, monkeypatch)

    response = await server.verify(request)

    assert response.reward == 0.0
    assert response.details == {"error": "boom"}
    assert response.mask_sample is True
    assert response.failure_kind == "verifier_error"
    assert response.failure_reason == "boom"


@pytest.mark.asyncio
async def test_verify_emits_the_extracted_code_that_aggregation_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    # compute_metrics counts a missing `extracted_code` as no_answer, so verify must emit it for submitted code.
    server = _make_server()
    evaluator = MagicMock()
    evaluator.eval_single = AsyncMock(return_value={"test_case_results": {}})
    server._evaluator = _grade_with(evaluator, monkeypatch)

    response = await server.verify(_make_verify_request())

    assert response.model_dump()["extracted_code"] == "int main() { return 0; }\n"
    metrics = server.compute_metrics([[response.model_dump()]])
    assert metrics["pass@1/no_answer"] == 0.0


@pytest.mark.asyncio
async def test_verify_overwrites_extracted_code_already_on_the_request(monkeypatch: pytest.MonkeyPatch) -> None:
    # The request model allows extra fields; one carrying `extracted_code` must not collide with the computed value.
    server = _make_server()
    evaluator = MagicMock()
    evaluator.eval_single = AsyncMock(return_value={"test_case_results": {}})
    server._evaluator = _grade_with(evaluator, monkeypatch)
    request = CompetitiveCodingChallengesVerifyRequest.model_validate(
        {**_make_verify_request().model_dump(), "extracted_code": "stale"}
    )

    response = await server.verify(request)

    assert response.model_dump()["extracted_code"] == "int main() { return 0; }\n"


@pytest.mark.asyncio
async def test_verify_reports_an_empty_answer_as_no_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _make_server()
    evaluator = MagicMock()
    evaluator.eval_single = AsyncMock(return_value={"test_case_results": {}})
    server._evaluator = _grade_with(evaluator, monkeypatch)

    response = await server.verify(_make_verify_request(text=""))

    assert response.model_dump()["extracted_code"] is None
    assert server.compute_metrics([[response.model_dump()]])["pass@1/no_answer"] == 100.0


@pytest.mark.asyncio
async def test_verify_reports_an_empty_code_block_as_no_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _make_server()
    evaluator = MagicMock()
    evaluator.eval_single = AsyncMock(return_value={"test_case_results": {}})
    server._evaluator = _grade_with(evaluator, monkeypatch)

    response = await server.verify(_make_verify_request(text="Here it is:\n```cpp\n  \n```"))

    assert response.model_dump()["extracted_code"] is None
    assert server.compute_metrics([[response.model_dump()]])["pass@1/no_answer"] == 100.0


@pytest.mark.asyncio
async def test_verify_votes_on_the_answer_the_evaluator_graded(monkeypatch: pytest.MonkeyPatch) -> None:
    # SIMULATION problems grade the last ```txt block; voting on a ```cpp block or the whole text would split
    # identical answers wrapped in different explanations (review on #5336).
    server = _make_server()
    evaluator = MagicMock()
    evaluator.eval_single = AsyncMock(
        side_effect=lambda _entry: {"test_case_results": {}, GRADED_ANSWER_KEY: "MOVE\n"}
    )
    server._evaluator = _grade_with(evaluator, monkeypatch)
    texts = ["First idea.\n```txt\nMOVE\n```", "Another explanation.\n```txt\nMOVE\n```"]

    responses = [(await server.verify(_make_verify_request(text=text))).model_dump() for text in texts]

    assert [r["extracted_code"] for r in responses] == ["MOVE\n", "MOVE\n"]
    assert all(GRADED_ANSWER_KEY not in r["details"] for r in responses)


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
    """verify() wiring for the sandbox; the sandbox path itself is covered in test_sandbox_evaluator.py."""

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

    @pytest.mark.parametrize("overrides", [{}, {"sandbox_provider": None}], ids=["missing", "null"])
    def test_a_config_without_a_sandbox_provider_is_rejected(self, overrides) -> None:
        # There is no other place to grade, so a config without a provider must not start.
        config = {"host": "0.0.0.0", "port": 8080, "entrypoint": "", "name": "competitive_coding_challenges"}
        with pytest.raises(ValueError):
            CompetitiveCodingChallengesResourcesServerConfig(
                **config, sandbox_config=_SANDBOX_CONFIG["sandbox_config"], **overrides
            )

    def test_sandbox_provider_requires_image(self) -> None:
        with pytest.raises(ValueError, match="sandbox_config.image is required"):
            _make_server(sandbox_config={"resources": {"cpu": 8}})

    def test_sandbox_provider_requires_cpu(self) -> None:
        with pytest.raises(ValueError, match="sandbox_config.resources.cpu is required"):
            _make_server(sandbox_config={"image": "x"})

    def test_setup_fails_for_an_unknown_sandbox_provider(self, monkeypatch) -> None:
        # verify() would otherwise mask every sample as a verifier error.
        monkeypatch.setattr(ccc_app, "get_global_config_dict", lambda: {})
        server = _make_server(sandbox_provider={"opensandboxx": {}})
        with pytest.raises(ValueError, match="Unknown sandbox provider"):
            server.setup_webserver()

    def test_setup_refuses_enroot_for_a_separate_verifier(self) -> None:
        server = _make_server(sandbox_provider={"enroot": {}})
        with pytest.raises(ValueError, match="cannot apply network 'no_network'"):
            server.setup_webserver()

    def test_setup_refuses_the_local_provider(self) -> None:
        # The local provider runs commands on the server's host, which is exactly what this server must not do.
        server = _make_server(sandbox_provider={"local": {}})
        with pytest.raises(ValueError, match="cannot apply network 'no_network'"):
            server.setup_webserver()

    def test_setup_fails_without_a_provider_config(self, monkeypatch) -> None:
        # The shipped config names `sandbox`; without a provider config that binds it, the server must not start.
        monkeypatch.setattr(ccc_app, "get_global_config_dict", lambda: {})
        server = _make_server()
        with pytest.raises(ValueError, match="'sandbox' is not defined in the merged config"):
            server.setup_webserver()

    @pytest.mark.parametrize("paired_cpu, refused", [(4, True), ("8", False)], ids=["too_few", "enough"])
    def test_setup_refuses_a_paired_verifier_group_with_fewer_cpus_than_a_test_batch(
        self, monkeypatch, paired_cpu, refused
    ) -> None:
        """The runner would refuse every grade in such a group, masking every row only after its generation ran."""
        environment = {
            "resources_server": {"type": "resources_servers", "name": "competitive_coding_challenges"},
            "verifier_sandbox": {"provider": "sandbox", "resources": {"cpu": paired_cpu}},
        }
        configs = {
            "sandbox": {"e2b": {}},
            "ioi_environment_server": {"environment_servers": {"single_agent_turn_legacy": environment}},
        }
        monkeypatch.setattr(ccc_app, "get_global_config_dict", lambda: configs)
        monkeypatch.setattr(ccc_app, "_resolve_test_file", lambda path: path)
        monkeypatch.setattr(ccc_app, "CCCEvaluator", MagicMock())
        server = _make_server(test_batch_size=8)

        if refused:
            with pytest.raises(ValueError, match=r"verifier group with 4 CPUs, fewer than test_batch_size \(8\)"):
                server.setup_webserver()
        else:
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
        assert kwargs["config"].provider_options["network_policy"] == {"defaultAction": "deny", "egress": []}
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


# ---------------------------------------------------------------------------
# The verifier group an Environment Server lends /verify
# ---------------------------------------------------------------------------

_ACCESS = {
    "connection": {"kind": "direct", "provider_config_ref": "sandbox", "descriptor": {"sandbox_id": "attempt-1"}},
    "workdir": "/tmp/ccc_verify",
}

# One toy problem whose "compile" copies the source and whose run.sh passes a test when the source names its expected
# output, so the real runner grades without a compiler on the test host.
_TOY_PROBLEM = {
    "competition_id": "comp-1",
    "metadata": {
        "prob-1": {
            "name": "prob-1",
            "compile": "#!/bin/bash\ncp graders/prob-1.cpp compiled_solution\n",
            "run": (
                "#!/bin/bash\n"
                'expected=$(tr -d "\\n" < correct_output.txt)\n'
                'if grep -q "answer=$expected" compiled_solution; then echo 1; else echo 0; fi\n'
            ),
            "grader_files": [["graders/grader_config.json", json.dumps({"task_type": "Batch"})]],
            "subtasks": {
                "samples": {"aggregation": "min", "score": 5.0, "score_precision": 0, "test_names": ["t1", "t2"]}
            },
            "all_tests": {"t1": {"input": "2 3\n", "output": "5\n"}, "t2": {"input": "10 20\n", "output": "30\n"}},
        }
    },
}


def _lent_request(text: str = "```cpp\nint main() { return 0; }\n```", sandbox_id: str = "attempt-1", **kwargs):
    access = {**_ACCESS, "connection": {**_ACCESS["connection"], "descriptor": {"sandbox_id": sandbox_id}}}
    body = _make_verify_request(text=text, **kwargs).model_dump(mode="json")
    return CompetitiveCodingChallengesVerifyRequest.model_validate(body | {NG_SANDBOX_ACCESS_KEY: access})


class _LentSandbox:
    """Stands in for the BorrowedSandbox that borrow() returns; records whether its client was released."""

    def __init__(self, disconnect_error: Exception | None = None) -> None:
        self.disconnected = 0
        self._disconnect_error = disconnect_error

    async def disconnect(self) -> None:
        self.disconnected += 1
        if self._disconnect_error is not None:
            raise self._disconnect_error


def _no_fresh_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fresh(*_args, **_kwargs):
        raise AssertionError("a lent group was given, so no sandbox of this server's own may start")

    monkeypatch.setattr(ccc_app, "evaluate_in_sandbox", _fresh)


class TestLentVerifierGroup:
    """verify() in the group the Environment Server starts and lends, and its fallback when none is lent."""

    _RESULT = {"test_case_results": {"samples": {"score": 5.0, "outputs": []}}, "num_tests_run": 2}

    def _server(self, **overrides) -> CompetitiveCodingChallengesResourcesServer:
        server = _make_server(**overrides)
        evaluator = MagicMock()
        evaluator.load_metadata = AsyncMock()
        evaluator.config = dict(TestSandboxPath._EVALUATOR_CONFIG)
        server._evaluator = evaluator
        return server

    def test_the_seed_declares_a_separate_verifier_from_the_grading_image_and_work_dir(self) -> None:
        """The Environment Server starts the verifier's group from whatever image and work_dir this server grades
        with."""
        server = _make_server(sandbox_config={"image": "registry.example/ccc-grader:1", "resources": {"cpu": 8}})
        server.config.sandbox_config.work_dir = "/srv/grade"

        declaration = server.sandbox_declaration(MagicMock(spec=ResourcesSeedSessionRequest))

        assert declaration == {
            "sandbox_group": SandboxGroupSpec(image="registry.example/ccc-grader:1", workdir="/srv/grade"),
            "verifier_mode": "separate",
        }

    @pytest.mark.parametrize(
        ("config_path", "prefix"),
        [
            (
                "resources_servers/competitive_coding_challenges/configs/competitive_coding_challenges.yaml",
                "competitive_coding_challenges",
            ),
            ("benchmarks/ioi/config.yaml", "ioi"),
            ("benchmarks/ioi26/config.yaml", "ioi26"),
        ],
        ids=["ccc", "ioi", "ioi26"],
    )
    def test_the_shipped_pairings_lend_a_verifier_group_that_grades_like_the_servers_own(
        self, config_path: str, prefix: str
    ) -> None:
        """Each pairing, as Gym resolves it (the IOI benchmarks rename theirs through _inherit_from), starts only a
        verifier group that the Environment Server accepts, that the runner's CPU check passes, and that carries the
        resources and labels of the Resources Server it is paired with."""
        resolved = GlobalConfigDictParser().parse(
            GlobalConfigDictParserConfig(
                initial_global_config_dict=OmegaConf.merge(
                    GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT, OmegaConf.load(GYM_ROOT / config_path)
                ),
                skip_load_from_cli=True,
                skip_load_from_dotenv=True,
                offline=True,
            )
        )
        pairing = OmegaConf.to_container(
            resolved[f"{prefix}_environment_server"].environment_servers.single_agent_turn_legacy, resolve=True
        )
        config = SingleAgentTurnLegacyEnvironmentServerConfig(
            **{**pairing, "name": f"{prefix}_environment_server", "host": "127.0.0.1", "port": 8000}
        )
        grader = OmegaConf.to_container(
            resolved[f"{prefix}_resources_server"].resources_servers.competitive_coding_challenges, resolve=True
        )

        # Only the verifier's group starts, on the provider the server grades with when nothing is lent.
        assert config.sandbox_config is None and config.verifier_sandbox is not None
        assert config.verifier_sandbox.provider == grader["sandbox_provider"]
        # A tool grant would make the Environment Server refuse the verifier-only placement at seed.
        assert not config.resources_tool_transports
        # The runner refuses a group with fewer CPUs than test_batch_size.
        assert config.verifier_sandbox.resources["cpu"] >= grader["test_batch_size"]
        # A grade in the lent group runs on what a fresh sandbox of this server's gets, with its labels.
        assert config.verifier_sandbox.resources == grader["sandbox_config"]["resources"]
        assert config.verifier_sandbox.metadata == grader["sandbox_config"]["metadata"]
        # Admission is bounded, and an episode over the cap waits instead of failing at once.
        assert config.max_concurrent_episodes is not None and config.queue_timeout_seconds is not None

    async def test_reverify_grades_again_without_force(self) -> None:
        # gym eval reverify lends no sandbox and refuses a server that does not report stateless, so a kept answer is
        # graded again through the fallback to this server's own sandbox.
        assert await _make_server().get_reverify_mode() == ReverifyMode.STATELESS

    def test_the_access_is_read_from_the_wire_key_and_never_dumped(self) -> None:
        request = _lent_request()
        assert request.ng_sandbox_access == SandboxAccess.model_validate(_ACCESS)
        assert NG_SANDBOX_ACCESS_KEY not in request.model_dump()
        assert NG_SANDBOX_ACCESS_KEY not in json.loads(request.model_dump_json())

    async def test_verify_grades_in_the_lent_group_with_the_real_runner(self, tmp_path, monkeypatch) -> None:
        """The lent group gets the runner and grades the submission there; this server starts no sandbox."""
        test_file = tmp_path / "metadata.json"
        test_file.write_text(json.dumps(_TOY_PROBLEM))
        split_problem_metadata(str(test_file), tmp_path / "problems")
        group_dir = tmp_path / "group"
        server = _make_server(
            test_batch_size=1,
            sandbox_config={
                "image": "ccc-verifier:test",
                "resources": {"cpu": 4},
                "python": sys.executable,
                "problem_data_dir": str(tmp_path / "problems"),
                "exec_timeout_s": 60,
                "work_dir": str(group_dir),
            },
        )
        # One test at a time: the runner refuses a sandbox with fewer CPUs than test_batch_size, and this one is the host.
        server._evaluator = CCCEvaluator(
            {
                "test_file": str(test_file),
                **TestSandboxPath._EVALUATOR_CONFIG,
                "test_batch_size": 1,
                "grade_all_subtasks": False,
            }
        )

        class _Held(AsyncSandbox):
            disconnected = 0

            async def disconnect(self) -> None:
                type(self).disconnected += 1

        held = _Held({"local": {}})
        await held.start(SandboxSpec())
        borrowed = []

        async def _borrow(access):
            borrowed.append(access)
            return held

        monkeypatch.setattr(ccc_app, "borrow", _borrow)
        _no_fresh_sandbox(monkeypatch)
        try:
            right = await server.verify(_lent_request("```cpp\n// answer=5 answer=30\n```", subtask_score=5.0))
            wrong = await server.verify(_lent_request("```cpp\n// answer=5\n```", subtask_score=5.0))
            # Its owner stops it: the grades leave it running.
            assert (await held.exec("true")).return_code == 0
        finally:
            await held.stop()

        assert (right.reward, right.mask_sample, right.num_tests_run) == (1.0, False, 2)
        assert (wrong.reward, wrong.mask_sample) == (0.0, False)
        assert borrowed == [SandboxAccess.model_validate(_ACCESS)] * 2
        assert _Held.disconnected == 2
        # Each grade ran in its own directory under sandbox_config.work_dir, after locking the group's lock file.
        assert len([path for path in group_dir.iterdir() if path.is_dir()]) == 2
        assert (group_dir / ".grade.lock").exists()
        assert NG_SANDBOX_ACCESS_KEY not in right.model_dump()

    async def test_the_lent_grade_gets_the_entry_and_scoring_flags_of_a_fresh_one(self, monkeypatch) -> None:
        lent_calls, fresh_calls = [], []

        async def _lent(sandbox, entry, **kwargs):
            lent_calls.append((sandbox, entry, kwargs))
            return self._RESULT

        async def _fresh(entry, **kwargs):
            fresh_calls.append((entry, kwargs))
            return self._RESULT

        sandbox = _LentSandbox()

        async def _borrow(access):
            return sandbox

        monkeypatch.setattr(ccc_app, "borrow", _borrow)
        monkeypatch.setattr(ccc_app, "evaluate_in_lent_sandbox", _lent)
        monkeypatch.setattr(ccc_app, "evaluate_in_sandbox", _fresh)
        server = self._server()

        lent = await server.verify(_lent_request(subtask_score=5.0))
        own = await server.verify(_make_verify_request(subtask_score=5.0))

        assert (lent.reward, own.reward) == (1.0, 1.0)
        [(lent_sandbox, lent_entry, lent_kwargs)] = lent_calls
        [(own_entry, own_kwargs)] = fresh_calls
        assert lent_sandbox is sandbox and lent_entry == own_entry
        assert lent_kwargs == {"evaluator_config": own_kwargs["evaluator_config"], "config": own_kwargs["config"]}
        assert sandbox.disconnected == 1

    async def test_a_lent_group_that_cannot_be_borrowed_is_masked_as_provider_unavailable(self, monkeypatch) -> None:
        async def _borrow(access):
            raise RuntimeError("provider 'docker' cannot reconnect")

        monkeypatch.setattr(ccc_app, "borrow", _borrow)
        _no_fresh_sandbox(monkeypatch)

        response = await self._server().verify(_lent_request())

        assert (response.mask_sample, response.failure_kind, response.reward) == (True, PROVIDER_UNAVAILABLE, 0.0)
        assert "borrowing the lent sandbox failed" in response.failure_reason

    async def test_a_missing_provider_sdk_fails_the_request_instead_of_masking_every_row(self, monkeypatch) -> None:
        async def _borrow(access):
            raise ImportError("no provider SDK")

        monkeypatch.setattr(ccc_app, "borrow", _borrow)
        with pytest.raises(ImportError):
            await self._server().verify(_lent_request())

    async def test_a_failed_release_keeps_the_grade(self, monkeypatch, caplog) -> None:
        sandbox = _LentSandbox(disconnect_error=TimeoutError())

        async def _borrow(access):
            return sandbox

        async def _grade(*_args, **_kwargs):
            return self._RESULT

        monkeypatch.setattr(ccc_app, "borrow", _borrow)
        monkeypatch.setattr(ccc_app, "evaluate_in_lent_sandbox", _grade)

        response = await self._server().verify(_lent_request(subtask_score=5.0))

        assert (response.reward, response.mask_sample) == (1.0, False)
        assert sandbox.disconnected == 1
        assert "could not release its client" in caplog.text

    async def test_grades_in_one_lent_group_run_one_at_a_time(self, monkeypatch) -> None:
        """A /verify resent after a dropped connection must not run its tests beside the first's."""
        running, peak, overlap = {}, {}, []

        async def _borrow(access):
            sandbox = _LentSandbox()
            sandbox.sandbox_id = access.connection.descriptor["sandbox_id"]
            return sandbox

        async def _grade(sandbox, *_args, **_kwargs):
            running[sandbox.sandbox_id] = running.get(sandbox.sandbox_id, 0) + 1
            peak[sandbox.sandbox_id] = max(peak.get(sandbox.sandbox_id, 0), running[sandbox.sandbox_id])
            overlap.append(sum(running.values()))
            await asyncio.sleep(0.05)
            running[sandbox.sandbox_id] -= 1
            return self._RESULT

        monkeypatch.setattr(ccc_app, "borrow", _borrow)
        monkeypatch.setattr(ccc_app, "evaluate_in_lent_sandbox", _grade)
        server = self._server()
        await asyncio.wait_for(
            asyncio.gather(*(server.verify(_lent_request(sandbox_id=name)) for name in ("a-1", "a-1", "a-2"))),
            timeout=10,
        )

        # The two grades in a-1's group ran one after the other; a-2's did not wait for them.
        assert peak == {"a-1": 1, "a-2": 1}
        assert max(overlap) == 2
        gc.collect()
        # No lock outlives the grades that held it.
        assert len(server._lent_sandbox_locks) == 0

    async def test_a_grade_that_waits_for_its_group_holds_no_slot(self, monkeypatch) -> None:
        """A /verify resent for a busy group waits for the group without a slot, so another group's grade does not
        wait behind it."""
        first_running, release, started = asyncio.Event(), asyncio.Event(), []

        async def _borrow(access):
            sandbox = _LentSandbox()
            sandbox.sandbox_id = access.connection.descriptor["sandbox_id"]
            return sandbox

        async def _grade(sandbox, *_args, **_kwargs):
            started.append(sandbox.sandbox_id)
            if len(started) == 1:
                first_running.set()
                await release.wait()
            return self._RESULT

        monkeypatch.setattr(ccc_app, "borrow", _borrow)
        monkeypatch.setattr(ccc_app, "evaluate_in_lent_sandbox", _grade)
        server = self._server(num_parallel_requests=2)
        first = asyncio.create_task(server.verify(_lent_request(sandbox_id="a-1")))
        await asyncio.wait_for(first_running.wait(), timeout=5)
        resent = asyncio.create_task(server.verify(_lent_request(sandbox_id="a-1")))
        for _ in range(20):  # let the resent /verify reach a-1's lock
            await asyncio.sleep(0)
        try:
            # Two slots: the first grade holds one, and a-2 takes the other while the resent one waits.
            await asyncio.wait_for(server.verify(_lent_request(sandbox_id="a-2")), timeout=5)
            assert started == ["a-1", "a-2"]
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(first, resent), timeout=5)
        assert started == ["a-1", "a-2", "a-1"]

    @pytest.mark.parametrize("lent", [True, False], ids=["lent", "own"])
    async def test_num_parallel_requests_bounds_grades_in_lent_groups_and_own_sandboxes(self, monkeypatch, lent):
        """Tests run under wall-clock limits, so grades at once stay bounded on both paths."""
        running, peak = [0], [0]

        async def _grade(*_args, **_kwargs):
            running[0] += 1
            peak[0] = max(peak[0], running[0])
            await asyncio.sleep(0.02)
            running[0] -= 1
            return self._RESULT

        async def _borrow(access):
            return _LentSandbox()

        monkeypatch.setattr(ccc_app, "borrow", _borrow)
        monkeypatch.setattr(ccc_app, "evaluate_in_lent_sandbox", _grade)
        monkeypatch.setattr(ccc_app, "evaluate_in_sandbox", _grade)
        server = self._server(num_parallel_requests=3)
        requests = [_lent_request(sandbox_id=f"a-{i}") if lent else _make_verify_request() for i in range(10)]

        await asyncio.wait_for(asyncio.gather(*(server.verify(request) for request in requests)), timeout=10)

        assert peak[0] == server.config.num_parallel_requests == 3

    async def test_a_cancelled_lent_grade_releases_its_client_lock_and_slot(self, monkeypatch) -> None:
        """A /verify whose client went away releases what it held, so a resent /verify grades at once."""
        lent, started = [], asyncio.Event()

        async def _borrow(access):
            lent.append(_LentSandbox())
            return lent[-1]

        async def _stuck(*_args, **_kwargs):
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(ccc_app, "borrow", _borrow)
        monkeypatch.setattr(ccc_app, "evaluate_in_lent_sandbox", _stuck)
        server = self._server(num_parallel_requests=2)
        task = asyncio.create_task(server.verify(_lent_request()))
        await asyncio.wait_for(started.wait(), timeout=5)

        task.cancel()
        await asyncio.wait([task], timeout=5)

        assert task.cancelled()
        del task
        gc.collect()  # a cancelled task that is still referenced keeps its lock alive
        assert [sandbox.disconnected for sandbox in lent] == [1]
        assert len(server._lent_sandbox_locks) == 0

        # Every slot is free again: num_parallel_requests grades run at once, the resent one among them.
        running, all_running = [], asyncio.Event()

        async def _together(sandbox, *_args, **_kwargs):
            running.append(sandbox)
            if len(running) == server.config.num_parallel_requests:
                all_running.set()
            await all_running.wait()
            return self._RESULT

        monkeypatch.setattr(ccc_app, "evaluate_in_lent_sandbox", _together)
        await asyncio.wait_for(
            asyncio.gather(server.verify(_lent_request()), server.verify(_lent_request(sandbox_id="attempt-2"))),
            timeout=5,
        )

    @pytest.mark.parametrize("lent", [True, False], ids=["lent", "own"])
    async def test_a_failed_grade_names_the_sandbox_it_used(self, monkeypatch, caplog, lent) -> None:
        async def _down(*_args, **_kwargs):
            raise SandboxVerificationError(VERIFIER_ERROR, "runner failed")

        async def _borrow(access):
            return _LentSandbox()

        monkeypatch.setattr(ccc_app, "borrow", _borrow)
        monkeypatch.setattr(ccc_app, "evaluate_in_lent_sandbox", _down)
        monkeypatch.setattr(ccc_app, "evaluate_in_sandbox", _down)

        with caplog.at_level(logging.WARNING, logger=ccc_app.LOG.name):
            response = await self._server().verify(_lent_request() if lent else _make_verify_request())

        assert (response.mask_sample, response.failure_kind) == (True, VERIFIER_ERROR)
        [message] = [record.getMessage() for record in caplog.records if "sandbox verification" in record.getMessage()]
        placement, other = ("(lent)", "(own)") if lent else ("(own)", "(lent)")
        assert placement in message and other not in message
        assert "prob-1" in message and VERIFIER_ERROR in message and "runner failed" in message

    @pytest.mark.parametrize("lent", [True, False], ids=["lent", "own"])
    async def test_a_grade_the_sandbox_killed_in_is_scored_as_graded_and_warned_about(
        self, monkeypatch, caplog, lent
    ) -> None:
        """A kill or refused fork during a grade changes nothing in the row: the official judge scores a submission
        that forks or allocates until refused 0 too. The server only warns, since a sandbox too small for the grade
        fails correct code the same way."""
        kills = {"pids.events max": 3, "memory.events oom_kill": 1}
        results = iter([self._RESULT, {**self._RESULT, SANDBOX_KILLS_KEY: kills}])

        async def _graded(*_args, **_kwargs):
            return dict(next(results))

        async def _borrow(access):
            return _LentSandbox()

        monkeypatch.setattr(ccc_app, "borrow", _borrow)
        monkeypatch.setattr(ccc_app, "evaluate_in_lent_sandbox", _graded)
        monkeypatch.setattr(ccc_app, "evaluate_in_sandbox", _graded)
        server = self._server()
        request = _lent_request() if lent else _make_verify_request()

        with caplog.at_level(logging.WARNING, logger=ccc_app.LOG.name):
            plain = await server.verify(request)
            assert "process slots" not in caplog.text
            killed = await server.verify(request)

        assert killed.model_dump() == plain.model_dump()
        assert (killed.mask_sample, killed.failure_kind) == (False, None) and killed.reward > 0
        [message] = [record.getMessage() for record in caplog.records if "process slots" in record.getMessage()]
        assert f"the {'lent' if lent else 'own'} sandbox that graded problem prob-1" in message
        assert "(memory.events oom_kill +1, pids.events max +3)" in message and "correct code 0" in message

    async def test_aggregate_metrics_count_masked_rows_by_failure_kind(self) -> None:
        """Masked rows never reach compute_metrics, so a sandbox outage shows only in these counts."""

        def row(task: int, rollout: int, reward: float, failure_kind: str | None = None, masked: bool = True) -> dict:
            return {
                "_ng_task_index": task,
                "_ng_rollout_index": rollout,
                "reward": reward,
                "problem_id": "prob-1",
                "details": {"test_case_results": {"samples": {"score": 5.0 * reward, "outputs": []}}},
                "extracted_code": "int main() {}",
                **({"mask_sample": masked, "failure_kind": failure_kind} if failure_kind else {}),
            }

        rows = [
            row(0, 0, 1.0),
            row(0, 1, 0.0),
            row(1, 0, 0.0, PROVIDER_UNAVAILABLE),
            row(1, 1, 0.0, PROVIDER_UNAVAILABLE),
            row(2, 0, 0.0, VERIFIER_ERROR),
            # Scored, though it names a kind: it is in the scores, not in the masked counts.
            row(3, 0, 0.0, VERIFIER_ERROR, masked=False),
        ]

        metrics = await _make_bare_server().aggregate_metrics(AggregateMetricsRequest(verify_responses=rows))

        agent = metrics.agent_metrics
        assert {key: value for key, value in agent.items() if key.startswith("masked/")} == {
            "masked/provider_unavailable_count": 2,
            "masked/verifier_error_count": 1,
        }
        assert agent["coverage/masked_rollouts"] == 3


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
