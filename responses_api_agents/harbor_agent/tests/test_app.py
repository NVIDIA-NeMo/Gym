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
import io
import json
import pickle
import tarfile
import tempfile
from asyncio import Semaphore
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from nemo_gym.config import AggregateMetricsRequest
from nemo_gym.core import (
    ModelCallSampling,
    NeMoGymResponseCreateParamsNonStreaming,
    RequestFailureLog,
    encode_model_sampling,
)
from nemo_gym.sandbox import SandboxExecResult, SandboxHandle, SandboxSpec, SandboxStatus, register_provider
from responses_api_agents.harbor_agent.app import (
    HarborAgent,
    HarborAgentConfig,
    HarborRunRequest,
    run_harbor_job,
)
from responses_api_agents.harbor_agent.utils import HarborAgentUtils


# ---------------------------------------------------------------------------
# Trajectory / step builders
# ---------------------------------------------------------------------------

_DEFAULT_AGENT_META = {"name": "terminus-2", "version": "2.0.0", "model_name": "hosted_vllm/test_model"}


def _make_step_user(step_id: int, message: str) -> Dict[str, Any]:
    return {"step_id": step_id, "source": "user", "message": message}


def _make_step_agent(
    step_id: int,
    message: str,
    *,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    observation_content: str = "",
    reasoning_content: Optional[str] = None,
    prompt_token_ids: Optional[List[int]] = None,
    completion_token_ids: Optional[List[int]] = None,
    logprobs: Optional[List[float]] = None,
    prompt_tokens: int = 500,
    completion_tokens: int = 100,
    metrics_extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    step: Dict[str, Any] = {
        "step_id": step_id,
        "source": "agent",
        "model_name": "hosted_vllm/test_model",
        "message": message,
    }
    if reasoning_content is not None:
        step["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        step["tool_calls"] = tool_calls
    step["observation"] = {"results": [{"content": observation_content}]}
    metrics: Dict[str, Any] = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
    if prompt_token_ids is not None:
        metrics["prompt_token_ids"] = prompt_token_ids
    if completion_token_ids is not None:
        metrics["completion_token_ids"] = completion_token_ids
    if logprobs is not None:
        metrics["logprobs"] = logprobs
    if metrics_extra is not None:
        metrics["extra"] = metrics_extra
    step["metrics"] = metrics
    return step


def _make_trajectory(
    steps: List[Dict[str, Any]],
    session_id: str = "test-session",
    total_prompt: int = 1200,
    total_completion: int = 180,
) -> Dict[str, Any]:
    return {
        "schema_version": "ATIF-v1.5",
        "session_id": session_id,
        "agent": _DEFAULT_AGENT_META,
        "steps": steps,
        "final_metrics": {
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_cached_tokens": 0,
        },
    }


def _bash_tool_call(call_id: str, keystrokes: str, duration: float = 0.1) -> Dict[str, Any]:
    return {
        "tool_call_id": call_id,
        "function_name": "bash_command",
        "arguments": {"keystrokes": keystrokes, "duration": duration},
    }


def _raw_msg(analysis: str, plan: str, commands: list, task_complete: bool = False) -> str:
    return json.dumps({"analysis": analysis, "plan": plan, "commands": commands, "task_complete": task_complete})


# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------

DEFAULT_TRIAL_RESULT = {
    "task_name": "test_task_123",
    "agent_result": {"n_input_tokens": 100, "n_output_tokens": 50, "rollout_details": []},
    "verifier_result": {"rewards": {"reward": 1.0}},
}

_USER_STEP = _make_step_user(1, "You are an AI assistant. Solve this task:\nFix the bug in foo.py.")

DEFAULT_TRAJECTORY = _make_trajectory(
    steps=[
        _USER_STEP,
        _make_step_agent(
            2,
            "Analysis: I will look at foo.py.\nPlan: Read the file and fix the bug.",
            reasoning_content="Hidden reasoning step 1.",
            tool_calls=[_bash_tool_call("call_0_1", "cat foo.py\n")],
            observation_content="def foo():\n    return 1 + '2'\n",
            prompt_token_ids=[100, 101, 102],
            completion_token_ids=[200, 201, 202],
            logprobs=[-0.01, -0.02, -0.03],
        ),
        _make_step_agent(
            3,
            "Analysis: Found the bug. Fixing it now.\nPlan: Change '2' to 2.",
            reasoning_content="Hidden reasoning step 2.",
            tool_calls=[_bash_tool_call("call_1_1", "sed -i 's/+ '2'/+ 2/' foo.py\n")],
            prompt_tokens=700,
            completion_tokens=80,
            prompt_token_ids=[103, 104, 105],
            completion_token_ids=[203, 204, 205],
            logprobs=[-0.04, -0.05],
        ),
    ],
)

TRAJECTORY_RAW_CONTENT = _make_trajectory(
    steps=[
        _USER_STEP,
        _make_step_agent(
            2,
            _raw_msg(
                "I will look at foo.py.",
                "Read the file and fix the bug.",
                [{"keystrokes": "cat foo.py\n", "duration": 0.1}],
            ),
            observation_content="def foo():\n    return 1 + '2'\n",
            prompt_token_ids=[100, 101, 102],
            completion_token_ids=[200, 201, 202],
            logprobs=[-0.01, -0.02, -0.03],
        ),
        _make_step_agent(
            3,
            _raw_msg(
                "Found the bug. Fixing it now.",
                "Change '2' to 2.",
                [{"keystrokes": "sed -i 's/+ '2'/+ 2/' foo.py\n", "duration": 0.1}],
                task_complete=True,
            ),
            prompt_tokens=700,
            completion_tokens=80,
            prompt_token_ids=[103, 104, 105],
            completion_token_ids=[203, 204, 205],
            logprobs=[-0.04, -0.05],
        ),
    ],
)

TRAJECTORY_RAW_CONTENT_MULTI_CMD = _make_trajectory(
    steps=[
        _make_step_user(1, "Create hello.txt with Hello, world!"),
        _make_step_agent(
            2,
            _raw_msg(
                "I need to create the file.",
                "Write and verify the file.",
                [
                    {"keystrokes": "echo 'Hello, world!' > hello.txt\n", "duration": 0.1},
                    {"keystrokes": "cat hello.txt\n", "duration": 0.1},
                ],
            ),
            observation_content="Hello, world!\n",
            prompt_tokens=300,
            completion_tokens=60,
        ),
    ],
    total_prompt=300,
    total_completion=60,
)

TRAJECTORY_NO_TOKEN_DETAILS = _make_trajectory(
    steps=[
        _USER_STEP,
        _make_step_agent(
            2,
            "Analysis: I will look at foo.py.\nPlan: Read the file and fix the bug.",
            tool_calls=[_bash_tool_call("call_0_1", "cat foo.py\n")],
            observation_content="def foo():\n    return 1 + '2'\n",
        ),
        _make_step_agent(
            3,
            "Analysis: Found the bug. Fixing it now.\nPlan: Change '2' to 2.",
            tool_calls=[_bash_tool_call("call_1_1", "sed -i 's/+ '2'/+ 2/' foo.py\n")],
            prompt_tokens=700,
            completion_tokens=80,
        ),
    ],
)


# ---------------------------------------------------------------------------
# App helpers
# ---------------------------------------------------------------------------


def _make_server(**config_overrides) -> HarborAgent:
    """Create Harbor agent server with test defaults."""
    defaults: Dict[str, Any] = dict(
        name="harbor_agent",
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        concurrency=1,
        model_server={"type": "responses_api_models", "name": "test_model_server"},
        harbor_agent_name="terminus-2",
        harbor_datasets={"scientific": {"local_dataset_path": "/tmp/test_dataset"}},
        harbor_environment_type="docker",
        harbor_jobs_dir="/tmp/harbor_jobs",
    )
    defaults.update(config_overrides)
    config = HarborAgentConfig(**defaults)
    return HarborAgent.model_construct(
        config=config,
        server_client=MagicMock(),
        sem=Semaphore(config.concurrency),
    )


def _make_run_request(instance_id="scientific::test_task_123", **kwargs) -> HarborRunRequest:
    params: Dict[str, Any] = dict(temperature=1.0, top_p=1.0, input=[])
    params.update(kwargs)
    return HarborRunRequest(
        instance_id=instance_id,
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(**params),
    )


_GLOBAL_CONFIG = {
    "policy_model_name": "test_model",
    "test_model_server": {"responses_api_models": {"vllm_model": {"host": "policy-host", "port": 9000}}},
}


@contextmanager
def _harbor_run_mocks(
    trial_result: Optional[Dict[str, Any]] = None,
    trajectory: Optional[Dict[str, Any]] = None,
    side_effect: Optional[Exception] = None,
    agent_error_flags: Optional[Dict[str, Any]] = None,
):
    """Patch external deps and wire up mocks for HarborAgent.run()."""
    with (
        patch("responses_api_agents.harbor_agent.app.get_global_config_dict") as mock_gc,
        patch("responses_api_agents.harbor_agent.app.runner_ray_remote") as mock_ray,
        patch("asyncio.to_thread") as mock_to_thread,
        patch.object(HarborAgent, "_build_job_config", return_value={"job_name": "mock_job"}),
    ):
        mock_gc.return_value = _GLOBAL_CONFIG

        # The handler awaits the ray ObjectRef directly, so the mocked
        # future must be awaitable.
        async def _resolve_future():
            if side_effect:
                raise side_effect
            return trial_dir

        if side_effect:
            trial_dir = None
        else:
            trial_dir = tempfile.mkdtemp(prefix="harbor_trial_")
            (Path(trial_dir) / "result.json").write_text(json.dumps(trial_result or DEFAULT_TRIAL_RESULT))
            if trajectory is not None or agent_error_flags is not None:
                agent_dir = Path(trial_dir) / "agent"
                agent_dir.mkdir(parents=True, exist_ok=True)
            if trajectory is not None:
                (agent_dir / "trajectory.json").write_text(json.dumps(trajectory))
            if agent_error_flags is not None:
                (agent_dir / "agent_error_flags.json").write_text(json.dumps(agent_error_flags))
        mock_ray.remote.side_effect = lambda *a, **k: _resolve_future()
        mock_ray.options.return_value.remote.side_effect = lambda *a, **k: _resolve_future()

        # File parsing goes through asyncio.to_thread; run it inline.
        async def _run_inline(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        mock_to_thread.side_effect = _run_inline

        yield


# ===========================================================================
#  App tests
# ===========================================================================


class TestApp:
    def test_setup_webserver_registers_aggregate_metrics_route(self):
        # Regression test: HarborAgent.setup_webserver() replaces (rather than extends)
        # SimpleResponsesAPIAgent.setup_webserver(), so /aggregate_metrics must be
        # re-registered explicitly or ng_collect_rollouts's post-collection call 404s.
        server = _make_server()
        app = server.setup_webserver()
        route_paths = {route.path for route in app.routes}
        assert "/aggregate_metrics" in route_paths
        assert "/v1/responses" in route_paths
        assert "/run" in route_paths

    async def test_aggregate_metrics_uses_default_reward_aggregation(self):
        # HarborAgent doesn't override compute_metrics/get_key_metrics, so this exercises
        # the inherited AggregateMetricsMixin default: mean/max/min/median/std over `reward`.
        server = _make_server()
        request = AggregateMetricsRequest(
            verify_responses=[
                {"reward": 1.0, "_ng_task_index": 0, "_ng_rollout_index": 0},
                {"reward": 0.0, "_ng_task_index": 1, "_ng_rollout_index": 0},
            ]
        )
        result = await server.aggregate_metrics(request)

        assert result.agent_metrics["mean/reward"] == 0.5
        assert result.key_metrics["mean/reward"] == 0.5

    @pytest.mark.parametrize("sampled", [False, True])
    async def test_run_puts_the_rollouts_sampling_values_in_the_model_url(self, sampled):
        server = _make_server()
        sampling = ModelCallSampling(temperature=1.0, top_p=1.0, max_output_tokens=8192)
        request = _make_run_request()
        if sampled:
            request = request.model_copy(update={"model_sampling": sampling})

        with _harbor_run_mocks(trajectory=DEFAULT_TRAJECTORY):
            await server.run(request)
            api_base = HarborAgent._build_job_config.call_args.args[3]

        segment = f"/ng-sampling/{encode_model_sampling(sampling)}" if sampled else ""
        assert api_base == f"http://policy-host:9000{segment}/v1"

    async def test_run_with_token_details(self):
        server = _make_server()
        with _harbor_run_mocks(trajectory=DEFAULT_TRAJECTORY):
            response = await server.run(_make_run_request())

        assert response.reward == 1.0
        assert len(response.response.output) == 6

        msg0, msg3 = response.response.output[0], response.response.output[3]
        assert msg0.prompt_token_ids == [100, 101, 102]
        assert msg0.generation_token_ids == [200, 201, 202]
        assert msg0.generation_log_probs == [-0.01, -0.02, -0.03]
        assert msg3.prompt_token_ids == [103, 104, 105]
        assert msg3.generation_token_ids == [203, 204, 205]

        assert response.response.parallel_tool_calls is False
        assert response.response.id.startswith("resp_")
        assert len(response.responses_create_params.input) == 1
        assert "Fix the bug" in response.responses_create_params.input[0].content

    async def test_run_with_routed_experts_in_metrics_extra(self):
        routed_experts = [
            [[0, 1]],
            [[2, 3]],
            [[4, 5]],
            [[6, 7]],
        ]
        trajectory = _make_trajectory(
            steps=[
                _USER_STEP,
                _make_step_agent(
                    2,
                    "Analysis: I will look at foo.py.\nPlan: Read the file.",
                    prompt_token_ids=[100, 101],
                    completion_token_ids=[200, 201],
                    logprobs=[-0.01, -0.02],
                    metrics_extra={"routed_experts": routed_experts},
                ),
            ],
        )
        server = _make_server()
        with _harbor_run_mocks(trajectory=trajectory):
            response = await server.run(_make_run_request())

        msg0 = response.response.output[0]
        assert msg0.routed_experts == routed_experts

    async def test_run_preserves_empty_top_level_routed_experts(self):
        fallback_routed_experts = [
            [[0, 1]],
            [[2, 3]],
        ]
        trajectory = _make_trajectory(
            steps=[
                _USER_STEP,
                _make_step_agent(
                    2,
                    "Analysis: I will look at foo.py.\nPlan: Read the file.",
                    prompt_token_ids=[100],
                    completion_token_ids=[200],
                    logprobs=[-0.01],
                    metrics_extra={"routed_experts": fallback_routed_experts},
                ),
            ],
        )
        trajectory["steps"][1]["metrics"]["routed_experts"] = []
        server = _make_server()
        with _harbor_run_mocks(trajectory=trajectory):
            response = await server.run(_make_run_request())

        msg0 = response.response.output[0]
        assert msg0.routed_experts == []

    async def test_run_without_token_details(self):
        server = _make_server()
        trial_result = {
            **DEFAULT_TRIAL_RESULT,
            "agent_result": {"n_input_tokens": 1200, "n_output_tokens": 180, "rollout_details": []},
        }
        with _harbor_run_mocks(trial_result=trial_result, trajectory=TRAJECTORY_NO_TOKEN_DETAILS):
            response = await server.run(_make_run_request())

        out = [o.model_dump() for o in response.response.output[:3]]
        assert [o["type"] for o in out] == ["message", "function_call", "function_call_output"]
        assert "prompt_token_ids" not in out[0]
        assert "I will look at foo.py" in out[0]["content"][0]["text"]
        assert response.response.usage.total_tokens == 1380

    @pytest.mark.parametrize(
        ("flags", "recorded"),
        [
            ({"agent_run_error": "RuntimeError: harness crashed"}, True),
            ({"agent_run_error": None, "memory_limit_exceeded": False}, False),
            ({"agent_run_error": "ContextLengthExceededError: too long", "context_length_exceeded": True}, False),
            ({}, False),
        ],
        ids=["crashed", "clean", "context-length", "no-flags"],
    )
    async def test_a_crash_the_harness_caught_is_recorded_beside_the_verified_result(self, flags, recorded):
        server = _make_server()
        with (
            RequestFailureLog.capture() as log,
            _harbor_run_mocks(trajectory=DEFAULT_TRAJECTORY, agent_error_flags=flags),
        ):
            response = await server.run(_make_run_request())

        assert response.reward == 1.0  # the verifier's reward is unchanged
        events = [e for e in log.report.events.values() if e.operation == "scored_despite_failure"]
        if recorded:
            (event,) = events
            assert (event.boundary.value, event.failure_kind, event.stage) == ("agent", "agent_run_error", "agent")
            assert "RuntimeError: harness crashed" in event.failure_reason
        else:
            assert events == []
        assert log.report.failure_id is None

    async def test_run_failed_execution(self):
        server = _make_server()
        with RequestFailureLog.capture() as log, _harbor_run_mocks(side_effect=Exception("Harbor job failed")):
            response = await server.run(
                _make_run_request(instance_id="scientific::fail_task", temperature=0.3, top_p=0.95)
            )

        assert response.reward == 0.0
        (recorded,) = [e for e in log.report.events.values() if e.operation == "scored_despite_failure"]
        assert (recorded.boundary.value, recorded.failure_kind, recorded.stage) == (
            "agent",
            "agent_run_error",
            "agent",
        )
        assert "Harbor job failed" in recorded.failure_reason
        assert log.report.failure_id is None

        assert len(response.response.output) == 0
        assert response.responses_create_params.temperature == 0.3
        assert response.responses_create_params.input == []

    @pytest.mark.parametrize(
        "exception_type, message",
        [
            ("AddTestsDirError", "Failed to add tests directory to environment."),
            ("DownloadVerifierDirError", "Failed to download verifier directory from environment"),
        ],
    )
    async def test_run_fails_when_the_verifier_files_never_reached_the_verifier(self, exception_type, message):
        # Harbor could not move the verifier's files to or from the sandbox, so the task was never measured.
        # The /run fails instead of returning a reward of 0 that would read as a model failure.
        server = _make_server()
        trial_result = {
            **DEFAULT_TRIAL_RESULT,
            "verifier_result": None,
            "exception_info": {"exception_type": exception_type, "exception_message": message},
        }
        with _harbor_run_mocks(trial_result=trial_result, trajectory=DEFAULT_TRAJECTORY):
            with pytest.raises(
                RuntimeError, match=f"scientific::test_task_123: {exception_type}: {message}"
            ) as raised:
                await server.run(_make_run_request())
        assert raised.type.__name__ == "HarborVerifierSetupError"

    @pytest.mark.parametrize(
        "exception_info, verifier_result, reward, agent_timeout_error",
        [
            # The agent ran out of its time: a scored 0, flagged as before.
            ({"exception_type": "AgentTimeoutError", "exception_message": "timed out"}, None, 0.0, 1),
            # The verifier ran and timed out (Harbor retries it once): still a scored 0.
            ({"exception_type": "VerifierTimeoutError", "exception_message": "timed out"}, None, 0.0, 0),
            # The verifier ran and wrote no reward file: still a scored 0.
            ({"exception_type": "RewardFileNotFoundError", "exception_message": "no reward"}, None, 0.0, 0),
            # A verifier result is a measurement, whatever exception the trial also recorded.
            (
                {"exception_type": "DownloadVerifierDirError", "exception_message": "late"},
                {"rewards": {"reward": 0.0}},
                0.0,
                0,
            ),
            (None, {"rewards": {"reward": 0.0}}, 0.0, 0),
        ],
    )
    async def test_run_keeps_measured_and_deadline_zeros(
        self, exception_info, verifier_result, reward, agent_timeout_error
    ):
        server = _make_server()
        trial_result = {**DEFAULT_TRIAL_RESULT, "verifier_result": verifier_result, "exception_info": exception_info}
        with _harbor_run_mocks(trial_result=trial_result, trajectory=DEFAULT_TRAJECTORY):
            response = await server.run(_make_run_request())

        assert response.reward == reward
        assert response.agent_timeout_error == agent_timeout_error
        assert response.metadata["exception_info"] == exception_info

    @pytest.mark.parametrize(
        "model_name, expected",
        [
            ("/lustre/models/nano-v3-sft-hf", "nano-v3-sft-hf"),
            ("Qwen/Qwen3-8B", "Qwen3-8B"),
            ("my-model", "my-model"),
        ],
    )
    def test_extract_model_name(self, model_name, expected) -> None:
        assert HarborAgent._extract_model_name(model_name) == expected

    def test_path_sanitization(self) -> None:
        server = _make_server()
        ts = datetime(2026, 2, 10, 12, 34, 56, tzinfo=timezone.utc)

        assert (
            server._get_results_output_dir("deepseek-ai/DeepSeek-V3.2", "scientific", ts).parts[-1] == "DeepSeek-V3.2"
        )
        assert server._get_results_output_dir("deepseek-ai/DeepSeek-V3.2", "scientific", ts).parts[-3] == "20260210"
        assert server._get_jobs_output_dir("deepseek-ai/DeepSeek-V3.2", "scientific", ts).parts[-1] == "DeepSeek-V3.2"
        assert server._get_jobs_output_dir("deepseek-ai/DeepSeek-V3.2", "scientific", ts).parts[-3] == "20260210"
        assert server._get_results_output_dir("my-plain-model", "scientific", ts).parts[-1] == "my-plain-model"

    def test_build_job_config_uses_daytona_type_when_import_path_is_clear(self) -> None:
        pytest.importorskip("harbor")
        server = _make_server(
            harbor_environment_type="daytona",
            harbor_environment_import_path=None,
            harbor_environment_kwargs={"network_block_all": False},
            harbor_agent_kwargs={"max_turns": 3, "collect_rollout_details": True},
        )

        config = server._build_job_config(
            dataset_alias="scientific",
            task_name="test_task_123",
            model_name="test_model",
            api_base="http://policy-host:9000/v1",
            job_name="test_job",
            jobs_dir=Path("/tmp/harbor_jobs"),
        )

        assert config["environment"]["type"] == "daytona"
        assert config["environment"]["import_path"] is None
        assert config["environment"]["kwargs"] == {"network_block_all": False}
        assert config["agents"][0]["kwargs"]["max_turns"] == 3
        assert config["agents"][0]["kwargs"]["collect_rollout_details"] is True

    def test_build_job_config_import_path_overrides_environment_type(self) -> None:
        pytest.importorskip("harbor")
        server = _make_server(
            harbor_environment_type="daytona",
            harbor_environment_import_path="custom.module:CustomEnvironment",
        )

        config = server._build_job_config(
            dataset_alias="scientific",
            task_name="test_task_123",
            model_name="test_model",
            api_base="http://policy-host:9000/v1",
            job_name="test_job",
            jobs_dir=Path("/tmp/harbor_jobs"),
        )

        assert config["environment"]["type"] is None
        assert config["environment"]["import_path"] == "custom.module:CustomEnvironment"

    def test_build_job_config_supports_registry_dataset_with_daytona(self) -> None:
        pytest.importorskip("harbor")
        server = _make_server(
            harbor_datasets={"terminal_bench": {"dataset_name": "terminal-bench", "dataset_version": "2.0"}},
            harbor_environment_type="daytona",
            harbor_environment_import_path=None,
        )

        config = server._build_job_config(
            dataset_alias="terminal_bench",
            task_name="fix-git",
            model_name="test_model",
            api_base="http://policy-host:9000/v1",
            job_name="test_job",
            jobs_dir=Path("/tmp/harbor_jobs"),
        )

        assert config["environment"]["type"] == "daytona"
        assert config["datasets"][0]["name"] == "terminal-bench"
        assert config["datasets"][0]["version"] == "2.0"
        assert config["datasets"][0]["task_names"] == ["fix-git"]

    def test_build_job_config_harbor_no_delete(self) -> None:
        pytest.importorskip("harbor")
        server = _make_server(harbor_no_delete=True, harbor_environment_type="docker")
        config = server._build_job_config(
            dataset_alias="scientific",
            task_name="test_task_123",
            model_name="test_model",
            api_base="http://policy-host:9000/v1",
            job_name="test_job",
            jobs_dir=Path("/tmp/harbor_jobs"),
        )
        assert config["environment"]["delete"] is False

        server = _make_server(harbor_no_delete=False, harbor_environment_type="docker")
        config = server._build_job_config(
            dataset_alias="scientific",
            task_name="test_task_123",
            model_name="test_model",
            api_base="http://policy-host:9000/v1",
            job_name="test_job",
            jobs_dir=Path("/tmp/harbor_jobs"),
        )
        assert config["environment"]["delete"] is True

    @pytest.mark.parametrize(
        "instance_id, expected_alias, expected_task",
        [
            ("scientific::task_001", "scientific", "task_001"),
            ("terminal_bench::tb2_math_7", "terminal_bench", "tb2_math_7"),
        ],
    )
    def test_parse_instance_id(self, instance_id: str, expected_alias: str, expected_task: str) -> None:
        alias, task = HarborAgent._parse_instance_id(instance_id)
        assert alias == expected_alias
        assert task == expected_task

    @pytest.mark.parametrize("instance_id", ["", "scientific", "::task", "scientific::"])
    def test_parse_instance_id_rejects_invalid_values(self, instance_id: str) -> None:
        with pytest.raises(ValueError, match="instance_id must be in the form"):
            HarborAgent._parse_instance_id(instance_id)


# ===========================================================================
#  Utils tests
# ===========================================================================


class TestExtractInputFromTrajectory:
    def test_extracts_user_messages(self) -> None:
        msgs = HarborAgentUtils.extract_input_from_trajectory(DEFAULT_TRAJECTORY)
        assert len(msgs) == 1
        assert msgs[0].role == "user"
        assert "Fix the bug in foo.py" in msgs[0].content

    @pytest.mark.parametrize("trajectory", [None, {"steps": []}])
    def test_returns_empty(self, trajectory) -> None:
        assert HarborAgentUtils.extract_input_from_trajectory(trajectory) == []

    def test_stops_at_first_agent_step(self) -> None:
        trajectory = {
            "steps": [
                {"step_id": 1, "source": "user", "message": "System prompt"},
                {"step_id": 2, "source": "user", "message": "Task description"},
                {"step_id": 3, "source": "agent", "message": "OK"},
                {"step_id": 4, "source": "user", "message": "Follow-up"},
            ]
        }
        msgs = HarborAgentUtils.extract_input_from_trajectory(trajectory)
        assert len(msgs) == 2
        assert msgs[1].content == "Task description"


class TestTrialResultToResponses:
    def test_training_fields(self) -> None:
        items = HarborAgentUtils.trial_result_to_responses(DEFAULT_TRIAL_RESULT, DEFAULT_TRAJECTORY)
        assert len(items) == 6
        assert items[0]["prompt_token_ids"] == [100, 101, 102]
        assert items[0]["generation_token_ids"] == [200, 201, 202]
        assert items[3]["generation_token_ids"] == [203, 204, 205]
        assert "<think>Hidden reasoning step 1.</think>" in items[0]["content"][0]["text"]
        assert "<think>Hidden reasoning step 2.</think>" in items[3]["content"][0]["text"]

    def test_returns_empty_without_trajectory(self) -> None:
        assert HarborAgentUtils.trial_result_to_responses(DEFAULT_TRIAL_RESULT, None) == []

    def test_omits_training_fields_without_token_details(self) -> None:
        items = HarborAgentUtils.trial_result_to_responses(DEFAULT_TRIAL_RESULT, TRAJECTORY_NO_TOKEN_DETAILS)
        assert len(items) == 6
        assert "prompt_token_ids" not in items[0]
        assert "I will look at foo.py" in items[0]["content"][0]["text"]


class TestExtractUsage:
    @pytest.mark.parametrize(
        "trial_result, trajectory, expected_total",
        [
            (DEFAULT_TRIAL_RESULT, DEFAULT_TRAJECTORY, 1380),
            (DEFAULT_TRIAL_RESULT, None, 150),
            ({"agent_result": None}, None, 0),
        ],
    )
    def test_extract_usage(self, trial_result, trajectory, expected_total) -> None:
        assert HarborAgentUtils.extract_usage(trial_result, trajectory)["total_tokens"] == expected_total

    @pytest.mark.parametrize(
        "trial_result, trajectory, expected_cached",
        [
            (DEFAULT_TRIAL_RESULT, DEFAULT_TRAJECTORY, 0),
            ({"agent_result": {"n_input_tokens": 100, "n_output_tokens": 50, "n_cache_tokens": 30}}, None, 30),
            # Harbor reported no cache reads: unknown, not zero.
            (DEFAULT_TRIAL_RESULT, None, None),
            ({"agent_result": None}, None, None),
        ],
    )
    def test_extract_usage_reports_cache_reads_only_when_harbor_does(
        self, trial_result, trajectory, expected_cached
    ) -> None:
        usage = HarborAgentUtils.extract_usage(trial_result, trajectory)
        assert usage["input_tokens_details"]["cached_tokens"] == expected_cached

    def test_default_response_does_not_claim_zero_cache_reads(self) -> None:
        usage = HarborAgentUtils.get_default_response_object()["usage"]
        assert usage["input_tokens_details"]["cached_tokens"] is None


class TestExtractReward:
    @pytest.mark.parametrize(
        "verifier_result, expected",
        [
            ({"rewards": {"reward": 1.0}}, 1.0),
            ({"rewards": {"reward": 0.0}}, 0.0),
            (None, 0.0),
            ({}, 0.0),
            ({"rewards": {"accuracy": 0.75}}, 0.75),
        ],
    )
    def test_extract_reward(self, verifier_result, expected) -> None:
        assert HarborAgentUtils.extract_reward(verifier_result) == expected


# ===========================================================================
#  Raw content parsing tests
# ===========================================================================


class TestExtractJsonObject:
    def test_valid_json(self) -> None:
        assert HarborAgentUtils._extract_json_object('{"a": 1}') == {"a": 1}

    def test_json_with_surrounding_text(self) -> None:
        result = HarborAgentUtils._extract_json_object('Here:\n{"a": 1, "b": [{"c": 2}]}\nDone.')
        assert result == {"a": 1, "b": [{"c": 2}]}

    @pytest.mark.parametrize("text", ["not json", "", "{broken", "[1, 2, 3]"])
    def test_returns_none_for_invalid(self, text) -> None:
        assert HarborAgentUtils._extract_json_object(text) is None


class TestParseRawContentToolCalls:
    def test_single_command(self) -> None:
        calls = HarborAgentUtils._parse_raw_content_tool_calls(
            _raw_msg("test", "test", [{"keystrokes": "cat foo.py\n", "duration": 0.1}]),
            0,
        )
        assert len(calls) == 1
        assert calls[0]["tool_call_id"] == "call_0_1"
        assert calls[0]["function_name"] == "bash_command"
        assert calls[0]["arguments"]["keystrokes"] == "cat foo.py\n"

    def test_multiple_commands(self) -> None:
        calls = HarborAgentUtils._parse_raw_content_tool_calls(
            _raw_msg("test", "test", [{"keystrokes": "echo hi\n"}, {"keystrokes": "cat f\n"}]),
            2,
        )
        assert [c["tool_call_id"] for c in calls] == ["call_2_1", "call_2_2"]

    def test_task_complete(self) -> None:
        calls = HarborAgentUtils._parse_raw_content_tool_calls(
            _raw_msg("Done", "done", [{"keystrokes": "echo done\n"}], task_complete=True),
            3,
        )
        assert len(calls) == 1
        assert calls[0]["function_name"] == "bash_command"

    def test_task_complete_string_true(self) -> None:
        msg = json.dumps({"analysis": "Done", "plan": "done", "commands": [], "task_complete": "true"})
        calls = HarborAgentUtils._parse_raw_content_tool_calls(msg, 0)
        assert len(calls) == 0

    def test_missing_duration_defaults(self) -> None:
        calls = HarborAgentUtils._parse_raw_content_tool_calls(
            _raw_msg("test", "test", [{"keystrokes": "ls\n"}]),
            0,
        )
        assert calls[0]["arguments"]["duration"] == 1.0

    def test_empty_commands(self) -> None:
        assert HarborAgentUtils._parse_raw_content_tool_calls(_raw_msg("w", "w", []), 0) == []

    @pytest.mark.parametrize("text", ["not json", ""])
    def test_invalid_message(self, text) -> None:
        assert HarborAgentUtils._parse_raw_content_tool_calls(text, 0) == []

    def test_skips_invalid_commands(self) -> None:
        msg = json.dumps(
            {
                "analysis": "t",
                "plan": "t",
                "commands": [
                    "not a dict",
                    {"no_keystrokes": True},
                    {"keystrokes": "ls\n", "duration": 0.1},
                ],
            }
        )
        calls = HarborAgentUtils._parse_raw_content_tool_calls(msg, 0)
        assert len(calls) == 1
        assert calls[0]["tool_call_id"] == "call_0_3"


class TestTrajectoryToResponsesRawContent:
    def test_parses_function_calls_from_raw_message(self) -> None:
        items = HarborAgentUtils.trajectory_to_responses(TRAJECTORY_RAW_CONTENT)
        # Step 1: message + fc + fco = 3; Step 2: message + fc + fco = 3
        assert len(items) == 6

    def test_raw_message_preserved(self) -> None:
        items = HarborAgentUtils.trajectory_to_responses(TRAJECTORY_RAW_CONTENT)
        assert '"analysis"' in items[0]["content"][0]["text"]

    def test_function_call_ids(self) -> None:
        items = HarborAgentUtils.trajectory_to_responses(TRAJECTORY_RAW_CONTENT)
        assert items[1]["call_id"] == "call_0_1"
        assert items[1]["name"] == "bash_command"
        assert items[4]["call_id"] == "call_1_1"
        assert items[5]["type"] == "function_call_output"
        assert items[5]["call_id"] == "call_1_1"
        assert all(i.get("name") != "mark_task_complete" for i in items if i.get("type") == "function_call")

    def test_observation_linked(self) -> None:
        items = HarborAgentUtils.trajectory_to_responses(TRAJECTORY_RAW_CONTENT)
        assert items[2]["type"] == "function_call_output"
        assert items[2]["call_id"] == "call_0_1"
        assert "def foo():" in items[2]["output"]

    def test_training_fields_preserved(self) -> None:
        items = HarborAgentUtils.trajectory_to_responses(TRAJECTORY_RAW_CONTENT)
        assert items[0]["prompt_token_ids"] == [100, 101, 102]
        assert items[0]["generation_token_ids"] == [200, 201, 202]

    def test_multi_command_step(self) -> None:
        items = HarborAgentUtils.trajectory_to_responses(TRAJECTORY_RAW_CONTENT_MULTI_CMD)
        assert len(items) == 4
        assert [i["type"] for i in items] == ["message", "function_call", "function_call", "function_call_output"]
        assert items[1]["call_id"] == "call_0_1"
        assert items[2]["call_id"] == "call_0_2"

    def test_existing_tool_calls_not_overridden(self) -> None:
        """When tool_calls are present (raw_content=false), raw parsing is skipped."""
        items = HarborAgentUtils.trajectory_to_responses(DEFAULT_TRAJECTORY)
        assert len(items) == 6
        assert items[1]["call_id"] == "call_0_1"


# ===========================================================================
#  Merge reasoning tests
# ===========================================================================


class TestMergeMessageAndReasoning:
    def test_prepends_reasoning_in_think_tags(self) -> None:
        assert HarborAgentUtils._merge_message_and_reasoning("answer", "thinking") == "<think>thinking</think>answer"

    def test_returns_message_when_no_reasoning(self) -> None:
        assert HarborAgentUtils._merge_message_and_reasoning("answer", None) == "answer"
        assert HarborAgentUtils._merge_message_and_reasoning("answer", "") == "answer"


# ===========================================================================
#  LLM HTTP client teardown (per-episode session-affinity client lifecycle)
# ===========================================================================


def _make_terminus_agent_with_mock_llm():
    """Build a bare Terminus2NemoGym wired to a mock NemoGymLLM, bypassing harbor's
    real __init__. Skips the test if harbor isn't installed."""
    pytest.importorskip("harbor")
    from responses_api_agents.harbor_agent.custom_agents.llms.nemo_gym_llm import NemoGymLLM
    from responses_api_agents.harbor_agent.custom_agents.terminus_2_nemo_gym import Terminus2NemoGym

    agent = Terminus2NemoGym.__new__(Terminus2NemoGym)
    agent.logs_dir = Path(tempfile.mkdtemp(prefix="harbor_logs_"))
    agent.logger = MagicMock()
    llm = MagicMock(spec=NemoGymLLM)
    llm.aclose = AsyncMock()
    llm.context_length_exceeded = False
    agent._llm = llm
    return agent, llm


class TestLLMClientTeardown:
    """A per-episode NemoGymLLM holds one persistent httpx client so the whole episode
    stays pinned to a single vLLM engine (prefix-cache warmth). It must be shut down
    when the episode ends, on every path, so connections are not leaked across
    Ray-worker reuse."""

    @pytest.mark.parametrize("super_run_side_effect", [None, RuntimeError("agent crashed")])
    async def test_run_closes_llm_client(self, super_run_side_effect) -> None:
        agent, llm = _make_terminus_agent_with_mock_llm()
        from harbor.agents.terminus_2.terminus_2 import Terminus2

        with patch.object(Terminus2, "run", new=AsyncMock(side_effect=super_run_side_effect)) as mock_super_run:
            # run() handles agent errors gracefully, so it must never raise, whether the
            # underlying agent loop succeeds or blows up.
            await agent.run("solve the task", MagicMock(), MagicMock())

        mock_super_run.assert_awaited_once()
        # The persistent client is closed in the finally block on both paths.
        llm.aclose.assert_awaited_once()

    async def test_run_swallows_client_close_errors(self) -> None:
        agent, llm = _make_terminus_agent_with_mock_llm()
        llm.aclose = AsyncMock(side_effect=RuntimeError("close failed"))
        from harbor.agents.terminus_2.terminus_2 import Terminus2

        with patch.object(Terminus2, "run", new=AsyncMock()):
            # Teardown is best-effort: a failing aclose() must not fail the trial.
            await agent.run("solve the task", MagicMock(), MagicMock())

        llm.aclose.assert_awaited_once()

    async def test_aclose_closes_and_clears_http_client(self) -> None:
        pytest.importorskip("harbor")
        from responses_api_agents.harbor_agent.custom_agents.llms.nemo_gym_llm import NemoGymLLM

        llm = NemoGymLLM.__new__(NemoGymLLM)
        client = MagicMock()
        client.aclose = AsyncMock()
        llm._http_client = client

        await llm.aclose()

        client.aclose.assert_awaited_once()
        assert llm._http_client is None

        # Idempotent: a second close is a no-op (no underlying client to touch).
        await llm.aclose()
        client.aclose.assert_awaited_once()


def test_startup_logs_the_deprecation_notice(caplog) -> None:
    """The server says on startup that it is deprecated, where its replacement lives, and that users need not act yet."""
    server = _make_server()
    with caplog.at_level("WARNING", logger="responses_api_agents.harbor_agent.app"):
        server.model_post_init(None)
    notices = {record.getMessage() for record in caplog.records if "deprecated" in record.getMessage()}
    assert len(notices) == 1
    (notice,) = notices
    assert "responses_api_agents/harbor_agent is deprecated" in notice
    assert "environment_servers/harbor" in notice
    # The notice names the repo path, not a docs URL, so it does not break when the docs pages move.
    assert "docs.nvidia.com" not in notice
    # Users of the built-in benchmarks did not pick this agent, so the notice says no action is needed yet.
    assert "no action is needed" in notice
    assert server.sem is not None


# ===========================================================================
#  Credentials in the environment kwargs
# ===========================================================================

_SANDBOX_ENVIRONMENT = (
    "responses_api_agents.harbor_agent.custom_envs.nemo_gym_sandbox.environment:NemoGymSandboxEnvironment"
)
_RECORDING_PROVIDER = "harbor_agent_recording_test_provider"
_API_KEY = "sk-test-not-a-real-key"
_REGISTRY_PASSWORD = "registry-password-not-a-real-one"
_SANDBOX_TOKEN = "hf-test-not-a-real-token"


def _reward_tarball() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo("reward.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"1"))
    return buffer.getvalue()


class _RecordingProvider:
    """A sandbox provider that keeps the settings and specs it gets. Commands succeed, and every download is a
    tarball holding a reward of 1, so Harbor's oracle trial completes and is verified."""

    name = _RECORDING_PROVIDER
    settings: list[dict[str, Any]] = []
    specs: list[SandboxSpec] = []

    def __init__(self, **settings: Any) -> None:
        _RecordingProvider.settings.append(settings)

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        _RecordingProvider.specs.append(spec)
        return SandboxHandle(sandbox_id="sbx-1", provider_name=self.name, raw=None)

    async def exec(self, handle: SandboxHandle, command: str, **kwargs: Any) -> SandboxExecResult:
        return SandboxExecResult(stdout="", stderr=None, return_code=0)

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        pass

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        target_path.write_bytes(_reward_tarball())

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        return SandboxStatus.RUNNING

    async def close(self, handle: SandboxHandle) -> None:
        pass

    async def aclose(self) -> None:
        pass


def _write_task(tasks_dir: Path) -> None:
    task = tasks_dir / "hello"
    for folder in ("environment", "solution", "tests"):
        (task / folder).mkdir(parents=True)
    (task / "task.toml").write_text('version = "1.0"\n\n[environment]\ndocker_image = "registry.example/task:1.0"\n')
    (task / "instruction.md").write_text("Print hello.\n")
    (task / "solution" / "solve.sh").write_text("echo hello\n")
    (task / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")


def _sandbox_environment_kwargs() -> Dict[str, Any]:
    return {
        "sandbox_provider": {
            "default_metadata": {"sandbox-api": "test"},
            _RECORDING_PROVIDER: {
                "connection": {"domain": "sandbox.example", "api_key": _API_KEY},
                "images": {"auth": {"registry.example/": {"username": "robot", "password": _REGISTRY_PASSWORD}}},
            },
        },
        "sandbox_env": {"HF_TOKEN": _SANDBOX_TOKEN, "LANG": "C.UTF-8"},
        "exec_shell": None,
    }


class TestCredentialsInEnvironmentKwargs:
    async def test_a_rollout_and_the_harbor_job_files_hold_no_credential_the_sandbox_gets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The sandbox provider gets the credentials in `harbor_environment_kwargs`, but neither the rollout nor any
        file Harbor or the server writes for the trial holds them."""
        register_provider(_RECORDING_PROVIDER, _RecordingProvider, override=True)
        _RecordingProvider.settings.clear()
        _RecordingProvider.specs.clear()
        _write_task(tmp_path / "tasks")
        # The server writes its copy of each rollout below the working directory.
        monkeypatch.chdir(tmp_path)
        server = _make_server(
            harbor_agent_name="oracle",
            harbor_datasets={"tasks": {"local_dataset_path": str(tmp_path / "tasks")}},
            harbor_environment_type=None,
            harbor_environment_import_path=_SANDBOX_ENVIRONMENT,
            harbor_environment_kwargs=_sandbox_environment_kwargs(),
            harbor_jobs_dir=str(tmp_path / "jobs"),
        )

        async def run_in_this_process(runner, params):
            # Ray pickles a task's arguments on the way to its worker.
            return await run_harbor_job(**pickle.loads(pickle.dumps(params)))

        with (
            patch("responses_api_agents.harbor_agent.app.get_global_config_dict", return_value=_GLOBAL_CONFIG),
            patch("responses_api_agents.harbor_agent.app.runner_ray_remote") as ray_task,
        ):
            ray_task.remote.side_effect = run_in_this_process
            response = await server.run(_make_run_request(instance_id="tasks::hello"))

        assert response.reward == 1.0
        (settings,) = _RecordingProvider.settings
        assert settings["connection"] == {"domain": "sandbox.example", "api_key": _API_KEY}
        assert settings["images"]["auth"]["registry.example/"] == {"username": "robot", "password": _REGISTRY_PASSWORD}
        (spec,) = _RecordingProvider.specs
        assert spec.env == {"HF_TOKEN": _SANDBOX_TOKEN, "LANG": "C.UTF-8"}

        written = {
            path.relative_to(tmp_path).as_posix(): path.read_bytes().decode(errors="replace")
            for path in sorted(tmp_path.rglob("*"))
            if path.is_file()
        }
        assert any(name.endswith("/config.json") for name in written)
        assert sum(name.endswith("/result.json") for name in written) == 2  # the job's and the trial's
        assert any(name.startswith("results/runs/") for name in written)
        outputs = {"rollout": json.dumps(response.model_dump()), **written}
        secrets = (_API_KEY, _REGISTRY_PASSWORD, _SANDBOX_TOKEN)
        assert [name for name, text in outputs.items() if any(secret in text for secret in secrets)] == []

        # Masked in place, so the rollout still shows which settings the trial ran with.
        kwargs = response.metadata["config"]["environment"]["kwargs"]
        connection = kwargs["sandbox_provider"][_RECORDING_PROVIDER]["connection"]
        assert connection == {"domain": "sandbox.example", "api_key": "**********"}
        assert kwargs["sandbox_env"] == {"HF_TOKEN": "**********", "LANG": "C.UTF-8"}

    def test_build_job_config_seals_the_strings_under_secret_shaped_keys(self) -> None:
        server = _make_server(
            harbor_environment_kwargs={
                "api_key": _API_KEY,
                "headers": {"X-Trace": "trace-header-not-a-real-one"},
                # Harbor's Modal environment takes the names of its secrets; a name is not a credential.
                "secrets": ["modal-secret-name"],
                "region": "region-1",
                "override_cpus": 2,
            }
        )

        kwargs = server._build_job_config(
            dataset_alias="scientific",
            task_name="test_task_123",
            model_name="test_model",
            api_base="http://policy-host:9000/v1",
            job_name="test_job",
            jobs_dir=Path("/tmp/harbor_jobs"),
        )["environment"]["kwargs"]

        assert isinstance(kwargs["api_key"], SecretStr)
        assert kwargs["api_key"].get_secret_value() == _API_KEY
        assert isinstance(kwargs["headers"]["X-Trace"], SecretStr)
        assert kwargs["secrets"] == ["modal-secret-name"]
        assert kwargs["region"] == "region-1"
        assert kwargs["override_cpus"] == 2
