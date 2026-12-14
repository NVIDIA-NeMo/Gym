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
import re
import shutil
import signal
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import responses_api_agents.swe_agents.app as swe_app
from nemo_gym.config_types import ModelServerRef, OmegaConf
from nemo_gym.openai_utils import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.server_utils import CLIENT_TIMEOUT_SECONDS, RUN_DEADLINE_HEADER, RunDeadlineExceeded, ServerClient
from nemo_gym.vm_launcher import VMConnectionInfo
from responses_api_agents.swe_agents.app import (
    ActiveContainerCommand,
    AgentPromptOverride,
    BaseDatasetHarnessProcessor,
    ExecuteContainerCommandArgs,
    NVInternalDatasetProcessor,
    OpenHandsHarnessProcessor,
    R2EGymDatasetProcessor,
    RunOpenHandsAgent,
    SweBenchDatasetProcessor,
    SWEBenchMetrics,
    SweBenchMultilingualDatasetProcessor,
    SWEBenchVerifyResponse,
    SWEBenchWrapper,
    SWEBenchWrapperConfig,
    SWEBenchWrapperInstanceConfig,
    SWEBenchWrapperServerConfig,
    SWERebenchDatasetProcessor,
    _compute_mask_sample,
    _hit_context_limit,
    _process_with_deadline,
    runner_ray_remote,
    update_metrics,
)


SWE_AGENTS_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _cleanup_swebench_results():
    """Remove swebench_results_* dirs that model_post_init creates in the source tree."""
    yield
    for d in SWE_AGENTS_DIR.glob("swebench_results_*"):
        shutil.rmtree(d, ignore_errors=True)


########################################
# Helpers
########################################


def _minimal_server_config() -> SWEBenchWrapperConfig:
    return SWEBenchWrapperConfig(
        host="localhost",
        port=9003,
        name="test_swe_agent",
        entrypoint="responses_api_agents/swe_agents",
        container_formatter=["docker://custom/{instance_id}"],
        swebench_tests_timeout=900,
        model_server=ModelServerRef(type="responses_api_models", name="test_model"),
        concurrency=1,
    )


def _create_wrapper(monkeypatch) -> SWEBenchWrapper:
    """Create a SWEBenchWrapper with all setup calls mocked."""
    monkeypatch.setattr(swe_app, "get_global_config_dict", MagicMock(return_value=OmegaConf.create({})))
    monkeypatch.setattr(BaseDatasetHarnessProcessor, "_run_setup_command", MagicMock(return_value=None))

    config = _minimal_server_config()
    wrapper = SWEBenchWrapper(config=config, server_client=MagicMock(spec=ServerClient))
    return wrapper


def _make_instance_config(tmpdir: str, **overrides) -> SWEBenchWrapperInstanceConfig:
    """Build a minimal SWEBenchWrapperInstanceConfig for testing."""
    persistent_dir = Path(tmpdir) / "persistent"
    persistent_dir.mkdir(parents=True, exist_ok=True)
    base_mounted_dir = Path("/trajectories_mount")

    defaults = dict(
        host="localhost",
        port=9003,
        name="test_swe_agent",
        entrypoint="responses_api_agents/swe_agents",
        agent_framework="swe_agent",
        container_formatter=["docker://custom/{instance_id}"],
        swebench_tests_timeout=900,
        model_server=ModelServerRef(type="responses_api_models", name="test_model"),
        concurrency=1,
        ng_global_config_dict_str="'{}'",
        model_server_name="test_model",
        openhands_setup_dir=Path(tmpdir) / "openhands",
        swebench_setup_dir=Path(tmpdir) / "swebench",
        swebench_multilingual_setup_dir=Path(tmpdir) / "swebench_multilingual",
        r2e_gym_setup_dir=Path(tmpdir) / "r2e",
        swe_rebench_setup_dir=Path(tmpdir) / "rebench",
        swesmith_setup_dir=Path(tmpdir) / "swesmith",
        run_session_id="test_session",
        base_results_dir=Path(tmpdir) / "results",
        metrics_fpath=persistent_dir / "metrics.json",
        problem_info={
            "problem_statement": "Fix bug",
            "instance_id": "django__django-12345",
            "base_commit": "abc123",
            "dataset_name": "SWE-bench",
            "split": "test",
            "instance_dict": "{}",
            "container_formatter": ["docker://custom/{instance_id}"],
        },
        body=NeMoGymResponseCreateParamsNonStreaming(
            model="test-model",
            input=[],
            metadata={
                "problem_statement": "Fix bug",
                "instance_id": "django__django-12345",
                "base_commit": "abc123",
                "dataset_name": "SWE-bench",
                "split": "test",
                "instance_dict": "{}",
            },
        ),
        persistent_dir=persistent_dir,
        ray_queue_timestamp=time.time(),
        inference_params={"temperature": 1.0, "top_p": 1.0},
        agent_run_id="test_run_123",
        instance_dataset_path=persistent_dir / "data.jsonl",
        trajectories_root=persistent_dir / "trajectories" / "django__django-12345",
        prediction_path=persistent_dir / "output.jsonl",
        output_for_eval_mounted_path=base_mounted_dir / "output_for_eval.jsonl",
        output_for_eval_path=persistent_dir / "output_for_eval.jsonl",
        model_patch_path=persistent_dir / "patch.diff",
        container="/path/to/container.sif",
        eval_dir_in_openhands="evaluation/oh/test_run_123",
        openhands_config_file_path="/tmp/config_test.toml",
        agent_script_path=persistent_dir / "agent_script.sh",
        final_eval_apptainer_spinup_timestamp_fpath=persistent_dir / "final_eval_ts",
        final_eval_apptainer_spinup_timestamp_mounted_fpath=base_mounted_dir / "final_eval_ts",
        generation_apptainer_spinup_timestamp_fpath=persistent_dir / "gen_ts",
        generation_apptainer_spinup_timestamp_mounted_fpath=base_mounted_dir / "gen_ts",
        base_mounted_dir=base_mounted_dir,
        profiling_dir=persistent_dir / "profiling",
        profiling_mounted_dir=base_mounted_dir / "profiling",
    )
    defaults.update(overrides)
    return SWEBenchWrapperInstanceConfig(**defaults)


########################################
# Config model tests
########################################


class TestAgentPromptOverride:
    def test_defaults(self) -> None:
        override = AgentPromptOverride()
        assert override.user_prompt_template is None
        assert override.system_prompt_template is None
        assert override.agent_cls == "CodeActAgent"
        assert override.diversify_tool_names is False
        assert override.camel_case_tool_names is False

    def test_custom_values(self) -> None:
        override = AgentPromptOverride(
            user_prompt_template="/path/user.j2",
            system_prompt_template="/path/system.j2",
            agent_cls="CodexAgent",
            diversify_tool_names=True,
            camel_case_tool_names=True,
        )
        assert override.agent_cls == "CodexAgent"
        assert override.diversify_tool_names is True
        assert override.camel_case_tool_names is True

    def test_all_agent_cls_values(self) -> None:
        for cls in ["CodeActAgent", "OpenCodeAgent", "CodexAgent", "Terminus2Agent"]:
            override = AgentPromptOverride(agent_cls=cls)
            assert override.agent_cls == cls


class TestSWEBenchWrapperConfig:
    def test_default_values(self) -> None:
        config = SWEBenchWrapperConfig(
            host="localhost",
            port=9003,
            name="test_agent",
            entrypoint="responses_api_agents/swe_agents",
            model_server=ModelServerRef(type="responses_api_models", name="test"),
        )
        assert config.agent_config is None
        assert config.agent_tools_file is None
        assert config.agent_max_turns == 100
        assert config.swebench_tests_timeout == 30 * 60
        assert config.swebench_agent_timeout == 45 * 60
        assert config.apptainer_memory_limit_mb == 32 * 1024
        assert config.command_exec_timeout == 5 * 60
        assert config.concurrency == 256
        assert config.dataset_path is None
        assert config.agent_prompt_overrides is None
        assert config.agent_prompt_override_random is False
        assert config.openhands_should_log is False
        assert config.debug is False
        assert config.agent_framework_repo is None
        assert config.agent_framework_commit == "HEAD"

    def test_custom_values(self) -> None:
        config = SWEBenchWrapperConfig(
            host="localhost",
            port=9003,
            name="test_agent",
            entrypoint="responses_api_agents/swe_agents",
            agent_config="custom/config",
            agent_tools_file="tools.json",
            agent_max_turns=50,
            container_formatter=["docker://custom/{instance_id}"],
            swebench_tests_timeout=900,
            model_server=ModelServerRef(type="responses_api_models", name="test_model"),
        )
        assert config.agent_config == "custom/config"
        assert config.agent_tools_file == "tools.json"
        assert config.agent_max_turns == 50
        assert config.container_formatter == ["docker://custom/{instance_id}"]
        assert config.swebench_tests_timeout == 900

    def test_multiple_container_formatters(self) -> None:
        config = SWEBenchWrapperConfig(
            host="localhost",
            port=9003,
            name="test_agent",
            entrypoint="responses_api_agents/swe_agents",
            container_formatter=[
                "docker://first/{instance_id}",
                "docker://second/{instance_id}",
            ],
            model_server=ModelServerRef(type="responses_api_models", name="test"),
        )
        assert len(config.container_formatter) == 2

    def test_string_container_formatter(self) -> None:
        config = SWEBenchWrapperConfig(
            host="localhost",
            port=9003,
            name="test_agent",
            entrypoint="responses_api_agents/swe_agents",
            container_formatter="docker://single/{instance_id}",
            model_server=ModelServerRef(type="responses_api_models", name="test"),
        )
        assert config.container_formatter == "docker://single/{instance_id}"

    def test_with_agent_prompt_overrides(self) -> None:
        config = SWEBenchWrapperConfig(
            host="localhost",
            port=9003,
            name="test_agent",
            entrypoint="responses_api_agents/swe_agents",
            model_server=ModelServerRef(type="responses_api_models", name="test"),
            agent_prompt_overrides=[
                AgentPromptOverride(agent_cls="CodeActAgent"),
                AgentPromptOverride(agent_cls="CodexAgent"),
            ],
        )
        assert len(config.agent_prompt_overrides) == 2


class TestSWEBenchWrapperServerConfig:
    def test_creation(self) -> None:
        config = SWEBenchWrapperServerConfig(
            ng_global_config_dict_str="'{}'",
            model_server_name="test_model",
            openhands_setup_dir=Path("/tmp/openhands"),
            swebench_setup_dir=Path("/tmp/swebench"),
            r2e_gym_setup_dir=Path("/tmp/r2e"),
            swe_rebench_setup_dir=Path("/tmp/rebench"),
            swebench_multilingual_setup_dir=Path("/tmp/swebench_ml"),
            run_session_id="test123",
            base_results_dir=Path("/tmp/results"),
        )
        assert config.model_server_name == "test_model"
        assert config.run_session_id == "test123"


class TestExecuteContainerCommandArgs:
    def test_creation(self) -> None:
        args = ExecuteContainerCommandArgs(
            command="echo hello",
            expected_file_pattern="/tmp/output.json",
            mode="agent",
            timeout=300,
        )
        assert args.command == "echo hello"
        assert args.mode == "agent"
        assert args.timeout == 300

    def test_eval_mode(self) -> None:
        args = ExecuteContainerCommandArgs(
            command="run_eval",
            expected_file_pattern="/tmp/report.json",
            mode="eval",
            timeout=600,
        )
        assert args.mode == "eval"


class TestSWEBenchWrapperInstanceConfig:
    def test_instance_id_property(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir)
            assert config.instance_id == "django__django-12345"

    def test_resolved_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir)
            assert config.resolved_user_prompt_template is None
            assert config.resolved_system_prompt_template is None
            assert config.resolved_agent_cls == "CodeActAgent"
            assert config.resolved_diversify_tool_names is False
            assert config.resolved_camel_case_tool_names is False


class TestSWEBenchMetrics:
    def test_defaults(self) -> None:
        metrics = SWEBenchMetrics()
        assert metrics.resolved is None
        assert metrics.patch_exists is None
        assert metrics.ray_queue_time is None
        assert metrics.openhands_run_time is None
        assert metrics.final_eval_time is None

    def test_with_values(self) -> None:
        metrics = SWEBenchMetrics(resolved=True, patch_exists=True, ray_queue_time=1.5)
        assert metrics.resolved is True
        assert metrics.ray_queue_time == 1.5


class TestSWEBenchVerifyResponse:
    def test_fields_exist(self) -> None:
        fields = SWEBenchVerifyResponse.model_fields
        assert "resolved" in fields
        assert "patch_exists" in fields
        assert "instance_config" in fields


########################################
# update_metrics tests
########################################


class TestUpdateMetrics:
    def test_basic_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = Path(tmpdir) / "metrics.json"
            fpath.write_text(json.dumps({"a": 1, "b": 2}))

            update_metrics(fpath, {"b": 3, "c": 4})

            result = json.loads(fpath.read_text())
            assert result == {"a": 1, "b": 3, "c": 4}

    def test_none_values_filtered(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = Path(tmpdir) / "metrics.json"
            fpath.write_text(json.dumps({"a": 1, "b": None}))

            update_metrics(fpath, {"c": None, "d": 5})

            result = json.loads(fpath.read_text())
            assert result == {"a": 1, "d": 5}
            assert "b" not in result


class TestComputeMaskSample:
    """[CUSTOM-SWE-LOST-TRAJECTORY-MASK / CUSTOM-SWE-MASK-SAMPLE] Direct, fixture-free
    coverage of the masking decision itself -- _inner_responses needs a real Ray remote
    call, apptainer command, and OpenHands trajectory to exercise end-to-end, so the
    4-condition OR is extracted into _compute_mask_sample specifically to make this
    testable in isolation.
    """

    def _clean(self, **overrides) -> bool:
        defaults = dict(
            resolved_now=False,
            agent_error_kind=None,
            eval_timed_out=False,
            agent_timed_out=False,
            lost_trajectory=False,
        )
        defaults.update(overrides)
        return _compute_mask_sample(**defaults)

    def test_clean_run_not_masked(self) -> None:
        assert self._clean() is False

    def test_resolved_via_max_iteration_is_masked(self) -> None:
        assert self._clean(resolved_now=True, agent_error_kind="max_iteration") is True

    def test_resolved_via_context_window_keeps_its_reward(self) -> None:
        # [CUSTOM-SWE-CONTEXT-KEEP-REWARD] As harbor_agent: a resolved episode that filled the
        # context trains as 1.
        assert self._clean(resolved_now=True, agent_error_kind="context_window") is False

    def test_unresolved_with_max_iteration_not_masked(self) -> None:
        # Condition 1 requires BOTH resolved_now and the error kind -- an unresolved
        # (failed) run that merely hit max-iteration isn't "accidental reward", it's a
        # real failure, scored (correctly) as reward=0 without masking.
        assert self._clean(resolved_now=False, agent_error_kind="max_iteration") is False

    def test_other_error_kind_not_masked(self) -> None:
        assert self._clean(resolved_now=True, agent_error_kind="stuck_in_loop") is False

    def test_eval_timed_out_is_masked(self) -> None:
        assert self._clean(eval_timed_out=True) is True

    def test_hard_kill_after_the_agent_used_its_budget_is_not_masked(self) -> None:
        # [CUSTOM-SWE-AGENT-DEADLINE] A hard kill after the agent ran trains as 0, as harbor
        # trains its post-agent failures: masking it would reward running out the clock.
        assert self._clean(agent_timed_out=True, agent_soft_stop="budget") is False
        assert self._clean(agent_timed_out=True, agent_soft_stop="budget", lost_trajectory=True) is True

    def test_hard_kill_without_a_soft_stop_is_masked(self) -> None:
        # [CUSTOM-SWE-AGENT-BUDGET] Setup took the whole timeout (or the deadline patch is
        # missing): the agent never got its budget.
        assert self._clean(agent_timed_out=True) is True

    def test_setup_overrun_is_masked(self) -> None:
        # [CUSTOM-SWE-AGENT-BUDGET] Stopped at the latest stop before its budget was used up.
        assert self._clean(agent_error_kind="setup_overrun") is True
        assert self._clean(resolved_now=True, agent_error_kind="setup_overrun") is True
        assert self._clean(agent_timed_out=True, agent_soft_stop="setup_overrun") is True

    def test_soft_stop_after_the_budget_is_graded(self) -> None:
        assert self._clean(agent_error_kind="wall_clock_timeout", agent_soft_stop="budget") is False

    def test_wall_clock_timeout_is_graded(self) -> None:
        assert self._clean(resolved_now=True, agent_error_kind="wall_clock_timeout") is False
        assert self._clean(resolved_now=False, agent_error_kind="wall_clock_timeout") is False

    def test_lost_trajectory_is_masked(self) -> None:
        # The exact bug this item fixes: an agent subprocess crash that produces zero
        # messages, previously scored as a legitimate reward-0 sample instead of excluded.
        assert self._clean(lost_trajectory=True) is True

    def test_lost_trajectory_masked_even_if_resolved(self) -> None:
        # Shouldn't happen in practice (an empty trajectory can't resolve), but the OR
        # must not accidentally become conditional on resolved_now being False.
        assert self._clean(resolved_now=True, lost_trajectory=True) is True


class TestHitContextLimit:
    """[CUSTOM-SWE-CONTEXT-LIMIT-FROM-TOKENS] Context overflow detected from token counts."""

    @staticmethod
    def _assistant(prompt_len: int, generation_len: int) -> dict:
        return {
            "role": "assistant",
            "content": "x",
            "prompt_token_ids": [0] * prompt_len,
            "generation_token_ids": [0] * generation_len,
        }

    def test_generation_filling_the_context_hits_the_limit(self) -> None:
        messages = [{"role": "user", "content": "task"}, self._assistant(100, 28)]
        assert _hit_context_limit(messages, 128) is True

    def test_generation_below_the_context_does_not(self) -> None:
        messages = [{"role": "user", "content": "task"}, self._assistant(100, 27)]
        assert _hit_context_limit(messages, 128) is False

    def test_messages_without_token_ids_are_ignored(self) -> None:
        messages = [{"role": "assistant", "content": "x" * 1000}]
        assert _hit_context_limit(messages, 128) is False

    def test_unset_max_model_len_disables_the_check(self) -> None:
        assert _hit_context_limit([self._assistant(100, 28)], None) is False


########################################
# BaseDatasetHarnessProcessor tests
########################################


class TestBaseDatasetHarnessProcessor:
    def test_parent_dir(self) -> None:
        config = _minimal_server_config()
        processor = BaseDatasetHarnessProcessor(config=config)
        assert processor.parent_dir == Path(swe_app.__file__).parent

    def test_setup_returns_none(self) -> None:
        config = _minimal_server_config()
        processor = BaseDatasetHarnessProcessor(config=config)
        assert processor.setup() is None

    def test_get_run_command_returns_none(self) -> None:
        config = _minimal_server_config()
        processor = BaseDatasetHarnessProcessor(config=config)
        assert processor.get_run_command() is None

    def test_postprocess_after_run_returns_none(self) -> None:
        config = _minimal_server_config()
        processor = BaseDatasetHarnessProcessor(config=config)
        assert processor.postprocess_after_run(Path("/tmp/report.json")) is None

    def test_get_command_sleep_until_predictions_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir)
            processor = BaseDatasetHarnessProcessor(config=config)
            cmd = processor._get_command_sleep_until_predictions_file()
            assert "until" in cmd
            assert "sleep 5" in cmd
            assert str(config.output_for_eval_mounted_path) in cmd

    def test_run_setup_command_success(self) -> None:
        config = _minimal_server_config()
        processor = BaseDatasetHarnessProcessor(config=config)
        processor._run_setup_command("true")

    def test_run_setup_command_failure(self) -> None:
        config = _minimal_server_config()
        processor = BaseDatasetHarnessProcessor(config=config)
        with pytest.raises(AssertionError, match="Command failed"):
            processor._run_setup_command("false")

    def test_setup_directory_lock(self) -> None:
        config = _minimal_server_config()
        processor = BaseDatasetHarnessProcessor(config=config)
        with tempfile.TemporaryDirectory() as tmpdir:
            setup_dir = Path(tmpdir) / "target"
            setup_dir.mkdir()
            lock_path = setup_dir.parent / f".{setup_dir.name}.lockdir"
            with processor._setup_directory_lock(setup_dir, "test"):
                assert lock_path.exists()
            assert not lock_path.exists()

    def test_setup_directory_lock_stale_lock(self) -> None:
        config = _minimal_server_config()
        processor = BaseDatasetHarnessProcessor(config=config)
        with tempfile.TemporaryDirectory() as tmpdir:
            setup_dir = Path(tmpdir) / "target"
            setup_dir.mkdir()
            lock_path = setup_dir.parent / f".{setup_dir.name}.lockdir"
            lock_path.mkdir()
            # Make it appear stale by backdating mtime
            import os

            old_time = time.time() - 7200  # 2 hours ago
            os.utime(lock_path, (old_time, old_time))

            with processor._setup_directory_lock(setup_dir, "test"):
                pass  # should break the stale lock


########################################
# NVInternalDatasetProcessor tests
########################################


class TestNVInternalDatasetProcessor:
    def _make_processor(self, tmpdir, instance_dict_override=None) -> NVInternalDatasetProcessor:
        instance_dict = {
            "base_dockerfile": "ENV FOO=bar",
            "instance_dockerfile": "ENV BAZ=qux",
            "before_repo_set_cmd": "cd /app\npip install .",
            "selected_test_files_to_run": '["test_a.py", "test_b.py"]',
            "run_script.sh": "#!/bin/bash\npytest $1",
            "parsing_script.py": "import sys\nprint('done')",
            "base_commit": "abc123",
        }
        if instance_dict_override:
            instance_dict.update(instance_dict_override)

        config = _make_instance_config(
            tmpdir,
            problem_info={
                "problem_statement": "Fix bug",
                "instance_id": "nv__test-123",
                "base_commit": "abc123",
                "dataset_name": "nv-internal-1",
                "split": "test",
                "instance_dict": json.dumps(instance_dict),
                "container_formatter": ["docker://custom/{instance_id}"],
            },
        )
        return NVInternalDatasetProcessor(config=config)

    def test_get_run_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = self._make_processor(tmpdir)
            result = processor.get_run_command()
            assert isinstance(result, ExecuteContainerCommandArgs)
            assert result.mode == "eval"
            assert "git reset --hard abc123" in result.command
            assert "git apply" in result.command
            assert "run_script.sh" in result.command
            assert "parsing_script.py" in result.command

    def test_get_run_command_env_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = self._make_processor(
                tmpdir,
                {
                    "base_dockerfile": "ENV KEY=VALUE\nENV SPACE_KEY some_value",
                    "instance_dockerfile": "",
                },
            )
            result = processor.get_run_command()
            assert "export KEY=VALUE" in result.command
            assert 'export SPACE_KEY="some_value"' in result.command

    def test_get_run_command_list_test_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = self._make_processor(
                tmpdir,
                {
                    "selected_test_files_to_run": ["test_x.py", "test_y.py"],
                },
            )
            result = processor.get_run_command()
            assert "test_x.py,test_y.py" in result.command

    def test_get_run_command_no_repo_cmd(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = self._make_processor(
                tmpdir,
                {
                    "before_repo_set_cmd": "",
                },
            )
            result = processor.get_run_command()
            assert isinstance(result, ExecuteContainerCommandArgs)

    def test_check_tests_passed_all_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = self._make_processor(tmpdir)
            result = processor.check_tests_passed(
                {"tests": [{"name": "test_a", "status": "PASSED"}, {"name": "test_b", "status": "PASSED"}]},
                {"test_a"},
                {"test_b"},
            )
            assert result is True

    def test_check_tests_passed_some_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = self._make_processor(tmpdir)
            result = processor.check_tests_passed(
                {"tests": [{"name": "test_a", "status": "PASSED"}, {"name": "test_b", "status": "FAILED"}]},
                {"test_a"},
                {"test_b"},
            )
            assert result is False

    def test_check_tests_passed_empty_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = self._make_processor(tmpdir)
            assert processor.check_tests_passed({}, set(), set()) is False
            assert processor.check_tests_passed(None, set(), set()) is False

    def test_check_tests_passed_no_passed_tests(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = self._make_processor(tmpdir)
            result = processor.check_tests_passed(
                {"tests": [{"name": "test_a", "status": "FAILED"}]},
                {"test_a"},
                set(),
            )
            assert result is False

    def test_check_tests_passed_empty_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = self._make_processor(tmpdir)
            result = processor.check_tests_passed(
                {"tests": [{"name": "test_a", "status": "PASSED"}]},
                set(),
                set(),
            )
            assert result is False

    def test_postprocess_after_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = self._make_processor(
                tmpdir,
                {
                    "fail_to_pass": '["test_a"]',
                    "pass_to_pass": '["test_b"]',
                },
            )
            report_file = Path(tmpdir) / "report.json"
            report_file.write_text(
                json.dumps(
                    {
                        "tests": [
                            {"name": "test_a", "status": "PASSED"},
                            {"name": "test_b", "status": "PASSED"},
                        ]
                    }
                )
            )
            processor.postprocess_after_run(report_file)
            result = json.loads(report_file.read_text())
            assert processor.config.instance_id in result
            assert result[processor.config.instance_id]["resolved"] is True

    def test_postprocess_after_run_list_f2p(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = self._make_processor(
                tmpdir,
                {
                    "fail_to_pass_select": ["test_a"],
                    "pass_to_pass_select": ["test_b"],
                },
            )
            report_file = Path(tmpdir) / "report.json"
            report_file.write_text(
                json.dumps(
                    {
                        "tests": [
                            {"name": "test_a", "status": "PASSED"},
                            {"name": "test_b", "status": "FAILED"},
                        ]
                    }
                )
            )
            processor.postprocess_after_run(report_file)
            result = json.loads(report_file.read_text())
            assert result[processor.config.instance_id]["resolved"] is False


########################################
# SWERebenchDatasetProcessor tests
########################################


class TestSWERebenchDatasetProcessor:
    def test_normalize_test_name_timing_bracket(self) -> None:
        assert SWERebenchDatasetProcessor._normalize_test_name("test_foo [1.5ms]") == "test_foo"

    def test_normalize_test_name_timing_in(self) -> None:
        assert SWERebenchDatasetProcessor._normalize_test_name("test_foo in 200 msec") == "test_foo"

    def test_normalize_test_name_timing_paren(self) -> None:
        assert SWERebenchDatasetProcessor._normalize_test_name("test_foo (1.5s)") == "test_foo"

    def test_normalize_test_name_no_change(self) -> None:
        assert SWERebenchDatasetProcessor._normalize_test_name("test_bar") == "test_bar"

    def test_normalize_test_name_multiple_patterns(self) -> None:
        # Only the matching pattern should be removed
        assert SWERebenchDatasetProcessor._normalize_test_name("test_foo [2s]") == "test_foo"
        assert SWERebenchDatasetProcessor._normalize_test_name("test_foo [200ms]") == "test_foo"

    def test_get_run_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_dict = {
                "install_config": {
                    "test_cmd": ["pytest tests/"],
                    "install": ["pip install -e ."],
                    "log_parser": "pytest_parser",
                },
                "repo": "owner/repo_name",
                "test_patch": "diff --git a/test.py b/test.py\n",
                "FAIL_TO_PASS": '["test_a"]',
                "PASS_TO_PASS": '["test_b"]',
            }
            config = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "owner__repo-123",
                    "base_commit": "abc",
                    "dataset_name": "SWE-rebench",
                    "split": "test",
                    "instance_dict": json.dumps(instance_dict),
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            processor = SWERebenchDatasetProcessor(config=config)
            result = processor.get_run_command()
            assert isinstance(result, ExecuteContainerCommandArgs)
            assert "pytest tests/" in result.command
            assert "pip install -e ." in result.command
            assert "git apply" in result.command
            assert result.mode == "eval"

            # Check that eval metadata files were written
            eval_meta_dir = config.persistent_dir / "eval_meta"
            assert (eval_meta_dir / "expected_passed.json").exists()
            assert (eval_meta_dir / "fail_to_pass.json").exists()
            assert (eval_meta_dir / "pass_to_pass.json").exists()

    def test_get_run_command_activates_conda_v1(self) -> None:
        """[CUSTOM-SWEREBENCH-EVAL-CONDA-ACTIVATE] The eval script must activate `testbed` for
        V1 -- previously didn't, leaving `pytest` unresolved."""
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_dict = {
                "install_config": {"test_cmd": ["pytest tests/"], "install": ["pip install -e ."]},
                "repo": "owner/repo_name",
                "test_patch": "",
                "FAIL_TO_PASS": [],
                "PASS_TO_PASS": [],
            }
            config = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "owner__repo-123",
                    "base_commit": "abc",
                    "dataset_name": "SWE-rebench",
                    "split": "test",
                    "instance_dict": json.dumps(instance_dict),
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            processor = SWERebenchDatasetProcessor(config=config)
            result = processor.get_run_command()
            assert "conda activate testbed" in result.command
            assert "swebench_matterhorn" not in result.command
            # Must run before the install/test commands, and fail open (guarded + `|| true`).
            assert result.command.index("conda activate testbed") < result.command.index("pip install -e .")
            assert "if [ -d /opt/conda/envs/testbed ]" in result.command

    def test_get_run_command_activates_conda_v2(self) -> None:
        """V2 instances activate `swebench_matterhorn` instead of `testbed`."""
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_dict = {
                "install_config": {"test_cmd": ["pytest tests/"], "install": ["pip install -e ."]},
                "repo": "owner/repo_name",
                "test_patch": "",
                "FAIL_TO_PASS": [],
                "PASS_TO_PASS": [],
            }
            config = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "owner__repo-123",
                    "base_commit": "abc",
                    "dataset_name": "SWE-rebench-V2",
                    "split": "test",
                    "instance_dict": json.dumps(instance_dict),
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            processor = SWERebenchDatasetProcessor(config=config)
            result = processor.get_run_command()
            assert "conda activate swebench_matterhorn" in result.command

    def test_get_run_command_string_test_cmd(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_dict = {
                "install_config": {"test_cmd": "pytest tests/", "install": "pip install ."},
                "repo": "owner/repo",
                "test_patch": "",
                "FAIL_TO_PASS": [],
                "PASS_TO_PASS": [],
            }
            config = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "owner__repo-1",
                    "base_commit": "abc",
                    "dataset_name": "SWE-rebench",
                    "split": "test",
                    "instance_dict": json.dumps(instance_dict),
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            processor = SWERebenchDatasetProcessor(config=config)
            result = processor.get_run_command()
            assert "pytest tests/" in result.command

    def test_postprocess_no_test_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_dict = {"install_config": {"log_parser": "pytest_parser"}}
            config = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "owner__repo-1",
                    "base_commit": "abc",
                    "dataset_name": "SWE-rebench",
                    "split": "test",
                    "instance_dict": json.dumps(instance_dict),
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            processor = SWERebenchDatasetProcessor(config=config)
            report_file = Path(tmpdir) / "report.json"
            report_file.write_text("{}")
            # test_output.log does not exist
            processor.postprocess_after_run(report_file)
            result = json.loads(report_file.read_text())
            assert result["owner__repo-1"]["resolved"] is False
            assert "No test output" in result["owner__repo-1"]["error"]

    def test_get_run_command_reads_patch_from_output_for_eval_jsonl(self) -> None:
        """[CUSTOM-SWEREBENCH-PATCH-NO-PYTHON3] Must read the model patch via a plain `cp`
        from the directory-mounted model_patch_path (/trajectories_mount/patch.diff), not the
        broken /root/patch.diff single-file bind mount, and not via python3 (some images have
        no python3 binary at all), while still recording the real git-apply exit code."""
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_dict = {
                "install_config": {"test_cmd": ["pytest tests/"], "install": ["pip install -e ."]},
                "repo": "owner/repo_name",
                "test_patch": "",
                "FAIL_TO_PASS": [],
                "PASS_TO_PASS": [],
            }
            config = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "owner__repo-123",
                    "base_commit": "abc",
                    "dataset_name": "SWE-rebench",
                    "split": "test",
                    "instance_dict": json.dumps(instance_dict),
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            processor = SWERebenchDatasetProcessor(config=config)
            result = processor.get_run_command()
            assert "git apply --reject --recount --ignore-space-change --whitespace=nowarn /root/patch.diff" not in (
                result.command
            )
            # "python3" may still appear in explanatory bash comments (harmless), but must not
            # be invoked anywhere in the actual script.
            assert not any(line.split("#", 1)[0].strip().startswith("python3") for line in result.command.splitlines())
            assert "/tmp/model_patch.diff" in result.command
            assert f"cp {config.base_mounted_dir}/patch.diff /tmp/model_patch.diff" in result.command
            assert "PATCH_APPLY_RC" in result.command
            assert "patch_apply_rc" in result.command

    def test_postprocess_patch_apply_rc_zero_is_applied(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_dict = {"install_config": {"log_parser": "pytest_parser"}}
            config = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "owner__repo-1",
                    "base_commit": "abc",
                    "dataset_name": "SWE-rebench",
                    "split": "test",
                    "instance_dict": json.dumps(instance_dict),
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            processor = SWERebenchDatasetProcessor(config=config)
            report_file = Path(tmpdir) / "report.json"
            report_file.write_text("{}")
            (Path(tmpdir) / "patch_apply_rc").write_text("0\n")
            # test_output.log still does not exist -- only checking patch_successfully_applied
            processor.postprocess_after_run(report_file)
            result = json.loads(report_file.read_text())
            assert result["owner__repo-1"]["patch_successfully_applied"] is True

    def test_postprocess_patch_apply_rc_nonzero_is_not_applied(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_dict = {"install_config": {"log_parser": "pytest_parser"}}
            config = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "owner__repo-1",
                    "base_commit": "abc",
                    "dataset_name": "SWE-rebench",
                    "split": "test",
                    "instance_dict": json.dumps(instance_dict),
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            processor = SWERebenchDatasetProcessor(config=config)
            report_file = Path(tmpdir) / "report.json"
            report_file.write_text("{}")
            (Path(tmpdir) / "patch_apply_rc").write_text("1\n")
            processor.postprocess_after_run(report_file)
            result = json.loads(report_file.read_text())
            assert result["owner__repo-1"]["patch_successfully_applied"] is False

    def test_postprocess_missing_patch_apply_rc_is_not_applied(self) -> None:
        """A missing patch_apply_rc file (e.g. the container crashed before reaching that
        point) must be treated as a failed apply, not a silent success -- the old hardcoded
        `True` default this replaces.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_dict = {"install_config": {"log_parser": "pytest_parser"}}
            config = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "owner__repo-1",
                    "base_commit": "abc",
                    "dataset_name": "SWE-rebench",
                    "split": "test",
                    "instance_dict": json.dumps(instance_dict),
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            processor = SWERebenchDatasetProcessor(config=config)
            report_file = Path(tmpdir) / "report.json"
            report_file.write_text("{}")
            # patch_apply_rc not written at all
            processor.postprocess_after_run(report_file)
            result = json.loads(report_file.read_text())
            assert result["owner__repo-1"]["patch_successfully_applied"] is False


########################################
# SweBenchDatasetProcessor tests
########################################


class TestSweBenchDatasetProcessor:
    def test_setup_already_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _minimal_server_config()

            with patch.object(
                BaseDatasetHarnessProcessor,
                "parent_dir",
                new_callable=lambda: property(lambda self: Path(tmpdir)),
            ):
                setup_dir = Path(tmpdir) / "swe_swebench_setup"
                setup_dir.mkdir()
                swebench_dir = setup_dir / "SWE-bench"
                swebench_dir.mkdir()
                (setup_dir / "uv").mkdir()
                (setup_dir / "python").mkdir()

                processor = SweBenchDatasetProcessor(config=config)
                result = processor.setup()
                assert result == setup_dir

    def test_get_run_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir)
            processor = SweBenchDatasetProcessor(config=config)
            result = processor.get_run_command()
            assert isinstance(result, ExecuteContainerCommandArgs)
            assert "run_local_evaluation" in result.command
            assert "django__django-12345" in result.command
            assert result.mode == "eval"
            assert result.timeout == config.swebench_tests_timeout + 120


########################################
# SweBenchMultilingualDatasetProcessor tests
########################################


class TestSweBenchMultilingualDatasetProcessor:
    def test_get_run_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(
                tmpdir,
                swebench_multilingual_setup_dir=Path(tmpdir) / "swebench_ml",
            )
            processor = SweBenchMultilingualDatasetProcessor(config=config)
            result = processor.get_run_command()
            assert isinstance(result, ExecuteContainerCommandArgs)
            assert "SWE-bench_Multilingual" in result.command
            assert result.mode == "eval"


########################################
# R2EGymDatasetProcessor tests
########################################


class TestR2EGymDatasetProcessor:
    def test_get_run_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir)
            processor = R2EGymDatasetProcessor(config=config)
            result = processor.get_run_command()
            assert isinstance(result, ExecuteContainerCommandArgs)
            assert "run_local_evaluation.py" in result.command
            assert result.mode == "eval"


########################################
# OpenHandsHarnessProcessor tests
########################################


class TestOpenHandsHarnessProcessor:
    def test_get_run_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenHandsHarnessProcessor(config=config)
            result = processor.get_run_command()
            assert isinstance(result, ExecuteContainerCommandArgs)
            assert result.mode == "agent"
            assert "timeout" in result.command
            assert "run_infer.sh" in self._read_agent_script(config)

    def test_max_output_tokens_written_to_openhands_config(self) -> None:
        # [CUSTOM-SWE-MAX-OUTPUT-TOKENS] tokens_to_generate (from the request's max_output_tokens)
        # reaches the [llm.model] section of the OpenHands config the agent script writes.
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(
                tmpdir, inference_params={"temperature": 1.0, "top_p": 1.0, "tokens_to_generate": 4096}
            )
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            OpenHandsHarnessProcessor(config=config).get_run_command()
            assert "max_output_tokens = 4096" in self._read_agent_script(config)

    def test_max_output_tokens_omitted_when_unset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            OpenHandsHarnessProcessor(config=config).get_run_command()
            assert "max_output_tokens" not in self._read_agent_script(config)

    def test_agent_budget_and_latest_stop_are_exported(self) -> None:
        # [CUSTOM-SWE-AGENT-DEADLINE, CUSTOM-SWE-AGENT-BUDGET] The budget (counted by the patch from
        # when the agent starts) leaves the setup allowance and the grace; the latest stop (epoch
        # seconds from the script start) leaves only the grace.
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(
                tmpdir,
                swebench_agent_timeout=2200,
                swebench_agent_deadline_grace_seconds=300,
                swebench_agent_setup_allowance_seconds=180,
            )
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            OpenHandsHarnessProcessor(config=config).get_run_command()
            script = self._read_agent_script(config)
            assert "export NEMO_GYM_AGENT_BUDGET_SECONDS=1720 && " in script
            assert "export NEMO_GYM_AGENT_DEADLINE=$(( $(date +%s) + 1900 )) && " in script
            assert (
                "export NEMO_GYM_AGENT_DEADLINE_STATE_FPATH=/trajectories_mount/agent_deadline_state.json && "
                in script
            )
            assert script.index("NEMO_GYM_AGENT_DEADLINE=") < script.index("run_infer.sh")

    @pytest.mark.parametrize(
        "overrides",
        [
            dict(swebench_agent_deadline_grace_seconds=0),
            dict(
                swebench_agent_timeout=600,
                swebench_agent_deadline_grace_seconds=300,
                swebench_agent_setup_allowance_seconds=300,
            ),
        ],
    )
    def test_agent_deadline_disabled(self, overrides) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir, **overrides)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            OpenHandsHarnessProcessor(config=config).get_run_command()
            assert "NEMO_GYM_AGENT_" not in self._read_agent_script(config)

    def _read_agent_script(self, config) -> str:
        # The script is written at persistent_dir / agent_script_{agent_run_id}.sh
        script_path = config.persistent_dir / f"agent_script_{config.agent_run_id}.sh"
        return script_path.read_text()

    def test_get_run_command_with_debug(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir, debug=True)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenHandsHarnessProcessor(config=config)
            processor.get_run_command()
            assert "NG_PROFILING_DIR" in self._read_agent_script(config)

    def test_get_run_command_with_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir, openhands_should_log=True)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenHandsHarnessProcessor(config=config)
            processor.get_run_command()
            assert "LOG_LEVEL=DEBUG" in self._read_agent_script(config)

    def test_get_run_command_nv_internal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "nv__test-1",
                    "base_commit": "abc",
                    "dataset_name": "nv-internal-1",
                    "split": "test",
                    "instance_dict": "{}",
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenHandsHarnessProcessor(config=config)
            processor.get_run_command()
            assert "cryptography" in self._read_agent_script(config)

    def test_get_run_command_swe_rebench(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "owner__repo-1",
                    "base_commit": "abc",
                    "dataset_name": "SWE-rebench",
                    "split": "test",
                    "instance_dict": "{}",
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenHandsHarnessProcessor(config=config)
            processor.get_run_command()
            script = self._read_agent_script(config)
            # Should skip workspace check for SWE-rebench
            assert "Exiting because /workspace" not in script

    def test_get_run_command_with_prompt_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(
                tmpdir,
                resolved_user_prompt_template="/path/to/user_prompt.j2",
                resolved_system_prompt_template="/path/to/system_prompt.j2",
            )
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenHandsHarnessProcessor(config=config)
            processor.get_run_command()
            script = self._read_agent_script(config)
            assert "user_prompt.j2" in script
            assert "system_prompt.j2" in script

    def test_get_run_command_diversify_tool_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir, resolved_diversify_tool_names=True)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenHandsHarnessProcessor(config=config)
            processor.get_run_command()
            assert "DIVERSIFY_TOOL_NAMES=true" in self._read_agent_script(config)

    def test_get_run_command_camel_case_tool_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir, resolved_camel_case_tool_names=True)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenHandsHarnessProcessor(config=config)
            processor.get_run_command()
            assert "CAMEL_CASE_TOOL_NAMES=true" in self._read_agent_script(config)


########################################
# runner_ray_remote tests
########################################


class TestRunnerRayRemote:
    def test_is_ray_remote(self) -> None:
        assert hasattr(runner_ray_remote, "remote")


########################################
# ActiveContainerCommand tests
########################################


class TestActiveContainerCommand:
    @pytest.mark.asyncio
    async def test_creation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "test.log"
            log_file = open(log_path, "w")
            try:
                process = await asyncio.create_subprocess_shell("true", stdout=log_file, stderr=log_file)
                cmd = ActiveContainerCommand(
                    process=process,
                    log_file=log_file,
                    log_file_path=log_path,
                )
                assert cmd.log_file_path == log_path
                await process.wait()
            finally:
                log_file.close()


########################################
# RunOpenHandsAgent tests
########################################


class TestRunOpenHandsAgent:
    def _make_agent(self, tmpdir, **overrides) -> RunOpenHandsAgent:
        config = _make_instance_config(tmpdir, **overrides)
        return RunOpenHandsAgent(config=config)

    def test_openhands_dir_copy_from_host_no_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._make_agent(tmpdir)
            # Create required dirs
            eval_dir = Path(agent.config.openhands_setup_dir) / "OpenHands" / agent.config.eval_dir_in_openhands
            eval_dir.mkdir(parents=True, exist_ok=True)
            traj_root = agent.config.trajectories_root
            traj_root.mkdir(parents=True, exist_ok=True)

            result = agent._openhands_dir_copy_from_host(output_file_path=None)
            assert result is None

    def test_openhands_dir_copy_from_host_with_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._make_agent(tmpdir)
            eval_dir = Path(agent.config.openhands_setup_dir) / "OpenHands" / agent.config.eval_dir_in_openhands
            eval_dir.mkdir(parents=True, exist_ok=True)
            traj_root = agent.config.trajectories_root
            traj_root.mkdir(parents=True, exist_ok=True)

            # Create an output file in the eval dir
            output_file = eval_dir / "output.jsonl"
            output_file.write_text('{"test": true}\n')

            agent.config.prediction_path.parent.mkdir(parents=True, exist_ok=True)
            result = agent._openhands_dir_copy_from_host(output_file_path=str(output_file))
            assert result == str(agent.config.prediction_path)
            assert agent.config.prediction_path.exists()

    def test_openhands_dir_copy_from_host_relative_output_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._make_agent(tmpdir)
            eval_dir = Path(agent.config.openhands_setup_dir) / "OpenHands" / agent.config.eval_dir_in_openhands
            eval_dir.mkdir(parents=True, exist_ok=True)
            traj_root = agent.config.trajectories_root
            traj_root.mkdir(parents=True, exist_ok=True)

            # Create output.jsonl in a subdirectory matching the glob pattern
            sub_dir = eval_dir / "a" / "b" / "c"
            sub_dir.mkdir(parents=True)
            (sub_dir / "output.jsonl").write_text('{"data": 1}\n')

            agent.config.prediction_path.parent.mkdir(parents=True, exist_ok=True)
            result = agent._openhands_dir_copy_from_host(output_file_path="nonexistent.jsonl")
            assert result is not None

    def test_openhands_dir_copy_no_output_file_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._make_agent(tmpdir)
            eval_dir = Path(agent.config.openhands_setup_dir) / "OpenHands" / agent.config.eval_dir_in_openhands
            eval_dir.mkdir(parents=True, exist_ok=True)
            traj_root = agent.config.trajectories_root
            traj_root.mkdir(parents=True, exist_ok=True)

            agent.config.prediction_path.parent.mkdir(parents=True, exist_ok=True)
            with pytest.raises(FileNotFoundError, match="No output.jsonl found"):
                agent._openhands_dir_copy_from_host(output_file_path="nonexistent.jsonl")

    @pytest.mark.asyncio
    async def test_start_container_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._make_agent(tmpdir)
            agent.config.persistent_dir.mkdir(parents=True, exist_ok=True)

            cmd = ExecuteContainerCommandArgs(
                command="echo hello",
                expected_file_pattern="/tmp/*.json",
                mode="agent",
                timeout=10,
            )

            active = await agent._start_container_command(cmd, "echo done")
            await active.process.wait()
            active.log_file.close()
            assert active.log_file_path.exists()

    @pytest.mark.asyncio
    async def test_finish_container_command_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._make_agent(tmpdir)
            agent.config.persistent_dir.mkdir(parents=True, exist_ok=True)

            expected_file = Path(tmpdir) / "output.json"
            expected_file.write_text("{}")

            cmd = ExecuteContainerCommandArgs(
                command="echo hello",
                expected_file_pattern=str(expected_file),
                mode="eval",
                timeout=10,
            )
            active = await agent._start_container_command(cmd, "echo done")
            result = await agent._finish_container_command(active, cmd)
            assert result == str(expected_file)

    @pytest.mark.asyncio
    async def test_finish_container_command_no_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._make_agent(tmpdir)
            agent.config.persistent_dir.mkdir(parents=True, exist_ok=True)

            cmd = ExecuteContainerCommandArgs(
                command="echo hello",
                expected_file_pattern=str(Path(tmpdir) / "nonexistent*.json"),
                mode="eval",
                timeout=10,
            )
            active = await agent._start_container_command(cmd, "echo done")
            with pytest.raises(ValueError, match="Expected exactly one file"):
                await agent._finish_container_command(active, cmd)

    @pytest.mark.asyncio
    async def test_finish_container_command_multiple_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._make_agent(tmpdir)
            agent.config.persistent_dir.mkdir(parents=True, exist_ok=True)

            (Path(tmpdir) / "output1.json").write_text("{}")
            import time as _time

            _time.sleep(0.05)
            (Path(tmpdir) / "output2.json").write_text("{}")

            cmd = ExecuteContainerCommandArgs(
                command="echo hello",
                expected_file_pattern=str(Path(tmpdir) / "output*.json"),
                mode="eval",
                timeout=10,
            )
            active = await agent._start_container_command(cmd, "echo done")
            result = await agent._finish_container_command(active, cmd)
            assert "output2.json" in result  # should pick latest

    @pytest.mark.asyncio
    async def test_finish_container_command_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._make_agent(tmpdir)
            agent.config.persistent_dir.mkdir(parents=True, exist_ok=True)

            cmd = ExecuteContainerCommandArgs(
                command="sleep 100",
                expected_file_pattern=str(Path(tmpdir) / "*.json"),
                mode="agent",
                timeout=1,
            )
            active = await agent._start_container_command(cmd, "sleep 100")
            with pytest.raises(ValueError, match="timed out"):
                await agent._finish_container_command(active, cmd)

    @pytest.mark.asyncio
    async def test_finish_container_command_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._make_agent(tmpdir)
            agent.config.persistent_dir.mkdir(parents=True, exist_ok=True)

            cmd = ExecuteContainerCommandArgs(
                command="exit 1",
                expected_file_pattern=str(Path(tmpdir) / "*.json"),
                mode="eval",
                timeout=10,
            )
            active = await agent._start_container_command(cmd, "bash -c 'exit 1'")
            with pytest.raises(RuntimeError, match="Command failed with return code"):
                await agent._finish_container_command(active, cmd)

    @pytest.mark.asyncio
    async def test_kill_active_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._make_agent(tmpdir)
            agent.config.persistent_dir.mkdir(parents=True, exist_ok=True)

            cmd = ExecuteContainerCommandArgs(
                command="sleep 100",
                expected_file_pattern="/tmp/*.json",
                mode="agent",
                timeout=60,
            )
            active = await agent._start_container_command(cmd, "sleep 100")
            await agent._kill_active_command(active)
            assert active.process.returncode is not None

    # [CUSTOM-SWE-AGENT-BUDGET] A hard-killed agent leaves no output.jsonl: whether the soft
    # deadline stopped it first comes from the patch's state file.
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "state, expected",
        [
            (None, None),
            ({"stopped_at": None, "capped": False}, None),
            ({"stopped_at": 1.0, "capped": False}, "budget"),
            ({"stopped_at": 1.0, "capped": True}, "setup_overrun"),
        ],
    )
    async def test_a_killed_agent_records_whether_it_was_stopped_first(self, tmp_path, state, expected) -> None:
        agent = self._make_agent(str(tmp_path), swebench_agent_timeout=0)
        agent.config.metrics_fpath.write_text("{}")
        if state is not None:
            (agent.config.persistent_dir / swe_app.AGENT_DEADLINE_STATE_FILENAME).write_text(json.dumps(state))
        with (
            patch.object(RunOpenHandsAgent, "_start_container_command", new=AsyncMock(return_value=MagicMock())),
            patch.object(
                RunOpenHandsAgent, "_finish_container_command", new=AsyncMock(side_effect=ValueError("timed out"))
            ),
            patch.object(RunOpenHandsAgent, "_kill_active_command", new=AsyncMock()),
        ):
            assert await agent.process_single_datapoint() is None
        metrics = SWEBenchMetrics.model_validate(json.loads(agent.config.metrics_fpath.read_text()))
        assert metrics.agent_timed_out is True
        assert metrics.agent_soft_stop == expected

    # [CUSTOM-VM-SCOPE-KILL] In the VM sidecar the local process is the ssh client: the container's
    # scope is killed in the VM first, and ssh then exits by itself.

    @staticmethod
    async def _vm_command(tmp_path, *argv) -> ActiveContainerCommand:
        process = await asyncio.create_subprocess_exec(*argv)
        return ActiveContainerCommand(
            process=process,
            log_file=open(tmp_path / "container.log", "w"),
            log_file_path=tmp_path / "container.log",
            vm_info=VMConnectionInfo("/key", 2222),
            vm_scope_unit="nemo-gym-run_agent",
        )

    @staticmethod
    def _remote_kill(active: ActiveContainerCommand) -> AsyncMock:
        async def kill_scope(info, unit):
            active.process.terminate()  # the container died in the VM: ssh returns
            return True

        return AsyncMock(side_effect=kill_scope)

    @pytest.mark.asyncio
    async def test_killing_a_vm_command_kills_its_scope_before_ssh(self, tmp_path) -> None:
        agent = self._make_agent(str(tmp_path))
        active = await self._vm_command(tmp_path, "sleep", "100")
        with patch.object(swe_app, "kill_scope_in_vm", new=self._remote_kill(active)) as kill_scope:
            await agent._kill_active_command(active)
        kill_scope.assert_awaited_once_with(active.vm_info, "nemo-gym-run_agent")
        assert active.process.returncode == -signal.SIGTERM  # exited by itself, not SIGKILLed here

    @pytest.mark.asyncio
    async def test_a_timed_out_vm_command_has_its_scope_killed(self, tmp_path) -> None:
        agent = self._make_agent(str(tmp_path))
        active = await self._vm_command(tmp_path, "sleep", "100")
        cmd = ExecuteContainerCommandArgs(
            command="sleep 100", expected_file_pattern=str(tmp_path / "*.json"), mode="agent", timeout=1
        )
        with patch.object(swe_app, "kill_scope_in_vm", new=self._remote_kill(active)) as kill_scope:
            with pytest.raises(ValueError, match="timed out"):
                await agent._finish_container_command(active, cmd)
        kill_scope.assert_awaited_once()
        assert active.process.returncode == -signal.SIGTERM

    @pytest.mark.asyncio
    async def test_an_ssh_failure_kills_the_vm_scope(self, tmp_path) -> None:
        # Exit 255 is ssh's own failure: the container may still be running in the VM.
        agent = self._make_agent(str(tmp_path))
        active = await self._vm_command(tmp_path, "bash", "-c", "exit 255")
        cmd = ExecuteContainerCommandArgs(
            command="x", expected_file_pattern=str(tmp_path / "*.json"), mode="eval", timeout=10
        )
        with patch.object(swe_app, "kill_scope_in_vm", new=AsyncMock(return_value=True)) as kill_scope:
            with pytest.raises(RuntimeError, match="return code 255"):
                await agent._finish_container_command(active, cmd)
        kill_scope.assert_awaited_once_with(active.vm_info, "nemo-gym-run_agent")

    @pytest.mark.asyncio
    async def test_a_host_command_is_only_killed_locally(self, tmp_path) -> None:
        agent = self._make_agent(str(tmp_path))
        cmd = ExecuteContainerCommandArgs(
            command="sleep 100", expected_file_pattern="/tmp/*.json", mode="agent", timeout=60
        )
        active = await agent._start_container_command(cmd, "sleep 100")
        assert active.vm_scope_unit is None
        with patch.object(swe_app, "kill_scope_in_vm", new=AsyncMock()) as kill_scope:
            await agent._kill_active_command(active)
        kill_scope.assert_not_awaited()
        assert active.process.returncode is not None

    @pytest.mark.asyncio
    async def test_kill_active_command_already_finished(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._make_agent(tmpdir)
            agent.config.persistent_dir.mkdir(parents=True, exist_ok=True)

            cmd = ExecuteContainerCommandArgs(
                command="true",
                expected_file_pattern="/tmp/*.json",
                mode="agent",
                timeout=10,
            )
            active = await agent._start_container_command(cmd, "true")
            await active.process.wait()
            # Should not raise even if already finished
            await agent._kill_active_command(active)


########################################
# SWEBenchWrapper tests
########################################


class TestSWEBenchWrapper:
    def test_model_post_init(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        assert wrapper._sem is not None
        assert wrapper._vllm_converter is not None
        assert wrapper._swe_bench_wrapper_server_config is not None
        assert wrapper._swe_bench_wrapper_server_config.run_session_id is not None

    def test_resolve_absolute_path_none(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        assert wrapper._resolve_absolute_path(None) is None
        assert wrapper._resolve_absolute_path("") is None

    def test_resolve_absolute_path_absolute(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        result = wrapper._resolve_absolute_path("/absolute/path/file.txt")
        assert result == "/absolute/path/file.txt"

    def test_resolve_absolute_path_relative(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        result = wrapper._resolve_absolute_path("relative/path/file.txt")
        assert result.endswith("relative/path/file.txt")
        assert Path(result).is_absolute()


class TestSWEBenchWrapperFindContainer:
    def _create_wrapper_for_find(self, monkeypatch) -> SWEBenchWrapper:
        return _create_wrapper(monkeypatch)

    def test_exact_match(self, monkeypatch) -> None:
        wrapper = self._create_wrapper_for_find(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "django__django-12345.sif"
            container_file.touch()

            data_point = {
                "instance_id": "django__django-12345",
                "dataset_name": "SWE-bench",
                "container_formatter": [str(Path(tmpdir) / "{instance_id}.sif")],
            }
            result = wrapper._find_container(data_point)
            assert result == str(container_file)

    def test_string_container_formatter(self, monkeypatch) -> None:
        wrapper = self._create_wrapper_for_find(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "django__django-12345.sif"
            container_file.touch()

            data_point = {
                "instance_id": "django__django-12345",
                "dataset_name": "SWE-bench",
                "container_formatter": str(Path(tmpdir) / "{instance_id}.sif"),
            }
            result = wrapper._find_container(data_point)
            assert result == str(container_file)

    def test_1776_replacement(self, monkeypatch) -> None:
        wrapper = self._create_wrapper_for_find(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "django_1776_django-12345.sif"
            container_file.touch()

            data_point = {
                "instance_id": "django__django-12345",
                "dataset_name": "SWE-bench",
                "container_formatter": [str(Path(tmpdir) / "{instance_id}.sif")],
            }
            result = wrapper._find_container(data_point)
            assert result == str(container_file)

    def test_s_replacement(self, monkeypatch) -> None:
        wrapper = self._create_wrapper_for_find(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "django_s_django-12345.sif"
            container_file.touch()

            data_point = {
                "instance_id": "django__django-12345",
                "dataset_name": "SWE-bench",
                "container_formatter": [str(Path(tmpdir) / "{instance_id}.sif")],
            }
            result = wrapper._find_container(data_point)
            assert result == str(container_file)

    def test_lowercase_match(self, monkeypatch) -> None:
        wrapper = self._create_wrapper_for_find(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "django_1776_django-12345.sif"
            container_file.touch()

            data_point = {
                "instance_id": "Django__Django-12345",
                "dataset_name": "SWE-bench",
                "container_formatter": [str(Path(tmpdir) / "{instance_id}.sif")],
            }
            result = wrapper._find_container(data_point)
            assert "django" in result.lower()

    def test_fuzzy_search(self, monkeypatch) -> None:
        wrapper = self._create_wrapper_for_find(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "prefix_django__django-12345_suffix.sif"
            container_file.touch()

            data_point = {
                "instance_id": "django__django-12345",
                "dataset_name": "SWE-bench",
                "container_formatter": [str(Path(tmpdir) / "{instance_id}.sif")],
            }
            result = wrapper._find_container(data_point)
            assert result == str(container_file)

    def test_not_found(self, monkeypatch) -> None:
        wrapper = self._create_wrapper_for_find(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            data_point = {
                "instance_id": "nonexistent__repo-123",
                "dataset_name": "SWE-bench",
                "container_formatter": [str(Path(tmpdir) / "{instance_id}.sif")],
            }
            with pytest.raises(FileNotFoundError, match="No container file found"):
                wrapper._find_container(data_point)

    def test_r2e_gym_dataset(self, monkeypatch) -> None:
        wrapper = self._create_wrapper_for_find(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            # R2E-Gym modifies instance_id: org__RepoName- -> reponame_final_
            container_file = Path(tmpdir) / "reponame_final_123.sif"
            container_file.touch()

            data_point = {
                "instance_id": "org__RepoName-123",
                "dataset_name": "R2E-Gym/R2E-Gym-Subset",
                "container_formatter": [str(Path(tmpdir) / "{instance_id}.sif")],
            }
            result = wrapper._find_container(data_point)
            assert result == str(container_file)

    def test_swe_rebench_dataset(self, monkeypatch) -> None:
        wrapper = self._create_wrapper_for_find(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            # SWE-rebench fuzzy match: glob {instance_id}*.sif against the directory
            container_file = Path(tmpdir) / "owner__repo-123-abc.sif"
            container_file.touch()

            data_point = {
                "instance_id": "owner__repo-123",
                "dataset_name": "SWE-rebench",
                "container_formatter": [str(Path(tmpdir) / "{instance_id}.sif")],
            }
            result = wrapper._find_container(data_point)
            assert result == str(container_file)

    def test_swe_rebench_exact_match(self, monkeypatch) -> None:
        wrapper = self._create_wrapper_for_find(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "owner__repo-123.sif"
            container_file.touch()

            data_point = {
                "instance_id": "owner__repo-123",
                "dataset_name": "SWE-rebench",
                "container_formatter": [str(Path(tmpdir) / "{instance_id}.sif")],
            }
            result = wrapper._find_container(data_point)
            assert result == str(container_file)

    def test_swe_rebench_not_found(self, monkeypatch) -> None:
        wrapper = self._create_wrapper_for_find(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            data_point = {
                "instance_id": "owner__repo-123",
                "dataset_name": "SWE-rebench",
                "container_formatter": [str(Path(tmpdir) / "{instance_id}.sif")],
            }
            with pytest.raises(FileNotFoundError, match="No SIF found"):
                wrapper._find_container(data_point)

    def test_multiple_container_formatters(self, monkeypatch) -> None:
        wrapper = self._create_wrapper_for_find(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            dir2 = Path(tmpdir) / "dir2"
            dir2.mkdir()
            container_file = dir2 / "django__django-12345.sif"
            container_file.touch()

            data_point = {
                "instance_id": "django__django-12345",
                "dataset_name": "SWE-bench",
                "container_formatter": [
                    str(Path(tmpdir) / "dir1" / "{instance_id}.sif"),
                    str(dir2 / "{instance_id}.sif"),
                ],
            }
            result = wrapper._find_container(data_point)
            assert result == str(container_file)


class TestSWEBenchWrapperBuildApptainerCommand:
    def test_basic_command(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            params = _make_instance_config(tmpdir)
            params.persistent_dir.mkdir(parents=True, exist_ok=True)
            (params.persistent_dir / "container_scripts").mkdir(parents=True, exist_ok=True)

            # Create openhands dirs needed for mount
            oh_dir = Path(params.openhands_setup_dir) / "OpenHands"
            for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
                (oh_dir / subdir).mkdir(parents=True, exist_ok=True)
            miniforge = Path(params.openhands_setup_dir) / "miniforge3"
            miniforge.mkdir(parents=True, exist_ok=True)

            cmd_args = ExecuteContainerCommandArgs(
                command="echo hello",
                expected_file_pattern="/tmp/*.json",
                mode="agent",
                timeout=300,
            )
            result = wrapper._build_apptainer_command(params, cmd_args)
            assert "apptainer exec" in result
            assert "--writable-tmpfs" in result
            assert params.container in result

    def test_eval_mode_swebench_mounts(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            params = _make_instance_config(tmpdir)
            params.persistent_dir.mkdir(parents=True, exist_ok=True)

            oh_dir = Path(params.openhands_setup_dir) / "OpenHands"
            for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
                (oh_dir / subdir).mkdir(parents=True, exist_ok=True)
            (Path(params.openhands_setup_dir) / "miniforge3").mkdir(parents=True, exist_ok=True)

            cmd_args = ExecuteContainerCommandArgs(
                command="run_eval",
                expected_file_pattern="/tmp/*.json",
                mode="eval",
                timeout=300,
            )
            result = wrapper._build_apptainer_command(params, cmd_args)
            assert "/swebench_setup" in result

    def test_memory_limit(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            params = _make_instance_config(tmpdir, apptainer_memory_limit_mb=16384)
            params.persistent_dir.mkdir(parents=True, exist_ok=True)

            oh_dir = Path(params.openhands_setup_dir) / "OpenHands"
            for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
                (oh_dir / subdir).mkdir(parents=True, exist_ok=True)
            (Path(params.openhands_setup_dir) / "miniforge3").mkdir(parents=True, exist_ok=True)

            cmd_args = ExecuteContainerCommandArgs(
                command="echo hello",
                expected_file_pattern="/tmp/*.json",
                mode="agent",
                timeout=300,
            )
            result = wrapper._build_apptainer_command(params, cmd_args)
            assert "ulimit -v" in result

    def test_nv_internal_eval_mounts(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            params = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "nv__test-1",
                    "base_commit": "abc",
                    "dataset_name": "nv-internal-1",
                    "split": "test",
                    "instance_dict": "{}",
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            params.persistent_dir.mkdir(parents=True, exist_ok=True)
            (params.persistent_dir / "run_script.sh").write_text("#!/bin/bash")
            (params.persistent_dir / "parsing_script.py").write_text("print('ok')")

            oh_dir = Path(params.openhands_setup_dir) / "OpenHands"
            for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
                (oh_dir / subdir).mkdir(parents=True, exist_ok=True)
            (Path(params.openhands_setup_dir) / "miniforge3").mkdir(parents=True, exist_ok=True)

            cmd_args = ExecuteContainerCommandArgs(
                command="run_eval",
                expected_file_pattern="/tmp/*.json",
                mode="eval",
                timeout=300,
            )
            result = wrapper._build_apptainer_command(params, cmd_args)
            assert "/root/run_script.sh" in result
            assert "/root/parsing_script.py" in result
            assert "/root/patch.diff" in result

    def test_r2e_gym_agent_removes_tests(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            params = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "org__Repo-1",
                    "base_commit": "abc",
                    "dataset_name": "R2E-Gym/R2E-Gym-Subset",
                    "split": "test",
                    "instance_dict": "{}",
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            params.persistent_dir.mkdir(parents=True, exist_ok=True)

            oh_dir = Path(params.openhands_setup_dir) / "OpenHands"
            for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
                (oh_dir / subdir).mkdir(parents=True, exist_ok=True)
            (Path(params.openhands_setup_dir) / "miniforge3").mkdir(parents=True, exist_ok=True)

            cmd_args = ExecuteContainerCommandArgs(
                command="run_agent",
                expected_file_pattern="/tmp/*.json",
                mode="agent",
                timeout=300,
            )
            wrapper._build_apptainer_command(params, cmd_args)
            # The rm -rf commands are in the container script, not the apptainer command
            script_path = params.persistent_dir / "container_scripts" / "agent_script.sh"
            script_content = script_path.read_text()
            assert "rm -rf" in script_content
            assert "r2e_tests" in script_content

    def test_swe_rebench_eval_env_args(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            params = _make_instance_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix",
                    "instance_id": "owner__repo-1",
                    "base_commit": "abc",
                    "dataset_name": "SWE-rebench",
                    "split": "test",
                    "instance_dict": "{}",
                    "container_formatter": ["/containers/{instance_id}.sif"],
                },
            )
            params.persistent_dir.mkdir(parents=True, exist_ok=True)

            # Create eval meta files
            eval_meta_dir = params.persistent_dir / "eval_meta"
            eval_meta_dir.mkdir(parents=True, exist_ok=True)
            (eval_meta_dir / "expected_passed.json").write_text("[]")
            (eval_meta_dir / "fail_to_pass.json").write_text("[]")
            (eval_meta_dir / "pass_to_pass.json").write_text("[]")

            oh_dir = Path(params.openhands_setup_dir) / "OpenHands"
            for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
                (oh_dir / subdir).mkdir(parents=True, exist_ok=True)
            (Path(params.openhands_setup_dir) / "miniforge3").mkdir(parents=True, exist_ok=True)

            cmd_args = ExecuteContainerCommandArgs(
                command="run_eval",
                expected_file_pattern="/tmp/*.json",
                mode="eval",
                timeout=300,
            )
            result = wrapper._build_apptainer_command(params, cmd_args)
            assert "_JAVA_OPTIONS" in result
            assert "/swe_rebench_setup" in result

    def test_prompt_template_mounts(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            user_prompt = Path(tmpdir) / "user_prompt.j2"
            system_prompt = Path(tmpdir) / "system_prompt.j2"
            user_prompt.write_text("user prompt")
            system_prompt.write_text("system prompt")

            params = _make_instance_config(
                tmpdir,
                resolved_user_prompt_template=str(user_prompt),
                resolved_system_prompt_template=str(system_prompt),
            )
            params.persistent_dir.mkdir(parents=True, exist_ok=True)

            oh_dir = Path(params.openhands_setup_dir) / "OpenHands"
            for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
                (oh_dir / subdir).mkdir(parents=True, exist_ok=True)
            (Path(params.openhands_setup_dir) / "miniforge3").mkdir(parents=True, exist_ok=True)

            cmd_args = ExecuteContainerCommandArgs(
                command="echo hello",
                expected_file_pattern="/tmp/*.json",
                mode="agent",
                timeout=300,
            )
            result = wrapper._build_apptainer_command(params, cmd_args)
            assert "user_prompt.j2" in result
            assert "system_prompt.j2" in result

    def _create_wrapper_no_real_setup(self, monkeypatch):
        """Like module-level `_create_wrapper`, but also short-circuits the real
        `*DatasetHarnessProcessor.setup()` subprocess/filesystem calls that
        `SWEBenchWrapper.model_post_init` runs unconditionally for every dataset type (OpenHands,
        SWE-bench, SWE-bench-Multilingual, R2E-Gym, SWE-rebench, SWE-smith) -- `_create_wrapper`
        only mocks `_run_setup_command`, not the real-import-check `subprocess_run` calls each
        `setup()` makes around it, so it still touches real paths/processes in an environment with
        no pre-built setup dirs (as opposed to this cluster's shared, persistent ones)."""
        for processor_cls in (
            OpenHandsHarnessProcessor,
            SweBenchDatasetProcessor,
            SweBenchMultilingualDatasetProcessor,
            R2EGymDatasetProcessor,
            SWERebenchDatasetProcessor,
            swe_app.SWESmithDatasetProcessor,
        ):
            monkeypatch.setattr(processor_cls, "setup", MagicMock(return_value=Path("/dummy_setup")))
        return _create_wrapper(monkeypatch)

    def _make_swesmith_params(self, tmpdir: str, **overrides):
        return _make_instance_config(
            tmpdir,
            swesmith_setup_dir=Path(tmpdir) / "swesmith",
            problem_info={
                "problem_statement": "Fix",
                "instance_id": "apache__dubbo-1",
                "base_commit": "abc",
                "dataset_name": "SWE-smith",
                "split": "test",
                "instance_dict": "{}",
                "container_formatter": ["/containers/{instance_id}.sif"],
            },
            **overrides,
        )

    def _setup_swesmith_dirs(self, params) -> None:
        params.persistent_dir.mkdir(parents=True, exist_ok=True)
        oh_dir = Path(params.openhands_setup_dir) / "OpenHands"
        for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
            (oh_dir / subdir).mkdir(parents=True, exist_ok=True)
        (Path(params.openhands_setup_dir) / "miniforge3").mkdir(parents=True, exist_ok=True)

    def test_vm_container_runs_in_its_own_scope(self, monkeypatch) -> None:
        """[CUSTOM-VM-SCOPE-KILL] Only the container is in the scope: the shell around it must
        survive a scope kill to remove the guest scratch dirs."""
        wrapper = self._create_wrapper_no_real_setup(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            params = self._make_swesmith_params(tmpdir)
            self._setup_swesmith_dirs(params)
            cmd_args = ExecuteContainerCommandArgs(
                command="echo hello", expected_file_pattern="/tmp/*.json", mode="eval", timeout=300
            )
            result = wrapper._build_apptainer_command(params, cmd_args)
            unit = swe_app._vm_scope_unit(params.persistent_dir, "eval")
        scope = f"systemd-run --scope --quiet --collect --unit={unit} -- {params.apptainer_binary} exec "
        assert scope in result
        assert result.index("mkdir -p ") < result.index(scope) < result.index("; _rc=$?") < result.index("rm -rf")

    def test_swesmith_home_mounted_outside_root(self, monkeypatch) -> None:
        """Per-rollout $HOME must not overwrite /root, so the image's own baked Maven/Gradle
        caches under /root stay visible (CUSTOM-SWESMITH-HOME-NOT-ROOT)."""
        wrapper = self._create_wrapper_no_real_setup(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            params = self._make_swesmith_params(tmpdir)
            self._setup_swesmith_dirs(params)
            cmd_args = ExecuteContainerCommandArgs(
                command="echo hello", expected_file_pattern="/tmp/*.json", mode="agent", timeout=300
            )
            result = wrapper._build_apptainer_command(params, cmd_args)
            match = re.search(r"-H (\S+)", result)
            assert match is not None
            assert match.group(1).endswith(":/home/agent")

    def test_swesmith_jvm_cache_env_vars(self, monkeypatch) -> None:
        """GRADLE_USER_HOME and maven.repo.local must point at the image-baked caches
        under /root (CUSTOM-SWESMITH-JVM-CACHE)."""
        wrapper = self._create_wrapper_no_real_setup(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            params = self._make_swesmith_params(tmpdir)
            self._setup_swesmith_dirs(params)
            cmd_args = ExecuteContainerCommandArgs(
                command="echo hello", expected_file_pattern="/tmp/*.json", mode="agent", timeout=300
            )
            result = wrapper._build_apptainer_command(params, cmd_args)
            assert "--env GRADLE_USER_HOME=/root/.gradle" in result
            assert "-Dmaven.repo.local=/root/.m2/repository" in result

    def test_swesmith_jvm_proxy_no_double_quoting_and_no_cidr(self, monkeypatch) -> None:
        """nonProxyHosts must not be shlex-quoted twice (the outer MAVEN_OPTS/GRADLE_OPTS
        quoting already protects it), and CIDR entries (unsupported by Java) must be dropped
        rather than passed through as a no-op value (CUSTOM-SWESMITH-JVM-PROXY-NOQUOTE)."""
        wrapper = self._create_wrapper_no_real_setup(monkeypatch)
        monkeypatch.setenv("HTTPS_PROXY", "http://user:pass@squidward:3128")  # pragma: allowlist secret
        monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,192.168.0.0/16")
        with tempfile.TemporaryDirectory() as tmpdir:
            params = self._make_swesmith_params(tmpdir)
            self._setup_swesmith_dirs(params)
            cmd_args = ExecuteContainerCommandArgs(
                command="echo hello", expected_file_pattern="/tmp/*.json", mode="agent", timeout=300
            )
            result = wrapper._build_apptainer_command(params, cmd_args)
            # The literal (unescaped) property must be present once the outer shlex.quote()
            # is stripped away by bash -- i.e. no nested quote characters survive around it.
            assert "-Dhttp.nonProxyHosts=localhost|127.0.0.1" in result
            # The CIDR entry must be dropped from the JVM property specifically (Java's
            # nonProxyHosts doesn't support CIDR) -- a raw NO_PROXY passthrough for non-JVM
            # tools (pip/npm) is a separate, pre-existing, unrelated mechanism and may still
            # carry it, so check the JVM property value in isolation.
            nonproxy_match = re.search(r"-Dhttp\.nonProxyHosts=(\S+)", result)
            assert nonproxy_match is not None
            assert "192.168.0.0/16" not in nonproxy_match.group(1)
            assert "-Djdk.http.auth.tunneling.disabledSchemes=" in result

    def test_swesmith_proxy_drops_java_tool_options(self, monkeypatch) -> None:
        """JAVA_TOOL_OPTIONS must never be set for SWE-smith: every JVM invocation echoes it to
        stdout, leaking the proxy password into trajectories/logs (CUSTOM-SWESMITH-JVM-PROXY)."""
        wrapper = self._create_wrapper_no_real_setup(monkeypatch)
        monkeypatch.setenv("HTTPS_PROXY", "http://user:secretpass@squidward:3128")  # pragma: allowlist secret
        monkeypatch.delenv("NO_PROXY", raising=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            params = self._make_swesmith_params(tmpdir)
            self._setup_swesmith_dirs(params)
            cmd_args = ExecuteContainerCommandArgs(
                command="echo hello", expected_file_pattern="/tmp/*.json", mode="agent", timeout=300
            )
            result = wrapper._build_apptainer_command(params, cmd_args)
            assert "JAVA_TOOL_OPTIONS" not in result
            assert "MAVEN_OPTS" in result
            assert "GRADLE_OPTS" in result
            assert "secretpass" in result  # sanity: the proxy password IS still routed, just not via JAVA_TOOL_OPTIONS

    def test_swesmith_no_proxy_still_sets_maven_repo_local(self, monkeypatch) -> None:
        """Even with no proxy configured, MAVEN_OPTS must still carry maven.repo.local so offline
        Maven builds work without any network path at all."""
        wrapper = self._create_wrapper_no_real_setup(monkeypatch)
        monkeypatch.delenv("HTTPS_PROXY", raising=False)
        monkeypatch.delenv("HTTP_PROXY", raising=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            params = self._make_swesmith_params(tmpdir)
            self._setup_swesmith_dirs(params)
            cmd_args = ExecuteContainerCommandArgs(
                command="echo hello", expected_file_pattern="/tmp/*.json", mode="agent", timeout=300
            )
            result = wrapper._build_apptainer_command(params, cmd_args)
            assert "-Dmaven.repo.local=/root/.m2/repository" in result
            assert "GRADLE_OPTS" not in result  # no proxy props to carry, so no need to set it

    def test_swesmith_home_cache_tarball_mechanism_removed(self, monkeypatch) -> None:
        """The old SWESMITH_HOME_CACHE_DIR tarball-restore is superseded by the /root cache fix
        and must no longer be invoked for SWE-smith."""
        wrapper = self._create_wrapper_no_real_setup(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / "swesmith_home_cache"
            cache_tar = Path(tmpdir) / "swesmith_home_cache.tar"
            cache_tar.write_bytes(b"not a real tar, must never be opened")
            monkeypatch.setenv("SWESMITH_HOME_CACHE_DIR", str(cache_dir))
            params = self._make_swesmith_params(tmpdir)
            self._setup_swesmith_dirs(params)
            cmd_args = ExecuteContainerCommandArgs(
                command="echo hello", expected_file_pattern="/tmp/*.json", mode="agent", timeout=300
            )
            # Must not raise (e.g. tarfile.ReadError from trying to open the bogus tar above),
            # and must not reference the tarball restore mechanism at all.
            result = wrapper._build_apptainer_command(params, cmd_args)
            assert "swesmith_home_cache" not in result
            assert not hasattr(swe_app, "tarfile")


class TestSWEBenchWrapperGetOpenhandsTrajectory:
    def test_with_completions(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_id = "django__django-12345"
            completions_dir = Path(tmpdir) / instance_id / "llm_completions" / instance_id
            completions_dir.mkdir(parents=True)

            completion_data = {
                "messages": [
                    {"content": [{"type": "text", "text": "system prompt"}], "role": "system"},
                    {"content": [{"type": "text", "text": "Fix the bug"}], "role": "user"},
                ],
                "provider_specific_fields": {
                    "prompt_token_ids": [1, 2],
                    "generation_token_ids": [3, 4],
                    "routed_experts": [[[0, 1]], [[2, 3]], [[4, 5]], [[6, 7]]],
                },
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": "I'll fix it",
                                "role": "assistant",
                            }
                        }
                    ]
                },
                "kwargs": {"tools": [{"type": "function", "function": {"name": "execute_bash"}}]},
            }
            (completions_dir / "001_completion.json").write_text(json.dumps(completion_data))

            messages, tools = wrapper.get_openhands_trajectory_from_completions(Path(tmpdir), instance_id)
            assert len(messages) == 3  # system, user, assistant
            assert messages[2]["role"] == "assistant"
            assert messages[2]["prompt_token_ids"] == [1, 2]
            assert messages[2]["routed_experts"] == [
                [[0, 1]],
                [[2, 3]],
                [[4, 5]],
                [[6, 7]],
            ]
            assert len(tools) == 1

    def test_no_completions_dir(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            messages, tools = wrapper.get_openhands_trajectory_from_completions(Path(tmpdir), "nonexistent")
            assert messages == []
            assert tools == []

    def test_no_completion_files(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_id = "test-instance"
            completions_dir = Path(tmpdir) / instance_id / "llm_completions" / instance_id
            completions_dir.mkdir(parents=True)

            messages, tools = wrapper.get_openhands_trajectory_from_completions(Path(tmpdir), instance_id)
            assert messages == []
            assert tools == []

    def test_assistant_with_no_content_or_tool_calls(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_id = "test-instance"
            completions_dir = Path(tmpdir) / instance_id / "llm_completions" / instance_id
            completions_dir.mkdir(parents=True)

            completion_data = {
                "messages": [{"role": "user", "content": "hello"}],
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "role": "assistant",
                            }
                        }
                    ]
                },
                "kwargs": {},
            }
            (completions_dir / "001_completion.json").write_text(json.dumps(completion_data))

            messages, tools = wrapper.get_openhands_trajectory_from_completions(Path(tmpdir), instance_id)
            assert len(messages) == 1  # only user, assistant not appended


class TestSWEBenchWrapperSetupParams:
    def _setup_oh_dirs(self, wrapper):
        oh_dir = wrapper._swe_bench_wrapper_server_config.openhands_setup_dir / "OpenHands"
        for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
            (oh_dir / subdir).mkdir(parents=True, exist_ok=True)
        miniforge = wrapper._swe_bench_wrapper_server_config.openhands_setup_dir / "miniforge3"
        miniforge.mkdir(parents=True, exist_ok=True)

    def test_basic_setup_params(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "django__django-12345.sif"
            container_file.touch()

            wrapper.config.container_formatter = [str(Path(tmpdir) / "{instance_id}.sif")]
            self._setup_oh_dirs(wrapper)

            body = NeMoGymResponseCreateParamsNonStreaming(
                model="test-model",
                input=[],
                temperature=1.0,
                top_p=1.0,
                metadata={
                    "problem_statement": "Fix bug",
                    "instance_id": "django__django-12345",
                    "base_commit": "abc123",
                    "dataset_name": "SWE-bench",
                    "split": "test",
                    "instance_dict": json.dumps({"repo": "django/django"}),
                },
            )

            params, processor = wrapper._setup_params(body)
            assert isinstance(params, SWEBenchWrapperInstanceConfig)
            assert isinstance(processor, SweBenchDatasetProcessor)
            assert params.instance_id == "django__django-12345"
            assert params.eval_command is not None
            assert params.agent_command is not None
            assert params.metrics_fpath.exists()

    def test_setup_params_nv_internal(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "nv__test-1.sif"
            container_file.touch()

            wrapper.config.container_formatter = [str(Path(tmpdir) / "{instance_id}.sif")]
            self._setup_oh_dirs(wrapper)

            body = NeMoGymResponseCreateParamsNonStreaming(
                model="test-model",
                input=[],
                temperature=1.0,
                top_p=1.0,
                metadata={
                    "problem_statement": "Fix",
                    "instance_id": "nv__test-1",
                    "base_commit": "abc",
                    "dataset_name": "nv-internal-1",
                    "split": "test",
                    "instance_dict": json.dumps(
                        {
                            "base_dockerfile": "",
                            "instance_dockerfile": "",
                            "before_repo_set_cmd": "",
                            "selected_test_files_to_run": "[]",
                            "run_script.sh": "#!/bin/bash",
                            "parsing_script.py": "print('ok')",
                            "base_commit": "abc",
                        }
                    ),
                },
            )

            params, processor = wrapper._setup_params(body)
            assert isinstance(processor, NVInternalDatasetProcessor)

    def test_setup_params_r2e_gym(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "repo_final_1.sif"
            container_file.touch()

            wrapper.config.container_formatter = [str(Path(tmpdir) / "{instance_id}.sif")]
            self._setup_oh_dirs(wrapper)

            body = NeMoGymResponseCreateParamsNonStreaming(
                model="test-model",
                input=[],
                temperature=1.0,
                top_p=1.0,
                metadata={
                    "problem_statement": "Fix",
                    "instance_id": "org__Repo-1",
                    "base_commit": "abc",
                    "dataset_name": "R2E-Gym/R2E-Gym-Subset",
                    "split": "test",
                    "instance_dict": json.dumps({"repo": "org/Repo"}),
                },
            )

            params, processor = wrapper._setup_params(body)
            assert isinstance(processor, R2EGymDatasetProcessor)

    def test_setup_params_with_prompt_overrides(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        wrapper.config.agent_prompt_overrides = [
            AgentPromptOverride(agent_cls="CodexAgent"),
            AgentPromptOverride(agent_cls="OpenCodeAgent"),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "django__django-12345.sif"
            container_file.touch()

            wrapper.config.container_formatter = [str(Path(tmpdir) / "{instance_id}.sif")]
            self._setup_oh_dirs(wrapper)

            body = NeMoGymResponseCreateParamsNonStreaming(
                model="test-model",
                input=[],
                temperature=1.0,
                top_p=1.0,
                metadata={
                    "problem_statement": "Fix",
                    "instance_id": "django__django-12345",
                    "base_commit": "abc",
                    "dataset_name": "SWE-bench",
                    "split": "test",
                    "instance_dict": json.dumps({"repo": "django/django"}),
                },
            )

            params, _ = wrapper._setup_params(body)
            # deterministic selection based on instance_id
            assert params.resolved_agent_cls in ["CodexAgent", "OpenCodeAgent"]


class TestSWEBenchWrapperResponses:
    def _setup_oh_dirs(self, wrapper):
        oh_dir = wrapper._swe_bench_wrapper_server_config.openhands_setup_dir / "OpenHands"
        for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
            (oh_dir / subdir).mkdir(parents=True, exist_ok=True)
        miniforge = wrapper._swe_bench_wrapper_server_config.openhands_setup_dir / "miniforge3"
        miniforge.mkdir(parents=True, exist_ok=True)

    @pytest.mark.asyncio
    async def test_responses_success(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "django__django-12345.sif"
            container_file.touch()

            wrapper.config.container_formatter = [str(Path(tmpdir) / "{instance_id}.sif")]
            self._setup_oh_dirs(wrapper)

            body = NeMoGymResponseCreateParamsNonStreaming(
                model="test-model",
                input=[],
                temperature=1.0,
                top_p=1.0,
                metadata={
                    "problem_statement": "Fix bug",
                    "instance_id": "django__django-12345",
                    "base_commit": "abc123",
                    "dataset_name": "SWE-bench",
                    "split": "test",
                    "instance_dict": json.dumps({"repo": "django/django"}),
                },
            )

            mock_response = NeMoGymResponse(
                id="swebench-django__django-12345",
                created_at=123,
                model="test-model",
                object="response",
                output=[],
                parallel_tool_calls=False,
                tool_choice="auto",
                tools=[],
                metadata={
                    "input": "[]",
                    "metrics": json.dumps({"resolved": True}),
                    "instance_config": "{}",
                },
            )

            with patch.object(wrapper, "_inner_responses", new_callable=AsyncMock, return_value=mock_response):
                result = await wrapper.responses(body)
                assert result.id == "swebench-django__django-12345"

    @pytest.mark.asyncio
    async def test_responses_exception_writes_traceback(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            container_file = Path(tmpdir) / "django__django-12345.sif"
            container_file.touch()

            wrapper.config.container_formatter = [str(Path(tmpdir) / "{instance_id}.sif")]
            self._setup_oh_dirs(wrapper)

            body = NeMoGymResponseCreateParamsNonStreaming(
                model="test-model",
                input=[],
                temperature=1.0,
                top_p=1.0,
                metadata={
                    "problem_statement": "Fix bug",
                    "instance_id": "django__django-12345",
                    "base_commit": "abc",
                    "dataset_name": "SWE-bench",
                    "split": "test",
                    "instance_dict": json.dumps({"repo": "django/django"}),
                },
            )

            with patch.object(
                wrapper,
                "_inner_responses",
                new_callable=AsyncMock,
                side_effect=RuntimeError("test error"),
            ):
                with pytest.raises(RuntimeError, match="test error"):
                    await wrapper.responses(body)


class TestSWEBenchWrapperRun:
    @pytest.mark.asyncio
    async def test_run_resolved(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)

        mock_response = NeMoGymResponse(
            id="swebench-test",
            created_at=123,
            model="test-model",
            object="response",
            output=[],
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
            metadata={
                "input": "[]",
                "metrics": json.dumps({"resolved": True, "patch_exists": True}),
                "instance_config": _make_instance_config(tempfile.mkdtemp()).model_dump_json(),
            },
        )

        with patch.object(SWEBenchWrapper, "_responses", new_callable=AsyncMock, return_value=mock_response):
            from nemo_gym.base_resources_server import BaseRunRequest

            body = BaseRunRequest(
                responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                    model="test-model",
                    input=[],
                    metadata={
                        "problem_statement": "Fix",
                        "instance_id": "test-1",
                        "base_commit": "abc",
                        "dataset_name": "SWE-bench",
                        "split": "test",
                        "instance_dict": "{}",
                    },
                )
            )

            result = await wrapper.run(body)
            assert isinstance(result, SWEBenchVerifyResponse)
            assert result.reward == 1.0

    @pytest.mark.asyncio
    async def test_run_not_resolved(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)

        mock_response = NeMoGymResponse(
            id="swebench-test",
            created_at=123,
            model="test-model",
            object="response",
            output=[],
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
            metadata={
                "input": "[]",
                "metrics": json.dumps({"resolved": False, "patch_exists": True}),
                "instance_config": _make_instance_config(tempfile.mkdtemp()).model_dump_json(),
            },
        )

        with patch.object(SWEBenchWrapper, "_responses", new_callable=AsyncMock, return_value=mock_response):
            from nemo_gym.base_resources_server import BaseRunRequest

            body = BaseRunRequest(
                responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                    model="test-model",
                    input=[],
                    metadata={
                        "problem_statement": "Fix",
                        "instance_id": "test-1",
                        "base_commit": "abc",
                        "dataset_name": "SWE-bench",
                        "split": "test",
                        "instance_dict": "{}",
                    },
                )
            )

            result = await wrapper.run(body)
            assert isinstance(result, SWEBenchVerifyResponse)
            assert result.reward == 0.0

    # [CUSTOM-RUN-DEADLINE 2026-12-11]
    @staticmethod
    def _deadline_wrapper(monkeypatch) -> SWEBenchWrapper:
        """A wrapper without the OpenHands/harness setup _create_wrapper runs: run() needs none."""
        monkeypatch.setattr(
            swe_app, "get_global_config_dict", MagicMock(return_value=OmegaConf.create({"policy_model_name": "p"}))
        )
        monkeypatch.setattr(SWEBenchWrapper, "model_post_init", lambda self, context: None)
        wrapper = SWEBenchWrapper(config=_minimal_server_config(), server_client=MagicMock(spec=ServerClient))
        wrapper._sem = asyncio.Semaphore(1)
        return wrapper

    @staticmethod
    def _run_body():
        from nemo_gym.base_resources_server import BaseRunRequest

        return BaseRunRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                model="test-model", input=[], metadata={"instance_id": "test-1"}
            )
        )

    @pytest.mark.asyncio
    async def test_run_masks_a_rollout_stopped_at_the_worker_deadline(self, monkeypatch) -> None:
        wrapper = self._deadline_wrapper(monkeypatch)
        ray_error = Exception("ray task error")
        ray_error.cause = RunDeadlineExceeded("the /run deadline passed (12:00:00)")
        with patch.object(SWEBenchWrapper, "_responses", new_callable=AsyncMock, side_effect=ray_error) as responses:
            result = await wrapper.run(self._run_body())

        assert result.mask_sample is True
        assert result.run_deadline_exceeded is True
        assert result.reward == 0.0
        assert result.response.output == []
        worker_deadline = responses.await_args.args[1]
        assert worker_deadline == pytest.approx(
            time.time()
            + CLIENT_TIMEOUT_SECONDS
            - wrapper.config.run_deadline_margin_seconds
            - wrapper.config.run_deadline_cleanup_seconds,
            abs=5,
        )

    @pytest.mark.asyncio
    async def test_run_returns_masked_when_the_rollout_outlives_the_deadline(self, monkeypatch) -> None:
        wrapper = self._deadline_wrapper(monkeypatch)
        wrapper.config.run_deadline_margin_seconds = 0

        async def never_returns(*args, **kwargs):
            await asyncio.sleep(10)

        request = MagicMock(headers={RUN_DEADLINE_HEADER: str(time.time() + 0.1)})
        with patch.object(SWEBenchWrapper, "_responses", side_effect=never_returns):
            result = await wrapper.run(self._run_body(), request=request)
        assert result.mask_sample is True
        assert result.run_deadline_exceeded is True

    @pytest.mark.asyncio
    async def test_run_reraises_other_errors(self, monkeypatch) -> None:
        wrapper = self._deadline_wrapper(monkeypatch)
        with patch.object(SWEBenchWrapper, "_responses", new_callable=AsyncMock, side_effect=ValueError("boom")):
            with pytest.raises(ValueError, match="boom"):
                await wrapper.run(self._run_body())

    @pytest.mark.asyncio
    async def test_run_without_deadline(self, monkeypatch) -> None:
        wrapper = self._deadline_wrapper(monkeypatch)
        wrapper.config.run_deadline_margin_seconds = None
        with patch.object(
            SWEBenchWrapper, "_responses", new_callable=AsyncMock, side_effect=ValueError("boom")
        ) as responses:
            with pytest.raises(ValueError):
                await wrapper.run(self._run_body())
        assert responses.await_args.args[1] is None

    @pytest.mark.asyncio
    async def test_inner_responses_skips_the_rollout_when_the_deadline_passed(self, monkeypatch) -> None:
        wrapper = self._deadline_wrapper(monkeypatch)
        with patch.object(swe_app, "runner_ray_remote") as runner:
            with pytest.raises(RunDeadlineExceeded, match="rollout slot"):
                await wrapper._inner_responses(MagicMock(), MagicMock(), worker_deadline=time.time() - 1)
        runner.options.assert_not_called()

    @pytest.mark.asyncio
    async def test_worker_kills_its_containers_at_the_deadline(self) -> None:
        run_oh = MagicMock()

        async def slow():
            await asyncio.sleep(10)

        run_oh.process_single_datapoint = slow
        run_oh.kill_active_commands = AsyncMock()
        with pytest.raises(RunDeadlineExceeded):
            await _process_with_deadline(run_oh, time.time() + 0.05)
        run_oh.kill_active_commands.assert_awaited_once()

        run_oh.process_single_datapoint = AsyncMock(return_value="report.json")
        assert await _process_with_deadline(run_oh, None) == "report.json"

    @pytest.mark.asyncio
    async def test_kill_active_commands_kills_only_running_ones(self, tmp_path) -> None:
        run_oh = RunOpenHandsAgent(config=_make_instance_config(str(tmp_path)))
        running, finished = MagicMock(returncode=None), MagicMock(returncode=0)
        for process in (running, finished):
            run_oh._active_commands.append(
                ActiveContainerCommand.model_construct(
                    process=process, log_file=MagicMock(), log_file_path=tmp_path / "log"
                )
            )
        with patch.object(swe_app, "_kill_and_reap_process", new_callable=AsyncMock) as kill:
            await run_oh.kill_active_commands()
        assert [c.args[0] for c in kill.await_args_list] == [running]


class TestVMScopeUnit:
    """[CUSTOM-VM-SCOPE-KILL] The systemd scope of a VM-sidecar container command."""

    def test_unique_per_rollout_and_mode(self) -> None:
        rollout = Path("/results/django__django-1+2_1797222255890_95c325a6")
        assert swe_app._vm_scope_unit(rollout, "agent") == "nemo-gym-django__django-1_2_1797222255890_95c325a6_agent"
        assert swe_app._vm_scope_unit(rollout, "agent") != swe_app._vm_scope_unit(rollout, "eval")

    def test_long_names_keep_their_unique_end(self) -> None:
        unit = swe_app._vm_scope_unit(Path("/results/" + "x" * 400 + "_1797222255890_95c325a6"), "eval")
        assert len(unit + ".scope") <= 255
        assert unit.endswith("_1797222255890_95c325a6_eval")
        assert re.fullmatch(r"[A-Za-z0-9:_.-]+", unit)


########################################
# _load_rebench_log_parsers tests
########################################


class TestLoadRebenchLogParsers:
    def test_loads_from_agent_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rebench_dir = Path(tmpdir)
            agent_dir = rebench_dir / "agent"
            agent_dir.mkdir()
            (agent_dir / "log_parsers.py").write_text("NAME_TO_PARSER = {'test': lambda x: {}}\n")

            from responses_api_agents.swe_agents.app import _load_rebench_log_parsers

            mod = _load_rebench_log_parsers(rebench_dir)
            assert hasattr(mod, "NAME_TO_PARSER")
            assert "test" in mod.NAME_TO_PARSER

    def test_loads_from_lib_agent_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rebench_dir = Path(tmpdir)
            lib_agent_dir = rebench_dir / "lib" / "agent"
            lib_agent_dir.mkdir(parents=True)
            (lib_agent_dir / "log_parsers.py").write_text("NAME_TO_PARSER = {'lib_test': lambda x: {}}\n")

            from responses_api_agents.swe_agents.app import _load_rebench_log_parsers

            mod = _load_rebench_log_parsers(rebench_dir)
            assert "lib_test" in mod.NAME_TO_PARSER
