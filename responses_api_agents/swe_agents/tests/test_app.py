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
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import responses_api_agents.swe_agents.app as swe_app
from nemo_gym.client import ServerClient
from nemo_gym.config import CACHE_DIR_KEY_NAME, ConfigError, ModelServerRef
from nemo_gym.config.config_types import OmegaConf
from nemo_gym.core import (
    AGENT_LIMIT,
    AGENT_TIMEOUT,
    MODEL_CONTEXT_LIMIT,
    PROVIDER_OOM_KILLED,
    PROVIDER_UNAVAILABLE,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    model_sampling_context,
    rollout_context,
)
from responses_api_agents.swe_agents.app import (
    AGENT_COMMAND_FAILED,
    EVAL_TIMEOUT,
    ActiveContainerCommand,
    AgentPromptOverride,
    BaseDatasetHarnessProcessor,
    ExecuteContainerCommandArgs,
    NVInternalDatasetProcessor,
    OpenCodeHarnessProcessor,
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
    _extract_instance_dict,
    _extract_replay_system_content,
    _named_failure,
    _parse_replay_messages,
    _render_opencode_user_message,
    _resolve_opencode_workspace_path,
    file_lock,
    runner_ray_remote,
    update_and_read_metrics,
)
from responses_api_agents.swe_agents.opencode_replay import (
    build_replay_prefix_row,
    build_replay_subagent_manifest,
    completed_tool_turn_cut_indices,
    extract_responses_task_records,
    extract_task_spawn_records,
    merge_replay_subagent_trajectories,
    parse_replay_subagent_payload,
    truncate_replay_subagent_payload,
)


SWE_AGENTS_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _cleanup_swebench_results():
    """Remove swebench_results_* dirs that model_post_init creates in the source tree."""
    yield
    for d in SWE_AGENTS_DIR.glob("swebench_results_*"):
        shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(autouse=True)
def _isolated_setup_root(monkeypatch, tmp_path_factory):
    """Resolve setup trees under a throwaway cache root instead of the machine's.

    `resolve_setup_dir` / `_openhands_setup_target` prefer a pre-staged
    install-relative `swe_agents/swe_*_setup/` tree while the global `cache_dir`
    is unset (the pre-`cache_dir` layout). A checkout that has one baked next to
    the package therefore hijacks every test that builds a processor, and the
    OpenHands path goes on to run a real `git checkout` of the dummy SHA these
    tests configure, which fails. Configuring `cache_dir` opts out of that
    fallback, so resolution takes the cache-root branch these tests assert on
    regardless of what is staged locally.

    Tests that cover pre-staged resolution itself re-patch
    `maybe_get_global_config_dict` inside the test body, which shadows this.
    """
    cache_root = tmp_path_factory.mktemp("gym_cache")
    monkeypatch.setattr(
        swe_app,
        "maybe_get_global_config_dict",
        lambda: {CACHE_DIR_KEY_NAME: str(cache_root)},
    )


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
        # A full SHA short-circuits _resolve_remote_commit (no repo, no network).
        agent_framework_commit="deadbeef" * 5,
    )


def _create_wrapper(monkeypatch, **more_global_config) -> SWEBenchWrapper:
    """Create a SWEBenchWrapper with all setup calls mocked."""
    global_config = OmegaConf.create(
        {
            "test_model": {
                "responses_api_models": {
                    "vllm_model": {
                        "host": "test-host",
                        "port": 12345,
                        "model": "test-model",
                    }
                }
            },
            **more_global_config,
        }
    )
    monkeypatch.setattr(
        swe_app,
        "get_global_config_dict",
        MagicMock(return_value=global_config),
    )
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
        agent_framework="openhands",
        container_formatter=["docker://custom/{instance_id}"],
        swebench_tests_timeout=900,
        model_server=ModelServerRef(type="responses_api_models", name="test_model"),
        concurrency=1,
        ng_global_config_dict_str="'{}'",
        model_server_name="test_model",
        model_server_base_url="http://test-host:12345",
        openhands_setup_dir=Path(tmpdir) / "openhands",
        swebench_setup_dir=Path(tmpdir) / "swebench",
        swebench_multilingual_setup_dir=Path(tmpdir) / "swebench_multilingual",
        r2e_gym_setup_dir=Path(tmpdir) / "r2e",
        swe_rebench_setup_dir=Path(tmpdir) / "rebench",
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
        agent_instance_dataset_path=persistent_dir / "data_agent.jsonl",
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
        assert config.apptainer_memory_limit_mb == 64 * 1024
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
            model_server_base_url="http://test-host:12345",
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
        assert "subagent_trajectories" in fields


########################################
# update_metrics tests
########################################


class TestUpdateMetrics:
    def test_basic_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = Path(tmpdir) / "metrics.json"
            fpath.write_text(json.dumps({"a": 1, "b": 2}))

            result = update_and_read_metrics(fpath, {"b": 3, "c": 4})
            assert result == {"a": 1, "b": 3, "c": 4}

    def test_none_values_filtered(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = Path(tmpdir) / "metrics.json"
            fpath.write_text(json.dumps({"a": 1, "b": None}))

            result = update_and_read_metrics(fpath, {"c": None, "d": 5})

            assert result == {"a": 1, "d": 5}
            assert "b" not in result
            assert "c" not in result


########################################
# BaseDatasetHarnessProcessor tests
########################################


class TestBaseDatasetHarnessProcessor:
    def test_parent_dir(self) -> None:
        config = _minimal_server_config()
        processor = BaseDatasetHarnessProcessor(config=config)
        assert processor.parent_dir == Path(swe_app.__file__).parent

    def test_setup_root_defaults_to_install_cache_without_config(self) -> None:
        processor = BaseDatasetHarnessProcessor(config=_minimal_server_config())
        with patch.object(swe_app, "maybe_get_global_config_dict", return_value=None):
            assert processor.setup_root == swe_app.CACHE_DIR / "swe_agents"

    def test_setup_root_honors_configured_cache_dir(self) -> None:
        processor = BaseDatasetHarnessProcessor(config=_minimal_server_config())
        config_dict = OmegaConf.create({"cache_dir": "/configured/cache"})
        with patch.object(swe_app, "maybe_get_global_config_dict", return_value=config_dict):
            assert processor.setup_root == Path("/configured/cache") / "swe_agents"

    def test_resolve_setup_dir_prefers_prestaged_install_tree(self, tmp_path: Path) -> None:
        processor = BaseDatasetHarnessProcessor(config=_minimal_server_config())
        cache_root = tmp_path / "cache"
        legacy_root = tmp_path / "legacy"
        with (
            patch.object(
                BaseDatasetHarnessProcessor, "setup_root", new_callable=lambda: property(lambda self: cache_root)
            ),
            patch.object(
                BaseDatasetHarnessProcessor, "parent_dir", new_callable=lambda: property(lambda self: legacy_root)
            ),
            patch.object(swe_app, "maybe_get_global_config_dict", return_value=None),
        ):
            # Nothing staged: build under the cache root.
            assert processor.resolve_setup_dir("swe_x_setup") == cache_root / "swe_x_setup"
            # At the default cache_dir, a pre-staged install-relative tree wins
            # while it exists, even if something created the cache-root
            # directory meanwhile (e.g. a crashed attempt) — resolution stays
            # stable over time.
            (legacy_root / "swe_x_setup").mkdir(parents=True)
            (cache_root / "swe_x_setup").mkdir(parents=True)
            assert processor.resolve_setup_dir("swe_x_setup") == legacy_root / "swe_x_setup"

    def test_resolve_setup_dir_honors_explicit_cache_dir(self, tmp_path: Path) -> None:
        # An explicitly configured cache_dir opts out of the pre-staged
        # fallback: SWE must honor cache_dir=/shared/cache even in an image
        # that ships legacy trees.
        processor = BaseDatasetHarnessProcessor(config=_minimal_server_config())
        cache_root = tmp_path / "cache"
        legacy_root = tmp_path / "legacy"
        (legacy_root / "swe_x_setup").mkdir(parents=True)
        config_dict = OmegaConf.create({"cache_dir": str(cache_root)})
        with (
            patch.object(
                BaseDatasetHarnessProcessor, "setup_root", new_callable=lambda: property(lambda self: cache_root)
            ),
            patch.object(
                BaseDatasetHarnessProcessor, "parent_dir", new_callable=lambda: property(lambda self: legacy_root)
            ),
            patch.object(swe_app, "maybe_get_global_config_dict", return_value=config_dict),
        ):
            assert processor.resolve_setup_dir("swe_x_setup") == cache_root / "swe_x_setup"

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

    def test_file_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            setup_dir = Path(tmpdir) / "target"
            setup_dir.mkdir()
            lock_path = setup_dir.parent / f".{setup_dir.name}.lockdir"
            with file_lock(setup_dir, "test"):
                assert lock_path.exists()
            assert not lock_path.exists()

    def test_file_lock_stale_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            setup_dir = Path(tmpdir) / "target"
            setup_dir.mkdir()
            lock_path = setup_dir.parent / f".{setup_dir.name}.lockdir"
            lock_path.mkdir()
            # Make it appear stale by backdating mtime
            import os

            old_time = time.time() - 7200  # 2 hours ago
            os.utime(lock_path, (old_time, old_time))

            with file_lock(setup_dir, "test"):
                pass  # should break the stale lock


########################################
# NVInternalDatasetProcessor tests
########################################


class TestOpenHandsSetupDirResolution:
    SHA = "deadbeef" * 5

    def _processor(self, commit: str) -> OpenHandsHarnessProcessor:
        config = _minimal_server_config().model_copy(update={"agent_framework_commit": commit})
        return OpenHandsHarnessProcessor(config=config)

    def _patched_roots(self, cache_root: Path, legacy_root: Path, config_dict=None) -> ExitStack:
        stack = ExitStack()
        stack.enter_context(
            patch.object(
                BaseDatasetHarnessProcessor, "setup_root", new_callable=lambda: property(lambda self: cache_root)
            )
        )
        stack.enter_context(
            patch.object(
                BaseDatasetHarnessProcessor, "parent_dir", new_callable=lambda: property(lambda self: legacy_root)
            )
        )
        stack.enter_context(patch.object(swe_app, "maybe_get_global_config_dict", return_value=config_dict))
        return stack

    def _make_valid_legacy_tree(self, legacy_root: Path) -> Path:
        legacy_setup = legacy_root / "swe_openhands_setup"
        (legacy_setup / "OpenHands" / ".venv" / "bin").mkdir(parents=True)
        (legacy_setup / "OpenHands" / ".venv" / "bin" / "python").touch()
        return legacy_setup

    def test_target_keys_by_repo_identity_and_commit(self, tmp_path: Path) -> None:
        processor = self._processor(self.SHA)
        with self._patched_roots(tmp_path / "cache", tmp_path / "legacy"):
            expected = tmp_path / "cache" / "swe_openhands_setup" / swe_app._repo_slug(None) / self.SHA
            assert processor._openhands_setup_target(self.SHA) == expected

    def test_valid_prestaged_tree_wins_at_default_cache_dir(self, tmp_path: Path) -> None:
        processor = self._processor(self.SHA)
        legacy_setup = self._make_valid_legacy_tree(tmp_path / "legacy")
        with self._patched_roots(tmp_path / "cache", tmp_path / "legacy"):
            assert processor._openhands_setup_target(self.SHA) == legacy_setup

    def test_valid_prestaged_tree_ignored_when_cache_dir_configured(self, tmp_path: Path) -> None:
        # An explicitly configured cache_dir opts out of the compatibility
        # fallback: the user's choice wins over a pre-staged tree.
        processor = self._processor(self.SHA)
        self._make_valid_legacy_tree(tmp_path / "legacy")
        config_dict = OmegaConf.create({"cache_dir": str(tmp_path / "cache")})
        with self._patched_roots(tmp_path / "cache", tmp_path / "legacy", config_dict=config_dict):
            expected = tmp_path / "cache" / "swe_openhands_setup" / swe_app._repo_slug(None) / self.SHA
            assert processor._openhands_setup_target(self.SHA) == expected

    def test_invalid_prestaged_tree_builds_under_cache_root(self, tmp_path: Path) -> None:
        # A half-baked pre-staged tree must not be rmtree'd and rebuilt in
        # place (other nodes may be executing from it): build in the cache.
        processor = self._processor(self.SHA)
        (tmp_path / "legacy" / "swe_openhands_setup").mkdir(parents=True)
        with self._patched_roots(tmp_path / "cache", tmp_path / "legacy"):
            expected = tmp_path / "cache" / "swe_openhands_setup" / swe_app._repo_slug(None) / self.SHA
            assert processor._openhands_setup_target(self.SHA) == expected


class TestResolveRemoteCommit:
    def test_full_sha_passes_through_without_network(self) -> None:
        with patch.object(swe_app, "subprocess_run") as run_mock:
            assert swe_app._resolve_remote_commit("https://x/repo.git", "DEADBEEF" * 5) == "deadbeef" * 5
            run_mock.assert_not_called()

    def test_mutable_ref_resolves_via_ls_remote(self) -> None:
        result = MagicMock()
        result.stdout = f"{'a1' * 20}\trefs/heads/main\n"
        with patch.object(swe_app, "subprocess_run", return_value=result) as run_mock:
            assert swe_app._resolve_remote_commit("https://x/repo.git", "main") == "a1" * 20
            assert "ls-remote" in run_mock.call_args.args[0]

    def test_non_sha_without_repo_raises(self) -> None:
        with pytest.raises(ValueError, match="full 40-hex SHA"):
            swe_app._resolve_remote_commit(None, "HEAD")

    def test_unresolvable_ref_raises(self) -> None:
        result = MagicMock()
        result.stdout = ""
        with patch.object(swe_app, "subprocess_run", return_value=result):
            with pytest.raises(ValueError, match="could not resolve"):
                swe_app._resolve_remote_commit("https://x/repo.git", "nonexistent-branch")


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
            config.eval_private_dir.mkdir(parents=True, exist_ok=True)
            processor = SWERebenchDatasetProcessor(config=config)
            result = processor.get_run_command()
            assert isinstance(result, ExecuteContainerCommandArgs)
            assert "pytest tests/" in result.command
            assert "pip install -e ." in result.command
            assert "git apply" in result.command
            assert result.mode == "eval"

            # Check that eval metadata files were written
            eval_meta_dir = config.eval_private_dir / "eval_meta"
            assert (eval_meta_dir / "expected_passed.json").exists()
            assert (eval_meta_dir / "fail_to_pass.json").exists()
            assert (eval_meta_dir / "pass_to_pass.json").exists()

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
            config.eval_private_dir.mkdir(parents=True, exist_ok=True)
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


########################################
# SweBenchDatasetProcessor tests
########################################


class TestSweBenchDatasetProcessor:
    def test_setup_already_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _minimal_server_config()

            with (
                patch.object(
                    BaseDatasetHarnessProcessor,
                    "setup_root",
                    new_callable=lambda: property(lambda self: Path(tmpdir)),
                ),
                patch.object(
                    BaseDatasetHarnessProcessor,
                    "_cache_dir_is_default",
                    return_value=False,
                ),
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

    def _read_agent_script(self, config) -> str:
        # The script is written at persistent_dir / agent_script_{agent_run_id}.sh
        script_path = config.persistent_dir / f"agent_script_{config.agent_run_id}.sh"
        return script_path.read_text()

    def test_get_run_command_writes_sampling_params_when_provided(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir, inference_params={"temperature": 0.7, "top_p": 0.95})
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            OpenHandsHarnessProcessor(config=config).get_run_command()
            script = self._read_agent_script(config)
            assert "temperature = 0.7" in script
            assert "top_p = 0.95" in script

    def test_get_run_command_without_sampling_params(self) -> None:
        # The request may omit temperature/top_p; the config must not require them.
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir, inference_params={})
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            result = OpenHandsHarnessProcessor(config=config).get_run_command()
            assert isinstance(result, ExecuteContainerCommandArgs)
            script = self._read_agent_script(config)
            assert "temperature =" not in script
            assert "top_p =" not in script
            assert 'base_url = "http://test-host:12345/v1"' in script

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
            script = self._read_agent_script(config)
            assert "LOG_LEVEL=DEBUG" in script
            assert "NEMO_GYM_MODEL_SERVER_BASE_URL" not in script
            assert "nemo_gym_capture_overlay" not in script

    def test_get_run_command_routes_capture_when_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(
                tmpdir,
                model_server_base_url="http://test-host:12345/ng-rollout/rollout-1/training-token-capture",
                install_openhands_capture_overlay=True,
            )
            processor = OpenHandsHarnessProcessor(config=config)
            processor.get_run_command()
            script = self._read_agent_script(config)
            assert "http://test-host:12345/ng-rollout/rollout-1/training-token-capture/v1" in script
            assert (
                "NEMO_GYM_MODEL_SERVER_BASE_URL="
                "http://test-host:12345/ng-rollout/rollout-1/training-token-capture" in script
            )
            assert "export PYTHONPATH=/nemo_gym_capture_overlay:${PYTHONPATH:-}" in script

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

    def test_get_run_command_replay_messages_pins_system_prompt_and_arg(self) -> None:
        replay_messages = [
            {"role": "system", "content": "REPLAY-SYSTEM-PROMPT"},
            {"role": "user", "content": "Fix bug"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "execute_bash", "arguments": "{}"}}
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(
                tmpdir,
                # Should be overridden unconditionally by the replay's own system message.
                resolved_system_prompt_template="/path/to/agent_prompt_override_system.j2",
                problem_info={
                    "problem_statement": "Fix bug",
                    "instance_id": "django__django-12345",
                    "base_commit": "abc123",
                    "dataset_name": "SWE-bench",
                    "split": "test",
                    "instance_dict": "{}",
                    "container_formatter": ["docker://custom/{instance_id}"],
                    "replay_messages": json.dumps(replay_messages),
                },
            )
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenHandsHarnessProcessor(config=config)
            processor.get_run_command()

            replay_path = config.persistent_dir / "replay_messages.json"
            assert json.loads(replay_path.read_text()) == replay_messages

            sp_path = config.persistent_dir / "replay_system_prompt.j2"
            assert sp_path.read_text() == "REPLAY-SYSTEM-PROMPT"
            assert config.resolved_system_prompt_template == str(sp_path)

            script = self._read_agent_script(config)
            assert "replay_messages.json" in script

    def test_get_run_command_no_replay_messages_omits_replay_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = _make_instance_config(tmpdir)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenHandsHarnessProcessor(config=config)
            processor.get_run_command()
            assert not (config.persistent_dir / "replay_messages.json").exists()
            assert "replay_messages.json" not in self._read_agent_script(config)


########################################
# Workspace path + user-message resolver tests
########################################


class TestResolveOpencodeWorkspacePath:
    def _info(self, dataset_name, instance_dict=None):
        return {
            "dataset_name": dataset_name,
            "instance_dict": json.dumps(instance_dict or {}),
        }

    def test_default_swebench(self):
        assert (
            _resolve_opencode_workspace_path(
                self._info("princeton-nlp/SWE-bench_Verified", {"repo": "django/django", "version": "4.2"})
            )
            == "/testbed"
        )

    def test_swebench_live_uses_instance_id(self):
        assert (
            _resolve_opencode_workspace_path(self._info("SWE-bench-Live", {"instance_id": "django__django-12345"}))
            == "/testbed"
        )

    def test_nv_internal_1(self):
        assert _resolve_opencode_workspace_path(self._info("nv-internal-1")) == "/app"

    def test_swe_bench_ext(self):
        assert _resolve_opencode_workspace_path(self._info("swe-bench-ext")) == "/workspace/repo"

    def test_swe_rebench_v2_uses_repo_name(self):
        assert _resolve_opencode_workspace_path(self._info("SWE-rebench-V2", {"repo": "owner/myrepo"})) == "/myrepo"

    def test_swe_rebench_v2_no_slash_in_repo(self):
        assert _resolve_opencode_workspace_path(self._info("SWE-rebench-V2", {"repo": "myrepo"})) == "/myrepo"

    def test_r2e_gym(self):
        assert _resolve_opencode_workspace_path(self._info("R2E-Gym")) == "/testbed"

    def test_swe_gym(self):
        assert _resolve_opencode_workspace_path(self._info("SWE-Gym")) == "/testbed"

    def test_invalid_instance_dict_falls_back_safely(self):
        # Bad JSON shouldn't crash; the resolver just sees an empty instance dict.
        info = {"dataset_name": "princeton-nlp/SWE-bench_Verified", "instance_dict": "not json"}
        assert _resolve_opencode_workspace_path(info) == "/testbed"


class TestRenderOpencodeUserMessage:
    def test_default_includes_problem_and_workspace(self):
        msg = _render_opencode_user_message({"problem_statement": "MY PROBLEM"}, "/workspace/foo__1.0")
        assert "MY PROBLEM" in msg
        assert "/workspace/foo__1.0" in msg
        assert "<issue_description>" in msg

    def test_override_template_used(self, tmp_path):
        tpl = tmp_path / "user.txt"
        tpl.write_text("HEAD\nworkspace={workspace_path}\nissue={problem_statement}\nTAIL")
        msg = _render_opencode_user_message({"problem_statement": "P"}, "/testbed", template_override_path=str(tpl))
        assert msg == "HEAD\nworkspace=/testbed\nissue=P\nTAIL"

    def test_override_missing_falls_back(self, tmp_path):
        msg = _render_opencode_user_message(
            {"problem_statement": "P"}, "/testbed", template_override_path=str(tmp_path / "nope")
        )
        # Should not raise; should produce default output.
        assert "<issue_description>" in msg
        assert "/testbed" in msg

    def test_override_with_unknown_brace_falls_back(self, tmp_path):
        # Template author included an unknown slot; we tolerate it by falling back.
        tpl = tmp_path / "user.txt"
        tpl.write_text("{unknown_slot}")
        msg = _render_opencode_user_message({"problem_statement": "P"}, "/testbed", template_override_path=str(tpl))
        assert "<issue_description>" in msg


########################################
# OpenCodeHarnessProcessor tests
########################################


class TestOpenCodeHarnessProcessor:
    """Cover the new opencode harness path. Uses the same _make_instance_config
    helper as the openhands tests; only the agent_framework + opencode_setup_dir
    fields differ."""

    def _opencode_config(self, tmpdir, **overrides) -> SWEBenchWrapperInstanceConfig:
        opencode_setup_dir = Path(tmpdir) / "opencode_setup"
        opencode_setup_dir.mkdir(parents=True, exist_ok=True)
        return _make_instance_config(
            tmpdir,
            agent_framework="opencode",
            opencode_setup_dir=opencode_setup_dir,
            agent_framework_repo="https://example.invalid/opencode.git",
            agent_framework_commit="deadbeef",
            **overrides,
        )

    def _read_agent_script(self, config) -> str:
        return (config.persistent_dir / f"agent_script_{config.agent_run_id}.sh").read_text()

    @pytest.fixture
    def _stub_model_server_lookup(self, monkeypatch):
        """Stub get_first_server_config_dict so we don't need a live gym head server."""

        def _fake(_global, name):
            assert name == "test_model"
            return type("Cfg", (), {"host": "test-host", "port": 12345, "model": "test-model"})()

        monkeypatch.setattr(swe_app, "get_first_server_config_dict", _fake)
        monkeypatch.setattr(swe_app, "get_global_config_dict", MagicMock(return_value=OmegaConf.create({})))
        return _fake

    def test_get_run_command_writes_script(self, _stub_model_server_lookup) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._opencode_config(tmpdir)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenCodeHarnessProcessor(config=config)
            result = processor.get_run_command()

            assert isinstance(result, ExecuteContainerCommandArgs)
            assert result.mode == "agent"
            assert "timeout" in result.command  # wrapped with `timeout --signal=TERM`

            script = self._read_agent_script(config)
            # Bun runtime + opencode dir mount points must be on PATH.
            assert "/opencode_setup/bun/bin" in script
            assert "/opencode_setup/opencode" in script
            # Hits the in-tree run_infer.sh.
            assert "evaluation/benchmarks/swe_bench/scripts/run_infer.sh" in script
            # Resolved gym envs.
            assert "NEMO_GYM_MODEL_SERVER_NAME=test_model" in script
            assert "NEMO_GYM_MODEL_SERVER_BASE_URL=" in script
            assert "http://test-host:12345" in script
            # Per-instance args propagated.
            assert config.problem_info["instance_id"] in script
            assert "--max-turns" not in script  # max_turns is positional
            assert str(config.agent_max_turns) in script

    def test_get_run_command_routes_capture_when_enabled(
        self,
        _stub_model_server_lookup,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._opencode_config(
                tmpdir,
                model_server_base_url="http://test-host:12345/ng-rollout/rollout-1/training-token-capture",
            )
            OpenCodeHarnessProcessor(config=config).get_run_command()
            script = self._read_agent_script(config)
            assert "http://test-host:12345/ng-rollout/rollout-1/training-token-capture" in script

    def test_get_run_command_subagents_disabled_by_default(self, _stub_model_server_lookup) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._opencode_config(tmpdir)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            OpenCodeHarnessProcessor(config=config).get_run_command()
            script = self._read_agent_script(config)
            assert "ENABLE_SUBAGENTS=0" in script

    def test_get_run_command_subagents_enabled(self, _stub_model_server_lookup) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._opencode_config(tmpdir, opencode_subagents_enabled=True)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            OpenCodeHarnessProcessor(config=config).get_run_command()
            script = self._read_agent_script(config)
            assert "ENABLE_SUBAGENTS=1" in script

    def test_get_run_command_does_not_export_removed_legacy_envs(self, _stub_model_server_lookup) -> None:
        """Opencode path no longer wires DIVERSIFY/CAMEL_CASE/NG_OPENCODE_LOG_LEVEL —
        bench/cli.ts and language-model.ts don't honor them."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._opencode_config(
                tmpdir, resolved_diversify_tool_names=True, resolved_camel_case_tool_names=True
            )
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            OpenCodeHarnessProcessor(config=config).get_run_command()
            script = self._read_agent_script(config)
            assert "DIVERSIFY_TOOL_NAMES" not in script
            assert "CAMEL_CASE_TOOL_NAMES" not in script
            assert "NG_OPENCODE_LOG_LEVEL" not in script

    def test_get_run_command_propagates_prompt_overrides(self, _stub_model_server_lookup, tmp_path) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            user_template_path = tmp_path / "user_template.txt"
            user_template_path.write_text(
                "OVERRIDE-USER-TEMPLATE\nworkspace={workspace_path}\nproblem={problem_statement}\n"
            )
            config = self._opencode_config(
                tmpdir,
                resolved_user_prompt_template=str(user_template_path),
                resolved_system_prompt_template="/host/system.txt",
            )
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenCodeHarnessProcessor(config=config)
            processor.get_run_command()
            script = self._read_agent_script(config)
            # The pre-rendered user message file is always mounted; the system
            # override lands at a fixed path in the SIF when configured.
            assert "/opencode_setup/opencode/user_message.txt" in script
            assert "/opencode_setup/opencode/system_prompt.txt" in script

            # The user-message file should contain the rendered override (not the default).
            user_msg_file = config.persistent_dir / f"user_message_{config.agent_run_id}.txt"
            rendered = user_msg_file.read_text()
            assert "OVERRIDE-USER-TEMPLATE" in rendered
            # workspace_path comes from the dataset resolver (default SWE-bench → /testbed)
            assert "workspace=/testbed" in rendered
            assert "problem=Fix bug" in rendered

    def test_get_run_command_default_user_message_is_workspace_aware(self, _stub_model_server_lookup) -> None:
        """Default user message includes the resolved workspace path + problem."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._opencode_config(tmpdir)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenCodeHarnessProcessor(config=config)
            processor.get_run_command()
            user_msg_file = config.persistent_dir / f"user_message_{config.agent_run_id}.txt"
            rendered = user_msg_file.read_text()
            assert "<issue_description>" in rendered
            assert "Fix bug" in rendered
            # default SWE-bench dataset → /testbed
            assert "/testbed" in rendered

    def test_get_run_command_search_path_targets_opencode_dir(self, _stub_model_server_lookup) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._opencode_config(tmpdir)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenCodeHarnessProcessor(config=config)
            result = processor.get_run_command()
            # gym globs `expected_file_pattern` post-run; must point under the
            # opencode setup dir, not the openhands one.
            assert str(config.opencode_setup_dir) in result.expected_file_pattern
            assert "output.jsonl" in result.expected_file_pattern

    def test_get_run_command_requires_opencode_setup_dir(self, _stub_model_server_lookup) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._opencode_config(tmpdir)
            config.opencode_setup_dir = None  # type: ignore[assignment]
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            with pytest.raises(AssertionError, match="opencode setup directory"):
                OpenCodeHarnessProcessor(config=config).get_run_command()

    def test_get_run_command_replay_messages_pins_system_prompt_and_arg(self, _stub_model_server_lookup) -> None:
        replay_messages = [
            {"role": "system", "content": "REPLAY-SYSTEM-PROMPT"},
            {"role": "user", "content": "Fix bug"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._opencode_config(
                tmpdir,
                # Should be overridden unconditionally by the replay's own system message.
                resolved_system_prompt_template="/path/to/agent_prompt_override_system.txt",
                problem_info={
                    "problem_statement": "Fix bug",
                    "instance_id": "django__django-12345",
                    "base_commit": "abc123",
                    "dataset_name": "SWE-bench",
                    "split": "test",
                    "instance_dict": "{}",
                    "container_formatter": ["docker://custom/{instance_id}"],
                    "replay_messages": json.dumps(replay_messages),
                },
            )
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            processor = OpenCodeHarnessProcessor(config=config)
            processor.get_run_command()

            replay_path = config.persistent_dir / "replay_messages.json"
            assert json.loads(replay_path.read_text()) == replay_messages

            sp_path = config.persistent_dir / "replay_system_prompt.txt"
            assert sp_path.read_text() == "REPLAY-SYSTEM-PROMPT"
            assert config.resolved_system_prompt_template == str(sp_path)

            script = self._read_agent_script(config)
            assert "replay_messages.json" in script
            # Positional arg ordering: system prompt (#12) must precede the
            # replay path (#13) so run_infer.sh's shift index stays aligned.
            assert script.index("/opencode_setup/opencode/system_prompt.txt") < script.index("replay_messages.json")

    def test_get_run_command_no_replay_messages_omits_replay_file(self, _stub_model_server_lookup) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._opencode_config(tmpdir)
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            OpenCodeHarnessProcessor(config=config).get_run_command()
            assert not (config.persistent_dir / "replay_messages.json").exists()
            assert "replay_messages.json" not in self._read_agent_script(config)

    def test_get_run_command_mounts_subagent_manifest_and_enables_task_tool(self, _stub_model_server_lookup) -> None:
        replay_messages = [{"role": "user", "content": "Fix bug"}]
        replay_subagents = {
            "version": 1,
            "root_session_id": "recorded_root",
            "sessions": [
                {
                    "session_id": "recorded_child",
                    "parent_session_id": "recorded_root",
                    "spawn_call_id": "call_child",
                    "spawn_index": 0,
                    "messages": [{"role": "user", "content": "Inspect parser"}],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._opencode_config(
                tmpdir,
                problem_info={
                    "problem_statement": "Fix bug",
                    "instance_id": "django__django-12345",
                    "base_commit": "abc123",
                    "dataset_name": "SWE-bench",
                    "split": "test",
                    "instance_dict": "{}",
                    "container_formatter": ["docker://custom/{instance_id}"],
                    "replay_messages": json.dumps(replay_messages),
                    "replay_subagent_manifest": json.dumps(replay_subagents),
                },
            )
            config.persistent_dir.mkdir(parents=True, exist_ok=True)
            OpenCodeHarnessProcessor(config=config).get_run_command()

            manifest_path = config.persistent_dir / "replay_subagents.json"
            assert json.loads(manifest_path.read_text()) == replay_subagents
            script = self._read_agent_script(config)
            assert "ENABLE_SUBAGENTS=1" in script
            assert "replay_subagents.json" in script
            assert script.index("replay_messages.json") < script.index("replay_subagents.json")


########################################
# _extract_instance_dict tests
########################################


class TestExtractInstanceDict:
    def test_returns_dict_passthrough(self):
        d = {"instance_id": "x", "base_commit": "abc"}
        assert _extract_instance_dict({"instance_dict": d}) == d

    def test_parses_json_string(self):
        d = {"instance_id": "x", "base_commit": "abc"}
        assert _extract_instance_dict({"instance_dict": json.dumps(d)}) == d

    def test_returns_empty_on_invalid_json(self):
        assert _extract_instance_dict({"instance_dict": "{not json"}) == {}

    def test_returns_empty_when_missing(self):
        assert _extract_instance_dict({}) == {}

    def test_returns_empty_for_non_string_non_dict(self):
        assert _extract_instance_dict({"instance_dict": 123}) == {}
        assert _extract_instance_dict({"instance_dict": None}) == {}
        assert _extract_instance_dict({"instance_dict": ["x"]}) == {}


########################################
# Replay-message helper tests (shared by OpenHands + opencode harnesses)
########################################


class TestParseReplayMessages:
    def test_parses_json_string(self):
        messages = [{"role": "system", "content": "hi"}]
        assert _parse_replay_messages({"replay_messages": json.dumps(messages)}) == messages

    def test_passes_through_list(self):
        messages = [{"role": "user", "content": "hi"}]
        assert _parse_replay_messages({"replay_messages": messages}) == messages

    def test_returns_none_on_invalid_json(self):
        assert _parse_replay_messages({"replay_messages": "{not json"}) is None

    def test_returns_none_when_missing(self):
        assert _parse_replay_messages({}) is None


class TestExtractReplaySystemContent:
    def test_finds_first_system_message(self):
        messages = [
            {"role": "system", "content": "SYS-1"},
            {"role": "system", "content": "SYS-2"},
        ]
        assert _extract_replay_system_content(messages) == "SYS-1"

    def test_skips_non_system_and_empty_content(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "   "},
            {"role": "system", "content": "SYS-REAL"},
        ]
        assert _extract_replay_system_content(messages) == "SYS-REAL"

    def test_returns_none_when_no_system_message(self):
        assert _extract_replay_system_content([{"role": "user", "content": "hi"}]) is None


########################################
# _maybe_build_replay_messages tests
########################################


class TestMaybeBuildReplayMessages:
    _TRAJECTORY_INPUT = [
        {"type": "message", "role": "system", "content": "sys"},
        {"type": "message", "role": "user", "content": "Fix bug"},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "bash",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "ok",
        },
    ]

    def _body(self, input_items) -> NeMoGymResponseCreateParamsNonStreaming:
        return NeMoGymResponseCreateParamsNonStreaming(model="test-model", input=input_items)

    def test_returns_none_for_plain_seed_input(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        body = self._body([{"type": "message", "role": "user", "content": "Fix bug"}])
        assert wrapper._maybe_build_replay_messages(body) is None

    def test_builds_replay_messages_for_openhands(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        wrapper.config.agent_framework = "openhands"
        body = self._body(self._TRAJECTORY_INPUT)
        result = wrapper._maybe_build_replay_messages(body)
        assert result is not None
        messages = json.loads(result)
        assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in messages)

    def test_builds_replay_messages_for_opencode(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        wrapper.config.agent_framework = "opencode"
        body = self._body(self._TRAJECTORY_INPUT)
        result = wrapper._maybe_build_replay_messages(body)
        assert result is not None
        messages = json.loads(result)
        assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in messages)


########################################
# Per-session host-copy + trajectory extractor tests
########################################


def _write_completion(path: Path, *, session_id, parent_session_id, turn, content_text="hello", **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "messages": [{"role": "user", "content": "Fix bug"}],
                "response": {"choices": [{"message": {"role": "assistant", "content": content_text}}]},
                "provider_specific_fields": {"prompt_token_ids": [1, 2, 3]},
                "kwargs": {"tools": [{"name": "edit"}]},
                "session_id": session_id,
                "parent_session_id": parent_session_id,
                "turn": turn,
                "timestamp": 1.0,
                **metadata,
            }
        )
    )


class TestOpencodeMultiSessionCopy:
    """`_openhands_dir_copy_from_host` must keep latest-per-session, not just one
    global latest, when the opencode bench writes session-tagged JSONs."""

    def _agent(self, tmpdir) -> RunOpenHandsAgent:
        opencode_setup_dir = Path(tmpdir) / "opencode_setup"
        opencode_setup_dir.mkdir(parents=True, exist_ok=True)
        cfg = _make_instance_config(
            tmpdir,
            agent_framework="opencode",
            opencode_setup_dir=opencode_setup_dir,
            agent_framework_repo="https://example.invalid/opencode.git",
            agent_framework_commit="deadbeef",
        )
        return RunOpenHandsAgent(config=cfg)

    def _eval_dir(self, agent: RunOpenHandsAgent) -> Path:
        eval_dir = Path(agent.config.opencode_setup_dir) / "opencode" / agent.config.eval_dir_in_openhands
        eval_dir.mkdir(parents=True, exist_ok=True)
        return eval_dir

    def test_copies_latest_per_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._agent(tmpdir)
            eval_dir = self._eval_dir(agent)
            traj_root = agent.config.trajectories_root
            traj_root.mkdir(parents=True, exist_ok=True)

            inst = agent.config.problem_info["instance_id"]
            comp_root = eval_dir / inst / "bench_run" / "llm_completions" / inst
            # main session: two turns (turn 0 older, turn 1 newer)
            _write_completion(comp_root / "m-0.json", session_id="ses_main", parent_session_id=None, turn=0)
            _write_completion(comp_root / "m-1.json", session_id="ses_main", parent_session_id=None, turn=1)
            # subagent A: one turn
            _write_completion(comp_root / "a-0.json", session_id="ses_a", parent_session_id="ses_main", turn=0)
            # subagent B: two turns
            _write_completion(comp_root / "b-0.json", session_id="ses_b", parent_session_id="ses_main", turn=0)
            _write_completion(comp_root / "b-1.json", session_id="ses_b", parent_session_id="ses_main", turn=1)

            # Bump mtimes: latest = m-1, a-0, b-1.
            now = time.time()
            for name, off in [
                ("m-0.json", 100),
                ("m-1.json", 10),
                ("a-0.json", 50),
                ("b-0.json", 80),
                ("b-1.json", 5),
            ]:
                p = comp_root / name
                os.utime(p, (now - off, now - off))

            # Create an output.jsonl so the copy path returns normally.
            (eval_dir / "output.jsonl").write_text("{}\n")
            agent.config.prediction_path.parent.mkdir(parents=True, exist_ok=True)
            agent._openhands_dir_copy_from_host(output_file_path=str(eval_dir / "output.jsonl"))

            copied = sorted((traj_root / "llm_completions" / inst).glob("*.json"))
            # 3 unique sessions → 3 files copied (latest from each).
            names = {p.name for p in copied}
            assert names == {"m-1.json", "a-0.json", "b-1.json"}

    def test_falls_back_to_single_latest_when_files_untagged(self) -> None:
        """Openhands-style files (no session_id) bucket under "main" → one copy."""
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = self._agent(tmpdir)
            eval_dir = self._eval_dir(agent)
            traj_root = agent.config.trajectories_root
            traj_root.mkdir(parents=True, exist_ok=True)
            inst = agent.config.problem_info["instance_id"]

            comp_root = eval_dir / inst / "a" / "b" / "llm_completions" / inst
            comp_root.mkdir(parents=True)
            (comp_root / "old.json").write_text(
                json.dumps({"messages": [], "response": {"choices": [{"message": {}}]}})
            )
            (comp_root / "new.json").write_text(
                json.dumps({"messages": [], "response": {"choices": [{"message": {}}]}})
            )
            now = time.time()
            os.utime(comp_root / "old.json", (now - 100, now - 100))
            os.utime(comp_root / "new.json", (now - 1, now - 1))

            (eval_dir / "output.jsonl").write_text("{}\n")
            agent.config.prediction_path.parent.mkdir(parents=True, exist_ok=True)
            agent._openhands_dir_copy_from_host(output_file_path=str(eval_dir / "output.jsonl"))

            copied = sorted((traj_root / "llm_completions" / inst).glob("*.json"))
            assert [p.name for p in copied] == ["new.json"]


class TestGetOpenhandsTrajectoryFromCompletions:
    def _wrapper(self, tmpdir) -> SWEBenchWrapper:
        # Use the same fixture pattern as TestSWEBenchWrapper if present; we
        # only need the method, not a fully booted server, so use a stub
        # subclass that skips post-init.
        class _Stub(SWEBenchWrapper):
            def model_post_init(self, *_args, **_kwargs):
                return None

        return _Stub.model_construct()

    def test_prefers_main_session_when_tagged(self, tmp_path) -> None:
        inst = "demo-1"
        comp_dir = tmp_path / inst / "llm_completions" / inst
        _write_completion(
            comp_dir / "sub.json", session_id="ses_sub", parent_session_id="ses_main", turn=5, content_text="SUBAGENT"
        )
        _write_completion(
            comp_dir / "main.json", session_id="ses_main", parent_session_id=None, turn=2, content_text="MAIN"
        )

        w = self._wrapper(tmp_path)
        messages, tools, _, _ = w.get_openhands_trajectory_from_completions(tmp_path, inst)
        # The final assistant message of the main session ("MAIN") should ride
        # along; the subagent's content should NOT be in the returned messages.
        joined = json.dumps(messages)
        assert "MAIN" in joined
        assert "SUBAGENT" not in joined
        assert tools == [{"name": "edit"}]

    def test_falls_back_to_last_file_for_untagged(self, tmp_path) -> None:
        inst = "demo-2"
        comp_dir = tmp_path / inst / "llm_completions" / inst
        comp_dir.mkdir(parents=True)
        # Two openhands-style files, no session_id field.
        for name, content in [("00.json", "OLD"), ("01.json", "LAST")]:
            (comp_dir / name).write_text(
                json.dumps(
                    {
                        "messages": [{"role": "user", "content": "x"}],
                        "response": {"choices": [{"message": {"content": content}}]},
                        "kwargs": {"tools": []},
                    }
                )
            )
        w = self._wrapper(tmp_path)
        messages, _, _, _ = w.get_openhands_trajectory_from_completions(tmp_path, inst)
        assert any("LAST" in json.dumps(m) for m in messages)

    def test_returns_empty_when_dir_missing(self, tmp_path) -> None:
        w = self._wrapper(tmp_path)
        msgs, tools, _, _ = w.get_openhands_trajectory_from_completions(tmp_path, "no-such-instance")
        assert msgs == [] and tools == []


class TestGetAllSessionTrajectories:
    def _wrapper(self, _tmp) -> SWEBenchWrapper:
        class _Stub(SWEBenchWrapper):
            def model_post_init(self, *_args, **_kwargs):
                return None

        return _Stub.model_construct()

    def test_returns_one_entry_per_session(self, tmp_path) -> None:
        inst = "multi"
        comp_dir = tmp_path / inst / "llm_completions" / inst
        _write_completion(comp_dir / "m.json", session_id="ses_main", parent_session_id=None, turn=3)
        _write_completion(comp_dir / "a.json", session_id="ses_a", parent_session_id="ses_main", turn=1)
        _write_completion(comp_dir / "b.json", session_id="ses_b", parent_session_id="ses_main", turn=7)

        w = self._wrapper(tmp_path)
        out = w.get_all_session_trajectories_from_completions(tmp_path, inst)
        ids = {entry["session_id"] for entry in out}
        assert ids == {"ses_main", "ses_a", "ses_b"}
        # Each entry has messages + tools + parent linkage.
        for entry in out:
            assert "messages" in entry and "tools" in entry
            if entry["session_id"] == "ses_main":
                assert entry["parent_session_id"] is None
            else:
                assert entry["parent_session_id"] == "ses_main"

    def test_returns_empty_when_files_have_no_session_id(self, tmp_path) -> None:
        inst = "untagged"
        comp_dir = tmp_path / inst / "llm_completions" / inst
        comp_dir.mkdir(parents=True)
        (comp_dir / "00.json").write_text(
            json.dumps({"messages": [], "response": {"choices": [{"message": {}}]}, "kwargs": {"tools": []}})
        )
        w = self._wrapper(tmp_path)
        assert w.get_all_session_trajectories_from_completions(tmp_path, inst) == []

    def test_preserves_replay_linkage_and_global_order_metadata(self, tmp_path) -> None:
        inst = "replayed"
        comp_dir = tmp_path / inst / "llm_completions" / inst
        _write_completion(
            comp_dir / "child.json",
            session_id="live_child",
            parent_session_id="live_root",
            turn=2,
            recorded_session_id="recorded_child",
            recorded_parent_session_id="recorded_root",
            spawn_call_id="call_child",
            spawn_index=1,
            subagent_type="explore",
            replay_prefix_message_count=7,
            global_turn=12,
            session_start_global_turn=8,
        )

        out = self._wrapper(tmp_path).get_all_session_trajectories_from_completions(tmp_path, inst)
        for key, value in {
            "recorded_session_id": "recorded_child",
            "recorded_parent_session_id": "recorded_root",
            "spawn_call_id": "call_child",
            "spawn_index": 1,
            "subagent_type": "explore",
            "replay_prefix_message_count": 7,
            "global_turn": 12,
            "session_start_global_turn": 8,
        }.items():
            assert out[0][key] == value

    def test_returns_empty_when_dir_missing(self, tmp_path) -> None:
        w = self._wrapper(tmp_path)
        assert w.get_all_session_trajectories_from_completions(tmp_path, "nope") == []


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
    @pytest.mark.parametrize("kill_path", ["watchdog_sigkill", "finish_timeout"])
    async def test_overlay_reaped_after_sigkill_teardown(self, monkeypatch, tmp_path, kill_path) -> None:
        """SIGKILL teardown never runs the launch shell's trap (the leak); the
        Python-side kill paths must reap the upperdir by name instead."""
        wrapper = _create_wrapper(monkeypatch)
        params = _make_instance_config(str(tmp_path))
        cmd_args = ExecuteContainerCommandArgs(
            command="echo hi",
            expected_file_pattern="output*.jsonl",
            mode="agent",
            timeout=1 if kill_path == "finish_timeout" else 60,
        )
        apptainer_cmd = wrapper._build_apptainer_command(params, cmd_args)

        stub_bin = tmp_path / "stub_bin"
        stub_bin.mkdir()
        (stub_bin / "apptainer").write_text("#!/bin/sh\nsleep 300\n")  # a container that never exits
        (stub_bin / "apptainer").chmod(0o755)
        scratch_tmp = tmp_path / "scratch_tmp"
        scratch_tmp.mkdir()
        # The spawned shell and the reap read the same process environment.
        monkeypatch.setenv("PATH", f"{stub_bin}:{os.environ['PATH']}")
        monkeypatch.setenv("TMPDIR", str(scratch_tmp))

        agent = RunOpenHandsAgent(config=params)
        active = await agent._start_container_command(cmd_args, apptainer_cmd)
        assert active.overlay_dirname == cmd_args.overlay_dirname
        overlay_dir = scratch_tmp / cmd_args.overlay_dirname
        for _ in range(200):
            if overlay_dir.is_dir():
                break
            await asyncio.sleep(0.05)
        assert overlay_dir.is_dir()

        if kill_path == "finish_timeout":
            # The timeout branch SIGKILLs the tree and reaps on its way out.
            with pytest.raises(ValueError, match="Command timed out"):
                await agent._finish_container_command(active, cmd_args)
        else:
            # Kill the tree the way the watchdog does: the shell dies without
            # running its trap, so the upperdir outlives the container.
            os.killpg(os.getpgid(active.process.pid), signal.SIGKILL)
            await active.process.wait()
            assert overlay_dir.is_dir()
            swe_app._reap_overlay_dir(None)  # a command with no overlay is a no-op
            await agent._kill_active_command(active)
        assert active.process.returncode is not None
        assert not overlay_dir.exists()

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
    @pytest.mark.parametrize(
        ("before", "after", "grace_s"),
        [
            # No output at all: the lingering container is killed after the grace and the run fails.
            ({}, {}, 0.1),
            # Complete output while a command the model left running holds the container open: scored.
            ({"output.jsonl": b"{}"}, {}, 60.0),
            # Output that is still being written: the grace lets its writer finish.
            ({"output.jsonl": b""}, {"output.jsonl": b"{}"}, 5.0),
            # A write cut inside a multi-byte character is not ready yet either.
            ({"output.jsonl": b'{"patch": "\xe2\x82'}, {"output.jsonl": '{"patch": "€"}'.encode()}, 5.0),
            # The newest output is the one returned, so an older complete one does not end the wait for it.
            ({"output1.jsonl": b"{}", "output2.jsonl": b'{"patch"'}, {"output2.jsonl": b'{"patch": "x"}'}, 5.0),
        ],
        ids=["missing", "complete", "late", "cut_multibyte", "newer_unfinished"],
    )
    async def test_finish_agent_rescues_or_fails_lingering_containers(
        self, monkeypatch, tmp_path: Path, before: dict[str, bytes], after: dict[str, bytes], grace_s: float
    ) -> None:
        monkeypatch.setattr(swe_app, "_CONTAINER_COMMAND_POLL_INTERVAL_S", 0.05)
        monkeypatch.setattr(swe_app, "_OPENHANDS_OUTPUT_GRACE_S", grace_s)
        agent = self._make_agent(str(tmp_path))
        agent.config.persistent_dir.mkdir(parents=True, exist_ok=True)
        for age_s, (name, content) in zip(range(len(before), 0, -1), before.items()):
            (tmp_path / name).write_bytes(content)
            os.utime(tmp_path / name, (time.time() - age_s, time.time() - age_s))  # the last one is the newest

        cmd = ExecuteContainerCommandArgs(
            command="agent",
            expected_file_pattern=str(tmp_path / "output*.jsonl"),
            mode="agent",
            timeout=10,
        )
        active = await agent._start_container_command(cmd, "printf 'Instances processed: 100%%\\n'; sleep 100")
        alive_at_write = []

        async def finish_write() -> None:
            await asyncio.sleep(0.2)
            alive_at_write.append(active.process.returncode is None)
            for name, content in after.items():
                (tmp_path / name).write_bytes(content)

        writer = asyncio.create_task(finish_write())
        if before:
            result = await agent._finish_container_command(active, cmd)
            assert result == str(tmp_path / list(before)[-1])
            json.loads(Path(result).read_text())
        else:
            with pytest.raises(RuntimeError, match="finished without complete output"):
                await agent._finish_container_command(active, cmd)
        await writer
        assert active.process.returncode is not None
        if after:
            # The container was not killed while its output was still unfinished.
            assert alive_at_write == [True]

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

    @pytest.mark.skipif(sys.platform != "linux", reason="the limit on one environment variable is Linux's")
    def test_a_config_too_long_to_export_into_the_agent_container_stops_the_start(self, monkeypatch) -> None:
        """The agent script exports the whole config as one variable; over the limit every rollout would score 0.0."""
        # Linux refuses one environment variable over 32 memory pages.
        page_size = os.sysconf("SC_PAGE_SIZE")
        _create_wrapper(monkeypatch, tasks="a" * (31 * page_size))

        with pytest.raises(ConfigError, match="too long for the environment variable"):
            _create_wrapper(monkeypatch, tasks="a" * (32 * page_size))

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
            params = _make_instance_config(tmpdir, install_openhands_capture_overlay=True)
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
            # The writable layer is a fresh TMPDIR-backed directory overlay
            # (the session tmpfs is capped by sessiondir max size, which SWE
            # working trees exceed).
            assert '--overlay "$OVERLAY_DIR"' in result
            assert params.container in result
            assert f"src={swe_app.OPENHANDS_CAPTURE_OVERLAY_DIR},dst=/nemo_gym_capture_overlay,ro" in result

    def test_sandbox_hardening_overlay_wrapper_and_script(self, monkeypatch, tmp_path) -> None:
        """The writable layer is a fresh TMPDIR-backed directory overlay per
        container execution, and the container script fixes /etc/hosts
        non-fatally and grants git safe.directory."""
        wrapper = _create_wrapper(monkeypatch)
        params = _make_instance_config(str(tmp_path))

        args = {
            mode: ExecuteContainerCommandArgs(
                command=f"echo {mode}", expected_file_pattern="output*.jsonl", mode=mode, timeout=60
            )
            for mode in ("agent", "eval")
        }
        commands = {mode: wrapper._build_apptainer_command(params, cmd_args) for mode, cmd_args in args.items()}

        for mode, cmd in commands.items():
            # The upperdir name is recorded on the command args (for the kill-path reap).
            dirname = args[mode].overlay_dirname
            assert dirname is not None and dirname.startswith(f"apptainer_overlay_{mode}_")
            assert f'OVERLAY_DIR="${{TMPDIR:-/tmp}}/{dirname}"' in cmd
            assert '--overlay "$OVERLAY_DIR"' in cmd
            assert "trap 'rm -rf \"$OVERLAY_DIR\"' EXIT TERM INT" in cmd
            assert "--writable-tmpfs" not in cmd
        assert args["agent"].overlay_dirname != args["eval"].overlay_dirname

        script = (params.persistent_dir / "container_scripts" / "agent_script.sh").read_text()
        assert "(echo '127.0.0.1 localhost' >>/etc/hosts 2>/dev/null || true)" in script
        assert "echo '127.0.0.1 localhost' >/etc/hosts" not in script
        assert "git config --global --add safe.directory '*'" in script

    def test_overlay_upperdir_lives_and_dies_with_the_container(self, monkeypatch, tmp_path) -> None:
        """Run the built command with a stub apptainer: the upperdir must
        exist (fresh, under TMPDIR) while the container runs and be removed
        when the shell exits."""
        wrapper = _create_wrapper(monkeypatch)
        params = _make_instance_config(str(tmp_path))
        cmd_args = ExecuteContainerCommandArgs(
            command="echo hi", expected_file_pattern="output*.jsonl", mode="agent", timeout=60
        )
        cmd = wrapper._build_apptainer_command(params, cmd_args)

        stub_bin = tmp_path / "stub_bin"
        stub_bin.mkdir()
        witness = tmp_path / "overlay_during_run.txt"
        # argv: apptainer exec --overlay <dir> ... -> "$3" is the upperdir.
        (stub_bin / "apptainer").write_text(
            f'#!/bin/sh\nprintf "%s\\n" "$3" > {witness}\n[ -d "$3" ] && echo EXISTS >> {witness}\n'
        )
        (stub_bin / "apptainer").chmod(0o755)
        scratch_tmp = tmp_path / "scratch_tmp"
        scratch_tmp.mkdir()

        env = {**os.environ, "PATH": f"{stub_bin}:{os.environ['PATH']}", "TMPDIR": str(scratch_tmp)}
        result = subprocess.run(["/bin/sh", "-c", cmd], env=env, capture_output=True, text=True)

        assert result.returncode == 0, result.stderr
        overlay_path, exists_flag = witness.read_text().splitlines()
        assert exists_flag == "EXISTS"
        assert overlay_path.startswith(str(scratch_tmp))
        assert Path(overlay_path).name == cmd_args.overlay_dirname
        assert not Path(overlay_path).exists()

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

    @staticmethod
    def _symlinked_setup_tree(tmp_path: Path, name: str) -> tuple[Path, Path]:
        """A setup tree stored under ``shared/`` and reached through a symlink under ``linked/``."""
        real = tmp_path / "shared" / name
        real.mkdir(parents=True)
        link = tmp_path / "linked" / name
        link.parent.mkdir(exist_ok=True)
        link.symlink_to(real)
        return link, real

    def test_real_path_bind_mounts(self, tmp_path) -> None:
        tmp_path = tmp_path.resolve()
        link, real = self._symlinked_setup_tree(tmp_path, "swe_swebench_setup")
        assert swe_app._real_path_bind_mounts(link) == [f"--mount type=bind,src={real},dst={real}"]
        assert swe_app._real_path_bind_mounts(str(link), ro=True) == [f"--mount type=bind,src={real},dst={real},ro"]
        # A symlinked parent directory counts too.
        assert swe_app._real_path_bind_mounts(link / "SWE-bench") == [
            f"--mount type=bind,src={real}/SWE-bench,dst={real}/SWE-bench"
        ]
        assert swe_app._real_path_bind_mounts(real) == []

    def test_symlinked_openhands_setup_is_also_bound_at_its_real_path(self, monkeypatch, tmp_path) -> None:
        tmp_path = tmp_path.resolve()
        link, real = self._symlinked_setup_tree(tmp_path, "swe_openhands_setup")
        for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
            (real / "OpenHands" / subdir).mkdir(parents=True)
        (real / "miniforge3").mkdir()
        wrapper = _create_wrapper(monkeypatch)
        params = _make_instance_config(str(tmp_path), openhands_setup_dir=link)
        cmd_args = ExecuteContainerCommandArgs(
            command="echo hello", expected_file_pattern="/tmp/*.json", mode="agent", timeout=300
        )

        result = wrapper._build_apptainer_command(params, cmd_args)

        oh = real / "OpenHands"
        expected = [
            f"--mount type=bind,src={oh},dst={oh},ro",
            f"--mount type=bind,src={oh}/.eval_sessions,dst={oh}/.eval_sessions",
            f"--mount type=bind,src={oh}/logs,dst={oh}/logs",
            f"--mount type=bind,src={oh}/evaluation/oh,dst={oh}/evaluation/oh",
            f"--mount type=bind,src={real}/miniforge3,dst={real}/miniforge3,ro",
        ]
        for mount in expected:
            assert mount in result
        # The read-only parent is bound before its writable subdirectories.
        assert result.index(expected[0]) < result.index(expected[1])
        # The existing binds at the configured (link) path are unchanged.
        assert f"--mount type=bind,src={link}/OpenHands,dst={link}/OpenHands,ro" in result

    def test_no_real_path_binds_without_symlinks(self, monkeypatch, tmp_path) -> None:
        tmp_path = tmp_path.resolve()
        wrapper = _create_wrapper(monkeypatch)
        params = _make_instance_config(str(tmp_path))
        oh_dir = Path(params.openhands_setup_dir) / "OpenHands"
        for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
            (oh_dir / subdir).mkdir(parents=True, exist_ok=True)
        (Path(params.openhands_setup_dir) / "miniforge3").mkdir(parents=True, exist_ok=True)
        agent = wrapper._build_apptainer_command(
            params,
            ExecuteContainerCommandArgs(
                command="echo hello", expected_file_pattern="/tmp/*.json", mode="agent", timeout=300
            ),
        )
        # Only the existing binds: /openhands_setup/... plus the same-path bind.
        assert agent.count(f"src={oh_dir},") == 2
        assert agent.count(f"src={params.openhands_setup_dir}/miniforge3,") == 2
        evaluation = wrapper._build_apptainer_command(
            params,
            ExecuteContainerCommandArgs(
                command="run_eval", expected_file_pattern="/tmp/*.json", mode="eval", timeout=300
            ),
        )
        assert evaluation.count(f"src={params.swebench_setup_dir},") == 2

    @pytest.mark.parametrize(
        "dataset_name,setup_field",
        [
            ("princeton-nlp/SWE-bench_Verified", "swebench_setup_dir"),
            ("SWE-bench_Multilingual", "swebench_multilingual_setup_dir"),
            ("R2E-Gym/R2E-Gym-Subset", "r2e_gym_setup_dir"),
        ],
    )
    def test_symlinked_eval_setup_is_also_bound_at_its_real_path(
        self, monkeypatch, tmp_path, dataset_name, setup_field
    ) -> None:
        tmp_path = tmp_path.resolve()
        link, real = self._symlinked_setup_tree(tmp_path, setup_field)
        wrapper = _create_wrapper(monkeypatch)
        problem_info = {
            "problem_statement": "Fix",
            "instance_id": "django__django-12345",
            "base_commit": "abc",
            "dataset_name": dataset_name,
            "split": "test",
            "instance_dict": "{}",
            "container_formatter": ["docker://custom/{instance_id}"],
        }
        params = _make_instance_config(str(tmp_path), problem_info=problem_info, **{setup_field: link})
        oh_dir = Path(params.openhands_setup_dir) / "OpenHands"
        for subdir in [".eval_sessions", "logs", "evaluation/oh"]:
            (oh_dir / subdir).mkdir(parents=True, exist_ok=True)
        (Path(params.openhands_setup_dir) / "miniforge3").mkdir(parents=True, exist_ok=True)
        cmd_args = ExecuteContainerCommandArgs(
            command="run_eval", expected_file_pattern="/tmp/*.json", mode="eval", timeout=300
        )

        result = wrapper._build_apptainer_command(params, cmd_args)

        assert f"--mount type=bind,src={link},dst={link}" in result
        assert f"--mount type=bind,src={real},dst={real}" in result

    def test_memory_limit(self, monkeypatch) -> None:
        # No cgroups in the enroot sandbox, so the memory limit is enforced by
        # the gym-side RSS watchdog (_memory_watchdog), not a static ulimit
        # baked into the apptainer command.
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
            assert "ulimit -v" not in result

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

            messages, tools, _, _ = wrapper.get_openhands_trajectory_from_completions(Path(tmpdir), instance_id)
            assert len(messages) == 3  # system, user, assistant
            assert messages[2]["role"] == "assistant"
            assert messages[2]["prompt_token_ids"] == [1, 2]
            assert len(tools) == 1

    def test_no_completions_dir(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            messages, tools, _, _ = wrapper.get_openhands_trajectory_from_completions(Path(tmpdir), "nonexistent")
            assert messages == []
            assert tools == []

    def test_no_completion_files(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            instance_id = "test-instance"
            completions_dir = Path(tmpdir) / instance_id / "llm_completions" / instance_id
            completions_dir.mkdir(parents=True)

            messages, tools, _, _ = wrapper.get_openhands_trajectory_from_completions(Path(tmpdir), instance_id)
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

            messages, tools, _, _ = wrapper.get_openhands_trajectory_from_completions(Path(tmpdir), instance_id)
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

    def test_token_capture_flag_rides_setup_params(self, monkeypatch) -> None:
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

            monkeypatch.setattr(type(wrapper), "_token_id_capture_enabled", lambda self: True)
            with rollout_context("rollout-1"):
                params, _ = wrapper._setup_params(body)

            assert params.install_openhands_capture_overlay is True
            assert params.model_server_base_url.endswith("/ng-rollout/rollout-1/training-token-capture")
            # The sandboxed agent reaches the model through the capture-prefixed URL.
            assert "/training-token-capture/" in params.agent_script

    @pytest.mark.parametrize("sampling", [None, "null", "VALUES"])
    def test_sampling_alone_hands_openhands_the_per_run_url(self, monkeypatch, sampling) -> None:
        """With capture off, a training run's segment must still reach OpenHands, which ignores llm.base_url."""
        wrapper = _create_wrapper(monkeypatch)
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "django__django-12345.sif").touch()
            wrapper.config.container_formatter = [str(Path(tmpdir) / "{instance_id}.sif")]
            self._setup_oh_dirs(wrapper)
            body = NeMoGymResponseCreateParamsNonStreaming(
                model="test-model",
                input=[],
                metadata={
                    "problem_statement": "Fix bug",
                    "instance_id": "django__django-12345",
                    "base_commit": "abc123",
                    "dataset_name": "SWE-bench",
                    "split": "test",
                    "instance_dict": json.dumps({"repo": "django/django"}),
                },
            )
            monkeypatch.setattr(type(wrapper), "_token_id_capture_enabled", lambda self: False)
            with rollout_context("rollout-1"), model_sampling_context(sampling):
                params, _ = wrapper._setup_params(body)

            # Gym-only evaluation (no segment) keeps its bare-URL behavior.
            assert params.install_openhands_capture_overlay is (sampling is not None)
            if sampling is not None:
                assert params.model_server_base_url.endswith(f"/ng-sampling/{sampling}")
                assert f"/ng-sampling/{sampling}" in params.agent_script

    def test_setup_params_raises_when_capture_enabled_without_rollout_id(self, monkeypatch) -> None:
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

            monkeypatch.setattr(type(wrapper), "_token_id_capture_enabled", lambda self: True)
            # No rollout_context: the request carries no rollout id.
            with pytest.raises(RuntimeError, match="no rollout id"):
                wrapper._setup_params(body)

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
                with rollout_context("rollout-1"):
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
                    with rollout_context("rollout-1"):
                        await wrapper.responses(body)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("preserve", [False, True])
    async def test_episode_scratch_reaped_only_when_preservation_off(self, monkeypatch, tmp_path, preserve) -> None:
        wrapper = _create_wrapper(monkeypatch)
        monkeypatch.setattr(wrapper.config, "preserve_episode_artifacts", preserve, raising=False)
        params = _make_instance_config(str(tmp_path))
        params.eval_private_dir.mkdir(parents=True, exist_ok=True)
        (params.persistent_dir / "episode_artifact.txt").write_text("heavy")

        monkeypatch.setattr(
            SWEBenchWrapper, "_setup_params", lambda self, body, *args, **kwargs: (params, MagicMock())
        )
        monkeypatch.setattr(SWEBenchWrapper, "_inner_responses", AsyncMock(return_value=MagicMock()))

        await wrapper.responses(NeMoGymResponseCreateParamsNonStreaming(input=[]))

        assert params.persistent_dir.exists() is preserve


class TestSWEBenchWrapperRun:
    @pytest.mark.asyncio
    async def test_run_resolved(self, monkeypatch) -> None:
        wrapper = _create_wrapper(monkeypatch)
        subagents = [
            {
                "session_id": "child",
                "parent_session_id": "root",
                "messages": [{"role": "user", "content": "inspect"}],
                "tools": [],
            }
        ]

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
                "subagent_trajectories": json.dumps(subagents),
            },
        )

        with patch.object(SWEBenchWrapper, "responses", new_callable=AsyncMock, return_value=mock_response):
            from nemo_gym.server_runtime import BaseRunRequest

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
            assert result.subagent_trajectories == subagents
            assert json.loads(result.responses_create_params.metadata["subagent_trajectories"]) == subagents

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

        with patch.object(SWEBenchWrapper, "responses", new_callable=AsyncMock, return_value=mock_response):
            from nemo_gym.server_runtime import BaseRunRequest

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


########################################
# opencode replay manifest / prefix-row / merge tests
# (migrated from may_test_opencode_replay.py)
########################################


def _task_call(call_id: str, prompt: str, subagent_type: str = "general") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "task",
            "arguments": json.dumps(
                {
                    "description": prompt,
                    "prompt": prompt,
                    "subagent_type": subagent_type,
                }
            ),
        },
    }


def _task_result(call_id: str, session_id: str) -> dict:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": f"task_id: {session_id} (for resuming)\n\n<task_result>done</task_result>",
    }


def _responses_task_call(call_id: str, prompt: str, task_id: Optional[str] = None) -> dict:
    arguments = {"description": prompt, "prompt": prompt, "subagent_type": "general"}
    if task_id is not None:
        arguments["task_id"] = task_id
    return {
        "type": "function_call",
        "name": "task",
        "call_id": call_id,
        "arguments": json.dumps(arguments),
    }


def _responses_task_result(call_id: str, session_id: str) -> dict:
    return {
        "type": "function_call_output",
        "call_id": call_id,
        "output": f"task_id: {session_id} (for resuming)\n\n<task_result>done</task_result>",
    }


def test_extract_task_spawns_uses_parent_message_and_tool_order() -> None:
    messages = [
        {"role": "user", "content": "root"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_task_call("call_a", "A"), _task_call("call_b", "B", "explore")],
        },
        # Tool results can finish in the opposite order.
        _task_result("call_b", "session_b"),
        _task_result("call_a", "session_a"),
    ]

    spawns = extract_task_spawn_records(messages)
    assert [(spawn["spawn_call_id"], spawn["spawn_index"]) for spawn in spawns] == [
        ("call_a", 0),
        ("call_b", 1),
    ]
    assert [spawn["child_session_id"] for spawn in spawns] == ["session_a", "session_b"]


def test_responses_task_records_and_cut_preserve_parallel_call_order() -> None:
    items = [
        {"type": "reasoning", "summary": []},
        _responses_task_call("call_a", "A"),
        _responses_task_call("call_b", "B"),
        # Results deliberately finish in the opposite order.
        _responses_task_result("call_b", "session_b"),
        _responses_task_result("call_a", "session_a"),
        {"type": "function_call", "name": "read", "call_id": "call_read", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_read", "output": "content"},
    ]

    records = extract_responses_task_records(items)
    assert [(record["spawn_call_id"], record["child_session_id"]) for record in records] == [
        ("call_a", "session_a"),
        ("call_b", "session_b"),
    ]
    assert completed_tool_turn_cut_indices(items, require_task=True) == [4]
    assert completed_tool_turn_cut_indices(items) == [4, 6]


def test_truncate_payload_keeps_only_completed_child_invocations_and_nested_branches() -> None:
    child_messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "first result"},
        {"role": "user", "content": "resume"},
        {"role": "assistant", "content": None, "tool_calls": [_task_call("call_nested", "nested")]},
        _task_result("call_nested", "session_nested"),
        {"role": "assistant", "content": "resume result"},
    ]
    payload = {
        "root_session_id": "session_root",
        "sessions": [
            {
                "session_id": "session_nested",
                "parent_session_id": "session_child",
                "messages": [{"role": "user", "content": "nested"}, {"role": "assistant", "content": "done"}],
            },
            {
                "session_id": "session_child",
                "parent_session_id": "session_root",
                "messages": child_messages,
            },
        ],
    }
    first_call = extract_responses_task_records(
        [_responses_task_call("call_child", "first"), _responses_task_result("call_child", "session_child")]
    )
    first_prefix = truncate_replay_subagent_payload(first_call, payload)
    assert first_prefix is not None
    assert [session["session_id"] for session in first_prefix["sessions"]] == ["session_child"]
    assert first_prefix["sessions"][0]["messages"] == child_messages[:3]

    resumed_calls = extract_responses_task_records(
        [
            _responses_task_call("call_child", "first"),
            _responses_task_result("call_child", "session_child"),
            _responses_task_call("call_resume", "resume", task_id="session_child"),
            _responses_task_result("call_resume", "session_child"),
        ]
    )
    resumed_prefix = truncate_replay_subagent_payload(resumed_calls, payload)
    assert resumed_prefix is not None
    assert [session["session_id"] for session in resumed_prefix["sessions"]] == [
        "session_child",
        "session_nested",
    ]
    assert resumed_prefix["sessions"][0]["messages"] == child_messages


def test_build_prefix_row_moves_legacy_subagents_into_request_metadata() -> None:
    row = {
        "responses_create_params": {
            "input": [{"role": "user", "content": "root"}],
            "metadata": {"instance_id": "example"},
        },
        "response": {
            "output": [
                _responses_task_call("call_a", "A"),
                _responses_task_call("call_b", "B"),
                _responses_task_result("call_b", "session_b"),
                _responses_task_result("call_a", "session_a"),
                {"type": "message", "role": "assistant", "content": "later"},
            ]
        },
        # Metadata order intentionally differs from parent task-call order.
        "subagent_trajectories": [
            {
                "session_id": "session_b",
                "parent_session_id": "session_root",
                "messages": [{"role": "user", "content": "B"}, {"role": "assistant", "content": "b"}],
            },
            {
                "session_id": "session_a",
                "parent_session_id": "session_root",
                "messages": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "a"}],
            },
        ],
        "reward": 1.0,
    }

    prefix = build_replay_prefix_row(row, source_line=96)
    assert set(prefix) == {"responses_create_params", "replay_provenance"}
    assert prefix["replay_provenance"] == {
        "cut_output_index": 3,
        "source_line": 96,
        "strategy": "first-task-batch",
    }
    assert len(prefix["responses_create_params"]["input"]) == 5
    payload = json.loads(prefix["responses_create_params"]["metadata"]["subagent_trajectories"])
    assert [session["session_id"] for session in payload["sessions"]] == ["session_a", "session_b"]


def test_build_manifest_links_parallel_children_by_task_call_not_metadata_order() -> None:
    main_messages = [
        {"role": "user", "content": "root"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_task_call("call_a", "A"), _task_call("call_b", "B", "explore")],
        },
        _task_result("call_a", "session_a"),
        _task_result("call_b", "session_b"),
    ]
    payload = {
        # Deliberately reverse the metadata array relative to task-call order.
        "sessions": [
            {
                "session_id": "session_b",
                "parent_session_id": "session_root",
                "messages": [{"role": "user", "content": "B"}, {"role": "assistant", "content": "b"}],
            },
            {
                "session_id": "session_a",
                "parent_session_id": "session_root",
                "messages": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "a"}],
            },
        ]
    }

    manifest = build_replay_subagent_manifest(main_messages, payload)
    assert manifest is not None
    assert manifest["root_session_id"] == "session_root"
    assert [session["session_id"] for session in manifest["sessions"]] == ["session_a", "session_b"]
    by_id = {session["session_id"]: session for session in manifest["sessions"]}
    assert (by_id["session_a"]["spawn_call_id"], by_id["session_a"]["spawn_index"]) == ("call_a", 0)
    assert (
        by_id["session_b"]["spawn_call_id"],
        by_id["session_b"]["spawn_index"],
        by_id["session_b"]["subagent_type"],
    ) == ("call_b", 1, "explore")


def test_build_manifest_links_nested_child_in_its_parent_messages() -> None:
    main_messages = [
        {"role": "user", "content": "root"},
        {"role": "assistant", "content": None, "tool_calls": [_task_call("call_child", "child")]},
        _task_result("call_child", "session_child"),
    ]
    child_messages = [
        {"role": "user", "content": "child"},
        {"role": "assistant", "content": None, "tool_calls": [_task_call("call_nested", "nested", "explore")]},
        _task_result("call_nested", "session_nested"),
    ]
    manifest = build_replay_subagent_manifest(
        main_messages,
        {
            "sessions": [
                {
                    "session_id": "session_nested",
                    "parent_session_id": "session_child",
                    "messages": [{"role": "user", "content": "nested"}],
                },
                {
                    "session_id": "session_child",
                    "parent_session_id": "session_root",
                    "messages": child_messages,
                },
            ]
        },
    )

    assert manifest is not None
    assert [session["session_id"] for session in manifest["sessions"]] == ["session_child", "session_nested"]
    by_id = {session["session_id"]: session for session in manifest["sessions"]}
    assert by_id["session_child"]["spawn_call_id"] == "call_child"
    assert by_id["session_nested"]["spawn_call_id"] == "call_nested"
    assert by_id["session_nested"]["parent_session_id"] == "session_child"


def test_build_manifest_falls_back_to_unique_prompt_when_task_result_is_missing() -> None:
    main_messages = [
        {"role": "user", "content": "root"},
        {"role": "assistant", "content": None, "tool_calls": [_task_call("call_interrupted", "child")]},
    ]
    manifest = build_replay_subagent_manifest(
        main_messages,
        {
            "sessions": [
                {
                    "session_id": "session_child",
                    "parent_session_id": "session_root",
                    "messages": [{"role": "user", "content": "child"}],
                }
            ]
        },
    )
    assert manifest is not None
    assert manifest["sessions"][0]["spawn_call_id"] == "call_interrupted"


def test_parse_payload_accepts_legacy_json_list() -> None:
    sessions = [{"session_id": "child"}]
    assert parse_replay_subagent_payload({"subagent_trajectories": json.dumps(sessions)}) == {
        "version": 1,
        "sessions": sessions,
    }


def test_merge_carries_original_prefix_and_appends_only_live_continuation() -> None:
    original = {
        "version": 1,
        "root_session_id": "recorded_root",
        "sessions": [
            {
                "session_id": "recorded_child",
                "parent_session_id": "recorded_root",
                "spawn_call_id": "call_child",
                "spawn_index": 0,
                "messages": [
                    {"role": "user", "content": "child"},
                    {"role": "assistant", "content": "recorded"},
                ],
            }
        ],
    }
    captured = [
        {
            "session_id": "live_child",
            "parent_session_id": "live_root",
            "recorded_session_id": "recorded_child",
            "replay_prefix_message_count": 2,
            "messages": [
                {"role": "user", "content": "child"},
                {"role": "assistant", "content": "recorded"},
                {"role": "assistant", "content": "live continuation"},
            ],
            "tools": [{"name": "read"}],
        }
    ]

    merged = merge_replay_subagent_trajectories(original, captured)
    assert len(merged) == 1
    assert merged[0]["session_id"] == "recorded_child"
    assert merged[0]["live_session_id"] == "live_child"
    assert [message["content"] for message in merged[0]["messages"]] == [
        "child",
        "recorded",
        "live continuation",
    ]


def test_merge_reparents_a_new_live_child_to_the_stable_recorded_root() -> None:
    manifest = {
        "version": 1,
        "root_session_id": "recorded_root",
        "sessions": [],
    }
    captured = [
        {
            "session_id": "new_live_child",
            "parent_session_id": "live_root",
            "recorded_parent_session_id": "recorded_root",
            "spawn_call_id": "new_call",
            "spawn_index": 2,
            "messages": [{"role": "user", "content": "new work"}],
        }
    ]

    merged = merge_replay_subagent_trajectories(manifest, captured)
    assert merged[0]["parent_session_id"] == "recorded_root"


class TestEvaluatorLaunchFailure:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("outcome", ["launch_failure", "post_start_failure", "failed_tests"])
    async def test_evaluator_failure_mask(self, tmp_path: Path, monkeypatch, outcome: str) -> None:
        params = _make_instance_config(str(tmp_path), debug=False)
        params.problem_info["dataset_name"] = "nv-internal-1"
        params.problem_info["instance_dict"] = json.dumps({"fail_to_pass": ["test_regression"]})
        params.metrics_fpath.write_text("{}")
        params.generation_apptainer_spinup_timestamp_fpath.write_text(str(time.time()))
        if outcome != "launch_failure":
            params.final_eval_apptainer_spinup_timestamp_fpath.write_text(str(time.time()))

        agent_output = tmp_path / "agent-output.json"
        agent_output.write_text(
            json.dumps(
                {
                    "instance_id": params.instance_id,
                    "test_result": {"git_patch": "diff --git a/a.py b/a.py\n"},
                    "metadata": {"llm_config": {"model": "test-model"}},
                    "metrics": {},
                }
            )
        )
        report_path = tmp_path / "eval-output.json"
        report_path.write_text(json.dumps({"tests": [{"name": "test_regression", "status": "FAILED"}]}))
        eval_result = (
            str(report_path)
            if outcome == "failed_tests"
            else RuntimeError("Command failed before producing an evaluation report")
        )
        agent = RunOpenHandsAgent(config=params)
        active_command = MagicMock(watchdog_stats={})
        with (
            patch.object(agent, "_start_container_command", new_callable=AsyncMock, return_value=active_command),
            patch.object(
                agent,
                "_finish_container_command",
                new_callable=AsyncMock,
                side_effect=[str(agent_output), eval_result],
            ),
            patch.object(agent, "_openhands_dir_copy_from_host", return_value=str(agent_output)),
        ):
            completed_report = await agent.process_single_datapoint()

        metrics = SWEBenchMetrics.model_validate_json(params.metrics_fpath.read_text())
        expected_mask = outcome == "launch_failure"
        assert metrics.eval_launch_failed is expected_mask
        assert not metrics.eval_timed_out
        assert metrics.patch_exists is True
        assert completed_report == (str(report_path) if outcome == "failed_tests" else None)

        # Preserve a token-bearing completion through response assembly.
        completions_dir = params.trajectories_root / "llm_completions" / params.instance_id
        completions_dir.mkdir(parents=True)
        (completions_dir / "001.json").write_text(
            json.dumps(
                {
                    "messages": [{"role": "user", "content": "Fix the bug"}],
                    "provider_specific_fields": {
                        "prompt_token_ids": [1, 2],
                        "generation_token_ids": [3, 4],
                        "generation_log_probs": [-0.1, -0.2],
                    },
                    "response": {
                        "id": "completion-1",
                        "choices": [{"message": {"role": "assistant", "content": "Fixed"}}],
                    },
                    "kwargs": {"tools": []},
                }
            )
        )
        wrapper = _create_wrapper(monkeypatch)
        wrapper._sem = asyncio.Semaphore(1)
        wrapper._vllm_converter = swe_app.ChatCompletionsConverter(return_token_id_information=True)
        processor = NVInternalDatasetProcessor(config=params)
        with patch.object(swe_app.runner_ray_remote, "remote", new_callable=AsyncMock, return_value=completed_report):
            response = await wrapper._inner_responses(params, processor)
        with patch.object(SWEBenchWrapper, "responses", new_callable=AsyncMock, return_value=response):
            result = await wrapper.run(swe_app.BaseRunRequest(responses_create_params=params.body))

        assert result.reward == 0.0
        assert result.mask_sample is expected_mask
        assert result.instance_config.mask_sample is expected_mask
        assert result.failure_kind == (PROVIDER_UNAVAILABLE if expected_mask else None)
        assert bool(result.failure_reason) is expected_mask
        assert result.response.output[-1].generation_token_ids == [3, 4]
        if outcome == "failed_tests":
            # A completed negative verifier result is a valid policy outcome.
            report = json.loads(report_path.read_text())[params.instance_id]
            assert report["resolved"] is False
            assert report["metadata"]["test_results"]["tests"][0]["status"] == "FAILED"

    def test_legacy_metrics_do_not_imply_launch_failure(self) -> None:
        metrics = SWEBenchMetrics.model_validate({"patch_exists": True, "eval_timed_out": False})
        assert metrics.eval_launch_failed is False


def _record_model_call(params: SWEBenchWrapperInstanceConfig) -> None:
    _write_completion(
        params.trajectories_root / "llm_completions" / params.instance_id / "001.json",
        session_id="main",
        parent_session_id=None,
        turn=1,
        kwargs={"tools": []},
        provider_specific_fields={
            "prompt_token_ids": [1, 2],
            "generation_token_ids": [3, 4],
            "generation_log_probs": [-0.1, -0.2],
        },
    )


async def _verify_response(
    monkeypatch, params: SWEBenchWrapperInstanceConfig, report_file: str | None
) -> SWEBenchVerifyResponse:
    """Assemble the verify response of an episode whose worker has written its metrics."""
    wrapper = _create_wrapper(monkeypatch)
    wrapper._sem = asyncio.Semaphore(1)
    wrapper._vllm_converter = swe_app.ChatCompletionsConverter(return_token_id_information=True)
    with patch.object(swe_app.runner_ray_remote, "remote", new_callable=AsyncMock, return_value=report_file):
        response = await wrapper._inner_responses(params, MagicMock())
    with patch.object(SWEBenchWrapper, "responses", new_callable=AsyncMock, return_value=response):
        return await wrapper.run(swe_app.BaseRunRequest(responses_create_params=params.body))


class TestNamedFailureOnTheResponse:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model_called", "expected_kind"),
        [(False, PROVIDER_UNAVAILABLE), (True, AGENT_COMMAND_FAILED)],
        ids=["before_the_model_acted", "after_the_model_acted"],
    )
    async def test_failed_agent_command_is_masked(
        self, tmp_path: Path, monkeypatch, model_called: bool, expected_kind: str
    ) -> None:
        params = _make_instance_config(str(tmp_path), debug=False)
        params.metrics_fpath.write_text("{}")
        agent = RunOpenHandsAgent(config=params)
        with (
            patch.object(
                agent, "_start_container_command", new_callable=AsyncMock, return_value=MagicMock(watchdog_stats={})
            ),
            patch.object(
                agent,
                "_finish_container_command",
                new_callable=AsyncMock,
                side_effect=RuntimeError("Command failed with return code 1"),
            ),
            patch.object(agent, "_kill_active_command", new_callable=AsyncMock),
        ):
            assert await agent.process_single_datapoint() is None
        if model_called:
            _record_model_call(params)

        result = await _verify_response(monkeypatch, params, None)

        # Nothing was graded, so the zero is not a measurement.
        assert result.agent_command_failed is True
        assert result.reward == 0.0
        assert result.mask_sample is True
        assert result.instance_config.mask_sample is True
        assert result.failure_kind == expected_kind
        assert result.failure_reason

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("error_kind", "kind"), [("max_iteration", AGENT_LIMIT), ("context_window", MODEL_CONTEXT_LIMIT)]
    )
    @pytest.mark.parametrize(("resolved", "reward"), [(False, 0.0), (True, 1.0)], ids=["unresolved", "resolved"])
    async def test_agent_limit_counts_the_measured_reward(
        self, tmp_path: Path, monkeypatch, error_kind: str, kind: str, resolved: bool, reward: float
    ) -> None:
        params = _make_instance_config(str(tmp_path), debug=False)
        params.metrics_fpath.write_text(json.dumps({"agent_error_kind": error_kind, "patch_exists": True}))
        report_path = tmp_path / "report.json"
        report_path.write_text(json.dumps({params.instance_id: {"resolved": resolved}}))
        _record_model_call(params)

        result = await _verify_response(monkeypatch, params, str(report_path))

        # The run was graded: its reward counts, resolved or not, and it keeps its name.
        assert result.reward == reward
        assert result.mask_sample is False
        assert result.instance_config.mask_sample is False
        assert result.failure_kind == kind
        assert result.failure_reason


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        # An unmeasured reward outranks the agent's own limit.
        ({"eval_launch_failed": True, "agent_error_kind": "max_iteration"}, (PROVIDER_UNAVAILABLE, True)),
        ({"oom_killed": True, "agent_error_kind": "oom"}, (PROVIDER_OOM_KILLED, True)),
        ({"eval_oom_killed": True, "agent_error_kind": "max_iteration"}, (PROVIDER_OOM_KILLED, True)),
        ({"eval_timed_out": True, "agent_error_kind": "context_window"}, (EVAL_TIMEOUT, True)),
        ({"agent_timed_out": True, "resolved": True}, (AGENT_TIMEOUT, True)),
        # A timed-out or OOM-killed agent command is flagged as failed too, and keeps its specific kind.
        ({"agent_command_failed": True, "agent_timed_out": True}, (AGENT_TIMEOUT, True)),
        ({"agent_command_failed": True, "oom_killed": True}, (PROVIDER_OOM_KILLED, True)),
        ({"agent_command_failed": True}, (AGENT_COMMAND_FAILED, True)),
        # A run that reached a limit was measured: it keeps its name, and its reward counts, resolved or not.
        ({"agent_error_kind": "max_iteration", "resolved": True}, (AGENT_LIMIT, False)),
        ({"agent_error_kind": "max_iteration", "resolved": False}, (AGENT_LIMIT, False)),
        ({"agent_error_kind": "context_window", "resolved": True}, (MODEL_CONTEXT_LIMIT, False)),
        ({"agent_error_kind": "context_window", "resolved": False}, (MODEL_CONTEXT_LIMIT, False)),
        ({"agent_error_kind": "stuck_in_loop", "resolved": False}, None),
        ({"agent_error_kind": "other", "resolved": True}, None),
    ],
)
def test_named_failure_takes_the_first_matching_kind(metrics: dict, expected: Optional[tuple[str, bool]]) -> None:
    failure = _named_failure(SWEBenchMetrics.model_validate(metrics), model_acted=True)
    if expected is None:
        assert failure is None
    else:
        kind, reason, masked = failure
        assert (kind, masked) == expected
        assert reason
