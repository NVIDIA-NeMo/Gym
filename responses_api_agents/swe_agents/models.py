#!/usr/bin/env python3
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
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field

from nemo_gym.agents import BaseResponsesAPIAgentConfig
from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_runtime import BaseVerifyResponse


class AgentPromptOverride(BaseModel):
    user_prompt_template: Optional[str] = Field(
        default=None,
        description="Path to the user prompt template file",
    )
    system_prompt_template: Optional[str] = Field(
        default=None,
        description="Path to the system prompt template file",
    )
    agent_cls: Literal["CodeActAgent", "OpenCodeAgent", "CodexAgent", "Terminus2Agent"] = Field(
        default="CodeActAgent",
        description="Class to use for the agent",
    )
    diversify_tool_names: Optional[bool] = Field(
        default=False,
        description="If True, randomly select from tool names each run. If False, use the tool names in the order they are defined.",
    )
    camel_case_tool_names: Optional[bool] = Field(
        default=False,
        description="If True, convert tool names to camel case. If False, use the tool names as is.",
    )


class SWEBenchWrapperConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef

    # Agent framework configuration
    agent_framework: Literal["openhands", "opencode"] = Field(
        default="openhands",
        description="Which agent harness drives the SWE-bench rollout. 'openhands' uses the nv-OpenHands "
        "fork at swe_openhands_setup/. 'opencode' uses the opencode fork at swe_opencode_setup/ via "
        "its bench/ entry point.",
    )
    agent_config: Optional[str] = Field(default=None, description="Path to agent configuration file")
    agent_tools_file: Optional[str] = Field(
        default=None, description="Path to JSON file containing tool definitions in OpenAI format (for SWE-agent)"
    )
    agent_max_turns: int = Field(default=100, description="Maximum iterations for the agent")
    agent_framework_repo: Optional[str] = Field(
        default=None,
        description="URL of the SWE-agent/OpenHands repo to pass to git clone. If None, will use the official repo",
    )

    agent_framework_commit: str = Field(
        default="HEAD", description="Which commit to use when cloning the SWE-agent/OpenHands repo"
    )
    # Container configuration
    container_formatter: str | list[str] = Field(
        default="docker://swebench/sweb.eval.x86_64.{instance_id}", description="Container path template"
    )
    preserve_episode_artifacts: bool = Field(
        default=True,
        description=(
            "Keep each successful episode's results directory after its /run completes. "
            "Episode scratch is very large; long training runs may set this to False so completed "
            "directories are reaped instead of accumulating until the filesystem fills mid-run "
            "(failed episodes always keep their directory, including traceback.err)."
        ),
    )

    swebench_tests_timeout: int = Field(default=30 * 60, description="Timeout for running tests (seconds)")

    swebench_agent_timeout: int = Field(default=45 * 60, description="Timeout for running the agent (seconds)")

    apptainer_memory_limit_mb: int = Field(
        default=64 * 1024,
        description=(
            "Memory limit (MB) for both agent and eval containers, enforced as the cumulative "
            "tree-RSS limit of the gym-side memory watchdog. <= 0 disables it."
        ),
    )
    memory_watchdog_enabled: bool = Field(
        default=True,
        description="Enable the RSS memory watchdog for the agent and eval containers.",
    )
    memory_watchdog_poll_interval_s: float = Field(
        default=1.0,
        description=(
            "Poll interval (seconds) for the container memory watchdog. With no ulimit backstop "
            "this bounds the worst-case RSS overshoot of a fast allocator; a poll costs ~3ms."
        ),
    )

    command_exec_timeout: int = Field(default=5 * 60, description="Timeout for executing the command (seconds)")

    # Concurrency control
    concurrency: int = Field(default=256, description="Maximum number of concurrent SWE-bench runs")

    dataset_path: Optional[str] = Field(
        default=None,
        description="Path to the dataset for SWE-bench evaluation",
    )

    verify_golden_patch: bool = Field(
        default=False,
        description=(
            "If True, skip the agent run and use the sample's golden patch "
            "(instance_dict['patch']) as the model patch. The eval container "
            "still runs, so this verifies that the dataset sample actually "
            "resolves when its golden patch is applied. Currently supported "
            "for dataset_name == 'swe-bench-ext'."
        ),
    )

    agent_prompt_overrides: Optional[list[AgentPromptOverride]] = Field(
        default=None,
        description="List of (user_prompt_template, system_prompt_template, agent_cls) overrides. "
        "If multiple are provided, one is selected per instance_id (deterministic or random based on "
        "agent_prompt_override_random).",
    )
    agent_prompt_override_random: bool = Field(
        default=False,
        description="If True, randomly select from agent_prompt_overrides each run. "
        "If False (default), selection is deterministic per instance_id.",
    )

    openhands_should_log: bool = False
    debug: bool = False

    opencode_subagents_enabled: bool = Field(
        default=False,
        description=(
            "If True (opencode harness only), enable opencode's `task` tool so "
            "the main agent can spawn subagent sessions. Each session's "
            "trajectory is captured to its own `llm_completions/<id>/*.json` "
            "files keyed by sessionID."
        ),
    )

    opencode_patch_mode: Literal["worktree", "committed"] = Field(
        default="worktree",
        description=(
            "How the opencode harness extracts the model patch at the end of a "
            "rollout.\n"
            "  'worktree' (default): `git diff` of the working tree (untracked "
            "files intent-to-added first). Correct for the SWE-bench-style "
            "prompts that tell the agent NOT to commit.\n"
            "  'committed': diff the pre-run HEAD against the most-advanced "
            "commit the agent left behind (searched across HEAD and every local "
            "branch), ignoring the working tree. Required by task families whose "
            "problem statement asks the agent to commit its solution — e.g. the "
            "DeepSWE set, whose statements end with 'work on this in a new "
            "branch from main and commit everything when you are done'. Under "
            "'worktree' those rollouts leave a clean tree and every patch is "
            "recorded as 0 bytes."
        ),
    )


class SWEBenchWrapperServerConfig(BaseModel):
    ng_global_config_dict_str: str
    model_server_name: str
    model_server_base_url: str
    swebench_setup_dir: Path
    r2e_gym_setup_dir: Path
    swe_rebench_setup_dir: Path
    swebench_multilingual_setup_dir: Path
    run_session_id: str
    base_results_dir: Path
    openhands_setup_dir: Optional[Path] = None
    opencode_setup_dir: Optional[Path] = None


class ExecuteContainerCommandArgs(BaseModel):
    command: str
    expected_file_pattern: str
    mode: Union[Literal["agent"], Literal["eval"]]
    timeout: int
    overlay_dirname: Optional[str] = None


class SWEBenchWrapperInstanceConfig(SWEBenchWrapperServerConfig, SWEBenchWrapperConfig):
    metrics_fpath: Path
    problem_info: Dict[str, Any]
    body: NeMoGymResponseCreateParamsNonStreaming
    persistent_dir: Path
    ray_queue_timestamp: float
    inference_params: Dict[str, Any]
    agent_run_id: str
    instance_dataset_path: Path
    agent_instance_dataset_path: Path
    trajectories_root: Path
    prediction_path: Path
    output_for_eval_mounted_path: Path
    output_for_eval_path: Path
    model_patch_path: Path
    container: str
    eval_dir_in_openhands: str
    openhands_config_file_path: str
    agent_script_path: Path
    final_eval_apptainer_spinup_timestamp_fpath: Path
    final_eval_apptainer_spinup_timestamp_mounted_fpath: Path
    generation_apptainer_spinup_timestamp_fpath: Path
    generation_apptainer_spinup_timestamp_mounted_fpath: Path
    base_mounted_dir: Path
    profiling_dir: Path
    profiling_mounted_dir: Path

    # Resolved prompt override fields (selected from agent_prompt_overrides based on instance_id)
    resolved_user_prompt_template: Optional[str] = None
    resolved_system_prompt_template: Optional[str] = None
    resolved_agent_cls: str = "CodeActAgent"
    resolved_diversify_tool_names: Optional[bool] = False
    resolved_camel_case_tool_names: Optional[bool] = False
    # Mount the OpenHands capture overlay into the agent container.
    # The pinned OpenHands nemo-gym client resolves the model server from
    # the global config and ignores ``llm.base_url``; the overlay redirects
    # it to ``model_server_base_url``.
    install_openhands_capture_overlay: bool = False

    # Set later
    eval_command: Optional[ExecuteContainerCommandArgs] = None
    eval_apptainer_command_str: Optional[str] = None
    agent_command: Optional[ExecuteContainerCommandArgs] = None
    agent_apptainer_command_str: Optional[str] = None
    agent_script: Optional[str] = None

    # GRPO related fields
    mask_sample: bool = False
    failure_kind: Optional[str] = None
    failure_reason: Optional[str] = None

    @property
    def harness_output(self) -> Path:
        return self.persistent_dir / "harness" / self.eval_dir_in_openhands

    @property
    def instance_id(self) -> str:
        return self.problem_info["instance_id"]

    @property
    def eval_private_dir(self) -> Path:
        return self.persistent_dir / "eval_private"


class SWEBenchMetrics(BaseModel):
    resolved: Optional[bool] = None
    patch_exists: Optional[bool] = None
    model_patch: Optional[str] = None

    # Failure-mode signals used to decide mask_sample downstream.
    agent_error_kind: Optional[str] = None
    agent_timed_out: Optional[bool] = None
    eval_timed_out: Optional[bool] = None
    eval_launch_failed: bool = False

    # Memory watchdog signals
    oom_killed: Optional[bool] = None
    eval_oom_killed: Optional[bool] = None
    agent_peak_rss_mb: Optional[int] = None
    eval_peak_rss_mb: Optional[int] = None

    # Profiling time metrics to report
    ray_queue_time: Optional[float] = None
    openhands_run_time: Optional[float] = None
    generation_start_timestamp: Optional[str] = None
    evaluation_start_timestamp: Optional[str] = None
    per_turn_metrics: Optional[dict] = None
    generation_apptainer_spinup_time: Optional[float] = None
    create_runtime_time: Optional[float] = None
    connect_to_runtime_time: Optional[float] = None
    initialize_runtime_time: Optional[float] = None
    total_command_exec_time: Optional[float] = None
    total_model_call_time: Optional[float] = None
    final_eval_apptainer_spinup_time: Optional[float] = None
    final_eval_time: Optional[float] = None


class SWEBenchVerifyResponse(SWEBenchMetrics, BaseVerifyResponse):
    instance_config: SWEBenchWrapperInstanceConfig
    subagent_trajectories: Optional[List[Dict[str, Any]]] = None
    terminal_response_id: Optional[str] = None
