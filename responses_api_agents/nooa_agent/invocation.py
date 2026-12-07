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

from __future__ import annotations

import importlib
import inspect
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from nooa import Agent
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from responses_api_agents.nooa_agent.cpu_slots import CpuPinningConfig


NOOAInvocationAdapter = Callable[
    [Agent, NeMoGymResponseCreateParamsNonStreaming],
    Awaitable[object],
]


class NOOAOpenSandboxConfig(BaseModel):
    """``self.shell`` in a per-episode OpenSandbox sandbox, through the node's broker
    (``sandbox/osb/broker.py``). The sandbox size is the broker's (NOOA_SANDBOX_CPU/MEMORY_GIB)."""

    model_config = ConfigDict(extra="forbid")

    socket: str = "/tmp/nooa-osb/agent.sock"  # bound into each episode's jail (must be under /tmp)
    control_socket: str = "/tmp/nooa-osb/control.sock"  # this server only; never in a jail
    poll_secs: float = Field(default=2.0, gt=0)  # broker events (tripwire, lost, fatal)
    finalize_timeout_secs: float = Field(default=300, gt=0)  # final push after the worker stops
    # Local CPUs for the worker (harness and Python cells) of an OpenSandbox episode; its shell
    # commands run remotely, so it needs far less than a local-shell episode. None: unpinned.
    cpu_pinning: CpuPinningConfig | None = None


class NOOASandboxConfig(BaseModel):
    """Window-RL NOOA MLE episodes in a local sandbox (``local_sandbox_runner.py``); see README.

    The NOOA worker (``sandbox/worker.py``) runs under ``python`` (the NOOA image's
    interpreter) in its own namespaces: no network but the model relay, only its own
    workspace and task data visible. Paths are deployment-specific: set them per deployment.
    """

    model_config = ConfigDict(extra="forbid")

    python: str  # interpreter with nooa, nooa_bench and nooa_cli (NOOA image)
    isolate: bool = True  # isolate_episode.sh; False only for local tests
    landlock: bool = True  # Landlock file allowlist inside the sandbox
    landlock_read_only: list[str] = Field(default_factory=list)  # beyond system dirs and /opt
    preflight: bool = True  # fail-closed leak_preflight.py before the first model call
    preflight_time_limit_secs: float = Field(default=600, gt=0)
    socket_dir: str = "/tmp/nooa-relay"  # must be under /tmp (bound into the sandbox's /tmp)
    gpu_queue_dir: str | None = None  # GPU worker queue for self.gpu.run; None disables it
    hf_home: str | None = None
    # Dirs covered by an empty tmpfs inside the sandbox and checked unreadable by the
    # preflight (the episode registry dir is always added). Must not contain the workspace.
    hide_paths: list[str] = Field(default_factory=list)
    shell_init: str | None = None  # default: activate the image's conda `agent` env
    validator_python: str | None = None  # default: the image's conda `agent` python
    extra_env: dict[str, str] = Field(default_factory=dict)
    # Dedicated CPUs per episode (taskset in isolate_episode.sh); None runs unpinned.
    cpu_pinning: CpuPinningConfig | None = None
    # Set: self.shell runs in OpenSandbox (its own cpu_pinning replaces the one above).
    opensandbox: NOOAOpenSandboxConfig | None = None
    stop_grace_secs: float = Field(default=15, gt=0)
    # NOOA settings, RL mode.
    append_only_history: bool = True
    max_iterations: int = Field(default=220, gt=0)
    max_retries: int = Field(default=30, ge=0)
    max_tokens: int = Field(default=32768, gt=0)
    cell_timeout_secs: float = Field(default=2400, gt=0)
    # Command caps; a larger model-chosen timeout= is lowered to them, and the model is told
    # when one kills its work. None: no cap. With either set, the cell timeout is derived from
    # them (local_sandbox_runner.cell_timeout) instead of cell_timeout_secs.
    max_shell_secs: float | None = Field(default=None, gt=0)  # one self.shell.run command
    # One self.gpu.run command's run time, counted from its start on the GPU; it may first
    # wait up to max_gpu_queue_secs for a free GPU.
    max_gpu_secs: float | None = Field(default=None, gt=0)
    max_gpu_queue_secs: float = Field(default=1800, ge=0)
    time_limit_secs: float = Field(default=12600, gt=0)
    # >0: an early return_result of the main task (more than 30 min and 30 turns left) is
    # refused, up to this many times, each at least 5 turns of work apart; a quicker retry is
    # refused again without counting (at most 20 refusals in all). The task prompt says so.
    early_finish_refusals: int = Field(default=0, ge=0)
    validation_timeout_secs: float = Field(default=300, gt=0)
    context_window: int = Field(default=131072, gt=0)  # = the policy server's max context (vLLM max_model_len)
    # Client-side limit per model call; a call with no reply is retried, then the episode
    # ends (graded, nooa_termination_reason=model_call_timeout).
    model_call_timeout_secs: float = Field(default=1800, gt=0)
    model_call_retries: int = Field(default=2, ge=0)


class NOOAInvocationConfig(BaseModel):
    """Configuration for constructing and invoking a NOOA agent."""

    model_config = ConfigDict(extra="forbid")

    # The NOOA agent class and adapter; optional only with a local ``sandbox`` block, whose
    # worker builds its own NOOA agent.
    agent_class: str | None = None
    invocation_adapter: str | None = None
    execution_mode: Literal["embedded", "sandboxed"] = "embedded"
    init_kwargs: dict[str, Any] = Field(default_factory=dict)
    # Window RL only: run NOOA in a local sandbox on the agent server's node instead of the
    # session's task sandbox. Needs ``execution_mode: sandboxed``.
    sandbox: NOOASandboxConfig | None = None

    @model_validator(mode="after")
    def validate_mode(self) -> "NOOAInvocationConfig":
        if self.sandbox is not None and self.execution_mode != "sandboxed":
            raise ValueError("a sandbox block needs execution_mode: sandboxed")
        if self.sandbox is None and (self.agent_class is None or self.invocation_adapter is None):
            raise ValueError("agent_class and invocation_adapter are required without a sandbox block")
        return self

    @field_validator("agent_class")
    @classmethod
    def validate_agent_class_path(cls, value: str | None) -> str | None:
        if value is None:
            return value
        parts = value.split(":")
        if len(parts) != 2:
            raise ValueError("agent_class must use the format 'module.path:ClassName'")

        module_name, class_name = parts
        if not module_name or not class_name or "." in class_name:
            raise ValueError("agent_class must use the format 'module.path:ClassName'")
        return value

    @field_validator("invocation_adapter")
    @classmethod
    def validate_invocation_adapter_path(cls, value: str | None) -> str | None:
        if value is None:
            return value
        parts = value.split(":")
        if len(parts) != 2:
            raise ValueError("invocation_adapter must use the format 'module.path:function_name'")

        module_name, function_name = parts
        if not module_name or not function_name or "." in function_name:
            raise ValueError("invocation_adapter must use the format 'module.path:function_name'")
        return value

    @field_validator("init_kwargs")
    @classmethod
    def validate_init_kwargs(cls, init_kwargs: dict[str, Any]) -> dict[str, Any]:
        if "llm" in init_kwargs:
            raise ValueError("init_kwargs.llm is reserved; Gym always injects the rollout LLM")
        return init_kwargs


def load_agent_class(path: str) -> type[Agent]:
    """Import and validate a ``module:Class`` NOOA agent reference."""

    module_name, _, class_name = path.partition(":")
    try:
        module = importlib.import_module(module_name)
    except (ImportError, TypeError) as error:
        raise ValueError(f"could not import NOOA agent module {module_name!r}") from error

    try:
        candidate = getattr(module, class_name)
    except AttributeError as error:
        raise ValueError(f"module {module_name!r} has no attribute {class_name!r}") from error

    if not inspect.isclass(candidate) or not issubclass(candidate, Agent):
        raise ValueError(f"{path!r} must resolve to a subclass of nooa.Agent")
    return candidate


def load_invocation_adapter(path: str) -> NOOAInvocationAdapter:
    """Import and validate an async ``module:function`` invocation adapter."""

    module_name, _, function_name = path.partition(":")
    try:
        module = importlib.import_module(module_name)
    except (ImportError, TypeError) as error:
        raise ValueError(f"could not import NOOA invocation adapter module {module_name!r}") from error

    try:
        candidate = getattr(module, function_name)
    except AttributeError as error:
        raise ValueError(f"module {module_name!r} has no attribute {function_name!r}") from error

    if not callable(candidate) or not inspect.iscoroutinefunction(candidate):
        raise ValueError(f"{path!r} must resolve to an async function")
    try:
        inspect.signature(candidate).bind(object(), object())
    except TypeError as error:
        raise ValueError(f"invocation adapter must accept positional agent and request arguments: {error}") from error
    return candidate


def validate_invocation(config: NOOAInvocationConfig) -> tuple[type[Agent], NOOAInvocationAdapter]:
    """Validate agent construction and the Responses invocation adapter at startup."""

    agent_class = load_agent_class(config.agent_class)
    try:
        inspect.signature(agent_class).bind(llm=object(), **config.init_kwargs)
    except TypeError as error:
        raise ValueError(f"init_kwargs do not match {config.agent_class}: {error}") from error

    return agent_class, load_invocation_adapter(config.invocation_adapter)
