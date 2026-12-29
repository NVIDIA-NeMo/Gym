# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""All per-harness conformance setup, importable before Gym dependencies are installed."""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from omegaconf import DictConfig

    from .scenarios import Scenario


@dataclass(frozen=True)
class HarnessDefinition:
    """Adapter, runtime requirements, and base/scenario fixture settings for one harness."""

    agent: str
    base_settings: Callable[[Path, float], dict] = lambda directory, timeout: {}
    scenario_settings: dict[str, Callable[[Scenario], dict]] = field(default_factory=dict)
    config_file: str | None = None
    install_module: str | None = None
    prepare_runtime: Callable[[], None] | None = None
    npm_version_key: str | None = None
    npm_version_default: str | None = None
    builtin: bool = False
    runtime_info: Callable[[], dict[str, str]] | None = None
    runtime_files: dict[str, str] = field(default_factory=dict)
    runtime_metadata: dict[str, str] = field(default_factory=dict)
    requires_root: bool = False
    required_commands: tuple[str, ...] = ()
    session_requires_linux: bool = True
    ci_container: dict[str, str] = field(default_factory=dict)
    ci_packages: tuple[str, ...] = ()

    def settings(
        self, directory: Path, timeout: float, scenario: Scenario | None = None, *, run: str | None = None
    ) -> DictConfig:
        """Merge shared defaults, this harness's base, then the selected scenario's overrides."""
        from omegaconf import OmegaConf

        settings = OmegaConf.merge(
            {
                "probe": ".probes:Probe",
                "requires_sandbox": False,
                "requires_tmux": False,
                "session": {
                    # Replace provider settings inherited from adapter YAML.
                    "pop_fields": ["resources_server", "sandbox_config"],
                    "harness_overrides": {
                        "sandbox_provider": "probe_sandbox",
                        "sandbox_config": {"workdir": str(directory / "workspace")},
                    },
                    "tool_transports": [],
                    "sandbox_backend": "local",
                },
                "legacy": {
                    "harness_overrides": {
                        "resources_server": {"type": "resources_servers", "name": "probe_resources"}
                    },
                },
            },
            self.base_settings(directory, timeout),
        )
        overrides = self.scenario_settings.get(getattr(scenario, "name", None))
        settings = OmegaConf.merge(settings, overrides(scenario)) if overrides else settings
        if run is not None:
            settings = OmegaConf.merge(settings, settings["runs"][run])
        return settings


def _hermes_runtime() -> dict[str, str]:
    # Hermes runs from a pinned upstream checkout in its own Python environment, not from this one.
    from nemo_gym.rollouts.harness_capabilities import digest_file
    from responses_api_agents.hermes_agent.runtime import HERMES_PYTHON_VERSION, HERMES_SOURCE, source_checkout

    return {
        "hermes_source": HERMES_SOURCE,
        "python_version": HERMES_PYTHON_VERSION,
        "lock_sha256": digest_file(source_checkout() / "uv.lock"),
    }


def _prepare_opencode() -> None:
    """Build the plugin bundle once for the CI job's local sandbox."""
    import subprocess
    import tarfile
    from tempfile import TemporaryDirectory

    from responses_api_agents.opencode_agent.runtime import OPENCODE_VERSION

    archive = os.environ.get("GYM_OPENCODE_PLUGIN_ARCHIVE")
    if not archive:
        return
    with TemporaryDirectory(dir=Path(archive).parent) as temporary:
        directory = Path(temporary)
        subprocess.run(
            [
                "npm",
                "install",
                "--prefix",
                temporary,
                "--ignore-scripts",
                "--no-audit",
                "--no-fund",
                "--save-exact",
                f"@opencode-ai/plugin@{OPENCODE_VERSION}",
            ],
            check=True,
        )
        bundle = directory / "plugin.tar.gz"
        with tarfile.open(bundle, "w:gz") as tar:
            for member in ("package.json", "package-lock.json", "node_modules"):
                tar.add(directory / member, arcname=member)
        bundle.replace(archive)


def _opencode_plugin_settings() -> dict[str, str]:
    from nemo_gym.rollouts.harness_capabilities import digest_file

    if archive := os.environ.get("GYM_OPENCODE_PLUGIN_ARCHIVE"):
        return {
            "sandbox_plugin_dependencies_path": archive,
            "sandbox_plugin_dependencies_sha256": digest_file(Path(archive)),
        }
    return {}


def _prepare_crewai() -> None:
    from .ci import _build_crewai_sandbox_runtime

    _build_crewai_sandbox_runtime()


_NOOA_ATOM = {
    "probe": ".nooa:AtomProbe",
    "harness_overrides": {
        "agent": "nooa_atom.gym:AtomHarness",
        "agent_kwargs": {
            "turn_method": "handle_batch",
            "benchmark_policy": "no_reflection_no_titles_v1",
            "experimental_done_reflection": False,
            "benchmark_allow_session_titles": False,
        },
    },
}

# Atom with no shell of its own in the task: every command goes through the environment's HTTP tool.
_NOOA_ATOM_TOOLS = {
    **_NOOA_ATOM,
    "probe": ".nooa:AtomToolProbe",
    "session": {"tool_transports": ["direct_http"]},
    "task_overrides": {
        "responses_create_params": {
            "tools": [
                {
                    "type": "function",
                    "name": "bash",
                    "strict": False,
                    "description": "Run a shell command.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                }
            ]
        }
    },
}


def _nooa_settings(timeout: float) -> dict:
    """Base settings for the NOOA agent; NOOA_CONFORMANCE_AGENT chooses the agent."""
    from omegaconf import OmegaConf

    agent = {"atom": _NOOA_ATOM, "atom_tools": _NOOA_ATOM_TOOLS}.get(os.environ.get("NOOA_CONFORMANCE_AGENT", ""), {})
    # NOOA's worker runs in the task sandbox, under Gym's supervisor. NOOA_CONFORMANCE_MODE chose between
    # that and the embedded mode, which was removed; a run that still asks for another mode is refused.
    mode = os.environ.get("NOOA_CONFORMANCE_MODE") or "sandboxed"
    if mode != "sandboxed":
        raise RuntimeError(
            f"NOOA_CONFORMANCE_MODE={mode} is not supported: the embedded execution mode of nooa_agent was "
            "removed, and the suite runs NOOA's worker in the task sandbox. Unset the variable or set it to "
            "`sandboxed`"
        )
    # The agent requires the policy model to be declared; the scripted model server accepts any values.
    overrides = {
        "context_window": 131072,
        "max_output_tokens": 8192,
        "temperature": 1.0,
        "top_p": 1.0,
        "reasoning_effort": "none",
        "media_inputs": [],
        "timeout": timeout,
    }
    # The suite's sandbox is this host, so the worker can use this interpreter. With
    # NOOA_CONFORMANCE_RUNTIME=staged the agent builds and installs NOOA's private runtime instead.
    if os.environ.get("NOOA_CONFORMANCE_RUNTIME") != "staged":
        overrides["runtime_python"] = sys.executable
    # NOOA_CONFORMANCE_ARTIFACTS=<dir> also collects NOOA's own trace of each rollout there. Without it the
    # suite keeps none: the agent's default is a folder under the working directory, which a run from a
    # checkout would leave behind. Session records go with the artifacts, so they are turned off as well.
    if os.environ.get("NOOA_CONFORMANCE_ARTIFACTS"):
        overrides["artifacts_dir"] = os.environ["NOOA_CONFORMANCE_ARTIFACTS"]
    else:
        overrides["artifacts_dir"] = None
        overrides["artifact_sessions"] = False
    # The probes drive NOOA's plain shell agent unless the environment names Atom: the agent server's own
    # default (BenchAgent) is not what these scripted scenarios are written for.
    default_agent = {"harness_overrides": {"agent": "nooa_bench.gym:ShellAgent"}}
    # The agent's config refuses settings it does not know; these two belong to other harnesses.
    merged = OmegaConf.merge(
        default_agent, agent, {"harness_overrides": overrides, "pop_fields": ["model", "concurrency"]}
    )
    return OmegaConf.to_container(merged)


HARNESSES = {
    "simple": HarnessDefinition(
        agent="SimpleAgent",
        builtin=True,
        session_requires_linux=False,
        base_settings=lambda directory, timeout: {
            "harness_overrides": {"max_steps": 6},
            "session": {"harness_overrides": None, "tool_transports": ["direct_http"], "sandbox_backend": None},
            "task_overrides": {
                "responses_create_params": {
                    "model": "conformance-model",
                    "tools": [
                        {
                            "type": "function",
                            "name": "bash",
                            "strict": False,
                            "description": "Run a shell command.",
                            "parameters": {
                                "type": "object",
                                "properties": {"command": {"type": "string"}},
                                "required": ["command"],
                            },
                        }
                    ],
                }
            },
        },
        scenario_settings={
            "context_compaction": lambda scenario: {
                "unsupported_reason": "Simple Agent does not implement compaction."
            }
        },
    ),
    "opencode": HarnessDefinition(
        agent="OpenCodeAgent",
        prepare_runtime=_prepare_opencode,
        npm_version_key="opencode_version",
        npm_version_default="responses_api_agents.opencode_agent.runtime:OPENCODE_VERSION",
        base_settings=lambda directory, timeout: {
            "harness_overrides": {"timeout": timeout, "opencode_config": {"permission": {"bash": "allow"}}},
            "session": {"harness_overrides": {"sandbox_ripgrep_download": True, **_opencode_plugin_settings()}},
            "legacy": {
                "harness_overrides": {
                    "workspace_root": str(directory / "workspace"),
                    # Auxiliary requests would consume the scripted policy replies.
                    "opencode_config": {"agent": {"title": {"disable": True}, "summary": {"disable": True}}},
                }
            },
        },
        scenario_settings={
            "context_compaction": lambda scenario: {
                "probe": ".probes:OpenCodeCompactionProbe",
                "harness_overrides": {"context_window": 32768, "max_output_tokens": 8192},
                "probe_overrides": {
                    "responses": [
                        {"kind": "tool", "input_tokens": 500, "output_tokens": 8},
                        {"kind": "tool", "input_tokens": 27000, "output_tokens": 8},
                        {"kind": "summary", "input_tokens": 500, "output_tokens": 11},
                        *[
                            {"kind": "tool", "input_tokens": 500, "output_tokens": 8}
                            for _ in range(scenario.tool_steps - 2)
                        ],
                        {"kind": "final", "input_tokens": 500, "output_tokens": 8},
                    ]
                },
            }
        },
    ),
    "pi": HarnessDefinition(
        agent="PiAgent",
        npm_version_key="pi_version",
        base_settings=lambda directory, timeout: {
            "harness_overrides": {"timeout": timeout},
            "legacy": {"harness_overrides": {"workspace_root": str(directory / "workspace")}},
        },
        scenario_settings={
            "context_compaction": lambda scenario: {
                "probe": ".probes:PiProbe",
                "harness_overrides": {"context_window": 32768, "max_output_tokens": 8192},
                "probe_overrides": {
                    "tool_output_chars": 20000,
                    "responses": [
                        *[
                            {"kind": "tool", "input_tokens": 500, "output_tokens": 8}
                            for _ in range(scenario.tool_steps)
                        ],
                        {"kind": "context_overflow"},
                        {"kind": "summary", "input_tokens": 500, "output_tokens": 11},
                        {"kind": "final", "input_tokens": 100, "output_tokens": 8},
                    ],
                },
            }
        },
    ),
    "codex": HarnessDefinition(
        agent="CodexAgent",
        npm_version_key="codex_version",
        base_settings=lambda directory, timeout: {
            "legacy": {
                "requires_workspace": True,
                "harness_overrides": {
                    "cwd": str(directory / "workspace"),
                    "timeout": timeout,
                    "sandbox_mode": "danger-full-access",
                    "extra_config": {"features": {"shell_snapshot": False}, "web_search": "disabled"},
                },
            }
        },
        scenario_settings={
            "context_compaction": lambda scenario: {
                "harness_overrides": {
                    "model_context_window": 32768,
                    "model_auto_compact_token_limit": 24000,
                    "request_max_retries": 0,
                    "stream_max_retries": 0,
                },
                "probe_overrides": {
                    "responses": [
                        *[
                            {"kind": "tool", "input_tokens": 500, "output_tokens": 8}
                            for _ in range(scenario.tool_steps - 1)
                        ],
                        {"kind": "tool", "input_tokens": 27000, "output_tokens": 8},
                        {"kind": "summary", "input_tokens": 500, "output_tokens": 11},
                        {"kind": "final", "input_tokens": 100, "output_tokens": 8},
                    ]
                },
            }
        },
    ),
    "hermes": HarnessDefinition(
        agent="HermesAgent",
        runtime_info=_hermes_runtime,
        base_settings=lambda directory, timeout: {
            "harness_overrides": {
                "max_turns": 6,
                "enabled_toolsets": ["terminal"],
                "terminal_backend": "local",
                "terminal_timeout": 10,
                "compression_enabled": False,
                "checkpoints_enabled": False,
                "api_key": "conformance",
            }
        },
        scenario_settings={
            "context_compaction": lambda scenario: {
                "harness_overrides": {
                    "compression_enabled": True,
                    # Hermes refuses windows under 64,000 tokens and raises compression_threshold to at least 0.75
                    # below 512,000, so only an absolute trigger fires here. It sits between the 1,000-token
                    # replies and the 27,000-token one.
                    "context_length": 65536,
                    "compression_threshold": 0.5,
                    "compression_threshold_tokens": 26000,
                    "max_turns": scenario.tool_steps + 4,
                },
                "probe_overrides": {
                    "responses": [
                        *[
                            {"kind": "tool", "input_tokens": 1000, "output_tokens": 8}
                            for _ in range(scenario.tool_steps - 1)
                        ],
                        {"kind": "tool", "input_tokens": 27000, "output_tokens": 8},
                        {"kind": "summary", "input_tokens": 500, "output_tokens": 11},
                        {"kind": "final", "input_tokens": 100, "output_tokens": 8},
                    ]
                },
            }
        },
    ),
    "kilocode": HarnessDefinition(
        agent="KiloCodeAgent",
        npm_version_key="kilo_version",
        base_settings=lambda directory, timeout: {},
        scenario_settings={
            "context_compaction": lambda scenario: {
                "harness_overrides": {
                    **{"context_window": 32768, "max_output_tokens": 8192},
                    "kilo_config": {"compaction": {"auto": True}},
                },
                "probe_overrides": {
                    "responses": [
                        *[
                            {"kind": "tool", "input_tokens": 500, "output_tokens": 8}
                            for _ in range(scenario.tool_steps - 1)
                        ],
                        {"kind": "tool", "input_tokens": 27000, "output_tokens": 8},
                        {"kind": "summary", "input_tokens": 500, "output_tokens": 11},
                        {"kind": "final", "input_tokens": 100, "output_tokens": 8},
                    ]
                },
            }
        },
    ),
    "stirrup": HarnessDefinition(
        agent="StirrupAgentWrapper",
        base_settings=lambda directory, timeout: {},
        scenario_settings={
            "context_compaction": lambda scenario: {
                "harness_overrides": {"context_window_tokens": 32768, "agent_max_turns": scenario.tool_steps + 4},
                "probe_overrides": {
                    "responses": [
                        *[
                            {"kind": "tool", "input_tokens": 500, "output_tokens": 8}
                            for _ in range(scenario.tool_steps - 1)
                        ],
                        {"kind": "tool", "input_tokens": 27000, "output_tokens": 8},
                        {"kind": "summary", "input_tokens": 500, "output_tokens": 11},
                        {"kind": "final", "input_tokens": 100, "output_tokens": 8},
                    ]
                },
            }
        },
    ),
    "copilot": HarnessDefinition(
        agent="CopilotAgent",
        base_settings=lambda directory, timeout: {
            "harness_overrides": {"timeout": timeout},
            "legacy": {"harness_overrides": {"workspace_root": str(directory / "workspace")}},
        },
    ),
    "crewai": HarnessDefinition(
        agent="CrewAIAgent",
        prepare_runtime=_prepare_crewai,
        base_settings=lambda directory, timeout: {"harness_overrides": {"timeout": timeout}},
    ),
    "openclaw": HarnessDefinition(
        agent="OpenClawAgent",
        base_settings=lambda directory, timeout: {
            "probe": ".probes:OpenClawProbe",
            "harness_overrides": {"timeout": math.ceil(timeout)},
            "legacy": {"harness_overrides": {"workspace_root": str(directory / "workspace")}},
        },
        scenario_settings={
            "context_compaction": lambda scenario: {
                "harness_overrides": {
                    "context_window": 131072,
                    "max_output_tokens": 8192,
                },
                "probe_overrides": {
                    "context_window": 131072,
                    "command_padding_chars": 12000,
                    "responses": [
                        *[
                            {"kind": "tool", "input_tokens": 500, "output_tokens": 8}
                            for _ in range(scenario.tool_steps)
                        ],
                        {"kind": "context_overflow"},
                        {"kind": "summary", "input_tokens": 500, "output_tokens": 11},
                        {"kind": "final", "input_tokens": 100, "output_tokens": 8},
                    ],
                },
                "runs": {
                    "default": {"harness_overrides": {"compaction_mode": "default"}},
                    "safeguard": {
                        "harness_overrides": {"compaction_mode": "safeguard"},
                        "probe": ".probes:OpenClawSafeguardProbe",
                        "probe_overrides": {
                            "responses": [
                                *[
                                    {"kind": "tool", "input_tokens": 500, "output_tokens": 8}
                                    for _ in range(scenario.tool_steps)
                                ],
                                {"kind": "context_overflow"},
                                {"kind": "summary", "input_tokens": 500, "output_tokens": 11},
                                {"kind": "summary", "input_tokens": 500, "output_tokens": 11},
                                {"kind": "final", "input_tokens": 100, "output_tokens": 8},
                            ],
                        },
                    },
                },
            }
        },
    ),
    "nooa": HarnessDefinition(
        agent="NOOAAgent",
        # NOOA is installed from its Git repository.
        ci_container={
            "image": "python:3.13.14-slim@sha256:9662417aace5ae7b8e2609cce472b72a8958e134ba372808abe9cc1a0c0125e6",
            "options": "--init",
        },
        ci_packages=("git", "curl"),
        runtime_metadata={"execution_mode": "sandboxed"},
        # NOOA_CONFORMANCE_AGENT=atom (or atom_tools) runs Atom instead of the shell agent, with the same adapter.
        base_settings=lambda directory, timeout: _nooa_settings(timeout),
        scenario_settings={
            # NOOA's TokenBudgetSummarizer compacts once a request's reported input passes the budget.
            "context_compaction": lambda scenario: {
                "harness_overrides": {"context_window": 32768, "agent_kwargs": {"summarize_above": 26000}},
                "probe_overrides": {
                    "responses": [
                        *[
                            {"kind": "tool", "input_tokens": 500, "output_tokens": 8}
                            for _ in range(scenario.tool_steps - 1)
                        ],
                        {"kind": "tool", "input_tokens": 27000, "output_tokens": 8},
                        {"kind": "summary", "input_tokens": 500, "output_tokens": 11},
                        {"kind": "final", "input_tokens": 100, "output_tokens": 8},
                    ]
                },
            }
        },
    ),
    "mini_swe": HarnessDefinition(
        agent="MiniSWESessionsAgent",
        config_file="mini_swe_agent_sandboxed.yaml",
        runtime_files={"requirements_sha256": "responses_api_agents/mini_swe_agent/runtime/requirements.txt"},
        base_settings=lambda directory, timeout: {
            "requires_sandbox": True,
            "harness_overrides": {
                "step_limit": 6,
                "step_timeout": 10,
                "sandbox_runner_timeout_seconds": timeout,
            },
            "probe_overrides": {"finish_protocol": "bash_marker"},
        },
        scenario_settings={
            "context_compaction": lambda scenario: {"unsupported_reason": "Mini-SWE does not implement compaction."}
        },
    ),
    "miniswe_sandboxed": HarnessDefinition(
        agent="MiniSWESandboxedAgent",
        base_settings=lambda directory, timeout: {
            "requires_sandbox": True,
            "harness_overrides": {
                "harness": {"step_limit": 6, "step_timeout_sec": 10},
                "agent_timeout_sec": timeout,
                "setup_timeout_sec": timeout,
                "artifacts_dir": str(directory / "native"),
            },
            "probe_overrides": {"finish_protocol": "bash_marker"},
        },
        scenario_settings={
            "context_compaction": lambda scenario: {"unsupported_reason": "Mini-SWE does not implement compaction."}
        },
    ),
    "claude_code": HarnessDefinition(
        agent="ClaudeCodeAgent",
        base_settings=lambda directory, timeout: {
            "harness_overrides": {
                "claude_code_version": "2.1.108",
                "timeout": int(timeout),
                "max_turns": 6,
                "allowed_tools": "Bash",
                "tools": "Bash",
                "session_name": "Conformance check",
                "thinking": "disabled",
            }
        },
        scenario_settings={
            "context_compaction": lambda scenario: {
                "harness_overrides": {
                    "max_turns": scenario.tool_steps + 4,
                    "settings": {
                        "autoCompactWindow": 100000,
                        "autoMemoryEnabled": False,
                        "promptSuggestionEnabled": False,
                        "env": {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096"},
                    },
                },
                "probe_overrides": {
                    "responses": [
                        *[
                            {"kind": "tool", "input_tokens": 500, "output_tokens": 8}
                            for _ in range(scenario.tool_steps - 1)
                        ],
                        {"kind": "tool", "input_tokens": 90000, "output_tokens": 8},
                        {"kind": "summary", "input_tokens": 500, "output_tokens": 11},
                        {"kind": "final", "input_tokens": 100, "output_tokens": 8},
                    ]
                },
            }
        },
    ),
    "terminus_2_sandboxed": HarnessDefinition(
        agent="Terminus2Agent",
        requires_root=True,
        required_commands=("tmux",),
        ci_packages=("tmux",),
        base_settings=lambda directory, timeout: {
            "requires_sandbox": True,
            "requires_tmux": True,
            "probe_overrides": {"final_responses": 2, "tool_protocol": "terminal_json"},
            "inherit_adapter_defaults": True,
            "harness_overrides": {
                "max_turns": 6,
                "enable_summarize": False,
                "llm_request_timeout": int(timeout),
                "sandbox_timeout": timeout,
            },
        },
        scenario_settings={
            "context_compaction": lambda scenario: {
                "harness_overrides": {
                    "max_turns": scenario.tool_steps + 4,
                    "enable_summarize": True,
                    "model_context_limit": 32768,
                    "proactive_summarization_threshold": 8000,
                },
                "probe_overrides": {
                    "responses": [
                        *[
                            {"kind": "tool", "input_tokens": 500, "output_tokens": 8}
                            for _ in range(scenario.tool_steps - 1)
                        ],
                        {"kind": "tool", "input_tokens": 27000, "output_tokens": 8},
                        # Harbor summarizes, asks handoff questions, then answers them.
                        *[{"kind": "summary", "input_tokens": 500, "output_tokens": 11} for _ in range(3)],
                        *[{"kind": "final", "input_tokens": 100, "output_tokens": 8} for _ in range(2)],
                    ]
                },
            }
        },
    ),
}
