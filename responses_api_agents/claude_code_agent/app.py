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

import asyncio
import copy
import json
import logging
import os
import re
import shutil
import tempfile
from asyncio import Semaphore
from collections import Counter
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path, PurePosixPath
from shlex import quote
from time import monotonic, time
from typing import Any, Callable, ClassVar, Optional
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import ConfigDict, Field, PrivateAttr, field_validator

from nemo_gym.agents import (
    AGENT_TIMEOUT_METADATA_KEY,
    HARNESS_RUNNER_FILE,
    HARNESS_RUNNER_SCRIPT,
    AgentCloseSessionResponse,
    AgentOutcome,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionSetupError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    Body,
    SandboxLogsDir,
    SandboxNetworkAccess,
    SandboxSession,
    SimpleResponsesAPIAgent,
    check_sandbox_access_env,
    harness_kill_evidence,
    resolve_agent_timeout,
    restrict_sandbox_network,
    stage_skills,
    stage_task_skills,
)
from nemo_gym.client import apply_rollout_prefix, get_response_json, raise_for_status
from nemo_gym.config import SKILLS_REF_KEY_NAME, ModelServerRef, ResourcesServerRef, get_first_server_config_dict
from nemo_gym.core import (
    AGENT_LIMIT,
    AGENT_TIMEOUT,
    MODEL_CONTEXT_LIMIT,
    MODEL_OUTPUT_LIMIT,
    MODEL_REQUEST_ERROR,
    MODEL_TRANSPORT_ERROR,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseUsage,
    current_model_call_reasoning_effort,
)
from nemo_gym.models import CaptureStore
from nemo_gym.rollouts import (
    await_model_call_capture_quiescence,
    model_call_capture_dirs_from_config,
    read_available_model_call_records,
)
from nemo_gym.sandbox import AsyncSandbox, SandboxExecResult, SandboxSpec, create_provider, resolve_provider_config
from nemo_gym.server_runtime import (
    NEMO_GYM_MCP_METADATA_KEY,
    BaseRunRequest,
    BaseVerifyResponse,
    MCPSSEConnection,
    MCPStdioConnection,
    MCPToolAccess,
    mcp_server_urls,
)
from nemo_gym.trajectory import (
    AgentEpisode,
    AgentObservationBundle,
    ObservationGap,
    SandboxObservation,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.claude_code_agent.observability import (
    ClaudeCodeTranscripts,
    associate_claude_code_compaction_calls,
    captured_claude_code_usage,
    extract_claude_code_observations,
    read_transcripts,
)
from responses_api_agents.claude_code_agent.parsing import (
    OUTPUT_LIMIT_API_ERROR,
    _extract_instruction,
    _invocation_outcome,
    parse_stream_json,
)
from responses_api_agents.claude_code_agent.runtime import install_sandbox_runtime
from responses_api_agents.claude_code_agent.sandbox import (
    ClaudeCodeSandboxSession,
    parse_artifact_observations,
    read_artifact_transcripts,
)
from responses_api_agents.claude_code_agent.setup_claude_code import ensure_claude_code
from responses_api_agents.claude_code_agent.system_dependencies import system_dependencies_command


LOG = logging.getLogger(__name__)
# Environment the agent sets itself; extra_env may not replace it.
_MANAGED_ENV = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS",
        "CLAUDE_CODE_SUBAGENT_MODEL",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
        "CLAUDE_CONFIG_DIR",
    }
)
# Bootstrap with POSIX sh; the runtime installer, the harness runner and the supervisor require Bash.
_BASH_BOOTSTRAP = """if ! command -v bash >/dev/null 2>&1; then
    [ "$(id -u)" = 0 ] || { echo "Claude Code sandbox sessions require bash: preinstall it or use a root image." >&2; exit 1; }
    if command -v apk >/dev/null 2>&1; then
        apk add --no-cache bash || exit 1
    elif command -v apt-get >/dev/null 2>&1; then
        apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends bash || exit 1
    else
        echo "Claude Code sandbox sessions require bash: preinstall it (automatic installation requires apt-get or apk)." >&2
        exit 1
    fi
fi
"""


# A headless run ends when the CLI exits, and the CLI first waits for every background task. A Bash command the model
# moves to the background (`run_in_background`) can therefore hold the run open long after the final answer, up to
# the agent timeout. Keep commands in the foreground, where the Bash tool's own timeout bounds them.
_HEADLESS_RUN_ENV = {"CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1"}
# The phrases with which vLLM names the model's context window in the HTTP 400 for a request that does not fit it.
# They occur in "This model's maximum context length is ...", "Input length (N) exceeds model's maximum context
# length (M)." and "The decoder prompt ... is longer than the maximum model length of M". A request does not fit when
# its prompt and its output budget, the number of output tokens that it asks for, together exceed the window.
_CONTEXT_WINDOW_MARKERS = ("maximum context length", "maximum model length")
# How vLLM states the size of the window and the output budget in one message. The size is W in "maximum context
# length is W tokens". The output budget is C in "(P in the messages, C in the completion)", in "you requested C
# output tokens" and in "'max_tokens' or 'max_completion_tokens' is too large: C".
_CONTEXT_WINDOW_SIZE = re.compile(r"maximum context length is (\d+) tokens")
_OUTPUT_BUDGET = re.compile(r"(\d+) in the completion|requested (\d+) output tokens|is too large: (\d+)")
# In the text of a ``blocking_limit`` event, the error of a failed request for a compaction's summary follows this.
_COMPACTION_FAILED = "automatic compaction failed: "
# The HTTP status from 400 to 599 in Claude Code's three wordings of a failed request: "API Error: " and the status,
# "API Error: Request rejected (429)" and "API Error: Repeated 529 Overloaded errors". A hint such as
# "Please run /login · " can stand before "API Error".
_ERROR_STATUS = re.compile(
    r"API Error: (?:([45]\d\d)\b|Request rejected \(([45]\d\d)\)|Repeated (529) Overloaded errors)"
)
# Claude Code 2.1.312's wordings of a request that got no complete response: "Request timed out" alone when its own
# timeout for the request expired, else after "API Error: " a refused, unreachable or lost connection, a timeout, a
# stream that stalled, stopped, sent nothing, broke off or carried a malformed event, a retry without streaming
# whose response held no message, a failed name lookup or TLS handshake, or a proxy that refused the tunnel.
_NO_RESPONSE = re.compile(
    r"^Request timed out$|API Error: (?:Unable to connect to API|Connection (?:lost|closed before the response "
    r"finished|dropped|refused|to the API was lost)|No response from API|Request timed out|Stream idle timeout"
    r"|Stream ended without receiving any events|The response stalled before a response was produced"
    r"|The response stopped arriving|Server error mid-response|Part of the response never arrived"
    r"|The response stream was malformed|Your computer went to sleep|API returned an empty or malformed response"
    r"|Can't reach the API server|No internet route|Couldn't connect through your proxy)"
)


def _output_budget_exceeds_window(message: str) -> bool:
    """Whether the refusal of vLLM in ``message`` states an output budget above the whole context window.

    No prompt fits such a request, so vLLM refused its output-token parameter. A message that does not state both
    numbers proves nothing about the output budget. Neither does a window that is not written as one whole number,
    such as one with thousands separators.
    """
    window = _CONTEXT_WINDOW_SIZE.search(message)
    budget = _OUTPUT_BUDGET.search(message)
    if window is None or budget is None:
        return False
    return int(budget[budget.lastindex]) > int(window[1])


def _failed_request_outcome(status: int, message: str) -> AgentOutcome:
    """The cause of a model request that failed with the HTTP ``status``, from 400 to 599.

    ``message`` is Claude Code's text for the error, such as ``API Error: 400`` and then the engine's message.
    """
    # vLLM's refusal for the context window differs from a refused parameter only in the engine's message.
    if (
        status == 400
        and any(marker in message for marker in _CONTEXT_WINDOW_MARKERS)
        # An output budget above the whole window is a refused parameter, although the message names the window.
        and not _output_budget_exceeds_window(message)
    ):
        return AgentOutcome(failure_kind=MODEL_CONTEXT_LIMIT)
    return AgentOutcome(failure_kind=MODEL_REQUEST_ERROR, status_code=status)


class ClaudeCodeAgentConfig(BaseResponsesAPIAgentConfig):
    resources_server: Optional[ResourcesServerRef] = None
    # When model_server is set, ANTHROPIC_BASE_URL is resolved from the Gym model
    # server's URL (requires the server to expose POST /v1/messages).
    # When None, anthropic_base_url is used directly.
    model_server: Optional[ModelServerRef] = None
    concurrency: int = 32
    model: str = "claude-sonnet-4-6"
    anthropic_api_key: str = ""  # pragma: allowlist secret
    anthropic_base_url: Optional[str] = None
    max_turns: Optional[int] = 30  # None -> unlimited turns
    timeout: int = 300
    system_prompt: Optional[str] = None
    allowed_tools: Optional[str] = None
    disallowed_tools: Optional[str] = None
    tools: Optional[str] = None
    session_name: Optional[str] = None
    claude_code_version: Optional[str] = None
    thinking: Optional[str] = None
    max_thinking_tokens: Optional[int] = None
    # Whether assistant thinking is folded into message text as ``<think>...</think>``. None keeps the default:
    # folded unless training-token capture is enabled. False emits thinking as separate ``reasoning`` items, so
    # the final message holds only the answer (e.g. for answer-only grading). Capture requires unfolded output.
    fold_thinking: Optional[bool] = None
    # Runtime capability knobs. The default (bare=True, no mcp_config/settings) reproduces the original
    # isolated behavior: Claude Code skips hooks, LSP, plugin sync, attribution, auto-memory, background
    # prefetches, keychain reads, and CLAUDE.md auto-discovery (skills still resolve via /skill-name).
    bare: bool = True
    mcp_config: Optional[str] = None
    settings: str | dict[str, Any] | None = None

    # Used only when an episode does not supply a borrowed SandboxAccess.
    sandbox_provider: str | None = None
    sandbox_config: dict[str, Any] = Field(default_factory=dict)
    network_access: SandboxNetworkAccess = Field(
        default="inherit",
        description=(
            "Egress of a sandbox Claude creates: `model_only` allows only the model endpoint's host, `model_and_tools` "
            "also each MCP grant's host. A borrowed task sandbox keeps its owner's network, so a session that "
            "borrows one rejects any other value than `inherit`."
        ),
    )
    sandbox_executable_path: str | None = None
    sandbox_local_executable_path: str | None = None
    sandbox_executable_sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    sandbox_install_timeout_seconds: float = Field(default=600, gt=0, allow_inf_nan=False)
    session_close_timeout_seconds: float = Field(default=60, gt=0, allow_inf_nan=False)
    # Sandbox sessions: pass the instruction on the CLI's stdin, as Harbor 0.24's claude-code agent pipes
    # it, instead of as an argument. It then never appears on a command line that an agent's
    # `pkill -f <word from its task>` could match.
    instruction_on_stdin: bool = False
    # Sandbox sessions: accept a task workdir of "/" (images without a WORKDIR). The runtime and session
    # files then sit under /tmp inside it, as a harness's own files do there.
    allow_root_workdir: bool = False
    # Sandbox sessions: run Harbor 0.24's system-dependency step for its claude-code agent (curl, bash,
    # nodejs, npm and procps, installed when missing) before installing Claude Code. As in Harbor, a failed
    # install (a nonzero package-manager exit) fails session setup, so the episode is retried, never graded.
    harbor_system_dependencies: bool = False
    system_dependencies_timeout_seconds: float = Field(default=1800, gt=0, allow_inf_nan=False)
    # Claude Code's --effort (low, medium, high, xhigh or max), as Harbor passes its reasoning effort.
    reasoning_effort: Optional[str] = None
    # The per-call output cap, as CLAUDE_CODE_MAX_OUTPUT_TOKENS; None keeps the CLI's own default.
    max_output_tokens: Optional[int] = Field(default=None, gt=0)
    # Further Claude Code client environment, e.g. {API_TIMEOUT_MS: "3600000"}. The variables the agent
    # sets itself (endpoint, credentials, model, CLAUDE_CONFIG_DIR, the output cap) are rejected.
    extra_env: dict[str, str] = Field(default_factory=dict)
    # Sandbox sessions: copy Claude Code's transcripts (CLAUDE_CONFIG_DIR/projects, one JSONL file for each session
    # and for each subagent, with per-call token counts and timestamps) into <sandbox_logs_dir>/sessions/projects
    # after Claude Code stops, before the session directory is removed. Point it at a directory the resources
    # server collects, such as /logs/agent for Harbor-format tasks. The sandbox image must provide timeout(1),
    # which ends the copy at its limit.
    sandbox_logs_dir: SandboxLogsDir | None = None

    @field_validator("extra_env", mode="before")
    @classmethod
    def _stringify_numbers(cls, value: Any) -> Any:
        # YAML and Hydra overrides turn API_TIMEOUT_MS=3600000 into an int.
        if isinstance(value, Mapping):
            return {
                key: str(item) if isinstance(item, int) and not isinstance(item, bool) else item
                for key, item in value.items()
            }
        return value

    @field_validator("extra_env")
    @classmethod
    def _reject_managed_env(cls, value: dict[str, str]) -> dict[str, str]:
        managed = sorted(_MANAGED_ENV & value.keys())
        if managed:
            raise ValueError(f"extra_env cannot set {', '.join(managed)}; use the agent's own settings")
        return value


class ClaudeCodeAgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class ClaudeCodeAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    turns_used: int = 0
    finished_naturally: bool = False
    ng_agent_observations: Optional[AgentObservationBundle] = Field(
        default=None, exclude_if=lambda value: value is None
    )


class ClaudeCodeAgent(SimpleResponsesAPIAgent):
    def classify_outcome(self, native_result: Mapping[str, Any]) -> AgentOutcome:
        """Read what ended the turn from Claude Code 2.1.312's ``result`` event.

        ``api_error_status`` is the HTTP status of the failed model request that ended it. The text of an event with
        the terminal reason ``blocking_limit`` can state the status of a failed request for a compaction's summary
        instead, or that this request got no complete response. A turn that ended on a limit names the limit: the agent's
        own deadline (``timed_out``, which the caller adds, since a run stopped at its deadline writes no ``result``
        event), the turn cap, the per-call output cap, or the model's context window. Any other ending stays unknown.
        """
        if native_result.get("timed_out"):
            return AgentOutcome(failure_kind=AGENT_TIMEOUT)
        if native_result.get("subtype") == "error_max_turns":
            return AgentOutcome(failure_kind=AGENT_LIMIT)
        status = native_result.get("api_error_status")
        # Claude Code names a context overflow itself.
        if native_result.get("terminal_reason") == "prompt_too_long":
            return AgentOutcome(failure_kind=MODEL_CONTEXT_LIMIT)
        message = native_result.get("error_message", "")
        if type(status) is int and 400 <= status <= 599:
            return _failed_request_outcome(status, message)
        # A turn at the per-call output cap has no status, although its requests got responses, and ``api_error``
        # names it.
        if native_result.get("api_error") == OUTPUT_LIMIT_API_ERROR:
            return AgentOutcome(failure_kind=MODEL_OUTPUT_LIMIT)
        # Claude Code ended the turn itself at its own count of the conversation's tokens. When its request for the
        # summary of a compaction failed, the text goes on with that request's error.
        if native_result.get("terminal_reason") == "blocking_limit":
            error = message.partition(_COMPACTION_FAILED)[2]
            error_status = _ERROR_STATUS.search(error)
            if error_status is not None:
                return _failed_request_outcome(int(error_status[error_status.lastindex]), error)
            # The request for the summary got no complete response, as when a turn ends for an API error without a
            # status.
            if _NO_RESPONSE.search(error):
                return AgentOutcome(failure_kind=MODEL_TRANSPORT_ERROR)
            return AgentOutcome(failure_kind=MODEL_CONTEXT_LIMIT)
        # Claude Code ended the turn itself because the context had filled again soon after each of several
        # compactions. The event states no failed request's status.
        if native_result.get("terminal_reason") == "rapid_refill_breaker":
            return AgentOutcome(failure_kind=MODEL_CONTEXT_LIMIT)
        # A request without an HTTP response, such as a refused connection, has no status either.
        if native_result.get("terminal_reason") == "api_error":
            return AgentOutcome(failure_kind=MODEL_TRANSPORT_ERROR)
        return AgentOutcome(failure_kind="unknown")

    config: ClaudeCodeAgentConfig
    # Sandbox sessions run the CLI inside the sandbox, which calls the model server from there.
    calls_model_from_sandbox: ClassVar[bool] = True
    supports_row_reasoning_effort: ClassVar[bool] = True
    sem: Semaphore = None
    _local_setup_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _static_mcp_config: Optional[dict[str, Any]] = PrivateAttr(default=None)
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def model_post_init(self, __context: Any) -> None:
        self.sem = Semaphore(self.config.concurrency)

    def supports_task_skills(self) -> bool:
        """A sandbox session copies the task's ``skills_dir`` into ``<CLAUDE_CONFIG_DIR>/skills`` at seed."""
        return True

    async def _ensure_local_runtime(self) -> None:
        if self._local_setup_task is None:
            self._local_setup_task = asyncio.create_task(
                asyncio.to_thread(ensure_claude_code, self.config.claude_code_version)
            )
            self._local_setup_task.add_done_callback(self._clear_failed_local_setup)
        task = self._local_setup_task
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception:
            if self._local_setup_task is task:
                self._local_setup_task = None
            raise

    def _clear_failed_local_setup(self, task: asyncio.Task[None]) -> None:
        if (task.cancelled() or task.exception() is not None) and self._local_setup_task is task:
            self._local_setup_task = None

    def _missing_direct_api_key(self) -> Optional[str]:
        """Return why a direct Anthropic API call cannot authenticate, or None when it can.

        With no Gym model server and no anthropic_base_url the CLI calls Anthropic's own API, which
        needs a key. Refuse up front so a missing key is a config error, not a run scored as zero.
        """
        if self.config.model_server or self.config.anthropic_base_url or self.config.anthropic_api_key:
            return None
        return (
            "Claude calls the Anthropic API directly when neither model_server nor anthropic_base_url is set; "
            "set anthropic_api_key (for example ++anthropic_api_key=...) or configure model_server"
        )

    def _resolve_base_url(self) -> str:
        if self.config.model_server:
            cfg = get_first_server_config_dict(
                self.server_client.global_config_dict,
                self.config.model_server.name,
            )
            return self.server_client._build_server_base_url(cfg)
        return self.config.anthropic_base_url or ""

    def _resolve_call_base_url(self, rollout_id: Optional[str]) -> str:
        """Return the CLI model-call URL with its rollout prefix.

        Apply the prefix only for a configured Gym model server.
        A real Anthropic endpoint has no prefix-stripping middleware.
        """
        base_url = self._resolve_base_url()
        if base_url and self.config.model_server:
            base_url = apply_rollout_prefix(
                base_url,
                rollout_id,
                token_capture=self._token_id_capture_enabled(),
            )
        return base_url

    def _fold_thinking(self) -> bool:
        """Fold thinking into message text unless capture is on or the config turns folding off."""
        capture = self._token_id_capture_enabled()
        if self.config.fold_thinking is None:
            return not capture
        if self.config.fold_thinking and capture:
            raise ValueError("fold_thinking=True is incompatible with training-token capture")
        return self.config.fold_thinking

    def _build_settings(self) -> dict[str, Any]:
        """Settings written into the run's CLAUDE_CONFIG_DIR.

        The base settings disable telemetry/attribution. ``config.settings`` accepts a JSON file
        path or an inline mapping: top-level keys override, and the ``env`` block
        is shallow-merged so the telemetry defaults are preserved unless explicitly overridden.
        """
        settings: dict[str, Any] = {
            "env": {
                "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
                "CLAUDE_CODE_ENABLE_TELEMETRY": "0",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            }
        }
        if self.config.settings:
            user_settings = self.config.settings
            if isinstance(user_settings, str):
                user_settings = json.loads(Path(user_settings).expanduser().read_text())
            user_env = user_settings.get("env") or {}
            settings = {**settings, **user_settings, "env": {**settings["env"], **user_env}}
        return settings

    def _setup_config_dir(self, skills_path: Optional[str] = None) -> Path:
        """Create a per-run CLAUDE_CONFIG_DIR and stage settings (and optionally skills) into it.

        The directory lives for the duration of a single ``_run_claude_code`` call. When
        ``skills_path`` is provided, the directory of skills is copied into ``<dir>/skills/`` so
        Claude Code's native discovery can pick them up. Each request gets its own ephemeral copy,
        so concurrent requests with different skills do not contaminate one another. The caller is
        responsible for removing the directory on success; if setup fails partway (e.g. a bad
        ``skills_path``), this method cleans up the partially-created dir before re-raising so it
        does not leak (the caller never receives the path in that case).
        """
        claude_config_dir = Path.home() / ".claude_code_agent" / uuid4().hex
        claude_config_dir.mkdir(parents=True)
        try:
            (claude_config_dir / "settings.json").write_text(json.dumps(self._build_settings()))
            if skills_path:
                stage_skills(skills_path, claude_config_dir / "skills")
        except Exception:
            shutil.rmtree(claude_config_dir, ignore_errors=True)
            raise
        return claude_config_dir

    def _build_command(
        self,
        model: str,
        instruction: Optional[str],
        system_prompt: Optional[str] = None,
        mcp_config: Optional[str] = None,
        skills_active: bool = False,
    ) -> list[str]:
        """Construct the ``claude`` CLI argv from config.

        ``--bare`` is only passed when ``config.bare`` is True; it skips hooks, LSP, plugin sync,
        attribution, auto-memory, background prefetches, keychain reads, and CLAUDE.md auto-discovery
        (skills still resolve via /skill-name). Explicit capabilities like ``--mcp-config`` are passed
        regardless of ``--bare`` since they are not auto-discovered.

        When ``skills_active`` is True (skills were staged into CLAUDE_CONFIG_DIR for this request),
        ``--bare`` is forced off so Claude Code's native filesystem discovery picks the skills up.
        """
        cmd = [
            "claude",
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--dangerously-skip-permissions",
        ]
        if self.config.bare and skills_active:
            LOG.warning(
                "skills are active for this request; ignoring bare=True so Claude Code can discover them. "
                "Note this re-enables ALL native auto-discovery, not just skills (hooks, plugins, MCP servers, "
                "memory, and CLAUDE.md), so the runtime broadens versus a bare baseline."
            )
        if self.config.bare and not skills_active:
            cmd.append("--bare")
        cmd += ["--model", model]
        row_effort = current_model_call_reasoning_effort()
        effort = row_effort or self.config.reasoning_effort
        if effort and row_effort != "none":
            cmd += ["--effort", effort]
        effective_mcp_config = mcp_config if mcp_config is not None else self.config.mcp_config
        if effective_mcp_config:
            cmd += ["--mcp-config", effective_mcp_config]
        if system_prompt:
            cmd += ["--append-system-prompt", system_prompt]
        if self.config.allowed_tools:
            cmd += ["--allowedTools", self.config.allowed_tools]
        if self.config.disallowed_tools:
            cmd += ["--disallowedTools", self.config.disallowed_tools]
        if self.config.tools is not None:
            cmd += ["--tools", self.config.tools]
        if self.config.session_name:
            cmd += ["--name", self.config.session_name]
        if row_effort == "none":
            cmd += ["--thinking", "disabled"]
        elif self.config.thinking and not (row_effort and self.config.thinking == "disabled"):
            cmd += ["--thinking", self.config.thinking]
        if row_effort != "none" and self.config.max_thinking_tokens is not None:
            cmd += ["--max-thinking-tokens", str(self.config.max_thinking_tokens)]
        if self.config.max_turns is not None:
            cmd += ["--max-turns", str(self.config.max_turns)]
        # Without an instruction argument, `claude -p` reads the instruction from stdin.
        if instruction is not None:
            cmd += ["--", instruction]
        return cmd

    def _client_env(self) -> dict[str, str]:
        """Client settings shared by local and sandbox launches: extra_env and the output cap."""
        env = dict(self.config.extra_env)
        if self.config.max_output_tokens is not None:
            env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(self.config.max_output_tokens)
        return env

    async def _run_claude_code(
        self,
        instruction: str,
        system_prompt: Optional[str] = None,
        mcp_config: Optional[str] = None,
        skills_path: Optional[str] = None,
        rollout_id: Optional[str] = None,
        observation_collector: Optional[Callable[[ClaudeCodeTranscripts, dict[str, Any]], None]] = None,
    ) -> tuple[list[Any], str, dict[str, Any]]:
        """Run Claude Code and return parsed output, model name, and run metadata.

        When ``rollout_id`` is set and a model server is configured, the per-rollout capture prefix is
        applied to ANTHROPIC_BASE_URL so the CLI's streaming /v1/messages calls correlate to this rollout.
        """
        await self._ensure_local_runtime()
        base_url = self._resolve_call_base_url(rollout_id)
        # Keep full model name for local/custom endpoints; strip provider prefix for real Anthropic API.
        model = self.config.model if base_url else self.config.model.split("/")[-1]
        api_key = self.config.anthropic_api_key

        claude_config_dir = None
        # Read once the CLI has ended, for its token usage and its observations.
        transcripts: Optional[ClaudeCodeTranscripts] = None
        run_metadata: dict[str, Any] = {"status": "unknown"}
        try:
            # Inside the try so a bad skills.path (raising in stage_skills) still cleans up the
            # partially-created config dir in the finally rather than leaking it per failing request.
            claude_config_dir = self._setup_config_dir(skills_path=skills_path)
            env = {
                **os.environ,
                "ANTHROPIC_API_KEY": api_key,  # pragma: allowlist secret
                "ANTHROPIC_MODEL": model,
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
                "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
                "CLAUDE_CODE_SUBAGENT_MODEL": model,
                "IS_SANDBOX": "1",
                **self._client_env(),
                "CLAUDE_CONFIG_DIR": str(claude_config_dir),
                **_HEADLESS_RUN_ENV,
            }
            if base_url:
                env["ANTHROPIC_BASE_URL"] = base_url
                env["ANTHROPIC_AUTH_TOKEN"] = api_key or "local"

            cmd = self._build_command(
                model,
                instruction,
                system_prompt=system_prompt,
                mcp_config=mcp_config,
                skills_active=bool(skills_path),
            )

            process_started_at = monotonic()
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            communication = asyncio.create_task(proc.communicate())
            try:
                stdout, stderr = await asyncio.wait_for(
                    asyncio.shield(communication),
                    timeout=self.config.timeout,
                )
            except asyncio.TimeoutError:
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        proc.kill()
                stdout, _ = await communication
                LOG.warning("claude-code timed out after %ds", self.config.timeout)
                transcripts = await asyncio.to_thread(read_transcripts, claude_config_dir)
                # Keep the actual partial work so capture can corroborate the terminal call.
                output_items, run_metadata = parse_stream_json(
                    stdout.decode(errors="replace"),
                    fold_thinking=self._fold_thinking(),
                    transcript_records=transcripts.usage_records,
                )
                run_metadata.update(
                    status="incomplete",
                    error_type="timeout",
                    duration_ms=(monotonic() - process_started_at) * 1000,
                )
                return output_items, model, run_metadata
            except asyncio.CancelledError:
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        proc.kill()
                await asyncio.gather(communication, return_exceptions=True)
                raise

            if proc.returncode not in (0, None):
                LOG.warning("claude-code exited %d: %s", proc.returncode, stderr.decode(errors="replace")[:500])

            stdout_text = stdout.decode(errors="replace")
            LOG.debug("claude-code stdout (%d chars): %s", len(stdout), stdout_text[:2000])
            transcripts = await asyncio.to_thread(read_transcripts, claude_config_dir)
            output_items, run_metadata = parse_stream_json(
                stdout_text,
                fold_thinking=self._fold_thinking(),
                transcript_records=transcripts.usage_records,
            )
            run_metadata.setdefault("duration_ms", (monotonic() - process_started_at) * 1000)
            status, error_type = _invocation_outcome(run_metadata, proc.returncode)
            run_metadata["status"] = status
            if error_type is not None:
                run_metadata["error_type"] = error_type
            return output_items, model, run_metadata
        finally:
            if claude_config_dir is not None:
                try:
                    if observation_collector is not None:
                        if transcripts is None:
                            transcripts = await asyncio.to_thread(read_transcripts, claude_config_dir)
                        await asyncio.to_thread(observation_collector, transcripts, run_metadata)
                except Exception:
                    LOG.exception("failed to collect Claude Code observations")
                finally:
                    shutil.rmtree(claude_config_dir, ignore_errors=True)

    def _resources_server_base_url(self) -> str:
        cfg = get_first_server_config_dict(
            self.server_client.global_config_dict,
            self.config.resources_server.name,
        )
        return self.server_client._build_server_base_url(cfg)

    def _load_static_mcp_config(self) -> dict[str, Any]:
        if not self.config.mcp_config:
            return {"mcpServers": {}}

        config_path = Path(self.config.mcp_config).expanduser()
        config = json.loads(config_path.read_text())
        if not isinstance(config, dict):
            raise ValueError(f"Claude Code mcp_config must be a JSON object: {config_path}")
        mcp_servers = config.setdefault("mcpServers", {})
        if not isinstance(mcp_servers, dict):
            raise ValueError(f"Claude Code mcp_config has non-object mcpServers: {config_path}")
        return config

    def _get_static_mcp_config(self) -> dict[str, Any]:
        # The static mcp_config is immutable, so read it from disk at most once and reuse the cached
        # copy for every rollout instead of re-reading the file each time.
        if self._static_mcp_config is None:
            self._static_mcp_config = self._load_static_mcp_config()
        return self._static_mcp_config

    def _write_rollout_mcp_config(self, seed_response_json: dict[str, Any], output_dir: Path) -> Optional[str]:
        metadata = seed_response_json.get(NEMO_GYM_MCP_METADATA_KEY)
        if not isinstance(metadata, dict):
            return None

        server_name = metadata.get("server_name") or self.config.resources_server.name
        url_path = str(metadata.get("url_path") or "/mcp")
        url = f"{self._resources_server_base_url().rstrip('/')}/{url_path.lstrip('/')}"

        entry: dict[str, Any] = {
            "type": metadata.get("transport") or "http",
            "url": url,
        }
        headers = metadata.get("headers")
        if isinstance(headers, dict) and headers:
            entry["headers"] = {str(key): str(value) for key, value in headers.items()}
        else:
            LOG.warning(
                "MCP seed metadata for %r has no headers; the tool endpoint will be called without a "
                "session token and will reject the calls.",
                server_name,
            )

        # Start from a copy of the (cached) static config and add the per-rollout Gym entry. If a static
        # mcp_config server already uses this name, the per-rollout Gym entry takes precedence over it.
        config = copy.deepcopy(self._get_static_mcp_config())
        config.setdefault("mcpServers", {})[str(server_name)] = entry

        output_dir.mkdir(parents=True, exist_ok=True)
        config_path = output_dir / "gym_mcp_config.json"
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True))
        return str(config_path)

    async def _create_response(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
        mcp_config: Optional[str] = None,
        skills_path: Optional[str] = None,
        rollout_id: Optional[str] = None,
        observation_collector: Optional[Callable[[ClaudeCodeTranscripts, dict[str, Any]], None]] = None,
    ) -> NeMoGymResponse:
        body = body.model_copy(deep=True)
        if isinstance(body.input, str):
            body.input = [NeMoGymEasyInputMessage(role="user", content=body.input)]

        user_message, system_prompt = self._conversation_input(body)

        output_items, model_name, run_metadata = await self._run_claude_code(
            user_message,
            system_prompt=system_prompt,
            mcp_config=mcp_config,
            skills_path=skills_path,
            rollout_id=rollout_id,
            observation_collector=observation_collector,
        )

        return self._response_from_output(body, output_items, model_name, run_metadata)

    def _conversation_input(self, body: NeMoGymResponseCreateParamsNonStreaming) -> tuple[str, str | None]:
        """Use the established local last-user/leading-system prompt contract in both modes."""
        items = (
            [NeMoGymEasyInputMessage(role="user", content=body.input)] if isinstance(body.input, str) else body.input
        )
        prompt, input_system = _extract_instruction(items)
        system = "\n\n".join(part for part in (self.config.system_prompt, input_system) if part) or None
        return prompt, system

    def _configured_skills_path(self) -> str | None:
        skills = getattr(self.server_client, "global_config_dict", {}).get("skills")
        return skills.get("path") if isinstance(skills, Mapping) else None

    def _response_from_output(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
        output_items: list[Any],
        model_name: str,
        run_metadata: dict[str, Any],
        *,
        status: str | None = None,
        error: dict[str, str] | None = None,
        metadata: dict[str, str] | None = None,
        incomplete_details: dict[str, str] | None = None,
    ) -> NeMoGymResponse:
        if not any(
            getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant"
            for item in output_items
        ):
            LOG.warning("claude-code produced no assistant message; padding empty output")
            output_items.append(
                NeMoGymResponseOutputMessage(
                    id=f"msg_{uuid4().hex}",
                    content=[NeMoGymResponseOutputText(text="", annotations=[])],
                    role="assistant",
                    status="completed",
                    type="message",
                )
            )

        input_tokens = run_metadata.get("input_tokens", 0)
        # None when no cache count was reported; Anthropic reports no separate reasoning-token count.
        cached_tokens = run_metadata.get("cached_tokens")
        output_tokens = run_metadata.get("output_tokens", 0)

        # Under capture, name the response by the last served id so terminal attribution can match it directly.
        terminal_response_id = run_metadata.get("terminal_response_id")
        response_id = (
            terminal_response_id
            if self._token_id_capture_enabled() and isinstance(terminal_response_id, str) and terminal_response_id
            else f"resp_{uuid4().hex}"
        )
        return NeMoGymResponse(
            **({"status": status} if status is not None else {}),
            error=error,
            metadata=metadata,
            incomplete_details=incomplete_details,
            id=response_id,
            created_at=int(time()),
            model=model_name,
            object="response",
            output=output_items,
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=body.parallel_tool_calls,
            usage=NeMoGymResponseUsage(
                input_tokens=input_tokens,
                input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=cached_tokens),
                output_tokens=output_tokens,
                output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=None),
                total_tokens=input_tokens + output_tokens,
            ),
        )

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> ClaudeCodeSandboxSession:
        """Install/reuse the harness runtime before the first activation."""
        tool_accesses = self.effective_tool_accesses(body)
        unsupported = sorted(
            access.name for access in tool_accesses if access.required and not isinstance(access, MCPToolAccess)
        )
        if unsupported:
            raise AgentSeedRejectedError(
                "Claude Code in the sandbox supports only MCP tool grants; required grants it cannot use: "
                + ", ".join(unsupported)
            )
        mcp_grants = [access for access in tool_accesses if isinstance(access, MCPToolAccess)]
        colliding = self._colliding_mcp_server_names(mcp_grants)
        if colliding:
            raise AgentSeedRejectedError(
                "MCP tool grants collide with another grant or an mcp_config server in Claude Code's tool names "
                "(mcp__<server>__<tool>, where characters other than letters, digits, '_' and '-' become '_'): "
                + ", ".join(colliding)
            )
        if missing_key := self._missing_direct_api_key():
            raise AgentSeedRejectedError(missing_key)
        version = self.config.claude_code_version
        if not version or not re.fullmatch(r"\d+\.\d+\.\d+", version):
            raise HTTPException(422, "Claude sandbox execution requires an exact claude_code_version")
        if self.config.sandbox_executable_path and self.config.sandbox_local_executable_path:
            raise HTTPException(422, "Choose either sandbox_executable_path or sandbox_local_executable_path")
        if (
            self.config.sandbox_executable_path or self.config.sandbox_local_executable_path
        ) and not self.config.sandbox_executable_sha256:
            raise HTTPException(422, "A supplied Claude binary requires sandbox_executable_sha256")
        access = body.sandbox_access
        owns_sandbox = access is None
        if not owns_sandbox and self.config.network_access != "inherit":
            raise AgentSeedRejectedError(
                "Claude network_access applies only to a sandbox it creates, not a borrowed one"
            )
        # ANTHROPIC_ and CLAUDE_CODE_ begin the names of Claude Code's own settings, among them the model endpoint and
        # the credentials.
        check_sandbox_access_env(access, harness="Claude Code", reserved_prefixes=("ANTHROPIC_", "CLAUDE_CODE_"))
        if owns_sandbox and not self.config.sandbox_provider:
            raise HTTPException(422, "Claude requires sandbox_access or a configured sandbox_provider")
        spec = SandboxSpec(**{"workdir": "/app", **self.config.sandbox_config}) if owns_sandbox else None
        workdir = access.workdir if access else spec.workdir
        path = PurePosixPath(workdir or "")
        root_workdir = self.config.allow_root_workdir and path == PurePosixPath("/")
        if (
            not path.is_absolute()
            or ".." in path.parts
            or "\x00" in workdir
            or (path in (PurePosixPath("/"), PurePosixPath("/tmp")) and not root_workdir)
            or str(path).startswith(("/tmp/nemo-gym-claude-sessions", "/tmp/nemo-gym-claude-runtime-"))
        ):
            raise HTTPException(
                422, "Claude sandbox workdir must be absolute and separate from runtime/session storage"
            )
        if self.config.timeout <= 0:
            raise HTTPException(422, "Claude sandbox execution timeout must be positive")
        provider_ref = access.connection.provider_config_ref if access else self.config.sandbox_provider
        provider = create_provider(resolve_provider_config(provider_ref, self.server_client.global_config_dict))
        if owns_sandbox:
            try:
                spec = restrict_sandbox_network(
                    spec,
                    network_access=self.config.network_access,
                    provider=provider,
                    # With neither a Gym model server nor anthropic_base_url, the CLI calls Anthropic's own API.
                    # Only the allowlist needs that host; activation still leaves ANTHROPIC_BASE_URL unset.
                    model_base_url=self._resolve_base_url() or "https://api.anthropic.com",
                    # A stdio server runs in the sandbox beside the CLI, so it needs no host.
                    tool_urls=mcp_server_urls(mcp_grants),
                    # model_only blocks these hosts, so a required grant is refused before the sandbox exists.
                    required_tool_urls=mcp_server_urls(access for access in mcp_grants if access.required),
                )
            except BaseException:
                await provider.aclose()
                raise
            sandbox = AsyncSandbox(provider)
        else:
            try:
                sandbox = await AsyncSandbox.connect(access.connection.descriptor, provider=provider)
            except BaseException:
                await provider.aclose()
                raise
        directory = f"/tmp/nemo-gym-claude-sessions/{uuid4().hex}"
        runtime = f"/tmp/nemo-gym-claude-runtime-{version}"
        state = ClaudeCodeSandboxSession(
            request=body,
            runtime=runtime,
            session=SandboxSession(
                sandbox=sandbox,
                session_dir=directory,
                workdir=workdir,
                harness="Claude Code",
                owns_sandbox=owns_sandbox,
            ),
            logs_dir=self.config.sandbox_logs_dir,
        )
        try:
            dependencies = self.config.harbor_system_dependencies
            setup_limit = self.config.sandbox_install_timeout_seconds + (
                self.config.system_dependencies_timeout_seconds if dependencies else 0
            )
            async with asyncio.timeout(setup_limit):
                if owns_sandbox:
                    await sandbox.start(spec)
                    result = await sandbox.exec(f"mkdir -p -- {quote(workdir)}", cwd="/", timeout_s=30)
                    self._check_sandbox_setup(result)
                if dependencies:
                    # Before anything else, as Harbor's install() runs it before installing Claude Code.
                    await self._run_system_dependencies(sandbox)
                result = await sandbox.exec(
                    _BASH_BOOTSTRAP + f"test -d {quote(workdir)} && umask 077 && mkdir -p {quote(directory)}/config",
                    cwd="/",
                    timeout_s=self.config.sandbox_install_timeout_seconds,
                )
                self._check_sandbox_setup(result)
                if not owns_sandbox:
                    # A task sandbox seeded by an Environment Server names the task's skills in task.json. Claude Code
                    # discovers skills in its config folder, which the activation runs with --bare off.
                    state.task_skills = await stage_task_skills(sandbox, f"{directory}/config/skills")
                await sandbox.upload(HARNESS_RUNNER_SCRIPT, f"{directory}/{HARNESS_RUNNER_FILE}")
                installer = "install_claude_runtime.sh"
                await sandbox.upload(Path(__file__).with_name(installer), f"{directory}/{installer}")
                await install_sandbox_runtime(
                    sandbox,
                    version=version,
                    directory=directory,
                    runtime=runtime,
                    timeout=self.config.sandbox_install_timeout_seconds,
                    source=self.config.sandbox_executable_path,
                    local_source=self.config.sandbox_local_executable_path,
                    expected=self.config.sandbox_executable_sha256,
                )
            state.sandbox_id = sandbox.sandbox_id
            return state
        except BaseException as error:
            try:
                await state.close(self.config.session_close_timeout_seconds)
            except BaseException:
                raise AgentSessionSetupError(state, error=error) from error
            raise

    async def _run_system_dependencies(self, sandbox: AsyncSandbox) -> str:
        """Harbor's ensure_system_dependencies for Claude Code, as the sandbox's default user (root for
        Terminal-Bench task sandboxes). Harbor errors the trial when the install fails; here a failed install
        fails session setup, so the task never runs without the tools Harbor guarantees."""
        started = monotonic()
        result = await sandbox.exec(
            system_dependencies_command(), timeout_s=self.config.system_dependencies_timeout_seconds
        )
        log = (result.stdout or "") + (result.stderr or "")
        if result.return_code != 0 or result.error_type:
            raise RuntimeError(
                f"Harbor's system dependency step failed (exit={result.return_code}, error={result.error_type}) "
                f"after {monotonic() - started:.0f}s: {log[-16000:]}"
            )
        return log

    def _colliding_mcp_server_names(self, mcp_grants: list[MCPToolAccess]) -> list[str]:
        """The grants whose tools would share their names with another grant's or a static ``mcp_config`` server's.

        Claude Code names a server's tools ``mcp__<server>__<tool>``, after replacing each character other than a
        letter, digit, ``_`` or ``-`` in the server name with ``_``.
        """
        if not mcp_grants:
            return []
        names = [*self._get_static_mcp_config()["mcpServers"], *(access.name for access in mcp_grants)]
        servers = Counter(re.sub(r"[^A-Za-z0-9_-]", "_", name) for name in names)
        return sorted(access.name for access in mcp_grants if servers[re.sub(r"[^A-Za-z0-9_-]", "_", access.name)] > 1)

    @staticmethod
    def _check_sandbox_setup(result: SandboxExecResult) -> None:
        if result.return_code != 0 or result.error_type:
            details = "\n".join(part for part in (result.stderr, result.stdout) if part)
            raise RuntimeError(
                f"Claude sandbox setup failed (exit={result.return_code}, error={result.error_type}): {details[-16000:]}"
            )

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        """Confirm cleanup and return a bundle even when no activation ran."""
        assert isinstance(state, ClaudeCodeSandboxSession)
        await state.close(self.config.session_close_timeout_seconds)
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            cleanup_confirmed=state.session.cleanup_confirmed,
            agent_observations=state.observations
            or AgentObservationBundle(
                source="claude_code",
                gaps=[ObservationGap(code="agent_activation_interrupted")],
            ),
        )

    def _validate_sandbox_request(self, body: NeMoGymResponseCreateParamsNonStreaming) -> None:
        supported = {"input", "model"}
        for name, field in type(body).model_fields.items():
            value = getattr(body, name)
            if name in supported or (name in {"stream", "background"} and value is False):
                continue
            if name == "metadata" and value is not None and set(value) <= {AGENT_TIMEOUT_METADATA_KEY}:
                continue
            if value != field.get_default(call_default_factory=True):
                raise HTTPException(422, f"Claude sandbox execution does not support request field {name}")
        models = {None, "", self.config.model}
        if self.config.model_server:
            models.add(self.config.model_server.name)
        if body.model not in models or body.model_extra:
            raise HTTPException(422, "Claude sandbox model is selected by agent/model-server configuration")
        if not isinstance(body.input, str):
            roles = [getattr(item, "role", None) for item in body.input]
            if roles not in (["user"], ["system", "user"]):
                raise HTTPException(
                    422, "Claude sandbox execution accepts one user message with an optional leading system message"
                )
            for item in body.input:
                if not isinstance(item.content, str) and any(
                    (part.get("type") if isinstance(part, dict) else part.type) != "input_text"
                    for part in item.content
                ):
                    raise HTTPException(422, "Claude sandbox input requires text messages")

    async def _sandbox_response(
        self,
        state: ClaudeCodeSandboxSession,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        prompt: str,
        system: str | None,
    ) -> NeMoGymResponse:
        directory = state.session.session_dir
        base_url = self._resolve_call_base_url(state.request.episode_id.capture_key)
        model = self.config.model if base_url else self.config.model.split("/")[-1]
        env = {
            "CLAUDE_CONFIG_DIR": directory + "/config",
            "IS_SANDBOX": "1",
            "ANTHROPIC_API_KEY": "gym" if self.config.model_server else self.config.anthropic_api_key or "EMPTY",
            "ANTHROPIC_MODEL": model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
            "CLAUDE_CODE_SUBAGENT_MODEL": model,
            "DISABLE_AUTOUPDATER": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            **_HEADLESS_RUN_ENV,
        }
        if base_url:
            env.update(
                ANTHROPIC_BASE_URL=base_url,
                ANTHROPIC_AUTH_TOKEN="gym" if self.config.model_server else self.config.anthropic_api_key or "local",
            )
        env.update(self._client_env())
        mcp_grants = [
            access for access in self.effective_tool_accesses(state.request) if isinstance(access, MCPToolAccess)
        ]
        timeout = resolve_agent_timeout(body.metadata, ceiling=self.config.timeout)
        artifacts = None
        failure = None
        try:
            # Close can fence the staging phase just as it fences the execution phase.
            async with self.sem:
                mcp_config = self._session_mcp_config(mcp_grants)
                skills_path = self._configured_skills_path()
                stdin = self.config.instruction_on_stdin
                command = self._build_command(
                    model,
                    None if stdin else prompt,
                    system,
                    mcp_config=directory + "/mcp.json" if mcp_config is not None else None,
                    skills_active=bool(skills_path) or state.task_skills is not None,
                )
                command[0] = state.runtime + "/claude"
                artifacts = await state.execute(
                    {
                        "command": command,
                        "cwd": state.session.workdir,
                        "env": env,
                        "settings": self._build_settings(),
                        "mcp_config": mcp_config,
                        "required_mcp_servers": [access.name for access in mcp_grants if access.required],
                        "skills_path": skills_path,
                        **({"prompt": prompt} if stdin else {}),
                    },
                    timeout=timeout,
                    close_timeout=self.config.session_close_timeout_seconds,
                )
        except BaseException as error:
            failure = error
            artifacts = state.session.artifacts
        items, run_metadata = ([], {})
        transcripts = None
        if artifacts is not None:
            # Read once, for the token usage and the observations.
            transcripts = await asyncio.to_thread(read_artifact_transcripts, artifacts)
            items, run_metadata = await asyncio.to_thread(
                parse_stream_json,
                artifacts.events,
                fold_thinking=self._fold_thinking(),
                transcript_records=transcripts.usage_records if transcripts is not None else None,
            )
        cleanup = state.session.cleanup
        # The deadline, not a rollout stop (POST /rollouts/{rollout_id}/stop), which is no limit of the agent's.
        timed_out = bool(cleanup and cleanup["timed_out"] and not state.session.expired)
        native_result = {**run_metadata, "timed_out": timed_out}
        outcome = self.classify_outcome(native_result)
        if cleanup and cleanup["timed_out"]:
            status, reason = "incomplete", "timeout"
        elif isinstance(failure, asyncio.CancelledError):
            status, reason = "incomplete", "cancelled"
        elif failure is not None:
            status, reason = "failed", "sandbox_error"
        else:
            status, reason = _invocation_outcome(run_metadata, cleanup["return_code"] if cleanup else None)
            if status == "failed" and outcome.failure_kind == MODEL_CONTEXT_LIMIT:
                # The context window is a limit of the model, so a turn that stopped there did not fail.
                status, reason = "incomplete", "context_limit"
        mcp_error, mcp_gaps = self._check_mcp_grants(mcp_grants, run_metadata, outcome=f"{status} ({reason})")
        # An activation that raised keeps that cause, and so does one that timed out before the init event. Once the
        # init event shows a required server that did not connect, the model ran without its tools, so a timeout
        # after it fails the activation too: graded as a timeout, the turn would be scored without those tools.
        timed_out_before_init = bool(cleanup and cleanup["timed_out"]) and "mcp_servers" not in run_metadata
        if mcp_error is not None and failure is None and not timed_out_before_init:
            status, reason = "failed", "required_mcp_server_unavailable"
        else:
            mcp_error = None
        if artifacts is not None:
            state.observations = await asyncio.to_thread(
                parse_artifact_observations,
                transcripts,
                model_ref=self.config.model_server,
                status=status,
                error_type=reason,
                run_metadata=run_metadata,
            )
        else:
            state.observations = AgentObservationBundle(
                source="claude_code", gaps=[ObservationGap(code="agent_artifact_unavailable")]
            )
        # A failed turn names its failed model request. A limit is named on an incomplete turn only (below).
        model_request_failed = status == "failed" and outcome.failure_kind in (
            MODEL_REQUEST_ERROR,
            MODEL_TRANSPORT_ERROR,
        )
        runtime = state.runtime_info
        response = self._response_from_output(
            body,
            items,
            model,
            run_metadata,
            status=status,
            error={
                "code": "rate_limit_exceeded" if outcome.status_code == 429 else "server_error",
                "message": run_metadata.get("error_message", ""),
            }
            if model_request_failed
            else None,
            metadata={
                "harness_execution": "sandbox",
                **({"harness_hostname": runtime.hostname, "harness_pid": str(runtime.pid)} if runtime else {}),
                **({"claude_code_version": version} if (version := self.config.claude_code_version) else {}),
                AGENT_TIMEOUT_METADATA_KEY: str(timeout),
            },
            incomplete_details={"reason": "max_output_tokens"} if reason == OUTPUT_LIMIT_API_ERROR else None,
        )
        if model_request_failed:
            # A turn that failed otherwise stays unclassified, which the Environment Server verifies.
            response = self.report_outcome(response, native_result)
        elif reason == "context_limit":
            response = self.report_context_limit(response)
        elif status == "incomplete":
            # The limit that ended the turn: the agent's deadline, the turn cap, or the per-call output cap.
            response = self.report_outcome(response, native_result)
        state.observations = await self._reconcile_captured_calls(
            state.observations, rollout_id=state.request.episode_id.capture_key, response=response
        )
        if state.runtime_info is None:
            state.observations.gaps.append(ObservationGap(code="runtime_info_unavailable"))
        # Nobody stopped the harness, yet a harness process died in a turn that failed or ended without its result
        # (a tool command's signal, the OOM killer or a crash). Blame the agent only on positive evidence: stop
        # signals that its tools sent the supervisor.
        if failure is None and (status == "failed" or reason == "result_missing"):
            harness_kill = harness_kill_evidence(
                harness="Claude Code",
                cleanup=cleanup,
                cleanup_receipt_missing=state.session.cleanup_receipt_missing,
                launch_return_code=state.session.launch_return_code,
            )
            if harness_kill:
                label = "agent_killed_harness" if (cleanup or {}).get("foreign_signals") else "harness_killed"
                state.observations.gaps.append(ObservationGap(code=label, detail=harness_kill))
        if foreign_signals := (cleanup or {}).get("foreign_signals"):
            state.observations.gaps.append(
                ObservationGap(
                    code="harness_signals_ignored",
                    detail=f"stop signals from inside the sandbox, ignored: supervisor {foreign_signals}",
                )
            )
        state.observations.gaps.extend(mcp_gaps)
        if mcp_error is not None:
            # Environment Servers keep the observations, not the 502 body, in their failure records.
            state.observations.gaps.append(ObservationGap(code="agent_startup_failed", detail=mcp_error))
        if cleanup:
            access = state.request.sandbox_access
            state.observations.records.append(
                SandboxObservation(
                    role="agent",
                    sandbox_id=state.sandbox_id,
                    provider=access.connection.provider_config_ref if access else self.config.sandbox_provider,
                    outcome=(
                        "timeout"
                        if cleanup["timed_out"]
                        else "cancelled"
                        if reason == "cancelled"
                        else "failed"
                        if status == "failed"
                        else "completed"
                    ),
                    exit_code=cleanup["return_code"],
                    error_type=reason,
                )
            )
        if failure is not None:
            raise failure
        if mcp_error is not None:
            raise HTTPException(502, mcp_error)
        return response

    def _session_mcp_config(self, mcp_grants: list[MCPToolAccess]) -> Optional[dict[str, Any]]:
        """The ``--mcp-config`` of a sandbox session: the static ``mcp_config`` plus a server per MCP grant.

        Each grant becomes a server under the grant's name, over the grant's transport: a streamable HTTP (``http``)
        or ``sse`` server with the grant's URL and headers, which carry the session's tool token, or a ``stdio``
        server with the grant's command, arguments and environment, which Claude Code starts in the sandbox as the
        user it runs as and stops when it exits. Seeding refused grants whose names the static config uses.
        """
        if not mcp_grants and not self.config.mcp_config:
            return None
        config = copy.deepcopy(self._get_static_mcp_config())
        for access in mcp_grants:
            connection = access.connection
            server: dict[str, Any]
            if isinstance(connection, MCPStdioConnection):
                server = {"type": "stdio", "command": connection.command, "args": list(connection.args)}
                if connection.env:
                    server["env"] = dict(connection.env)
            else:
                server = {"type": "sse" if isinstance(connection, MCPSSEConnection) else "http"}
                server["url"] = str(connection.url)
                if connection.headers:
                    server["headers"] = dict(connection.headers)
            config["mcpServers"][access.name] = server
        return config

    @staticmethod
    def _check_mcp_grants(
        mcp_grants: list[MCPToolAccess], run_metadata: dict[str, Any], *, outcome: str
    ) -> tuple[str | None, list[ObservationGap]]:
        """Check the grants against the MCP server statuses of Claude Code's init event.

        Claude Code writes the init event once it has tried each server, before its first model request, and gives
        the model only the tools of servers that are ``connected`` then. Returns the error for required grants that
        were not, or that no init event confirmed (naming the run's ``outcome``), and a gap for each optional grant
        that was not.
        """
        if not mcp_grants:
            return None, []
        required = [access.name for access in mcp_grants if access.required]
        statuses = run_metadata.get("mcp_servers")
        if not isinstance(statuses, dict):
            error = (
                f"Claude Code ended {outcome} without an init event, so these required MCP servers were never "
                "confirmed: " + ", ".join(required)
                if required
                else None
            )
            return error, [ObservationGap(code="mcp_status_unavailable")]
        missing = []
        gaps = []
        for access in mcp_grants:
            status = statuses.get(access.name, "not listed")
            if status == "connected":
                continue
            if access.required:
                missing.append(f"{access.name} ({status})")
            else:
                gaps.append(ObservationGap(code="mcp_server_skipped", detail=f"{access.name}: {status}"))
        if missing:
            return (
                "Required MCP servers did not connect before Claude Code's first model request: " + ", ".join(missing)
            ), gaps
        return None, gaps

    async def responses(
        self,
        request: Request,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        session_id = self._agent_session_id_from_request(request)
        if session_id is not None:
            state = self._require_agent_session(session_id)
            assert isinstance(state, ClaudeCodeSandboxSession)
            if request.path_params.get("rollout_id") != state.request.episode_id.capture_key:
                raise AgentSessionConflictError("Claude activation does not match the seeded session and rollout")
            if state.session.closing:
                raise AgentSessionConflictError("Claude session is closing")
            self._validate_sandbox_request(body)
            prompt, system = self._conversation_input(body)
            if state.task is None:
                state.activation_request = body.model_copy(deep=True)
                state.task = asyncio.create_task(
                    self._sandbox_response(state, state.activation_request, prompt=prompt, system=system)
                )
            elif body != state.activation_request:
                raise AgentSessionConflictError(
                    "Claude sandbox sessions support one activation; retry the same request"
                )
            return (await asyncio.shield(state.task)).model_copy(deep=True)
        return await self._create_response(body, rollout_id=request.path_params.get("rollout_id"))

    async def _reconcile_captured_calls(
        self, observations: AgentObservationBundle, *, rollout_id: str | None, response: NeMoGymResponse | None = None
    ) -> AgentObservationBundle:
        """Resolve hidden helpers and reconcile usage against the invocation's captured calls."""
        if rollout_id is None or self.config.model_server is None:
            return observations
        try:
            capture_dirs = model_call_capture_dirs_from_config(self.server_client.global_config_dict)
            if not capture_dirs:
                return observations
            await await_model_call_capture_quiescence(rollout_id, capture_dirs)
            # The agent host reads the run's shared capture; the sandbox needs no access.
            calls, _ = await asyncio.to_thread(
                read_available_model_call_records, CaptureStore(capture_dirs[0], create=False), rollout_id
            )
            calls = [call for call in calls if call.model_ref == self.config.model_server]
            observations = associate_claude_code_compaction_calls(observations, calls)
            if response is not None:
                usage = captured_claude_code_usage(observations, calls)
                if usage is not None:
                    response.usage = usage
                else:
                    observations.gaps.append(ObservationGap(code="model_usage_reconciliation_unavailable"))
            return observations
        except Exception:
            LOG.warning("Could not associate Claude Code compaction calls for rollout %s.", rollout_id, exc_info=True)
            observations.gaps.append(ObservationGap(code="compaction_model_call_join_failed"))
            return observations

    async def _create_episode(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        mcp_config: Optional[str] = None,
        skills_path: Optional[str] = None,
        rollout_id: Optional[str] = None,
    ) -> AgentEpisode:
        observations: Optional[AgentObservationBundle] = None

        def collect(transcripts: ClaudeCodeTranscripts, run_metadata: dict[str, Any]) -> None:
            nonlocal observations
            try:
                observations = extract_claude_code_observations(
                    transcripts=transcripts,
                    model_ref=self.config.model_server,
                    root_status=run_metadata["status"],
                    root_duration_ms=run_metadata.get("duration_ms"),
                    root_error_type=run_metadata.get("error_type"),
                    compaction_attempts=run_metadata.get("compaction_attempts"),
                )
                if self.config.model_server is None:
                    observations.gaps.append(ObservationGap(code="model_call_ownership_unavailable"))
            except Exception:
                LOG.exception("failed to extract Claude Code observations")
                observations = AgentObservationBundle(
                    source="claude_code",
                    gaps=[ObservationGap(code="observation_parse_failed")],
                )

        response = await self._create_response(
            body,
            mcp_config=mcp_config,
            skills_path=skills_path,
            rollout_id=rollout_id,
            observation_collector=collect,
        )
        if observations is None:
            observations = AgentObservationBundle(
                source="claude_code",
                gaps=[ObservationGap(code="agent_transcript_unavailable")],
            )
        observations = await self._reconcile_captured_calls(observations, rollout_id=rollout_id, response=response)
        observations.gaps.append(ObservationGap(code="no_sandbox_runtime"))
        return AgentEpisode(response=response, observations=observations)

    async def run(self, request: Request, body: ClaudeCodeAgentRunRequest) -> ClaudeCodeAgentVerifyResponse:
        if self._agent_session_id_from_request(request) is not None:
            raise AgentSessionConflictError("Claude Code sandbox sessions must use EnvironmentServer /run")
        if self.config.resources_server is None:
            raise HTTPException(422, "Local Claude Code /run requires resources_server")
        if missing_key := self._missing_direct_api_key():
            raise HTTPException(422, missing_key)
        async with self.sem:
            cookies = request.cookies

            seed_resp = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/seed_session",
                json=body.model_dump(),
                cookies=cookies,
            )
            await raise_for_status(seed_resp)
            cookies = seed_resp.cookies
            seed_resp_json = await get_response_json(seed_resp)

            # The run-level skills_ref (stamped by rollout collection) rides on the request body
            # (extra="allow"). Pass its path straight into _create_response so the CLI invocation
            # can stage the skills into its per-request CLAUDE_CONFIG_DIR. run() calls _create_response
            # in-process, so no metadata side-channel is needed (unlike the schema-forbidden HTTP path).
            skills_path = ((body.model_extra or {}).get(SKILLS_REF_KEY_NAME) or {}).get("path")
            rollout_id = self.rollout_id_from_run(body)

            with tempfile.TemporaryDirectory(prefix="nemo_gym_claude_mcp_") as mcp_config_dir:
                mcp_config = self._write_rollout_mcp_config(seed_resp_json, Path(mcp_config_dir))
                if rollout_id is not None:
                    episode = await self._create_episode(
                        body.responses_create_params,
                        mcp_config=mcp_config,
                        skills_path=skills_path,
                        rollout_id=rollout_id,
                    )
                    agent_resp, observations = episode.response, episode.observations
                else:
                    agent_resp = await self._create_response(
                        body.responses_create_params,
                        mcp_config=mcp_config,
                        skills_path=skills_path,
                    )
                    observations = None
                agent_resp_json = agent_resp.model_dump(mode="json")

            verify_resp = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/verify",
                json=body.model_dump() | {"response": agent_resp_json},
                cookies=cookies,
            )
            await raise_for_status(verify_resp)
            verify_json = await get_response_json(verify_resp)

            gym_resp = NeMoGymResponse.model_validate(agent_resp_json)
            turns = sum(
                1
                for item in gym_resp.output
                if getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant"
            )
            last = gym_resp.output[-1] if gym_resp.output else None
            naturally = getattr(last, "type", None) == "message" and getattr(last, "role", None) == "assistant"

            result = verify_json | {"turns_used": turns, "finished_naturally": naturally}
            if observations is not None:
                result["ng_agent_observations"] = observations.model_dump(mode="json")
            return ClaudeCodeAgentVerifyResponse.model_validate(result)


if __name__ == "__main__":
    ClaudeCodeAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = ClaudeCodeAgent.run_webserver()  # noqa: F401
