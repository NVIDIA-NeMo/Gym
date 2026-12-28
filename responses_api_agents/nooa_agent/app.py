# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin NOOA agent server for NeMo Gym.

NOOA runs inside the task sandbox as ``python -m nooa_bench.gym_worker`` under
Gym's shared ``SandboxSession``. The sandbox is the one an environment server
lends, or one this agent creates through ``sandbox_provider``.

The model seam is NOOA's own Responses client pointed at the rollout-prefixed
Gym model server, and the agent returns the verbatim wire record that
``nooa_bench.gym.run_gym_episode`` produced. Gym's model server holds the
authoritative capture, so a lost worker loses no training evidence.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import hashlib
import importlib.metadata
import json
import keyword
import os
import re
import shlex
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from time import time
from typing import Any, ClassVar, Literal
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from fastapi import Body, HTTPException, Request
from nooa_bench.gym import CompactionRecord, GymEpisode, ModelCallRecord, ToolCallRecord
from pydantic import BaseModel, ConfigDict, Field, model_validator

from nemo_gym.agents import (
    AGENT_OUTCOME_METADATA_KEY,
    AgentCloseSessionResponse,
    AgentOutcome,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionSetupError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    SandboxCommand,
    SandboxNetworkAccess,
    SandboxSession,
    SimpleResponsesAPIAgent,
    assert_model_url_reachable_from_sandbox,
    resolve_agent_timeout,
    restrict_sandbox_network,
)
from nemo_gym.client import trace_context_path_segment
from nemo_gym.config import (
    BenchmarkDatasetConfig,
    DatasetConfig,
    ModelServerRef,
    ResourcesServerRef,
    get_global_config_dict,
)
from nemo_gym.core import (
    AGENT_LIMIT,
    AGENT_TIMEOUT,
    MODEL_OUTPUT_LIMIT,
    MODEL_REQUEST_ERROR,
    MediaFile,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseUsage,
    UnsupportedContentError,
    split_text_and_media,
)
from nemo_gym.core.correlation import TOKEN_CAPTURE_PATH_SEGMENT
from nemo_gym.models.token_capture import TOKEN_FIELDS
from nemo_gym.sandbox import (
    AsyncSandbox,
    DirectSandboxConnection,
    SandboxPythonRuntime,
    SandboxSpec,
    create_provider,
    read_text,
    resolve_provider_metadata,
    stage_media,
    upload_text,
)
from nemo_gym.sandbox.config import resolve_provider_config
from nemo_gym.server_runtime import DirectHTTPToolAccess, MCPStdioConnection, MCPToolAccess
from nemo_gym.trajectory import (
    AgentInvocation,
    AgentObservationBundle,
    ContextCompactionObservation,
    ModelCallRef,
    ObservationGap,
    ToolCallObservation,
)


_COMMIT = r"^[0-9a-f]{40}$"
# A distribution name as Python packaging defines it.
_DISTRIBUTION_NAME = re.compile(r"[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?")
NOOA_REPOSITORY = "https://github.com/NVIDIA-NeMo/labs-OO-Agents"


class NOOASource(BaseModel):
    """The NOOA that runs in the sandbox: a repository at one commit, in place of this server's own NOOA."""

    repository: str = NOOA_REPOSITORY
    # The full commit id. A branch or tag would let two runs of one config run different code.
    commit: str = Field(pattern=_COMMIT)


class AgentSource(BaseModel):
    """A second repository at one commit that holds the agent, installed or put on the import path."""

    repository: str
    commit: str = Field(pattern=_COMMIT)
    # Python packages of the repository to install, as distribution name -> the folder that holds its
    # pyproject.toml; "" is the repository's root. The name is the one the package declares: a requirement
    # that installs from a repository has to name what it installs.
    packages: dict[str, str] = Field(default_factory=dict)
    # Folders of the repository that are put on the import path as they are; "" is its root.
    import_paths: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _names_something(self) -> "AgentSource":
        if not self.packages and not self.import_paths:
            raise ValueError("an agent source names `packages` to install, `import_paths` to import from, or both")
        for folder in (*self.packages.values(), *self.import_paths):
            if folder.startswith("/") or ".." in Path(folder).parts:
                raise ValueError(f"{folder!r} must be a folder inside the repository")
        for name in self.packages:
            if not _DISTRIBUTION_NAME.fullmatch(name):
                raise ValueError(f"{name!r} is not a Python distribution name")
        return self


# Settings this agent no longer takes, and what replaces each. A config that still sets
# one is refused with this text: ignoring it would run another agent, or another limit, than the one asked for.
_REPLACED_SETTINGS = {
    "nooa": (
        "set `agent` (was nooa.agent_class) and `agent_kwargs` (was nooa.init_kwargs); nooa.execution_mode "
        "and nooa.invocation_adapter have no replacement: NOOA runs in the task sandbox, and the agent's "
        "`solve` is called"
    ),
    "sandbox_runner_timeout_seconds": "set `timeout`",
    "runtime_wheelhouse": "remove it: the runtime is built on this host and copied into the sandbox",
    "runtime_wheelhouse_musl": "remove it: the runtime is built on this host and copied into the sandbox",
    "runtime_wheelhouse_required": "remove it: the runtime is built on this host and copied into the sandbox",
    "embedded_local_shell": "remove it: it applied to the embedded execution mode, which was removed",
}
# The answer to `execution_mode: embedded`. That mode ran NOOA in this server's process; it was removed.
_EMBEDDED_MODE_REMOVED = (
    "`execution_mode: embedded` was removed: NOOA always runs in the task sandbox. Remove the setting or set "
    "`execution_mode: sandboxed`; the sandbox is the one the environment server lends, or one this agent "
    "creates when `sandbox_provider` is set"
)


class NOOAAgentConfig(BaseResponsesAPIAgentConfig):
    model_config = ConfigDict(extra="forbid")

    resources_server: ResourcesServerRef | None = None
    model_server: ModelServerRef
    # Rows rollout collection reads for this agent, such as a Harbor taskset's; this server does not.
    datasets: list[DatasetConfig | BenchmarkDatasetConfig] | None = None
    # The NOOA agent to run, as module:Class: a harness class of NOOA's harness protocol, or a plain agent
    # class with a `solve(task)` method. The default is the harness of NOOA's BenchAgent.
    agent: str = "nooa_bench.gym:BenchAgentHarness"
    # The run's settings for the agent class, as keyword arguments (for AtomHarness: its benchmark policy).
    agent_kwargs: dict[str, Any] = Field(default_factory=dict)
    # The policy model as NOOA must know it. All six are required and have no default: a run evaluates a
    # model it has described, never one this agent guesses at. Same names and meanings as nooa_agent's.
    # The served context window in tokens; NOOA's context planner budget.
    context_window: int = Field(gt=0)
    # Sent on every model call the request does not set itself.
    max_output_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    # Sent as reasoning.effort; `none` sends no reasoning setting, for a model or route that has none.
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "max"]
    # Send each earlier response's reasoning items back to the policy with the rest of the conversation, as
    # the earlier nooa_agent did. Gym's chat-backed servers render them as <think> text. Training needs it: a
    # request that drops the thinking of an earlier call does not continue that call, so Gym's rebuild would
    # mask every rollout of a thinking model that makes more than one call. Off sends none back.
    replay_reasoning: bool = True
    # Media the policy accepts, as NOOA's media_inputs. Empty is text-only: NOOA replaces captured
    # images (Atom's show()) with a short note. Atom puts them in a user turn, which Gym's
    # chat-backed servers downconvert to image_url parts; tool outputs stay text.
    # The Responses API takes no audio or video, so neither can be declared.
    media_inputs: tuple[Literal["image", "pdf"], ...]
    # Where NOOA runs: in the task sandbox, the only way. The setting stays so that a config that names
    # it still loads; `embedded`, the mode that was removed, is refused with what to do instead.
    execution_mode: Literal["sandboxed"] = "sandboxed"
    # Interpreter inside the sandbox that already has NOOA installed. None builds NOOA's private
    # runtime for the sandbox's platform on this host and installs it at seed (see stage_runtime).
    runtime_python: str | None = None
    runtime_install_timeout: float = Field(default=1800, gt=0)
    # The NOOA to run, as a repository and commit; None runs the NOOA this server has installed. The
    # commit must hold NOOA's Gym worker and read this agent's payload version.
    nooa_source: NOOASource | None = None
    # Other repositories that hold the agent named by `agent`, each at one commit.
    agent_sources: tuple[AgentSource, ...] = ()
    # Versions the sandbox runtime's packages are held to when `nooa_source` or `agent_sources` is set, as
    # requirement lines (for example a `uv pip compile` lock). None resolves them when the runtime is built.
    runtime_constraints: tuple[str, ...] | None = None
    # Host directory for NOOA's own trace of each rollout, as <artifacts_dir>/<rollout_id>/.
    # None collects nothing. Gym's model-call capture is the record either way; this is for debugging.
    artifacts_dir: Path | None = Path("nooa-artifacts")
    artifact_trace_jsonl: bool = True
    artifact_atif: bool = False
    # Keep the agent's own session records with the artifacts, as <artifacts_dir>/<rollout_id>/sessions/.
    # NOOA's worker gives the folder to the agent's harness. BenchAgent's and Atom's harnesses keep their
    # session databases there. Without it BenchAgent keeps no session records, and Atom keeps its database
    # in a temporary folder of the sandbox and removes it when the task ends.
    artifact_sessions: bool = False
    # The agent's time for one task, in seconds; a task's own `agent_timeout_sec` can shorten it.
    timeout: float = Field(default=21420, gt=0)
    close_timeout: float = Field(default=30, gt=0)
    max_policy_calls: int | None = Field(default=None, gt=0)
    # How long the worker's own client waits for a model reply. The request is not streamed, so nothing arrives
    # while the model generates. `null` uses the task's time budget, as Pi and Codex do: a request that is
    # still generating is never cut and sent again. The task's time budget stays the limit on elapsed time.
    model_call_timeout: float | None = Field(default=None, gt=0)
    # How often the worker's client sends a request again after a failure that is not a rate limit (a timeout,
    # a lost connection, a 5xx). A harness is expected to recover from a transient 5xx of the model server
    # (the conformance scenario retry_500), so the default keeps NOOA's three. A rate limit (429) is waited out
    # and sent again whatever this says. 0 is for a model server that already sends every request again.
    model_call_retries: int = Field(default=3, ge=0)
    shell_timeout_seconds: int = Field(default=180, gt=0)
    # The transports of a task's own MCP servers that the NOOA worker of this run accepts (a Harbor task
    # declares them in its task.toml). The NOOA this agent pins takes all three. A task that declares a
    # server with a transport that is not listed is refused at seed with HTTP 422, so a run that names an
    # earlier NOOA (`nooa_source`), which takes streamable-http only, lists just that one.
    task_mcp_transports: tuple[Literal["streamable-http", "sse", "stdio"], ...] = ("streamable-http", "sse", "stdio")
    sandbox_provider: str | None = None
    sandbox_config: dict[str, Any] = Field(default_factory=dict)
    # Outbound network of a sandbox this agent creates. `inherit` keeps the sandbox provider's rule;
    # `model_only` allows the model server's host and nothing else; `model_and_tools` also allows the hosts of
    # the tool grants. The rule is fixed when a sandbox is created, so a sandbox an environment server lends
    # keeps its owner's rule, and a seed that lends one is refused unless this is `inherit`.
    network_access: SandboxNetworkAccess = "inherit"

    @model_validator(mode="before")
    @classmethod
    def _replaced_settings_are_refused_by_name(cls, values: Any) -> Any:
        if isinstance(values, dict):
            replaced = [f"`{name}`: {advice}" for name, advice in _REPLACED_SETTINGS.items() if name in values]
            if replaced:
                raise ValueError("nooa_agent no longer takes these settings. " + "; ".join(replaced))
            if values.get("execution_mode") == "embedded":
                raise ValueError(f"nooa_agent: {_EMBEDDED_MODE_REMOVED}")
        return values

    @model_validator(mode="after")
    def _session_records_need_somewhere_to_go(self) -> "NOOAAgentConfig":
        if not self.artifact_sessions:
            return self
        if self.artifacts_dir is None:
            raise ValueError(
                "artifact_sessions keeps the agent's session records with the rollout's artifacts: set artifacts_dir"
            )
        if "sessions_dir" in self.agent_kwargs:
            raise ValueError(
                "artifact_sessions chooses the agent's sessions_dir; remove sessions_dir from agent_kwargs "
                "or turn artifact_sessions off"
            )
        return self

    @model_validator(mode="after")
    def _sources_need_a_runtime_of_their_own(self) -> "NOOAAgentConfig":
        if not (self.nooa_source or self.agent_sources):
            return self
        if self.runtime_python is not None:
            raise ValueError(
                "runtime_python names an interpreter the sandbox already has; nooa_source and agent_sources "
                "build one, so set one or the other"
            )
        return self


@dataclass
class NOOASession(AgentSessionState):
    sandbox: AsyncSandbox | None = None
    session: SandboxSession[GymEpisode] | None = None
    owns_sandbox: bool = False
    workdir: str = "/app"
    tool_access: DirectHTTPToolAccess | None = None
    # The media of the activation's task (its images), decoded; staged where the worker can read them.
    task_media: list[MediaFile] = field(default_factory=list)
    # MCP servers granted to the rollout, in the worker's format: name -> definition.
    mcp_servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    runtime_python: str | None = None
    # What the environment server left about the task in the sandbox (a Harbor server: the task's MCP
    # servers and skills folder), as it was read. Handed to NOOA's worker whole: what a field means for
    # the agent is NOOA's to decide, so a new field needs no change here.
    task_context: dict[str, Any] | None = None
    # Sandbox folders of the configured agent sources that the worker imports from.
    import_paths: list[str] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closing: bool = False
    # The request that owns the single activation; a retry must carry the same one.
    activation_key: tuple[NeMoGymResponseCreateParamsNonStreaming, str] | None = None
    execution: asyncio.Task[NeMoGymResponse] | None = None
    episode: GymEpisode | None = None
    failure: str | None = None
    artifact_failure: str | None = None


# Request fields a benchmark's own `responses_create_params` may set; they win over the declared settings.
_REQUEST_SAMPLING_FIELDS = ("temperature", "top_p", "max_output_tokens", "reasoning")


def _final_text(value: Any) -> str:
    """The agent's answer as the rollout's last assistant text, which text verifiers grade.

    NOOA's task agents return a structured ``TaskResult``. Its ``value`` field is "the exact output the task
    asks for, with nothing added", so a verifier that looks for an answer in the final text (a tag, a number)
    finds it there. A result without one gives its ``report``, the text written for the requester. Any other
    return value is given as it is.
    """
    for name in ("value", "report"):
        text = value.get(name) if isinstance(value, dict) else getattr(value, name, None)
        if isinstance(text, str) and text.strip():
            return text
    return str(value)


_MCP_ATTRIBUTE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


def _mcp_grants(accesses: list[MCPToolAccess], *, transports: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Gym's MCP grants in the NOOA worker's format, refused here when the agent could not name them.

    The agent knows a server by the server's own name, as ``self.<name>`` with ``-`` read as ``_``: a task's
    instructions refer to its servers by name. A name that cannot be an attribute, or two that would be the
    same attribute, is refused at the seed, before a sandbox is taken; a required server is never dropped.

    A grant over ``sse`` or ``stdio`` (the ``harbor`` environment server grants a task's own servers over their
    own transport) is written as :func:`task_tool_context` writes a task's server of that transport, since that is
    the form NOOA's worker takes it in: an address with its transport, or a command with its arguments, and with
    the grant's headers or environment when it has any. The worker takes it only when the transport is one of
    ``transports`` (``task_mcp_transports``); otherwise the grant refuses the seed when it is required and is left
    out when it is optional.
    """
    servers: dict[str, dict[str, Any]] = {}
    attributes: dict[str, str] = {}
    for access in accesses:
        connection = access.connection
        transport = "streamable-http" if connection.transport == "streamable_http" else connection.transport
        if transport != "streamable-http" and transport not in transports:
            if access.required:
                raise AgentSeedRejectedError(
                    f"The required MCP grant {access.name!r} uses the {transport} transport, which the NOOA worker "
                    f"of this run is not declared to accept (task_mcp_transports: {', '.join(transports) or 'none'})"
                )
            continue
        attribute = access.name.replace("-", "_")
        if not _MCP_ATTRIBUTE.fullmatch(access.name) or keyword.iskeyword(attribute) or "__" in attribute:
            raise HTTPException(
                422,
                f"NOOA names an MCP server by its own name; {access.name!r} cannot be an attribute "
                "(letters, digits, '_' and '-', starting with a letter, no '__')",
            )
        if attribute in attributes:
            raise HTTPException(
                422, f"MCP servers {attributes[attribute]!r} and {access.name!r} would both be self.{attribute}"
            )
        attributes[attribute] = access.name
        if isinstance(connection, MCPStdioConnection):
            # Started by the worker inside the sandbox, as a task's own stdio server is.
            servers[access.name] = {
                "command": connection.command,
                "args": list(connection.args),
                **({"env": dict(connection.env)} if connection.env else {}),
                "required": access.required,
            }
        elif transport == "sse":
            servers[access.name] = {
                "url": str(connection.url),
                "transport": transport,
                **({"headers": dict(connection.headers)} if connection.headers else {}),
                "required": access.required,
            }
        else:
            servers[access.name] = {
                "url": str(connection.url),
                "transport": transport,
                "headers": dict(connection.headers),
                "required": access.required,
            }
    return servers


def _text(content: Any, role: str) -> str:
    """The text of a system or developer message; anything else in it is a 422."""
    try:
        text, media = split_text_and_media(content or [])
    except UnsupportedContentError as error:
        raise HTTPException(422, f"NOOA cannot take this {role} message: {error}") from error
    if media:
        raise HTTPException(422, f"NOOA accepts media only in user messages; a {role} message carries some")
    return text


def _task(body: NeMoGymResponseCreateParamsNonStreaming) -> tuple[str, list[MediaFile]]:
    """The task from the request: one text, and the media of its user turn(s) in order.

    NOOA's ``solve`` takes a single prompt, so nothing is dropped silently: the instructions and the
    system/developer preamble are prepended in order, the user turns' media are handed to the agent with
    the text, and any item NOOA cannot represent (assistant history, tool items, media that is not an
    inline base64 file) is a 422.
    """
    items = [{"type": "message", "role": "user", "content": body.input}] if isinstance(body.input, str) else body.input
    sections: list[str] = [body.instructions] if body.instructions else []
    users: list[str] = []
    media: list[MediaFile] = []
    for index, item in enumerate(items):
        data = item if isinstance(item, dict) else item.model_dump()
        kind, role = data.get("type", "message"), data.get("role")
        if kind != "message":
            raise HTTPException(422, f"NOOA expects message items, but input[{index}] is {kind!r}")
        if role in {"system", "developer"}:
            if users:
                raise HTTPException(422, f"NOOA expects {role} messages before the first user message")
            sections.append(_text(data.get("content"), role))
        elif role == "user":
            try:
                text, attached = split_text_and_media(data.get("content") or [])
            except UnsupportedContentError as error:
                raise HTTPException(422, f"NOOA cannot take input[{index}]: {error}") from error
            users.append(text)
            media.extend(attached)
        else:
            raise HTTPException(422, f"NOOA cannot replay {role!r} messages; input[{index}] is unsupported")
    if not users:
        raise HTTPException(422, "NOOA task input must contain a user message")
    return "\n\n".join(section for section in [*sections, *users] if section), media


# Stops that leave a gradable sandbox. NOOA's worker names seven stops of the policy itself: it ran out of
# model calls or of output tokens, reached the agent's iteration limit, was caught repeating itself, used
# up its retries, kept replying in plain text without a tool call, or kept returning a result that failed
# validation. The eighth is the supervisor stopping the worker at the agent's time budget after it
# checkpointed its episode. Gym grades these as incomplete; every other non-completed stop is an error.
_INCOMPLETE_STOP_REASONS = frozenset(
    {
        "policy_budget_exceeded",
        "max_output_tokens_exceeded",
        "max_iterations_exceeded",
        "loop_detected",
        "retry_limit_exceeded",
        "text_only_limit_exceeded",
        "result_validation_limit_exceeded",
        "timeout_exceeded",
    }
)
# The limit that ended each of them, stated on the incomplete response as Gym's other harnesses do. Rollout
# health reads it: without it a run cut at its time budget counts as one that ended on a failed model call.
_LIMIT_KINDS = {
    "timeout_exceeded": AGENT_TIMEOUT,
    "max_output_tokens_exceeded": MODEL_OUTPUT_LIMIT,
    "policy_budget_exceeded": AGENT_LIMIT,
    "max_iterations_exceeded": AGENT_LIMIT,
    "loop_detected": AGENT_LIMIT,
    "retry_limit_exceeded": AGENT_LIMIT,
    "text_only_limit_exceeded": AGENT_LIMIT,
    "result_validation_limit_exceeded": AGENT_LIMIT,
}


# How long a sandbox this agent creates may outlive the agent's time budget before its provider reclaims it:
# seeding, verification and cleanup happen outside that budget.
_OWNED_SANDBOX_TTL_MARGIN_S = 2400

# The version of the payload this agent writes for NOOA's worker, and of the result it reads back.
PAYLOAD_VERSION = 1


def _settle_checkpoint(episode: GymEpisode, *, timed_out: bool) -> GymEpisode:
    """Say what a worker's last checkpoint means, from how the supervisor saw the worker end.

    NOOA's worker writes the episode so far after every model call, under the stop reason ``checkpoint``, and
    replaces it with its final result. A ``checkpoint`` that is still there means the worker was killed without
    warning. When the supervisor stopped it at the budget, that is a budget stop like any other: the sandbox holds
    the work, and the rollout is graded as incomplete. Any other end is a failure, which keeps the records the
    checkpoint holds.
    """
    if episode.stop_reason != "checkpoint":
        return episode
    calls = len(episode.model_calls)
    if timed_out:
        episode.stop_reason = "timeout_exceeded"
        episode.error = f"the worker was killed at its budget; its last checkpoint holds {calls} model call(s)"
    else:
        episode.stop_reason = "error"
        episode.error = f"the worker ended without a final result; its last checkpoint holds {calls} model call(s)"
    return episode


def _under_a_benchmark_policy(episode: GymEpisode) -> bool:
    return str((episode.runtime or {}).get("benchmark_policy_required", "")).lower() == "true"


def _check_policy_receipt(text: str) -> None:
    """Refuse to grade a stopped run whose benchmark-policy receipt names a broken rule.

    The worker saves a result that Gym may grade when it is stopped at its budget, and a checkpoint after every
    model call. Either can be the last thing a killed worker left, written before a rule was broken or before
    the worker could replace it. The policy guard writes its receipt itself, at once, when a rule is broken, so
    the receipt is the record to trust: a failed verdict or a named violation means the run is not graded,
    whatever the result says. A receipt that cannot be read as one is refused too.
    """
    try:
        receipt = json.loads(text)
    except ValueError as error:
        raise RuntimeError(f"the benchmark-policy receipt is not JSON ({error}), so the run is not graded") from error
    if not isinstance(receipt, dict):
        raise RuntimeError("the benchmark-policy receipt is not a JSON object, so the run is not graded")
    violations = sorted({str(v.get("code")) for v in receipt.get("violations") or [] if isinstance(v, dict)})
    if receipt.get("verdict") == "fail" or violations:
        raise RuntimeError(
            "the benchmark-policy receipt of a stopped run names a broken rule "
            f"({', '.join(violations) or 'verdict fail'}), so the run is not graded"
        )


def _check_payload_version(episode: GymEpisode) -> None:
    """Refuse a result written in another version of the format. A worker from before versions wrote none."""
    written = (episode.runtime or {}).get("payload_version")
    if written is not None and str(written) != str(PAYLOAD_VERSION):
        raise RuntimeError(
            f"NOOA's worker wrote result version {written}, but this agent reads version {PAYLOAD_VERSION}: "
            "the NOOA in the sandbox and this agent do not match"
        )


def _is_a_failure_gym_does_not_grade(episode: GymEpisode) -> bool:
    """Whether the worker's result is a failure whose response states the outcome ``unknown``.

    Such a run is never verified, and its ``error`` is the worker's own reason. A finished run, a stop at a
    limit and a checkpoint are not failures. A failure whose last model request the endpoint refused is one
    Gym may grade: its response names the upstream status, and the outcome policy verifies some of them.
    """
    if episode.stop_reason in ("completed", "checkpoint") or episode.stop_reason in _INCOMPLETE_STOP_REASONS:
        return False
    last_call = episode.model_calls[-1] if episode.model_calls else None
    return last_call is None or (last_call.status_code or 0) < 400


def _check_task_skills_reached_the_agent(episode: GymEpisode, task_context: dict[str, Any] | None) -> None:
    """Refuse a result of a task that brought skills unless the worker says the agent bound them.

    Two records of the result are needed. ``runtime["task_information"]`` names what the worker handed to the
    agent's constructor, and must name ``skills_dir``. ``runtime["task_skill_bindings"]`` is the agent's own
    record of the skills it bound (a JSON list, one entry per skill with its folder and the name it got), and
    must hold at least one. A NOOA from before this hand-over reads the payload and ignores the task's skills
    folder: that it accepted the payload is no evidence that the skills were delivered, and its result would be
    a normal episode of a task that ran without them. Such a run fails here and says why.

    A result that is a failure Gym does not grade is left alone: it carries the worker's own reason, for
    example a skills folder it could not read, and that reason is the one to report.
    """
    if not (task_context or {}).get("skills_dir") or _is_a_failure_gym_does_not_grade(episode):
        return
    runtime = episode.runtime or {}
    handed = str(runtime.get("task_information") or "").split(",")
    if "skills_dir" not in handed:
        raise RuntimeError(
            "the task brings a skills folder, but NOOA's worker did not hand it to the agent: the NOOA in the "
            "sandbox is from before task information reached the agent. Name a later NOOA commit (nooa_source)"
        )
    try:
        bindings = json.loads(runtime.get("task_skill_bindings") or "null")
    except ValueError:
        bindings = None
    if not isinstance(bindings, list) or not bindings:
        raise RuntimeError(
            "the task brings a skills folder and the agent was handed it, but the result holds no record of a "
            "skill the agent bound (runtime.task_skill_bindings): an agent that takes a task's skills must "
            "report the ones it bound"
        )


def _check_cleanup_of_a_stopped_run(episode: GymEpisode) -> None:
    """Refuse to grade a stopped run when the worker could not confirm that the agent's harness was closed.

    A stopped run is graded on what the sandbox holds. NOOA's worker writes ``runtime["cleanup_unconfirmed"]``,
    the failure as text, when closing the harness failed after a turn that had already failed or been stopped:
    what the agent started may still be running in the sandbox and changing it, so the sandbox is not the state
    the agent left. A completed run needs no check: the worker turns a failed close after a finished turn into
    an error itself.
    """
    unconfirmed = (episode.runtime or {}).get("cleanup_unconfirmed")
    if episode.stop_reason in _INCOMPLETE_STOP_REASONS and unconfirmed:
        raise RuntimeError(
            f"the run stopped ({episode.stop_reason}) and NOOA's worker could not confirm that the agent's "
            f"harness was closed (runtime.cleanup_unconfirmed: {unconfirmed}): what the agent started may still "
            "be running in the sandbox, so the run is not graded"
        )


# Where a Harbor environment server leaves the task's own tool declarations in the agent's sandbox.
TASK_CONTEXT_FILE = "/tmp/.nemo-gym/task.json"


async def read_task_context(sandbox: AsyncSandbox) -> dict[str, Any]:
    """The task's own MCP servers and skills folder, from the file a Harbor environment server writes.

    No file is no declarations. A read that fails raises, because running the task without the tools it
    declares would score a silent zero. A file that is not a JSON object is the task's own error: the seed
    is refused, not retried.
    """
    path = shlex.quote(TASK_CONTEXT_FILE)
    # A file that exists but cannot be read fails the read instead of passing for an absent one.
    result = await sandbox.exec(f"if [ -e {path} ]; then cat {path}; fi", cwd="/", timeout_s=30)
    if result.error_type is not None or result.return_code != 0:
        raise RuntimeError(
            f"The sandbox could not read {TASK_CONTEXT_FILE}: {result.error_type or result.return_code}"
        )
    text = (result.stdout or "").strip()
    if not text:
        return {}
    try:
        context = json.loads(text)
    except json.JSONDecodeError as error:
        raise AgentSeedRejectedError(f"{TASK_CONTEXT_FILE} is not JSON") from error
    if not isinstance(context, dict):
        raise AgentSeedRejectedError(f"{TASK_CONTEXT_FILE} is not a JSON object")
    return context


# The transports a task may declare for an MCP server of its own.
_TASK_MCP_TRANSPORTS = ("streamable-http", "sse", "stdio")


def task_tool_context(
    granted: dict[str, dict[str, Any]],
    context: dict[str, Any],
    *,
    transports: tuple[str, ...] = _TASK_MCP_TRANSPORTS,
) -> dict[str, dict[str, Any]]:
    """The MCP servers the worker connects: the episode's grants, then the task's own.

    A task server is required: the task declares it for its tools. One the environment server also granted
    keeps the grant, under the same name. A declaration NOOA cannot be given refuses the seed: no name, a name
    that cannot be an attribute or that two servers would share, no address or command, a transport that is not
    one of ``transports`` (what the NOOA worker of this run accepts). The worker would otherwise refuse the
    declaration itself, after the sandbox is taken and before the first model request, and the rollout would end
    as an agent failure instead of a refused task.

    Only the servers are read here, because they are merged with the environment server's grants, which only
    Gym knows. Everything else in the task's context goes to the worker as it is (``task_context``).
    """
    servers = dict(granted)
    attributes = {name.replace("-", "_"): name for name in servers}
    for server in context.get("mcp_servers") or []:
        name = server.get("name") if isinstance(server, dict) else None
        if not isinstance(name, str) or not name:
            raise AgentSeedRejectedError("The task declares an MCP server without a name")
        if name in servers:
            servers[name] = {**servers[name], "required": True}
            continue
        attribute = name.replace("-", "_")
        if not _MCP_ATTRIBUTE.fullmatch(name) or keyword.iskeyword(attribute) or "__" in attribute:
            raise AgentSeedRejectedError(
                f"NOOA names an MCP server by its own name; the task's server {name!r} cannot be an attribute "
                "(letters, digits, '_' and '-', starting with a letter, no '__')"
            )
        if attribute in attributes:
            raise AgentSeedRejectedError(
                f"MCP servers {attributes[attribute]!r} and {name!r} would both be self.{attribute}"
            )
        attributes[attribute] = name
        transport = server.get("transport", "sse")
        if transport in _TASK_MCP_TRANSPORTS and transport not in transports:
            raise AgentSeedRejectedError(
                f"The task's MCP server {name!r} uses the {transport} transport, which the NOOA worker of this "
                f"run is not declared to accept (task_mcp_transports: {', '.join(transports) or 'none'}). Run a "
                "NOOA that accepts it and add the transport to `task_mcp_transports`, or grant the server over "
                "streamable-http from the environment server."
            )
        if transport == "stdio":
            command, arguments = server.get("command"), server.get("args") or []
            if not isinstance(command, str) or not command:
                raise AgentSeedRejectedError(f"The task's stdio MCP server {name!r} names no command")
            if not isinstance(arguments, list) or not all(isinstance(item, str) for item in arguments):
                raise AgentSeedRejectedError(f"The task's MCP server {name!r}: 'args' must be a list of strings")
            # Started by the worker inside the task sandbox, as the task means it to be.
            servers[name] = {"command": command, "args": list(arguments), "required": True}
        elif transport in ("sse", "streamable-http"):
            url = server.get("url")
            if not isinstance(url, str) or not url.startswith(("http://", "https://")):
                raise AgentSeedRejectedError(f"The task's MCP server {name!r} names no http(s) address")
            servers[name] = {"url": url, "transport": transport, "required": True}
        else:
            raise AgentSeedRejectedError(f"The task's MCP server {name!r} has an unknown transport")
    return servers


def _zero_usage() -> NeMoGymResponseUsage:
    """The usage of a rollout in which no model call finished: every count is a known zero."""
    return NeMoGymResponseUsage(
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        # No request reached a model, so nothing was read from a cache.
        input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=0),  # known-zero
        output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=0),
    )


class NOOAAgent(SimpleResponsesAPIAgent):
    config: NOOAAgentConfig
    # The worker inside the task container calls the model server itself.
    calls_model_from_sandbox: ClassVar[bool] = True

    def supports_task_tool_context(self) -> bool:
        """Whether a Harbor task's own MCP servers and skills folder reach the agent.

        NOOA's worker runs inside the task sandbox: it connects to the task's servers there, starting the
        ones the task gives as a command.
        """
        return True

    # -- sessions ---------------------------------------------------------------------------------

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> NOOASession:
        owns = body.sandbox_access is None
        if owns:
            if not self.config.sandbox_provider:
                raise HTTPException(422, "NOOA requires sandbox_access or a configured sandbox_provider")
            settings = dict(self.config.sandbox_config)
            # The provider's default labels come first; the config's own win. Without a time to live of its
            # own, the sandbox outlives the agent's time by a margin, so the provider reclaims one that
            # this server could not stop.
            metadata = {
                **resolve_provider_metadata(self.config.sandbox_provider, get_global_config_dict()),
                **(settings.pop("metadata", None) or {}),
            }
            spec = SandboxSpec(
                **{
                    "workdir": "/app",
                    "ttl_s": int(self.config.timeout + _OWNED_SANDBOX_TTL_MARGIN_S),
                    **settings,
                    "metadata": metadata,
                }
            )
            workdir, provider_ref = spec.workdir, self.config.sandbox_provider
        else:
            if not isinstance(body.sandbox_access.connection, DirectSandboxConnection):
                raise HTTPException(422, "NOOA requires direct SandboxAccess")
            if self.config.network_access != "inherit":
                raise AgentSeedRejectedError("NOOA network_access applies only to a sandbox it creates")
            workdir, provider_ref = body.sandbox_access.workdir, body.sandbox_access.connection.provider_config_ref
        # Everything that can be refused without a sandbox is refused first: nothing to clean up.
        accesses = self.effective_tool_accesses(body)
        direct = [a for a in accesses if isinstance(a, DirectHTTPToolAccess)]
        if len(direct) > 1:
            raise HTTPException(422, "NOOA supports at most one direct HTTP tool grant")
        mcp_servers = _mcp_grants(
            [a for a in accesses if isinstance(a, MCPToolAccess)], transports=self.config.task_mcp_transports
        )
        provider_config = resolve_provider_config(provider_ref, get_global_config_dict())
        # The worker in the container dials the model server: a loopback URL would make every
        # call fail inside a remote sandbox and the episode score 0 without a visible error.
        try:
            assert_model_url_reachable_from_sandbox(
                self.resolve_model_base_url(self.config.model_server.name),
                provider_name=next(iter(provider_config), None),
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        provider = create_provider(provider_config)
        if owns:
            try:
                # A stdio server runs inside the sandbox and has no address to allow.
                addressed = [grant for grant in mcp_servers.values() if "url" in grant]
                tools = [str(access.base_url) for access in direct]
                tools += [grant["url"] for grant in addressed]
                required = [str(access.base_url) for access in direct if access.required]
                required += [grant["url"] for grant in addressed if grant["required"]]
                spec = restrict_sandbox_network(
                    spec,
                    network_access=self.config.network_access,
                    provider=provider,
                    # The worker's calls carry the rollout's own path; the host is what the rule allows.
                    model_base_url=self.resolve_model_base_url(self.config.model_server.name, trace_context=False),
                    tool_urls=tools,
                    required_tool_urls=required,
                )
            except BaseException:
                await provider.aclose()  # no sandbox owns the provider yet
                raise
        state = NOOASession(
            request=body,
            owns_sandbox=owns,
            workdir=workdir,
            tool_access=direct[0] if direct else None,
            mcp_servers=mcp_servers,
        )

        def created(sandbox: AsyncSandbox) -> None:
            # From here the container exists: this session owns stopping it, also if start fails later.
            state.sandbox = sandbox

        try:
            if owns:
                await AsyncSandbox(provider).start(spec, take_ownership=created)
            else:
                state.sandbox = await AsyncSandbox.connect(
                    body.sandbox_access.connection.descriptor, provider=provider
                )
        except BaseException as error:
            if state.sandbox is None:
                await provider.aclose()
                raise
            # The container was created and start failed after that (a file upload, say). Stop it; if that
            # fails too, hand the state to the base server so its close path retries, as below.
            try:
                await self._release(state)
            except BaseException:
                raise AgentSessionSetupError(state, error=error) from error
            raise
        try:
            await self._prepare(state)
        except BaseException as error:
            # The container is up; release it. If that fails too, hand the state to the base
            # server so its close path retries the release instead of leaking the sandbox.
            try:
                await self._release(state)
            except BaseException:
                raise AgentSessionSetupError(state, error=error) from error
            raise
        return state

    async def _prepare(self, state: NOOASession) -> None:
        """Stage the runtime and the session directory in a sandbox that is already running."""
        sandbox = state.sandbox
        assert sandbox is not None
        if state.owns_sandbox:
            await sandbox.exec(f"mkdir -p -- {shlex.quote(state.workdir)}", cwd="/", timeout_s=30)
        if self.config.runtime_python is None:
            state.runtime_python = await stage_runtime(
                sandbox, self.config, timeout_s=self.config.runtime_install_timeout
            )
        state.session = SandboxSession(
            sandbox=sandbox,
            session_dir=f"/tmp/nemo-gym-nooa/{uuid4().hex}",
            workdir=state.workdir,
            harness="NOOA",
            owns_sandbox=state.owns_sandbox,
        )
        await sandbox.exec(f"mkdir -p -- {shlex.quote(state.session.session_dir)}", cwd="/", timeout_s=30)
        state.import_paths = await stage_import_paths(
            sandbox, self.config.agent_sources, f"{state.session.session_dir}/sources"
        )
        if not state.owns_sandbox:
            # A sandbox an environment server seeded may hold the task's own tool declarations.
            context = await read_task_context(sandbox)
            state.mcp_servers = task_tool_context(
                state.mcp_servers, context, transports=self.config.task_mcp_transports
            )
            state.task_context = context or None

    async def _release(self, state: NOOASession) -> None:
        """Stop the harness if one ran, then stop an owned sandbox or disconnect a borrowed one."""
        if state.execution is not None and not state.execution.done():
            # The activation is given `close_timeout` to end. The close does not depend on it: closing the
            # session below stops the worker's process group.
            state.execution.cancel()
            await asyncio.wait({state.execution}, timeout=self.config.close_timeout)
        if state.session is not None:
            await state.session.close(timeout=self.config.close_timeout)
            if state.episode is None and isinstance(state.session.artifacts, GymEpisode):
                state.episode = state.session.artifacts
        elif state.sandbox is not None:
            # A seed that failed before the worker's session was opened: there is only the sandbox to release.
            await (state.sandbox.stop() if state.owns_sandbox else state.sandbox.disconnect())

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        assert isinstance(state, NOOASession)
        async with state.lock:
            state.closing = True
        await self._release(state)
        cookies = None
        if state.tool_access is not None:
            cookies = (
                dict(state.episode.resource_cookies) if state.episode is not None else dict(state.tool_access.cookies)
            )
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=self._evidence(state),
            resources_cookies=cookies,
            # A seed that failed before the worker's session was opened started no harness process to
            # confirm, so the close reports nothing rather than a guess.
            cleanup_confirmed=state.session.cleanup_confirmed if state.session is not None else None,
        )

    # -- activation -------------------------------------------------------------------------------

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        session_id = self._agent_session_id_from_request(request)
        if session_id is None:
            raise AgentSessionConflictError("NOOA requires an agent session")
        state = self._require_agent_session(session_id)
        assert isinstance(state, NOOASession)
        if request.path_params.get("rollout_id") != state.request.episode_id.capture_key:
            raise AgentSessionConflictError("Agent session does not match the rollout route")
        if body.tools and state.tool_access is None:
            raise HTTPException(422, "Resource tools require a direct HTTP grant")
        # A request NOOA cannot run is a terminal 422, never a cached activation.
        task, media = _task(body)
        self._check_media(media)
        route = self.url_path_for_request("/v1/responses", request)
        async with state.lock:
            if state.closing:
                raise AgentSessionConflictError("Agent session is closing")
            key = (body.model_copy(deep=True), route)
            if state.activation_key is not None and state.activation_key != key:
                raise AgentSessionConflictError("Session already has another activation")
            if state.execution is None:
                state.activation_key = key
                state.task_media = media
                state.execution = asyncio.create_task(self._execute(state, task, body, route))
            execution = state.execution
        return await asyncio.shield(execution)

    def _model_url(self, route: str) -> str:
        """The model server URL NOOA calls for this rollout.

        ``route`` carries the rollout prefix, the training segment and the sampling segment the request
        arrived with. The trace segment, present while traces export, goes after them and before the API
        version: the model server refuses a prefix whose segments are out of order.
        """
        base = self.resolve_model_base_url(self.config.model_server.name, trace_context=False).removesuffix("/v1")
        return base + route.removesuffix("/v1/responses") + trace_context_path_segment() + "/v1"

    async def _execute(
        self, state: NOOASession, task: str, body: NeMoGymResponseCreateParamsNonStreaming, route: str
    ) -> NeMoGymResponse:
        budget = resolve_agent_timeout(body.metadata, ceiling=self.config.timeout)
        try:
            state.episode = await self._run_sandboxed(state, task, self._model_url(route), budget, body)
        except TimeoutError as error:
            state.failure = "timeout_exceeded"
            raise HTTPException(504, f"NOOA agent exceeded its time budget: {error}") from error
        except Exception as error:
            state.failure = f"{type(error).__name__}: {error}"
            raise
        captured = f"/{TOKEN_CAPTURE_PATH_SEGMENT}/" in route
        return self._response(state.episode, body, state.request.episode_id.capture_key, captured=captured)

    def _check_media(self, media: list[MediaFile]) -> None:
        """Refuse a task with images for a model that was not declared to take them: it would be a different task."""
        if media and "image" not in self.config.media_inputs:
            raise HTTPException(
                422,
                f"The task carries {len(media)} image(s), but this run declares media_inputs="
                f"{list(self.config.media_inputs)}; add `image` for a model that takes images",
            )

    def _sampling(self, body: NeMoGymResponseCreateParamsNonStreaming) -> dict[str, Any]:
        """The sampling fields for every model call: the declared settings, unless the request sets its own."""
        declared: dict[str, Any] = {
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_output_tokens": self.config.max_output_tokens,
        }
        if self.config.reasoning_effort != "none":
            declared["reasoning"] = {"effort": self.config.reasoning_effort}
        requested = body.model_dump(include=set(_REQUEST_SAMPLING_FIELDS), exclude_none=True, mode="json")
        return {**declared, **requested}

    def _payload(
        self, state: NOOASession, task: str, model_url: str, body: NeMoGymResponseCreateParamsNonStreaming
    ) -> dict[str, Any]:
        """What ``nooa_bench.gym_worker`` needs for one episode."""
        return {
            "payload_version": PAYLOAD_VERSION,
            "task": task,
            "agent": self.config.agent,
            # Gym's model server holds every request; the result need not repeat them.
            "omit_requests": True,
            "agent_kwargs": self.config.agent_kwargs,
            "context_window": self.config.context_window,
            "replay_reasoning": self.config.replay_reasoning,
            "media_inputs": list(self.config.media_inputs),
            "sampling": self._sampling(body),
            "model_url": model_url,
            "max_policy_calls": self.config.max_policy_calls,
            "model_call": {
                "read_timeout_seconds": self.config.model_call_timeout
                or resolve_agent_timeout(body.metadata, ceiling=self.config.timeout),
                "retries": self.config.model_call_retries,
            },
            "shell_timeout_seconds": self.config.shell_timeout_seconds,
            "workdir": state.workdir,
            "tools": _tool_schemas(body),
            "tool_access": {
                "base_url": str(state.tool_access.base_url),
                "headers": dict(state.tool_access.headers),
                "cookies": dict(state.tool_access.cookies),
            }
            if state.tool_access
            else None,
            "mcp_servers": state.mcp_servers or None,
            # Task information, whole and uninterpreted: what the environment server left in the sandbox, and
            # the task row's own metadata. NOOA's worker decides what each field means for the agent.
            "task_context": state.task_context,
            "task_metadata": dict(body.metadata) if body.metadata else None,
        }

    async def _run_sandboxed(
        self,
        state: NOOASession,
        task: str,
        model_url: str,
        budget: float,
        body: NeMoGymResponseCreateParamsNonStreaming,
    ) -> GymEpisode:
        session = state.session
        assert session is not None and state.sandbox is not None
        python = state.runtime_python or self.config.runtime_python
        assert python is not None
        inputs, result = f"{session.session_dir}/input.json", f"{session.session_dir}/result.json"

        artifacts = f"{session.session_dir}/artifacts" if self.config.artifacts_dir else None

        async def stage() -> SandboxCommand:
            payload = self._payload(state, task, model_url, body)
            # The task's media, written into the sandbox the way every Gym harness gets them.
            paths = await stage_media(state.sandbox, state.task_media)
            payload["task_media"] = [
                {"path": path, "media_type": file.media_type}
                for path, file in zip(paths, state.task_media, strict=True)
            ]
            if artifacts:
                payload.update(self._artifact_settings(artifacts))
            await upload_text(state.sandbox, path=inputs, text=json.dumps(payload))
            return SandboxCommand(argv=worker_argv(python, state.import_paths, inputs, result))

        async def collect() -> GymEpisode:
            # A worker stopped at its budget checkpoints the episode it has (stop reason
            # `timeout_exceeded`) during the supervisor's TERM grace; one that left nothing behind
            # is an infrastructure failure, and the supervisor's receipt says which.
            try:
                episode = read_episode(await read_text(state.sandbox, path=result))
            except Exception as error:
                log = (await session.read_output_log())[-4000:]
                if session.cleanup["timed_out"]:
                    raise TimeoutError(f"NOOA worker was stopped at its {budget:.0f}s budget; tail: {log}") from error
                if isinstance(error, (ValueError, KeyError, TypeError)):
                    # The file is there and cannot be read as a result: say what is wrong with it.
                    raise RuntimeError(
                        f"NOOA worker left a result this agent cannot read ({type(error).__name__}: {error}); "
                        f"output log tail: {log}"
                    ) from error
                raise RuntimeError(f"NOOA worker exited without a result; output log tail: {log}") from error
            _check_payload_version(episode)
            # Copied out before the checks below, which refuse a result by raising: the trace and the session
            # records are what explain a run that is not graded. The copy records its own failure and never
            # raises, so it cannot stand in for a refusal.
            if artifacts:
                await self._collect_artifacts(state, artifacts)
            _check_task_skills_reached_the_agent(episode, state.task_context)
            # The supervisor's receipt is the authority on budget stops: a `timeout_exceeded` result it
            # does not vouch for (a stop the worker was not asked for, or a forged file) is not gradable.
            if episode.stop_reason == "timeout_exceeded" and not session.cleanup["timed_out"]:
                raise RuntimeError(
                    "NOOA worker reported a budget stop, but the supervisor did not stop it at the budget"
                )
            # A result of a worker that was stopped or killed under a benchmark policy never reached the
            # policy's final check. The policy's own receipt is read before such a result is graded.
            if episode.stop_reason in ("checkpoint", "timeout_exceeded") and _under_a_benchmark_policy(episode):
                try:
                    receipt = await read_text(state.sandbox, path=f"{result}.atom-policy.json")
                except Exception as error:
                    raise RuntimeError(
                        "NOOA's worker was stopped under a benchmark policy and its policy receipt cannot be read "
                        f"({type(error).__name__}: {error}), so the run is not graded"
                    ) from error
                _check_policy_receipt(receipt)
            # A checkpoint that was never replaced: the worker was killed without warning.
            episode = _settle_checkpoint(episode, timed_out=bool(session.cleanup["timed_out"]))
            # Checked once the stop is settled, so a checkpoint that became a budget stop is covered too.
            _check_cleanup_of_a_stopped_run(episode)
            return episode

        return await session.execute(
            stage_activation=stage, collect=collect, timeout=budget, close_timeout=self.config.close_timeout
        )

    def _artifact_settings(self, directory: str) -> dict[str, Any]:
        """The payload fields that make the worker leave its own records in ``directory`` of the sandbox."""
        settings: dict[str, Any] = {
            "artifacts_dir": directory,
            "trace_jsonl": self.config.artifact_trace_jsonl,
            "atif": self.config.artifact_atif,
        }
        if self.config.artifact_sessions:
            # A folder the agent is given is left as it is when the task ends, so it is still there
            # when the artifacts are copied out.
            settings["agent_kwargs"] = {**self.config.agent_kwargs, "sessions_dir": f"{directory}/sessions"}
        return settings

    async def _collect_artifacts(self, state: NOOASession, directory: str) -> None:
        """Copy NOOA's trace files out of the sandbox. A failure is recorded as a gap, never as the run's failure."""
        assert state.sandbox is not None and self.config.artifacts_dir is not None
        target = self.config.artifacts_dir / state.request.episode_id.capture_key
        archive = f"{directory}.tar.gz"
        # The copy runs while the session collects the worker's result, which has `close_timeout` in all.
        # It gets half of that: a copy that is slower is given up and recorded, and the result is kept.
        bound = self.config.close_timeout / 2
        try:
            async with asyncio.timeout(bound):
                packed = await state.sandbox.exec(
                    f"tar -czf {shlex.quote(archive)} -C {shlex.quote(directory)} .", cwd="/", timeout_s=bound
                )
                if packed.return_code != 0 or packed.error_type is not None:
                    raise RuntimeError(packed.error_type or packed.stderr or "tar failed")
                with tempfile.TemporaryDirectory(prefix="nemo-gym-nooa-artifacts-") as scratch:
                    local = Path(scratch) / "artifacts.tar.gz"
                    await state.sandbox.download(archive, local)
                    target.mkdir(parents=True, exist_ok=True)
                    with tarfile.open(local) as bundle:
                        bundle.extractall(target, filter="data")
        except TimeoutError:
            state.artifact_failure = f"TimeoutError: the copy took longer than {bound:.0f} s"
        except Exception as error:
            state.artifact_failure = f"{type(error).__name__}: {error}"

    # -- projection -------------------------------------------------------------------------------

    def _response(
        self,
        episode: GymEpisode,
        body: NeMoGymResponseCreateParamsNonStreaming,
        rollout_id: str,
        *,
        captured: bool = False,
    ) -> NeMoGymResponse:
        output = list(episode.output_items)
        if captured:
            # The model server recorded every call's token ids for training. Token ids on these items
            # would make Gym keep them as they are, covering only part of the rollout, instead of
            # rebuilding the verified chain of calls from its own records.
            output = [
                {key: value for key, value in item.items() if key not in TOKEN_FIELDS}
                if isinstance(item, dict)
                else item
                for item in output
            ]
        last = output[-1] if output else None
        if episode.return_value is not None and not (isinstance(last, dict) and last.get("type") == "message"):
            output.append(
                NeMoGymResponseOutputMessage(
                    id="nooa_fallback",
                    content=[NeMoGymResponseOutputText(annotations=[], text=_final_text(episode.return_value))],
                ).model_dump(mode="json")
            )
        completed = [c for c in episode.model_calls if c.response and (c.status_code or 500) < 400]
        usages = [c.response["usage"] for c in completed if c.response.get("usage")]
        if not completed:
            usage = _zero_usage()  # a rollout with no finished response has a known zero total
        elif len(usages) == len(completed):
            usage = NeMoGymResponseUsage.sum_from_list([NeMoGymResponseUsage.model_validate(u) for u in usages])
        else:
            usage = None  # the provider omitted usage: counts are unknown, never invented
        status, error = "completed", None
        if episode.stop_reason in _INCOMPLETE_STOP_REASONS:
            status = "incomplete"
        elif episode.stop_reason != "completed":
            status, error = "failed", {"code": "server_error", "message": episode.error or episode.stop_reason}
        # A run that ended on a refused model request says so: the Environment Server classifies the
        # failure from this outcome and the upstream HTTP status, not from the agent's HTTP 200.
        outcome: dict[str, str] = {}
        last_call = episode.model_calls[-1] if episode.model_calls else None
        if status == "failed" and last_call is not None and (last_call.status_code or 0) >= 400:
            upstream = (last_call.response or {}).get("error")
            if isinstance(upstream, dict) and upstream.get("message"):
                error = {"code": "server_error", "message": str(upstream["message"])}
            outcome = {
                AGENT_OUTCOME_METADATA_KEY: AgentOutcome(
                    failure_kind=MODEL_REQUEST_ERROR, status_code=last_call.status_code
                ).model_dump_json(exclude_none=True)
            }
        elif status == "incomplete":
            outcome = {
                AGENT_OUTCOME_METADATA_KEY: AgentOutcome(
                    failure_kind=_LIMIT_KINDS[episode.stop_reason]
                ).model_dump_json(exclude_none=True)
            }
        elif status == "failed":
            # The agent or its worker broke: a worker that was killed without warning, an error the agent
            # raised, a result the benchmark policy refused. What the sandbox holds is not the agent's answer
            # to the task, so it must not be graded. A failed response that states no outcome is graded as it
            # is, which scores such a rollout 0; stating the outcome makes the Environment Server apply its
            # failure policy instead.
            outcome = {
                AGENT_OUTCOME_METADATA_KEY: AgentOutcome(failure_kind="unknown").model_dump_json(exclude_none=True)
            }
        return NeMoGymResponse.model_validate(
            {
                # The root agent's last model response: Gym attributes the rollout's final answer to the
                # tokens of that call, which training needs.
                "id": episode.terminal_response_id or f"nooa-{rollout_id}",
                "created_at": time(),
                "model": body.model or "nooa",
                "object": "response",
                "output": output,
                "status": status,
                "error": error,
                "tools": _tool_schemas(body),
                "tool_choice": body.tool_choice,
                "parallel_tool_calls": body.parallel_tool_calls,
                "usage": usage.model_dump() if usage is not None else None,
                "metadata": {
                    "harness_execution": self.config.execution_mode,
                    **{f"harness_{key}": value for key, value in episode.runtime.items()},
                    **outcome,
                },
            }
        )

    def _evidence(self, state: NOOASession) -> AgentObservationBundle:
        """Observations only. Gym joins the model server's capture to these invocations by
        the x-session-id each call carried and derives the turns from it, so the harness
        neither restates model calls nor builds a trajectory of its own."""
        episode = state.episode
        gaps: list[ObservationGap] = []
        if episode is None:
            gaps.append(ObservationGap(code="observation_capture_failed", detail=state.failure or "no activation ran"))
            return AgentObservationBundle(schema_version="2.0", source="nooa", gaps=gaps)
        if episode.error:
            gaps.append(ObservationGap(code=episode.stop_reason, detail=episode.error))
        if state.artifact_failure:
            gaps.append(ObservationGap(code="trace_artifacts_unavailable", detail=state.artifact_failure))
        status = (
            "completed"
            if episode.stop_reason == "completed"
            else "incomplete"
            if episode.stop_reason in _INCOMPLETE_STOP_REASONS
            else "failed"
        )
        ordered = [
            *(c.invocation_id for c in episode.model_calls),
            *(t.invocation_id for t in episode.tool_calls),
        ] or ["root"]
        invocation_ids = list(dict.fromkeys(ordered))
        # A run the supervisor stopped at the agent's time budget says so the way Gym's other
        # harnesses do, so rollout health counts a timeout and not a failed model call.
        error_type = "timeout" if episode.stop_reason == "timeout_exceeded" else None
        invocations = {
            i: AgentInvocation(invocation_id=i, status=status, stop_reason=episode.stop_reason, error_type=error_type)
            for i in invocation_ids
        }
        invocations[invocation_ids[0]].conversation = episode.conversation
        tools = [
            ToolCallObservation(
                invocation_id=t.invocation_id,
                tool_call_id=t.tool_call_id,
                tool_name=t.name,
                started_at=t.started_at,
                completed_at=t.completed_at or None,
                duration_ms=max(0.0, (t.completed_at - t.started_at) * 1000) if t.completed_at else None,
                timing_source="harness",
                status=t.status if t.status in {"completed", "failed"} else "incomplete",
            )
            for t in episode.tool_calls
        ]

        # Every collapse of an agent's history is a compaction event: a summarizer's (with its helper
        # model call, which Gym joins by the served response id and never counts as a policy turn),
        # the agent's own `self.events.collapse()`, or a runtime policy.
        def helper(response_id: str) -> list[ModelCallRef]:
            return [ModelCallRef(model_ref=self.config.model_server, response_id=response_id)]

        # A summary may take more than one helper call: an answer the summarizer could not use, then a
        # retry. An unused helper call belongs to the summary of the next helper call when no policy call
        # started between them; it is listed with that summary's model calls, not as a summary of its own.
        applied = {c.helper_response_id for c in getattr(episode, "compactions", [])}
        policy_starts = sorted(
            c.started_at for c in episode.model_calls if getattr(c, "purpose", "policy") == "policy"
        )
        helpers = sorted(
            (
                c
                for c in episode.model_calls
                if getattr(c, "purpose", "policy") == "compaction" and c.response and c.response.get("id")
            ),
            key=lambda c: c.started_at,
        )
        earlier_attempts: dict[str, list[str]] = {}
        unused = []
        pending: list[str] = []
        for call, following in zip(helpers, [*helpers[1:], None]):
            response_id = str(call.response["id"])
            if response_id in applied:
                earlier_attempts[response_id], pending = pending, []
            elif following is not None and not any(
                call.started_at < start < following.started_at for start in policy_starts
            ):
                pending.append(response_id)
            else:
                unused.append((call, [*pending, response_id]))
                pending = []

        compactions = [
            ContextCompactionObservation(
                invocation_id=c.invocation_id,
                trigger=c.trigger,
                outcome="completed",
                observed_at=c.at,
                summary=c.summary,
                model_calls=[
                    ref
                    for response_id in [*earlier_attempts.get(c.helper_response_id, []), c.helper_response_id]
                    for ref in helper(response_id)
                ]
                if c.helper_response_id
                else [],
            )
            for c in getattr(episode, "compactions", [])
        ]
        # A summary that was never applied still is not a policy turn. It is "aborted" when the run ended
        # before it could be applied (no policy call started after it), and "failed" when the agent went on
        # without it.
        compactions += [
            ContextCompactionObservation(
                invocation_id=call.invocation_id,
                trigger="automatic",
                outcome="failed" if policy_starts and policy_starts[-1] > (call.completed_at or 0.0) else "aborted",
                observed_at=call.completed_at,
                model_calls=[ref for response_id in response_ids for ref in helper(response_id)],
            )
            for call, response_ids in unused
        ]
        return AgentObservationBundle(
            schema_version="2.0", source="nooa", records=[*invocations.values(), *tools, *compactions], gaps=gaps
        )


_NOOA_PACKAGES = ("nooa", "nooa-cli", "nooa-bench", "nooa-atom")
# Where each NOOA package lives in NOOA's repository.
_NOOA_PACKAGE_FOLDERS = {
    "nooa": "",
    "nooa-cli": "packages/nooa-cli",
    "nooa-bench": "packages/nooa-bench",
    "nooa-atom": "packages/nooa-atom",
}


def _installed_requirement(package: str) -> str | None:
    """The requirement that installs ``package`` as this server has it, or None when it is not installed.

    NOOA is installed from a commit, an archive or a local checkout, not an index, so the requirement is the
    direct reference the installer recorded.
    """
    try:
        distribution = importlib.metadata.distribution(package)
    except importlib.metadata.PackageNotFoundError:
        return None
    recorded = distribution.read_text("direct_url.json")
    if recorded is None:
        return f"{package}=={distribution.version}"
    origin = json.loads(recorded)
    url = origin["url"]
    if "vcs_info" in origin:
        url = f"{origin['vcs_info']['vcs']}+{url}@{origin['vcs_info']['commit_id']}"
    if origin.get("subdirectory"):
        url = f"{url}#subdirectory={origin['subdirectory']}"
    return f"{package} @ {url}"


def _local_source_state() -> str | None:
    """A digest of the NOOA source for packages installed from a local checkout, or None when there are none.

    A requirement such as ``nooa @ file:///checkout`` stays the same when the checkout changes, so the runtime
    cache would keep serving the code it was first built from. The digest covers the checked-out commit and
    every uncommitted change.
    """
    states: list[str] = []
    for package in _NOOA_PACKAGES:
        try:
            recorded = importlib.metadata.distribution(package).read_text("direct_url.json")
        except importlib.metadata.PackageNotFoundError:
            continue
        origin = json.loads(recorded) if recorded else {}
        if "dir_info" not in origin or not str(origin.get("url", "")).startswith("file://"):
            continue
        directory = unquote(urlsplit(origin["url"]).path)
        for arguments in (["rev-parse", "HEAD"], ["status", "--porcelain"], ["diff", "HEAD"]):
            try:
                result = subprocess.run(
                    ["git", "-C", directory, *arguments], capture_output=True, text=True, errors="replace", timeout=120
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                raise RuntimeError(f"Cannot read the state of the NOOA checkout at {directory}: {error}") from error
            if result.returncode != 0:
                raise RuntimeError(
                    f"Cannot read the state of the NOOA checkout at {directory}: {result.stderr.strip()[:300]}"
                )
            states.append(result.stdout)
    return hashlib.sha256("\0".join(states).encode()).hexdigest()[:16] if states else None


def source_requirements(nooa: NOOASource | None, agents: tuple[AgentSource, ...]) -> tuple[str, ...]:
    """The requirements that install the configured sources: NOOA's packages, then each agent package.

    Without ``nooa`` the NOOA packages are the ones this server has installed. Every requirement names a
    commit, so one config always installs the same code.
    """
    if nooa is None:
        requirements = list(filter(None, map(_installed_requirement, _NOOA_PACKAGES)))
    else:
        base = f"git+{nooa.repository}@{nooa.commit}"
        requirements = [
            f"{package} @ {base}" + (f"#subdirectory={folder}" if folder else "")
            for package, folder in _NOOA_PACKAGE_FOLDERS.items()
        ]
    for source in agents:
        base = f"git+{source.repository}@{source.commit}"
        requirements += [
            f"{name} @ {base}" + (f"#subdirectory={folder}" if folder else "")
            for name, folder in source.packages.items()
        ]
    return tuple(requirements)


@functools.cache
def _runtime(
    requirements: tuple[str, ...], overrides: tuple[str, ...], constraints: tuple[str, ...] | None
) -> SandboxPythonRuntime:
    return SandboxPythonRuntime(
        harness="nooa",
        requirements=requirements,
        import_check="import nooa_bench.gym_worker",
        overrides=overrides,
        constraints=constraints,
    )


def nooa_runtime(config: NOOAAgentConfig | None = None) -> SandboxPythonRuntime:
    """NOOA's private Python for a task sandbox.

    By default it holds the NOOA packages this server runs, at the versions of this server's environment.
    With ``nooa_source`` or an agent source that installs packages, it holds those commits instead. Their
    dependencies may differ from this server's, so they are held to ``runtime_constraints`` when the config
    gives them and resolved at build time when it does not.
    """
    nooa = config.nooa_source if config else None
    agents = config.agent_sources if config else ()
    if nooa is None and not any(source.packages for source in agents):
        state = _local_source_state()
        # An override file may hold comments; this one changes the runtime's cache key with the checkout.
        overrides = (f"# NOOA local checkout state {state}",) if state else ()
        return _runtime(source_requirements(None, ()), overrides, None)
    constraints = config.runtime_constraints if config.runtime_constraints is not None else ()
    return _runtime(source_requirements(nooa, agents), (), tuple(constraints))


async def stage_runtime(sandbox: AsyncSandbox, config: NOOAAgentConfig | None = None, *, timeout_s: float) -> str:
    """Install NOOA's runtime in the sandbox unless it is there already; return its interpreter.

    Gym builds the runtime on this host for the sandbox's architecture and C library, so the sandbox needs no
    network and no Python of its own.
    """
    runtime = nooa_runtime(config)
    # A NOOA checkout names its sibling packages as uv workspace sources, which uv installs as links back
    # to the checkout. Those links point nowhere inside a sandbox, so the build must ignore sources and
    # copy every package from the requirement this server recorded.
    os.environ.setdefault("UV_NO_SOURCES", "1")
    if not await runtime.is_installed(sandbox):
        await runtime.install(sandbox, timeout_s=timeout_s)
    return runtime.python


_CHECKOUT_LOCKS: dict[str, asyncio.Lock] = {}


def _source_cache() -> Path:
    return Path(os.environ.get("NEMO_GYM_NOOA_SOURCE_CACHE") or Path(tempfile.gettempdir()) / "nemo-gym-nooa-sources")


def _git(directory: Path, *arguments: str) -> None:
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), *arguments], capture_output=True, text=True, errors="replace", timeout=600
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"git {arguments[0]} failed: {type(error).__name__}") from error
    if result.returncode != 0:
        raise RuntimeError(f"git {arguments[0]} failed: {result.stderr.strip()[-300:]}")


def _fetch_checkout(repository: str, commit: str, target: Path) -> None:
    """Fetch ``commit`` of ``repository`` into ``target``; it appears there whole or not at all."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".fetch-") as scratch:
        work = Path(scratch) / "checkout"
        work.mkdir()
        _git(work, "init", "--quiet")
        try:
            _git(work, "fetch", "--quiet", "--depth", "1", repository, commit)
            _git(work, "checkout", "--quiet", "--detach", "FETCH_HEAD")
        except RuntimeError:
            # A server that does not hand out a commit by its id: fetch its branches and tags, then ask.
            _git(work, "fetch", "--quiet", "--tags", repository, "+refs/heads/*:refs/remotes/origin/*")
            _git(work, "checkout", "--quiet", "--detach", commit)
        try:
            work.rename(target)
        except OSError:
            if not target.is_dir():  # another process published the same commit first
                raise


async def checkout(source: AgentSource) -> Path:
    """A host folder that holds ``source``'s repository at its commit, fetched once and kept."""
    key = hashlib.sha256(f"{source.repository}\0{source.commit}".encode()).hexdigest()[:16]
    target = _source_cache() / f"{key}-{source.commit[:12]}"
    async with _CHECKOUT_LOCKS.setdefault(key, asyncio.Lock()):
        if not target.is_dir():
            await asyncio.to_thread(_fetch_checkout, source.repository, source.commit, target)
    return target


async def stage_import_paths(sandbox: AsyncSandbox, sources: tuple[AgentSource, ...], directory: str) -> list[str]:
    """Copy every source's ``import_paths`` folders into the sandbox; return where they are, in order."""
    staged: list[str] = []
    for number, source in enumerate(sources):
        if not source.import_paths:
            continue
        root = await checkout(source)
        for folder in source.import_paths:
            local = root / folder
            if not local.is_dir():
                raise HTTPException(
                    422, f"agent source {source.repository} at {source.commit[:12]} has no folder {folder!r}"
                )
            # A repository can make the folder a link to anywhere this server can read. Only what the
            # checkout itself holds goes into the task sandbox.
            if not local.resolve().is_relative_to(root.resolve()):
                raise HTTPException(
                    422,
                    f"agent source {source.repository} at {source.commit[:12]}: folder {folder!r} is a link "
                    "to a place outside the repository",
                )
            target = f"{directory}/{number}-{len(staged)}"
            await _copy_folder(sandbox, local, target)
            staged.append(target)
    return staged


def _pack_folder(folder: Path, archive: Path) -> None:
    """Archive ``folder``'s content without its Git history. Links are stored as links, never followed."""
    with tarfile.open(archive, "w:gz") as bundle:
        for child in sorted(folder.iterdir()):
            if child.name != ".git":
                bundle.add(child, arcname=child.name)


async def _copy_folder(sandbox: AsyncSandbox, folder: Path, target: str) -> None:
    """Copy ``folder``'s content to ``target`` in the sandbox, as the user the worker runs as.

    The session directory belongs to that user, so nothing here needs root, and a sandbox that cannot switch
    users takes the files the same way.
    """
    remote = f"{target}.tar.gz"
    with tempfile.TemporaryDirectory(prefix="nemo-gym-nooa-source-") as scratch:
        archive = Path(scratch) / "source.tar.gz"
        await asyncio.to_thread(_pack_folder, folder, archive)
        await sandbox.exec(f"mkdir -p -- {shlex.quote(target)}", cwd="/", timeout_s=30)
        await sandbox.upload(archive, remote)
    unpacked = await sandbox.exec(
        f"tar -xzf {shlex.quote(remote)} -C {shlex.quote(target)} && rm -f -- {shlex.quote(remote)}",
        cwd="/",
        timeout_s=600,
    )
    if unpacked.return_code != 0 or unpacked.error_type is not None:
        detail = unpacked.error_type or (unpacked.stderr or unpacked.stdout or "").strip()[-300:]
        raise RuntimeError(f"Could not copy the agent source {folder.name!r} into the sandbox: {detail}")


# Runs NOOA's worker with extra folders on the import path. The interpreter is isolated (-I), so
# PYTHONPATH and the task's own files cannot reach it. The folders go at the end of the path: a module
# in them never replaces one of Python's or of the runtime's packages (NOOA and its dependencies).
_WORKER_WITH_IMPORT_PATHS = (
    "import runpy, sys; n = int(sys.argv[1]); sys.path.extend(sys.argv[2 : 2 + n]); "
    "sys.argv = ['nooa_bench.gym_worker', *sys.argv[2 + n :]]; "
    "runpy.run_module('nooa_bench.gym_worker', run_name='__main__', alter_sys=True)"
)


def worker_argv(python: str, import_paths: list[str], inputs: str, result: str) -> list[str]:
    """The command that runs NOOA's worker for one episode."""
    if not import_paths:
        return [python, "-I", "-m", "nooa_bench.gym_worker", inputs, result]
    return [python, "-I", "-c", _WORKER_WITH_IMPORT_PATHS, str(len(import_paths)), *import_paths, inputs, result]


_EPISODE_RECORDS = {
    "model_calls": ModelCallRecord,
    "tool_calls": ToolCallRecord,
    "compactions": CompactionRecord,
}


def _known(cls: type, data: Any) -> Any:
    """``data`` with only the fields ``cls`` has, so a record a newer NOOA wrote more into still loads."""
    if not isinstance(data, dict):
        return data
    names = {item.name for item in dataclasses.fields(cls)}
    return {key: value for key, value in data.items() if key in names}


def read_episode(text: str) -> GymEpisode:
    """The episode a worker wrote, read by this server's NOOA.

    The NOOA in the sandbox may be another commit than this server's. Fields this server does not know are
    left out; a field it needs and the worker did not write fails here, naming it.
    """
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("the worker's result is not a JSON object")
    for name, record in _EPISODE_RECORDS.items():
        if isinstance(data.get(name), list):
            data[name] = [_known(record, item) for item in data[name]]
    try:
        return GymEpisode.from_json(json.dumps(_known(GymEpisode, data)))
    except TypeError as error:
        raise ValueError(
            f"the worker's result does not fit this server's NOOA ({error}): the NOOA in the sandbox is too "
            "old or too new for it"
        ) from error


def _tool_schemas(body: NeMoGymResponseCreateParamsNonStreaming) -> list[dict[str, Any]]:
    """The request's tool schemas as plain JSON objects; a request carries them as dicts or models."""
    return [
        tool if isinstance(tool, dict) else tool.model_dump(mode="json", exclude_none=True)
        for tool in body.tools or []
    ]


if __name__ == "__main__":
    NOOAAgent.run_webserver()
