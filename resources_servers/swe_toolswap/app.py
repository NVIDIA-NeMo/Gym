# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SWE tool swap: harness B's tools in an SWE task sandbox, after a history made with harness A's tools.

A row holds harness A's history (calls of A's tools and their outputs) under harness B's system message and B's
``tools``; ``responses_create_params.metadata.toolswap`` (JSON) names ``profile_a`` and ``profile_b``. The agent is
``simple_agent`` on its ``/run`` path, which posts each tool call to ``/<tool name>`` of this server.

``SweToolswapMixin`` goes before an SWE resources server class (one entry file per dataset, such as ``r2e_gym.py``):

- seed: the SWE server's own task sandbox; when ``toolswap.replay`` is set (a history that ends after A's edits), A's
  recorded calls are replayed with A's executors (``replay.py``) so the sandbox matches the history. A commit A made
  is undone with ``git reset --soft``, so its changes stay in the working tree the grade diffs.
- ``POST /{tool_name}``: runs the call with B's executor (``harness_tools.py``) in the session's sandbox. A name B does
  not offer gets B's own error text and runs nothing.
- verify: the SWE server's grade is the reward. A replay that did not reproduce A's recorded results, or a row whose
  tool-swap fields cannot be used, masks the rollout; neither fails the seed. The verify response also lists the
  reply's unoffered tool calls (``unoffered_tool_call_fields``), so a trainer can shape the advantage of the turns that
  made them; the reward does not depend on them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import posixpath
import shlex
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.sandbox import AsyncSandbox
from nemo_gym.server_runtime import (
    TOOL_ERROR_HEADER,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSessionLostError,
)
from resources_servers.swe_toolswap.harness_tools import (
    MAX_FILE_BYTES,
    PROFILES,
    ExecOutcome,
    ToolError,
    Workspace,
    undeclared_arguments,
)
from resources_servers.swe_toolswap.replay import replay


LOG = logging.getLogger(__name__)

REPLAY_MISMATCH = "swe_toolswap:replay_mismatch"


class SweToolswapConfigFields(BaseModel):
    tool_timeout_s: float = 600.0
    replay_timeout_s: float = 300.0


class UnofferedToolCall(BaseModel):
    """A function call in the reply that the row's ``tools`` do not offer as made.

    ``tool_not_offered``: no offered function has this name (exact match). ``argument_not_offered``: the function is
    offered, but the call passes argument names its ``parameters.properties`` do not declare (``arguments``).
    """

    output_index: int  # position of the call in response.output
    call_id: str
    name: str
    reason: Literal["tool_not_offered", "argument_not_offered"]
    arguments: list[str] = Field(default_factory=list)


class UnofferedToolCallFields(BaseModel):
    """Verify response fields that report the reply's unoffered tool calls. They do not change the reward."""

    tool_call_count: int = 0
    tool_not_offered_count: int = 0
    argument_not_offered_count: int = 0
    unoffered_tool_calls: list[UnofferedToolCall] = Field(default_factory=list)


def unoffered_tool_call_fields(body: BaseVerifyRequest) -> dict[str, Any]:
    """The ``UnofferedToolCallFields`` of a verify request, from its ``response.output`` and the row's ``tools``."""
    output = [item.model_dump() if isinstance(item, BaseModel) else item for item in body.response.output]
    return unoffered_tool_calls(output, body.responses_create_params.tools).model_dump()


def unoffered_tool_calls(
    output: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
) -> UnofferedToolCallFields:
    """Count the ``function_call`` items of ``output`` and list those ``tools`` (Responses API tools) do not offer."""
    offered = {tool["name"]: tool.get("parameters") or {} for tool in tools if tool.get("type") == "function"}
    fields = UnofferedToolCallFields()
    for index, item in enumerate(output):
        if item.get("type") != "function_call":
            continue
        fields.tool_call_count += 1
        name, call_id = item.get("name") or "", item.get("call_id") or ""
        if name not in offered:
            fields.unoffered_tool_calls.append(
                UnofferedToolCall(output_index=index, call_id=call_id, name=name, reason="tool_not_offered")
            )
            continue
        try:
            arguments = json.loads(item.get("arguments") or "{}")
        except json.JSONDecodeError:
            continue  # malformed arguments are the agent's or the tool's own error, not an unoffered call
        undeclared = undeclared_arguments(arguments, offered[name]) if isinstance(arguments, dict) else []
        if undeclared:
            fields.unoffered_tool_calls.append(
                UnofferedToolCall(
                    output_index=index, call_id=call_id, name=name, reason="argument_not_offered", arguments=undeclared
                )
            )
    reasons = [call.reason for call in fields.unoffered_tool_calls]
    fields.tool_not_offered_count = reasons.count("tool_not_offered")
    fields.argument_not_offered_count = reasons.count("argument_not_offered")
    return fields


class AsyncSandboxOps:
    """``harness_tools.SandboxOps`` over an ``AsyncSandbox``: file text goes through upload/download, not shell text.

    A file over ``MAX_FILE_BYTES`` is refused before it is downloaded; local temporary files are handled off the event
    loop. A sandbox command that fails raises ``ToolError``, which the tool answers as its error."""

    def __init__(self, sandbox: AsyncSandbox) -> None:
        self.sandbox = sandbox

    async def run(self, command: str, *, cwd: str | None, timeout_s: float) -> ExecOutcome:
        result = await self.sandbox.exec(command, cwd=cwd, timeout_s=timeout_s)
        code = result.return_code if result.error_type is None else None
        stderr = result.stderr or ""
        if code is not None and stderr.strip() == f"exit status {code}":
            stderr = ""  # the runtime's note of the exit code, which is reported anyway: not the command's output
        return ExecOutcome(result.stdout or "", stderr, code, result.error_type)

    async def _checked(self, command: str, what: str) -> ExecOutcome:
        out = await self.run(command, cwd=None, timeout_s=30)
        if out.return_code != 0:
            reason = out.stderr.strip() or out.error_type or f"exit {out.return_code}"
            raise ToolError(f"{what}: {reason}")
        return out

    async def read_bytes(self, path: str) -> bytes | None:
        quoted = shlex.quote(path)
        size = (await self._checked(f"if [ -f {quoted} ]; then stat -c %s {quoted}; fi", f"cannot read {path}")).stdout
        if not size.strip():
            return None  # not a file
        if not size.strip().isdigit() or int(size) > MAX_FILE_BYTES:
            raise ToolError(f"{path} is {size.strip()} bytes, over the {MAX_FILE_BYTES}-byte limit for reading a file")
        tmp = Path(await asyncio.to_thread(tempfile.mkdtemp))
        try:
            await self.sandbox.download(path, tmp / "file")
            return await asyncio.to_thread((tmp / "file").read_bytes)
        finally:
            await asyncio.to_thread(shutil.rmtree, tmp, True)

    async def write_bytes(self, path: str, data: bytes) -> None:
        # An upload lands as 0755: keep the file's mode (a new file gets 0644), or the patch carries a mode change.
        quoted = shlex.quote(path)
        folder = shlex.quote(posixpath.dirname(path) or ".")
        mode = await self._checked(
            f"mkdir -p {folder} && {{ stat -c %a {quoted} 2>/dev/null || true; }}", f"cannot write {path}"
        )
        tmp = Path(await asyncio.to_thread(tempfile.mkdtemp))
        try:
            await asyncio.to_thread((tmp / "file").write_bytes, data)
            await self.sandbox.upload(tmp / "file", path)
        finally:
            await asyncio.to_thread(shutil.rmtree, tmp, True)
        await self._checked(f"chmod {mode.stdout.strip() or '644'} {quoted}", f"cannot set the mode of {path}")


@dataclass
class ToolswapSession:
    profile_b: str | None  # None: the row names no harness this server has (the rollout is masked)
    workspace: Workspace  # one per episode: B's executors keep state across calls (the shell's directory)
    offered: list[str]
    schemas: dict[str, dict[str, Any]]
    mask_reason: str | None = None  # why the rollout is masked at verify: a replay mismatch or an unusable row


@dataclass(frozen=True)
class _ToolswapRow:
    profile_b: str | None
    offered: list[str]
    schemas: dict[str, dict[str, Any]]
    history: list[Any]
    profile_a: str | None = None
    replay: bool = False
    problem: str | None = None


def _toolswap_row(params: Mapping[str, Any]) -> _ToolswapRow:
    """B's profile and tools and A's replay plan from a row's ``responses_create_params``; never raises."""
    tools = params.get("tools") if isinstance(params.get("tools"), list) else []
    functions = [
        t for t in tools if isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("name"), str)
    ]
    offered = [tool["name"] for tool in functions]
    schemas = {tool["name"]: tool["parameters"] for tool in functions if isinstance(tool.get("parameters"), dict)}
    history = params.get("input") if isinstance(params.get("input"), list) else []
    metadata = params.get("metadata") if isinstance(params.get("metadata"), Mapping) else {}
    try:
        plan = json.loads(metadata.get("toolswap") or "{}")
    except (TypeError, ValueError):
        plan = None
    if not isinstance(plan, dict):
        return _ToolswapRow(None, offered, schemas, history, problem="metadata.toolswap is not a JSON object")
    profile_b = plan.get("profile_b") if plan.get("profile_b") in PROFILES else None
    row = _ToolswapRow(profile_b, offered, schemas, history, plan.get("profile_a"), bool(plan.get("replay")))
    for key in ("profile_b", "profile_a") if row.replay else ("profile_b",):
        if plan.get(key) not in PROFILES:
            return replace(row, problem=f"metadata.toolswap.{key} {plan.get(key)!r} is unknown")
    return row


def toolswap_row_params(body: BaseModel) -> Mapping[str, Any]:
    """The row's ``responses_create_params`` from a seed request; ValueError when the seed did not come from a /run."""
    params = getattr(body, "responses_create_params", None)
    if not isinstance(params, Mapping):
        raise ValueError("swe_toolswap seeds through an agent's /run only, with the row's responses_create_params")
    return params


class SweToolswapCore:
    """What every dataset entry shares: the session per seeded task, the tool route, the replay and the mask.

    A dataset's entry hooks it into the SWE server's own seed and verify; ``SweToolswapMixin`` does so for the servers
    that seed in ``_start_task_sandbox`` and grade in ``_verify(request, body)``.
    """

    config: SweToolswapConfigFields

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._toolswap_sessions: dict[str, ToolswapSession] = {}

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/{tool_name}")(self.run_tool)  # after the server's own routes, so those match first
        return app

    async def _start_toolswap_session(self, session_id: str, params: Mapping[str, Any], workdir: str) -> None:
        """Register the seeded task's tool-swap session and, for a replay row, replay A's calls into its sandbox."""
        for stale in [s for s in self._toolswap_sessions if s not in self._session_id_to_sandbox]:
            del self._toolswap_sessions[stale]  # sessions whose sandbox the server has already let go
        row = _toolswap_row(params)
        sandbox = AsyncSandboxOps(self._session_id_to_sandbox[session_id])
        session = ToolswapSession(
            profile_b=row.profile_b,
            workspace=Workspace(sandbox, workdir, command_timeout_s=self.config.tool_timeout_s),
            offered=row.offered,
            schemas=row.schemas,
            mask_reason=row.problem,
        )
        if row.replay and row.problem is None:  # A's history ends after edits: run A's calls in the fresh sandbox
            session.mask_reason = await self._replay_history(session_id, sandbox, row, workdir)
        self._toolswap_sessions[session_id] = session

    async def _replay_history(
        self, session_id: str, sandbox: AsyncSandboxOps, row: _ToolswapRow, workdir: str
    ) -> str | None:
        """Replay A's calls; return why the rollout must be masked, or None. A replay problem never fails the seed: a
        failed seed fails simple_agent's /run, and a trainer's collection then ends every rollout in flight."""
        try:
            head = await sandbox.run(f"git -C {shlex.quote(workdir)} rev-parse HEAD", cwd=None, timeout_s=60)
            result = await replay(
                sandbox, row.profile_a or "", row.history, workdir, timeout_s=self.config.replay_timeout_s,
                checks=False, skip_tests=True,
            )  # fmt: skip
            LOG.info("toolswap replay %s: %d calls, %d replayed, %d mismatches, %.1fs", session_id, result.n_calls,
                     result.n_replayed, result.n_mismatch, result.seconds)  # fmt: skip
            # A commit A made moves HEAD; an SWE server that diffs the work against HEAD would then grade without
            # A's changes. Moving HEAD back keeps them in the index and the working tree.
            before = head.stdout.strip() if head.return_code == 0 else ""
            now = await sandbox.run(f"git -C {shlex.quote(workdir)} rev-parse HEAD", cwd=None, timeout_s=60)
            if before and now.return_code == 0 and now.stdout.strip() != before:
                reset = await sandbox.run(
                    f"git -C {shlex.quote(workdir)} reset -q --soft {shlex.quote(before)}", cwd=None, timeout_s=60
                )
                if reset.return_code != 0:
                    return f"could not move HEAD back after replaying harness A's commits: {reset.stderr.strip()}"
            if not result.ok:
                first = result.first_mismatch or {}
                return (
                    f"replaying harness A's calls did not reproduce their recorded results: {result.n_mismatch} "
                    f"mismatches, first at call {first.get('index')} ({first.get('name')}: {first.get('kind')})"
                )
            return None
        except Exception as error:  # noqa: BLE001 - masked, see the docstring
            LOG.warning("toolswap replay %s failed: %s: %s", session_id, type(error).__name__, error)
            return f"replaying harness A's calls failed: {type(error).__name__}"

    async def run_tool(self, tool_name: str, request: Request) -> PlainTextResponse:
        session_id = request.session[SESSION_ID_KEY]
        session = self._toolswap_sessions.get(session_id)
        if session is None or session_id not in self._session_id_to_sandbox:
            raise ResourcesSessionLostError(f"No seeded tool-swap session for tool {tool_name!r}")
        arguments = (await request.body()).decode(errors="replace") or "{}"
        if session.profile_b is None:
            text, status = f"tool '{tool_name}' is not available: this task names no known harness", "error"
        else:
            text, status = await PROFILES[session.profile_b].call(
                session.workspace, tool_name, arguments, session.offered, session.schemas
            )
        # simple_agent records a tool result with this header as failed.
        return PlainTextResponse(text, headers={TOOL_ERROR_HEADER: "true"} if status != "ok" else None)

    def _toolswap_mask(self, session: ToolswapSession | None, result: BaseVerifyResponse) -> BaseVerifyResponse:
        if session is not None and session.mask_reason and not result.mask_sample:
            # The sandbox did not match A's history (or the row could not be set up), so the grade is not evidence.
            result.mask_sample, result.failure_kind = True, REPLAY_MISMATCH
            result.failure_reason = session.mask_reason
        return result


class SweToolswapMixin(SweToolswapCore):
    """Mix in before an SWE resources server class that seeds its task sandbox in ``_start_task_sandbox``, forgets
    it in ``_forget_task_sandbox_state`` and grades in ``_verify(request, body)``.

    Seeds only through an agent's ``/run`` (``legacy_agent`` + ``simple_agent``), whose seed request carries the row's
    ``responses_create_params``. An entry file also overrides ``verify`` to return the SWE server's verify response
    with ``UnofferedToolCallFields``.
    """

    async def _start_task_sandbox(self, session_id: str, body: BaseModel) -> str:
        params = toolswap_row_params(body)
        workdir = await super()._start_task_sandbox(session_id, body)
        await self._start_toolswap_session(session_id, params, workdir)
        return workdir

    def _forget_task_sandbox_state(self, session_id: str) -> None:
        super()._forget_task_sandbox_state(session_id)
        self._toolswap_sessions.pop(session_id, None)

    async def _verify(self, request: Request, body: BaseVerifyRequest) -> BaseVerifyResponse:
        session = self._toolswap_sessions.get(request.session[SESSION_ID_KEY])  # read before the grade forgets it
        return self._toolswap_mask(session, await super()._verify(request, body))
