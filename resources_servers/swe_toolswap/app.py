# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SWE tool swap: harness B's tools in an SWE task sandbox, after a history made with harness A's tools.

A row holds harness A's history (calls of A's tools and their outputs) under harness B's system message and B's
``tools``; ``responses_create_params.metadata.toolswap`` (JSON) names ``profile_a`` and ``profile_b``. The agent is
``simple_agent`` on its ``/run`` path, which posts each tool call to ``/<tool name>`` of this server.

``SweToolswapMixin`` goes before an SWE resources server class (one entry file per dataset, such as ``r2e_gym.py``):

- seed: the SWE server's own task sandbox; when ``toolswap.replay`` is set (a history that ends after A's edits), A's
  recorded calls are replayed with A's executors (``replay.py``) so the sandbox matches the history.
- ``POST /{tool_name}``: runs the call with B's executor (``harness_tools.py``) in the session's sandbox. A name B does
  not offer gets B's own error text and runs nothing.
- verify: the SWE server's grade is the reward. A replay that did not reproduce A's recorded results masks the
  rollout. The verify response also lists the reply's unoffered tool calls (``unoffered_tool_call_fields``), so a
  trainer can shape the advantage of the turns that made them; the reward does not depend on them.
"""

from __future__ import annotations

import json
import logging
import posixpath
import shlex
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.sandbox import AsyncSandbox
from nemo_gym.server_runtime import BaseVerifyRequest, BaseVerifyResponse, ResourcesSessionLostError
from resources_servers.swe_toolswap.harness_tools import PROFILES, ExecOutcome, Workspace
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
        declared = offered[name].get("properties")
        try:
            arguments = json.loads(item.get("arguments") or "{}")
        except json.JSONDecodeError:
            continue  # malformed arguments are the tool's own error, not an unoffered call
        if isinstance(declared, dict) and isinstance(arguments, dict):
            undeclared = sorted(key for key in arguments if key not in declared)
            if undeclared:
                fields.unoffered_tool_calls.append(
                    UnofferedToolCall(
                        output_index=index,
                        call_id=call_id,
                        name=name,
                        reason="argument_not_offered",
                        arguments=undeclared,
                    )
                )
    reasons = [call.reason for call in fields.unoffered_tool_calls]
    fields.tool_not_offered_count = reasons.count("tool_not_offered")
    fields.argument_not_offered_count = reasons.count("argument_not_offered")
    return fields


class AsyncSandboxOps:
    """``harness_tools.SandboxOps`` over an ``AsyncSandbox``: file text goes through upload/download, not shell text."""

    def __init__(self, sandbox: AsyncSandbox) -> None:
        self.sandbox = sandbox

    async def run(self, command: str, *, cwd: str | None, timeout_s: float) -> ExecOutcome:
        result = await self.sandbox.exec(command, cwd=cwd, timeout_s=timeout_s)
        code = result.return_code if result.error_type is None else None
        return ExecOutcome(result.stdout or "", result.stderr or "", code, result.error_type)

    async def read_bytes(self, path: str) -> bytes | None:
        if (await self.run(f"test -f {shlex.quote(path)}", cwd=None, timeout_s=30)).return_code != 0:
            return None
        with tempfile.TemporaryDirectory() as tmp:
            await self.sandbox.download(path, Path(tmp) / "file")
            return (Path(tmp) / "file").read_bytes()

    async def write_bytes(self, path: str, data: bytes) -> None:
        # An upload lands as 0755: keep the file's mode (a new file gets 0644), or the patch carries a mode change.
        quoted = shlex.quote(path)
        mode = await self.run(
            f"mkdir -p {shlex.quote(posixpath.dirname(path) or '.')}; stat -c %a {quoted}", cwd=None, timeout_s=30
        )
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "file").write_bytes(data)
            await self.sandbox.upload(Path(tmp) / "file", path)
        await self.run(
            f"chmod {(mode.stdout.strip() if mode.return_code == 0 else '') or '644'} {quoted}", cwd=None, timeout_s=30
        )


@dataclass
class ToolswapSession:
    profile_b: str
    workspace: Workspace  # one per episode: B's executors keep state across calls (Codex's finished exec session)
    offered: list[str]
    schemas: dict[str, dict[str, Any]]
    replay_ok: bool = True


class SweToolswapMixin:
    """Mix in before an SWE resources server class that seeds its task sandbox in ``_start_task_sandbox``.

    Seeds only through an agent's ``/run`` (``legacy_agent`` + ``simple_agent``), whose seed request carries the row's
    ``responses_create_params``. An entry file also overrides ``verify`` to return the SWE server's verify response
    with ``UnofferedToolCallFields``.
    """

    config: SweToolswapConfigFields

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._toolswap_sessions: dict[str, ToolswapSession] = {}

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/{tool_name}")(self.run_tool)  # after the server's own routes, so those match first
        return app

    async def _start_task_sandbox(self, session_id: str, body: BaseModel) -> str:
        params = getattr(body, "responses_create_params", None)
        if not isinstance(params, Mapping):
            raise ValueError("swe_toolswap seeds through an agent's /run only, with the row's responses_create_params")
        plan = json.loads((params.get("metadata") or {}).get("toolswap") or "{}")
        for key in ("profile_b", "profile_a") if plan.get("replay") else ("profile_b",):
            if plan.get(key) not in PROFILES:
                raise ValueError(f"metadata.toolswap.{key} must be one of {sorted(PROFILES)}, got {plan.get(key)!r}")
        workdir = await super()._start_task_sandbox(session_id, body)
        tools = [tool for tool in params.get("tools") or [] if tool.get("type") == "function"]
        sandbox = AsyncSandboxOps(self._session_id_to_sandbox[session_id])
        session = ToolswapSession(
            profile_b=plan["profile_b"],
            workspace=Workspace(sandbox, workdir, command_timeout_s=self.config.tool_timeout_s),
            offered=[tool["name"] for tool in tools],
            schemas={tool["name"]: tool["parameters"] for tool in tools if isinstance(tool.get("parameters"), dict)},
        )
        if plan.get("replay"):  # A's history ends after edits: run A's calls in the fresh sandbox
            items = [item for item in params.get("input") or [] if isinstance(item, dict)]
            result = await replay(
                sandbox, plan["profile_a"], items, workdir, timeout_s=self.config.replay_timeout_s, checks=False,
                skip_tests=True,
            )  # fmt: skip
            session.replay_ok = result.ok
            LOG.info("toolswap replay %s: %d calls, %d replayed, %d mismatches, %.1fs", session_id, result.n_calls,
                     result.n_replayed, result.n_mismatch, result.seconds)  # fmt: skip
        self._toolswap_sessions[session_id] = session
        return workdir

    def _forget_task_sandbox_state(self, session_id: str) -> None:
        super()._forget_task_sandbox_state(session_id)
        self._toolswap_sessions.pop(session_id, None)

    async def run_tool(self, tool_name: str, request: Request) -> PlainTextResponse:
        session_id = request.session[SESSION_ID_KEY]
        session = self._toolswap_sessions.get(session_id)
        if session is None or session_id not in self._session_id_to_sandbox:
            raise ResourcesSessionLostError(f"No seeded tool-swap session for tool {tool_name!r}")
        arguments = (await request.body()).decode(errors="replace") or "{}"
        text, _ = await PROFILES[session.profile_b].call(
            session.workspace, tool_name, arguments, session.offered, session.schemas
        )
        return PlainTextResponse(text)

    async def _verify(self, request: Request, body: BaseVerifyRequest) -> BaseVerifyResponse:
        session = self._toolswap_sessions.get(request.session[SESSION_ID_KEY])  # read before the grade forgets it
        result = await super()._verify(request, body)
        if session is not None and not session.replay_ok and not result.mask_sample:
            # The sandbox did not match A's history, so the grade is not evidence. Masked here, not by failing the seed:
            # under simple_agent's /run a failed seed fails the /run, and a trainer's collection without failure rows
            # then ends every rollout in flight.
            result.mask_sample, result.failure_kind = True, REPLAY_MISMATCH
            result.failure_reason = "Replaying harness A's calls did not reproduce their recorded results"
        return result
