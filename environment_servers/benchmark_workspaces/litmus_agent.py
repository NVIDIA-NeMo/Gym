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
"""Session workspaces for the Litmus Python tool."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Union

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from pydantic import Field, PrivateAttr

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.config import get_global_config_dict
from nemo_gym.sandbox import AsyncSandbox, SandboxResources, SandboxSpec
from nemo_gym.sandbox.config import resolve_provider_config, resolve_provider_metadata
from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    ResourcesSessionLostError,
)
from nemo_gym.server_runtime.workspace_sessions import WorkspaceCheckpointIdentity
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.litmus_agent.app import LitmusAgentConfig, LitmusAgentResourcesServer


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Stateful code-execution tool (optional, sandbox-backed)
# ---------------------------------------------------------------------------
#
# The sandbox runs one-shot commands, not a live Python kernel, so per-session
# statefulness is emulated by replaying every prior (known-good) cell with its
# output suppressed before running the newest cell. Only the newest cell's
# stdout/stderr is returned. This is faithful for pure, deterministic code; the
# tradeoff is that prior cells repeat their side effects on every call.

# Where the driver is uploaded inside the sandbox and the env var carrying the
# base64-encoded JSON list of cells for a single invocation.
_CODE_EXEC_DRIVER_PATH = "/tmp/litmus_code_driver.py"
_CELLS_ENV_VAR = "LITMUS_CELLS_B64"

# Driver exit codes. 0 = newest cell ran clean; 1 = newest cell raised (its
# traceback is on stderr); 2 = replaying prior cells failed, so the session's
# emulated state is gone and the server must drop its cell history.
_EXIT_NEW_CELL_ERROR = 1
_EXIT_REPLAY_RESET = 2

# Self-contained driver run as ``python3 <path>`` inside the sandbox. It reads
# the cells from the environment (avoiding shell-quoting), so the command itself
# is a fixed string with no user code interpolated into it.
_CODE_EXEC_DRIVER = """\
import base64, contextlib, io, json, os, sys, traceback

_RAW = os.environ.get("LITMUS_CELLS_B64", "")
try:
    _CELLS = json.loads(base64.b64decode(_RAW).decode("utf-8")) if _RAW else []
except Exception:
    print("litmus_agent: failed to decode code cells", file=sys.stderr)
    raise SystemExit(2)

_NS = {}
# Replay prior cells with output suppressed so only the newest cell is shown.
# Prior cells are known-good (the server retains a cell only after it succeeds),
# so a replay failure means emulated state was lost -> signal a reset (exit 2).
# Catch BaseException, not just Exception: a cell that calls sys.exit()/raises
# SystemExit (or KeyboardInterrupt) would otherwise escape and surface as the
# driver's own reserved exit code, silently desyncing the session.
if len(_CELLS) > 1:
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            for _cell in _CELLS[:-1]:
                exec(compile(_cell, "<cell>", "exec"), _NS)
    except BaseException:
        print("litmus_agent: session state could not be restored; the environment was reset.", file=sys.stderr)
        raise SystemExit(2)

_NEW = _CELLS[-1] if _CELLS else ""
# Report any newest-cell failure as a cell error (exit 1). Catch BaseException
# so a cell calling sys.exit(2)/exit(0) is translated here rather than leaking
# its own status as one of the driver's reserved control codes (1 or 2) -- user
# code must never be able to trigger a spurious session reset or false success.
try:
    exec(compile(_NEW, "<cell>", "exec"), _NS)
except BaseException:
    traceback.print_exc()
    raise SystemExit(1)
"""


def _encode_cells(cells: List[str]) -> str:
    """Base64-encode a JSON list of code cells for transport via env var."""
    return base64.b64encode(json.dumps(cells).encode("utf-8")).decode("ascii")


def _truncate_output(text: str, limit: int) -> str:
    """Cap tool output so a runaway print does not flood the model's context."""
    if limit and len(text) > limit:
        return text[:limit] + f"\n... [output truncated to {limit} chars]"
    return text


@dataclass
class _SandboxSession:
    """Per-session sandbox plus the cell history used to emulate statefulness."""

    sandbox: AsyncSandbox
    cells: List[str] = field(default_factory=list)
    ready: bool = False
    startup: asyncio.Task[AsyncSandbox] | None = None


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class LitmusWorkspaceConfig(LitmusAgentConfig):
    """Configure the executable workspace of tool-enabled Litmus deployments."""

    resources_name: str | None = None
    # The name of a top-level sandbox block (e.g. "sandbox") or a single-key
    # provider config, e.g. {"opensandbox": {...}}. None => no tool.
    sandbox_provider: str | Dict[str, Any]
    # Sandbox creation options (image, resources, ttl_s, ready_timeout_s, env,
    # workdir, metadata, provider_options). Consumed by _build_sandbox_spec.
    sandbox_spec: Dict[str, Any] = Field(default_factory=dict)
    # Tool name the dataset rows advertise and simple_agent POSTs to.
    code_exec_tool_name: str = "stateful_python_code_exec"
    code_exec_timeout_s: float = 120.0
    code_exec_max_output_chars: int = 10000
    # OS user for the exec, passed through to the provider (e.g. "root").
    code_exec_user: Optional[Union[str, int]] = None


class LitmusWorkspaces(WorkspaceCheckpointIdentity, LitmusAgentResourcesServer):
    legacy_session_class: ClassVar[str] = "LitmusAgentResourcesServer"
    config: LitmusWorkspaceConfig

    # Per-instance sandbox state. _session_locks serializes calls within a
    # session (so cell history stays consistent); _registry_lock guards lookup
    # and creation of those per-session locks and sessions.
    _sessions: Dict[str, _SandboxSession] = PrivateAttr(default_factory=dict)
    _session_locks: Dict[str, asyncio.Lock] = PrivateAttr(default_factory=dict)
    _registry_lock: Optional[asyncio.Lock] = PrivateAttr(default=None)
    # -- tool serving -------------------------------------------------------

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/code_exec")(self.execute_code)
        if self.config.code_exec_tool_name != "code_exec":
            app.post(f"/{self.config.code_exec_tool_name}")(self.execute_code)

        # Tear down any sessions still open when the server stops, so a normal
        # shutdown does not leak sandboxes.
        main_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan_wrapper(app):
            try:
                async with main_lifespan(app) as maybe_state:
                    yield maybe_state
            finally:
                await self._shutdown_all_sessions()

        app.router.lifespan_context = lifespan_wrapper
        return app

    def _named_configs(self) -> Optional[Dict[str, Any]]:
        return get_global_config_dict() if isinstance(self.config.sandbox_provider, str) else None

    def _build_sandbox_spec(self) -> SandboxSpec:
        """Translate the YAML ``sandbox_spec`` mapping into a SandboxSpec.

        The driver script is injected via ``files`` so it is present the moment
        the sandbox starts; no separate upload round-trip is needed. Unknown
        keys fail loudly rather than being silently ignored.
        """
        spec = dict(self.config.sandbox_spec)
        files = dict(spec.pop("files", {}))
        files[_CODE_EXEC_DRIVER_PATH] = _CODE_EXEC_DRIVER

        known = SandboxSpec(
            image=spec.pop("image", None),
            ttl_s=spec.pop("ttl_s", None),
            ready_timeout_s=spec.pop("ready_timeout_s", None),
            workdir=spec.pop("workdir", None),
            env=dict(spec.pop("env", {})),
            files=files,
            metadata={
                **resolve_provider_metadata(self.config.sandbox_provider, self._named_configs()),
                **spec.pop("metadata", {}),
            },
            resources=SandboxResources.from_mapping(spec.pop("resources", {})),
            entrypoint=spec.pop("entrypoint", None),
            provider_options=dict(spec.pop("provider_options", {})),
        )
        if spec:
            raise ValueError(f"Unknown sandbox_spec keys: {', '.join(sorted(spec))}")
        return known

    async def _acquire_session(self, session_id: str) -> tuple[_SandboxSession, asyncio.Lock]:
        """Return (session, lock) for a session id, creating the sandbox lazily.

        The per-session lock is returned so the caller can hold it across the
        whole exec, keeping a session's cells serialized while letting different
        sessions run concurrently.
        """
        if self._registry_lock is None:
            self._registry_lock = asyncio.Lock()
        async with self._registry_lock:
            lock = self._session_locks.setdefault(session_id, asyncio.Lock())

        async with lock:
            session = self._sessions.get(session_id)
            if session is not None and session.startup is not None:
                await self._finish_startup(session)
            if session is not None and not session.ready:
                # Startup may have created a container before driver upload and its cleanup failed.
                # Do not execute in that incomplete container or replace its last ownership record.
                await session.sandbox.stop()
                del self._sessions[session_id]
                session = None
            if session is None:
                provider = resolve_provider_config(self.config.sandbox_provider, self._named_configs())
                sandbox = AsyncSandbox(provider, self._build_sandbox_spec())
                session = _SandboxSession(sandbox=sandbox)
                self._sessions[session_id] = session
                # A cancelled request must not cancel provider.create before AsyncSandbox receives its handle.
                session.startup = asyncio.create_task(sandbox.start())
                await self._finish_startup(session)
        return session, lock

    async def _finish_startup(self, session: _SandboxSession) -> None:
        startup = session.startup
        if startup is None:
            return
        try:
            await asyncio.shield(startup)
        except Exception:
            session.startup = None
            raise
        else:
            session.startup = None
            session.ready = True

    async def execute_code(self, request: Request) -> PlainTextResponse:
        """Run a code cell in the session's sandbox and return its output.

        Statefulness is emulated: prior known-good cells are replayed (output
        suppressed) ahead of the new cell. A clean run appends the cell to the
        session history; a replay-reset clears it.
        """
        # The session middleware always sets the session ID, which keys the session's sandbox.
        session_id = request.session[SESSION_ID_KEY]
        if self.session_is_closed(session_id):
            raise ResourcesSessionLostError(f"litmus_agent session {session_id} is closed")
        try:
            body = await request.json()
        except Exception:
            body = {}
        code = body.get("code", "") if isinstance(body, dict) else ""

        # Publish ownership before close can acknowledge cleanup. A post-exec check alone misses cancellation,
        # execution failures, or a failed stop after a close that overtook sandbox startup.
        async with self.session_lock(session_id):
            if self.session_is_closed(session_id) or self.session_is_verified(session_id):
                raise ResourcesSessionLostError(f"litmus_agent session {session_id} is closed")
            session, lock = await self._acquire_session(session_id)
        async with lock:
            if self._sessions.get(session_id) is not session:
                # Verify or close stopped the sandbox while this call waited for it.
                raise ResourcesSessionLostError(f"litmus_agent session {session_id} ended before the tool call ran")
            result = await session.sandbox.exec(
                f"python3 {_CODE_EXEC_DRIVER_PATH}",
                env={_CELLS_ENV_VAR: _encode_cells([*session.cells, code])},
                timeout_s=self.config.code_exec_timeout_s,
                user=self.config.code_exec_user,
            )
            if result.return_code == 0:
                session.cells.append(code)
            elif result.return_code == _EXIT_REPLAY_RESET:
                session.cells.clear()

        output = "\n".join(part for part in (result.stdout, result.stderr) if part)
        return PlainTextResponse(_truncate_output(output, self.config.code_exec_max_output_chars))

    async def _cleanup_session(self, session_id: str) -> None:
        """Stop the session's sandbox; one whose stop fails stays registered, so a later cleanup retries it.

        Waits for the session's lock, so it never stops a sandbox that is still starting or running a cell. A stop
        during startup would only release the client, and the container that startup then creates would leak.
        """
        if self._registry_lock is None:
            self._registry_lock = asyncio.Lock()
        async with self._registry_lock:
            # A registered session always has its lock, so no lock means nothing to stop.
            lock = self._session_locks.get(session_id)
        if lock is None:
            return
        async with lock:
            session = self._sessions.get(session_id)
            if session is not None:
                try:
                    await self._finish_startup(session)
                except Exception:
                    # A failed upload can leave a published handle whose stop still needs to be retried.
                    logger.warning("Sandbox startup failed before cleanup of session %s", session_id, exc_info=True)
                await session.sandbox.stop()
            async with self._registry_lock:
                self._sessions.pop(session_id, None)
                if self._session_locks.get(session_id) is lock:
                    del self._session_locks[session_id]

    async def _shutdown_all_sessions(self) -> None:
        # Stop concurrently: the server supervisor kills the process about a second after asking it to stop.
        session_ids = list(self._sessions)
        results = await asyncio.gather(*map(self._cleanup_session, session_ids), return_exceptions=True)
        for session_id, result in zip(session_ids, results):
            if isinstance(result, BaseException):
                logger.error(
                    "Could not stop the sandbox of litmus_agent session %s at shutdown", session_id, exc_info=result
                )

    # -- sessions -----------------------------------------------------------

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._sessions

    async def initialize_session_state(self, session_id: str, body: BaseSeedSessionRequest) -> None:
        """The sandbox starts on the first tool call; the base releases a prior cookie run."""

    async def release_session_state(self, session_id: str) -> None:
        """Release the sandbox, retaining its reference if cleanup fails."""
        await self._cleanup_session(session_id)


if __name__ == "__main__":
    LitmusWorkspaces.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = LitmusWorkspaces.run_webserver()
