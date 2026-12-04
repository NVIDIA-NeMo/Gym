# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Resources Server's side of a tool sidecar: start its tool host in the group, and read its tool state back.

Three roles share an attempt whose tools run in a sidecar:

- the Resources Server, in its own process: seeds the episode's session and owns its lifecycle, starts the tool host
  and seeds the same session in it, copies the tool state back before ``/verify``, and closes the session;
- the tool host, in the tool sidecar: the Resources Server's own class serving only its tool routes, for that one
  session (``tool_sidecar_host.py``);
- the verifier: the Resources Server's ``/verify``, which grades the state copied back, where the verifier mode says.

A Resources Server opts in by listing :class:`ToolSidecarResources` first among its bases and using a config that
derives from :class:`ToolSidecarResourcesConfig`. With ``tool_sidecar`` set, an attempt goes:

1. Seed: the seed declares the sidecar in ``sandbox_group``, and the Environment Server starts it with the group.
2. Prepare (``/prepare_sandbox``): install a private Python runtime in the sidecar if the image lacks it, unpack this
   server's ``nemo_gym`` sources and its own package there, start the tool host, and seed the episode's session in it
   with the seed's identity and only the ``task_data`` its tools read (:meth:`~ToolSidecarResources.tool_host_task_data`,
   none by default). The tool host signs sessions with this server's key, so the Resources session's cookies name the
   same session there.
3. Import (``/tool_sidecar/import_state``): read the session's tool state from the tool host
   (:meth:`~ToolSidecarResources.export_tool_state` there) into this server's session
   (:meth:`~ToolSidecarResources.import_tool_state` here).
4. Verify: ``/verify`` refuses (HTTP 409) a session whose state was never read back, as with an Environment Server
   that does not grant tool sidecars: grading it would score state no tool call touched.

This process keeps its tool routes, but the Environment Server grants the agent only the sidecar's address. A server
whose tools keep no state the grader reads, such as a lookup, overrides neither state hook.
"""

import asyncio
import functools
import gzip
import inspect
import io
import json
import logging
import re
import shlex
import tarfile
import tempfile
import time
from collections.abc import AsyncIterator, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.routing import APIRoute
from packaging.requirements import InvalidRequirement
from pydantic import JsonValue, model_validator

import nemo_gym
from nemo_gym.agents.utils.sandbox_python import SandboxPythonRequirementsError, SandboxPythonRuntime
from nemo_gym.client.server_client import SESSION_ID_KEY
from nemo_gym.environment.tool_sidecar_host import STATE_PATH
from nemo_gym.sandbox.api import AsyncSandboxSidecar
from nemo_gym.sandbox.providers.base import SandboxExecResult
from nemo_gym.server_runtime.attempt_sandbox import ResourcesPrepareSandboxRequest, SandboxGroupSpec
from nemo_gym.server_runtime.base_resources_server import (
    BaseResourcesServerConfig,
    ResourcesSeedRejectedError,
    ResourcesSeedSessionRequest,
    SimpleResourcesServer,
)
from nemo_gym.server_runtime.sandbox_borrow import BorrowedSandbox, borrow
from nemo_gym.server_runtime.tool_sidecar import (
    TOOL_SIDECAR_IMPORT_STATE_PATH,
    TOOL_STATE_IMPORTED_HEADER,
    ToolSidecarConfig,
    ToolSidecarImportStateRequest,
    ToolSidecarImportStateResponse,
)


LOG = logging.getLogger(__name__)

# The tool host's import closure: a Resources Server built from nemo_gym, at this server's versions. A server whose
# own package needs more lists it in ``tool_sidecar_requirements``.
TOOL_HOST_REQUIREMENTS = (
    "aiohttp",
    "fastapi",
    "httptools",
    "hydra-core",
    "itsdangerous",
    "openai",
    "opentelemetry-sdk",
    "orjson",
    "pydot",
    "python-multipart",
    "requests",
    "rich",
    "uvicorn",
    "yappi",
    # OmegaConf pins antlr4-python3-runtime 4.9.*, which PyPI ships only as source; a direct URL is built on the host.
    "antlr4-python3-runtime @ https://files.pythonhosted.org/packages/3e/38/7859ff46355f76f8d19459005ca000b6e7012f2f1ca597746cbcd1fbfe5e/"
    "antlr4-python3-runtime-4.9.3.tar.gz#sha256=f224469b4168294902bb1efa80a8bf7855f24c99aef99cbefc1bcd3cce77881b",
)
_IMPORT_CHECK = "import aiohttp, fastapi, hydra, omegaconf, pydantic, uvicorn"
# Where the tool host keeps its sources, spec, log and call files in the sidecar, outside any working directory.
_ROOT = "/tmp/nemo-gym-tool-sidecar"
_HOST = f"{_ROOT}/tool_host/nemo_gym/environment/tool_sidecar_host.py"
# A config key that names a credential. Code in the main container can read a tool sidecar's files and environment
# (the provider's exec daemon is reachable from it), so no such value may go there.
# Matched against the key with hyphens read as underscores, so a header such as X-Api-Key counts.
_SECRET_KEY = re.compile(
    r"(api_?key|token|secret|password|passwd|credential|(private|access|secret|signing|session|encryption)_?key"
    r"|(^|_)key|auth|authorization|bearer|cookie)s?$",
    re.IGNORECASE,
)
# A URL that carries a user name or password.
_URL_CREDENTIALS = re.compile(r"^[a-z][a-z0-9+.-]*://[^/@\s]+@", re.IGNORECASE)


def secret_paths(value: Any, path: str = "") -> list[str]:
    """The dotted paths in ``value`` that hold a credential: a string, or strings, under a key that names one, such as
    an API key, and a URL with a user name or password in it."""
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            if isinstance(key, str) and _SECRET_KEY.search(key.replace("-", "_")) and _holds_text(item):
                found.append(child)
            else:
                found.extend(secret_paths(item, child))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(secret_paths(item, f"{path}[{index}]"))
    elif isinstance(value, str) and _URL_CREDENTIALS.match(value):
        found.append(path)
    return found


def _holds_text(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value)
    if isinstance(value, (list, tuple)):
        return any(_holds_text(item) for item in value)
    if isinstance(value, Mapping):
        return any(_holds_text(item) for item in value.values())
    return False


class ToolSidecarResourcesConfig(BaseResourcesServerConfig):
    """A Resources Server config that may serve its tools from a sidecar (``tool_sidecar``).

    The tool host receives this config. Supply only public values. The best-effort credential check
    recognizes some field names and URLs and cannot establish whether the config contains secrets.
    """

    tool_sidecar: ToolSidecarConfig | None = None

    @model_validator(mode="after")
    def _no_secret_in_the_sidecar(self) -> "ToolSidecarResourcesConfig":
        if self.tool_sidecar is not None:
            secrets = secret_paths(self.model_dump(mode="json", exclude={"tool_sidecar"}))
            if secrets:
                raise ValueError(
                    f"The best-effort tool_sidecar credential check flagged {secrets}. The main container can read "
                    "the sidecar config. Supply only public values."
                )
            if self.expose_tools_over_mcp or self.mcp_bearer_token:
                raise ValueError(
                    "tool_sidecar serves this server's tools over direct HTTP from the sidecar; expose_tools_over_mcp "
                    "would serve them from this process, and mcp_bearer_token signs sessions with a secret the tool "
                    "host does not share"
                )
        return self


class ToolSidecarResources:
    """Serve this Resources Server's tools from a sidecar of the attempt's group, when its config sets
    ``tool_sidecar``. List it before the Resources Server class among the bases.

    This process stays the Resources Server, and the same class runs in the sidecar as the tool host (see the module).
    The tool host gets the Python files of the server's own directory and of ``tool_sidecar_sources``, not their data
    files. The supported agent is the stock Simple Agent with no local code-execution tools. This also protects
    the tool state on providers or group networks that expose the sidecar's management ports. The tool
    host knows no other Gym server and reaches only the sidecar's ``egress_hosts``, so a tool that calls a model or
    another Gym server cannot run there.

    Attributes:
        tool_sidecar_requirements: Packages the server's own module needs beyond Gym's, as requirement strings.
        tool_sidecar_sources: Packages the server imports that are not installed from an index, such as a benchmark's
            own package: each directory, relative to the repository root, and the path it is imported from in the
            sidecar. The server's own directory is always included, at its own path.
    """

    tool_sidecar_requirements: ClassVar[tuple[str, ...]] = ()
    tool_sidecar_sources: ClassVar[Mapping[str, str]] = {}

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)  # type: ignore[misc]
        if self.config.tool_sidecar is not None and self.session_secret != self.get_session_middleware_key():  # type: ignore[attr-defined]
            raise ValueError(
                f"{type(self).__name__} signs sessions with a secret the tool host does not share, so its tools "
                "cannot run in a sidecar"
            )
        if self.config.tool_sidecar is not None and self._manages_session_state():  # type: ignore[attr-defined]
            missing = [
                name
                for name in ("export_tool_state", "import_tool_state")
                if getattr(type(self), name) is getattr(ToolSidecarResources, name)
            ]
            if missing:
                raise ValueError(
                    f"{type(self).__name__} keeps session state, which its tools change in the sidecar; implement "
                    f"{missing} to bring that state to /verify, or return None from export_tool_state when grading "
                    "reads none of it"
                )

    # The hooks a server overrides.

    def export_tool_state(self, session_id: str) -> JsonValue:
        """In the sidecar: the session's tool state that grading reads, as JSON. None when the tools keep none."""
        return None

    async def import_tool_state(self, session_id: str, state: JsonValue) -> None:
        """On the Resources Server process: put ``state``, what :meth:`export_tool_state` returned, into the session."""
        return None

    def tool_host_task_data(self, task_data: dict[str, Any]) -> dict[str, Any]:
        """The ``task_data`` the tool host is seeded with: by default none of it.

        Code in the main container can reach the sidecar, so the tool host never gets what only grading reads, such as
        the expected answer or the checks on the final state. A server whose tools read part of the task overrides this
        to hand over that part alone.
        """
        return {}

    # 1. Seed: declare the sidecar.

    def sandbox_declaration(self, body: ResourcesSeedSessionRequest) -> dict[str, Any]:
        """The seed's declaration, with the tool sidecar that serves this server's tools added to whatever group the
        server's own ``sandbox_group`` declares."""
        declaration = super().sandbox_declaration(body)  # type: ignore[misc]
        config = self.config.tool_sidecar  # type: ignore[attr-defined]
        if config is None:
            return declaration
        group = declaration.get("sandbox_group") or SandboxGroupSpec(prepare=True)
        declaration["sandbox_group"] = group.model_copy(update={"sidecars": [*group.sidecars, config.group_sidecar()]})
        return declaration

    # 2. Prepare: start the tool host and seed the session in it.

    def _prepares_sandbox(self) -> bool:
        # Only a server whose tools run in a sidecar, or that prepares the group itself, serves /prepare_sandbox: with
        # the tools in process, its seed declares nothing to prepare.
        overridden = type(self).prepare_sandbox is not ToolSidecarResources.prepare_sandbox
        return self.config.tool_sidecar is not None or overridden or self._bases_prepare_sandbox()  # type: ignore[attr-defined]

    def _bases_prepare_sandbox(self) -> bool:
        """Whether a class after this mixin among the server's bases prepares the group itself."""
        return super().prepare_sandbox.__func__ is not SimpleResourcesServer.prepare_sandbox  # type: ignore[misc]

    async def prepare_sandbox(self, body: ResourcesPrepareSandboxRequest) -> None:
        """Prepare the group as the server's bases do, if they do, then start the tool host in the group's sidecar
        unless it runs, and seed the episode's session in it.

        Raises:
            ResourcesSeedRejectedError: If the tool host refuses the seed, as no retry can change.
        """
        if self._bases_prepare_sandbox():
            await super().prepare_sandbox(body)  # type: ignore[misc]
        config = self.config.tool_sidecar  # type: ignore[attr-defined]
        if config is None:
            return
        seed = ResourcesSeedSessionRequest(
            resources_session_id=body.resources_session_id,
            episode_id=body.episode_id,
            task_id=body.task_id,
            task_data=self.tool_host_task_data(body.task_data),
        ).model_dump(mode="json")
        python = self.tool_host_runtime().python
        sandbox = await borrow(body.sandbox_access)
        try:
            sidecar = sandbox.sidecar(config.name)
            await self._start_tool_host(sidecar, sandbox.provider_name, config)
            reply = await _call(sidecar, python, config.port, "POST", "/seed_session", seed, cookies={})
        finally:
            await _disconnect(sandbox)
        if 400 <= reply["status"] < 500:
            raise ResourcesSeedRejectedError(
                f"The tool host refused the seed with HTTP {reply['status']}: {reply['body'][:2000]}"
            )
        if reply["status"] != 200:
            raise RuntimeError(f"The tool host failed the seed with HTTP {reply['status']}: {reply['body'][:2000]}")

    def tool_host_runtime(self) -> SandboxPythonRuntime:
        """The tool host's private Python in the sidecar, pinned to this server's package versions."""
        return SandboxPythonRuntime(
            harness="tool-sidecar",
            requirements=(*TOOL_HOST_REQUIREMENTS, *self.tool_sidecar_requirements),
            import_check=_IMPORT_CHECK,
        )

    def tool_host_spec(self) -> dict[str, Any]:
        """What the tool host builds: this server's class, from its module, with this config, on the sidecar's port."""
        server_file = Path(inspect.getfile(type(self))).resolve()
        module = PurePosixPath(server_file.relative_to(server_file.parents[2]).with_suffix("")).parts
        return {
            "module": ".".join(module),
            "class": type(self).__qualname__,
            # The tool host serves the tools itself, whatever this config class's default.
            "config": self.config.model_dump(mode="json") | {"tool_sidecar": None},  # type: ignore[attr-defined]
            "port": self.config.tool_sidecar.port,  # type: ignore[attr-defined]
        }

    async def _start_tool_host(
        self, sidecar: AsyncSandboxSidecar, provider_name: str, config: ToolSidecarConfig
    ) -> None:
        """Install the runtime and sources unless the sidecar has them, start the tool host, and wait until it answers.

        A tool host that already answers, from an earlier prepare of this group, is left as it is.
        """
        runtime = self.tool_host_runtime()
        if await _ready(sidecar, runtime.python, config.port):
            return
        server_dir = Path(inspect.getfile(type(self))).resolve().parent
        root = server_dir.parents[1]
        own = str(server_dir.relative_to(root))
        sources = tuple(
            (str(root / source), target) for source, target in {own: own, **self.tool_sidecar_sources}.items()
        )
        shell = _SidecarShell(sidecar, provider_name)
        install_deadline = asyncio.timeout(config.install_timeout_seconds)
        try:
            async with install_deadline:
                if not await runtime.is_installed(shell):  # type: ignore[arg-type]
                    await runtime.install(shell, timeout_s=config.install_timeout_seconds)  # type: ignore[arg-type]
                _check(
                    await shell.exec(f"mkdir -p {_ROOT}/tool_host {_ROOT}/calls", timeout_s=30),
                    "prepare its directories",
                )
                uploads = {
                    "sources.tar.gz": await asyncio.to_thread(_sources_bytes, sources),
                    "spec.json": json.dumps(self.tool_host_spec()).encode(),
                }
                # A temporary directory only this process's user can read, so no one else can stage what the sidecar runs.
                with tempfile.TemporaryDirectory() as scratch:
                    for name, content in uploads.items():
                        local = Path(scratch) / name
                        await asyncio.to_thread(local.write_bytes, content)
                        await sidecar.upload(local, f"{_ROOT}/{name}")
                _check(
                    await shell.exec(f"tar -xzf {_ROOT}/sources.tar.gz -C {_ROOT}/tool_host", timeout_s=120),
                    "unpack the tool host's sources",
                )
                command = shlex.join([runtime.python, "-E", "-s", _HOST, f"{_ROOT}/spec.json"])
                # Detached, so the tool host outlives this exec; it stops with the group.
                started = await shell.exec(
                    f"setsid nohup {command} >{_ROOT}/host.log 2>&1 </dev/null & echo $! >{_ROOT}/host.pid",
                    cwd="/",
                    timeout_s=30,
                )
                _check(started, "start the tool host")
        except (InvalidRequirement, SandboxPythonRequirementsError) as error:
            raise ResourcesSeedRejectedError(f"Invalid tool sidecar runtime requirements: {error}") from error
        except TimeoutError as error:
            if not install_deadline.expired():
                raise
            raise TimeoutError(f"Tool sidecar setup timed out after {config.install_timeout_seconds:g}s") from error
        deadline = time.monotonic() + config.ready_timeout_seconds
        while not await _ready(sidecar, runtime.python, config.port):
            alive = await shell.exec(f"kill -0 $(cat {_ROOT}/host.pid)", timeout_s=30)
            if alive.error_type is not None:
                raise RuntimeError(f"The tool host's process could not be checked: {alive.error_type}")
            if alive.return_code != 0 or time.monotonic() > deadline:
                log = await shell.exec(f"tail -c 4000 {_ROOT}/host.log", timeout_s=30)
                state = (
                    "exited" if alive.return_code != 0 else f"did not answer within {config.ready_timeout_seconds}s"
                )
                raise RuntimeError(f"The tool host {state}: {(log.stdout or '').strip()}")
            await asyncio.sleep(0.5)

    # 3. Import: copy the tool state back. 4. Verify: grade only state copied back.

    def register_protocol_routes(self, app: FastAPI) -> None:
        super().register_protocol_routes(app)  # type: ignore[misc]
        if self.config.tool_sidecar is not None:  # type: ignore[attr-defined]
            app.post(TOOL_SIDECAR_IMPORT_STATE_PATH)(self.import_tool_sidecar_state)
            # Import, verify and close for a session reach the same worker. Retain the import acknowledgement
            # until close so retries can grade the same state after a lost verify reply.
            app.state.nemo_gym_tool_state_collected = set()
            _guard_route(app, "/verify", self._graded_after_collecting)
            _guard_route(app, "/close_session", _forget_collected_on_close)

    async def import_tool_sidecar_state(
        self, request: Request, body: ToolSidecarImportStateRequest
    ) -> ToolSidecarImportStateResponse:
        """Copy the session's tool state from the sidecar into this server's session of the same episode."""
        config = self.config.tool_sidecar  # type: ignore[attr-defined]
        python = self.tool_host_runtime().python
        sandbox = await borrow(body.sandbox_access)
        try:
            reply = await _call(
                sandbox.sidecar(config.name), python, config.port, "POST", STATE_PATH, {}, cookies=request.cookies
            )
        finally:
            await _disconnect(sandbox)
        if reply["status"] != 200:
            raise RuntimeError(
                f"The tool host did not export its state: HTTP {reply['status']}: {reply['body'][:2000]}"
            )
        state = json.loads(reply["body"])["state"]
        session_id = request.session[SESSION_ID_KEY]
        if state is not None:
            await self.import_tool_state(session_id, state)
        request.app.state.nemo_gym_tool_state_collected.add(session_id)
        return ToolSidecarImportStateResponse(imported=state is not None)

    async def _graded_after_collecting(self, request: Request) -> AsyncIterator[None]:
        """Refuse ``/verify`` for a session whose tool state was never read back from the tool sidecar.

        A session already verified passes, so a resent ``/verify`` gets the grade the server kept for it.
        """
        collected: set[str] = request.app.state.nemo_gym_tool_state_collected
        session_id = request.session.get(SESSION_ID_KEY)
        verified = session_id is not None and self.session_is_verified(session_id)  # type: ignore[attr-defined]
        if session_id not in collected and not verified:
            if request.headers.get(TOOL_STATE_IMPORTED_HEADER) == "1":
                # The Environment Server already received an import acknowledgement. A restarted worker has lost
                # the state; retry the attempt in a fresh group rather than scoring an empty world.
                raise HTTPException(status_code=503, detail="The imported tool state is no longer available")
            raise HTTPException(
                status_code=409,
                detail=(
                    "this Resources Server's tools ran in a tool sidecar, and the session's tool state was never read "
                    f"back from it ({TOOL_SIDECAR_IMPORT_STATE_PATH}); pair it with an Environment Server that grants "
                    "tool sidecars"
                ),
            )
        # Keep the marker until close: a lost verify reply may be resent to a verifier without a receipt.
        yield


async def _forget_collected_on_close(request: Request) -> AsyncIterator[None]:
    """Forget, once ``/close_session`` has answered, that the closed session's tool state was read back.

    A ``/verify`` that raised keeps the session in the set for its retry; a close ends that, so a redone attempt's new
    session leaves nothing behind.
    """
    yield
    collected: set[str] = request.app.state.nemo_gym_tool_state_collected
    collected.discard(request.session.get(SESSION_ID_KEY))
    # A close may carry no session cookie; it names the session in its body.
    body = await request.json()
    if isinstance(body, dict):
        collected.discard(body.get("resources_session_id"))


def _guard_route(app: FastAPI, path: str, guard: Any) -> None:
    """Add ``guard`` to the dependencies of the POST route at ``path``, in its place among the routes."""
    routes = app.router.routes
    [index] = [i for i, route in enumerate(routes) if isinstance(route, APIRoute) and route.path == path]
    route = routes[index]
    app.router.add_api_route(
        path,
        route.endpoint,
        methods=list(route.methods),
        name=route.name,
        response_model=route.response_model,
        dependencies=[*route.dependencies, Depends(guard)],
    )
    routes[index] = routes.pop()


# Commands in the sidecar. The Resources Server process is not on the group's network, so it reaches the tool host only by
# running commands in the sidecar through the provider.


async def _disconnect(sandbox: BorrowedSandbox) -> None:
    try:
        await sandbox.disconnect()
    except Exception:
        LOG.warning("Could not disconnect the borrowed tool sidecar client", exc_info=True)


class _SidecarShell:
    """A sidecar as :class:`SandboxPythonRuntime` installs into one: shell commands through ``sh``, files by upload."""

    def __init__(self, sidecar: AsyncSandboxSidecar, provider_name: str) -> None:
        self._sidecar = sidecar
        self.provider_name = provider_name

    async def exec(
        self, command: str, *, cwd: str | None = None, timeout_s: float, env: Mapping[str, str] | None = None
    ) -> SandboxExecResult:
        prefix = "".join(f"{name}={shlex.quote(value)} " for name, value in (env or {}).items())
        script = f"cd {shlex.quote(cwd)} && {prefix}{command}" if cwd else f"{prefix}{command}"
        return await self._sidecar.exec("sh", "-c", script, timeout_s=timeout_s)

    async def upload(self, local_path: Path | str, remote_path: str) -> None:
        await self._sidecar.upload(local_path, remote_path)


def _check(result: SandboxExecResult, action: str) -> None:
    if result.error_type is not None:
        raise RuntimeError(f"Could not {action} in the tool sidecar: {result.error_type}")
    if result.return_code != 0:
        detail = (result.stderr or result.stdout or "").strip()[-2000:] or f"exit code {result.return_code}"
        raise RuntimeError(f"Could not {action} in the tool sidecar: {detail}")


@functools.cache
def _sources_bytes(sources: tuple[tuple[str, str], ...]) -> bytes:
    """``nemo_gym``'s Python sources and each ``(directory, name in the archive)`` pair's, as a reproducible tarball.

    Fixed member times and order, and a gzip header without a time, keep the bytes the same for the same sources.
    """
    package = Path(nemo_gym.__file__).parent
    members = [(path, f"nemo_gym/{path.relative_to(package)}") for path in sorted(package.rglob("*.py"))]
    for directory, name in sources:
        root = Path(directory)
        members += [
            (path, f"{name}/{path.relative_to(root)}")
            for path in sorted(root.rglob("*.py"))
            if not {"tests", ".venv", "__pycache__"} & set(path.relative_to(root).parts)
        ]
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path, name in members:
            data = path.read_bytes()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(data))
    return gzip.compress(buffer.getvalue(), compresslevel=6, mtime=0)


async def _ready(sidecar: AsyncSandboxSidecar, python: str, port: int) -> bool:
    """Whether a tool host answers in the sidecar.

    Through ``sh``, so a sidecar without the runtime yet answers with exit 127 instead of a provider error.
    """
    command = shlex.join([python, "-E", "-s", _HOST, "--ready", str(port)])
    result = await sidecar.exec("sh", "-c", f"test -x {shlex.quote(python)} && exec {command}", timeout_s=30)
    return result.return_code == 0 and result.error_type is None


async def _call(
    sidecar: AsyncSandboxSidecar,
    python: str,
    port: int,
    method: str,
    path: str,
    body: Mapping[str, Any],
    *,
    cookies: Mapping[str, str],
) -> dict[str, Any]:
    """Send one HTTP request to the tool host from inside the sidecar; return its status, body and cookies.

    The request and the reply travel as files, so a large seed or state passes no argument or output limit.
    """
    call = f"{_ROOT}/calls/{uuid4().hex}"
    payload = json.dumps({"method": method, "path": path, "body": body, "cookies": dict(cookies)}).encode()
    with tempfile.TemporaryDirectory() as scratch:
        request = Path(scratch) / "request.json"
        await asyncio.to_thread(request.write_bytes, payload)
        await sidecar.upload(request, f"{call}.request.json")
    try:
        result = await sidecar.exec(
            python, "-E", "-s", _HOST, "--call", str(port), f"{call}.request.json", f"{call}.reply.json", timeout_s=300
        )
        _check(result, f"call {path} on the tool host")
        with tempfile.TemporaryDirectory() as scratch:
            local = Path(scratch) / "reply.json"
            await sidecar.download(f"{call}.reply.json", local)
            return json.loads(await asyncio.to_thread(local.read_text))
    finally:
        # The seed and the state stay in the sidecar no longer than the call, whether or not it succeeded. A failed
        # removal is logged, not raised over the call's own outcome.
        try:
            removed = await sidecar.exec("rm", "-f", f"{call}.request.json", f"{call}.reply.json", timeout_s=30)
            _check(removed, "remove the call's files")
        except Exception:
            LOG.warning("The tool sidecar kept the files of call %s", call, exc_info=True)
