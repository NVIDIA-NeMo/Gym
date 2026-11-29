# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MolDraft: build the 3D structure that a 2D chemical drawing depicts. Evaluation only.

The agent works in its own sandbox through four tools named as in the MolDraft paper (view_png_file, bash_kernel,
view_molecule, constraint_xtb). The implementations are Gym's own. Verification copies the agent's answer.xyz out as
bytes and scores it in a fresh grading sandbox, the only place the reference structure and the released verifier are
sent. Both sandboxes start with no network, and startup refuses any provider but OpenSandbox over verified HTTPS with
packet-level egress enforcement, so neither model-written commands nor grading code run on the host.

Not runnable yet. The loop that chooses tool calls, holds the model connection and dispatches the calls must run in
OpenSandbox as well, and no boxed agent runtime has been integrated with these tools: ``BOXED_AGENT_RUNTIMES`` is
empty. Until one is, startup refuses every ``agent_runtime`` and every tool call is refused before it reaches a
sandbox, so a host loop such as ``simple_agent`` cannot dispatch.
"""

import base64
import hashlib
import json
import logging
import posixpath
import shlex
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue, PrivateAttr, field_validator

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.core import PROVIDER_UNAVAILABLE, TOOL_OUTPUT_IMAGES_KEY, VERIFIER_ERROR, ToolOutputImage
from nemo_gym.sandbox import AsyncSandbox, SandboxConfig, SandboxExecResult, resolve_provider_config, upload_bytes
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSeedRejectedError,
    ResourcesSessionLostError,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.moldraft.cases import PINNED_SHA256, VERIFIER_PATH, MolDraftTask, registered_cases
from resources_servers.moldraft.verifier_fixture import (
    FIXTURE_CASES_PATH,
    create_fixture_server,
    fixture_request_model,
    invoke_fixture,
)


LOGGER = logging.getLogger(__name__)
HERE = Path(__file__).parent
# Agent runtimes that run the loop and its model connection in OpenSandbox and are smoke-tested with these tools.
BOXED_AGENT_RUNTIMES: frozenset[str] = frozenset()
RENDER_SCRIPT = "/tmp/.moldraft_render_xyz.py"
TIMEOUT_EXIT_CODES = (124, 137)
# The tool error format of MolDraft's released session records.
TOOL_ERROR = "Error: {error!r}\n Please fix your mistakes."


class MolDraftResourcesServerConfig(BaseResourcesServerConfig):
    sandbox_provider: str = "sandbox"
    image: str = Field(description="The sandbox image built from this directory's Dockerfile, pinned by digest")
    data_dir: str = Field(description="Absolute path of the local MolDraft-data copy, the source of registered cases")
    source_sha256: dict[str, str] = Field(
        default_factory=lambda: dict(PINNED_SHA256),
        description="SHA-256 of each data_dir file the registered cases and the verifier are read from",
    )
    agent_runtime: str | None = Field(
        default=None, description="The boxed agent runtime that runs the episode loop, one of BOXED_AGENT_RUNTIMES"
    )
    agent_sandbox: SandboxConfig
    grader_sandbox: SandboxConfig
    workspace_dir: str = "/workspace"
    # MolDraft does not publish these limits for its own tools.
    bash_timeout_s: int = 120
    # Every read out of a sandbox is cut in the sandbox, so the host never receives more than these.
    bash_max_bytes: int = 150_000
    max_file_bytes: int = 20_000_000
    # The paper's whole-case verification limit, covering both xTB runs.
    verify_timeout_s: int = 300
    inconclusive_verification_retries: int = 2
    exec_grace_s: float = 60.0
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED

    @field_validator("agent_sandbox", "grader_sandbox")
    @classmethod
    def _isolated(cls, block: SandboxConfig) -> SandboxConfig:
        if block.network != "no_network" or block.ttl_s is None:
            raise ValueError("moldraft sandboxes need network: no_network and a ttl_s")
        return block

    @field_validator("data_dir")
    @classmethod
    def _absolute(cls, data_dir: str) -> str:
        if not Path(data_dir).is_absolute():
            raise ValueError(f"data_dir must be an absolute path, got {data_dir!r}")
        return data_dir


class MolDraftSeedRequest(BaseSeedSessionRequest):
    model_config = ConfigDict(extra="allow")
    verifier_metadata: MolDraftTask


class MolDraftVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    verifier_metadata: MolDraftTask


class MolDraftVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    flag: str
    evaluation_completed: bool
    verification: dict[str, JsonValue] = Field(default_factory=dict)
    n_tool_calls: int = 0
    verify_ms: float = 0.0


class PngRequest(BaseModel):
    png_file_relative_path: str


class BashRequest(BaseModel):
    command: str


class ViewMoleculeRequest(BaseModel):
    xyz_file_relative_path: str
    left_right_deg: float
    up_down_deg: float
    reset_view: bool = False


class Constraint(BaseModel):
    atoms: list[int]
    value: float


class ConstraintXtbRequest(BaseModel):
    input_xyz: str
    output_xyz: str
    gfn_method: Literal["gfn0", "gfn1", "gfn2", "gfnff"] = "gfn2"
    ncores: int = Field(default=4, ge=1, le=64)
    charge: int | None = None
    uhf: int | None = None
    force_constant: float | None = None
    distance_constraints: list[Constraint] | None = None
    angle_constraints: list[Constraint] | None = None
    dihedral_constraints: list[Constraint] | None = None


class SandboxError(RuntimeError):
    """The sandbox or its provider failed, not the agent."""


@dataclass
class _Episode:
    task: MolDraftTask
    tool_calls: int = 0
    sandbox_error: str | None = None


class UnboxedAgentLoopError(RuntimeError):
    """The episode's agent loop is not a boxed runtime that may dispatch these tools."""


def check_agent_runtime(runtime: str | None) -> None:
    """Refuse an agent runtime unless it runs the loop and its model connection in OpenSandbox.

    The tools run model-written commands, so a loop on the host, such as ``simple_agent``, or one left unnamed, may
    not dispatch them. No boxed runtime is supported yet, so every value is refused.
    """
    if runtime not in BOXED_AGENT_RUNTIMES:
        raise UnboxedAgentLoopError(
            f"moldraft has no supported boxed agent runtime ({runtime!r} is not one of "
            f"{sorted(BOXED_AGENT_RUNTIMES)}), so it does not run episodes: see resources_servers/moldraft/README.md"
        )


def check_isolated_provider(provider_config: Mapping[str, object]) -> None:
    """Refuse a provider that is not OpenSandbox over verified HTTPS with packet-level egress enforcement.

    The agent's tools run model-written code and grading runs the verifier: neither may fall back to the host, cross
    an unverified connection, or start where a deny-all egress policy is not enforced.
    """
    ((name, options),) = provider_config.items()
    if name != "opensandbox":
        raise ValueError(f"moldraft runs its agent and grading sandboxes only on OpenSandbox, not {name!r}")
    options = options if isinstance(options, Mapping) else {}
    connection = options.get("connection") or {}
    domain = str(connection.get("domain") or "")
    protocol = domain.partition("://")[0] if "://" in domain else connection.get("protocol")
    if str(protocol).lower() != "https" or connection.get("tls_verify") is not True:
        raise ValueError("moldraft needs the OpenSandbox connection over https with tls_verify: true")
    if (options.get("networking") or {}).get("enforces_network_policy") is not True:
        raise ValueError(
            "moldraft needs networking.enforces_network_policy: true, declared only for a deployment that enforces "
            "egress policy at the packet level"
        )


def image_reply(raw: bytes) -> str | None:
    """The tool reply that shows ``raw`` to the model as an image, or None when it is no PNG, JPEG, GIF or WebP."""
    try:
        image = ToolOutputImage(image_url="data:image/png;base64," + base64.b64encode(raw).decode())
    except ValueError:
        return None
    return json.dumps({"result": "[image]", TOOL_OUTPUT_IMAGES_KEY: [image.model_dump(exclude_none=True)]})


def xcontrol(body: ConstraintXtbRequest) -> str:
    """The xTB ``$constrain`` block for the request's constraints, with xTB's 1-based atom numbers."""
    lines = ["$constrain"]
    if body.force_constant is not None:
        lines.append(f"  force constant={body.force_constant}")
    for kind, items in (
        ("distance", body.distance_constraints),
        ("angle", body.angle_constraints),
        ("dihedral", body.dihedral_constraints),
    ):
        for constraint in items or []:
            lines.append(f"  {kind}: {', '.join(str(i + 1) for i in constraint.atoms)}, {constraint.value}")
    return "\n".join([*lines, "$end", ""])


def _agent_key(session_id: str) -> str:
    return f"{session_id}/agent"


class MolDraftResourcesServer(SimpleResourcesServer):
    config: MolDraftResourcesServerConfig
    seed_request_model: ClassVar[type[BaseSeedSessionRequest]] = MolDraftSeedRequest
    owned_sandbox_blocks: ClassVar[Mapping[str, str]] = {
        "agent_sandbox": "sandbox_provider",
        "grader_sandbox": "sandbox_provider",
    }
    _episodes: dict[str, _Episode] = PrivateAttr(default_factory=dict)
    _cases: dict[str, MolDraftTask] | None = PrivateAttr(default=None)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        for tool in (self.view_png_file, self.bash_kernel, self.view_molecule, self.constraint_xtb):
            app.post(f"/{tool.__name__}")(tool)
        return app

    def check_sandbox_provider(self) -> None:
        check_agent_runtime(self.config.agent_runtime)
        check_isolated_provider(resolve_provider_config(self.config.sandbox_provider, self._global_config()))
        super().check_sandbox_provider()

    def _data_file(self, relative: str) -> bytes:
        return (Path(self.config.data_dir) / relative).read_bytes()

    def _path(self, relative: str) -> str:
        return posixpath.normpath(posixpath.join(self.config.workspace_dir, relative.strip()))

    # ----- session state -----

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._episodes

    async def initialize_session_state(self, session_id: str, body: MolDraftSeedRequest) -> None:
        task = body.verifier_metadata
        try:
            if self._cases is None:
                self._cases = registered_cases(Path(self.config.data_dir), self.config.source_sha256)
            registered = self._cases.get(task.case_id)
        except (OSError, ValueError) as error:
            raise ResourcesSeedRejectedError(f"data_dir holds no pinned MolDraft-data copy: {error}") from error
        if registered != task:
            # Before any file is read: a row cannot pick another drawing, reference, charge or spin.
            raise ResourcesSeedRejectedError(f"{task.case_id} does not match its registered MolDraft case")
        drawing = self._data_file(task.png)
        self._episodes[session_id] = _Episode(task)
        files = {self._path(task.png_name): drawing, RENDER_SCRIPT: (HERE / "render_xyz.py").read_bytes()}
        spec = self.sandboxes.spec(
            self.config.agent_sandbox,
            image=self.config.image,
            workdir=self.config.workspace_dir,
            metadata={"moldraft-role": "agent", "moldraft-case": task.case_id},
            files=files,
        )
        await self.sandboxes.create(_agent_key(session_id), spec)

    async def release_session_state(self, session_id: str) -> None:
        await self.sandboxes.stop(_agent_key(session_id))
        self._episodes.pop(session_id, None)

    # ----- sandbox helpers -----

    async def _exec(self, sandbox: AsyncSandbox, command: str, timeout_s: float) -> SandboxExecResult:
        try:
            result = await sandbox.exec(command, cwd=self.config.workspace_dir, timeout_s=timeout_s)
        except Exception as error:  # a transport or provider failure is infrastructure
            raise SandboxError(f"exec failed: {type(error).__name__}: {error}") from error
        if result.error_type is not None:
            raise SandboxError(f"exec error_type={result.error_type}: {(result.stderr or '')[-500:]}")
        return result

    async def _read(self, sandbox: AsyncSandbox, path: str) -> bytes | None:
        """A regular file's bytes, or None when it is missing or longer than max_file_bytes.

        ``head -c`` in the sandbox reads at most one byte past the limit, so a file that is large or still growing
        never sends more than that (base64 encoded) to the host.
        """
        q, limit = shlex.quote(path), self.config.max_file_bytes
        result = await self._exec(sandbox, f"[ -f {q} ] && head -c {limit + 1} -- {q} | base64 -w0 || echo -", 300)
        encoded = (result.stdout or "").strip()
        if encoded == "-":
            return None
        try:
            data = base64.b64decode(encoded, validate=True)
        except ValueError as error:
            raise SandboxError(f"bounded read of {path} answered {encoded[:200]!r}") from error
        if len(data) > limit:
            LOGGER.warning("moldraft: %s is longer than max_file_bytes (%d), treated as missing", path, limit)
            return None
        return data

    async def _tool(self, request: Request, run: Callable[[AsyncSandbox], Awaitable[str]]) -> PlainTextResponse:
        try:
            check_agent_runtime(self.config.agent_runtime)
        except UnboxedAgentLoopError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        session_id = request.session.get(SESSION_ID_KEY, "")
        async with self.session_lock(session_id):
            episode, sandbox = self._episodes.get(session_id), self.sandboxes.get(_agent_key(session_id))
            if episode is None or sandbox is None:
                raise ResourcesSessionLostError(f"moldraft session {session_id} has no sandbox")
            episode.tool_calls += 1
            if episode.sandbox_error is None:
                try:
                    return PlainTextResponse(await run(sandbox))
                except SandboxError as error:
                    episode.sandbox_error = str(error)  # verify masks the episode
                    LOGGER.error("moldraft: tool sandbox of %s failed: %s", episode.task.case_id, error)
            return PlainTextResponse(TOOL_ERROR.format(error=RuntimeError("sandbox unavailable")))

    # ----- tools -----

    async def view_png_file(self, request: Request, body: PngRequest) -> PlainTextResponse:
        async def run(sandbox: AsyncSandbox) -> str:
            path = self._path(body.png_file_relative_path)
            raw = await self._read(sandbox, path)
            if raw is None:
                return TOOL_ERROR.format(error=FileNotFoundError(f"PNG file not found: {path}"))
            return image_reply(raw) or TOOL_ERROR.format(error=ValueError(f"Not a PNG image: {path}"))

        return await self._tool(request, run)

    async def bash_kernel(self, request: Request, body: BashRequest) -> PlainTextResponse:
        timeout_s = self.config.bash_timeout_s

        limit, cut = self.config.bash_max_bytes, f"--moldraft-cut-{uuid.uuid4().hex}--"

        async def run(sandbox: AsyncSandbox) -> str:
            # The output stays in the sandbox. The host gets the exit code, the size, and at most bash_max_bytes of it:
            # all of it, or its head and tail around a cut marker, the way MolDraft's records show long outputs.
            command = (
                f'out=$(mktemp) && timeout -k 5 {timeout_s} bash -c {shlex.quote(body.command)} < /dev/null > "$out" '
                f'2>&1; rc=$?; n=$(wc -c < "$out"); echo "$rc $n"; if [ "$n" -le {limit} ]; then cat "$out"; '
                f'else head -c {limit // 2} "$out"; echo {cut}; tail -c {limit - limit // 2} "$out"; fi; rm -f "$out"'
            )
            started = time.monotonic()
            status, _, output = (
                (await self._exec(sandbox, command, timeout_s + self.config.exec_grace_s)).stdout or ""
            ).partition("\n")
            try:
                return_code, size = (int(value) for value in status.split())
            except ValueError as error:
                raise SandboxError(f"bash_kernel wrapper answered {status[:200]!r}") from error
            if return_code in TIMEOUT_EXIT_CODES and time.monotonic() - started >= timeout_s - 1:
                return "[TIMEOUT]"
            if size <= limit:
                return output
            head, _, tail = output.partition(f"{cut}\n")
            return (
                f"{head}\n\n[... OMITTED ~{(size - limit) // 4} TOKENS ...]\n\n{tail}"
                "\n\n\n[HINT] Output was large. Narrow your grep (tighter line range/pattern)."
            )

        return await self._tool(request, run)

    async def view_molecule(self, request: Request, body: ViewMoleculeRequest) -> PlainTextResponse:
        async def run(sandbox: AsyncSandbox) -> str:
            xyz, q = self._path(body.xyz_file_relative_path), shlex.quote
            folder, name = posixpath.split(xyz)
            state, png = f"{folder}/.{name}.view.json", f"/tmp/.moldraft-view-{uuid.uuid4().hex}.png"
            if (await self._exec(sandbox, f"[ -f {q(xyz)} ]", 60)).return_code != 0:
                return f"Error in view_molecule: XYZ file not found at: {xyz}"
            command = (
                f"python {RENDER_SCRIPT} {q(xyz)} {q(state)} {q(png)} {body.left_right_deg} {body.up_down_deg} "
                f"{int(body.reset_view)} 2>&1 | tail -c 2000"
            )
            result = await self._exec(sandbox, command, 120)
            raw = await self._read(sandbox, png)
            await self._exec(sandbox, f"rm -f {q(png)}", 60)
            reply = image_reply(raw) if raw is not None else None
            return reply or f"Error in view_molecule: {(result.stdout or '').strip()}"

        return await self._tool(request, run)

    async def constraint_xtb(self, request: Request, body: ConstraintXtbRequest) -> PlainTextResponse:
        async def run(sandbox: AsyncSandbox) -> str:
            workspace, q = self.config.workspace_dir, shlex.quote
            source, target = self._path(body.input_xyz), self._path(body.output_xyz)
            for given, path in ((body.input_xyz, source), (body.output_xyz, target)):
                if not path.startswith(workspace + "/"):
                    error = f"Security violation: Path '{given}' is outside the working directory."
                    return json.dumps({"return_code": 1, "error": error})
            if (await self._exec(sandbox, f"[ -f {q(source)} ]", 60)).return_code != 0:
                return json.dumps({"return_code": 1, "error": f"File not found: {body.input_xyz}"})
            method = "--gfnff" if body.gfn_method == "gfnff" else f"--gfn {body.gfn_method[-1]}"
            args = f"{method} -P {body.ncores}"
            args += "" if body.charge is None else f" --chrg {body.charge}"
            args += "" if body.uhf is None else f" --uhf {body.uhf}"
            work = f"/tmp/.moldraft-xtb-{uuid.uuid4().hex}"
            if any((body.distance_constraints, body.angle_constraints, body.dihedral_constraints)):
                try:
                    await upload_bytes(sandbox, path=f"{work}.inp", data=xcontrol(body).encode())
                except Exception as error:
                    raise SandboxError(f"upload failed: {type(error).__name__}: {error}") from error
                args += f" --input {work}.inp"
            log = posixpath.splitext(target)[0] + ".log"
            # xTB writes into its working directory: run it in a scratch copy, then deliver the geometry and the log.
            command = (
                f"mkdir -p {work} && cp {q(source)} {work}/in.xyz && cd {work} && "
                f"xtb in.xyz --opt {args} > out.log 2> err.log; rc=$?; mkdir -p {q(posixpath.dirname(target))}; "
                f"cp out.log {q(log)} 2>/dev/null; if [ -f xtbopt.xyz ]; then cp xtbopt.xyz {q(target)}; "
                f"echo HAS_XYZ; fi; echo RC=$rc; tail -c 4000 err.log; cd / && rm -rf {work} {work}.inp"
            )
            out = (await self._exec(sandbox, command, 3600)).stdout or ""
            rc_line = next((line for line in out.splitlines() if line.startswith("RC=")), "RC=-1")
            rc = int(rc_line[3:])
            return json.dumps(
                {
                    "return_code": rc,
                    "output_xyz": target if "HAS_XYZ" in out.splitlines() else None,
                    "log_path": log,
                    "error_msg": out.split(rc_line, 1)[-1].strip() if rc != 0 else None,
                }
            )

        return await self._tool(request, run)

    # ----- verify -----

    async def verify(self, request: Request, body: MolDraftVerifyRequest) -> MolDraftVerifyResponse:
        session_id = request.session.get(SESSION_ID_KEY, "")
        started = time.monotonic()
        tool_calls = 0

        def respond(fields: dict[str, object]) -> MolDraftVerifyResponse:
            timing = {"n_tool_calls": tool_calls, "verify_ms": (time.monotonic() - started) * 1000}
            return MolDraftVerifyResponse.model_validate(body.model_dump() | timing | fields)

        def masked(kind: str, reason: str) -> MolDraftVerifyResponse:
            LOGGER.error("moldraft: masked %s (%s): %s", body.verifier_metadata.case_id, kind, reason)
            return respond(
                {
                    "reward": 0.0,
                    "flag": kind,
                    "mask_sample": True,
                    "evaluation_completed": False,
                    "failure_kind": kind,
                    "failure_reason": reason[-2000:],
                }
            )

        async with self.verifying(session_id) as verification:
            if verification.is_lost:
                lost = lost_session_verification(f"moldraft session {session_id} is gone")
                return respond({**lost, "flag": lost["failure_kind"], "evaluation_completed": False})
            if verification.is_live:
                episode, sandbox = self._episodes[session_id], self.sandboxes.get(_agent_key(session_id))
                tool_calls = episode.tool_calls
                try:
                    if episode.sandbox_error is not None or sandbox is None:
                        raise SandboxError(episode.sandbox_error or "the agent sandbox is gone")
                    answer = await self._read(sandbox, self._path("answer.xyz"))
                except SandboxError as error:
                    return masked(PROVIDER_UNAVAILABLE, str(error))
                finally:
                    await self.sandboxes.stop(_agent_key(session_id))  # nothing the agent does from here can count
                verification.retain((episode.task, answer, tool_calls))
            task, answer, tool_calls = verification.retained
            if task != body.verifier_metadata:
                return masked(VERIFIER_ERROR, f"verify names another case than the registered seed {task.case_id}")
            try:
                record = await self._grade(session_id, task, answer)
            except (OSError, ValueError, SandboxError) as error:
                return masked(VERIFIER_ERROR, f"{type(error).__name__}: {error}")
        passed = record.get("overall_pass") is True
        flag = str(record.get("flag", "verification_unresolved"))
        return respond(
            {
                "reward": float(passed),
                "flag": flag,
                "verification": record,
                "evaluation_completed": True,
                "failure_kind": None if passed else f"moldraft:{flag}",
            }
        )

    async def _grade(self, session_id: str, task: MolDraftTask, answer: bytes | None) -> dict[str, JsonValue]:
        """The released verifier on the answer in a fresh grading sandbox, under the whole-case watchdog.

        A sandbox or provider failure, or a verifier that writes no verdict, is inconclusive: it is retried on a new
        sandbox, and raises ``SandboxError`` once the retries are spent. A watchdog timeout is the benchmark's own
        ``align_timeout`` verdict, a failed case.
        """
        if answer is None:
            return {"flag": "no_answer", "overall_pass": False, "error": "No archived answer.xyz"}
        verifier = self._data_file(VERIFIER_PATH)
        if hashlib.sha256(verifier).hexdigest() != self.config.source_sha256.get(VERIFIER_PATH):
            raise ValueError(f"{VERIFIER_PATH} in data_dir does not have the pinned SHA-256")
        workspace = self.config.workspace_dir
        files = {
            f"{workspace}/reference.xyz": self._data_file(task.reference),
            f"{workspace}/answer.xyz": answer,
            f"{workspace}/structure_verifier.py": verifier,
            f"{workspace}/grade_answer.py": (HERE / "grade_answer.py").read_bytes(),
        }
        spec = self.sandboxes.spec(
            self.config.grader_sandbox,
            image=self.config.image,
            workdir=workspace,
            metadata={"moldraft-role": "grader", "moldraft-case": task.case_id},
            files=files,
        )
        timeout_s = self.config.verify_timeout_s
        command = (
            f"timeout -k 5 {timeout_s} python grade_answer.py reference.xyz answer.xyz {task.charge} {task.uhf} "
            "work verdict.json > log.txt 2>&1"
        )
        attempts = 1 + self.config.inconclusive_verification_retries
        for attempt in range(1, attempts + 1):
            key = f"{session_id}/grader/{uuid.uuid4().hex}"
            try:
                sandbox = await self.sandboxes.create(key, spec)
                result = await self._exec(sandbox, command, timeout_s + self.config.exec_grace_s)
                if result.return_code in TIMEOUT_EXIT_CODES:
                    message = f"External verification watchdog exceeded {timeout_s} seconds"
                    return {"flag": "align_timeout", "overall_pass": False, "verifier_error": True, "error": message}
                verdict = await self._read(sandbox, f"{workspace}/verdict.json")
                if verdict is None:
                    log = (await self._exec(sandbox, "tail -c 1500 log.txt", 60)).stdout or ""
                    raise SandboxError(f"verifier exited {result.return_code} without a verdict: {log}")
                return json.loads(verdict)
            except Exception as error:  # a failed grading sandbox is inconclusive, not a failed answer
                failure = error
                LOGGER.warning(
                    "moldraft: grading %d/%d of %s inconclusive: %s", attempt, attempts, task.case_id, error
                )
            finally:
                await self.sandboxes.stop(key)
        raise SandboxError(f"grading inconclusive on {attempts} sandboxes: {failure}") from failure


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=create_fixture_server,
    request_model=fixture_request_model(),
    cases_path=FIXTURE_CASES_PATH,
    invoke=invoke_fixture,
)


if __name__ == "__main__":
    MolDraftResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = MolDraftResourcesServer.run_webserver()  # noqa: F401
