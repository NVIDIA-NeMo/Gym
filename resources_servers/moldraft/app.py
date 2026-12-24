# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MolDraft: build the 3D structure a 2D drawing depicts, scored by the released MolDraft verifier.

The agent works in an OpenSandbox box through four tools named and described as in the MolDraft paper (view_png_file,
bash_kernel, view_molecule, constraint_xtb), with the argument names and result formats of the released session
records. The implementations are ours. Image results come back under "tool_output_images", which simple_agent sends
to the model as images after the turn's tool outputs. verify() copies answer.xyz out and scores it in a grading box,
never the agent's, so nothing the agent changed in its own box can touch the verdict.
"""

import asyncio
import base64
import io
import json
import logging
import posixpath
import shlex
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Union

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.config import get_global_config_dict
from nemo_gym.core import TOOL_OUTPUT_IMAGES_KEY
from nemo_gym.sandbox import AsyncSandbox, SandboxSpec, create_provider, resolve_provider_config
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)


LOGGER = logging.getLogger(__name__)
HERE = Path(__file__).parent
TIMEOUT_EXIT_CODES = (124, 137)
RENDER_IN_BOX = "/tmp/.moldraft_render_xyz.py"
# Tool-result formats as they appear in MolDraft's released session records.
TOOL_ERROR = "Error: {error!r}\n Please fix your mistakes."


class MolDraftConfig(BaseResourcesServerConfig):
    sandbox_provider: Union[str, dict[str, Any]] = "sandbox"
    image: str
    # SandboxSpec fields other than image: ttl_s, ready_timeout_s, resources, provider_options (deny-all egress).
    sandbox_spec: dict[str, Any] = Field(default_factory=dict)
    # The directory row paths (png, reference) are relative to: a MolDraft-data checkout or a generated set.
    # A relative data_dir is taken from the Gym root (servers run in their own directory).
    data_dir: str
    # The released verifier, structure_verifier.py v18. Default: benchmark/ in data_dir (a MolDraft-data checkout).
    verifier_file: Optional[str] = None
    workspace_dir: str = "/workspace"
    # Not published for MolDraft's own tools, so these are ours.
    bash_timeout_s: int = 120
    bash_max_chars: int = 150_000
    max_image_edge: Optional[int] = None
    max_file_bytes: int = 20_000_000
    verify_timeout_s: int = 300  # the paper's per-case verification limit
    inconclusive_verification_retries: int = 2  # fresh grading boxes after a box or provider failure
    # Grading boxes are reused, one verification at a time each: starting a box per verify is slow under load.
    grading_pool_size: int = 16
    exec_grace_s: float = 60.0
    idle_timeout_s: float = 3600.0


class MolDraftSeedRequest(BaseSeedSessionRequest):
    model_config = ConfigDict(extra="allow")
    verifier_metadata: dict[str, Any]


class MolDraftVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    verifier_metadata: dict[str, Any]


class MolDraftVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    flag: str = ""
    evaluation_completed: bool = True
    verification: dict[str, Any] = Field(default_factory=dict)
    n_tool_calls: int = 0
    episode_s: float = 0.0
    verify_s: float = 0.0
    box_id: Optional[str] = None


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
    ncores: int = 4
    charge: Optional[int] = None
    uhf: Optional[int] = None
    force_constant: Optional[float] = None
    distance_constraints: Optional[list[Constraint]] = None
    angle_constraints: Optional[list[Constraint]] = None
    dihedral_constraints: Optional[list[Constraint]] = None


class BoxError(RuntimeError):
    """The box or its provider failed, not the agent."""


@dataclass
class Episode:
    meta: dict[str, Any]
    box: Optional[AsyncSandbox] = None
    infra_error: Optional[str] = None
    n_tool_calls: int = 0
    started: float = field(default_factory=time.monotonic)
    last_used: float = field(default_factory=time.monotonic)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def png_data_url(raw: bytes, max_edge: Optional[int]) -> str:
    """A PNG data URL, shrunk to max_edge on its longest side when a cap is set."""
    if max_edge:
        with Image.open(io.BytesIO(raw)) as im:
            if max(im.size) > max_edge:
                im.thumbnail((max_edge, max_edge))
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                raw = buf.getvalue()
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def cut_middle(text: str, limit: int) -> str:
    """Keep the head and tail of a long output, marked the way MolDraft's records show (4 characters a token)."""
    if len(text) <= limit:
        return text
    head = limit // 2
    return (
        f"{text[:head]}\n\n[... OMITTED ~{(len(text) - limit) // 4} TOKENS ...]\n\n{text[-(limit - head) :]}"
        "\n\n\n[HINT] Output was large. Narrow your grep (tighter line range/pattern)."
    )


def xcontrol(body: ConstraintXtbRequest) -> str:
    """The xTB $constrain block (xtb-docs "Detailed input"), 1-based atom numbers."""
    lines = ["$constrain"]
    if body.force_constant is not None:
        lines.append(f"  force constant={body.force_constant}")
    for kind, items in (
        ("distance", body.distance_constraints),
        ("angle", body.angle_constraints),
        ("dihedral", body.dihedral_constraints),
    ):
        for c in items or []:
            lines.append(f"  {kind}: {', '.join(str(i + 1) for i in c.atoms)}, {c.value}")
    return "\n".join([*lines, "$end", ""])


class MolDraftResourcesServer(SimpleResourcesServer):
    config: MolDraftConfig
    _episodes: dict[str, Episode] = PrivateAttr(default_factory=dict)
    _provider: Any = PrivateAttr(default=None)
    _idle_graders: list[AsyncSandbox] = PrivateAttr(default_factory=list)
    _grader_slots: Optional[asyncio.Semaphore] = PrivateAttr(default=None)

    @property
    def _data(self) -> Path:
        return HERE.parents[1] / self.config.data_dir  # an absolute data_dir stays as it is

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        for name in ("view_png_file", "bash_kernel", "view_molecule", "constraint_xtb", "close_session"):
            app.post(f"/{name}")(getattr(self, name))
        inner = app.router.lifespan_context

        async def lifespan(app: FastAPI):
            reaper = asyncio.create_task(self._reap_idle())
            try:
                async with inner(app) as state:
                    yield state
            finally:
                reaper.cancel()
                await asyncio.gather(*(self._close(sid) for sid in list(self._episodes)), return_exceptions=True)
                await asyncio.gather(*(self._stop(box) for box in self._idle_graders), return_exceptions=True)

        app.router.lifespan_context = asynccontextmanager(lifespan)
        return app

    # ----- boxes -----

    async def _start_box(self) -> AsyncSandbox:
        if self._provider is None:
            sp = self.config.sandbox_provider
            self._provider = create_provider(
                resolve_provider_config(sp, None if isinstance(sp, dict) else get_global_config_dict())
            )
        spec = SandboxSpec(image=self.config.image, workdir=self.config.workspace_dir, **self.config.sandbox_spec)
        box = AsyncSandbox(self._provider, spec, owns_provider=False)
        try:
            await box.start()
            await self._exec(box, f"mkdir -p {shlex.quote(self.config.workspace_dir)}", 60)
        except BaseException as e:
            await self._stop(box)
            raise BoxError(f"box start failed: {type(e).__name__}: {e}") from e
        return box

    async def _stop(self, box: Optional[AsyncSandbox]) -> None:
        if box is not None:
            try:
                await box.stop()
            except Exception:  # noqa: BLE001  the TTL is the backstop
                LOGGER.exception("moldraft: box stop failed")

    async def _exec(self, box: AsyncSandbox, script: str, timeout_s: float):
        try:
            result = await box.exec(script, cwd=self.config.workspace_dir, timeout_s=timeout_s)
        except Exception as e:  # noqa: BLE001  transport or provider failure is infra
            raise BoxError(f"exec failed: {type(e).__name__}: {e}") from e
        if result.error_type is not None:
            raise BoxError(f"exec error_type={result.error_type}: {(result.stderr or '')[-500:]}")
        return result

    async def _put(self, box: AsyncSandbox, data: bytes, target: str) -> None:
        with tempfile.TemporaryDirectory(prefix="moldraft-") as tmp:
            (Path(tmp) / "f").write_bytes(data)
            try:
                await box.upload(Path(tmp) / "f", target)
            except Exception as e:  # noqa: BLE001
                raise BoxError(f"upload failed: {type(e).__name__}: {e}") from e

    async def _get(self, box: AsyncSandbox, source: str) -> Optional[bytes]:
        """A regular file's bytes, None when it is missing or over max_file_bytes."""
        q = shlex.quote(source)
        size = (await self._exec(box, f"[ -f {q} ] && wc -c < {q} || echo -1", 60)).stdout.strip()
        if int(size or -1) < 0 or int(size) > self.config.max_file_bytes:
            return None
        with tempfile.TemporaryDirectory(prefix="moldraft-") as tmp:
            try:
                await box.download(source, Path(tmp) / "f")
            except Exception as e:  # noqa: BLE001
                raise BoxError(f"download failed: {type(e).__name__}: {e}") from e
            return (Path(tmp) / "f").read_bytes()

    # ----- session -----

    async def seed_session(self, request: Request, body: MolDraftSeedRequest) -> BaseSeedSessionResponse:
        sid = request.session[SESSION_ID_KEY]
        await self._close(sid)
        ep = self._episodes[sid] = Episode(meta=body.verifier_metadata)
        try:
            ep.box = await self._start_box()
            png = (self._data / ep.meta["png"]).read_bytes()
            await self._put(ep.box, png, self._path(ep.meta["png_name"]))
            await self._put(ep.box, (HERE / "render_xyz.py").read_bytes(), RENDER_IN_BOX)
        except (BoxError, OSError) as e:  # a box failure, or a row whose drawing is missing on this host
            ep.infra_error = str(e)  # tools answer with an error and verify masks the episode
            LOGGER.error("moldraft: seed failed for %s: %s", ep.meta.get("case_id"), e)
        return BaseSeedSessionResponse()

    async def close_session(self, request: Request) -> PlainTextResponse:
        await self._close(request.session.get(SESSION_ID_KEY, ""))
        return PlainTextResponse("")

    async def _close(self, sid: str) -> None:
        ep = self._episodes.pop(sid, None)
        if ep is not None:
            async with ep.lock:
                await self._stop(ep.box)
                ep.box = None

    async def _reap_idle(self) -> None:
        while True:
            await asyncio.sleep(60)
            now = time.monotonic()
            for sid in [s for s, ep in self._episodes.items() if now - ep.last_used > self.config.idle_timeout_s]:
                LOGGER.warning("moldraft: stopping box of idle session %s", sid)
                await self._close(sid)

    def _path(self, relative: str) -> str:
        return posixpath.normpath(posixpath.join(self.config.workspace_dir, relative.strip()))

    async def _tool(self, request: Request, fn) -> PlainTextResponse:
        ep = self._episodes.get(request.session.get(SESSION_ID_KEY, ""))
        if ep is None or ep.box is None or ep.infra_error is not None:
            return PlainTextResponse(TOOL_ERROR.format(error=RuntimeError("sandbox unavailable")))
        ep.last_used = time.monotonic()
        ep.n_tool_calls += 1
        async with ep.lock:
            try:
                return PlainTextResponse(await fn(ep))
            except BoxError as e:
                ep.infra_error = str(e)
                LOGGER.error("moldraft: tool failed: %s", e)
                return PlainTextResponse(TOOL_ERROR.format(error=RuntimeError("sandbox unavailable")))

    # ----- tools -----

    async def view_png_file(self, request: Request, body: PngRequest) -> PlainTextResponse:
        async def run(ep: Episode) -> str:
            path = self._path(body.png_file_relative_path)
            raw = await self._get(ep.box, path)
            if raw is None:
                return TOOL_ERROR.format(error=FileNotFoundError(f"PNG file not found: {path}"))
            try:
                url = png_data_url(raw, self.config.max_image_edge)
            except Exception as e:  # noqa: BLE001  not an image: the model sees the error
                return TOOL_ERROR.format(error=e)
            return json.dumps({"text": "[image]", TOOL_OUTPUT_IMAGES_KEY: [{"image_url": url}]})

        return await self._tool(request, run)

    async def bash_kernel(self, request: Request, body: BashRequest) -> PlainTextResponse:
        c = self.config

        async def run(ep: Episode) -> str:
            script = f"timeout -k 5 {c.bash_timeout_s} bash -c {shlex.quote(body.command)} < /dev/null 2>&1"
            started = time.monotonic()
            result = await self._exec(ep.box, script, c.bash_timeout_s + c.exec_grace_s)
            if result.return_code in TIMEOUT_EXIT_CODES and time.monotonic() - started >= c.bash_timeout_s - 1:
                return "[TIMEOUT]"
            return cut_middle((result.stdout or "") + (result.stderr or ""), c.bash_max_chars)

        return await self._tool(request, run)

    async def view_molecule(self, request: Request, body: ViewMoleculeRequest) -> PlainTextResponse:
        async def run(ep: Episode) -> str:
            xyz, q = self._path(body.xyz_file_relative_path), shlex.quote
            folder, name = posixpath.split(xyz)
            state, png = f"{folder}/.{name}.view.json", f"/tmp/.moldraft-view-{uuid.uuid4().hex}.png"
            if (await self._exec(ep.box, f"[ -f {q(xyz)} ]", 60)).return_code != 0:
                return f"Error in view_molecule: XYZ file not found at: {xyz}"
            script = (
                f"python {RENDER_IN_BOX} {q(xyz)} {q(state)} {q(png)} {body.left_right_deg} {body.up_down_deg} "
                f"{int(body.reset_view)} 2>&1 | tail -c 2000"
            )
            result = await self._exec(ep.box, script, 120)
            raw = await self._get(ep.box, png)
            await self._exec(ep.box, f"rm -f {q(png)}", 60)
            if raw is None:
                return f"Error in view_molecule: {(result.stdout or '').strip()}"
            return json.dumps(
                {
                    "text": "[image]",
                    TOOL_OUTPUT_IMAGES_KEY: [{"image_url": png_data_url(raw, self.config.max_image_edge)}],
                }
            )

        return await self._tool(request, run)

    async def constraint_xtb(self, request: Request, body: ConstraintXtbRequest) -> PlainTextResponse:
        async def run(ep: Episode) -> str:
            ws, q = self.config.workspace_dir, shlex.quote
            src, dst = self._path(body.input_xyz), self._path(body.output_xyz)
            for given, path in ((body.input_xyz, src), (body.output_xyz, dst)):
                if not path.startswith(ws + "/"):
                    error = f"Security violation: Path '{given}' is outside the working directory."
                    return json.dumps({"return_code": 1, "error": error})
            if (await self._exec(ep.box, f"[ -f {q(src)} ]", 60)).return_code != 0:
                return json.dumps({"return_code": 1, "error": f"File not found: {body.input_xyz}"})
            method = "--gfnff" if body.gfn_method == "gfnff" else f"--gfn {body.gfn_method[-1]}"
            args = f"{method} -P {int(body.ncores)}"
            args += "" if body.charge is None else f" --chrg {int(body.charge)}"
            args += "" if body.uhf is None else f" --uhf {int(body.uhf)}"
            work = f"/tmp/.moldraft-xtb-{uuid.uuid4().hex}"
            if any((body.distance_constraints, body.angle_constraints, body.dihedral_constraints)):
                await self._put(ep.box, xcontrol(body).encode(), f"{work}.inp")
                args += f" --input {work}.inp"
            log = posixpath.splitext(dst)[0] + ".log"
            # xTB writes into its working directory: run it in a scratch copy, then deliver the optimised geometry and log.
            script = (
                f"mkdir -p {work} && cp {q(src)} {work}/in.xyz && cd {work} && xtb in.xyz --opt {args} > out.log 2> err.log; "
                f"rc=$?; mkdir -p {q(posixpath.dirname(dst))}; cp out.log {q(log)} 2>/dev/null; "
                f"if [ -f xtbopt.xyz ]; then cp xtbopt.xyz {q(dst)}; echo HAS_XYZ; fi; echo RC=$rc; tail -c 4000 err.log; "
                f"cd / && rm -rf {work} {work}.inp"
            )
            result = await self._exec(ep.box, script, 3600)
            out = result.stdout or ""
            rc_line = next((line for line in out.splitlines() if line.startswith("RC=")), "RC=-1")
            rc = int(rc_line[3:])
            return json.dumps(
                {
                    "return_code": rc,
                    "output_xyz": dst if "HAS_XYZ" in out.splitlines() else None,
                    "log_path": log,
                    "error_msg": out.split(rc_line, 1)[-1].strip() if rc != 0 else None,
                }
            )

        return await self._tool(request, run)

    # ----- verify -----

    async def verify(self, request: Request, body: MolDraftVerifyRequest) -> MolDraftVerifyResponse:
        started, meta = time.monotonic(), body.verifier_metadata
        ep = self._episodes.pop(request.session.get(SESSION_ID_KEY, ""), None)
        fields = (
            {
                "n_tool_calls": ep.n_tool_calls,
                "episode_s": started - ep.started,
                "box_id": ep.box.sandbox_id if ep and ep.box else None,
            }
            if ep
            else {}
        )

        def response(reward: float, flag: str, record: dict, **extra) -> MolDraftVerifyResponse:
            return MolDraftVerifyResponse(
                **body.model_dump(),
                **fields,
                reward=reward,
                flag=flag,
                verification=record,
                verify_s=time.monotonic() - started,
                **extra,
            )

        def masked(kind: str, reason: str) -> MolDraftVerifyResponse:
            LOGGER.error("moldraft: masked %s: %s", kind, reason)
            return response(
                0.0,
                kind,
                {},
                mask_sample=True,
                evaluation_completed=False,
                failure_kind=kind,
                failure_reason=reason[-2000:],
            )

        if ep is None:
            return masked("session_lost", "no box for this session")
        async with ep.lock:
            try:
                if ep.infra_error is not None or ep.box is None:
                    return masked("provider_unavailable", ep.infra_error or "no box")
                answer = await self._get(ep.box, self._path("answer.xyz"))
            except BoxError as e:
                return masked("provider_unavailable", str(e))
            finally:
                await self._stop(ep.box)
                ep.box = None
        for attempt in range(self.config.inconclusive_verification_retries + 1):
            try:
                record = await self._grade(meta, answer)
                break
            except OSError as e:  # the row's reference or the verifier file is missing on this host
                return masked("data_error", str(e))
            except BoxError as e:
                LOGGER.warning("moldraft: grading attempt %d failed: %s", attempt + 1, e)
                if attempt == self.config.inconclusive_verification_retries:
                    return masked("verifier_error", str(e))
        passed = bool(record.get("overall_pass"))
        return response(
            float(passed), record["flag"], record, failure_kind=None if passed else f"moldraft:{record['flag']}"
        )

    async def _grade(self, meta: dict[str, Any], answer: Optional[bytes]) -> dict[str, Any]:
        """The released verifier on answer.xyz in a grading box (never the agent's), under the whole-case watchdog."""
        if answer is None:
            return {"flag": "no_answer", "overall_pass": False, "error": "No archived answer.xyz"}
        data, g = self._data, f"/tmp/.moldraft-grade-{uuid.uuid4().hex}"
        if self._grader_slots is None:
            self._grader_slots = asyncio.Semaphore(self.config.grading_pool_size)
        async with self._grader_slots:
            box = self._idle_graders.pop() if self._idle_graders else await self._start_box()
            try:
                record = await self._grade_in(box, data, g, meta, answer)
            except BaseException:
                await self._stop(box)  # a box that failed mid-verify is not reused
                raise
            self._idle_graders.append(box)
            return record

    async def _grade_in(
        self, box: AsyncSandbox, data: Path, g: str, meta: dict[str, Any], answer: bytes
    ) -> dict[str, Any]:
        try:
            await self._exec(box, f"mkdir -p {g}", 60)
            await self._put(box, (data / meta["reference"]).read_bytes(), f"{g}/reference.xyz")
            await self._put(box, answer, f"{g}/answer.xyz")
            await self._put(
                box,
                Path(self.config.verifier_file or data / "benchmark/structure_verifier.py").read_bytes(),
                f"{g}/structure_verifier.py",
            )
            await self._put(box, (HERE / "moldraft_verify.py").read_bytes(), f"{g}/moldraft_verify.py")
            t = self.config.verify_timeout_s
            script = (
                f"cd {g} && timeout -k 5 {t} python moldraft_verify.py reference.xyz answer.xyz "
                f"{int(meta['charge'])} {int(meta['uhf'])} {g}/work {g}/out.json > log.txt 2>&1; echo $?"
            )
            rc = (await self._exec(box, script, t + self.config.exec_grace_s)).stdout.strip()
            if rc in map(str, TIMEOUT_EXIT_CODES):
                return {
                    "flag": "align_timeout",
                    "overall_pass": False,
                    "verifier_error": True,
                    "error": f"External verification watchdog exceeded {t} seconds",
                }
            out = await self._get(box, f"{g}/out.json")
            if out is None:
                log = await self._get(box, f"{g}/log.txt") or b""
                raise BoxError(f"verifier rc={rc} wrote no verdict: {log.decode(errors='replace')[-1500:]}")
            return json.loads(out)
        finally:
            await self._exec(box, f"rm -rf {g}", 60)


if __name__ == "__main__":
    MolDraftResourcesServer.run_webserver()
