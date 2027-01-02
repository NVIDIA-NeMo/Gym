# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Video-to-Blender recreation: the policy's Blender Python script builds a scene in one sandbox, a second sandbox
renders the saved scene with fixed settings, and the frames are scored against the reference frames. The candidate
never runs where the frames are rendered."""

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import shlex
import shutil
import tempfile
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar, Literal, NamedTuple

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.config import get_global_config_dict
from nemo_gym.core import VERIFIER_ERROR, NgFailureEvent
from nemo_gym.sandbox import (
    AsyncSandbox,
    SandboxSpec,
    create_provider,
    get_provider_class,
    provider_capabilities,
    resolve_provider_config,
    resolve_provider_metadata,
)
from nemo_gym.server_runtime import (
    TOOL_CALL_ID_HEADER,
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    CheckpointMode,
    ResourcesSessionLostError,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
    observe_programmatic_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.blender_video.reward import rollout_reward
from resources_servers.blender_video.task_data import ShotTask


logger = logging.getLogger(__name__)
BOX = Path(__file__).with_name("box")
# Every exit code of either step is the candidate's outcome and scores 0. Only an exec with no exit code, or a sandbox
# or provider error, is inconclusive.
TIMEOUT_EXIT, KILLED_EXIT = 124, 137
# SIGKILL this long after SIGTERM, so a script that ignores SIGTERM still ends inside the exec.
KILL_GRACE_S = 10
# The candidate runs as nobody, so it cannot change the root-owned tools and folders the later steps use.
CANDIDATE = ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs", "env", "HOME=/tmp"]
BOX_SETUP = (
    "mkdir -p -m 700 /workspace/handoff && mkdir -p /workspace/out && chown 65534:65534 /workspace/out"
    f" && {shlex.join(CANDIDATE)} true"
)
LOG_TAIL_BYTES = 1500  # end of the Blender output kept on a measured failure (the Python traceback)
FENCE = re.compile(r"```(?:python|py)[^\S\n]*\n([\s\S]*?)\n[^\S\n]*```")
# run_script check render: frame 1 (the first matched frame of every shot) at a small size with 1 sample.
TOOL_FRAMES, TOOL_WIDTH, TOOL_HEIGHT, TOOL_SAMPLES = [1], 128, 72, 1


def timed_out(return_code: int, seconds: float, limit: int) -> bool:
    """Whether `timeout -k` ended the step: 124 after SIGTERM, 137 after the SIGKILL that follows the grace."""
    return return_code == TIMEOUT_EXIT or (return_code == KILLED_EXIT and seconds >= limit)


def run_candidate(argv: list[str], log: str = "/workspace/handoff/log") -> str:
    """Root shell line that runs `argv` with its output in a root-only file, so a child the script detaches cannot hold
    the exec open. It then kills every process left running as nobody and prints the end of the output."""
    nobody = "grep -ls '^Uid:[[:space:]]*65534[[:space:]]' /proc/[0-9]*/status | cut -d/ -f3"
    reap = f"for p in $({nobody}); do kill -9 $p; done"
    return f"{shlex.join(argv)} > {log} 2>&1; rc=$?; {reap} 2>/dev/null; tail -c {LOG_TAIL_BYTES} {log}; exit $rc"


def copy_out(source: str, target: str, max_bytes: int) -> str:
    """Root shell line that copies at most `max_bytes` + 1 bytes of `source` to the root-only `target`, and exits
    non-zero unless `source` is a regular file."""
    s, t = shlex.quote(source), shlex.quote(target)
    return f"[ -f {s} ] && [ ! -L {s} ] && timeout 30 head -c {max_bytes + 1} {s} > {t}"


def last_tool_script(output: list) -> str | None:
    """The code of the policy's last run_script call, graded when the final reply has no python block."""
    for item in reversed(output):
        if item.type == "function_call" and item.name == "run_script":
            try:
                code = json.loads(item.arguments).get("code")
            except (json.JSONDecodeError, AttributeError):
                return None
            return code if isinstance(code, str) and code.strip() else None
    return None


def extract_script(text: str) -> str:
    """The last fenced Python block of the final answer (inline reasoning, if any, must be closed)."""
    if "<think>" in text:
        if "</think>" not in text:
            raise ValueError("Unfinished thinking")
        text = text.rsplit("</think>", 1)[1]
    blocks = FENCE.findall(text)
    if not blocks or not blocks[-1].strip():
        raise ValueError("No fenced Python block")
    return blocks[-1]


class BlenderVideoConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    reference_root: Path
    sandbox_provider: str | dict[str, Any]
    sandbox_image: str
    blender_path: str = "/opt/blender/blender"
    # Local path of a Blender Linux .tar.gz (top dir blender/, X libs in blender/xlib), uploaded and unpacked in each
    # box when the image has no Blender.
    blender_archive: Path | None = None
    # When set, the rendered frames of each graded rollout are kept under <dir>/<task_id>/<script sha256[:16]>/.
    render_save_dir: Path | None = None
    sandbox_cpus: int = Field(default=4, ge=1)
    sandbox_memory_mib: int = Field(default=8192, ge=1024)
    sandbox_ttl_s: int = Field(default=3600, ge=600)
    sandbox_ready_timeout_s: float = Field(default=600, gt=0)
    script_timeout_s: int = Field(default=180, ge=10)
    execution_timeout_s: float = Field(default=420, gt=0)
    render_samples: int = Field(default=16, ge=1, le=256)
    anchor: Literal["gray", "mean"] = "gray"
    max_source_bytes: int = Field(default=64 * 1024, ge=1)
    # Largest saved scene the render step accepts (a larger one is the candidate's scene_too_large failure).
    max_scene_bytes: int = Field(default=32 * 1024 * 1024, ge=1024)
    inconclusive_verification_retries: int = Field(default=1, ge=0, le=2)
    verification_concurrency: int = Field(default=16, ge=1)
    # run_script tool calls allowed per episode (0: single-answer task, the tool only answers no_tries_left).
    max_script_runs: int = Field(default=0, ge=0, le=10)

    @model_validator(mode="after")
    def _exec_outlasts_the_script(self) -> "BlenderVideoConfig":
        if self.execution_timeout_s <= self.script_timeout_s + KILL_GRACE_S:
            raise ValueError("execution_timeout_s must exceed script_timeout_s plus the kill grace")
        return self


class RunScriptRequest(BaseModel):
    code: str = ""


class RunScriptResponse(BaseModel):
    """Real execution result of a run_script call. returncode is the exit code of the box step that ended the run (124
    on timeout). no_scene: the script exited 0 before its scene was saved."""

    returncode: int | None = None
    status: Literal[
        "rendered",
        "script_error",
        "no_scene",
        "scene_too_large",
        "no_camera",
        "render_error",
        "timeout",
        "no_tries_left",
        "sandbox_error",
    ]
    output: str = ""


class BlenderVideoRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    task: ShotTask


class BlenderVideoResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    task: ShotTask
    task_id: str
    evaluation_completed: bool = False
    script_sha256: str | None = None
    script: str | None = Field(default=None, repr=False)
    frame_rewards: list[float] = []
    frame_details: list[dict[str, float]] = []
    receipt: dict[str, Any] | None = None
    render_pngs_sha256: list[str] = []
    box_timings_s: dict[str, float] = {}


class InconclusiveRender(RuntimeError):
    """The sandbox or provider failed before the candidate's own outcome was measured."""


class BoxOutcome(NamedTuple):
    failure: str | None  # the measured failure kind, None when every frame rendered
    returncode: int | None  # exit code of the box step that ended the run
    tail: str  # end of the build step's output when the candidate's script failed, else empty
    receipt: dict[str, Any] | None  # the render step's receipt, when it wrote one


class BlenderVideoServer(SimpleResourcesServer):
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: BlenderVideoConfig
    _slots: asyncio.Semaphore = PrivateAttr()
    # Per seeded session: its run_script calls by tool call ID, and the tries they used.
    _calls: dict[str, dict[str, asyncio.Task[RunScriptResponse]]] = PrivateAttr(default_factory=dict)
    _runs: dict[str, int] = PrivateAttr(default_factory=dict)
    # Sandboxes whose stop failed, stopped again at shutdown (their ttl_s reclaims any that still fail).
    _unstopped: list[AsyncSandbox] = PrivateAttr(default_factory=list)

    def checkpoint_mode_in_effect(self) -> CheckpointMode:
        # The run_script budget is per-episode state that a checkpoint does not carry, so tool episodes restart.
        return "restart_only" if self.config.max_script_runs else "stateless"

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        root = self.config.reference_root
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[2] / root
        self.config.reference_root = root.resolve()
        if self.config.blender_archive is not None:
            self.config.blender_archive = self.config.blender_archive.resolve()  # upload the file, not a link
        self._slots = asyncio.Semaphore(self.config.verification_concurrency)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/run_script")(self.run_script)
        return app

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._calls

    async def initialize_session_state(self, session_id: str, body: BaseSeedSessionRequest) -> None:
        self._calls[session_id], self._runs[session_id] = {}, 0

    async def release_session_state(self, session_id: str) -> None:
        """Forget the session's tries and cancel its running calls, whose sandboxes stop on the way out."""
        calls = self._calls.pop(session_id, {})
        self._runs.pop(session_id, None)
        for call in calls.values():
            call.cancel()
        await asyncio.gather(*calls.values(), return_exceptions=True)

    async def run_script(self, request: Request, body: RunScriptRequest) -> RunScriptResponse:
        session_id = request.session.get(SESSION_ID_KEY) or ""
        calls = self._calls.get(session_id)
        if calls is None:
            raise ResourcesSessionLostError("run_script for a session this server does not hold")
        # An agent resends a call whose connection dropped under the same tool call ID: it joins the first call.
        call_id = request.headers.get(TOOL_CALL_ID_HEADER) or uuid.uuid4().hex
        if call_id not in calls:
            if self._runs[session_id] >= self.config.max_script_runs:
                return RunScriptResponse(status="no_tries_left")
            self._runs[session_id] += 1  # taken before the first await, so overlapping calls cannot exceed it
            calls[call_id] = asyncio.create_task(self._run_script(session_id, body.code))
        try:
            return await asyncio.shield(calls[call_id])
        except asyncio.CancelledError:
            if calls[call_id].cancelled():  # the session closed while the script ran
                raise ResourcesSessionLostError("The session closed while run_script ran") from None
            raise

    async def _run_script(self, session_id: str, code: str) -> RunScriptResponse:
        async with self._slots:
            with tempfile.TemporaryDirectory(prefix="blender-run-") as d:
                try:
                    outcome = await self._render(TOOL_FRAMES, TOOL_WIDTH, TOOL_HEIGHT, TOOL_SAMPLES, code, Path(d), {})
                except InconclusiveRender as error:
                    logger.warning("Inconclusive run_script: %s", error)
                    if session_id in self._runs:
                        self._runs[session_id] -= 1  # a sandbox failure does not use a try
                    return RunScriptResponse(status="sandbox_error")
        return RunScriptResponse(
            returncode=outcome.returncode, status=outcome.failure or "rendered", output=outcome.tail
        )

    def _references(self, task: ShotTask) -> list[Path]:
        paths = []
        for rel, sha in zip(task.reference_frames, task.reference_sha256):
            path = (self.config.reference_root / rel).resolve()
            if not path.is_relative_to(self.config.reference_root) or not path.is_file():
                raise FileNotFoundError("Reference frame is missing or outside reference_root")
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError("Reference frame differs from its SHA256")
            paths.append(path)
        return paths

    def _sandbox(self, files: dict[str, str | bytes]) -> AsyncSandbox:
        """A sandbox with no network that holds `files`. Raises ValueError for a provider that cannot start one."""
        global_config = get_global_config_dict()
        provider_config = resolve_provider_config(self.config.sandbox_provider, global_config)
        if "local" in provider_config:
            raise ValueError("Candidate scripts run in an isolated sandbox, never on the verifier host")
        (name,) = provider_config
        provider_class = get_provider_class(name)
        rules = provider_capabilities(provider_class, config=provider_config[name] or {}).network_rules
        if not hasattr(provider_class, "network_options") or "no_network" not in rules:
            raise ValueError(f"Sandbox provider {name!r} cannot start a sandbox with no network")
        provider = create_provider(provider_config)
        spec = SandboxSpec(
            image=self.config.sandbox_image,
            ttl_s=self.config.sandbox_ttl_s,
            ready_timeout_s=self.config.sandbox_ready_timeout_s,
            workdir="/workspace",
            env={
                "OMP_NUM_THREADS": str(self.config.sandbox_cpus),
                "LD_LIBRARY_PATH": str(PurePosixPath(self.config.blender_path).parent / "xlib"),
            },
            resources={"cpu": self.config.sandbox_cpus, "memory_mib": self.config.sandbox_memory_mib},
            metadata={
                **resolve_provider_metadata(self.config.sandbox_provider, global_config),
                "nemo_gym_server": self.config.name[:63],
            },
            files=files,
            provider_options=provider.network_options("no_network", [], {}),
        )
        return AsyncSandbox(provider, spec)

    @contextlib.asynccontextmanager
    async def _box(self, step: str, files: dict[str, str | bytes], timings: dict[str, float]):
        """A started sandbox with Blender, stopped on exit. Sandbox and provider errors become InconclusiveRender."""
        sandbox = self._sandbox(files)
        try:
            t = time.monotonic()
            await sandbox.start()
            timings[f"{step}_start"] = round(time.monotonic() - t, 2)
            if self.config.blender_archive is not None:
                t = time.monotonic()
                await sandbox.upload(self.config.blender_archive, "/workspace/blender.tar.gz")
                home = shlex.quote(str(PurePosixPath(self.config.blender_path).parent))
                unpack = await sandbox.exec(
                    f"mkdir -p {home} && tar -xzf /workspace/blender.tar.gz -C {home} --strip-components=1"
                    " && rm /workspace/blender.tar.gz",
                    timeout_s=300,
                )
                timings[f"{step}_blender"] = round(time.monotonic() - t, 2)
                if unpack.error_type is not None or unpack.return_code != 0:
                    raise InconclusiveRender("Blender archive did not unpack in the sandbox")
            setup = await sandbox.exec(BOX_SETUP, timeout_s=30)
            if setup.error_type is not None or setup.return_code != 0:
                raise InconclusiveRender("The sandbox cannot run the script as an unprivileged user")
            yield sandbox
        except InconclusiveRender:
            raise
        except (OSError, ValueError, RuntimeError, asyncio.TimeoutError, NgFailureEvent) as error:
            raise InconclusiveRender("Sandbox failed before a measurement") from error
        finally:
            await self._stop(sandbox)

    async def _stop(self, sandbox: AsyncSandbox) -> None:
        """Stop a sandbox. A failed stop keeps the sandbox for the shutdown sweep and never replaces the outcome."""
        try:
            await sandbox.stop()
        except Exception as error:  # cleanup boundary: logged, retried at shutdown, the measurement stands
            logger.warning("Sandbox stop failed, retried at shutdown: %r", error)
            self._unstopped.append(sandbox)

    async def aclose_sandboxes(self) -> None:
        for sandbox in list(self._unstopped):
            try:
                await sandbox.stop()
                self._unstopped.remove(sandbox)
            except Exception as error:  # shutdown boundary: the sandbox's ttl_s reclaims it
                logger.error("Sandbox stop failed again at shutdown: %r", error)
        await super().aclose_sandboxes()

    async def _exec(
        self, sandbox: AsyncSandbox, command: str, step: str, timings: dict[str, float], cwd: str = "/workspace"
    ):
        t = time.monotonic()
        result = await sandbox.exec(command, cwd=cwd, timeout_s=self.config.execution_timeout_s)
        timings[step] = round(time.monotonic() - t, 2)
        if result.error_type is not None or result.return_code is None:
            raise InconclusiveRender(f"The {step} step had no exit code ({result.error_type})")
        return result

    async def _render(
        self,
        frames: list[int],
        width: int,
        height: int,
        samples: int,
        script: str,
        out: Path,
        timings: dict[str, float],
    ) -> BoxOutcome:
        """Build the candidate's scene in one sandbox, then render the saved scene in a second, fresh sandbox into
        `out`, filling `timings` (seconds per box step). Raises InconclusiveRender."""
        blender, limit = self.config.blender_path, self.config.script_timeout_s
        timeout = ["timeout", "-k", str(KILL_GRACE_S), str(limit)]
        build_files = {f"/workspace/{n}": (BOX / n).read_text() for n in ("box_pre.py", "box_save.py")}
        async with self._box("build", build_files | {"/workspace/candidate.py": script}, timings) as box:
            argv = [
                *timeout, *CANDIDATE, blender, "-b", "--factory-startup", "--python-exit-code", "3",
                "-P", "/workspace/box_pre.py", "-P", "/workspace/candidate.py", "-P", "/workspace/box_save.py",
            ]  # fmt: skip
            result = await self._exec(box, run_candidate(argv), "build", timings, cwd="/workspace/out")
            if result.return_code != 0:
                tail = result.stdout or ""
                kind = "timeout" if timed_out(result.return_code, timings["build"], limit) else "script_error"
                return BoxOutcome(kind, result.return_code, tail if kind == "script_error" else "", None)
            line = copy_out(
                "/workspace/out/scene.blend", "/workspace/handoff/scene.blend", self.config.max_scene_bytes
            )
            copy = await box.exec(line, timeout_s=60)
            if copy.error_type is not None or copy.return_code is None:
                raise InconclusiveRender(f"Scene copy had no exit code ({copy.error_type})")
            if copy.return_code != 0:  # no regular file: the script ended its own process before box_save.py ran
                return BoxOutcome("no_scene", 0, "", None)
            await box.download("/workspace/handoff/scene.blend", out / "scene.blend")
            if (out / "scene.blend").stat().st_size > self.config.max_scene_bytes:
                return BoxOutcome("scene_too_large", 0, "", None)
        render_files = {"/workspace/box_render.py": (BOX / "box_render.py").read_text()}
        render_files["/workspace/scene.blend"] = (out / "scene.blend").read_bytes()
        async with self._box("render", render_files, timings) as box:
            argv = [
                *timeout, blender, "-b", "--factory-startup", "--disable-autoexec", "/workspace/scene.blend",
                "--python-exit-code", "5", "-P", "/workspace/box_render.py", "--",
                "--frames", ",".join(map(str, frames)), "--width", str(width), "--height", str(height),
                "--samples", str(samples), "--out", "/workspace/out",
            ]  # fmt: skip
            result = await self._exec(box, shlex.join(argv), "render", timings)
            receipt = None
            try:
                await box.download("/workspace/out/receipt.json", out / "receipt.json")
                receipt = json.loads((out / "receipt.json").read_text())
            except (OSError, ValueError, RuntimeError, NgFailureEvent):
                receipt = None  # informational only: a render that fails early writes none
            if result.return_code != 0:
                kind = "timeout" if timed_out(result.return_code, timings["render"], limit) else "render_error"
                return BoxOutcome("no_camera" if result.return_code == 4 else kind, result.return_code, "", receipt)
            for f in frames:
                await box.download(f"/workspace/out/frame_{f:04d}.png", out / f"frame_{f:04d}.png")
        return BoxOutcome(None, 0, "", receipt)

    async def verify(self, request: Request, body: BlenderVideoRequest) -> BlenderVideoResponse:
        """Grade the final script. The grade reads only the request, so an unseeded verify and a retry are graded
        too, and a verify after the session closed is masked."""
        session_id = request.session.get(SESSION_ID_KEY) or ""
        async with self.verifying(session_id, allow_missing=True) as verification:
            if verification.is_lost:
                lost = lost_session_verification("The episode's session already closed")
                return BlenderVideoResponse(**(body.model_dump() | {"task_id": body.task.task_id} | lost))
            verification.retain(None)
            return await self._grade(body)

    async def _grade(self, body: BlenderVideoRequest) -> BlenderVideoResponse:
        task = body.task
        result = BlenderVideoResponse(
            **(body.model_dump() | {"reward": 0.0, "task_id": task.task_id, "mask_sample": False})
        )
        # The final reply is the last assistant message (with the tool, earlier messages precede tool calls).
        messages = [item for item in body.response.output if item.type == "message" and item.role == "assistant"]
        text = "".join(c.text for c in (messages[-1].content if messages else []) if c.type == "output_text")
        try:
            if body.response.status == "incomplete":
                raise ValueError("Generation exhausted its budget")
            try:
                script = extract_script(text)
            except ValueError:
                if (script := last_tool_script(body.response.output)) is None:
                    raise
            if len(script.encode()) > self.config.max_source_bytes:
                raise ValueError("Script exceeds the byte budget")
        except ValueError as error:
            result.failure_kind, result.failure_reason = "blender_video:no_script", str(error)
            result.evaluation_completed = True
            return observe_programmatic_grading(lambda: result)
        result.script, result.script_sha256 = script, hashlib.sha256(script.encode()).hexdigest()
        async with self._slots:
            try:
                refs = self._references(task)
            except (OSError, ValueError) as error:
                result.mask_sample, result.failure_kind, result.failure_reason = True, VERIFIER_ERROR, str(error)
                return result
            with tempfile.TemporaryDirectory(prefix="blender-video-") as d:
                out = Path(d)
                for attempt in range(self.config.inconclusive_verification_retries + 1):
                    try:
                        result.box_timings_s = {}
                        outcome = await self._render(
                            task.frames,
                            task.width,
                            task.height,
                            self.config.render_samples,
                            script,
                            out,
                            result.box_timings_s,
                        )
                        break
                    except InconclusiveRender as error:
                        logger.warning("Inconclusive render (attempt %d): %s", attempt + 1, error)
                        if attempt == self.config.inconclusive_verification_retries:
                            result.mask_sample, result.failure_kind = True, VERIFIER_ERROR
                            result.failure_reason = "Sandbox or provider failed, no measurement"
                            return result
                result.receipt = outcome.receipt
                if outcome.failure is not None:
                    result.failure_kind = f"blender_video:{outcome.failure}"
                    result.failure_reason = outcome.tail or f"exit code {outcome.returncode}"
                    result.evaluation_completed = True
                    return observe_programmatic_grading(lambda: result)
                cands = [out / f"frame_{f:04d}.png" for f in task.frames]
                if self.config.render_save_dir is not None:
                    keep = self.config.render_save_dir / task.task_id / result.script_sha256[:16]
                    keep.mkdir(parents=True, exist_ok=True)
                    for p in cands:
                        shutil.copy(p, keep / p.name)
                result.render_pngs_sha256 = [hashlib.sha256(p.read_bytes()).hexdigest() for p in cands]
                reward, per = rollout_reward(refs, cands, (task.width, task.height), self.config.anchor)

                def grade() -> BlenderVideoResponse:
                    result.reward = reward
                    result.frame_rewards = [p["reward"] for p in per]
                    result.frame_details = [{k: float(v) for k, v in p.items()} for p in per]
                    result.evaluation_completed = True
                    return result

                return observe_programmatic_grading(grade)


if __name__ == "__main__":
    BlenderVideoServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = BlenderVideoServer.run_webserver()
