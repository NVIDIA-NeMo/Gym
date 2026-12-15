# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Video-to-Blender recreation: the policy writes a Blender Python script for a short film shot, the script runs in a
fresh sandbox, the verifier renders the matched frames with fixed settings and scores them against the reference
frames with a programmatic pixel-match reward (no judge model).
With max_script_runs > 0 the policy may call the run_script tool that many times per episode: it runs a script in the
same box, renders one small check frame and returns the real execution result (status, the script's exit code, its
error output tail)."""

import asyncio
import hashlib
import json
import logging
import re
import shlex
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar, Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.config import get_global_config_dict
from nemo_gym.core import VERIFIER_ERROR, NgFailureEvent
from nemo_gym.sandbox import AsyncSandbox, SandboxSpec, resolve_provider_config, resolve_provider_metadata
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
    observe_programmatic_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.blender_video.reward import rollout_reward


logger = logging.getLogger(__name__)
BOX = Path(__file__).with_name("box")
# Exit codes of the in-box command that measure the candidate (all score 0): 3 script raised, 4 no camera,
# 5 render raised, 124 the in-box timeout fired. Anything else, or no exit code, is inconclusive.
MEASURED_FAILURES = {3: "script_error", 4: "no_camera", 5: "render_error", 124: "timeout"}
LOG_TAIL_CHARS = 1500  # end of the Blender output kept on a measured failure (the Python traceback)
FENCE = re.compile(r"```(?:python|py)[^\S\n]*\n([\s\S]*?)\n[^\S\n]*```")
# run_script check render: frame 1 (the first matched frame of every shot) at a small size with 1 sample.
TOOL_FRAMES, TOOL_WIDTH, TOOL_HEIGHT, TOOL_SAMPLES = [1], 128, 72, 1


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


class ShotTask(BaseModel):
    """One film shot. Only the input frames are model-visible. Reference frames stay on the verifier host."""

    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=1, max_length=256)
    source_split: Literal["train", "validation", "example"]
    frames: list[int] = Field(min_length=1, max_length=16)
    width: int = Field(ge=16, le=1024)
    height: int = Field(ge=16, le=1024)
    reference_frames: list[str]
    reference_sha256: list[str]
    license: str
    attribution: str
    source_url: str

    @model_validator(mode="after")
    def check_references(self) -> "ShotTask":
        if not (len(self.frames) == len(self.reference_frames) == len(self.reference_sha256)):
            raise ValueError("frames, reference_frames and reference_sha256 must have the same length")
        for p in self.reference_frames:
            path = PurePosixPath(p)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Reference frames must be relative paths below reference_root")
        return self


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
    inconclusive_verification_retries: int = Field(default=1, ge=0, le=2)
    verification_concurrency: int = Field(default=16, ge=1)
    # run_script tool calls allowed per episode (0: single-answer task, the tool only answers no_tries_left).
    max_script_runs: int = Field(default=0, ge=0, le=10)


class RunScriptRequest(BaseModel):
    code: str = ""


class RunScriptResponse(BaseModel):
    """Real execution result of a run_script call. returncode is the in-box exit code (124 on timeout)."""

    returncode: int | None = None
    status: Literal[
        "rendered", "script_error", "no_camera", "render_error", "timeout", "no_tries_left", "sandbox_error"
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


class BlenderVideoServer(SimpleResourcesServer):
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: BlenderVideoConfig
    _slots: asyncio.Semaphore = PrivateAttr()
    _runs: dict[str, int] = PrivateAttr(default_factory=dict)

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

    async def run_script(self, request: Request, body: RunScriptRequest) -> RunScriptResponse:
        session_id = request.session.get(SESSION_ID_KEY) or ""
        used = self._runs.get(session_id, 0)
        if used >= self.config.max_script_runs:
            return RunScriptResponse(status="no_tries_left")
        async with self._slots:
            with tempfile.TemporaryDirectory(prefix="blender-run-") as d:
                try:
                    failure, _, tail = await self._render(
                        TOOL_FRAMES, TOOL_WIDTH, TOOL_HEIGHT, TOOL_SAMPLES, body.code, Path(d), {}
                    )
                except InconclusiveRender as error:
                    logger.warning("Inconclusive run_script: %s", error)
                    return RunScriptResponse(status="sandbox_error")  # not counted against the tries
        self._runs[session_id] = used + 1
        if failure is not None:  # output carries the error output only when the candidate script raised
            code = {v: k for k, v in MEASURED_FAILURES.items()}[failure]
            return RunScriptResponse(returncode=code, status=failure, output=tail if failure == "script_error" else "")
        return RunScriptResponse(returncode=0, status="rendered")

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

    def _spec(self, script: str) -> tuple[dict, SandboxSpec]:
        global_config = get_global_config_dict()
        provider = resolve_provider_config(self.config.sandbox_provider, global_config)
        if "local" in provider:
            raise ValueError("Candidate scripts run in an isolated sandbox, never on the verifier host")
        metadata = {
            **resolve_provider_metadata(self.config.sandbox_provider, global_config),
            "nemo_gym_server": self.config.name[:63],
        }
        files = {f"/workspace/{p.name}": p.read_text() for p in BOX.glob("box_*.py")}
        files["/workspace/candidate.py"] = script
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
            metadata=metadata,
            files=files,
        )
        return provider, spec

    async def _render(
        self,
        frames: list[int],
        width: int,
        height: int,
        samples: int,
        script: str,
        out: Path,
        timings: dict[str, float],
    ) -> tuple[str | None, dict[str, Any] | None, str]:
        """Render into `out`, filling `timings` (seconds per box step). Returns (measured failure kind or None, receipt,
        tail of the in-box output).
        Raises InconclusiveRender."""
        provider, spec = self._spec(script)
        sandbox = AsyncSandbox(provider, spec)
        try:
            t = time.monotonic()
            await sandbox.start()
            timings["start"] = round(time.monotonic() - t, 2)
            if self.config.blender_archive is not None:
                t = time.monotonic()
                await sandbox.upload(self.config.blender_archive, "/workspace/blender.tar.gz")
                timings["upload"] = round(time.monotonic() - t, 2)
                t = time.monotonic()
                home = shlex.quote(str(PurePosixPath(self.config.blender_path).parent))
                unpack = await sandbox.exec(
                    f"mkdir -p {home} && tar -xzf /workspace/blender.tar.gz -C {home} --strip-components=1"
                    " && rm /workspace/blender.tar.gz",
                    timeout_s=300,
                )
                timings["unpack"] = round(time.monotonic() - t, 2)
                if unpack.error_type is not None or unpack.return_code != 0:
                    raise InconclusiveRender("Blender archive did not unpack in the sandbox")
            await sandbox.exec("mkdir -p /workspace/out", timeout_s=30)
            argv = [
                "timeout", str(self.config.script_timeout_s), self.config.blender_path, "-b", "--factory-startup",
                "--python-exit-code", "3", "-P", "/workspace/box_pre.py", "-P", "/workspace/candidate.py",
                "-P", "/workspace/box_render.py", "--", "--frames", ",".join(map(str, frames)),
                "--width", str(width), "--height", str(height),
                "--samples", str(samples), "--out", "/workspace/out",
            ]  # fmt: skip
            t = time.monotonic()
            result = await sandbox.exec(shlex.join(argv), cwd="/workspace", timeout_s=self.config.execution_timeout_s)
            timings["render"] = round(time.monotonic() - t, 2)
            if result.error_type is not None or result.return_code is None:
                raise InconclusiveRender(f"Render exec had no exit code ({result.error_type})")
            receipt = None
            try:
                await sandbox.download("/workspace/out/receipt.json", out / "receipt.json")
                receipt = json.loads((out / "receipt.json").read_text())
            except (OSError, ValueError, RuntimeError, NgFailureEvent):
                receipt = None  # informational only: a script that fails before box_render.py writes none
            tail = ((result.stderr or "") + (result.stdout or ""))[-LOG_TAIL_CHARS:]
            if result.return_code in MEASURED_FAILURES:
                return MEASURED_FAILURES[result.return_code], receipt, tail
            if result.return_code != 0:
                raise InconclusiveRender(f"Render exited {result.return_code} (signal or unknown cause)")
            for f in frames:
                await sandbox.download(f"/workspace/out/frame_{f:04d}.png", out / f"frame_{f:04d}.png")
            return None, receipt, ""
        except InconclusiveRender:
            raise
        except (OSError, ValueError, RuntimeError, asyncio.TimeoutError, NgFailureEvent) as error:
            raise InconclusiveRender("Sandbox failed before a measurement") from error
        finally:
            await sandbox.stop()

    async def verify(self, request: Request, body: BlenderVideoRequest) -> BlenderVideoResponse:
        task = body.task
        result = BlenderVideoResponse(
            **(body.model_dump() | {"reward": 0.0, "task_id": task.task_id, "mask_sample": False})
        )
        # The final reply is the last assistant message (with the tool, earlier messages precede tool calls).
        messages = [item for item in body.response.output if item.type == "message" and item.role == "assistant"]
        text = "".join(c.text for c in (messages[-1].content if messages else []) if c.type == "output_text")
        self._runs.pop(request.session.get(SESSION_ID_KEY) or "", None)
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
                        failure, receipt, tail = await self._render(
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
                result.receipt = receipt
                if failure is not None:
                    result.failure_kind = f"blender_video:{failure}"
                    result.failure_reason = tail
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
