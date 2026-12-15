# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Web render reconstruction: the policy sees one image (a web page, a painting, or an Excalidraw diagram) and writes
either an HTML page (mode html) or an Excalidraw scene as JSON (mode excalidraw). The answer is rendered by headless
Chromium in a fresh sandbox with egress denied, the same way the reference was made, and scored by a programmatic
reward (reward.py): websites and diagrams by edge_visual x the word F1 of the visible text, read in the same box,
paintings by painting_visual alone. No judge model."""

import asyncio
import base64
import hashlib
import json
import logging
import re
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar, Literal

from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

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
from resources_servers.web_recon.reward import edge_visual, load_rgb, slide_reward, text_f1, words


logger = logging.getLogger(__name__)
# render.sh exit codes that measure the candidate (all score 0). Anything else, or no exit code, is inconclusive.
MEASURED_FAILURES = {3: "answer_error", 4: "no_output", 5: "render_error", 124: "timeout"}
LOG_TAIL_CHARS = 1500
FENCES = {
    "html": re.compile(r"```html[^\S\n]*\n([\s\S]*?)\n[^\S\n]*```"),
    "excalidraw": re.compile(r"```(?:json|excalidraw)[^\S\n]*\n([\s\S]*?)\n[^\S\n]*```"),
}
INPUT = {"html": "/workspace/in.html", "excalidraw": "/workspace/in.json"}
DENY_ALL = {"defaultAction": "deny", "egress": []}
INSTALL = "tar -xzf /workspace/webbox.tgz -C /opt && rm /workspace/webbox.tgz && chmod +x /opt/webbox/render.sh"


def extract_answer(text: str, mode: str) -> str:
    """The last fenced block of the mode's language in the final reply (inline reasoning, if any, must be closed)."""
    if "<think>" in text:
        if "</think>" not in text:
            raise ValueError("Unfinished thinking")
        text = text.rsplit("</think>", 1)[1]
    blocks = FENCES[mode].findall(text)
    if not blocks or not blocks[-1].strip():
        raise ValueError(f"No fenced {'html' if mode == 'html' else 'json'} block")
    return blocks[-1]


def parse_text_line(stdout: str) -> list[str] | None:
    for line in reversed((stdout or "").splitlines()):
        if line.startswith("TEXT "):
            payload = line[5:].strip()
            if payload == "none":
                return None
            value = json.loads(base64.b64decode(payload).decode("utf-8", errors="replace"))
            return [str(x) for x in value] if isinstance(value, list) else None
    return None


class WebTask(BaseModel):
    """One target image. Only the image in the prompt is model-visible. The reference stays on the verifier host."""

    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=1, max_length=256)
    source_split: Literal["train", "validation", "example"]
    domain: Literal["website", "painting", "diagram"]
    mode: Literal["html", "excalidraw"]
    width: int = Field(ge=64, le=2048)
    height: int = Field(ge=64, le=2048)
    reference_image: str
    reference_sha256: str
    tier: int | None = None
    license: str
    attribution: str
    source_url: str

    @model_validator(mode="after")
    def check_reference(self) -> "WebTask":
        path = PurePosixPath(self.reference_image)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("The reference must be a relative path below reference_root")
        return self


class WebReconConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    reference_root: Path
    sandbox_provider: str | dict[str, Any]
    sandbox_image: str
    # Local web box archive (box/build_webbox.sh: render.sh, @excalidraw/utils 0.1.2, fonts), unpacked in each sandbox.
    web_archive: Path
    render_save_dir: Path | None = None
    sandbox_cpus: int = Field(default=2, ge=1)
    sandbox_memory_mib: int = Field(default=8192, ge=1024)
    sandbox_ttl_s: int = Field(default=3600, ge=600)
    sandbox_ready_timeout_s: float = Field(default=900, gt=0)
    execution_timeout_s: float = Field(default=300, gt=0)
    max_source_bytes: int = Field(default=128 * 1024, ge=1)
    inconclusive_verification_retries: int = Field(default=1, ge=0, le=2)
    verification_concurrency: int = Field(default=16, ge=1)
    # Paintings: "edge" scores edge_visual, "flat_baseline" scores colour + SSIM normalised against the flat mean colour.
    painting_visual: Literal["flat_baseline", "edge"] = "edge"
    # Below this many reference words the text term is skipped (visual only).
    min_reference_words: int = Field(default=1, ge=1)


class WebReconRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    task: WebTask


class WebReconResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    task: WebTask
    task_id: str
    evaluation_completed: bool = False
    answer_sha256: str | None = None
    answer: str | None = Field(default=None, repr=False)
    render_png_sha256: str | None = None
    box_timings_s: dict[str, float] = {}
    visual: float | None = None
    text_f1: float | None = None
    candidate_words: int | None = None
    reference_words: int | None = None


class InconclusiveRender(RuntimeError):
    """The sandbox or provider failed before the candidate's own outcome was measured."""


class WebReconServer(SimpleResourcesServer):
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: WebReconConfig
    _slots: asyncio.Semaphore = PrivateAttr()

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        root = self.config.reference_root
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[2] / root
        self.config.reference_root = root.resolve()
        self.config.web_archive = self.config.web_archive.resolve()
        self._slots = asyncio.Semaphore(self.config.verification_concurrency)

    def _reference(self, task: WebTask) -> Path:
        path = (self.config.reference_root / task.reference_image).resolve()
        if not path.is_relative_to(self.config.reference_root) or not path.is_file():
            raise FileNotFoundError("Reference image is missing or outside reference_root")
        if hashlib.sha256(path.read_bytes()).hexdigest() != task.reference_sha256:
            raise ValueError("Reference image differs from its SHA256")
        return path

    def _spec(self, task: WebTask, answer: str) -> tuple[dict, SandboxSpec]:
        global_config = get_global_config_dict()
        provider = resolve_provider_config(self.config.sandbox_provider, global_config)
        if "local" in provider:
            raise ValueError("Candidate answers render in an isolated sandbox, never on the verifier host")
        metadata = {
            **resolve_provider_metadata(self.config.sandbox_provider, global_config),
            "nemo_gym_server": self.config.name[:63],
        }
        spec = SandboxSpec(
            image=self.config.sandbox_image,
            ttl_s=self.config.sandbox_ttl_s,
            ready_timeout_s=self.config.sandbox_ready_timeout_s,
            workdir="/workspace",
            resources={"cpu": self.config.sandbox_cpus, "memory_mib": self.config.sandbox_memory_mib},
            metadata=metadata,
            files={INPUT[task.mode]: answer},
            provider_options={"network_policy": DENY_ALL},
        )
        return provider, spec

    async def _render(
        self, task: WebTask, answer: str, out: Path, timings: dict[str, float]
    ) -> tuple[str | None, str]:
        """Render the answer to `out`. Returns (measured failure kind or None, render.sh output: the error tail on a
        measured failure, else the full output, which carries the TEXT line). Raises InconclusiveRender."""
        provider, spec = self._spec(task, answer)
        sandbox = AsyncSandbox(provider, spec)
        try:
            t = time.monotonic()
            await sandbox.start()
            timings["start"] = round(time.monotonic() - t, 2)
            t = time.monotonic()
            await sandbox.upload(self.config.web_archive, "/workspace/webbox.tgz")
            install = await sandbox.exec(INSTALL, timeout_s=300)
            timings["install"] = round(time.monotonic() - t, 2)
            if install.error_type is not None or install.return_code != 0:
                raise InconclusiveRender("Web box archive did not install in the sandbox")
            cmd = (
                f"timeout 240 /opt/webbox/render.sh {task.mode} {task.width} {task.height} {INPUT[task.mode]} "
                "/workspace/out.png"
            )
            t = time.monotonic()
            result = await sandbox.exec(cmd, cwd="/workspace", timeout_s=self.config.execution_timeout_s)
            timings["render"] = round(time.monotonic() - t, 2)
            if result.error_type is not None or result.return_code is None:
                raise InconclusiveRender(f"Exec had no exit code ({result.error_type})")
            if result.return_code in MEASURED_FAILURES:
                return MEASURED_FAILURES[result.return_code], (result.stdout or "")[-LOG_TAIL_CHARS:]
            if result.return_code != 0:
                raise InconclusiveRender(f"Exec exited {result.return_code} (signal or unknown cause)")
            await sandbox.download("/workspace/out.png", out)
            return None, result.stdout or ""
        except InconclusiveRender:
            raise
        except (OSError, ValueError, RuntimeError, asyncio.TimeoutError, NgFailureEvent) as error:
            raise InconclusiveRender("Sandbox failed before a measurement") from error
        finally:
            await sandbox.stop()

    def _reference_text(self, ref: Path) -> list[str]:
        path = ref.parent / "ref_text.json"
        if not path.is_file():
            raise FileNotFoundError("Reference text is missing (ref_text.json)")
        value = json.loads(path.read_text())
        return [str(x) for x in value]

    async def verify(self, request: Request, body: WebReconRequest) -> WebReconResponse:
        task = body.task
        result = WebReconResponse(
            **(body.model_dump() | {"reward": 0.0, "task_id": task.task_id, "mask_sample": False})
        )
        messages = [item for item in body.response.output if item.type == "message" and item.role == "assistant"]
        text = "".join(c.text for c in (messages[-1].content if messages else []) if c.type == "output_text")
        try:
            if body.response.status == "incomplete":
                raise ValueError("Generation exhausted its budget")
            answer = extract_answer(text, task.mode)
            if len(answer.encode()) > self.config.max_source_bytes:
                raise ValueError("Answer exceeds the byte budget")
        except ValueError as error:
            result.failure_kind, result.failure_reason = "web_recon:no_answer", str(error)
            result.evaluation_completed = True
            return observe_programmatic_grading(lambda: result)
        result.answer, result.answer_sha256 = answer, hashlib.sha256(answer.encode()).hexdigest()
        async with self._slots:
            try:
                ref = self._reference(task)
                ref_text = None if task.domain == "painting" else self._reference_text(ref)
            except (OSError, ValueError) as error:
                result.mask_sample, result.failure_kind, result.failure_reason = True, VERIFIER_ERROR, str(error)
                return result
            with tempfile.TemporaryDirectory(prefix="web-recon-") as d:
                out = Path(d) / "out.png"
                failure, tail = None, ""
                for attempt in range(self.config.inconclusive_verification_retries + 1):
                    try:
                        result.box_timings_s = {}
                        failure, tail = await self._render(task, answer, out, result.box_timings_s)
                        break
                    except InconclusiveRender as error:
                        logger.warning("Inconclusive render (attempt %d): %s", attempt + 1, error)
                        if attempt == self.config.inconclusive_verification_retries:
                            result.mask_sample, result.failure_kind = True, VERIFIER_ERROR
                            result.failure_reason = "Sandbox or provider failed, no measurement"
                            return result
                if failure is not None:
                    result.failure_kind, result.failure_reason = f"web_recon:{failure}", tail
                    result.evaluation_completed = True
                    return observe_programmatic_grading(lambda: result)
                if self.config.render_save_dir is not None:
                    keep = self.config.render_save_dir / task.task_id
                    keep.mkdir(parents=True, exist_ok=True)
                    shutil.copy(out, keep / f"{result.answer_sha256[:16]}.png")
                result.render_png_sha256 = hashlib.sha256(out.read_bytes()).hexdigest()
                w, h = task.width, task.height
                if task.domain == "painting" and self.config.painting_visual == "flat_baseline":
                    size = (320, max(16, round(320 * h / w))) if w >= h else (max(16, round(320 * w / h)), 320)
                    visual = slide_reward(load_rgb(ref, size), load_rgb(out, size))
                else:
                    visual = edge_visual(load_rgb(ref, (w, h)), load_rgb(out, (w, h)))
                reward = visual
                if ref_text is not None:
                    try:
                        cand_text = parse_text_line(tail)
                    except ValueError:
                        cand_text = None
                    ref_words, cand_words = words(ref_text), words(cand_text or [])
                    result.reference_words, result.candidate_words = sum(ref_words.values()), sum(cand_words.values())
                    if result.reference_words >= self.config.min_reference_words:
                        result.text_f1 = text_f1(cand_words, ref_words)
                        reward = visual * result.text_f1

                def grade() -> WebReconResponse:
                    result.visual = float(visual)
                    result.reward = float(reward)
                    result.evaluation_completed = True
                    return result

                return observe_programmatic_grading(grade)


if __name__ == "__main__":
    WebReconServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = WebReconServer.run_webserver()
