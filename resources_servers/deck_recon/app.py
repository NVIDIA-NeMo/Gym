# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Slide deck reconstruction: the policy sees images of a deck's slides and writes a python-pptx script that saves
output.pptx. The script runs in a fresh sandbox with egress denied, LibreOffice renders the deck to slide images the same
way the references were made, and a programmatic pixel-match reward scores each slide (no judge model).
With max_script_runs > 0 the policy may call the run_script tool that many times per episode: it runs a script in the
same box and returns the real execution result (status, the script's exit code, its error output tail, slide count)."""

import asyncio
import hashlib
import json
import logging
import re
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
from resources_servers.deck_recon.reward import deck_reward


logger = logging.getLogger(__name__)
# In-box exit codes that measure the candidate (all score 0): 3 script raised, 4 no output.pptx, 5 LibreOffice or
# pdftoppm failed on it, 124 the in-box timeout fired. Anything else, or no exit code, is inconclusive.
MEASURED_FAILURES = {3: "script_error", 4: "no_output", 5: "convert_error", 124: "timeout"}
LOG_TAIL_CHARS = 1500
FENCE = re.compile(r"```(?:python|py)[^\S\n]*\n([\s\S]*?)\n[^\S\n]*```")
DENY_ALL = {"defaultAction": "deny", "egress": []}
INSTALL = (
    "tar -xzf /workspace/deckbox.tgz -C /opt && rm /workspace/deckbox.tgz && dpkg -i /opt/deckbox/debs/*.deb >/tmp/dpkg.log 2>&1"
    " && pip install -q --no-index --find-links /opt/deckbox/wheels python-pptx numpy >/tmp/pip.log 2>&1"
)  # numpy for candidate scripts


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


class DeckTask(BaseModel):
    """One deck. Only the slide images in the prompt are model-visible. Reference slides stay on the verifier host."""

    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=1, max_length=256)
    source_split: Literal["train", "validation", "example"]
    slides: int = Field(ge=1, le=40)
    width_in: float = Field(gt=0, le=60)
    height_in: float = Field(gt=0, le=60)
    reference_slides: list[str]
    reference_sha256: list[str]
    license: str
    attribution: str
    source_url: str

    @model_validator(mode="after")
    def check_references(self) -> "DeckTask":
        if not (self.slides == len(self.reference_slides) == len(self.reference_sha256)):
            raise ValueError("slides, reference_slides and reference_sha256 must agree")
        for p in self.reference_slides:
            path = PurePosixPath(p)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Reference slides must be relative paths below reference_root")
        return self


class DeckReconConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    reference_root: Path
    sandbox_provider: str | dict[str, Any]
    sandbox_image: str
    # Local deck-box archive (LibreOffice Impress, poppler, fonts as .debs plus python-pptx wheels), installed offline.
    deck_archive: Path
    render_save_dir: Path | None = None
    sandbox_cpus: int = Field(default=2, ge=1)
    sandbox_memory_mib: int = Field(default=8192, ge=1024)
    sandbox_ttl_s: int = Field(default=3600, ge=600)
    sandbox_ready_timeout_s: float = Field(default=600, gt=0)
    script_timeout_s: int = Field(default=120, ge=10)
    execution_timeout_s: float = Field(default=420, gt=0)
    max_source_bytes: int = Field(default=64 * 1024, ge=1)
    inconclusive_verification_retries: int = Field(default=1, ge=0, le=2)
    verification_concurrency: int = Field(default=16, ge=1)
    # run_script tool calls allowed per episode (0: single-answer task, the tool only answers no_tries_left).
    max_script_runs: int = Field(default=0, ge=0, le=10)


class RunScriptRequest(BaseModel):
    code: str = ""


class RunScriptResponse(BaseModel):
    """Real execution result of a run_script call. returncode is the script's own exit code (124 on timeout)."""

    returncode: int | None = None
    status: Literal[
        "rendered", "script_error", "no_output", "convert_error", "timeout", "no_tries_left", "sandbox_error"
    ]
    output: str = ""
    slides_rendered: int = 0


class DeckReconRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    task: DeckTask


class DeckReconResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    task: DeckTask
    task_id: str
    evaluation_completed: bool = False
    script_sha256: str | None = None
    script: str | None = Field(default=None, repr=False)
    slides_rendered: int = 0
    slide_rewards: list[float] = []
    render_pngs_sha256: list[str] = []
    box_timings_s: dict[str, float] = {}


class InconclusiveRender(RuntimeError):
    """The sandbox or provider failed before the candidate's own outcome was measured."""


class DeckReconServer(SimpleResourcesServer):
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: DeckReconConfig
    _slots: asyncio.Semaphore = PrivateAttr()
    _runs: dict[str, int] = PrivateAttr(default_factory=dict)

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        root = self.config.reference_root
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[2] / root
        self.config.reference_root = root.resolve()
        self.config.deck_archive = self.config.deck_archive.resolve()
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
            with tempfile.TemporaryDirectory(prefix="deck-run-") as d:
                try:
                    failure, tail, pngs, rc = await self._render(body.code, Path(d), {})
                except InconclusiveRender as error:
                    logger.warning("Inconclusive run_script: %s", error)
                    return RunScriptResponse(status="sandbox_error")  # not counted against the tries
        self._runs[session_id] = used + 1
        if failure is not None:  # output carries only the script's own output (empty unless it raised)
            return RunScriptResponse(returncode=rc, status=failure, output=tail if failure == "script_error" else "")
        return RunScriptResponse(returncode=0, status="rendered", slides_rendered=len(pngs))

    def _references(self, task: DeckTask) -> list[Path]:
        paths = []
        for rel, sha in zip(task.reference_slides, task.reference_sha256):
            path = (self.config.reference_root / rel).resolve()
            if not path.is_relative_to(self.config.reference_root) or not path.is_file():
                raise FileNotFoundError("Reference slide is missing or outside reference_root")
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError("Reference slide differs from its SHA256")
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
        spec = SandboxSpec(
            image=self.config.sandbox_image,
            ttl_s=self.config.sandbox_ttl_s,
            ready_timeout_s=self.config.sandbox_ready_timeout_s,
            workdir="/workspace",
            resources={"cpu": self.config.sandbox_cpus, "memory_mib": self.config.sandbox_memory_mib},
            metadata=metadata,
            files={"/workspace/candidate.py": script},
            provider_options={"network_policy": DENY_ALL},
        )
        return provider, spec

    async def _render(
        self, script: str, out: Path, timings: dict[str, float]
    ) -> tuple[str | None, str, list[Path], int | None]:
        """Run the script and render its deck into `out`. Returns (measured failure kind or None, output tail, slide
        PNGs in order, the script's exit code when it failed). Raises InconclusiveRender."""
        provider, spec = self._spec(script)
        sandbox = AsyncSandbox(provider, spec)
        try:
            t = time.monotonic()
            await sandbox.start()
            timings["start"] = round(time.monotonic() - t, 2)
            t = time.monotonic()
            await sandbox.upload(self.config.deck_archive, "/workspace/deckbox.tgz")
            install = await sandbox.exec(INSTALL, timeout_s=600)
            timings["install"] = round(time.monotonic() - t, 2)
            if install.error_type is not None or install.return_code != 0:
                raise InconclusiveRender("Deck box archive did not install in the sandbox")
            cmd = (
                f"timeout {self.config.script_timeout_s} python candidate.py > run.log 2>&1; rc=$?; "
                "[ $rc -eq 124 ] && exit 124; [ $rc -ne 0 ] && { tail -c 1500 run.log; echo; echo __rc=$rc; exit 3; }; "
                "[ -s output.pptx ] || exit 4; mkdir -p r && timeout 180 soffice -env:UserInstallation=file:///tmp/lo "
                "--headless --convert-to pdf --outdir r output.pptx >/dev/null 2>&1 || exit 5; "
                "pdftoppm -png -scale-to-x 960 -scale-to-y 540 r/output.pdf r/slide || exit 5; ls r"
            )
            t = time.monotonic()
            result = await sandbox.exec(cmd, cwd="/workspace", timeout_s=self.config.execution_timeout_s)
            timings["run_render"] = round(time.monotonic() - t, 2)
            if result.error_type is not None or result.return_code is None:
                raise InconclusiveRender(f"Exec had no exit code ({result.error_type})")
            stdout, script_rc = result.stdout or "", {124: 124}.get(result.return_code)
            if result.return_code == 3 and (m := re.search(r"\n__rc=(\d+)\s*$", stdout)):
                stdout, script_rc = stdout[: m.start()], int(m.group(1))
            # Exit 3: stdout is the tail of the script's own output. Otherwise keep the provider's messages for the log.
            tail = (stdout if result.return_code == 3 else (result.stderr or "") + stdout)[-LOG_TAIL_CHARS:]
            if result.return_code in MEASURED_FAILURES:
                return MEASURED_FAILURES[result.return_code], tail, [], script_rc
            if result.return_code != 0:
                raise InconclusiveRender(f"Exec exited {result.return_code} (signal or unknown cause)")
            names = sorted(
                (x for x in (result.stdout or "").split() if re.fullmatch(r"slide-\d+\.png", x)),
                key=lambda x: int(x[6:-4]),
            )
            pngs = []
            for i, name in enumerate(names[:40], 1):
                await sandbox.download(f"/workspace/r/{name}", out / f"slide-{i}.png")
                pngs.append(out / f"slide-{i}.png")
            return None, "", pngs, None
        except InconclusiveRender:
            raise
        except (OSError, ValueError, RuntimeError, asyncio.TimeoutError, NgFailureEvent) as error:
            raise InconclusiveRender("Sandbox failed before a measurement") from error
        finally:
            await sandbox.stop()

    async def verify(self, request: Request, body: DeckReconRequest) -> DeckReconResponse:
        task = body.task
        result = DeckReconResponse(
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
            result.failure_kind, result.failure_reason = "deck_recon:no_script", str(error)
            result.evaluation_completed = True
            return observe_programmatic_grading(lambda: result)
        result.script, result.script_sha256 = script, hashlib.sha256(script.encode()).hexdigest()
        async with self._slots:
            try:
                refs = self._references(task)
            except (OSError, ValueError) as error:
                result.mask_sample, result.failure_kind, result.failure_reason = True, VERIFIER_ERROR, str(error)
                return result
            with tempfile.TemporaryDirectory(prefix="deck-recon-") as d:
                out = Path(d)
                for attempt in range(self.config.inconclusive_verification_retries + 1):
                    try:
                        result.box_timings_s = {}
                        failure, tail, cands, _ = await self._render(script, out, result.box_timings_s)
                        break
                    except InconclusiveRender as error:
                        logger.warning("Inconclusive render (attempt %d): %s", attempt + 1, error)
                        if attempt == self.config.inconclusive_verification_retries:
                            result.mask_sample, result.failure_kind = True, VERIFIER_ERROR
                            result.failure_reason = "Sandbox or provider failed, no measurement"
                            return result
                if failure is not None:
                    result.failure_kind, result.failure_reason = f"deck_recon:{failure}", tail
                    result.evaluation_completed = True
                    return observe_programmatic_grading(lambda: result)
                if self.config.render_save_dir is not None:
                    keep = self.config.render_save_dir / task.task_id / result.script_sha256[:16]
                    keep.mkdir(parents=True, exist_ok=True)
                    for p in cands:
                        shutil.copy(p, keep / p.name)
                result.slides_rendered = len(cands)
                result.render_pngs_sha256 = [hashlib.sha256(p.read_bytes()).hexdigest() for p in cands]
                reward, per = deck_reward(refs, cands)

                def grade() -> DeckReconResponse:
                    result.reward = reward
                    result.slide_rewards = per
                    result.evaluation_completed = True
                    return result

                return observe_programmatic_grading(grade)


if __name__ == "__main__":
    DeckReconServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = DeckReconServer.run_webserver()
