# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Claude Code artifacts and request state over the shared sandbox lifecycle."""

import asyncio
import io
import json
import logging
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from shlex import quote
from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from nemo_gym.agents import (
    HARNESS_RUNNER_FILE,
    AgentSessionState,
    SandboxCommand,
    SandboxSession,
    shell_assignments,
    stage_skills,
)
from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.sandbox import read_text, upload_text
from nemo_gym.trajectory import AgentObservationBundle, ObservationGap
from responses_api_agents.claude_code_agent.observability import (
    ClaudeCodeTranscripts,
    extract_claude_code_observations,
    read_transcripts,
)


LOG = logging.getLogger(__name__)


class HarnessProcessInfo(BaseModel):
    """Optional runner identity, independent of the supervisor cleanup receipt."""

    model_config = ConfigDict(extra="forbid", strict=True)
    hostname: str
    pid: int


def parse_runtime_info(payload: object) -> HarnessProcessInfo | None:
    """Read runner diagnostics without discarding an otherwise valid transcript."""
    try:
        return HarnessProcessInfo.model_validate(payload)
    except ValidationError:
        LOG.warning("Claude runtime metadata is missing or malformed")
        return None


@dataclass
class ClaudeCodeArtifacts:
    """Native output copied before the sandbox connection is released."""

    events: str
    transcripts: bytes | None = None


def read_artifact_transcripts(artifacts: ClaudeCodeArtifacts) -> ClaudeCodeTranscripts | None:
    """The run's transcripts from the captured archive, read once for token usage and observations; None without
    an archive or when it cannot be read."""
    if artifacts.transcripts is None:
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="gym-claude-transcripts-") as temporary:
            path = Path(temporary)
            with tarfile.open(fileobj=io.BytesIO(artifacts.transcripts)) as archive:
                archive.extractall(path, filter="data")
            return read_transcripts(path)
    except Exception:
        LOG.warning("Could not read Claude native transcripts", exc_info=True)
        return None


def parse_artifact_observations(
    transcripts: ClaudeCodeTranscripts | None,
    *,
    model_ref: ModelServerRef | None,
    status: str,
    error_type: str | None,
    run_metadata: dict[str, Any],
) -> AgentObservationBundle:
    """Extract native observations off the event loop after capture completes."""
    try:
        if transcripts is None:
            raise ValueError("Claude native transcripts are unavailable")
        observations = extract_claude_code_observations(
            transcripts=transcripts,
            model_ref=model_ref,
            root_status=status,
            root_duration_ms=run_metadata.get("duration_ms"),
            root_error_type=error_type,
            compaction_attempts=run_metadata.get("compaction_attempts"),
        )
    except Exception:
        LOG.warning("Could not parse Claude native observations", exc_info=True)
        observations = AgentObservationBundle(
            source="claude_code", gaps=[ObservationGap(code="agent_transcript_unavailable")]
        )
    if model_ref is None:
        observations.gaps.append(ObservationGap(code="model_call_ownership_unavailable"))
    return observations


@dataclass
class ClaudeCodeSandboxSession(AgentSessionState):
    """Adapter state and capture hooks; SandboxSession owns supervision and release."""

    session: SandboxSession[ClaudeCodeArtifacts]
    runtime: str
    task: asyncio.Task[NeMoGymResponse] | None = None
    activation_request: NeMoGymResponseCreateParamsNonStreaming | None = None
    runtime_info: HarnessProcessInfo | None = None
    observations: AgentObservationBundle | None = None
    stderr: str = ""
    # A continuation session's Claude Code session id: the first activation starts it, later ones resume it.
    claude_session_id: str | None = None
    activation_id: int | None = None

    @property
    def is_continuation(self) -> bool:
        return self.request.continuation is not None

    async def prepare_activation(self, activation_id: int, *, timeout: float) -> None:
        """Rearm the supervised execution in a fresh activation directory under the session root.

        Claude Code's configuration and session transcripts stay in the root's ``config/``, so a later activation
        resumes the same conversation; each activation's runner files, events and stderr are its own.
        """
        assert self.is_continuation
        self.activation_id = activation_id
        self.runtime_info = None
        self.stderr = ""
        directory = f"{self.session.root_dir}/activation-{activation_id}"
        await self.session.begin_activation(session_dir=directory, timeout=timeout)
        result = await self.session.sandbox.exec(f"mkdir -p -- {quote(directory)}", cwd="/", timeout_s=timeout)
        if result.error_type == "timeout":
            raise TimeoutError("Claude activation directory preparation timed out")
        if result.return_code != 0 or result.error_type:
            raise RuntimeError(f"Cannot prepare Claude activation directory: {result.stderr or ''}")

    async def upload_json(self, name: str, payload: JsonValue) -> None:
        """Stage session-wide input (settings, MCP config) in the session root."""
        await upload_text(self.session.sandbox, path=f"{self.session.root_dir}/{name}", text=json.dumps(payload))

    async def read_text(self, name: str) -> str:
        """Read a session artifact using file transfer."""
        return await read_text(self.session.sandbox, path=f"{self.session.session_dir}/{name}")

    async def stage_skills(self, path: str) -> None:
        """Upload a private copy of configured skills, including supporting files."""
        with tempfile.TemporaryDirectory(prefix="gym-claude-skills-") as temporary:
            skills = Path(temporary) / "skills"
            await asyncio.to_thread(stage_skills, path, skills)
            for source in sorted(skills.rglob("*")):
                if source.is_file():
                    target = f"{self.session.root_dir}/config/skills/{source.relative_to(skills).as_posix()}"
                    await self.session.sandbox.upload(source, target)

    async def close(self, timeout: float) -> None:
        """Join captured-artifact parsing before returning observations, within a bound."""
        await self.session.close(timeout=timeout)
        # Captured artifacts are parsed by the activation after execute() returns.
        # Cancelling that step would discard evidence that close has already retained.
        if (
            self.session.artifacts is None
            and self.task is not None
            and not self.task.done()
            and not self.task.cancelling()
        ):
            self.task.cancel()
        if self.task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(self.task), timeout=timeout)
            except asyncio.CancelledError:
                if not self.task.cancelled():
                    raise
            except Exception:
                if not self.task.done():
                    raise
                # The agent route replays the activation error independently of close.

    async def execute(
        self, payload: dict[str, JsonValue], *, timeout: float, close_timeout: float
    ) -> ClaudeCodeArtifacts:
        """Execute through the common lifecycle, retaining artifacts on failure."""
        artifacts = await self.session.execute(
            stage_activation=lambda: self.stage_activation(payload),
            collect=self.collect_artifacts,
            timeout=timeout,
            close_timeout=close_timeout,
        )
        if self.session.closing:
            raise asyncio.CancelledError
        return artifacts

    async def stage_activation(self, payload: dict[str, JsonValue]) -> SandboxCommand:
        """Stage the invocation and return the runner command."""
        payload = dict(payload)
        await self.upload_json("config/settings.json", payload.pop("settings"))
        mcp_config = payload.pop("mcp_config")
        if mcp_config is not None:
            await self.upload_json("mcp.json", mcp_config)
        skills_path = payload.pop("skills_path")
        if skills_path:
            await self.stage_skills(skills_path)
        directory = self.session.session_dir
        root = self.session.root_dir
        # Regular files avoid waiting for detached task services to close inherited pipes.
        params = {
            "cwd": payload["cwd"],
            "command": payload["command"],
            "env": payload["env"],
            "stdin": "/dev/null",
            "stdout": f"{directory}/events.jsonl",
            "stderr": f"{directory}/stderr.log",
        }
        await upload_text(self.session.sandbox, path=f"{directory}/params.sh", text=shell_assignments(params))
        return SandboxCommand(argv=["bash", f"{root}/{HARNESS_RUNNER_FILE}", f"{directory}/params.sh"])

    async def collect_artifacts(self) -> ClaudeCodeArtifacts:
        """Copy dedicated stdout and transcripts after confirmed harness termination."""
        if self.session.expired_before_launch:
            return ClaudeCodeArtifacts("")  # A rollout stop arrived before launch, so Claude Code never ran.
        try:
            self.stderr = (await self.read_text("stderr.log"))[-16000:]
        except Exception:
            LOG.warning("Claude stderr log unavailable", exc_info=True)
        try:
            events = await self.read_text("events.jsonl")
        except Exception as error:
            if self.session.expired and await self._events_absent():
                # A rollout stop can end the runner after launch but before it opens Claude Code's output.
                LOG.warning("Claude Code wrote no events before a rollout stop ended it; keeping an empty transcript")
                return ClaudeCodeArtifacts("")
            logs = await self.session.read_output_log()
            raise RuntimeError(f"Claude runner returned no events: {(self.stderr or logs)[-16000:]}") from error
        try:
            runtime = json.loads(await self.read_text("runtime.json"))
        except Exception:
            runtime = None
        self.runtime_info = parse_runtime_info(runtime)
        transcripts = None
        directory = self.session.session_dir
        # The session's transcripts so far: a continuation's cumulative conversation, sub-agents included.
        config = self.session.root_dir + "/config"
        try:
            result = await self.session.sandbox.exec(
                f"tar -czf {quote(directory + '/transcripts.tar.gz')} -C {quote(config)} projects",
                timeout_s=30,
            )
            if result.return_code or result.error_type:
                raise RuntimeError("Claude native transcripts are unavailable")
            with tempfile.TemporaryDirectory(prefix="gym-claude-capture-") as temporary:
                local = Path(temporary) / "transcripts.tar.gz"
                await self.session.sandbox.download(directory + "/transcripts.tar.gz", local)
                transcripts = await asyncio.to_thread(local.read_bytes)
        except Exception:
            LOG.warning("Could not collect Claude native transcripts", exc_info=True)
        return ClaudeCodeArtifacts(events=events, transcripts=transcripts)

    async def _events_absent(self) -> bool:
        """Whether the session directory exists without events.jsonl; an unclear answer counts as present."""
        directory = quote(self.session.session_dir)
        events = quote(f"{self.session.session_dir}/events.jsonl")
        try:
            probe = await self.session.sandbox.exec(
                f"if [ -e {events} ]; then echo present; elif [ -d {directory} ]; then echo absent; fi", timeout_s=10
            )
        except Exception:
            LOG.warning("Could not check for Claude Code events after a rollout stop", exc_info=True)
            return False
        return probe.return_code == 0 and not probe.error_type and (probe.stdout or "").strip() == "absent"
