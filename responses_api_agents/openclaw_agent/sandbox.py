# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenClaw artifacts and request state over the shared sandbox lifecycle."""

import asyncio
import json
import logging
import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from time import monotonic
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from nemo_gym.agents import (
    HARNESS_RUNNER_FILE,
    AgentSessionState,
    SandboxCommand,
    SandboxSession,
    is_harness_termination_failure,
    shell_assignments,
)
from nemo_gym.core import MediaFile, NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming, NgFailureEvent
from nemo_gym.sandbox import media_path, read_text, upload_bytes, upload_text
from nemo_gym.trajectory import AgentObservationBundle


LOG = logging.getLogger(__name__)

# Exports a session's SQLite history through the runtime's OpenClaw SDK (see export_sessions.mjs).
_EXPORT_SCRIPT = Path(__file__).with_name("export_sessions.mjs")
# Runs one turn through a Gateway of its own, for sessions that offer sub-agents (see run_gateway_turn.mjs).
GATEWAY_TURN_SCRIPT = Path(__file__).with_name("run_gateway_turn.mjs")
# The exporter's index of a store's sessions: each session's ID, transcript file and parent session.
SESSION_INDEX_NAME = "sessions.json"
# A session ID that can name an artifact; the exporter accepts the same IDs.
_SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# Sub-agent transcripts read from the sandbox for one activation; later sessions are left in the sandbox.
_MAX_SUBAGENT_TRANSCRIPTS = 64
# The share of the collection's time, from its start, in which sub-agent transcripts are downloaded. The rest is
# left for what the response cannot do without: a root transcript that has to be read again, and the runtime's
# identity.
_SUBAGENT_TRANSCRIPTS_TIME_SHARE = 0.5


# POSIX sh run with positional parameters WORKDIR SESSION_ROOT RUNTIME_ROOT before uploading
# any adapter-owned files. Resolve symlinks and '..' on the sandbox filesystem, not on the agent-server
# host; an owned root that does not exist yet resolves through its nearest existing ancestor.
_SANDBOX_PATH_CHECK = """
[ -d "$1" ] || { echo "OpenClaw task workdir is missing or is not a directory: $1" >&2; exit 1; }
workdir=$(cd "$1" && pwd -P) || exit 1
shift
for owned in "$@"; do
    path=$owned rest=
    until [ -d "${path:-/}" ]; do rest=/${path##*/}$rest path=${path%/*}; done
    owned=$(cd "${path:-/}" && pwd -P) || exit 1
    owned=${owned%/}$rest
    # A path of / ends in its separator already; strip it so / contains every other path.
    case "${workdir%/}/" in "${owned%/}/"*) overlap=1 ;; *) overlap= ;; esac
    case "${owned%/}/" in "${workdir%/}/"*) overlap=1 ;; esac
    [ -z "$overlap" ] || { echo "OpenClaw task workdir overlaps adapter-owned storage: ${owned:-/}" >&2; exit 1; }
done
"""


class HarnessProcessInfo(BaseModel):
    """Optional OpenClaw shim identity, independent of supervisor cleanup."""

    model_config = ConfigDict(extra="forbid", strict=True)
    hostname: str
    pid: int


def parse_runtime_info(payload: object) -> HarnessProcessInfo | None:
    """Read OpenClaw diagnostics without failing an otherwise valid episode."""
    try:
        return HarnessProcessInfo.model_validate(payload)
    except ValidationError:
        LOG.warning("OpenClaw runtime metadata is missing or malformed")
        return None


@dataclass
class OpenClawSandboxSession(AgentSessionState):
    """OpenClaw request/output state; SandboxSession owns execution and teardown."""

    session: SandboxSession[dict[str, str]]
    runtime: str
    task: asyncio.Task[NeMoGymResponse] | None = None
    runtime_info: HarnessProcessInfo | None = None
    observations: AgentObservationBundle | None = None
    activation_request: NeMoGymResponseCreateParamsNonStreaming | None = None
    # An MCP probe whose termination is not yet confirmed; close stops it before releasing the sandbox.
    probe: SandboxSession[dict[str, str]] | None = None
    # The task's own MCP servers and skills directory, as the borrowed sandbox's task context file declares them,
    # and the names of the skills in that directory.
    task_context: dict[str, JsonValue] = field(default_factory=dict)
    task_skills: list[str] = field(default_factory=list)
    # The session offers sub-agents: its turn runs through a Gateway and its sub-agents' transcripts are collected.
    subagents: bool = False
    # The time one collection of artifacts may take, as the activation gave it to the shared lifecycle.
    collection_timeout: float | None = None

    async def upload_json(self, name: str, payload: JsonValue) -> None:
        """Stage adapter input using the shared text-transfer utility."""
        await upload_text(self.session.sandbox, path=f"{self.session.session_dir}/{name}", text=json.dumps(payload))

    async def read_text(self, name: str) -> str:
        """Read adapter output using file transfer."""
        return await read_text(self.session.sandbox, path=f"{self.session.session_dir}/{name}")

    async def close(self, timeout: float) -> None:
        """Stop an MCP probe, then capture and release before cancelling the HTTP activation."""
        if not self.session.launch_started:
            # Before the agent run launches, the activation may still be staging or about to start an MCP probe.
            # Join it first so no probe can start while release removes the session directory.
            await self._join_activation(timeout)
        if self.probe is not None:
            await self._stop_probe(timeout)
        await self.session.close(timeout=timeout)
        if self.task is not None and not self.task.done() and not self.task.cancelling():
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
                # The agent base replays the activation error independently of close.

    async def _join_activation(self, timeout: float) -> None:
        """Cancel an unfinished activation and wait for it; a task that outlives the timeout fails close."""
        if self.task is None or self.task.done():
            return
        if not self.task.cancelling():
            self.task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(self.task), timeout=timeout)
        except asyncio.CancelledError:
            if not self.task.cancelled():
                raise
        except Exception:
            if not self.task.done():
                raise
            # The agent base replays the activation error independently of close.

    async def _stop_probe(self, timeout: float) -> None:
        """Confirm an MCP probe stopped; unconfirmed termination fails close, which keeps the session for retry."""
        probe = self.probe
        assert probe is not None
        # Cancelling the activation unwinds the probe's execute, which stops it and records its receipt.
        await self._join_activation(timeout)
        if not probe.cleanup_confirmed:
            try:
                await probe.stop_harness(timeout=timeout)
            except NgFailureEvent as error:
                if not is_harness_termination_failure(error):
                    raise
                # A final negative receipt cannot be retried. Release the borrowed sandbox as the agent run's
                # session does, with cleanup reported unconfirmed; Resources tears the sandbox down.
                LOG.exception("OpenClaw MCP probe termination unconfirmed; releasing for Resources teardown")
                self.session.termination_error = error
                self.probe = None
                return
        if not probe.cleanup_confirmed:
            raise RuntimeError("OpenClaw MCP probe termination is unconfirmed")
        self.probe = None

    async def execute(
        self,
        payload: dict[str, JsonValue],
        *,
        media: Sequence[MediaFile] = (),
        timeout: float,
        close_timeout: float,
    ) -> dict[str, str]:
        """Run through the common lifecycle; the adapter validates terminal events."""
        self.collection_timeout = close_timeout
        artifacts = await self.session.execute(
            stage_activation=lambda: self.stage_activation(payload, media=media),
            collect=self.collect_artifacts,
            timeout=timeout,
            close_timeout=close_timeout,
            deadline=monotonic() + timeout,
        )
        if self.session.closing:
            raise asyncio.CancelledError
        return artifacts

    async def stage_activation(
        self, payload: dict[str, JsonValue], *, media: Sequence[MediaFile] = ()
    ) -> SandboxCommand:
        """Stage the invocation and return the OpenClaw worker command."""
        directory = self.session.session_dir
        await self.upload_json("home/.openclaw/openclaw.json", payload["config"])
        # OpenClaw reads its session settings, such as retry limits, from the agent directory.
        if payload.get("settings"):
            await self.upload_json("home/.openclaw/agents/main/agent/settings.json", payload["settings"])
        prompt = payload["prompt"]
        # The CLI only loads local images under its media allowlist. Session-owned files are
        # removed on close; staging runs inside the shared close fence and activation deadline.
        # OpenClaw attaches each absolute image path named in the prompt; 2026.11.5 ignores the
        # `[Image: source: <path>]` marker. It deduplicates paths, so repeated images need separate files.
        for index, file in enumerate(media, 1):
            path = f"{directory}/home/.openclaw/media/{index}-{PurePosixPath(media_path(file)).name}"
            await upload_bytes(self.session.sandbox, path=path, data=file.data)
            prompt += f"\n{path}"
        await upload_text(self.session.sandbox, path=f"{directory}/prompt.txt", text=prompt)
        # Releases that keep history in SQLite need the exporter at collection time.
        await self.session.sandbox.upload(_EXPORT_SCRIPT, f"{directory}/{_EXPORT_SCRIPT.name}")
        if self.subagents:
            await self.session.sandbox.upload(GATEWAY_TURN_SCRIPT, f"{directory}/{GATEWAY_TURN_SCRIPT.name}")
        params = {
            "cwd": payload["cwd"],
            "command": payload["command"],
            "env": payload["env"],
            "stdin": "/dev/null",
            "stdout": f"{directory}/stdout.log",
            "stderr": f"{directory}/stderr.log",
        }
        await upload_text(self.session.sandbox, path=f"{directory}/params.sh", text=shell_assignments(params))
        return SandboxCommand(argv=["bash", f"{directory}/{HARNESS_RUNNER_FILE}", f"{directory}/params.sh"])

    async def _read_transcript(self, transcript: str, session_id: str) -> str:
        directory = self.session.session_dir
        # Both layouts are normal. Only request a download for a file that exists.
        try:
            check = await self.session.sandbox.exec(
                f"test -f {shlex.quote(transcript)} || echo missing", cwd=directory, timeout_s=30
            )
        except Exception:
            LOG.debug("OpenClaw transcript existence check failed for %s", session_id, exc_info=True)
        else:
            if check.return_code == 0 and not check.error_type and (check.stdout or "").strip() == "missing":
                return await self._read_sqlite_transcript(session_id)
        try:
            return await self.read_text(transcript)
        except Exception:
            LOG.debug("OpenClaw JSONL transcript unavailable for %s", session_id, exc_info=True)
            return await self._read_sqlite_transcript(session_id)

    async def _export_sessions(self, *selection: str, keep_completed: bool = False) -> str:
        """Export SQLite history with the runtime's OpenClaw SDK.

        ``selection`` is the session IDs whose transcripts to export, in that order, or ``--index`` for the index of
        every session without any transcript. Returns the export's directory, relative to the session directory.
        With ``keep_completed``, an export that fails or reaches its deadline is logged instead of raised: the
        transcripts it completed are in the directory.
        """
        directory = self.session.session_dir
        destination = f"transcripts-{uuid4().hex}"
        command = shlex.join(
            [
                f"{self.runtime}/node/bin/node",
                f"{directory}/{_EXPORT_SCRIPT.name}",
                f"{self.runtime}/openclaw/node_modules/openclaw/openclaw.mjs",
                f"{directory}/home/.openclaw",
                f"{directory}/{destination}",
                *selection,
            ]
        )
        # The exporter stops itself before this deadline, so a timed-out exec does not leave it running.
        result = await self.session.sandbox.exec(command, cwd=directory, timeout_s=30)
        if result.return_code != 0 or result.error_type:
            detail = result.error_type or (result.stderr or "")[-2000:] or f"exit {result.return_code}"
            if not keep_completed:
                raise RuntimeError(f"OpenClaw transcript export failed: {detail}")
            LOG.warning("OpenClaw transcript export incomplete: %s", detail)
        return destination

    async def _read_sqlite_transcript(self, session_id: str) -> str:
        """Export this session's SQLite history and return it as JSONL."""
        destination = await self._export_sessions(session_id)
        return await self.read_text(f"{destination}/main/sessions/{session_id}.jsonl")

    async def _read_session_tree(self, session_id: str, artifacts: dict[str, str], *, deadline: float | None) -> None:
        """Add the session index and the transcripts of the root session and its sub-agents to ``artifacts``.

        The artifacts are named as OpenClaw's own session store names them, so the index's lineage can be read
        from them. The index is exported first, without transcripts, and lists every session. Only the root
        session's transcript and those of the first ``_MAX_SUBAGENT_TRANSCRIPTS`` other sessions are then exported,
        root first; a transcript that fails or is not reached before the exporter's deadline is left out and the
        others are kept, the root session's included: the caller reads a missing root transcript on its own.

        The root's transcript is downloaded first. The sub-agents' are downloaded one at a time until ``deadline``,
        a time of the event loop's clock: the ones not read by then are left out. What was read stays in
        ``artifacts``, also when this method raises.
        """
        destination = await self._export_sessions("--index")
        store = "home/.openclaw/agents/main/sessions"
        index_text = await self.read_text(f"{destination}/main/sessions/{SESSION_INDEX_NAME}")
        index = json.loads(index_text)
        if not isinstance(index, dict):
            raise RuntimeError("OpenClaw session index is not an object")
        ids = [entry.get("sessionId") for entry in index.values() if isinstance(entry, dict)]
        ids = [value for value in ids if isinstance(value, str) and _SESSION_ID.fullmatch(value)]
        if session_id not in ids:
            raise RuntimeError("OpenClaw session index does not list the root session")
        others = [value for value in dict.fromkeys(ids) if value != session_id][:_MAX_SUBAGENT_TRANSCRIPTS]
        artifacts[f"{store}/{SESSION_INDEX_NAME}"] = index_text
        destination = await self._export_sessions(session_id, *others, keep_completed=True)

        async def read(value: str) -> None:
            try:
                artifacts[f"{store}/{value}.jsonl"] = await self.read_text(
                    f"{destination}/main/sessions/{value}.jsonl"
                )
            except Exception:
                LOG.warning("OpenClaw transcript unavailable in the session tree export: %s", value, exc_info=True)

        await read(session_id)
        try:
            async with asyncio.timeout_at(deadline):
                for value in others:
                    # A deadline already past interrupts only a download that waits.
                    if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                        raise TimeoutError
                    await read(value)
        except TimeoutError:
            unread = sum(f"{store}/{value}.jsonl" not in artifacts for value in others)
            LOG.warning(
                "OpenClaw sub-agent transcripts not downloaded in time for %s: %d of %d left out",
                session_id,
                unread,
                len(others),
            )

    async def collect_artifacts(self) -> dict[str, str]:
        """Retain transcript and diagnostics before releasing the task sandbox."""
        artifacts: dict[str, str] = {}
        timeout = self.collection_timeout
        subagents_deadline = (
            None if timeout is None else asyncio.get_running_loop().time() + timeout * _SUBAGENT_TRANSCRIPTS_TIME_SHARE
        )
        session_id = self.session.session_dir.rsplit("/", 1)[-1]
        for name in ("stdout.log", "stderr.log"):
            try:
                artifacts[name] = await self.read_text(name)
            except Exception:
                LOG.warning("OpenClaw artifact unavailable: %s", name, exc_info=True)
        transcript = f"home/.openclaw/agents/main/sessions/{session_id}.jsonl"
        if self.subagents:
            try:
                await self._read_session_tree(session_id, artifacts, deadline=subagents_deadline)
            except Exception:
                LOG.warning("OpenClaw session tree unavailable for %s", session_id, exc_info=True)
        if transcript not in artifacts:
            try:
                artifacts[transcript] = await self._read_transcript(transcript, session_id)
            except Exception:
                LOG.warning("OpenClaw transcript unavailable for %s", session_id, exc_info=True)
        try:
            runtime = json.loads(await self.read_text("runtime.json"))
        except Exception:
            runtime = None
        self.runtime_info = parse_runtime_info(runtime)
        if "stdout.log" not in artifacts and not any(name.endswith(".jsonl") for name in artifacts):
            logs = await self.session.read_output_log()
            raise RuntimeError(f"OpenClaw sandbox runner returned no valid result: {logs}")
        return artifacts
