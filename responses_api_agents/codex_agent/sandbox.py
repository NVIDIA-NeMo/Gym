# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Codex artifacts and request state over the shared sandbox lifecycle."""

import asyncio
import json
import logging
import shlex
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from nemo_gym.agents import (
    HARNESS_RUNNER_FILE,
    REQUEST_GZIP_SCRIPT,
    AgentSessionState,
    CleanupReceipt,
    SandboxCommand,
    SandboxSession,
    run_sandbox_copy_script,
    shell_assignments,
)
from nemo_gym.core import MediaFile, NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.sandbox import read_text, stage_media, upload_text
from nemo_gym.trajectory import AgentObservationBundle


LOG = logging.getLogger(__name__)
# Uploaded beside the runner; runs Codex behind the 429 forwarder on the runtime's Node.
LAUNCHER_FILE = "sandbox_launcher.mjs"
# Harbor's agent-log directory. Harbor gives it to every task environment, its Codex agent writes `codex exec --json`
# output to codex.txt and the session rollouts to sessions/ there, and a Harbor verifier may read both.
HARBOR_AGENT_LOGS_DIR = "/logs/agent"
HARBOR_CODEX_OUTPUT_FILE = "codex.txt"
# Puts a copy of the file $2 at $3 and of the directory $4 at $5, both in the directory $1, within $7 seconds, after
# removing whatever was at $3 and $5. With $6 other than 1 it does so only when $1 exists already. The script's limit
# ends its shell and no command that the shell started: a timeout(1) that signals only the process that it runs ends
# no child of the shell, and one that signals its process group misses a timeout(1) below it, which starts a group of
# its own. So every command ends by one deadline, $7 seconds after the script starts. The removal starts with the
# script, runs under $7 and needs no clock. Each later command runs under the whole seconds that are certainly left
# (date counts whole seconds, so up to one more than it shows may have passed), or, with none left, does not start:
# the script then ends with the status 124. The last copy replaces the shell, which the script's limit ends (see
# nemo_gym.agents.utils.sandbox_logs).
_AGENT_LOGS_SCRIPT = (
    '[ "$6" = 1 ] || [ -d "$1" ] || exit 0; '
    "limit=$7; start=$(date +%s); "
    "within() { "
    "now=$(date +%s) || exit; "
    "left=$((start + limit - now - 1)); "
    '[ "$left" -ge 1 ] || { echo "no time left for $1" >&2; exit 124; }; '
    'timeout -s KILL "$left" "$@"; '
    "}; "
    'timeout -s KILL "$limit" rm -rf -- "$3" "$5" || exit; '
    '[ -f "$2" ] || [ -d "$4" ] || exit 0; '
    'within mkdir -p "$1" || exit; '
    '[ ! -f "$2" ] || within cp "$2" "$3" || exit; '
    '[ ! -d "$4" ] || exec cp -R "$4" "$5"'
)
# Session files kept for a failed activation: supervisor + harness diagnostics first.
FAILURE_ARTIFACT_FILES = (
    "output.log",
    "stderr.log",
    "cleanup.json",
    "runtime.json",
    "supervisor.pid",
    "stop.request",
    "events.jsonl",
)
FAILURE_ARTIFACT_MAX_BYTES = 16 * 1024 * 1024
# Suffix of the trimmed copy of a session file that preserve_failure_artifacts downloads.
FAILURE_ARTIFACT_TAIL_SUFFIX = ".gym-tail"
# Runner setup for raise_oom_score_adj: make the runner, and with it Codex and every tool, the memory-cgroup OOM
# killer's preferred victims. Raise oom_score_adj to 1000, or to 0 when the sandbox starts it below zero (a
# Guaranteed pod's -997), so the sandbox never becomes the node's first victim in a global OOM. Raising needs no
# privilege; a failure leaves the score unchanged. The supervisor and the exec daemon keep the sandbox's own score.
RAISE_OOM_SCORE_ADJ = """if read -r before 2>/dev/null </proc/self/oom_score_adj && [[ $before =~ ^-?[0-9]+$ ]]; then
    after=1000
    ((before < 0)) && after=0
    if echo "$after" 2>/dev/null >/proc/self/oom_score_adj; then
        echo "oom_score_adj: $before -> $after" >&2
    else
        echo "oom_score_adj: unchanged" >&2
    fi
else
    echo "oom_score_adj: unchanged" >&2
fi
"""


class HarnessProcessInfo(BaseModel):
    """Optional Codex shim identity, independent of supervisor cleanup."""

    model_config = ConfigDict(extra="forbid", strict=True)
    hostname: str
    pid: int


def parse_runtime_info(payload: object) -> HarnessProcessInfo | None:
    """Read Codex diagnostics without failing an otherwise valid episode."""
    try:
        return HarnessProcessInfo.model_validate(payload)
    except ValidationError:
        LOG.warning("Codex runtime metadata is missing or malformed")
        return None


def harness_kill_evidence(
    *,
    cleanup: CleanupReceipt | None,
    cleanup_receipt_missing: bool,
    launch_return_code: int | None,
) -> str | None:
    """Describe a harness process that was killed although nobody asked it to stop, else None.

    Only call this when the controller neither cancelled the activation nor hit the deadline:
    then the supervisor, the runner and Codex end only on their own, or because something in
    the sandbox (in practice an agent tool command, rarely the OOM killer) killed them. The
    receipt's return code is the runner's shell status: 128+N when it, or Codex under it,
    ended by signal N (N up to 64). This says the harness was killed, not by whom: 137 is
    also a memory-cgroup OOM kill and 134 Node's heap abort.

    A missing receipt counts only when the launch shell itself ended by a signal or its
    status is unknown; a launch that exited normally (0, 2, 127, ...) before the
    supervisor ran is a launch failure, not a kill.
    """
    if cleanup_receipt_missing:
        if launch_return_code is None or 128 < launch_return_code <= 128 + 64:
            return f"the process supervisor exited ({launch_return_code}) without writing its cleanup receipt"
        return None
    if cleanup is None or cleanup["timed_out"]:
        return None
    return_code = cleanup["return_code"]
    if return_code is not None and 128 < return_code <= 128 + 64:
        return f"the Codex runner or Codex was killed by signal {return_code - 128}"
    return None


@dataclass
class CodexSandboxSession(AgentSessionState):
    """Codex request/output state; SandboxSession owns execution and teardown."""

    session: SandboxSession[str]
    runtime: str
    logs_dir: str | None = None
    # False copies into logs_dir only when the sandbox already has it: Harbor's directory, which a borrowed sandbox
    # has when it is a Harbor task environment.
    create_logs_dir: bool = True
    task: asyncio.Task[NeMoGymResponse] | None = None
    runtime_info: HarnessProcessInfo | None = None
    observations: AgentObservationBundle | None = None
    native_transcript: str | None = None
    model_attempts: list[dict[str, JsonValue]] | None = None
    activation_request: NeMoGymResponseCreateParamsNonStreaming | None = None
    # The time SandboxSession allows artifact capture (its close timeout), so the optional copy fits inside it.
    capture_budget_s: float | None = None

    async def upload_json(self, name: str, payload: JsonValue) -> None:
        """Stage adapter input using the shared text-transfer utility."""
        await upload_text(self.session.sandbox, path=f"{self.session.session_dir}/{name}", text=json.dumps(payload))

    async def upload_text(self, name: str, text: str) -> None:
        """Stage Codex configuration using file transfer."""
        await upload_text(self.session.sandbox, path=f"{self.session.session_dir}/{name}", text=text)

    async def read_text(self, name: str) -> str:
        """Read adapter output using file transfer."""
        return await read_text(self.session.sandbox, path=f"{self.session.session_dir}/{name}")

    async def close(self, timeout: float) -> None:
        """Capture and release before cancelling the HTTP activation."""
        if self.capture_budget_s is None:
            self.capture_budget_s = timeout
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

    async def execute(
        self,
        payload: dict[str, JsonValue],
        *,
        timeout: float,
        close_timeout: float,
        files: dict[str, str] | None = None,
        media: Sequence[MediaFile] = (),
        deadline: float | None = None,
    ) -> str:
        """Run through the common lifecycle; the adapter validates terminal events.

        ``files`` and prompt ``media`` are staged with the invocation; the deadline bounds both staging and execution.
        """
        self.capture_budget_s = close_timeout
        return await self.session.execute(
            stage_activation=lambda: self.stage_activation(payload, files=files, media=media),
            collect=self.collect_artifacts,
            timeout=timeout,
            close_timeout=close_timeout,
            deadline=deadline,
        )

    async def stage_activation(
        self,
        payload: dict[str, JsonValue],
        *,
        files: dict[str, str] | None = None,
        media: Sequence[MediaFile] = (),
    ) -> SandboxCommand:
        """Stage the invocation and return the runner command that starts the Codex launcher.

        ``files`` maps paths under the session directory to text, kept out of ``input.json``. They are uploaded here,
        inside the session's execute, so that close cancels and waits for the uploads before it releases the
        sandbox.
        """
        directory = self.session.session_dir
        if payload.get("gzip_requests_enabled"):
            await self.session.sandbox.upload(REQUEST_GZIP_SCRIPT, f"{directory}/request_gzip.mjs")
        for name, text in (files or {}).items():
            await self.upload_text(name, text)
        if media:
            await stage_media(self.session.sandbox, media)
        await self.upload_json("input.json", payload)
        await self.upload_text("prompt.txt", payload["prompt"])
        params = {
            "cwd": self.session.workdir,
            "command": [f"{self.runtime}/node/bin/node", f"{directory}/{LAUNCHER_FILE}", f"{directory}/input.json"],
            "stdin": f"{directory}/prompt.txt",
            "stdout": f"{directory}/stdout.log",
            "stderr": f"{directory}/stderr.log",
            "events": f"{directory}/events.jsonl",
        }
        if not payload.get("inherit_env"):
            # The launcher passes Codex an allowlisted environment; task Node options must not reach the launcher.
            # A Codex given the task's whole environment sees them, as a plain codex exec in the task would.
            params["unset_env"] = ["NODE_OPTIONS"]
        if payload.get("raise_oom_score_adj"):
            # The runner's stderr is the supervisor's output.log, which records the change.
            params["setup"] = RAISE_OOM_SCORE_ADJ
        await self.upload_text("params.sh", shell_assignments(params))
        return SandboxCommand(argv=["bash", f"{directory}/{HARNESS_RUNNER_FILE}", f"{directory}/params.sh"])

    async def copy_agent_logs(self, *, time_left_s: float | None = None) -> None:
        """Copy Codex's logs into logs_dir in Harbor's layout: its ``exec --json`` output to codex.txt and its session
        rollouts (CODEX_HOME/sessions) to sessions/. ``time_left_s`` is the time the artifact capture has left, or
        None when nothing limits it. The copy runs under ``timeout`` inside the sandbox and never fails collection
        (``run_sandbox_copy_script``).

        Both replace whatever logs_dir held under those names, as Harbor's Codex agent replaces sessions/: a rollout
        the agent wrote there during its run, or a directory or link it put in either's place, never reaches a
        verifier that reads them. Harbor keeps an existing sessions/ when CODEX_HOME has none; here it goes anyway,
        since the agent runs as Codex's user and could have removed CODEX_HOME/sessions itself."""
        if not self.logs_dir:
            return
        await run_sandbox_copy_script(
            self.session.sandbox,
            _AGENT_LOGS_SCRIPT,
            (
                self.logs_dir,
                f"{self.session.session_dir}/stdout.log",
                f"{self.logs_dir}/{HARBOR_CODEX_OUTPUT_FILE}",
                f"{self.session.session_dir}/home/.codex/sessions",
                f"{self.logs_dir}/sessions",
                "1" if self.create_logs_dir else "0",
            ),
            time_left_s=time_left_s,
            name="Codex logs",
        )

    async def _read_tail(self, name: str, max_bytes: int) -> str:
        """The last ``max_bytes`` of a session file, trimmed inside the sandbox before the download, so a huge log
        never reaches the Agent Server whole."""
        path = f"{self.session.session_dir}/{name}"
        tail = f"{name}{FAILURE_ARTIFACT_TAIL_SUFFIX}"
        result = await self.session.sandbox.exec(
            f"tail -c {int(max_bytes)} {shlex.quote(path)} > {shlex.quote(f'{self.session.session_dir}/{tail}')}",
            cwd="/",
            timeout_s=30,
        )
        if result.return_code != 0 or result.error_type:
            raise FileNotFoundError(f"{name}: {(result.stderr or '').strip()[:200] or result.error_type}")
        return await self.read_text(tail)

    async def preserve_failure_artifacts(self, root: str, detail: dict[str, JsonValue]) -> Path | None:
        """Copy the session's diagnostics to ``root/<episode>-<id>/`` before the sandbox is released.

        Best effort: a file that cannot be read is listed in failure.json, and an
        error here never replaces the activation's own failure.
        """
        try:
            key = "".join(c if c.isalnum() or c in "-_." else "_" for c in self.request.episode_id.capture_key)
            target = Path(root) / f"{key}-{uuid4().hex[:8]}"
            copied, unavailable = [], {}
            for name in FAILURE_ARTIFACT_FILES:
                try:
                    text = await self._read_tail(name, FAILURE_ARTIFACT_MAX_BYTES)
                except Exception as error:  # noqa: BLE001 - diagnostics only
                    unavailable[name] = f"{type(error).__name__}: {error}"[:300]
                    continue
                data = text.encode()
                if len(data) > FAILURE_ARTIFACT_MAX_BYTES:
                    data = data[-FAILURE_ARTIFACT_MAX_BYTES:]
                await asyncio.to_thread(_write_file, target / name, data)
                copied.append(name)
            summary = {
                **detail,
                "session_dir": self.session.session_dir,
                "saved_at": time.time(),
                "copied": copied,
                "unavailable": unavailable,
            }
            await asyncio.to_thread(_write_file, target / "failure.json", json.dumps(summary, indent=1).encode())
            LOG.warning("Codex failure artifacts preserved in %s", target)
            return target
        except Exception:  # noqa: BLE001 - diagnostics only
            LOG.warning("Could not preserve Codex failure artifacts", exc_info=True)
            return None

    async def collect_artifacts(self) -> str:
        """Keep partial events even when worker metadata is unavailable."""
        if self.session.expired_before_launch:
            return ""  # A rollout stop arrived before launch, so Codex never ran.
        started = time.monotonic()
        try:
            events = await self.read_text("events.jsonl")
        except Exception as error:
            if self.session.expired and await self._events_absent():
                # A rollout stop can end the worker after launch but before it opens its transcript.
                LOG.warning("Codex wrote no events before a rollout stop ended it; keeping an empty transcript")
                return ""
            logs = await self.session.read_output_log()
            raise RuntimeError(f"Codex sandbox runner returned no valid result: {logs}") from error
        try:
            runtime = await self.read_text("runtime.json")
        except Exception:
            runtime = None
        try:
            runtime_payload = json.loads(runtime) if runtime is not None else None
        except ValueError:
            runtime_payload = None
        self.runtime_info = parse_runtime_info(runtime_payload)
        try:
            snapshot = await self.session.sandbox.exec(
                "NODE_OPTIONS= "
                + shlex.join(
                    [
                        f"{self.runtime}/node/bin/node",
                        f"{self.session.session_dir}/{LAUNCHER_FILE}",
                        "--snapshot",
                        self.session.session_dir,
                    ]
                ),
                timeout_s=10,
            )
            if snapshot.return_code != 0 or snapshot.error_type:
                raise RuntimeError("Codex native session snapshot failed")
            self.native_transcript = await self.read_text("native_session.jsonl")
        except Exception:
            LOG.warning("Codex native session transcript unavailable", exc_info=True)
        try:
            attempts = await self.read_text("model_attempts.jsonl")
            self.model_attempts = [json.loads(line) for line in attempts.splitlines()]
        except Exception:
            LOG.warning("Codex model attempt statuses unavailable", exc_info=True)
        # The optional copy of Codex's logs goes last and ends before the capture budget does, so a slow copy cannot
        # cost the events.
        left = None if self.capture_budget_s is None else started + self.capture_budget_s - time.monotonic()
        await self.copy_agent_logs(time_left_s=left)
        return events

    async def _events_absent(self) -> bool:
        """Whether the session directory exists without events.jsonl; an unclear answer counts as present."""
        directory = shlex.quote(self.session.session_dir)
        events = shlex.quote(f"{self.session.session_dir}/events.jsonl")
        try:
            probe = await self.session.sandbox.exec(
                f"if [ -e {events} ]; then echo present; elif [ -d {directory} ]; then echo absent; fi", timeout_s=10
            )
        except Exception:
            LOG.warning("Could not check for Codex events after a rollout stop", exc_info=True)
            return False
        return probe.return_code == 0 and not probe.error_type and probe.stdout.strip() == "absent"


def _write_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
