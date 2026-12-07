# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Environment server participant: record where each episode can continue.

An environment server owns the protocol of its episodes: which step runs next and what it needs.
The protocol records a boundary after each completed step,
and runs each step as a ``wait`` or ``replay`` step (see ``nemo_gym.server_runtime._checkpoint.steps``).
Prepare closes episode admission and is ready once every live episode is parked at a boundary or inside a replay step.
A restored boundary is handed to the replacement attempt's ``/run``, which continues from it instead of starting over.
Replacements are refused until the controller resumes after the restore:
a retire of one that already ran would wait for its cleanup, whose calls wait for that resume.
"""

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.server_runtime._checkpoint.control import (
    MAX_REPORTED_BLOCKERS,
    PARSED_JSON_CONTEXT,
    CheckpointMode,
    CheckpointParticipant,
    CheckpointRecord,
    CheckpointRequest,
    JsonPayload,
    PrepareReport,
    next_attempt,
)
from nemo_gym.server_runtime._checkpoint.errors import AdmissionClosedError, ControlError
from nemo_gym.server_runtime._checkpoint.steps import Boundary, EpisodeSteps, StepType


if TYPE_CHECKING:
    from nemo_gym.server_runtime.owned_sandboxes import OwnedSandboxes


class EpisodeRecord(CheckpointRecord):
    """One episode at its latest boundary."""

    task_digest: str
    # ``None`` for an episode that had not recorded a boundary yet: it starts over from its input.
    boundary: JsonPayload
    # Seconds of the episode's time budget spent when the checkpoint exported it, not counting time parked for
    # checkpoints.
    # Sampled when the checkpoint exports the episode, so a step in flight, such as an agent activation, counts in full.
    # The replacement attempt is charged it when it begins, and has only the rest.
    elapsed_s: float = 0.0
    sandbox_snapshot: JsonPayload = None

    def to_json_record(self) -> dict[str, Any]:
        record = super().to_json_record()
        # Left out when nothing was spent, so a Gym from before the field existed still restores the record.
        if not self.elapsed_s:
            del record["elapsed_s"]
        if self.sandbox_snapshot is None:
            del record["sandbox_snapshot"]
        return record


def task_digest(task: Any) -> str:
    return hashlib.sha256(json.dumps(task, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class EnvironmentParticipant(CheckpointParticipant):
    kind = "environment"
    record_model = EpisodeRecord

    def __init__(
        self,
        *,
        mode: CheckpointMode,
        sandbox_owner: Callable[[], "OwnedSandboxes"] | None = None,
        legacy_workspace_owner: str | None = None,
    ) -> None:
        super().__init__()
        # The environment server's checkpoint_mode; it decides whether episodes record boundaries or restart.
        self.mode = mode
        self._sandbox_owner = sandbox_owner
        self.keeps_external_state = sandbox_owner is not None
        self._legacy_workspace_owner = legacy_workspace_owner
        self._sandbox_keys: dict[str, str] = {}
        self.steps = EpisodeSteps(self.notify)
        self._task_digests: dict[str, str] = {}
        self._restored: dict[str, EpisodeRecord] = {}
        # Set by a restore and cleared by the resume after it.
        self._awaiting_resume = False

    def read_restore_records(
        self, directory: Path, *, instance: str, scope: set[str]
    ) -> tuple[dict[str, Any], list[CheckpointRecord], int]:
        """Adopt task snapshots from the same authenticated checkpoint when upgrading a borrowed SWE workspace."""
        manifest, records, size = super().read_restore_records(directory, instance=instance, scope=scope)
        if self._legacy_workspace_owner is None:
            return manifest, records, size
        pending: dict[tuple[str, str], EpisodeRecord] = {}
        for record in records:
            if (
                not isinstance(record, EpisodeRecord)
                or record.sandbox_snapshot is not None
                or not isinstance(record.boundary, dict)
            ):
                continue
            handles = record.boundary.get("handles") or {}
            if handles.get("borrowed_sandbox") and record.boundary.get("next") in {
                "invoke_agent",
                "close_agent",
                "verify",
            }:
                pending[(record.episode_id.capture_key, handles["resources_session_id"])] = record
        if not pending:
            return manifest, records, size

        from nemo_gym.server_runtime._checkpoint.resources import ResourcesSessionRecord
        from nemo_gym.server_runtime._checkpoint.store import read_participant_state
        from nemo_gym.server_runtime.attempt_sandbox import AttemptSandbox, SandboxGroupSpec
        from nemo_gym.server_runtime.owned_sandboxes import SandboxCheckpointState

        def select(raw: dict[str, Any]) -> ResourcesSessionRecord | None:
            if raw.get("session_id") not in session_ids:
                return None
            saved = ResourcesSessionRecord.model_validate(raw)
            return saved if (saved.episode_id.capture_key, saved.session_id) in pending else None

        session_ids = {key[1] for key in pending}
        origin, saved_sessions, extra_size = read_participant_state(
            directory,
            kind="resources",
            instance=self._legacy_workspace_owner,
            select=select,
        )
        if origin["checkpoint_id"] != manifest["checkpoint_id"]:
            raise ValueError("The resource and environment workspace records belong to different checkpoints")
        for saved in saved_sessions:
            key = (saved.episode_id.capture_key, saved.session_id)
            if key not in pending:
                raise ValueError("Duplicate resource session in the workspace checkpoint")
            record = pending.pop(key)
            if saved.episode_id != record.episode_id:
                raise ValueError("The resource workspace belongs to a different episode attempt")
            state = saved.state
            if not isinstance(state, dict) or state.get("version", 1) != 1:
                raise ValueError("Unsupported legacy task workspace checkpoint")
            handles = record.boundary["handles"]
            snapshot = (state.get("sandboxes") or {}).get("task")
            if snapshot is None:
                if record.boundary["next"] != "verify" or not state.get("capture_ready"):
                    raise ValueError(
                        "The legacy workspace checkpoint has neither a resumable workspace nor a captured patch"
                    )
            else:
                parsed = SandboxCheckpointState.model_validate(snapshot)
                workdir = state["workdir"]
                if not isinstance(workdir, str) or not workdir.startswith("/"):
                    raise ValueError("The saved task workspace requires an absolute working directory")
                group = SandboxGroupSpec(prepare=True, use_image_workdir=True, rebind_on_restore=True)
                attempt = AttemptSandbox(
                    key=f"attempt/{handles['agent_session_id']}",
                    group=group,
                    verifier_mode="shared",
                    image=parsed.spec.get("image"),
                    workdir=workdir,
                )
                handles["attempt_sandbox"] = attempt.model_dump(mode="json")
                record.sandbox_snapshot = snapshot
            handles["borrowed_sandbox"] = False
        if pending:
            raise ValueError("Missing resources session for a legacy workspace in the requested checkpoint")
        return manifest, records, size + extra_size

    @staticmethod
    def claim_key(record: CheckpointRecord) -> Optional[str]:
        return next_attempt(record.episode_id).capture_key

    @asynccontextmanager
    async def _claim(self, episode_id: EpisodeId) -> AsyncIterator[bool]:
        self.retired.check(episode_id)
        key = episode_id.capture_key
        lease = self.claim_restored(key) if self.claim_restored is not None else nullcontext(None)
        async with lease as payload:
            if payload is not None:
                self._restored[key] = EpisodeRecord.model_validate(payload, context=PARSED_JSON_CONTEXT)
            try:
                yield payload is not None
            except BaseException:
                if payload is not None:
                    self._restored.pop(key, None)
                raise

    async def claim(self, episode_id: EpisodeId) -> None:
        """Install a restored record here. Data-plane admission holds the lease through workspace recovery."""
        async with self._claim(episode_id):
            pass

    async def admit(
        self,
        episode_id: EpisodeId,
        task: Any,
        deadline: asyncio.Timeout | None,
        *,
        restart: bool,
        workspace_key: Callable[[object], str],
    ) -> None:
        """Admit an episode and recover its workspace before acknowledging the restored record."""
        key = episode_id.capture_key
        async with self._claim(episode_id) as coordinated:
            saved = self._restored.get(key)
            self.begin(episode_id, task, deadline, restart=restart)
            if saved is None or saved.sandbox_snapshot is None:
                return
            try:
                if self._sandbox_owner is None:
                    raise ControlError("The saved workspace requires its checkpoint-enabled Environment Server")
                sandbox_key = workspace_key(saved.boundary)
                # OwnedSandboxes.restore rolls back partial forks. No downstream session is closed
                # when provisioning fails, so a later request can retry the exact saved boundary.
                await self._sandbox_owner().restore({sandbox_key: saved.sandbox_snapshot})
                self.track_sandbox(episode_id, sandbox_key)
            except BaseException:
                if not coordinated:
                    self._restored[key] = saved
                await self.end(episode_id)
                raise

    def begin(
        self, episode_id: EpisodeId, task: Any, deadline: Optional[asyncio.Timeout], *, restart: bool = False
    ) -> None:
        """Register a starting episode, attaching its restored boundary if it continues one.

        An episode that continues one is charged the time budget the attempt it continues had spent.
        A ``restart`` episode is never exported: it starts over from its input after a crash.
        """
        self.retired.check(episode_id)
        key = episode_id.capture_key
        digest = task_digest(task)
        restored = self._restored.get(key)
        # A checkpoint that is open admits only replacements of restored episodes,
        # and not before the resume that follows their restore.
        # The restored record stays until a replacement actually starts.
        if self.steps.closed and (restored is None or self._awaiting_resume):
            raise AdmissionClosedError("episode admission is closed for a checkpoint")
        if restored is not None and restored.task_digest != digest:
            raise ControlError(f"episode {key} continues a checkpoint recorded for a different task")
        boundary = restored.boundary if restored is not None else None
        try:
            self.steps.begin(key, continuation=boundary, deadline=deadline, restart=restart)
        except ValueError as error:
            raise ControlError(str(error)) from error
        if restored is not None:
            self.steps.charge(key, restored.elapsed_s)
        self._restored.pop(key, None)
        self._task_digests[key] = digest

    def finishing(self, episode_id: EpisodeId) -> None:
        """Call before the episode's final cleanup, so a retire cannot interrupt it."""
        self.steps.finishing(episode_id.capture_key)

    async def end(self, episode_id: EpisodeId) -> None:
        self._task_digests.pop(episode_id.capture_key, None)
        self._sandbox_keys.pop(episode_id.capture_key, None)
        await self.steps.end(episode_id.capture_key)

    async def mark_restart(self, episode_id: EpisodeId) -> None:
        """A server this episode uses cannot capture its part, so the episode starts over after a crash."""
        await self.steps.mark_restart(episode_id.capture_key)

    def continuation(self, episode_id: EpisodeId) -> Optional[Boundary]:
        return self.steps.continuation(episode_id.capture_key)

    async def boundary(self, episode_id: EpisodeId, state: Boundary) -> None:
        await self.steps.boundary(episode_id.capture_key, state)

    @asynccontextmanager
    async def step(self, episode_id: EpisodeId, step_type: StepType) -> AsyncIterator[None]:
        async with self.steps.step(episode_id.capture_key, step_type):
            yield

    async def close_admission(self, request: CheckpointRequest) -> None:
        self.steps.close()

    async def open_admission(self) -> None:
        self._awaiting_resume = False
        self.steps.open()

    def ready(self) -> bool:
        return self.steps.blocker_count() == 0

    def readiness(self) -> PrepareReport:
        count = self.steps.blocker_count()
        return PrepareReport(
            ready=count == 0,
            blockers=self.steps.blockers(MAX_REPORTED_BLOCKERS),
            blocker_count=count,
            counts={"episodes": len(self.steps.keys())},
            restarts=self.steps.restarts(),
        )

    async def retire(self, episode_id: EpisodeId) -> None:
        for key in [key for key in self.steps.keys() if _covers(episode_id, key)]:
            # The digest goes only once the episode has stopped: a retire cut short leaves it tracked.
            await self.steps.retire(key)
            self._task_digests.pop(key, None)
        for key in [key for key in self._restored if _covers(episode_id, key)]:
            del self._restored[key]

    def export_records(self, episode_ids: Optional[list[EpisodeId]]) -> list[CheckpointRecord]:
        # Only episodes within the commit's scope: another participant may report one of these as a restart.
        scope = None if episode_ids is None else {episode_id.capture_key for episode_id in episode_ids}
        # Every exported episode is parked or inside a replay step, whose deadline is suspended while admission is
        # closed, so its elapsed time is the time when the checkpoint exported it.
        live = [
            EpisodeRecord(
                episode_id=EpisodeId.from_capture_key(key),
                task_digest=self._task_digests[key],
                boundary=boundary,
                elapsed_s=self.steps.elapsed(key) or 0.0,
            )
            for key, boundary in self.steps.exported().items()
            if scope is None or key in scope
        ]
        # An unclaimed restored episode still continues from its restored boundary,
        # so a checkpoint taken before its replacement runs carries it forward,
        # while the commit's scope still continues it.
        unclaimed = [
            record.model_copy(update={"episode_id": EpisodeId.from_capture_key(key)})
            for key, record in self._restored.items()
            if scope is None or key in scope
        ]
        return live + unclaimed

    def track_sandbox(self, episode_id: EpisodeId, sandbox_key: str) -> None:
        """Include the attempt's live workspace when exporting its next boundary."""
        self._sandbox_keys[episode_id.capture_key] = sandbox_key

    async def export(self, episode_ids: Optional[list[EpisodeId]], *, checkpoint_id: str) -> list[CheckpointRecord]:
        records = self.export_records(episode_ids)
        live = {
            record.episode_id.capture_key: record
            for record in records
            if record.boundary is not None and record.episode_id.capture_key in self._sandbox_keys
        }
        if live:
            if self._sandbox_owner is None:
                raise ControlError("A tracked sandbox has no checkpoint owner")
            states = await self._sandbox_owner().export(
                [self._sandbox_keys[key] for key in live], checkpoint_id=checkpoint_id
            )
            for key, record in live.items():
                record.sandbox_snapshot = states[self._sandbox_keys[key]]
        await self.retain_unclaimed(
            [record for record in records if record.episode_id.capture_key not in live], checkpoint_id=checkpoint_id
        )
        return records

    async def retain_unclaimed(self, records: list[CheckpointRecord], *, checkpoint_id: str) -> None:
        ids = [
            record.sandbox_snapshot["snapshot_id"]
            for record in records
            if isinstance(record, EpisodeRecord) and record.sandbox_snapshot is not None
        ]
        if ids:
            if self._sandbox_owner is None:
                raise ControlError("The saved workspace needs its configured sandbox owner")
            await self._sandbox_owner().retain_snapshots(checkpoint_id, ids)

    async def release(self, kept: frozenset[str]) -> None:
        if self._sandbox_owner is not None:
            await self._sandbox_owner().delete_snapshots(kept)

    def restore_records(self, records: list[CheckpointRecord]) -> None:
        if self.steps.keys() or self._restored:
            raise ControlError("environment restore requires a process without live episodes")
        self._restored = {next_attempt(record.episode_id).capture_key: record for record in records}
        self._awaiting_resume = True

    async def unclaimed(self) -> list[EpisodeId]:
        return [EpisodeId.from_capture_key(key) for key in self._restored]

    def status_extra(self) -> dict[str, Any]:
        return {"unclaimed": sorted(self._restored)}

    def unclaimed_sessions(self) -> list[str]:
        # A restored episode stays with the coordinator until a replacement claims it, so no copy is left here.
        return []

    async def delete_unclaimed_session(self, identity: str) -> None:
        pass


def _covers(retired: EpisodeId, capture_key: str) -> bool:
    """Whether retiring ``retired`` discards the attempt named by ``capture_key``."""
    other = EpisodeId.from_capture_key(capture_key)
    return other.rollout_id == retired.rollout_id and other.attempt <= retired.attempt
