# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Checkpoint coordination: the order in which Gym's participants are driven.

A training controller (for example NeMo RL's Gym actor) calls these functions instead of
sequencing participants itself.
They hold no state between calls; every call is safe to retry with the same checkpoint ID.

The participant order is a Gym invariant:

- ``prepare`` runs stage by stage: environment servers, then the policy model, then agents, then resources servers.
  Environment servers park their episodes first.
  The policy model then closes admission and cuts in-flight generations, so agents waiting on it reach a boundary.
  Resources servers go last because agents and environments call them until they park.
  Each stage's request names the restarts every earlier stage reported.
  The commit leaves those episodes out, so later stages do not wait for them.
- ``resume`` runs the stages in reverse, so no server reopens before the servers it calls.
- ``commit`` and ``restore`` fan out to every participant at once.
- ``retire`` runs callers before callees: environment servers, then agents,
  then policy model and resources servers together.
  Each refuses the attempts, then stops their work before it replies.
- ``forget`` runs in the same order.
  A retired attempt stays refused everywhere until then:
  a request its caller sent just before the caller's retire can reach a server after that server's retire finished.
- ``release`` fans out to every participant at once, best effort: a participant that fails is named in the reply,
  and the next release catches up.

What the controller still owns:

- Which rollouts to continue.
  A prepare that misses its deadline returns its blockers; the controller calls ``resume`` to abort,
  then retires them and calls ``prepare`` again.
- Rollouts that finish before the checkpoint.
  No episode finishes while Gym is prepared, but a ``/run`` reply can already be on the wire.
  Before it builds the checkpoint's rollout set,
  the controller waits for every outstanding ``/run`` whose episode is neither in the committed
  ``episode_ids`` nor a reported restart.
- Restarts.
  A restart is never in the commit scope and keeps running through the checkpoint,
  so the controller does not wait for it and keeps it in flight.
  After a crash, a restart starts over from its input.
- Publishing.
  ``commit`` writes each participant's state;
  the controller publishes the checkpoint only after every commit succeeded, and then calls ``resume``.
- Forgetting.
  Once a rollout it retired or restored is finished for good, so nothing of any of its attempts can still run,
  the controller calls ``forget`` for it.
  Until then every participant keeps one entry for the rollout.
- Releasing.
  After every checkpoint it publishes, once it has pruned old ones, the controller calls ``release`` with every
  checkpoint it may still restore, so servers delete what other checkpoints kept outside Gym, such as sandbox
  snapshots; and with none once the run is complete for good.

Restore is all-or-nothing: if any participant fails, the replacement attempts are retired everywhere,
which releases the restored state, every participant is resumed,
and the controller restarts those rollouts from their inputs.
"""

import asyncio
import logging
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, Optional, get_args

import orjson

from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.global_config import SERVER_TYPE_KEYS
from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.server_runtime._checkpoint.control import CHECKPOINT_ROUTE_PREFIX, CheckpointMode, next_attempt
from nemo_gym.server_runtime._checkpoint.telemetry import OperationSpan, checkpoint_span
from nemo_gym.server_runtime._checkpoint.telemetry import operation as checkpoint_operation


LOGGER = logging.getLogger(__name__)

ParticipantKind = Literal["environment", "model", "agent", "resources"]
PREPARE_ORDER: tuple[ParticipantKind, ...] = ("environment", "model", "agent", "resources")
# Retire stops callers before the servers they call: environment servers call agents and resources servers,
# agents call the policy model and resources servers.
RETIRE_ORDER: tuple[tuple[ParticipantKind, ...], ...] = (("environment",), ("agent",), ("model", "resources"))
# A server that is down must not stall discovery: connection errors are retried this many times in all,
# and one that accepts a connection but never replies fails discovery after this many seconds.
_DISCOVER_TRIES = 3
_DISCOVER_TIMEOUT_SECONDS = 60.0


class CoordinationError(RuntimeError):
    """One or more participants failed a coordination call."""

    def __init__(self, operation: str, failures: Mapping[str, str]) -> None:
        self.operation = operation
        self.failures = dict(failures)
        detail = "; ".join(f"{server}: {error}" for server, error in sorted(self.failures.items()))
        super().__init__(f"checkpoint {operation} failed on {len(self.failures)} participant(s): {detail}")


@dataclass(frozen=True)
class Participant:
    server_name: str
    kind: ParticipantKind
    # What the server can capture; a ``restart_only`` server's rollouts start over after a crash.
    mode: CheckpointMode
    # Whether the server's checkpoints keep state outside Gym, such as sandbox snapshots, that only ``release``
    # deletes: a controller that never releases leaves it behind.
    keeps_external_state: bool = False


@dataclass(frozen=True)
class Participants:
    """The checkpoint participants of one Gym deployment and how to reach them."""

    client: ServerClient
    auth_token: str
    members: tuple[Participant, ...]

    def of_kind(self, kind: ParticipantKind) -> list[Participant]:
        return [member for member in self.members if member.kind == kind]


@dataclass(frozen=True)
class PrepareResult:
    """Whether every participant is prepared; if not, what each unprepared participant waits for."""

    prepared: bool
    replies: dict[str, dict[str, Any]]

    def blockers(self) -> dict[str, list[str]]:
        return {
            server: reply["report"]["blockers"]
            for server, reply in self.replies.items()
            if reply.get("phase") != "prepared"
        }

    def restarts(self) -> set[EpisodeId]:
        """In-flight episodes some participant cannot capture: a rollout restarts if any of its parts does."""
        return {
            EpisodeId.from_capture_key(key)
            for reply in self.replies.values()
            for key in (reply.get("report") or {}).get("restarts", [])
        }

    def continued(self, episode_ids: Iterable[EpisodeId]) -> list[EpisodeId]:
        """The commit scope: ``episode_ids`` without the restarts, which the controller starts over after a crash."""
        restarts = self.restarts()
        return [episode_id for episode_id in episode_ids if episode_id not in restarts]


async def discover(client: ServerClient, *, auth_token: str) -> Participants:
    """Find every server in the deployment that takes part in checkpoints.

    A server without the control routes, such as an auxiliary model or the legacy agent relay, is not a participant.
    Every other failure is raised: a participant the controller cannot reach would make every later checkpoint unsafe.
    """
    names = [
        name
        for name, entry in client.global_config_dict.items()
        if isinstance(entry, Mapping) and any(server_type in entry for server_type in SERVER_TYPE_KEYS)
    ]
    members: list[Participant] = []
    failures: dict[str, str] = {}

    async def probe(name: str) -> None:
        try:
            async with asyncio.timeout(_DISCOVER_TIMEOUT_SECONDS):
                response = await client.request(
                    server_name=name,
                    url_path=f"{CHECKPOINT_ROUTE_PREFIX}/status",
                    method="GET",
                    headers=_auth(auth_token),
                    _control=True,
                    _max_num_tries=_DISCOVER_TRIES,
                )
                if response.status == 404:
                    return
                status = await _payload(response)
            kind, mode = status["kind"], status.get("mode")
            if kind not in PREPARE_ORDER:
                raise ValueError(f"unknown participant kind {kind!r}")
            if mode not in get_args(CheckpointMode):
                raise ValueError(f"participant reports no checkpoint mode (got {mode!r})")
            members.append(
                Participant(
                    server_name=name,
                    kind=kind,
                    mode=mode,
                    # A server from before the field existed keeps nothing outside Gym.
                    keeps_external_state=bool(status.get("keeps_external_state", False)),
                )
            )
        except TimeoutError:
            failures[name] = f"no status reply within {_DISCOVER_TIMEOUT_SECONDS:g} seconds"
        except Exception as error:
            failures[name] = _describe(error)

    await asyncio.gather(*(probe(name) for name in names))
    if failures:
        raise CoordinationError("discover", failures)
    if not any(member.kind == "model" for member in members):
        raise CoordinationError("discover", {"deployment": "no policy model takes part in checkpoints"})
    members.sort(key=lambda member: (PREPARE_ORDER.index(member.kind), member.server_name))
    return Participants(client=client, auth_token=auth_token, members=tuple(members))


async def prepare(participants: Participants, checkpoint_id: str, *, deadline_ts: float) -> PrepareResult:
    """Prepare every participant in order, stopping at the first stage that is not ready by the deadline."""
    with _coordinating("prepare", checkpoint_id, participants) as span:
        replies: dict[str, dict[str, Any]] = {}
        restarts: set[str] = set()
        for kind in PREPARE_ORDER:
            body: dict[str, Any] = {"checkpoint_id": checkpoint_id, "deadline_ts": deadline_ts}
            if restarts:
                # The commit leaves out every restart an earlier stage reported,
                # so this stage does not wait for those episodes either.
                body["restarts"] = sorted(restarts)
            members = participants.of_kind(kind)
            with checkpoint_span(f"gym.checkpoint.coordinate.prepare.{kind}") as stage_span:
                stage_span.set(participants=len(members))
                stage = await _fan_out(participants, members, "prepare", body, deadline_ts)
            replies.update(stage)
            if any(reply["phase"] != "prepared" for reply in stage.values()):
                span.set(prepared=False, stopped_at=kind)
                return PrepareResult(prepared=False, replies=replies)
            restarts.update(key for reply in stage.values() for key in (reply.get("report") or {}).get("restarts", []))
        span.set(prepared=True)
        return PrepareResult(prepared=True, replies=replies)


async def renew(participants: Participants, checkpoint_id: str, *, deadline_ts: float) -> None:
    """Extend every participant's lease to ``deadline_ts`` plus its grace period.

    Call it when publishing a checkpoint takes longer than the lease of the last control call.
    """
    body = {"checkpoint_id": checkpoint_id, "deadline_ts": deadline_ts}
    with _coordinating("renew", checkpoint_id, participants):
        await _fan_out(participants, participants.members, "renew", body, deadline_ts)


async def retire(
    participants: Participants, checkpoint_id: str, episode_ids: Iterable[EpisodeId], *, deadline_ts: float
) -> None:
    """Stop these attempts everywhere and release their state; their rollouts restart from input.

    Refused while a checkpoint is open: resume first.
    """
    body = {
        "checkpoint_id": checkpoint_id,
        "deadline_ts": deadline_ts,
        "episode_ids": [episode_id.model_dump(mode="json") for episode_id in episode_ids],
    }
    if body["episode_ids"]:
        with _coordinating("retire", checkpoint_id, participants) as span:
            span.set(episodes=len(body["episode_ids"]))
            # Callers before callees: once a server stops the attempts, nothing upstream can still call it for them.
            await _in_retire_order(participants, "retire", body, deadline_ts)


async def forget(
    participants: Participants, checkpoint_id: str, rollout_ids: Iterable[str], *, deadline_ts: float
) -> None:
    """Stop refusing the retired attempts of these rollouts everywhere.

    Call it once a rollout is finished for good: nothing of any of its attempts can still run,
    and the controller will not dispatch it again.
    Refused while a checkpoint is open: resume first.
    """
    body = {"checkpoint_id": checkpoint_id, "deadline_ts": deadline_ts, "rollout_ids": sorted(set(rollout_ids))}
    if body["rollout_ids"]:
        with _coordinating("forget", checkpoint_id, participants) as span:
            span.set(rollouts=len(body["rollout_ids"]))
            await _in_retire_order(participants, "forget", body, deadline_ts)


async def release(
    participants: Participants, checkpoint_id: str, kept: Iterable[str], *, deadline_ts: float
) -> dict[str, str]:
    """Tell every participant which checkpoints the controller may still restore, so each deletes external state,
    such as sandbox snapshots, that only other checkpoints referred to.

    Call it after publishing a checkpoint and pruning old ones, with ``kept`` every checkpoint the controller
    could restore, the one just published included.
    The list must be complete: a checkpoint it leaves out can no longer be restored.
    Pass an empty list only once the run is complete for good.
    ``checkpoint_id`` names the latest checkpoint the controller resumed, published or aborted: the one just
    published after a publication, and whichever came last for the release that ends the run.
    Refused while a checkpoint is open: resume first.
    A participant refuses a release as stale once it committed or restored a checkpoint after the one named,
    or, having restored one, when it never resumed the one named.

    Best effort: every participant is asked, and the failures are returned by server name instead of raised.
    What a failed release left behind is still recorded, and the next release deletes it.
    """
    body = {"checkpoint_id": checkpoint_id, "deadline_ts": deadline_ts, "kept": sorted(set(kept))}
    with _coordinating("release", checkpoint_id, participants) as span:
        span.set(kept=len(body["kept"]))
        try:
            await _fan_out(participants, participants.members, "release", body, deadline_ts)
        except CoordinationError as error:
            LOGGER.warning("checkpoint %s: %s", checkpoint_id, error)
            span.set(failures=len(error.failures))
            return error.failures
        return {}


async def _in_retire_order(
    participants: Participants, operation: str, body: dict[str, Any], deadline_ts: float
) -> None:
    for kinds in RETIRE_ORDER:
        members = [member for member in participants.members if member.kind in kinds]
        if members:
            await _fan_out(participants, members, operation, body, deadline_ts)


async def commit(
    participants: Participants,
    checkpoint_id: str,
    checkpoint_dir: str,
    episode_ids: Iterable[EpisodeId],
    *,
    deadline_ts: float,
) -> dict[str, dict[str, Any]]:
    """Write every participant's state for the episodes the controller will continue.

    ``episode_ids`` must name every episode the controller continues: each episode in flight,
    and each episode restored earlier whose replacement has not started yet, named by that replacement attempt.
    Restored state of an episode the scope leaves out is retired after the write.
    """
    body = {
        "checkpoint_id": checkpoint_id,
        "deadline_ts": deadline_ts,
        "checkpoint_dir": checkpoint_dir,
        "episode_ids": [episode_id.model_dump(mode="json") for episode_id in episode_ids],
    }
    with _coordinating("commit", checkpoint_id, participants) as span:
        span.set(episodes=len(body["episode_ids"]))
        return await _fan_out(participants, participants.members, "commit", body, deadline_ts)


async def restore(
    participants: Participants,
    checkpoint_id: str,
    checkpoint_dir: str,
    episode_ids: Iterable[EpisodeId],
    *,
    deadline_ts: float,
) -> dict[str, dict[str, Any]]:
    """Install the checkpointed state of these episodes in every participant, or in none.

    Each restored episode continues as its next attempt.
    Every participant refuses the attempts the restore replaces, whether or not it succeeds,
    until the controller forgets their rollouts.
    If any participant fails, the next attempts are retired everywhere and the error is raised;
    the controller then restarts those rollouts from their inputs as later attempts.
    """
    episode_ids = list(episode_ids)
    body = {
        "checkpoint_id": checkpoint_id,
        "deadline_ts": deadline_ts,
        "checkpoint_dir": checkpoint_dir,
        "episode_ids": [episode_id.model_dump(mode="json") for episode_id in episode_ids],
    }
    try:
        with _coordinating("restore", checkpoint_id, participants) as span:
            span.set(episodes=len(episode_ids))
            return await _fan_out(participants, participants.members, "restore", body, deadline_ts)
    except CoordinationError:
        LOGGER.warning("checkpoint %s restore failed; retiring the restored state everywhere", checkpoint_id)
        cleanup_deadline = max(deadline_ts, time.time() + 30)
        try:
            # Retiring the replacement attempts releases their restored state,
            # so nothing can continue from a partial restore.
            await retire(
                participants, checkpoint_id, [next_attempt(e) for e in episode_ids], deadline_ts=cleanup_deadline
            )
        except CoordinationError:
            # The restore error is the one the controller must see; resume still runs.
            LOGGER.exception("checkpoint %s: retiring the restored state failed", checkpoint_id)
        finally:
            try:
                await resume(participants, checkpoint_id, deadline_ts=cleanup_deadline)
            except CoordinationError:
                LOGGER.exception("checkpoint %s: resuming after a failed restore failed", checkpoint_id)
        raise


async def resume(participants: Participants, checkpoint_id: str, *, deadline_ts: float) -> None:
    """Reopen every participant in reverse order. This also aborts a checkpoint that was not published."""
    body = {"checkpoint_id": checkpoint_id, "deadline_ts": deadline_ts}
    failures: dict[str, str] = {}
    with _coordinating("resume", checkpoint_id, participants):
        await _resume_in_order(participants, body, deadline_ts, failures)
        # Raised inside the operation, so a resume that left a participant closed is recorded as an error.
        if failures:
            raise CoordinationError("resume", failures)


async def _resume_in_order(
    participants: Participants, body: dict[str, Any], deadline_ts: float, failures: dict[str, str]
) -> None:
    for kind in reversed(PREPARE_ORDER):
        try:
            await _fan_out(participants, participants.of_kind(kind), "resume", body, deadline_ts)
        except CoordinationError as error:
            # Keep reopening the other stages;
            # a participant that cannot be reached resumes on its own when its lease expires.
            failures.update(error.failures)


@contextmanager
def _coordinating(operation_name: str, checkpoint_id: str, participants: Participants) -> Iterator[OperationSpan]:
    with checkpoint_operation(
        f"coordinate.{operation_name}", kind="controller", instance="coordination", checkpoint_id=checkpoint_id
    ) as span:
        span.set(participants=len(participants.members))
        yield span


async def _fan_out(
    participants: Participants,
    members: list[Participant] | tuple[Participant, ...],
    operation: str,
    body: dict[str, Any],
    deadline_ts: float,
) -> dict[str, dict[str, Any]]:
    replies: dict[str, dict[str, Any]] = {}
    failures: dict[str, str] = {}
    # Encoded once for every participant: a commit or restore scope of many episodes is megabytes of JSON.
    data = orjson.dumps(body)

    async def call(member: Participant) -> None:
        try:
            replies[member.server_name] = await _post(participants, member, operation, data, deadline_ts)
        except Exception as error:
            failures[member.server_name] = _describe(error)

    await asyncio.gather(*(call(member) for member in members))
    if failures:
        raise CoordinationError(operation, failures)
    return replies


async def _post(
    participants: Participants, member: Participant, operation: str, data: bytes, deadline_ts: float
) -> dict[str, Any]:
    # The participant bounds its own work by deadline_ts; the extra seconds cover the reply in flight.
    async with asyncio.timeout(max(deadline_ts - time.time(), 0) + 5):
        response = await participants.client.request(
            server_name=member.server_name,
            url_path=f"{CHECKPOINT_ROUTE_PREFIX}/{operation}",
            method="POST",
            data=data,
            headers={**_auth(participants.auth_token), "Content-Type": "application/json"},
            _control=True,
        )
        return await _payload(response)


async def _payload(response: Any) -> dict[str, Any]:
    content = await response.read()
    if response.status != 200:
        raise _ParticipantError(response.status, content)
    return orjson.loads(content)


class _ParticipantError(Exception):
    def __init__(self, status: int, content: bytes) -> None:
        try:
            error = orjson.loads(content).get("error") or {}
        except (orjson.JSONDecodeError, AttributeError):
            error = {}
        self.code: Optional[str] = error.get("code") if isinstance(error, dict) else None
        detail = error.get("detail") if isinstance(error, dict) else None
        super().__init__(f"HTTP {status} {self.code or ''} {detail or content[:200]!r}".strip())


def _describe(error: BaseException) -> str:
    return str(error) or type(error).__name__


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}
