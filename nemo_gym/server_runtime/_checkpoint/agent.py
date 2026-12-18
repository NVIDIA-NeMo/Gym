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
"""Agent server participant: park turn loops at boundaries and export agent sessions.

One participant serves both ways an episode can reach an agent:

- Through an environment server, the agent owns a session named by ``agent_session_id``.
  The environment server owns the protocol position and invokes one activation at a time.
- Through a legacy ``/run``, the agent owns the whole episode: it is both the episode protocol (seed,
  turn loop, verify) and the turn loop.
  The participant keys that episode by its logical rollout ID so a replacement attempt finds the restored state,
  and tracks its steps with the same ``EpisodeSteps`` an environment server uses.

Either way the agent keeps its own session state and exposes it through ``AgentSessionHooks``.
The participant tracks which session is inside an activation and the activation's latest boundary.
An activation reports a boundary before each model call and after each tool round.
A session is ``at_boundary`` while parked there or while waiting on a policy call made right after it:
the policy model server holds that call's response during a checkpoint, so the loop cannot move past the boundary.
A reply the model server delivered before its own prepare can still reach the agent while a checkpoint is open.
The session then holds that reply and stays parked at the boundary before the call until resume,
so a session that prepare counted at its boundary never leaves it.
Prepare is ready once no activation is between boundaries.
A rollout's first seed in progress when admission closes does not count either: it is a restart of that checkpoint.
An activation of an episode that an earlier prepare stage reported as a restart does not count:
the commit leaves that episode out, so its session is not exported and prepare does not wait for it.
It still parks at its next boundary until resume.

A boundary is a snapshot function, not a snapshot.
It runs only when a checkpoint exports the session,
so a rollout that is never checkpointed pays nothing for its boundaries.

A harness that runs outside the agent's event loop, such as a CLI in a sandbox, has no boundary of its own
before each model call.
Its activation waits for ``Activation.wait_park_requested()`` beside the harness instead,
pauses the harness when a checkpoint asks, and then parks with ``Activation.boundary()``.
An activation waiting for the agent's own concurrency limit takes its slot with ``Activation.slot()``,
or wraps another wait for one in ``Activation.queued()``,
so a checkpoint counts it as parked instead of waiting for a slot that parked activations hold.
An activation of a restart parks only at its boundaries: a slot or a policy reply it gets while a checkpoint is open
is used at once.
"""

import asyncio
import json
from collections import Counter, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Protocol

from pydantic import JsonValue

from nemo_gym.core.episode_context import maybe_rollout_id_from_run_body
from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.server_runtime._checkpoint.control import (
    PARSED_JSON_CONTEXT,
    CheckpointParticipant,
    CheckpointRecord,
    CheckpointRequest,
    JsonPayload,
    PrepareReport,
    next_attempt,
    require_checkpoint_id_keyword,
)
from nemo_gym.server_runtime._checkpoint.errors import (
    AdmissionClosedError,
    ControlError,
    RolloutIdRequiredError,
    StaleAttemptError,
)
from nemo_gym.server_runtime._checkpoint.steps import Boundary, EpisodeSteps, StepType
from nemo_gym.server_runtime.request_handling.rollout_context import RolloutContextMiddleware
from nemo_gym.utils.deadlines import monotonic_timeout


BoundarySnapshot = Callable[[], dict[str, JsonValue]]


class AgentSessionRecord(CheckpointRecord):
    """One agent session at a committed boundary."""

    session_key: str
    session: JsonPayload
    boundary: Optional[JsonPayload] = None
    # An agent's own /run episode boundary (which protocol step is next); None for agent sessions.
    episode: Optional[JsonPayload] = None


class ActivationOutOfOrderError(ControlError):
    """An activation index that is neither the session's last completed activation nor the next one."""

    code = "checkpoint_activation_out_of_order"


class LegacyRun:
    """Handle for one legacy ``/run`` episode: its restored boundary, and its steps."""

    def __init__(self, steps: EpisodeSteps, key: str) -> None:
        self._steps = steps
        self._key = key
        self.continuation = steps.continuation(key)

    @property
    def key(self) -> str:
        """The episode's session key."""
        return self._key

    async def boundary(self, state: Boundary) -> None:
        await self._steps.boundary(self._key, state)

    def step(self, step_type: StepType) -> AbstractAsyncContextManager[None]:
        return self._steps.step(self._key, step_type)

    async def mark_restart(self) -> None:
        """A server this episode uses cannot capture its part, such as a restart-only resources server:
        the episode never holds up a checkpoint, is never exported, and starts over from its input after a crash."""
        await self._steps.mark_restart(self._key)


@dataclass(frozen=True)
class RestoredAgentSession:
    session_key: str
    episode_id: EpisodeId
    session: dict[str, JsonValue]


class AgentSessionHooks(Protocol):
    """Agent-owned session state, exported and restored by the participant.

    The hooks are asynchronous and exporting takes every session at once,
    so an agent whose session state lives outside the process, such as a sandbox it runs tools or a harness in,
    can checkpoint all of it concurrently.
    Export runs at commit, while every session is parked at a boundary: no tool call is using the sandbox.
    Return what a restore needs to rebuild the sandbox as of the checkpoint,
    not a descriptor of the live sandbox, which keeps changing afterwards.
    A restore runs in a fresh process after a crash and rebuilds every session or raises;
    the crashed process's sandboxes are still running and can be stopped there.
    Retire stops a discarded attempt's sandbox.
    Export receives the ID of the checkpoint being written; ``delete_external_state``, which is optional,
    receives every checkpoint the controller may still restore and deletes what the export of any other
    checkpoint kept outside Gym, such as snapshots.
    """

    async def export_agent_sessions(
        self, session_keys: list[str], *, checkpoint_id: str
    ) -> dict[str, dict[str, JsonValue]]:
        """Return the state of every session in ``session_keys``."""

    async def restore_agent_sessions(self, sessions: list[RestoredAgentSession]) -> None:
        """Validate every session, then install all of them; never install a partial set."""

    async def retire_agent_session(self, session_key: str) -> None: ...

    async def delete_external_state(self, kept: frozenset[str]) -> None:
        """Delete what exports of checkpoints outside ``kept`` kept outside Gym. Optional."""


@dataclass
class _Session:
    key: str
    episode_id: EpisodeId
    state: Literal["idle", "running", "at_boundary"] = "idle"
    park_requested: bool = False
    # Set while a checkpoint asks this session's activation to park, and when the session is retired or closed,
    # so an activation that waits for it beside a harness wakes either way.
    park_event: asyncio.Event = field(default_factory=asyncio.Event)
    boundary: Optional[BoundarySnapshot] = None
    continuation: Optional[dict[str, JsonValue]] = None
    task: Optional[asyncio.Task] = None
    resume: asyncio.Event = field(default_factory=asyncio.Event)
    # Installed by a restore and not activated since: a commit that no longer continues its episode retires it.
    unclaimed: bool = False
    # Set by retire, which keeps the session tracked until its activation has stopped.
    retired: bool = False
    # Set by close, which keeps the session tracked until its activation has stopped.
    closing: bool = False
    # The running activation's index, if its caller sent one, and an event set once that activation has ended.
    activation_index: Optional[int] = None
    activation_done: Optional[asyncio.Event] = None


class Activation:
    """Handle for one running activation of a session."""

    def __init__(self, participant: "AgentSessionParticipant", session: _Session) -> None:
        self._participant = participant
        self._session = session
        self.continuation, session.continuation = session.continuation, None
        if self.continuation is not None:
            # The restored boundary stays the session's latest until the activation records its own,
            # so a checkpoint taken while it waits for a slot or a policy reply before its first boundary exports it.
            session.boundary = lambda continuation=self.continuation: continuation
        session.unclaimed = False

    async def boundary(self, snapshot: BoundarySnapshot) -> None:
        """Record a complete loop step and park here if a checkpoint asked for it.

        ``snapshot`` must return the loop state as of this call,
        even if it runs later while the loop waits on the next policy call.
        """
        await self._participant.at_boundary(self._session, snapshot)

    @property
    def park_requested(self) -> bool:
        """Whether a checkpoint asks this activation to park; never for an episode that restarts."""
        return self._session.park_requested and not self._participant.restarts_session(self._session)

    async def wait_park_requested(self) -> None:
        """Return once a checkpoint asks this activation to park at its next boundary.

        For a harness that runs beside the activation, such as a CLI in a sandbox: race this against the harness,
        pause the harness when it returns, then call ``boundary``.
        An episode that restarts after a crash is never asked to park, so this keeps waiting through checkpoints
        that leave it out.
        Raises ``StaleAttemptError`` once the session is retired or closed.
        """
        session = self._session
        while True:
            await session.park_event.wait()
            self._participant.require_open(session)
            if not self._participant.restarts_session(session):
                return
            # A restart keeps running through the checkpoint: wait for this one to end, then for the next.
            # The resume clears the event; one still set after it belongs to a retire or close, refused above.
            await self._participant.wait_open()

    @asynccontextmanager
    async def queued(self) -> AsyncIterator[None]:
        """Wrap a wait for the agent's own concurrency limit: the session counts as at its latest boundary.

        A checkpoint does not wait for a slot that parked activations hold.
        A slot granted while a checkpoint is open is held here, parked, until resume,
        unless the episode restarts after a crash.
        A wait that takes a slot must give it back if this raises, such as on a retire during that park:
        ``slot`` does both.
        """
        async with self._participant.queued(self._session):
            yield

    @asynccontextmanager
    async def slot(self, semaphore: asyncio.Semaphore, *, deadline: Optional[float] = None) -> AsyncIterator[None]:
        """Take one of the agent's concurrency slots for the body, waiting as ``queued`` does, and always release it.

        The slot is released however the body or the wait ends, including a retire or close while the activation
        is parked after taking it.
        ``deadline``, a ``time.monotonic()`` time, bounds the wait for the slot: past it, ``TimeoutError`` is raised.
        """
        acquired = False
        try:
            async with self.queued():
                async with monotonic_timeout(deadline):
                    await semaphore.acquire()
                    acquired = True
            yield
        finally:
            if acquired:
                semaphore.release()

    @asynccontextmanager
    async def awaiting_model(self) -> AsyncIterator[None]:
        """Wrap a policy call made right after a boundary; the session counts as at that boundary.

        A reply that arrives while a checkpoint is open is held here until resume.
        """
        async with self._participant.awaiting_model(self._session):
            yield


class AgentSessionParticipant(CheckpointParticipant):
    kind = "agent"
    mode = "exported"
    record_model = AgentSessionRecord

    def __init__(self, hooks: AgentSessionHooks) -> None:
        super().__init__()
        require_checkpoint_id_keyword(hooks, "export_agent_sessions")
        self.hooks = hooks
        # The hook is optional. A server whose base class defines a default that keeps nothing sets this itself.
        self.keeps_external_state = getattr(hooks, "delete_external_state", None) is not None
        self.accepting = True
        self._sessions: dict[str, _Session] = {}
        self.legacy_episodes = EpisodeSteps(self.notify)
        self._restored_episodes: dict[str, Boundary] = {}
        # Seeds in progress, counted by session key and attempt.
        # A retire waits for the seeds of its attempts, so a seed it refuses releases what it built first.
        self._seeding: dict[str, Counter[EpisodeId]] = {}
        # The first seeds of rollouts in progress when admission closed, by session key, until resume: restarts of
        # that checkpoint. Such a seed has done no agent work worth saving, so prepare does not wait for it and the
        # commit leaves its episode out; after a crash the rollout starts over from its input. No seed starts while
        # admission is closed, so these are all the seeds of the checkpoint, and its restarts do not change before
        # the commit.
        self._first_seed_restarts: dict[str, set[EpisodeId]] = {}
        # The same seeds and the sessions, by rollout, so a retire touches only its own rollout's.
        # An entry leaves with the last seed or session of its rollout.
        self._rollout_seeds: dict[str, Counter[EpisodeId]] = {}
        self._rollout_sessions: dict[str, set[str]] = {}
        self._restart_calls = _RestartCalls(self.notify)
        # Agent sessions whose episode restarts after a crash, such as one in a sandbox the agent owns:
        # never exported and never waited for, like an agent's own /run that restarts.
        self._restart_sessions: set[str] = set()
        self._open = asyncio.Event()
        self._open.set()

    @staticmethod
    def claim_key(record: CheckpointRecord) -> Optional[str]:
        # An agent's own /run episode lives inside its /run; an agent session spans requests.
        return record.session_key if record.episode is not None else None

    @staticmethod
    def record_identity(record: CheckpointRecord) -> Optional[str]:
        # The agent session ID, or an agent's own /run episode's key.
        # Several episodes can share one cookie, such as two /run episodes sent with one cookie jar.
        return record.session_key

    def unclaimed_sessions(self) -> list[str]:
        """Restored sessions no activation or request has used yet, by session key."""
        return sorted(key for key, session in self._sessions.items() if session.unclaimed)

    async def delete_unclaimed_session(self, identity: str) -> None:
        """Release a restored session no request has used, without refusing anything later."""
        session = self._sessions.get(identity)
        if session is None or not session.unclaimed:
            return
        await self.hooks.retire_agent_session(session.key)
        self._remove(session)
        self._restored_episodes.pop(session.key, None)

    # -- sessions and activations ---------------------------------------------------------------

    @asynccontextmanager
    async def seeding(self, session_key: str, episode_id: EpisodeId) -> AsyncIterator[None]:
        """Hold one session seed, from before the agent builds its state until the session is registered.

        The environment server seeds inside a replay step that a checkpoint does not wait for,
        so a seed can meet a checkpoint either way, and the agent's session must match the environment's boundary.
        A seed that arrives while a checkpoint is open waits for resume: the environment's step is still in flight,
        so its boundary precedes the seed, and after a crash it seeds again.
        A rollout's first seed already in progress when admission closes is a restart of that checkpoint: prepare does
        not wait for it, and the commit leaves its episode out, including the session it registers before resume.
        It has done no agent work worth saving; after a crash the rollout starts over from its input.
        A seed of a session that exists, such as one re-binding a restored session, blocks prepare until it ends.
        The same session can be seeded more than once at a time,
        for example by a retried request; each seed is counted.
        A seed whose attempt is retired before its session is registered releases the state it built.
        """
        self.retired.check(episode_id)
        await self.wait_open()
        # A retire may have marked the attempt while this seed waited for resume.
        self.retired.check(episode_id)
        seeds = self._seeding.setdefault(session_key, Counter())
        rollout_seeds = self._rollout_seeds.setdefault(episode_id.rollout_id, Counter())
        seeds[episode_id] += 1
        rollout_seeds[episode_id] += 1
        try:
            yield
        except StaleAttemptError:
            # The retire waits for this seed, so its reply still means that nothing of the attempt is left.
            if self._attempt_retired(episode_id) and session_key not in self._sessions:
                await self.hooks.retire_agent_session(session_key)
            raise
        finally:
            _uncount(self._seeding, session_key, seeds, episode_id)
            _uncount(self._rollout_seeds, episode_id.rollout_id, rollout_seeds, episode_id)
            await self.notify()

    async def wait_open(self) -> None:
        """Return once no checkpoint is open."""
        while not self.accepting:
            await self._open.wait()

    def _attempt_retired(self, episode_id: EpisodeId) -> bool:
        try:
            self.retired.check(episode_id)
        except StaleAttemptError:
            return True
        return False

    def open_session(
        self, session_key: str, episode_id: EpisodeId, *, seed: bool = False, restart: bool = False
    ) -> None:
        """Register a new session, or re-bind a restored one that its replacement attempt re-seeds.

        A ``seed`` inside ``seeding`` is registered even if admission closed after it began.
        A ``restart`` session is never exported and never waited for: its episode starts over after a crash.
        """
        self.retired.check(episode_id)
        existing = self._sessions.get(session_key)
        if existing is not None:
            if existing.episode_id != episode_id:
                raise StaleAttemptError(f"agent session {session_key!r} belongs to {existing.episode_id.capture_key}")
            return
        if not self.accepting and not (seed and session_key in self._seeding):
            raise AdmissionClosedError("agent admission is closed for a checkpoint")
        self._add(_Session(key=session_key, episode_id=episode_id))
        if restart:
            self._restart_sessions.add(session_key)

    def restarts_session(self, session: _Session) -> bool:
        """Whether ``session``'s episode starts over after a crash, so no checkpoint waits for or exports it."""
        return (
            session.key in self._restart_sessions
            or session.key in self._first_seed_restarts
            or session.episode_id.capture_key in self.carried_restarts
            or session.key in self.legacy_episodes.restarts()
        )

    def _restart_keys(self) -> set[str]:
        """The session keys that restart: legacy restarts, restart sessions, and the open checkpoint's seeds."""
        return set(self.legacy_episodes.restarts()) | self._restart_sessions | set(self._first_seed_restarts)

    def require_open(self, session: _Session) -> None:
        """Refuse to continue an activation of a session that was retired or closed."""
        self._require_live(session)
        if session.retired or session.closing:
            raise StaleAttemptError(f"agent session {session.key!r} is closing")

    def has_session(self, session_key: str) -> bool:
        return session_key in self._sessions

    def restored_episode(self, session_key: str) -> Optional[EpisodeId]:
        """The attempt a restored session continues, while no activation or request has used it; else ``None``.

        The replacement attempt's seed of such a session re-binds it to that attempt's sandbox and grants.
        """
        session = self._sessions.get(session_key)
        return session.episode_id if session is not None and session.unclaimed and not session.retired else None

    def _add(self, session: _Session) -> None:
        self._sessions[session.key] = session
        self._rollout_sessions.setdefault(session.episode_id.rollout_id, set()).add(session.key)

    def _remove(self, session: _Session) -> None:
        """Forget ``session``, unless another session has taken its key since."""
        if self._sessions.get(session.key) is not session:
            return
        del self._sessions[session.key]
        self._restart_sessions.discard(session.key)
        keys = self._rollout_sessions[session.episode_id.rollout_id]
        keys.discard(session.key)
        if not keys:
            del self._rollout_sessions[session.episode_id.rollout_id]

    async def close_session(self, session_key: str) -> bool:
        """Stop an activation still running for a closed session, then forget the session.

        The environment server closes a session when its episode ends,
        including when it gave up waiting on the activation;
        nothing would use the activation's further model and tool calls.
        The session stays tracked, and holds up prepare, until its activation has stopped.
        A retire may take the session over meanwhile.
        The retire then releases the session's state, so this returns ``False`` and the close must not release it too.
        """
        session = self._sessions.get(session_key)
        if session is None:
            return True
        session.closing = True
        # An activation waiting beside its harness for a park request wakes and stops.
        session.park_event.set()
        task = session.task
        if task is not None and task is not asyncio.current_task():
            # Cancel once: a retire, possibly cut short by its deadline, may have cancelled it already,
            # and a second cancellation would interrupt its cleanup.
            if not session.retired and not task.cancelling():
                task.cancel()
            await asyncio.wait([task])
        if session.retired:
            return False
        self._remove(session)
        return True

    @asynccontextmanager
    async def legacy_run(self, session_key: str, episode_id: EpisodeId) -> AsyncIterator[LegacyRun]:
        """Hold one legacy ``/run`` episode and its turn-loop session."""
        await self._claim(session_key, episode_id)
        session = self._sessions[session_key]
        # This /run claims a restored episode whatever step it continues at, so a commit no longer retires it.
        session.unclaimed = False
        self.legacy_episodes.begin(session_key, continuation=self._restored_episodes.pop(session_key, None))
        try:
            yield LegacyRun(self.legacy_episodes, session_key)
        finally:
            self._remove(session)
            await self.legacy_episodes.end(session_key)

    async def _claim(self, session_key: str, episode_id: EpisodeId) -> None:
        """Open the ``/run`` episode's session, taking its restored state from the coordinator if there is any.

        A failure to install or to open the restored session leaves nothing of it in this participant.
        The agent's installed copy is released by the claim's teardown, which the claim retries until it succeeds.
        Only then does the record go back to the coordinator, to be claimed again,
        so no later checkpoint can find a copy here and another one elsewhere.
        """
        if self.claim_restored is None or session_key in self._sessions:
            self.open_session(session_key, episode_id)
            return
        self.retired.check(episode_id)
        installed = False

        async def tear_down() -> None:
            if installed:
                await self.hooks.retire_agent_session(session_key)

        async with self.claim_restored(session_key, teardown=tear_down) as claimed:
            if claimed is None:
                self.open_session(session_key, episode_id)
                return
            # Read back from storage and parsed from the coordinator's reply: its payloads are JSON.
            record = AgentSessionRecord.model_validate(claimed, context=PARSED_JSON_CONTEXT)
            restored = RestoredAgentSession(
                session_key=session_key, episode_id=next_attempt(record.episode_id), session=record.session
            )
            # Registered before the agent's hook runs; until the claim is settled, prepare waits for it.
            session = _Session(key=session_key, episode_id=restored.episode_id, continuation=record.boundary)
            self._add(session)
            self._restored_episodes[session_key] = record.episode
            try:
                await self.hooks.restore_agent_sessions([restored])
                installed = True
                # Refuses an attempt other than the one the record continues, which leaves the record for that one.
                self.open_session(session_key, episode_id)
            except BaseException:
                # Nothing here awaits, so this happens even if the request is cancelled;
                # the agent's copy goes in the claim's teardown.
                self._remove(session)
                self._restored_episodes.pop(session_key, None)
                raise

    def check_session(self, session_key: str, episode_id: EpisodeId) -> None:
        """Refuse a request of ``episode_id`` for a session that is not open or belongs to another attempt.

        After a restore, a harness of the replaced attempt may still call with the restored session's cookie;
        the attempt its rollout path names is refused before it gets a reply or starts an activation.
        ``episode_id`` must come from the request's rollout path, never from the session:
        a restore rewrites the session's episode to the replacement attempt, so that episode always passes.
        """
        self._session_for(session_key, episode_id)

    def _session_for(self, session_key: str, episode_id: EpisodeId) -> _Session:
        self.retired.check(episode_id)
        session = self._sessions.get(session_key)
        if session is None:
            raise ControlError(f"agent session {session_key!r} is not open")
        if session.episode_id != episode_id:
            raise StaleAttemptError(f"agent session {session_key!r} belongs to {session.episode_id.capture_key}")
        return session

    def answered_from_saved_reply(self, session_key: str, episode_id: EpisodeId) -> None:
        """Check a re-sent activation answered with its saved reply, and claim a restored session for it.

        The reply continues the live episode as an activation would,
        so a later commit that leaves the episode out no longer releases the session.
        """
        self._session_for(session_key, episode_id).unclaimed = False

    async def wait_activation(self, session_key: str, index: int) -> bool:
        """Wait until the session's running activation ends, if it has ``index``; return whether it had.

        A caller that sends an activation again while the first request still runs or unwinds,
        for example after a dropped connection, then gets that activation's reply instead of a conflict.
        The wait lasts no longer than the request that waits.
        """
        session = self._sessions.get(session_key)
        if session is None or session.state == "idle" or session.activation_index != index:
            return False
        await session.activation_done.wait()
        return True

    @asynccontextmanager
    async def activation(
        self, session_key: str, episode_id: EpisodeId, *, index: Optional[int] = None
    ) -> AsyncIterator[Activation]:
        session = self._session_for(session_key, episode_id)
        if session.state != "idle":
            raise ControlError(f"agent session {session_key!r} already has an active activation")
        # An activation may start while a checkpoint is preparing: the caller invoked it before admission closed,
        # so it parks at its first boundary.
        session.state = "running"
        session.park_requested = not self.accepting
        if session.park_requested:
            session.park_event.set()
        else:
            session.park_event.clear()
        session.task = asyncio.current_task()
        session.activation_index = index
        done = session.activation_done = asyncio.Event()
        try:
            yield Activation(self, session)
        finally:
            if self._live(session):
                session.state = "idle"
                session.boundary = None
                session.task = None
                session.activation_index = None
                if session.closing and not session.retired:
                    # A close cut short leaves the session to its activation, which forgets it once stopped.
                    self._remove(session)
            done.set()
            if not self.accepting:
                await self.notify()

    @asynccontextmanager
    async def restart_call(self, capture_key: Optional[str]) -> AsyncIterator[None]:
        """Track a call that belongs to neither an agent session nor a legacy ``/run`` as a restart.

        Such a call is a direct ``/v1/responses``.
        Nothing of it is in a checkpoint, so it never holds up prepare, and the commit must leave its rollout out.
        A retire stops it.
        A call without a rollout ID is refused, as a restart-only agent refuses it.
        """
        key = require_rollout(capture_key)
        self.retired.check(EpisodeId.from_capture_key(key))
        async with self._restart_calls.track(key):
            yield

    async def at_boundary(self, session: _Session, snapshot: BoundarySnapshot) -> None:
        self._require_live(session)
        session.boundary = snapshot
        if session.park_requested:
            await self.park(session)

    async def park(self, session: _Session) -> None:
        self._require_live(session)
        session.state = "at_boundary"
        session.resume.clear()
        if self.accepting:
            session.resume.set()
        await self.notify()
        while True:
            await session.resume.wait()
            self._require_live(session)
            if self.accepting:
                break
            # A new checkpoint closed admission before this session woke: it stays parked for that one too.
            session.resume.clear()
        session.state = "running"

    @asynccontextmanager
    async def awaiting_model(self, session: _Session) -> AsyncIterator[None]:
        session.state = "at_boundary"
        if not self.accepting:
            await self.notify()
        try:
            yield
        except BaseException:
            if self._live(session):
                session.state = "running"
            raise
        if session.park_requested and not self.restarts_session(session):
            # The reply arrived while a checkpoint is open, maybe after prepare counted the session at its boundary.
            # Hold it and stay parked at the boundary before the call until resume, so the session never leaves it.
            # After a crash the restored session calls again from that boundary;
            # if the model server's checkpoint kept this call, the token-capture builder treats the two as a retry.
            await self.park(session)
        elif self._live(session):
            session.state = "running"

    @asynccontextmanager
    async def queued(self, session: _Session) -> AsyncIterator[None]:
        previous = session.state
        session.state = "at_boundary"
        if not self.accepting:
            await self.notify()
        try:
            yield
        except BaseException:
            if self._live(session):
                session.state = previous
            raise
        if session.park_requested and not self.restarts_session(session):
            # A slot granted while a checkpoint is open: the checkpoint may have counted this session as parked.
            # A restart's session is not in the checkpoint, so it uses the slot at once.
            await self.park(session)
        if self._live(session):
            session.state = previous

    def _live(self, session: _Session) -> bool:
        return self._sessions.get(session.key) is session

    def _require_live(self, session: _Session) -> None:
        if not self._live(session):
            raise StaleAttemptError(f"agent session {session.key!r} was retired")

    # -- checkpoint -----------------------------------------------------------------------------

    async def close_admission(self, request: CheckpointRequest) -> None:
        self.accepting = False
        self._open.clear()
        self.legacy_episodes.close()
        for session in self._sessions.values():
            session.park_requested = True
            session.park_event.set()
        # Only a rollout's first seed: a seed of a session that exists, such as one re-binding a restored session to
        # its rebuilt sandbox, still blocks prepare, so the restored progress stays in the checkpoint.
        self._first_seed_restarts = {
            key: set(seeds)
            for key, seeds in self._seeding.items()
            if key not in self._sessions and not any(seed.rollout_id in self._rollout_sessions for seed in seeds)
        }

    async def open_admission(self) -> None:
        # After resume a session that one of these seeds registered is checkpointed like any other.
        self._first_seed_restarts = {}
        self.accepting = True
        self._open.set()
        self.legacy_episodes.open()
        for session in self._sessions.values():
            session.park_requested = False
            if not (session.retired or session.closing):
                session.park_event.clear()
            session.resume.set()

    async def release(self, kept: frozenset[str]) -> None:
        release = getattr(self.hooks, "delete_external_state", None)
        if release is not None:  # optional: an agent whose checkpoints keep nothing outside Gym
            await release(kept)

    def readiness(self) -> PrepareReport:
        legacy_blockers = {
            self._sessions[key].episode_id.capture_key if key in self._sessions else key
            for key in self.legacy_episodes.blockers(self.legacy_episodes.blocker_count())
        }
        restart_keys = self._restart_keys()
        # A session being retired or closed blocks until its activation has stopped, whatever its state.
        # A restart's running session does not: nothing of it is in the checkpoint, and neither is a restart call.
        # Nor does anything of an episode an earlier prepare stage reported as a restart,
        # such as an environment server's episode whose resources server cannot capture its session:
        # the commit leaves it out.
        blockers = sorted(
            (
                {
                    session.episode_id.capture_key
                    for key, session in self._sessions.items()
                    if session.retired or session.closing or (session.state == "running" and key not in restart_keys)
                }
                | legacy_blockers
                | {
                    episode_id.capture_key
                    for key, seeds in self._seeding.items()
                    for episode_id in seeds
                    if episode_id not in self._first_seed_restarts.get(key, ())
                }
            )
            - self.carried_restarts
        )
        at_boundary = sum(session.state == "at_boundary" for session in self._sessions.values())
        return PrepareReport(
            ready=not blockers,
            blockers=blockers,
            counts={"sessions": len(self._sessions), "at_boundary": at_boundary},
            restarts=sorted(
                {self._sessions[key].episode_id.capture_key for key in restart_keys if key in self._sessions}
                | {episode_id.capture_key for seeds in self._first_seed_restarts.values() for episode_id in seeds}
                | set(self._restart_calls.keys())
            ),
        )

    def ready(self) -> bool:
        if self.carried_restarts:
            # An earlier stage reported restarts, which may be any of the blockers below: check each one.
            return self.readiness().ready
        # A prepare asks after every change, so stop at the first blocker instead of listing and sorting them all.
        if self.legacy_episodes.blocker_count() or any(
            not set(seeds) <= self._first_seed_restarts.get(key, set()) for key, seeds in self._seeding.items()
        ):
            return False
        restart_keys: Optional[set[str]] = None
        for key, session in self._sessions.items():
            if session.retired or session.closing:
                return False
            if session.state == "running":
                if restart_keys is None:
                    restart_keys = self._restart_keys()
                if key not in restart_keys:
                    return False
        return True

    async def retire(self, episode_id: EpisodeId) -> None:
        # A seed admitted before the attempt was marked registers its session or, refused, releases what it built.
        # Wait for it, so nothing of the attempt is left once this returns.
        while self._seeding_any(episode_id):
            await self.wait_changed(1.0)
        await self._restart_calls.retire(episode_id)
        for key in list(self._rollout_sessions.get(episode_id.rollout_id, ())):
            session = self._sessions.get(key)
            if session is None or session.episode_id.attempt > episode_id.attempt:
                continue
            # The session stays tracked until its activation has stopped,
            # so a retire cut short by its deadline leaves it for a retry to wait for again,
            # without cancelling a second time.
            first = not session.retired
            session.retired = True
            session.resume.set()
            session.park_event.set()
            task = session.task
            if task is not None and task is not asyncio.current_task():
                # A close may have cancelled it already.
                if first and not task.cancelling():
                    task.cancel()
                # The activation has stopped calling the model and tools before the session is released.
                await asyncio.wait([task])
            await self.legacy_episodes.retire(session.key)
            await self.hooks.retire_agent_session(session.key)
            # Released last, so a retire cut short by its deadline in either await leaves the session for a retry.
            self._remove(session)
            self._restored_episodes.pop(session.key, None)

    def _seeding_any(self, episode_id: EpisodeId) -> bool:
        """Whether a seed of ``episode_id`` or an earlier attempt of its rollout is in progress."""
        return any(
            seeding.attempt <= episode_id.attempt for seeding in self._rollout_seeds.get(episode_id.rollout_id, ())
        )

    async def export(self, episode_ids: Optional[list[EpisodeId]], *, checkpoint_id: str) -> list[CheckpointRecord]:
        legacy = self.legacy_episodes.exported()
        # Only sessions within the commit's scope:
        # another participant may report one of these episodes as a restart,
        # and unclaimed restored sessions outside it are retired by the commit.
        scope = None if episode_ids is None else set(episode_ids)
        restart_keys = self._restart_keys()
        sessions = [
            session
            for key, session in self._sessions.items()
            if not session.retired
            and key not in restart_keys
            and session.episode_id.capture_key not in self.carried_restarts
            and (scope is None or session.episode_id in scope)
        ]
        # Every session is parked, so its boundary cannot move while the hooks are awaited.
        boundaries = [self._export_boundary(session) for session in sessions]
        states = await self.hooks.export_agent_sessions(
            [session.key for session in sessions], checkpoint_id=checkpoint_id
        )
        missing = [session.key for session in sessions if session.key not in states]
        if missing:
            raise ControlError(f"the agent did not export sessions {missing}")
        return [
            AgentSessionRecord(
                session_key=session.key,
                episode_id=session.episode_id,
                session=states[session.key],
                boundary=boundary,
                # A restored legacy episode whose replacement /run has not started keeps its restored step.
                episode=legacy.get(session.key, self._restored_episodes.get(session.key)),
            )
            for session, boundary in zip(sessions, boundaries)
        ]

    def export_records(self, episode_ids: Optional[list[EpisodeId]]) -> list[CheckpointRecord]:
        raise NotImplementedError("agent sessions export through export(), which awaits the agent's hooks")

    @staticmethod
    def _export_boundary(session: _Session) -> Optional[dict[str, JsonValue]]:
        if session.state == "at_boundary" and session.boundary:
            return session.boundary()
        # A restored session that no activation has claimed yet still continues from its restored boundary.
        return session.continuation

    async def install(self, records: list[CheckpointRecord], scope: list[EpisodeId]) -> None:
        if self._sessions or self._seeding:
            raise ControlError("agent restore requires a process without live sessions or seeds in progress")
        restored = [
            RestoredAgentSession(
                session_key=record.session_key, episode_id=next_attempt(record.episode_id), session=record.session
            )
            for record in records
        ]
        await self.hooks.restore_agent_sessions(restored)
        for record, session in zip(records, restored):
            self._add(
                _Session(
                    key=session.session_key,
                    episode_id=session.episode_id,
                    continuation=record.boundary,
                    unclaimed=True,
                )
            )
            if record.episode is not None:
                self._restored_episodes[session.session_key] = record.episode

    def restore_records(self, records: list[CheckpointRecord]) -> None:
        raise NotImplementedError("agent sessions restore through install(), which awaits the agent's hooks")

    async def unclaimed(self) -> list[EpisodeId]:
        return [session.episode_id for session in self._sessions.values() if session.unclaimed]

    def commit_reply(self, records: list[CheckpointRecord]) -> dict[str, Any]:
        # An episode an agent's own /run drives belongs to that /run;
        # an agent session's episode belongs to the environment server that opened it.
        # The controller needs each committed episode's owner and should not read the records file to learn it.
        return {
            "run_episode_ids": sorted(
                record.episode_id.capture_key
                for record in records
                if isinstance(record, AgentSessionRecord) and record.episode is not None
            )
        }

    def status_extra(self) -> dict[str, Any]:
        return {"accepting": self.accepting}


def require_rollout(capture_key: Optional[str]) -> str:
    """Refuse agent work that a checkpoint could neither record nor retire."""
    if capture_key is None:
        raise RolloutIdRequiredError(
            "checkpointing requires a rollout id on every agent call: send _ng_rollout_id or the /ng-rollout/<id> prefix"
        )
    return capture_key


class RestartOnlyAgentParticipant(CheckpointParticipant):
    """Participant for an agent that cannot continue a rollout.

    It still takes part in every checkpoint so that an unsupported agent fails closed:
    its in-flight ``/run`` and ``/v1/responses`` calls are reported as restarts,
    which the controller leaves out of the commit and starts over from their input after a crash.
    Nothing of it is in a checkpoint, so it never closes admission and never holds up prepare:
    its rollouts keep running through a checkpoint.
    Its seed replies say so, so an environment server's episode that uses it is a restart too.
    A retire stops the attempt's calls and releases its seeded sessions with ``retire_session``,
    such as sandboxes the agent started for them.
    """

    kind = "agent"
    mode = "restart_only"
    record_model = CheckpointRecord

    def __init__(self, retire_session: Optional[Callable[[str], Awaitable[None]]] = None) -> None:
        super().__init__()
        self._calls = _RestartCalls(self.notify)
        self._retire_session = retire_session
        # Seeds in progress and seeded sessions, by rollout, so a retire waits for and releases only its own rollout's.
        # An entry leaves with the last seed or session of its rollout.
        self._seeds: dict[str, Counter[EpisodeId]] = {}
        self._sessions: dict[str, dict[str, EpisodeId]] = {}
        # Cleared while a checkpoint is open: a new session would add a restart the checkpoint did not report.
        self._open = asyncio.Event()
        self._open.set()

    def admit(self, capture_key: Optional[str]) -> str:
        """Refuse work that a checkpoint could neither report nor retire, and work of a retired attempt."""
        key = require_rollout(capture_key)
        self.retired.check(EpisodeId.from_capture_key(key))
        return key

    @asynccontextmanager
    async def track(self, capture_key: Optional[str]) -> AsyncIterator[None]:
        async with self._calls.track(self.admit(capture_key)):
            yield

    @asynccontextmanager
    async def seeding(self, session_key: str, episode_id: EpisodeId) -> AsyncIterator[None]:
        """Hold one session seed until its session is registered with ``open_session``.

        A seed waits out an open checkpoint, so it never adds a restart the checkpoint did not report.
        A seed of a retired attempt is refused, including one that waited for resume.
        A retire waits for a seed in progress, and a seed it refuses releases what it built first.
        """
        await self.wait_open()
        self.retired.check(episode_id)
        seeds = self._seeds.setdefault(episode_id.rollout_id, Counter())
        seeds[episode_id] += 1
        try:
            yield
        except StaleAttemptError:
            registered = session_key in self._sessions.get(episode_id.rollout_id, {})
            if self._retire_session is not None and not registered:
                await self._retire_session(session_key)
            raise
        finally:
            _uncount(self._seeds, episode_id.rollout_id, seeds, episode_id)
            await self.notify()

    def open_session(self, session_key: str, episode_id: EpisodeId) -> None:
        """Register a seeded session, so a retire of its attempt releases it; refuse it if the attempt was retired."""
        self.retired.check(episode_id)
        self._sessions.setdefault(episode_id.rollout_id, {})[session_key] = episode_id

    def close_session(self, session_key: str, episode_id: EpisodeId) -> None:
        """Forget a session its episode closed."""
        sessions = self._sessions.get(episode_id.rollout_id)
        if sessions is not None:
            sessions.pop(session_key, None)
            if not sessions:
                del self._sessions[episode_id.rollout_id]

    async def close_admission(self, request: CheckpointRequest) -> None:
        # Nothing of this agent is in the checkpoint, so its rollouts keep running through it; only its seeds wait.
        self._open.clear()

    async def open_admission(self) -> None:
        self._open.set()

    async def wait_open(self) -> None:
        """Return once no checkpoint is open, so a seed never adds a restart to an open checkpoint."""
        while not self._open.is_set():
            await self._open.wait()

    def readiness(self) -> PrepareReport:
        restarts = self._calls.keys()
        return PrepareReport(ready=True, restarts=restarts, counts={"inflight": len(restarts)})

    async def retire(self, episode_id: EpisodeId) -> None:
        # A seed admitted before the attempt was marked registers its session or, refused, releases what it built.
        while any(seed.attempt <= episode_id.attempt for seed in self._seeds.get(episode_id.rollout_id, ())):
            await self.wait_changed(1.0)
        await self._calls.retire(episode_id)
        for session_key, session_episode in list(self._sessions.get(episode_id.rollout_id, {}).items()):
            if session_episode.attempt > episode_id.attempt:
                continue
            if self._retire_session is not None:
                await self._retire_session(session_key)
            # Forgotten last, so a retire cut short by its deadline leaves the session for a retry.
            self.close_session(session_key, session_episode)

    def export_records(self, episode_ids: Optional[list[EpisodeId]]) -> list[CheckpointRecord]:
        return []

    def restore_records(self, records: list[CheckpointRecord]) -> None:
        if records:
            raise ControlError("a restart-only agent cannot restore rollouts")

    def unclaimed_sessions(self) -> list[str]:
        # Nothing of a restart-only agent is ever restored.
        return []

    async def delete_unclaimed_session(self, identity: str) -> None:
        pass


class _RestartCalls:
    """In-flight calls that a checkpoint reports as restarts, by capture key and indexed by rollout.

    An entry leaves with the last call of its capture key.
    """

    def __init__(self, notify: Callable[[], Awaitable[None]]) -> None:
        self._notify = notify
        self._tasks: dict[str, dict[str, set[asyncio.Task]]] = {}

    @asynccontextmanager
    async def track(self, capture_key: str) -> AsyncIterator[None]:
        rollout_id = EpisodeId.from_capture_key(capture_key).rollout_id
        task = asyncio.current_task()
        calls = self._tasks.setdefault(rollout_id, {})
        tasks = calls.setdefault(capture_key, set())
        tasks.add(task)
        try:
            yield
        finally:
            tasks.discard(task)
            if not tasks and calls.get(capture_key) is tasks:
                del calls[capture_key]
            if not calls and self._tasks.get(rollout_id) is calls:
                del self._tasks[rollout_id]
            await self._notify()

    def keys(self) -> list[str]:
        return sorted(key for calls in self._tasks.values() for key in calls)

    async def retire(self, episode_id: EpisodeId) -> None:
        """Stop the calls of ``episode_id`` and earlier attempts of its rollout, and wait until they have stopped."""
        stopping = [
            task
            for key, tasks in list(self._tasks.get(episode_id.rollout_id, {}).items())
            if EpisodeId.from_capture_key(key).attempt <= episode_id.attempt
            for task in list(tasks)
            if task is not asyncio.current_task()
        ]
        for task in stopping:
            # Cancel once: a retry after a retire cut short must not interrupt the task's cleanup.
            if not task.cancelling():
                task.cancel()
        if stopping:
            await asyncio.wait(stopping)


def _uncount(
    index: dict[str, Counter[EpisodeId]], key: str, counts: Counter[EpisodeId], episode_id: EpisodeId
) -> None:
    """Count one less of ``episode_id`` in ``counts``, and drop ``counts`` from ``index`` once it is empty."""
    counts[episode_id] -= 1
    if not counts[episode_id]:
        del counts[episode_id]
    if not counts and index.get(key) is counts:
        del index[key]


class RestartOnlyTrackingMiddleware:
    """Count every ``/run`` and ``/v1/responses`` call of a restart-only agent against its participant.

    A middleware, not a route wrapper, so it also covers an agent that builds its own app and routes.
    A call is keyed by its ``/ng-rollout/<id>`` path prefix, and a ``/run`` without one by its request body.
    """

    def __init__(self, app: Any, participant: RestartOnlyAgentParticipant) -> None:
        self.app = app
        self.participant = participant

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        prefix = RolloutContextMiddleware._PREFIX.match(path)
        route = prefix.group("rest") if prefix is not None else path
        if route != "/run" and not route.endswith("/v1/responses"):
            await self.app(scope, receive, send)
            return
        capture_key = prefix.group("rollout_id") if prefix is not None else None
        if capture_key is None and route == "/run":
            capture_key, receive = await _run_body_rollout_id(receive)
        try:
            key = self.participant.admit(capture_key)
        except ControlError as error:
            await error.response()(scope, receive, send)
            return
        async with self.participant.track(key):
            await self.app(scope, receive, send)


async def _run_body_rollout_id(receive: Any) -> tuple[Optional[str], Any]:
    """Read a ``/run`` request's body for its rollout ID, and return a receive that replays the body."""
    messages: deque[dict[str, Any]] = deque()
    chunks: list[bytes] = []
    while True:
        message = await receive()
        messages.append(message)
        if message["type"] != "http.request":
            break
        chunks.append(message.get("body", b""))
        if not message.get("more_body"):
            break

    async def replay() -> dict[str, Any]:
        return messages.popleft() if messages else await receive()

    try:
        payload = json.loads(b"".join(chunks))
        capture_key = maybe_rollout_id_from_run_body(payload) if isinstance(payload, dict) else None
    except ValueError:
        # A malformed body or rollout ID; the request is refused as one without a rollout.
        capture_key = None
    return capture_key, replay
