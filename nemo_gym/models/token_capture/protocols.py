# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Define interfaces for captured training tokens.

Gym owns the record shape and capture protocols.
A training framework may implement the transport.
The sink may run in a Gym model server.
It may instead run in a framework inference worker.
Engine-side placement keeps token arrays off Gym's HTTP response.
Consumers read through ``TokenSource.freeze``.
They identify the frozen state with ``snapshot_id``.
This module avoids FastAPI, Ray, Torch, and aiohttp imports.

The serving path awaits ``TokenSink.put`` before returning the model response.
When ``put`` returns, the record must be durable and visible to every worker's lineage resolver.
The harness can then send a continuation to any worker without racing publication of the previous call.
A transport that returns before cross-client visibility can produce intermittent unresolved samples under load.

A sink may additionally implement ``begin_call(rollout_id, model_call_id, *, identity=None)``.
It is an optional extension and deliberately not part of the ``TokenSink`` protocol.
``begin_call`` durably records a pre-dispatch intent.
An intent with no matching entry at freeze must mask the rollout.
That closes the window where the final call's entry is lost without a trace.
``begin_call`` runs before generation, so the caller may fail the model call at zero compute cost.

A sink may additionally implement
``record_engine_refusal(rollout_id, *, model_call_id, code, parent_call_id=None, parent_resolution=None)``.
It is an optional extension beside ``begin_call`` and likewise not part of ``TokenSink``.
``record_engine_refusal`` durably records that the engine refused the call before it generated anything,
together with the request-time lineage decision (the recorded call the refused request continued
and that decision's status), which the builder reads to place the refusal on one branch.
Such a call can never produce an entry, so the refusal resolves its pre-dispatch intent
instead of leaving it dangling, and the frozen snapshot reports it in ``engine_refusals``.
After the rollout is frozen it must either fail with ``TokenCaptureFrozenError`` or leave the
frozen snapshot unchanged, its version and its ``engine_refusals`` included: a late refusal
cannot change the sample that was already delivered, so it must not stale the retirement of the
consumed snapshot. After the rollout is retired it must fail with ``TokenCaptureRetiredError``,
like every other write.

``nemo_gym.models.token_capture.conformance`` checks an external implementation against these contracts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict, runtime_checkable

from nemo_gym.models.token_capture.records import CallIdentity, EngineRefusalRecord, ParentResolutionStatus, TokenEntry
from nemo_gym.models.token_capture.staging.records import CaptureLedgerCommit


# Internal worker acknowledgement: this call was refused before generation or staging.
CAPTURE_REFUSAL_HEADER = "x-ng-capture-refused"
ParentResolutionMode = Literal["fingerprint", "source_history"]


class RolloutRemovalPayload(TypedDict):
    """The result of retiring or deleting rollouts, as plain wire data.

    It validates as ``staging.records.RolloutRemoval``.
    """

    # Rollouts whose captured data existed and was removed.
    removed: list[str]
    # Rollouts with no captured data: already removed, or never recorded a call.
    absent: list[str]


class RolloutRetiredError(LookupError):
    """Reject reading the ledger of a rollout that was retired.

    A retired rollout's ledger is gone, so an empty manifest would look like a rollout that made no calls.
    Reading it is a framework error, such as fetching a manifest after retiring the rollout.
    Deleting the rollout removes its fence, after which the ID reads as unused again.
    """


class TokenCaptureFrozenError(RuntimeError):
    """Reject a write that arrived after its rollout's capture was frozen.

    Freezing seals a rollout's capture verdict.
    A model call can still be in flight at that point.
    Its harness may have been killed at a timeout backstop.
    The sink fails the late write so no successful write follows a freeze.
    The caller drops the late record and must not mark the rollout incomplete.
    The freeze already judged completeness from the durable intent ledger.
    A post-freeze mark would mutate the consumed snapshot and break its retirement.
    """


class CaptureAdmissionError(ValueError):
    """Refuse a request whose capture state cannot safely admit generation."""


class CaptureInputError(ValueError):
    """Reject request history that capture cannot represent."""


class TokenCaptureRetiredError(TokenCaptureFrozenError):
    """Reject a write that arrived after its rollout's capture was retired.

    A retired rollout stays fenced until it is deleted, and every later writer sees it as frozen,
    so callers handle this exactly like ``TokenCaptureFrozenError``: drop the late record and do
    not mark the rollout incomplete. Typical sources are an abandoned attempt that keeps running
    and a duplicate execution of a finished rollout.
    """


@dataclass(frozen=True)
class TokenCaptureSnapshot:
    """An immutable view of one rollout's frozen capture records.

    ``engine_refusals`` holds the calls the engine refused, in the order they were recorded; a sink
    without the ``record_engine_refusal`` extension leaves it empty.
    """

    capture_key: str
    entries: tuple[TokenEntry, ...]
    # The aggregate across agent instances: any agent instance lost a call, or the episode was marked.
    incomplete: bool
    snapshot_id: str
    version: int
    engine_refusals: tuple[EngineRefusalRecord, ...] = ()
    # The agent instances with a lost call of their own; ``None`` is the unnamed agent.
    incomplete_agent_instances: frozenset[str | None] = frozenset()
    # A mark or failure with no known identity, or one that names no agent instance in an episode that names
    # them: it masks every agent instance.
    incomplete_episode: bool = False

    def incomplete_for(self, agent_instance: str | None) -> bool:
        """Whether this agent instance's sample is incomplete: by its own lost call, or episode-wide."""
        if not self.incomplete_agent_instances and not self.incomplete_episode:
            # A source that reports only the aggregate cannot place it, so it applies to everyone.
            return self.incomplete
        return self.incomplete_episode or agent_instance in self.incomplete_agent_instances


@dataclass(frozen=True)
class LineageMatch:
    """Describe a uniquely verified parent from a shared lineage store."""

    model_call_id: str
    # Empty for token-free external custody rows; populated for internal
    # lineage rows (prefix injection) and legacy external rows.
    cumulative_token_ids: tuple[int, ...]
    digest: str
    staging_chain: tuple[str, ...] = ()
    prev_len: int = 0
    chain_hash: str = ""


@dataclass(frozen=True)
class LineageResolution:
    """Return one immutable request-time parent decision."""

    status: ParentResolutionStatus
    match: LineageMatch | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.status == ParentResolutionStatus.RESOLVED and self.match is None:
            raise ValueError("resolved lineage requires a match")
        if self.status != ParentResolutionStatus.RESOLVED and self.match is not None:
            raise ValueError(f"{self.status.value} lineage cannot carry a match")


@runtime_checkable
class LineageResolver(Protocol):
    """Resolve request-time lineage from entries committed by a token sink.

    This is a read-only view over sink-committed records.
    After ``TokenSink.put`` returns, a later ``resolve`` on any worker must see the entry.
    Visibility is required per rollout key only, so the store may shard by rollout.
    Implementations must never guess among candidates.
    ``resolve`` must return ``UNRESOLVED`` when it cannot prove one parent.
    The offline builder independently re-verifies every claimed link by digest.
    External implementations should embed Gym's ``RolloutLineage`` matcher rather than reimplement the hashing.
    ``nemo_gym.models.token_capture.lineage`` is importable without the server stack.
    Callers of ``commit_entry`` outside ``capture_tokens`` must run ``stamp_continuation`` themselves.
    Unstamped entries are invisible to resolution.
    """

    async def resolve(
        self,
        rollout_id: str,
        request_items: list[dict],
        *,
        identity: CallIdentity,
        match_responses_reasoning: bool | None = False,
    ) -> LineageResolution:
        """Return whether the request is a root, resolved, or unresolved.

        Forward the original ``request_items`` and ``match_responses_reasoning`` to ``RolloutLineage.resolve``.
        True matches the ``capture_responses_turns`` projection. A different stored setting in the same scope
        yields ``UNRESOLVED`` with reason ``match_responses_reasoning_mismatch``. Chat and converted Messages
        pass None and normally use raw matching. Reject that lookup if a Responses call in the scope used
        True and the projection would change the history. Gym omits the keyword when the setting is off.
        ``identity`` names the caller: only calls of the request's own lineage scope (its agent instance and model
        server) can be its parent. An unnamed agent passes an identity that carries its model server.
        A request whose only match was served by another model server for the same agent instance is a root
        with reason ``model_server_changed``.
        A request that carries model turns while its lineage scope has made no call is a root with reason
        ``first_call``: the turns are input, such as another agent instance's transcript. An implementation
        that cannot tell a lineage scope without calls from one whose calls it no longer holds returns ``UNRESOLVED``.
        The implementation must verify the recorded request context.
        A conflicting set of committed payloads for one call id must count as zero candidates.
        UNRESOLVED is always a safe answer; a wrong RESOLVED is caught later by digest verification.
        """
        ...

    def is_process_shared(self) -> bool:
        """Return whether separate model-server workers share committed entries."""
        ...

    async def close(self) -> None:
        """Release resources. Idempotent.

        The store is read-only, so there is never pending work to flush.
        """
        ...


@runtime_checkable
class CaptureLedger(LineageResolver, Protocol):
    """Store metadata for calls whose token data is staged externally.

    ``record`` publishes a successfully staged call for parent resolution.
    ``record_failure`` records a call that did not commit.
    ``manifest`` returns both kinds of rows without including token arrays.
    ``retire`` and ``delete`` remove the rows of rollouts the framework no longer needs.
    Records must be visible to every serving worker before ``record`` returns.

    Framework-owned capture additionally requires ``begin_call(rollout_id,
    model_call_id, *, identity=None)`` and ``close_admissions(rollout_id)``. They share one atomic
    admission boundary: close returns a manifest and rejects new calls, while
    existing intents may still commit. These extensions do not freeze writes.

    ``refuse_call(rollout_id, model_call_id, *, identity=None)`` optionally settles an intent after
    the worker acknowledges a refusal before generation or staging. Such calls
    remain in the audit ledger but are excluded from the training manifest.
    An error status or message alone is not this acknowledgement.

    Every write takes the call's ``identity`` keyword: the agent instance that made it and the model server
    that served it. The ledger writes it onto the row, omitting the agent instance when none was named.
    """

    async def record(self, commit: CaptureLedgerCommit) -> None:
        """Publish a completed call for later request-time resolution.

        Repeating a model call ID with the same payload is a no-op.
        Reusing a model call ID with different data must fail.
        Return only after every serving worker can read the record.
        """
        ...

    async def record_failure(
        self, capture_key: str, model_call_id: str, reason: str, *, identity: CallIdentity | None = None
    ) -> None:
        """Record a call whose token capture did not complete.

        A failure written without an identity inherits it from the call's intent row in the manifest.
        Failure rows do not participate in parent resolution.
        ``manifest`` includes them under ``failures`` so finalization rejects the rollout.
        """
        ...

    async def manifest(self, capture_key: str) -> dict:
        """Return the rollout's token-free ledger as plain wire data.

        The shape validates as ``staging.records.RolloutManifest``:
        committed rows under ``records`` (each a ``CallRecord`` payload) and
        poison rows under ``failures``.
        Cumulative token IDs never appear in the manifest.
        A retired rollout raises ``RolloutRetiredError`` instead of returning an empty manifest.
        """
        ...

    async def has_rows(self, rollout_id: str, *, identity: CallIdentity) -> bool:
        """Return whether any ledger row (committed or failed) exists for ``identity``'s lineage scope.

        A retired rollout whose ledger has no row of that lineage scope raises ``RolloutRetiredError``, so admission
        can refuse to capture its late calls.
        """
        ...

    async def retire(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        """Remove the ledgers of rollouts the framework is done with, and fence them.

        Retire a finished rollout once its manifest has been read and the receipt built from it,
        and an abandoned rollout as soon as the framework gives up on it. Like
        ``TokenSource.drop`` on the complete-record store, retiring keeps a fence: later ``record`` and
        ``record_failure`` calls for the rollout are discarded instead of starting a new ledger. Even a
        finished rollout can still write: a client retry can run it twice, and the second execution
        writes after the first one returned.
        Retiring again is a no-op, so retrying a batch is safe.
        Staged token data is untouched: the framework that staged it also removes it.
        """
        ...

    async def delete(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        """Remove the ledgers and fences of rollouts, as ``TokenCaptureStore.delete`` does.

        Delete retired rollouts once nothing of those attempts can still write, for example after every
        Gym server has restarted or at the end of the run, which removes their fences. Delete a rollout
        ID before reusing it, so the new execution starts from an empty ledger. Deleting again is a
        no-op.
        Staged token data is untouched: the framework that staged it also removes it.
        """
        ...


@runtime_checkable
class TokenSink(Protocol):
    """Receive captured records through Gym's file store or a framework transport."""

    async def put(self, entry: TokenEntry) -> None:
        """Durably store one record before returning.

        The entry carries its continuation lookup metadata.
        Durability and resolver visibility are the return condition, not an eventual goal.
        Any worker's paired lineage resolver must see the entry once this method returns.
        Repeating the same call id with the same payload is a no-op.
        "Same payload" means the identical serialized entry, byte-for-byte, timestamps included.
        A retry must resend the same bytes; rebuilding the entry produces a conflict, not a retry.
        Reusing a call id with a different payload must fail.
        A transport without compare-and-swap may delegate that conflict to the reader.
        A resolver must then treat conflicting committed payloads for one call id as zero candidates.
        Writing after the rollout is frozen must fail with ``TokenCaptureFrozenError``;
        see ``TokenSource.freeze``.

        This method may raise.
        The caller marks the rollout incomplete.
        A capture error never fails the model call.
        """
        ...

    async def mark_incomplete(
        self, capture_key: str, model_call_id: str = "", *, identity: CallIdentity | None = None
    ) -> None:
        """Durably record that a call of this rollout failed to capture.

        ``identity`` names the call's agent instance and model server. A mark with no ``model_call_id``
        applies to the whole episode.

        The rollout is now missing a turn.
        A consumer must mask the sample instead of training on a chain with a hole.
        The model call itself still succeeds.
        This marker is therefore the durable signal that capture failed.
        It must succeed after freeze.
        It must change the observable version; that is what invalidates a stale retirement.
        Make it more available than ``put``, for example through a local spill.
        ``put`` and ``mark_incomplete`` failing together is the silent-loss case.
        """
        ...

    async def close(self) -> None:
        """Release resources. Idempotent.

        There is never buffered unwritten data here.
        ``put`` guaranteed durability before it returned.
        A close that must flush records means ``put`` broke its contract.
        """
        ...


@runtime_checkable
class TokenSource(Protocol):
    """Where a trajectory builder freezes, reads, and retires records."""

    async def freeze(self, rollout_id: str) -> TokenCaptureSnapshot:
        """Freeze a rollout and return one atomic snapshot.

        Freezing is idempotent.
        Entry order carries no meaning.
        Entries are unique per ``model_call_id``.
        An at-least-once transport must dedupe identical copies before snapshotting.
        The fence is relaxed: "no successful write after freeze" is not required cluster-wide.
        A strict fence is unimplementable without compare-and-swap.
        A write racing freeze may therefore succeed durably.
        It must then bump the version.
        A conditional ``drop`` of the consumed snapshot then fails, and the evidence is retained.
        Attempt-scoped rollout ids are the sanctioned strategy for retirement without compare-and-swap.
        """
        ...

    async def drop(self, rollout_id: str, *, snapshot_id: str, version: int) -> bool:
        """Conditionally retire the exact frozen snapshot that was consumed.

        Return ``False`` if state changed after the snapshot.
        Transports without delete return ``True`` and own retention.
        """
        ...

    async def retire(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        """Remove rollouts' records and keep a fence, whatever their state.

        This is ``drop`` without the snapshot check, for rollouts the consumer is done with but won't
        drop as a consumed snapshot, such as masked or failed captures and abandoned attempts. Later
        writes for a retired rollout must fail with ``TokenCaptureRetiredError``. Retiring again is a
        no-op.
        """
        ...

    async def delete(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        """Remove rollouts' records and fences.

        Delete retired rollouts once nothing of those attempts can still write, or a rollout ID before
        reusing it. Deleting again is a no-op.
        """
        ...

    async def close(self) -> None:
        """Release resources idempotently."""
        ...


# Install these defaults once in the process that owns them.
# The owner may be a Gym model server or a framework inference worker.
# Request-scoped sinks take precedence.
_INSTALLED_SINK: TokenSink | None = None
_INSTALLED_SOURCE: TokenSource | None = None
_INSTALLED_LINEAGE_STORE: LineageResolver | None = None


def install_token_sink(sink: TokenSink | None) -> None:
    """Set (or clear, with ``None``) the process-wide default sink."""
    if sink is not None:
        # A sink missing mark_incomplete can hide incomplete rollouts.
        # Validate programmatically installed sinks too.
        missing = [name for name in ("put", "mark_incomplete", "close") if not callable(getattr(sink, name, None))]
        if missing:
            raise TypeError(f"installed token sink lacks required methods: {', '.join(missing)}")
    global _INSTALLED_SINK
    _INSTALLED_SINK = sink


def installed_token_sink() -> TokenSink | None:
    return _INSTALLED_SINK


def install_token_source(source: TokenSource | None) -> None:
    """Set (or clear) the caller-owned source in this process.

    Gym does not close an installed source.
    """
    global _INSTALLED_SOURCE
    _INSTALLED_SOURCE = source


def installed_token_source() -> TokenSource | None:
    return _INSTALLED_SOURCE


def install_lineage_store(store: LineageResolver | None) -> None:
    """Set (or clear) the process-wide request-time lineage store."""
    global _INSTALLED_LINEAGE_STORE
    _INSTALLED_LINEAGE_STORE = store


def installed_lineage_store() -> LineageResolver | None:
    return _INSTALLED_LINEAGE_STORE
