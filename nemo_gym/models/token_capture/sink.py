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

"""Capture training tokens from one complete model response.

Streaming responses omit token ids from the wire.
The model server still holds the complete response before streaming.
Middleware provides a request-scoped token sink.
The model server passes its complete response to ``capture_tokens``.
The sink writes a ``TokenEntry``.
Its ``model_call_id`` joins the corresponding evaluation record.
Untagged traffic has no capture context.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from nemo_gym.models.token_capture.fingerprint import _tools_of, assistant_fingerprint, trailing_assistant_turn
from nemo_gym.models.token_capture.lineage import MODEL_SERVER_CHANGED_REASON, stamp_continuation
from nemo_gym.models.token_capture.lineage_scope import lineage_scope_key, row_lineage_scope, same_agent_other_server
from nemo_gym.models.token_capture.protocols import (
    CaptureAdmissionError,
    CaptureInputError,
    CaptureLedger,
    LineageResolution,
    LineageResolver,
    ParentResolutionMode,
    RolloutRetiredError,
    TokenCaptureFrozenError,
    TokenSink,
)
from nemo_gym.models.token_capture.reasoning import capture_chat_tool_turns
from nemo_gym.models.token_capture.records import (
    ENGINE_REFUSED_CALL_REASON,
    UNRESOLVED_PARENT_REASON,
    CallIdentity,
    ModelRef,
    ParentResolutionStatus,
    TokenEntry,
    extract_token_fields,
    response_finish_reason,
    response_to_output_items,
    stamp_lineage,
    strip_token_fields,
)


logger = logging.getLogger(__name__)


def _trailing_tool_names(items: list[dict] | None) -> list[str]:
    """Return the tool names in a request's last model turn, for the poison log.

    Names only: no arguments, IDs or content, so the log shows which call broke the match without the task data.
    """
    try:
        return [
            name for item in trailing_assistant_turn(items or []) for _call_id, name, _arguments in _tools_of(item)
        ]
    except Exception:  # A log line must never fail the model call.
        return []


if TYPE_CHECKING:
    from nemo_gym.models.token_capture.staging.records import (
        CallRecord,
        CaptureAdmission,
        CaptureLedgerCommit,
        ReplayContext,
        ReplaySummary,
        RootReason,
    )

# Wire field names between the Gym model server and a framework inference
# worker: the typed admission rides the engine-bound request under
# ``NG_CAPTURE_FIELD``; the worker's token-light acknowledgement rides the
# response under ``NG_COMMIT_COORDS_FIELD``.
NG_CAPTURE_FIELD = "ng_capture"
NG_COMMIT_COORDS_FIELD = "ng_commit_coords"
# Request header a harness sets when its request does not extend the previous call
# (the harness rewrote its history). Its value is the reason. With external staging
# the call is then admitted as a new ``text`` root (a fragment root) instead of being
# resolved against a parent or poisoned as an unresolved continuation.
FRAGMENT_ROOT_HEADER = "x-ng-capture-fragment-root"


@dataclass
class CaptureContext:
    """Describe one in-flight training-token capture.

    The context identifies the rollout and model call.
    ``token_sink`` receives the resulting record.
    A framework may provide any ``TokenSink`` implementation.
    Parent resolution runs once for each call.
    Prefix supply and token capture read the same immutable decision.
    """

    capture_key: str
    model_call_id: str
    # ``None`` means another process owns record staging.
    # The context still carries the capture identity.
    token_sink: TokenSink | None
    # External staging binds a ``CaptureLedger``; the built-in path needs only a resolver.
    lineage_store: LineageResolver | CaptureLedger | None = None
    model: str = ""
    # ``commit_entry`` sets this after another capture path records the call.
    committed: bool = False
    # A worker acknowledged refusal before generation/staging and the ledger settled its intent.
    refused: bool = False
    # Store resolved continuations as parent-relative suffixes.
    delta_records: bool = False
    # This records the model server's intent to request prefix supply.
    prefix_requested: bool = False
    # This records proven application based on generation-time prompt_token_ids.
    prefix_supplied: bool = False
    # Resolve the parent once before dispatch.
    # Downstream inference and capture share this immutable decision.
    parent_resolution: LineageResolution | None = None
    # A framework inference worker stages this call's tokens; the lineage
    # store doubles as the rollout's capture ledger and admission is the
    # strict tri-state of the lineage result.
    external_staging: bool = False
    parent_resolution_mode: ParentResolutionMode = "fingerprint"
    allow_system_suffix: bool = False
    match_chat_tool_reasoning: bool = False
    match_hermes_parallel_tool_ids: bool = False
    # Stamped once when the middleware admits the call. The ledger row reuses
    # this value on every commit retry so idempotent re-records stay
    # byte-identical.
    admitted_at: float | None = None
    capture_admission: CaptureAdmission | None = None
    parent_staging_chain: list[str] = field(default_factory=list)
    # Only admitted writers participate in completion/failure accounting.
    intent_registered: bool = False
    parent_chain_hash: str = ""
    # The request items as received from the harness, stashed by
    # ``resolve_parent`` so the commit hook can publish the ledger row with
    # the exact representation the next request will echo.
    request_items: list[dict] | None = None
    # Retain the worker acknowledgement privately until API conversion finishes.
    external_commit_coords: dict[str, Any] | None = None
    # A normal worker completion was received, even if its acknowledgement is
    # missing. Synthetic guard/overflow completions leave this false.
    external_worker_response_seen: bool = False
    # Set from ``FRAGMENT_ROOT_HEADER``: the harness declares that this request
    # does not extend any earlier call. External staging admits it as a text root.
    fragment_root_reason: str | None = None
    # Lets a checkpoint participant amend this call's admission before dispatch,
    # for example to continue a restored generation cut.
    # Set per call; never process-global.
    admission_hook: Callable[[CaptureContext, CaptureAdmission], CaptureAdmission] | None = None
    # Set by a checkpoint gate in front of this call.
    # The gate then publishes the ledger row when the response starts,
    # so no row exists for an answer that is held back or never sent.
    publish_on_delivery: bool = False
    # The ledger row that finalization left for the gate to publish; kept after publication.
    deferred_commit: CaptureLedgerCommit | None = None
    # ``capture_engine_refusal`` recorded that the engine refused this call. The call has no
    # entry, and the worker-custody sweep must not record it a second time as uncommitted.
    engine_refusal_recorded: bool = False
    # The agent instance the request URL named; ``None`` for an unnamed agent.
    agent_instance: str | None = None
    # The serving model server, from its own configuration, never from the request.
    model_ref: ModelRef | None = None

    @property
    def identity(self) -> CallIdentity:
        """The agent instance and model server every record of this call carries."""
        return CallIdentity(agent_instance=self.agent_instance, model_ref=self.model_ref)

    @property
    def agent_kind(self) -> str | None:
        return self.identity.agent_kind

    @property
    def parent_call_id(self) -> str | None:
        match = self.parent_resolution.match if self.parent_resolution is not None else None
        return match.model_call_id if match is not None else None

    @property
    def parent_tokens(self) -> list[int]:
        match = self.parent_resolution.match if self.parent_resolution is not None else None
        return list(match.cumulative_token_ids) if match is not None else []


_CAPTURE_CONTEXT: ContextVar[CaptureContext | None] = ContextVar("nemo_gym_capture_context", default=None)

# Worker-level health counters are logged periodically.
_STATS_LOCK = threading.Lock()
_RESOLUTION_COUNTS = {"root": 0, "resolved": 0, "unresolved": 0, "fragment_root": 0}
_CAPTURE_FAILURES = [0]
_RESOLVER_UNAVAILABLE_NOTED = [False]
_REFUSE_CALL_MISSING_NOTED = [False]


def _count_resolution(status_value: str) -> None:
    with _STATS_LOCK:
        _RESOLUTION_COUNTS[status_value] = _RESOLUTION_COUNTS.get(status_value, 0) + 1
        total = sum(_RESOLUTION_COUNTS.values())
    if total % 1000 == 0:
        logger.info("token-capture resolutions: %s", dict(_RESOLUTION_COUNTS))


def capture_health_snapshot() -> dict:
    """Return worker-level capture health for metrics endpoints."""
    with _STATS_LOCK:
        return {"resolutions": dict(_RESOLUTION_COUNTS), "capture_failures": _CAPTURE_FAILURES[0]}


def set_token_sink(context: CaptureContext) -> Token:
    return _CAPTURE_CONTEXT.set(context)


def current_capture_context() -> CaptureContext | None:
    """Return the capture context for the in-flight call.

    Return ``None`` for untagged traffic.
    Framework inference workers use this identity for staged records.
    """
    return _CAPTURE_CONTEXT.get()


def mark_external_staging_committed(*, rollout_id: str, model_call_id: str) -> None:
    """Mark the current call as durably recorded by a framework worker.

    Call this only after the external staging sink has acknowledged the call.
    Identity validation prevents a delayed or cross-request acknowledgement
    from suppressing normal capture for a different request.
    """
    context = _CAPTURE_CONTEXT.get()
    if context is None:
        raise RuntimeError("no training-token capture context is active")
    if context.capture_key != rollout_id or context.model_call_id != model_call_id:
        raise ValueError(
            "external staging acknowledgement does not match the active capture "
            f"context ({rollout_id}/{model_call_id} != "
            f"{context.capture_key}/{context.model_call_id})"
        )
    context.committed = True


def reset_token_sink(token: Token) -> None:
    _CAPTURE_CONTEXT.reset(token)


async def resolve_parent(request_messages: list | None) -> None:
    """Resolve which recorded call this request continues.

    Use the request representation received from the harness.
    Resolve once before dialect conversion or dispatch.
    Prefix supply and capture then share one parent decision.
    Return without work for untagged traffic.
    Every attempted resolution records a root, resolved, or unresolved decision.
    An unresolved decision includes its reason.

    For external staging, parent resolution determines whether the worker may capture the call:

    * A unique parent creates a ``token_in`` admission.
    * A request with no prior assistant output creates a ``text`` root.
    * An unresolved request may create a ``text`` root only when the rollout has no ledger rows.
    * Every other result records a failure and leaves the call unadmitted.

    An unresolved continuation cannot become a new root.
    Doing so would train the earlier generated tokens as prompt tokens.
    """
    context = _CAPTURE_CONTEXT.get()
    if context is None or request_messages is None:
        return
    context.request_items = list(request_messages)
    if context.match_chat_tool_reasoning:
        request_messages = capture_chat_tool_turns(request_messages)
    if context.parent_resolution_mode == "source_history":
        await _admit_candidate(context, request_messages)
        return
    try:
        if not assistant_fingerprint(request_messages):
            context.parent_resolution = LineageResolution(ParentResolutionStatus.ROOT)
        elif context.lineage_store is None:
            context.parent_resolution = LineageResolution(
                ParentResolutionStatus.UNRESOLVED,
                reason="resolver_unavailable",
            )
            # Startup requires an explicit unresolved-continuation opt-in.
            # Emit one warning and track later calls in the counters.
            with _STATS_LOCK:
                first = not _RESOLVER_UNAVAILABLE_NOTED[0]
                _RESOLVER_UNAVAILABLE_NOTED[0] = True
            if first:
                logger.warning(
                    "No lineage resolver is available: every continuation resolves UNRESOLVED "
                    "and multi-call rollouts will be masked (allow_unresolved_continuations is set)."
                )
        else:
            context.parent_resolution = await context.lineage_store.resolve(
                context.capture_key, request_messages, identity=context.identity
            )
            if context.match_hermes_parallel_tool_ids and context.parent_resolution.reason == "no_match":
                alias_messages = capture_chat_tool_turns(context.request_items, match_hermes_parallel_tool_ids=True)
                if alias_messages != request_messages:
                    context.parent_resolution = await context.lineage_store.resolve(
                        context.capture_key, alias_messages, identity=context.identity
                    )
        _count_resolution(context.parent_resolution.status.value)
    except Exception as error:
        # Worker custody fails closed: an unresolved parent would silently
        # break the ledger's chained-ancestry guarantees.
        if context.external_staging:
            raise RuntimeError(f"ledger lineage resolution failed for rollout {context.capture_key}") from error
        logger.warning("Could not resolve a parent for rollout %s.", context.capture_key, exc_info=True)
        context.parent_resolution = LineageResolution(
            ParentResolutionStatus.UNRESOLVED,
            reason="lookup_error",
        )
    resolved_match = context.parent_resolution.match if context.parent_resolution is not None else None
    if resolved_match is not None:
        context.parent_staging_chain = list(resolved_match.staging_chain)
        context.parent_chain_hash = resolved_match.chain_hash
    if not context.external_staging or context.capture_admission is not None or context.lineage_store is None:
        return
    ledger = context.lineage_store
    if not isinstance(ledger, CaptureLedger):
        raise RuntimeError("external staging requires a CaptureLedger on the capture context")

    # Deferred: staging.records pulls in the digest module.
    from nemo_gym.models.token_capture.staging.records import CaptureAdmission

    if context.fragment_root_reason is not None:
        # The harness declared a history break. Never splice a parent's tokens
        # into a request that does not extend it; start a new root instead.
        try:
            await ledger.has_rows(context.capture_key, identity=context.identity)
        except RolloutRetiredError:
            logger.warning(
                "Model call %s of rollout %s arrived after the rollout was retired; its tokens are not captured.",
                context.model_call_id,
                context.capture_key,
            )
            return
        logger.warning(
            "Model call %s of rollout %s starts a fragment root: %s",
            context.model_call_id,
            context.capture_key,
            context.fragment_root_reason,
        )
        _count_resolution("fragment_root")
        context.parent_staging_chain = []
        context.parent_chain_hash = ""
        context.capture_admission = CaptureAdmission(
            capture_key=context.capture_key,
            model_call_id=context.model_call_id,
            mode="text",
        )
        return
    match = context.parent_resolution.match if context.parent_resolution is not None else None
    if match is not None:
        # A legacy external parent row without a chain hash cannot anchor a
        # chained child; the CaptureAdmission validator rejects it and the
        # except path below poisons the call (fail closed).
        try:
            context.capture_admission = CaptureAdmission(
                capture_key=context.capture_key,
                model_call_id=context.model_call_id,
                parent_call_id=match.model_call_id,
                prev_len=match.prev_len,
                mode="token_in",
                required_prefix_token_ids=[],
                staging_chain=list(match.staging_chain),
                parent_chain_hash=match.chain_hash or None,
            )
        except ValueError:
            logger.warning(
                "Parent %s of model call %s (rollout %s) cannot admit a chained child; poisoning the call.",
                match.model_call_id,
                context.model_call_id,
                context.capture_key,
                exc_info=True,
            )
            await ledger.record_failure(
                context.capture_key,
                context.model_call_id,
                UNRESOLVED_PARENT_REASON,
                identity=context.identity,
            )
        return
    is_root = context.parent_resolution is not None and context.parent_resolution.status == ParentResolutionStatus.ROOT
    try:
        # Only the call's own lineage scope counts: another agent instance's calls never make this one a continuation.
        has_rows = await ledger.has_rows(context.capture_key, identity=context.identity)
    except RolloutRetiredError:
        # A late call of an abandoned attempt, or the first call of a duplicate run. Admitting it would stage
        # tokens that the ledger then refuses to record, so no manifest would ever name them.
        logger.warning(
            "Model call %s of rollout %s arrived after the rollout was retired; its tokens are not captured.",
            context.model_call_id,
            context.capture_key,
        )
        return
    if is_root or not has_rows:
        reason = context.parent_resolution.reason if context.parent_resolution is not None else ""
        context.capture_admission = CaptureAdmission(
            capture_key=context.capture_key,
            model_call_id=context.model_call_id,
            mode="text",
            root_reason=MODEL_SERVER_CHANGED_REASON if reason == MODEL_SERVER_CHANGED_REASON else None,
        )
        return
    logger.warning(
        "Unresolved parent for model call %s of rollout %s (reason=%s, %d request items); poisoning the call. "
        "Tool names in the last model turn: %s.",
        context.model_call_id,
        context.capture_key,
        context.parent_resolution.reason if context.parent_resolution is not None else None,
        len(context.request_items),
        _trailing_tool_names(context.request_items),
    )
    await ledger.record_failure(
        context.capture_key,
        context.model_call_id,
        UNRESOLVED_PARENT_REASON,
        identity=context.identity,
    )


def _source_history_matches(
    records: list[CallRecord],
    request_replay: ReplayContext,
    prefixes: dict[int, ReplaySummary],
    root_reason: RootReason,
    *,
    allow_system_suffix: bool,
) -> tuple[list[CallRecord], RootReason]:
    """Return the recorded calls whose source history the request extends with only user or tool items.

    With ``allow_system_suffix``, system items may also follow the recorded history.
    """
    from nemo_gym.models.token_capture.replay import same_replay_source, summarize_replay

    matches = []
    for record in records:
        replay = record.replay
        if replay is None:
            raise CaptureAdmissionError("Captured call is missing source replay evidence")
        if replay.item_count > len(request_replay.items):
            continue
        if replay.item_count not in prefixes:
            prefixes[replay.item_count] = summarize_replay(request_replay, item_count=replay.item_count)
        suffix = request_replay.items[replay.item_count :]
        if (
            # This only proposes a predecessor. RL still requires renderer
            # proof before using an empty-content-equivalent prefix.
            same_replay_source(prefixes[replay.item_count], replay, allow_empty_tool_content=True) and suffix
        ):
            if all(
                item.role in ("user", "tool") or (allow_system_suffix and item.role == "system") for item in suffix
            ):
                matches.append(record)
            else:
                root_reason = "non_user_suffix"
    return matches, root_reason


async def _admit_candidate(context: CaptureContext, request_items: list[dict]) -> None:
    """Select a source-prefix candidate or a root for rewritten history.

    Match source-prefix evidence, including an older accepted call after a retry.
    RL still verifies the renderer and converted-message boundary.
    """
    # Deferred to avoid the staging records/sink import cycle.
    from nemo_gym.models.token_capture.replay import replay_context, same_replay_source
    from nemo_gym.models.token_capture.staging.records import CaptureAdmission, RolloutManifest

    if not context.external_staging or not isinstance(context.lineage_store, CaptureLedger):
        raise ValueError("Source-history parent resolution requires an external capture ledger")
    try:
        manifest = RolloutManifest.model_validate(await context.lineage_store.manifest(context.capture_key))
    except RolloutRetiredError as error:
        raise CaptureAdmissionError(str(error)) from error
    # Candidates come only from the call's own lineage scope: the same agent instance on the same model server.
    scope = lineage_scope_key(context.identity)
    own_records = [record for record in manifest.records if row_lineage_scope(record) == scope]
    predecessor = None
    root_reason: RootReason = "first_call" if not own_records else "no_prefix_match"
    try:
        request_replay = replay_context(request_items)
    except ValueError as error:
        raise CaptureInputError(str(error)) from error
    prefixes = {}
    matches, root_reason = _source_history_matches(
        own_records, request_replay, prefixes, root_reason, allow_system_suffix=context.allow_system_suffix
    )
    if not matches and any(
        _source_history_matches(
            [record], request_replay, prefixes, root_reason, allow_system_suffix=context.allow_system_suffix
        )[0]
        for record in manifest.records
        if same_agent_other_server(scope, row_lineage_scope(record))
    ):
        root_reason = MODEL_SERVER_CHANGED_REASON
    if matches:
        # Prefer the longest complete prefix; use identity to break ties when available.
        longest = max(record.replay.item_count for record in matches)
        matches = [record for record in matches if record.replay.item_count == longest]
        if len(matches) > 1:
            echoed_ids = {item.get("id") for item in request_items if item.get("id")}
            identified = [
                record
                for record in matches
                if record.output_items
                and any(item.id for item in record.output_items)
                and all(item.id in echoed_ids for item in record.output_items if item.id)
            ]
            if len(identified) == 1:
                matches = identified
        if len(matches) == 1:
            predecessor = matches[0]
        else:
            # Capture a fresh context without guessing a parent. Training selection
            # still needs independent evidence of which generations were accepted.
            root_reason = "ambiguous_candidate"
    chain = []
    if predecessor is not None:
        by_id = {record.model_call_id: record for record in manifest.records}
        current = predecessor
        visited = set()
        while current is not None:
            if current.model_call_id in visited:
                raise CaptureAdmissionError("Cyclic candidate storage chain")
            visited.add(current.model_call_id)
            chain.append(current.staging_key)
            if current.parent_call_id is None:
                break
            current = by_id.get(current.parent_call_id)
            if current is None:
                raise CaptureAdmissionError("Candidate storage ancestor is missing")
        chain.reverse()
    context.parent_staging_chain = chain
    context.capture_admission = CaptureAdmission(
        capture_key=context.capture_key,
        model_call_id=context.model_call_id,
        mode="candidate" if predecessor is not None else "text",
        parent_call_id=predecessor.model_call_id if predecessor is not None else None,
        prev_len=predecessor.cum_len if predecessor is not None else 0,
        parent_chain_hash=predecessor.chain_hash if predecessor is not None else None,
        staging_chain=chain,
        request_replay=request_replay,
        candidate_replay=predecessor.replay if predecessor is not None else None,
        requires_empty_tool_content_equivalence=(
            not same_replay_source(prefixes[predecessor.replay.item_count], predecessor.replay)
            if predecessor is not None
            else None
        ),
        root_reason=root_reason if predecessor is None else None,
    )


async def register_call_intent() -> None:
    """Record durable call intent before dispatch starts generation.

    ``begin_call`` is an optional sink extension.
    A dangling intent identifies a lost entry.
    Failure happens before generation and propagates to the caller.
    The harness can retry without spending inference compute.
    Sinks without ``begin_call`` cannot report a missing final entry this way.
    """
    context = _CAPTURE_CONTEXT.get()
    if context is not None and context.parent_resolution_mode == "source_history":
        begin = getattr(context.lineage_store, "begin_call", None)
        if begin is None or context.capture_admission is None:
            raise ValueError("Framework-owned capture requires durable call intents")
        try:
            await begin(context.capture_key, context.model_call_id, identity=context.identity)
        except RolloutRetiredError as error:
            raise CaptureAdmissionError(str(error)) from error
        context.intent_registered = True
        return
    if context is None or context.token_sink is None:
        return
    begin = getattr(context.token_sink, "begin_call", None)
    if begin is None:
        return
    await begin(context.capture_key, context.model_call_id, identity=context.identity)
    context.intent_registered = True


async def capture_engine_refusal(code: str | None) -> None:
    """Record that the engine refused the in-flight call before it generated anything.

    ``code`` is the error code the client received: ``context_length_exceeded`` for a prompt
    that does not fit the context window, ``None`` when the envelope carried no code.

    On the local capture path the sink's optional ``record_engine_refusal`` extension stores a
    ``EngineRefusalRecord`` and resolves the intent ``register_call_intent`` wrote, so the rollout
    freezes complete. The record carries the request-time lineage decision ``resolve_parent``
    made before dispatch (the call the refused request continued), so the builder can tell a
    refusal that followed the delivered chain from one on another branch. A sink without the
    extension leaves the intent dangling, and the rollout is masked as a lost call would be;
    that is logged once per worker.

    Under worker custody the ledger gets a failure row with ``ENGINE_REFUSED_CALL_REASON``.
    The call never reached the worker's staging, so the outcome is definite, unlike the
    uncommitted-call row the custody sweep would otherwise write; the sweep skips a call
    recorded here.

    This never raises. On the local capture path a refusal that cannot be recorded leaves the
    intent dangling, which masks the rollout; under worker custody the custody sweep writes the
    uncommitted-call row for the call instead. Either way the failure lands on the safe side.
    """
    context = _CAPTURE_CONTEXT.get()
    if context is None:
        return
    try:
        if context.external_staging:
            await _record_external_refusal(context)
            return
        if context.token_sink is None:
            return
        refuse = getattr(context.token_sink, "record_engine_refusal", None)
        if refuse is None:
            _note_missing_refuse_call(context)
            return
        resolution = context.parent_resolution
        match = resolution.match if resolution is not None else None
        await refuse(
            context.capture_key,
            model_call_id=context.model_call_id,
            code=code,
            parent_call_id=match.model_call_id if match is not None else None,
            parent_resolution=resolution.status if resolution is not None else None,
        )
        context.engine_refusal_recorded = True
    except TokenCaptureFrozenError:
        # The freeze sealed the verdict, as for a late ``put``; see ``commit_entry``.
        logger.warning(
            "The engine refusal of model call %s of rollout %s arrived after the capture was frozen; "
            "the refusal is not recorded.",
            context.model_call_id,
            context.capture_key,
        )
    except Exception:
        logger.warning(
            "Could not record the engine refusal of model call %s of rollout %s.",
            context.model_call_id,
            context.capture_key,
            exc_info=True,
        )


async def _record_external_refusal(context: CaptureContext) -> None:
    """Write the refusal as a definite ledger failure for an admitted worker-custody call.

    The ledger failure row carries the call id and ``ENGINE_REFUSED_CALL_REASON`` only: the
    staging wire models declare no column for the error code or for the request-time lineage, so
    a rollout rebuilt from staged records cannot tell a context-window refusal from an
    output-parameter one and reports no truncation verdict for it (NVIDIA-NeMo/Gym#4647 tracks
    carrying both). The row still names the call as one that served no completion, which the
    framework's receipt builder reads through ``UNSERVED_CALL_FAILURE_REASONS``.
    """
    ledger = context.lineage_store
    if context.capture_admission is None or context.committed or not isinstance(ledger, CaptureLedger):
        return
    await ledger.record_failure(
        context.capture_key, context.model_call_id, ENGINE_REFUSED_CALL_REASON, identity=context.identity
    )
    context.engine_refusal_recorded = True


def _note_missing_refuse_call(context: CaptureContext) -> None:
    """Warn once per worker that the sink cannot resolve a refused call's intent."""
    if not context.intent_registered:
        return
    with _STATS_LOCK:
        first = not _REFUSE_CALL_MISSING_NOTED[0]
        _REFUSE_CALL_MISSING_NOTED[0] = True
    if first:
        logger.warning(
            "Sink %s does not implement record_engine_refusal: a call the engine refuses leaves its intent "
            "dangling, and the rollout is masked by default (first seen on model call %s of rollout %s).",
            type(context.token_sink).__name__,
            context.model_call_id,
            context.capture_key,
        )


async def capture_tokens(
    response: Any,
    request_messages: list | None = None,
) -> None:
    """Record a ``TokenEntry`` from a complete model response.

    Accept a Pydantic model or dictionary.
    Return without work when no capture context exists.
    Mark local capture incomplete when required token ids are absent.
    Await the write before the model call returns.
    """
    context = _CAPTURE_CONTEXT.get()
    if context is None:
        return
    # Worker custody has already staged and committed through the external
    # response hook. It must never fall back to a local/no-op token sink.
    if context.external_staging:
        return
    # Guard response decoding and record validation.
    # Either failure leaves the rollout short one call.
    # Capture errors must not fail the model call.
    try:
        if hasattr(response, "model_dump"):
            payload = response.model_dump()
        elif isinstance(response, dict):
            payload = response
        else:
            await _capture_missing(context, f"the response is a {type(response).__name__}")
            return
        info = extract_token_fields(payload)
        if info is None:
            await _capture_missing(context, "the response carries no token ids")
            return
        # Keep content on the output items.
        # Store token arrays only on the entry.
        content_items, token_item_index = strip_token_fields(response_to_output_items(payload))
        # Reuse the parent selected before dispatch.
        # Resolve here only when the caller skipped the pre-dispatch step.
        if context.parent_resolution is None and request_messages is not None:
            await resolve_parent(request_messages)
        resolution = context.parent_resolution
        if resolution is None:
            resolution = LineageResolution(
                ParentResolutionStatus.UNRESOLVED,
                reason="not_attempted",
            )
        entry = TokenEntry(
            capture_key=context.capture_key,
            model_call_id=context.model_call_id,
            model=context.model or str(payload.get("model") or ""),
            prompt_token_ids=info["prompt_token_ids"],
            generation_token_ids=info["generation_token_ids"],
            generation_log_probs=info["generation_log_probs"],
            routed_experts=info.get("routed_experts"),
            # Preserve content for text-based training penalties.
            output_items=content_items,
            token_item_index=token_item_index,
            # Observe the served payload's own id; never mint one.
            # The Anthropic mapping reuses this id on its outer envelope,
            # so the recorded id matches what the client received in every dialect.
            response_id=str(payload.get("id") or "") or None,
            finish_reason=response_finish_reason(payload),
            created_at=time.time(),
            prefix_requested=context.prefix_requested,
            prefix_supplied=context.prefix_supplied,
        )
        if request_messages is not None:
            stamp_continuation(
                entry,
                list(request_messages),
                match_chat_tool_reasoning=context.match_chat_tool_reasoning,
                match_hermes_parallel_tool_ids=context.match_hermes_parallel_tool_ids,
            )
    except Exception:
        await _capture_failed(context, "build")
        return
    await commit_entry(entry, parent_resolution=resolution)


async def commit_entry(
    entry: TokenEntry,
    *,
    parent_resolution: LineageResolution | None = None,
) -> None:
    """Durably record a finished entry against the in-flight call.

    ``capture_tokens`` extracts arrays from a served response.
    Engine-side capture may already have those arrays.
    Engine-side callers can use this method directly.
    Return without work when no capture context exists.
    Capture failures mark the rollout incomplete.
    This method never fails the model call.
    """
    context = _CAPTURE_CONTEXT.get()
    if context is None:
        return
    if entry.capture_key != context.capture_key or entry.model_call_id != context.model_call_id:
        if await _mark_incomplete(context):
            logger.warning(
                "Training-token capture identity mismatch for model call %s of rollout %s.",
                context.model_call_id,
                context.capture_key,
            )
        return
    if context.token_sink is None:
        context.committed = True
        return
    # The identity comes from the capture context, which the model server built from its own configuration
    # and the request URL; an engine-side caller does not supply it.
    entry.agent_instance = context.agent_instance
    entry.agent_kind = context.agent_kind
    entry.model_ref = context.model_ref
    try:
        # Use the resolution decided before dispatch.
        # Engine-side callers may pass their own resolution.
        resolution = parent_resolution or context.parent_resolution
        if resolution is None:
            resolution = LineageResolution(
                ParentResolutionStatus.UNRESOLVED,
                reason="not_attempted",
            )
        # The digest always describes the full sequence.
        # Delta storage changes representation, not lineage identity.
        # The parent decision is persisted with the same sink write.
        cumulative = None
        if (
            context.delta_records
            and not entry.prompt_is_delta
            and resolution.status == ParentResolutionStatus.RESOLVED
            and resolution.match is not None
            and resolution.match.cumulative_token_ids
        ):
            parent_cum = list(resolution.match.cumulative_token_ids)
            prompt = list(entry.prompt_token_ids)
            # Store a suffix only when the prompt extends the exact parent tokens.
            # Otherwise retain the full prompt and preserve a safe reconstruction anchor.
            if len(prompt) >= len(parent_cum) and prompt[: len(parent_cum)] == parent_cum:
                cumulative = prompt + list(entry.generation_token_ids)
                entry.prompt_token_ids = prompt[len(parent_cum) :]
                entry.prompt_is_delta = True
        stamp_lineage(
            entry,
            resolution.match.model_call_id if resolution.match is not None else None,
            parent_resolution=resolution.status,
            cumulative=cumulative,
        )
        entry.parent_resolution_reason = resolution.reason or ""
        await context.token_sink.put(entry)
        context.committed = True
    except TokenCaptureFrozenError:
        # The rollout finished and its capture was frozen while this call was
        # still in flight (for example its harness was killed at a timeout
        # backstop). The freeze already judged completeness from the durable
        # intent ledger, so the verdict is sealed. Drop the late record.
        # Marking the rollout incomplete here would mutate the frozen state
        # and break conditional retirement of the snapshot finalize consumed.
        logger.warning(
            "Training-token capture for model call %s of rollout %s arrived after the capture "
            "was frozen or retired; the late record is dropped.",
            context.model_call_id,
            context.capture_key,
        )
    except Exception:
        await _capture_failed(context, "write")


async def _capture_failed(context: CaptureContext, stage: str) -> None:
    """Report a capture failure without letting it reach the model call.

    Bad token payloads must not fail the model call.
    Mark the rollout so consumers can mask the sample.
    Call this only from an ``except`` block.
    A call that arrives after its rollout was frozen or retired is a late call, not a capture failure.
    """
    if not await _mark_incomplete(context):
        return
    with _STATS_LOCK:
        _CAPTURE_FAILURES[0] += 1
        failures = _CAPTURE_FAILURES[0]
    if failures % 10 == 0:
        logger.error("Training-token capture has failed %d times in this worker.", failures)
    logger.warning(
        "Training-token capture failed to %s the record for model call %s of rollout %s.",
        stage,
        context.model_call_id,
        context.capture_key,
        exc_info=True,
    )


async def _capture_missing(context: CaptureContext, reason: str) -> None:
    """Mark the rollout when a call this process should have recorded produced nothing.

    A response with no token ids is a hole in the chain rather than traffic to skip.
    The builder reads the gap between one call's tokens and the next call's prompt as tool output.
    A skipped call's generated tokens then enter the next prompt with mask zero.
    Policy tokens would train as if the environment produced them.

    Two cases are not holes and are left alone.
    A committed call was recorded by another capture path.
    A context without a sink delegates completeness to external staging.
    """
    if context.committed or context.token_sink is None:
        return
    if await _mark_incomplete(context):
        logger.warning(
            "Training-token capture has no token ids for model call %s of rollout %s: %s.",
            context.model_call_id,
            context.capture_key,
            reason,
        )


async def _mark_incomplete(context: CaptureContext) -> bool:
    """Mark the rollout, or say loudly why it could not be marked.

    A missing ``mark_incomplete`` method can hide incomplete capture.
    Log that condition as an error.
    Return False when the call is late (its rollout was frozen or retired), so callers can stay quiet.
    """
    mark = getattr(context.token_sink, "mark_incomplete", None)
    if mark is None:
        logger.error(
            "Sink %s does not implement mark_incomplete. Rollout %s cannot be marked incomplete "
            "and may be trained on with a missing call.",
            type(context.token_sink).__name__,
            context.capture_key,
        )
        return True
    try:
        await mark(context.capture_key, context.model_call_id, identity=context.identity)
    except TokenCaptureFrozenError:
        # The rollout was frozen or retired while this call was in flight, for example an abandoned attempt's
        # late call. Its verdict is sealed, or nobody will read it, so there is nothing to mark.
        logger.warning(
            "Model call %s of rollout %s finished after the capture was frozen or retired; not marking it incomplete.",
            context.model_call_id,
            context.capture_key,
        )
        return False
    except Exception:
        logger.warning("Could not mark rollout %s incomplete.", context.capture_key, exc_info=True)
    return True
