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

"""Resolve the recorded call that a request continues.

A rollout can contain several model calls.
Training consumes their exact tokens as one contiguous sequence.
Request-time lineage identifies the earlier call that each request continues.

``assistant_fingerprint`` is the lookup key.
It hashes model-authored turns and ignores user and tool content added between calls.
``conversation_digest`` verifies the unchanged request context.
A digest mismatch rejects the claimed lineage before any parent tokens are reused.

The shared ``LineageResolver`` resolves entries already committed by ``TokenSink``.
``FileLineageStore`` tails the token JSONL through the token store's lock.
Each child receives its parent's cumulative tokens.
Downstream inference consumes those tokens to supply the exact prompt prefix.

Every supported record distinguishes a root, a resolved parent, and an unresolved boundary.
The builder uses token-prefix matching only when a verified parent is absent from the frozen snapshot.
It never uses prefix matching to cross an unresolved boundary.

A delivered chain contains exactly the tokens the policy emitted over the recorded context.
The hashes ignore reasoning and selected items that a harness may omit when it echoes model output.
These differences do not change the captured token sequence.
Ambiguous matches remain unresolved rather than risking tokens from the wrong call.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import orjson

from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.models.token_capture.fingerprint import (
    FINGERPRINT_VERSION,
    assistant_fingerprint,
    conversation_digest,
    echoed_tool_call_turn_fingerprints,
    tool_call_turn_fingerprint,
    trailing_assistant_turn,
)
from nemo_gym.models.token_capture.fingerprint import (
    canonicalize_tool_arguments as canonicalize_tool_arguments,
)
from nemo_gym.models.token_capture.lineage_scope import (
    LineageScopeKey,
    entry_lineage_scope,
    inherited_identity_columns,
    lineage_scope_key,
    row_lineage_scope,
    same_agent_other_server,
)
from nemo_gym.models.token_capture.protocols import (
    CaptureAdmissionError,
    LineageMatch,
    LineageResolution,
    RolloutRemovalPayload,
    RolloutRetiredError,
)
from nemo_gym.models.token_capture.reasoning import (
    capture_chat_tool_turns,
    capture_responses_turns,
    hermes_alias_lookup,
)
from nemo_gym.models.token_capture.records import CallIdentity, ParentResolutionStatus, TokenEntry, cumulative_tokens


if TYPE_CHECKING:
    from nemo_gym.models.token_capture.staging.records import CallRecord, CaptureLedgerCommit


logger = logging.getLogger(__name__)


def _log_late_write_dropped(rollout_id: str, model_call_id: str, staging_key: str | None = None) -> None:
    # A call that finished after its rollout was retired, such as one from an abandoned attempt or a request
    # the client had already retried. Nobody will read its row, so this is not an error.
    # The worker staged the call's tokens before the ledger refused the row, so no manifest names them;
    # the warning carries the staging key for the framework that has to remove them.
    if staging_key is None:
        logger.warning("Discarding the ledger row of model call %s: rollout %s is retired.", model_call_id, rollout_id)
        return
    logger.warning(
        "Discarding the ledger row of model call %s: rollout %s is retired. "
        "Its staged tokens (staging key %s) are in no manifest, so the framework must remove them.",
        model_call_id,
        rollout_id,
        staging_key,
    )


def _custody_columns(record: CallRecord, staging_chain: tuple[str, ...] | list[str] = ()) -> dict:
    """Return the ledger custody columns for one committed ``CallRecord``.

    ``_manifest_from_rows`` rebuilds the ``CallRecord`` from these columns, so
    the mapping must stay a lossless round trip.
    """
    return {
        "parent_call_id": record.parent_call_id,
        "staging_key": record.staging_key,
        "weight_version": record.weight_version,
        "prev_len": record.prev_len,
        "delta_len": record.delta_len,
        "cum_len": record.cum_len,
        "staging_digest": record.digest,
        "extras_digest": record.extras_digest,
        "mode": record.mode,
        "admitted_at": record.admitted_at,
        "staging_chain": list(staging_chain) if staging_chain else [],
        "chain_hash": record.chain_hash,
        "cumulative_hash": record.cumulative_hash,
        "response_id": record.response_id,
        "output_fingerprint": record.output_fingerprint or None,
        "continuation_fingerprint": record.continuation_fingerprint or None,
        "fingerprint_version": record.fingerprint_version,
        "replay": record.replay.model_dump(exclude={"schema_version"}) if record.replay is not None else None,
        "output_items": [item.model_dump(exclude={"schema_version"}) for item in record.output_items]
        if record.output_items is not None
        else None,
        "response_status": record.response_status,
        "finish_reason": record.finish_reason,
        "last_output_item": record.last_output_item,
        "root_reason": record.root_reason,
        "source_capture_key": record.source_capture_key,
        **CallIdentity(agent_instance=record.agent_instance, model_ref=record.model_ref).columns(),
    }


def _manifest_from_rows(capture_key: str, rows: list[dict]) -> dict:
    """Build the token-free ``RolloutManifest`` payload from ledger rows.

    Committed custody rows become ``CallRecord`` payloads; failure rows become
    ``failures`` entries. Lineage-only rows (local capture) carry no custody
    columns and are not part of a capture manifest.
    """
    # Deferred: staging.records pulls in the digest module; lineage stays light.
    from nemo_gym.models.token_capture.records import (
        LEDGER_ROW_MISSING_CHAIN_HASH_REASON,
        LEDGER_ROW_MISSING_RESPONSE_ID_REASON,
    )
    from nemo_gym.models.token_capture.staging.records import (
        CallRecord,
        ManifestFailure,
        RolloutManifest,
    )

    records = []
    failures = []
    # A failure row written without an identity inherits it from its call's intent row.
    identities = {id(row): columns for row, columns in zip(rows, inherited_identity_columns(rows))}
    refused = {row["model_call_id"] for row in rows if row.get("refused_before_generation")}
    completed = {row["model_call_id"] for row in rows if row.get("staging_key")} | refused
    attempted = list(dict.fromkeys(row["model_call_id"] for row in rows if row.get("intent")))
    # Keep refusals in the audit log, but require training custody only for calls that could generate.
    attempted = [call_id for call_id in attempted if call_id not in refused]
    pending = [row["model_call_id"] for row in rows if row.get("intent") and row["model_call_id"] not in completed]
    for row in rows:
        if row.get("intent"):
            continue
        identity = identities[id(row)]
        if row.get("failure_reason") is not None:
            failures.append(
                ManifestFailure(
                    model_call_id=str(row["model_call_id"]),
                    reason=str(row["failure_reason"]),
                    **identity,
                )
            )
        elif row.get("staging_key") is not None:
            if not row.get("response_id"):
                # A custody row without a served response id is a stamping
                # bug, not a tolerated legacy shape. Poison the rollout
                # (fail-closed) instead of crashing the manifest route.
                failures.append(
                    ManifestFailure(
                        model_call_id=str(row["model_call_id"]),
                        reason=LEDGER_ROW_MISSING_RESPONSE_ID_REASON,
                        **identity,
                    )
                )
                continue
            if not row.get("chain_hash") or not row.get("cumulative_hash"):
                # Same treatment for a custody row missing either chain digest:
                # without them the row cannot anchor verification.
                failures.append(
                    ManifestFailure(
                        model_call_id=str(row["model_call_id"]),
                        reason=LEDGER_ROW_MISSING_CHAIN_HASH_REASON,
                        **identity,
                    )
                )
                continue
            records.append(
                CallRecord(
                    model_call_id=str(row["model_call_id"]),
                    parent_call_id=row.get("parent_call_id"),
                    prev_len=int(row["prev_len"]),
                    delta_len=int(row["delta_len"]),
                    cum_len=int(row["cum_len"]),
                    weight_version=int(row["weight_version"]),
                    digest=str(row["staging_digest"]),
                    extras_digest=str(row["extras_digest"]),
                    staging_key=str(row["staging_key"]),
                    mode=str(row["mode"]),
                    chain_hash=str(row["chain_hash"]),
                    cumulative_hash=str(row["cumulative_hash"]),
                    response_id=str(row["response_id"]),
                    admitted_at=row.get("admitted_at"),
                    output_fingerprint=row.get("output_fingerprint") or None,
                    continuation_fingerprint=row.get("continuation_fingerprint") or None,
                    fingerprint_version=int(row.get("fingerprint_version") or 0),
                    replay=row.get("replay"),
                    output_items=row.get("output_items"),
                    response_status=row.get("response_status"),
                    last_output_item=row.get("last_output_item"),
                    root_reason=row.get("root_reason"),
                    # Set on rows a checkpoint restore carried over from an earlier attempt.
                    source_capture_key=row.get("source_capture_key"),
                    # A row written before the column existed reads as an unstated reason.
                    finish_reason=row.get("finish_reason") or None,
                    **identity,
                )
            )
    manifest = RolloutManifest(
        capture_key=capture_key,
        records=records,
        failures=failures,
        attempted_call_ids=attempted,
        pending_call_ids=pending,
    )
    return manifest.model_dump(mode="json")


def _rows_of_lineage_scope(rows: list[dict], scope: LineageScopeKey) -> list[dict]:
    """The rows of the calls of one lineage scope, with failure rows inheriting their intent's identity."""
    return [
        row
        for row, columns in zip(rows, inherited_identity_columns(rows))
        if "model_call_id" in row and row_lineage_scope(columns) == scope
    ]


def _intent_row(model_call_id: str, identity: CallIdentity | None) -> dict:
    return {"model_call_id": model_call_id, "intent": True, **(identity.columns() if identity is not None else {})}


def _failure_row(model_call_id: str, reason: str, identity: CallIdentity | None) -> dict:
    return {
        "model_call_id": model_call_id,
        "failure_reason": reason,
        **(identity.columns() if identity is not None else {}),
    }


def _validate_call_intent(rows: list[dict], model_call_id: str) -> None:
    if any(row.get("admissions_closed") for row in rows):
        raise CaptureAdmissionError("Capture admissions are closed for this rollout")
    if any(row.get("model_call_id") == model_call_id for row in rows):
        raise CaptureAdmissionError(f"Capture call ID already registered: {model_call_id}")


def _refusal_row(rows: list[dict], model_call_id: str, identity: CallIdentity | None = None) -> dict | None:
    row = {
        "model_call_id": model_call_id,
        "refused_before_generation": True,
        **(identity.columns() if identity is not None else {}),
    }
    existing = [r for r in rows if r.get("model_call_id") == model_call_id and not r.get("intent")]
    if existing == [row]:
        return None
    if existing or not any(r.get("model_call_id") == model_call_id and r.get("intent") for r in rows):
        raise ValueError(f"Cannot settle non-pending call as refused: {model_call_id}")
    return row


@dataclass
class LineageNode:
    call_id: str
    # ``None`` means the index is metadata-only.
    # A resolved match loads tokens from ``entry_offset``.
    cum_tokens: list[int] | None
    cum_len: int
    digest: str
    entry_offset: int = -1
    # These fields describe the request context sent for this call.
    # They exclude the model's response.
    # The item count is stable while the harness stays in one dialect.
    # A mid-rollout dialect switch can misalign it; verification then fails closed.
    context_len: int = 0
    context_digest: str = ""
    parent_call_id: str | None = None
    prompt_is_delta: bool = False
    staging_key: str = ""
    staging_chain: list[str] = field(default_factory=list)
    chain_hash: str = ""
    alias_lookup_fingerprint: str = ""
    alias_lookup_context_digest: str = ""
    match_responses_reasoning: bool | None = False
    finish_reason: str | None = None


def stamp_continuation(
    entry: TokenEntry,
    request_items: list[dict],
    *,
    match_chat_tool_reasoning: bool = False,
    match_responses_reasoning: bool | None = False,
    match_hermes_parallel_tool_ids: bool = False,
) -> TokenEntry:
    """Add compact lookup metadata before the token entry is committed."""
    output_items = list(entry.output_items)
    entry.continuation_fingerprint = assistant_fingerprint(list(request_items) + output_items)
    entry.match_responses_reasoning = match_responses_reasoning
    entry.parent_lookup_fingerprint = ""
    entry.alias_lookup_fingerprint = ""
    entry.alias_lookup_context_digest = ""
    if match_responses_reasoning:
        request_items = capture_responses_turns(request_items)
        entry.parent_lookup_fingerprint = assistant_fingerprint(request_items + capture_responses_turns(output_items))
    elif match_chat_tool_reasoning:
        raw_request, raw_output = request_items, output_items
        request_items = capture_chat_tool_turns(request_items)
        output_items = capture_chat_tool_turns(output_items)
        entry.parent_lookup_fingerprint = assistant_fingerprint(list(request_items) + output_items)
        if match_hermes_parallel_tool_ids:
            entry.alias_lookup_fingerprint, entry.alias_lookup_context_digest = hermes_alias_lookup(
                raw_request, raw_output, entry.parent_lookup_fingerprint
            )
    entry.continuation_context_len = len(request_items)
    entry.continuation_context_digest = conversation_digest(request_items)
    entry.fingerprint_version = FINGERPRINT_VERSION
    return entry


@dataclass
class RolloutLineage:
    """Keep an append-only per-rollout call index."""

    by_fingerprint: dict[str, list[str]] = field(default_factory=dict)
    by_call_id: dict[str, LineageNode] = field(default_factory=dict)
    # Full model-turn identity, ignoring only tool arguments. A known ID alone
    # must not attach additional, missing, or altered model output to a parent.
    by_tool_call_turn: dict[str, list[str]] = field(default_factory=dict)
    # Cache the cumulative token count for memory bounds.
    total_tokens: int = 0

    # A changed projection can otherwise turn a retry into a unique match for its grandparent.
    match_responses_reasoning_values: set[bool] = field(default_factory=set)

    def resolve_node(
        self, messages: list[dict], *, match_responses_reasoning: bool | None = False
    ) -> tuple[ParentResolutionStatus, "LineageNode | None", str]:
        """Return the parent decision without touching token arrays.

        Matching needs only fingerprints, digests, and lengths.
        The caller materializes tokens for the single winner.
        """
        # Chat and Messages use raw fingerprints. In a shared scope those can skip
        # an intervening Responses turn whose only output was reasoning or an empty reply.
        if (
            match_responses_reasoning is None
            and True in self.match_responses_reasoning_values
            and capture_responses_turns(messages) != messages
        ):
            return ParentResolutionStatus.UNRESOLVED, None, "match_responses_reasoning_mismatch"
        if match_responses_reasoning is not None and self.match_responses_reasoning_values - {
            match_responses_reasoning
        }:
            return ParentResolutionStatus.UNRESOLVED, None, "match_responses_reasoning_mismatch"
        return self._resolve_projected(capture_responses_turns(messages) if match_responses_reasoning else messages)

    def _resolve_projected(
        self, messages: list[dict], *, producer_projection: bool | None = None, after_context_len: int = -1
    ) -> tuple[ParentResolutionStatus, "LineageNode | None", str]:
        # When checking a different server, use each call's own projection. A server
        # can serve both native Responses and unprojected Chat or Messages calls.
        def eligible(node: LineageNode) -> bool:
            return producer_projection is None or (
                bool(node.match_responses_reasoning) == producer_projection and node.context_len > after_context_len
            )

        fingerprint = assistant_fingerprint(messages)
        if not fingerprint:
            return ParentResolutionStatus.ROOT, None, ""
        # dict.fromkeys: a call id indexed twice (e.g. by racing refreshes) is one candidate.
        call_ids = list(dict.fromkeys(self.by_fingerprint.get(fingerprint) or []))
        candidates = [
            node
            for call_id in call_ids
            if (node := self.by_call_id.get(call_id)) is not None
            and eligible(node)
            and self._continues(node, messages, fingerprint)
        ]
        reason = ""
        if not candidates:
            # Only arguments may differ, and every model item after the recorded
            # context must belong to the captured output turn.
            candidates = [node for node in self._candidates_by_tool_call_turn(messages) if eligible(node)]
            reason = "tool_call_turn"
        if len(candidates) > 1:
            # The learner uses the parent's finish reason to decide cutoff recovery.
            # Identical tokens alone cannot make a stopped and a truncated call interchangeable.
            identities = {(node.digest, node.cum_len, node.finish_reason) for node in candidates}
            if len(identities) == 1 and candidates[0].digest:
                candidates = [min(candidates, key=lambda node: node.call_id)]
        if len(candidates) != 1:
            return ParentResolutionStatus.UNRESOLVED, None, "no_match" if not candidates else "ambiguous"
        return ParentResolutionStatus.RESOLVED, candidates[0], reason

    def _candidates_by_tool_call_turn(self, messages: list[dict]) -> list["LineageNode"]:
        """Find complete output turns with unchanged context and only rewritten arguments.

        Candidates of every key the echoed turn can match are pooled, so the caller decides
        uniqueness over all of them (``echoed_tool_call_turn_fingerprints``).
        """
        return [
            node
            for key in echoed_tool_call_turn_fingerprints(trailing_assistant_turn(messages))
            for call_id in self.by_tool_call_turn.get(key) or []
            if (node := self.by_call_id.get(call_id)) is not None
            and self._continues(node, messages)
            # The context check covers the prefix, while the lookup covers only
            # the trailing turn. Account for every model item between them too.
            and key in echoed_tool_call_turn_fingerprints(messages[node.context_len :])
        ]

    def _index_tool_call_turn(self, call_id: str, response_items: list[dict]) -> None:
        """Index a newly admitted call's complete output, omitting only tool arguments."""
        key = tool_call_turn_fingerprint(response_items)
        if key:
            self.by_tool_call_turn.setdefault(key, []).append(call_id)

    def resolve(self, messages: list[dict], *, match_responses_reasoning: bool | None = False) -> LineageResolution:
        """Return the immutable parent decision for this request.

        A request without model-authored history is a root.
        A request with unverified history is unresolved.
        Calls with identical cumulative tokens and finish reasons resolve to the smallest call ID.
        """
        status, node, reason = self.resolve_node(messages, match_responses_reasoning=match_responses_reasoning)
        if status != ParentResolutionStatus.RESOLVED:
            return LineageResolution(status, reason=reason)
        if node.cum_tokens is None:
            raise ValueError("metadata-only lineage node requires caller-side materialization")
        return LineageResolution(
            ParentResolutionStatus.RESOLVED,
            reason=reason,
            match=LineageMatch(
                model_call_id=node.call_id,
                cumulative_token_ids=tuple(node.cum_tokens),
                digest=node.digest,
                staging_chain=tuple(node.staging_chain),
                prev_len=node.cum_len,
                chain_hash=node.chain_hash,
            ),
        )

    @staticmethod
    def _continues(node: LineageNode, messages: list[dict], lookup_fingerprint: str = "") -> bool:
        """Return whether this request extends the node's recorded context.

        The leading ``context_len`` items must match the recorded request.
        A rewritten or summarized context fails verification.
        Verification excludes the model response because dialects can echo it as different item counts.
        """
        context_digest = node.context_digest
        if lookup_fingerprint and lookup_fingerprint == node.alias_lookup_fingerprint:
            context_digest = node.alias_lookup_context_digest
        if not context_digest:
            # Fail closed when no context digest is available.
            return False
        if len(messages) < node.context_len:
            return False
        return conversation_digest(messages[: node.context_len]) == context_digest

    def _index_fingerprints(self, node: LineageNode, fingerprint: str) -> None:
        for key in (fingerprint, node.alias_lookup_fingerprint):
            if key:
                self.by_fingerprint.setdefault(key, []).append(node.call_id)

    def add_entry(self, entry: TokenEntry, *, store_tokens: bool = True, entry_offset: int = -1) -> None:
        """Index lookup metadata carried by one committed token entry.

        ``store_tokens=False`` keeps token arrays in the durable log.
        """
        lookup_fingerprint = entry.parent_lookup_fingerprint or entry.continuation_fingerprint
        if entry.fingerprint_version is not None and entry.fingerprint_version != FINGERPRINT_VERSION:
            # A different algorithm produced this fingerprint; matching it would be luck.
            return
        if entry.fingerprint_version is not None and entry.match_responses_reasoning is not None:
            self.match_responses_reasoning_values.add(entry.match_responses_reasoning)
        if not lookup_fingerprint:
            return
        if getattr(entry, "prompt_is_delta", False) and store_tokens:
            # A memory-only index cannot reconstruct a delta chain.
            raise ValueError("delta records require a durable-log-backed lineage store")
        node = LineageNode(
            call_id=entry.model_call_id,
            finish_reason=entry.finish_reason,
            match_responses_reasoning=entry.match_responses_reasoning,
            cum_tokens=cumulative_tokens(entry) if store_tokens else None,
            cum_len=entry.cum_len if entry.cum_len is not None else len(cumulative_tokens(entry)),
            digest=entry.digest or "",
            entry_offset=entry_offset,
            context_len=entry.continuation_context_len,
            context_digest=entry.continuation_context_digest,
            parent_call_id=entry.parent_call_id,
            prompt_is_delta=entry.prompt_is_delta,
            alias_lookup_fingerprint=entry.alias_lookup_fingerprint,
            alias_lookup_context_digest=entry.alias_lookup_context_digest,
        )
        previous = self.by_call_id.get(entry.model_call_id)
        if previous is not None:
            if previous != node:
                raise ValueError(f"conflicting lineage record for model call {entry.model_call_id}")
            return
        self.total_tokens += node.cum_len
        self.by_call_id[entry.model_call_id] = node
        self._index_fingerprints(node, lookup_fingerprint)
        output = list(entry.output_items or [])
        self._index_tool_call_turn(
            entry.model_call_id, capture_responses_turns(output) if entry.match_responses_reasoning else output
        )

    def record(
        self,
        call_id: str,
        messages: list[dict],
        cum_tokens: list[int],
        digest: str,
        context_len: int | None = None,
        *,
        staging_key: str = "",
        parent_staging_chain: list[str] | None = None,
        cum_len: int | None = None,
        chain_hash: str = "",
        alias_lookup_fingerprint: str = "",
        alias_lookup_context_digest: str = "",
        match_responses_reasoning: bool | None = False,
        finish_reason: str | None = None,
    ) -> None:
        """Index a completed call by its continuation fingerprint.

        ``context_len`` counts the request items before the model response.
        The default assumes one synthesized response item. Multi-item responses
        (for example, text plus tool calls) must pass the request item count explicitly
        so the fallback indexes the complete output turn.
        ``cum_len`` must be passed explicitly for token-free custody rows,
        where ``cum_tokens`` is empty; a child's ``prev_len`` reads it.
        """
        node = LineageNode(
            call_id=call_id,
            cum_tokens=list(cum_tokens),
            finish_reason=finish_reason,
            match_responses_reasoning=match_responses_reasoning,
            cum_len=cum_len if cum_len is not None else len(cum_tokens),
            digest=digest,
            context_len=context_len if context_len is not None else max(len(messages or []) - 1, 0),
            context_digest=conversation_digest(
                (messages or [])[: context_len if context_len is not None else max(len(messages or []) - 1, 0)]
            ),
            staging_key=staging_key,
            staging_chain=list(parent_staging_chain) if parent_staging_chain else [],
            chain_hash=chain_hash,
            alias_lookup_fingerprint=alias_lookup_fingerprint,
            alias_lookup_context_digest=alias_lookup_context_digest,
        )
        previous = self.by_call_id.get(call_id)
        if previous is not None:
            if previous != node:
                raise ValueError(f"conflicting lineage record for model call {call_id}")
            return
        self.total_tokens += node.cum_len
        self.by_call_id[call_id] = node
        if match_responses_reasoning is not None:
            self.match_responses_reasoning_values.add(match_responses_reasoning)
        self._index_fingerprints(node, assistant_fingerprint(messages))
        self._index_tool_call_turn(call_id, list((messages or [])[node.context_len :]))


MODEL_SERVER_CHANGED_REASON = "model_server_changed"
# The root reason of a request that carries model turns when its lineage scope has made no call: the turns are
# input the caller supplied, such as another agent instance's transcript, not this lineage scope's earlier output.
FIRST_CALL_REASON = "first_call"


def resolve_within_lineage_scope(
    lineages: Mapping[LineageScopeKey, RolloutLineage],
    scope: LineageScopeKey,
    request_items: list[dict],
    *,
    match_responses_reasoning: bool | None = False,
) -> tuple[ParentResolutionStatus, LineageNode | None, str]:
    """Resolve a request's parent among its own lineage scope's calls only.

    A request whose latest matching turn was served by another model server for the same agent instance is a root
    with reason ``model_server_changed``: its context is the other server's output, which this server's
    tokens cannot continue.
    """
    lineage = lineages.get(scope) or RolloutLineage()
    status, node, reason = lineage.resolve_node(request_items, match_responses_reasoning=match_responses_reasoning)
    # A default lookup can silently skip a reasoning-only or empty response
    # and match an older local turn. Check for a more recent, verified producer
    # before allowing that prefix to be spliced.
    local_miss = reason == "no_match"
    if not local_miss and (match_responses_reasoning or status == ParentResolutionStatus.UNRESOLVED):
        return status, node, reason
    projected = None
    for other, other_lineage in lineages.items():
        if not same_agent_other_server(scope, other) or len(other_lineage.match_responses_reasoning_values) > 1:
            continue
        if True in other_lineage.match_responses_reasoning_values:
            if projected is None:
                projected = capture_responses_turns(request_items)
            if local_miss or projected != request_items:
                other_status, producer, other_reason = other_lineage._resolve_projected(
                    projected, producer_projection=True, after_context_len=node.context_len if node else -1
                )
                if producer is not None:
                    return ParentResolutionStatus.ROOT, None, MODEL_SERVER_CHANGED_REASON
                if other_reason == "ambiguous" and node is not None:
                    return other_status, None, other_reason
        if local_miss:
            _, producer, _ = other_lineage._resolve_projected(request_items, producer_projection=False)
            if producer is not None:
                return ParentResolutionStatus.ROOT, None, MODEL_SERVER_CHANGED_REASON
    return status, node, reason


class LineageIndex:
    """Bound worker-local lineage by rollout and cumulative token counts.

    This index backs the single-worker fallback.
    Shared stores provide cross-worker visibility.
    Each rollout keeps one ``RolloutLineage`` per lineage scope (agent instance and model server), so parent search
    never crosses agent instances; the lineage scopes of a rollout count once against ``max_rollouts``.
    Eviction removes the oldest rollout with all its lineage scopes.
    An evicted parent leaves later continuations unresolved and the builder masks them.
    The only live rollout is never evicted.
    """

    def __init__(self, max_rollouts: int = 512, max_tokens: int = 8_000_000) -> None:
        self._max_rollouts = max_rollouts
        self._max_tokens = max_tokens
        self._rollouts: dict[str, dict[LineageScopeKey, RolloutLineage]] = {}

    def for_rollout(self, rollout_id: str, scope: LineageScopeKey = (None, None)) -> RolloutLineage:
        return self.lineage_scopes(rollout_id).setdefault(scope, RolloutLineage())

    def lineage_scopes(self, rollout_id: str) -> dict[LineageScopeKey, RolloutLineage]:
        """Every lineage scope's lineage of one rollout, creating the rollout if needed."""
        scopes = self._rollouts.get(rollout_id)
        if scopes is None:
            scopes = {}
            self._rollouts[rollout_id] = scopes
        self._evict()
        return scopes

    def _evict(self) -> None:
        # Check after every access because existing rollouts can grow.
        while self._rollouts and (len(self._rollouts) > self._max_rollouts or self.total_tokens > self._max_tokens):
            oldest = next(iter(self._rollouts))
            # Never evict the only rollout.
            if len(self._rollouts) == 1:
                return
            self._rollouts.pop(oldest)

    @property
    def total_tokens(self) -> int:
        return sum(lineage.total_tokens for scopes in self._rollouts.values() for lineage in scopes.values())

    def drop(self, rollout_id: str) -> None:
        """Release a rollout's lineage early.

        Gym's model server has no rollout-completion signal.
        An in-process framework can call this when it retires the records.
        """
        self._rollouts.pop(rollout_id, None)

    def clear(self) -> None:
        self._rollouts.clear()

    def __len__(self) -> int:
        return len(self._rollouts)


class InMemoryLineageStore:
    """Reference resolver for in-process framework backends and tests.

    Production wiring uses ``FileLineageStore`` when a token store exists.
    Its index is memory-only.
    Eviction or restart leaves affected continuations unresolved.
    It cannot tell an evicted rollout from a lineage scope that never called, so it does not root a
    lineage scope's first call with ``first_call``: a request that carries model turns it cannot match
    stays unresolved.
    That failure mode is safe but can mask otherwise usable rollouts.
    Multi-worker deployments require a shared ``LineageResolver``.
    The resolution index evicts rollouts under memory bounds, so this store
    cannot serve as an external-staging capture ledger (completeness would
    break); it remains for unit tests and single-worker development. Its
    ledger rows are kept in a separate unbounded map so ledger unit tests see
    file-store semantics.
    """

    def __init__(self, max_rollouts: int = 512, max_tokens: int = 8_000_000) -> None:
        self.index = LineageIndex(max_rollouts=max_rollouts, max_tokens=max_tokens)
        self._ledgers: dict[str, list[dict]] = {}
        self._retired: set[str] = set()
        self._started: set[str] = set()

    async def resolve(
        self,
        rollout_id: str,
        request_items: list[dict],
        *,
        identity: CallIdentity,
        match_responses_reasoning: bool | None = False,
    ) -> LineageResolution:
        scope = lineage_scope_key(identity)
        scopes = self.index.lineage_scopes(rollout_id)
        status, node, reason = resolve_within_lineage_scope(
            scopes, scope, request_items, match_responses_reasoning=match_responses_reasoning
        )
        if status == ParentResolutionStatus.RESOLVED:
            return self.index.for_rollout(rollout_id, scope).resolve(
                request_items, match_responses_reasoning=match_responses_reasoning
            )
        return LineageResolution(status, reason=reason)

    async def put(self, entry: TokenEntry) -> None:
        """Publish one committed entry to the worker-local index."""
        self.index.for_rollout(entry.capture_key, entry_lineage_scope(entry)).add_entry(entry)

    def is_process_shared(self) -> bool:
        return False

    async def begin_call(self, rollout_id: str, model_call_id: str, *, identity: CallIdentity | None = None) -> None:
        """Register one unique call before dispatch; independent calls may overlap."""
        if rollout_id in self._retired:
            raise RolloutRetiredError(f"rollout {rollout_id} is retired")
        rows = self._ledgers.setdefault(rollout_id, [])
        _validate_call_intent(rows, model_call_id)
        rows.append(_intent_row(model_call_id, identity))

    async def refuse_call(self, rollout_id: str, model_call_id: str, *, identity: CallIdentity | None = None) -> None:
        """Settle an acknowledged refusal without erasing its audit record."""
        if rollout_id in self._retired:
            raise RolloutRetiredError(f"rollout {rollout_id} is retired")
        rows = self._ledgers.setdefault(rollout_id, [])
        row = _refusal_row(rows, model_call_id, identity)
        if row is not None:
            rows.append(row)

    async def close_admissions(self, rollout_id: str) -> dict:
        """Stop new calls idempotently; admitted calls may still commit."""
        if rollout_id in self._retired:
            raise RolloutRetiredError(f"rollout {rollout_id} is retired")
        rows = self._ledgers.setdefault(rollout_id, [])
        if not any(row.get("admissions_closed") for row in rows):
            rows.append({"admissions_closed": True})
        return _manifest_from_rows(rollout_id, rows)

    async def record(self, commit: CaptureLedgerCommit) -> None:
        # Custody rows are token-free (mirrors FileLineageStore): the chain
        # hash covers continuity, so the index keeps tokens only for
        # lineage-only local-capture rows that inject prompt prefixes.
        record = commit.record
        if commit.capture_key in self._retired:
            _log_late_write_dropped(commit.capture_key, record.model_call_id, record.staging_key)
            return
        rows = self._ledgers.setdefault(commit.capture_key, [])
        row = {"model_call_id": record.model_call_id, **_custody_columns(record, commit.staging_chain)}
        if commit.match_responses_reasoning is not False:
            row["match_responses_reasoning"] = commit.match_responses_reasoning
        if commit.alias_lookup_fingerprint:
            row["alias_lookup_fingerprint"] = commit.alias_lookup_fingerprint
            row["alias_lookup_context_digest"] = commit.alias_lookup_context_digest
        # Write-once per model call (CaptureLedger contract): an identical
        # replay is a no-op, any differing field is a conflict. Checked on the
        # full custody row, not just the columns the lineage index keeps.
        existing = next(
            (r for r in rows if r.get("model_call_id") == record.model_call_id and not r.get("intent")), None
        )
        if existing is not None:
            if existing != row:
                raise ValueError(f"conflicting lineage record for model call {record.model_call_id}")
            return
        if record.fingerprint_version == FINGERPRINT_VERSION:
            self.index.for_rollout(commit.capture_key, row_lineage_scope(row)).record(
                record.model_call_id,
                list(commit.request_items) + list(commit.response_items),
                [],
                record.cumulative_hash,
                context_len=len(commit.request_items),
                staging_key=record.staging_key,
                parent_staging_chain=list(commit.staging_chain),
                cum_len=record.cum_len,
                chain_hash=record.chain_hash,
                match_responses_reasoning=commit.match_responses_reasoning,
                finish_reason=record.finish_reason,
                alias_lookup_fingerprint=commit.alias_lookup_fingerprint or "",
                alias_lookup_context_digest=commit.alias_lookup_context_digest or "",
            )
        rows.append(row)

    async def record_failure(
        self, capture_key: str, model_call_id: str, reason: str, *, identity: CallIdentity | None = None
    ) -> None:
        if capture_key in self._retired:
            _log_late_write_dropped(capture_key, model_call_id)
            return
        rows = self._ledgers.setdefault(capture_key, [])
        row = _failure_row(model_call_id, reason, identity)
        if not any(existing == row for existing in rows):
            rows.append(row)

    async def manifest(self, capture_key: str) -> dict:
        if capture_key in self._retired:
            raise RolloutRetiredError(f"rollout {capture_key} is retired")
        return _manifest_from_rows(capture_key, list(self._ledgers.get(capture_key) or []))

    async def has_rows(self, rollout_id: str, *, identity: CallIdentity) -> bool:
        scope = lineage_scope_key(identity)
        if _rows_of_lineage_scope(self._ledgers.get(rollout_id) or [], scope):
            return True
        if rollout_id in self._retired:
            raise RolloutRetiredError(f"rollout {rollout_id} is retired")
        return bool(self.index.lineage_scopes(rollout_id).get(scope, RolloutLineage()).by_call_id)

    async def retire(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        from nemo_gym.models.token_capture.store import validate_capture_keys

        capture_keys = validate_capture_keys(capture_keys)
        self._retired.update(capture_keys)
        return self._remove(capture_keys)

    async def delete(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        from nemo_gym.models.token_capture.store import validate_capture_keys

        capture_keys = validate_capture_keys(capture_keys)
        self._retired.difference_update(capture_keys)
        return self._remove(capture_keys)

    def _remove(self, capture_keys: list[str]) -> RolloutRemovalPayload:
        removed, absent = [], []
        for rollout_id in capture_keys:
            (removed if self._ledgers.pop(rollout_id, None) is not None else absent).append(rollout_id)
            self._started.discard(rollout_id)
            self.index.drop(rollout_id)
        return {"removed": removed, "absent": absent}

    def mark_started(self, rollout_id: str) -> None:
        """Record that a restored attempt has started; see ``FileLineageStore.mark_started``."""
        if rollout_id not in self._retired:
            self._started.add(rollout_id)

    async def delete_unstarted(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        """Delete the rollouts no ``mark_started`` names; see ``FileLineageStore.delete_unstarted``."""
        from nemo_gym.models.token_capture.store import validate_capture_keys

        return await self.delete([key for key in validate_capture_keys(capture_keys) if key not in self._started])

    async def close(self) -> None:
        self.index.clear()
        self._ledgers.clear()
        self._retired.clear()
        self._started.clear()


class IncrementalLineageStore:
    """Base class for lineage resolvers over any committed-entry backend.

    An external backend implements two hooks.
    It inherits Gym's matcher, bounded index, locking, and token materialization.
    Hash-for-hash agreement is the wire contract.
    The backend remains the source of truth when cache rows are evicted.
    A resolved match loads only the winning call's token chain.

    Required hooks:
      ``_fetch_new_entries(rollout_id, cursor)`` -> ``(items, new_cursor)`` where
        ``items`` is ``[(TokenEntry, ref), ...]`` in commit order since ``cursor``
        (``None`` means from the beginning) and ``ref`` is any handle that
        ``_load_entry`` can use later (byte offset, KV key, ...). Raise
        ``CursorReset`` when the cursor no longer describes the backend (file
        rotated, namespace recreated); the base refetches from the beginning.
      ``_load_entry(rollout_id, ref)`` -> ``TokenEntry`` for one committed record.

    Optional hooks:
      ``_load_entries(rollout_id, refs)`` — batch-load one parent chain
        (default: call ``_load_entry`` for each reference).
      ``_read_locked(rollout_id)`` — context manager held around fetch+resolve
        for backends with a read-lock discipline (default: no lock).
      ``is_process_shared()`` — default ``True``; an external backend exists to
        be shared, and the multi-worker startup check trusts this answer.
    """

    class CursorReset(Exception):
        """The stored cursor no longer describes the backend; refetch from scratch."""

    def __init__(self, *, max_cached_rollouts: int = 65536, max_cached_tokens: int = 8_000_000) -> None:
        import threading

        if max_cached_rollouts < 1:
            raise ValueError("max_cached_rollouts must be positive")
        if max_cached_tokens < 1:
            raise ValueError("max_cached_tokens must be positive")
        # (cursor, refs, lineages): one lineage per lineage scope (agent instance, model server), at index 2 for
        # diagnostics/tooling. A rollout's lineage scopes share one cache row, so they count once against the bound.
        self._cache: dict[str, tuple[Any, dict[str, Any], dict[LineageScopeKey, RolloutLineage]]] = {}
        self._max_cached_rollouts = max_cached_rollouts
        # Keep only the latest materialized parent for each rollout.
        # The global token bound avoids recreating full-record memory growth.
        self._materialized: dict[str, tuple[str, tuple[int, ...]]] = {}
        self._materialized_tokens = 0
        self._max_cached_tokens = max_cached_tokens
        self._cache_guard = threading.Lock()
        # Fixed lock striping bounds synchronization metadata.
        # Hash collisions only serialize unrelated rollouts.
        self._rollout_locks = tuple(threading.Lock() for _ in range(256))

    # -- hooks ----------------------------------------------------------------
    def _fetch_new_entries(self, rollout_id: str, cursor: Any) -> tuple[list[tuple[TokenEntry, Any]], Any]:
        raise NotImplementedError

    def _load_entry(self, rollout_id: str, ref: Any) -> TokenEntry:
        raise NotImplementedError

    def _load_entries(self, rollout_id: str, refs: list[Any]) -> list[TokenEntry]:
        """Load several committed entries.

        Backends can override this hook to fetch a parent chain in one operation.
        """
        return [self._load_entry(rollout_id, ref) for ref in refs]

    def _read_locked(self, rollout_id: str):
        from contextlib import nullcontext

        return nullcontext()

    # -- shared machinery -----------------------------------------------------
    def _rollout_lock(self, rollout_id: str):
        return self._rollout_locks[hash(rollout_id) % len(self._rollout_locks)]

    def _cache_put(
        self, rollout_id: str, value: tuple[Any, dict[str, Any], dict[LineageScopeKey, RolloutLineage]]
    ) -> None:
        """Insert or touch a cache row with LRU semantics.

        Reinsert a touched row so dictionary order tracks recency.
        Eviction only requires a later backend refetch.
        """
        with self._cache_guard:
            self._cache.pop(rollout_id, None)
            self._cache[rollout_id] = value
            while len(self._cache) > self._max_cached_rollouts:
                oldest = next(iter(self._cache))
                if oldest == rollout_id:
                    break
                self._cache.pop(oldest)
                materialized = self._materialized.pop(oldest, None)
                if materialized is not None:
                    self._materialized_tokens -= len(materialized[1])

    def _cached_materialized(self, rollout_id: str) -> tuple[str, tuple[int, ...]] | None:
        with self._cache_guard:
            return self._materialized.get(rollout_id)

    def _remember_materialized(self, rollout_id: str, call_id: str, tokens: tuple[int, ...]) -> None:
        with self._cache_guard:
            previous = self._materialized.pop(rollout_id, None)
            if previous is not None:
                self._materialized_tokens -= len(previous[1])
            if len(tokens) > self._max_cached_tokens:
                return
            self._materialized[rollout_id] = (call_id, tokens)
            self._materialized_tokens += len(tokens)
            while self._materialized_tokens > self._max_cached_tokens:
                oldest = next(iter(self._materialized))
                evicted = self._materialized.pop(oldest)
                self._materialized_tokens -= len(evicted[1])

    def _refresh(self, rollout_id: str) -> tuple[dict[str, Any], dict[LineageScopeKey, RolloutLineage]]:
        with self._cache_guard:
            cached = self._cache.get(rollout_id)
        cursor, refs, lineages = cached if cached is not None else (None, {}, {})
        try:
            items, cursor = self._fetch_new_entries(rollout_id, cursor)
        except IncrementalLineageStore.CursorReset:
            refs, lineages = {}, {}
            items, cursor = self._fetch_new_entries(rollout_id, None)
        for entry, ref in items:
            refs[entry.model_call_id] = ref
            # Metadata-only: tokens stay in the backend behind ``ref``.
            lineages.setdefault(entry_lineage_scope(entry), RolloutLineage()).add_entry(
                entry, store_tokens=False, entry_offset=ref if isinstance(ref, int) else -1
            )
        self._cache_put(rollout_id, (cursor, refs, lineages))
        return refs, lineages

    def _materialize(
        self, rollout_id: str, node: LineageNode, refs: dict[str, Any], lineage: RolloutLineage
    ) -> tuple[int, ...]:
        """Load one RESOLVED parent's cumulative tokens from the backend.

        Read the chain in one batch and append each token segment once.
        Digest verification makes stale references fail closed.
        """
        from nemo_gym.models.token_capture.records import compute_digest

        # Metadata carries enough lineage to collect every backend reference before loading tokens.
        cached = self._cached_materialized(rollout_id)
        chain: list[LineageNode] = []
        seen: set[str] = set()
        current = node
        cached_tokens: tuple[int, ...] | None = None
        while True:
            if cached is not None and current.call_id == cached[0]:
                cached_tokens = cached[1]
                break
            if current.call_id in seen:
                raise ValueError(f"delta chain for {node.call_id} contains a cycle")
            if len(chain) >= 10_000:
                raise ValueError(f"delta chain for {node.call_id} exceeds sane depth")
            seen.add(current.call_id)
            chain.append(current)
            if not current.prompt_is_delta:
                break
            if not current.parent_call_id:
                raise ValueError(f"delta record {current.call_id} has no parent call id")
            parent = lineage.by_call_id.get(current.parent_call_id)
            if parent is None:
                raise ValueError(f"delta record {current.call_id} has no indexed parent")
            current = parent

        ordered_nodes = list(reversed(chain))
        missing_ref = next((item.call_id for item in ordered_nodes if item.call_id not in refs), None)
        if missing_ref is not None:
            raise ValueError(f"lineage node for {missing_ref} has no backend ref")
        entries = (
            self._load_entries(rollout_id, [refs[item.call_id] for item in ordered_nodes]) if ordered_nodes else []
        )

        tokens = list(cached_tokens or ())
        for expected, entry in zip(ordered_nodes, entries, strict=True):
            if entry.model_call_id != expected.call_id:
                raise ValueError(f"ref for {expected.call_id} points at {entry.model_call_id}")
            if entry.prompt_is_delta != expected.prompt_is_delta:
                raise ValueError(f"metadata for {expected.call_id} disagrees with its stored entry")
            tokens.extend(entry.prompt_token_ids)
            tokens.extend(entry.generation_token_ids)
        if node.digest and compute_digest(tokens) != node.digest:
            raise ValueError(f"materialized tokens for {node.call_id} fail their digest")
        materialized = tuple(tokens)
        self._remember_materialized(rollout_id, node.call_id, materialized)
        return materialized

    async def resolve(
        self,
        rollout_id: str,
        request_items: list[dict],
        *,
        identity: CallIdentity,
        match_responses_reasoning: bool | None = False,
    ) -> LineageResolution:
        return await asyncio.to_thread(
            self._resolve,
            rollout_id,
            request_items,
            lineage_scope_key(identity),
            match_responses_reasoning=match_responses_reasoning,
        )

    def _resolve(
        self,
        rollout_id: str,
        request_items: list[dict],
        scope: LineageScopeKey,
        *,
        match_responses_reasoning: bool | None = False,
    ) -> LineageResolution:
        return self._resolve_entries(
            rollout_id, request_items, scope, match_responses_reasoning=match_responses_reasoning
        )[0]

    def _resolve_entries(
        self,
        rollout_id: str,
        request_items: list[dict],
        scope: LineageScopeKey,
        *,
        match_responses_reasoning: bool | None = False,
    ) -> tuple[LineageResolution, bool]:
        """Resolve among the lineage scope's committed entries; also return whether the lineage scope has any."""
        with self._rollout_lock(rollout_id), self._read_locked(rollout_id):
            refs, lineages = self._refresh(rollout_id)
            status, node, reason = resolve_within_lineage_scope(
                lineages, scope, request_items, match_responses_reasoning=match_responses_reasoning
            )
            if status != ParentResolutionStatus.RESOLVED:
                return LineageResolution(status, reason=reason), scope in lineages
            lineage = lineages[scope]
            tokens = (
                node.cum_tokens if node.cum_tokens is not None else self._materialize(rollout_id, node, refs, lineage)
            )
            return LineageResolution(
                ParentResolutionStatus.RESOLVED,
                reason=reason,
                match=LineageMatch(
                    model_call_id=node.call_id,
                    cumulative_token_ids=tuple(tokens),
                    digest=node.digest,
                ),
            ), True

    def is_process_shared(self) -> bool:
        return True

    async def close(self) -> None:
        with self._cache_guard:
            self._cache.clear()
            self._materialized.clear()
            self._materialized_tokens = 0


_LEDGER_SUFFIX = ".lineage.jsonl"
_STARTED_SUFFIX = ".lineage.started"
# Every per-attempt capture file but the lock, which every process touching the key must keep sharing.
_CAPTURE_FILE_SUFFIXES = (
    _LEDGER_SUFFIX,
    _STARTED_SUFFIX,
    ".lineage.retired",
    ".tokens.jsonl",
    ".tokens.state.json",
    ".tokens.intents",
    ".tokens.incomplete",
)


class FileLineageStore(IncrementalLineageStore):
    """Resolve lineage from the token JSONL committed by ``TokenCaptureStore``.

    The reference ``IncrementalLineageStore`` backend: cursor = (inode, offset),
    ref = byte offset, reads under the store's shared flock so a committed
    ``put`` is immediately visible.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        max_cached_rollouts: int = 65536,
        max_cached_tokens: int = 8_000_000,
    ) -> None:
        from nemo_gym.models.token_capture.store import TokenCaptureStore

        super().__init__(max_cached_rollouts=max_cached_rollouts, max_cached_tokens=max_cached_tokens)
        self._store = TokenCaptureStore(root)
        # The capture-ledger rows live beside the token JSONL. Each worker
        # caches parsed rows through its last byte offset; locked appends
        # provide read-after-write visibility across workers.
        self._ledger_root = Path(root)
        self._ledger_root.mkdir(parents=True, exist_ok=True)
        self._ledger_cache: dict[str, tuple[int, int, list[dict]]] = {}

    def _read_locked(self, rollout_id: str):
        return self._store._locked(rollout_id, shared=True)

    def _fetch_new_entries(self, rollout_id: str, cursor: Any) -> tuple[list[tuple[TokenEntry, Any]], Any]:
        path = self._store.path_for(rollout_id)
        if not path.exists():
            if cursor is not None:
                raise IncrementalLineageStore.CursorReset
            return [], None
        file_stat = path.stat()
        inode, offset = cursor if cursor is not None else (file_stat.st_ino, 0)
        if inode != file_stat.st_ino or offset < 0 or offset > file_stat.st_size:
            raise IncrementalLineageStore.CursorReset
        items: list[tuple[TokenEntry, Any]] = []
        if offset < file_stat.st_size:
            with path.open("rb") as handle:
                handle.seek(offset)
                while True:
                    line_offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    payload = line.strip()
                    if not payload:
                        continue
                    items.append((TokenEntry.model_validate(orjson.loads(payload)), line_offset))
                offset = handle.tell()
        return items, (inode, offset)

    def _load_entry(self, rollout_id: str, ref: Any) -> TokenEntry:
        with self._store.path_for(rollout_id).open("rb") as handle:
            handle.seek(ref)
            return TokenEntry.model_validate(orjson.loads(handle.readline()))

    def _load_entries(self, rollout_id: str, refs: list[Any]) -> list[TokenEntry]:
        entries = []
        with self._store.path_for(rollout_id).open("rb") as handle:
            for ref in refs:
                handle.seek(ref)
                entries.append(TokenEntry.model_validate(orjson.loads(handle.readline())))
        return entries

    # --- CaptureLedger surface -------------------------------------------
    # External staging commits token-free custody rows through ``record``
    # instead of TokenEntry JSONL, so resolution falls back to those rows
    # when the incremental entry index has no match.

    def _ledger_path(self, rollout_id: str) -> Path:
        from nemo_gym.models.token_capture.store import validate_rollout_id

        return self._ledger_root / f"{validate_rollout_id(rollout_id)}{_LEDGER_SUFFIX}"

    def _retired_path(self, rollout_id: str) -> Path:
        # Present while the rollout is retired: its writes are discarded. ``delete`` removes it.
        from nemo_gym.models.token_capture.store import validate_rollout_id

        return self._ledger_root / f"{validate_rollout_id(rollout_id)}.lineage.retired"

    def _started_path(self, rollout_id: str) -> Path:
        # Present once a restored attempt has started on any server sharing this ledger.
        # Removed with the ledger, by retire and delete alike.
        from nemo_gym.models.token_capture.store import validate_rollout_id

        return self._ledger_root / f"{validate_rollout_id(rollout_id)}{_STARTED_SUFFIX}"

    def _is_retired(self, rollout_id: str) -> bool:
        # Call with the rollout's lock held, only when its ledger is empty or missing, or when the calling
        # lineage scope has no row in it. ``retire`` writes every marker before it removes any ledger, so a rollout
        # whose ledger still has rows was not retired when the ledger was read, or its retire is partway.
        # Skipping the check otherwise saves a metadata lookup on every captured call.
        return self._retired_path(rollout_id).exists()

    def _locked(self, rollout_id: str):
        # Ledger rows share the token store's per-rollout lock file. The two
        # record families are never both written for one rollout, so one lock
        # discipline covers both and no second lock file is minted.
        return self._store._locked(rollout_id)

    def _ledger_cache_pop(self, rollout_id: str) -> None:
        # Forget a rollout's cached rows and every lineage scope's cached lineage. Every removal goes through here, so
        # that a cache that also tracks its size (NVIDIA-NeMo/Gym#4268) stays consistent. Different rollouts are
        # removed concurrently from worker threads, so the dictionaries need the guard.
        with self._cache_guard:
            self._ledger_cache.pop(rollout_id, None)
            self._cache.pop(rollout_id, None)
            materialized = self._materialized.pop(rollout_id, None)
            if materialized is not None:
                self._materialized_tokens -= len(materialized[1])

    def _read(self, rollout_id: str) -> list[dict]:
        path = self._ledger_path(rollout_id)
        if not path.exists():
            self._ledger_cache.pop(rollout_id, None)
            return []
        file_stat = path.stat()
        inode, offset, cached = self._ledger_cache.get(rollout_id, (file_stat.st_ino, 0, []))
        if inode != file_stat.st_ino or offset < 0 or offset > file_stat.st_size:
            inode, offset, cached = file_stat.st_ino, 0, []
        if offset == file_stat.st_size:
            return cached

        records = list(cached)
        with path.open("rb") as handle:
            handle.seek(offset)
            for line in handle:
                payload = line.strip()
                if not payload:
                    continue
                record = json.loads(payload)
                if not isinstance(record, dict):
                    raise ValueError(f"lineage record for {rollout_id} is not an object")
                records.append(record)
            offset = handle.tell()
        self._ledger_cache[rollout_id] = (inode, offset, records)
        return records

    def _fsync_ledger_root(self) -> None:
        directory_fd = os.open(self._ledger_root, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def _append(self, rollout_id: str, record: dict, records: list[dict]) -> None:
        path = self._ledger_path(rollout_id)
        created = not path.exists()
        payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        with path.open("ab") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            offset = handle.tell()
            inode = os.fstat(handle.fileno()).st_ino
        if created:
            self._fsync_ledger_root()
        records.append(record)
        self._ledger_cache[rollout_id] = (inode, offset, records)

    def _resolve(
        self,
        rollout_id: str,
        request_items: list[dict],
        scope: LineageScopeKey,
        *,
        match_responses_reasoning: bool | None = False,
    ) -> LineageResolution:
        no_match = (ParentResolutionStatus.UNRESOLVED, "no_match")
        resolution, scope_has_entries = self._resolve_entries(
            rollout_id, request_items, scope, match_responses_reasoning=match_responses_reasoning
        )
        if resolution.status == ParentResolutionStatus.ROOT and not resolution.reason and not scope_has_entries:
            # Check for a different matcher on an external reasoning-only parent.
            if any(item.get("type") == "reasoning" for item in request_items):
                return self._resolve_row(
                    rollout_id, request_items, scope, match_responses_reasoning=match_responses_reasoning
                )[0]
        if (resolution.status, resolution.reason) != no_match:
            return resolution
        resolution, scope_has_rows = self._resolve_row(
            rollout_id, request_items, scope, match_responses_reasoning=match_responses_reasoning
        )
        if (resolution.status, resolution.reason) != no_match or scope_has_entries or scope_has_rows:
            return resolution
        # A dispatched call leaves an intent in the token store, so a lineage scope with one has called before,
        # even when that call's entry was lost.
        intents = self._store._call_lines(self._store.intents_path_for(rollout_id))
        if any(row_lineage_scope(intent) == scope for intent in intents):
            return resolution
        # Nothing records a call of this lineage scope, so the model turns in the request are input.
        return LineageResolution(ParentResolutionStatus.ROOT, reason=FIRST_CALL_REASON)

    def _resolve_row(
        self,
        rollout_id: str,
        request_items: list[dict],
        scope: LineageScopeKey,
        *,
        match_responses_reasoning: bool | None = False,
    ) -> tuple[LineageResolution, bool]:
        """Apply the shared matcher to versioned, token-free custody metadata.

        Also return whether the lineage scope may have called before: it has a ledger row, or the capture key
        is retired, in which case its rows and entries are gone and their absence shows nothing.

        Older ledgers lack ``tool_call_turn_fingerprint`` and remain strict-only:
        custody rows have no output items from which to reconstruct a safe key.
        ``_read`` refreshes appended rows, including their new optional column.
        """
        with self._locked(rollout_id):
            rows = self._read(rollout_id)
            records = {
                str(record["model_call_id"]): record
                for record in rows
                if record.get("fingerprint_version") == FINGERPRINT_VERSION
            }
            scope_has_rows = (
                bool(_rows_of_lineage_scope(rows, scope))
                or self._is_retired(rollout_id)
                or bool(self._store._read_state(rollout_id).get("retired", False))
            )
        # Every model server of an episode writes this one ledger, so match only the request's own lineage scope.
        lineages: dict[LineageScopeKey, RolloutLineage] = {}
        for call_id, record in records.items():
            lineage = lineages.setdefault(row_lineage_scope(record), RolloutLineage())
            if (mode := record.get("match_responses_reasoning", False)) is not None:
                lineage.match_responses_reasoning_values.add(mode)
            if not record.get("fingerprint"):
                continue
            node = LineageNode(
                call_id=call_id,
                cum_tokens=None,
                cum_len=int(record.get("cum_len") or len(record.get("cumulative_token_ids") or ())),
                digest=str(record["digest"]),
                finish_reason=record.get("finish_reason"),
                match_responses_reasoning=mode,
                context_len=int(record["context_len"]),
                context_digest=str(record["context_digest"]),
                alias_lookup_fingerprint=str(record.get("alias_lookup_fingerprint") or ""),
                alias_lookup_context_digest=str(record.get("alias_lookup_context_digest") or ""),
            )
            lineage.by_call_id[call_id] = node
            lineage._index_fingerprints(node, record["fingerprint"])
            if key := record.get("tool_call_turn_fingerprint"):
                lineage.by_tool_call_turn.setdefault(key, []).append(call_id)
        status, node, reason = resolve_within_lineage_scope(
            lineages, scope, request_items, match_responses_reasoning=match_responses_reasoning
        )
        if status != ParentResolutionStatus.RESOLVED:
            return LineageResolution(status, reason=reason), scope_has_rows
        record = records[node.call_id]
        resolution = LineageResolution(
            status,
            reason=reason,
            match=LineageMatch(
                model_call_id=node.call_id,
                # Token-free custody rows omit the column; legacy rows keep it.
                cumulative_token_ids=tuple(int(token) for token in record.get("cumulative_token_ids") or ()),
                digest=node.digest,
                staging_chain=tuple(record.get("staging_chain") or []),
                prev_len=node.cum_len,
                chain_hash=str(record.get("chain_hash") or ""),
            ),
        )
        return resolution, True

    async def begin_call(self, rollout_id: str, model_call_id: str, *, identity: CallIdentity | None = None) -> None:
        """Register one unique call before dispatch; independent calls may overlap."""
        await asyncio.to_thread(self._begin_call, rollout_id, model_call_id, identity)

    def _begin_call(self, rollout_id: str, model_call_id: str, identity: CallIdentity | None = None) -> None:
        with self._locked(rollout_id):
            if self._is_retired(rollout_id):
                raise RolloutRetiredError(f"rollout {rollout_id} is retired")
            rows = self._read(rollout_id)
            _validate_call_intent(rows, model_call_id)
            self._append(rollout_id, _intent_row(model_call_id, identity), rows)

    async def refuse_call(self, rollout_id: str, model_call_id: str, *, identity: CallIdentity | None = None) -> None:
        """Settle a worker-acknowledged refusal under the admission lock."""
        await asyncio.to_thread(self._refuse_call, rollout_id, model_call_id, identity)

    def _refuse_call(self, rollout_id: str, model_call_id: str, identity: CallIdentity | None = None) -> None:
        with self._locked(rollout_id):
            if self._is_retired(rollout_id):
                raise RolloutRetiredError(f"rollout {rollout_id} is retired")
            rows = self._read(rollout_id)
            row = _refusal_row(rows, model_call_id, identity)
            if row is not None:
                self._append(rollout_id, row, rows)

    async def close_admissions(self, rollout_id: str) -> dict:
        """Close new admissions atomically with begin_call and return a snapshot."""
        return await asyncio.to_thread(self._close_admissions, rollout_id)

    def _close_admissions(self, rollout_id: str) -> dict:
        with self._locked(rollout_id):
            if self._is_retired(rollout_id):
                raise RolloutRetiredError(f"rollout {rollout_id} is retired")
            rows = self._read(rollout_id)
            if not any(row.get("admissions_closed") for row in rows):
                self._append(rollout_id, {"admissions_closed": True}, rows)
            return _manifest_from_rows(rollout_id, rows)

    async def record(self, commit: CaptureLedgerCommit) -> None:
        await asyncio.to_thread(self._record, commit)

    def _record(self, commit: CaptureLedgerCommit) -> None:
        request_items = list(commit.request_items)
        model_call_id = commit.record.model_call_id
        # Custody rows are token-free: the chained ``chain_hash`` covers
        # continuity and the whole-sequence ``cumulative_hash`` is the row
        # digest, so no cumulative token array is stored.
        record = {
            "model_call_id": model_call_id,
            "fingerprint": assistant_fingerprint(request_items + list(commit.response_items)),
            "tool_call_turn_fingerprint": tool_call_turn_fingerprint(list(commit.response_items)),
            "context_len": len(request_items),
            "context_digest": conversation_digest(request_items),
            "digest": commit.record.cumulative_hash,
            **_custody_columns(commit.record, commit.staging_chain),
        }
        if commit.match_responses_reasoning is not False:
            record["match_responses_reasoning"] = commit.match_responses_reasoning
        if commit.alias_lookup_fingerprint:
            record["alias_lookup_fingerprint"] = commit.alias_lookup_fingerprint
            record["alias_lookup_context_digest"] = commit.alias_lookup_context_digest
        with self._locked(commit.capture_key):
            records = self._read(commit.capture_key)
            if not records and self._is_retired(commit.capture_key):
                _log_late_write_dropped(commit.capture_key, model_call_id, commit.record.staging_key)
                return
            matches = [
                existing
                for existing in records
                if existing.get("model_call_id") == model_call_id and not existing.get("intent")
            ]
            if matches:
                # A replay of a pre-column row remains a no-op. Without the original
                # output in that row, a reader cannot safely backfill its fallback key.
                existing = matches[0]
                comparable = (
                    record
                    if "tool_call_turn_fingerprint" in existing
                    else {key: value for key, value in record.items() if key != "tool_call_turn_fingerprint"}
                )
                if existing != comparable:
                    raise ValueError(f"conflicting lineage record for model call {model_call_id}")
                return
            self._append(commit.capture_key, record, records)

    async def record_failure(
        self, capture_key: str, model_call_id: str, reason: str, *, identity: CallIdentity | None = None
    ) -> None:
        await asyncio.to_thread(self._record_failure, capture_key, model_call_id, reason, identity)

    def _record_failure(
        self, capture_key: str, model_call_id: str, reason: str, identity: CallIdentity | None = None
    ) -> None:
        # No fingerprint: ``_resolve_row`` filters on it, so a failure row can
        # never be returned as a parent. Idempotent for the identical reason.
        record = _failure_row(model_call_id, reason, identity)
        with self._locked(capture_key):
            records = self._read(capture_key)
            if not records and self._is_retired(capture_key):
                _log_late_write_dropped(capture_key, model_call_id)
                return
            if any(existing == record for existing in records):
                return
            self._append(capture_key, record, records)

    async def manifest(self, capture_key: str) -> dict:
        return await asyncio.to_thread(self._manifest, capture_key)

    def _manifest(self, capture_key: str) -> dict:
        # Do not mint a lock just to measure an unused rollout. An existing lock
        # may belong to a writer before its first row, so still wait for it below.
        if not self._ledger_path(capture_key).exists() and not self._store.lock_path_for(capture_key).exists():
            if self._is_retired(capture_key):
                raise RolloutRetiredError(f"rollout {capture_key} is retired")
            return _manifest_from_rows(capture_key, [])
        with self._locked(capture_key):
            rows = list(self._read(capture_key))
            if not rows and self._is_retired(capture_key):
                raise RolloutRetiredError(f"rollout {capture_key} is retired")
        return _manifest_from_rows(capture_key, rows)

    async def has_rows(self, rollout_id: str, *, identity: CallIdentity) -> bool:
        return await asyncio.to_thread(self._has_rows, rollout_id, lineage_scope_key(identity))

    def _has_rows(self, rollout_id: str, scope: LineageScopeKey) -> bool:
        with self._locked(rollout_id):
            if _rows_of_lineage_scope(self._read(rollout_id), scope):
                return True
            # ``retire`` writes the marker before it removes the ledger, so another lineage scope's rows may still be
            # here: a first call of this lineage scope must not be admitted onto a retired capture key.
            if self._is_retired(rollout_id):
                raise RolloutRetiredError(f"rollout {rollout_id} is retired")
            return False

    async def retire(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        return await asyncio.to_thread(self._retire, capture_keys)

    def _retire(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        from nemo_gym.models.token_capture.store import validate_capture_keys

        capture_keys = validate_capture_keys(capture_keys)
        for capture_key in capture_keys:
            with self._locked(capture_key):
                fence = self._retired_path(capture_key)
                if not fence.exists():
                    fence.touch()
        # Make every fence durable before deleting any ledger, and before returning, so a crash leaves a fence.
        # That includes fences that already existed: an overlapping or crashed retire may have created them
        # without syncing. A retried batch writes nothing, but still syncs once.
        if capture_keys:
            self._fsync_ledger_root()
        return self._remove(capture_keys)

    async def delete(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        return await asyncio.to_thread(self._delete, capture_keys)

    def _delete(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        from nemo_gym.models.token_capture.store import validate_capture_keys

        return self._remove(validate_capture_keys(capture_keys), unretire=True)

    def mark_started(self, rollout_id: str) -> None:
        """Record, for every server sharing this ledger, that a restored attempt has started.

        A policy server marks a restored attempt before the attempt's first call there can write a row or be held,
        so ``delete_unstarted`` on another server leaves the attempt's ledger alone.
        A retired attempt is not marked: its calls are refused, and the marker would outlive its ledger.
        """
        with self._locked(rollout_id):
            if self._retired_path(rollout_id).exists():
                return
            # Not synced: other servers need the marker visible, which O_EXCL creation gives.
            # After a crash the next step is a restore,
            # which deletes started markers with the other stale capture files.
            # A change that keeps markers across a crash must sync the directory here again.
            try:
                os.close(os.open(self._started_path(rollout_id), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                return

    async def delete_unstarted(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        """Delete, as ``delete`` does, the rollouts that no server has marked started.

        The check and the removal hold the rollout's lock, so a concurrent ``mark_started`` either comes first,
        and the ledger stays, or comes after the ledger is gone.
        """
        return await asyncio.to_thread(self._delete_unstarted, capture_keys)

    def _delete_unstarted(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        from nemo_gym.models.token_capture.store import validate_capture_keys

        return self._remove(validate_capture_keys(capture_keys), unretire=True, unless_started=True)

    def _remove(
        self, capture_keys: list[str], *, unretire: bool = False, unless_started: bool = False
    ) -> RolloutRemovalPayload:
        removed, absent = [], []
        changed = False
        for rollout_id in capture_keys:
            with self._locked(rollout_id):
                if not unretire and not self._retired_path(rollout_id).exists():
                    # A delete cleared the fence after this retire wrote it, and the rollout ID may already be
                    # in use again: its ledger now belongs to the new attempt, so leave it.
                    absent.append(rollout_id)
                    continue
                if unless_started and self._started_path(rollout_id).exists():
                    absent.append(rollout_id)
                    continue
                try:
                    self._started_path(rollout_id).unlink()
                    changed = True
                except FileNotFoundError:
                    pass
                try:
                    self._ledger_path(rollout_id).unlink()
                    removed.append(rollout_id)
                    changed = True
                except FileNotFoundError:
                    absent.append(rollout_id)
                if unretire:
                    try:
                        self._retired_path(rollout_id).unlink()
                        changed = True
                    except FileNotFoundError:
                        pass
                self._ledger_cache_pop(rollout_id)
        # A retire with nothing left to remove has already synced its fences. A delete always syncs a non-empty
        # batch: an overlapping delete may have removed the files without syncing yet, and a caller that reuses
        # the rollout ID must not see the old fence or ledger come back after a crash.
        if changed or (unretire and capture_keys):
            self._fsync_ledger_root()
        return {"removed": removed, "absent": absent}

    def export_rows(self, rollout_id: str) -> list[dict]:
        """Return every ledger row of ``rollout_id`` in commit order, for a checkpoint."""
        with self._locked(rollout_id):
            return list(self._read(rollout_id))

    def delete_calls(self, rollout_id: str, model_call_ids: Sequence[str]) -> int:
        """Delete every row of these calls from a live ledger and return how many rows were deleted.

        Any row with one of these call IDs goes: intent, failure or committed. A checkpoint uses this for calls
        that ended while admission was closed, before their response started; they leave an intent row and
        sometimes a failure row (``UNCOMMITTED_CALL_REASON``). The file is rewritten atomically under the rollout's
        lock; other rows keep their order.
        """
        drop = set(model_call_ids)
        with self._locked(rollout_id):
            rows = list(self._read(rollout_id))
            kept = [row for row in rows if row.get("model_call_id") not in drop]
            if len(kept) == len(rows):
                return 0
            path = self._ledger_path(rollout_id)
            payload = b"".join(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n" for row in kept)
            temporary = path.with_name(f".{path.name}.delete-calls")
            with temporary.open("wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            self._ledger_cache_pop(rollout_id)
            return len(rows) - len(kept)

    def import_rows(self, rollout_id: str, rows: list[dict]) -> None:
        """Install checkpointed rows as the complete ledger of ``rollout_id``; see ``import_rows_many``."""
        self.import_rows_many({rollout_id: rows})

    def import_rows_many(self, ledgers: Mapping[str, list[dict]]) -> None:
        """Install several rollouts' ledgers from a checkpoint, then sync the directory once.

        Restore runs on a freshly started model server, so capture files already present for a target attempt,
        or for a later attempt of the same rollout,
        belong to executions that died after an earlier restore of the checkpoint.
        They are deleted first, retire fences included:
        a stale ledger would mix a dead execution's calls into the replacement's lineage,
        and a fence would silently discard the replacement's rows once the episode reached that attempt again.

        The ledgers are not synced one by one: the checkpoint they come from is the durable copy,
        and a crash during or after the import only means importing again.
        A later append to a ledger syncs its file.
        """
        present = {entry.name for entry in os.scandir(self._ledger_root)} if self._ledger_root.exists() else set()
        # Parsed once, so finding each restored rollout's later attempts costs a lookup, not a scan of the root.
        attempts = _attempts_by_rollout(present)
        stale = sorted({key for rollout_id in ledgers for key in [rollout_id, *_later_attempts(rollout_id, attempts)]})
        if stale:
            self._remove(stale, unretire=True)
            self._store.delete_now(stale)
            with self._cache_guard:
                for key in stale:
                    self._cache.pop(key, None)
                    materialized = self._materialized.pop(key, None)
                    if materialized is not None:
                        self._materialized_tokens -= len(materialized[1])
        for rollout_id, rows in ledgers.items():
            with self._locked(rollout_id):
                path = self._ledger_path(rollout_id)
                payload = b"".join(
                    json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n" for row in rows
                )
                temporary = path.with_name(f".{path.name}.import")
                with temporary.open("wb") as handle:
                    handle.write(payload)
                os.replace(temporary, path)
                self._ledger_cache_pop(rollout_id)
        if ledgers:
            self._fsync_ledger_root()


def _attempts_by_rollout(names: set[str]) -> dict[str, set[EpisodeId]]:
    """The episode attempts with capture files among ``names``, grouped by rollout."""
    attempts: dict[str, set[EpisodeId]] = {}
    for name in names:
        suffix = next((suffix for suffix in _CAPTURE_FILE_SUFFIXES if name.endswith(suffix)), None)
        if suffix is None:
            continue
        try:
            episode = EpisodeId.from_capture_key(name.removesuffix(suffix))
        except ValueError:
            continue
        attempts.setdefault(episode.rollout_id, set()).add(episode)
    return attempts


def _later_attempts(capture_key: str, attempts: dict[str, set[EpisodeId]]) -> list[str]:
    """Capture keys with files of the same rollout as ``capture_key`` and a later attempt."""
    episode = EpisodeId.from_capture_key(capture_key)
    return sorted(
        other.capture_key for other in attempts.get(episode.rollout_id, ()) if other.attempt > episode.attempt
    )
