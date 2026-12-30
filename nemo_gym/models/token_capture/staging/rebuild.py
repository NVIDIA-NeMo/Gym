# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify a rollout receipt and rebuild its selected token sequence.

The verifier reads token columns from :class:`StagedCallBaseSnapshot`.
It does not fetch or decode optional extras.
For each selected call, it returns an :class:`ExtrasCommitment`.
Consumers fetch the extras and compare their digest before use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.models.token_capture.records import (
    FINISH_REASON_DISAGREEMENT_REASON,
    incomplete_reason_for_finish_reason,
)
from nemo_gym.models.token_capture.staging.digest import (
    EXTRAS_DIGEST_VERSION,
    STAGING_DIGEST_VERSION,
    STAGING_SCHEMA_VERSION,
    compute_chain_hash,
    compute_staging_digest,
    hash_token_ids,
)
from nemo_gym.models.token_capture.staging.records import (
    CallRecord,
    RolloutReceipt,
    StagedCallBaseSnapshot,
)


class ReceiptVerificationError(ValueError):
    """A receipt or staged snapshot failed a custody invariant."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"{code}: {detail}")


class RebuildError(ReceiptVerificationError):
    """A verified manifest cannot form the declared terminal ancestry."""


@dataclass(frozen=True)
class WeightVersionSpan:
    """Policy version covering one call's newly contributed token span."""

    model_call_id: str
    start: int
    end: int
    weight_version: int


@dataclass(frozen=True)
class ExtrasCommitment:
    """The receipt-bound extras digest for one selected call.

    A commitment proves what the extras payload must hash to — not that the
    payload was fetched or valid. Consumers verify deferred extras bytes
    against it with ``compute_extras_digest`` at their own point of use.
    """

    model_call_id: str
    extras_digest_version: int
    extras_digest: str


@dataclass(frozen=True)
class LinearizedRow:
    """One verified terminal chain ready for framework publication.

    This is a proof that the base training row was verified. It carries no
    extras payloads; ``extras_commitments`` lists the selected calls'
    receipt-bound digests root-to-terminal for point-of-use verification.
    """

    rollout_id: str
    token_ids: list[int]
    token_mask: list[float]
    logprobs: list[float]
    model_call_ids: list[str]
    prompt_len: int
    weight_versions: list[int]
    weight_version_spans: list[WeightVersionSpan]
    link_spans: list[tuple[str, int, int]] = field(default_factory=list)
    extras_commitments: list[ExtrasCommitment] = field(default_factory=list)
    # The terminal call's finish reason as its ledger row recorded it; ``None`` when the served
    # payload stated none or the row predates the column.
    terminal_finish_reason: str | None = None
    # Whether ``terminal_finish_reason`` is the kept serving's. ``False`` when the receipt's
    # attribution trail carries ``finish_reason_disagreement``: the terminal was chosen among
    # token-identical calls that recorded different finish reasons, so the reason reported here
    # depends on which of them the receipt names.
    finish_reason_resolved: bool = True

    @property
    def call_ids(self) -> list[str]:
        """Compatibility spelling for existing framework consumers."""
        return self.model_call_ids

    @property
    def incomplete_reason(self) -> str | None:
        """The ``incomplete_details.reason`` the rebuilt response reports, or ``None`` for a complete ending.

        Only the terminal call decides: an earlier ``length`` stop did not end the chain, because a
        later call extended it. The mapping is the one the local capture path applies, and so is
        the abstention: an unresolved finish reason (``finish_reason_resolved`` is ``False``) gives
        no verdict rather than one that follows the call-id order of identical retries.

        A framework consumer puts this verdict on the harness response with
        ``nemo_gym.models.token_capture.apply_capture_incomplete_verdict``, the precedence rule the
        local delivery applies as well: a harness that reported ``incomplete`` or ``failed``
        itself keeps its own verdict, and only a response that reported ``completed`` or no
        status takes this one.
        """
        if not self.finish_reason_resolved:
            return None
        return incomplete_reason_for_finish_reason(self.terminal_finish_reason)


def _fail(code: str, detail: str) -> ReceiptVerificationError:
    return ReceiptVerificationError(code, detail)


def _attribution_reasons(receipt: RolloutReceipt) -> set[str]:
    """Return the reason tokens of the receipt's attribution trail.

    ``resolve_terminal`` joins its abstention, corroboration, and disagreement tokens with commas,
    and the framework copies the string onto ``terminal_attribution_reason``; a receipt from a
    framework that records no trail has none.
    """
    return {token for token in (receipt.terminal_attribution_reason or "").split(",") if token}


def _verify_versions(receipt: RolloutReceipt) -> None:
    if receipt.schema_version != STAGING_SCHEMA_VERSION:
        raise _fail("unsupported_schema", f"receipt schema {receipt.schema_version}")
    if receipt.digest_version != STAGING_DIGEST_VERSION:
        raise _fail("unsupported_digest", f"receipt digest {receipt.digest_version}")
    if receipt.extras_digest_version != EXTRAS_DIGEST_VERSION:
        raise _fail(
            "unsupported_extras_digest",
            f"receipt extras digest {receipt.extras_digest_version}",
        )


def _staging_owner(receipt: RolloutReceipt, record: CallRecord) -> str:
    """Return the capture key ``record`` was staged under.

    A restored episode keeps the calls made before its checkpoint, staged under an earlier attempt of the same rollout.
    Any other owner would splice a foreign rollout's tokens into this receipt.
    """
    if record.source_capture_key is None:
        return receipt.capture_key
    try:
        owner = EpisodeId.from_capture_key(record.source_capture_key)
        current = EpisodeId.from_capture_key(receipt.capture_key)
    except ValueError as error:
        raise _fail("foreign_capture_key", f"call {record.model_call_id}: {error}") from error
    if owner.rollout_id != current.rollout_id or owner.attempt > current.attempt:
        raise _fail(
            "foreign_capture_key",
            f"call {record.model_call_id} is staged under {record.source_capture_key}, "
            f"which is not an earlier attempt of {receipt.capture_key}",
        )
    return record.source_capture_key


def _compare_manifest_fields(
    receipt: RolloutReceipt,
    record: CallRecord,
    snapshot: StagedCallBaseSnapshot,
) -> None:
    call_id = record.model_call_id
    if snapshot.capture_key != _staging_owner(receipt, record):
        raise _fail("wrong_rollout", f"snapshot {call_id} belongs to {snapshot.capture_key}")
    comparisons = {
        "model_call_id": snapshot.model_call_id,
        "parent_call_id": snapshot.parent_call_id,
        "mode": snapshot.mode,
        "prev_len": snapshot.prev_len,
        "delta_len": snapshot.delta_len,
        "cum_len": snapshot.cum_len,
        "weight_version": snapshot.weight_version,
        "digest": snapshot.digest,
        "extras_digest": snapshot.extras_digest,
        "chain_hash": snapshot.chain_hash,
        "cumulative_hash": snapshot.cumulative_hash,
    }
    for field_name, actual in comparisons.items():
        expected = getattr(record, field_name)
        if actual != expected:
            raise _fail(
                f"wrong_{field_name}",
                f"call {call_id}: snapshot {actual!r}, manifest {expected!r}",
            )
    for field_name in ("schema_version", "digest_version", "extras_digest_version"):
        actual = getattr(snapshot, field_name)
        expected = getattr(record, field_name)
        if actual != expected or actual != getattr(receipt, field_name):
            raise _fail(
                f"wrong_{field_name}",
                f"call {call_id}: snapshot={actual}, manifest={expected}, receipt={getattr(receipt, field_name)}",
            )


def _recompute_integrity(snapshot: StagedCallBaseSnapshot) -> None:
    # Recomputed from the *committed* extras digest: the base row's
    # authenticity never depends on extras bytes being present.
    call_id = snapshot.model_call_id
    try:
        digest = compute_staging_digest(
            schema_version=snapshot.schema_version,
            digest_version=snapshot.digest_version,
            extras_digest_version=snapshot.extras_digest_version,
            capture_key=snapshot.capture_key,
            model_call_id=call_id,
            parent_call_id=snapshot.parent_call_id,
            mode=snapshot.mode,
            prev_len=snapshot.prev_len,
            delta_len=snapshot.delta_len,
            cum_len=snapshot.cum_len,
            weight_version=snapshot.weight_version,
            token_ids_delta=snapshot.token_ids_delta,
            token_mask_delta=snapshot.token_mask_delta,
            generation_log_probs_delta=snapshot.generation_log_probs_delta,
            extras_digest=snapshot.extras_digest,
            chain_hash=snapshot.chain_hash,
            cumulative_hash=snapshot.cumulative_hash,
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise _fail("invalid_snapshot", f"call {call_id}: {error}") from error
    if digest != snapshot.digest:
        raise _fail("corrupt_digest", f"call {call_id}: staged digest mismatch")


def _validate_manifest_graph(records: dict[str, CallRecord]) -> None:
    for call_id, record in records.items():
        if record.parent_call_id is not None:
            parent = records.get(record.parent_call_id)
            if parent is None:
                raise RebuildError(
                    "missing_parent",
                    f"call {call_id} names absent parent {record.parent_call_id}",
                )
            if parent.cum_len != record.prev_len:
                raise RebuildError(
                    "parent_length_mismatch",
                    f"call {call_id} starts at {record.prev_len}, parent ends at {parent.cum_len}",
                )
        visited: set[str] = set()
        cursor: CallRecord | None = record
        while cursor is not None:
            if cursor.model_call_id in visited:
                raise RebuildError("lineage_cycle", f"cycle reaches call {cursor.model_call_id}")
            visited.add(cursor.model_call_id)
            cursor = records.get(cursor.parent_call_id) if cursor.parent_call_id is not None else None


def _terminal_chain(
    receipt: RolloutReceipt,
    records: dict[str, CallRecord],
) -> list[CallRecord]:
    terminal = receipt.terminal_model_call_id
    if terminal is None:
        raise RebuildError("missing_terminal", "successful receipt has no terminal call")
    chain: list[CallRecord] = []
    cursor = records.get(terminal)
    if cursor is None:
        raise RebuildError("missing_terminal", f"terminal call {terminal} is absent")
    while cursor is not None:
        chain.append(cursor)
        cursor = records.get(cursor.parent_call_id) if cursor.parent_call_id is not None else None
    chain.reverse()
    return chain


def _carry_boundary(snapshot: StagedCallBaseSnapshot) -> int:
    boundary = 0
    for mask in snapshot.token_mask_delta:
        if mask != 0.0:
            break
        boundary += 1
    if any(mask != 1.0 for mask in snapshot.token_mask_delta[boundary:]):
        raise RebuildError(
            "invalid_mask_order",
            f"call {snapshot.model_call_id} mask is not carry-then-generation",
        )
    if boundary == len(snapshot.token_mask_delta):
        raise RebuildError(
            "empty_generation",
            f"call {snapshot.model_call_id} contains no policy-generated token",
        )
    return boundary


def verify_and_linearize(
    receipt: RolloutReceipt,
    snapshots: Sequence[StagedCallBaseSnapshot],
) -> LinearizedRow:
    """Verify an untrusted staged base set and linearize the declared terminal chain.

    Metadata-only: extras payloads are never read. The returned row's
    ``extras_commitments`` carry the selected calls' receipt-bound digests for
    consumers to verify fetched extras against at their own point of use.
    """
    if not isinstance(receipt, RolloutReceipt):
        raise TypeError("receipt must be a RolloutReceipt")
    _verify_versions(receipt)
    if receipt.failure_reason is not None:
        raise _fail("rollout_failed", receipt.failure_reason)
    if receipt.capture_poisoned:
        raise _fail("capture_poisoned", "receipt marks token capture as poisoned")
    if not receipt.manifest:
        raise _fail("empty_manifest", "successful receipt has no committed calls")

    records_by_id: dict[str, CallRecord] = {}
    staging_keys: set[str] = set()
    for record in receipt.manifest:
        if record.model_call_id in records_by_id:
            raise _fail("duplicate_manifest_row", "model_call_id values are not unique")
        if record.staging_key in staging_keys:
            raise _fail("duplicate_staging_key", "staging keys are not unique")
        records_by_id[record.model_call_id] = record
        staging_keys.add(record.staging_key)

    if len(snapshots) != len(receipt.manifest):
        raise _fail(
            "row_count_mismatch",
            f"{len(snapshots)} snapshots for {len(receipt.manifest)} manifest rows",
        )

    # One indexed pass binds each manifest row to its snapshot and validates it.
    snapshots_by_id: dict[str, StagedCallBaseSnapshot] = {}
    for record, snapshot in zip(receipt.manifest, snapshots):
        if not isinstance(snapshot, StagedCallBaseSnapshot):
            raise TypeError("snapshots must contain StagedCallBaseSnapshot values")
        if snapshot.model_call_id in snapshots_by_id:
            raise _fail("duplicate_snapshot", "model_call_id values are not unique")
        if snapshot.model_call_id not in records_by_id:
            raise _fail("snapshot_identity_mismatch", f"snapshot {snapshot.model_call_id} is not in the manifest")
        if snapshot.model_call_id != record.model_call_id:
            raise _fail(
                "snapshot_order_mismatch",
                f"key {record.staging_key} expected {record.model_call_id}, received {snapshot.model_call_id}",
            )
        snapshots_by_id[snapshot.model_call_id] = snapshot
        _compare_manifest_fields(receipt, record, snapshot)
        _recompute_integrity(snapshot)
    _validate_manifest_graph(records_by_id)
    chain = _terminal_chain(receipt, records_by_id)

    token_ids: list[int] = []
    token_mask: list[float] = []
    logprobs: list[float] = []
    model_call_ids: list[str] = []
    weight_versions: list[int] = []
    weight_version_spans: list[WeightVersionSpan] = []
    link_spans: list[tuple[str, int, int]] = []
    prompt_len = 0
    running_chain_hash: str | None = None
    for index, record in enumerate(chain):
        snapshot = snapshots_by_id[record.model_call_id]
        # Chained-digest verification: each staged delta must extend its
        # parent's chain hash.
        running_chain_hash = compute_chain_hash(running_chain_hash, snapshot.token_ids_delta)
        if record.chain_hash != running_chain_hash:
            raise RebuildError(
                "chain_hash_mismatch",
                f"call {record.model_call_id} does not extend its parent's staged chain",
            )
        boundary = _carry_boundary(snapshot)
        start = len(token_ids)
        token_ids.extend(snapshot.token_ids_delta)
        token_mask.extend(snapshot.token_mask_delta)
        logprobs.extend(snapshot.generation_log_probs_delta)
        end = len(token_ids)
        if index == 0:
            prompt_len = boundary
        model_call_ids.append(record.model_call_id)
        weight_versions.append(record.weight_version)
        weight_version_spans.append(
            WeightVersionSpan(
                model_call_id=record.model_call_id,
                start=start,
                end=end,
                weight_version=record.weight_version,
            )
        )
        link_spans.append((record.model_call_id, boundary, record.delta_len - boundary))
    if not any(token_mask):
        raise RebuildError("empty_training_row", "terminal chain has no generated tokens")
    # Terminal-only whole-sequence anchor; per-record cumulative checks would
    # rehash O(n^2) tokens for no additional coverage over the chain hashes.
    if chain[-1].cumulative_hash != hash_token_ids(token_ids):
        raise RebuildError(
            "cumulative_hash_mismatch",
            f"terminal call {chain[-1].model_call_id} cumulative hash does not cover the linearized tokens",
        )

    extras_commitments = [
        ExtrasCommitment(
            model_call_id=record.model_call_id,
            extras_digest_version=record.extras_digest_version,
            extras_digest=record.extras_digest,
        )
        for record in chain
    ]
    return LinearizedRow(
        rollout_id=receipt.capture_key,
        token_ids=token_ids,
        token_mask=token_mask,
        logprobs=logprobs,
        model_call_ids=model_call_ids,
        prompt_len=prompt_len,
        weight_versions=weight_versions,
        weight_version_spans=weight_version_spans,
        link_spans=link_spans,
        extras_commitments=extras_commitments,
        terminal_finish_reason=chain[-1].finish_reason,
        finish_reason_resolved=FINISH_REASON_DISAGREEMENT_REASON not in _attribution_reasons(receipt),
    )


def verify_and_linearize_segments(
    receipt: RolloutReceipt,
    snapshots: Sequence[StagedCallBaseSnapshot],
    *,
    summary_response_ids: Sequence[str],
) -> list[LinearizedRow]:
    """Verify like ``verify_and_linearize`` and return one row per segment of a compacted rollout, in order.

    A compaction replaces the conversation with a summary the model wrote, so the next call starts a new root that
    shares no tokens with the calls before it. ``summary_response_ids`` names the calls that wrote the summaries, in
    order: the ``model_calls`` of the agent's ``ContextCompactionObservation`` records whose outcome is ``completed``.
    Each of those calls ends one row and the terminal call ends the last. When the run stopped before it continued from
    its last summary, the terminal row already holds that segment and the summary ends no row. Any failure raises.
    """
    if summary_response_ids and receipt.terminal_selection == "heuristic":
        # Parent links do not order the roots of different segments, so the terminal may be in any of them.
        raise RebuildError("ambiguous_terminal", "a compacted rollout needs a terminal call the response names")
    rows = [verify_and_linearize(receipt, snapshots)]
    roots = {rows[0].model_call_ids[0]}
    for response_id in reversed(summary_response_ids):
        matches = [record.model_call_id for record in receipt.manifest if record.response_id == response_id]
        if len(matches) != 1:
            raise RebuildError("unresolved_summary", f"{len(matches)} captured calls have response id {response_id}")
        # The attribution trail describes the terminal call only.
        update = {"terminal_model_call_id": matches[0], "terminal_attribution_reason": None}
        row = verify_and_linearize(receipt.model_copy(update=update), snapshots)
        if row.model_call_ids[0] not in roots:
            roots.add(row.model_call_ids[0])
            rows.append(row)
    return rows[::-1]


def linearize(
    rollout_id: str,
    snapshots: list[StagedCallBaseSnapshot],
    manifest: list[CallRecord],
    *,
    terminal_hint: str | None = None,
) -> LinearizedRow:
    """Compatibility wrapper that still executes the production verifier."""
    if terminal_hint is None:
        # ``RolloutReceipt`` rejects an unpoisoned receipt without a terminal;
        # surface the same rebuild failure the verifier reports for that case.
        raise _fail("missing_terminal", "successful receipt has no terminal call")
    receipt = RolloutReceipt(
        capture_key=rollout_id,
        terminal_model_call_id=terminal_hint,
        manifest=manifest,
        terminal_selection="declared",
    )
    return verify_and_linearize(receipt, snapshots)
