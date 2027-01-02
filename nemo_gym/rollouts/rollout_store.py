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
"""Persist evaluation outcomes and reserve execution identities for its controller.

The controller holds run_lock across preparation, optional checkpoint restoration,
collection and reporting. Results and sidecars contain outcomes; the manifest owns
execution numbers. There is no dispatch journal or second outcome commit.
"""

import hashlib
import logging
import os
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from typing import Any

import orjson
from omegaconf import OmegaConf
from pydantic import TypeAdapter, ValidationError

from nemo_gym.artifacts.rollout_rows import _without_inline_media
from nemo_gym.config.config_types import ConfigError
from nemo_gym.config.global_config import ATTEMPT_INDEX_KEY_NAME
from nemo_gym.core.failure_kinds import ROLLOUT_ALLOCATION_ENDED
from nemo_gym.rollouts.rollout_records import (
    REJUDGE_OPERATION_ID_KEY,
    REJUDGED_FAILURE_ID_KEY,
    REJUDGED_OBSERVATIONS_KEY,
    RESULT_PREDECESSOR_PREFIX,
    RUN_ID_KEY,
    RolloutRecord,
    RolloutRecords,
    _indexed_records,
    coverage_path_for,
    is_interruption_failure,
    is_rejudgment_failure_of,
    is_rejudgment_of,
    journal_path_for,
    logical_rollout_id,
    materialized_path_for,
    prepare_append,
    read_records,
    rejudge_predecessor_id,
    rejudgment_admission_closed_by,
    resolve_rollout_owner,
    resolve_rollout_path,
)
from nemo_gym.rollouts.rollout_recovery import (
    PendingRejudge,
    RunManifest,
    _get_max_rollout_attempts,
    atomic_write_json,
    has_only_intentional_gaps,
    manifest_path_for,
    record_resubmit_offset,
    saved_failure_classification,
    validate_resume,
)
from nemo_gym.telemetry.observer import driver_metrics
from nemo_gym.trajectory.row_media import NG_ROW_MEDIA_KEY
from nemo_gym.utils.path_utils import (
    aggregate_metrics_path_for,
    aggregation_sources_path_for,
    attempt_extension_path_for,
    failures_path_for,
    rerun_masked_journal_path_for,
    resolved_config_path_for,
    resubmit_offset_path_for,
    task_selection_path_for,
)


logger = logging.getLogger(__name__)


# orjson's errors for values standard-library JSON parsing can produce but orjson cannot encode.
_UNENCODABLE_ERRORS = ("Integer exceeds 64-bit range", "surrogates not allowed")


def _is_surrogate(char: str) -> bool:
    return 0xD800 <= ord(char) <= 0xDFFF


def _readable_key(key: str) -> str:
    """``key`` with each lone surrogate written as its escape text (``\\udc80``), so it cannot become another key's
    U+FFFD; ``_readable`` refuses the one remaining clash, a key that already holds that escape text."""
    if key.isascii():
        return key
    return "".join(f"\\u{ord(char):04x}" if _is_surrogate(char) else char for char in key)


def _readable(value: object) -> object:
    """``value`` with each integer orjson cannot encode as a float (its decimal string beyond the float range), each
    lone surrogate in a string as U+FFFD, and each lone surrogate in a key as its escape text; anything else is left for
    orjson to encode or reject. Raises ``ValueError`` when two keys of one object would still be saved as the same
    key, rather than save one of them."""
    if isinstance(value, dict):
        readable = {}
        original_keys = {}
        for key, item in value.items():
            saved_key = _readable_key(key) if isinstance(key, str) else key
            if saved_key in readable:
                raise ValueError(
                    f"Cannot save the rollout: object keys {original_keys[saved_key]!r} and {key!r} would both be "
                    f"saved as {saved_key!r}."
                )
            original_keys[saved_key] = key
            readable[saved_key] = _readable(item)
        return readable
    if isinstance(value, (list, tuple)):
        return [_readable(item) for item in value]
    if isinstance(value, str):
        if value.isascii():
            return value
        return "".join("\ufffd" if _is_surrogate(char) else char for char in value)
    if isinstance(value, int) and not isinstance(value, bool) and not -(2**63) <= value < 2**64:
        try:
            return float(value)
        except OverflowError:
            return str(value)
    return value


def dumps_rollout(record: object) -> bytes:
    """Encode a rollout record as JSON that orjson can read back.

    Model output that the standard library parsed, such as tool-call arguments, can hold an integer beyond orjson's
    64-bit range or a lone surrogate, which orjson refuses to encode. Such a record is saved with the integer as a
    float, as orjson would read it back, or as its decimal string beyond the float range; with each lone surrogate in
    a string as U+FFFD; and with each lone surrogate in an object key as its escape text (``\\udc80``), so no key
    replaces another. Every other record keeps orjson's bytes, and other encoding errors still raise.

    Raises:
        ValueError: Two keys of one object would be saved as the same key.
    """
    try:
        return orjson.dumps(record)
    except orjson.JSONEncodeError as error:
        if not any(message in str(error) for message in _UNENCODABLE_ERRORS):
            raise
    return orjson.dumps(_readable(record))


def _record_output_write(started: float, raw: bytes) -> None:
    """Measure the persisted outcome bytes, including their JSONL newline."""
    observer = driver_metrics()
    if observer is not None:
        observer.write_duration.record((perf_counter() - started) * 1000.0)
        observer.write_bytes.record(len(raw))


def raw_outcomes_are_selected(path: Path, *, artifacts: tuple[Path, ...] | None = None) -> bool:
    """Whether an existing row-oriented reader can read this run without filtering.

    A manifest alone does not require a different reader. Superseded rows,
    including answers superseded by interrupted attempts, do. Validate the whole
    run, but compare only the artifacts the caller actually reads when supplied.
    """
    output = resolve_rollout_owner(path)
    if journal_path_for(output).exists():
        return False
    if not manifest_path_for(output).exists():
        return True
    store = RolloutStore.read(output)
    paths = (
        {artifact.resolve() for artifact in artifacts}
        if artifacts is not None
        else {output, failures_path_for(output)}
    )
    selected = {
        (record.path, record.offset)
        for disposition in ("success", "failure", "omitted")
        for record in store.selected_records(disposition).values()
        if record.path in paths
    }
    raw = {(record.path, record.offset) for artifact in paths for record, _ in _indexed_records(artifact)}
    return raw == selected


# What a re-judgment decides itself, so a settled row never takes it from the row it settles: the grade and its
# validity, the mask and the failure that explain a missing grade, and the verifier's own observations.
_REJUDGE_GRADING_KEYS = frozenset(
    {
        "reward",
        "correctness",
        "verdict",
        "library_reward",
        "mask_sample",
        "prior_instance_mask",
        "evaluation_completed",
        "evaluation_exclusion",
        "judge_failure_cause",
        "failure_kind",
        "failure_reason",
        "ng_verifier_invocations",
    }
)
_REJUDGE_DROPPED_PREFIXES = ("_ng_failure", "_ng_rejudge")


def _settle_row_media(settled: dict[str, Any], *, replaced: set[str], kept_calls: list[int] | None) -> None:
    """Keep a settled row's ``ng_row_media`` listing true to the row (``row_media: reference``).

    The settled row carries the failure's listing, but the re-judgment's result replaces some keys, and the rebuilt
    trajectory keeps only the failure's ``kept_calls`` (by index) and new verifier invocations. Entries under a
    replaced key or a dropped call go; entries of kept calls follow their call to its new index. The failure's own
    copy under ``REJUDGED_OBSERVATIONS_KEY`` keeps its own listing.
    """
    listing = settled.pop(NG_ROW_MEDIA_KEY, None)
    if not isinstance(listing, dict) or not isinstance(listing.get("blobs"), list):
        return
    new_index = {old: new for new, old in enumerate(kept_calls)} if kept_calls is not None else None
    entries = []
    for entry in listing["blobs"]:
        path, digest = entry
        if path[0] in replaced:
            continue
        if new_index is not None and path[:2] == ["ng_trajectory", "verifier_invocations"]:
            continue
        if new_index is not None and path[:2] == ["ng_trajectory", "model_calls"] and len(path) > 2:
            if path[2] not in new_index:
                continue
            path = [*path[:2], new_index[path[2]], *path[3:]]
        entries.append([path, digest])
    if entries:
        # Re-added last, so the listing follows the payload it describes.
        settled[NG_ROW_MEDIA_KEY] = {**listing, "blobs": entries}


class RolloutStore:
    """Saved outcomes shared by the evaluation controller and offline readers."""

    def __init__(self, output: Path, state: RolloutRecords, *, read_only: bool = False):
        self.output = output
        self.manifest = state.manifest
        self._state = state
        self._read_only = read_only
        self._files = None
        self._results_file = self._failures_file = None
        self._allocated: set[tuple[str, int]] = set()
        self.outcomes_recorded: int = 0
        self.progress_outcomes_recorded: int = 0
        # Whether start_or_resume prepared a new run rather than resuming saved outcomes.
        self.started_fresh: bool = False

    @staticmethod
    def _unverified_manifest(output: Path) -> RunManifest:
        manifest = RunManifest.import_legacy(list(read_records(materialized_path_for(output))))
        run_ids = {
            row[RUN_ID_KEY]
            for path in (output, failures_path_for(output))
            for row in read_records(path)
            if row.get(RUN_ID_KEY) is not None
        }
        if len(run_ids) > 1:
            raise ConfigError("Saved artifacts belong to different runs.")
        if run_ids:
            # Missing execution reservations cannot safely be inferred from outcomes:
            # a lost manifest may hide newer attempts with no outcome.
            raise ConfigError(
                "Run-tagged outcomes have lost their manifest. Restore it from backup or use a new output path."
            )
        return manifest

    @classmethod
    def start_or_resume(
        cls,
        output: Path,
        prepare_inputs: Callable[[], tuple[list[dict], RunManifest]],
        *,
        resume: bool,
        allow_unsafe: bool = False,
        resubmit: bool = False,
    ) -> "RolloutStore":
        """Prepare or validate a run while its controller holds the run lock."""
        resume = resume or resubmit
        output = resolve_rollout_path(output)
        manifest_path = manifest_path_for(output)
        materialized = materialized_path_for(output)
        artifacts = (output, failures_path_for(output), materialized, manifest_path, journal_path_for(output))
        output.parent.mkdir(parents=True, exist_ok=True)
        if resume and journal_path_for(output).exists():
            raise ConfigError(
                "This run uses the superseded draft dispatch-journal format. Use its original Gym revision or start at a new output path."
            )
        if (
            resume
            and any(path.exists() for path in artifacts)
            and not (materialized.exists() and output.exists())
            and not manifest_path.exists()
        ):
            # Missing companions do not make tagged outcomes an uninitialized
            # cache. Never erase evidence of an established run during resume.
            if any(
                row.get(RUN_ID_KEY) is not None
                for path in (output, failures_path_for(output))
                for row in read_records(path)
            ):
                raise ConfigError(
                    "Run-tagged outcomes have lost their manifest. Restore it from backup or use a new output path."
                )
            if any(path.exists() and path.stat().st_size for path in (output, failures_path_for(output))):
                raise ConfigError(
                    "Cannot resume: the legacy cache is incomplete and contains saved outcomes. "
                    "Restore the missing files or choose a new output path. Saved artifacts were not changed."
                )
            print("Skipping resume_from_cache because the legacy cache is incomplete; starting fresh.")
            resume = False
        if resume and any(path.exists() for path in artifacts):
            if (
                not materialized.exists()
                or not output.exists()
                or (manifest_path.exists() and not failures_path_for(output).exists())
            ):
                raise ConfigError(
                    "Cannot resume: saved materialized inputs, rollout output, or failure sidecar are missing."
                )
            current = None
            if manifest_path.exists():
                try:
                    _, current = prepare_inputs()
                except (ConfigError, OSError):
                    if not allow_unsafe:
                        raise
            manifest = validate_resume(manifest_path, current, materialized, allow_unsafe=allow_unsafe)
            if manifest is None:
                manifest = cls._unverified_manifest(output)
            state = RolloutRecords.load(output, manifest, import_legacy=manifest.legacy_import)
            if manifest.legacy_import:
                next_attempt = dict(manifest.next_attempt)
                for identity, attempt in state.payloads:
                    next_attempt[identity] = max(next_attempt.get(identity, 0), attempt + 1)
                manifest = manifest.model_copy(update={"next_attempt": next_attempt})
                state.manifest = manifest
            if manifest.max_rollout_attempts is None:
                manifest = manifest.model_copy(update={"max_rollout_attempts": _get_max_rollout_attempts()})
                state.manifest = manifest
                manifest.write(manifest_path)
            elif manifest.identity_overridden or manifest.legacy_import or not manifest_path.exists():
                manifest.write(manifest_path)
            charges = state.allocation_end_charges()
            if charges:
                # Saved before a resubmit resets the budget, so a resubmit gives these identities a fresh one. A
                # separate writer, so the charges count neither as outcomes nor as progress of this allocation.
                with cls(output, state) as charging:
                    for row in charges:
                        charging.record_outcome(row, sync=True)
                print(
                    f"Charged {len(charges)} attempt(s) to rollouts in flight at a second or later allocation end "
                    f"({ROLLOUT_ALLOCATION_ENDED}). Failures: {failures_path_for(output)}."
                )
            if resubmit:
                # Validate before resetting anything, and repair an interrupted
                # final write before counting physical sidecar lines.
                prepare_append(failures_path_for(output))
                offset = record_resubmit_offset(output)
                state.attempt_counts.clear()
                state.overridden_terminal_counts.clear()
                print(f"Resubmitted: a fresh failure budget after sidecar line {offset}.")
            return cls(output, state)

        materialize_started = perf_counter()
        rows, manifest = prepare_inputs()
        state = RolloutRecords(manifest, rows, classification=saved_failure_classification(output))
        with materialized.open("wb") as file:
            for row in rows:
                file.write(orjson.dumps(row) + b"\n")
        observer = driver_metrics()
        if observer is not None:
            observer.materialize.record((perf_counter() - materialize_started) * 1000.0)
        for path in (
            output,
            failures_path_for(output),
            resubmit_offset_path_for(output),
            # An attempt extension an explicit recovery recorded for the run this one replaces.
            attempt_extension_path_for(output),
            # Its approvals to run masked results again name attempts this run numbers from 0 again.
            rerun_masked_journal_path_for(output),
            journal_path_for(output),
            coverage_path_for(output),
            aggregate_metrics_path_for(output),
            # A shard list an earlier aggregation into this path left names other rows.
            aggregation_sources_path_for(output),
            # The tasks an earlier run selected by id; a subset run records its own once it starts.
            task_selection_path_for(output),
        ):
            path.unlink(missing_ok=True)
        output.touch()
        failures_path_for(output).touch()
        manifest.write(manifest_path)
        store = cls(output, state)
        store.started_fresh = True
        return store

    @classmethod
    def read(
        cls,
        output: Path,
        *,
        import_legacy: bool = True,
        retry_terminal_timeouts: bool = False,
        skip_keys: frozenset[str] = frozenset(),
    ) -> "RolloutStore | None":
        """Read selected outcomes without modifying files or acquiring a writer lock.

        Managed runs use their saved timeout policy. ``retry_terminal_timeouts``
        applies only to legacy artifacts without a manifest. ``skip_keys`` (see ``RolloutRecords.load``) is for a
        selection that reads no trajectory: its records read back without those values.
        """
        output = resolve_rollout_path(output, read_only=True)
        path = manifest_path_for(output)
        if journal_path_for(output).exists():
            raise ConfigError(
                "This run uses the superseded draft dispatch-journal format; read it with its original Gym revision."
            )
        if not import_legacy and not path.exists():
            return None
        outcome_limits = None
        if path.exists():
            if not output.exists() or not failures_path_for(output).exists():
                raise ConfigError(f"Cannot read run {output}: rollout output or failure sidecar is missing.")
            # Freeze the readable prefixes before loading reservations. Every
            # outcome in these prefixes was reserved before its bytes were saved,
            # so this later manifest covers them even while collection continues.
            # Byte limits avoid retaining trajectories or scanning each file twice.
            outcome_limits = {artifact: artifact.stat().st_size for artifact in (output, failures_path_for(output))}
            try:
                manifest = RunManifest.model_validate_json(path.read_bytes())
            except (ValidationError, OSError) as error:
                raise ConfigError(f"Cannot read recovery manifest {path}: {error}") from error
        elif materialized_path_for(output).exists():
            manifest = cls._unverified_manifest(output)
        else:
            return None
        state = RolloutRecords.load(
            output, manifest, import_legacy=manifest.legacy_import, outcome_limits=outcome_limits, skip_keys=skip_keys
        )
        if not path.exists():
            state.retry_terminal_timeouts = retry_terminal_timeouts
        return cls(output, state, read_only=True)

    @classmethod
    def open_for_rejudgment(cls, output: Path) -> "RolloutStore":
        """Load a managed run so judge-only re-judgments can settle its judge failures; the caller holds run_lock."""
        store = cls.read(output, import_legacy=False)
        if store is None or store.manifest.legacy_import:
            raise ConfigError(f"{output} is not a manifest-backed run; re-judge it into a separate output instead.")
        return cls(store.output, store._state)

    def unresolved_rejudgments(self) -> list[str]:
        """Identities with an admitted re-judgment whose outcome is not saved: whether its judge ran is unknown."""
        return sorted(set(self.manifest.pending_rejudge) & self._state.unresolved_dispatches)

    def _write_pending(self, pending: dict) -> None:
        manifest = self.manifest.model_copy(update={"pending_rejudge": pending})
        manifest.write(manifest_path_for(self.output))
        self.manifest = self._state.manifest = manifest

    def admit_rejudgment(self, failure: dict) -> PendingRejudge:
        """Durably admit a judge-only re-judgment of the selected judge failure before its judge call.

        The caller holds run_lock. Only the manifest changes: the failure stays selected with its debit, and no model
        attempt is reserved. ``failure`` may also be a selected saved result whose grading is re-verified from its
        saved answer: a failed re-verification of it saves nothing, so it spends no failure attempt and needs none.
        """
        key = self._state._key(failure)
        current = self._state.payloads.get(key)
        if current is None or self._state.latest.get(key[0]) != key[1] or current.record.read() != failure:
            raise ConfigError(f"Rollout attempt {key!r}: the bound judge failure is no longer the selected outcome.")
        if key[0] in self.manifest.pending_rejudge:
            raise ConfigError(f"Rollout {key[0]!r} already has an admitted re-judgment whose outcome is unknown.")
        predecessor_id = rejudge_predecessor_id(failure)
        if predecessor_id is None:
            raise ConfigError(f"Rollout attempt {key!r}: the bound failure has no failure id.")
        cap = self.manifest.max_rollout_attempts
        if failure.get("_ng_failure_class") is not None and (cap is None or self._state.failure_count(key[0]) >= cap):
            raise ConfigError(f"Rollout {key[0]!r} has no saved failure attempt left for a re-judgment.")
        pending = PendingRejudge(
            operation_id=uuid.uuid4().hex,
            predecessor_failure_id=predecessor_id,
            predecessor_sha256=hashlib.sha256(orjson.dumps(failure, option=orjson.OPT_SORT_KEYS)).hexdigest(),
            admitted_at=time.time(),
        )
        self._write_pending(self.manifest.pending_rejudge | {key[0]: pending})
        return pending

    def close_rejudgment(self, identity: str, operation_id: str) -> None:
        """Close an admission once the selected outcome carries its operation id (the outcome is already fsynced)."""
        pending = self.manifest.pending_rejudge.get(identity)
        latest = self._state.payloads.get((identity, self._state.latest.get(identity)))
        if pending is None or pending.operation_id != operation_id:
            raise ConfigError(f"Rollout {identity!r} has no admitted re-judgment {operation_id!r}.")
        outcome = latest.record.read() if latest is not None else {}
        if not rejudgment_admission_closed_by(pending, outcome, identity, failures_path_for(self.output), self.output):
            raise ConfigError(
                f"Rollout {identity!r}: no saved outcome matches admitted re-judgment {operation_id!r} "
                "(operation, predecessor id or hash, identity, attempt or admission time differ)."
            )
        self._write_pending({k: v for k, v in self.manifest.pending_rejudge.items() if k != identity})
        self._state.unresolved_dispatches.discard(identity)

    def withdraw_rejudgment(self, identity: str, operation_id: str, *, unsaved_judge_failure: bool = False) -> None:
        """Withdraw the admission of a saved result's re-verification that answered without a grade.

        The verifier answered, so its outcome is known; nothing is saved and the saved result stays selected as it
        was. Only a saved-result admission can be withdrawn: a judge failure's re-judgment saves its failed outcome.
        With ``unsaved_judge_failure`` the caller saves no outcome for this judge failure's re-judgment (its verifier
        answered without a grade or a judge failure, or its pass raised before it answered), so its admission is
        withdrawn too: the failure stays selected, and a later pass judges its saved answer again.
        """
        pending = self.manifest.pending_rejudge.get(identity)
        if (
            pending is None
            or pending.operation_id != operation_id
            or not (unsaved_judge_failure or pending.predecessor_failure_id.startswith(RESULT_PREDECESSOR_PREFIX))
        ):
            raise ConfigError(f"Rollout {identity!r} has no admitted saved-result re-verification {operation_id!r}.")
        latest = self._state.payloads.get((identity, self._state.latest.get(identity)))
        if latest is None or rejudge_predecessor_id(latest.record.read()) != pending.predecessor_failure_id:
            raise ConfigError(f"Rollout {identity!r}: its re-verified saved result is no longer the selected outcome.")
        self._write_pending({k: v for k, v in self.manifest.pending_rejudge.items() if k != identity})
        self._state.unresolved_dispatches.discard(identity)

    def check_rejudgment(self, failure: dict, result: dict) -> dict | None:
        """Return the row that would settle ``failure`` (None when already saved); raise when it cannot settle it."""
        key = self._state._key(failure)
        current = self._state.payloads.get(key)
        if current is None or self._state.latest.get(key[0]) != key[1]:
            raise ConfigError(f"Rollout attempt {key!r} is not the selected outcome of this run.")
        for name in (RUN_ID_KEY, ATTEMPT_INDEX_KEY_NAME, REJUDGED_FAILURE_ID_KEY):
            expected = rejudge_predecessor_id(failure) if name == REJUDGED_FAILURE_ID_KEY else failure.get(name)
            if result.get(name) != expected:
                raise ConfigError(
                    f"Rollout attempt {key!r}: re-judged result has {name}={result.get(name)!r}, not {expected!r}."
                )
        # The saved row's evidence (timing, tokens, captures, fields its agent and server wrote) stays on the settled
        # row; only what the re-judgment itself decides, its grading and the failure it replaces, is left behind.
        carried = {
            k: v
            for k, v in failure.items()
            if k not in result and k not in _REJUDGE_GRADING_KEYS and not k.startswith(_REJUDGE_DROPPED_PREFIXES)
        }
        # A judge outage writes a training mask into instance_config. The fresh verifier
        # receives the original task config and owns that mask on the selected result.
        instance = carried.get("instance_config")
        if failure.get("mask_sample") is True and isinstance(instance, dict) and instance.get("mask_sample") is True:
            carried["instance_config"] = {k: v for k, v in instance.items() if k != "mask_sample"}
        settled = carried | result | {REJUDGED_OBSERVATIONS_KEY: {k: v for k, v in failure.items() if k != "response"}}
        if "ng_trajectory" in failure:
            from nemo_gym.trajectory.trajectory_record import TrajectoryRecord, VerifierInvocation

            # The complete predecessor remains authoritative in the nested observations above.
            # The selected view retains policy lineage but must describe the newly observed verifier.
            try:
                prior = TrajectoryRecord.model_validate(failure["ng_trajectory"])
                actual = [
                    VerifierInvocation.model_validate(item) for item in result.get("ng_verifier_invocations", [])
                ]
                ids = [item.invocation_id for item in actual]
                old_ids = {item.invocation_id for item in prior.verifier_invocations}
                if not actual or len(ids) != len(set(ids)) or old_ids.intersection(ids):
                    raise ValueError("missing or reused verifier invocation")
                if not result.get("_ng_failure_class") and any(item.status != "completed" for item in actual):
                    raise ValueError("successful rejudge lacks completed verifier evidence")
                prior_judge_calls = {
                    ref.model_call_id for item in prior.verifier_invocations for ref in item.model_calls
                }
                selected = prior.model_dump(mode="json")
                selected["verifier_invocations"] = [item.model_dump(mode="json") for item in actual]
                kept_calls = [
                    index
                    for index, call in enumerate(selected["model_calls"])
                    if call.get("model_call_id") not in prior_judge_calls
                ]
                selected["model_calls"] = [selected["model_calls"][index] for index in kept_calls]
                settled["ng_trajectory"] = TrajectoryRecord.model_validate(selected).model_dump(mode="json")
                settled["_ng_rejudge_verifier_invocation_ids"] = ids
            except (TypeError, ValueError) as error:
                raise ConfigError("Canonical rejudge requires fresh observed verifier invocation evidence.") from error
            _settle_row_media(settled, replaced=set(result) - {"ng_trajectory"}, kept_calls=kept_calls)
        elif NG_ROW_MEDIA_KEY in settled:
            _settle_row_media(settled, replaced=set(result), kept_calls=None)
        if settled.get("_ng_failure_class") is not None:
            # As record_outcome saves it, so a settlement already saved compares equal below.
            settled = _without_inline_media(settled)
        saved = current.record.read()
        if saved == settled:
            return None  # already saved: no new write, judge call or attempt
        pending = self.manifest.pending_rejudge.get(key[0])
        if (
            pending is None
            or result.get(REJUDGE_OPERATION_ID_KEY) != pending.operation_id
            or result.get("_ng_rejudge_admitted_at") != pending.admitted_at
            or pending.predecessor_failure_id != rejudge_predecessor_id(failure)
            or hashlib.sha256(orjson.dumps(failure, option=orjson.OPT_SORT_KEYS)).hexdigest()
            != pending.predecessor_sha256
        ):
            raise ConfigError(f"Rollout attempt {key!r}: no matching admitted re-judgment for this result.")
        cap = self.manifest.max_rollout_attempts
        if failure.get("_ng_failure_class") is not None and (cap is None or self._state.failure_count(key[0]) >= cap):
            raise ConfigError(f"Rollout attempt {key!r}: the saved failure cap does not admit another re-judgment.")
        if (
            saved != failure
            or logical_rollout_id(settled) != key[0]
            or not (is_rejudgment_of(failure, settled) or is_rejudgment_failure_of(failure, settled))
        ):
            raise ConfigError(
                f"Rollout attempt {key!r}: the re-judged result does not settle the saved judge failure "
                "(stale failure, other identity, changed answer, or no scored result)."
            )
        return settled

    def record_rejudgment(self, failure: dict, result: dict) -> bool:
        """Settle the selected judge failure ``failure`` with its re-judged ``result`` for the same attempt.

        The result keeps the failure's run, rollout and attempt identity and its saved answer, so no model attempt is
        added and the failure stays in the sidecar with its debit. Returns False when that settlement is already saved.
        """
        self._require_open()
        settled = self.check_rejudgment(failure, result)
        if settled is None:
            return False
        self.record_outcome(settled, sync=True)
        return True

    def __enter__(self) -> "RolloutStore":
        if self._read_only or self._files is not None:
            raise RuntimeError("Cannot open a read-only or already open rollout store for writing.")
        files = ExitStack()
        try:
            for path in (self.output, failures_path_for(self.output)):
                prepare_append(path)
            self._results_file = files.enter_context(self.output.open("ab"))
            self._failures_file = files.enter_context(failures_path_for(self.output).open("ab"))
            self.write_coverage()
        except BaseException:
            files.close()
            self._results_file = self._failures_file = None
            raise
        self._files = files
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self._files.__exit__(exc_type, exc_value, traceback)
        finally:
            self._files = None
            self._results_file = self._failures_file = None
            try:
                self.write_coverage()
            except Exception:
                if exc_type is None:
                    raise
                logger.exception("Could not write coverage while handling collection failure")

    def _require_open(self) -> None:
        if self._files is None:
            raise RuntimeError("Rollout persistence requires an open store context.")

    def allocate_attempt(self, row: dict) -> int:
        """Durably reserve the next execution number before dispatch or restore.

        The controller passes the returned number to checkpoint restore; restore
        must not increment it. A failed restore reserves a new number before a
        fresh execution. Reservations do not consume the failure retry budget.
        """
        self.allocate_attempts([row])
        return row[ATTEMPT_INDEX_KEY_NAME]

    def allocate_attempts(self, rows: list[dict]) -> None:
        """Reserve one admitted batch atomically before any of its requests start."""
        self._require_open()
        if not rows:
            return
        next_attempt = dict(self.manifest.next_attempt)
        reservations = []
        identities = set()
        for row in rows:
            identity, _ = self._state._key(row)
            if identity in identities:
                raise ConfigError(f"Duplicate rollout in reservation batch: {identity}")
            identities.add(identity)
            attempt = next_attempt.get(identity, self._state.latest.get(identity, -1) + 1)
            reservations.append((row, identity, attempt))
            next_attempt[identity] = attempt + 1
        manifest = self.manifest.model_copy(update={"next_attempt": next_attempt})
        # A reservation leaves the configuration identity as opening the store saved it.
        manifest.write(manifest_path_for(self.output), write_config_identity=False)
        # Publish in memory only after all reservations are durable.
        self.manifest = self._state.manifest = manifest
        for row, identity, attempt in reservations:
            self._state.latest[identity] = attempt
            row[ATTEMPT_INDEX_KEY_NAME] = attempt
            row[RUN_ID_KEY] = manifest.run_id
            self._allocated.add((identity, attempt))

    def record_dispatch(self, row: dict) -> None:
        """Reserve once for this controller's request; no dispatch event is stored."""
        self.record_dispatches([row])

    def record_dispatches(self, rows: list[dict]) -> None:
        """Reserve requests admitted together with one durable manifest write."""
        self._require_open()
        self.allocate_attempts([row for row in rows if self._state._key(row) not in self._allocated])

    def record_outcome(self, result: dict, *, sync: bool = False) -> None:
        """Append the outcome once; a complete JSONL row is the recovery record.

        A failure row is saved without its inline media (``_without_inline_media``), and the state indexes it as saved.
        A row orjson cannot encode is saved as ``dumps_rollout`` writes it, so a row read back differs from it there.
        """
        self._require_open()
        if result.get("_ng_failure_class") is not None:
            result = _without_inline_media(result)
        self._state.check_outcome(result)
        file = self._failures_file if result.get("_ng_failure_class") is not None else self._results_file
        raw = dumps_rollout(result) + b"\n"
        stat = os.fstat(file.fileno())
        record = RolloutRecord(Path(file.name), file.tell(), len(raw), file_identity=(stat.st_dev, stat.st_ino))
        write_started = perf_counter()
        file.write(raw)
        file.flush()
        if sync:
            os.fsync(file.fileno())
        self._state.outcome(result, record=record)
        self.outcomes_recorded += 1
        if (
            result.get("_ng_failure_class") is None
            or result.get("_ng_omitted")
            or result.get("_ng_failure_terminal")
            or not is_interruption_failure(result)
        ):
            self.progress_outcomes_recorded += 1
        _record_output_write(write_started, raw)

    def record_omission(self, row: dict, reason: str) -> None:
        """Save intentional omissions separately from scored results and failures."""
        self.record_dispatch(row)
        self.record_outcome(
            row
            | {
                "_ng_failure_class": "skipped",
                "_ng_failure_terminal": True,
                "_ng_omitted": True,
                "_ng_failure_message": reason[:2000],
            }
        )

    def record_unstarted(self, row: dict) -> None:
        """Save ``record_omitted_rollouts`` evidence for a row the dispatch budget never started.

        It is not an outcome: the history skips it on load, and resume still runs the rollout.
        """
        self._require_open()
        raw = dumps_rollout(_without_inline_media(row)) + b"\n"
        write_started = perf_counter()
        self._failures_file.write(raw)
        self._failures_file.flush()
        _record_output_write(write_started, raw)

    def pending(
        self,
        max_attempts: int | None = None,
        *,
        retry_terminal_timeouts: bool | None = None,
        dispatch_longest_first: bool = False,
    ) -> list[dict]:
        """Select unfinished work, retaining the saved timeout policy unless explicitly changed.

        The controller holds the writer lock while updating a run's policy. A
        read-only store can preview an explicit override without changing files.
        """
        # The saved manifest owns the budget; an explicit argument is retained
        # for older callers but must agree with the run's persisted cap.
        saved_cap = self.manifest.max_rollout_attempts
        if max_attempts is not None and saved_cap is not None and max_attempts != saved_cap:
            raise ConfigError(f"This run's saved retry cap is {saved_cap}, not {max_attempts}.")
        # An explicit recovery may record more attempts for every rollout (`--extend-attempts`), never fewer.
        max_attempts = (saved_cap or max_attempts or _get_max_rollout_attempts()) + self._state.attempt_extension
        if retry_terminal_timeouts is not None:
            if not self._read_only and retry_terminal_timeouts != self.manifest.retry_terminal_timeouts:
                manifest = self.manifest.model_copy(update={"retry_terminal_timeouts": retry_terminal_timeouts})
                manifest.write(manifest_path_for(self.output))
                self.manifest = self._state.manifest = manifest
            self._state.retry_terminal_timeouts = retry_terminal_timeouts
        exhausted = self._state.exhausted_count(max_attempts)
        if exhausted:
            print(
                f"Retry budget exhausted for {exhausted} rollout(s) at the cap of {max_attempts} counted failures. "
                f"They will not be dispatched with this cap. Failures: {failures_path_for(self.output)}."
            )
        stopped = self._state.stopped_count(max_attempts)
        if stopped:
            print(
                f"{stopped} failed rollout(s) are not run again: a kept answer or a judge failure is left to "
                f"verification recovery, an unclassified execution to recovery. Failures: {failures_path_for(self.output)}."
            )
        rows = [dict(row, **{RUN_ID_KEY: self.manifest.run_id}) for row in self._state.pending(max_attempts)]
        elapsed = {}
        if dispatch_longest_first:
            for (identity, _), outcome in self._state.payloads.items():
                if outcome.failure_class is not None:
                    duration = outcome.elapsed_seconds
                    if duration is not None:
                        elapsed[identity] = max(elapsed.get(identity, 0), duration)
            rows.sort(key=lambda row: -elapsed.get(logical_rollout_id(row), 0))
        return rows

    def attempt_count(self, row: dict) -> int:
        return self._state.attempt_counts[logical_rollout_id(row)]

    def disposition(self, row: dict) -> str:
        """Return the newest allocated attempt's disposition for this rollout."""
        return self._state.disposition(logical_rollout_id(row))

    def masked_retryable(self, row: dict) -> bool:
        """Whether this rollout's selected success is masked by infrastructure and a resume will run it again."""
        return self._state.masked_retryable(logical_rollout_id(row))

    def settled(self, row: dict) -> bool:
        """Whether this rollout's outcome is final and measured where it succeeded (``RolloutRecords.settled``)."""
        return self._state.settled(logical_rollout_id(row))

    def selected(self, disposition: str) -> list[dict]:
        """Load selected payloads; use selected_records for metadata-only access."""
        return self._state.selected(disposition)

    def iter_selected(self, disposition: str) -> Iterator[dict]:
        """``selected``, one payload at a time: a reader that keeps only part of each row never holds them all."""
        return self._state.iter_selected(disposition)

    def selected_records(self, disposition: str) -> dict[tuple[str, int], RolloutRecord]:
        """Map selected rollout/attempt identities to their original file slices."""
        return self._state.selected_records(disposition)

    def failures(self) -> list[dict]:
        """Latest failure payloads, including terminal skips classified as omitted."""
        return list(self.iter_failures())

    def iter_failures(self) -> Iterator[dict]:
        """``failures``, one payload at a time."""
        for disposition in ("failure", "omitted"):
            for row in self.iter_selected(disposition):
                if not row.get("_ng_omitted"):
                    yield row

    def inputs_for(self, results: list[dict]) -> list[dict]:
        return [self._state.expected[logical_rollout_id(result)] for result in results]

    def failure_export_metrics(self) -> dict[str, int]:
        """Export saved failure totals with current outcome selection and retry budgets.

        Failed-attempt totals retain history across resubmissions. Budget exhaustion
        uses only eligible failures since the most recent reset and the manifest's
        saved cap, rather than the exporting process's configuration.
        """
        attempts: Counter[str] = Counter()
        failed: Counter[str] = Counter()
        for key, outcome in self._state.payloads.items():
            if outcome.failure_class is None:
                continue
            failed.setdefault(outcome.failure_class, 0)
            if key in self._state.omitted or (outcome.failure_class == "skipped" and outcome.terminal):
                continue
            attempts[key[0]] += 1
        coverage = self.coverage()
        failed.update(coverage["failed_by_class"])
        return {
            "retries/attempts": sum(attempts.values()),
            "retries/rollouts_retried": sum(
                n + (self._state.disposition(identity) == "success") > 1 for identity, n in attempts.items()
            ),
            "retries/at_cap": coverage["failure_budget_exhausted"],
            "retries/max_attempts": coverage["max_rollout_attempts"],
            **{f"coverage/failed/{name}": count for name, count in sorted(failed.items())},
        }

    def coverage(self) -> dict:
        return self._state.coverage()

    @property
    def attempt_extension(self) -> int:
        """Attempts an explicit recovery added to every rollout's saved cap (`--extend-attempts`)."""
        return self._state.attempt_extension

    @property
    def attempt_cap(self) -> int:
        """Every rollout's attempt cap: the saved ``max_rollout_attempts`` plus the recorded extension."""
        return self._state.attempt_cap

    def rerun_approved_identities(self) -> set[str]:
        """The logical rollouts whose selected result is a masked one an operator approved to run again
        (`--rerun-masked-without-artifact`): each counts one failed attempt and a later attempt supersedes it."""
        return self._state.rerun_approved_identities()

    def replayable_identities(self) -> set[str]:
        """The logical rollouts this Store would run again under some attempt cap: its replay rule without the cap.

        A recovery that asks for more attempts reads which exhausted rollouts the extension would make pending.
        """
        return {logical_rollout_id(row) for row in self._state.pending(1 << 62)}

    def write_coverage(self, **reporting: int) -> None:
        atomic_write_json(
            coverage_path_for(self.output),
            self.coverage()
            | reporting
            | {
                "outcomes_recorded": self.outcomes_recorded,
                "progress_outcomes_recorded": self.progress_outcomes_recorded,
                "allocation_id": os.environ.get("SLURM_JOB_ID"),
            },
        )


def coverage_complete(coverage: Mapping[str, Any]) -> bool:
    """Whether a Store's coverage meets ``check_completion``: every rollout settled, or only intentional gaps."""
    completed = coverage["settled"]
    return completed == coverage["expected"] or has_only_intentional_gaps(
        expected=coverage["expected"], completed=completed, intentionally_omitted=coverage["intentionally_omitted"]
    )


def incomplete_run_export_error(output: Path) -> str | None:
    """Why the saved run at ``output`` must not be exported, or None when it may.

    A run with ``require_complete`` scores only when it is complete, by the rule ``check_completion`` applies. The
    aggregate ``allow_incomplete_aggregate`` writes for it otherwise covers the settled rollouts only and is not the
    run's score, so no exporter publishes it. A run without ``require_complete`` accepts its aggregate as it is, and a
    run with no Store predates coverage: neither is judged here.
    """
    saved_config = resolved_config_path_for(output)
    if not saved_config.is_file():
        return None
    # Read as collection reads it, so a quoted "true" is strict here too.
    if not TypeAdapter(bool).validate_python(OmegaConf.load(saved_config).get("require_complete", False)):
        return None
    store = RolloutStore.read(output, import_legacy=False)
    if store is None:
        return None
    coverage = store.coverage()
    if coverage_complete(coverage):
        return None
    return (
        f"The run is incomplete: {coverage['settled']}/{coverage['expected']} rollouts settled "
        f"(details in {output.stem}_coverage.json). Its aggregate covers the settled rollouts only and is not the "
        "run's score, so it is not exported."
    )
