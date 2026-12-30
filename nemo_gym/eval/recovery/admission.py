# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare continuation evidence on CPUs, then verify it against the saved bytes before using it."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from nemo_gym.eval.recovery.evidence import (
    COLLECT_SCRIPT,
    CollectedEvidence,
    _managed_source_digest,
    select_managed_evidence,
)
from nemo_gym.rollouts.rollout_recovery import run_lock
from nemo_gym.utils.gym_commit import installed_gym_commit
from nemo_gym.utils.path_utils import RERUN_MASKED_JOURNAL_NAME


PREPARED_EVIDENCE_PREFIX = ".gym_continuation_evidence."
_OUTCOME_FILES = frozenset({"rollouts.jsonl", "rollouts_failures.jsonl", "rollouts_materialized_inputs.jsonl"})
_EXTRA_INPUTS = (
    "job.sh",
    "resolved-config.yaml",
    "artifacts/rollouts_attempt_extension",
    "artifacts/rollouts_task_selection.json",
    "artifacts/rollouts_mlflow_run_id",
    "artifacts/rollouts_mlflow_export_done",
    "artifacts/" + RERUN_MASKED_JOURNAL_NAME,
)
_REQUIRED_ARTIFACTS = frozenset(
    {
        *_OUTCOME_FILES,
        "rollouts_resolved_config.yaml",
        "rollouts_aggregate_metrics.json",
        "quality_summary.json",
        "rollouts_manifest.json",
        "rollouts_attempts.jsonl",
        "rollouts_resubmit_offset",
        "rollouts_coverage.json",
    }
)
# These are facts about saved artifacts, not a decision or a budget. All other fields are refreshed by the same
# collector after the GPU prologue accounts its predecessor and records its own allocation.
_SAVED_FIELDS = frozenset(
    {
        "materialized",
        "results",
        "failures",
        "resubmit_offset",
        "quality",
        "score",
        "mlflow",
        "managed_store",
        "managed_selection",
        "managed_coverage",
        "managed_reader_error",
        "managed_reader_unavailable",
        "unresolved_rejudgments",
        "checkpoint_enabled",
        "coverage_allocation_id",
        "coverage_writer_unrecorded",
        "coverage_scored",
        "benchmark_metric_coverage",
        "task_selection",
        "attempt_extension_applied",
        "rerun_masked_applied",
    }
)


class PreparedAdmission(BaseModel):
    """A single predecessor's verified facts, bound to its directory, runtime and source files."""

    model_config = ConfigDict(extra="forbid")

    version: int = 2
    previous_job_id: str
    job_identity: tuple[str, int]
    runtime_digest: str
    source_digests: dict[str, str | None]
    collected: CollectedEvidence
    store_coverage: dict[str, object]


def _runtime_digest() -> str:
    digest = hashlib.sha256()
    digest.update((installed_gym_commit() or "unversioned").encode())
    root = Path(__file__).resolve().parents[2]
    for name in (
        "eval/recovery/admission.py",
        "eval/recovery/continuation.py",
        "eval/recovery/evidence.py",
        "eval/recovery/planner.py",
        "eval/recovery/decision.py",
        "rollouts/rollout_store.py",
        "rollouts/rollout_records.py",
        "rollouts/rollout_recovery.py",
    ):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def _job_identity(job: Path) -> tuple[str, int]:
    # Shared-filesystem clients can assign different st_dev values to the same server directory.
    # Persist its canonical path and inode; the manifest and every source remain bound by full byte hashes.
    stat = job.stat()
    return str(job.resolve()), stat.st_ino


def _local_job_identity(job: Path) -> tuple[int, int]:
    """Device/inode identity is meaningful within one reader, never across CPU and GPU clients."""
    stat = job.stat()
    return stat.st_dev, stat.st_ino


def _file_identity(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _check_available(job: Path, previous_job_id: str) -> None:
    if not job.is_absolute() or not previous_job_id.isascii() or not previous_job_id.isdecimal():
        raise ValueError("continuation admission needs an absolute job directory and decimal predecessor")
    if (job / ".gym_resubmit.lock").exists():
        raise ValueError("an operator recovery holds the resubmit lock; continuation evidence is unavailable")


def _collect(job: Path, *, accounting_only: bool = False) -> CollectedEvidence:
    args = [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(job)]
    if accounting_only:
        args.extend(("[]", "{}", "--admission-accounting"))
    raw = subprocess.run(args, capture_output=True, text=True, check=True)
    return CollectedEvidence.model_validate_json(raw.stdout)


def prepare_continuation(job_dir: str, previous_job_id: str) -> None:
    """Collect unchanged authoritative evidence without allocating GPUs or changing recovery budgets.

    The caller is a CPU-only Slurm job, using the run's configured driver runtime. This first version requires a
    managed Store. Refusing preparation never falls back to an expensive read inside a GPU allocation.
    """
    job = Path(job_dir)
    _check_available(job, previous_job_id)
    with run_lock(job / "artifacts" / "rollouts.jsonl"):
        identity = _job_identity(job)
        local_identity = _local_job_identity(job)
        if (job / ".gym_job_chain").read_text().splitlines()[-1:] != [previous_job_id]:
            raise ValueError("CPU admission predecessor is not the last allocation of this run")
        before = {
            name: _file_identity(job / name)
            for name in {*_EXTRA_INPUTS, *("artifacts/" + name for name in _REQUIRED_ARTIFACTS)}
        }
        collected = select_managed_evidence(_collect(job), job)
        if not collected.managed_store or collected.managed_selection is None or collected.source_digests is None:
            raise ValueError("CPU admission could not verify a managed Store; inspect the saved recovery evidence")
        bindings = {
            "artifacts/" + name: digest
            for name, digest in collected.source_digests.items()
            if not name.startswith("../")
        }
        for name in _EXTRA_INPUTS:
            bindings[name] = _managed_source_digest(job / name)
        coverage = collected.managed_coverage
        if coverage is None:
            raise ValueError("CPU admission lost its verified Store")
        # The full collector and authoritative selection already checked all hashes. Do not add another full
        # history scan here; the writer lock and stable identities cover publication of the prepared facts.
        if any(_file_identity(job / name) != prior for name, prior in before.items()):
            raise ValueError("saved sources changed during CPU admission")
        _check_available(job, previous_job_id)
        if _job_identity(job) != identity or _local_job_identity(job) != local_identity:
            raise ValueError("job directory changed during CPU admission")
        prepared = PreparedAdmission(
            previous_job_id=previous_job_id,
            job_identity=identity,
            runtime_digest=_runtime_digest(),
            source_digests=bindings,
            collected=collected,
            store_coverage=coverage,
        )
        # A predecessor's evidence is immutable. A retry does not overwrite another CPU job's handoff.
        target = job / f"{PREPARED_EVIDENCE_PREFIX}{previous_job_id}.json"
        temp = target.with_name(target.name + f".{os.getpid()}.tmp")
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w") as file:
                file.write(prepared.model_dump_json())
                file.flush()
                os.fsync(file.fileno())
            os.link(temp, target)
        finally:
            temp.unlink(missing_ok=True)


def read_prepared_continuation(job: Path, previous_job_id: str) -> tuple[CollectedEvidence, dict[str, object]]:
    """Verify full source hashes and refresh accounting; never reuse a CPU job's budget or retry decision."""
    _check_available(job, previous_job_id)
    target = job / f"{PREPARED_EVIDENCE_PREFIX}{previous_job_id}.json"
    with run_lock(job / "artifacts" / "rollouts.jsonl"):
        local_identity = _local_job_identity(job)
        prepared = PreparedAdmission.model_validate_json(target.read_text())
        if (
            prepared.version != 2
            or prepared.previous_job_id != previous_job_id
            or prepared.job_identity != _job_identity(job)
            or prepared.runtime_digest != _runtime_digest()
        ):
            raise ValueError("CPU admission does not match this predecessor, directory or installed runtime")
        expected_names = {
            "artifacts/" + name for name in (prepared.collected.source_digests or {}) if not name.startswith("../")
        } | set(_EXTRA_INPUTS)
        if (
            not prepared.collected.source_digests
            or not _REQUIRED_ARTIFACTS <= prepared.collected.source_digests.keys()
            or set(prepared.source_digests) != expected_names
        ):
            raise ValueError("CPU admission has an incomplete source binding")
        # Keep the existing two-pass byte/stat verification. This does not turn mtime/size into result evidence.
        identities = {}
        for name, digest in prepared.source_digests.items():
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError("CPU admission has a source outside its job directory")
            identities[name] = _file_identity(job / name)
            if _managed_source_digest(job / name) != digest:
                raise ValueError(f"CPU admission source changed: {name}; prepare on CPUs again")
        fresh = _collect(job, accounting_only=True)
        if fresh.source_digests is None or fresh.accounting_snapshot is None:
            raise ValueError("continuation accounting changed while it was read")
        for name, digest in fresh.source_digests.items():
            if name.startswith("../") or name in _OUTCOME_FILES:
                continue
            if prepared.source_digests.get("artifacts/" + name) != digest:
                raise ValueError(f"CPU admission source changed during accounting: {name}")
        if any(_file_identity(job / name) != identity for name, identity in identities.items()):
            raise ValueError("CPU admission sources changed during accounting")
        if _job_identity(job) != prepared.job_identity or _local_job_identity(job) != local_identity:
            raise ValueError("job directory changed during GPU admission")
        # The outcome read was verified above; small-source hashes come from the fresh accounting collector.
        sources = dict(fresh.source_digests)
        for name, digest in prepared.source_digests.items():
            if name.startswith("artifacts/"):
                sources[name.removeprefix("artifacts/")] = digest
        _check_available(job, previous_job_id)
        return fresh.model_copy(
            update={
                **{name: getattr(prepared.collected, name) for name in _SAVED_FIELDS},
                "source_digests": sources,
                "unreadable_files": sorted(set(fresh.unreadable_files) | set(prepared.collected.unreadable_files)),
            }
        ), prepared.store_coverage
