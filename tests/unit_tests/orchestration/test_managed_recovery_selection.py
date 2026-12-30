# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Actual read-only Store selection through the stdlib projection and local executor; no real scheduler."""

import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from nemo_gym.eval.recovery.evidence import (
    COLLECT_SCRIPT,
    select_managed_evidence,
)
from nemo_gym.eval.recovery.planner import decide_from_collected
from nemo_gym.rollouts.rollout_store import RolloutStore
from tests.helpers.recovery_store_runs import collect_isolated, save_store_run
from tests.unit_tests.orchestration.test_eval_resubmit import _handle, _resumable_run, _sbatch_env
from tests.unit_tests.orchestration.test_eval_resubmit import _local_index as _local_index
from tests.unit_tests.orchestration.test_eval_resubmit import slurm_bin as slurm_bin
from tests.unit_tests.rollouts.test_rollout_recovery import runner_config as runner_config


def saved_bytes(job):
    return {str(p.relative_to(job)): hashlib.sha256(p.read_bytes()).hexdigest() for p in job.rglob("*") if p.is_file()}


def decide(c):
    return decide_from_collected(c, max_infra_retries=3, max_walltime_s=None, live_job=False)


@pytest.mark.parametrize(
    "case,action,state,attempts",
    [
        ("healthy", "noop", "scored", 0),
        ("wrong", "noop", "scored", 0),
        ("final_zero", "noop", "model_final", 0),
        ("judge", "reverify", "judge_recoverable", 1),
        ("prior_reservation", "stop", "unknown", 0),
        ("judge_then_reservation", "stop", "unknown", 1),
        ("infra", "resubmit", "retryable", 2),
        ("exhausted", "stop", "exhausted", 3),
        ("reset", "resubmit", "retryable", 0),
        ("unknown_kill", "stop", "unknown", 0),
        ("missing", "resubmit", "missing", 0),
        ("duplicate_history", "noop", "scored", 0),
    ],
)
def test_authoritative_store_selects_saved_outcomes_and_budgets(tmp_path, case, action, state, attempts):
    save_store_run(tmp_path, case)
    before = saved_bytes(tmp_path)
    raw = collect_isolated(tmp_path)
    assert decide(raw).action.value == "stop"  # unsupported remote-reader bridge remains explicit
    selected = select_managed_evidence(raw, tmp_path)
    result = decide(selected)
    assert selected.managed_reader_error is None
    assert (result.action.value, result.expected, result.counts) == (action, 1, {state: 1})
    assert result.evidence[0].attempts == attempts
    assert result.evidence[0].max_attempts == 3
    assert not result.duplicate_results
    assert saved_bytes(tmp_path) == before
    assert "synthetic saved answer" not in selected.model_dump_json()


@pytest.mark.parametrize(
    "case,action",
    [
        ("healthy", "noop"),
        ("wrong", "noop"),
        ("final_zero", "noop"),
        ("judge", "stop"),
        ("prior_reservation", "stop"),
        ("infra", "resubmit"),
        ("exhausted", "stop"),
        ("unknown_kill", "stop"),
    ],
)
def test_actual_local_slurm_executor_keeps_budget_and_never_regenerates_saved_answer(
    tmp_path, slurm_bin, case, action
):
    from nemo_gym.orchestration.submit import recover

    job, _, _ = _resumable_run(tmp_path)
    save_store_run(job, case, n=2)
    before = saved_bytes(job / "artifacts")
    result = recover(*_handle(job))
    assert result.decision.action.value == action
    assert (result.dispatched == "resubmit") is (action == "resubmit")
    if case == "judge":
        assert not result.ok and result.unsupported
        # Its one service has no node pool of its own: it runs on the whole allocation, so no judge-only job
        # can start it without the policy's nodes.
        assert "no served-judge execution profile" in result.unsupported and "vllm_model" in result.unsupported
        assert result.decision.counts == {"judge_recoverable": 1, "scored": 1}
        assert result.dispatched is None
    assert saved_bytes(job / "artifacts") == before
    assert (job / ".gym_infra_retries").read_text() == "2\n"
    if action == "resubmit":
        assert _sbatch_env(slurm_bin)["GYM_RESUBMIT_KEEP_BUDGET"] == "1"
        assert (job / ".gym_accumulated_walltime").read_text() == "7260\n"
    else:
        assert not (slurm_bin / "env").exists()
        assert (job / ".gym_accumulated_walltime").read_text() == "7200\n"


@pytest.mark.parametrize(
    "name",
    [
        "rollouts.jsonl",
        "rollouts_failures.jsonl",
        "rollouts_materialized_inputs.jsonl",
        "rollouts_resolved_config.yaml",
        "rollouts_aggregate_metrics.json",
        "quality_summary.json",
        "rollouts_manifest.json",
        "rollouts_attempts.jsonl",
        "rollouts_resubmit_offset",
        "../.gym_infra_retries",
        "../.gym_accumulated_walltime",
        "../.gym_job_chain",
    ],
)
def test_changed_history_between_collector_and_reader_stops(tmp_path, name):
    save_store_run(tmp_path, "healthy")
    raw = collect_isolated(tmp_path)
    path = tmp_path / "artifacts" / name
    path.write_bytes((path.read_bytes() if path.exists() else b"") + b"\n")
    after = select_managed_evidence(raw, tmp_path)
    assert after.managed_selection is None and decide(after).action.value == "stop"


def test_manifest_changed_during_store_read_stops(tmp_path, monkeypatch):
    save_store_run(tmp_path, "healthy")
    raw = collect_isolated(tmp_path)
    original = RolloutStore.read

    def changing(*args, **kwargs):
        store = original(*args, **kwargs)
        path = tmp_path / "artifacts/rollouts_manifest.json"
        path.write_bytes(path.read_bytes() + b"\n")
        return store

    monkeypatch.setattr(RolloutStore, "read", changing)
    after = select_managed_evidence(raw, tmp_path)
    assert after.managed_selection is None and decide(after).action.value == "stop"


@pytest.mark.parametrize("name", ["rollouts.jsonl", "rollouts_failures.jsonl"])
def test_an_outcome_appended_after_the_store_read_stops(tmp_path, monkeypatch, name):
    # The Store's digests cover the bytes it parsed; only the closing stat check sees a row saved after the parse.
    save_store_run(tmp_path, "infra")
    raw = collect_isolated(tmp_path)
    original = RolloutStore.read

    def appending(*args, **kwargs):
        store = original(*args, **kwargs)
        with (tmp_path / "artifacts" / name).open("ab") as handle:
            handle.write(b"{}\n")
        return store

    monkeypatch.setattr(RolloutStore, "read", appending)
    after = select_managed_evidence(raw, tmp_path)
    assert after.managed_selection is None
    assert "during authoritative selection" in after.managed_reader_error
    assert decide(after).action.value == "stop"


@pytest.mark.parametrize(("name", "kind"), [("rollouts.jsonl", "healthy"), ("rollouts_failures.jsonl", "infra")])
def test_a_same_size_rewrite_after_the_store_read_stops_when_stat_is_unchanged(tmp_path, monkeypatch, name, kind):
    # Within one timestamp tick a same-size rewrite changes no stat field; only the closing hash sees it.
    save_store_run(tmp_path, kind)
    raw = collect_isolated(tmp_path)
    path = tmp_path / "artifacts" / name
    original_read, real_stat, real_fstat = RolloutStore.read, os.stat, os.fstat
    frozen = {}

    def rewriting(*args, **kwargs):
        store = original_read(*args, **kwargs)
        data = bytearray(path.read_bytes())
        letter = next(i for i, byte in enumerate(data) if chr(byte).isalpha())
        data[letter] ^= 0x20
        frozen["stat"] = real_stat(path)
        path.write_bytes(bytes(data))
        return store

    def stat(target, *args, **kwargs):
        if "stat" in frozen and os.fspath(target) == os.fspath(path):
            return frozen["stat"]
        return real_stat(target, *args, **kwargs)

    def fstat(fd):
        if "stat" in frozen and os.readlink(f"/proc/self/fd/{fd}") == os.fspath(path):
            return frozen["stat"]
        return real_fstat(fd)

    monkeypatch.setattr(RolloutStore, "read", rewriting)
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(os, "fstat", fstat)
    after = select_managed_evidence(raw, tmp_path)
    assert "stat" in frozen and (tmp_path / "artifacts" / name).stat() == frozen["stat"]
    assert after.managed_selection is None
    assert "during authoritative selection" in after.managed_reader_error
    assert decide(after).action.value == "stop"


def test_outcome_files_linked_under_another_stem_are_selected(tmp_path):
    save_store_run(tmp_path, "healthy")
    artifacts = tmp_path / "artifacts"
    real = tmp_path / "real"
    real.mkdir()
    for path in list(artifacts.iterdir()):
        if path.name.startswith("rollouts"):
            target = real / path.name.replace("rollouts", "data", 1)
            path.rename(target)
            path.symlink_to(target)
    selected = select_managed_evidence(collect_isolated(tmp_path), tmp_path)
    assert selected.managed_selection is not None, selected.managed_reader_error


def test_missing_saved_attempt_cap_is_not_replaced_by_process_defaults(tmp_path):
    save_store_run(tmp_path, "infra")
    path = tmp_path / "artifacts/rollouts_manifest.json"
    payload = json.loads(path.read_text())
    payload["max_rollout_attempts"] = None
    path.write_text(json.dumps(payload))
    selected = select_managed_evidence(collect_isolated(tmp_path), tmp_path)
    assert selected.managed_selection is None
    assert "attempt cap" in selected.managed_reader_error
    assert decide(selected).action.value == "stop"


def test_superseded_journal_is_not_parsed_by_the_consumer(tmp_path):
    save_store_run(tmp_path, "healthy")
    (tmp_path / "artifacts/rollouts_attempts.jsonl").write_text("{}\n")
    selected = select_managed_evidence(collect_isolated(tmp_path), tmp_path)
    assert selected.managed_selection is None
    assert "superseded" in selected.managed_reader_error
    assert decide(selected).action.value == "stop"


def test_remote_connection_preserves_unsupported_reader_stop(tmp_path, slurm_bin, monkeypatch):
    from nemo_gym.orchestration.executors.connection import Connection, LocalConnection
    from nemo_gym.orchestration.executors.slurm import chain as slurm_chain
    from nemo_gym.orchestration.executors.slurm import executor as slurm_executor
    from nemo_gym.orchestration.executors.slurm import judge_job as slurm_judge_job
    from nemo_gym.orchestration.submit import recover

    job, _, _ = _resumable_run(tmp_path)
    save_store_run(job, "healthy", n=2)

    class RemoteTransport(Connection):
        # Execute the exact serialized commands locally, but expose the SSH capability boundary.
        def run(self, commands):
            return LocalConnection().run(commands)

        def copy(self, local, remote):
            raise AssertionError("read only")

        def write_text(self, remote, content, *, private=False):
            raise AssertionError("no dispatch")

    monkeypatch.setattr(slurm_chain, "get_connection", lambda hostname: RemoteTransport())
    monkeypatch.setattr(slurm_judge_job, "get_connection", lambda hostname: RemoteTransport())
    monkeypatch.setattr(slurm_executor, "get_connection", lambda hostname: RemoteTransport())
    result = recover(*_handle(job))
    assert result.decision.action.value == "stop" and result.dispatched is None
    assert "authoritative Store reader" in result.decision.reason
    assert not (slurm_bin / "env").exists()


@pytest.mark.parametrize("other", ["missing", "different-run"])
def test_reader_cannot_bind_collected_evidence_to_another_local_path(tmp_path, other):
    job = tmp_path / "job"
    save_store_run(job, "healthy")
    raw = collect_isolated(job)
    different = tmp_path / other
    if other == "different-run":
        save_store_run(different, "wrong")
    selected = select_managed_evidence(raw, different)
    assert selected.managed_selection is None
    assert decide(selected).action.value == "stop"


def test_managed_selection_never_materializes_a_whole_rollout_file(tmp_path, monkeypatch):
    save_store_run(tmp_path, "healthy")
    raw = collect_isolated(tmp_path)
    original = type(tmp_path).read_bytes

    def bounded(path):
        if path.name in {"rollouts.jsonl", "rollouts_failures.jsonl", "rollouts_materialized_inputs.jsonl"}:
            raise AssertionError("whole rollout artifact read is not bounded")
        return original(path)

    monkeypatch.setattr(type(tmp_path), "read_bytes", bounded)
    selected = select_managed_evidence(raw, tmp_path)
    assert selected.managed_reader_error is None
    assert decide(selected).action.value == "noop"


class _CountingFile:
    """A binary file that adds the bytes each read returns to ``counts[name]``."""

    def __init__(self, file, counts, name):
        self._file, self._counts, self._name = file, counts, name

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self._file.__exit__(*args)

    def __getattr__(self, attribute):
        return getattr(self._file, attribute)

    def read(self, *args):
        data = self._file.read(*args)
        self._counts[self._name] += len(data)
        return data

    def readline(self, *args):
        data = self._file.readline(*args)
        self._counts[self._name] += len(data)
        return data


def test_managed_selection_reads_each_outcome_file_twice(tmp_path, monkeypatch):
    # The Store hashes the outcome bytes it parses, and one closing hash checks them after the selection. Hashing the
    # files again before the selection, or twice after it, would read multi-hundred-GB histories several more times
    # before a continuation can start.
    save_store_run(tmp_path, "infra", n=64)
    raw = collect_isolated(tmp_path)
    artifacts = tmp_path / "artifacts"
    sizes = {name: (artifacts / name).stat().st_size for name in ("rollouts.jsonl", "rollouts_failures.jsonl")}
    counts = Counter()
    path_open = type(tmp_path).open

    def counting(path, mode="r", *args, **kwargs):
        file = path_open(path, mode, *args, **kwargs)
        return _CountingFile(file, counts, path.name) if path.name in sizes and "b" in mode else file

    monkeypatch.setattr(type(tmp_path), "open", counting)
    selected = select_managed_evidence(raw, tmp_path)
    assert selected.managed_reader_error is None
    assert decide(selected).action.value == "resubmit"
    assert {name: counts[name] for name in sizes} == {name: 2 * size for name, size in sizes.items()}


def test_a_rewrite_during_the_store_read_is_refused_even_when_undone_after_it(tmp_path, monkeypatch):
    # A same-size rewrite that the Store parses and that is undone before the selection ends leaves the bytes on
    # disk as the collector read them. Only the digest of what the Store parsed shows the Store read other bytes.
    save_store_run(tmp_path, "healthy", n=64)
    raw = collect_isolated(tmp_path)
    saved = tmp_path / "artifacts" / "rollouts.jsonl"
    original = saved.read_bytes()
    stat = saved.stat()
    rewritten = original[:-12] + original[-12:].replace(b"1.0", b"0.0")
    assert len(rewritten) == len(original) and rewritten != original
    read = RolloutStore.read.__func__

    def rewriting_read(cls, *args, **kwargs):
        path_open = type(saved).open

        def opening(path, mode="r", *a, **k):
            file = path_open(path, mode, *a, **k)
            if path == saved and mode == "rb":
                # The rewrite lands after the reader has buffered the first rows, so it parses a mix.
                file.readline()
                file.seek(0)
                saved.write_bytes(rewritten)
            return file

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(type(saved), "open", opening)
            store = read(cls, *args, **kwargs)
        saved.write_bytes(original)
        os.utime(saved, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        return store

    monkeypatch.setattr(RolloutStore, "read", classmethod(rewriting_read))
    selected = select_managed_evidence(raw, tmp_path)
    assert saved.read_bytes() == original
    assert selected.managed_selection is None
    assert "between the collector and the Store reader" in selected.managed_reader_error
    assert decide(selected).action.value == "stop"


def _select_counting_resolves(job):
    raw = collect_isolated(job)
    calls = Counter()
    resolve = type(job).resolve

    def counting(path, *args, **kwargs):
        calls[path.name] += 1
        return resolve(path, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(type(job), "resolve", counting)
        return select_managed_evidence(raw, job), calls


def test_managed_selection_resolves_paths_per_file_not_per_record(tmp_path):
    # Path.resolve walks the filesystem, so one call per selected record is slow for large runs on shared storage.
    calls = {}
    for n in (2, 12):
        job = tmp_path / f"run-{n}"
        save_store_run(job, "exhausted", n=n)
        selected, calls[n] = _select_counting_resolves(job)
        assert selected.managed_reader_error is None
        assert decide(selected).counts == {"exhausted": 1, "scored": n - 1}
        assert sorted(row["_line"] for row in selected.results) == list(range(n - 1))
        assert [row["_line"] for row in selected.failures] == [2]
    assert calls[2] == calls[12]


@pytest.mark.parametrize("reader", ["managed", "collector"])
def test_snapshot_hash_memory_is_bounded_on_large_sparse_file(tmp_path, reader):
    import tracemalloc

    from nemo_gym.eval.recovery.evidence import _managed_source_digest

    path = tmp_path / "large.jsonl"
    size = 256 << 20
    with path.open("wb") as stream:
        stream.truncate(size)
    digest = _managed_source_digest if reader == "managed" else collector_hash()
    tracemalloc.start()
    result = digest(path)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    expected = hashlib.sha256()
    block = bytes(1 << 20)
    for _ in range(size // len(block)):
        expected.update(block)
    assert result == expected.hexdigest()
    assert peak < 4 << 20


def collector_hash():
    # Exercise the exact stdlib function serialized to the host, without starting collection.
    import ast
    import os

    namespace = {"os": os, "hashlib": hashlib}
    node = next(
        node for node in ast.parse(COLLECT_SCRIPT).body if isinstance(node, ast.FunctionDef) and node.name == "sha256"
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), "collector-hash", "exec"), namespace)
    return namespace["sha256"]


@pytest.mark.parametrize("reader", ["managed", "collector"])
@pytest.mark.parametrize("mutation", ["append", "replace", "rewrite"])
def test_hashing_rejects_mid_read_file_mutation(tmp_path, monkeypatch, reader, mutation):
    import builtins

    from nemo_gym.eval.recovery.evidence import _managed_source_digest

    path = tmp_path / "source.jsonl"
    path.write_bytes(b"a" * (2 << 20))
    original = builtins.open
    mutated = False

    class MutatingRead:
        def __init__(self, source):
            self.source = source

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.source.close()

        def fileno(self):
            return self.source.fileno()

        def read(self, size):
            nonlocal mutated
            block = self.source.read(size)
            if block and not mutated:
                mutated = True
                if mutation == "replace":
                    replacement = tmp_path / "replacement"
                    with original(replacement, "wb") as stream:
                        stream.write(b"a" * (2 << 20))
                    replacement.replace(path)
                else:
                    with original(path, "ab" if mutation == "append" else "r+b") as stream:
                        stream.write(b"b")
                    if mutation == "rewrite":
                        # A same-size rewrite is visible to a single pass only through its timestamps, which a
                        # coarse filesystem may leave unchanged within one tick; move them past any tick here. The
                        # same-tick case is caught at the collector's run level (test_collector_source_reads).
                        stat = os.stat(path)
                        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
            return block

    def instrumented_open(target, mode="r", *args, **kwargs):
        source = original(target, mode, *args, **kwargs)
        return MutatingRead(source) if str(target) == str(path) and mode == "rb" else source

    def instrumented_path_open(target, mode="r", *args, **kwargs):
        return instrumented_open(target, mode, *args, **kwargs)

    if reader == "managed":
        monkeypatch.setattr(type(path), "open", instrumented_path_open)
        digest = _managed_source_digest
    else:
        monkeypatch.setattr(builtins, "open", instrumented_open)
        digest = collector_hash()
    with pytest.raises(RuntimeError, match="changed while hashing"):
        digest(path)
    assert mutated


async def test_actual_collection_native_outcomes_reach_managed_recovery(runner_config, monkeypatch, tmp_path):
    from tests.unit_tests.rollouts.test_rollout_recovery import (
        test_typed_episode_outcomes_settle_stop_or_retry_through_collection_and_resume as produce,
    )

    runner_config.output_jsonl_fpath = str(tmp_path / "artifacts/rollouts.jsonl")
    await produce(runner_config, monkeypatch)
    before = saved_bytes(tmp_path)
    selected = select_managed_evidence(collect_isolated(tmp_path), tmp_path)
    result = decide(selected)
    assert selected.managed_reader_error is None
    assert result.action.value == "stop"
    assert result.expected == 7 and not result.duplicate_results
    assert saved_bytes(tmp_path) == before
    states = {item.identity[0]: item.state.value for item in result.evidence}
    proof = {
        "states": states,
        "attempts": {item.identity[0]: item.attempts for item in result.evidence},
        "selected_results": len(selected.results),
        "selected_failures": len(selected.failures),
        "no_source_mutation": True,
        "action": result.action.value,
    }
    (tmp_path / "consumer-proof.json").write_text(json.dumps(proof, indent=2))
    assert states == {
        0: "scored",
        1: "model_final",
        2: "exhausted",
        3: "judge_recoverable",
        4: "unknown",
        5: "scored",
        6: "unknown",
    }
    assert result.evidence[2].attempts == 3


@pytest.mark.parametrize(
    "kind,selected_kind,expected",
    [
        (None, None, "model_final"),
        ("provider_unavailable", None, "unknown"),
        (None, "provider_unavailable", "unknown"),
    ],
)
def test_managed_canonical_final_zero_does_not_override_explicit_cause(tmp_path, kind, selected_kind, expected):
    save_store_run(tmp_path, "final_zero")
    path = tmp_path / "artifacts/rollouts_failures.jsonl"
    row = json.loads(path.read_text())
    row["_ng_failure_class"] = "model_policy_response_timeout"
    row["failure_kind"] = kind
    if selected_kind:
        row["_ng_failure_id"] = "selected"
        row["_ng_failure_events"] = {
            "selected": {
                "event_id": "selected",
                "failure_kind": selected_kind,
                "boundary": "model",
                "operation": "model.request",
            }
        }
    path.write_text(json.dumps(row) + "\n")
    selected = select_managed_evidence(collect_isolated(tmp_path), tmp_path)
    assert selected.managed_reader_error is None
    assert decide(selected).evidence[0].state.value == expected


def test_managed_terminal_infrastructure_is_not_a_model_zero(tmp_path):
    save_store_run(tmp_path, "final_zero")
    path = tmp_path / "artifacts/rollouts_failures.jsonl"
    row = json.loads(path.read_text())
    row["_ng_failure_class"] = "provider_unavailable"
    row["failure_kind"] = None
    path.write_text(json.dumps(row) + "\n")
    selected = select_managed_evidence(collect_isolated(tmp_path), tmp_path)
    assert decide(selected).action.value == "stop"
    assert decide(selected).evidence[0].state.value == "unknown"


@pytest.mark.parametrize("age", ["fresh", "aged"])
@pytest.mark.parametrize("reader", ["managed"])
def test_a_same_tick_in_place_rewrite_is_refused_when_stat_cannot_see_it(tmp_path, monkeypatch, reader, age):
    # Coarse filesystem timestamps: freeze every stat result, so only the bytes show the rewrite.
    # The collector hashes each snapshot in one pass and checks the bytes it parses against the opening snapshot
    # instead: see test_collector_source_reads.py.
    import builtins
    import os

    from nemo_gym.eval.recovery.evidence import _managed_source_digest

    path = tmp_path / "source.jsonl"
    path.write_bytes(b"a" * (2 << 20))
    if age == "aged":
        os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    frozen = os.stat(path)
    monkeypatch.setattr(os, "fstat", lambda _fd: frozen)
    monkeypatch.setattr(os, "stat", lambda *_args, **_kwargs: frozen)
    digest = _managed_source_digest if reader == "managed" else collector_hash()
    original_read = None

    def rewrite_once(read):
        def wrapped(size):
            nonlocal original_read
            block = read(size)
            if block and original_read is None:
                original_read = block
                with builtins.open(path, "r+b") as stream:
                    stream.write(b"b")
            return block

        return wrapped

    opener = builtins.open

    def instrumented(target, mode="r", *args, **kwargs):
        source = opener(target, mode, *args, **kwargs)
        if str(target) == str(path) and mode == "rb" and original_read is None:
            source.read = rewrite_once(source.read)
        return source

    monkeypatch.setattr(builtins, "open", instrumented)
    monkeypatch.setattr(type(path), "open", lambda target, mode="r", *a, **k: instrumented(target, mode, *a, **k))
    with pytest.raises(RuntimeError, match="changed while hashing"):
        digest(path)


@pytest.mark.parametrize("reader", ["managed", "collector"])
def test_an_unchanged_file_gets_the_same_digest_from_both_readers(tmp_path, reader):
    from nemo_gym.eval.recovery.evidence import _managed_source_digest

    path = tmp_path / "source.jsonl"
    path.write_bytes(b"a" * (2 << 20) + b"tail")
    digest = _managed_source_digest if reader == "managed" else collector_hash()
    assert digest(path) == hashlib.sha256(b"a" * (2 << 20) + b"tail").hexdigest()
    assert digest(tmp_path / "absent.jsonl") is None


def test_public_cli_fails_acceptance_without_resubmitting_a_complete_store(tmp_path, slurm_bin, monkeypatch):
    """The real entrypoint/executor reads the Store; only scheduler binaries are local test doubles."""
    import sys

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    job, _, _ = _resumable_run(tmp_path)
    save_store_run(job, "healthy", n=2)
    before = saved_bytes(job)
    result = subprocess.run(
        [
            str(Path(sys.executable).with_name("gym")),
            "eval",
            "resubmit",
            *_handle(job),
            "--recover",
            "--max-unhealthy-fraction",
            "0.02",
        ],
        cwd=Path(__file__).resolve().parents[3],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1, result.stderr
    assert result.stdout.strip(), result.stderr
    outcome = json.loads(result.stdout.strip().splitlines()[-1])
    assert outcome["decision"]["action"] == "noop"
    assert outcome["decision"]["counts"] == {"scored": 2}
    assert outcome["gate_task"]["status"] == "FAILED"
    assert outcome["dispatched"] is None
    assert not (slurm_bin / "env").exists()
    assert saved_bytes(job) == before
