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
"""The remote collector reads each large source a bounded number of times, and still sees a change during collection.

The parse hashes the bytes it reads, and that digest is the source's snapshot: every check that binds a source to a
recorded digest (quality binding, export receipt, health sources) uses it. A second reader proves the parsed bytes did
not change while they were read. For a Store run that is the Store reader, which compares the digest of the bytes it
parses; any other run hashes its parsed sources again in the closing snapshot. The real ``COLLECT_SCRIPT`` runs with
``open`` instrumented, as on a login node.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from nemo_gym.eval.recovery.evidence import (
    COLLECT_SCRIPT,
    CollectedEvidence,
    select_managed_evidence,
)
from tests.helpers.recovery_evidence import complete_job, ident, produce_quality, write_job_dir
from tests.helpers.recovery_store_runs import save_store_run


# Counts binary reads of artifacts/rollouts.jsonl. MUTATE=append adds a row just before the parse opens the file.
# MUTATE=aba rewrites the rows after the first in place (same size) once the parse has read the first one, and
# restores the bytes and modification time when the parse is done, so the file ends as it started; from the rewrite on
# it reports the file's stat as before it, so only a digest can see the rewrite. MUTATE=frozen
# rewrites the rewards after the first row in place (same size, not undone) once the parse has read that row, and
# from then on reports the file's stat as before the rewrite, as a filesystem with coarse timestamps would.
_INSTRUMENT = r"""
import builtins, os, sys
_open, _opens, _mode = builtins.open, [], os.environ.get("MUTATE")
_real_stat, _real_fstat, _frozen = os.stat, os.fstat, []
def _is_rollouts(path):
    return str(path).endswith(os.path.join("artifacts", "rollouts.jsonl"))
os.stat = lambda p, *a, **k: _frozen[0] if _frozen and _is_rollouts(p) else _real_stat(p, *a, **k)
os.fstat = lambda fd: _frozen[0] if _frozen and _is_rollouts(os.readlink(f"/proc/self/fd/{fd}")) else _real_fstat(fd)
class _FrozenRewriteReader:
    def __init__(self, path, handle):
        self._path, self._handle, self._lines = path, handle, 0
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        self._handle.close()
    def fileno(self):
        return self._handle.fileno()
    def readline(self, limit=-1):
        line = self._handle.readline(limit)
        if self._lines == 0 and line:
            _frozen.append(_real_stat(self._path))
            with _open(self._path, "r+b") as handle:
                rest = handle.read()[len(line):]
                handle.seek(len(line))
                handle.write(rest.replace(b'"reward":1.0', b'"reward":0.0'))
        self._lines += 1
        return line
class _ABAReader:
    def __init__(self, path, handle):
        self._path, self._handle, self._lines, self._original, self._stat = path, handle, 0, None, None
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        self._handle.close()
    def readline(self, limit=-1):
        if self._original is None:
            with _open(self._path, "rb") as handle:
                self._original = handle.read()
            self._stat = os.stat(self._path)
        if self._lines == 1:
            _frozen.append(self._stat)
            with _open(self._path, "r+b") as handle:
                handle.seek(self._first_length)
                handle.write(self._original[self._first_length:].replace(b"x", b"y"))
        line = self._handle.readline(limit)
        if not line:
            with _open(self._path, "wb") as handle:
                handle.write(self._original)
            os.utime(self._path, ns=(self._stat.st_atime_ns, self._stat.st_mtime_ns))
        elif self._lines == 0:
            self._first_length = len(line)
        self._lines += 1
        return line
def _counting_open(path, mode="r", *args, **kwargs):
    if str(path).endswith(os.path.join("artifacts", "rollouts.jsonl")) and mode == "rb":
        _opens.append(sys._getframe(1).f_code.co_name)
        if _mode == "append" and _opens[-1] == "rows":
            with _open(path, "ab") as handle:
                handle.write(b'{"_ng_task_index": 99, "_ng_rollout_index": 0, "reward": 0.0}\n')
        if _mode == "aba" and _opens[-1] == "rows":
            return _ABAReader(path, _open(path, mode, *args, **kwargs))
        if _mode == "frozen" and _opens[-1] == "rows":
            return _FrozenRewriteReader(path, _open(path, mode, *args, **kwargs))
    return _open(path, mode, *args, **kwargs)
builtins.open = _counting_open
import atexit
atexit.register(lambda: print("__OPENS:" + ",".join(_opens), file=sys.stderr))
"""


def run_collector_process(job: Path, *, mutate: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", _INSTRUMENT + COLLECT_SCRIPT, str(job), json.dumps(["agent", "mean/reward"])],
        capture_output=True,
        text=True,
        env={"PATH": "", **({"MUTATE": mutate} if mutate else {})},
    )


def run_collector(job: Path, *, mutate: str | None = None) -> tuple[CollectedEvidence, list[str]]:
    out = run_collector_process(job, mutate=mutate)
    assert out.returncode == 0, out.stderr
    opens = next(line for line in out.stderr.splitlines() if line.startswith("__OPENS:"))
    return CollectedEvidence.model_validate_json(out.stdout), opens.removeprefix("__OPENS:").split(",")


def finished_job(tmp_path: Path) -> Path:
    """A finished run with both digest-bound records the collector checks: a quality summary and a post-run receipt."""
    job = complete_job(tmp_path)
    produce_quality(job)
    receipt_path = job / "artifacts" / "rollouts_mlflow_export_done"
    assert json.loads(receipt_path.read_text())["version"] == 1
    assert (job / "artifacts" / "quality_summary.json").exists()
    return job


def test_a_run_without_a_store_reads_rollouts_by_one_parse_and_one_closing_hash(tmp_path) -> None:
    job = finished_job(tmp_path)
    collected, opens = run_collector(job)
    # No Store reader parses these sources again, so the closing snapshot hashes them to prove they did not change.
    assert opens == ["rows", "sha256"]
    assert collected.source_digests is not None
    assert collected.quality is not None and collected.mlflow["receipt"]["run_id"] == "postrun-run"


def test_a_store_run_reads_rollouts_by_one_parse(tmp_path) -> None:
    # Its Store reader parses the outcome files again and refuses bytes other than the collector's digests.
    save_store_run(tmp_path, "healthy", n=4)
    collected, opens = run_collector(tmp_path)
    assert opens == ["rows"]
    assert collected.managed_store and collected.source_digests is not None
    assert (
        collected.source_digests["rollouts.jsonl"]
        == hashlib.sha256((tmp_path / "artifacts" / "rollouts.jsonl").read_bytes()).hexdigest()
    )


def test_the_bound_checks_use_the_parsed_snapshot_digests(tmp_path) -> None:
    job = finished_job(tmp_path)
    collected, _ = run_collector(job)
    binding = collected.quality["provenance"]["rollout_artifact_digests"][0]
    assert binding["rollouts_jsonl_fpath"] == collected.source_digests["rollouts.jsonl"]
    assert collected.quality["source_matches"] is True


def padded_job(tmp_path: Path) -> Path:
    """Rows large enough that a pass reads them in several blocks, so a rewrite mid-pass is visible to it."""
    rows = [ident(t, reward=1.0, padding="x" * 300_000) for t in range(4)]
    return write_job_dir(tmp_path / "job", n=4, results=rows, failures=[])


def test_a_change_between_the_opening_snapshot_and_the_parse_is_unstable(tmp_path) -> None:
    collected, _ = run_collector(finished_job(tmp_path), mutate="append")
    assert collected.source_digests is None
    assert collected.quality["source_matches"] is False


def test_a_same_size_rewrite_during_the_parse_is_caught_even_when_undone_before_closing(tmp_path) -> None:
    job = padded_job(tmp_path)
    saved = job / "artifacts" / "rollouts.jsonl"
    original, mtime = saved.read_bytes(), saved.stat().st_mtime_ns

    collected, opens = run_collector(job, mutate="aba")

    # The bytes and modification time are back and every stat the collector takes is the original one, but the parse
    # digest covers the rewritten bytes and the closing hash the restored ones.
    assert (saved.read_bytes(), saved.stat().st_mtime_ns) == (original, mtime)
    assert opens == ["rows", "sha256"]
    assert collected.source_digests is None


def test_a_rewrite_during_a_store_runs_parse_is_refused_by_its_store_reader(tmp_path) -> None:
    save_store_run(tmp_path, "healthy", n=64)

    # The collector cannot see the rewrite: its stat checks are frozen and it skips the closing hash on a Store run.
    collected, opens = run_collector(tmp_path, mutate="frozen")
    assert opens == ["rows"]
    assert collected.source_digests is not None
    saved = (tmp_path / "artifacts" / "rollouts.jsonl").read_bytes()
    assert collected.source_digests["rollouts.jsonl"] != hashlib.sha256(saved).hexdigest()

    # The Store parses the rewritten rewards, so its digest differs from the collector's parse digest.
    selected = select_managed_evidence(collected, tmp_path)
    assert selected.managed_selection is None
    assert "between the collector and the Store reader" in selected.managed_reader_error
