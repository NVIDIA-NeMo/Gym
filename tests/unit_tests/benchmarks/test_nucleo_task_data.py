# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract checks for the Nucleo benchmark's task table (tasks.jsonl) and the script that writes it."""

import hashlib
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

from nemo_gym.data.tasks.harbor.parameterized import read_rows
from nemo_gym.data.tasks.harbor.task_data import TaskDataError, load_task_data_schema


NUCLEO_DIR = Path(__file__).resolve().parents[3] / "environments" / "nucleo"


def _load_prepare_tasks():
    spec = importlib.util.spec_from_file_location("nucleo_prepare_tasks", NUCLEO_DIR / "prepare_tasks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare_tasks = _load_prepare_tasks()


# --- the committed table -------------------------------------------------------------------------------------------


def test_every_committed_row_satisfies_task_data():
    schema = load_task_data_schema(NUCLEO_DIR)
    assert schema is not None
    rows = read_rows(NUCLEO_DIR)
    assert rows
    for row in rows:
        schema.validate(row.task_data, task_id=row.task_id)


def test_table_is_the_32_public_targets():
    rows = read_rows(NUCLEO_DIR)
    assert len(rows) == 32
    cells = [row.task_data["eval_cell"] for row in rows]
    assert (cells.count("external"), cells.count("internal")) == (27, 5)
    assert [row.task_id for row in rows] == sorted(row.task_id for row in rows)
    for row in rows:
        assert row.task_id == row.task_data["target"].lower()


def test_every_row_pins_the_same_nucleo_commit():
    commits = {row.task_data["nucleo_commit"] for row in read_rows(NUCLEO_DIR)}
    assert commits == {prepare_tasks.PINNED_COMMIT}


def test_every_row_carries_both_published_baselines():
    for row in read_rows(NUCLEO_DIR):
        for key in ("fleet_tm", "fleet_lddt", "postcasp_tm", "postcasp_lddt"):
            value = row.task_data[key]
            assert isinstance(value, float) and 0.0 <= value <= 1.0, (row.task_id, key, value)


def test_descriptions_cannot_be_mistaken_for_template_placeholders():
    for row in read_rows(NUCLEO_DIR):
        assert "{{" not in row.task_data["description"] and "}}" not in row.task_data["description"], row.task_id


def test_task_data_refuses_a_reference_path_outside_the_benchmark_data():
    schema = load_task_data_schema(NUCLEO_DIR)
    row = read_rows(NUCLEO_DIR)[0]
    bad = {**row.task_data, "reference_path": "../../etc/passwd"}
    with pytest.raises(TaskDataError, match="reference_path"):
        schema.validate(bad, task_id=row.task_id)


# --- the generator, against a synthetic Nucleo tree ---------------------------------------------------------------


def _write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join("\t".join(line) for line in [header, *rows]) + "\n")


def _make_nucleo(root: Path, *, targets=("T2", "T1")) -> dict[str, str]:
    """A minimal Nucleo tree with one reference file per target; returns each target's reference sha256."""
    digests = {}
    external, public, paper = [], [], []
    for label in targets:
        reference = root / "benchmark" / "data" / "gt" / "external" / f"{label}.pdb"
        reference.parent.mkdir(parents=True, exist_ok=True)
        reference.write_text(f"ATOM  reference of {label}\n")
        digests[label] = hashlib.sha256(reference.read_bytes()).hexdigest()
        external.append([label.lower(), "", f"benchmark/data/gt/external/{label}.pdb", digests[label]])
        public.append([label, "external", "2025-06-30", f"Description of {label}"])
        paper.append(["nucleo_casp_fleet", label.lower(), "75", "0.5", "0.7"])
        paper.append(["nucleo_post_casp", label.lower(), "75", "0.6", ""])
    _write_tsv(
        root / "evals/structure_external/targets.tsv", ["target", "deposit", "reference", "reference_sha256"], external
    )
    _write_tsv(
        root / "evals/structure_internal/targets.tsv", ["target", "deposit", "reference", "reference_sha256"], []
    )
    _write_tsv(root / "agentic/benchmark/targets_public.tsv", ["target", "part", "cutoff", "description"], public)
    _write_tsv(
        root / "evals/paper_results/per_target.tsv",
        ["model", "target", "n_structures", "best5_tm", "best5_lddt"],
        paper,
    )
    return digests


def test_build_rows_joins_the_tables_and_sorts_by_task_id(tmp_path):
    digests = _make_nucleo(tmp_path)
    rows = prepare_tasks.build_rows(tmp_path)
    assert [row["task_id"] for row in rows] == ["t1", "t2"]
    data = rows[0]["task_data"]
    assert data == {
        "target": "T1",
        "cutoff": "2025-06-30",
        "description": "Description of T1",
        "eval_cell": "external",
        "reference_path": "benchmark/data/gt/external/T1.pdb",
        "reference_sha256": digests["T1"],
        "nucleo_commit": prepare_tasks.PINNED_COMMIT,
        "fleet_tm": 0.5,
        "fleet_lddt": 0.7,
        "postcasp_tm": 0.6,
        "postcasp_lddt": None,  # an empty cell is a missing score, not zero
    }


def test_generated_rows_satisfy_task_data_and_survive_a_round_trip(tmp_path):
    _make_nucleo(tmp_path)
    output = tmp_path / "out" / "tasks.jsonl"
    output.parent.mkdir()
    prepare_tasks.write_rows(prepare_tasks.build_rows(tmp_path), output)
    schema = load_task_data_schema(NUCLEO_DIR)
    for row in read_rows(output.parent):
        schema.validate(row.task_data, task_id=row.task_id)


def test_a_changed_reference_is_refused(tmp_path):
    _make_nucleo(tmp_path)
    (tmp_path / "benchmark/data/gt/external/T1.pdb").write_text("ATOM  tampered\n")
    with pytest.raises(prepare_tasks.PrepareError, match="T1.*sha256"):
        prepare_tasks.build_rows(tmp_path)


def test_a_missing_reference_file_is_refused(tmp_path):
    _make_nucleo(tmp_path)
    (tmp_path / "benchmark/data/gt/external/T2.pdb").unlink()
    with pytest.raises(prepare_tasks.PrepareError, match="T2.*missing reference file"):
        prepare_tasks.build_rows(tmp_path)


def test_a_target_whose_reference_does_not_ship_is_refused(tmp_path):
    _make_nucleo(tmp_path)
    _write_tsv(
        tmp_path / "evals/structure_internal/targets.tsv",
        ["target", "deposit", "reference", "reference_sha256"],
        [["private1", "", "", "0" * 64]],
    )
    _write_tsv(
        tmp_path / "agentic/benchmark/targets_public.tsv",
        ["target", "part", "cutoff", "description"],
        [["PRIVATE1", "internal", "2026-04-28", "A target without a shipped reference"]],
    )
    with pytest.raises(prepare_tasks.PrepareError, match="PRIVATE1.*does not ship"):
        prepare_tasks.build_rows(tmp_path)


def test_a_target_without_a_published_baseline_is_refused(tmp_path):
    _make_nucleo(tmp_path)
    _write_tsv(
        tmp_path / "evals/paper_results/per_target.tsv",
        ["model", "target", "n_structures", "best5_tm", "best5_lddt"],
        [["nucleo_casp_fleet", "t1", "75", "0.5", "0.7"], ["nucleo_post_casp", "t1", "75", "0.6", "0.7"]],
    )
    with pytest.raises(prepare_tasks.PrepareError, match="T2.*published"):
        prepare_tasks.build_rows(tmp_path)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_check_commit_accepts_only_the_expected_commit(tmp_path):
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}  # fmt: skip
    run = lambda *args: subprocess.run(
        ["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True, env=env
    )  # noqa: E731
    run("init", "-q")
    (tmp_path / "file").write_text("x")
    run("add", "file")
    run("-c", "commit.gpgsign=false", "commit", "-q", "-m", "init")
    head = run("rev-parse", "HEAD").stdout.strip()
    prepare_tasks.check_commit(tmp_path, expected=head)
    with pytest.raises(prepare_tasks.PrepareError, match="not the pinned"):
        prepare_tasks.check_commit(tmp_path, expected="0" * 40)
    with pytest.raises(prepare_tasks.PrepareError, match="not the pinned"):
        prepare_tasks.check_commit(tmp_path / "missing", expected=head)
