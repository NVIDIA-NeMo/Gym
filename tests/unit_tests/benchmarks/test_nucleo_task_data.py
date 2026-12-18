# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract checks for the Nucleo benchmark's task table (tasks.jsonl) and the script that writes it."""

import hashlib
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from benchmarks.nucleo_prepare import prepare_tasks
from nemo_gym.data.tasks.harbor.parameterized import read_rows
from nemo_gym.data.tasks.harbor.task_data import TaskDataError, load_task_data_schema


NUCLEO_DIR = Path(__file__).resolve().parents[3] / "environments" / "nucleo"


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
        assert row.task_id == prepare_tasks.TASK_ID_PREFIX + row.task_data["target"].lower()


def test_task_ids_survive_the_yaml_round_trip_gym_puts_its_run_config_through():
    # Gym writes the run config with PyYAML and the servers read it with OmegaConf. They disagree about a bare key
    # such as `9e74`, which OmegaConf reads as the float 9e+74, so a plain lowercase PDB id breaks two targets.
    ids = [row.task_id for row in read_rows(NUCLEO_DIR)]
    document = yaml.safe_dump({task_id: "digest" for task_id in ids})
    assert list(OmegaConf.create(document)) == ids
    assert list(OmegaConf.create(yaml.safe_dump({"9e74": "digest"}))) != ["9e74"], (
        "the hazard this test guards is gone"
    )


def test_every_row_pins_the_same_nucleo_commit():
    commits = {row.task_data["nucleo_commit"] for row in read_rows(NUCLEO_DIR)}
    assert commits == {prepare_tasks.PINNED_COMMIT}


def test_every_row_carries_both_published_baselines():
    for row in read_rows(NUCLEO_DIR):
        for key in ("fleet_tm", "fleet_lddt", "postcasp_tm", "postcasp_lddt"):
            value = row.task_data[key]
            assert isinstance(value, float) and 0.0 <= value <= 1.0, (row.task_id, key, value)


def test_committed_verifier_tables_are_the_ones_generated_from_the_rows():
    rows = read_rows(NUCLEO_DIR)
    text = (NUCLEO_DIR / "dataset.toml").read_text(encoding="utf-8")
    tables = tomllib.loads(text)["gym"]["tasks"]
    assert set(tables) == {row.task_id for row in rows}
    for row in rows:
        data = row.task_data
        assert tables[row.task_id] == {
            "verifier": {
                "env": {
                    "NUCLEO_TARGET": data["target"],
                    "NUCLEO_REFERENCE_PATH": data["reference_path"],
                    "NUCLEO_REFERENCE_SHA256": data["reference_sha256"],
                }
            }
        }, row.task_id
    # The file is exactly what the generator writes, so a hand edit below the marker is caught too.
    generated = [{"task_id": row.task_id, "task_data": row.task_data} for row in rows]
    _, marker, below = text.partition(prepare_tasks.GENERATED_MARKER)
    assert marker
    assert below == "\n\n" + prepare_tasks.render_verifier_tables(generated)


def test_the_hand_written_part_of_dataset_toml_sets_no_per_task_table():
    text = (NUCLEO_DIR / "dataset.toml").read_text(encoding="utf-8")
    hand_written, _, _ = text.partition(prepare_tasks.GENERATED_MARKER)
    assert "gym.tasks" not in tomllib.loads(hand_written).get("gym", {})
    assert "[gym.tasks" not in hand_written


def test_readme_states_the_pin_and_lists_every_target_with_its_published_baselines():
    readme = (NUCLEO_DIR / "README.md").read_text(encoding="utf-8")
    assert prepare_tasks.PINNED_COMMIT in readme
    rows = read_rows(NUCLEO_DIR)
    assert f"| Tasks | {len(rows)} of the paper's 60" in readme
    for row in rows:
        data = row.task_data
        cells = [f"`{row.task_id}`", data["target"], data["eval_cell"], data["cutoff"]]
        cells += [f"{data[key]:.3f}" for key in ("fleet_tm", "fleet_lddt", "postcasp_tm", "postcasp_lddt")]
        assert "| " + " | ".join(cells) + " |" in readme, row.task_id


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
    assert [row["task_id"] for row in rows] == [
        f"{prepare_tasks.TASK_ID_PREFIX}t1",
        f"{prepare_tasks.TASK_ID_PREFIX}t2",
    ]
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


# --- the verifier tables in dataset.toml ---------------------------------------------------------------------------


def _row(task_id: str, target: str, path: str, digest: str) -> dict:
    return {
        "task_id": task_id,
        "task_data": {"target": target, "reference_path": path, "reference_sha256": digest},
    }


def test_verifier_tables_carry_the_target_and_its_pinned_reference():
    rows = [_row("t1", "T1", "benchmark/data/gt/external/T1.pdb", "a" * 64)]
    parsed = tomllib.loads(prepare_tasks.render_verifier_tables(rows))
    assert parsed == {
        "gym": {
            "tasks": {
                "t1": {
                    "verifier": {
                        "env": {
                            "NUCLEO_TARGET": "T1",
                            "NUCLEO_REFERENCE_PATH": "benchmark/data/gt/external/T1.pdb",
                            "NUCLEO_REFERENCE_SHA256": "a" * 64,
                        }
                    }
                }
            }
        }
    }


def test_write_verifier_tables_keeps_the_hand_written_part_and_replaces_the_rest(tmp_path):
    dataset_toml = tmp_path / "dataset.toml"
    hand_written = '[dataset]\nname = "x/y"\n\n[gym]\nlicense = "Apache 2.0"\n\n'
    dataset_toml.write_text(
        hand_written + prepare_tasks.GENERATED_MARKER + '\n\n[gym.tasks."old".verifier.env]\nA = "1"\n'
    )
    rows = [_row("t1", "T1", "benchmark/data/gt/external/T1.pdb", "b" * 64)]
    prepare_tasks.write_verifier_tables(rows, dataset_toml)
    text = dataset_toml.read_text()
    assert text.startswith(hand_written + prepare_tasks.GENERATED_MARKER)
    parsed = tomllib.loads(text)
    assert list(parsed["gym"]["tasks"]) == ["t1"]  # the stale table is gone
    assert parsed["dataset"] == {"name": "x/y"}
    prepare_tasks.write_verifier_tables(rows, dataset_toml)  # a second run changes nothing
    assert dataset_toml.read_text() == text


def test_write_verifier_tables_needs_the_marker(tmp_path):
    dataset_toml = tmp_path / "dataset.toml"
    dataset_toml.write_text('[dataset]\nname = "x/y"\n')
    with pytest.raises(prepare_tasks.PrepareError, match="no line"):
        prepare_tasks.write_verifier_tables([], dataset_toml)
    assert dataset_toml.read_text() == '[dataset]\nname = "x/y"\n'  # refused before anything is written


def test_main_writes_the_rows_and_the_tables_together(tmp_path):
    digests = _make_nucleo(tmp_path / "nucleo")
    out = tmp_path / "out"
    out.mkdir()
    dataset_toml = out / "dataset.toml"
    dataset_toml.write_text('[dataset]\nname = "x/y"\n\n' + prepare_tasks.GENERATED_MARKER + "\n")
    code = prepare_tasks.main(
        [
            "--nucleo", str(tmp_path / "nucleo"), "--output", str(out / "tasks.jsonl"),
            "--dataset-toml", str(dataset_toml), "--allow-other-commit",
        ]
    )  # fmt: skip
    assert code == 0
    tables = tomllib.loads(dataset_toml.read_text())["gym"]["tasks"]
    assert sorted(tables) == ["nucleo-t1", "nucleo-t2"]
    assert tables["nucleo-t2"]["verifier"]["env"]["NUCLEO_REFERENCE_SHA256"] == digests["T2"]
