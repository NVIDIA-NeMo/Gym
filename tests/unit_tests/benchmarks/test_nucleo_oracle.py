# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Nucleo oracle (`solution/solve.template.sh`): what it renders to, and what it writes.

The oracle fetches the reference from the pinned Nucleo commit, so these tests point it at a local `file://` stand-in
for GitHub with a synthetic reference and a row whose pin matches it. No test uses the network.
"""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.nucleo_prepare.prepare_tasks import PINNED_COMMIT
from nemo_gym.data.tasks.harbor.parameterized import read_rows, render_template_folder


NUCLEO_DIR = Path(__file__).resolve().parents[3] / "environments" / "nucleo"
SYNTHETIC_PATH = "benchmark/data/gt/external/ZZ1.pdb"
SYNTHETIC_PDB = (
    "ATOM      1  C1'   G A   1       1.000   2.000   3.000  1.00  0.00           C\n"
    "ATOM      2  C1'   C A   2       4.000   5.000   6.000  1.00  0.00           C\n"
    "END\n"
)


def _render(tmp_path: Path, rows: list[dict]) -> Path:
    """The template of this folder with `rows` as its only rows, rendered; returns the rendered dataset folder."""
    template = tmp_path / "template"
    shutil.copytree(NUCLEO_DIR, template, ignore=shutil.ignore_patterns("__pycache__"))
    (template / "tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return render_template_folder(template, tmp_path / "rendered")


def _synthetic_row(task_id: str, path: str, data: bytes) -> dict:
    row = json.loads(next(line for line in (NUCLEO_DIR / "tasks.jsonl").read_text().splitlines()))
    row["task_id"] = task_id
    row["task_data"].update(reference_path=path, reference_sha256=hashlib.sha256(data).hexdigest())
    return row


@pytest.fixture
def oracle(tmp_path):
    """Run a rendered solve.sh against a local stand-in for GitHub; returns (exit status, output, bundle folder)."""
    web = tmp_path / "web"
    bundle = tmp_path / "bundle"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)

    def run(row: dict, served: bytes | None) -> tuple[int, str, Path]:
        rendered = _render(tmp_path, [row])
        if served is not None:
            target = web / row["task_data"]["reference_path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(served)
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "NUCLEO_ORACLE_BASE_URL": web.as_uri(),
            "NUCLEO_ORACLE_BUNDLE": str(bundle),
            "NUCLEO_ORACLE_RETRY_SECONDS": "0",
        }
        script = rendered / row["task_id"] / "solution" / "solve.sh"
        done = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=120)
        return done.returncode, done.stdout + done.stderr, bundle

    return run


# --- what it renders to ----------------------------------------------------------------------------------------------


def test_every_row_renders_an_oracle_that_pins_that_rows_reference_and_the_nucleo_commit(tmp_path):
    rows = read_rows(NUCLEO_DIR)
    rendered = _render(tmp_path, [{"task_id": row.task_id, "task_data": row.task_data} for row in rows])
    for row in rows:
        script = rendered / row.task_id / "solution" / "solve.sh"
        text = script.read_text()
        assert "{{" not in text and "}}" not in text, row.task_id
        assert f'REFERENCE_PATH = "{row.task_data["reference_path"]}"' in text
        assert f'REFERENCE_SHA256 = "{row.task_data["reference_sha256"]}"' in text
        assert f"/nucleo/{PINNED_COMMIT}" in text and row.task_data["nucleo_commit"] == PINNED_COMMIT
        assert subprocess.run(["bash", "-n", str(script)]).returncode == 0, row.task_id
        assert script.stat().st_mode & 0o100


# --- what it writes --------------------------------------------------------------------------------------------------


def test_the_oracle_ships_the_reference_as_five_expert_models(oracle):
    status, output, bundle = oracle(
        _synthetic_row("zz1", SYNTHETIC_PATH, SYNTHETIC_PDB.encode()), SYNTHETIC_PDB.encode()
    )
    assert status == 0, output
    assert sorted(path.name for path in (bundle / "expert").iterdir()) == [f"rank_0{rank}.pdb" for rank in range(1, 6)]
    assert {(bundle / "expert" / f"rank_0{rank}.pdb").read_text() for rank in range(1, 6)} == {SYNTHETIC_PDB}
    assert not (bundle / "DO_NOT_SHIP.md").exists() and not (bundle / "base").exists()


def test_what_the_oracle_writes_is_a_bundle_the_verifier_scores(oracle):
    spec = importlib.util.spec_from_file_location(
        "nucleo_score_bundle_for_oracle", NUCLEO_DIR / "tests" / "score_bundle.py"
    )
    score_bundle = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = score_bundle
    try:
        spec.loader.exec_module(score_bundle)
        _, _, bundle = oracle(_synthetic_row("zz1", SYNTHETIC_PATH, SYNTHETIC_PDB.encode()), SYNTHETIC_PDB.encode())
        source, models, withheld = score_bundle.find_bundle(bundle)
    finally:
        del sys.modules[spec.name]
    assert (source, withheld, [model.name for model in models]) == ("expert", False, list(score_bundle.MODEL_NAMES))


def test_a_reference_that_is_not_the_pinned_file_is_refused_and_nothing_is_written(oracle):
    row = _synthetic_row("zz1", SYNTHETIC_PATH, SYNTHETIC_PDB.encode())
    status, output, bundle = oracle(row, SYNTHETIC_PDB.replace("1.000", "9.999").encode())
    assert status != 0
    assert "sha256" in output and "pins" in output
    assert not bundle.exists()


def test_a_reference_that_cannot_be_fetched_fails_the_oracle(oracle):
    row = _synthetic_row("zz1", SYNTHETIC_PATH, SYNTHETIC_PDB.encode())
    status, output, bundle = oracle(row, None)
    assert status != 0
    assert "attempt 5 of 5" in output
    assert not bundle.exists()


def test_an_mmcif_reference_is_written_as_pdb_models(oracle):
    gemmi = pytest.importorskip("gemmi")
    pdb_structure = gemmi.read_pdb_string(SYNTHETIC_PDB)
    pdb_structure.setup_entities()
    cif = pdb_structure.make_mmcif_document().as_string().encode()
    row = _synthetic_row("zz2", "benchmark/data/gt/external/ZZ2.cif", cif)
    status, output, bundle = oracle(row, cif)
    assert status == 0, output
    written = gemmi.read_structure(str(bundle / "expert" / "rank_01.pdb"))
    assert [residue.name.strip() for residue in written[0][0]] == ["G", "C"]
    assert (bundle / "expert" / "rank_01.pdb").read_bytes() == (bundle / "expert" / "rank_05.pdb").read_bytes()
