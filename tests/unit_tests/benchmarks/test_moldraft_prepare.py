# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MolDraft preparation on a made-up copy in MolDraft-data's layout: no MolDraft data is read or fetched."""

import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.moldraft import prepare as moldraft_prepare
from resources_servers.moldraft.app import MolDraftTask


def _copy(root: Path) -> dict[str, str]:
    files = {
        "configuration/system_prompt.txt": "You build molecules.\n",
        "configuration/user_prompt.txt": "Write answer.xyz for {anonymous_png}.\n",
        "data/index.csv": "id,category,image,reference\n"
        "water_ref,literature,png/water_ref.png,xyz/water_ref.xyz\n"
        "ammonia_ref,VSEPR-curated,png/ammonia_ref.png,xyz/ammonia_ref.xyz\n",
        "data/descriptors.tsv": "name\tcharge\tmultiplicity\nwater_ref\t0\t1\nammonia_ref\t1\t2\n",
        "benchmark/structure_verifier.py": "# stand-in\n",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()}


def test_rows_hold_released_prompts_and_anonymous_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(moldraft_prepare, "PINNED_SHA256", _copy(tmp_path / "copy"))

    output = moldraft_prepare.prepare(str(tmp_path / "copy"), tmp_path / "rows.jsonl")

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    by_reference = {row["verifier_metadata"]["reference"]: row for row in rows}
    assert sorted(by_reference) == ["data/xyz/ammonia_ref.xyz", "data/xyz/water_ref.xyz"]
    ammonia = by_reference["data/xyz/ammonia_ref.xyz"]
    case_id = ammonia["verifier_metadata"]["case_id"]
    assert MolDraftTask.model_validate(ammonia["verifier_metadata"]) == MolDraftTask(
        case_id=case_id,
        category="VSEPR-curated",
        png="data/png/ammonia_ref.png",
        png_name=f"{case_id}.png",
        reference="data/xyz/ammonia_ref.xyz",
        charge=1,
        uhf=1,
    )
    params = ammonia["responses_create_params"]
    assert params["input"] == [
        {"role": "system", "content": "You build molecules.\n"},
        {"role": "user", "content": f"Write answer.xyz for {case_id}.png.\n"},
    ]
    assert params["parallel_tool_calls"] is False
    assert [tool["name"] for tool in params["tools"]] == [
        "view_png_file",
        "bash_kernel",
        "view_molecule",
        "constraint_xtb",
    ]
    assert sorted(row["verifier_metadata"]["case_id"] for row in rows) == ["mol_0001", "mol_0002"]
    assert "ammonia" not in json.dumps(params)


def test_a_copy_from_another_commit_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(moldraft_prepare, "PINNED_SHA256", _copy(tmp_path))
    (tmp_path / "data/index.csv").write_text("id,category,image,reference\n")
    with pytest.raises(ValueError, match="differs from MolDraft-data commit"):
        moldraft_prepare.prepare(str(tmp_path), tmp_path / "rows.jsonl")
    assert not (tmp_path / "rows.jsonl").exists()


def test_preparation_needs_a_local_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOLDRAFT_DATA_DIR", raising=False)
    with pytest.raises(ValueError, match="does not download it"):
        moldraft_prepare.prepare()
    with pytest.raises(ValueError, match="absolute path"):
        moldraft_prepare.prepare("relative/copy")
