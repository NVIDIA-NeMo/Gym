# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The registered MolDraft cases, read from a local MolDraft-data copy whose files match pinned SHA-256s.

Preparation writes one row per registered case, and the Resources Server accepts a seed only when it equals the
registered case of its ID, so a row cannot point the server at another drawing, reference, charge or spin.
"""

import csv
import hashlib
import random
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


SOURCE_COMMIT = "b4954fba9c42f83d1f413f16fedbd9ef022dad00"
# The released MolDraft v18 verifier, sent only to grading sandboxes.
VERIFIER_PATH = "benchmark/structure_verifier.py"
PINNED_SHA256 = {
    VERIFIER_PATH: "78f798fceb8373e6acbab677e7534e20dfd873ec5867afbe35a0ccdcfec3a00c",
    "data/index.csv": "e0fb0d335f1da7a76c2d301fa280607c108b9fd35c3b49d057d14dce941f91ca",
    "data/descriptors.tsv": "f5bb358e1ee60fd87a954cbf7d9f6577d78797c12b4d5052dd201516f3c8657e",
    "configuration/system_prompt.txt": "aff729762ff453a8b5a32f45ce283985076aa92f5902357e1a72affcaf797951",
    "configuration/user_prompt.txt": "9f579d0ef1e863da1d6e984938a7d3a950e6508d627b17191827f46e4d18e8ff",
}
# The order of the anonymous case IDs mol_0001, mol_0002, ...
SHUFFLE_SEED = 42


class MolDraftTask(BaseModel):
    """One molecule: paths under data_dir, and the charge and unpaired electrons xTB runs the reference at."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,63}$")
    category: str | None = None
    png: str
    png_name: str = Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*\.png$")
    reference: str
    charge: int
    uhf: int = Field(ge=0)


def registered_cases(root: Path, pins: Mapping[str, str]) -> dict[str, MolDraftTask]:
    """Every case of the copy at ``root`` by its anonymous ID, after checking each pinned file's SHA-256.

    Raises:
        ValueError: If a pinned file differs from ``pins``.
        OSError: If a pinned file cannot be read.
    """
    for name, digest in pins.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{root / name} differs from MolDraft-data commit {SOURCE_COMMIT}")
    with (root / "data/index.csv").open(encoding="utf-8", newline="") as stream:
        index = list(csv.DictReader(stream))
    with (root / "data/descriptors.tsv").open(encoding="utf-8", newline="") as stream:
        descriptors = {row["name"]: row for row in csv.DictReader(stream, delimiter="\t")}
    order = list(range(len(index)))
    random.Random(SHUFFLE_SEED).shuffle(order)
    cases = {}
    for number, position in enumerate(order, 1):
        molecule, case_id = index[position], f"mol_{number:04d}"
        descriptor = descriptors[molecule["id"]]
        cases[case_id] = MolDraftTask(
            case_id=case_id,
            category=molecule["category"],
            png=f"data/{molecule['image']}",
            png_name=f"{case_id}.png",
            reference=f"data/{molecule['reference']}",
            charge=int(descriptor["charge"]),
            uhf=int(descriptor["multiplicity"]) - 1,
        )
    return cases
