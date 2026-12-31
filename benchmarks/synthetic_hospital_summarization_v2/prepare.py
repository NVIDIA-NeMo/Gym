# SPDX-FileCopyrightText: Copyright (c) 2026 sparkcpark
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

# Original Synthetic Hospital portions remain under MIT; NVIDIA modifications follow.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Synthetic Hospital source (MIT): https://github.com/sparkcpark/synthetic_hospital/blob/
# 911f34c4ac65a508543c4b3b90c373a0cd16534d/eval/tasks/summarization.py (load_inputs) and
# eval/tasks/diagnosis.py (_assemble_patient_ehr).
# Changes: reads the released SQLite database directly, removes key_findings_hint / structured_hints so models
# must synthesize the longitudinal chart without leaked target findings, and supports preparing both the 200-patient
# public evaluation split and the 800-patient train split.
"""Prepare the Synthetic Hospital v2 unhinted whole-patient summarization tasks for NeMo Gym.

Each task is one synthetic patient's longitudinal chart with a fixed clinical question and zero hint leakage.
The public evaluation split (200 patients) and optional train split (800 patients) are built from the same pinned,
SHA-256 verified Synthetic Hospital v1.3 database.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any


if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from resources_servers.synthetic_hospital_summarization_v2.task_data import TaskData


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_PATH = DATA_DIR / "synthetic_hospital_summarization_v2_benchmark.jsonl"
SOURCE_DIR = DATA_DIR / "source"

BENCHMARK_NAME = "synthetic_hospital_summarization_v2"
SOURCE_REPOSITORY = "https://github.com/sparkcpark/synthetic_hospital"
SOURCE_REVISION = "911f34c4ac65a508543c4b3b90c373a0cd16534d"  # pragma: allowlist secret
SOURCE_FILE = "benchmark_v1.3.db"
SOURCE_URL = "https://raw.githubusercontent.com/sparkcpark/synthetic_hospital/{revision}/{filename}"
SOURCE_SHA256 = "8fb8eb114508f272588b6121ca78cff53a6fc2e5f47d7aa01bfbb5bcef4e6ddb"  # pragma: allowlist secret
DOWNLOAD_ATTEMPTS = 3

SPLIT = "public"
EXPECTED_TASK_COUNTS: dict[str, int] = {
    "public": 200,
    "train": 800,
    "heldout": 268,
}
DEFAULT_CLINICAL_QUESTION = "What is the current active problem list and clinical trajectory?"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def database_path(revision: str = SOURCE_REVISION) -> Path:
    """Where the downloaded database of a revision is kept: one folder per revision."""
    return SOURCE_DIR / revision / SOURCE_FILE


def default_output_path(split: str = SPLIT) -> Path:
    """Default JSONL output path for a split: benchmark file for public, split-named file otherwise."""
    if split == SPLIT:
        return OUTPUT_PATH
    return DATA_DIR / f"{BENCHMARK_NAME}_{split}.jsonl"


def fetch_database(target: Path | None = None, *, revision: str = SOURCE_REVISION) -> Path:
    """Download the benchmark database of ``revision`` unless a verified copy is already present."""
    target = database_path(revision) if target is None else target
    if target.is_file() and (revision != SOURCE_REVISION or _sha256(target) == SOURCE_SHA256):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".db.tmp")
    url = SOURCE_URL.format(revision=revision, filename=SOURCE_FILE)
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=600) as reply, partial.open("wb") as stream:  # noqa: S310 - fixed https host
                for block in iter(lambda: reply.read(1 << 20), b""):
                    stream.write(block)
            break
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError):
            partial.unlink(missing_ok=True)
            if attempt == DOWNLOAD_ATTEMPTS:
                raise
            time.sleep(2 * attempt)
    partial.replace(target)
    return target


def assemble_patient_ehr(connection: sqlite3.Connection, patient_id: int) -> str:
    """The chart text the model reads: every section of every encounter, without assessments and plans."""
    sections = connection.execute(
        """
        SELECT le.encounter_date, le.encounter_type, le.chief_complaint,
               ees.section_type, ees.section_text
        FROM encounter_ehr_sections ees
        JOIN longitudinal_encounters le ON ees.encounter_id = le.encounter_id
        WHERE le.patient_id = ?
          AND ees.section_type NOT IN ('assessment', 'plan')
        ORDER BY le.encounter_order, ees.section_order
        """,
        (patient_id,),
    ).fetchall()
    parts = []
    current_encounter = None
    for encounter_date, encounter_type, chief_complaint, section_type, section_text in sections:
        encounter_key = f"{encounter_date}|{encounter_type}"
        if encounter_key != current_encounter:
            current_encounter = encounter_key
            complaint = f" — {chief_complaint}" if chief_complaint else ""
            parts.append(f"\n{'=' * 60}\nENCOUNTER: {encounter_date} ({encounter_type}){complaint}\n{'=' * 60}")
        header = section_type.upper().replace("_", " ")
        parts.append(f"[{header}]\n{section_text}")
    return "\n\n".join(parts)


def to_gym_row(
    connection: sqlite3.Connection, gt_id: int, patient_id: int, ground_truth: dict[str, Any], *, split: str = SPLIT
) -> dict[str, Any]:
    """One unhinted benchmark row: longitudinal chart, question, findings checklist, and provenance."""
    row = {
        "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{BENCHMARK_NAME}/{gt_id}")),
        "task_id": str(gt_id),
        "gt_id": gt_id,
        "patient_id": patient_id,
        "split": split,
        "clinical_question": ground_truth.get("clinical_question", DEFAULT_CLINICAL_QUESTION),
        "ehr_text": assemble_patient_ehr(connection, patient_id),
        "must_include_findings": ground_truth.get("must_include_findings", []),
        "reference_summary": ground_truth.get("reference_summary", ""),
    }
    TaskData.model_validate(row)
    return row


def load_rows(database: Path, split: str = SPLIT) -> list[dict[str, Any]]:
    """The unconditioned whole-patient summarization tasks of a split, in the source's order."""
    connection = sqlite3.connect(f"file:{urllib.parse.quote(str(Path(database).resolve()))}?mode=ro", uri=True)
    try:
        items = connection.execute(
            """
            SELECT gt_id, patient_id, ground_truth
            FROM benchmark_ground_truth
            WHERE task = 'context_summarization' AND is_diagnostic AND granularity = 'patient'
              AND split = ?
            ORDER BY gt_id
            """,
            (split,),
        ).fetchall()
        rows = []
        for gt_id, patient_id, ground_truth_json in items:
            ground_truth = json.loads(ground_truth_json)
            if (ground_truth.get("variant") or "unconditioned") != "unconditioned":
                continue
            rows.append(to_gym_row(connection, gt_id, patient_id, ground_truth, split=split))
    finally:
        connection.close()
    return rows


def prepare(
    output: str | Path | None = None,
    database: str | Path | None = None,
    *,
    split: str = SPLIT,
    revision: str = SOURCE_REVISION,
) -> Path:
    """Write the unhinted benchmark JSONL for ``split`` and return its path."""
    pinned = revision == SOURCE_REVISION
    if not pinned:
        print(f"Reading revision {revision}, not the pinned {SOURCE_REVISION}: the checksum is not checked.")
    source = Path(database).expanduser() if database is not None else fetch_database(revision=revision)
    if pinned:
        actual_sha256 = _sha256(source)
        if actual_sha256 != SOURCE_SHA256:
            raise ValueError(f"{source} has SHA-256 {actual_sha256}, expected {SOURCE_SHA256}")
    rows = load_rows(source, split=split)
    expected_count = EXPECTED_TASK_COUNTS.get(split)
    if pinned and expected_count is not None and len(rows) != expected_count:
        raise ValueError(
            f"{source} has {len(rows)} whole-patient tasks in the {split} split, expected {expected_count}"
        )
    if len({row["gt_id"] for row in rows}) != len(rows):
        raise ValueError("task IDs are not unique")

    target = default_output_path(split) if output is None else Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".jsonl.tmp")
    with partial.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.replace(target)
    print(f"Wrote {len(rows)} {BENCHMARK_NAME} ({split}) rows to {target}")
    return target


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "-o", type=Path, default=None)
    parser.add_argument(
        "--database",
        "-d",
        type=Path,
        default=None,
        help="Local copy of benchmark_v1.3.db; downloads when omitted.",
    )
    parser.add_argument(
        "--split",
        choices=("public", "train", "heldout"),
        default=SPLIT,
        help="Database split to prepare: public (200 test patients), train (800 RL train patients), or heldout.",
    )
    parser.add_argument("--revision", default=SOURCE_REVISION, help="Synthetic Hospital repository commit")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_args()
    prepare(arguments.output, arguments.database, split=arguments.split, revision=arguments.revision)
