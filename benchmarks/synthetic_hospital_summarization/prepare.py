# SPDX-FileCopyrightText: Copyright (c) 2026 sparkcpark
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

# Original Synthetic Hospital portions remain under MIT; NVIDIA modifications follow.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Synthetic Hospital source (MIT): https://github.com/sparkcpark/synthetic_hospital/blob/
# 911f34c4ac65a508543c4b3b90c373a0cd16534d/eval/tasks/summarization.py (load_inputs, _load_key_findings),
# eval/tasks/diagnosis.py (_assemble_patient_ehr) and eval/hints.py (format_summarization_hints).
# Changes: the queries read the released SQLite database, where the original reads PostgreSQL, and the ten
# hinted findings are taken in a stated order, where the original query names none.
"""Prepare the Synthetic Hospital whole-patient summarization tasks for NeMo Gym.

Each task is one synthetic patient's chart with a fixed clinical question. The tasks of the public split (200
patients) are built from the released benchmark database at a pinned commit, verified by checksum.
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

from resources_servers.synthetic_hospital_summarization.task_data import TaskData


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_PATH = DATA_DIR / "synthetic_hospital_summarization_benchmark.jsonl"
SOURCE_DIR = DATA_DIR / "source"

BENCHMARK_NAME = "synthetic_hospital_summarization"
SOURCE_REPOSITORY = "https://github.com/sparkcpark/synthetic_hospital"
SOURCE_REVISION = "911f34c4ac65a508543c4b3b90c373a0cd16534d"  # pragma: allowlist secret
SOURCE_FILE = "benchmark_v1.3.db"
SOURCE_URL = "https://raw.githubusercontent.com/sparkcpark/synthetic_hospital/{revision}/{filename}"
SOURCE_SHA256 = "8fb8eb114508f272588b6121ca78cff53a6fc2e5f47d7aa01bfbb5bcef4e6ddb"  # pragma: allowlist secret
DOWNLOAD_ATTEMPTS = 3

# The split the source reports its results on.
SPLIT = "public"
TASK_COUNT = 200
DEFAULT_CLINICAL_QUESTION = "What is the current active problem list and clinical trajectory?"
# The source's ontology hint names at most this many of a patient's key findings.
HINTED_FINDINGS = 10
HINT_PREAMBLE = (
    "The following findings have been identified as clinically key for this "
    "patient's active diagnoses. Your summary must address each of these "
    "findings either directly or in clinical context — do not omit them:\n"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def database_path(revision: str = SOURCE_REVISION) -> Path:
    """Where the downloaded database of a revision is kept: one folder per revision, so that none stands in for
    another."""
    return SOURCE_DIR / revision / SOURCE_FILE


def fetch_database(target: Path | None = None, *, revision: str = SOURCE_REVISION) -> Path:
    """Download the benchmark database of ``revision`` unless a copy is already there.

    A kept copy of the pinned revision is used only when its checksum is the pinned one; a copy of another revision
    is used as it is, since no checksum is known for it.
    """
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
            # A reply cut off in the middle is an http.client.IncompleteRead, which is not a URLError.
            partial.unlink(missing_ok=True)
            if attempt == DOWNLOAD_ATTEMPTS:
                raise
            time.sleep(2 * attempt)
    partial.replace(target)
    return target


def assemble_patient_ehr(connection: sqlite3.Connection, patient_id: int) -> str:
    """The chart text the model reads: every section of every encounter, without the assessments and plans."""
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


def load_key_findings(connection: sqlite3.Connection, patient_id: int) -> list[dict[str, str]]:
    """The findings the hint names: up to ten of the key findings of the patient's source questions.

    The source query selects ten distinct findings without an order, so which ten it returns is left to its
    database. Here they are the first ten by name and type.
    """
    question_ids: set[int] = set()
    for (source_question_ids,) in connection.execute(
        "SELECT source_question_ids FROM longitudinal_encounters "
        "WHERE patient_id = ? AND source_question_ids IS NOT NULL",
        (patient_id,),
    ):
        parsed = json.loads(source_question_ids)
        if isinstance(parsed, list):
            question_ids.update(int(question_id) for question_id in parsed)
    if not question_ids:
        return []
    placeholders = ",".join("?" * len(question_ids))
    findings = connection.execute(
        f"""
        SELECT DISTINCT cf.display_name, cf.finding_type
        FROM question_findings qf
        JOIN clinical_findings cf ON qf.finding_id = cf.finding_id
        WHERE qf.question_id IN ({placeholders}) AND qf.relevance = 'key'
        ORDER BY cf.display_name, cf.finding_type
        LIMIT {HINTED_FINDINGS}
        """,  # noqa: S608 - the placeholders are question marks
        sorted(question_ids),
    ).fetchall()
    return [{"name": name, "type": finding_type} for name, finding_type in findings]


def format_hints(key_findings: list[dict[str, str]]) -> str:
    """The hint block that opens the prompt, or nothing for a patient with no key finding."""
    if not key_findings:
        return ""
    lines = []
    for finding in key_findings:
        entry = f"- {finding.get('name', '')}"
        if finding.get("type", ""):
            entry += f" ({finding['type']})"
        lines.append(entry)
    return HINT_PREAMBLE + "\n".join(lines) + "\n\n"


def to_gym_row(connection: sqlite3.Connection, gt_id: int, patient_id: int, ground_truth: dict) -> dict[str, Any]:
    """One benchmark row: the template fields the prompt and the verifier read, and the row's provenance."""
    key_findings = load_key_findings(connection, patient_id)
    row = {
        "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{BENCHMARK_NAME}/{gt_id}")),
        "task_id": str(gt_id),
        "gt_id": gt_id,
        "patient_id": patient_id,
        "clinical_question": ground_truth.get("clinical_question", DEFAULT_CLINICAL_QUESTION),
        "key_findings_hint": key_findings,
        "structured_hints": format_hints(key_findings),
        "ehr_text": assemble_patient_ehr(connection, patient_id),
        "must_include_findings": ground_truth.get("must_include_findings", []),
        "reference_summary": ground_truth.get("reference_summary", ""),
    }
    TaskData.model_validate(row)
    return row


def load_rows(database: Path, split: str = SPLIT) -> list[dict[str, Any]]:
    """The whole-patient summarization tasks of a split, in the source's order."""
    # The path is quoted so that a character such as # or ? in it is not read as part of the URI.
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
            # The specialty-conditioned tasks share the granularity and carry a variant marker.
            if (ground_truth.get("variant") or "unconditioned") != "unconditioned":
                continue
            rows.append(to_gym_row(connection, gt_id, patient_id, ground_truth))
    finally:
        connection.close()
    return rows


def prepare(
    output: str | Path = OUTPUT_PATH,
    database: str | Path | None = None,
    *,
    revision: str = SOURCE_REVISION,
) -> Path:
    """Write the benchmark JSONL and return its path.

    ``database`` is a local copy of ``benchmark_v1.3.db``; without it the file is downloaded at ``revision`` and
    kept in a folder of that revision. The checksum and the task count are checked for the pinned revision only.
    """
    pinned = revision == SOURCE_REVISION
    if not pinned:
        print(f"Reading revision {revision}, not the pinned {SOURCE_REVISION}: the checksum is not checked.")
    source = Path(database).expanduser() if database is not None else fetch_database(revision=revision)
    if pinned:
        actual_sha256 = _sha256(source)
        if actual_sha256 != SOURCE_SHA256:
            raise ValueError(f"{source} has SHA-256 {actual_sha256}, expected {SOURCE_SHA256}")
    rows = load_rows(source)
    if pinned and len(rows) != TASK_COUNT:
        raise ValueError(f"{source} has {len(rows)} whole-patient tasks in the {SPLIT} split, expected {TASK_COUNT}")
    if len({row["gt_id"] for row in rows}) != len(rows):
        raise ValueError("task IDs are not unique")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".jsonl.tmp")
    with partial.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.replace(output)
    print(f"Wrote {len(rows)} {BENCHMARK_NAME} rows to {output}")
    return output


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "-o", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--database",
        "-d",
        type=Path,
        default=None,
        help="Local copy of benchmark_v1.3.db; downloads when omitted.",
    )
    parser.add_argument("--revision", default=SOURCE_REVISION, help="Synthetic Hospital repository commit")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_args()
    prepare(arguments.output, arguments.database, revision=arguments.revision)
