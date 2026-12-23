# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rows' task-data schema (task_data.py) against the committed examples, prepared rows and the server's wire."""

import json
from pathlib import Path

import pytest

from benchmarks.btf3_open import prepare
from nemo_gym.data import load_task_data_schema, validate_jsonl_rows

from ..app import Btf3OpenSeedRequest, Btf3OpenVerifyRequest
from ..task_data import QuestionMetadata


SERVER_DIR = Path(__file__).resolve().parents[1]


def _report(rows: list[dict]):
    adapter = load_task_data_schema(SERVER_DIR)
    return validate_jsonl_rows("btf3_open", adapter, "rows.jsonl", [json.dumps(row) for row in rows])


def test_the_committed_examples_validate() -> None:
    rows = [json.loads(line) for line in (SERVER_DIR / "data" / "example.jsonl").read_text().splitlines()]
    report = _report(rows)
    assert (report.rows, report.clean) == (5, True), report.summary()


@pytest.mark.parametrize("closed_book", [False, True])
def test_prepared_rows_validate(release: Path, monkeypatch, closed_book: bool) -> None:
    monkeypatch.setattr(prepare, "EXPECTED_QUESTIONS", 2)
    monkeypatch.setattr(prepare, "EXPECTED_YES", 1)
    report = _report(prepare.rows(release, closed_book=closed_book))
    assert (report.rows, report.clean) == (2, True), report.summary()


def test_a_row_missing_or_misplacing_its_metadata_is_flagged() -> None:
    row = json.loads((SERVER_DIR / "data" / "example.jsonl").read_text().splitlines()[0])
    missing = json.loads(json.dumps(row))
    del missing["verifier_metadata"]["question_id"]
    assert _report([missing]).error_rows == 1
    # The server reads these fields only inside verifier_metadata, so a top-level copy would never reach it.
    misplaced = json.loads(json.dumps(row))
    misplaced["question_id"] = misplaced["verifier_metadata"].pop("question_id")
    assert not _report([misplaced]).clean


def test_the_server_reads_the_schema_s_own_metadata_model() -> None:
    # One model for the schema and the wire, so a field cannot change in one and not the other.
    # (pytest may import task_data under a second module name, so the class is compared by origin and fields.)
    for model in (Btf3OpenSeedRequest, Btf3OpenVerifyRequest):
        wire = model.model_fields["verifier_metadata"].annotation
        assert wire.__module__.endswith("btf3_open.task_data") and wire.__name__ == "QuestionMetadata"
        assert wire.model_fields.keys() == QuestionMetadata.model_fields.keys()
