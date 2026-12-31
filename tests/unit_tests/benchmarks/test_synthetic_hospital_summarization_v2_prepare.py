# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preparation of Synthetic Hospital summarization v2 unhinted tasks, on a small synthetic database."""

import hashlib
import http.client
import json
import sqlite3
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from omegaconf import OmegaConf

from benchmarks.synthetic_hospital_summarization_v2 import prepare as shs_v2_prepare
from benchmarks.synthetic_hospital_summarization_v2.prepare import (
    SOURCE_REVISION,
    assemble_patient_ehr,
    load_rows,
    prepare,
)
from nemo_gym.data.prompt import apply_prompt_to_row, load_prompt_config
from resources_servers.synthetic_hospital_summarization_v2.task_data import TaskData


BENCHMARK_DIR = Path(shs_v2_prepare.__file__).parent
QUESTION = "What is the current active problem list and clinical trajectory for this patient?"


def make_database(path: Path) -> Path:
    """Two public patients, one train patient, one heldout patient, and one specialty-conditioned task."""
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE benchmark_ground_truth (gt_id INTEGER, task TEXT, granularity TEXT, patient_id INTEGER,
            ground_truth TEXT, split TEXT, is_diagnostic INTEGER);
        CREATE TABLE longitudinal_encounters (encounter_id INTEGER, patient_id INTEGER, encounter_order INTEGER,
            encounter_date TEXT, encounter_type TEXT, chief_complaint TEXT, source_question_ids TEXT);
        CREATE TABLE encounter_ehr_sections (encounter_id INTEGER, section_order INTEGER, section_type TEXT,
            section_text TEXT);
        CREATE TABLE clinical_findings (finding_id INTEGER, display_name TEXT, finding_type TEXT);
        CREATE TABLE question_findings (question_id INTEGER, finding_id INTEGER, relevance TEXT);
        """
    )

    def ground_truth(names, **extra):
        findings = [{"display_name": name, "finding_type": "symptom"} for name in names]
        return json.dumps(
            {"clinical_question": QUESTION, "reference_summary": "A reference.", "must_include_findings": findings}
            | extra
        )

    connection.executemany(
        "INSERT INTO benchmark_ground_truth VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (12, "context_summarization", "patient", 2, ground_truth(["Cough"]), "public", 1),
            (11, "context_summarization", "patient", 1, ground_truth(["Fever", "Rash"]), "public", 1),
            (
                13,
                "context_summarization",
                "patient",
                1,
                ground_truth(["Fever"], variant="specialty_conditioned"),
                "public",
                1,
            ),
            (14, "context_summarization", "patient", 3, ground_truth(["Pain"]), "train", 1),
            (15, "context_summarization", "patient", 4, ground_truth(["Fatigue"]), "heldout", 1),
            (16, "context_summarization", "patient", 2, ground_truth(["Cough"]), "public", 0),
            (17, "context_summarization", "encounter", 2, ground_truth(["Cough"]), "public", 1),
        ],
    )
    connection.executemany(
        "INSERT INTO longitudinal_encounters VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (102, 1, 2, "2031-03-01", "outpatient", None, "[7]"),
            (101, 1, 1, "2031-01-01", "emergency", "Fever", "[5, 6]"),
            (201, 2, 1, "2031-02-02", "outpatient", "Cough", None),
            (301, 3, 1, "2031-04-04", "outpatient", "Pain", "[9]"),
            (401, 4, 1, "2031-05-05", "outpatient", "Fatigue", None),
        ],
    )
    connection.executemany(
        "INSERT INTO encounter_ehr_sections VALUES (?, ?, ?, ?)",
        [
            (101, 2, "physical_exam", "Temperature 39 C."),
            (101, 1, "hpi", "Two days of fever."),
            (101, 3, "assessment", "Viral illness."),
            (101, 4, "plan", "Fluids."),
            (102, 1, "hpi", "A new rash."),
            (201, 1, "hpi", "A dry cough."),
            (301, 1, "hpi", "Knee pain."),
            (401, 1, "hpi", "Mild fatigue."),
        ],
    )
    connection.executemany(
        "INSERT INTO clinical_findings VALUES (?, ?, ?)",
        [(1, "SECRET_HINT_FINDING", "symptom")],
    )
    connection.executemany("INSERT INTO question_findings VALUES (?, ?, ?)", [(5, 1, "key")])
    connection.commit()
    connection.close()
    return path


@pytest.fixture
def database(tmp_path):
    return make_database(tmp_path / "source.db")


def test_chart_assembly_omits_assessment_and_plan(database):
    connection = sqlite3.connect(database)
    ehr = assemble_patient_ehr(connection, 1)
    assert "[HPI]\nTwo days of fever." in ehr
    assert "[PHYSICAL EXAM]\nTemperature 39 C." in ehr
    assert "Viral illness" not in ehr and "Fluids" not in ehr


def test_unhinted_rows_and_prompt_contain_zero_key_findings_hint(database):
    prompt_config = load_prompt_config(str(BENCHMARK_DIR / "prompt.yaml"))
    public_rows = load_rows(database, split="public")
    assert [row["gt_id"] for row in public_rows] == [11, 12]
    assert [row["gt_id"] for row in load_rows(database, split="train")] == [14]
    assert [row["gt_id"] for row in load_rows(database, split="heldout")] == [15]

    for row in public_rows:
        TaskData.model_validate(row)
        assert "key_findings_hint" not in row
        assert "structured_hints" not in row
        messages = apply_prompt_to_row(row, prompt_config)["responses_create_params"]["input"]
        assert [m["role"] for m in messages] == ["system", "user"]
        user_text = messages[1]["content"]
        assert user_text.startswith("CLINICAL QUESTION: ")
        assert "SECRET_HINT_FINDING" not in user_text
        assert "clinically key for this patient" not in user_text
        assert "5 to 10 sentences" in user_text and "250 words" in user_text
        assert row["reference_summary"] not in user_text


def test_prepare_verifies_sha256_and_counts_for_public_and_train(database, tmp_path):
    output = tmp_path / "out" / "rows.jsonl"
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(output, database)
    assert not output.exists()

    pinned = hashlib.sha256(database.read_bytes()).hexdigest()
    with patch.object(shs_v2_prepare, "SOURCE_SHA256", pinned):
        with pytest.raises(ValueError, match="expected 200"):
            prepare(output, database, split="public")
        with patch.object(shs_v2_prepare, "EXPECTED_TASK_COUNTS", {"public": 2, "train": 1, "heldout": 1}):
            assert prepare(output, database, split="public") == output
            train_out = tmp_path / "out" / "train.jsonl"
            assert prepare(train_out, database, split="train") == train_out

    public_rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["gt_id"] for row in public_rows] == [11, 12]
    train_rows = [
        json.loads(line) for line in (tmp_path / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["gt_id"] for row in train_rows] == [14]


def test_another_revision_skips_checksum_and_prints_notice(database, tmp_path, capsys):
    output = tmp_path / "rows.jsonl"
    prepare(output, database, revision="0" * 40)
    assert f"not the pinned {SOURCE_REVISION}" in capsys.readouterr().out
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2


class Reply:
    def __init__(self, content):
        self._blocks = [content, b""]

    def read(self, _size):
        return self._blocks.pop(0)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class CutOffReply(Reply):
    def __init__(self):
        self._blocks = [b"par"]

    def read(self, _size):
        if self._blocks:
            return self._blocks.pop(0)
        raise http.client.IncompleteRead(b"", 4)


def test_fetch_database_caches_and_retries(tmp_path):
    target = tmp_path / "source" / "benchmark.db"
    content = b"database bytes"
    with (
        patch.object(shs_v2_prepare, "SOURCE_SHA256", hashlib.sha256(content).hexdigest()),
        patch.object(shs_v2_prepare.urllib.request, "urlopen", return_value=Reply(content)) as urlopen,
    ):
        assert shs_v2_prepare.fetch_database(target) == target
        assert shs_v2_prepare.fetch_database(target) == target
        assert urlopen.call_count == 1

    failure = urllib.error.URLError("reset")
    target2 = tmp_path / "retry.db"
    with (
        patch.object(shs_v2_prepare.time, "sleep"),
        patch.object(shs_v2_prepare.urllib.request, "urlopen", side_effect=[failure, CutOffReply(), Reply(b"ok")]),
    ):
        assert shs_v2_prepare.fetch_database(target2, revision="1" * 40) == target2
        assert target2.read_bytes() == b"ok"


def test_manifest_and_config_defaults_and_openrouter_override():
    manifest = yaml.safe_load((BENCHMARK_DIR / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["adopted_from"]["ref"] == SOURCE_REVISION
    assert manifest["primary_metric"] == "mean/semantic_recall"
    assert manifest["licensing"] == "MIT AND LicenseRef-Synthetic-Hospital-Data"
    assert manifest["experimental"] is True

    raw = OmegaConf.load(BENCHMARK_DIR / "config.yaml")
    default_judge = OmegaConf.to_container(
        raw["synthetic_hospital_summarization_v2_judge"]["responses_api_models"]["openai_model"], resolve=True
    )
    assert default_judge["openai_model"] == "openai/openai/gpt-6.2-sol"

    overridden = OmegaConf.merge(
        raw,
        {
            "judge_base_url": "https://openrouter.ai/api/v1",
            "judge_model_name": "openai/gpt-6.2-sol",
        },
    )
    or_judge = OmegaConf.to_container(
        overridden["synthetic_hospital_summarization_v2_judge"]["responses_api_models"]["openai_model"], resolve=True
    )
    assert or_judge["openai_base_url"] == "https://openrouter.ai/api/v1"
    assert or_judge["openai_model"] == "openai/gpt-6.2-sol"

    dataset = OmegaConf.to_container(
        raw["synthetic_hospital_summarization_v2_resources_server"]["resources_servers"][
            "synthetic_hospital_summarization_v2"
        ]["datasets"][0],
        resolve=True,
    )
    assert dataset.pop("taskset") == "synthetic_hospital_summarization_v2"
    assert dataset == manifest["datasets"][0]
    assert "license" not in dataset
