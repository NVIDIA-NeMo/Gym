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

"""Preparation of the Synthetic Hospital summarization tasks, on a small database made for these tests."""

import hashlib
import http.client
import json
import sqlite3
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from benchmarks.synthetic_hospital_summarization import prepare as shs_prepare
from benchmarks.synthetic_hospital_summarization.prepare import (
    HINT_PREAMBLE,
    SOURCE_REVISION,
    assemble_patient_ehr,
    format_hints,
    load_key_findings,
    load_rows,
    prepare,
)
from nemo_gym.data.prompt import apply_prompt_to_row, load_prompt_config
from resources_servers.synthetic_hospital_summarization.task_data import TaskData


BENCHMARK_DIR = Path(shs_prepare.__file__).parent
# SUMMARIZATION_SYSTEM and SUMMARIZATION_STRUCTURED of the source's eval/prompts.py at SOURCE_REVISION.
SOURCE_SYSTEM = (
    "You are an attending physician synthesizing a patient's longitudinal "
    "medical record. Your summaries are concise, clinically accurate, and "
    "grounded strictly in findings documented in the provided EHR data — you "
    "never introduce clinical details not present in the source record. You "
    "prioritize findings directly relevant to active diagnoses and clinical "
    "decision-making over incidental background information."
)
SOURCE_USER = (
    "{structured_hints}"
    "CLINICAL QUESTION: {clinical_question}\n\n"
    "PATIENT MEDICAL RECORD:\n{ehr_text}\n\n"
    "Provide a clinical summary following this exact JSON schema:\n"
    "{{\n"
    '  "summary": "<5-10 sentence clinical summary addressing the question>"\n'
    "}}\n\n"
    "Return ONLY a valid JSON object. Do not include any text, explanation, "
    "or markdown before or after the JSON. All required fields must be present "
    "in the response; use null for unknown values rather than omitting fields."
)
QUESTION = "What is the current active problem list and clinical trajectory for this patient?"


def make_database(path: Path) -> Path:
    """Two public patients, one held-out patient and one specialty-conditioned task, in the source's tables."""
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
            (14, "context_summarization", "patient", 3, ground_truth(["Pain"]), "heldout", 1),
            (15, "context_summarization", "patient", 2, ground_truth(["Cough"]), "public", 0),
            (16, "context_summarization", "encounter", 2, ground_truth(["Cough"]), "public", 1),
            (17, "patient_diagnosis", "patient", 2, ground_truth(["Cough"]), "public", 1),
        ],
    )
    connection.executemany(
        "INSERT INTO longitudinal_encounters VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (102, 1, 2, "2031-03-01", "outpatient", None, "[7]"),
            (101, 1, 1, "2031-01-01", "emergency", "Fever", "[5, 6]"),
            (201, 2, 1, "2031-02-02", "outpatient", "Cough", None),
            (301, 3, 1, "2031-04-04", "outpatient", "Pain", "[9]"),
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
        ],
    )
    names = ["Zebra sign", "Fever"] + [f"Finding {index:02d}" for index in range(12)]
    connection.executemany(
        "INSERT INTO clinical_findings VALUES (?, ?, ?)",
        [(index, name, "symptom" if index else "") for index, name in enumerate(names)],
    )
    # Patient 1's questions 5 to 7 have fourteen key findings, one of them twice, and one supporting finding.
    links = [(5 + index % 3, index, "key") for index in range(14)] + [(5, 1, "key"), (6, 13, "supporting")]
    connection.executemany("INSERT INTO question_findings VALUES (?, ?, ?)", links)
    connection.commit()
    connection.close()
    return path


@pytest.fixture
def database(tmp_path):
    return make_database(tmp_path / "source.db")


def test_prompt_file_holds_the_source_prompts():
    prompt = yaml.safe_load((BENCHMARK_DIR / "prompt.yaml").read_text(encoding="utf-8"))
    assert prompt == {"system": SOURCE_SYSTEM, "user": SOURCE_USER}


def test_the_chart_is_every_section_in_order_without_assessment_and_plan(database):
    connection = sqlite3.connect(database)
    assert assemble_patient_ehr(connection, 1) == (
        f"\n{'=' * 60}\nENCOUNTER: 2031-01-01 (emergency) — Fever\n{'=' * 60}"
        "\n\n[HPI]\nTwo days of fever."
        "\n\n[PHYSICAL EXAM]\nTemperature 39 C."
        f"\n\n\n{'=' * 60}\nENCOUNTER: 2031-03-01 (outpatient)\n{'=' * 60}"
        "\n\n[HPI]\nA new rash."
    )
    assert assemble_patient_ehr(connection, 99) == ""


def test_the_hint_names_the_first_ten_key_findings_by_name(database):
    connection = sqlite3.connect(database)
    hinted = load_key_findings(connection, 1)
    assert [finding["name"] for finding in hinted] == ["Fever"] + [f"Finding {index:02d}" for index in range(9)]
    assert all(finding["type"] == "symptom" for finding in hinted)
    # A patient whose encounters name no source question gets no hint.
    assert load_key_findings(connection, 2) == []
    assert load_key_findings(connection, 3) == []


def test_the_hint_block_is_the_source_text():
    block = format_hints([{"name": "Fever", "type": "symptom"}, {"name": "Zebra sign", "type": ""}])
    assert block == HINT_PREAMBLE + "- Fever (symptom)\n- Zebra sign\n\n"
    assert HINT_PREAMBLE.endswith("do not omit them:\n")
    assert format_hints([]) == ""


def test_rows_are_the_whole_patient_tasks_of_the_public_split_in_task_order(database):
    rows = load_rows(database)
    assert [row["gt_id"] for row in rows] == [11, 12]
    first, second = rows
    assert first["patient_id"] == 1 and first["task_id"] == "11" and first["clinical_question"] == QUESTION
    assert [finding["display_name"] for finding in first["must_include_findings"]] == ["Fever", "Rash"]
    assert first["reference_summary"] == "A reference."
    assert first["structured_hints"].startswith(HINT_PREAMBLE + "- Fever (symptom)\n")
    assert second["structured_hints"] == "" and second["key_findings_hint"] == []
    assert len({row["uuid"] for row in rows}) == 2
    for row in rows:
        TaskData.model_validate(row)
    assert [row["gt_id"] for row in load_rows(database, "heldout")] == [14]


def test_the_prompt_a_row_gets_is_the_source_prompt(database):
    prompt_config = load_prompt_config(str(BENCHMARK_DIR / "prompt.yaml"))
    for row in load_rows(database):
        messages = apply_prompt_to_row(row, prompt_config)["responses_create_params"]["input"]
        assert messages == [
            {"role": "system", "content": SOURCE_SYSTEM},
            {"role": "user", "content": SOURCE_USER.format(**row)},
        ]


def test_prepare_writes_the_rows_and_checks_the_pinned_file(database, tmp_path):
    output = tmp_path / "out" / "rows.jsonl"
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(output, database)
    assert not output.exists()
    pinned = hashlib.sha256(database.read_bytes()).hexdigest()
    with patch.object(shs_prepare, "SOURCE_SHA256", pinned):
        with pytest.raises(ValueError, match="expected 200"):
            prepare(output, database)
        with patch.object(shs_prepare, "TASK_COUNT", 2):
            assert prepare(output, database) == output
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["gt_id"] for row in rows] == [11, 12]
    assert not output.with_suffix(".jsonl.tmp").exists()


def test_another_revision_is_read_without_the_checksum_and_says_so(database, tmp_path, capsys):
    output = tmp_path / "rows.jsonl"
    prepare(output, database, revision="0" * 40)
    assert f"not the pinned {SOURCE_REVISION}" in capsys.readouterr().out
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2


def test_a_task_without_a_named_finding_is_refused(database):
    connection = sqlite3.connect(database)
    connection.execute(
        "UPDATE benchmark_ground_truth SET ground_truth = ? WHERE gt_id = 12",
        (json.dumps({"must_include_findings": [{"finding_type": "symptom"}]}),),
    )
    connection.commit()
    connection.close()
    with pytest.raises(ValueError, match="no finding with a name"):
        load_rows(database)


class Reply:
    """A download reply that hands out its content once."""

    def __init__(self, content):
        self._blocks = [content, b""]

    def read(self, _size):
        return self._blocks.pop(0)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def test_the_database_is_downloaded_once_and_kept(tmp_path):
    target = tmp_path / "source" / "benchmark.db"
    content = b"database bytes"
    with (
        patch.object(shs_prepare, "SOURCE_SHA256", hashlib.sha256(content).hexdigest()),
        patch.object(shs_prepare.urllib.request, "urlopen", return_value=Reply(content)) as urlopen,
    ):
        assert shs_prepare.fetch_database(target) == target
        assert target.read_bytes() == content and not target.with_suffix(".db.tmp").exists()
        assert SOURCE_REVISION in urlopen.call_args.args[0]
        # A copy with the pinned checksum is not downloaded again.
        assert shs_prepare.fetch_database(target) == target
        assert urlopen.call_count == 1


def test_a_kept_copy_with_another_checksum_is_downloaded_again(tmp_path):
    target = tmp_path / "benchmark.db"
    target.write_bytes(b"stale")
    with patch.object(shs_prepare.urllib.request, "urlopen", return_value=Reply(b"fresh")) as urlopen:
        shs_prepare.fetch_database(target)
    assert target.read_bytes() == b"fresh" and urlopen.call_count == 1


def test_each_revision_keeps_its_own_copy(tmp_path):
    other = "1" * 40
    with patch.object(shs_prepare, "SOURCE_DIR", tmp_path):
        pinned_path, other_path = shs_prepare.database_path(), shs_prepare.database_path(other)
        assert pinned_path == tmp_path / SOURCE_REVISION / "benchmark_v1.3.db" and other_path != pinned_path
        pinned_path.parent.mkdir(parents=True)
        pinned_path.write_bytes(b"the pinned database")
        # Another revision does not read the pinned revision's copy: it downloads its own.
        with patch.object(shs_prepare.urllib.request, "urlopen", return_value=Reply(b"another revision")) as urlopen:
            assert shs_prepare.fetch_database(revision=other) == other_path
        assert other in urlopen.call_args.args[0]
        assert other_path.read_bytes() == b"another revision" and pinned_path.read_bytes() == b"the pinned database"


def test_a_failed_download_is_tried_again_and_leaves_no_partial_file(tmp_path):
    target = tmp_path / "benchmark.db"
    failure = urllib.error.URLError("connection reset")
    with (
        patch.object(shs_prepare.time, "sleep") as sleep,
        patch.object(shs_prepare.urllib.request, "urlopen", side_effect=[failure, Reply(b"content")]) as urlopen,
    ):
        shs_prepare.fetch_database(target, revision="2" * 40)
    assert target.read_bytes() == b"content" and urlopen.call_count == 2 and sleep.call_count == 1
    with (
        patch.object(shs_prepare.time, "sleep"),
        patch.object(shs_prepare.urllib.request, "urlopen", side_effect=failure) as urlopen,
        pytest.raises(urllib.error.URLError),
    ):
        shs_prepare.fetch_database(tmp_path / "other.db", revision="3" * 40)
    assert urlopen.call_count == shs_prepare.DOWNLOAD_ATTEMPTS
    assert not (tmp_path / "other.db").exists() and not (tmp_path / "other.db.tmp").exists()


class CutOffReply(Reply):
    """A download reply whose body stops after its first block."""

    def __init__(self):
        self._blocks = [b"par"]

    def read(self, _size):
        if self._blocks:
            return self._blocks.pop(0)
        raise http.client.IncompleteRead(b"", 4)


def test_a_reply_cut_off_in_the_middle_is_tried_again_and_leaves_no_partial_file(tmp_path):
    target = tmp_path / "benchmark.db"
    with (
        patch.object(shs_prepare.time, "sleep") as sleep,
        patch.object(shs_prepare.urllib.request, "urlopen", side_effect=[CutOffReply(), Reply(b"content")]) as urlopen,
    ):
        shs_prepare.fetch_database(target, revision="2" * 40)
    assert target.read_bytes() == b"content" and urlopen.call_count == 2 and sleep.call_count == 1
    with (
        patch.object(shs_prepare.time, "sleep"),
        patch.object(shs_prepare.urllib.request, "urlopen", side_effect=lambda *_, **__: CutOffReply()) as urlopen,
        pytest.raises(http.client.IncompleteRead),
    ):
        shs_prepare.fetch_database(tmp_path / "other.db", revision="3" * 40)
    assert urlopen.call_count == shs_prepare.DOWNLOAD_ATTEMPTS
    assert not (tmp_path / "other.db").exists() and not (tmp_path / "other.db.tmp").exists()


def test_a_database_path_with_uri_characters_is_read(tmp_path):
    folder = tmp_path / "odd #name?x%20"
    folder.mkdir()
    assert [row["gt_id"] for row in load_rows(make_database(folder / "source.db"))] == [11, 12]


def test_manifest_names_the_source_and_the_metric():
    manifest = yaml.safe_load((BENCHMARK_DIR / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["adopted_from"]["ref"] == SOURCE_REVISION
    assert manifest["primary_metric"] == "mean/finding_recall"
    assert manifest["experimental"] is True
    config = yaml.safe_load((BENCHMARK_DIR / "config.yaml").read_text(encoding="utf-8"))
    dataset = config["synthetic_hospital_summarization_resources_server"]["resources_servers"][
        "synthetic_hospital_summarization"
    ]["datasets"][0]
    # The config names the taskset; a manifest's datasets do not repeat the manifest's name.
    assert dataset.pop("taskset") == "synthetic_hospital_summarization"
    assert dataset == manifest["datasets"][0]
    # The source names a licence for its code (MIT) and none for its data. The catalog entry keeps the two apart, and
    # the dataset declares no licence, so that a search for MIT does not return data whose terms are not named.
    assert manifest["licensing"] == "MIT AND LicenseRef-Synthetic-Hospital-Data"
    assert "license" not in dataset
    # Preparation downloads the database, so a run that prepares needs that host.
    assert manifest["requirements"]["network"] == "allowlist"
