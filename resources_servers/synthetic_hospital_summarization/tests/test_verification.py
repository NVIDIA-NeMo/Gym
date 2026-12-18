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

"""The scoring module on its own: no server and no model call."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from resources_servers.synthetic_hospital_summarization.task_data import finding_names
from resources_servers.synthetic_hospital_summarization.verification import (
    EMPTY_ANSWER,
    KEY_METRICS,
    aggregate_metrics,
    answer_text,
    hallucination_rate,
    key_metrics,
    last_assistant_text,
    new_rouge_scorer,
    parse_summary,
    rouge_l,
    score_summary,
    split_sentences,
    strip_markdown,
)


FINDINGS = [
    {"display_name": "Hypertension", "finding_type": "vital_sign"},
    {"display_name": "Type 2 diabetes mellitus", "finding_type": "history_item"},
    {"display_name": "Blurred vision", "finding_type": "symptom"},
    {"display_name": "Proteinuria", "finding_type": "lab_value"},
]
RECORD = "[HPI]\nA woman with hypertension and type 2 diabetes mellitus reports blurred vision. Urinalysis shows proteinuria."


def message(content, role="assistant"):
    return SimpleNamespace(type="message", role=role, content=content)


def test_the_module_imports_without_the_server_runtime():
    root = Path(__file__).resolve().parents[3]
    code = """
import sys
import resources_servers.synthetic_hospital_summarization.verification as verification
names = ("fastapi", "uvicorn", "nemo_gym.server_runtime", "resources_servers.synthetic_hospital_summarization.app")
loaded = [name for name in names if name in sys.modules]
assert not loaded, loaded
assert verification.parse_summary('{"summary": "A note."}') == "A note."
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "answer, expected",
    [
        ('{"summary": "A note."}', "A note."),
        ('```json\n{"summary": "A note."}\n```', "A note."),
        ('```\n{"summary": "A note."}', "A note."),
        ('Here is the summary:\n{"summary": "A note."}\nThank you.', "A note."),
        ('{"summary": "Line one.\nLine two."}', "Line one.\nLine two."),
        # No summary field: the answer itself is the summary.
        ("A plain summary with no JSON.", "A plain summary with no JSON."),
        ('{"note": "A note."}', '{"note": "A note."}'),
        ('{"summary": ""}', '{"summary": ""}'),
        ('{"summary": null}', '{"summary": null}'),
        ("[1, 2]", "[1, 2]"),
        ('"just a string"', '"just a string"'),
        ("{broken json", "{broken json"),
        ('Text {"summary": broken} more', 'Text {"summary": broken} more'),
        # A summary that is not a string: a list is joined, anything else is scored by its JSON text.
        ('{"summary": ["First.", "Second."]}', "First. Second."),
        ('{"summary": {"problems": "Hypertension"}}', '{"problems": "Hypertension"}'),
        ('{"summary": 7}', "7"),
        ("  ", ""),
        ("", ""),
    ],
)
def test_parse_summary_reads_the_summary_field_or_takes_the_answer(answer, expected):
    assert parse_summary(answer) == expected


def test_an_answer_nested_too_deeply_to_parse_is_scored_as_the_summary_itself():
    deep = "[" * 20000
    assert parse_summary(deep) == deep
    wrapped = "Summary: " + "{" * 20000
    assert parse_summary(wrapped) == wrapped


def test_an_answer_with_a_number_too_long_to_convert_is_scored_as_the_summary_itself():
    # Python refuses to convert an integer of more than 4,300 digits, with a ValueError that is no JSONDecodeError.
    answer = '{"summary": "Fever and cough.", "unused": ' + "9" * 5000 + "}"
    assert parse_summary(answer) == answer
    wrapped = f"Summary: {answer} End."
    assert parse_summary(wrapped) == wrapped


def test_a_summary_with_an_unpaired_surrogate_can_be_written_as_utf8():
    summary = parse_summary('{"summary": "Fever \\ud83d and cough."}')
    assert summary == "Fever ? and cough."
    assert summary.encode("utf-8")
    assert parse_summary("Plain \ud83d text").encode("utf-8") == b"Plain ? text"


def test_strip_markdown_removes_a_code_fence():
    assert strip_markdown("```json\n{}\n```") == "{}"
    assert strip_markdown("```\n{}") == "{}"
    assert strip_markdown("  {}  ") == "{}"


def test_finding_names_skips_the_entries_the_source_excludes_and_those_without_a_name():
    findings = [
        {"display_name": "Hypertension"},
        {"name": "Proteinuria"},
        "Fever",
        "",
        {"display_name": "Study design", "excluded_nondiagnostic": True},
        {"finding_type": "symptom"},
        7,
    ]
    assert finding_names(findings) == ["Hypertension", "Proteinuria", "Fever"]
    assert finding_names([]) == []
    assert finding_names(None) == []
    with pytest.raises(ValueError, match="must be a string"):
        finding_names([{"display_name": 5}])


def test_score_summary_is_the_share_of_findings_mentioned():
    scorer = new_rouge_scorer()
    summary = "She has HTN and T2DM and reports blurred vision."
    scores = score_summary(scorer, summary, FINDINGS, "She has hypertension and diabetes.", RECORD)
    assert scores["findings_present"] == 3 and scores["findings_total"] == 4
    assert scores["finding_recall"] == scores["reward"] == 0.75
    assert scores["omission_rate"] == 0.25
    assert scores["summary_words"] == 9
    assert 0 < scores["rouge_l"] < 1
    everything = score_summary(scorer, RECORD, FINDINGS, RECORD, RECORD)
    assert everything["reward"] == 1.0 and everything["omission_rate"] == 0.0 and everything["rouge_l"] == 1.0
    nothing = score_summary(scorer, "", FINDINGS, "A reference.", RECORD)
    assert nothing["reward"] == 0.0 and nothing["rouge_l"] == 0.0 and nothing["summary_words"] == 0
    assert nothing["hallucination_rate"] == 0.0


def test_rouge_l_is_zero_without_a_summary_or_a_reference():
    scorer = new_rouge_scorer()
    assert rouge_l(scorer, "", "A reference.") == 0.0
    assert rouge_l(scorer, "A summary.", "") == 0.0
    assert rouge_l(scorer, "The knees hurt.", "the knee hurts") == 1.0


def test_hallucination_rate_is_the_share_of_sentences_with_few_tokens_from_the_record():
    record = "blood pressure was high and glucose was high"
    grounded = "Blood pressure was high and glucose was high."
    ungrounded = "Zebras roam quietly across distant purple savannahs tonight."
    assert hallucination_rate(grounded, record) == 0.0
    assert hallucination_rate(ungrounded, record) == 1.0
    assert hallucination_rate(f"{grounded} {ungrounded}", record) == 0.5
    # Sentences of ten characters or fewer are not counted.
    assert hallucination_rate("Too short.", record) == 0.0
    assert hallucination_rate("", record) == 0.0
    assert split_sentences("One long enough sentence. Tiny. Another long enough one!") == [
        "One long enough sentence.",
        "Another long enough one!",
    ]


def test_the_answer_is_the_last_assistant_message_without_reasoning():
    parts = [
        SimpleNamespace(type="output_text", text="<think>plan</think>NOTE "),
        {"type": "refusal", "refusal": "no"},
    ]
    response = SimpleNamespace(output=[message("first"), SimpleNamespace(type="reasoning"), message(parts)])
    assert last_assistant_text(response) == "<think>plan</think>NOTE no"
    assert answer_text(response) == "NOTE no"
    assert answer_text(SimpleNamespace(output=[message("a string answer")])) == "a string answer"
    assert answer_text(SimpleNamespace(output=[message("from the user", role="user")])) == ""
    assert answer_text(SimpleNamespace(output=[message("reasoning that never closed</think>NOTE")])) == "NOTE"
    assert answer_text(SimpleNamespace(output=[message("NOTE<thinking>cut off")])) == "NOTE"
    image = [SimpleNamespace(type="image", text=None), SimpleNamespace(type="output_text", text=None)]
    assert answer_text(SimpleNamespace(output=[message(image)])) == ""


def test_aggregate_metrics_and_key_metrics():
    rated = {"failure_kind": None}
    empty = {"failure_kind": EMPTY_ANSWER}
    masked = {"failure_kind": EMPTY_ANSWER, "mask_sample": True}
    assert aggregate_metrics([[rated, empty], [rated, masked]]) == {"empty_answer_rate": pytest.approx(1 / 3)}
    assert aggregate_metrics([[masked]]) == {}
    assert KEY_METRICS == ("mean/finding_recall",)
    assert key_metrics({"mean/finding_recall": 0.5, "mean/rouge_l": 0.2}) == {"mean/finding_recall": 0.5}
    assert key_metrics({"mean/rouge_l": 0.2}) == {}


def test_a_json_answer_and_its_plain_text_score_the_same_summary():
    scorer = new_rouge_scorer()
    summary = "She has HTN and T2DM."
    as_json = parse_summary(json.dumps({"summary": summary}))
    assert score_summary(scorer, as_json, FINDINGS, "", RECORD) == score_summary(scorer, summary, FINDINGS, "", RECORD)
