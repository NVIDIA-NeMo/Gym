# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The v2 scoring module on its own: no server, no judge, no model call."""

import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from resources_servers.synthetic_hospital_summarization_v2.task_data import finding_names
from resources_servers.synthetic_hospital_summarization_v2.verification import (
    EMPTY_ANSWER,
    KEY_METRICS,
    MISSING,
    NOT_DOCUMENTED,
    OPPOSITE_POLARITY,
    SUPPORTED,
    aggregate_metrics,
    answer_text,
    cap_summary,
    empty_answer_scores,
    hallucination_rate,
    judge_prompt,
    key_metrics,
    last_assistant_text,
    new_rouge_scorer,
    parse_classifications,
    parse_json_object,
    parse_summary,
    rouge_l,
    score_classifications,
    split_sentences,
    unscored,
)


def message(content, role="assistant"):
    return SimpleNamespace(type="message", role=role, content=content)


def test_the_module_imports_without_the_server_runtime():
    root = Path(__file__).resolve().parents[3]
    code = """
import sys
import resources_servers.synthetic_hospital_summarization_v2.verification as v
loaded = [
    name
    for name in ("fastapi", "uvicorn", "nemo_gym.server_runtime", "resources_servers.synthetic_hospital_summarization_v2.app")
    if name in sys.modules
]
assert not loaded, loaded
assert v.parse_classifications('{"items": [{"i": 1, "label": "SUPPORTED"}]}', 1) == ["SUPPORTED"]
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_answer_extraction_strips_reasoning_and_reads_parts():
    parts = [
        SimpleNamespace(type="output_text", text='<think>draft</think>{"summary": "Fever present."}'),
        {"type": "refusal", "refusal": ""},
    ]
    response = SimpleNamespace(output=[message("earlier"), SimpleNamespace(type="reasoning"), message(parts)])
    assert last_assistant_text(response) == '<think>draft</think>{"summary": "Fever present."}'
    assert answer_text(response) == '{"summary": "Fever present."}'
    assert answer_text(SimpleNamespace(output=[message("a string")])) == "a string"
    assert answer_text(SimpleNamespace(output=[message("user msg", role="user")])) == ""
    assert answer_text(SimpleNamespace(output=[message("reasoning</think>Actual summary.")])) == "Actual summary."
    assert answer_text(SimpleNamespace(output=[message("Actual summary.<thinking>cut off")])) == "Actual summary."
    assert answer_text(SimpleNamespace(output=[message("<think>a<think>b</think>Final.")])) == "Final."
    assert answer_text(SimpleNamespace(output=[message("<think>a<thinking>b</thinking>c")])) == ""


def test_parsers_and_reasoning_stripper_run_in_linear_time_on_repetitive_inputs():
    t0 = time.perf_counter()
    assert answer_text(SimpleNamespace(output=[message("<think>" * 10000 + "x")])) == ""
    assert answer_text(SimpleNamespace(output=[message("<thinking>" * 10000 + "x")])) == ""
    braces = "{" * 32000 + "x"
    assert parse_summary(braces) == braces
    with pytest.raises(ValueError, match="JSON object"):
        parse_json_object("a" + " " * 32000 + "x")
    with pytest.raises(ValueError, match="JSON object"):
        parse_json_object(braces)
    with pytest.raises(ValueError, match="JSON object"):
        parse_json_object('{"items": [{"i": ' + "9" * 5000 + ', "label": "SUPPORTED"}]}')
    assert time.perf_counter() - t0 < 0.5


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"summary": "Clean JSON summary."}', "Clean JSON summary."),
        ('```json\n{"summary": "Fenced JSON summary."}\n```', "Fenced JSON summary."),
        ('```{"summary": "Stable.", "notes": "Excluded."}```', "Stable."),
        ('Here is the JSON:\n{"summary": "Embedded JSON summary."}\nDone.', "Embedded JSON summary."),
        ('{"summary": ["Sentence one.", "Sentence two."]}', "Sentence one. Sentence two."),
        ('{"summary": [], "notes": "polyuria and albuminuria"}', ""),
        ('{"summary": [" ", "\\n"], "notes": "polyuria and albuminuria"}', ""),
        ('{"summary": [null, "  "], "notes": "polyuria and albuminuria"}', ""),
        ('{"summary": null, "notes": "polyuria and albuminuria"}', ""),
        ('{"summary": {}, "notes": "polyuria and albuminuria"}', ""),
        ('{"summary": false, "notes": "polyuria and albuminuria"}', ""),
        ('{"summary": 0, "notes": "polyuria and albuminuria"}', ""),
        ('{"summary": {"hpi": "Polyuria."}}', '{"hpi": "Polyuria."}'),
        ('{"summary": 42}', "42"),
        ("Plain text clinical summary without JSON.", "Plain text clinical summary without JSON."),
        ('{"other": "no summary key"}', '{"other": "no summary key"}'),
        ("", ""),
    ],
)
def test_parse_summary_handles_json_and_plain_text_fallback(raw, expected):
    assert parse_summary(raw) == expected


def test_parse_summary_handles_deeply_nested_and_overlong_numbers():
    deep = "[" * 20000
    assert parse_summary(deep) == deep
    huge = '{"summary": "ok", "n": ' + "9" * 5000 + "}"
    assert parse_summary(huge) == huge


def test_split_sentences_protects_clinical_decimals_and_abbreviations():
    text = (
        "A 52-year-old man saw Dr. Smith for BP 148/92 and A1c 8.4%. "
        "Labs showed Cr 1.2 mg/dL (e.g. mild elevation) vs. prior 1.0 mg/dL! "
        "He takes metformin b.i.d. and aspirin q.d. at 8 a.m. "
        "Follow-up showed improvement?"
    )
    sentences = split_sentences(text)
    assert len(sentences) == 4
    assert "Dr. Smith" in sentences[0] and "8.4%" in sentences[0]
    assert "1.2 mg/dL" in sentences[1] and "e.g." in sentences[1] and "vs." in sentences[1]
    assert "b.i.d." in sentences[2] and "q.d." in sentences[2] and "a.m." in sentences[2]
    assert sentences[3] == "Follow-up showed improvement?"


def test_sentence_cap_distinguishes_the_title_ms_from_the_diagnosis():
    capped = cap_summary("Ms. Lee has MS. Follow-up is scheduled.", max_sentences=1)
    assert capped["capped_summary"] == "Ms. Lee has MS."


@pytest.mark.parametrize(
    "text,marker_10,marker_11",
    [
        (
            " ".join(f"\u201cSentence {i} notes finding {i}.\u201d" for i in range(1, 13)),
            "Sentence 10",
            "Sentence 11",
        ),
        (
            " ".join(f'("Sentence {i} notes finding {i}.")' for i in range(1, 13)),
            "Sentence 10",
            "Sentence 11",
        ),
        (
            "".join(f"第{i}句记录{i}{['。', '！', '？'][i % 3]}" for i in range(1, 13)),
            "第10句",
            "第11句",
        ),
        (
            " ".join(f"「第{i}句记录{i}。」" for i in range(1, 13)),
            "第10句",
            "第11句",
        ),
    ],
)
def test_cap_summary_handles_unicode_and_nested_closing_punctuation(text, marker_10, marker_11):
    capped = cap_summary(text, max_sentences=10, max_words=250)
    assert capped["summary_sentences"] == 12
    assert capped["capped_sentences"] == 10
    assert capped["sentence_cap_exceeded"] is True
    assert capped["cap_exceeded"] is True
    assert marker_10 in capped["capped_summary"]
    assert marker_11 not in capped["capped_summary"]


@pytest.mark.parametrize(
    "text",
    [
        "." * 16000 + "x",
        "!" * 16000 + "x",
        "?" * 16000 + "x",
        "." * 8000 + '"' * 8000 + "x",
        "!" * 8000 + "\u201d" * 8000 + "x",
    ],
)
def test_cap_summary_scans_long_punctuation_runs_in_linear_time(text):
    t0 = time.perf_counter()
    capped = cap_summary(text, max_sentences=10, max_words=250)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert capped["summary_sentences"] == 1
    assert capped["capped_sentences"] == 1
    assert capped["cap_exceeded"] is False
    assert capped["capped_summary"] == text


def test_split_sentences_preserves_null_bytes_when_capping():
    text = " ".join(f"Note {i}\u0000A1c 7.2%." for i in range(1, 13))
    capped = cap_summary(text, max_sentences=10, max_words=250)
    assert capped["summary_sentences"] == 12
    assert capped["capped_sentences"] == 10
    assert "\u0000" in capped["capped_summary"]
    assert "7.2%" in capped["capped_summary"]


def test_cap_summary_enforces_sentence_and_word_caps_independently_and_together():
    twelve_sentences = " ".join(f"Sentence {i} notes finding {i}." for i in range(1, 13))
    capped_sent = cap_summary(twelve_sentences, max_sentences=10, max_words=250)
    assert capped_sent["summary_sentences"] == 12
    assert capped_sent["capped_sentences"] == 10
    assert capped_sent["sentence_cap_exceeded"] is True
    assert capped_sent["word_cap_exceeded"] is False
    assert capped_sent["cap_exceeded"] is True
    assert "Sentence 10" in capped_sent["capped_summary"]
    assert "Sentence 11" not in capped_sent["capped_summary"]

    long_single_sentence = " ".join(f"word{i}" for i in range(300)) + "."
    capped_word = cap_summary(long_single_sentence, max_sentences=10, max_words=250)
    assert capped_word["summary_sentences"] == 1
    assert capped_word["summary_words"] == 300
    assert capped_word["capped_words"] == 250
    assert capped_word["sentence_cap_exceeded"] is False
    assert capped_word["word_cap_exceeded"] is True
    assert capped_word["cap_exceeded"] is True
    assert "word249" in capped_word["capped_summary"]
    assert "word250" not in capped_word["capped_summary"]

    both_over = " ".join(" ".join(f"s{s}w{w}" for w in range(30)) + "." for s in range(12))
    capped_both = cap_summary(both_over, max_sentences=10, max_words=250)
    assert capped_both["sentence_cap_exceeded"] is True
    assert capped_both["word_cap_exceeded"] is True
    assert capped_both["cap_exceeded"] is True
    assert capped_both["capped_sentences"] <= 10
    assert capped_both["capped_words"] == 250

    compliant = "First sentence. Second sentence."
    ok = cap_summary(compliant, max_sentences=10, max_words=250)
    assert ok["capped_summary"] == compliant
    assert ok["sentence_cap_exceeded"] is False
    assert ok["word_cap_exceeded"] is False
    assert ok["cap_exceeded"] is False

    empty = cap_summary("")
    assert empty["capped_summary"] == "" and empty["summary_words"] == 0 and empty["cap_exceeded"] is False


def test_judge_prompt_substitutes_markers_in_one_pass():
    summary = "Summary quoting {FINDINGS_LIST} and {N} and {SUMMARY}."
    prompt = judge_prompt(summary, ["BMI", "Absence of odor"])
    assert prompt.count(summary) == 1
    assert "1. BMI\n2. Absence of odor" in prompt
    assert "REQUIRED FINDINGS (2 items):" in prompt


@pytest.mark.parametrize(
    "reply",
    [
        json.dumps({"items": [{"i": 1, "label": SUPPORTED}, {"i": 2, "label": OPPOSITE_POLARITY}]}),
        '```json\n{"items": [{"i": 2, "label": "OPPOSITE_POLARITY"}, {"i": 1, "label": "SUPPORTED"}]}\n```',
        'Audit:\n{"items": [{"i": 1, "label": "SUPPORTED"}, {"i": 2, "label": "OPPOSITE_POLARITY"}]',
    ],
)
def test_parse_classifications_accepts_valid_4way_json(reply):
    assert parse_classifications(reply, 2) == [SUPPORTED, OPPOSITE_POLARITY]


@pytest.mark.parametrize(
    "reply,expected_n",
    [
        ("not json", 2),
        ("{}", 2),
        (json.dumps({"items": "wrong"}), 2),
        (json.dumps({"items": ["not-dict"]}), 1),
        (json.dumps({"items": [{"i": True, "label": SUPPORTED}]}), 1),
        (json.dumps({"items": [{"i": 0, "label": SUPPORTED}]}), 1),
        (json.dumps({"items": [{"i": 2, "label": SUPPORTED}]}), 1),
        (json.dumps({"items": [{"i": 1, "label": "PARTIAL"}]}), 1),
        (json.dumps({"items": [{"i": 1, "label": SUPPORTED}, {"i": 1, "label": MISSING}]}), 2),
        (json.dumps({"items": [{"i": 1, "label": SUPPORTED}]}), 2),
        ("[" * 20000, 1),
    ],
)
def test_parse_classifications_rejects_malformed_or_incomplete_replies(reply, expected_n):
    with pytest.raises(ValueError):
        parse_classifications(reply, expected_n)


def test_parse_classifications_rejects_non_positive_expected_n():
    with pytest.raises(ValueError, match="expected_n"):
        parse_classifications('{"items": []}', 0)


def test_parse_json_object_rejects_non_dict():
    with pytest.raises(ValueError, match="JSON object"):
        parse_json_object("[1, 2, 3]")


def test_score_classifications_and_empty_and_unscored_shapes():
    scorer = new_rouge_scorer()
    findings = ["Polyuria", "Dysuria", "Age 52 years", "Albuminuria"]
    labels = [SUPPORTED, OPPOSITE_POLARITY, NOT_DOCUMENTED, MISSING]
    capped = cap_summary("A man had polyuria without dysuria; age was not documented.")
    scores = score_classifications(
        scorer,
        capped,
        findings,
        labels,
        "A man had polyuria and albuminuria.",
        "HPI: polyuria, albuminuria, no dysuria.",
    )
    assert scores["reward"] == pytest.approx(0.25)
    assert scores["semantic_recall"] == pytest.approx(0.25)
    assert scores["supported_rate"] == pytest.approx(0.25)
    assert scores["opposite_polarity_rate"] == pytest.approx(0.25)
    assert scores["not_documented_rate"] == pytest.approx(0.25)
    assert scores["missing_rate"] == pytest.approx(0.25)
    assert scores["omission_rate"] == pytest.approx(0.75)
    assert scores["findings_total"] == 4
    assert scores["semantic_recall_per_100_words"] == pytest.approx(0.25 * 100.0 / capped["summary_words"])
    assert len(scores["finding_labels"]) == 4

    empty = empty_answer_scores(findings)
    masked = unscored(findings)
    assert empty.keys() == masked.keys() == scores.keys()
    assert empty["reward"] == 0.0 and empty["missing_rate"] == 1.0 and empty["findings_missing"] == 4
    assert masked["reward"] == 0.0 and masked["semantic_recall"] is None and masked["findings_total"] == 4

    with pytest.raises(ValueError, match="same length"):
        score_classifications(scorer, capped, findings, [SUPPORTED], "", "")


def test_rouge_and_hallucination_and_finding_names():
    scorer = new_rouge_scorer()
    assert rouge_l(scorer, "", "ref") == 0.0
    assert rouge_l(scorer, "hello world", "hello world") == pytest.approx(1.0)
    assert hallucination_rate("", "ehr") == 0.0
    assert hallucination_rate("Completely fabricated unrelated sentence here.", "BP 120/80 normal.") == 1.0
    assert finding_names(
        [
            "Fever",
            "   ",
            {"display_name": "Cough"},
            {"display_name": "  "},
            {"name": "Rash"},
            {"display_name": "Skip", "excluded_nondiagnostic": True},
        ]
    ) == ["Fever", "Cough", "Rash"]
    with pytest.raises(ValueError, match="must be a string"):
        finding_names([{"display_name": 123}])


def test_aggregate_metrics_and_key_metrics():
    ok = {"failure_kind": None, "mask_sample": False}
    empty = {"failure_kind": EMPTY_ANSWER, "mask_sample": False}
    failed = {"failure_kind": "judge_failed", "mask_sample": True}
    metrics = aggregate_metrics([[ok, empty], [ok, failed]])
    assert metrics == pytest.approx({"empty_answer_rate": 1 / 3})
    assert "judge_failed_rate" not in metrics
    assert aggregate_metrics([]) == {}
    assert aggregate_metrics([[failed]]) == {}
    agent_metrics = {key: 0.5 for key in KEY_METRICS} | {"mean/reward": 0.5}
    assert key_metrics(agent_metrics) == {key: 0.5 for key in KEY_METRICS}
    assert key_metrics({"mean/reward": 0.5}) == {}
