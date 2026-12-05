# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import re
import tomllib
from io import BytesIO
from pathlib import Path

import pytest

import benchmarks.bioprobench.prepare as preparation
from benchmarks.bioprobench.prepare import render_task
from benchmarks.bioprobench.report import summarize
from benchmarks.bioprobench.verifier import verify


def _response(text: str) -> dict:
    return {"output": [{"type": "message", "role": "assistant", "content": text}]}


@pytest.mark.parametrize(
    ("task_type", "row", "wrong_answer", "metric", "value"),
    [
        (
            "ORD",
            {"id": "order", "question": "Sort these steps.", "wrong_steps": ["B", "A"], "correct_steps": ["A", "B"]},
            "[ANSWER_START][0, 1][ANSWER_END]",
            "discordant_pairs",
            1.0,
        ),
        (
            "ERR",
            {
                "id": "correctness",
                "corrupted_text": "Close the document without saving.",
                "corrected_text": "PRIVATE alternative step",
                "is_correct": False,
                "context": {"purpose": "Save the edits."},
            },
            "[ANSWER_START]True[ANSWER_END]",
            "false_negative",
            1.0,
        ),
        (
            "PQA",
            {"id": "mcq", "question": "Choose a browser.", "choices": ["Firefox", "ImageJ"], "answer": "Firefox"},
            "[ANSWER_START]ImageJ & 75[ANSWER_END]",
            "brier",
            0.5625,
        ),
    ],
)
def test_oracle_answers_and_wrong_answers(task_type, row, wrong_answer, metric, value):
    prompt, fields, answer = render_task(task_type, row)
    if task_type != "ERR":
        assert answer not in prompt
    assert "PRIVATE alternative step" not in prompt
    assert verify(_response(answer), fields)["reward"] == 1.0
    wrong = verify(_response(wrong_answer), fields)
    assert (wrong["reward"], wrong["parsed"], wrong[metric]) == (0.0, 1.0, value)
    assert verify({"output": [{"role": "user", "content": answer}]}, fields) == {"reward": 0.0, "parsed": 0.0}


def test_order_scoring_compares_text_and_requires_a_permutation():
    fields = {"task_type": "ORD", "displayed": ["A", "B", "A"], "reference": ["A", "A", "B"]}
    assert verify(_response("[ANSWER_START][2, 0, 1][ANSWER_END]"), fields)["reward"] == 1.0
    result = verify(_response("[ANSWER_START][2, 0, 1, 1][ANSWER_END]"), fields)
    assert result == {"reward": 0.0, "parsed": 0.0}


@pytest.mark.parametrize(
    ("steps", "indices", "reward", "concordant", "discordant"),
    [
        (["A", "B", "A"], [1, 0, 2], 0.0, 2.0, 1.0),
        (["A", "B", "A"], [2, 1, 0], 1.0, 3.0, 0.0),
        (["A", "B", "C"], [2, 0, 1], 0.0, 1.0, 2.0),
    ],
)
def test_order_pair_counts_include_duplicate_occurrences(steps, indices, reward, concordant, discordant):
    fields = {"task_type": "ORD", "displayed": steps, "reference": steps}
    score = verify(_response(f"[ANSWER_START]{indices}[ANSWER_END]"), fields)
    assert score == {
        "reward": reward,
        "parsed": 1.0,
        "concordant_pairs": concordant,
        "discordant_pairs": discordant,
    }


@pytest.mark.parametrize("confidence", ["", " & -1", " & 75.5", " & 101"])
def test_question_answer_with_ampersand_round_trips_and_requires_integer_confidence(confidence):
    row = {
        "id": "choice",
        "question": "Choose a song title.",
        "choices": ["Rock & Roll", "Jazz"],
        "answer": "Rock & Roll",
    }
    _, fields, answer = render_task("PQA", row)
    score = verify(_response(answer), fields)
    assert (score["reward"], score["parsed"], score["brier"]) == (1.0, 1.0, 0.0)
    assert verify(_response(f"[ANSWER_START]Rock & Roll{confidence}[ANSWER_END]"), fields) == {
        "reward": 0.0,
        "parsed": 0.0,
    }


def test_order_report_pools_pairs_and_counts_parse_failures():
    first = {"reward": 1.0, "parsed": 1.0, "concordant_pairs": 3, "discordant_pairs": 0}
    second = {"reward": 0.0, "parsed": 1.0, "concordant_pairs": 0, "discordant_pairs": 6}
    reports = [
        {"verifier_rewards": first},
        {"verifier_rewards": second},
        {"verifier_rewards": {"reward": 0.0, "parsed": 0.0}},
        {"mask_sample": True},
        {"verifier_rewards": None, "failure_kind": "harbor:missing_reward"},
    ]
    assert summarize(reports, "ORD") == {
        "rollouts": 5,
        "masked": 1,
        "verifier_failures": 1,
        "parse_failures": 1,
        "scored": 2,
        "exact_match": 0.5,
        "kendall_tau": -1 / 3,
    }


def test_preparation_downloads_pinned_revision_and_records_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = {
        "ORD": [{"id": "order", "question": "Sort.", "wrong_steps": ["B", "A"], "correct_steps": ["A", "B"]}],
        "ERR": [{"id": "error", "is_correct": False, "corrupted_text": "Wrong.", "context": {}}],
        "PQA": [{"id": "question", "question": "Choose.", "choices": ["A", "B"], "answer": "A"}],
    }
    assert re.fullmatch(r"[0-9a-f]{40}", preparation.REVISION)
    base = f"https://huggingface.co/datasets/BioProBench/BioProBench/resolve/{preparation.REVISION}"
    payloads = {f"{base}/{name}_test.json": json.dumps(value).encode() for name, value in rows.items()}
    requested = []

    def download(url: str, *, timeout: int) -> BytesIO:
        requested.append(url)
        return BytesIO(payloads[url])

    monkeypatch.setattr(preparation, "urlopen", download)
    output = tmp_path / "tasks"
    assert preparation.prepare(output) == output
    assert requested == list(payloads)
    for task_type, values in rows.items():
        taskset = output / f"bioprobench_{task_type.lower()}"
        metadata = (taskset / "dataset.toml").read_text()
        assert metadata.splitlines()[0] == f"# Source: {base}/{task_type}_test.json"
        assert tomllib.loads(metadata)["dataset"]["version"] == "0.1.0"
        assert (taskset / values[0]["id"] / "task.toml").is_file()
