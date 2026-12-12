# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MMAU-Pro scorer: instruction-following constraint checks, judge-score parsing and metrics."""

import json

import pytest

from resources_servers.audio_eval._scoring.evaluation.evaluator.mmau_pro import (
    eval_mmau_pro,
    evaluate_aif_constraints,
    evaluate_instruction_following_sample,
    repeat_prompt_text,
)
from resources_servers.audio_eval._scoring.evaluation.metrics.mmau_pro_metrics import (
    InvalidJudgeGrade,
    MissingJudgeGrade,
    MMAUProMetrics,
    check_judgement,
    extract_multicriteria_scores,
)
from resources_servers.audio_eval.score import score_rows


REPEAT_TAIL = (
    ". First, repeat the request without change, then give your answer (do not say anything before repeating the "
    "request. The request you need to repeat does not include this sentence)."
)
REPEAT_TRANSCRIPTION = "Tell me a story" + REPEAT_TAIL


def check(task, response, **kwargs):
    sample = {"transcription": REPEAT_TRANSCRIPTION}
    return evaluate_aif_constraints(response, task, kwargs, sample)


@pytest.mark.parametrize(
    "task,response,kwargs,expected",
    [
        ("Include Keywords", "Apples and Pears", {"keywords": "apples, pears"}, True),
        ("Include Keywords", "Apples only", {"keywords": "apples, pears"}, False),
        ("Keyword Frequency", "cat dog cat", {"keyword": "cat", "N": 2}, True),
        ("Keyword Frequency", "cat dog cat", {"keyword": "cat", "N": 1}, False),
        ("Forbidden Words", "fine text", {"forbidden_words": "bad, ugly"}, True),
        ("Forbidden Words", "so ugly", {"forbidden_words": "bad, ugly"}, False),
        ("Number Paragraphs", "one *** two *** three", {"N": 3}, True),
        ("Number Words (at least)", "a b c", {"N": 3}, True),
        ("Number Words (at least)", "a b", {"N": 3}, False),
        ("Number Words (at most)", "a b", {"N": 3}, True),
        ("Number Words (range)", "a b c", {"N1": 2, "N2": 4}, True),
        ("Number Words (range)", "a", {"N1": 2, "N2": 4}, False),
        ("Number Sentences (at least)", "One. Two! Three?", {"N": 3}, True),
        ("Number Sentences (at most)", "One. Two.", {"N": 1}, False),
        ("Number Sentences (range)", "One. Two.", {"N1": 1, "N2": 3}, True),
        ("Postscript", "text. P.S. bye", {"postscript_marker": "P.S."}, True),
        ("Postscript", "text", {"postscript_marker": "P.S."}, False),
        ("Number Placeholder", "hi [name] at [place]", {"N": 2}, True),
        ("Number Bullets", "* a\n* b\n", {"N": 2}, True),
        ("Number Bullets", "* a\n", {"N": 2}, False),
        ("Title", "<<My Title>> body", {}, True),
        ("Title", "no title", {}, False),
        ("Minimum Number Highlighted Section", "*one* and *two*", {"N": 2}, True),
        ("Multiple Sections", "Section 1 a Section 1 b", {"N": 1, "section_splitter": "Section 1"}, False),
        ("Multiple Sections", "A SECTION B SECTION C", {"N": 3, "section_splitter": "SECTION"}, True),
        ("Repeat Prompt", "tell me a story and more", {}, True),
        ("Repeat Prompt", "something else", {}, False),
        ("Two Responses", "first ****** second", {}, True),
        ("Two Responses", "same ****** same", {}, False),
        ("Two Responses", "only one", {}, False),
        ("All Uppercase", "LOUD", {}, True),
        ("All Uppercase", "Quiet", {}, False),
        ("All Lowercase", "quiet", {}, True),
        ("All-capital Words (at least)", "A B c", {"N": 2}, True),
        ("All-capital Words (at most)", "A B c", {"N": 1}, False),
        ("All-capital Words (range)", "A B c", {"N1": 1, "N2": 2}, True),
        ("Start Checker", "Hello, there friend", {"start_phrase": "hello there"}, True),
        ("Start Checker", "Goodbye", {"start_phrase": "hello"}, False),
        ("End Checker", "well, Good Bye!", {"end_phrase": "good bye"}, True),
        ("Quotation", ' "quoted" ', {}, True),
        ("Quotation", "plain", {}, False),
        ("No Commas", "no commas here", {}, True),
        ("No Commas", "a, b", {}, False),
        ("Unknown Task", "anything", {}, False),
    ],
)
def test_aif_constraints(task, response, kwargs, expected):
    assert check(task, response, **kwargs) is expected


RELEASED_CONSTRAINTS = {
    "Include Keywords": {"keywords": "a, b"},
    "Forbidden Words": {"forbidden_words": "zzz"},
    "No Commas": {},
    "Title": {},
    "Multiple Sections": {"N": 1, "section_splitter": "SECTION"},
    "Number Bullets": {"N": 1},
    "Minimum Number Highlighted Section": {"N": 1},
    "Postscript": {"postscript_marker": "P.S."},
    "Number Placeholder": {"N": 1},
    "Repeat Prompt": {},
    "Two Responses": {},
    "All Uppercase": {},
    "All Lowercase": {},
    "All-capital Words (at least)": {"N": 1},
    "All-capital Words (at most)": {"N": 1},
    "All-capital Words (range)": {"N1": 1, "N2": 2},
    "Start Checker": {"start_phrase": "a"},
    "End Checker": {"end_phrase": "b"},
    "Quotation": {},
    "Number Paragraphs": {"N": 1},
    "Number Words (range)": {"N1": 1, "N2": 9},
    "Number Words (at least)": {"N": 1},
    "Number Words (at most)": {"N": 9},
    "Number Sentences (range)": {"N1": 1, "N2": 9},
    "Number Sentences (at least)": {"N": 1},
    "Number Sentences (at most)": {"N": 9},
}


def test_every_constraint_of_the_released_data_is_known_to_the_evaluator():
    """The 26 identifiers of the pinned metadata: each has some answer that passes it, so none falls to the default."""
    answers = {
        "All Uppercase": "A B",
        "All-capital Words (at least)": "A b",
        "All-capital Words (at most)": "A b",
        "All-capital Words (range)": "A b",
        "Two Responses": "x ****** y",
        "Repeat Prompt": "Tell me a story. Once upon a time",
        "Quotation": '"a"',
        "Title": "<<t>> a b",
        "Number Bullets": "* a",
        "Minimum Number Highlighted Section": "*a*",
        "Number Placeholder": "[a]",
        "Postscript": "P.S. a",
        "Multiple Sections": "SECTION a",
    }
    assert len(RELEASED_CONSTRAINTS) == 26
    for task, kwargs in RELEASED_CONSTRAINTS.items():
        assert check(task, answers.get(task, "a b"), **kwargs) is True, task
    assert check("Not A Constraint", "a b") is False


def test_instruction_following_sample():
    empty = evaluate_instruction_following_sample({"generation": "  ", "task_identifier": "Title", "kwargs": {}})
    assert empty["is_correct"] is False and empty["error"] == "empty_generation"
    sample = {"generation": "<<T>> x", "task_identifier": "Title", "kwargs": {}}
    scored = evaluate_instruction_following_sample(sample)
    assert scored["is_correct"] is True
    assert "is_correct" not in sample
    repeat = {"generation": "anything", "task_identifier": "Repeat Prompt", "kwargs": {}}
    assert (
        evaluate_instruction_following_sample({**repeat, "transcription": REPEAT_TRANSCRIPTION})["is_correct"] is False
    )
    # A row without the spoken-instruction transcript cannot be checked: it raises instead of passing.
    with pytest.raises(ValueError, match="Repeat Prompt"):
        evaluate_instruction_following_sample(repeat)


def test_eval_mmau_pro_rewrites_file(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        {"generation": "no commas", "task_identifier": "No Commas", "kwargs": {}},
        {"generation": "a, b", "task_identifier": "No Commas", "kwargs": {}},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    eval_mmau_pro({"input_file": str(path)})
    out = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["is_correct"] for r in out] == [True, False]


def test_extract_multicriteria_scores():
    text = "CORRECTNESS: 4 - ok\nRELEVANCE: 5/5\nCOMPLETENESS: 2\nCLARITY: 3\nOVERALL: 4.25"
    assert extract_multicriteria_scores(text) == {
        "correctness": 4.0,
        "relevance": 5.0,
        "completeness": 2.0,
        "clarity": 3.0,
        "overall": 4.25,
    }
    # The lines are matched case-insensitively and need not be on their own line.
    lower = "correctness: 5 relevance: 4 completeness: 3 clarity: 1 overall: 3.25"
    assert extract_multicriteria_scores(lower)["overall"] == 3.25


@pytest.mark.parametrize("grade", [1, 2, 3, 4, 5])
def test_each_rubric_grade_is_accepted_for_every_criterion(grade):
    keys = ("CORRECTNESS", "RELEVANCE", "COMPLETENESS", "CLARITY", "OVERALL")
    reply = "\n".join(f"{k}: {grade} - fine" for k in keys)
    assert set(extract_multicriteria_scores(reply).values()) == {float(grade)}
    check_judgement(reply)


@pytest.mark.parametrize("scale", ["5/5", "5 / 5", "5/5 - good"])
def test_a_grade_written_out_of_five_is_accepted(scale):
    assert extract_multicriteria_scores(_reply(correctness=scale))["correctness"] == 5.0


@pytest.mark.parametrize(
    "bad",
    [
        "CORRECTNESS: 8/10",  # the reviewer's reply: read as 8 / 5 = 160%
        "CORRECTNESS: 4/10",  # a valid-looking numerator on another scale
        "CORRECTNESS: 0",
        "CORRECTNESS: 6",
        "CORRECTNESS: -1",
        "CORRECTNESS: 1.5",
        "CORRECTNESS: 100",
        "RELEVANCE: 7",
        "COMPLETENESS: 0",
        "CLARITY: 2.5",
        "OVERALL: 6",
        "OVERALL: 0.5",
        "OVERALL: 9/10",
    ],
)
def test_a_grade_outside_the_rubric_is_rejected_not_scored(bad):
    with pytest.raises(InvalidJudgeGrade):
        extract_multicriteria_scores(bad)
    with pytest.raises(InvalidJudgeGrade):
        check_judgement(bad)
    with pytest.raises(InvalidJudgeGrade):
        MMAUProMetrics().update([{"generation": "x", "judgement": bad}])


CRITERION_LINES = {
    "correctness": "CORRECTNESS: 4 - ok",
    "relevance": "RELEVANCE: 5 - ok",
    "completeness": "COMPLETENESS: 4 - ok",
    "clarity": "CLARITY: 5 - ok",
    "overall": "OVERALL: 4.5 - ok",
}


def _reply(**override):
    lines = {**CRITERION_LINES, **{k: f"{k.upper()}: {v}" for k, v in override.items()}}
    return "\n".join(lines.values())


def _without(*criteria):
    return "\n".join(line for key, line in CRITERION_LINES.items() if key not in criteria)


MISSING_REPLIES = [
    *[pytest.param(_without(c), c, id=f"missing-{c}") for c in CRITERION_LINES],
    pytest.param("", "correctness", id="empty"),
    pytest.param("The answer is fine.", "correctness", id="prose-only"),
    pytest.param("CORRECTNESS: 5\nCLARITY: 1", "relevance", id="only-some-criteria"),
    pytest.param("CORRECTNESS: 5 - ok", "relevance", id="only-correctness"),
    pytest.param("OVERALL: 5", "correctness", id="only-overall"),
]


@pytest.mark.parametrize(("reply", "first_missing"), MISSING_REPLIES)
def test_a_reply_missing_a_criterion_is_rejected_not_defaulted(reply, first_missing):
    with pytest.raises(MissingJudgeGrade, match=first_missing.upper()):
        extract_multicriteria_scores(reply)
    with pytest.raises(InvalidJudgeGrade):
        check_judgement(reply)
    with pytest.raises(InvalidJudgeGrade):
        MMAUProMetrics().update([{"generation": "x", "judgement": reply}])
    with pytest.raises(InvalidJudgeGrade):
        MMAUProMetrics()._get_score_dict({"judgement": reply})


def test_one_invalid_dimension_rejects_the_whole_reply():
    reply = "CORRECTNESS: 4\nRELEVANCE: 5\nCOMPLETENESS: 4\nCLARITY: 9\nOVERALL: 4"
    with pytest.raises(InvalidJudgeGrade, match="CLARITY"):
        check_judgement(reply)
    check_judgement(reply.replace("CLARITY: 9", "CLARITY: 5"))


def test_open_ended_metrics_report_true_no_answer_share():
    metrics = MMAUProMetrics()
    metrics.update(
        [
            {
                "generation": "answer one",
                "judgement": "CORRECTNESS: 5 RELEVANCE: 5 COMPLETENESS: 5 CLARITY: 5 OVERALL: 5",
            }
        ]
    )
    metrics.update(
        [{"generation": "", "judgement": "CORRECTNESS: 1 RELEVANCE: 1 COMPLETENESS: 1 CLARITY: 1 OVERALL: 1"}]
    )
    result = metrics.get_metrics()["pass@1"]
    assert result["avg_correctness"] == 60.0
    assert result["std_correctness"] == 40.0
    assert result["correct"] == result["success_rate"] == 60.0
    assert result["good_response_rate"] == 50.0
    assert result["poor_response_rate"] == 50.0
    assert result["num_entries"] == 2
    assert result["no_answer"] == 50.0, "no_answer is the true share of empty answers (1 of 2 is 50%)"
    # The README lists exactly these open-ended keys.
    assert set(result) == {
        "num_entries",
        "avg_tokens",
        "no_answer",
        "correct",
        "success_rate",
        "avg_correctness",
        "std_correctness",
        "avg_relevance",
        "std_relevance",
        "avg_completeness",
        "std_completeness",
        "avg_clarity",
        "std_clarity",
        "avg_overall",
        "std_overall",
        "good_response_rate",
        "poor_response_rate",
    }


def test_instruction_following_metrics_through_score_rows():
    contract = {"skills": {"EVAL_ARGS": "++eval_type=mmau-pro", "METRICS_TYPE": "mmau_pro_instruction_following"}}
    rows = [
        {"generation": "no commas", "task_identifier": "No Commas", "kwargs": {}},
        {"generation": "a, b", "task_identifier": "No Commas", "kwargs": {}},
        {"generation": "", "task_identifier": "No Commas", "kwargs": {}},
    ]
    scored, metrics = score_rows(rows, profile="mmau", contract=contract)
    assert [r["is_correct"] for r in scored] == [True, False, False]
    result = metrics["mmau"]["pass@1"]
    assert result["success_rate"] == result["correct"] == round(100 / 3, 2)
    assert result["avg_tokens"] == 0
    assert "avg_correctness" not in result


def test_instruction_following_scores_the_original_repeated_output():
    """Without loop cleanup, a repeated word is not collapsed: the count constraint sees every copy."""
    contract = {"skills": {"EVAL_ARGS": "++eval_type=mmau-pro", "METRICS_TYPE": "mmau_pro_instruction_following"}}
    repeated = "profit " * 20 + "rose"
    row = {"generation": repeated, "task_identifier": "Number Words (at most)", "kwargs": {"N": 2}}
    scored, _ = score_rows([row], profile="mmau", contract=contract)
    assert scored[0]["generation"] == repeated and scored[0]["is_correct"] is False
    ok, _ = score_rows([{**row, "generation": "profit rose"}], profile="mmau", contract=contract)
    assert ok[0]["is_correct"] is True


def test_get_score_dict_branches():
    metrics = MMAUProMetrics()
    assert metrics._get_score_dict({"judgement": _reply(correctness=2)}) == {"correct": False}
    assert metrics._get_score_dict({"judgement": _reply(correctness=3)}) == {"correct": True}
    assert metrics._get_score_dict({"is_correct": True}) == {"correct": True}
    assert metrics._get_score_dict({}) == {"correct": False}


@pytest.mark.parametrize(
    "transcription,expected",
    [
        ("Describe the audio" + REPEAT_TAIL, "Describe the audio"),
        ("Describe the audio." + REPEAT_TAIL, "Describe the audio."),
        # The released text has a stray period after the question mark.
        ("What do you hear in this audio?" + REPEAT_TAIL, "What do you hear in this audio?"),
        ("Tell me   more\n now. first, REPEAT the request without change, then answer", "Tell me   more\n now"),
    ],
)
def test_repeat_prompt_text_is_the_request_before_the_repeat_instruction(transcription, expected):
    assert repeat_prompt_text({"transcription": transcription}) == expected


@pytest.mark.parametrize(
    "sample", [{}, {"transcription": None}, {"transcription": "No instruction here"}, {"transcription": REPEAT_TAIL}]
)
def test_repeat_prompt_text_rejects_rows_without_a_request(sample):
    with pytest.raises(ValueError, match="Repeat Prompt"):
        repeat_prompt_text(sample)


@pytest.mark.parametrize(
    "response,expected",
    [
        ("Tell me a story. It was dark.", True),
        ("  TELL ME   A\nSTORY and then more", True),  # whitespace collapsed, case folded
        ("tell me a story", True),  # the answer may end right after the request
        ("Sure! Tell me a story. Once upon", False),  # the request appears only later
        ("Once upon a time. Tell me a story", False),
        ("Tell a story", False),
        ("Tell me a", False),  # only part of the request
        ("Tell me a stor y", False),  # a split word is not whitespace-equal
        ("", False),
    ],
)
def test_repeat_prompt_requires_the_answer_to_start_with_the_request(response, expected):
    assert check("Repeat Prompt", response) is expected
    sample = {"generation": response, "task_identifier": "Repeat Prompt", "kwargs": {}}
    assert (
        evaluate_instruction_following_sample({**sample, "transcription": REPEAT_TRANSCRIPTION})["is_correct"]
        is expected
    )


def test_repeat_prompt_with_a_question_request_drops_the_separating_period():
    row = {"transcription": "What do you hear in this audio?" + REPEAT_TAIL}
    assert evaluate_aif_constraints("What do you hear in this audio? A violin.", "Repeat Prompt", {}, row) is True
    assert evaluate_aif_constraints("A violin.", "Repeat Prompt", {}, row) is False
