# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit, grader-perturbation, and adversarial linear-time tests for ``verification.py``."""

import json
import time
from types import SimpleNamespace

import pytest

from resources_servers.codiesp.task_data import normalize_icd10_code, normalized_gold_codes
from resources_servers.codiesp.verification import (
    EMPTY_ANSWER,
    KEY_METRICS,
    aggregate_metrics,
    answer_text,
    content_part_text,
    key_metrics,
    last_assistant_text,
    micro_scores,
    parse_codes,
    score_codes,
    set_overlap,
    strip_markdown,
)


def _response(output):
    return SimpleNamespace(output=output)


def _message(content, role="assistant", msg_type="message"):
    return SimpleNamespace(type=msg_type, role=role, content=content)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("e11.9", "E11.9"),
        ("E119", "E11.9"),
        ("  s2249xa  ", "S22.49XA"),
        ("R69", "R69"),
        ("r69.", "R69"),
        ("E11.9.", "E11.9"),
        ("I10", "I10"),
        ("Z87.891", "Z87.891"),
        ("z87891", "Z87.891"),
        ("", None),
        ("   ", None),
        ("E1", None),
        ("123.45", None),
        ("E11..9", None),
        ("E11.99999", None),
        ("not_a_code", None),
        ("E11.9 - Type 2 diabetes", None),
        (123, None),
    ],
)
def test_normalize_icd10_code_canonicalizes_and_rejects_malformed(raw, expected):
    assert normalize_icd10_code(raw) == expected


def test_normalized_gold_codes_deduplicates_and_rejects_bad_entries():
    assert normalized_gold_codes(["e119", "E11.9", "i10"]) == ["E11.9", "I10"]
    with pytest.raises(ValueError, match="non-empty string"):
        normalized_gold_codes([""])
    with pytest.raises(ValueError, match="valid ICD-10"):
        normalized_gold_codes(["NOTACODE"])


def test_answer_extraction_handles_content_parts_and_reasoning_tags():
    assert content_part_text({"type": "output_text", "text": "hi"}) == "hi"
    assert content_part_text({"type": "input_text", "text": "in"}) == "in"
    assert content_part_text({"type": "refusal", "refusal": "no"}) == "no"
    assert content_part_text({"type": "reasoning", "text": "secret"}) == ""
    assert content_part_text(SimpleNamespace(type="output_text", text="obj", refusal=None)) == "obj"

    resp = _response(
        [
            _message("ignored user", role="user"),
            _message("first assistant"),
            _message([{"type": "reasoning", "text": "E11.9"}, {"type": "output_text", "text": '{"codes": ["I10"]}'}]),
        ]
    )
    assert last_assistant_text(resp) == '{"codes": ["I10"]}'
    assert last_assistant_text(_response([_message("only user", role="user")])) == ""

    think_resp = _response([_message('<think>E11.9</think>{"codes": ["I10"]}')])
    assert answer_text(think_resp) == '{"codes": ["I10"]}'

    thinking_resp = _response([_message('<thinking>E11.9</thinking>{"codes": ["I10"]}')])
    assert answer_text(thinking_resp) == '{"codes": ["I10"]}'

    orphan_close = _response([_message('E11.9</think>{"codes": ["I10"]}')])
    assert answer_text(orphan_close) == '{"codes": ["I10"]}'

    unclosed_open = _response([_message('{"codes": ["I10"]}<think>cutoff')])
    assert answer_text(unclosed_open) == '{"codes": ["I10"]}'

    only_unclosed = _response([_message("<think>cutoff before answer")])
    assert answer_text(only_unclosed) == ""


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('```json\n{"codes": ["I10"]}\n```', '{"codes": ["I10"]}'),
        ('```json {"codes": ["I10"]}```', '{"codes": ["I10"]}'),
        ('```\n{"codes": ["I10"]}\n```', '{"codes": ["I10"]}'),
        ('{"codes": ["I10"]}', '{"codes": ["I10"]}'),
    ],
)
def test_strip_markdown_preserves_opening_line_json(raw, expected):
    assert strip_markdown(raw) == expected


@pytest.mark.parametrize(
    "payload",
    [
        '{"codes": [], "notes": "E11.9, I10"}',
        '{"codes": null, "notes": "E11.9, I10"}',
        '{"codes": "", "notes": "E11.9, I10"}',
        '{"codes": ["", "   ", "\\n", null], "notes": "E11.9, I10"}',
        '{"codes": {}, "notes": "E11.9, I10"}',
        '```json {"codes": [], "notes": "E11.9, I10"}```',
        'Here is my result: {"codes": [], "notes": "E11.9, I10"}',
        '{"codes": [], "notes": "E11.9, I10"} See {section 2}.',
    ],
)
def test_sentinel_blocks_leakage_from_unrelated_json_keys(payload):
    parsed = parse_codes(payload)
    assert parsed.is_empty is True
    assert parsed.predicted_codes == []
    assert parsed.invalid_code_count == 0
    scores = score_codes(parsed, ["E11.9", "I10"])
    assert scores["reward"] == 0.0
    assert scores["tp"] == 0 and scores["fp"] == 0 and scores["fn"] == 2


@pytest.mark.parametrize(
    "payload, expected_invalid_count",
    [
        ('{"codes": false, "notes": "E11.9"}', 1),
        ('{"codes": 0, "notes": "E11.9"}', 1),
        ('{"codes": [true, false, 123, null], "notes": "E11.9"}', 3),
        ('{"codes": {"a": "E11.9"}, "notes": "I10"}', 1),
    ],
)
def test_sentinel_blocks_leakage_for_non_string_explicit_codes(payload, expected_invalid_count):
    parsed = parse_codes(payload)
    assert parsed.is_empty is False
    assert parsed.predicted_codes == []
    assert parsed.invalid_code_count == expected_invalid_count
    scores = score_codes(parsed, ["E11.9", "I10"])
    assert scores["reward"] == 0.0
    assert scores["tp"] == 0 and scores["fp"] == expected_invalid_count


def test_trailing_prose_with_braces_keeps_json_codes_isolated():
    parsed = parse_codes('{"codes": ["I10"]} Note: ruled out {E11.9}.')
    assert parsed.predicted_codes == ["I10"]
    assert parsed.invalid_code_count == 0


def test_missing_codes_key_and_plain_text_fall_back_cleanly():
    missing_key = parse_codes('{"diagnoses": ["e119", "I10"]}')
    assert missing_key.is_empty is False
    assert missing_key.predicted_codes == ["E11.9", "I10"]

    final_answer = parse_codes("Reasoning mentioned J18.9.\nFinal Answer: [E11.9, I10]")
    assert final_answer.is_empty is False
    assert final_answer.predicted_codes == ["E11.9", "I10"]

    lowercase_7char = parse_codes("Final Answer: s22.49xa, t36.0x1a, z3a.20, r69.")
    assert lowercase_7char.predicted_codes == ["R69", "S22.49XA", "T36.0X1A", "Z3A.20"]

    overlong_not_truncated = parse_codes("Final Answer: E11.99999, E11.9.1, I10.")
    assert overlong_not_truncated.predicted_codes == ["I10"]

    cutoff_after_marker = parse_codes("Reasoning mentioned E11.9.\nFinal Answer:   ")
    assert cutoff_after_marker.is_empty is True
    assert cutoff_after_marker.predicted_codes == []

    plain_prose_no_codes = parse_codes("The patient is completely healthy with no diagnoses.")
    assert plain_prose_no_codes.is_empty is False
    assert plain_prose_no_codes.predicted_codes == []

    csv_string_codes = parse_codes('{"codes": "e119, I10; R69"}')
    assert csv_string_codes.predicted_codes == ["E11.9", "I10", "R69"]

    scalar_invalid = parse_codes('{"codes": 42}')
    assert scalar_invalid.is_empty is False
    assert scalar_invalid.invalid_code_count == 1


def test_perturbation_swapped_codes_duplicates_and_invalid_strings():
    gold = ["E11.9", "I10", "J18.9", "R69"]

    # Exact match across case/dot variants
    exact = score_codes(parse_codes('{"codes": ["e119", "I10", "j18.9", "r69."]}'), gold)
    assert exact["reward"] == pytest.approx(1.0)
    assert exact["exact_match"] is True
    assert exact["tp"] == 4 and exact["fp"] == 0 and exact["fn"] == 0
    assert exact["category_f1"] == pytest.approx(1.0)

    # Swapped / wrong codes drop reward strictly
    swapped = score_codes(parse_codes('{"codes": ["E11.65", "I11.9", "Q99.9", "P96.9"]}'), gold)
    assert swapped["reward"] == pytest.approx(0.0)
    assert swapped["exact_match"] is False
    assert swapped["tp"] == 0 and swapped["fp"] == 4 and swapped["fn"] == 4
    # Same 3-char categories (E11, I11 != I10 -> only E11 matches of 4 pred / 4 gold -> category F1 = 0.25)
    assert swapped["category_tp"] == 1
    assert swapped["category_f1"] == pytest.approx(0.25)

    # Category F1 deduplicates multiple predictions sharing the same 3-character ICD-10 category
    same_cat = score_codes(parse_codes('{"codes": ["E11.9", "E11.65"]}'), ["E11.9", "I10"])
    assert same_cat["tp"] == 1 and same_cat["fp"] == 1 and same_cat["fn"] == 1
    assert same_cat["category_tp"] == 1 and same_cat["category_fp"] == 0 and same_cat["category_fn"] == 1
    assert same_cat["category_f1"] == pytest.approx(2.0 / 3.0)

    # Duplicate predicted codes do NOT inflate TP or F1
    duped = score_codes(parse_codes('{"codes": ["E11.9", "e119", "E11.9", "E11.9", "I10"]}'), gold)
    assert duped["duplicate_code_count"] == 3
    assert duped["tp"] == 2 and duped["fp"] == 0 and duped["fn"] == 2
    assert duped["precision"] == pytest.approx(1.0)
    assert duped["recall"] == pytest.approx(0.5)
    assert duped["reward"] == pytest.approx(2.0 / 3.0)

    # Invalid/malformed strings counted as FP and never crash
    malformed = score_codes(parse_codes('{"codes": ["E11.9", "not_a_code", "123.45", 999, {"bad": 1}]}'), ["E11.9"])
    assert malformed["tp"] == 1
    assert malformed["invalid_code_count"] == 4
    assert malformed["fp"] == 4
    assert malformed["fn"] == 0
    assert malformed["predicted_count"] == 5
    assert malformed["precision"] == pytest.approx(0.2)
    assert malformed["recall"] == pytest.approx(1.0)
    assert malformed["reward"] == pytest.approx(2.0 / 6.0)
    assert malformed["exact_match"] is False


def test_partial_overlap_and_micro_f1_weighting_across_unequal_cases():
    # Case 1: 1 gold code, 1 TP, 0 FP, 0 FN -> row F1 = 1.0
    r1 = score_codes(parse_codes('{"codes": ["I10"]}'), ["I10"]) | {"failure_kind": None, "mask_sample": False}
    # Case 2: 9 gold codes, 1 TP, 1 FP, 8 FN -> row F1 = 2 / (2 + 1 + 8) = 2/11
    gold_9 = ["E11.9", "J18.9", "R69", "R05", "N18.3", "E78.5", "I50.22", "K21.9", "D50.9"]
    r2 = score_codes(parse_codes('{"codes": ["E11.9", "Q99.9"]}'), gold_9) | {
        "failure_kind": None,
        "mask_sample": False,
    }
    # Case 3: masked row must be excluded from micro counts and empty rate
    r3 = {"tp": 100, "fp": 0, "fn": 0, "category_tp": 100, "category_fp": 0, "category_fn": 0, "mask_sample": True}

    assert r1["f1"] == pytest.approx(1.0)
    assert r2["f1"] == pytest.approx(2.0 / 11.0)

    # Summed unmasked counts: tp=2, fp=1, fn=8 -> micro_p=2/3, micro_r=2/10=0.2, micro_f1=4/13
    agg = aggregate_metrics([[r1], [r2], [r3]])
    assert agg["micro_precision"] == pytest.approx(2.0 / 3.0)
    assert agg["micro_recall"] == pytest.approx(0.2)
    assert agg["micro_f1"] == pytest.approx(4.0 / 13.0)
    # Macro F1 would be (1.0 + 2/11)/2 = 0.5909, very different from micro F1 = 0.3077
    assert agg["micro_f1"] < 0.35
    assert agg["empty_answer_rate"] == pytest.approx(0.0)

    assert aggregate_metrics([[{"mask_sample": True}]]) == {}
    assert set_overlap(set(), set()) == (1.0, 1.0, 1.0, 0, 0, 0)
    assert micro_scores(0, 0, 0) == (1.0, 1.0, 1.0)

    selected = key_metrics({k: 0.5 for k in KEY_METRICS} | {"extra": 99.0})
    assert set(selected) == set(KEY_METRICS)
    assert "extra" not in selected


def test_empty_answer_rate_and_unpaired_surrogate_encoding():
    r_ok = score_codes(parse_codes('{"codes": ["I10"]}'), ["I10"]) | {"failure_kind": None, "mask_sample": False}
    r_empty = score_codes(parse_codes(""), ["I10"]) | {"failure_kind": EMPTY_ANSWER, "mask_sample": False}
    agg = aggregate_metrics([[r_ok], [r_empty]])
    assert agg["empty_answer_rate"] == pytest.approx(0.5)

    # Unpaired surrogate in invalid code string stays UTF-8 serializable
    surrogate = parse_codes('{"codes": ["bad\\ud800code"]}')
    encoded = json.dumps(surrogate.invalid_codes)
    assert isinstance(encoded, str)


def test_nested_think_blocks_deep_json_and_fallback_duplicates():
    # Nested <think> inside <think>...</think> skips inner match cleanly
    nested = _response([_message('<think>outer <think>inner</think>{"codes": ["I10"]}')])
    assert answer_text(nested) == '{"codes": ["I10"]}'

    # Deeply nested JSON triggers RecursionError cleanly and falls back without crashing
    deep = "{" * 1200 + "}" * 1200
    assert parse_codes(deep).predicted_codes == []
    assert parse_codes("prefix " + deep + " E11.9").predicted_codes == ["E11.9"]

    # Duplicate code in fallback plain text increments duplicate_code_count without inflating TP
    dup_fallback = parse_codes("Final Answer: [E11.9, e119, I10]")
    assert dup_fallback.predicted_codes == ["E11.9", "I10"]
    assert dup_fallback.duplicate_code_count == 1


@pytest.mark.parametrize(
    "adversarial_text",
    [
        "<think>" * 32_000,
        "</think>" * 32_000,
        "<thinking>" * 32_000,
        "{" * 32_000,
        "{" * 16_000 + "}" * 16_000,
        "`" * 32_000,
        ".,;:!?" * 6_000,
        " " * 32_000,
        "Final Answer" + " " * 32_000 + "E11.9",
        "Final Answer: " * 5_000,
        "E11.9, " * 5_000,
        "E11." + "9" * 50_000,
        "\x00" * 50_000,
        "\ud800" * 10_000,
        '{"codes": ["E11.9"], "huge": ' + "9" * 5_000 + "}",
        "prefix " + '{"codes": ["E11.9"], "huge": ' + "9" * 5_000 + "} suffix",
        "[" * 5_000 + "]" * 5_000,
    ],
)
def test_adversarial_inputs_complete_in_under_50ms(adversarial_text):
    resp = _response([_message(adversarial_text)])
    start = time.perf_counter()
    cleaned = answer_text(resp)
    parsed = parse_codes(cleaned)
    scores = score_codes(parsed, ["E11.9", "I10"])
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 50.0, f"Adversarial input took {elapsed_ms:.1f} ms (>= 50 ms)"
    assert 0.0 <= scores["reward"] <= 1.0
