# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standard and preference-aware corpus WER for public Preference-ASR."""

import importlib
from pathlib import Path

import pytest


pytest.importorskip("whisper_normalizer")

from resources_servers.audio_eval.profiles import load_profiles
from resources_servers.audio_eval.score import evaluator_settings, resolve


ROOT = Path(__file__).resolve().parents[3]
scorer = importlib.import_module("resources_servers.audio_eval._scoring.dataset.preference-asr-public.scorer")


def sample(category, sub_category, reference, generation, direction="keep", variant="default"):
    return {
        "preference_type": category,
        "sub_category": sub_category,
        "direction": direction,
        "preference_source_dataset": "ami",
        "preference_prompt_variant": variant,
        "expected_answer": reference,
        "generation": generation,
    }


def test_word_error_counts_split_substitutions_insertions_and_deletions():
    counts = scorer.word_error_counts("a b c d".split(), "a x c d e".split())
    assert counts == {"errors": 2, "substitutions": 1, "insertions": 1, "deletions": 0, "ref_words": 4}
    assert scorer.word_error_counts(["a", "b"], ["b"])["deletions"] == 1


@pytest.mark.parametrize(
    "category,sub_category,reference,generation,direction",
    [
        ("case", ["proper_punctuated_capitalized_format"], "Hello.", "hello", "keep"),
        ("normalization", ["numbers"], "twenty two", "22", "keep"),
        ("disfluencies", [], "um hello", "hello", "keep"),
    ],
)
def test_preference_normalizer_keeps_a_distinction_the_standard_normalizer_erases(
    category, sub_category, reference, generation, direction
):
    result = scorer.evaluate_preference_sample(sample(category, sub_category, reference, generation, direction))
    assert result["standard_errors"] == 0
    assert result["preference_errors"] > 0
    exact = scorer.evaluate_preference_sample(sample(category, sub_category, reference, reference, direction))
    assert exact["preference_errors"] == 0 and exact["is_correct"]


def test_case_category_scores_the_requested_case_not_just_the_words():
    lower = sample("case", ["lower_case"], "hello world", "Hello world")
    assert scorer.evaluate_preference_sample(lower)["preference_errors"] == 1
    assert scorer.evaluate_preference_sample(lower)["standard_errors"] == 0
    upper = sample("case", ["upper_case"], "HELLO WORLD", "hello world")
    assert scorer.evaluate_preference_sample(upper)["preference_errors"] == 2
    assert scorer.evaluate_preference_sample(sample("case", ["upper_case"], "HELLO WORLD", "HELLO WORLD"))[
        "is_correct"
    ]


def test_an_absent_response_is_missing_and_an_empty_answer_is_not():
    absent = scorer.evaluate_preference_sample(sample("standard", [], "hello world", None))
    assert absent["missing_prediction"] and not absent["empty_prediction"] and absent["standard_deletions"] == 2
    empty = scorer.evaluate_preference_sample(sample("standard", [], "hello world", ""))
    assert empty["empty_prediction"] and not empty["missing_prediction"] and empty["standard_deletions"] == 2


# The released filler-removal rows (the manifest has five): the reference is empty, so the right answer is empty.
def filler_row(generation, reference=""):
    return sample("disfluencies", ["filler_words"], reference, generation, direction="remove", variant="instructed")


def test_a_correct_empty_answer_to_an_empty_reference_is_correct_present_and_scored_without_error():
    result = scorer.evaluate_preference_sample(filler_row(""))
    assert result["is_correct"] and result["preference_errors"] == 0 and result["preference_ref_words"] == 0
    assert result["empty_prediction"] and not result["missing_prediction"]
    metrics = scorer.PreferenceASRMetrics()
    metrics.update([{**filler_row(""), **result}])
    values = metrics.get_metrics()["pass@1"]
    assert values["coverage"] == 100.0 and values["missing_predictions"] == 0 and values["empty_predictions"] == 1
    assert values["scored_entries"] == 1 and values["entries_disfluencies"] == 1
    assert values["preference_ref_words"] == 0 and values["preference_errors"] == 0
    for key in ("standard_wer", "preference_wer", "preference_wer_disfluencies", "preference_wer_ami"):
        assert key not in values


def test_a_nonempty_answer_to_an_empty_reference_is_counted_as_insertions():
    result = scorer.evaluate_preference_sample(filler_row("hello there"))
    assert not result["is_correct"] and result["preference_insertions"] == 2 and result["preference_ref_words"] == 0


def test_an_empty_reference_group_does_not_abort_the_report_and_mixed_groups_still_aggregate():
    metrics = scorer.PreferenceASRMetrics()
    rows = [
        filler_row(""),
        filler_row("hello there"),
        sample("disfluencies", ["filler_words"], "good morning all", "good morning", "remove", "instructed"),
        sample("entities", [], "", "", "keep", "instructed"),
    ]
    rows[3]["preference_source_dataset"] = "voxpopuli"
    for row in rows:
        metrics.update([{**row, **scorer.evaluate_preference_sample(row)}])
    values = metrics.get_metrics()["pass@1"]
    # Mixed disfluencies group: 2 insertions + 1 deletion over 3 reference words.
    assert values["preference_wer_disfluencies"] == pytest.approx(100.0, abs=0.01)
    assert values["entries_disfluencies"] == 3 and values["entries_entities"] == 1
    # The entities group and the voxpopuli corpus have only an empty reference: no WER, counts kept.
    assert "preference_wer_entities" not in values and "preference_wer_voxpopuli" not in values
    assert values["preference_wer_ami"] == pytest.approx(100.0, abs=0.01)
    assert values["preference_ref_words"] == 3 and values["preference_insertions"] == 2
    assert values["preference_wer"] == pytest.approx(100.0, abs=0.01)


def test_the_metrics_return_exactly_the_documented_keys():
    metrics = scorer.PreferenceASRMetrics()
    for row in (sample("standard", [], "hello world", "hello world"), sample("case", ["lower_case"], "a b", "a b")):
        metrics.update([{**row, **scorer.evaluate_preference_sample(row)}])
    out = metrics.get_metrics()
    assert set(out) == {"pass@1"}
    counts = ("errors", "substitutions", "insertions", "deletions", "ref_words")
    expected = {
        "prompt_variant",
        "coverage",
        "missing_predictions",
        "empty_predictions",
        "scored_entries",
        "num_entries",
    }
    for metric in ("standard", "preference"):
        expected |= {f"{metric}_wer", f"{metric}_wer_standard", f"{metric}_wer_case", f"{metric}_wer_ami"}
        expected |= {f"{metric}_{count}" for count in counts}
    expected |= {"entries_standard", "entries_case"}
    assert set(out["pass@1"]) == expected
    assert "no_answer" not in out["pass@1"]


def test_unsupported_rows_are_rejected():
    with pytest.raises(ValueError, match="category"):
        scorer.evaluate_preference_sample(sample("other", [], "a", "a"))
    with pytest.raises(ValueError, match="prompt variant"):
        scorer.evaluate_preference_sample(sample("standard", [], "a", "a", variant="other"))
    with pytest.raises(ValueError, match="target_case"):
        scorer.evaluate_preference_sample(sample("case", ["lower_case", "upper_case"], "a", "a"))


def test_corpus_wer_is_micro_averaged_per_type_and_prompt_variant():
    metrics = scorer.PreferenceASRMetrics()
    for row in [
        sample("standard", [], "hello world", "hello world"),
        sample("standard", [], "good morning all", "good"),
    ]:
        metrics.update([{**row, **scorer.evaluate_preference_sample(row)}])
    result = metrics.get_metrics()["pass@1"]
    assert result["standard_wer"] == pytest.approx(100 * 2 / 5, abs=0.01)
    assert result["standard_wer_standard"] == result["standard_wer"]
    assert result["standard_ref_words"] == 5 and result["scored_entries"] == 2
    assert result["prompt_variant"] == "default"

    other = sample("standard", [], "a", "a", variant="instructed")
    with pytest.raises(ValueError, match="summarized separately"):
        metrics.update([{**other, **scorer.evaluate_preference_sample(other)}])


def test_profiles_use_the_public_scorer():
    profiles = load_profiles(ROOT / "benchmarks/preference_asr/profiles.json")["profiles"]
    assert set(profiles) == {"preference-asr-public.default", "preference-asr-public.instructed"}
    for contract in profiles.values():
        evaluator, settings = evaluator_settings(contract)
        assert evaluator == "nemo_skills.dataset.preference-asr-public.scorer::PreferenceASREvaluator"
        assert settings == {}  # the original model output is scored: no generation-loop cleanup
        assert resolve("evaluators", evaluator).__name__ == "PreferenceASREvaluator"
        assert resolve("metrics", contract["skills"]["METRICS_TYPE"]) is scorer.PreferenceASRMetrics
    with pytest.raises(KeyError):
        resolve("metrics", "nemo_skills.dataset.preference-asr.scorer::PreferenceASRMetrics")


def test_repetitions_in_the_original_output_are_scored_as_insertions():
    from resources_servers.audio_eval.score import score_rows

    contract = load_profiles(ROOT / "benchmarks/preference_asr/profiles.json")["profiles"][
        "preference-asr-public.default"
    ]
    row = sample("standard", [], "profit rose", "profit " * 20 + "rose")
    scored, metrics = score_rows([row | {"id": "r"}], profile="preference-asr-public.default", contract=contract)
    assert scored[0]["standard_insertions"] == 19 and scored[0]["preference_insertions"] == 19
    assert "generation_raw" not in scored[0]
