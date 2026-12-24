# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AudioBench scoring: the normalization modes, the Spoken-MQA answer protocol and its metrics."""

import asyncio

import pytest


pytest.importorskip("jiwer")
pytest.importorskip("whisper_normalizer")

from resources_servers.audio_eval._scoring.evaluation.evaluator import audio as A
from resources_servers.audio_eval._scoring.evaluation.evaluator import audiobench as AB
from resources_servers.audio_eval._scoring.evaluation.evaluator.audiobench import AudioBenchEvaluator
from resources_servers.audio_eval._scoring.evaluation.metrics.audiobench_metrics import (
    AudioBenchMetrics,
    parse_judge_rating,
)
from resources_servers.audio_eval.score import resolve


def run_row(row, **settings):
    return asyncio.run(AudioBenchEvaluator(settings).eval_single(row))


def metrics_of(rows_per_example, **kwargs):
    metrics = AudioBenchMetrics(**kwargs)
    for rows in rows_per_example:
        metrics.update(rows)
    return metrics.get_metrics()


def test_audiobench_scorers_are_found_by_name():
    assert resolve("evaluators", "audiobench") is AudioBenchEvaluator
    assert resolve("metrics", "audiobench") is AudioBenchMetrics


def test_the_audiobench_modes_are_registered_with_the_audio_evaluator():
    assert {"audiobench", "audiobench_earnings"} <= set(A.valid_normalization_modes())
    cfg = A.AudioEvaluatorConfig(normalization_mode="audiobench")
    assert A.resolve_asr_normalization_mode(cfg) == "audiobench"
    cfg = A.AudioEvaluatorConfig(normalization_mode="audiobench", apply_normalization=False)
    assert A.resolve_asr_normalization_mode(cfg) == "none"


def test_preprocess_asr_text_audiobench_modes():
    # The ``audiobench`` mode spells numerals out, expands contractions and drops fillers/brackets.
    out = A.preprocess_asr_text("Um, I'm 1 of [noise] them", mode="audiobench")
    assert out == "i am one of them"
    assert "two" in A.preprocess_asr_text("2 cats", mode="audiobench").split()
    out_e = A.preprocess_asr_text("I kinda cause 2 problems", mode="audiobench_earnings")
    assert "kinda" in out_e and "cause" in out_e
    # The ``audiobench`` mode applies the slang expansion; the Earnings mode must not.
    out_h = A.preprocess_asr_text("I kinda cause 2 problems", mode="audiobench")
    assert "kind of" in out_h


def test_audiobench_helpers():
    assert AB._normalize_digits_to_words("1 and 20 and 100") == "one and twenty and 100"
    assert AB._expand_contractions("he's here and i'm there, don't") == "he is here and i am there, do not"
    assert AB._remove_non_speech_elements("uh yes um no") == " yes  no"


def test_spoken_mqa_canonical_number():
    assert AB._spoken_mqa_canonical_number("3.0") == "3"
    assert AB._spoken_mqa_canonical_number("3.5") == "3.5"
    assert AB._spoken_mqa_canonical_number("1/4") == "0.25"
    assert AB._spoken_mqa_canonical_number("4/2") == "2"
    assert AB._spoken_mqa_canonical_number("1/0") == "1/0"
    assert AB._spoken_mqa_canonical_number("abc") == "abc"
    assert AB._spoken_mqa_canonical_number(None) == "None"


def test_clean_spoken_mqa_prediction():
    assert AB.clean_spoken_mqa_prediction("The answer is: 1,234.") == "1234"
    assert AB.clean_spoken_mqa_prediction("so 3 then 4 then 5") == "5"  # no trigger: last numeral
    assert AB.clean_spoken_mqa_prediction("The answer is 7 or 8") == "7"  # trigger: first numeral after it
    assert AB.clean_spoken_mqa_prediction("#### 12.0") == "12"
    assert AB.clean_spoken_mqa_prediction("so #### 12 and later 15") == "12"  # the marker, not the last numeral
    assert AB.clean_spoken_mqa_prediction("no numbers here") == ""
    assert AB.clean_spoken_mqa_prediction("The answer is 1/2") == "0.5"
    repeated = "The answer is 4\n\nExample: The answer is 9"
    assert AB.clean_spoken_mqa_prediction(repeated) == "4"
    assert AB.clean_spoken_mqa_prediction(None) == ""


def test_spoken_mqa_reference_list_protocols():
    assert AB._spoken_mqa_reference_list("5", "arithmetic") == ["5"]
    assert AB._spoken_mqa_reference_list({"text": ["a", "b"]}, "arithmetic") == ["a", "b"]
    assert AB._spoken_mqa_reference_list("work #### 1,200", "reasoning") == ["1200"]
    assert AB._spoken_mqa_reference_list(["7", "8.0"], "reasoning") == ["7", "8"]
    assert AB._spoken_mqa_reference_list([], "arithmetic") == ["empty"]
    with pytest.raises(ValueError, match="Unknown Spoken-MQA protocol"):
        AB._spoken_mqa_reference_list("1", "bogus")


def test_spoken_mqa_answers_match():
    assert AB._spoken_mqa_answers_match("12", "12") is True
    assert AB._spoken_mqa_answers_match("12", "13") is False
    assert AB._spoken_mqa_answers_match("\\text{12}", "12") is True
    assert AB._spoken_mqa_answers_match("12", "\\text{12}") is True
    assert AB._spoken_mqa_answers_match("the (b) one", "(B)") is True
    assert AB._spoken_mqa_answers_match("(c)", "(b)") is False


def test_evaluate_spoken_mqa_rows():
    ok = AB.evaluate_spoken_mqa("42", "The answer is 42.", "arithmetic")
    assert ok["is_correct"] is True
    assert ok["spoken_mqa_prediction"] == "42" == ok["predicted_answer"]
    assert ok["spoken_mqa_references"] == ["42"]
    assert ok["spoken_mqa_parse_failure"] is False
    assert ok["requires_judge"] is False
    fail = AB.evaluate_spoken_mqa("42", "no idea", "arithmetic")
    assert fail["is_correct"] is False
    assert fail["spoken_mqa_prediction"] == "empty" and fail["spoken_mqa_parse_failure"] is True
    # An empty reference degrades to the "empty" sentinel, which a parse failure matches (upstream quirk).
    assert AB.evaluate_spoken_mqa("", "nothing", "arithmetic")["is_correct"] is True
    assert AB.evaluate_spoken_mqa(["   "], "7", "arithmetic")["spoken_mqa_references"] == ["empty"]
    reasoning = AB.evaluate_spoken_mqa("steps #### 1,200", "The answer is: 1200", "reasoning")
    assert reasoning["is_correct"] is True


def test_eval_single_math_qa_row():
    res = run_row({"task_type": "MathQA", "generation": "The answer is: 12", "expected_answer": "12"})
    assert res["is_correct"] is True and res["spoken_mqa_prediction"] == "12"
    res = run_row(
        {
            "task_type": "MathQA",
            "generation": "so #### 7",
            "expected_answer": "reasoning ... #### 8",
            "spoken_mqa_protocol": "reasoning",
        }
    )
    assert res["is_correct"] is False and res["spoken_mqa_references"] == ["8"]


def test_audiobench_earnings_normalizer_rejects_unexpected_whisper_normalizer(monkeypatch):
    import whisper_normalizer.english as english

    class Drifted:
        replacers = {r"\bkinda\b": "kind-of-different"}

    monkeypatch.setattr(english, "EnglishTextNormalizer", Drifted)
    AB._get_audiobench_earnings_english_normalizer.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="no longer matches the pinned 0.1.12 compatibility contract"):
            AB._get_audiobench_earnings_english_normalizer()
    finally:
        AB._get_audiobench_earnings_english_normalizer.cache_clear()


def test_spoken_mqa_accuracy_alias_and_parse_failure_rate():
    rows = [
        {"task_type": "MathQA", "is_correct": True, "spoken_mqa_parse_failure": False, "generation": "1"},
        {"task_type": "MathQA", "is_correct": False, "spoken_mqa_parse_failure": True, "generation": "?"},
        {"task_type": "MathQA", "is_correct": True, "generation": "3"},  # no diagnostic field: not counted
        {"task_type": "MathQA", "is_correct": False, "spoken_mqa_parse_failure": False, "generation": "4"},
    ]
    out = metrics_of([[r] for r in rows])["pass@1"]
    assert out["accuracy"] == 50.0 and out["success_rate"] == 50.0
    assert out["no_numeric_answer_rate"] == round(100 * 1 / 3, 2)


# ---- normalization chosen by test set (Han characters, Thai, Vietnamese) ----


def test_per_language_normalization_modes_are_registered():
    assert {"audiobench_zh", "audiobench_thai", "audiobench_vi"} <= set(A.valid_normalization_modes())


# A 13-character Chinese reference, as in the AudioBench AISHELL-1 test set.
ZH_REFERENCE = "今天天气很好我们去公园散步"


def test_chinese_wer_counts_characters_not_the_whole_sentence():
    assert len(ZH_REFERENCE) == 13
    hypothesis = ZH_REFERENCE.replace("好", "坏")
    res = run_row(
        {"task_type": "ASR", "generation": hypothesis, "expected_answer": ZH_REFERENCE},
        normalization_mode="audiobench_zh",
    )
    assert (res["wer_errors"], res["wer_ref_words"], res["wer_substitutions"]) == (1, 13, 1)
    assert res["wer"] == pytest.approx(1 / 13)
    # The English mode scores the same pair as one wrong word: 100 percent.
    whole = run_row(
        {"task_type": "ASR", "generation": hypothesis, "expected_answer": ZH_REFERENCE},
        normalization_mode="audiobench",
    )
    assert (whole["wer_errors"], whole["wer_ref_words"]) == (1, 1)


def test_han_separation_keeps_latin_words_whole_and_normalizes_like_audiobench():
    # Code-switched text: every Han character is a word, English words stay words, punctuation and case go.
    text = "我用 Python, 写了程序"
    assert A.preprocess_asr_text(text, mode="audiobench_zh").split() == ["我", "用", "python", *"写了程序"]
    assert AB._separate_han_characters("ab中文cd") == "ab中 文cd"


def test_thai_is_segmented_into_words_with_the_newmm_tokenizer():
    pytest.importorskip("pythainlp")
    from pythainlp.tokenize import word_tokenize

    reference = "ฉันกินข้าวที่บ้านเมื่อวานนี้"
    tokens = word_tokenize(reference, engine="newmm")
    assert len(tokens) > 3, "a Thai sentence has no spaces: only the tokenizer finds its words"
    assert A.preprocess_asr_text(reference, mode="audiobench_thai") == " ".join(tokens)
    hypothesis = reference.replace("ข้าว", "ขนม")
    res = run_row(
        {"task_type": "ASR", "generation": hypothesis, "expected_answer": reference},
        normalization_mode="audiobench_thai",
    )
    assert res["wer_ref_words"] == len(tokens) and res["wer_errors"] >= 1
    assert res["wer"] < 1.0, "a one-word substitution is not a 100 percent error rate"
    # The unsegmented text would be one word.
    whole = run_row(
        {"task_type": "ASR", "generation": hypothesis, "expected_answer": reference},
        normalization_mode="audiobench",
    )
    assert whole["wer_ref_words"] == 1


def test_thai_normalization_is_the_tokenizer_output_without_other_normalization(monkeypatch):
    import sys
    import types

    seen = []
    module = types.ModuleType("pythainlp.tokenize")
    module.word_tokenize = lambda text, engine: seen.append((text, engine)) or [text[:2], " ", text[2:]]
    monkeypatch.setitem(sys.modules, "pythainlp", types.ModuleType("pythainlp"))
    monkeypatch.setitem(sys.modules, "pythainlp.tokenize", module)
    assert A.preprocess_asr_text("ABCD, 1", mode="audiobench_thai") == "AB CD, 1"
    assert seen == [("ABCD, 1", "newmm")]


def test_vietnamese_normalization_lowercases_and_drops_punctuation_only():
    assert A.preprocess_asr_text("Xin chào, Việt Nam! 2024", mode="audiobench_vi") == "xin chào việt nam 2024"


# ---- BLEU: the flores101 tokenizer for every CoVoST 2 direction ----


def test_translation_uses_the_flores101_tokenizer_for_every_target_language(monkeypatch):
    sacrebleu = pytest.importorskip("sacrebleu")
    seen = []
    real = sacrebleu.sentence_bleu

    def spy(hypothesis, references, **kwargs):
        seen.append(kwargs["tokenize"])
        return real(hypothesis, references, **{**kwargs, "tokenize": "13a"})  # no model download in this test

    monkeypatch.setattr(sacrebleu, "sentence_bleu", spy)
    for target in ("zh", "en", "ta", "id"):
        res = run_row(
            {
                "task_type": "AudioBenchTranslation",
                "generation": " hello world ",
                "expected_answer": "hello world",
                "extra_fields": {"tgt_lang": target},
            }
        )
        assert res["bleu_tokenize"] == "flores101" and res["bleu"] == pytest.approx(1.0)
        assert res["text"] == "hello world" and res["pred_text"] == "hello world"
    assert seen == ["flores101"] * 4


def test_corpus_bleu_uses_the_tokenizer_the_rows_carry(monkeypatch):
    sacrebleu = pytest.importorskip("sacrebleu")
    corpus_calls = []
    real = sacrebleu.corpus_bleu

    def spy(hypotheses, references, tokenize):
        corpus_calls.append(tokenize)
        return real(hypotheses=hypotheses, references=references, tokenize="13a")  # no model download

    monkeypatch.setattr(sacrebleu, "corpus_bleu", spy)
    row = {
        "task_type": "AudioBenchTranslation",
        "bleu": 1.0,
        "is_correct": True,
        "pred_text": "a b c d e",
        "text": "a b c d e",
        "bleu_tokenize": "flores101",
    }
    assert metrics_of([[row]])["pass@1"]["bleu"] == 100.0
    assert corpus_calls and set(corpus_calls) == {"flores101"}


def test_flores101_sentence_and_corpus_bleu_agree_on_a_chinese_target():
    sacrebleu = pytest.importorskip("sacrebleu")
    try:
        expected = sacrebleu.corpus_bleu(["你好世界朋友"], [["你好世界我的朋友"]], tokenize="flores101").score
    except Exception as error:  # the SentencePiece model is downloaded on first use
        pytest.skip(f"flores101 model unavailable: {error}")
    row = run_row(
        {
            "task_type": "AudioBenchTranslation",
            "generation": "你好世界朋友",
            "expected_answer": "你好世界我的朋友",
            "extra_fields": {"tgt_lang": "zh"},
        }
    )
    assert row["bleu"] * 100 == pytest.approx(expected)
    assert metrics_of([[row]])["pass@1"]["bleu"] == round(expected, 2)


# ---- judge rubrics, parse success and the judge metrics ----


@pytest.mark.parametrize(
    "judgement,rubric,expected",
    [
        ("Explanation: fine\nRating: 5", "scale5", 5),
        ("Rating: 0", "scale5", 0),
        ("Rating: 3", "scale5", 3),
        ("Rating: 6", "scale5", None),
        ("Rating: 3.5", "scale5", None),
        ("Rating: -1", "scale5", None),
        ("Rating: 4.", "scale5", None),
        ("The rating is high", "scale5", None),
        ("Rating: 4 is my view", "scale5", None),  # only the last token counts, as in AudioBench
        ("3 stars. Rating: 4", "scale5", 4),
        ("", "scale5", None),
        ("Rating: 1", "binary", 1),
        ("Rating: 0", "binary", 0),
        ("Rating: 2", "binary", None),
        ("Rating: 5", "binary", None),
    ],
)
def test_the_accepted_ratings_of_each_rubric(judgement, rubric, expected):
    assert parse_judge_rating(judgement, rubric) == expected


def test_an_unknown_rubric_raises():
    with pytest.raises(ValueError, match="Unknown AudioBench judge rubric"):
        parse_judge_rating("Rating: 1", "ternary")


def judged(rating_text, rubric):
    return {
        "category": "open",
        "judge_rubric": rubric,
        "judgement": f"Explanation: x\n{rating_text}",
        "generation": "g",
    }


def test_a_binary_rubric_rating_is_correct_or_wrong_with_no_partial_credit():
    rows = [judged("Rating: 1", "binary"), judged("Rating: 0", "binary"), judged("Rating: 3", "binary")]
    agg = metrics_of([[row] for row in rows])["pass@1"]
    # A rating of 3 is not on the binary rubric: it is unparseable and scores nothing (not 60 points).
    assert agg["judge_score"] == pytest.approx(100 / 3)
    assert agg["judge_correct_rate"] == pytest.approx(100 / 3)
    assert agg["success_rate"] == pytest.approx(100 * 2 / 3, abs=0.01)


def test_the_scale5_rubric_scores_partial_credit_and_the_correct_threshold():
    rows = [judged("Rating: 5", "scale5"), judged("Rating: 3", "scale5"), judged("Rating: 2", "scale5")]
    agg = metrics_of([[row] for row in rows])["pass@1"]
    assert agg["judge_score"] == pytest.approx((5 + 3 + 2) / 3 * 20)
    assert agg["judge_correct_rate"] == pytest.approx(100 * 2 / 3)
    assert agg["success_rate"] == 100.0


def test_success_rate_is_the_parse_success_not_the_share_of_good_ratings():
    # One well-formed "Rating: 0": every reply parsed (upstream success 100), none counted correct.
    agg = metrics_of([[judged("Rating: 0", "scale5")]])["pass@1"]
    assert agg["success_rate"] == 100.0 and agg["judge_correct_rate"] == 0.0 and agg["judge_score"] == 0.0
    # Unparseable replies lower the success rate and count as a rating of 0.
    agg = metrics_of([[judged("Rating: 4", "scale5")], [judged("I cannot say", "scale5")]])["pass@1"]
    assert agg["success_rate"] == 50.0 and agg["judge_score"] == pytest.approx(40.0)
    assert agg["judge_correct_rate"] == 50.0


def test_automatic_test_sets_keep_the_inherited_success_rate_and_no_judge_keys():
    row = {"task_type": "ASR", "is_correct": True, "generation": "a", "category": "closed"}
    agg = metrics_of([[row]])["pass@1"]
    assert agg["success_rate"] == 100.0
    assert not {"judge_correct_rate", "judge_score", "accuracy"} & set(agg)


def test_the_readme_lists_exactly_the_metric_keys_get_metrics_returns():
    import re
    from pathlib import Path

    readme = (Path(__file__).resolve().parents[3] / "benchmarks" / "audiobench" / "README.md").read_text()
    table = readme.split("## Metrics", 1)[1].split("\n\n", 3)[2]
    documented = set(re.findall(r"`([a-z_]+)`", "".join(line.split("|")[1] for line in table.splitlines()[2:])))
    asr_in = {"task_type": "ASR", "generation": "a b", "expected_answer": "a c"}
    asr = {**asr_in, **run_row(asr_in, normalization_mode="audiobench")}
    translation = {
        "task_type": "AudioBenchTranslation",
        "bleu": 0.5,
        "is_correct": True,
        "pred_text": "a",
        "text": "a",
    }
    translation["bleu_tokenize"] = "flores101"
    mqa_in = {"task_type": "MathQA", "generation": "The answer is 3", "expected_answer": ["3"]}
    mqa = {**mqa_in, **run_row(mqa_in)}
    for judged_row in (judged("Rating: 4", "scale5"), judged("Rating: 1", "binary")):
        returned = set()
        for row in ({**asr, "category": "closed"}, translation, {**mqa, "category": "closed"}, judged_row):
            returned |= set(metrics_of([[row]])["pass@1"])
        # ``gen_seconds`` needs generation timestamps, which these rows do not carry.
        assert documented - {"gen_seconds"} == returned
