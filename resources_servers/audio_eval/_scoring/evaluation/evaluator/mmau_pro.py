# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from NVIDIA-NeMo/Skills (Apache-2.0), nemo_skills/evaluation/evaluator/mmau_pro.py
# at commit da85a881d972e6fec847b90cf553a0bf9bf10638: https://github.com/NVIDIA-NeMo/Skills
#
# Modifications (NVIDIA-authored; no addition is taken from another source): the imports point at this package's
# `BaseEvaluatorConfig` and the module logger; the constraint checks that were nested functions inside
# `evaluate_aif_constraints` are module-level helpers and a table of checks (the three count-bounded measures share
# one "at least / at most / range" rule); and the docstring no longer names the closed-form scorer or the judge of
# NeMo Skills, since the open-ended judge call is made by the `audio_eval` server. The decisions are unchanged,
# including the regex sentence count. The exception is "Repeat Prompt": Skills compares the answer with a
# `prompt_transcription` field that the released rows do not have, so it passes every non-empty answer. Here the check
# reads the spoken request from the released `transcription` field (see `repeat_prompt_text`), so the scores of that
# instruction type can differ from Skills' numbers.
#
# The checks follow the instruction-following protocol of MMAU-Pro (https://github.com/sonalkum/MMAUPro at commit
# 960e93a415e2267e987ae242516e21030a7d45dc, which carries no license file); no text of that repository is used here.

import json
import logging
import re
from typing import Any

from tqdm import tqdm

from resources_servers.audio_eval._scoring.evaluation.evaluator.base import BaseEvaluatorConfig


LOG = logging.getLogger(__name__)


def eval_mmau_pro(cfg):
    """Evaluate MMAU-Pro instruction following questions using AIF (Audio Instruction Following) format.

    Only the instruction-following profile names this evaluator. The open-ended profile has none: its rows carry the
    ``judgement`` the server obtained from the judge (``judge_prompt_template``), and the metrics read it directly.
    """
    eval_config = BaseEvaluatorConfig(**cfg)

    jsonl_file = eval_config.input_file
    LOG.info(f"Evaluating instruction following questions in {jsonl_file}")

    with open(jsonl_file, "rt", encoding="utf-8") as fin:
        data = [json.loads(line) for line in fin]

    LOG.info(f"Processing {len(data)} instruction following samples")

    for idx, sample in enumerate(tqdm(data, desc="Evaluating samples")):
        data[idx] = evaluate_instruction_following_sample(sample)

    # Write all results at once
    with open(jsonl_file, "wt", encoding="utf-8") as fout:
        for sample in data:
            fout.write(json.dumps(sample) + "\n")

    LOG.info(f"Evaluation completed for {jsonl_file}")


def evaluate_instruction_following_sample(sample: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a single instruction following sample."""
    sample = sample.copy()
    generation = sample.get("generation", "").strip()

    if not generation:
        LOG.info("Empty generation detected for instruction following question")
        sample["is_correct"] = False
        sample["error"] = "empty_generation"
        return sample

    success = evaluate_aif_constraints(generation, sample["task_identifier"], sample["kwargs"], sample)
    sample["is_correct"] = success
    return sample


def _count_words(text: str) -> int:
    return len(text.split())


def _count_sentences(text: str) -> int:
    return sum(1 for piece in re.split(r"[.!?]+", text.strip()) if piece.strip())


def _count_all_caps_words(text: str) -> int:
    return sum(1 for word in text.split() if word.isupper())


# Constraints of the form "<measure> (at least | at most | range)" compare a count with N (or N1 and N2).
_COUNT_MEASURES = {
    "Number Words": _count_words,
    "Number Sentences": _count_sentences,
    "All-capital Words": _count_all_caps_words,
}
_COUNT_CONSTRAINT_RE = re.compile(r"(?P<measure>.+) \((?P<mode>at least|at most|range)\)")


def _letters_only(text: str, keep_spaces: bool = False) -> str:
    return re.sub(r"[^a-zA-Z ]" if keep_spaces else r"[^a-zA-Z]", "", text).lower()


def _count_constraint_holds(task_identifier: str, response: str, kwargs: dict[str, Any]) -> bool | None:
    """Evaluate a count-bounded constraint, or return None when ``task_identifier`` is not one."""
    match = _COUNT_CONSTRAINT_RE.fullmatch(task_identifier)
    if match is None or match.group("measure") not in _COUNT_MEASURES:
        return None
    value = _COUNT_MEASURES[match.group("measure")](response)
    mode = match.group("mode")
    if mode == "at least":
        return value >= kwargs.get("N", 0)
    if mode == "at most":
        return value <= kwargs.get("N", 0)
    return kwargs.get("N1", 0) <= value <= kwargs.get("N2", 999)


def _split_list(value: str) -> list[str]:
    return value.split(", ")


# The spoken instruction of a "Repeat Prompt" row is `<request>. First, repeat the request without change, then give
# your answer (...)`: the request to repeat is what precedes this tail. The period that separates them is not part of
# the request (so the released "What do you hear in this audio?." becomes "What do you hear in this audio?").
_REPEAT_TAIL_RE = re.compile(r"\s*\.?\s*First, repeat the request without change\b", re.IGNORECASE)


def repeat_prompt_text(sample: dict[str, Any]) -> str:
    """Return the request a "Repeat Prompt" answer must start with, from the row's ``transcription``.

    The released rows carry the transcript of the spoken instruction in ``transcription``. The request is the text
    before the ``First, repeat the request without change`` tail, without the period that separates the two.
    Raises ``ValueError`` when the row has no such transcript, because the check cannot be made without it.
    """
    transcription = sample.get("transcription")
    match = _REPEAT_TAIL_RE.search(transcription) if isinstance(transcription, str) else None
    request = transcription[: match.start()].strip() if match else ""
    if not request:
        raise ValueError(
            f"'Repeat Prompt' row {sample.get('id')!r} has no request before the repeat instruction in `transcription`"
        )
    return request


def _normalize_for_repeat(text: str) -> str:
    return " ".join(text.split()).casefold()


def _repeats_prompt(response: str, sample: dict[str, Any]) -> bool:
    """Whether the answer starts with the request, compared after whitespace collapsing and case folding."""
    return _normalize_for_repeat(response).startswith(_normalize_for_repeat(repeat_prompt_text(sample)))


def _two_distinct_responses(response: str) -> bool:
    parts = response.split("******")
    return len(parts) == 2 and parts[0].lower().strip() != parts[1].lower().strip()


def _section_count_matches(response: str, expected: int, splitter: str) -> bool:
    pieces = re.split(rf"\s*{re.escape(splitter)}\s*", response.strip())
    return sum(1 for piece in pieces if piece.strip()) == expected


def evaluate_aif_constraints(
    response: str, task_identifier: str, kwargs: dict[str, Any], sample_data: dict[str, Any]
) -> bool:
    """Return whether ``response`` satisfies the instruction-following constraint ``task_identifier``.

    Unknown identifiers count as failures.
    """
    bounded = _count_constraint_holds(task_identifier, response, kwargs)
    if bounded is not None:
        return bounded

    lowered = response.lower()
    n = kwargs.get("N", 0)
    checks = {
        "Include Keywords": lambda: all(word.lower() in lowered for word in _split_list(kwargs.get("keywords", ""))),
        "Keyword Frequency": lambda: (
            len(re.findall(r"\b" + re.escape(kwargs.get("keyword", "").lower()) + r"\b", lowered)) == n
        ),
        "Forbidden Words": lambda: (
            not any(word.lower() in lowered for word in _split_list(kwargs.get("forbidden_words", "")))
        ),
        "Number Paragraphs": lambda: sum(1 for part in response.split("***") if part.strip()) == n,
        "Postscript": lambda: _letters_only(kwargs.get("postscript_marker", "")) in _letters_only(response),
        "Number Placeholder": lambda: len(re.findall(r"\[[^\]]+\]", response)) >= n,
        "Number Bullets": lambda: len(re.findall(r"(?:^|\n)\s*\*\s+", response)) == n,
        "Title": lambda: bool(re.search(r"<<[^>]+>>", response)),
        "Minimum Number Highlighted Section": lambda: len(re.findall(r"\*([^*]+)\*", response)) >= n,
        "Multiple Sections": lambda: _section_count_matches(response, n, kwargs.get("section_splitter", "")),
        "Repeat Prompt": lambda: _repeats_prompt(response, sample_data),
        "Two Responses": lambda: _two_distinct_responses(response),
        "All Uppercase": lambda: response.isupper(),
        "All Lowercase": lambda: response.islower(),
        "Start Checker": lambda: _letters_only(response, True).startswith(
            _letters_only(kwargs.get("start_phrase", ""), True)
        ),
        "End Checker": lambda: _letters_only(response, True).endswith(
            _letters_only(kwargs.get("end_phrase", ""), True)
        ),
        "Quotation": lambda: response.strip().startswith('"') and response.strip().endswith('"'),
        "No Commas": lambda: "," not in response,
    }
    return checks.get(task_identifier, lambda: False)()
