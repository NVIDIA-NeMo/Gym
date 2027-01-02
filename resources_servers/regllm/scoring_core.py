# SPDX-FileCopyrightText: Copyright (c) 2026 Esploro Group
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Generated from regllm's grader (regllm.graders.grade)
# by regllm.export.scoring_source.
# Source: https://github.com/esploro-group/regllm at commit 56c3dc409bb7335e631fda7283c9df7ce671c518 (MIT licence),
# contributed by its copyright holder, Esploro Group. Regenerate it with regllm's
# integrations/nemo-gym/install.py rather than editing it, so that rewards stay
# identical to regllm.graders.grade.
# --- regllm scoring core (generated from regllm.graders; do not edit) ---
# Deterministic: no network, no model, standard library only.
from __future__ import annotations

import re
from dataclasses import asdict, dataclass


WEIGHTS = {"verdict": 0.4, "citation": 0.3, "grounding": 0.3}


_YES_NO = re.compile("^\\W*(yes|no)\\b", 34)


class Record:
    """The three record fields the scoring core reads."""

    def __init__(self, task, reference, citations):
        self.task = task
        self.reference = reference or ""
        self.citations = [str(c) for c in (citations or [])]


def word_tokens(text: str) -> list[str]:
    """Lower-case word tokens in any script.

    Letters and digits of any alphabet form words (Arabic vowel marks stay
    inside their word); each kana or kanji character is a token of its own,
    since Japanese does not separate words with spaces. Self-contained (only
    ``re``) because exported graders embed a copy of this function.
    """
    return re.findall(
        r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
        r"|(?:[^\W_\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
        r"|[\u064b-\u065f\u0670])+",
        text.lower(),
    )


@dataclass(frozen=True)
class Grade:
    """The score of one answer and the components it is built from."""

    score: float
    citation: float
    grounding: float
    verdict: float | None

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


def _norm_citation(citation: str) -> str:
    return re.sub(r"\s+", " ", citation).strip().lower()


def citation_score(record: Record, answer: str) -> float:
    """Fraction of the record's citations that the answer names."""
    if not record.citations:
        return 0.0
    text = _norm_citation(answer)
    hits = sum(1 for c in record.citations if _norm_citation(c) in text)
    return hits / len(record.citations)


def grounding_score(record: Record, answer: str) -> float:
    """Recall of the reference's content words in the answer (0 to 1)."""
    # Content words: longer than three characters, or a kana/kanji token
    # (word_tokens splits Japanese into single characters).
    ref = {t for t in word_tokens(record.reference) if len(t) > 3 or t >= "\u3040"}
    if not ref:
        return 0.0
    got = {t for t in word_tokens(answer) if len(t) > 3 or t >= "\u3040"}
    return len(ref & got) / len(ref)


def verdict_score(record: Record, answer: str) -> float | None:
    """For Yes/No compliance checks, 1 if the answer opens with the right verdict.

    Returns ``None`` for tasks without a Yes/No verdict.
    """
    expected = _YES_NO.match(record.reference)
    if record.task != "compliance_check" or not expected:
        return None
    given = _YES_NO.match(answer)
    if not given:
        return 0.0
    return 1.0 if given.group(1).lower() == expected.group(1).lower() else 0.0


def grade(record: Record, answer: str) -> Grade:
    """Score ``answer`` against ``record``.

    For compliance checks the verdict carries most of the weight. A wrong
    verdict caps the score at the citation and grounding share, and an answer
    that names no citation loses the citation share. For other tasks the
    verdict weight is spread over citation and grounding.
    """
    answer = answer or ""
    citation = citation_score(record, answer)
    grounding = grounding_score(record, answer)
    verdict = verdict_score(record, answer)
    if verdict is None:
        total = WEIGHTS["citation"] + WEIGHTS["grounding"]
        score = (WEIGHTS["citation"] * citation + WEIGHTS["grounding"] * grounding) / total
    else:
        score = WEIGHTS["verdict"] * verdict + WEIGHTS["citation"] * citation + WEIGHTS["grounding"] * grounding
    return Grade(round(score, 6), round(citation, 6), round(grounding, 6), verdict)


# Bound here so that a platform entry point named ``grade`` (the OpenAI python
# grader convention) can be defined below without shadowing the scoring core.
_regllm_grade = grade


def score(task, reference, citations, answer):
    """Score ``answer`` exactly as ``regllm.graders.grade`` does; returns a dict."""
    return _regllm_grade(Record(task, reference, citations), answer or "").to_dict()


# --- end of regllm scoring core ---
