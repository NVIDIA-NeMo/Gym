# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from NVIDIA-NeMo/Skills (Apache-2.0), nemo_skills/evaluation/metrics/mmau_pro_metrics.py
# at commit da85a881d972e6fec847b90cf553a0bf9bf10638: https://github.com/NVIDIA-NeMo/Skills
# Modifications (NVIDIA-authored; no addition is taken from another source): the imports point at this package's
# `BaseMetrics` and the module logger; `get_incorrect_sample` and `metrics_to_print` (hooks of the NeMo Skills
# reporting pipeline) are removed; comments no longer mention the closed-form questions, which this benchmark does not
# prepare; and the module-level `VARIANTS` is added, so that the metrics names `mmau_pro_instruction_following` and
# `mmau_pro_open_ended` resolve to this module. The scoring of a valid reply is unchanged; a grade outside the 1 to 5
# rubric, or a reply missing one of the five graded lines (NeMo Skills assumes 3 for it), is rejected
# (`InvalidJudgeGrade`, `check_judgement`) instead of being read as a score.

import logging
import re

import numpy as np

from resources_servers.audio_eval._scoring.evaluation.metrics.base import BaseMetrics


LOG = logging.getLogger(__name__)

# ``METRICS_TYPE`` of the two profiles is ``mmau_pro`` plus one of these; the same class scores both.
VARIANTS = ("instruction_following", "open_ended")


GRADE_MIN = 1.0
GRADE_MAX = 5.0
CRITERIA = ("correctness", "relevance", "completeness", "clarity")


class InvalidJudgeGrade(ValueError):
    """The judge reply gave a grade that the 1 to 5 rubric does not allow."""


class MissingJudgeGrade(InvalidJudgeGrade):
    """The judge reply lacks one of the five graded lines, so it has no usable grade for it."""


# A grade is a signed number, optionally written as ``score/scale`` (``5/5``); the scale is checked, not ignored.
_GRADE_PATTERNS = {
    criterion: re.compile(rf"{criterion.upper()}:\s*([-+]?\d+(?:\.\d+)?)(?:\s*/\s*(\d+(?:\.\d+)?))?", re.IGNORECASE)
    for criterion in (*CRITERIA, "overall")
}


def _grade(criterion: str, match: re.Match) -> float:
    """The grade a match carries; raise ``InvalidJudgeGrade`` unless it is on the rubric.

    Each criterion is an integer from 1 to 5. ``OVERALL`` is the average of the four, so it may be fractional, but it
    must lie in 1 to 5. A written scale other than ``/5`` (``8/10``) is rejected: reading its numerator as a 1 to 5
    grade would score it wrongly, and so would rescaling it.
    """
    value = float(match.group(1))
    scale = match.group(2)
    if scale is not None and float(scale) != GRADE_MAX:
        raise InvalidJudgeGrade(f"{criterion.upper()} grade {match.group(0)!r} is not on the 1 to 5 scale")
    if not GRADE_MIN <= value <= GRADE_MAX or (criterion != "overall" and value != int(value)):
        kind = "a number from 1 to 5" if criterion == "overall" else "an integer from 1 to 5"
        raise InvalidJudgeGrade(f"{criterion.upper()} grade {match.group(0)!r} is not {kind}")
    return value


def extract_multicriteria_scores(judgement_text: str) -> dict[str, float]:
    """Extract multi-criteria scores (1-5 scale) from LLM judge evaluation.

    Expected format (the judge prompt asks for all five lines):
        CORRECTNESS: [score] - [justification]
        RELEVANCE: [score] - [justification]
        COMPLETENESS: [score] - [justification]
        CLARITY: [score] - [justification]
        OVERALL: [score] - [overall assessment]

    Returns:
        Dictionary with keys: correctness, relevance, completeness, clarity, overall

    Raises:
        MissingJudgeGrade: one of the five lines is absent (no value is assumed for it).
        InvalidJudgeGrade: a grade that is present but not on the rubric (see :func:`_grade`).
    """
    scores = {}
    for criterion, pattern in _GRADE_PATTERNS.items():
        match = pattern.search(judgement_text)
        if not match:
            raise MissingJudgeGrade(f"{criterion.upper()} grade is missing from the judge reply")
        scores[criterion] = _grade(criterion, match)
    return scores


def check_judgement(judgement_text: str) -> None:
    """Raise ``InvalidJudgeGrade`` when a grade is missing from the judge reply or the rubric does not allow it.

    The ``audio_eval`` server calls this on every judge reply, so that such a row is masked as a judge error instead
    of being scored.
    """
    extract_multicriteria_scores(judgement_text)


class MMAUProMetrics(BaseMetrics):
    """Metrics class for MMAU-Pro benchmark (all subgroups)."""

    def __init__(self, compute_no_answer: bool = True, max_k: int = 1):
        super().__init__(compute_no_answer=compute_no_answer)
        self.max_k = max_k

        # Track multi-criteria scores for open-ended questions (1-5 scale)
        self.multicriteria_scores = {
            "correctness": [],
            "relevance": [],
            "completeness": [],
            "clarity": [],
            "overall": [],
        }

    def _get_score_dict(self, prediction: dict) -> dict[str, bool | int | float]:
        """Extract correctness scores from prediction."""
        score_dict = {}

        # Open-ended: use LLM judge correctness score >= 3 as correct
        if "judgement" in prediction:
            multicriteria = extract_multicriteria_scores(prediction["judgement"])
            score_dict["correct"] = multicriteria["correctness"] >= 3.0
        # Instruction following: use binary correctness
        elif "is_correct" in prediction:
            score_dict["correct"] = prediction["is_correct"]
        else:
            score_dict["correct"] = False

        return score_dict

    def update(self, predictions):
        """Update metrics with new predictions."""
        super().update(predictions)

        predicted_answers = [(pred.get("generation") or "").strip() or None for pred in predictions]
        self._compute_pass_at_k(predictions=predictions, predicted_answers=predicted_answers)
        self._compute_majority_at_k(predictions=predictions, predicted_answers=predicted_answers)

        # Collect multi-criteria scores for open-ended questions
        for pred in predictions:
            if "judgement" in pred:
                multicriteria = extract_multicriteria_scores(pred["judgement"])
                for criterion in self.multicriteria_scores:
                    self.multicriteria_scores[criterion].append(multicriteria[criterion])

    def get_metrics(self):
        """Get computed metrics."""
        metrics_dict = super().get_metrics()

        for agg_mode, agg_metrics in metrics_dict.items():
            # Ensure avg_tokens is present
            if "avg_tokens" not in agg_metrics:
                agg_metrics["avg_tokens"] = 0

            # Add multi-criteria averages for open-ended (convert 1-5 scale to percentage)
            if self.multicriteria_scores["overall"]:
                for criterion in self.multicriteria_scores:
                    scores = self.multicriteria_scores[criterion]
                    if scores:
                        # Convert 1-5 scale to 0-100 percentage scale
                        avg_score = np.mean(scores)
                        std_score = np.std(scores)
                        agg_metrics[f"avg_{criterion}"] = (avg_score / 5.0) * 100
                        agg_metrics[f"std_{criterion}"] = (std_score / 5.0) * 100

                # Set correct and success_rate to avg_correctness for open-ended
                agg_metrics["correct"] = agg_metrics["avg_correctness"]
                agg_metrics["success_rate"] = agg_metrics["avg_correctness"]

                # Calculate good/poor response rates based on overall >= 4 or <= 2
                overall_scores = self.multicriteria_scores["overall"]
                good_responses = sum(1 for score in overall_scores if score >= 4.0)
                poor_responses = sum(1 for score in overall_scores if score <= 2.0)

                agg_metrics["good_response_rate"] = (good_responses / len(overall_scores)) * 100
                agg_metrics["poor_response_rate"] = (poor_responses / len(overall_scores)) * 100

            # For instruction following: use binary correctness
            elif "correct" in agg_metrics:
                agg_metrics["success_rate"] = agg_metrics["correct"]

            # Round all numeric values to 2 decimal places
            for key, value in agg_metrics.items():
                if isinstance(value, float) and not isinstance(value, bool):
                    agg_metrics[key] = round(value, 2)

        return metrics_dict
