# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AudioBench metrics: the audio metrics plus the judge rubrics and the Spoken-MQA accuracy and diagnostics."""

from resources_servers.audio_eval._scoring.evaluation.metrics.audio_metrics import AudioMetrics


# The two judge rubrics of AudioBench: a 0-5 scale, and a binary one (0 wrong or refused, 1 correct). A rating that is
# not one of the integers the rubric allows is not a parsed rating.
JUDGE_RUBRIC_RATINGS = {"scale5": range(0, 6), "binary": range(0, 2)}
# The inherited ``judge_score`` is the mean rating on a 0-5 scale times 20; a binary rating is scaled to that range.
_RATING_SCALE = {"scale5": 1, "binary": 5}
_CORRECT_RATING = {"scale5": 3, "binary": 1}


def parse_judge_rating(judgement: str, rubric: str) -> int | None:
    """The rating the judge gave, or None when the reply does not end in an allowed integer.

    As in AudioBench, the rating is the last whitespace-separated token of the reply.
    """
    if rubric not in JUDGE_RUBRIC_RATINGS:
        raise ValueError(f"Unknown AudioBench judge rubric: {rubric!r}")
    tokens = str(judgement).split()
    if not tokens or not tokens[-1].isascii() or not tokens[-1].isdecimal():
        return None
    rating = int(tokens[-1])
    return rating if rating in JUDGE_RUBRIC_RATINGS[rubric] else None


class AudioBenchMetrics(AudioMetrics):
    """``AudioMetrics`` with AudioBench's judge rubrics and Spoken-MQA's official metric name and diagnostics.

    For judged test sets ``success_rate`` is AudioBench's own: the percent of judge replies with a parseable rating.
    The percent of replies the rubric counts as correct (a rating of 3 or more on the 0-5 scale, a rating of 1 on the
    binary one) is ``judge_correct_rate``; ``judge_score`` is the mean rating scaled to 0-100.
    """

    def __init__(self, compute_no_answer: bool = True, max_k: int = 1):
        super().__init__(compute_no_answer=compute_no_answer, max_k=max_k)
        self.has_spoken_mqa = False
        self.spoken_mqa_parse_failures = 0
        self.spoken_mqa_parse_diagnostics = 0
        self.judged_rows = 0
        self.judge_parse_failures = 0

    def _get_score_dict(self, prediction: dict) -> dict[str, bool | int | float]:
        score_dict = super()._get_score_dict(prediction)
        if prediction.get("category") == "open" and "judgement" in prediction:
            rubric = prediction.get("judge_rubric", "scale5")
            rating = parse_judge_rating(prediction["judgement"], rubric)
            rating = 0 if rating is None else rating
            score_dict["judge_correct"] = score_dict["correct"] = rating >= _CORRECT_RATING[rubric]
            score_dict["judge_rating"] = float(rating * _RATING_SCALE[rubric])
        return score_dict

    def update(self, predictions):
        for pred in predictions:
            if pred.get("task_type") == "MathQA":
                self.has_spoken_mqa = True
                if "spoken_mqa_parse_failure" in pred:
                    self.spoken_mqa_parse_diagnostics += 1
                    self.spoken_mqa_parse_failures += int(bool(pred["spoken_mqa_parse_failure"]))
            if pred.get("category") == "open" and "judgement" in pred:
                self.judged_rows += 1
                rating = parse_judge_rating(pred["judgement"], pred.get("judge_rubric", "scale5"))
                self.judge_parse_failures += int(rating is None)
        super().update(predictions)

    def get_metrics(self):
        metrics_dict = super().get_metrics()
        for agg_metrics in metrics_dict.values():
            if self.has_spoken_mqa and "success_rate" in agg_metrics:
                agg_metrics["accuracy"] = agg_metrics["success_rate"]
            if self.judged_rows and "success_rate" in agg_metrics:
                agg_metrics["judge_correct_rate"] = agg_metrics["success_rate"]
                agg_metrics["success_rate"] = round(
                    100.0 * (self.judged_rows - self.judge_parse_failures) / self.judged_rows, 2
                )
            if self.spoken_mqa_parse_diagnostics:
                # Attempt-level diagnostic only; it does not participate in
                # official accuracy or pass@k correctness.
                agg_metrics["no_numeric_answer_rate"] = round(
                    100.0 * self.spoken_mqa_parse_failures / self.spoken_mqa_parse_diagnostics, 2
                )
        return metrics_dict
