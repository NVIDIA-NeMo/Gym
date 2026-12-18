# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ACI-Bench scoring: the answer the jury reads, the jury prompt, the judges' ratings and the scores built from them.

Nothing here starts a server or calls a model, so the module imports and tests on its own. ``app.py`` asks the judges
and reports failures; it delegates everything else to this module.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from rouge_score import rouge_scorer


# prompts/jury.txt is PROMPT_TEMPLATE of src/helm/benchmark/annotation/aci_bench_annotator.py in
# https://github.com/stanford-crfm/helm at revision 63754d05db6f874e41a395880fb573890a13e791 (Apache-2.0), copied
# without change; see prompts/NOTICE.
JURY_PROMPT_TEMPLATE = (Path(__file__).parent / "prompts" / "jury.txt").read_text(encoding="utf-8")
# The heading the same revision's src/helm/benchmark/scenarios/aci_bench_scenario.py puts above the dialogue, in the
# policy prompt and in the jury prompt alike.
DIALOGUE_HEADING = "Doctor-patient dialogue:\n\n"
CRITERIA = ("accuracy", "completeness", "clarity")
MIN_SCORE, MAX_SCORE = 1, 5
ROUGE_TYPES = {"rouge_1": "rouge1", "rouge_2": "rouge2", "rouge_l": "rougeL"}
EMPTY_ANSWER = "aci_bench:empty_response"
KEY_METRICS = ("mean/jury_score", *(f"mean/jury_{criterion}" for criterion in CRITERIA))

_REASONING_BLOCK = re.compile(r"<(think|thinking)>.*?</\1>", flags=re.DOTALL)
_REASONING_OPENING = re.compile(r"<(?:think|thinking)>")
_REASONING_CLOSING = re.compile(r"</(?:think|thinking)>")


def content_part_text(part: Any) -> str:
    """The answer text of one content part: ``output_text`` and ``input_text`` text, and a refusal. Anything else (an
    image, reasoning) contributes none. A part is a model or a plain mapping, depending on the message that carried it."""
    fields = part if isinstance(part, dict) else {key: getattr(part, key, None) for key in ("type", "text", "refusal")}
    kind = fields.get("type")
    if kind in {"output_text", "input_text"}:
        return fields.get("text") or ""
    if kind == "refusal":
        return fields.get("refusal") or ""
    return ""


def last_assistant_text(response: Any) -> str:
    """The text of the last assistant message of a policy response, or nothing when it has none."""
    for output in reversed(response.output):
        if getattr(output, "type", None) != "message" or getattr(output, "role", None) != "assistant":
            continue
        # An easy message carries its answer as one string; the others carry a list of parts.
        if isinstance(output.content, str):
            return output.content
        return "".join(content_part_text(part) for part in output.content)
    return ""


def answer_text(response: Any) -> str:
    """The note the policy model wrote: its last assistant message, without reasoning the model left in the text."""
    text = _REASONING_BLOCK.sub("", last_assistant_text(response))
    # A closing tag with no opening one ends reasoning that began without the tag.
    text = _REASONING_CLOSING.split(text)[-1]
    # An opening tag that never closes is reasoning cut off before the note began.
    opening = _REASONING_OPENING.search(text)
    return text if opening is None else text[: opening.start()]


def jury_prompt(dialogue: str, answer: str, reference_note: str) -> str:
    """MedHELM's jury prompt for one answer."""
    values = {
        "{QUESTION}": DIALOGUE_HEADING + dialogue,
        "{RESPONSE}": answer,
        "{GOLD_RESPONSE}": reference_note,
    }
    # One pass over the template: the dialogue, the answer and the reference are data, so a marker inside one of
    # them (an answer that quotes the template, say) must not be substituted a second time.
    return re.sub(
        r"\{QUESTION\}|\{RESPONSE\}|\{GOLD_RESPONSE\}", lambda match: values[match.group()], JURY_PROMPT_TEMPLATE
    )


def parse_json_object(text: str) -> dict[str, Any]:
    """The JSON object of a judge reply, with or without a code fence around it."""
    stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    candidates = [stripped]
    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if match is not None:
        candidates.append(match.group(0))
    # A judge sometimes closes its last rating and stops, leaving the object one brace short.
    candidates += [candidate + "}" for candidate in candidates]
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, RecursionError):
            # RecursionError: a reply nested too deeply to read is no JSON object either.
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Judge reply did not contain a JSON object")


def rating_score(value: Any) -> int:
    """A whole rating from 1 to 5. A judge may write it as ``4``, ``4.0`` or ``"4"``."""
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        value = int(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or not MIN_SCORE <= value <= MAX_SCORE:
        raise ValueError(f"Judge rating must be a whole number from {MIN_SCORE} to {MAX_SCORE}, got {value!r}")
    return value


def parse_ratings(text: str) -> dict[str, dict[str, Any]]:
    """The three ratings of one judge reply, each with its score and its explanation."""
    parsed = parse_json_object(text)
    ratings = {}
    for criterion in CRITERIA:
        rating = parsed.get(criterion)
        if not isinstance(rating, dict) or "score" not in rating or "explanation" not in rating:
            raise ValueError(f"Judge reply has no {criterion!r} rating with a score and an explanation")
        explanation = rating["explanation"]
        ratings[criterion] = {
            "score": rating_score(rating["score"]),
            "explanation": "" if explanation is None else str(explanation),
        }
    return ratings


def mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def score_grades(grades: list[dict[str, Any]]) -> dict[str, Any]:
    """The scores of a rated row: the jury score on its 1-5 scale, each criterion, each judge, and the Gym reward."""
    jury_score = mean([grade[criterion]["score"] for grade in grades for criterion in CRITERIA])
    return {
        "reward": (jury_score - MIN_SCORE) / (MAX_SCORE - MIN_SCORE),
        "jury_score": jury_score,
        **{f"jury_{criterion}": mean([grade[criterion]["score"] for grade in grades]) for criterion in CRITERIA},
        "judge_scores": {
            grade["judge"]: mean([grade[criterion]["score"] for criterion in CRITERIA]) for grade in grades
        },
    }


def empty_answer_scores() -> dict[str, Any]:
    """The scores of an empty answer. MedHELM does not send one to its jury and gives it the lowest score."""
    lowest = float(MIN_SCORE)
    return {
        "reward": 0.0,
        "jury_score": lowest,
        **{f"jury_{criterion}": lowest for criterion in CRITERIA},
        "judge_scores": {},
        **dict.fromkeys(ROUGE_TYPES, 0.0),
    }


def unscored() -> dict[str, Any]:
    """The score fields of a row the jury could not rate. The row is masked, so none of them is averaged."""
    return {
        "reward": 0.0,
        "jury_score": None,
        **{f"jury_{criterion}": None for criterion in CRITERIA},
        "judge_scores": {},
        **dict.fromkeys(ROUGE_TYPES, None),
    }


def new_rouge_scorer() -> rouge_scorer.RougeScorer:
    """ROUGE-1, ROUGE-2 and ROUGE-L with stemming, as in MedHELM."""
    return rouge_scorer.RougeScorer(list(ROUGE_TYPES.values()), use_stemmer=True)


def rouge_scores(scorer: rouge_scorer.RougeScorer, answer: str, reference_note: str) -> dict[str, float]:
    """The F-measures of the answer against the reference note."""
    scores = scorer.score(reference_note, answer.strip())
    return {name: scores[rouge_type].fmeasure for name, rouge_type in ROUGE_TYPES.items()}


def aggregate_metrics(tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """What the mean of each row field does not give: each judge's mean rating, and the share of empty answers.

    Masked rows are left out. A judge's mean covers the rows it rated, so empty answers are not in it.
    """
    rows = [row for task in tasks for row in task if not row.get("mask_sample")]
    metrics: dict[str, Any] = {}
    for judge in sorted({judge for row in rows for judge in row.get("judge_scores") or {}}):
        metrics[f"jury_score/{judge}"] = mean(
            [row["judge_scores"][judge] for row in rows if judge in (row.get("judge_scores") or {})]
        )
    if rows:
        metrics["empty_answer_rate"] = mean([float(row.get("failure_kind") == EMPTY_ANSWER) for row in rows])
    return metrics


def key_metrics(agent_metrics: dict[str, Any]) -> dict[str, Any]:
    """The mean jury score on its 1-5 scale and the mean of each criterion."""
    return {key: agent_metrics[key] for key in KEY_METRICS if key in agent_metrics}
