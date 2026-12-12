# SPDX-FileCopyrightText: Copyright (c) 2026 sparkcpark
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

# Original Synthetic Hospital portions remain under MIT; NVIDIA modifications follow.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Synthetic Hospital source (MIT): https://github.com/sparkcpark/synthetic_hospital/blob/
# 911f34c4ac65a508543c4b3b90c373a0cd16534d/eval/scoring.py (the whole-patient summarization metrics),
# eval/tasks/summarization.py (parse_output) and eval/tasks/diagnosis.py (_strip_markdown).
# Changes: one answer is scored at a time, where the original scores a list; the functions that read a Gym
# response are new. The numbers each answer gets are those of the original.
"""Synthetic Hospital whole-patient summarization: the summary a response holds and its scores.

Nothing here starts a server or calls a model, so the module imports and tests on its own. ``app.py`` wires the
route and delegates to this module.
"""

from __future__ import annotations

import json
import re
from typing import Any

from rouge_score import rouge_scorer

from resources_servers.synthetic_hospital_summarization.matcher import count_present
from resources_servers.synthetic_hospital_summarization.task_data import finding_names


EMPTY_ANSWER = "synthetic_hospital_summarization:empty_response"
# A summary sentence counts as not grounded when fewer than this share of its tokens occur in the record.
HALLUCINATION_OVERLAP = 0.15
KEY_METRICS = ("mean/finding_recall",)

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
    """What the policy model answered: its last assistant message, without reasoning the model left in the text."""
    text = _REASONING_BLOCK.sub("", last_assistant_text(response))
    # A closing tag with no opening one ends reasoning that began without the tag.
    text = _REASONING_CLOSING.split(text)[-1]
    # An opening tag that never closes is reasoning cut off before the answer began.
    opening = _REASONING_OPENING.search(text)
    return text if opening is None else text[: opening.start()]


def strip_markdown(text: str) -> str:
    """The text without a markdown code fence around it."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove the first line (```json or ```) and, when it closes the fence, the last one.
        lines = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
        text = "\n".join(lines)
    return text.strip()


def _encodable(text: str) -> str:
    """The text with any unpaired surrogate replaced, so that the row it goes into can be written as UTF-8."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _summary_field(candidate: str) -> Any:
    """The ``summary`` value of a JSON object, or nothing when the text is another JSON value or holds none."""
    data = json.loads(candidate, strict=False)
    return data.get("summary") if isinstance(data, dict) else None


def parse_summary(answer: str) -> str:
    """The summary an answer holds.

    As in the original: the ``summary`` field of the JSON object the prompt asks for, read from the whole answer
    or from its first-to-last brace; an answer with no such field is taken as the summary itself.
    """
    text = strip_markdown(answer)
    summary = None
    try:
        summary = _summary_field(text)
    except RecursionError:
        # JSON nested too deeply to read: the answer is scored as the summary itself.
        pass
    except ValueError:
        # Not JSON as a whole (a JSONDecodeError), or JSON with a number too long to convert.
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                summary = _summary_field(match.group())
            except (ValueError, RecursionError):
                # The object in the text cannot be read either: the answer is scored as the summary itself.
                pass
    if isinstance(summary, str) and summary:
        return _encodable(summary)
    if isinstance(summary, list) and summary:
        # The original joins the items of a list-valued summary.
        return _encodable(" ".join(str(item) for item in summary))
    if summary:
        # Any other value is scored by its JSON text, as in the original.
        return json.dumps(summary)
    return _encodable(answer.strip())


def split_sentences(text: str) -> list[str]:
    """Sentences of more than ten characters, split after a full stop, an exclamation or a question mark."""
    return [sentence for sentence in re.split(r"(?<=[.!?])\s+", text.strip()) if len(sentence) > 10]


def hallucination_rate(summary: str, ehr_text: str) -> float:
    """The share of the summary's sentences whose tokens mostly do not occur in the record."""
    sentences = split_sentences(summary) if summary else []
    if not sentences:
        return 0.0
    record_tokens = set(ehr_text.lower().split())
    ungrounded = 0
    for sentence in sentences:
        tokens = set(sentence.lower().split())
        if tokens and len(tokens & record_tokens) / len(tokens) < HALLUCINATION_OVERLAP:
            ungrounded += 1
    return ungrounded / len(sentences)


def new_rouge_scorer() -> rouge_scorer.RougeScorer:
    """ROUGE-L with stemming, as in the original."""
    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l(scorer: rouge_scorer.RougeScorer, summary: str, reference_summary: str) -> float:
    """The ROUGE-L F-measure of the summary against the reference narrative; zero when either is empty."""
    if not summary or not reference_summary:
        return 0.0
    return scorer.score(reference_summary, summary)["rougeL"].fmeasure


def score_summary(
    scorer: rouge_scorer.RougeScorer,
    summary: str,
    must_include_findings: list[Any],
    reference_summary: str,
    ehr_text: str,
) -> dict[str, Any]:
    """The scores of one summary. The reward is the share of the must-include findings the summary mentions."""
    names = finding_names(must_include_findings)
    present = count_present(names, summary or "")
    recall = present / len(names)
    return {
        "reward": recall,
        "finding_recall": recall,
        "omission_rate": 1.0 - recall,
        "findings_present": present,
        "findings_total": len(names),
        "rouge_l": rouge_l(scorer, summary, reference_summary),
        "hallucination_rate": hallucination_rate(summary, ehr_text),
        "summary_words": len((summary or "").split()),
    }


def aggregate_metrics(tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """What the mean of each row field does not give: the share of empty answers. Masked rows are left out."""
    rows = [row for task in tasks for row in task if not row.get("mask_sample")]
    if not rows:
        return {}
    return {"empty_answer_rate": sum(row.get("failure_kind") == EMPTY_ANSWER for row in rows) / len(rows)}


def key_metrics(agent_metrics: dict[str, Any]) -> dict[str, Any]:
    """The mean finding recall, the benchmark's primary metric."""
    return {key: agent_metrics[key] for key in KEY_METRICS if key in agent_metrics}
