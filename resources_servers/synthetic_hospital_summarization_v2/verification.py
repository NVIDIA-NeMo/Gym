# SPDX-FileCopyrightText: Copyright (c) 2026 sparkcpark
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

# Original Synthetic Hospital portions remain under MIT; NVIDIA modifications follow.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Synthetic Hospital source (MIT): https://github.com/sparkcpark/synthetic_hospital/blob/
# 911f34c4ac65a508543c4b3b90c373a0cd16534d/eval/scoring.py (ROUGE-L and hallucination overlap),
# eval/tasks/summarization.py (parse_output) and eval/tasks/diagnosis.py (_strip_markdown).
# Changes: replaces lexical finding matching with deterministic sentence/word capping and a 4-way semantic +
# polarity-aware LLM judge rubric (SUPPORTED, OPPOSITE_POLARITY, NOT_DOCUMENTED, MISSING).
"""Synthetic Hospital summarization v2 scoring: parsing, deterministic length capping, judge prompt, and metrics.

Nothing here starts a server or calls a model, so the module imports and tests on its own. ``app.py`` wires the
route, calls the judge, and reports failures; it delegates everything else to this module.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rouge_score import rouge_scorer


JUDGE_PROMPT_TEMPLATE = (Path(__file__).parent / "prompts" / "judge.txt").read_text(encoding="utf-8")

SUPPORTED = "SUPPORTED"
OPPOSITE_POLARITY = "OPPOSITE_POLARITY"
NOT_DOCUMENTED = "NOT_DOCUMENTED"
MISSING = "MISSING"
VALID_LABELS = (SUPPORTED, OPPOSITE_POLARITY, NOT_DOCUMENTED, MISSING)
_VALID_LABEL_SET = frozenset(VALID_LABELS)

EMPTY_ANSWER = "synthetic_hospital_summarization_v2:empty_response"
HALLUCINATION_OVERLAP = 0.15
DEFAULT_MAX_SENTENCES = 10
DEFAULT_MAX_WORDS = 250
KEY_METRICS = (
    "mean/semantic_recall",
    "mean/supported_rate",
    "mean/opposite_polarity_rate",
    "mean/not_documented_rate",
    "mean/missing_rate",
    "mean/cap_exceeded",
)

_REASONING_OPENING = re.compile(r"<(think|thinking)>")
_REASONING_CLOSING = re.compile(r"</(?:think|thinking)>")

_SENTENCE_DOT_SENTINEL = "\u0000"
_DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
_NON_TERMINAL_ABBREV_RE = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|No|vs|approx|ca|cf|e\.g|i\.e)\.",
    flags=re.IGNORECASE,
)
_MAYBE_TERMINAL_ABBREV_RE = re.compile(
    r"(?i:\b(?:etc|q\.d|b\.i\.d|t\.i\.d|q\.i\.d|p\.r\.n|h\.s|p\.o|i\.v|s\.q|a\.m|p\.m))\.(?!\s+[A-Z])"
)
_INTERNAL_DOT_ABBREV_RE = re.compile(
    r"\b(?:e\.g|i\.e|q\.d|b\.i\.d|t\.i\.d|q\.i\.d|p\.r\.n|h\.s|p\.o|i\.v|s\.q|a\.m|p\.m)(?=\.)",
    flags=re.IGNORECASE,
)
_CLOSING_PUNCT = r"[\"'”’»›)\]}）］｝」』】》〉]*"
_SENTENCE_BOUNDARY_RE = re.compile(rf"(?:([.!?]+{_CLOSING_PUNCT})(\s+)?|([。！？]+{_CLOSING_PUNCT})\s*)")
_MISSING_SUMMARY = object()


def content_part_text(part: Any) -> str:
    """The answer text of one content part: ``output_text`` and ``input_text`` text, and a refusal."""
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
        if isinstance(output.content, str):
            return output.content
        return "".join(content_part_text(part) for part in output.content)
    return ""


def _strip_reasoning_blocks(text: str) -> str:
    """Remove closed ``<think>...</think>`` and ``<thinking>...</thinking>`` blocks in linear time."""
    if "<think" not in text:
        return text
    pieces: list[str] = []
    cursor = 0
    missing_close: set[str] = set()
    for match in _REASONING_OPENING.finditer(text):
        if match.start() < cursor:
            continue
        tag = match.group(1)
        if tag in missing_close:
            continue
        close_tag = f"</{tag}>"
        close_pos = text.find(close_tag, match.end())
        if close_pos == -1:
            missing_close.add(tag)
            continue
        pieces.append(text[cursor : match.start()])
        cursor = close_pos + len(close_tag)
    if not pieces:
        return text
    pieces.append(text[cursor:])
    return "".join(pieces)


def answer_text(response: Any) -> str:
    """What the policy model answered: its last assistant message, without reasoning left in the text."""
    text = _strip_reasoning_blocks(last_assistant_text(response))
    text = _REASONING_CLOSING.split(text)[-1]
    opening = _REASONING_OPENING.search(text)
    return text if opening is None else text[: opening.start()]


def strip_markdown(text: str) -> str:
    """The text without a markdown code fence around it."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
        text = "\n".join(lines)
    return text.strip()


def _encodable(text: str) -> str:
    """Replace any unpaired surrogate so the row can be serialized cleanly as UTF-8."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _brace_span(text: str) -> str | None:
    """Return the substring from the first ``{`` to the last ``}`` in linear time, when both exist."""
    start = text.find("{")
    if start == -1:
        return None
    end = text.rfind("}")
    return text[start : end + 1] if end > start else None


def _summary_field(candidate: str) -> Any:
    """The ``summary`` value of a JSON object, or ``_MISSING_SUMMARY`` when the text is another JSON value or lacks it."""
    data = json.loads(candidate, strict=False)
    return data.get("summary", _MISSING_SUMMARY) if isinstance(data, dict) else _MISSING_SUMMARY


def parse_summary(answer: str) -> str:
    """Extract ``summary`` from JSON (whole answer or first-to-last brace), falling back to plain text."""
    text = strip_markdown(answer)
    summary: Any = _MISSING_SUMMARY
    try:
        summary = _summary_field(text)
    except RecursionError:
        pass
    except ValueError:
        span = _brace_span(text)
        if span is not None:
            try:
                summary = _summary_field(span)
            except (ValueError, RecursionError):
                pass
    if summary is _MISSING_SUMMARY:
        return _encodable(answer.strip())
    if summary is None:
        return ""
    if isinstance(summary, str):
        return _encodable(summary.strip())
    if isinstance(summary, list):
        return _encodable(" ".join(str(item).strip() for item in summary if item is not None and str(item).strip()))
    if isinstance(summary, dict):
        return "" if not summary else _encodable(json.dumps(summary))
    return "" if not summary else _encodable(json.dumps(summary))


def _split_protected_sentences(protected: str) -> list[str]:
    pieces: list[str] = []
    start = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(protected):
        if match.group(1) is not None:
            if match.group(2) is None:
                continue
            end = match.end(1)
        else:
            end = match.end(3)
        pieces.append(protected[start:end])
        start = match.end()
    if start < len(protected):
        pieces.append(protected[start:])
    return pieces


def split_sentences(text: str) -> list[str]:
    """Split a clinical summary into sentences while protecting decimals and common medical abbreviations."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    sentences: list[str] = []
    for paragraph in re.split(r"\n\s*\n+", cleaned):
        para = " ".join(paragraph.split())
        if not para:
            continue
        sentinel = _SENTENCE_DOT_SENTINEL
        if sentinel in para:
            sentinel = next((chr(cp) for cp in range(0xE000, 0xF900) if chr(cp) not in para), sentinel)
        protected = _DECIMAL_RE.sub(sentinel, para)
        protected = _NON_TERMINAL_ABBREV_RE.sub(lambda m: m.group(0).replace(".", sentinel), protected)
        protected = _MAYBE_TERMINAL_ABBREV_RE.sub(lambda m: m.group(0).replace(".", sentinel), protected)
        protected = _INTERNAL_DOT_ABBREV_RE.sub(lambda m: m.group(0).replace(".", sentinel), protected)
        for piece in _split_protected_sentences(protected):
            restored = piece.replace(sentinel, ".").strip()
            if restored:
                sentences.append(restored)
    return sentences


def cap_summary(
    summary: str,
    *,
    max_sentences: int = DEFAULT_MAX_SENTENCES,
    max_words: int = DEFAULT_MAX_WORDS,
) -> dict[str, Any]:
    """Deterministically enforce both sentence and word caps before judging to prevent verbosity gaming."""
    cleaned = (summary or "").strip()
    if not cleaned:
        return {
            "capped_summary": "",
            "summary_words": 0,
            "summary_sentences": 0,
            "capped_words": 0,
            "capped_sentences": 0,
            "sentence_cap_exceeded": False,
            "word_cap_exceeded": False,
            "cap_exceeded": False,
        }
    sentences = split_sentences(cleaned)
    words = cleaned.split()
    summary_words = len(words)
    summary_sentences = len(sentences)
    sentence_cap_exceeded = summary_sentences > max_sentences
    word_cap_exceeded = summary_words > max_words
    cap_exceeded = sentence_cap_exceeded or word_cap_exceeded

    if not cap_exceeded:
        return {
            "capped_summary": cleaned,
            "summary_words": summary_words,
            "summary_sentences": summary_sentences,
            "capped_words": summary_words,
            "capped_sentences": summary_sentences,
            "sentence_cap_exceeded": False,
            "word_cap_exceeded": False,
            "cap_exceeded": False,
        }

    capped = " ".join(sentences[:max_sentences]) if sentence_cap_exceeded else cleaned
    capped_word_list = capped.split()
    if len(capped_word_list) > max_words:
        capped = " ".join(capped_word_list[:max_words])
        capped_words = max_words
    else:
        capped_words = len(capped_word_list)

    return {
        "capped_summary": capped,
        "summary_words": summary_words,
        "summary_sentences": summary_sentences,
        "capped_words": capped_words,
        "capped_sentences": len(split_sentences(capped)),
        "sentence_cap_exceeded": sentence_cap_exceeded,
        "word_cap_exceeded": word_cap_exceeded,
        "cap_exceeded": True,
    }


def judge_prompt(summary: str, findings: list[str]) -> str:
    """Build the 4-way semantic + polarity-aware judge prompt with single-pass marker substitution."""
    findings_list = "\n".join(f"{index}. {name}" for index, name in enumerate(findings, 1))
    values = {
        "{SUMMARY}": summary,
        "{N}": str(len(findings)),
        "{FINDINGS_LIST}": findings_list,
    }
    return re.sub(r"\{SUMMARY\}|\{N\}|\{FINDINGS_LIST\}", lambda match: values[match.group()], JUDGE_PROMPT_TEMPLATE)


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from a judge reply, tolerating markdown fences and a missing closing brace."""
    stripped = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    if stripped.endswith("```"):
        stripped = stripped[:-3].rstrip()
    candidates = [stripped]
    first_brace = stripped.find("{")
    if first_brace != -1:
        candidates.append(stripped[first_brace:])
    span = _brace_span(stripped)
    if span is not None:
        candidates.append(span)
    candidates += [candidate + "}" for candidate in candidates]
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Judge reply did not contain a JSON object")


def parse_classifications(text: str, expected_n: int) -> list[str]:
    """Parse and validate an ordered list of 4-way finding labels for indices 1..expected_n."""
    if expected_n < 1:
        raise ValueError(f"expected_n must be positive, got {expected_n}")
    parsed = parse_json_object(text)
    items = parsed.get("items")
    if not isinstance(items, list):
        raise ValueError("Judge reply JSON object must contain an 'items' list")
    by_index: dict[int, str] = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"Each classification entry must be a JSON object, got {item!r}")
        idx = item.get("i")
        label = item.get("label")
        if isinstance(idx, bool) or not isinstance(idx, int) or not 1 <= idx <= expected_n:
            raise ValueError(f"Invalid item index {idx!r} (expected integer in 1..{expected_n})")
        if not isinstance(label, str) or label not in _VALID_LABEL_SET:
            raise ValueError(f"Invalid label {label!r} at index {idx}; expected one of {VALID_LABELS}")
        if idx in by_index:
            raise ValueError(f"Duplicate classification for index {idx}")
        by_index[idx] = label
    if len(by_index) != expected_n:
        missing = sorted(set(range(1, expected_n + 1)) - set(by_index))
        raise ValueError(f"Missing classifications for indices {missing}")
    return [by_index[idx] for idx in range(1, expected_n + 1)]


def hallucination_rate(summary: str, ehr_text: str) -> float:
    """Share of summary sentences (>10 chars) with fewer than 15% of their tokens occurring in the record."""
    sentences = [sentence for sentence in split_sentences(summary) if len(sentence) > 10] if summary else []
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
    """ROUGE-L with stemming, matching Synthetic Hospital."""
    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l(scorer: rouge_scorer.RougeScorer, summary: str, reference_summary: str) -> float:
    """ROUGE-L F-measure of the summary against the reference narrative; zero when either is empty."""
    if not summary or not reference_summary:
        return 0.0
    return scorer.score(reference_summary, summary)["rougeL"].fmeasure


def score_classifications(
    scorer: rouge_scorer.RougeScorer,
    capped_info: dict[str, Any],
    findings: list[str],
    labels: list[str],
    reference_summary: str,
    ehr_text: str,
) -> dict[str, Any]:
    """Compute v2 semantic recall, 4-way label rates, density, ROUGE-L, and grounding metrics."""
    if len(findings) != len(labels) or not findings:
        raise ValueError("findings and labels must be non-empty and have the same length")
    total = len(findings)
    counts = {label: 0 for label in VALID_LABELS}
    for label in labels:
        counts[label] += 1
    supported_rate = counts[SUPPORTED] / total
    summary_words = capped_info["summary_words"]
    capped_summary = capped_info["capped_summary"]
    return {
        "reward": supported_rate,
        "semantic_recall": supported_rate,
        "omission_rate": 1.0 - supported_rate,
        "supported_rate": supported_rate,
        "opposite_polarity_rate": counts[OPPOSITE_POLARITY] / total,
        "not_documented_rate": counts[NOT_DOCUMENTED] / total,
        "missing_rate": counts[MISSING] / total,
        "findings_supported": counts[SUPPORTED],
        "findings_opposite_polarity": counts[OPPOSITE_POLARITY],
        "findings_not_documented": counts[NOT_DOCUMENTED],
        "findings_missing": counts[MISSING],
        "findings_total": total,
        "finding_labels": [
            {"index": index, "finding": name, "label": label}
            for index, (name, label) in enumerate(zip(findings, labels), 1)
        ],
        "semantic_recall_per_100_words": (supported_rate * 100.0 / summary_words) if summary_words > 0 else 0.0,
        "rouge_l": rouge_l(scorer, capped_summary, reference_summary),
        "hallucination_rate": hallucination_rate(capped_summary, ehr_text),
    }


def empty_answer_scores(findings: list[str]) -> dict[str, Any]:
    """Score fields for an empty summary: reward 0.0 without calling the judge."""
    total = len(findings)
    return {
        "reward": 0.0,
        "semantic_recall": 0.0,
        "omission_rate": 1.0,
        "supported_rate": 0.0,
        "opposite_polarity_rate": 0.0,
        "not_documented_rate": 0.0,
        "missing_rate": 1.0,
        "findings_supported": 0,
        "findings_opposite_polarity": 0,
        "findings_not_documented": 0,
        "findings_missing": total,
        "findings_total": total,
        "finding_labels": [],
        "semantic_recall_per_100_words": 0.0,
        "rouge_l": 0.0,
        "hallucination_rate": 0.0,
    }


def unscored(findings: list[str]) -> dict[str, Any]:
    """Score fields for a row masked due to judge failure; excluded from averaged metrics."""
    return {
        "reward": 0.0,
        "semantic_recall": None,
        "omission_rate": None,
        "supported_rate": None,
        "opposite_polarity_rate": None,
        "not_documented_rate": None,
        "missing_rate": None,
        "findings_supported": None,
        "findings_opposite_polarity": None,
        "findings_not_documented": None,
        "findings_missing": None,
        "findings_total": len(findings),
        "finding_labels": [],
        "semantic_recall_per_100_words": None,
        "rouge_l": None,
        "hallucination_rate": None,
    }


def aggregate_metrics(tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Report empty_answer_rate over unmasked rows; masked failures live in Gym coverage and failure records."""
    rows = [row for task in tasks for row in task if not row.get("mask_sample")]
    if not rows:
        return {}
    return {"empty_answer_rate": sum(row.get("failure_kind") == EMPTY_ANSWER for row in rows) / len(rows)}


def key_metrics(agent_metrics: dict[str, Any]) -> dict[str, Any]:
    """Primary metric (mean/semantic_recall) plus 4-way label rates and length-cap exceedance."""
    return {key: agent_metrics[key] for key in KEY_METRICS if key in agent_metrics}
