# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic CodiEsp ICD-10 diagnosis coding verification, parsing, and micro/macro metric aggregation.

Nothing here starts a server or calls a model, so the module imports and tests on its own. ``app.py`` wires the
FastAPI routes and delegates parsing, scoring, and aggregation to this module.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from resources_servers.codiesp.task_data import normalize_icd10_code, normalized_gold_codes


EMPTY_ANSWER = "codiesp:empty_response"
KEY_METRICS = (
    "micro_f1",
    "micro_precision",
    "micro_recall",
    "mean/f1",
    "category_micro_f1",
    "mean/category_f1",
    "empty_answer_rate",
)

_REASONING_OPENING = re.compile(r"<(think|thinking)>")
_REASONING_CLOSING_TAGS = ("</think>", "</thinking>")
# Mutually exclusive tokens so scanning arbitrary inputs stays strictly O(N).
_FINAL_ANSWER_RE = re.compile(r"final[ \t]+answer\**[ \t]*[:\-–—]", re.IGNORECASE)
_ITEM_SEPARATOR_RE = re.compile(r"[,;\n]+")
_ICD10_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z][0-9][0-9A-Za-z](?:\.[0-9A-Za-z]{1,4}|[0-9A-Za-z]{1,4})?)(?![A-Za-z0-9]|\.[A-Za-z0-9])"
)
_JSON_DECODER = json.JSONDecoder(strict=False)
_MISSING_CODES = object()
_MAX_INVALID_SNIPPET_LEN = 128


@dataclass(frozen=True)
class ParsedCodes:
    """Normalized codes and parsing diagnostics extracted from a single model response."""

    predicted_codes: list[str]
    invalid_codes: list[str]
    invalid_code_count: int
    duplicate_code_count: int
    is_empty: bool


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
    # Orphaned closing tag ends reasoning that started before the visible output.
    last_close_end = -1
    for tag in _REASONING_CLOSING_TAGS:
        pos = text.rfind(tag)
        if pos != -1:
            end = pos + len(tag)
            if end > last_close_end:
                last_close_end = end
    if last_close_end != -1:
        text = text[last_close_end:]
    # Unclosed opening tag indicates reasoning cut off before any final answer.
    opening = _REASONING_OPENING.search(text)
    return text if opening is None else text[: opening.start()]


def _encodable(text: str) -> str:
    """Replace any unpaired surrogate so the row can be serialized cleanly as UTF-8."""
    return text.encode("utf-8", "replace").decode("utf-8")


def strip_markdown(text: str) -> str:
    """Remove outer Markdown code fences in linear time while preserving JSON on the opening line."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        after = cleaned[3:]
        if after[:4].lower() == "json" and (len(after) == 4 or after[4] in " \t\r\n{["):
            after = after[4:]
        cleaned = after.lstrip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].rstrip()
    return cleaned


def _codes_field(candidate: str) -> Any:
    """Return ``data["codes"]`` when ``candidate`` is a JSON object with a ``codes`` key, else ``_MISSING_CODES``."""
    data = json.loads(candidate, strict=False)
    if isinstance(data, dict) and "codes" in data:
        return data["codes"]
    return _MISSING_CODES


def _extract_json_codes_field(text: str) -> Any:
    """Look up an explicit JSON ``codes`` field on the whole text or leading JSON object starting at the first ``{``."""
    try:
        return _codes_field(text)
    except RecursionError:
        return _MISSING_CODES
    except ValueError:
        start = text.find("{")
        if start == -1:
            return _MISSING_CODES
        try:
            data, _ = _JSON_DECODER.raw_decode(text, start)
        except (ValueError, RecursionError):
            return _MISSING_CODES
        if isinstance(data, dict) and "codes" in data:
            return data["codes"]
        return _MISSING_CODES


def _parse_explicit_items(items: list[Any]) -> ParsedCodes:
    """Validate and deduplicate items from an explicit JSON ``codes`` list or comma-delimited string."""
    seen: set[str] = set()
    valid: list[str] = []
    invalid: list[str] = []
    duplicate_count = 0

    for item in items:
        if item is None:
            continue
        if isinstance(item, str):
            token = item.strip()
            if not token:
                continue
            normalized = normalize_icd10_code(token)
            if normalized is not None:
                if normalized in seen:
                    duplicate_count += 1
                else:
                    seen.add(normalized)
                    valid.append(normalized)
            else:
                invalid.append(_encodable(token[:_MAX_INVALID_SNIPPET_LEN]))
        else:
            rendered = json.dumps(item, ensure_ascii=False)
            invalid.append(_encodable(rendered[:_MAX_INVALID_SNIPPET_LEN]))

    is_empty = not valid and not invalid
    return ParsedCodes(
        predicted_codes=sorted(valid),
        invalid_codes=invalid,
        invalid_code_count=len(invalid),
        duplicate_code_count=duplicate_count,
        is_empty=is_empty,
    )


def _parse_fallback_text(text: str) -> ParsedCodes:
    """Extract ICD-10-CM diagnosis codes from non-JSON answers or JSON objects lacking a ``codes`` key."""
    if not text.strip():
        return ParsedCodes([], [], 0, 0, True)

    last_match: re.Match[str] | None = None
    for match in _FINAL_ANSWER_RE.finditer(text):
        last_match = match

    if last_match is not None:
        search_text = text[last_match.end() :].strip()
        if not search_text:
            return ParsedCodes([], [], 0, 0, True)
    else:
        search_text = text

    seen: set[str] = set()
    valid: list[str] = []
    duplicate_count = 0
    for match in _ICD10_TOKEN_RE.finditer(search_text):
        normalized = normalize_icd10_code(match.group(1))
        if normalized is None:
            continue
        if normalized in seen:
            duplicate_count += 1
        else:
            seen.add(normalized)
            valid.append(normalized)

    return ParsedCodes(
        predicted_codes=sorted(valid),
        invalid_codes=[],
        invalid_code_count=0,
        duplicate_code_count=duplicate_count,
        is_empty=False,
    )


def parse_codes(answer: str) -> ParsedCodes:
    """Parse ICD-10 diagnosis codes from a policy answer with sentinel-guarded JSON extraction.

    When the response contains a JSON object with an explicit ``"codes"`` key, that value is authoritative:
    ``{"codes": [], "notes": "E11.9"}`` or ``{"codes": null, "notes": "E11.9"}`` returns an empty prediction
    (``is_empty=True``) and never leaks codes from unrelated JSON fields. When no ``"codes"`` key is present, the
    parser falls back cleanly to extracting ICD-10 tokens (after the last ``Final Answer:`` marker when present).
    """
    cleaned = strip_markdown(answer or "")
    if not cleaned:
        return ParsedCodes([], [], 0, 0, True)

    raw_codes = _extract_json_codes_field(cleaned)
    if raw_codes is not _MISSING_CODES:
        if raw_codes is None:
            return ParsedCodes([], [], 0, 0, True)
        if isinstance(raw_codes, list):
            return _parse_explicit_items(raw_codes)
        if isinstance(raw_codes, str):
            stripped = raw_codes.strip()
            if not stripped:
                return ParsedCodes([], [], 0, 0, True)
            return _parse_explicit_items([part.strip() for part in _ITEM_SEPARATOR_RE.split(stripped)])
        if isinstance(raw_codes, dict) and not raw_codes:
            return ParsedCodes([], [], 0, 0, True)
        return _parse_explicit_items([raw_codes])

    return _parse_fallback_text(cleaned)


def set_overlap(
    predicted: set[str],
    expected: set[str],
    *,
    extra_fp: int = 0,
) -> tuple[float, float, float, int, int, int]:
    """Compute ``(precision, recall, f1, tp, fp, fn)`` for two code sets plus any invalid-code false positives."""
    tp = len(predicted & expected)
    fp = len(predicted - expected) + extra_fp
    fn = len(expected - predicted)
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0, 1.0, 1.0, 0, 0, 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if tp > 0 else 0.0
    return precision, recall, f1, tp, fp, fn


def micro_scores(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Compute ``(micro_precision, micro_recall, micro_f1)`` from summed counts across unmasked rows."""
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0, 1.0, 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if tp > 0 else 0.0
    return precision, recall, f1


def score_codes(parsed: ParsedCodes, expected_codes: list[str]) -> dict[str, Any]:
    """Score parsed predictions against gold ICD-10 diagnosis codes at exact-code and 3-character category levels."""
    gold_list = normalized_gold_codes(expected_codes)
    gold_set = set(gold_list)
    pred_set = set(parsed.predicted_codes)

    precision, recall, f1, tp, fp, fn = set_overlap(pred_set, gold_set, extra_fp=parsed.invalid_code_count)

    gold_categories = {code[:3] for code in gold_set}
    pred_categories = {code[:3] for code in pred_set}
    cat_precision, cat_recall, cat_f1, cat_tp, cat_fp, cat_fn = set_overlap(pred_categories, gold_categories)

    return {
        "reward": f1,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "exact_match": fp == 0 and fn == 0 and not parsed.is_empty,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "predicted_count": len(pred_set) + parsed.invalid_code_count,
        "gold_count": len(gold_set),
        "category_f1": cat_f1,
        "category_precision": cat_precision,
        "category_recall": cat_recall,
        "category_tp": cat_tp,
        "category_fp": cat_fp,
        "category_fn": cat_fn,
        "invalid_code_count": parsed.invalid_code_count,
        "duplicate_code_count": parsed.duplicate_code_count,
        "predicted_codes": parsed.predicted_codes,
        "invalid_codes": parsed.invalid_codes,
    }


def aggregate_metrics(tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Compute official CodiEsp micro-P/R/F1, 3-char category micro-P/R/F1, and ``empty_answer_rate``."""
    rows = [row for task in tasks for row in task if not row.get("mask_sample")]
    if not rows:
        return {}

    tp = sum(int(row.get("tp", 0)) for row in rows)
    fp = sum(int(row.get("fp", 0)) for row in rows)
    fn = sum(int(row.get("fn", 0)) for row in rows)
    micro_p, micro_r, micro_f1 = micro_scores(tp, fp, fn)

    cat_tp = sum(int(row.get("category_tp", 0)) for row in rows)
    cat_fp = sum(int(row.get("category_fp", 0)) for row in rows)
    cat_fn = sum(int(row.get("category_fn", 0)) for row in rows)
    cat_p, cat_r, cat_f1 = micro_scores(cat_tp, cat_fp, cat_fn)

    empty_rate = sum(row.get("failure_kind") == EMPTY_ANSWER for row in rows) / len(rows)
    return {
        "micro_f1": micro_f1,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "category_micro_f1": cat_f1,
        "category_micro_precision": cat_p,
        "category_micro_recall": cat_r,
        "empty_answer_rate": empty_rate,
    }


def key_metrics(agent_metrics: dict[str, Any]) -> dict[str, Any]:
    """Headline CodiEsp metrics: official micro-P/R/F1, macro F1, 3-char category F1, and empty answer rate."""
    return {key: agent_metrics[key] for key in KEY_METRICS if key in agent_metrics}
