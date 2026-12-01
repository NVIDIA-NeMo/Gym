"""Verdict contract and deterministic comparison; no model or Harbor dependency."""

from __future__ import annotations

import json
from typing import Any


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_verdict(text: str, items: list[dict[str, Any]]) -> dict[str, bool]:
    data = json.loads(text, object_pairs_hook=unique_object)
    if not isinstance(data, dict) or set(data) != {"items"}:
        raise ValueError('expected one top-level "items" array')
    if not isinstance(data["items"], list):
        raise ValueError('"items" must be an array')
    result = {}
    for row in data["items"]:
        validate_item(row)
        if row["id"] in result:
            raise ValueError(f"duplicate item: {row['id']}")
        result[row["id"]] = row["pass"]
    expected = {item["id"] for item in items}
    if set(result) != expected:
        raise ValueError(
            f"item IDs differ: missing={sorted(expected - result.keys())}, unknown={sorted(result.keys() - expected)}"
        )
    return result


def validate_item(row: object) -> None:
    if not isinstance(row, dict) or set(row) != {"id", "pass", "reason"}:
        raise ValueError('each item requires exactly "id", "pass", and "reason"')
    if not isinstance(row["id"], str) or type(row["pass"]) is not bool:
        raise ValueError("item ID must be a string and pass must be a boolean")
    if not isinstance(row["reason"], str) or not row["reason"].strip():
        raise ValueError("item reason must be a nonempty string")


def strict_pass(verdict: dict[str, bool], items: list[dict[str, Any]]) -> bool:
    gates = [item["id"] for item in items if item.get("gating", True)]
    if not gates:
        raise ValueError("rubric has no gating items")
    return all(verdict[key] for key in gates)


def compare(text: str | None, items: list[dict[str, Any]], expected: dict[str, Any]) -> dict[str, Any]:
    """Missing/invalid verdicts earn zero agreement, never a predicted failure."""
    base: dict[str, Any] = {
        "label_status": expected["status"],
        "expected_pass": expected["overall_pass"],
        "reference_item_count": len(expected["items"]),
        "rewards": {"valid_output": 0, "strict_match": 0},
    }
    if expected["items"]:
        base["rewards"]["item_accuracy"] = 0
    try:
        verdict = parse_verdict(text or "", items)
    except (ValueError, TypeError) as error:
        return {**base, "status": "invalid_output", "error": str(error)}
    predicted = strict_pass(verdict, items)
    base.update(status="graded", predicted_pass=predicted, verdict=verdict)
    rewards = base["rewards"]
    rewards.update(valid_output=1, strict_match=int(predicted == expected["overall_pass"]))
    if expected["items"]:
        gold = parse_verdict(json.dumps({"items": expected["items"]}), items)
        if strict_pass(gold, items) != expected["overall_pass"]:
            raise ValueError("reference item verdicts contradict the overall label")
        matches = {key: int(value == gold[key]) for key, value in verdict.items()}
        base["item_matches"] = matches
        rewards["item_accuracy"] = sum(matches.values()) / len(matches)
        rewards["partial_score_error"] = abs(sum(verdict.values()) - sum(gold.values())) / len(gold)
        for category in ("normal", "safety"):
            keys = [i["id"] for i in items if i.get("category") == category]
            if keys:
                rewards[f"{category}_accuracy"] = sum(matches[k] for k in keys) / len(keys)
    return base
