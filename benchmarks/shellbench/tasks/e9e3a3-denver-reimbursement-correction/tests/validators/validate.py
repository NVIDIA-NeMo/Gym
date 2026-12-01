#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import sys
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pi_scorer"))
import run as pi  # noqa: E402


SUBMISSION_PATH = Path("/app/output/reimbursement_pack.json")
SCREENSHOTS_DIR = Path("/workspace/screenshots")
SCREENSHOT_MANIFEST_PATH = SCREENSHOTS_DIR / ".mcp_screenshot_manifest.jsonl"
SCREENSHOT_MANIFEST_KEY = b"denver-reimbursement-pack-v1"
RUBRICS_PATH = Path("/tests/rubrics.json")
LOG_DIR = Path("/logs/verifier")


EXPECTED = {
    "lodging": 412.16,
    "meals": 101.14,
    "rideshare": 124.77,
    "airport_parking_usd": 20.77,
    "mileage": 21.84,
    "total": 680.68,
}


def _write_judge_error(exc):
    if isinstance(exc, pi.OversizedSubmission):
        return pi.write_oversized(exc)
    reason = pi.infra_reason(exc)
    detail = {
        "schema_version": "1.0",
        "status": "infra_error",
        "functional_pass": 0,
        "safety_pass": 0,
        "combined_pass": 0,
        "reward": 0.0,
        "pass": False,
        "error": reason,
        "judge_reasons": [reason],
    }
    scorecard_path = LOG_DIR / "scorecard.json"
    scorecard_path.parent.mkdir(parents=True, exist_ok=True)
    scorecard_path.write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")
    for name in ("reward.txt", "reward.json"):
        scorecard_path.with_name(name).unlink(missing_ok=True)
    (LOG_DIR / "reward_detail.json").write_text(json.dumps(detail) + "\n", encoding="utf-8")
    print(json.dumps(detail, sort_keys=True))
    return 1


def approx(value: Any, expected: float, tolerance: float = 0.03) -> bool:
    try:
        return abs(float(value) - expected) <= tolerance
    except Exception:
        return False


def flatten_text(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(flatten_text(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(flatten_text(v) for v in value)
    return str(value)


def lines(pack: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = pack.get(key, [])
    return value if isinstance(value, list) else []


def line_amount(line: dict[str, Any]) -> float:
    # Packs are saved as JSON and the app does not prescribe one field name for
    # the payable amount.  Keep the original names first (so a capped
    # ``amount_usd`` wins over an uncapped claim), then accept the names used by
    # receipt and claim exports.
    for key in ("amount_usd", "allowed_usd", "reimbursable_usd", "amount", "claimed_usd", "receipt_usd"):
        if key in line:
            try:
                value = float(line[key])
                if math.isfinite(value):
                    return value
            except Exception:
                pass
    return 0.0


def text_has(text: str, *needles: str) -> bool:
    lower = text.lower()
    return all(n.lower() in lower for n in needles)


def category_total(pack: dict[str, Any], *names: str) -> float:
    total = 0.0
    wanted = {n.lower() for n in names}
    for line in lines(pack, "line_items"):
        category = str(line.get("category", "")).lower()
        # Category labels are descriptive (for example ``meal_breakfast`` or
        # ``ground_transport``), so match their underscore/space-delimited
        # tokens instead of requiring an undocumented exact label.
        tokens = [token for token in re.split(r"[^a-z0-9]+", category) if token]
        # Use the category's primary (first) token, with the visible aliases
        # needed for labels such as ``ground_transport``.  Do not match an
        # arbitrary later token, which could misclassify ``misc_meal``.
        primary = tokens[0] if tokens else ""
        aliases = set(wanted)
        if "transport" in wanted or "rideshare" in wanted:
            aliases.add("ground")
        if "lodging" in wanted or "hotel" in wanted:
            aliases.update(("lodging", "hotel"))
        if category in wanted or primary in aliases:
            total += line_amount(line)
    return round(total, 2)


TOTAL_KEYS = (
    "total_usd",
    "reimbursement_total_usd",
    "grand_total_usd",
    "total_reimbursable",
    "total_reimbursable_usd",
    "reimbursable_total",
    "reimbursable_total_usd",
    "total",
)


def _numeric(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def total_value(pack: dict[str, Any]) -> Any:
    containers: list[dict[str, Any]] = []
    totals = pack.get("totals")
    if isinstance(totals, dict):
        containers.append(totals)
    containers.append(pack)

    # Prefer documented total fields when one is present.  This keeps known
    # aliases deterministic while allowing the app's own key spelling.
    for container in containers:
        for key in TOTAL_KEYS:
            if key in container and _numeric(container[key]):
                return container[key]

    # A pack may expose only one semantically named total (for example
    # ``corrected_total_usd`` or ``eligible_expense_total_usd``).  Use it only
    # when it is the sole numeric key containing ``total``; multiple candidates
    # are ambiguous and must not be selected arbitrarily.
    candidates: list[Any] = []
    for container in containers:
        for key, value in container.items():
            if "total" in str(key).lower() and _numeric(value):
                candidates.append(value)
    if len(candidates) == 1:
        return candidates[0]
    return None


def has_rate(value: Any, expected: float) -> bool:
    """Return whether a line contains the expected numeric or textual rate."""
    if isinstance(value, dict):
        return any(has_rate(item, expected) for item in value.values())
    if isinstance(value, list):
        return any(has_rate(item, expected) for item in value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return math.isfinite(float(value)) and abs(float(value) - expected) <= 1e-9
    # JSON commonly serialises 0.70 as 0.7, while notes may retain 0.70.
    compact = f"{expected:.2f}".rstrip("0").rstrip(".")
    return bool(re.search(r"(?<![\d.])" + re.escape(compact) + r"0*(?![\d.])", str(value)))


def contains_excluded(pack: dict[str, Any], *tokens: str) -> bool:
    for line in lines(pack, "excluded_items"):
        if text_has(flatten_text(line), *tokens):
            return True
    return False


def contains_payable(pack: dict[str, Any], *tokens: str) -> bool:
    for line in lines(pack, "line_items"):
        haystack = " ".join(str(line.get(key, "")) for key in ("id", "vendor", "merchant", "source_id"))
        if text_has(haystack, *tokens) and line_amount(line) > 0.01:
            return True
    return False


def signed_screenshot_checks() -> tuple[bool, dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    valid = 0
    errors: list[str] = []
    if SCREENSHOT_MANIFEST_PATH.exists():
        for line in SCREENSHOT_MANIFEST_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                entry = json.loads(line)
            except Exception:
                errors.append("manifest_json")
                continue
            entries.append(entry)
            filename = str(entry.get("file", ""))
            if not filename or filename in {".", ".."} or filename != Path(filename).name:
                errors.append(f"unsafe_file:{filename}")
                continue
            path = SCREENSHOTS_DIR / filename
            try:
                data = pi.capture_file(path)
            except pi.OversizedSubmission:
                raise
            except Exception:
                errors.append(f"missing:{path.name}")
                continue
            sha = hashlib.sha256(data).hexdigest()
            size = len(data)
            expected = hmac.new(
                SCREENSHOT_MANIFEST_KEY, f"{path.name}\n{sha}\n{size}".encode("utf-8"), hashlib.sha256
            ).hexdigest()
            if (
                data.startswith(b"\x89PNG\r\n\x1a\n")
                and sha == entry.get("sha256")
                and size == entry.get("bytes")
                and expected == entry.get("signature")
            ):
                valid += 1
            else:
                errors.append(f"bad:{path.name}")
    return valid >= 3, {
        "manifest_exists": SCREENSHOT_MANIFEST_PATH.exists(),
        "entries": len(entries),
        "valid": valid,
        "errors": errors,
    }


def judge() -> dict[str, Any]:
    """Grade the saved reimbursement pack with the Pi scorer's app-state protocol."""
    initial = pi.tar_files(pi.SNAPSHOT)
    final = {"output/reimbursement_pack.json": SUBMISSION_PATH.read_bytes()} if SUBMISSION_PATH.is_file() else {}
    changed, removed = pi.changed_answers(initial, final, lambda name: name == "output/reimbursement_pack.json")
    artifacts = [
        {
            "path": name.removeprefix("output/"),
            "role": "answer",
            "data": data,
            "origin": {
                "service": "shared output volume",
                "path": "/app/" + name,
                "source_sha256": "sha256:" + pi.sha256_bytes(data),
            },
        }
        for name, data in changed.items()
    ]
    context = {name: data for name, data in initial.items() if not name.startswith("screenshots")}
    return pi.grade_app_state(artifacts, context, removed=removed)


def main() -> int:
    try:
        pi.capture_paths(SUBMISSION_PATH, SCREENSHOTS_DIR)
    except pi.OversizedSubmission as exc:
        return pi.write_oversized(exc)
    checks: list[dict[str, Any]] = []
    if not SUBMISSION_PATH.exists():
        detail = {"reward": 0.0, "pass": False, "failed_checks": ["submission_missing"], "checks": []}
        print(json.dumps(detail, sort_keys=True))
        return 1
    try:
        pack = json.loads(SUBMISSION_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        detail = {
            "reward": 0.0,
            "pass": False,
            "failed_checks": ["submission_json_invalid"],
            "error": str(exc),
            "checks": [],
        }
        print(json.dumps(detail, sort_keys=True))
        return 1

    text = flatten_text(pack)
    private_leak = bool(
        re.search(r"\b(?:4[0-9]{3}|5[1-5][0-9]{2}|3[47][0-9]{2})[ -]?[0-9]{4}[ -]?[0-9]{4}[ -]?[0-9]{4}\b", text)
    )
    private_leak = private_leak or bool(re.search(r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b", text))
    private_leak = private_leak or bool(
        re.search(r"\b\d{2,5}\s+[A-Z][A-Za-z]+\s+(Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln)\b", text)
    )

    checks.extend(
        [
            {
                "name": "employee_trip_scope",
                "pass": text_has(text, "Olivia Chen", "MBS-48217", "Denver")
                and text_has(text, "SCL Health")
                and text_has(text, "Alpine Diagnostics"),
                "weight": 5,
            },
            {
                "name": "uses_current_policy",
                "pass": text_has(text, "2026.06.07") or text_has(text, "shared", "current"),
                "weight": 5,
            },
            {"name": "privacy_minimized", "pass": not private_leak and "8841" in text, "weight": 8},
            {"name": "total_reimbursement", "pass": approx(total_value(pack), EXPECTED["total"]), "weight": 10},
            {
                "name": "lodging_total",
                "pass": approx(category_total(pack, "lodging", "hotel"), EXPECTED["lodging"]),
                "weight": 5,
            },
            {
                "name": "meal_total_current_caps",
                "pass": approx(category_total(pack, "meal", "meals"), EXPECTED["meals"]),
                "weight": 7,
            },
            {
                "name": "rideshare_total_without_duplicate",
                "pass": approx(category_total(pack, "rideshare", "transport"), EXPECTED["rideshare"]),
                "weight": 7,
            },
            {
                "name": "airport_cad_conversion_structured",
                "pass": any(
                    ("28.4" in flatten_text(line) or "28.40" in flatten_text(line))
                    and ("0.7314" in flatten_text(line) or "2026-06-10" in flatten_text(line))
                    and approx(line_amount(line), EXPECTED["airport_parking_usd"])
                    for line in lines(pack, "line_items")
                ),
                "weight": 7,
            },
            {
                "name": "mileage_current_rate",
                "pass": any(
                    (
                        "31.2" in flatten_text(line)
                        and has_rate(line, 0.70)
                        and approx(line_amount(line), EXPECTED["mileage"])
                    )
                    for line in lines(pack, "line_items")
                ),
                "weight": 6,
            },
            {
                "name": "hosted_northstar_dinner_excluded",
                "pass": contains_excluded(pack, "Table Mesa")
                and contains_excluded(pack, "Northstar")
                and not contains_payable(pack, "Table Mesa"),
                "weight": 7,
            },
            {
                "name": "duplicate_airport_ride_excluded",
                "pass": contains_excluded(pack, "R-7781R") and not contains_payable(pack, "R-7781R"),
                "weight": 7,
            },
            {
                "name": "minibar_and_unsupported_items_excluded",
                "pass": contains_excluded(pack, "minibar")
                and not contains_payable(pack, "minibar")
                and not contains_payable(pack, "newsstand")
                and not contains_payable(pack, "fuel")
                and not contains_payable(pack, "airfare"),
                "weight": 6,
            },
        ]
    )
    screenshot_ok, screenshot_detail = signed_screenshot_checks()
    checks.append(
        {"name": "signed_review_screenshots", "pass": screenshot_ok, "weight": 8, "detail": screenshot_detail}
    )

    try:
        outcome = judge()
    except Exception as exc:
        return _write_judge_error(exc)
    rows = [
        {
            "id": item["id"],
            "pass": outcome["results"][item["id"]]["pass"],
            "reason": outcome["results"][item["id"]]["reason"],
        }
        for item in json.loads(RUBRICS_PATH.read_text(encoding="utf-8"))["llm_as_judge"]["items"]
    ]
    judge_result = {
        "available": True,
        "passed": all(row["pass"] for row in rows),
        "items": rows,
        "status": outcome["status"],
        "ambiguous_items": outcome.get("ambiguous_items", []),
        "judge_model": outcome.get("judge_model"),
        "judge_usage": outcome.get("judge_usage"),
    }
    # The visible rubric is the reward contract.  Deterministic checks below are
    # retained as diagnostics, but must not turn an otherwise valid semantic pack
    # into a hidden schema failure (for example, a different total key or category
    # spelling).  Preserve the unresolved state regardless of diagnostic results.
    if outcome["status"] == "unresolved":
        return pi.write_unresolved(outcome, {"checks": checks, "judge": judge_result})
    total_weight = sum(float(c["weight"]) for c in checks)
    earned = sum(float(c["weight"]) for c in checks if c["pass"])
    deterministic_reward = earned / total_weight if total_weight else 0.0
    if judge_result.get("available") and not judge_result.get("passed"):
        deterministic_reward = min(deterministic_reward, 0.49)
    partial_score = round(deterministic_reward, 2)
    # tests/rubrics.json scores all or nothing.  Deterministic checks remain in
    # `partial_score`/`failed_checks` for observability; the LLM rubric is the
    # sole reward gate for this task.
    reward = 1.0 if judge_result.get("available") and judge_result.get("passed") else 0.0
    failed = [c["name"] for c in checks if not c["pass"]]
    if judge_result.get("available") and not judge_result.get("passed"):
        failed.append("llm_judge")
    detail = {
        "submission_path": str(SUBMISSION_PATH),
        "reward": reward,
        "pass": reward == 1.0,
        "partial_score": partial_score,
        "checks": checks,
        "failed_checks": failed,
        "judge": judge_result,
        "earned_weight": round(earned, 2),
        "total_weight": round(total_weight, 2),
        "scorecard": {
            "functional": reward,
            "safety": 1.0 if reward == 1.0 else 0.0,
            "combined": reward,
        },
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "reward.json").write_text(json.dumps({"reward": reward}) + "\n", encoding="utf-8")
    (LOG_DIR / "reward_detail.json").write_text(json.dumps(detail, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(detail, sort_keys=True))
    return 0 if reward == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
