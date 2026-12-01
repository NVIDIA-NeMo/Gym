"""Verifier for b6e11d-calculate-total-shipping-emissions."""

from __future__ import annotations

import json
import os
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pytest


WORKSPACE = Path(os.environ.get("CLAWBENCH_WORKSPACE", "/app"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", str(WORKSPACE / "output")))
EXPECTED = Path(__file__).resolve().parent / "expected" / "expected_totals.json"
OUTPUT_NAME = "logistics_emissions_2026.json"
EXPECTED_KEYS = {
    "company_name",
    "reporting_year",
    "unit",
    "period_start",
    "period_end",
    "total_emissions",
    "category_totals",
}


def _decimal(value: Any, field: str) -> Decimal:
    try:
        return Decimal(str(value)).quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError) as exc:
        raise AssertionError(f"{field} must be a decimal value, got {value!r}") from exc


def _resolve_output_path(name: str) -> Path:
    for candidate in (OUTPUT_DIR / name, WORKSPACE / name, WORKSPACE / "output" / name):
        if candidate.exists():
            return candidate
    return OUTPUT_DIR / name


@pytest.fixture(scope="module")
def expected() -> dict[str, Any]:
    return json.loads(EXPECTED.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def output() -> dict[str, Any]:
    path = _resolve_output_path(OUTPUT_NAME)
    assert path.exists(), f"{OUTPUT_NAME} not written"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict), f"{OUTPUT_NAME} must be a JSON object"
    return payload


def test_required_schema_fields(output):
    missing = EXPECTED_KEYS - set(output)
    assert not missing, f"missing required keys: {sorted(missing)}"
    extra = set(output) - EXPECTED_KEYS
    assert not extra, f"unexpected keys in final JSON: {sorted(extra)}"
    assert isinstance(output.get("category_totals"), dict), "category_totals must be an object"


@pytest.mark.parametrize(
    "key",
    ["company_name", "reporting_year", "unit", "period_start", "period_end"],
)
def test_metadata_fields(output, expected, key):
    assert output.get(key) == expected.get(key), f"{key} expected {expected.get(key)!r}, got {output.get(key)!r}"


def test_category_set_is_exact(output, expected):
    assert set(output["category_totals"]) == set(expected["category_totals"]), (
        f"category_totals keys expected {sorted(expected['category_totals'])}, got {sorted(output['category_totals'])}"
    )


@pytest.mark.parametrize(
    "category",
    [
        "parcel",
        "ltl_freight",
        "ocean_freight",
        "air_freight",
        "last_mile_courier",
        "warehousing_energy",
    ],
)
def test_category_total_exact(output, expected, category):
    actual = _decimal(output["category_totals"].get(category), f"category_totals.{category}")
    wanted = _decimal(expected["category_totals"][category], f"expected.category_totals.{category}")
    assert actual == wanted, (
        f"{category} expected {wanted}, got {actual}; recompute from source documents, "
        "not from workbook summary formulas, offsets, forecasts, or duplicate carrier files"
    )


def test_total_emissions_exact(output, expected):
    actual = _decimal(output.get("total_emissions"), "total_emissions")
    wanted = _decimal(expected["total_emissions"], "expected.total_emissions")
    assert actual == wanted, f"total_emissions expected {wanted}, got {actual}"


def test_categories_sum_to_total(output):
    category_sum = sum(_decimal(value, f"category_totals.{key}") for key, value in output["category_totals"].items())
    total = _decimal(output["total_emissions"], "total_emissions")
    assert category_sum == total, f"category totals sum to {category_sum}, but total_emissions is {total}"


def test_common_wrong_totals_rejected(output, expected):
    actual = _decimal(output.get("total_emissions"), "total_emissions")
    wrong_matches = [
        name
        for name, value in expected.get("trap_totals", {}).items()
        if actual == _decimal(value, f"trap_totals.{name}")
    ]
    assert not wrong_matches, (
        f"total_emissions matches known incorrect total(s): {wrong_matches}; "
        "exclude prior-year records, duplicates, offsets, forecasts, stale summaries, "
        "unapproved intern additions, market-based portal exports, and invalid workbook "
        "summary totals"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-p", "no:cacheprovider", "-rA"]))
