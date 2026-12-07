#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate raw-Kaggle CSV artifacts, including specialized output contracts."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.shared.kaggle_task_roles import (  # noqa: E402
    KaggleTaskRoles,
    specialized_submission_error,
)


csv.field_size_limit(1024 * 1024 * 1024)
SAMPLE_NAMES = ("sample_submission.csv", "sampleSubmission.csv", "SampleSubmission.csv")


def role_record(path: Path) -> KaggleTaskRoles | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return KaggleTaskRoles(
        slug=raw["slug"],
        audit_bucket=raw["audit_bucket"],
        sample_submission=raw["sample_submission"],
        sample_format=raw["sample_format"],
        sample_normalization=raw.get("sample_normalization", "identity"),
        mode=raw["mode"],
        train=tuple(raw["train"]),
        test=tuple(raw["test"]),
        reference=tuple(raw["reference"]),
        mapping_basis=raw["mapping_basis"],
        notes=raw.get("notes", ""),
        output_contract=raw.get("output_contract", "exact-table"),
        pass_through_columns=tuple(raw.get("pass_through_columns", [])),
        sample_generation=raw.get("sample_generation", "existing"),
        target_column=raw.get("target_column", ""),
    )


def read_csv(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8-sig", errors="strict") as stream:
        return list(csv.reader(stream))


def looks_like_sample(stem: str) -> bool:
    name = re.sub(r"[^a-z]", "", stem.lower())
    return "sample" in name and any(word in name for word in ("submission", "submit", "solution"))


def find_sample(data_dir: Path) -> Path:
    """Exact Kaggle names first, else the single CSV named like a sample submission."""
    for name in SAMPLE_NAMES:
        if (data_dir / name).is_file():
            return data_dir / name
    candidates = sorted(
        path
        for path in data_dir.iterdir()
        if path.suffix.lower() == ".csv" and path.is_file() and looks_like_sample(path.stem)
    )
    preferred = [path for path in candidates if "submi" in path.stem.lower()] or candidates
    if len(preferred) == 1:
        return preferred[0]
    if preferred:
        names = ", ".join(path.name for path in preferred)
        raise ValueError(f"Ambiguous sample submission CSVs: {names}")
    raise ValueError("Sample submission CSV not found")


def read_header(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8-sig", errors="strict") as stream:
        return next(csv.reader(stream), [])


def validate(data_dir: Path, submission: Path) -> None:
    sample = find_sample(data_dir)
    expected = read_csv(sample)
    actual = read_csv(submission)
    if not expected or not actual:
        raise ValueError("Sample or generated submission is empty")
    if actual[0] != expected[0]:
        raise ValueError(f"Submission header mismatch: expected {expected[0]!r}, got {actual[0]!r}")
    roles = role_record(data_dir / "_kaggle_role_manifest.json")
    variable_rows = roles is not None and roles.output_contract == "instance-rle-rows"
    if not variable_rows and len(actual) != len(expected):
        raise ValueError(f"Submission row-count mismatch: expected {len(expected) - 1}, got {len(actual) - 1}")
    width = len(expected[0])
    if any(len(row) != width for row in actual[1:]):
        raise ValueError("Submission contains a row with the wrong column count")

    if roles is not None and (roles.pass_through_columns or roles.sample_generation == "test-columns-plus-target"):
        pass_indices = {expected[0].index(column) for column in roles.pass_through_columns}
    else:
        pass_indices = {0}
        try:
            test_columns = set(read_header(data_dir / "test.csv"))
            inferred = {index for index, column in enumerate(expected[0]) if column in test_columns}
            # Some test.csv files also carry the target as a placeholder column. If every
            # sample column is in test.csv, nothing would be left to predict: keep the ID only.
            if inferred and len(inferred) < len(expected[0]):
                pass_indices = inferred
        except (OSError, UnicodeError, csv.Error):
            pass
    if not variable_rows:
        for row_number, (expected_row, actual_row) in enumerate(zip(expected[1:], actual[1:]), start=2):
            if any(expected_row[index] != actual_row[index] for index in pass_indices):
                raise ValueError(f"Submission identifier/pass-through values differ at row {row_number}")
    if roles is not None:
        error = specialized_submission_error(roles, actual[0], actual[1:], expected)
        if error is not None:
            raise ValueError(error)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--submission", required=True, type=Path)
    args = parser.parse_args()
    try:
        validate(args.data_dir, args.submission)
    except (OSError, UnicodeError, csv.Error, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print("Submission is valid.")


if __name__ == "__main__":
    main()
