#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit file-role contracts for noncanonical raw-Kaggle downloads."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


# Optimization competitions can place long route/permutation strings in one
# sample cell. The stdlib's 128 KiB default rejects otherwise valid templates.
csv.field_size_limit(1024 * 1024 * 1024)


ROLE_MANIFEST_VERSION = 1
SUPPORTED_SAMPLE_FORMATS = {"csv", "tsv", "json"}
SUPPORTED_MODES = {
    "supervised",
    "train-only",
    "test-only",
    "reference-driven",
    "sample-only",
}
SUPPORTED_SAMPLE_NORMALIZATIONS = {
    "identity",
    "drop-blank-rows",
    "headerless-single-column",
    "trim-trailing-empty-cells",
}
SUPPORTED_SAMPLE_GENERATIONS = {
    "native",
    "existing",
    "test-row-index",
    "test-columns-plus-target",
}
SYNTHETIC_SAMPLE_PATH = "__generated_sample_submission.csv"
SUPPORTED_OUTPUT_CONTRACTS = {
    "exact-table",
    "binary-probability",
    "probability-matrix",
    "label-list",
    "ctf-flags",
    "rle-pairs",
    "instance-rle-rows",
    "detection-string-5",
    "detection-string-6",
    "detection-string-7",
    "compressed-mask-records",
    "pose-matrices",
}


@dataclass(frozen=True)
class KaggleTaskRoles:
    slug: str
    audit_bucket: str
    sample_submission: str
    sample_format: str
    sample_normalization: str
    mode: str
    train: tuple[str, ...]
    test: tuple[str, ...]
    reference: tuple[str, ...]
    mapping_basis: str
    notes: str = ""
    output_contract: str = "exact-table"
    pass_through_columns: tuple[str, ...] = ()
    sample_generation: str = "native"
    target_column: str = ""
    synthetic_test_path: str = ""
    synthetic_target_columns: tuple[str, ...] = ()
    synthetic_index_column: str = "__row_id"

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["train"] = list(self.train)
        payload["test"] = list(self.test)
        payload["reference"] = list(self.reference)
        payload["pass_through_columns"] = list(self.pass_through_columns)
        payload["synthetic_target_columns"] = list(self.synthetic_target_columns)
        return payload


def _safe_relative(value: str, *, slug: str, field: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise ValueError(f"Unsafe {field} path for {slug}: {value!r}")
    return path


def _as_string_tuple(value: object, *, slug: str, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"Role manifest {field} for {slug} must be a list of paths")
    result = tuple(value)
    if len(result) != len(set(result)):
        raise ValueError(f"Role manifest {field} for {slug} contains duplicate paths")
    for item in result:
        _safe_relative(item, slug=slug, field=field)
    return result


def _as_name_tuple(value: object, *, slug: str, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"Role manifest {field} for {slug} must be a list of names")
    result = tuple(value)
    if len(result) != len(set(result)):
        raise ValueError(f"Role manifest {field} for {slug} contains duplicate names")
    return result


def load_role_manifest(path: Path) -> dict[str, KaggleTaskRoles]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Missing or invalid Kaggle role manifest: {path}") from exc
    if not isinstance(payload, dict) or payload.get("version") != ROLE_MANIFEST_VERSION:
        raise ValueError(f"Kaggle role manifest {path} must have version {ROLE_MANIFEST_VERSION}")
    records = payload.get("tasks")
    if not isinstance(records, list):
        raise ValueError(f"Kaggle role manifest {path} must contain a tasks list")
    result: dict[str, KaggleTaskRoles] = {}
    for raw in records:
        if not isinstance(raw, dict):
            raise ValueError(f"Kaggle role manifest {path} contains a non-object task")
        slug = raw.get("slug")
        if not isinstance(slug, str) or not slug:
            raise ValueError(f"Kaggle role manifest {path} contains a task without a slug")
        if slug in result:
            raise ValueError(f"Duplicate Kaggle role manifest entry: {slug}")
        sample_submission = raw.get("sample_submission")
        if not isinstance(sample_submission, str):
            raise ValueError(f"Role manifest sample_submission for {slug} must be a path")
        _safe_relative(sample_submission, slug=slug, field="sample_submission")
        sample_format = raw.get("sample_format")
        if sample_format not in SUPPORTED_SAMPLE_FORMATS:
            raise ValueError(f"Unsupported sample format for {slug}: {sample_format!r}")
        sample_normalization = raw.get("sample_normalization", "identity")
        if sample_normalization not in SUPPORTED_SAMPLE_NORMALIZATIONS:
            raise ValueError(f"Unsupported sample normalization for {slug}: {sample_normalization!r}")
        sample_generation = raw.get("sample_generation", "native")
        if sample_generation not in SUPPORTED_SAMPLE_GENERATIONS:
            raise ValueError(f"Unsupported sample generation for {slug}: {sample_generation!r}")
        target_column = raw.get("target_column", "")
        if not isinstance(target_column, str):
            raise ValueError(f"Role manifest target_column for {slug} must be a string")
        mode = raw.get("mode")
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported role mode for {slug}: {mode!r}")
        output_contract = raw.get("output_contract", "exact-table")
        if output_contract not in SUPPORTED_OUTPUT_CONTRACTS:
            raise ValueError(f"Unsupported output contract for {slug}: {output_contract!r}")
        audit_bucket = raw.get("audit_bucket")
        mapping_basis = raw.get("mapping_basis")
        notes = raw.get("notes", "")
        if not all(isinstance(item, str) for item in (audit_bucket, mapping_basis, notes)):
            raise ValueError(f"Role manifest text fields for {slug} must be strings")
        synthetic_test_path = raw.get("synthetic_test_path", "")
        synthetic_index_column = raw.get("synthetic_index_column", "__row_id")
        if not isinstance(synthetic_test_path, str) or not isinstance(synthetic_index_column, str):
            raise ValueError(f"Synthetic template fields for {slug} must be strings")
        synthetic_targets = _as_name_tuple(
            raw.get("synthetic_target_columns", []),
            slug=slug,
            field="synthetic_target_columns",
        )
        if sample_generation in {"native", "existing"}:
            if synthetic_test_path or synthetic_targets:
                raise ValueError(f"Existing sample contract for {slug} contains synthetic template fields")
        elif sample_generation == "test-row-index":
            if sample_submission != SYNTHETIC_SAMPLE_PATH:
                raise ValueError(f"Synthetic sample path for {slug} must be {SYNTHETIC_SAMPLE_PATH!r}")
            if sample_format != "csv" or sample_normalization != "identity":
                raise ValueError(f"Synthetic sample contract for {slug} must use identity CSV")
            if not synthetic_test_path or not synthetic_targets:
                raise ValueError(f"Synthetic sample contract for {slug} lacks test path or targets")
            _safe_relative(synthetic_test_path, slug=slug, field="synthetic_test_path")
            if not synthetic_index_column or synthetic_index_column in synthetic_targets:
                raise ValueError(f"Invalid synthetic index column for {slug}")
        elif synthetic_test_path or synthetic_targets:
            raise ValueError(f"Generated test-column contract for {slug} contains row-index fields")
        result[slug] = KaggleTaskRoles(
            slug=slug,
            audit_bucket=audit_bucket,
            sample_submission=sample_submission,
            sample_format=sample_format,
            sample_normalization=sample_normalization,
            mode=mode,
            train=_as_string_tuple(raw.get("train"), slug=slug, field="train"),
            test=_as_string_tuple(raw.get("test"), slug=slug, field="test"),
            reference=_as_string_tuple(raw.get("reference"), slug=slug, field="reference"),
            mapping_basis=mapping_basis,
            notes=notes,
            output_contract=output_contract,
            pass_through_columns=_as_name_tuple(
                raw.get("pass_through_columns", []),
                slug=slug,
                field="pass_through_columns",
            ),
            sample_generation=sample_generation,
            target_column=target_column,
            synthetic_test_path=synthetic_test_path,
            synthetic_target_columns=synthetic_targets,
            synthetic_index_column=synthetic_index_column,
        )
    return result


def validate_task_roles(
    roles: KaggleTaskRoles,
    data_dir: Path,
    marker_names: Iterable[str],
) -> None:
    """Validate role paths without traversing large downloaded directory trees."""
    if roles.sample_generation not in SUPPORTED_SAMPLE_GENERATIONS:
        raise ValueError(f"Unsupported sample generation for {roles.slug}: {roles.sample_generation!r}")
    if roles.sample_normalization not in SUPPORTED_SAMPLE_NORMALIZATIONS:
        raise ValueError(f"Unsupported sample normalization for {roles.slug}: {roles.sample_normalization!r}")
    marker_set = set(marker_names)
    marker_prefixes = {str(PurePosixPath(name).parent) for name in marker_set}
    sample = data_dir / roles.sample_submission
    if roles.sample_generation in {"native", "existing"}:
        if roles.sample_submission not in marker_set or not sample.is_file():
            raise ValueError(
                f"Role manifest sample is absent from the completed download for {roles.slug}: "
                f"{roles.sample_submission}"
            )
        expected_suffix = {"csv": ".csv", "tsv": ".tsv", "json": ".json"}[roles.sample_format]
        if sample.suffix.casefold() != expected_suffix:
            raise ValueError(
                f"Role manifest sample format/path mismatch for {roles.slug}: "
                f"{roles.sample_format} vs {roles.sample_submission}"
            )
    elif roles.sample_format != "csv" or roles.sample_normalization != "identity":
        raise ValueError(f"Generated sample for {roles.slug} must use identity-normalized CSV")
    for field, paths in (
        ("train", roles.train),
        ("test", roles.test),
        ("reference", roles.reference),
    ):
        for relative in paths:
            candidate = data_dir / relative
            if relative not in marker_set and relative not in marker_prefixes:
                prefix = relative.rstrip("/") + "/"
                if not any(name.startswith(prefix) for name in marker_set):
                    raise ValueError(f"Role manifest {field} path is absent from marker for {roles.slug}: {relative}")
            if not candidate.exists():
                raise ValueError(f"Role manifest {field} path is absent from disk for {roles.slug}: {relative}")
    if roles.audit_bucket == "normalize-structured-layout" and (not roles.train or not roles.test):
        raise ValueError(f"Normalized structured task lacks train/test roles: {roles.slug}")
    if roles.mode == "sample-only":
        if roles.train or roles.test or roles.reference:
            raise ValueError(f"Sample-only task has non-sample roles: {roles.slug}")
    elif not (roles.train or roles.test or roles.reference):
        raise ValueError(f"Role manifest has no usable input roles for {roles.slug}")
    if roles.sample_generation == "test-row-index":
        if roles.synthetic_test_path not in roles.test:
            raise ValueError(
                f"Synthetic test path is not declared as test input for {roles.slug}: {roles.synthetic_test_path}"
            )
        if roles.pass_through_columns != (roles.synthetic_index_column,):
            raise ValueError(f"Synthetic task {roles.slug} must preserve only its generated row index")
        _validate_synthetic_headers(roles, data_dir)
    elif roles.sample_generation == "test-columns-plus-target":
        if len(roles.test) != 1 or not roles.train or not roles.target_column:
            raise ValueError(
                f"Generated sample for {roles.slug} requires train data, one test file, and one target column"
            )
        test_path = data_dir / roles.test[0]
        if test_path.suffix.casefold() not in {".csv", ".tsv"}:
            raise ValueError(f"Generated sample test data is not delimited: {roles.slug}")
        test_header = _delimited_header(test_path)
        if roles.target_column in test_header:
            raise ValueError(f"Generated target is already present in test data: {roles.slug}")
        missing = [name for name in roles.pass_through_columns if name not in test_header]
        if missing:
            raise ValueError(
                f"Generated sample for {roles.slug} has unknown pass-through columns: " + ", ".join(missing)
            )
        train_headers = [
            _delimited_header(data_dir / path)
            for path in roles.train
            if (data_dir / path).suffix.casefold() in {".csv", ".tsv"}
        ]
        if not any(roles.target_column in header for header in train_headers):
            raise ValueError(f"Generated target is absent from train data: {roles.slug}")


def _delimiter(path: Path) -> str:
    if path.suffix.casefold() == ".csv":
        return ","
    if path.suffix.casefold() == ".tsv":
        return "\t"
    raise ValueError(f"Synthetic table must be CSV or TSV: {path}")


def _read_header(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8-sig", errors="strict") as stream:
        return next(csv.reader(stream, delimiter=_delimiter(path)), [])


def _validate_synthetic_headers(roles: KaggleTaskRoles, data_dir: Path) -> tuple[Path, list[str]]:
    test_path = data_dir / roles.synthetic_test_path
    test_header = _read_header(test_path)
    if not test_header or len(test_header) != len(set(test_header)):
        raise ValueError(f"Synthetic test header is empty or duplicated for {roles.slug}")
    overlap = [column for column in roles.synthetic_target_columns if column in test_header]
    if overlap:
        raise ValueError(f"Synthetic targets unexpectedly occur in test data for {roles.slug}: {', '.join(overlap)}")
    available_targets: set[str] = set()
    for relative in roles.train:
        train_path = data_dir / relative
        if train_path.is_file() and train_path.suffix.casefold() in {".csv", ".tsv"}:
            available_targets.update(_read_header(train_path))
    missing = [column for column in roles.synthetic_target_columns if column not in available_targets]
    if missing:
        raise ValueError(
            f"Synthetic targets are absent from declared training data for {roles.slug}: {', '.join(missing)}"
        )
    return test_path, test_header


def _synthetic_sample_rows(roles: KaggleTaskRoles, data_dir: Path) -> Iterable[list[str]]:
    test_path, test_header = _validate_synthetic_headers(roles, data_dir)
    yield [roles.synthetic_index_column, *roles.synthetic_target_columns]
    with test_path.open(newline="", encoding="utf-8-sig", errors="strict") as stream:
        reader = csv.reader(stream, delimiter=_delimiter(test_path))
        next(reader, None)
        for row_index, row in enumerate(reader):
            if len(row) != len(test_header):
                raise ValueError(
                    f"Synthetic test row {row_index + 2} has width {len(row)} for "
                    f"{roles.slug}; expected {len(test_header)}"
                )
            yield [str(row_index), *(["0"] * len(roles.synthetic_target_columns))]


def _delimited_header(path: Path) -> list[str]:
    delimiter = _delimited_separator(path)
    with path.open(newline="", encoding="utf-8-sig", errors="strict") as stream:
        header = next(csv.reader(stream, delimiter=delimiter), [])
    if not header:
        raise ValueError(f"Delimited data has no header: {path}")
    return header


def _delimited_separator(path: Path) -> str:
    if path.suffix.casefold() == ".tsv":
        return "\t"
    with path.open(encoding="utf-8-sig", errors="strict", newline="") as stream:
        probe = stream.read(65536)
    try:
        return csv.Sniffer().sniff(probe, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _generated_sample_rows(roles: KaggleTaskRoles, data_dir: Path) -> list[list[str]]:
    test_path = data_dir / roles.test[0]
    delimiter = _delimited_separator(test_path)
    with test_path.open(newline="", encoding="utf-8-sig", errors="strict") as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        test_header = next(reader, [])
        indices = [test_header.index(column) for column in roles.pass_through_columns]
        rows = [[*roles.pass_through_columns, roles.target_column]]
        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(test_header):
                raise ValueError(
                    f"Test data for {roles.slug} has width {len(row)} at line "
                    f"{line_number}; expected {len(test_header)}"
                )
            rows.append([*(row[index] for index in indices), ""])
    return rows


def _validate_generated_sample(roles: KaggleTaskRoles, data_dir: Path) -> int:
    test_path = data_dir / roles.test[0]
    delimiter = _delimited_separator(test_path)
    with test_path.open(newline="", encoding="utf-8-sig", errors="strict") as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        header = next(reader, [])
        if not header:
            raise ValueError(f"Test data for {roles.slug} has no header")
        row_count = 0
        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(
                    f"Test data for {roles.slug} has width {len(row)} at line {line_number}; expected {len(header)}"
                )
            row_count += 1
    if row_count == 0:
        raise ValueError(f"Generated sample submission for {roles.slug} has no data rows")
    return row_count


def sample_rows(roles: KaggleTaskRoles, data_dir: Path) -> list[list[str]]:
    """Return the native sample template through the harness's CSV bridge."""
    if roles.sample_generation == "test-row-index":
        return list(_synthetic_sample_rows(roles, data_dir))
    if roles.sample_generation == "test-columns-plus-target":
        return _generated_sample_rows(roles, data_dir)
    path = data_dir / roles.sample_submission
    if roles.sample_format in {"csv", "tsv"}:
        delimiter = "," if roles.sample_format == "csv" else "\t"
        with path.open(newline="", encoding="utf-8-sig", errors="strict") as stream:
            rows = list(csv.reader(stream, delimiter=delimiter))
        return _normalize_delimited_rows(roles, rows)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"JSON sample submission for {roles.slug} must be a nonempty object")
    return [
        ["task_id", "output_json"],
        *[
            [str(task_id), json.dumps(value, separators=(",", ":"), sort_keys=True)]
            for task_id, value in payload.items()
        ],
    ]


def _normalize_delimited_rows(
    roles: KaggleTaskRoles,
    rows: list[list[str]],
) -> list[list[str]]:
    if roles.sample_normalization == "identity" or not rows:
        return rows
    if roles.sample_normalization == "headerless-single-column":
        if any(len(row) != 1 for row in rows):
            raise ValueError(f"Headerless template for {roles.slug} must contain exactly one column")
        return [["prediction"], *rows]
    if roles.sample_normalization == "drop-blank-rows":
        return [row for row in rows if row]
    normalized: list[list[str]] = []
    for row in rows:
        row = list(row)
        while row and row[-1] == "":
            row.pop()
        normalized.append(row)
    if not normalized:
        return normalized
    return normalized


def validate_sample_template(roles: KaggleTaskRoles, data_dir: Path) -> None:
    """Cheap preflight check that avoids loading large CSV templates in full."""
    if roles.sample_generation == "test-row-index":
        rows = iter(_synthetic_sample_rows(roles, data_dir))
        header = next(rows, [])
        first_row = next(rows, [])
        if not header or not first_row:
            raise ValueError(f"Synthetic sample for {roles.slug} has no data rows")
        return
    if roles.sample_generation == "test-columns-plus-target":
        _validate_generated_sample(roles, data_dir)
        return
    path = data_dir / roles.sample_submission
    if roles.sample_format == "json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not payload:
            raise ValueError(f"JSON sample submission for {roles.slug} must be a nonempty object")
        return
    delimiter = "," if roles.sample_format == "csv" else "\t"
    with path.open(newline="", encoding="utf-8-sig", errors="strict") as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        probe = _normalize_delimited_rows(roles, [next(reader, []), next(reader, [])])
        header = probe[0] if probe else []
        first_row = probe[1] if len(probe) > 1 else []
    if not header or not first_row:
        raise ValueError(f"Sample submission for {roles.slug} has no header or data row")
    if len(first_row) != len(header):
        raise ValueError(f"Sample submission for {roles.slug} has inconsistent first-row width")
    missing_pass_through = [column for column in roles.pass_through_columns if column not in header]
    if missing_pass_through:
        raise ValueError(
            f"Sample submission for {roles.slug} lacks pass-through columns: {', '.join(missing_pass_through)}"
        )


def validate_sample_template_full(roles: KaggleTaskRoles, data_dir: Path) -> int:
    """Validate every native sample row without retaining the full table in memory."""
    if roles.sample_generation == "test-row-index":
        rows = iter(_synthetic_sample_rows(roles, data_dir))
        header = next(rows, [])
        row_count = sum(1 for _ in rows)
        if not header or row_count == 0:
            raise ValueError(f"Synthetic sample for {roles.slug} has no data rows")
        return row_count
    if roles.sample_generation == "test-columns-plus-target":
        return _validate_generated_sample(roles, data_dir)
    path = data_dir / roles.sample_submission
    if roles.sample_format == "json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not payload:
            raise ValueError(f"JSON sample submission for {roles.slug} must be a nonempty object")
        return len(payload)
    delimiter = "," if roles.sample_format == "csv" else "\t"
    if roles.sample_normalization == "headerless-single-column":
        with path.open(newline="", encoding="utf-8-sig", errors="strict") as stream:
            row_count = 0
            for line_number, row in enumerate(csv.reader(stream, delimiter=delimiter), start=1):
                if len(row) != 1:
                    raise ValueError(
                        f"Headerless template for {roles.slug} has width {len(row)} at line {line_number}; expected 1"
                    )
                row_count += 1
        if row_count == 0:
            raise ValueError(f"Sample submission for {roles.slug} has no data rows")
        return row_count
    with path.open(newline="", encoding="utf-8-sig", errors="strict") as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        raw_header = next(reader, [])
        normalized_header = _normalize_delimited_rows(roles, [raw_header])
        header = normalized_header[0] if normalized_header else []
        if not header:
            raise ValueError(f"Sample submission for {roles.slug} has no header")
        missing_pass_through = [column for column in roles.pass_through_columns if column not in header]
        if missing_pass_through:
            raise ValueError(
                f"Sample submission for {roles.slug} lacks pass-through columns: {', '.join(missing_pass_through)}"
            )
        row_count = 0
        for line_number, raw_row in enumerate(reader, start=2):
            normalized = _normalize_delimited_rows(roles, [raw_header, raw_row])
            if len(normalized) < 2:
                continue
            row = normalized[1]
            if len(row) != len(header):
                raise ValueError(
                    f"Sample submission for {roles.slug} has width {len(row)} at "
                    f"line {line_number}; expected {len(header)}"
                )
            row_count += 1
    if row_count == 0:
        raise ValueError(f"Sample submission for {roles.slug} has no data rows")
    return row_count


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("value is not finite")
    return number


def _validate_rle(value: str) -> None:
    if not value.strip():
        return
    tokens = value.split()
    if len(tokens) % 2:
        raise ValueError("RLE must contain start/length pairs")
    numbers = [int(token) for token in tokens]
    if any(number < 0 for number in numbers):
        raise ValueError("RLE values must be nonnegative integers")


def specialized_submission_error(
    roles: KaggleTaskRoles,
    header: list[str],
    rows: list[list[str]],
    sample_rows_value: list[list[str]],
) -> str | None:
    """Return a specialized-format error, or ``None`` when values are valid."""
    contract = roles.output_contract
    if contract == "exact-table":
        return None
    try:
        pass_indices = {header.index(column) for column in roles.pass_through_columns}
        prediction_indices = [index for index in range(len(header)) if index not in pass_indices]
        if not prediction_indices:
            raise ValueError("output contract has no prediction columns")
        if contract == "instance-rle-rows":
            identifier = header.index(roles.pass_through_columns[0])
            allowed = {row[identifier] for row in sample_rows_value[1:] if len(row) > identifier}
            if not rows:
                raise ValueError("instance submission has no data rows")
            if any(row[identifier] not in allowed for row in rows):
                raise ValueError("instance submission contains an unknown identifier")
        for row in rows:
            values = [row[index] for index in prediction_indices]
            if contract in {"probability-matrix", "binary-probability"}:
                numbers = [_finite_float(value) for value in values]
                if any(number < 0 or number > 1 for number in numbers):
                    raise ValueError("probabilities must be between zero and one")
            elif contract in {"label-list", "ctf-flags"}:
                if any(not value.strip() for value in values):
                    raise ValueError("prediction value must not be empty")
            elif contract in {"rle-pairs", "instance-rle-rows"}:
                for value in values:
                    _validate_rle(value)
            elif contract.startswith("detection-string-"):
                group_width = int(contract.rsplit("-", 1)[1])
                for value in values:
                    if not value.strip():
                        continue
                    tokens = value.split()
                    if len(tokens) % group_width:
                        raise ValueError(f"detection string token count is not divisible by {group_width}")
                    for offset in range(0, len(tokens), group_width):
                        group = tokens[offset : offset + group_width]
                        numeric = group if group_width != 6 else group[1:]
                        [_finite_float(token) for token in numeric]
            elif contract == "compressed-mask-records":
                for value in values:
                    if not value.strip():
                        continue
                    tokens = value.split()
                    if len(tokens) % 3:
                        raise ValueError("compressed mask string must contain triples")
                    for offset in range(0, len(tokens), 3):
                        int(tokens[offset])
                        confidence = _finite_float(tokens[offset + 1])
                        if confidence < 0 or confidence > 1 or not tokens[offset + 2]:
                            raise ValueError("compressed mask record is invalid")
            elif contract == "pose-matrices":
                if len(values) != 2:
                    raise ValueError("pose output requires rotation and translation columns")
                rotation = values[0].split(";")
                translation = values[1].split(";")
                if len(rotation) != 9 or len(translation) != 3:
                    raise ValueError("pose output requires a 3x3 rotation and 3-vector translation")
                [_finite_float(value) for value in [*rotation, *translation]]
    except (ValueError, IndexError) as exc:
        return f"specialized output contract {contract} failed: {exc}"
    return None


def write_canonical_sample(roles: KaggleTaskRoles, data_dir: Path, destination: Path) -> None:
    if roles.sample_generation == "test-columns-plus-target":
        test_path = data_dir / roles.test[0]
        delimiter = _delimited_separator(test_path)
        temporary = destination.with_name(f".{destination.name}.tmp")
        with test_path.open(newline="", encoding="utf-8-sig", errors="strict") as source:
            reader = csv.reader(source, delimiter=delimiter)
            test_header = next(reader, [])
            indices = [test_header.index(column) for column in roles.pass_through_columns]
            with temporary.open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output, lineterminator="\n")
                writer.writerow([*roles.pass_through_columns, roles.target_column])
                for line_number, row in enumerate(reader, start=2):
                    if len(row) != len(test_header):
                        raise ValueError(
                            f"Test data for {roles.slug} has width {len(row)} at line "
                            f"{line_number}; expected {len(test_header)}"
                        )
                    writer.writerow([*(row[index] for index in indices), ""])
        temporary.replace(destination)
        return
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream, lineterminator="\n").writerows(sample_rows(roles, data_dir))
    temporary.replace(destination)


def native_submission_path(roles: KaggleTaskRoles, csv_submission: Path) -> Path | None:
    if roles.sample_format == "csv":
        if roles.sample_normalization == "headerless-single-column":
            return csv_submission.with_name(f"{csv_submission.stem}.native.csv")
        return None
    return csv_submission.with_suffix(f".{roles.sample_format}")


def materialize_native_submission(
    roles: KaggleTaskRoles,
    csv_submission: Path,
) -> Path | None:
    """Create the upload-format TSV/JSON artifact beside the durable CSV bridge."""
    destination = native_submission_path(roles, csv_submission)
    if destination is None:
        return None
    with csv_submission.open(newline="", encoding="utf-8-sig", errors="strict") as stream:
        rows = list(csv.reader(stream))
    temporary = destination.with_name(f".{destination.name}.tmp")
    if roles.sample_normalization == "headerless-single-column":
        if not rows or rows[0] != ["prediction"]:
            raise ValueError(f"Headerless CSV bridge has an invalid header for {roles.slug}")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows[1:])
    elif roles.sample_format == "tsv":
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(rows)
    else:
        if not rows or rows[0] != ["task_id", "output_json"]:
            raise ValueError(f"ARC CSV bridge has an invalid header for {roles.slug}")
        payload: dict[str, Any] = {}
        for row_number, row in enumerate(rows[1:], start=2):
            if len(row) != 2:
                raise ValueError(f"ARC CSV bridge has wrong width at row {row_number}")
            try:
                payload[row[0]] = json.loads(row[1])
            except json.JSONDecodeError as exc:
                raise ValueError(f"ARC CSV bridge contains invalid output_json at row {row_number}") from exc
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination
