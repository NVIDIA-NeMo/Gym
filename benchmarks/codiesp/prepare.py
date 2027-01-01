# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the CodiEsp-D ICD-10 diagnosis coding benchmark for NeMo Gym.

Downloads the pinned CodiEsp v1.4 release from Zenodo (record 3837305, CC BY 4.0), verifies its SHA-256 checksum,
and builds deterministic JSONL task files for the official ``test`` (250 cases, 2,842 codes; default benchmark split),
``dev`` (250 cases, 2,677 codes), or ``train`` (500 cases, 5,639 codes) splits in either the release's shipped
English translation (``--language en``, default, matching Nemotron Health Pulse) or original Spanish (``--language es``).
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any


if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from resources_servers.codiesp.task_data import TaskData, normalize_icd10_code


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_PATH = DATA_DIR / "codiesp_benchmark.jsonl"
SOURCE_DIR = DATA_DIR / "source"

BENCHMARK_NAME = "codiesp"
ZENODO_RECORD_ID = "3837305"
SOURCE_FILE = "codiesp.zip"
SOURCE_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}/files/{SOURCE_FILE}/content"
SOURCE_SHA256 = "52b290233906a2eb589ac7b1d9429adeac88f6a9cae8b0d3c180504afbe61688"  # pragma: allowlist secret
ARCHIVE_ROOT = "final_dataset_v4_to_publish"
DOWNLOAD_ATTEMPTS = 3

DEFAULT_SPLIT = "test"
DEFAULT_LANGUAGE = "en"
VALID_SPLITS = ("test", "dev", "train")
VALID_LANGUAGES = ("en", "es")
LANGUAGE_FOLDERS: dict[str, str] = {
    "en": "text_files_en",
    "es": "text_files",
}
EXPECTED_CASE_COUNTS: dict[str, int] = {
    "test": 250,
    "dev": 250,
    "train": 500,
}
EXPECTED_CODE_COUNTS: dict[str, int] = {
    "test": 2842,
    "dev": 2677,
    "train": 5639,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_path(record_id: str = ZENODO_RECORD_ID) -> Path:
    """Where the downloaded Zenodo archive is cached: one folder per record ID."""
    return SOURCE_DIR / record_id / SOURCE_FILE


def default_output_path(split: str = DEFAULT_SPLIT, language: str = DEFAULT_LANGUAGE) -> Path:
    """Default JSONL output path: ``codiesp_benchmark.jsonl`` for canonical English test, split-named otherwise."""
    if split == DEFAULT_SPLIT and language == DEFAULT_LANGUAGE:
        return OUTPUT_PATH
    if language == DEFAULT_LANGUAGE:
        return DATA_DIR / f"{BENCHMARK_NAME}_{split}.jsonl"
    return DATA_DIR / f"{BENCHMARK_NAME}_{split}_{language}.jsonl"


def fetch_archive(target: Path | None = None, *, url: str = SOURCE_URL, verify_checksum: bool = True) -> Path:
    """Download the pinned Zenodo v1.4 archive unless a verified local copy is already present."""
    target = archive_path() if target is None else target
    if target.is_file():
        if not verify_checksum:
            return target
        actual = _sha256(target)
        if actual == SOURCE_SHA256:
            return target
        raise ValueError(f"Cached archive {target} has SHA-256 {actual}, expected {SOURCE_SHA256}")

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".zip.tmp")
    request = urllib.request.Request(url, headers={"User-Agent": "nemo-gym-codiesp-prepare"})
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=300) as reply, partial.open("wb") as stream:  # noqa: S310
                for block in iter(lambda: reply.read(1 << 20), b""):
                    stream.write(block)
            break
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError):
            partial.unlink(missing_ok=True)
            if attempt == DOWNLOAD_ATTEMPTS:
                raise
            time.sleep(2 * attempt)

    if verify_checksum:
        actual = _sha256(partial)
        if actual != SOURCE_SHA256:
            partial.unlink(missing_ok=True)
            raise ValueError(f"Downloaded archive has SHA-256 {actual}, expected {SOURCE_SHA256}")
    partial.replace(target)
    return target


def to_gym_row(
    case_id: str,
    clinical_case: str,
    expected_codes: list[str],
    *,
    split: str = DEFAULT_SPLIT,
    language: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Construct and validate one CodiEsp-D benchmark row."""
    row = {
        "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{BENCHMARK_NAME}/{split}/{language}/{case_id}")),
        "task_id": case_id,
        "case_id": case_id,
        "split": split,
        "language": language,
        "clinical_case": clinical_case,
        "expected_codes": expected_codes,
    }
    TaskData.model_validate(row)
    return row


def load_rows(
    archive: Path,
    *,
    split: str = DEFAULT_SPLIT,
    language: str = DEFAULT_LANGUAGE,
) -> list[dict[str, Any]]:
    """Read CodiEsp-D diagnosis coding tasks for ``split`` and ``language`` in sorted case-ID order."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; expected one of {VALID_SPLITS}")
    if language not in LANGUAGE_FOLDERS:
        raise ValueError(f"Unsupported language {language!r}; expected one of {VALID_LANGUAGES}")

    tsv_member = f"{ARCHIVE_ROOT}/{split}/{split}D.tsv"
    text_folder = f"{ARCHIVE_ROOT}/{split}/{LANGUAGE_FOLDERS[language]}"

    codes_by_case: dict[str, list[str]] = {}
    with zipfile.ZipFile(archive) as zf:
        try:
            tsv_text = zf.read(tsv_member).decode("utf-8")
        except KeyError as error:
            raise ValueError(f"{archive} is missing expected diagnosis annotation file {tsv_member}") from error

        for line_number, line in enumerate(tsv_text.splitlines(), start=1):
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                raise ValueError(f"Malformed row at {tsv_member}:{line_number}: {line!r}")
            case_id = parts[0].strip()
            raw_code = parts[1].strip()
            canonical = normalize_icd10_code(raw_code)
            if not case_id or canonical is None:
                raise ValueError(
                    f"Unexpected CodiEsp-D entry at {tsv_member}:{line_number}: {case_id!r}, {raw_code!r}"
                )
            bucket = codes_by_case.setdefault(case_id, [])
            if canonical not in bucket:
                bucket.append(canonical)

        rows: list[dict[str, Any]] = []
        for case_id in sorted(codes_by_case):
            text_member = f"{text_folder}/{case_id}.txt"
            try:
                clinical_case = zf.read(text_member).decode("utf-8").strip()
            except KeyError as error:
                raise ValueError(f"{archive} is missing clinical case text {text_member}") from error
            if not clinical_case:
                raise ValueError(f"Clinical case text {text_member} is empty")
            rows.append(
                to_gym_row(
                    case_id,
                    clinical_case,
                    codes_by_case[case_id],
                    split=split,
                    language=language,
                )
            )
    return rows


def prepare(
    output: str | Path | None = None,
    archive: str | Path | None = None,
    *,
    split: str = DEFAULT_SPLIT,
    language: str = DEFAULT_LANGUAGE,
    verify_checksum: bool = True,
) -> Path:
    """Write the CodiEsp-D JSONL task file for ``split`` and ``language`` and return its path."""
    source = Path(archive).expanduser() if archive is not None else fetch_archive(verify_checksum=verify_checksum)
    if verify_checksum:
        actual_sha256 = _sha256(source)
        if actual_sha256 != SOURCE_SHA256:
            raise ValueError(f"{source} has SHA-256 {actual_sha256}, expected {SOURCE_SHA256}")

    rows = load_rows(source, split=split, language=language)
    expected_cases = EXPECTED_CASE_COUNTS[split]
    expected_total_codes = EXPECTED_CODE_COUNTS[split]
    actual_total_codes = sum(len(row["expected_codes"]) for row in rows)
    if verify_checksum:
        if len(rows) != expected_cases:
            raise ValueError(f"{source} has {len(rows)} cases in split {split!r}, expected {expected_cases}")
        if actual_total_codes != expected_total_codes:
            raise ValueError(
                f"{source} has {actual_total_codes} diagnosis codes in split {split!r}, expected {expected_total_codes}"
            )
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("case IDs are not unique")

    target = default_output_path(split=split, language=language) if output is None else Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".jsonl.tmp")
    with partial.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.replace(target)
    print(f"Wrote {len(rows)} {BENCHMARK_NAME} ({split}, {language}; {actual_total_codes} codes) rows to {target}")
    return target


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "-o", type=Path, default=None)
    parser.add_argument(
        "--archive",
        "-a",
        type=Path,
        default=None,
        help="Local copy of codiesp.zip (Zenodo record 3837305, v1.4); downloads when omitted.",
    )
    parser.add_argument(
        "--split",
        choices=VALID_SPLITS,
        default=DEFAULT_SPLIT,
        help="CodiEsp split to prepare: test (250 benchmark cases, default), dev (250 cases), or train (500 cases).",
    )
    parser.add_argument(
        "--language",
        choices=VALID_LANGUAGES,
        default=DEFAULT_LANGUAGE,
        help="Clinical case language: en (shipped English translation, default) or es (original Spanish).",
    )
    parser.add_argument(
        "--no-verify-checksum",
        action="store_true",
        help="Skip SHA-256 and exact count verification for custom/local archives.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_args()
    prepare(
        arguments.output,
        arguments.archive,
        split=arguments.split,
        language=arguments.language,
        verify_checksum=not arguments.no_verify_checksum,
    )
