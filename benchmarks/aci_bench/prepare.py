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

"""Prepare the ACI-Bench test encounters for NeMo Gym.

Each encounter is a doctor-patient dialogue and the clinical note written for it. The three test sets (120
encounters) are read from the ACI-Bench repository at a pinned commit and verified by checksum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import uuid
from pathlib import Path
from typing import Any


if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from resources_servers.aci_bench.task_data import TaskData


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_PATH = DATA_DIR / "aci_bench_benchmark.jsonl"

BENCHMARK_NAME = "aci_bench"
SOURCE_REPOSITORY = "https://github.com/wyim/aci-bench"
SOURCE_REVISION = "e75b383172195414a7a68843ec4876e83e5409f7"  # pragma: allowlist secret
SOURCE_URL = "https://raw.githubusercontent.com/wyim/aci-bench/{revision}/data/challenge_data_json/{filename}"

# The three test sets, in the order the MedHELM ACI-Bench scenario reads them, with the SHA-256 of each file at
# SOURCE_REVISION.
TEST_SETS: dict[str, tuple[str, str]] = {
    "test1": (
        "clinicalnlp_taskB_test1_full.json",
        "8ac8782e027b410a25d909f862124b2ed8827bfb64e62833bed9704c3d02dd69",  # pragma: allowlist secret
    ),
    "test3": (
        "clef_taskC_test3_full.json",
        "e68472c6015566b35289c16ae30659d72180055f0e9432d8e357d74b204e8a19",  # pragma: allowlist secret
    ),
    "test2": (
        "clinicalnlp_taskC_test2_full.json",
        "22eac3d9b12dd657c1034737473c426b7d8e0afe67397f5b40a2cd300b1a0e2c",  # pragma: allowlist secret
    ),
}
ENCOUNTERS_PER_TEST_SET = 40


def _read_source(source_dir: Path | None, filename: str, revision: str) -> bytes:
    if source_dir is not None:
        return (source_dir / filename).read_bytes()
    url = SOURCE_URL.format(revision=revision, filename=filename)
    with urllib.request.urlopen(url, timeout=120) as reply:  # noqa: S310 - https on a fixed host
        return reply.read()


def _load_test_set(content: bytes, filename: str, expected_sha256: str | None) -> list[dict[str, Any]]:
    if expected_sha256 is not None:
        actual_sha256 = hashlib.sha256(content).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(f"{filename} has SHA-256 {actual_sha256}, expected {expected_sha256}")
    encounters = json.loads(content)["data"]
    if len(encounters) != ENCOUNTERS_PER_TEST_SET:
        raise ValueError(f"{filename} has {len(encounters)} encounters, expected {ENCOUNTERS_PER_TEST_SET}")
    return encounters


def to_gym_row(encounter: dict[str, Any], test_set: str) -> dict[str, Any]:
    """One benchmark row: the template fields the prompt and the verifier read, and the row's provenance."""
    encounter_id, dialogue, reference_note = encounter.get("file"), encounter.get("src"), encounter.get("tgt")
    for name, value in (("file", encounter_id), ("src", dialogue), ("tgt", reference_note)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"encounter in {test_set} has no usable {name!r} field")
    row = {
        "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{BENCHMARK_NAME}/{encounter_id}")),
        "task_id": encounter_id,
        "encounter_id": encounter_id,
        "test_set": test_set,
        "dialogue": dialogue,
        "reference_note": reference_note,
    }
    TaskData.model_validate(row)
    return row


def prepare(
    output: str | Path = OUTPUT_PATH,
    source_dir: str | Path | None = None,
    *,
    revision: str = SOURCE_REVISION,
) -> Path:
    """Write the benchmark JSONL and return its path.

    ``source_dir`` is a local copy of the repository's ``data/challenge_data_json`` folder; without it the files
    are downloaded at ``revision``. Checksums are checked for the pinned revision only.
    """
    if revision != SOURCE_REVISION:
        print(f"Reading revision {revision}, not the pinned {SOURCE_REVISION}: checksums are not checked.")
    source = Path(source_dir).expanduser() if source_dir is not None else None
    rows: list[dict[str, Any]] = []
    for test_set, (filename, sha256) in TEST_SETS.items():
        content = _read_source(source, filename, revision)
        expected_sha256 = sha256 if revision == SOURCE_REVISION else None
        rows.extend(
            to_gym_row(encounter, test_set) for encounter in _load_test_set(content, filename, expected_sha256)
        )
    encounter_ids = [row["encounter_id"] for row in rows]
    if len(set(encounter_ids)) != len(encounter_ids):
        raise ValueError("encounter IDs are not unique across the test sets")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".jsonl.tmp")
    with partial.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.replace(output)
    print(f"Wrote {len(rows)} {BENCHMARK_NAME} rows to {output}")
    return output


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "-o", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--source-dir",
        "-d",
        type=Path,
        default=None,
        help="Local copy of the repository's data/challenge_data_json folder; downloads when omitted.",
    )
    parser.add_argument("--revision", default=SOURCE_REVISION, help="ACI-Bench repository commit")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    prepare(output=args.output, source_dir=args.source_dir, revision=args.revision)
