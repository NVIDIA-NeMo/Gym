#!/usr/bin/env python3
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
"""Download stable, minimal LabBench2 question snapshots from Hugging Face."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.labbench2_pdf.data_utils import (
    DEFAULT_QUESTIONS_DIR,
    QUESTION_FIELDS,
    SUPPORTED_BENCHMARKS,
    load_questions,
)


DEFAULT_HF_REPO_ID = "EdisonScientific/labbench2"
# Follow upstream by default; callers can still request a specific revision.
DEFAULT_HF_REVISION = "main"


@dataclass(frozen=True, slots=True)
class QuestionDownloadOptions:
    output_dir: Path = DEFAULT_QUESTIONS_DIR
    benchmarks: tuple[str, ...] = SUPPORTED_BENCHMARKS
    repo_id: str = DEFAULT_HF_REPO_ID
    revision: str | None = DEFAULT_HF_REVISION
    overwrite: bool = False


def _read_manifest(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _can_reuse(options: QuestionDownloadOptions, output_dir: Path) -> bool:
    manifest = _read_manifest(output_dir / "source_manifest.json")
    if manifest is None:
        return False
    if manifest.get("repo_id") != options.repo_id or manifest.get("revision") != options.revision:
        return False
    try:
        rows = load_questions(output_dir, options.benchmarks)
    except (FileNotFoundError, OSError, ValueError):
        return False
    expected = manifest.get("configs") or {}
    return all(expected.get(benchmark) == len(rows[benchmark]) for benchmark in options.benchmarks)


def _load_hf_rows(repo_id: str, benchmark: str, revision: str | None) -> Any:
    try:
        from datasets import load_dataset
        from datasets.exceptions import DatasetNotFoundError
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
    except ImportError as exc:  # pragma: no cover - root Gym environment includes datasets
        raise RuntimeError("question download requires the Gym `datasets` dependency") from exc
    access_help = (
        f"Unable to download {repo_id}/{benchmark} (revision {revision!r}). "
        "Verify the repository and revision exist. For this gated dataset, sign in at "
        f"https://huggingface.co/datasets/{repo_id} and accept its access terms, then "
        "export HF_TOKEN with a read token from that account (including gated-repository "
        "access if using a fine-grained token), or authenticate with `hf auth login`. "
        "Alternatively, provide a local question snapshot to prepare_data.py with --questions-dir "
        "(Gym: +prepare_script_args.questions_dir=/absolute/path/to/questions)."
    )
    try:
        return load_dataset(repo_id, benchmark, split="train", revision=revision, token=os.environ.get("HF_TOKEN"))
    except (DatasetNotFoundError, GatedRepoError) as exc:
        raise RuntimeError(access_help) from exc
    except HfHubHTTPError as exc:
        if exc.response is not None and exc.response.status_code in {401, 403}:
            raise RuntimeError(access_help) from exc
        raise


def _write_snapshot(path: Path, rows: Any) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for source_row in rows:
            missing = [field for field in QUESTION_FIELDS if field not in source_row]
            if missing:
                raise ValueError(f"Hugging Face row is missing fields {missing}")
            row = {field: source_row[field] for field in QUESTION_FIELDS}
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def download_questions(options: QuestionDownloadOptions) -> dict[str, Any]:
    output_dir = options.output_dir.expanduser().resolve()
    if len(set(options.benchmarks)) != len(options.benchmarks):
        raise ValueError("benchmarks must be unique")
    unsupported = sorted(set(options.benchmarks) - set(SUPPORTED_BENCHMARKS))
    if unsupported:
        raise ValueError(f"unsupported benchmarks: {unsupported}")
    if not options.overwrite and _can_reuse(options, output_dir):
        manifest = _read_manifest(output_dir / "source_manifest.json")
        assert manifest is not None
        print(f"Reusing question snapshot at {output_dir}", flush=True)
        return manifest

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=".labbench2-questions-", dir=output_dir.parent))
    try:
        counts: dict[str, int] = {}
        for benchmark in options.benchmarks:
            print(f"[{benchmark}] Downloading questions from {options.repo_id}...", flush=True)
            rows = _load_hf_rows(options.repo_id, benchmark, options.revision)
            counts[benchmark] = _write_snapshot(temporary_dir / f"{benchmark}.jsonl", rows)

        # Validate all snapshots together before replacing a previously usable cache.
        load_questions(temporary_dir, options.benchmarks)
        manifest = {
            "schema_version": "labbench2_question_snapshot.v1",
            "repo_id": options.repo_id,
            "revision": options.revision,
            "exported_at": datetime.now(UTC).isoformat(),
            "fields": list(QUESTION_FIELDS),
            "configs": counts,
        }
        (temporary_dir / "source_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        for benchmark in options.benchmarks:
            os.replace(temporary_dir / f"{benchmark}.jsonl", output_dir / f"{benchmark}.jsonl")
        os.replace(temporary_dir / "source_manifest.json", output_dir / "source_manifest.json")
        return manifest
    finally:
        shutil.rmtree(temporary_dir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_QUESTIONS_DIR)
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=SUPPORTED_BENCHMARKS,
        default=list(SUPPORTED_BENCHMARKS),
    )
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_HF_REVISION)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        manifest = download_questions(
            QuestionDownloadOptions(
                output_dir=args.output_dir,
                benchmarks=tuple(args.benchmarks),
                repo_id=args.repo_id,
                revision=args.revision,
                overwrite=args.overwrite,
            )
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Prepared {sum(manifest['configs'].values())} questions at {args.output_dir}")


if __name__ == "__main__":
    main()
