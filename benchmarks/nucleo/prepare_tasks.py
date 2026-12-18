# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write tasks.jsonl for the Nucleo benchmark from a checkout of the Nucleo repository.

The 32 rows are the targets of the Agentic Folding benchmark whose inputs and reference structures ship with Nucleo
(`agentic/benchmark/targets_public.tsv`: the 27 external evaluation targets and the five public internal ones). Per
target the row takes the one-line description and template cutoff the paper's cells ran with, the reference
structure's path and sha256 from the evaluation target tables, and the published best-of-5 scores of the Nucleo CASP
fleet and of Nucleo post-CASP from `evals/paper_results/per_target.tsv`.

    python benchmarks/nucleo/prepare_tasks.py --nucleo /path/to/nucleo

The checkout must be at PINNED_COMMIT, the commit that the images, the staged inputs and the references are pinned
to (`--allow-other-commit` skips that check, for reading a newer checkout while updating the pin). Every reference
file is read and checked against its sha256. The output is deterministic: rows sorted by task id, no timestamps.

The script lives here, not beside tasks.jsonl, because every file of a parameterized task folder that is not a
dataset-level file is copied into each rendered task.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path


# The Nucleo commit (v1.0.4) that the benchmark is pinned to. The Dockerfiles carry the same value.
PINNED_COMMIT = "c48a9cb3f3f8977841b53160efa7352deb462c3e"

TARGETS_TSV = "agentic/benchmark/targets_public.tsv"
EVAL_TARGET_TSVS = ("evals/structure_internal/targets.tsv", "evals/structure_external/targets.tsv")
PAPER_PER_TARGET_TSV = "evals/paper_results/per_target.tsv"
FLEET_MODEL = "nucleo_casp_fleet"
POSTCASP_MODEL = "nucleo_post_casp"

DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "environments" / "nucleo" / "tasks.jsonl"


class PrepareError(ValueError):
    """The Nucleo checkout does not hold what a row needs."""


def read_tsv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number_or_none(value: str | None) -> float | None:
    return float(value) if value not in (None, "") else None


def check_commit(nucleo: Path, expected: str = PINNED_COMMIT) -> None:
    """Refuse a checkout that is not at the pinned commit."""
    result = subprocess.run(["git", "-C", str(nucleo), "rev-parse", "HEAD"], capture_output=True, text=True)
    head = result.stdout.strip()
    if result.returncode != 0 or head != expected:
        raise PrepareError(
            f"{nucleo} is at {head or 'no git commit'}, not the pinned {expected}; check out the pin "
            "or pass --allow-other-commit"
        )


def build_rows(nucleo: Path) -> list[dict]:
    """One `{"task_id", "task_data"}` row per public target of the Agentic Folding benchmark, sorted by task id."""
    references: dict[str, dict[str, str]] = {}
    for table in EVAL_TARGET_TSVS:
        for row in read_tsv(nucleo / table):
            references[row["target"].lower()] = row
    paper: dict[tuple[str, str], dict[str, str]] = {}
    for row in read_tsv(nucleo / PAPER_PER_TARGET_TSV):
        paper[(row["model"], row["target"].lower())] = row

    rows = []
    for target_row in read_tsv(nucleo / TARGETS_TSV):
        label = target_row["target"]
        task_id = label.lower()
        reference = references.get(task_id)
        if reference is None:
            raise PrepareError(f"{label}: no row in the evaluation target tables")
        if not reference.get("reference"):
            raise PrepareError(f"{label}: its reference structure does not ship (a private internal target)")
        reference_file = nucleo / reference["reference"]
        if not reference_file.is_file():
            raise PrepareError(f"{label}: missing reference file {reference_file}")
        digest = sha256_of(reference_file)
        if digest != reference["reference_sha256"]:
            raise PrepareError(
                f"{label}: {reference['reference']} has sha256 {digest}, the target table pins "
                f"{reference['reference_sha256']}"
            )
        fleet = paper.get((FLEET_MODEL, task_id))
        postcasp = paper.get((POSTCASP_MODEL, task_id))
        if fleet is None or postcasp is None:
            raise PrepareError(f"{label}: no published {FLEET_MODEL} / {POSTCASP_MODEL} row in {PAPER_PER_TARGET_TSV}")
        rows.append(
            {
                "task_id": task_id,
                "task_data": {
                    "target": label,
                    "cutoff": target_row["cutoff"],
                    "description": target_row["description"],
                    "eval_cell": target_row["part"],
                    "reference_path": reference["reference"],
                    "reference_sha256": digest,
                    "nucleo_commit": PINNED_COMMIT,
                    "fleet_tm": number_or_none(fleet["best5_tm"]),
                    "fleet_lddt": number_or_none(fleet["best5_lddt"]),
                    "postcasp_tm": number_or_none(postcasp["best5_tm"]),
                    "postcasp_lddt": number_or_none(postcasp["best5_lddt"]),
                },
            }
        )
    return sorted(rows, key=lambda row: row["task_id"])


def write_rows(rows: list[dict], output: Path) -> None:
    with open(output, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nucleo", type=Path, required=True, help="a checkout of the Nucleo repository")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="the tasks.jsonl to write")
    parser.add_argument("--allow-other-commit", action="store_true", help="do not require the pinned commit")
    args = parser.parse_args(argv)
    try:
        if not args.allow_other_commit:
            check_commit(args.nucleo)
        rows = build_rows(args.nucleo)
    except (PrepareError, OSError, KeyError) as error:
        print(f"prepare_tasks: {error}", file=sys.stderr)
        return 1
    write_rows(rows, args.output)
    print(f"wrote {len(rows)} tasks to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
