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
"""Build step of the sandbox image: run the gold queries once and store their results.

Usage: ``python precompute_gold_results.py DATABASES_DIR GOLD_QUERIES_JSONL GOLD_RESULTS_DIR TIMEOUT_S``

``GOLD_QUERIES_JSONL`` has one ``{"db_id": ..., "gt_sql": ...}`` per line (``build_sandbox_image.py
--gold-queries``). Each distinct query runs on its SQLite database with ``eval_utils.execute_sqlite``, inside the
image, so on the interpreter and SQLite library a verification would run it on. Its rows are written to
``gold_results.gold_result_path``, and a verification that finds that file runs only the model's query.

A query is skipped, and so still runs at every verification as before, when it fails, when it exceeds
``TIMEOUT_S``, when its database is missing, or when a value cannot be stored and read back exactly. ``TIMEOUT_S``
may be longer than a verification's limit: a slow gold query's result is as correct as a fast one's.

Writes ``SUMMARY.json`` (the counts) into ``GOLD_RESULTS_DIR`` and prints it. It prints no query and no result.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from resources_servers.bird_sql.eval_utils import execute_sqlite
from resources_servers.bird_sql.gold_results import (
    decode_rows,
    encode_rows,
    gold_result_path,
    result_can_change,
    same_rows,
)


_WORKERS = 8


def precompute_one(databases_dir: Path, gold_results_dir: Path, db_id: str, gold_sql: str, timeout_s: float) -> str:
    """Store one gold query's result. Returns ``stored`` or the reason it was skipped."""
    db_path = databases_dir / db_id / f"{db_id}.sqlite"
    if not db_path.is_file():
        return "database_missing"
    if result_can_change(gold_sql):
        return "result_can_change"
    try:
        rows = execute_sqlite(db_path, gold_sql, timeout_s)
    except TimeoutError:
        return "timeout"
    if rows is None:
        return "error"
    try:
        text = encode_rows(rows)
    except (TypeError, ValueError):
        return "not_storable"
    if not same_rows(decode_rows(text), rows):
        return "not_storable"
    target = Path(gold_result_path(str(gold_results_dir), db_id, gold_sql))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return "stored"


def main(databases_dir: Path, queries_path: Path, gold_results_dir: Path, timeout_s: float) -> dict[str, int]:
    queries = set()
    for line in queries_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            queries.add((row["db_id"], row["gt_sql"]))
    gold_results_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {"queries": len(queries), "stored": 0}
    with ThreadPoolExecutor(_WORKERS) as pool:
        outcomes = pool.map(
            lambda query: precompute_one(databases_dir, gold_results_dir, query[0], query[1], timeout_s),
            sorted(queries),
        )
        for outcome in outcomes:
            counts[outcome] = counts.get(outcome, 0) + 1
    (gold_results_dir / "SUMMARY.json").write_text(json.dumps(counts, sort_keys=True) + "\n")
    print(f"Gold results: {json.dumps(counts, sort_keys=True)}")
    return counts


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]))
