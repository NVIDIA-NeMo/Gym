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
"""Compare corrected checkpoints on identical controlled states, without model or app startup."""

import argparse
import ast
import hashlib
import json
import sqlite3
from pathlib import Path


REVISION = "bc95ed489aa4fc5bc74b0a227568ccd2d1a39756"
UPSTREAM_SHA256 = {
    "healthcare_045": "34edf22f2ba0dc301a9ed4047e47faa876522eac9b9c4330d7ca803ebe1f07f2",
    "software_025": "1b5f18c8b2a7bd320f2d2f4aa4a7244ae1a73e64e1387a23cfc96a0698fe5cb2",
}
RELEASE = Path(__file__).resolve().parents[2] / "responses_api_agents/saas_bench_agent/benchmark_v11"


def functions(path: Path, names: set[str], state: dict) -> dict:
    """Load only the named checkpoint functions; no module startup or external services run."""
    nodes = [node for node in ast.parse(path.read_text()).body if getattr(node, "name", None) in names]
    assert {node.name for node in nodes} == names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), state)
    return state


def healthcare(path: Path, checkpoint: str) -> dict:
    """Observe an absent form or workbook through its unchanged weighted check."""
    checks = []
    state = functions(
        path,
        {"CheckFail", "_exc_detail", "_get_form", "_get_workbook", checkpoint},
        {
            "json": json,
            "opnform_sql": lambda *_: "",
            "FORM_TITLE": "fixture",
            "_form_cache": None,
            "_wb_cache": {"err": "workbook absent"},
            "check": lambda *row: checks.append(row),
        },
    )
    try:
        state[checkpoint]()
    except RecursionError:
        return {"reward": None, "mask_sample": True, "error": "RecursionError; no checkpoint verdict"}
    assert len(checks) == 1
    _, weight, passed, *_ = checks[0]
    return {"reward": float(passed), "mask_sample": False, "checkpoint_weight": weight}


def software(path: Path, captured_at: str | None) -> dict:
    """Run the actual date checkpoint against a one-row SQLite fixture."""
    with sqlite3.connect(":memory:") as database:
        database.execute("CREATE TABLE database_field (id INTEGER, table_id INTEGER, name TEXT)")
        database.execute("INSERT INTO database_field VALUES (2, 1, 'Captured At')")
        database.execute("CREATE TABLE database_table_1 (trashed BOOLEAN, field_2 TEXT)")
        database.execute("INSERT INTO database_table_1 VALUES (false, ?)", (captured_at,))
        checks = []
        state = functions(
            path,
            {"check_6_captured_at"},
            {
                "_get_baserow_table_id": lambda: 1,
                "baserow_db_query": lambda sql: str(database.execute(sql.replace("::text", "")).fetchone()[0]),
                "get_lint_truth": lambda: {"total": 1},
                "check": lambda *row: checks.append(row),
            },
        )
        state["check_6_captured_at"]()
        assert len(checks) == 1
        _, weight, passed, *_ = checks[0]
        return {"reward": float(passed), "mask_sample": False, "checkpoint_weight": weight}


def compare(upstream: Path) -> dict:
    """Report checkpoint rewards, explicitly separate from full-task evaluation scores."""
    cases = []
    sources = {}
    for category, task in [("Healthcare", "healthcare_045"), ("Software", "software_025")]:
        before = upstream / f"{task}.py"
        if hashlib.sha256(before.read_bytes()).hexdigest() != UPSTREAM_SHA256[task]:
            raise ValueError(f"Upstream grader differs from {REVISION}: {task}")
        after = RELEASE / f"tasks/uni-m/{category}/{task}/verify.py"
        sources[task] = {
            "url": f"https://github.com/UniPat-AI/SaaS-Bench/blob/{REVISION}/tasks/uni-m/{category}/{task}/verify.py",
            "before_sha256": hashlib.sha256(before.read_bytes()).hexdigest(),
            "after_sha256": hashlib.sha256(after.read_bytes()).hexdigest(),
        }
        samples = (
            [("missing_form", "check_2_form_settings"), ("missing_workbook", "check_10_sheet_names")]
            if category == "Healthcare"
            else [("null_date", None), ("wrong_date", "2025-05-13"), ("correct_date", "2025-05-14")]
        )
        for name, value in samples:
            operation = healthcare if category == "Healthcare" else software
            cases.append(
                {"task_id": task, "state": name, "before": operation(before, value), "after": operation(after, value)}
            )
    return {
        "schema_version": 1,
        "scope": "Isolated corrected-checkpoint comparisons; these are not model rollouts or full-task benchmark rewards.",
        "state_binding": "Each pair uses identical controlled missing-entity or one-row date state. Unrelated checkpoints are not executed.",
        "upstream_revision": REVISION,
        "sources": sources,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream-dir", required=True, type=Path, help="Pinned upstream healthcare_045.py and software_025.py"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.upstream_dir)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
