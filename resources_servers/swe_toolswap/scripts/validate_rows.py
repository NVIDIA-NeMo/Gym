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
"""Check swe_toolswap rows before a run. Prints a JSON report (no row text) and exits 1 when a check fails.

Checks per row, each counted pass / fail with the first failing row ids:
  dataset        the row's dataset is known: from ``agent_ref.name`` (``swe_toolswap_<dataset>_simple_agent``) or
                 ``--dataset``; without one the task checks cannot run, so pass ``--dataset``
  parse          simple_agent's run request accepts the row, and so does the dataset's task model
  history        the input ends on a function_call_output; call ids are unique; every function_call has exactly one
                 output with its call_id and every output one call
  toolswap       metadata.toolswap is a JSON object naming a known profile_b, and a known profile_a when it sets replay
  tools          the tools are function tools with unique names and object parameters, and B's profile runs its shell
                 tool among them
  task           the grading fields the dataset's grade reads are present and not empty (GRADING_FIELDS; r2e_gym
                 also a non-empty expected_output_json object, swe_rebench an install_config.log_parser)
  replayable     (rows with replay) every call of A's history is a function call with a JSON-object argument string,
                 which replay can run or skip; a row that fails this is masked at verify
  unique_ids     metadata.toolswap row_id and pair_id, when present, are unique over all files

Run from the Gym repository root with the server's environment:

    python resources_servers/swe_toolswap/scripts/validate_rows.py ROWS.jsonl [ROWS.jsonl ...]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from resources_servers.r2e_gym.app import R2EGymInstanceRequest  # noqa: E402
from resources_servers.scale_swe.app import ScaleSWEInstanceRequest  # noqa: E402
from resources_servers.swe_rebench.app import SWERebenchInstanceRequest  # noqa: E402
from resources_servers.swe_toolswap.harness_tools import PROFILES  # noqa: E402
from resources_servers.swe_toolswap.replay import SHELL, calls_from_items  # noqa: E402
from resources_servers.swemer_oml.app import SwemerOmlInstanceRequest  # noqa: E402
from resources_servers.swemer_v1.app import SwemerV1InstanceRequest  # noqa: E402
from resources_servers.swemer_v2.app import SwemerV2InstanceRequest  # noqa: E402
from responses_api_agents.simple_agent.app import SimpleAgentRunRequest  # noqa: E402


TASK_MODELS = {
    "r2e_gym": R2EGymInstanceRequest,
    "scale_swe": ScaleSWEInstanceRequest,
    "swe_rebench": SWERebenchInstanceRequest,
    "swemer_oml": SwemerOmlInstanceRequest,
    "swemer_v1": SwemerV1InstanceRequest,
    "swemer_v2": SwemerV2InstanceRequest,
}
GRADING_FIELDS = {  # non-empty fields each dataset's grade reads (r2e_gym also needs expected_output_json)
    "r2e_gym": ("instance_id", "repo_name", "image_name"),
    "scale_swe": ("instance_id", "workdir", "image_url", "FAIL_TO_PASS"),
    "swe_rebench": ("instance_id", "repo", "base_commit", "image_name", "FAIL_TO_PASS"),
    "swemer_oml": ("instance_id", "image_ref", "test_sh", "grade_py", "FAIL_TO_PASS"),
    "swemer_v1": ("instance_id", "image_ref", "test_framework", "test_command", "FAIL_TO_PASS"),
    "swemer_v2": ("instance_id", "image_ref", "test_framework", "test_command", "FAIL_TO_PASS"),
}


def _plan(row: dict[str, Any]) -> dict[str, Any] | None:
    metadata = (row.get("responses_create_params") or {}).get("metadata") or {}
    try:
        plan = json.loads(metadata.get("toolswap") or "")
    except (TypeError, ValueError):
        return None
    return plan if isinstance(plan, dict) else None


def _history_ok(items: list[Any]) -> bool:
    calls = [i.get("call_id") for i in items if isinstance(i, dict) and i.get("type") == "function_call"]
    outputs = [i.get("call_id") for i in items if isinstance(i, dict) and i.get("type") == "function_call_output"]
    return (
        bool(items)
        and isinstance(items[-1], dict)
        and items[-1].get("type") == "function_call_output"
        and len(calls) == len(set(calls))
        and collections.Counter(outputs) == collections.Counter(calls)
    )


def _tools_ok(tools: list[Any], profile_b: str | None) -> bool:
    functions = [t for t in tools if isinstance(t, dict) and t.get("type") == "function"]
    names = [t.get("name") for t in functions]
    shapes = len(functions) == len(tools) and all(isinstance((t.get("parameters") or {}), dict) for t in functions)
    shell = profile_b in SHELL and SHELL[profile_b][0] in names
    return shapes and len(names) == len(set(names)) and shell


def _task_ok(row: dict[str, Any], dataset: str) -> bool:
    ok = all(row.get(k) for k in GRADING_FIELDS[dataset])
    if dataset == "r2e_gym":
        expected = row.get("expected_output_json")
        try:
            expected = json.loads(expected) if isinstance(expected, str) else expected
        except ValueError:
            expected = None
        ok = ok and isinstance(expected, dict) and bool(expected)
    if dataset == "swe_rebench":
        ok = ok and bool((row.get("install_config") or {}).get("log_parser"))
    return ok


def _replayable(items: list[Any]) -> bool:
    for call in calls_from_items(items):
        try:
            arguments = json.loads(call.arguments)
        except ValueError:
            return False
        if call.problem or not isinstance(arguments, dict):
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--dataset", choices=sorted(TASK_MODELS), help="the rows' dataset, when agent_ref names none")
    args = parser.parse_args()
    rows = [json.loads(line) for path in args.files for line in open(path, encoding="utf-8") if line.strip()]
    passed, failed, first = collections.Counter(), collections.Counter(), collections.defaultdict(list)

    def check(name: str, ok: bool, row_id: str) -> None:
        (passed if ok else failed)[name] += 1
        if not ok and len(first[name]) < 3:
            first[name].append(row_id)

    plans = [_plan(row) or {} for row in rows]
    for plan in plans:  # a profile that is not a string (a list, a number) names no profile
        for key in ("profile_a", "profile_b"):
            plan[key] = plan[key] if isinstance(plan.get(key), str) else None
    row_ids = collections.Counter(p.get("row_id") for p in plans if p.get("row_id"))
    pair_ids = collections.Counter(p.get("pair_id") for p in plans if p.get("pair_id"))
    for n, (row, plan) in enumerate(zip(rows, plans)):
        row_id = str(plan.get("row_id") or row.get("instance_id") or n)
        agent = (row.get("agent_ref") or {}).get("name", "")
        dataset = args.dataset or agent.removeprefix("swe_toolswap_").removesuffix("_simple_agent")
        params = row.get("responses_create_params") or {}
        check("dataset", dataset in TASK_MODELS, row_id)
        try:
            SimpleAgentRunRequest.model_validate(row)
            if dataset in TASK_MODELS:
                TASK_MODELS[dataset].model_validate(row)
            parsed = True
        except Exception:  # noqa: BLE001 - any refusal is a failed check
            parsed = False
        check("parse", parsed, row_id)
        items = params.get("input") if isinstance(params.get("input"), list) else []
        check("history", _history_ok(items), row_id)
        replay = bool(plan.get("replay"))
        known = plan.get("profile_b") in PROFILES and (not replay or plan.get("profile_a") in PROFILES)
        check("toolswap", _plan(row) is not None and known, row_id)
        check("tools", _tools_ok(params.get("tools") or [], plan.get("profile_b")), row_id)
        if dataset in TASK_MODELS:
            check("task", _task_ok(row, dataset), row_id)
        if replay:
            check("replayable", _replayable(items), row_id)
        if plan.get("row_id") or plan.get("pair_id"):
            unique = row_ids[plan.get("row_id")] <= 1 and pair_ids[plan.get("pair_id")] <= 1
            check("unique_ids", unique, row_id)
    report = {
        "rows": len(rows),
        "checks": {
            name: {"pass": passed[name], "fail": failed[name], "first_fail": first[name]}
            for name in sorted(set(passed) | set(failed))
        },
        "by_profile_b": dict(collections.Counter(p.get("profile_b") for p in plans)),
        "replay_rows": sum(bool(p.get("replay")) for p in plans),
    }
    if failed["dataset"]:
        report["hint"] = f"rows whose agent_ref names no dataset need --dataset ({', '.join(sorted(TASK_MODELS))})"
    print(json.dumps(report, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
