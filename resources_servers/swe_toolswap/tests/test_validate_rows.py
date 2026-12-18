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
"""scripts/validate_rows.py over the example rows and over rows broken in the ways it checks."""

import json
import subprocess
import sys
from pathlib import Path


SERVER = Path(__file__).resolve().parents[1]
SCRIPT = SERVER / "scripts" / "validate_rows.py"
EXAMPLES = SERVER / "data" / "example.jsonl"


def validate(*arguments: Path | str) -> tuple[int, dict]:
    done = subprocess.run([sys.executable, str(SCRIPT), *map(str, arguments)], capture_output=True, text=True)
    return done.returncode, json.loads(done.stdout)


def test_the_example_rows_pass_every_check():
    code, report = validate(EXAMPLES)
    assert code == 0 and report["rows"] == 5 and report["replay_rows"] == 2
    assert {name: check["fail"] for name, check in report["checks"].items()} == dict.fromkeys(
        ["dataset", "history", "parse", "replayable", "task", "tools", "toolswap"], 0
    )


def test_broken_rows_fail_the_check_they_break(tmp_path):
    rows = [json.loads(line) for line in EXAMPLES.read_text().splitlines()]
    replay_row = next(r for r in rows if json.loads(r["responses_create_params"]["metadata"]["toolswap"])["replay"])
    broken = []
    no_output = json.loads(json.dumps(replay_row))
    no_output["responses_create_params"]["input"] = no_output["responses_create_params"]["input"][:-1]
    broken.append(no_output)
    unknown = json.loads(json.dumps(rows[0]))
    unknown["responses_create_params"]["metadata"]["toolswap"] = json.dumps({"profile_b": "vim"})
    broken.append(unknown)
    listed = json.loads(json.dumps(rows[0]))  # a profile that is not a string fails the checks, not the script
    listed["responses_create_params"]["metadata"]["toolswap"] = json.dumps({"profile_b": ["claude_code"]})
    broken.append(listed)
    truncated = json.loads(json.dumps(replay_row))
    call = next(i for i in truncated["responses_create_params"]["input"] if i.get("type") == "function_call")
    call["arguments"] = call["arguments"][:-3]
    broken.append(truncated)
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in broken))
    code, report = validate(path)
    fails = {name: check["fail"] for name, check in report["checks"].items() if check["fail"]}
    assert code == 1 and fails == {"history": 1, "toolswap": 2, "tools": 2, "replayable": 1}


def test_a_row_whose_dataset_cannot_be_resolved_fails(tmp_path):
    """Without agent_ref (collation drops it) and without --dataset, the task checks cannot run: the row fails."""
    row = json.loads(EXAMPLES.read_text().splitlines()[0])
    for key in ("agent_ref", "instance_id", "repo_name", "image_name", "expected_output_json"):
        del row[key]
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(row) + "\n")
    code, report = validate(path)
    fails = {name: check["fail"] for name, check in report["checks"].items() if check["fail"]}
    assert code == 1 and fails == {"dataset": 1} and "--dataset" in report["hint"]
    code, report = validate(path, "--dataset", "r2e_gym")
    fails = {name: check["fail"] for name, check in report["checks"].items() if check["fail"]}
    assert code == 1 and fails == {"parse": 1, "task": 1} and "hint" not in report
