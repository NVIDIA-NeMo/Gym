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
"""task_data.py: a row of each of the six datasets validates against its own dataset's schema, with no unknown keys."""

import json
from pathlib import Path

import pytest

from nemo_gym.data import load_task_data_schema, validate_jsonl_rows


SERVER = Path(__file__).resolve().parents[1]
ROWS = {  # dataset: task fields of one row
    "r2e_gym": {"instance_id": "repo__0", "repo_name": "repo", "image_name": "image", "expected_output_json": "{}"},
    "swemer_v1": {"instance_id": "t1", "image_ref": "image", "test_framework": "pytest", "test_command": "pytest",
                  "delivery": "d1", "FAIL_TO_PASS": ["tests/a.py::t"]},
    "swemer_v2": {"instance_id": "t2", "image_ref": "image", "test_framework": "go", "test_command": "go test ./...",
                  "FAIL_TO_PASS": ["pkg.TestA"]},
    "swemer_oml": {"instance_id": "t3", "image_ref": "image", "test_sh": "bash test.sh", "config_json": "{}",
                   "grade_py": "print(1)", "difficulty": "hard"},
    "swe_rebench": {"instance_id": "t4", "repo": "owner/repo", "base_commit": "abc", "image_name": "image",
                    "install_config": {"log_parser": "pytest"}, "FAIL_TO_PASS": ["t"]},
    "scale_swe": {"instance_id": "t5", "workdir": "/testbed", "image_url": "image", "FAIL_TO_PASS": '["t"]'},
}  # fmt: skip
TOOLSWAP = {"input": [], "tools": [], "metadata": {"toolswap": json.dumps({"profile_b": "claude_code"})}}


@pytest.mark.parametrize("dataset", sorted(ROWS))
def test_each_datasets_row_validates_against_its_own_schema(dataset):
    adapter = load_task_data_schema(SERVER)
    row = ROWS[dataset] | {"responses_create_params": TOOLSWAP, "agent_ref": {"name": f"swe_toolswap_{dataset}"}}
    report = validate_jsonl_rows("swe_toolswap", adapter, "rows.jsonl", [json.dumps(row)])
    assert report.rows == 1 and report.clean, report.summary()
    chosen = type(adapter.validate_python(ROWS[dataset])).__module__
    assert chosen == f"resources_servers.{'swemer_v1' if dataset == 'swemer_v2' else dataset}.task_data"


def test_a_row_without_its_datasets_required_fields_is_refused():
    adapter = load_task_data_schema(SERVER)
    report = validate_jsonl_rows("swe_toolswap", adapter, "rows.jsonl", [json.dumps({"instance_id": "x"})])
    assert report.error_rows == 1
