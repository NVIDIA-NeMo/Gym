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

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import TypeAdapter

from benchmarks.automationbench import prepare
from nemo_gym.data import validate_jsonl_rows
from responses_api_agents.verifiers_agent.task_data import TaskData


def _source_row(task_name: str, example_id: int, info_as_str: bool = False) -> dict:
    info = {"task_name": task_name}
    return {
        "prompt": [{"role": "user", "content": f"Do {task_name}."}],
        "answer": "",
        "example_id": example_id,
        "info": json.dumps(info) if info_as_str else info,
    }


SOURCE_ROWS = [
    _source_row("sales.multi_hop_lookup", 501),
    _source_row("sales.negative_selection", 503, info_as_str=True),
    _source_row("support.escalation_routing", 501),
]


TOOL_DEFS = [
    types.SimpleNamespace(
        name="api_search",
        description="Search available API endpoints by keyword.",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        strict=True,
    )
]


def _prepared_rows(tmp_path: Path) -> list[dict]:
    fake_env_module = types.ModuleType("automationbench_env")
    fake_env_module.load_environment = lambda **kwargs: types.SimpleNamespace(dataset=SOURCE_ROWS, tool_defs=TOOL_DEFS)

    with patch.dict("sys.modules", {"automationbench_env": fake_env_module}):
        output_fpath = prepare.prepare(out=tmp_path / "automationbench.jsonl")
    return [json.loads(line) for line in output_fpath.read_text().splitlines()]


def _validate(rows: list[dict]):
    lines = [json.dumps(row) for row in rows]
    return validate_jsonl_rows("verifiers_agent", TypeAdapter(TaskData), "automationbench.jsonl", lines)


def test_prepared_rows_carry_task_name_and_example_id_as_task_id(tmp_path: Path) -> None:
    rows = _prepared_rows(tmp_path)

    assert [row["task_id"] for row in rows] == [
        "sales.multi_hop_lookup/501",
        "sales.negative_selection/503",
        "support.escalation_routing/501",
    ]
    assert [row["task_idx"] for row in rows] == [0, 1, 2]
    assert [row["example_id"] for row in rows] == [501, 503, 501]


def test_prepared_rows_carry_the_environment_tools_and_output_budget(tmp_path: Path) -> None:
    rows = _prepared_rows(tmp_path)

    for row in rows:
        params = row["responses_create_params"]
        assert params["tools"] == [
            {
                "type": "function",
                "name": "api_search",
                "description": "Search available API endpoints by keyword.",
                "parameters": TOOL_DEFS[0].parameters,
                "strict": True,
            }
        ]
        assert params["max_output_tokens"] == prepare.MAX_OUTPUT_TOKENS


def test_task_ids_are_unique_when_example_ids_repeat_across_domains(tmp_path: Path) -> None:
    rows = _prepared_rows(tmp_path)

    assert len({row["task_id"] for row in rows}) == len(rows)


def test_prepared_rows_are_clean_under_the_verifiers_agent_schema(tmp_path: Path) -> None:
    report = _validate(_prepared_rows(tmp_path))

    assert report.clean
    assert dict(report.unknown_keys) == {}


def test_example_rows_carry_task_ids_and_are_clean_under_the_verifiers_agent_schema() -> None:
    example_fpath = Path(prepare.__file__).parent / "data" / "example.jsonl"
    rows = [json.loads(line) for line in example_fpath.read_text().splitlines()]

    assert [row["task_id"] for row in rows] == [f"{row['info']['task_name']}/{row['example_id']}" for row in rows]
    assert _validate(rows).clean


def test_missing_dependency_guidance_uses_isolated_project(monkeypatch):
    monkeypatch.setitem(sys.modules, "verifiers", None)
    command = "uv run --locked --project benchmarks/automationbench python benchmarks/automationbench/prepare.py"
    with pytest.raises(SystemExit, match="Could not import automationbench_env") as error:
        prepare.prepare()
    assert command in str(error.value)
    readme = Path(prepare.__file__).with_name("README.md").read_text()
    assert command in readme
