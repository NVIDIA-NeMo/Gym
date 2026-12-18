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

"""Tests for ``benchmarks/iheval/prepare.py``: the rows the resources server
commits are carried through unchanged, without a download."""

import copy
import json
from pathlib import Path

from benchmarks.iheval import prepare


EXAMPLE_FPATH = Path(prepare.GYM_ROOT) / "resources_servers" / "iheval" / "data" / "example.jsonl"


def _example_rows() -> list[dict]:
    return [json.loads(line) for line in EXAMPLE_FPATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_the_committed_source_rows_are_responses_shaped() -> None:
    """``prepare_iheval.py`` writes Responses API items; a flip back to the Chat
    Completions shape silently breaks every tool row this benchmark prepares."""
    tool_items = [
        item for row in _example_rows() for item in row["responses_create_params"]["input"] if "role" not in item
    ]
    assert [item["type"] for item in tool_items] == ["function_call", "function_call_output"]
    assert all(
        "function" not in tool for row in _example_rows() for tool in row["responses_create_params"].get("tools", [])
    )


def test_request_params_pass_through_untouched() -> None:
    for row in _example_rows():
        before = copy.deepcopy(row["responses_create_params"])
        assert prepare.convert_row(row)["responses_create_params"] == before


def test_rows_are_retagged_to_the_benchmark_agent() -> None:
    rows = [row for row in _example_rows() if "agent_ref" in row]
    assert rows, "the fixture no longer carries agent_ref"
    for row in rows:
        assert prepare.convert_row(row)["agent_ref"] == {
            "type": "responses_api_agents",
            "name": prepare._BENCHMARK_AGENT,
        }


def test_mixed_int_and_str_ids_are_coerced_to_str() -> None:
    """``aggregate_other_metrics`` keys one accumulator per top-level field and
    cannot mix numeric (AvgMinMax) with string (Counter) values."""
    rows = _example_rows()
    assert {type(row["id"]) for row in rows} == {int, str}, "the fixture no longer mixes id types"
    assert all(isinstance(prepare.convert_row(row)["id"], str) for row in rows)
