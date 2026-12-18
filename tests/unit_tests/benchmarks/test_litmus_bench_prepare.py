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

import importlib
import json


prepare = importlib.import_module("benchmarks.litmus-bench.prepare")


def test_prepared_rows_carry_the_source_uuid_as_task_id() -> None:
    source = [
        {
            "question_family": "tier5_admet_direct",
            "question_license": "OpenMDW-1.1",
            "messages": [{"role": "user", "content": "Answer: number"}],
            "expected_answer": 1.5,
            "answer_type": "float",
            "task_config": {
                "output_regex": r"Answer:\s*([-+]?\d*\.?\d+)",
                "match": {"rule": "abs_window", "abs_tol": 0.3},
            },
            "property": "LOG HLM_CLint (mL/min/kg)",
            "method": "direct",
            "uuid": uuid,
            "metadata": {"sources": [{"dataset": "biogen", "row_id": "Mol1"}]},
        }
        for uuid in ("b2", "a1")
    ]

    rows = [json.loads(line) for line in prepare._render_rows(source, expected_rows=2).splitlines()]

    assert [row["task_id"] for row in rows] == ["b2", "a1"]
