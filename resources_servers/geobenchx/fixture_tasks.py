# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Three tiny tasks for the verifier fixture.

The official task records are downloaded on demand and are not committed, so the contract tests in
``tests/verifier_cases.jsonl`` score against these instead. They have the same shape as the upstream
records: a reference solution is a list of ``steps`` with a function name, arguments and an optional
rubric ``comment``.
"""

from __future__ import annotations

from typing import Any


FIXTURE_TASKS: dict[str, dict[str, Any]] = {
    "FIXTURE_SOLVE": {
        "task_ID": "FIXTURE_SOLVE",
        "task_text": "Map annual freshwater withdrawals as a percentage of internal resources by country.",
        "task_labels": ["Merge, Visualize"],
        "reference_solutions": [
            {
                "steps": [
                    {
                        "function_name": "load_data",
                        "arguments": {
                            "dataset": "Annual freshwater withdrawals, total (% of internal resources)",
                            "output_dataframe_name": "water_data",
                        },
                        "comment": None,
                    },
                    {
                        "function_name": "load_geodata",
                        "arguments": {"geodataset": "Countries", "output_geodataframe_name": "countries"},
                        "comment": None,
                    },
                    {
                        "function_name": "merge_dataframes",
                        "arguments": {
                            "dataframe_name": "water_data",
                            "geodataframe_name": "countries",
                            "statkey": "Country Code",
                            "geokey": "WB_A3",
                            "output_dataframe_name": "water_map",
                        },
                        "comment": None,
                    },
                    {
                        "function_name": "make_choropleth_map",
                        "arguments": {
                            "dataframe_name": "water_map",
                            "mappingkey": "2021",
                            "legendtext": "Annual freshwater withdrawals (% of internal resources)",
                            "colormap": "Water",
                        },
                        "comment": None,
                    },
                ]
            }
        ],
    },
    "FIXTURE_REJECT": {
        "task_ID": "FIXTURE_REJECT",
        "task_text": "Map the number of unicorns by country.",
        "task_labels": ["Merge, Visualize"],
        "reference_solutions": [
            {"steps": [{"function_name": "reject_task", "arguments": {}, "comment": None}]},
        ],
    },
    "FIXTURE_CONTROL": {
        "task_ID": "FIXTURE_CONTROL",
        "task_text": "What is agriculture?",
        "task_labels": ["Control question"],
        "reference_solutions": [{"steps": []}],
    },
}
