# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest

from benchmarks.webarena_verified import prepare


def test_pinned_catalog_population_and_model_input(tmp_path, monkeypatch):
    # Include out-of-scope tasks and a reference in every rule to exercise selection and leakage.
    tasks = []
    for site, count in {"shopping_admin": 78, "gitlab": 180, "reddit": 106}.items():
        for _ in range(count):
            tasks.append(
                {
                    "task_id": len(tasks),
                    "sites": [site],
                    "start_urls": ["url"],
                    "eval": [
                        {"evaluator": "AgentResponseEvaluator", "expected": {"task_type": "mutate", "answer": 7}}
                    ],
                }
            )
    for update in [
        {"sites": ["gitlab", "reddit"]},
        {"start_urls": ["first", "second"]},
        {"sites": ["shopping"]},
        {
            "sites": ["shopping_admin"],
            "eval": [{"evaluator": "AgentResponseEvaluator", "expected": {"task_type": "retrieve"}}],
        },
    ]:
        tasks.append(tasks[0] | {"task_id": len(tasks)} | update)
    source = tmp_path / "catalog.json"
    source.write_text(json.dumps(tasks))
    monkeypatch.setattr(prepare, "CATALOG_SHA256", hashlib.sha256(source.read_bytes()).hexdigest())
    output = prepare.prepare(tmp_path / "tasks.jsonl", source)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows == [
        {"task_id": {"taskset": prepare.TASKSET, "task_id": str(i)}, "task_input": {"site": task["sites"][0]}}
        for i, task in enumerate(tasks[:364])
    ]
    source.write_text("[]")
    with pytest.raises(ValueError, match="checksum"):
        prepare.prepare(output, source)
    assert len(output.read_text().splitlines()) == 364
