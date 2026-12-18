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
"""Exercise Litmus preparation in the project that pins SynClaw."""

import hashlib
import importlib
import json

import pytest
from synclaw.rollout.prompts import DEFAULT_SYSTEM_PROMPT, PROMPT_FINGERPRINT

from resources_servers.synclaw.task_data import TASK_BUDGET_FIELDS, SynClawAgentContext, TaskData


litmus = importlib.import_module("benchmarks.litmus-bench.prepare")


def _source():
    return {
        "uuid": "example",
        "question_family": "tier7_synclaw",
        "question_license": "CC-BY-SA-4.0",
        "method": "agentic",
        "answer_type": "string",
        "expected_answer": "CCO",
        "task_config": {
            "target_smiles": "OCC",
            "excluded_tools": ["similarity"],
            **dict.fromkeys(TASK_BUDGET_FIELDS, "inf"),
        },
        "property": "retrosynthesis",
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": "Target molecule: OCC"},
        ],
        "metadata": {
            "sources": [{"dataset": "fixture"}],
            "synclaw": {
                "subset": "steps1to5",
                "prompt_fingerprint": PROMPT_FINGERPRINT,
                "stock": "eMolecules 2026-12-01 and common reagents",
                "synclaw_version": "v0.1.1",
            },
        },
    }


def test_tier7_examples_reproduce_prepared_tasks():
    path = litmus.DATA_DIR / "examples/litmus-tier7_example.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    source = []
    for row in rows:
        assert row["dataset"] == "litmus_bench_v0.3"
        task = TaskData.model_validate(row)
        context = SynClawAgentContext.model_validate(row["agent_context"]["agent"]["values"])
        assert task.task_id == context.task_id == row["uuid"]
        assert row["metadata"]["synclaw"]["subset"] == "chembl-1k"
        item = {key: row[key] for key in (litmus.REQUIRED_FIELDS - {"messages"}) | {"uuid"}}
        item["messages"] = [
            {"role": m["role"], "content": m["content"]} for m in row["responses_create_params"]["input"]
        ]
        source.append(item)
    rendered = litmus._render_rows(source, expected_rows=5, families={litmus.TIER7: 5})
    assert [json.loads(line) for line in rendered.splitlines()] == rows


def test_training_routes_and_reproduces_synclaw_context(tmp_path, monkeypatch):
    row = _source()
    direct = dict(
        row,
        uuid="direct",
        question_family="tier1_rdkit",
        method="direct",
        task_config={"output_regex": "(.+)"},
        metadata={"sources": [{"dataset": "fixture"}]},
    )
    payload = (json.dumps(row) + "\n" + json.dumps(direct) + "\n").encode()
    (tmp_path / "train.jsonl").write_bytes(payload)
    monkeypatch.setattr(litmus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(litmus, "TRAIN_FILE", ("train.jsonl", 2, hashlib.sha256(payload).hexdigest()))
    monkeypatch.setattr(litmus, "TRAIN_COUNTS", {"tier1_rdkit": 1, "tier7_synclaw": 1})
    litmus.prepare_train(str(tmp_path))
    assert json.loads((tmp_path / "litmus-direct_train.jsonl").read_text())["task_id"] == "direct"
    prepared = json.loads((tmp_path / "litmus-tier7_train.jsonl").read_text())
    task = TaskData.model_validate(prepared)
    context = SynClawAgentContext.model_validate(prepared["agent_context"]["agent"]["values"])
    assert task.task_id == context.task_id == "example"
    assert context.target_smiles == task.target_smiles == "OCC"
    assert task.canonical_target_smiles == "CCO"
    assert context.excluded_tools == ["similarity"]
    assert prepared["responses_create_params"]["input"] == [{"type": "message", **m} for m in row["messages"]]
    assert "messages" not in prepared
    assert "output_regex" not in prepared
    assert "agent_ref" not in prepared
    for key in TASK_BUDGET_FIELDS:
        assert getattr(context, key) == "inf"
        assert key not in prepared


def test_tier7_checks_the_installed_release_and_invalidates_stale_cache(monkeypatch):
    row = _source()
    row["metadata"]["synclaw"]["synclaw_version"] = "v1.2.3"
    monkeypatch.setattr(litmus, "_synclaw_version", lambda: "1.2.3")
    litmus._render_rows([row], expected_rows=1)
    fingerprint = litmus._source_fingerprint("tier7")

    monkeypatch.setattr(litmus, "_synclaw_version", lambda: "1.2.4")
    assert litmus._source_fingerprint("tier7") != fingerprint
    with pytest.raises(ValueError, match="requires BioNeMo-SynClaw v1.2.3, but Gym has 1.2.4"):
        litmus._render_rows([row], expected_rows=1)


@pytest.mark.parametrize("field", ["stock", "subset", "prompt_fingerprint"])
def test_optional_provenance_does_not_change_task(field):
    row = _source()
    del row["metadata"]["synclaw"][field]
    baseline = json.loads(litmus._render_rows([row], expected_rows=1))
    row["metadata"]["synclaw"][field] = "alternate"
    prepared = json.loads(litmus._render_rows([row], expected_rows=1))
    assert prepared["metadata"]["synclaw"].pop(field) == "alternate"
    assert prepared["prompt_fingerprint"] == PROMPT_FINGERPRINT
    assert prepared == baseline


def test_changed_message_is_rejected_without_fingerprint():
    row = _source()
    del row["metadata"]["synclaw"]["prompt_fingerprint"]
    row["messages"][0]["content"] += " Changed."
    with pytest.raises(ValueError, match="prompt does not match"):
        litmus._render_rows([row], expected_rows=1)


def test_prompt_must_agree_with_task_budget():
    row = _source()
    row["task_config"]["max_turns"] = 2
    with pytest.raises(ValueError, match="prompt does not match"):
        litmus._render_rows([row], expected_rows=1)
