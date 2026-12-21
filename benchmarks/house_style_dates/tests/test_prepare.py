# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check deterministic generation, task isolation, planning and exact-match grading."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from fastapi.testclient import TestClient

from benchmarks.house_style_dates.prepare import MONTHS, generate_split, prepare
from nemo_gym.client import ServerClient
from nemo_gym.config import BaseServerConfig
from nemo_gym.data import apply_prompt_to_row, load_prompt_config
from nemo_gym.environment import TaskRunner, plan_benchmark
from resources_servers.string_match.app import StringMatchResourcesServer, StringMatchResourcesServerConfig


BENCHMARK = Path(__file__).resolve().parents[1]


def response(text: str) -> dict[str, object]:
    return {
        "id": "cpu-test",
        "created_at": 0,
        "model": "synthetic-policy",
        "object": "response",
        "output": [
            {
                "id": "answer",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": False,
        "tool_choice": "none",
        "tools": [],
    }


@pytest.fixture
def client() -> TestClient:
    server = StringMatchResourcesServer(
        config=StringMatchResourcesServerConfig(host="127.0.0.1", port=8080, entrypoint="app.py", name="dates"),
        server_client=MagicMock(spec=ServerClient),
    )
    return TestClient(server.setup_webserver())


def test_saved_tasks_have_independently_parsed_references(client: TestClient, tmp_path: Path) -> None:
    prepare(output_dir=tmp_path)
    seen_ids, seen_dates = set(), set()
    prompt = load_prompt_config(str(BENCHMARK / "prompt.yaml"))
    for split in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (tmp_path / f"{split}.jsonl").read_text().splitlines()]
        assert len(rows) == 48 and sum(row["ambiguous"] for row in rows) == 36
        for row in rows:
            assert row["id"] not in seen_ids and row["split"] == split
            seen_ids.add(row["id"])
            text = row["date_text"]
            if "/" in text:
                day, month, year = map(int, text.split("/"))
                expected = date(2000 + year, month, day)
                assert row["ambiguous"] and day <= 12 and month <= 12 and day != month
            elif re.match(r"\d{4}-", text):
                expected = date.fromisoformat(text)
                assert not row["ambiguous"]
            else:
                day, month, year = text.split()
                expected = date(int(year), MONTHS.index(month) + 1, int(re.sub(r"\D", "", day)))
                assert not row["ambiguous"]
            assert row["expected_answer"] == expected.isoformat() and expected not in seen_dates
            seen_dates.add(expected)
            assert row["extraction_mode"] == "full_response" and row["case_sensitive"]
            prepared = apply_prompt_to_row(row, prompt)
            result = client.post("/verify", json={**prepared, "response": response(expected.isoformat())})
            assert result.status_code == 200, result.text
            assert result.json()["reward"] == 1.0
            wrong = client.post("/verify", json={**prepared, "response": response("wrong")})
            assert wrong.status_code == 200 and wrong.json()["reward"] == 0.0


# Frozen corpus digests from the original recipe, before adding explicit task_id.
ORIGINAL_DIGESTS = {
    "train": "218174f3d7ddea4af6206e7d69ef683f68e0caca463f590cb2b1c52c2acc8f58",
    "validation": "bc18c010cef589b91e987fe071a7598a268fc0308f41e22bc87a2f2f846b7e3f",
    "test": "480e2d29b72410f6393b15d92bed9579a59eb6c09adca005b58c237e73cee183",
}


@pytest.mark.parametrize("split", ("train", "validation", "test"))
def test_generation_preserves_original_corpus(split: str) -> None:
    rows = generate_split(split)
    assert all(row["id"] == row["task_id"] for row in rows)
    original = [{key: value for key, value in row.items() if key != "task_id"} for row in rows]
    assert hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest() == ORIGINAL_DIGESTS[split]
    generate_split("test" if split != "test" else "train")
    assert generate_split(split) == rows


def test_prepare_is_repeatable_and_search_excludes_test(tmp_path: Path) -> None:
    selected = prepare(output_dir=tmp_path)
    assert selected == tmp_path / "test.jsonl"
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert prepare(split="search", output_dir=tmp_path) == tmp_path / "search.jsonl"
    assert before == {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert before["search.jsonl"] == before["train.jsonl"] + before["validation.jsonl"]


def test_planning_keeps_explicit_ids_and_held_out_split() -> None:
    search = plan_benchmark("house_style_dates/search")
    test = plan_benchmark("house_style_dates")
    config = yaml.safe_load((BENCHMARK / "config.yaml").read_text())
    datasets = config["house_style_dates_resources_server"]["resources_servers"]["string_match"]["datasets"]
    assert {dataset["taskset"] for dataset in datasets} == {"house_style_dates"}
    assert len(search.rows) == 96 and len(test.rows) == 48
    assert set(search.task_ids()).isdisjoint(test.task_ids())
    assert {row["task_input"]["split"] for row in search.rows} == {"train", "validation"}
    assert {row["task_input"]["split"] for row in test.rows} == {"test"}
    for planned in (search, test):
        runner = TaskRunner(planned.rows, registry_server=BaseServerConfig(host="127.0.0.1", port=11000))
        assert runner.task_ids() == planned.task_ids()
        for row in planned.rows:
            assert "agent_ref" not in row
            assert "agent_ref" not in row["task_input"]
            route = config["environment_server_routes"][row["task_id"]["taskset"]]
            environment = config[route]["environment_servers"]["single_agent_turn"]
            assert environment["agent_server"]["name"] in config
            data = row["task_input"]
            assert row["task_id"]["task_id"] == data["id"]
            messages = data["responses_create_params"]["input"]
            assert messages[-1] == {"role": "user", "content": f"Date: {data['date_text']}"}
            assert data["expected_answer"] not in messages[0]["content"]
