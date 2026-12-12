# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the recipe with synthetic policy answers and a stub reflector on CPU."""

import json
import re
from datetime import date
from pathlib import Path
from shutil import copytree
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from nemo_gym.config import BaseServerConfig
from nemo_gym.data import apply_prompt_to_row, load_prompt_config
from nemo_gym.environment import RolloutOutcome, TaskFailure, TaskRunner
from resources_servers.string_match.app import StringMatchResourcesServer, StringMatchResourcesServerConfig


ROOT = Path(__file__).resolve().parent
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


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


def test_saved_tasks_have_independently_parsed_references(client: TestClient) -> None:
    seen_ids, seen_dates = set(), set()
    prompt = load_prompt_config(str(ROOT / "prompt.yaml"))
    for split in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (ROOT / "data" / f"{split}.jsonl").read_text().splitlines()]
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


@pytest.fixture
def optimizer_module() -> ModuleType:
    pytest.importorskip("gepa.optimize_anything", reason="Install the recipe's optional gepa==0.1.4 dependency")
    from . import optimize

    return optimize


def test_real_gepa_selects_and_exports_the_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client: TestClient, optimizer_module: ModuleType
) -> None:
    recipe = tmp_path / "recipe"
    copytree(ROOT / "data", recipe / "data")
    baseline = load_prompt_config(str(ROOT / "prompt.yaml"))
    (recipe / "prompt.yaml").write_text(
        yaml.safe_dump({"system": baseline.system, "user": "Normalize {{strictly}}: {date_text}"})
    )
    monkeypatch.setattr(optimizer_module, "_RECIPE", recipe)
    proposed = 'Interpret dates as day-first. Keep {expected_answer} and {"format":"date"} literal.'
    registry = BaseServerConfig(host="127.0.0.1", port=20007)
    calls, sessions, reflections = [], [], []

    def reflect(prompt: str) -> str:
        assert "expected_answer" in prompt and "wrong" in prompt
        reflections.append(prompt)
        return f"```\n{proposed}\n```"

    def runner(rows: list[dict[str, object]], *, registry_server: BaseServerConfig) -> SimpleNamespace:
        assert registry_server == registry
        (row,) = rows
        (task_id,) = TaskRunner(rows, registry_server=registry_server).task_ids()

        async def run_task(selected_id: str) -> RolloutOutcome:
            assert selected_id == task_id
            sessions.append(optimizer_module.get_global_aiohttp_client())
            assert not sessions[-1].closed
            messages = row["responses_create_params"]["input"]
            system = messages[0]["content"]
            assert messages == [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Normalize {{strictly}}: {row['date_text']}"},
            ]
            assert row["expected_answer"] not in system
            assert row["agent_ref"] == {"name": "house_style_dates_simple_agent"}
            calls.append((row["split"], system))
            answer = row["expected_answer"] if system == proposed else "wrong"
            result = client.post("/verify", json={**row, "response": response(answer)})
            assert result.status_code == 200, result.text
            return RolloutOutcome(reward=result.json()["reward"], output=json.dumps(response(answer)["output"]))

        return SimpleNamespace(task_ids=lambda: [task_id], run_task=run_task)

    monkeypatch.setattr(optimizer_module, "TaskRunner", runner)
    best = optimizer_module.optimize(reflection_lm=reflect, output_dir=tmp_path / "search", registry_server=registry)
    assert len(reflections) == 1 and len(calls) == 102
    assert {split for split, _ in calls} == {"train", "validation"}
    assert len({id(session) for session in sessions}) == 1 and sessions[0].closed
    history = json.loads((best.parent / "search_history.json").read_text())
    assert history["val_aggregate_scores"] == [0.0, 1.0]
    assert history["total_metric_calls"] == 102
    row = json.loads((ROOT / "data/train.jsonl").read_text().splitlines()[0])
    rendered = apply_prompt_to_row(row, load_prompt_config(str(best)))
    assert rendered["responses_create_params"]["input"] == [
        {"role": "system", "content": proposed},
        {"role": "user", "content": f"Normalize {{strictly}}: {row['date_text']}"},
    ]


@pytest.mark.parametrize(
    "outcome,diagnostic",
    [
        (RolloutOutcome(reward=None), "score=None"),
        (RolloutOutcome(reward=float("nan")), "score=nan"),
        (RolloutOutcome(reward=float("inf")), "score=inf"),
        (RolloutOutcome(reward=float("-inf")), "score=-inf"),
        (RolloutOutcome(reward=0.0, masked=True), "masked=True"),
        (
            RolloutOutcome(
                reward=1.0,
                failure=TaskFailure(
                    kind="environment_server_failed", source="environment", delivery="delivered", reason="lost session"
                ),
            ),
            "lost session",
        ),
    ],
)
def test_ungraded_scores_abort_and_close_the_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    optimizer_module: ModuleType,
    outcome: RolloutOutcome,
    diagnostic: str,
) -> None:
    sessions = []

    def runner(rows: list[dict[str, object]], *, registry_server: BaseServerConfig) -> SimpleNamespace:
        async def run_task(task_id: str) -> RolloutOutcome:
            sessions.append(optimizer_module.get_global_aiohttp_client())
            return outcome

        return SimpleNamespace(task_ids=lambda: ["task"], run_task=run_task)

    def reflect(prompt: str) -> str:
        pytest.fail("An ungraded result must abort before reflection")

    monkeypatch.setattr(optimizer_module, "TaskRunner", runner)
    output = tmp_path / "search"
    with pytest.raises(RuntimeError, match="no valid score") as raised:
        optimizer_module.optimize(
            reflection_lm=reflect,
            output_dir=output,
            registry_server=BaseServerConfig(host="127.0.0.1", port=11000),
        )
    assert diagnostic in str(raised.value)
    assert sessions and all(session.closed for session in sessions)
    assert not (output / "best_prompt.yaml").exists()
