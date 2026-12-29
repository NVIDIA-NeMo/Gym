# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the recipe with synthetic policy answers and a stub reflector on CPU."""

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import nullcontext
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from threading import enumerate as enumerate_threads
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from nemo_gym.client import ServerClient, get_global_aiohttp_client, is_global_aiohttp_client_setup
from nemo_gym.config import BaseServerConfig, GlobalConfigDictParser
from nemo_gym.data import apply_prompt_to_row, load_prompt_config
from nemo_gym.environment import RolloutOutcome, TaskFailure, TaskRunner, plan_benchmark
from nemo_gym.rollouts import RolloutCollectionHelper
from resources_servers.string_match.app import StringMatchResourcesServer, StringMatchResourcesServerConfig


ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT.parents[1] / "benchmarks/house_style_dates"


def check_documented_held_out_preparation(
    tmp_path: Path,
    candidate_prompt: Path,
    *,
    candidate_system: str,
    candidate_user_prefix: str = "Date: ",
) -> None:
    """Execute the README's Python block with real prepared tasks and the supplied candidate."""
    from benchmarks.house_style_dates.prepare import prepare

    benchmark = tmp_path / "benchmarks/house_style_dates"
    prepare(output_dir=benchmark / "data")
    (benchmark / "prompt.yaml").write_bytes((BENCHMARK / "prompt.yaml").read_bytes())
    candidate = tmp_path / "results/gepa-house-style-dates/search/best_prompt.yaml"
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(candidate_prompt.read_bytes())
    source = [json.loads(line) for line in (benchmark / "data/test.jsonl").read_text().splitlines()]
    block = (ROOT / "README.md").read_text().split("python - <<'PY'\n", 1)[1].split("\nPY", 1)[0]
    subprocess.run(
        [sys.executable, "-c", block],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT.parents[1])},
        check=True,
        capture_output=True,
        text=True,
        errors="replace",
    )
    for name, prompt_path in (("baseline", benchmark / "prompt.yaml"), ("candidate", candidate)):
        output = tmp_path / "results/gepa-house-style-dates" / name / "input.jsonl"
        tasks = [json.loads(line) for line in output.read_text().splitlines()]
        assert len(tasks) == len(source) == 48
        system = load_prompt_config(str(prompt_path)).system if name == "baseline" else candidate_system
        for original, task in zip(source, tasks, strict=True):
            expected = deepcopy(original)
            expected["task_input"]["responses_create_params"]["input"][0]["content"] = system
            prefix = "Date: " if name == "baseline" else candidate_user_prefix
            expected["task_input"]["responses_create_params"]["input"][1]["content"] = (
                prefix + original["task_input"]["metadata"]["date_text"]
            )
            assert task == expected


def test_documented_held_out_preparation_with_bundled_prompt(tmp_path: Path) -> None:
    bundled = ROOT / "best_prompt.yaml"
    check_documented_held_out_preparation(tmp_path, bundled, candidate_system=load_prompt_config(str(bundled)).system)


def test_recipe_config_routes_search_taskset_to_the_configured_agent() -> None:
    parser = GlobalConfigDictParser()
    _, recipe_configs = parser.load_extra_config_paths([str(ROOT / "config.yaml")])
    config = OmegaConf.merge(*recipe_configs)
    _, search_configs = parser.load_extra_config_paths([str(BENCHMARK / "search.yaml")])
    search = OmegaConf.merge(*search_configs)
    owner = "house_style_dates_resources_server"
    datasets = config[owner].resources_servers.string_match.datasets
    assert {dataset.name: dataset.type for dataset in datasets} == {
        "train": "train",
        "validation": "validation",
        "test": "benchmark",
        "example": "example",
    }
    (search_dataset,) = search[owner].resources_servers.string_match.datasets
    assert search_dataset.name == "search"
    assert search.prepare_script_args.split == "search"
    assert {dataset.taskset for dataset in datasets} == {search_dataset.taskset}
    route = config.environment_server_routes[search_dataset.taskset]
    assert search.environment_server_routes[search_dataset.taskset] == route
    environment = config[route].environment_servers.single_agent_turn
    assert environment.resources_server.name == owner
    assert environment.agent_server.type == "responses_api_agents"
    assert environment.agent_server.name == "house_style_dates_simple_agent"
    agent = config[environment.agent_server.name].responses_api_agents.simple_agent
    assert agent.resources_server.name == owner
    assert agent.model_server.name == "policy_model"


def test_optimizer_separates_train_validation_and_excludes_held_out_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, optimizer_module: ModuleType
) -> None:
    rows = [
        {
            "task_id": {"taskset": "house_style_dates", "task_id": f"{split}-{index}"},
            "task_input": {
                "metadata": {"split": split},
                "responses_create_params": {"input": [{"role": "system", "content": "baseline"}]},
            },
        }
        for index, split in enumerate(("validation", "test", "train", "validation", "example", "train"))
    ]
    original = deepcopy(rows)
    expected = {
        split: {row["task_id"]["task_id"] for row in rows if row["task_input"]["metadata"]["split"] == split}
        for split in ("train", "validation", "test", "example")
    }
    planned_names, evaluated = [], []
    registry = BaseServerConfig(host="127.0.0.1", port=11000)

    def plan(name: str) -> SimpleNamespace:
        planned_names.append(name)
        return SimpleNamespace(rows=rows)

    def runner(selected: list[dict[str, object]], *, registry_server: BaseServerConfig) -> SimpleNamespace:
        assert registry_server == registry
        by_id = {row["task_id"]["task_id"]: row for row in selected}
        assert len(by_id) == len(expected["train"] | expected["validation"])
        assert set(by_id) <= expected["train"] | expected["validation"]

        async def run_task(task_id: str) -> RolloutOutcome:
            assert task_id in by_id
            evaluated.append(task_id)
            return RolloutOutcome(reward=0.5)

        return SimpleNamespace(run_task=run_task)

    def search(*, dataset, valset, evaluator, **kwargs) -> SimpleNamespace:
        assert kwargs["config"].engine.max_candidate_proposals == 3
        assert kwargs["config"].engine.cache_evaluation is True
        assert {row["task_id"]["task_id"] for row in dataset} == expected["train"]
        assert {row["task_id"]["task_id"] for row in valset} == expected["validation"]
        for example in dataset + valset:
            assert evaluator("candidate", example)[0] == 0.5
        return SimpleNamespace(best_candidate="candidate", to_dict=lambda: {})

    monkeypatch.setattr(optimizer_module, "plan_benchmark", plan)
    monkeypatch.setattr(optimizer_module, "TaskRunner", runner)
    monkeypatch.setattr(optimizer_module, "optimize_anything", search)
    monkeypatch.setattr(optimizer_module, "ModelServerClient", lambda *args, **kwargs: nullcontext(lambda p: "unused"))
    optimizer_module.optimize(output_dir=tmp_path / "search", registry_server=registry)
    assert planned_names == ["house_style_dates/search"]
    assert set(evaluated) == expected["train"] | expected["validation"]
    assert set(evaluated).isdisjoint(expected["test"] | expected["example"])
    assert rows == original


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


@pytest.fixture
def optimizer_module() -> ModuleType:
    pytest.importorskip("gepa.optimize_anything", reason="Install the recipe's optional gepa==0.1.4 dependency")
    from . import optimize

    return optimize


@pytest.fixture
def reflection_server() -> Iterator[SimpleNamespace]:
    state = SimpleNamespace(body=response("proposed prompt"), status=200, paths=[], inputs=[])

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            state.paths.append(self.path)
            if self.path == "/":
                self.reply(200, {})
                return
            assert self.path == "/global_config_dict_yaml"
            config = {
                "reflection_model": {
                    "responses_api_models": {"openai_model": {"host": "127.0.0.1", "port": self.server.server_port}}
                }
            }
            self.reply(200, yaml.safe_dump(getattr(state, "config", config)))

        def do_POST(self) -> None:
            state.paths.append(self.path)
            if self.path == "/run":
                state.episodes.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                body = state.episodes[-1]
                self.reply(
                    200,
                    {"episode_id": body["episode_id"], "task_id": body["task"]["task_id"], "result": {"reward": 0.5}},
                )
                return
            assert self.path == "/v1/responses"
            state.inputs.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.reply(state.status, state.body)

        def reply(self, status: int, body: object) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.registry = BaseServerConfig(host="127.0.0.1", port=server.server_port)
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.usefixtures("small_plan")
@pytest.mark.parametrize("failure", [None, "no_message", "http", "evaluation", "search"])
def test_reflection_uses_model_server_client_and_closes_both_event_loops(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    optimizer_module: ModuleType,
    reflection_server: SimpleNamespace,
    failure: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from aiohttp import ClientResponseError

    sessions, reflection_sessions, loops, reflectors = [], [], [], []
    fail_evaluation = False

    def runner(rows: list[dict[str, object]], *, registry_server: BaseServerConfig) -> SimpleNamespace:
        async def run_task(task_id: str) -> RolloutOutcome:
            sessions.append(get_global_aiohttp_client())
            loops.append(asyncio.get_running_loop())
            assert not sessions[-1].closed
            # Keep a real pooled connection: an unused session misses aiohttp's loop-bound close Future.
            registry = reflection_server.registry
            async with sessions[-1].get(f"http://{registry.host}:{registry.port}/") as response:
                await response.read()
            if fail_evaluation:
                raise RuntimeError("evaluation failed")
            return RolloutOutcome(reward=0.5)

        return SimpleNamespace(task_ids=lambda: ["task"], run_task=run_task)

    def search(*, evaluator, valset, config, **kwargs) -> SimpleNamespace:
        nonlocal fail_evaluation
        assert config.engine.parallel is False
        evaluator("candidate", valset[0])
        reflect = config.reflection.reflection_lm
        assert isinstance(reflect, optimizer_module.ModelServerClient)
        reflectors.append(reflect)
        assert reflect("first reflection") == "proposed prompt"
        reflection_sessions.append(get_global_aiohttp_client())
        # Rebinding after reflection must leave evaluation on a live session.
        evaluator("second candidate", valset[0])
        if failure == "no_message":
            reflection_server.body = {"output": [], "status": "incomplete"}
        elif failure == "http":
            reflection_server.status = 400
        try:
            assert reflect("second reflection") == "proposed prompt"
        finally:
            reflection_sessions.append(get_global_aiohttp_client())
        if failure == "search":
            raise RuntimeError("search failed")
        fail_evaluation = failure == "evaluation"
        evaluator("third candidate", valset[0])
        return SimpleNamespace(best_candidate="candidate", to_dict=lambda: {})

    monkeypatch.setattr(optimizer_module, "TaskRunner", runner)
    monkeypatch.setattr(optimizer_module, "optimize_anything", search)
    # Repeat in the same process to detect reuse of a session bound to a closed loop.
    for index in range(2 if failure is None else 1):
        output = tmp_path / str(index)
        if failure:
            error, message = {
                "http": (ClientResponseError, "400"),
                "no_message": (ValueError, "without a message"),
                "evaluation": (RuntimeError, "evaluation failed"),
                "search": (RuntimeError, "search failed"),
            }[failure]
            with pytest.raises(error, match=message):
                optimizer_module.optimize(output_dir=output, registry_server=reflection_server.registry)
            assert not (output / "best_prompt.yaml").exists()
        else:
            optimizer_module.optimize(output_dir=output, registry_server=reflection_server.registry)
        assert all(session.closed for session in sessions + reflection_sessions)
        assert all(loop.is_closed() for loop in loops)
        assert not is_global_aiohttp_client_setup()
        assert not any(thread.name == "nemo-gym-model-server-client" for thread in enumerate_threads())
        with pytest.raises(RuntimeError, match="closed"):
            reflectors[-1]("after close")
    assert sessions[0] is not sessions[1] and loops[0] is loops[1]
    assert sessions[0] is not reflection_sessions[0]
    if failure is None:
        assert sessions[0] is not sessions[3] and loops[0] is not loops[3]
    assert "Task exception was never retrieved" not in caplog.text
    assert "attached to a different loop" not in caplog.text
    assert reflection_server.paths.count("/global_config_dict_yaml") == (2 if failure is None else 1)
    assert reflection_server.inputs == [
        {"input": prompt} for prompt in ("first reflection", "second reflection") * (2 if failure is None else 1)
    ]


def test_real_gepa_selects_and_exports_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    client: TestClient,
    optimizer_module: ModuleType,
    reflection_server: SimpleNamespace,
) -> None:
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    baseline = load_prompt_config(str(BENCHMARK / "prompt.yaml"))
    (recipe / "prompt.yaml").write_text(
        yaml.safe_dump({"system": baseline.system, "user": "Normalize {{strictly}}: {metadata[date_text]}"})
    )
    monkeypatch.setattr(optimizer_module, "_PROMPT", recipe / "prompt.yaml")
    planned = plan_benchmark("house_style_dates/search")
    for row in planned.rows:
        row["task_input"] = apply_prompt_to_row(row["task_input"], load_prompt_config(str(recipe / "prompt.yaml")))
    monkeypatch.setattr(optimizer_module, "plan_benchmark", lambda name: planned)
    proposed = 'Interpret dates as day-first. Keep {expected_answer} and {"format":"date"} literal.'
    registry = reflection_server.registry
    reflection_server.body = response(f"```\n{proposed}\n```")
    calls, sessions = [], []

    def runner(rows: list[dict[str, object]], *, registry_server: BaseServerConfig) -> SimpleNamespace:
        assert registry_server == registry
        by_id = {row["task_id"]["task_id"]: row for row in rows}

        async def run_task(selected_id: str) -> RolloutOutcome:
            task = by_id[selected_id]
            row = task["task_input"]
            sessions.append(get_global_aiohttp_client())
            assert not sessions[-1].closed
            messages = row["responses_create_params"]["input"]
            system = messages[0]["content"]
            assert messages == [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Normalize {{strictly}}: {row['metadata']['date_text']}"},
            ]
            assert row["expected_answer"] not in system
            assert task["task_id"]["task_id"] == row["metadata"]["id"]
            assert "agent_ref" not in task
            calls.append((row["metadata"]["split"], system))
            answer = row["expected_answer"] if system == proposed else "wrong"
            result = client.post("/verify", json={**row, "response": response(answer)})
            assert result.status_code == 200, result.text
            return RolloutOutcome(
                reward=result.json()["reward"],
                prompt=json.dumps(messages),
                output=json.dumps(response(answer)["output"]),
            )

        return SimpleNamespace(run_task=run_task)

    monkeypatch.setattr(optimizer_module, "TaskRunner", runner)
    # One revision suffices to check selection, export, and both clients' cleanup.
    engine_config = optimizer_module.EngineConfig
    monkeypatch.setattr(
        optimizer_module,
        "EngineConfig",
        lambda **kwargs: engine_config(**{**kwargs, "max_candidate_proposals": 1}),
    )
    best = optimizer_module.optimize(output_dir=tmp_path / "search", registry_server=registry)
    (reflection_input,) = reflection_server.inputs
    reflection_prompt = reflection_input["input"]
    assert "wrong" in reflection_prompt and "reward" in reflection_prompt
    assert {row["task_input"]["metadata"]["split"] for row in planned.rows} == {"train", "validation"}
    assert {split for split, _ in calls} == {"train", "validation"}
    assert len({id(session) for session in sessions}) == len(sessions)
    assert all(session.closed for session in sessions)
    history = json.loads((best.parent / "search_history.json").read_text())
    assert history["val_aggregate_scores"] == [0.0, 1.0]
    row = json.loads((BENCHMARK / "data/train.jsonl").read_text().splitlines()[0])["task_input"]
    rendered = apply_prompt_to_row(row, load_prompt_config(str(best)))
    assert rendered["responses_create_params"]["input"] == [
        {"role": "system", "content": proposed},
        {"role": "user", "content": f"Normalize {{strictly}}: {row['metadata']['date_text']}"},
    ]
    # Exercise the documented held-out path with GEPA's freshly exported template too.
    check_documented_held_out_preparation(
        tmp_path / "held-out", best, candidate_system=proposed, candidate_user_prefix="Normalize {strictly}: "
    )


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
            sessions.append(get_global_aiohttp_client())
            return outcome

        return SimpleNamespace(task_ids=lambda: ["task"], run_task=run_task)

    def reflect(prompt: str) -> str:
        pytest.fail("An ungraded result must abort before reflection")

    monkeypatch.setattr(
        optimizer_module,
        "plan_benchmark",
        lambda name: SimpleNamespace(
            rows=[
                {
                    "task_id": {"taskset": "dates", "task_id": "task"},
                    "task_input": {
                        "metadata": {"split": "validation"},
                        "responses_create_params": {
                            "input": [{"role": "system", "content": "baseline"}, {"role": "user", "content": "date"}]
                        },
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(optimizer_module, "TaskRunner", runner)
    output = tmp_path / "search"
    monkeypatch.setattr(optimizer_module, "ModelServerClient", lambda *args, **kwargs: nullcontext(reflect))
    with pytest.raises(RuntimeError, match="no valid score") as raised:
        optimizer_module.optimize(
            output_dir=output,
            registry_server=BaseServerConfig(host="127.0.0.1", port=11000),
        )
    assert diagnostic in str(raised.value)
    assert len(sessions) == 3 and all(session.closed for session in sessions)
    assert not (output / "best_prompt.yaml").exists()


@pytest.fixture
def small_plan(monkeypatch: pytest.MonkeyPatch, optimizer_module: ModuleType) -> None:
    rows = [
        {
            "task_id": {"taskset": "dates", "task_id": str(index)},
            "task_input": {
                "metadata": {"split": split},
                "responses_create_params": {"input": [{"role": "system", "content": "baseline"}]},
            },
        }
        for index, split in enumerate(("validation", "validation", "train"))
    ]
    monkeypatch.setattr(optimizer_module, "plan_benchmark", lambda name: SimpleNamespace(rows=rows))


@pytest.mark.usefixtures("small_plan")
def test_shared_runner_places_candidates_without_mutating_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, optimizer_module: ModuleType
) -> None:
    planned = optimizer_module.plan_benchmark("house_style_dates/search")
    original = deepcopy(planned.rows)
    runners, config_reads, dispatched = [], [], []
    registry = BaseServerConfig(host="127.0.0.1", port=11000)
    candidate = 'Keep {expected_answer} and {"format": "date"} literal.'

    def runner(rows: list[dict[str, object]], *, registry_server: BaseServerConfig) -> TaskRunner:
        instance = TaskRunner(rows, registry_server=registry_server)
        runners.append(instance)
        return instance

    def setup_server_client(head_server_config: BaseServerConfig) -> SimpleNamespace:
        config_reads.append(head_server_config)
        return SimpleNamespace(
            global_config_dict=OmegaConf.create({"environment_server_routes": {"dates": "dates_environment"}})
        )

    def run_outcomes(self, rows, **kwargs):
        (row,) = rows
        assert row["_ng_environment_server"] == "dates_environment"
        dispatched.append(deepcopy(row))

        async def completed():
            return row, {"reward": 0.5}

        class Completions:
            def __iter__(self):
                return iter([completed()])

            async def aclose(self) -> None:
                pass

        return Completions()

    def search(*, evaluator, dataset, valset, **kwargs) -> SimpleNamespace:
        for text, example in [(candidate, dataset[0]), (candidate, valset[0]), ("replacement", dataset[0])]:
            assert evaluator(text, deepcopy(example))[0] == 0.5
        assert planned.rows == original
        return SimpleNamespace(best_candidate=candidate, to_dict=lambda: {})

    monkeypatch.setattr(optimizer_module, "TaskRunner", runner)
    monkeypatch.setattr(optimizer_module, "optimize_anything", search)
    monkeypatch.setattr("nemo_gym.rollouts.rollout_collection.setup_server_client_utils", setup_server_client)
    monkeypatch.setattr(RolloutCollectionHelper, "run_outcomes", run_outcomes)
    monkeypatch.setattr(optimizer_module, "ModelServerClient", lambda *args, **kwargs: nullcontext(lambda p: "unused"))
    optimizer_module.optimize(output_dir=tmp_path / "search", registry_server=registry)

    assert len(runners) == 1
    assert runners[0].task_ids() == ["2", "0", "1"]
    assert config_reads == [registry]
    assert [row["task_id"]["task_id"] for row in dispatched] == ["2", "0", "2"]
    assert [row["task_input"]["responses_create_params"]["input"][0]["content"] for row in dispatched] == [
        candidate,
        candidate,
        "replacement",
    ]
    assert len({row["_ng_rollout_id"] for row in dispatched}) == 3
    assert planned.rows == original


def test_candidate_placement_preserves_identity_and_inputs(optimizer_module: ModuleType) -> None:
    row = {
        "task_id": {"taskset": "example", "task_id": "stable-id"},
        "task_input": {
            "expected_answer": "reference-only",
            "responses_create_params": {
                "input": [
                    {"role": "system", "content": "baseline"},
                    {"role": "user", "content": "unchanged user input"},
                ]
            },
        },
    }
    candidate = 'Keep {expected_answer} and {"format": "date"} literal.'
    placed = optimizer_module.place_candidate(candidate, row)
    assert placed["task_id"] == row["task_id"]
    assert placed["task_input"]["expected_answer"] == "reference-only"
    original = row["task_input"]["responses_create_params"]["input"]
    messages = placed["task_input"]["responses_create_params"]["input"]
    assert original[0]["content"] == "baseline"
    assert messages == [{"role": "system", "content": candidate}, original[1]]
    assert "reference-only" not in str(messages)


@pytest.fixture
def failure_case(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    optimizer_module: ModuleType,
    reflection_server: SimpleNamespace,
    small_plan: None,
) -> SimpleNamespace:
    """Exercise evaluator decisions with typed outcomes and real pooled HTTP connections."""
    state = SimpleNamespace(outcomes=[], calls=[], sessions=[], feedback=None)

    def runner(rows: list[dict[str, object]], *, registry_server: BaseServerConfig) -> SimpleNamespace:
        async def run_task(task_id: str) -> RolloutOutcome:
            state.calls.append((deepcopy(rows), task_id))
            session = get_global_aiohttp_client()
            state.sessions.append(session)
            async with session.get(f"http://{registry_server.host}:{registry_server.port}/") as reply:
                await reply.read()
            result = state.outcomes.pop(0) if len(state.outcomes) > 1 else state.outcomes[0]
            if isinstance(result, BaseException):
                raise result
            return result

        return SimpleNamespace(run_task=run_task)

    def search(*, evaluator, dataset, config, **kwargs) -> SimpleNamespace:
        state.score, state.feedback = evaluator("fixed candidate", dataset[0])
        assert all(session.closed for session in state.sessions)
        # Real reflector transition after all policy attempts have closed on their owner loop.
        assert config.reflection.reflection_lm("reflect on this result") == "proposed prompt"
        return SimpleNamespace(best_candidate="fixed candidate", to_dict=lambda: {})

    def run(*outcomes: RolloutOutcome | BaseException) -> None:
        state.outcomes = list(outcomes)
        try:
            optimizer_module.optimize(output_dir=tmp_path / "search", registry_server=reflection_server.registry)
        finally:
            assert all(session.closed for session in state.sessions)
            assert not is_global_aiohttp_client_setup()
            assert not any(thread.name == "nemo-gym-model-server-client" for thread in enumerate_threads())

    monkeypatch.setattr(optimizer_module, "TaskRunner", runner)
    monkeypatch.setattr(optimizer_module, "optimize_anything", search)
    state.run = run
    return state


def never_sent(**overrides: object) -> TaskFailure:
    return TaskFailure(
        **{
            "kind": "agent_request_failed",
            "source": "collector",
            "delivery": "not_sent",
            "reason": "Connection refused on every dispatch attempt",
            "exception_type": "ClientConnectorError",
            **overrides,
        }
    )


def policy_failure(kind: str, **overrides: object) -> TaskFailure:
    return TaskFailure(
        **{
            "kind": kind,
            "source": "environment",
            "delivery": "delivered",
            "stage": "agent",
            "reason": "specific policy outcome",
            **overrides,
        }
    )


def test_date_failure_retries_exact_candidate_task_then_reflects(failure_case: SimpleNamespace) -> None:
    failure_case.run(RolloutOutcome(reward=None, failure=never_sent()), RolloutOutcome(reward=0.25))
    assert failure_case.score == 0.25
    assert failure_case.calls[0] == failure_case.calls[1]
    assert failure_case.sessions[0] is not failure_case.sessions[1]


def test_three_date_attempts_exhaust_without_a_score(failure_case: SimpleNamespace) -> None:
    with pytest.raises(RuntimeError, match="after 3 attempts") as error:
        failure_case.run(
            RolloutOutcome(reward=None, failure=never_sent(reason="first refusal")),
            RolloutOutcome(reward=None, failure=never_sent(reason="second refusal")),
            RolloutOutcome(reward=None, failure=never_sent(reason="third refusal")),
        )
    assert "third refusal" in str(error.value)
    assert failure_case.calls[0] == failure_case.calls[1] == failure_case.calls[2]
    assert failure_case.feedback is None


@pytest.mark.parametrize("reward", [0.0, 0.5, 1.0])
def test_finite_grade_including_wrong_answer_zero_is_final(failure_case: SimpleNamespace, reward: float) -> None:
    failure_case.run(RolloutOutcome(reward=reward, prompt="question", output="answer"))
    assert failure_case.score == reward
    assert failure_case.feedback == {"input": "question", "output": "answer", "reward": reward}


@pytest.mark.parametrize(
    "kind",
    [
        "model_context_limit",
        "model_policy_response_timeout",
        "agent_limit",
        "agent_invalid_output",
        "agent_timeout",
        "malformed_answer",
    ],
)
@pytest.mark.parametrize("stage", [None, "agent"])
def test_explicit_model_failures_count_once_with_diagnostics(
    failure_case: SimpleNamespace, kind: str, stage: str | None
) -> None:
    failure_case.run(RolloutOutcome(reward=None, failure=policy_failure(kind, stage=stage), output="partial answer"))
    assert failure_case.score == 0.0
    assert failure_case.feedback["error"] == "specific policy outcome"
    assert failure_case.feedback["output"] == "partial answer"


@pytest.mark.parametrize(
    "outcome",
    [
        RolloutOutcome(reward=None, failure=never_sent(exception_type=None)),
        RolloutOutcome(reward=None, failure=never_sent(exception_type="ClientConnectorDNSError")),
        RolloutOutcome(reward=None, failure=never_sent(exception_type="ClientConnectorCertificateError")),
        RolloutOutcome(reward=None, failure=never_sent(delivery="possibly_delivered")),
        RolloutOutcome(reward=None, failure=never_sent(delivery="delivered")),
        RolloutOutcome(reward=None, failure=never_sent(stage="admission")),
        RolloutOutcome(reward=None, failure=never_sent(http_status=503)),
        RolloutOutcome(reward=0.0, failure=never_sent()),
        RolloutOutcome(reward=None, failure=never_sent(kind="environment_protocol_violation")),
        RolloutOutcome(reward=None, failure=policy_failure("model_request_error", http_status=503)),
        RolloutOutcome(
            reward=None, failure=policy_failure("model_request_error", http_status=400, reason="unsupported top_p")
        ),
        RolloutOutcome(reward=None, failure=policy_failure("model_request_error", http_status=401)),
        RolloutOutcome(reward=None, failure=policy_failure("model_request_rejected")),
        RolloutOutcome(reward=None, failure=policy_failure("provider_oom_killed")),
        RolloutOutcome(reward=None, failure=policy_failure("unknown")),
        RolloutOutcome(reward=None, failure=policy_failure("")),
        RolloutOutcome(reward=None, failure=policy_failure("model_server_queue_timeout")),
        RolloutOutcome(
            reward=None, failure=policy_failure("judge_failed", stage="verification"), output="saved answer"
        ),
        RolloutOutcome(reward=None, failure=policy_failure("agent_invalid_output", stage="verification")),
        RolloutOutcome(reward=None, failure=policy_failure("agent_invalid_output", stage="seed")),
        RolloutOutcome(reward=None, failure=policy_failure("model_context_limit", http_status=400)),
        RolloutOutcome(reward=None, failure=policy_failure("model_context_limit", source="collector")),
        RolloutOutcome(reward=0.0, failure=policy_failure("model_context_limit"), masked=True),
        RolloutOutcome(reward=float("nan"), failure=policy_failure("model_context_limit")),
        RolloutOutcome(reward=1.0, failure=policy_failure("agent_limit")),
    ],
)
def test_inconclusive_faults_retry_three_times_without_scoring(
    failure_case: SimpleNamespace, outcome: RolloutOutcome
) -> None:
    with pytest.raises(RuntimeError, match="no valid score after 3 attempts") as error:
        failure_case.run(outcome)
    assert outcome.failure.kind in str(error.value)
    assert len(failure_case.calls) == 3
    assert failure_case.feedback is None


def test_first_attempt_exception_is_unchanged(failure_case: SimpleNamespace) -> None:
    original = ValueError("broken producer")
    with pytest.raises(ValueError, match="^broken producer$") as error:
        failure_case.run(original)
    assert error.value is original
    assert not hasattr(original, "__notes__")
    assert all(session.closed for session in failure_case.sessions)
    assert len(failure_case.sessions) == 1


@pytest.mark.parametrize("after_retry", [False, True])
def test_cancellation_propagates_and_closes_pools(failure_case: SimpleNamespace, after_retry: bool) -> None:
    original = asyncio.CancelledError("stop evaluation")
    outcomes = [RolloutOutcome(reward=None, failure=never_sent())] if after_retry else []
    with pytest.raises(asyncio.CancelledError) as error:
        failure_case.run(*outcomes, original)
    assert error.value is original
    assert not hasattr(original, "__notes__")
    assert len(failure_case.sessions) == (2 if after_retry else 1)
    assert all(session.closed for session in failure_case.sessions)


@pytest.mark.parametrize(
    "failure,reported_class",
    [
        (policy_failure("model_request_error", http_status=400), "model"),
        (policy_failure("model_request_error", http_status=401), "model"),
        (policy_failure("model_request_error", http_status=503), "evaluation"),
        (policy_failure("provider_oom_killed"), "model"),
        (policy_failure("model_context_limit", stage="verification"), "evaluation"),
    ],
)
def test_reporting_class_is_not_recipe_scoring_permission(
    failure_case: SimpleNamespace, failure: TaskFailure, reported_class: str
) -> None:
    from nemo_gym.core import classify_failure

    assert (
        classify_failure(failure_kind=failure.kind, stage=failure.stage, http_status=failure.http_status)
        == reported_class
    )
    with pytest.raises(RuntimeError, match="no valid score"):
        failure_case.run(RolloutOutcome(reward=None, failure=failure))


@pytest.mark.usefixtures("small_plan")
def test_real_task_runner_retries_masked_date_result_with_one_configuration_read(
    monkeypatch: pytest.MonkeyPatch,
    optimizer_module: ModuleType,
    reflection_server: SimpleNamespace,
    tmp_path: Path,
) -> None:
    server = {"host": "127.0.0.1", "port": reflection_server.registry.port, "name": "dates_environment"}
    reflection_server.config = {
        "environment_server_routes": {"dates": "dates_environment"},
        "dates_environment": {"environment_servers": {"single_agent_turn": server}},
    }
    reflection_server.episodes = []
    observed = []

    class MaskedFirstRunner(TaskRunner):
        async def run_task(self, task_id: str) -> RolloutOutcome:
            outcome = await super().run_task(task_id)
            observed.append(outcome)
            return RolloutOutcome(reward=outcome.reward, masked=len(observed) == 1)

    def search(*, evaluator, valset, **kwargs):
        assert evaluator("candidate", valset[0])[0] == 0.5
        return SimpleNamespace(best_candidate="candidate", to_dict=lambda: {})

    monkeypatch.setattr(optimizer_module, "ModelServerClient", lambda *a, **kw: nullcontext(None))
    monkeypatch.setattr(optimizer_module, "TaskRunner", MaskedFirstRunner)
    monkeypatch.setattr(optimizer_module, "optimize_anything", search)
    optimizer_module.optimize(output_dir=tmp_path / "search", registry_server=reflection_server.registry)
    assert len(observed) == len(reflection_server.episodes) == 2
    assert reflection_server.paths.count("/global_config_dict_yaml") == 1
    assert not is_global_aiohttp_client_setup()


@pytest.mark.parametrize(
    "first,second",
    [
        (RolloutOutcome(reward=0.0, masked=True), RolloutOutcome(reward=None)),
        (RolloutOutcome(reward=float("nan")), RolloutOutcome(reward=float("inf"))),
        (
            RolloutOutcome(reward=None, failure=policy_failure("model_request_error", http_status=503)),
            RolloutOutcome(reward=None, failure=policy_failure("judge_failed", stage="verification")),
        ),
    ],
)
def test_third_date_attempt_can_recover(
    failure_case: SimpleNamespace, first: RolloutOutcome, second: RolloutOutcome
) -> None:
    failure_case.run(first, second, RolloutOutcome(reward=0.0))
    assert failure_case.score == 0.0
    assert len(failure_case.calls) == 3
    assert failure_case.calls[0] == failure_case.calls[1] == failure_case.calls[2]


def test_terminal_infrastructure_failure_stops_without_model_zero(failure_case: SimpleNamespace) -> None:
    with pytest.raises(RuntimeError, match="after 1 attempts"):
        failure_case.run(RolloutOutcome(reward=None, failure=never_sent(terminal=True)))
    assert len(failure_case.calls) == 1
    assert failure_case.feedback is None


@pytest.mark.usefixtures("small_plan")
@pytest.mark.parametrize("after_checkpoint", [False, True])
def test_real_gepa_native_cache_and_checkpoint_after_interruption(
    monkeypatch: pytest.MonkeyPatch,
    optimizer_module: ModuleType,
    reflection_server: SimpleNamespace,
    tmp_path: Path,
    after_checkpoint: bool,
) -> None:
    from gepa.core.state import GEPAState

    records, sessions, loads = [], [], []
    interrupt = not after_checkpoint

    def runner(rows, **kwargs):
        by_id = {row["task_id"]["task_id"]: row for row in rows}

        async def run_task(task_id):
            nonlocal interrupt
            candidate = by_id[task_id]["task_input"]["responses_create_params"]["input"][0]["content"]
            records.append((task_id, candidate))
            sessions.append(get_global_aiohttp_client())
            async with sessions[-1].get(
                f"http://{reflection_server.registry.host}:{reflection_server.registry.port}/"
            ) as r:
                await r.read()
            if interrupt and len(records) == 2:
                interrupt = False
                raise RuntimeError("interrupted unfinished evaluation")
            return RolloutOutcome(reward=0.5, prompt="date", output="normalized date")

        return SimpleNamespace(run_task=run_task)

    reflection_interrupted = False
    reflector = optimizer_module.ModelServerClient

    class InterruptingReflector(reflector):
        def __call__(self, prompt, **params):
            nonlocal reflection_interrupted
            if after_checkpoint and not reflection_interrupted:
                reflection_interrupted = True
                raise KeyboardInterrupt("interrupted proposal after checkpoint")
            return super().__call__(prompt, **params)

    monkeypatch.setattr(optimizer_module, "ModelServerClient", InterruptingReflector)
    original_load = GEPAState.load

    def load(path):
        loads.append(path)
        return original_load(path)

    monkeypatch.setattr(GEPAState, "load", load)
    monkeypatch.setattr(optimizer_module, "TaskRunner", runner)
    engine = optimizer_module.EngineConfig
    monkeypatch.setattr(optimizer_module, "EngineConfig", lambda **kw: engine(**{**kw, "max_candidate_proposals": 1}))
    output = tmp_path / "resume"
    with pytest.raises(KeyboardInterrupt if after_checkpoint else RuntimeError, match="interrupted"):
        optimizer_module.optimize(output_dir=output, registry_server=reflection_server.registry)
    checkpoint = output / "gepa_state.bin"
    assert checkpoint.exists() == after_checkpoint
    assert len(list((output / "fitness_cache").glob("*.pkl"))) >= 1
    assert not (output / "best_prompt.yaml").exists()
    first = records[0]
    unfinished = records[1] if not after_checkpoint else None
    reflection_server.status = 200
    best = optimizer_module.optimize(output_dir=output, registry_server=reflection_server.registry)
    assert best.exists() and checkpoint.exists()
    assert records.count(first) == 1  # Seed validation is requested before GEPA loads its checkpoint.
    if unfinished:
        assert records.count(unfinished) == 2
    assert bool(loads) == after_checkpoint
    assert not (output / "completed_evaluations").exists()
    assert not (output / "run_identity.json").exists()
    assert all(session.closed for session in sessions)
    assert not is_global_aiohttp_client_setup()
    count = len(records)
    optimizer_module.optimize(output_dir=output, registry_server=reflection_server.registry)
    assert len(records) == count  # This installed GEPA version reuses these completed native-cache entries.
