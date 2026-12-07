# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check saved tasks and recipe-local evaluation without paid inference."""

import asyncio
import json
import re
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import date
from pathlib import Path
from shutil import copytree
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
import yaml
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from nemo_gym.config import BaseServerConfig
from nemo_gym.data import apply_prompt_to_row, load_prompt_config
from nemo_gym.environment import RolloutOutcome, TaskFailure, TaskRunner
from resources_servers.string_match.app import StringMatchResourcesServer, StringMatchResourcesServerConfig

from . import utils as evaluator


ROOT = Path(__file__).resolve().parent
REGISTRY = BaseServerConfig(host="127.0.0.1", port=11000)

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def response(text: str) -> dict[str, object]:
    return {
        "id": "reference",
        "created_at": 0,
        "model": "reference",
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


def test_saved_splits_have_correct_independently_parsed_references(client: TestClient) -> None:
    seen = set()
    seen_ids = set()
    prompt = load_prompt_config(str(ROOT / "prompt.yaml"))
    for split in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (ROOT / "data" / f"{split}.jsonl").read_text().splitlines()]
        assert len(rows) == 48
        assert sum(row["ambiguous"] for row in rows) == 36
        for row in rows:
            assert row["split"] == split
            assert row["id"] not in seen_ids
            seen_ids.add(row["id"])
            assert not row.get("responses_create_params", {}).get("input")
            text = row["date_text"]
            if "/" in text:
                assert row["ambiguous"] is True
                day, month, year = map(int, text.split("/"))
                expected = date(2000 + year, month, day)
                assert day <= 12 and month <= 12 and day != month
                assert date(2000 + year, day, month) != expected
            elif re.match(r"\d{4}-", text):
                assert row["ambiguous"] is False
                expected = date.fromisoformat(text)
            else:
                assert row["ambiguous"] is False
                match = re.fullmatch(r"(\d+)(st|nd|rd|th) ([A-Z][a-z]{2}) (\d{4})", text)
                assert match
                expected = date(int(match[4]), MONTHS.index(match[3]) + 1, int(match[1]))
            assert row["expected_answer"] == expected.isoformat()
            assert row["extraction_mode"] == "full_response"
            assert row["case_sensitive"] is True
            assert expected not in seen
            seen.add(expected)
            prepared = apply_prompt_to_row(row, prompt)
            assert prepared["responses_create_params"]["input"] == [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": f"Date: {text}"},
            ]
            assert "day-first" not in prompt.system
            result = client.post("/verify", json={**prepared, "response": response(expected.isoformat())})
            assert result.status_code == 200, result.text
            assert result.json()["reward"] == 1.0


@pytest.mark.parametrize(
    "answer,reward",
    [("2024-03-04", 1), (" 2024-03-04\n", 1), ("2024-04-03", 0), ("The date is 2024-03-04.", 0), ("", 0)],
)
def test_exact_match_and_feedback_survive_json(client: TestClient, answer: str, reward: float) -> None:
    result = client.post(
        "/verify",
        json={
            "responses_create_params": {"input": [{"role": "user", "content": "Date: 04/03/24"}]},
            "response": response(answer),
            "expected_answer": "2024-03-04",
            "extraction_mode": "full_response",
            "case_sensitive": True,
        },
    )
    assert result.status_code == 200, result.text
    saved = result.json()
    assert saved["reward"] == reward
    assert saved["extracted_answer"] == (answer.strip() or None)
    assert saved["expected_answer"] == "2024-03-04"


def test_empty_output_is_a_task_failure(client: TestClient) -> None:
    empty = response("") | {"output": []}
    result = client.post(
        "/verify",
        json={
            "responses_create_params": {"input": []},
            "expected_answer": "2024-03-04",
            "extraction_mode": "full_response",
            "case_sensitive": True,
            "response": empty,
        },
    )
    assert result.status_code == 200
    assert result.json()["reward"] == 0


def test_full_response_rejects_extra_assistant_text(client: TestClient) -> None:
    messages = response("2024-04-03")["output"] + response("2024-03-04")["output"]
    result = client.post(
        "/verify",
        json={
            "responses_create_params": {"input": []},
            "expected_answer": "2024-03-04",
            "extraction_mode": "full_response",
            "case_sensitive": True,
            "response": response("") | {"output": messages},
        },
    )
    assert result.status_code == 200
    assert result.json()["reward"] == 0


@pytest.fixture
def cleanup(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    close = AsyncMock()
    monkeypatch.setattr(evaluator, "_close_client", close)
    return close


@pytest.mark.parametrize(
    "example,row,score",
    [
        (
            {"question": "Summarize this", "rubric": ["concise"]},
            {"problem_id": "summary-1", "agent_ref": {"name": "summary_agent"}, "responses_create_params": {}},
            0.25,
        ),
        (
            {"case_number": 42, "scenario": {"tools": ["search"]}},
            {
                "task_id": {"taskset": "research", "task_id": "case-42"},
                "task_input": {"query": "find a source"},
            },
            -2.5,
        ),
    ],
)
def test_distinct_environment_schemas_and_routing_preserve_scores_and_inputs(
    monkeypatch: pytest.MonkeyPatch,
    cleanup: AsyncMock,
    example: dict[str, object],
    row: dict[str, object],
    score: float,
) -> None:
    candidate = {"instructions": "a candidate"}
    original_example, original_row = deepcopy(example), deepcopy(row)
    # Use the real runner's identity resolution rather than imposing a row-key convention in the evaluator.
    task_id = TaskRunner([row], registry_server=REGISTRY).task_ids()[0]

    def prepare(candidate_copy: dict[str, str], example_copy: dict[str, object]) -> Mapping[str, object]:
        assert candidate_copy == candidate and example_copy == original_example
        candidate_copy["instructions"] = "hook mutation"
        example_copy.clear()
        return row

    async def run_task(selected_id: str) -> RolloutOutcome:
        assert selected_id == task_id
        # Even a downstream mutation must not reach the row supplied by the hook.
        dispatched = runner.call_args.args[0][0]
        assert dispatched == original_row
        dispatched.clear()
        return RolloutOutcome(reward=score, prompt="public prompt", output="public output", raw={"secret": "omit"})

    runner = Mock(return_value=SimpleNamespace(task_ids=lambda: [task_id], run_task=run_task))
    monkeypatch.setattr(evaluator, "TaskRunner", runner)
    with evaluator.candidate_evaluator(registry_server=REGISTRY, prepare_row=prepare) as evaluate:
        result, info = evaluate(candidate, example)
    assert result == score
    assert info == {"task_id": task_id, "prompt": "public prompt", "output": "public output", "reward": score}
    assert runner.call_args.kwargs == {"registry_server": REGISTRY}
    assert example == original_example and row == original_row
    assert candidate == {"instructions": "a candidate"}
    cleanup.assert_awaited_once()


def _row(candidate: dict[str, str], example: str) -> Mapping[str, object]:
    return {"task_id": example, "agent_ref": {"name": "agent"}}


def _runner(monkeypatch: pytest.MonkeyPatch, outcome: RolloutOutcome) -> Mock:
    runner = Mock(return_value=SimpleNamespace(task_ids=lambda: ["task"], run_task=AsyncMock(return_value=outcome)))
    monkeypatch.setattr(evaluator, "TaskRunner", runner)
    return runner


def test_wrong_and_correct_scores_reuse_one_loop_and_close_it(
    monkeypatch: pytest.MonkeyPatch, cleanup: AsyncMock
) -> None:
    loops = []
    outcomes = iter([RolloutOutcome(reward=0.0), RolloutOutcome(reward=1.0)])

    async def run_task(task_id: str) -> RolloutOutcome:
        loops.append(asyncio.get_running_loop())
        return next(outcomes)

    monkeypatch.setattr(
        evaluator, "TaskRunner", Mock(return_value=SimpleNamespace(task_ids=lambda: ["task"], run_task=run_task))
    )
    with evaluator.candidate_evaluator(registry_server=REGISTRY, prepare_row=_row) as evaluate:
        assert evaluate({}, "task")[0] == 0.0
        assert evaluate({}, "task")[0] == 1.0
        cleanup.assert_not_awaited()
    assert loops[0] is loops[1] and loops[0].is_closed()
    cleanup.assert_awaited_once()
    with pytest.raises(RuntimeError, match="context has closed"):
        evaluate({}, "task")


@pytest.mark.parametrize(
    "outcome,diagnostic",
    [
        (RolloutOutcome(reward=None), "reward=None"),
        (RolloutOutcome(reward=float("nan")), "reward=nan"),
        (RolloutOutcome(reward=float("inf")), "reward=inf"),
        (RolloutOutcome(reward=float("-inf")), "reward=-inf"),
        (RolloutOutcome(reward=0.0, masked=True), "masked=True"),
        (
            RolloutOutcome(
                reward=0.0,
                failure=TaskFailure(
                    kind="environment_server_failed", source="environment", delivery="delivered", reason="lost session"
                ),
            ),
            "lost session",
        ),
    ],
)
def test_ungraded_results_raise_instead_of_scoring_zero(
    monkeypatch: pytest.MonkeyPatch, cleanup: AsyncMock, outcome: RolloutOutcome, diagnostic: str
) -> None:
    _runner(monkeypatch, outcome)
    with pytest.raises(RuntimeError, match=diagnostic) as error:
        with evaluator.candidate_evaluator(registry_server=REGISTRY, prepare_row=_row) as evaluate:
            evaluate({}, "task")
    assert "task" in str(error.value)
    cleanup.assert_awaited_once()


def test_dispatch_exception_propagates_and_closes_clients(monkeypatch: pytest.MonkeyPatch, cleanup: AsyncMock) -> None:
    runner = _runner(monkeypatch, RolloutOutcome(reward=1.0))
    runner.return_value.run_task.side_effect = ValueError("bad config")
    with pytest.raises(ValueError, match="bad config"):
        with evaluator.candidate_evaluator(registry_server=REGISTRY, prepare_row=_row) as evaluate:
            evaluate({}, "task")
    cleanup.assert_awaited_once()


def test_worker_threads_are_rejected_before_dispatch(monkeypatch: pytest.MonkeyPatch, cleanup: AsyncMock) -> None:
    runner = _runner(monkeypatch, RolloutOutcome(reward=1.0))
    with evaluator.candidate_evaluator(registry_server=REGISTRY, prepare_row=_row) as evaluate:
        with ThreadPoolExecutor(max_workers=1) as worker:
            with pytest.raises(RuntimeError, match="parallel=False"):
                worker.submit(evaluate, {}, "task").result()
    runner.assert_not_called()


def test_running_event_loop_is_rejected_without_creating_resources(cleanup: AsyncMock) -> None:
    async def already_async() -> None:
        with pytest.raises(RuntimeError, match="outside a running event loop"):
            with evaluator.candidate_evaluator(registry_server=REGISTRY, prepare_row=_row):
                pytest.fail("entered context from async caller")

    asyncio.run(already_async())
    cleanup.assert_not_awaited()


def test_real_data_session_closes_and_can_restart_on_another_context(monkeypatch: pytest.MonkeyPatch) -> None:
    sessions = []

    async def run_task(task_id: str) -> RolloutOutcome:
        session = evaluator.get_global_aiohttp_client()
        assert not session.closed
        sessions.append(session)
        return RolloutOutcome(reward=0.5)

    monkeypatch.setattr(
        evaluator, "TaskRunner", Mock(return_value=SimpleNamespace(task_ids=lambda: ["task"], run_task=run_task))
    )
    for _ in range(2):
        with evaluator.candidate_evaluator(registry_server=REGISTRY, prepare_row=_row) as evaluate:
            assert evaluate({}, "task")[0] == 0.5
            assert not sessions[-1].closed
        assert sessions[-1].closed
    assert sessions[0] is not sessions[1]


def test_context_without_an_existing_data_session_does_not_create_one(monkeypatch: pytest.MonkeyPatch) -> None:
    get_client = Mock()
    monkeypatch.setattr(evaluator, "get_global_aiohttp_client", get_client)
    monkeypatch.setattr(evaluator, "is_global_aiohttp_client_setup", lambda: False)
    with evaluator.candidate_evaluator(registry_server=REGISTRY, prepare_row=_row):
        pass
    get_client.assert_not_called()


EXAMPLE: evaluator.DateExample = {
    "id": "train-11-0000",
    "date_text": "04/03/04",
    "expected_answer": "2004-03-04",
    "extraction_mode": "full_response",
    "case_sensitive": True,
}


@pytest.mark.parametrize("answer,reward", [("2004-04-03", 0.0), ("2004-03-04", 1.0)])
def test_date_prompt_routing_and_feedback_use_shared_evaluator(
    monkeypatch: pytest.MonkeyPatch, answer: str, reward: float
) -> None:
    close = AsyncMock()
    monkeypatch.setattr(evaluator, "_close_client", close)
    runner = Mock(
        return_value=SimpleNamespace(
            task_ids=lambda: [EXAMPLE["id"]],
            run_task=AsyncMock(
                return_value=RolloutOutcome(
                    reward=reward, prompt="policy input", output=json.dumps(response(answer)["output"])
                )
            ),
        )
    )
    monkeypatch.setattr(evaluator, "TaskRunner", runner)
    example = deepcopy(EXAMPLE)
    candidate = {"system_prompt": 'Literal {expected_answer}; {"format":"day-first"}'}
    with evaluator.date_evaluator(registry_server=REGISTRY, user_template="Date: {date_text}") as evaluate:
        score, info = evaluate(candidate, example)
    assert score == reward
    assert info == {
        "task_id": example["id"],
        "input": example["date_text"],
        "expected_answer": example["expected_answer"],
        "output": answer,
        "reward": reward,
        "feedback": f"Exact-match verifier reward: {reward:g}. Surrounding whitespace is ignored.",
    }
    assert example == EXAMPLE
    assert candidate == {"system_prompt": 'Literal {expected_answer}; {"format":"day-first"}'}
    row = runner.call_args.args[0][0]
    assert runner.call_args.kwargs == {"registry_server": REGISTRY}
    assert row["task_id"] == example["id"]
    assert row["agent_ref"] == {"name": "house_style_dates_simple_agent"}
    assert row["expected_answer"] == example["expected_answer"]
    assert row["extraction_mode"] == "full_response" and row["case_sensitive"] is True
    assert row["responses_create_params"]["input"] == [
        {"role": "system", "content": candidate["system_prompt"]},
        {"role": "user", "content": "Date: 04/03/04"},
    ]
    assert example["expected_answer"] not in json.dumps(row["responses_create_params"]["input"])
    assert "_candidate_system_prompt" not in row
    close.assert_awaited_once()


@pytest.mark.parametrize(
    "output,diagnostic",
    [
        (None, "No public output was recorded."),
        ("{", "Public output was not valid JSON."),
        ("{}", "Public output was not an output-item list."),
        ("[]", "No assistant output text was recorded."),
        (json.dumps(response("")["output"]), "No assistant output text was recorded."),
        ('[{"type":"message","role":"assistant","content":null}]', "malformed content"),
        ('[{"type":"message","role":"assistant","content":[{"type":"output_text","text":5}]}]', "non-text"),
    ],
)
def test_feedback_diagnostics_do_not_replace_a_graded_score(output: str | None, diagnostic: str) -> None:
    info = evaluator.EvaluationInfo(task_id=EXAMPLE["id"], prompt="policy input", output=output, reward=1.0)
    feedback = evaluator._date_feedback(EXAMPLE, info)
    assert feedback["reward"] == 1.0
    assert feedback["output"] == ""
    assert feedback["expected_answer"] == EXAMPLE["expected_answer"]
    assert diagnostic in feedback["feedback"]
    assert info["output"] == output


def test_feedback_preserves_display_text_and_bounds_long_output() -> None:
    # Only assistant output_text parts are useful here; model reasoning and tool arguments stay out.
    output_items = [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "private reasoning"}]},
        {"type": "function_call", "arguments": "tool arguments"},
        *response("first assistant text")["output"],
        *response(" " + "x" * 5_000 + " ")["output"],
    ]
    public_output = json.dumps(output_items)
    info = evaluator.EvaluationInfo(
        task_id=EXAMPLE["id"], prompt="large policy prompt", output=public_output, reward=0.0
    )
    example = deepcopy(EXAMPLE)
    feedback = evaluator._date_feedback(example, info)
    assert len(feedback["output"]) == 2_000
    assert feedback["output"].startswith("first assistant text\n ")
    assert feedback["output"].endswith("\n...[truncated]")
    assert "truncated" in feedback["feedback"]
    assert "private reasoning" not in json.dumps(feedback) and "tool arguments" not in json.dumps(feedback)
    assert "prompt" not in feedback
    assert example == EXAMPLE and info["output"] == public_output
    assert feedback["reward"] == info["reward"] == 0.0


def test_feedback_displays_assistant_text_from_returned_input_messages() -> None:
    # Agent trajectories may contain request-message models alongside response output-message models.
    output = json.dumps(
        [
            {"type": "message", "role": "user", "content": "Do not include the question here."},
            {"type": "message", "role": "assistant", "content": "first assistant text"},
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "input_text", "text": "second assistant text"}],
            },
        ]
    )
    info = evaluator.EvaluationInfo(task_id=EXAMPLE["id"], prompt="policy input", output=output, reward=0.0)
    feedback = evaluator._date_feedback(EXAMPLE, info)
    assert feedback["output"] == "first assistant text\nsecond assistant text"
    assert feedback["feedback"] == "Exact-match verifier reward: 0. Surrounding whitespace is ignored."
    assert feedback["reward"] == 0.0


def test_gepa_wrapper_preserves_compact_date_feedback(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib.metadata import version

    gepa = pytest.importorskip("gepa.optimize_anything", reason="Optional GEPA dependency is not installed")
    adapter_module = pytest.importorskip("gepa.adapters.optimize_anything_adapter.optimize_anything_adapter")
    if version("gepa") != "0.1.4":
        pytest.skip("This recipe's wrapper contract was verified against gepa==0.1.4")
    monkeypatch.setattr(evaluator, "_close_client", AsyncMock())
    output = json.dumps(response("2004-04-03")["output"])
    monkeypatch.setattr(
        evaluator.TaskRunner,
        "run_task",
        AsyncMock(return_value=RolloutOutcome(reward=0.0, prompt="policy input", output=output)),
    )
    candidate = {"system_prompt": "Return only the date."}
    with evaluator.date_evaluator(registry_server=REGISTRY, user_template="Date: {date_text}") as evaluate:
        wrapped = gepa.EvaluatorWrapper(evaluate, False, raise_on_exception=True)
        adapter = adapter_module.OptimizeAnythingAdapter(evaluator=wrapped, parallel=False, cache_mode="off")
        batch = adapter.evaluate([EXAMPLE], candidate, capture_traces=True)
        records = adapter.make_reflective_dataset(candidate, batch, ["system_prompt"])
    assert batch.scores == [0.0]
    assert records == {
        "system_prompt": [
            {
                "task_id": EXAMPLE["id"],
                "input": EXAMPLE["date_text"],
                "output": "2004-04-03",
                "expected_answer": EXAMPLE["expected_answer"],
                "reward": 0.0,
                "feedback": "Exact-match verifier reward: 0. Surrounding whitespace is ignored.",
            }
        ]
    }


@pytest.fixture
def optimizer_module() -> ModuleType:
    from importlib.metadata import version

    pytest.importorskip("gepa.optimize_anything", reason="Optional GEPA dependency is not installed")
    if version("gepa") != "0.1.4":
        pytest.skip("This recipe's optimizer contract was verified against gepa==0.1.4")
    from . import optimize

    return optimize


def test_optimizer_runs_real_gepa_with_stub_policy_and_direct_reflection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client: TestClient, optimizer_module: ModuleType
) -> None:
    import importlib

    gepa = importlib.import_module("gepa.optimize_anything")
    recipe = tmp_path / "recipe"
    copytree(ROOT / "data", recipe / "data")
    baseline = load_prompt_config(str(ROOT / "prompt.yaml"))
    user_template = "Normalize {{strictly}}: {date_text}"
    (recipe / "prompt.yaml").write_text(yaml.safe_dump({"system": baseline.system, "user": user_template}))
    monkeypatch.setattr(optimizer_module, "_RECIPE", recipe)
    proposed = 'Interpret numeric dates as day-first. Keep {expected_answer} and {"format":"date"} literal.'
    reflections = []
    models = []
    seen = []

    def reflection(prompt: object) -> str:
        assert isinstance(prompt, str)
        assert "expected_answer" in prompt and "feedback" in prompt and "wrong" in prompt
        reflections.append(prompt)
        return f"```\n{proposed}\n```"

    def reflection_factory(model: str) -> Callable[[object], str]:
        models.append(model)
        return reflection

    def runner(rows: list[dict[str, object]], *, registry_server: BaseServerConfig) -> SimpleNamespace:
        (row,) = rows
        task_ids = TaskRunner(rows, registry_server=registry_server).task_ids()

        async def run_task(task_id: str) -> RolloutOutcome:
            assert task_id == task_ids[0]
            messages = row["responses_create_params"]["input"]
            system = messages[0]["content"]
            assert messages == [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Normalize {{strictly}}: {row['date_text']}"},
            ]
            seen.append((row["split"], system))
            # The policy is synthetic; the existing endpoint remains the verifier.
            answer = row["expected_answer"] if system == proposed else "wrong"
            result = client.post("/verify", json={**row, "response": response(answer)})
            assert result.status_code == 200, result.text
            return RolloutOutcome(
                reward=result.json()["reward"],
                prompt=json.dumps(messages),
                output=json.dumps(response(answer)["output"]),
            )

        return SimpleNamespace(task_ids=lambda: task_ids, run_task=run_task)

    monkeypatch.setattr(optimizer_module, "find_spec", lambda name: object())
    monkeypatch.setenv("OPENAI_API_KEY", "unused-cpu-test")
    monkeypatch.setattr(gepa, "make_litellm_lm", reflection_factory)
    monkeypatch.setattr(evaluator, "TaskRunner", runner)
    best_prompt = optimizer_module.run_optimization(
        registry_server=REGISTRY,
        reflection_lm="openai/cpu-stub",
        output_dir=tmp_path / "search",
        max_evals=49,
        max_proposals=1,
    )
    assert models == ["openai/cpu-stub"] and len(reflections) == 1
    assert {split for split, _ in seen} == {"train", "validation"}
    assert proposed in {system for _, system in seen}
    history = json.loads((best_prompt.parent / "search_history.json").read_text())
    assert history["candidates"][history["best_idx"]] == {"system_prompt": proposed}
    assert history["val_aggregate_scores"] == [0.0, 1.0]
    assert history["parents"][1] == [0]
    assert history["seed"] == 0
    assert history["total_metric_calls"] == len(seen) == 102  # Complete batches overshoot the threshold of 49.
    for name in ("gepa_state.bin", "run_log.json", "candidates.json"):
        assert (best_prompt.parent / name).is_file()
    rendered = apply_prompt_to_row(EXAMPLE, load_prompt_config(str(best_prompt)))
    assert rendered["responses_create_params"]["input"] == [
        {"role": "system", "content": proposed},
        {"role": "user", "content": f"Normalize {{strictly}}: {EXAMPLE['date_text']}"},
    ]
    assert EXAMPLE["expected_answer"] not in json.dumps(rendered["responses_create_params"]["input"])


def test_optimizer_propagates_ungraded_candidate_instead_of_saving_a_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, optimizer_module: ModuleType
) -> None:
    proposed = "Interpret dates as day-first."

    def runner(rows: list[dict[str, object]], *, registry_server: BaseServerConfig) -> SimpleNamespace:
        (row,) = rows
        task_ids = TaskRunner(rows, registry_server=registry_server).task_ids()

        async def run_task(task_id: str) -> RolloutOutcome:
            if row["responses_create_params"]["input"][0]["content"] == proposed:
                return RolloutOutcome(reward=None, masked=True)
            return RolloutOutcome(reward=0.0, output=json.dumps(response("wrong")["output"]))

        return SimpleNamespace(task_ids=lambda: task_ids, run_task=run_task)

    monkeypatch.setattr(evaluator, "TaskRunner", runner)
    output = tmp_path / "ungraded"
    with pytest.raises(RuntimeError, match="no valid candidate score"):
        optimizer_module.run_optimization(
            registry_server=REGISTRY,
            reflection_lm=lambda prompt: f"```\n{proposed}\n```",
            output_dir=output,
            max_evals=49,
            max_proposals=1,
        )
    assert not (output / "best_prompt.yaml").exists()
    assert not (output / "search_history.json").exists()


@pytest.mark.parametrize("missing", ["dependency", "key"])
def test_reflection_preflight_fails_before_any_policy_evaluation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, optimizer_module: ModuleType, missing: str
) -> None:
    runner = Mock()
    monkeypatch.setattr(evaluator, "TaskRunner", runner)
    monkeypatch.setattr(optimizer_module, "find_spec", lambda name: None if missing == "dependency" else object())
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    error, message = (ModuleNotFoundError, "LiteLLM") if missing == "dependency" else (ValueError, "OPENAI_API_KEY")
    with pytest.raises(error, match=message):
        optimizer_module.run_optimization(
            registry_server=REGISTRY, reflection_lm="openai/cpu-stub", output_dir=tmp_path / "unused"
        )
    runner.assert_not_called()
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("guard", ["existing-output", "no-search-budget", "no-proposals"])
def test_optimizer_guards_run_inputs_before_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, optimizer_module: ModuleType, guard: str
) -> None:
    runner = Mock()
    monkeypatch.setattr(evaluator, "TaskRunner", runner)
    output = tmp_path / "search"
    if guard == "existing-output":
        output.mkdir()
    error = FileExistsError if guard == "existing-output" else ValueError
    with pytest.raises(error):
        optimizer_module.run_optimization(
            registry_server=REGISTRY,
            reflection_lm=lambda prompt: "unused",
            output_dir=output,
            max_evals=48 if guard == "no-search-budget" else 160,
            max_proposals=0 if guard == "no-proposals" else 3,
        )
    runner.assert_not_called()
