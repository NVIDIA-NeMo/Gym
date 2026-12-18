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

import asyncio
import copy
import importlib.util
import io
import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.config import AggregateMetricsRequest
from nemo_gym.core import NeMoGymResponse
from nemo_gym.data import load_task_data_schema, validate_jsonl_rows
from resources_servers.chemcotbench.app import (
    ChemCoTBenchResourcesServer,
    ChemCoTBenchResourcesServerConfig,
    ChemCoTBenchVerifyRequest,
)
from resources_servers.chemcotbench.scoring_pool import ScoringWorkerError
from resources_servers.chemcotbench.setup_upstream import ensure_data, ensure_repository
from resources_servers.chemcotbench.task_data import TaskData
from resources_servers.chemcotbench.worker import json_safe


ROOT = Path(__file__).parents[1]


def response(text):
    return NeMoGymResponse(
        id="test",
        created_at=0,
        model="test",
        object="response",
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
        output=[]
        if text is None
        else [
            {
                "id": "m",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
    )


def request(text):
    row = json.loads((ROOT / "data/example.jsonl").read_text().splitlines()[0])
    return ChemCoTBenchVerifyRequest(**row, response=response(text))


@pytest.fixture
async def server(monkeypatch, tmp_path):
    monkeypatch.setattr("resources_servers.chemcotbench.app.ensure_repository", lambda *args: tmp_path)
    monkeypatch.setattr("resources_servers.chemcotbench.app.ensure_data", lambda *args: tmp_path)
    instance = ChemCoTBenchResourcesServer(
        config=ChemCoTBenchResourcesServerConfig(
            host="127.0.0.1",
            port=8080,
            entrypoint="app.py",
            name="chemcotbench",
            enable_molopt=False,
            timeout_seconds=0.02,
        ),
        server_client=MagicMock(spec=ServerClient),
    )

    yield instance
    await instance.close()


@pytest.mark.parametrize("text", [None, "", "<think>Answer: C</think>", "<thinking>Answer: C"])
async def test_empty_output(server, text):
    result = await server.verify(request(text))
    assert result.reward == 0 and result.parse_ok is False and result.scoring_error is None
    # An empty answer is a valid wrong answer, not a failure.
    assert not result.mask_sample and result.failure_kind is None


async def test_subprocess_protocol(server, monkeypatch):
    score = AsyncMock(
        return_value={
            "reward": 1.0,
            "layer1_correct": True,
            "predicted_answer": "CCO",
            "layer2_state_score": 0.5,
        }
    )
    monkeypatch.setattr(server._pool, "score", score)
    body = request("<think>not final</think>Answer: CCO")
    before = body.model_dump()
    result = await server.verify(body)
    assert result.reward == 1.0 and result.layer2_state_score == 0.5
    assert result.failure_kind is None and not result.mask_sample
    command, payload = score.call_args.args
    assert payload["generation"] == "Answer: CCO"
    assert payload["metadata"] == body.verifier_metadata.model_dump()
    assert payload["run_layer3"] is True
    assert "--data-dir" in command and "--serve" in command
    assert body.model_dump() == before


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (ScoringWorkerError("bad output"), "upstream_error"),
        (ScoringWorkerError("bad JSON", code="invalid_result"), "invalid_result"),
        (OSError("worker cannot start"), "upstream_error"),
        (TimeoutError(), "timeout"),
    ],
)
async def test_worker_failure(server, monkeypatch, failure, error):
    monkeypatch.setattr(server._pool, "score", AsyncMock(side_effect=failure))
    result = await server.verify(request("Answer: invalid"))
    assert result.reward == 0 and result.scoring_error == error and result.failure_reason
    assert result.mask_sample
    assert result.model_dump()["failure_kind"] == "verifier_error"


async def test_invalid_worker_response(server, monkeypatch):
    monkeypatch.setattr(server._pool, "score", AsyncMock(return_value={"reward": "bad"}))
    result = await server.verify(request("Answer: invalid"))
    assert result.scoring_error == "invalid_result"
    assert result.mask_sample and result.failure_reason
    assert result.model_dump()["failure_kind"] == "verifier_error"


async def test_disabled_optimization_is_masked(server):
    body = request("Answer: CCCC")
    body.verifier_metadata = TaskData(
        id="synthetic", task_family="mol_opt", subtask="logp", upstream_record={"src": "CCO", "tgt": "CCCC"}
    )
    result = await server.verify(body)
    assert result.reward == 0 and result.mask_sample
    assert result.scoring_error == "molopt_disabled" and result.failure_reason
    # Disabled scoring is named as such, not as a failed scorer.
    assert result.model_dump()["failure_kind"] == "chemcotbench:scoring_disabled"


async def test_aggregation_excludes_failures_but_keeps_wrong_answers(server, monkeypatch):
    monkeypatch.setattr(
        server._pool, "score", AsyncMock(side_effect=[{"reward": 1.0}, TimeoutError(), {"reward": 0.0}])
    )
    rows = []
    for index in range(3):
        result = await server.verify(request("Answer: CCO"))
        rows.append(result.model_dump() | {"_ng_task_index": index, "_ng_rollout_index": 0})
    assert not rows[0]["mask_sample"] and not rows[2]["mask_sample"]
    for selected, expected_mean, measured in [(rows[:2], 1.0, 1), (rows, 0.5, 2)]:
        metrics = (await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=selected))).agent_metrics
        assert metrics["mean/reward"] == expected_mean
        assert metrics["coverage/measured_rollouts"] == measured
        assert metrics["coverage/masked_rollouts"] == 1


async def test_cancellation_propagates(server, monkeypatch):
    monkeypatch.setattr(server._pool, "score", AsyncMock(side_effect=asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        await server.verify(request("Answer: C"))


async def test_lifespan_closes_workers(server, monkeypatch):
    close = AsyncMock()
    monkeypatch.setattr(server._pool, "close", close)
    app = server.setup_webserver()
    async with app.router.lifespan_context(app):
        close.assert_not_awaited()
    close.assert_awaited_once()


@pytest.mark.parametrize(("field", "value"), [("subtask", "../../other"), ("upstream_record", {}), ("id", "wrong")])
def test_invalid_task(field, value):
    row = request("").verifier_metadata.model_dump()
    row[field] = value
    with pytest.raises(ValidationError):
        TaskData(**row)


def test_example_schema():
    path = ROOT / "data/example.jsonl"
    report = validate_jsonl_rows("chemcotbench", load_task_data_schema(ROOT), str(path), path.read_text().splitlines())
    assert report.rows == 5 and report.error_rows == 0 and not report.unknown_keys


def test_json_safe():
    import numpy as np

    assert json_safe({"a": np.int64(2), "b": (np.float64(0.5), float("nan"), float("inf"))}) == {
        "a": 2,
        "b": [0.5, None, None],
    }


@pytest.mark.skipif(
    importlib.util.find_spec("rdkit") is None, reason="RDKit is required for upstream chemistry verification"
)
async def test_real_upstream_reference_cases(monkeypatch):
    repo = ensure_repository(os.environ.get("CHEMCOTBENCH_TEST_REPO"))
    data = ensure_data(os.environ.get("CHEMCOTBENCH_TEST_DATA"))
    server = ChemCoTBenchResourcesServer(
        config=ChemCoTBenchResourcesServerConfig(
            host="127.0.0.1",
            port=8080,
            entrypoint="app.py",
            name="chemcotbench",
            repo_path=str(repo),
            enable_molopt=False,
            data_dir=str(data),
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    try:
        cases = [json.loads(line) for line in (ROOT / "tests/verifier_cases.jsonl").read_text().splitlines()]
        monkeypatch.syspath_prepend(str(repo))
        monkeypatch.setenv("CHEMCOT_DATA_DIR", str(data))
        from resources_servers.chemcotbench.worker import score_record

        for case in cases:
            body = ChemCoTBenchVerifyRequest.model_validate(case["request"])
            result = await server.verify(body)
            assert result.scoring_error is None, result.failure_reason
            assert result.reward == case["expected_reward"], case["name"]
            metadata = body.verifier_metadata.model_dump()
            before = copy.deepcopy(metadata)
            direct = score_record(metadata, body.response.output_text, True)
            assert direct["reward"] == result.reward
            assert metadata == before
            for key, value in case.get("expected_metrics", {}).items():
                assert getattr(result, key) == value, (case["name"], key)
            if case["name"] in ("add_v2 reference", "fg_detect reference"):
                assert direct["layer3_type1"] is True
                # Keep the correct final answer but falsify an intermediate count.
                if case["name"] == "add_v2 reference":
                    wrong_count = body.response.output_text.replace("n_heavy=40", "n_heavy=41")
                else:
                    wrong_count = body.response.output_text.replace(
                        "MATCH_ATOMS([10 matches:", "MATCH_ATOMS([11 matches:"
                    )
                assert wrong_count != body.response.output_text
                changed = score_record(metadata, wrong_count, True)
                assert changed["reward"] == 1.0
                assert changed["layer3_type1"] is False
                assert changed["layer3_type2"] is False
            if case["name"] == "ring_sys_scaffold reference":
                # This fixture has the right label but undercounts both ring totals.
                assert direct["layer3_type1"] is False
                corrected_counts = body.response.output_text.replace("RING_COUNT(6)", "RING_COUNT(7)")
                assert corrected_counts != body.response.output_text
                corrected = score_record(metadata, corrected_counts, True)
                assert corrected["reward"] == 1.0
                assert corrected["layer3_type1"] is True
                inconsistent = score_record(metadata, corrected_counts.replace("Answer: Yes", "Answer: No"), True)
                assert inconsistent["reward"] == 0.0
                assert inconsistent["layer3_type1"] is False
                assert score_record(metadata, corrected_counts, False)["layer3_type1"] is None
        # Reuse released traces instead of maintaining synthetic reasoning chains.
        from evaluation.mol_und.layer3_evaluator import Layer3Evaluator

        for subtask, index, pattern in (
            ("ring_count", 0, r"RING_COUNT_TOTAL\(\d+\)"),
            ("murcko_scaffold", 2, r"RING_COUNT\(\d+\)"),
            ("smiles_equivalent", 0, r'FORMULA\("[^"\n]*"\)'),
        ):
            reference = Layer3Evaluator(subtask).gt_records[index]
            metadata = {"task_family": "mol_und", "subtask": subtask, "upstream_record": reference}
            text = reference["raw_output"]
            good = score_record(metadata, text, True)
            assert good["reward"] == 1.0
            assert good["layer3_type1"] is True
            # Murcko reference 2 has stereochemistry that the prompt says to omit.
            if subtask == "murcko_scaffold":
                assert "@" in reference["gt_scaffold"] and "@" not in reference["answer"]
            bad = re.sub(
                pattern,
                'FORMULA("CH4")'
                if subtask == "smiles_equivalent"
                else "RING_COUNT_TOTAL(99)"
                if subtask == "ring_count"
                else "RING_COUNT(99)",
                text,
            )
            assert bad != text
            scored = score_record(metadata, bad, True)
            assert scored["reward"] == 1.0
            assert scored["layer3_type1"] is False
        # Exercise the real JSON worker entry point, including stdout/stderr separation.
        from resources_servers.chemcotbench.worker import main

        body = ChemCoTBenchVerifyRequest.model_validate(cases[0]["request"])
        output = io.StringIO()
        with monkeypatch.context() as context:
            context.setattr(sys, "argv", ["worker.py", "--repo", str(repo), "--data-dir", str(data)])
            context.setattr(
                sys,
                "stdin",
                io.StringIO(
                    json.dumps(
                        {
                            "metadata": body.verifier_metadata.model_dump(),
                            "generation": body.response.output_text,
                            "run_layer3": True,
                        }
                    )
                ),
            )
            context.setattr(sys, "stdout", output)
            main()
        assert json.loads(output.getvalue())["reward"] == 1.0
        # Turning off Layer 3 retains the answer score and exposes absent secondary metrics.
        server.config.run_layer3 = False
        server._data = None
        result = await server.verify(ChemCoTBenchVerifyRequest.model_validate(cases[0]["request"]))
        assert result.reward == 1 and result.layer3_type1 is None and result.layer3_type2 is None
    finally:
        await server.close()


@pytest.mark.skipif(
    importlib.util.find_spec("rdkit") is None, reason="RDKit is required for upstream chemistry verification"
)
@pytest.mark.parametrize(
    "subtask,reference,text,predicted,reward",
    [
        ("yield_pred", {"gt_float": 98.6922}, "Answer: 98.6922", "98.6922", 1.0),
        ("yield_pred", {"gt_float": 50.0}, "Answer: 0", "0", 0.0),
        ("yield_pred", {"gt_float": 50.0}, "I cannot answer.", None, 0.0),
        ("retro", {"gt_reactants": "CCO"}, "Answer: OCC", "OCC", 1.0),
        ("retro", {"gt_reactants": "CCO"}, "Answer: CCC", "CCC", 0.0),
        ("retro", {"gt_reactants": "CCO"}, "I cannot answer.", None, 0.0),
    ],
)
async def test_real_upstream_task_specific_predictions(subtask, reference, text, predicted, reward):
    repo = ensure_repository(os.environ.get("CHEMCOTBENCH_TEST_REPO"))
    server = ChemCoTBenchResourcesServer(
        config=ChemCoTBenchResourcesServerConfig(
            host="127.0.0.1",
            port=8080,
            entrypoint="app.py",
            name="chemcotbench",
            repo_path=str(repo),
            enable_molopt=False,
            run_layer3=False,
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    try:
        body = ChemCoTBenchVerifyRequest(
            responses_create_params={"input": [{"role": "user", "content": "Synthetic chemistry question"}]},
            response=response(text),
            verifier_metadata={
                "id": "synthetic",
                "task_family": "rxn_pred",
                "subtask": subtask,
                "upstream_record": reference,
            },
        )
        result = await server.verify(body)
        assert result.scoring_error is None, result.failure_reason
        assert result.predicted_answer == predicted
        assert result.reward == reward
        assert not result.mask_sample
    finally:
        await server.close()


async def test_workload_verifier_fixture():
    from nemo_gym.verification import exercise_verifier_fixture
    from resources_servers.chemcotbench.app import VERIFIER_FIXTURE

    results = await exercise_verifier_fixture(
        VERIFIER_FIXTURE, reward_range=(0.0, 1.0), higher_is_better=True, determinism="unknown"
    )
    assert {result.kind for result in results} >= {"full_reward", "zero_reward", "malformed"}
