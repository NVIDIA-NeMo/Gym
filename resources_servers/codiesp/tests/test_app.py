# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastAPI route, fixture, observability, aggregation, and config tests for the CodiEsp resources server."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.core import FailureReportRow
from nemo_gym.data import apply_prompt_to_row, load_prompt_config
from nemo_gym.trajectory import grading_result_binding
from nemo_gym.verification import exercise_verifier_fixture, load_verifier_fixture
from resources_servers.codiesp.app import (
    VERIFIER_FIXTURE,
    CodiEspResourcesServer,
    CodiEspResourcesServerConfig,
    CodiEspVerifyRequest,
)
from resources_servers.codiesp.verification import EMPTY_ANSWER


SERVER_DIR = Path(__file__).resolve().parents[1]
ROOT = SERVER_DIR.parents[1]


def make_server() -> CodiEspResourcesServer:
    config = CodiEspResourcesServerConfig(host="127.0.0.1", port=11000, entrypoint="app.py", name="codiesp")
    return CodiEspResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def make_request(text: str | None = None, **fields) -> CodiEspVerifyRequest:
    data = copy.deepcopy(load_verifier_fixture(VERIFIER_FIXTURE.cases_path)[0].request) | fields
    if text is not None:
        data["response"]["output"][0]["content"][0]["text"] = text
    return CodiEspVerifyRequest.model_validate(data)


async def _verify_route(server: CodiEspResourcesServer, body: CodiEspVerifyRequest) -> dict:
    server.server_client.global_config_dict = {"observability_enabled": True}
    transport = ASGITransport(app=server.setup_webserver())
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/ng-rollout/codiesp-test/verify", json=body.model_dump(mode="json"))
    assert response.status_code == 200
    return response.json()


async def test_onboarding_fixture():
    results = await exercise_verifier_fixture(VERIFIER_FIXTURE, reward_range=(0.0, 1.0), determinism="seeded")
    assert [r.kind for r in results] == ["full_reward", "zero_reward", "determinism", "malformed"]


async def test_verify_route_scores_exact_partial_empty_and_records_observability_binding():
    server = make_server()

    full = await _verify_route(server, make_request(json.dumps({"codes": ["e119", "I10", "J18.9", "R50.9", "R05"]})))
    assert full["reward"] == pytest.approx(1.0)
    assert full["f1"] == pytest.approx(1.0)
    assert full["exact_match"] is True
    assert full["tp"] == 5 and full["fp"] == 0 and full["fn"] == 0
    assert full["failure_kind"] is None and full["mask_sample"] is False and full["evaluation_completed"] is True
    [invocation] = full["ng_verifier_invocations"]
    assert not invocation.get("grading_operations")
    assert invocation["grading_record"]["result_binding_sha256"] == grading_result_binding(full)

    empty = await _verify_route(server, make_request('{"codes": [], "notes": "E11.9, I10"}'))
    assert empty["reward"] == pytest.approx(0.0)
    assert empty["tp"] == 0 and empty["fp"] == 0 and empty["fn"] == 5
    assert empty["failure_kind"] == EMPTY_ANSWER and empty["mask_sample"] is False
    [empty_inv] = empty["ng_verifier_invocations"]
    assert empty_inv["grading_record"]["result_binding_sha256"] == grading_result_binding(empty)


async def test_aggregate_metrics_route_computes_micro_f1_and_excludes_masked():
    server = make_server()
    # Row 0: 5 gold codes, 5 TP -> row F1 = 1.0
    row0 = await _verify_route(server, make_request(json.dumps({"codes": ["E11.9", "I10", "J18.9", "R50.9", "R05"]})))
    # Row 1: 5 gold codes, 1 TP, 2 FP (1 wrong + 1 invalid), 4 FN -> row F1 = 2/8 = 0.25
    row1 = await _verify_route(server, make_request(json.dumps({"codes": ["E11.9", "Q99.9", "BAD_CODE"]})))
    # Row 2: empty answer -> 0 TP, 0 FP, 5 FN -> EMPTY_ANSWER
    row2 = await _verify_route(server, make_request('{"codes": null, "notes": "I10"}'))
    # Row 3: masked failure -> excluded from micro/macro averages and empty_answer_rate
    row3 = copy.deepcopy(row0) | {"mask_sample": True}

    for idx, row in enumerate((row0, row1, row2, row3)):
        row["_ng_task_index"] = idx
        row["_ng_rollout_index"] = 0

    transport = ASGITransport(app=server.setup_webserver())
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/aggregate_metrics", json={"verify_responses": [row0, row1, row2, row3]})
    assert response.status_code == 200
    agg = response.json()
    agent = agg["agent_metrics"]

    # Unmasked sums: tp = 5 + 1 + 0 = 6; fp = 0 + 2 + 0 = 2; fn = 0 + 4 + 5 = 9
    assert agent["micro_precision"] == pytest.approx(6.0 / 8.0)
    assert agent["micro_recall"] == pytest.approx(6.0 / 15.0)
    assert agent["micro_f1"] == pytest.approx(12.0 / 23.0)
    assert agent["mean/f1"] == pytest.approx((1.0 + 0.25 + 0.0) / 3.0)
    assert agent["empty_answer_rate"] == pytest.approx(1.0 / 3.0)
    assert agent["coverage/masked_rollouts"] == 1
    assert agg["key_metrics"]["micro_f1"] == pytest.approx(12.0 / 23.0)
    assert agg["key_metrics"]["coverage/masked_rollouts"] == 1


@pytest.mark.parametrize(
    "incomplete, expected_truncated",
    [({"reason": "max_output_tokens"}, True), ({"reason": "content_filter"}, False), (None, False)],
)
async def test_truncation_flag(incomplete, expected_truncated):
    data = make_request(json.dumps({"codes": ["E11.9"]})).model_dump()
    data["response"]["incomplete_details"] = incomplete
    server = make_server()
    result = await server.verify(CodiEspVerifyRequest.model_validate(data))
    assert result.answer_truncated is expected_truncated


async def test_reverify_replaces_scores_and_clears_stale_failure_fields():
    server = make_server()
    stale = make_request("").model_dump() | {
        "reward": 0.0,
        "failure_kind": EMPTY_ANSWER,
        "failure_reason": "old",
        "_ng_failure_class": "old",
        "_ng_failure_judge_error": "old",
        "_ng_failure_id": "stale-id",
        "_ng_failure_events": {"stale-id": {"failure_kind": "old"}},
        "_ng_failure_events_omitted": True,
    }
    stale["response"]["output"][0]["content"][0]["text"] = json.dumps(
        {"codes": ["E11.9", "I10", "J18.9", "R50.9", "R05"]}
    )
    result = await server.verify(CodiEspVerifyRequest.model_validate(stale))
    dumped = result.model_dump()
    assert result.reward == pytest.approx(1.0)
    assert result.failure_kind is None and result.failure_reason is None
    for key in ("_ng_failure_class", "_ng_failure_judge_error", *FailureReportRow.KEYS):
        assert key not in dumped


@pytest.mark.parametrize("field", ["case_id", "clinical_case", "expected_codes"])
def test_required_task_fields_validated(field):
    data = copy.deepcopy(load_verifier_fixture(VERIFIER_FIXTURE.cases_path)[0].request)
    data.pop(field)
    with pytest.raises(ValidationError, match=field):
        CodiEspVerifyRequest.model_validate(data)


def test_blank_or_invalid_task_fields_rejected():
    with pytest.raises(ValidationError, match="case_id"):
        make_request(case_id="   ")
    with pytest.raises(ValidationError, match="clinical_case"):
        make_request(clinical_case="   ")
    with pytest.raises(ValidationError, match="expected_codes"):
        make_request(expected_codes=[])
    with pytest.raises(ValidationError, match="non-empty string"):
        make_request(expected_codes=["E11.9", "   "])
    with pytest.raises(ValidationError, match="valid ICD-10"):
        make_request(expected_codes=["NOT_VALID"])


def test_server_compute_metrics_and_repeat_metrics():
    server = make_server()
    tasks = [
        [{"tp": 2, "fp": 0, "fn": 1, "category_tp": 2, "category_fp": 0, "category_fn": 1, "failure_kind": None}],
        [
            {
                "tp": 0,
                "fp": 0,
                "fn": 3,
                "category_tp": 0,
                "category_fp": 0,
                "category_fn": 3,
                "failure_kind": EMPTY_ANSWER,
            }
        ],
    ]
    expected = {
        "micro_f1": pytest.approx(4.0 / 8.0),
        "micro_precision": pytest.approx(1.0),
        "micro_recall": pytest.approx(2.0 / 6.0),
        "category_micro_f1": pytest.approx(4.0 / 8.0),
        "category_micro_precision": pytest.approx(1.0),
        "category_micro_recall": pytest.approx(2.0 / 6.0),
        "empty_answer_rate": pytest.approx(0.5),
    }
    assert server.compute_metrics(tasks) == expected
    assert server.compute_repeat_metrics(tasks) == expected


def test_shipped_configs_and_example_rows():
    benchmark = ROOT / "benchmarks" / "codiesp"
    config = yaml.safe_load((benchmark / "config.yaml").read_text(encoding="utf-8"))
    assert config["responses_create_params"] == {"temperature": 0.0, "max_output_tokens": 16384}

    manifest = yaml.safe_load((benchmark / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["primary_metric"] == "micro_f1"
    assert manifest["canonical_split"] == "test"
    assert manifest["licensing"] == "CC-BY-4.0"
    assert manifest["determinism"] == "seeded"

    server_cfg = yaml.safe_load((SERVER_DIR / "configs" / "codiesp.yaml").read_text(encoding="utf-8"))
    settings = server_cfg["codiesp_resources_server"]["resources_servers"]["codiesp"]
    assert settings["verified"] is False

    prompt_config = load_prompt_config(str(benchmark / "prompt.yaml"))
    rows = [
        json.loads(line) for line in (SERVER_DIR / "data" / "example.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 5 and len({row["case_id"] for row in rows}) == 5
    for row in rows:
        task = {key: value for key, value in row.items() if key != "responses_create_params"}
        assert apply_prompt_to_row(task, prompt_config)["responses_create_params"] == row["responses_create_params"]
        messages = row["responses_create_params"]["input"]
        assert [m["role"] for m in messages] == ["system", "user"]
        for gold_code in row["expected_codes"]:
            assert gold_code not in messages[1]["content"]


@pytest.mark.parametrize("worker", [False, True])
def test_worker_entrypoint_exports_app_only_for_workers(worker):
    env = os.environ.copy()
    env["NEMO_GYM_EXTRA_ROOTS"] = str(ROOT)
    env["IS_NEMO_GYM_FASTAPI_ENTRYPOINT"] = "resources_servers/codiesp/app.py"
    env["NEMO_GYM_FASTAPI_NUM_WORKERS"] = "2"
    if worker:
        env["IS_NEMO_GYM_FASTAPI_WORKER"] = "1"
    else:
        env.pop("IS_NEMO_GYM_FASTAPI_WORKER", None)
    code = """
from nemo_gym.server_runtime import SimpleResourcesServer
SimpleResourcesServer.run_webserver = classmethod(lambda cls: 'worker-app')
import resources_servers.codiesp.app as module
assert getattr(module, 'app', None) == ('worker-app' if WORKER else None)
""".replace("WORKER", str(worker))
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
