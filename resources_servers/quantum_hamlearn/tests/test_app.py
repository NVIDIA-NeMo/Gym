# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive the same typed sessions, tools and verification route as the environment server."""

from importlib.util import find_spec
from math import asin
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient, rollout_path_prefix
from nemo_gym.server_runtime import (
    END_ACTIVATION_HEADER,
    TOOL_CALL_ID_HEADER,
    TOOL_ERROR_HEADER,
    ResourcesSeedSessionRequest,
    check_resources_session_contract,
)
from resources_servers.quantum_hamlearn.app import QuantumConfig, QuantumResourcesServer
from resources_servers.quantum_hamlearn.lab import Lab, LabError, public_sha256


TEST_KEY = "test" * 8
PUBLIC = Lab(split="train", instance_id="case-1", key=TEST_KEY.encode()).public()
TASK = {"split": "train", "instance_id": "case-1", "public_sha256": public_sha256(PUBLIC)}
VERIFY = {
    **TASK,
    "responses_create_params": {"input": [{"role": "user", "content": "Identify the Hamiltonian."}]},
    "response": {
        "id": "test-response",
        "created_at": 0,
        "model": "test",
        "object": "response",
        "status": "completed",
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "output": [],
    },
}
PROBE = {"terms": PUBLIC["terms"], "time_us": 2.0, "shots": 2048}


def seed(session: str) -> dict:
    return {
        "resources_session_id": session,
        "episode_id": {"rollout_id": session},
        "task_id": {"taskset": "quantum_hamlearn", "task_id": TASK["instance_id"]},
        "task_data": TASK,
    }


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> QuantumResourcesServer:
    monkeypatch.setenv("QUANTUM_HAMLEARN_KEY", TEST_KEY)
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {"observability_enabled": True}
    config = QuantumConfig(host="127.0.0.1", port=8080, name="quantum_hamlearn", entrypoint="app.py")
    return QuantumResourcesServer(config=config, server_client=client)


def test_session_contract(server: QuantumResourcesServer) -> None:
    check_resources_session_contract(
        server.setup_webserver(),
        ResourcesSeedSessionRequest.model_validate(seed("session")),
        keeps_state=True,
        holds_state=server.has_session_state,
        verify_body=VERIFY,
    )


def test_no_cross_talk_and_public_solver(server: QuantumResourcesServer) -> None:
    app = server.setup_webserver()
    with TestClient(app) as first, TestClient(app) as second:
        for name, client in [("first", first), ("second", second)]:
            assert client.post("/seed_session", json=seed(name)).status_code == 200
        headers = {TOOL_CALL_ID_HEADER: "call-1"}
        assert first.post("/verify", headers=headers, json=VERIFY).status_code == 404
        assert first.post("/seed_session", headers=headers, json=seed("restart")).status_code == 404
        reply = first.post("/probe", json=PROBE, headers=headers).json()
        assert first.post("/probe", json=PROBE, headers=headers).json() == reply
        conflict = first.post("/probe", json=PROBE | {"shots": 16}, headers=headers)
        assert conflict.headers[TOOL_ERROR_HEADER] == "true"
        estimates = {
            term: asin((2 * plus / PROBE["shots"] - 1) / reply["contrast"]) / PROBE["time_us"]
            for term, plus in reply["plus_counts"].items()
        }
        assert "error" in second.post("/submit", json={"estimates": estimates}).json()
        submitted = first.post("/submit", json={"estimates": estimates})
        assert submitted.headers[END_ACTIVATION_HEADER] == "true"
        assert submitted.json() == {"submitted": True}
        assert "error" in first.post("/probe", json=PROBE).json()
        result = first.post("/verify", json=VERIFY).json()
        assert result["passed"] and 0.5 < result["reward"] < 1
        assert result["shots_used"] == len(PUBLIC["terms"]) * PROBE["shots"]
        assert result["probes"] == len(PUBLIC["terms"]) and not result["mask_sample"]
        assert not server.has_session_state("first")
        assert first.post("/verify", json=VERIFY).json() == result
        assert first.post("/verify", json=VERIFY | {"instance_id": "other"}).status_code == 409
        assert first.post("/probe", json=PROBE).status_code == 404
        empty = second.post("/verify", json=VERIFY | {"reward": 1.0}).json()
        assert empty["status"] == "no_submission" and not empty["mask_sample"]
        assert empty["reward"] == empty["shots_used"] == 0


def test_invalid_task_and_actions(server: QuantumResourcesServer) -> None:
    with TestClient(server.setup_webserver()) as client:
        stale = seed("stale") | {"task_data": TASK | {"public_sha256": "0" * 64}}
        assert client.post("/seed_session", json=stale).status_code == 422
        assert not server.has_session_state("stale")
        assert client.post("/seed_session", json=seed("check")).status_code == 200
        assert client.post("/probe", json=PROBE | {"shots": True}).status_code == 422
        assert client.post("/probe", json=PROBE | {"shots": 4096}).headers[TOOL_ERROR_HEADER] == "true"
        assert client.post("/probe", json=PROBE).status_code == 200
        assert client.post("/submit", json={"estimates": {PUBLIC["terms"][0]: 0}}).json()["submitted"]
        result = client.post(f"{rollout_path_prefix('check')}/verify", json=VERIFY).json()
        assert result["status"] == "science_failure" and 0 < result["reward"] < 0.5
        operation = result["ng_verifier_invocations"][0]["grading_operations"][0]
        assert operation["outcome"] == "completed" and operation["result_binding_sha256"]


@pytest.mark.parametrize("operation", ["probe", "verify"])
def test_infrastructure_failure_is_masked(server: QuantumResourcesServer, operation: str) -> None:
    with TestClient(server.setup_webserver()) as client:
        assert client.post("/seed_session", json=seed("fault")).status_code == 200
        with patch.object(Lab, operation, side_effect=RuntimeError("fault")):
            if operation == "probe":
                assert client.post("/probe", json=PROBE).status_code == 500
                assert client.post("/probe", json=PROBE).status_code == 404
            result = client.post("/verify", json=VERIFY).json()
        assert result["mask_sample"] and result["failure_kind"] == "verifier_error"
        assert not server.has_session_state("fault")


@pytest.mark.skipif(find_spec("qiqcbench") is None, reason="Add Quantum-Harbor/src to PYTHONPATH for full simulation")
def test_full_hamiltonian_from_observed_counts(server: QuantumResourcesServer) -> None:
    from resources_servers.quantum_hamlearn.reference.estimator import TIME_US, estimate
    from resources_servers.quantum_hamlearn.reference.full import FullLab

    task = {"split": "eval", "instance_id": "full-case-1"}
    public = FullLab(**task, key=TEST_KEY.encode()).public()
    task["public_sha256"] = public_sha256(public)
    request = seed("full") | {
        "task_id": {"taskset": "quantum_hamlearn", "task_id": task["instance_id"]},
        "task_data": task,
    }
    groups, shots = public["groups"], public["shots_per_row"]
    probe = {"terms": groups, "time_us": TIME_US, "shots": shots}
    with TestClient(server.setup_webserver()) as client:
        assert client.post("/seed_session", json=request).status_code == 200
        assert "error" in client.post("/run_design", json={"time_us": 0.6}).json()
        assert "error" in client.post("/probe", json=probe | {"time_us": 1.0}).json()
        response = client.post("/probe", json=probe).json()
        means = [2 * n / shots - 1 for group in groups for n in response["plus_counts"][group]]
        assert len(means) == 360 and response["remaining_rows"] == public["max_probe_rows"] - 360
        values, _ = estimate(public["paulis"], means, shots)
        estimates = dict(zip(public["terms"], values, strict=True))
        assert len(estimates) == 111
        assert client.post("/submit", json={"estimates": estimates}).json() == {"submitted": True}
        result = client.post("/verify", json=VERIFY | task).json()
        assert not result["mask_sample"] and result["passed"] and result["reward"] >= 0.5
        assert result["probes"] == 360 and result["shots_used"] == 360 * shots and result["time_used_us"] == 216
        assert result["linf"] <= 0.085 and result["relative_l2"] <= 0.12
        assert not server.has_session_state("full")


@pytest.mark.skipif(find_spec("qiqcbench") is None, reason="Add Quantum-Harbor/src to PYTHONPATH for full simulation")
def test_design_only_does_not_grant_solver_to_the_estimation_task(server: QuantumResourcesServer) -> None:
    from resources_servers.quantum_hamlearn.prepare import row

    task = row(split="eval", instance_id="design-full-case-1", key=TEST_KEY.encode())
    params = task.pop("responses_create_params")
    assert [tool["name"] for tool in params["tools"]] == ["run_design"]
    assert "suggestion" not in params["input"][1]["content"]
    with TestClient(server.setup_webserver()) as client:
        request = seed("design") | {
            "task_id": {"taskset": "quantum_hamlearn", "task_id": task["instance_id"]},
            "task_data": task,
        }
        assert client.post("/seed_session", json=request).status_code == 200
        assert "error" in client.post("/probe", json=PROBE).json()
        assert "error" in client.post("/run_design", json={"time_us": 0.77}).json()
        call = {"time_us": 0.6}
        assert client.post("/run_design", json=call).json() == {"submitted": True}
        assert "error" in client.post("/run_design", json=call).json()
        result = client.post("/verify", json=VERIFY | task).json()
        assert result["passed"] and result["probes"] == 360 and not result["mask_sample"]


@pytest.mark.asyncio
async def test_verifier_fixture() -> None:
    from nemo_gym.verification import exercise_verifier_fixture
    from resources_servers.quantum_hamlearn.app import VERIFIER_FIXTURE

    results = await exercise_verifier_fixture(VERIFIER_FIXTURE, reward_range=(0.0, 1.0), determinism="seeded")
    assert len(results) == 4


def release_seed(session: str, *, split: str = "eval") -> dict:
    task = {"split": split, "instance_id": "release-test-task", "public_sha256": "a" * 64}
    return seed(session) | {
        "task_id": {"taskset": "quantum_hamlearn", "task_id": task["instance_id"]},
        "task_data": task,
    }


RELEASE_VERIFY = VERIFY | release_seed("example")["task_data"]

LIST_TOOLS = {"name": "list_tools", "arguments": {}}


@pytest.fixture
def worker_factory():
    with patch("resources_servers.quantum_hamlearn.release.ReleaseLab") as factory:
        yield factory


def test_release_action_scope_and_retry(server, worker_factory) -> None:
    worker = worker_factory.return_value
    worker.call.return_value = {"ok": True, "records": [3, {"nested": [1.5, None]}]}
    worker.verify.return_value = {"reward": 1.0, "passed": True, "status": "passed"}
    app = server.setup_webserver()
    with TestClient(app) as client, TestClient(app) as pilot:
        assert pilot.post("/seed_session", json=seed("pilot")).status_code == 200
        assert "error" in pilot.post("/qsim", json=LIST_TOOLS).json()
        assert client.post("/seed_session", json=release_seed("bad", split="train")).status_code == 422
        for _ in range(2):
            assert client.post("/seed_session", json=release_seed("release")).status_code == 200
        worker_factory.assert_called_once_with("release-test-task", "a" * 64)
        assert "error" in client.post("/probe", json=PROBE).json()
        assert "error" in client.post("/submit", json={"estimates": {"X0": 0}}).json()
        assert "error" in client.post("/run_design", json={"time_us": 0.6}).json()
        assert client.post("/qsim", json=LIST_TOOLS | {"session_id": "pilot"}).status_code == 422
        assert client.post("/qsim", json={"name": "list_tools", "arguments": []}).status_code == 422
        worker.call.assert_not_called()
        with patch.object(worker, "call", side_effect=LabError("Unknown action")):
            assert client.post("/qsim", json={"name": "verify", "arguments": {}}).json() == {"error": "Unknown action"}
        worker.close.assert_not_called()
        action = {"name": "write_submission", "arguments": {"filename": "answer.json", "text": "{}"}}
        headers = {TOOL_CALL_ID_HEADER: "write-1"}
        assert client.post("/verify", headers=headers, json=RELEASE_VERIFY).status_code == 404
        for _ in range(2):
            response = client.post("/qsim", json=action, headers=headers)
            assert END_ACTIVATION_HEADER not in response.headers
            assert response.json() == worker.call.return_value
        worker.call.assert_called_once_with(action["name"], action["arguments"])
        result = client.post("/verify", json=RELEASE_VERIFY).json()
        assert result["passed"] and result["reward"] == 1.0 and not result["mask_sample"]
        assert client.post("/verify", json=RELEASE_VERIFY).json() == result
        assert client.post("/qsim", json=LIST_TOOLS).status_code == 404
        worker.verify.assert_called_once_with()
        worker.close.assert_called_once_with()


def test_release_worker_capacity_cleanup_and_isolation(server, worker_factory) -> None:
    server.config.max_release_workers = 1
    first, second = MagicMock(), MagicMock()
    first.call.return_value = {"text": "first"}
    second.call.return_value = {"text": "second"}
    worker_factory.side_effect = [first, second]
    app = server.setup_webserver()
    with TestClient(app) as a, TestClient(app) as b:
        assert a.post("/seed_session", json=release_seed("first")).status_code == 200
        assert b.post("/seed_session", json=release_seed("second")).status_code == 503
        assert a.post("/qsim", json=LIST_TOOLS).json() == {"text": "first"}
        next(iter(server._sessions.values())).touched -= server.config.session_idle_seconds + 1
        assert b.post("/seed_session", json=release_seed("second")).status_code == 200
        first.close.assert_called_once_with()
        assert a.post("/qsim", json=LIST_TOOLS).status_code == 404
        assert a.post("/verify", json=RELEASE_VERIFY).json()["mask_sample"]
        assert b.post("/qsim", json=LIST_TOOLS).json() == {"text": "second"}
        close = {"resources_session_id": "second", "episode_id": {"rollout_id": "second"}}
        for _ in range(2):
            assert b.post("/close_session", json=close).status_code == 200
        second.close.assert_called_once_with()
        assert not server._sessions


def test_release_worker_startup_errors(server, worker_factory) -> None:
    worker_factory.side_effect = [LabError("Bad fingerprint"), RuntimeError("private failure")]
    with TestClient(server.setup_webserver()) as client:
        assert client.post("/seed_session", json=release_seed("invalid")).status_code == 422
        unavailable = client.post("/seed_session", json=release_seed("unavailable"))
        assert unavailable.status_code == 503 and "private failure" not in unavailable.text
        assert not server._sessions


@pytest.mark.parametrize("method", ["call", "verify"])
def test_release_worker_failure_is_masked(server, worker_factory, method) -> None:
    worker = worker_factory.return_value
    getattr(worker, method).side_effect = RuntimeError("private failure")
    with TestClient(server.setup_webserver()) as client:
        assert client.post("/seed_session", json=release_seed("fault")).status_code == 200
        if method == "call":
            unavailable = client.post("/qsim", json=LIST_TOOLS)
            assert unavailable.status_code == 500 and "private failure" not in unavailable.text
            worker.close.assert_called_once_with()
            assert client.post("/qsim", json=LIST_TOOLS).status_code == 404
        result = client.post("/verify", json=RELEASE_VERIFY)
        assert "private failure" not in result.text
        assert result.json()["mask_sample"] and result.json()["failure_kind"] == "verifier_error"
        worker.close.assert_called_once_with()
        assert not server._sessions


def test_released_tasks_do_not_require_a_deployment_key(monkeypatch, worker_factory) -> None:
    monkeypatch.delenv("QUANTUM_HAMLEARN_KEY", raising=False)
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {}
    config = QuantumConfig(host="127.0.0.1", port=8080, name="quantum_hamlearn", entrypoint="app.py")
    server = QuantumResourcesServer(config=config, server_client=client)
    worker_factory.return_value.verify.return_value = {"reward": 0.0, "passed": False, "status": "rejected"}
    with TestClient(server.setup_webserver()) as agent:
        assert agent.post("/seed_session", json=seed("generated")).status_code == 503
        assert agent.post("/seed_session", json=release_seed("public")).status_code == 200
        result = agent.post("/verify", json=RELEASE_VERIFY).json()
        assert not result["mask_sample"] and result["status"] == "rejected"


def test_release_close_can_be_retried(server, worker_factory) -> None:
    worker = worker_factory.return_value
    worker.close.side_effect = [RuntimeError("private failure"), None]
    with TestClient(server.setup_webserver()) as client:
        assert client.post("/seed_session", json=release_seed("closing")).status_code == 200
        close = {"resources_session_id": "closing", "episode_id": {"rollout_id": "closing"}}
        result = client.post("/close_session", json=close)
        assert result.status_code == 503 and "private failure" not in result.text
        assert client.post("/qsim", json=LIST_TOOLS).status_code == 404
        assert client.post("/close_session", json=close).status_code == 200
        assert not server._sessions and worker.close.call_count == 2
