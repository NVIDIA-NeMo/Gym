# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Episode sessions: the seed an Environment Server sends, the agent's hand-over, verify once, and close."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.server_runtime import ResourcesCloseSessionRequest, ResourcesSeedSessionRequest
from nemo_gym.server_runtime.testing.session_conformance import check_resources_session_contract
from resources_servers.apex_agents.app import DEFAULT_DATASET_REVISION, ApexResourcesServer
from resources_servers.apex_agents.tests.test_app import _body, _server, _snapshot


WORLD_ID = "world_9797d81fa71c4dbfb192e89a0f2ac811"
EPISODE = EpisodeId(rollout_id="rollout", attempt=0)


def _task_data(**overrides: Any) -> dict[str, Any]:
    row = _verify_body()
    row.pop("response")
    row.pop("responses_create_params")
    return row | {"world_id": WORLD_ID, "dataset_revision": DEFAULT_DATASET_REVISION} | overrides


def _seed(session_id: str, **overrides: Any) -> ResourcesSeedSessionRequest:
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EPISODE,
        task_id=TaskId(taskset="apex_agents:tests", task_id="task-1"),
        task_data=_task_data(**overrides),
    )


def _verify_body() -> dict[str, Any]:
    """What an Environment Server sends to /verify: the task's fields and the agent's response, no snapshots."""
    return _body().model_dump(mode="json", exclude={"initial_artifact_snapshot_b64", "artifact_snapshot_b64"}) | {
        "world_id": WORLD_ID
    }


def _close(session_id: str) -> dict[str, Any]:
    return ResourcesCloseSessionRequest(resources_session_id=session_id, episode_id=EPISODE).model_dump(mode="json")


@pytest.fixture
def server(monkeypatch, tmp_path: Path) -> ApexResourcesServer:
    world = tmp_path / "world.zip"
    world.write_bytes(b"world")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **kwargs: str(world))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    return _server(world_cache_dir=str(cache_dir))


@pytest.fixture
def graded(monkeypatch) -> list[dict[str, Any]]:
    """The grader's calls; every grade passes."""
    calls: list[dict[str, Any]] = []

    async def fake_judge(**kwargs):
        # The scratch directory is gone once verify returns, so read what was graded now.
        final_root = kwargs["final_root"]
        files = {path.relative_to(final_root).as_posix(): path.read_text() for path in final_root.rglob("*.txt")}
        calls.append(kwargs | {"final_files": files})
        return 1.0, {"v1": {"score": 1.0}}, {"ok": True}

    monkeypatch.setattr("resources_servers.apex_agents.app.grade_apex_output", fake_judge)
    return calls


def test_the_session_contract_holds(server: ApexResourcesServer) -> None:
    check_resources_session_contract(
        server.setup_webserver(),
        _seed("contract-session"),
        keeps_state=True,
        holds_state=lambda session_id: session_id in server._sessions,
        verify_body=_verify_body(),
    )


def test_an_episode_session_grades_the_run_the_agent_handed_over(server, graded) -> None:
    client = TestClient(server.setup_webserver())
    assert client.post("/seed_session", json=_seed("s1").model_dump(mode="json")).status_code == 200
    world = client.get("/world")
    assert world.status_code == 200 and world.content == b"world"

    submission = {
        "initial_artifact_snapshot_b64": _snapshot(None),
        "artifact_snapshot_b64": _snapshot("the deliverable"),
        "artifact_manifest": ["filesystem/final.txt"],
        "apex_trajectory": [{"turn": 1}],
    }
    assert client.post("/submission", json=submission).status_code == 200
    # The same hand-over again, as a retried request, is accepted.
    assert client.post("/submission", json=submission).status_code == 200

    first = client.post("/verify", json=_verify_body())
    assert first.status_code == 200, first.text
    row = first.json()
    assert row["reward"] == 1.0
    assert row["artifact_paths"] == ["filesystem/final.txt"]
    assert row["apex_trajectory"] == [{"turn": 1}]
    assert "artifact_snapshot_b64" not in row
    (call,) = graded
    assert call["final_files"] == {"filesystem/final.txt": "the deliverable"}

    # A retried verify gets the first verdict back without grading again.
    retry = client.post("/verify", json=_verify_body())
    assert retry.json()["reward"] == 1.0 and len(graded) == 1

    assert client.post("/close_session", json=_close("s1")).status_code == 200
    assert client.get("/world").status_code == 404
    assert client.post("/submission", json=submission).status_code == 404
    assert "s1" not in server._sessions


def test_an_ending_the_policy_caused_scores_zero_without_grading(server, graded) -> None:
    client = TestClient(server.setup_webserver())
    client.post("/seed_session", json=_seed("s2").model_dump(mode="json"))
    outcome = {
        "failure_kind": "agent_timeout",
        "apex_error": "sandbox Stirrup rollout exited: timed out",
        "container_exit_code": 124,
        "apex_trajectory": [{"turn": 1}, {"turn": 2}],
        "apex_completion_status": "max_turns",
    }
    assert client.post("/submission", json={"outcome": outcome}).status_code == 200

    row = client.post("/verify", json=_verify_body()).json()

    assert graded == []
    assert row["reward"] == 0.0
    assert row["failure_kind"] == "agent_timeout"
    assert row["apex_error"] == row["failure_reason"] == outcome["apex_error"]
    assert row["container_exit_code"] == 124
    assert row["apex_trajectory"] == outcome["apex_trajectory"]
    assert row["apex_completion_status"] == "max_turns"
    assert not row.get("mask_sample")


def test_a_session_holds_one_submission(server, graded) -> None:
    client = TestClient(server.setup_webserver())
    client.post("/seed_session", json=_seed("s3").model_dump(mode="json"))
    client.post("/submission", json={"outcome": {"failure_kind": "agent_timeout", "apex_error": "timed out"}})

    different = client.post("/submission", json={"artifact_snapshot_b64": _snapshot()})

    assert different.status_code == 409
    with pytest.raises(ValueError, match="not both"):
        from resources_servers.apex_agents.app import ApexSubmission

        ApexSubmission.model_validate(
            {"artifact_snapshot_b64": _snapshot(), "outcome": {"failure_kind": "agent_timeout", "apex_error": "x"}}
        )


def test_a_verify_without_a_hand_over_is_masked_not_a_zero(server, graded) -> None:
    client = TestClient(server.setup_webserver())
    client.post("/seed_session", json=_seed("s4").model_dump(mode="json"))

    row = client.post("/verify", json=_verify_body()).json()

    assert graded == []
    assert row["mask_sample"] is True and row["reward"] == 0.0
    assert "snapshot is missing" in row["failure_reason"]


def test_a_verify_after_close_is_masked_as_a_lost_session(server, graded) -> None:
    client = TestClient(server.setup_webserver())
    client.post("/seed_session", json=_seed("s5").model_dump(mode="json"))
    client.post("/close_session", json=_close("s5"))

    row = client.post("/verify", json=_verify_body()).json()

    assert row["mask_sample"] is True and row["failure_kind"] == "session_lost"
    assert graded == []


def test_bad_task_data_is_refused_and_leaves_nothing(server) -> None:
    client = TestClient(server.setup_webserver())

    refused = client.post("/seed_session", json=_seed("s6", world_id="../../grader").model_dump(mode="json"))

    assert refused.status_code == 422
    assert server._sessions == {}


def test_a_world_missing_from_the_cache_is_a_retryable_seed_failure(monkeypatch, server) -> None:
    def missing(**kwargs):
        raise FileNotFoundError("not cached")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", missing)
    client = TestClient(server.setup_webserver(), raise_server_exceptions=False)

    response = client.post("/seed_session", json=_seed("s7").model_dump(mode="json"))

    assert response.status_code == 503
    assert "gym eval prepare --benchmark apex_agents" in response.text
    assert server._sessions == {}


def test_an_agent_run_seed_and_inline_verify_still_grade(server, graded) -> None:
    """The agent's own /run path: a cookie seed with the row, then a verify that carries the snapshots."""
    client = TestClient(server.setup_webserver())
    # As the agent sends it: the row, with the snapshots added explicitly (the request model omits them on dump).
    row = _body().model_dump(mode="json") | {
        "world_id": WORLD_ID,
        "initial_artifact_snapshot_b64": _snapshot(None),
        "artifact_snapshot_b64": _snapshot(),
    }

    assert client.post("/seed_session", json=row).status_code == 200
    assert client.get("/world").status_code == 200
    verified = client.post("/verify", json=row).json()

    assert verified["reward"] == 1.0 and len(graded) == 1
    # Verification released the session: a late call recreates nothing.
    assert client.get("/world").status_code == 404
    assert server._sessions == {}


def test_a_prebuilt_world_session_opens_without_the_world_cache(monkeypatch, server, graded) -> None:
    def must_not_read_the_cache(**kwargs):
        raise AssertionError("a prebuilt world is not read from the cache")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", must_not_read_the_cache)
    client = TestClient(server.setup_webserver())

    seeded = client.post("/seed_session", json=_seed("s8", runtime_mode="prebuilt_world").model_dump(mode="json"))

    assert seeded.status_code == 200
    assert client.get("/world").status_code == 404
    submission = {"initial_artifact_snapshot_b64": _snapshot(None), "artifact_snapshot_b64": _snapshot()}
    assert client.post("/submission", json=submission).status_code == 200
    assert client.post("/verify", json=_verify_body()).json()["reward"] == 1.0
