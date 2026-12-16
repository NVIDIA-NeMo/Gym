# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline known-answer controls for the actual session and verifier routes.

The fixture-only server uses a public test key and privileged known answers to pin
reward endpoints. Neither is a deployment default or a model rollout. Production
servers still require their own private QUANTUM_HAMLEARN_KEY.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Literal
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, PrivateAttr

from nemo_gym.client import ServerClient
from nemo_gym.verification import VerifierFixture
from resources_servers.quantum_hamlearn.lab import Lab, public_sha256


if TYPE_CHECKING:
    from resources_servers.quantum_hamlearn.app import QuantumResourcesServer


_FIXTURE_KEY = b"quantum-hamlearn-public-verifier-fixture-only"


class FixtureRequest(BaseModel):
    """Select an offline control, never an agent-supplied score."""

    model_config = ConfigDict(extra="forbid")
    outcome: Literal["perfect_submission", "no_submission"]
    instance_id: str = "fixture-verifier-1"


def create_server() -> "QuantumResourcesServer":
    """Build a server whose test key cannot replace the production key factory."""
    from resources_servers.quantum_hamlearn.app import QuantumConfig, QuantumResourcesServer

    class FixtureServer(QuantumResourcesServer):
        _key: bytes = PrivateAttr(default_factory=lambda: _FIXTURE_KEY)

    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {"observability_enabled": True}
    config = QuantumConfig(host="127.0.0.1", port=8080, name="quantum_hamlearn", entrypoint="app.py")
    return FixtureServer(config=config, server_client=client)


def reseed(server: "QuantumResourcesServer", body: FixtureRequest) -> None:
    """Reset the fixture-only key before the framework's fresh-server replay."""
    server._key = _FIXTURE_KEY


def invoke(server: "QuantumResourcesServer", body: FixtureRequest) -> dict:
    """Acquire real evidence, optionally submit the known answer, then verify."""
    lab = Lab(split="train", instance_id=body.instance_id, key=_FIXTURE_KEY)
    task = {"split": "train", "instance_id": body.instance_id, "public_sha256": public_sha256(lab.public())}
    seed = {
        "resources_session_id": "fixture-session",
        "episode_id": {"rollout_id": "fixture-rollout"},
        "task_id": {"taskset": "quantum_hamlearn_fixture", "task_id": body.instance_id},
        "task_data": task,
    }
    verify = {
        **task,
        "responses_create_params": {"input": [{"role": "user", "content": "Offline verifier control."}]},
        "response": {
            "id": "fixture-response",
            "created_at": 0,
            "model": "fixture-known-answer-control",
            "object": "response",
            "status": "completed",
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "output": [],
        },
    }
    # TestClient is in-process: no listening port, policy endpoint or network service.
    with TestClient(server.setup_webserver()) as client:
        seeded = client.post("/seed_session", json=seed)
        seeded.raise_for_status()
        if body.outcome == "perfect_submission":
            measured = client.post("/probe", json={"terms": lab.public()["terms"], "time_us": 0.05, "shots": 16})
            measured.raise_for_status()
            assert "error" not in measured.json(), measured.json()
            # Explicit privileged control: the model never receives this private vector.
            submitted = client.post("/submit", json={"estimates": lab._omega})
            submitted.raise_for_status()
            assert submitted.json() == {"submitted": True}, submitted.json()
        result = client.post("/verify", json=verify)
        result.raise_for_status()
        payload = result.json()
        assert not payload["mask_sample"], payload
        assert payload["status"] == ("passed" if body.outcome == "perfect_submission" else "no_submission")
        assert not server.has_session_state("fixture-session")
        return payload


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=create_server,
    request_model=FixtureRequest,
    cases_path=Path(__file__).parent / "data/example_verifier_cases.jsonl",
    invoke=invoke,
    reseed=reseed,
)
