# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The lent sandbox: typed seed and close, run on the local sandbox provider in a temporary directory."""

import asyncio
import base64
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.sandbox import AsyncSandbox, SandboxSpec
from nemo_gym.server_runtime import (
    ResourcesSeedSessionRequest,
    borrow,
    check_resources_session_contract,
)
from resources_servers.visual_coding_opencode.app import VisualCodingOpenCodeConfig, VisualCodingOpenCodeServer


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "workspace"


@pytest.fixture
def stopped(monkeypatch) -> list[AsyncSandbox]:
    stopped: list[AsyncSandbox] = []
    real_stop = AsyncSandbox.stop

    async def stop(self: AsyncSandbox, **kwargs: object) -> None:
        stopped.append(self)
        await real_stop(self, **kwargs)

    monkeypatch.setattr(AsyncSandbox, "stop", stop)
    return stopped


def _config(**fields) -> VisualCodingOpenCodeConfig:
    return VisualCodingOpenCodeConfig(
        name="visual_coding_opencode",
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        judge_model_server=ModelServerRef(type="responses_api_models", name="judge"),
        **fields,
    )


def _server(root: Path, **fields) -> VisualCodingOpenCodeServer:
    config = _config(
        workspace_enabled=True,
        **fields,
    )
    return VisualCodingOpenCodeServer(config=config, server_client=MagicMock(spec=ServerClient))


def _seed(session_id: str = "session") -> ResourcesSeedSessionRequest:
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EpisodeId(rollout_id=f"rollout-{session_id}"),
        task_id=TaskId(taskset="babyvision_opencode:benchmark", task_id="task-1"),
        task_data={"expected_answer": "(4,7)", "question": "Which cell?"},
    )


def test_typed_seed_requests_an_environment_workspace_and_close_only_fences_the_session(root, stopped):
    server = _server(root)
    with TestClient(server.setup_webserver()) as client:
        body = _seed().model_dump(mode="json")
        reply = client.post("/seed_session", json=body)
        assert reply.status_code == 200, reply.text
        assert reply.json()["sandbox_access"] is None
        assert reply.json()["sandbox_group"] is not None
        assert client.post("/seed_session", json=body).json() == reply.json()
        close = {"resources_session_id": "session", "episode_id": body["episode_id"]}
        assert client.post("/close_session", json=close).status_code == 200
        assert client.post("/close_session", json=close).status_code == 200
        assert client.post("/seed_session", json=body).status_code == 409
        assert stopped == []


def test_lent_sandbox_follows_the_session_contract(root, stopped) -> None:
    server = _server(root)
    check_resources_session_contract(
        server.setup_webserver(),
        _seed("contract"),
        keeps_state=True,
        holds_state=lambda resources_session_id: resources_session_id in server._sessions,
    )


def test_without_a_sandbox_provider_the_server_stays_stateless() -> None:
    server = VisualCodingOpenCodeServer(config=_config(), server_client=MagicMock(spec=ServerClient))
    client = TestClient(server.setup_webserver())

    seeded = client.post("/seed_session", json=_seed().model_dump(mode="json"))

    assert seeded.status_code == 200
    assert seeded.json()["sandbox_access"] is None
    check_resources_session_contract(server.setup_webserver(), _seed("stateless"), keeps_state=False)


# A malformed typed seed: it names a resources session but has no episode, task or task_data.
_ID_ONLY_SEED = {"resources_session_id": "s"}


@pytest.mark.parametrize(
    "body",
    [
        _ID_ONLY_SEED,
        {**_seed().model_dump(mode="json"), "task_data": None},
        # A cookie seed, as an agent's own /run posts: a dataset row with a scalar task_id.
        {"task_id": "task-1", "expected_answer": "(4,7)", "question": "Which cell?"},
    ],
)
def test_a_lending_server_lends_only_to_a_typed_episode_seed(root, stopped, body) -> None:
    server = _server(root)
    client = TestClient(server.setup_webserver())

    refused = client.post("/seed_session", json=body)

    assert refused.status_code == 422, refused.text
    assert not server._sessions
    assert stopped == []


def test_a_stateless_server_refuses_a_malformed_typed_seed_and_accepts_a_cookie_seed() -> None:
    server = VisualCodingOpenCodeServer(config=_config(), server_client=MagicMock(spec=ServerClient))
    client = TestClient(server.setup_webserver())

    assert client.post("/seed_session", json=_ID_ONLY_SEED).status_code == 422
    assert client.post("/seed_session", json={"task_id": "task-1"}).status_code == 200


PNG_HEAD = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"


def _data_url(data: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


async def test_prepare_stages_images_once_and_preserves_the_restored_workspace(root, monkeypatch) -> None:
    server = _server(root)
    client = TestClient(server.setup_webserver())
    body = _seed().model_dump(mode="json")
    body["task_data"]["input_images"] = [
        _data_url(PNG_HEAD + b"first"),
        _data_url(b"\xff\xd8\xffsecond", "image/jpeg"),
    ]
    seeded = client.post("/seed_session", json=body)
    assert seeded.status_code == 200, seeded.text

    async def connect(access):
        return await borrow(access, named_configs={"sandbox": {"local": {}}})

    async def prepare(client, grant, *, restored=False):
        return await asyncio.to_thread(
            client.post,
            "/prepare_sandbox",
            json={
                **{k: body[k] for k in ("resources_session_id", "episode_id", "task_id", "task_data")},
                "sandbox_access": grant,
                "restored": restored,
            },
        )

    monkeypatch.setattr("resources_servers.visual_coding_opencode.app.borrow", connect)
    owner = AsyncSandbox({"local": {}})
    await owner.start(SandboxSpec(workdir=str(root)))
    try:
        descriptor = await owner.serialize(scope="operate")
        grant = {"connection": {"provider_config_ref": "sandbox", "descriptor": descriptor}, "workdir": str(root)}
        reply = await prepare(client, grant)
        assert reply.status_code == 200, reply.text
        assert (root / "input-0.png").read_bytes() == PNG_HEAD + b"first"
        assert (root / "input-1.jpg").read_bytes() == b"\xff\xd8\xffsecond"

        (root / "input-0.png").write_bytes(b"work in progress")
        assert (await prepare(client, grant)).status_code == 200
        restored_grant = {
            **grant,
            "connection": {**grant["connection"], "descriptor": {**descriptor, "sandbox_id": "restored-fork"}},
        }
        assert (await prepare(client, restored_grant)).status_code == 409
        assert (await prepare(client, restored_grant, restored=True)).status_code == 200
        with TestClient(_server(root).setup_webserver()) as restarted:
            assert restarted.post("/seed_session", json=body).status_code == 200
            assert (await prepare(restarted, restored_grant, restored=True)).status_code == 200
            assert (await prepare(restarted, restored_grant)).status_code == 200
        assert (root / "input-0.png").read_bytes() == b"work in progress"
    finally:
        await owner.stop()


@pytest.mark.parametrize(
    "images",
    [
        ["not a data url"],
        ["image/png;base64,aGk="],
        ["data:text/plain;base64,aGk="],
        ["data:image/png;base64,***"],
        [_data_url(b"x")] * 9,
        "data:image/png;base64,aGk=",
    ],
)
def test_malformed_input_images_are_refused_and_start_no_sandbox(root, stopped, images) -> None:
    server = _server(root)
    client = TestClient(server.setup_webserver())
    body = _seed().model_dump(mode="json")
    body["task_data"]["input_images"] = images

    refused = client.post("/seed_session", json=body)

    assert refused.status_code == 422, refused.text
    assert "session" not in server._sessions
    assert stopped == []


def test_an_image_over_the_size_limit_is_refused(root, stopped) -> None:
    server = _server(root, max_input_image_bytes=16)
    client = TestClient(server.setup_webserver())
    body = _seed().model_dump(mode="json")
    body["task_data"]["input_images"] = [_data_url(PNG_HEAD + b"1")]

    assert client.post("/seed_session", json=body).status_code == 422
