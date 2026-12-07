# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The lent sandbox: typed seed and close, run on the local sandbox provider in a temporary directory."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from nemo_gym.client import ServerClient
from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.sandbox import AsyncSandbox, SandboxAccess, SandboxSpec
from nemo_gym.server_runtime import (
    ResourcesCloseSessionRequest,
    ResourcesPrepareSandboxRequest,
    ResourcesSeedSessionRequest,
    borrow,
    check_resources_session_contract,
)
from resources_servers.agentic_mme import app as agentic_mme_app
from resources_servers.agentic_mme.app import AgenticMMEConfig, AgenticMMEServer
from resources_servers.agentic_mme.tests.test_app import response


PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR-not-a-real-image-but-bytes"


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


@pytest.fixture
def image_root(tmp_path) -> Path:
    image_root = tmp_path / "images"
    (image_root / "task-1").mkdir(parents=True)
    (image_root / "task-1" / "0.png").write_bytes(PNG)
    (image_root / "secret.txt").write_text("not a task image")
    return image_root


def _server(image_root: Path, **extra) -> AgenticMMEServer:
    config = AgenticMMEConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="agentic_mme",
        workspace_enabled=True,
        image_root=str(image_root),
        **extra,
    )
    return AgenticMMEServer(config=config, server_client=MagicMock(spec=ServerClient))


def _seed(session_id: str = "session", image_files: list | None = None) -> ResourcesSeedSessionRequest:
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EpisodeId(rollout_id=f"rollout-{session_id}"),
        task_id=TaskId(taskset="agentic_mme:benchmark", task_id="task-1"),
        task_data={
            "verifier_metadata": {"golden_answer": {"value": "red"}},
            "image_files": image_files
            if image_files is not None
            else [{"source": "task-1/0.png", "target": "images/0.png"}],
        },
    )


def _verify_body() -> dict:
    """A verify for the seeded task, as single_agent_turn sends it."""
    return {
        "responses_create_params": {"input": "What colour is the image?"},
        "response": response("<answer>red</answer>").model_dump(mode="json"),
        "verifier_metadata": {"golden_answer": {"value": "red"}},
    }


async def test_prepare_uploads_validated_images_and_preserves_agent_edits(root, image_root, monkeypatch) -> None:
    server = _server(image_root)
    seed = _seed()
    declared = await server.seed_session(SimpleNamespace(session={}), seed)
    assert declared.sandbox_access is None and declared.sandbox_group.prepare
    assert declared == await server.seed_session(SimpleNamespace(session={}), seed)
    owner = AsyncSandbox({"local": {}})
    await owner.start(SandboxSpec(workdir=str(root)))

    async def connect(access):
        return await borrow(access, named_configs={"provider": {"local": {}}})

    monkeypatch.setattr("nemo_gym.server_runtime.workspace_inputs.borrow", connect)
    try:
        grant = SandboxAccess(
            workdir=str(root),
            connection={"provider_config_ref": "provider", "descriptor": await owner.serialize(scope="operate")},
        )
        body = ResourcesPrepareSandboxRequest(
            **seed.model_dump(exclude={"responses_create_params"}), sandbox_access=grant
        )
        await server.prepare_sandbox(body)
        path = root / "images/0.png"
        assert path.read_bytes() == PNG
        path.write_bytes(b"agent edits")
        await server.prepare_sandbox(body)
        assert path.read_bytes() == b"agent edits"
        await server.close_resources_session(
            ResourcesCloseSessionRequest(resources_session_id="session", episode_id=seed.episode_id)
        )
        assert not server._sessions
        async with await connect(grant) as box:
            assert (await box.exec("cat images/0.png")).stdout.strip() == "agent edits"
    finally:
        await owner.stop()


def test_seed_can_lend_an_empty_sandbox_next_to_the_server_tools(root, image_root, stopped) -> None:
    """With the tools on the server, the lent sandbox holds no task images, so the harness must use the tools."""
    # The tool workspace decodes the image, so this test needs a real one.
    Image.new("RGB", (4, 4), "red").save(image_root / "task-1" / "0.png")
    server = _server(image_root, serve_image_tools=True, task_images_in_sandbox=False)
    client = TestClient(server.setup_webserver())

    seeded = client.post("/seed_session", json=_seed().model_dump(mode="json"))

    assert seeded.status_code == 200, seeded.text
    assert seeded.json()["sandbox_access"] is None and seeded.json()["sandbox_group"]["prepare"]
    assert not server._sessions["session"].inputs.files
    # The server still loaded the task image into the tool workspace.
    assert server._sessions["session"].workspace is not None

    close = ResourcesCloseSessionRequest(resources_session_id="session", episode_id=_seed().episode_id)
    assert client.post("/close_session", json=close.model_dump(mode="json")).status_code == 200
    assert not stopped and server._sessions == {}


def test_an_empty_sandbox_without_server_tools_reads_no_task_images(root, stopped) -> None:
    config = AgenticMMEConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="agentic_mme",
        workspace_enabled=True,
        task_images_in_sandbox=False,
    )
    server = AgenticMMEServer(config=config, server_client=MagicMock(spec=ServerClient))
    client = TestClient(server.setup_webserver())

    # No image_root is set, and a row without image_files still gets its sandbox.
    seed = _seed()
    seed.task_data.pop("image_files")
    seeded = client.post("/seed_session", json=seed.model_dump(mode="json"))

    assert seeded.status_code == 200, seeded.text
    assert seeded.json()["sandbox_group"]["prepare"] and not server._sessions["session"].inputs.files


def test_lent_sandbox_follows_the_session_contract(root, image_root, stopped) -> None:
    server = _server(image_root)
    check_resources_session_contract(
        server.setup_webserver(),
        _seed("contract"),
        keeps_state=True,
        holds_state=lambda resources_session_id: resources_session_id in server._sessions,
        verify_body=_verify_body(),
    )


def test_shutdown_releases_pending_images_for_every_session(root, image_root, stopped) -> None:
    server = _server(image_root)
    with TestClient(server.setup_webserver()) as client:
        for session in ("a", "b"):
            assert client.post("/seed_session", json=_seed(session).model_dump(mode="json")).status_code == 200
        assert len(server._sessions) == 2
    assert not server._sessions and not stopped


def test_a_relative_image_root_is_relative_to_the_gym_checkout(root, stopped, monkeypatch, tmp_path) -> None:
    """The server process runs in its own directory, so a relative image_root must not depend on it."""
    checkout = tmp_path / "gym"
    (checkout / "data" / "task-1").mkdir(parents=True)
    (checkout / "data" / "task-1" / "0.png").write_bytes(PNG)
    monkeypatch.setattr(agentic_mme_app, "PARENT_DIR", checkout)
    monkeypatch.chdir(tmp_path)
    server = _server(Path("data"))
    client = TestClient(server.setup_webserver())

    seeded = client.post("/seed_session", json=_seed().model_dump(mode="json"))

    assert seeded.status_code == 200, seeded.text
    assert server._sessions["session"].inputs.files == {"images/0.png": PNG}


@pytest.mark.parametrize(
    "image_files, message",
    [
        ([], "empty"),
        ([{"source": "task-1/missing.png", "target": "images/0.png"}], "not under image_root"),
        ([{"source": "../outside.png", "target": "images/0.png"}], "outside image_root"),
        ([{"source": "task-1/0.png", "target": "../escape.png"}], "working directory"),
        ([{"source": "task-1/0.png"}], "malformed"),
    ],
)
def test_seed_refuses_bad_image_files_without_a_retry(root, image_root, stopped, image_files, message) -> None:
    client = TestClient(_server(image_root).setup_webserver())

    refused = client.post("/seed_session", json=_seed(image_files=image_files).model_dump(mode="json"))

    # 422 is terminal for the Environment Server, so a bad row fails once instead of being dispatched again.
    assert refused.status_code == 422
    assert message in refused.json()["detail"]
    assert stopped == []


def test_seed_refuses_an_unreadable_image_without_a_retry(root, image_root, stopped, monkeypatch) -> None:
    """A task image that exists but cannot be read fails the same way on every retry, so the seed gets 422."""
    read_bytes = Path.read_bytes

    def unreadable(path: Path) -> bytes:
        if path.name == "0.png":
            raise PermissionError(13, "Permission denied", str(path))
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    server = _server(image_root)
    client = TestClient(server.setup_webserver())

    refused = client.post("/seed_session", json=_seed().model_dump(mode="json"))

    assert refused.status_code == 422
    assert "'task-1/0.png' cannot be read" in refused.json()["detail"]
    assert server._sessions == {}
    assert stopped == []


async def test_retirement_discards_pending_images_and_allows_the_resume_seed(image_root, stopped) -> None:
    server = _server(image_root)
    seed = _seed()
    await server.seed_session(SimpleNamespace(session={}), seed)
    await server.retire_session_state("session")
    assert not server._sessions and not stopped
    assert server._fences.get("session") is None
    await server.seed_session(SimpleNamespace(session={}), seed)
    assert server._sessions["session"].inputs.files == {"images/0.png": PNG}


# A malformed typed seed: it names a resources session but has no episode, task or task_data.
_ID_ONLY_SEED = {"resources_session_id": "s"}
# A cookie seed, as an agent's own /run posts: a dataset row.
_COOKIE_SEED = {"verifier_metadata": {"golden_answer": {"value": "red"}}}


@pytest.mark.parametrize("server_tools", [False, True])
@pytest.mark.parametrize("body", [_ID_ONLY_SEED, _COOKIE_SEED])
def test_a_server_with_episode_state_takes_only_a_typed_episode_seed(
    root, image_root, stopped, server_tools, body
) -> None:
    extra = {"serve_image_tools": True} if server_tools else {}
    server = _server(image_root, **extra)
    client = TestClient(server.setup_webserver())

    refused = client.post("/seed_session", json=body)

    assert refused.status_code == 422, refused.text
    assert server._sessions == {} and stopped == []


def test_a_stateless_server_refuses_a_malformed_typed_seed_and_accepts_a_cookie_seed() -> None:
    server = AgenticMMEServer(
        config=AgenticMMEConfig(host="0.0.0.0", port=8080, entrypoint="", name="agentic_mme"),
        server_client=MagicMock(spec=ServerClient),
    )
    client = TestClient(server.setup_webserver())

    assert client.post("/seed_session", json=_ID_ONLY_SEED).status_code == 422
    assert client.post("/seed_session", json=_COOKIE_SEED).status_code == 200


def test_without_a_sandbox_provider_the_server_stays_stateless(image_root) -> None:
    server = AgenticMMEServer(
        config=AgenticMMEConfig(host="0.0.0.0", port=8080, entrypoint="", name="agentic_mme"),
        server_client=MagicMock(spec=ServerClient),
    )
    client = TestClient(server.setup_webserver())

    seeded = client.post("/seed_session", json=_seed().model_dump(mode="json"))

    assert seeded.status_code == 200
    assert seeded.json().get("sandbox_access") is None
    assert server._sessions == {}
    check_resources_session_contract(server.setup_webserver(), _seed("stateless"), keeps_state=False)


def test_workspace_with_task_images_needs_an_image_root():
    with pytest.raises(ValueError, match="image_root"):
        AgenticMMEServer(
            config=AgenticMMEConfig(host="localhost", port=1, entrypoint="", name="mme", workspace_enabled=True),
            server_client=MagicMock(spec=ServerClient),
        )


def test_task_images_in_sandbox_off_needs_a_sandbox_provider(image_root) -> None:
    config = AgenticMMEConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="agentic_mme",
        serve_image_tools=True,
        image_root=str(image_root),
        task_images_in_sandbox=False,
    )
    with pytest.raises(ValueError, match="needs an environment workspace"):
        AgenticMMEServer(config=config, server_client=MagicMock(spec=ServerClient))
