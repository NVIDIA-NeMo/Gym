# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agentic setting's lent sandbox (sandbox.py), on the local sandbox provider in a temporary directory.

The local provider runs every command on this host, so the image's /opt/video-mcqa is a temporary copy of
sandbox_image, the media root is a temporary /testbed, and the tools' own check is replaced by a stand-in program
(the image runs `python3 -I -m video_tools.cli --check`, which needs FFmpeg; test_video_tools.py covers it).
"""

import hashlib
import json
import shutil
import stat
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from environment_servers.video_workspace import app as video_sandbox
from environment_servers.video_workspace.app import SANDBOX_IMAGE_DIR, TOOL_FILES, VideoWorkspaces
from nemo_gym.client import ServerClient
from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.sandbox import AsyncSandbox, SandboxExecResult
from nemo_gym.server_runtime import (
    ResourcesCloseSessionRequest,
    ResourcesSeedSessionRequest,
    check_resources_session_contract,
)
from resources_servers.video_mcqa.app import VideoMCQAResourcesServerConfig
from resources_servers.video_mcqa.prepare import prepare_dataset
from resources_servers.video_mcqa.tests.helpers import REVISION, media, v1_record
from resources_servers.videomme_v1.app import VideoMMEV1ResourcesServer


CLIP = Path(__file__).resolve().parents[1] / "data" / "example_videos" / "synthetic-1.mp4"
CLIP_SHA256 = hashlib.sha256(CLIP.read_bytes()).hexdigest()


@pytest.fixture
def host(tmp_path, monkeypatch) -> Path:
    """A host directory that stands in for the sandbox's filesystem: the image's tools, its media root, the videos."""
    monkeypatch.setattr(
        "nemo_gym.server_runtime.sandbox_lending.get_global_config_dict", lambda: {"sandbox": {"local": {}}}
    )
    # The local provider cannot be reattached from another process, so it has no descriptor to hand out.
    monkeypatch.setattr(AsyncSandbox, "serialize", AsyncMock(return_value={"sandbox_id": "local"}))
    # It also runs every command as this host's user: the transfers' and the check's root commands run as that user.
    real_exec = AsyncSandbox.exec

    async def exec_as_host_user(self, command, **kwargs):
        kwargs.pop("user", None)
        return await real_exec(self, command, **kwargs)

    monkeypatch.setattr(AsyncSandbox, "exec", exec_as_host_user)
    tools = tmp_path / "opt" / "video-mcqa"
    for name in TOOL_FILES:
        (tools / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SANDBOX_IMAGE_DIR / name, tools / name)
    monkeypatch.setattr(video_sandbox, "TOOLS_DIR", tools)
    (tmp_path / "testbed" / "work").mkdir(parents=True)
    (tmp_path / "videos").mkdir()
    shutil.copy(CLIP, tmp_path / "videos" / "shapes.mp4")
    return tmp_path


@pytest.fixture
def stopped(monkeypatch) -> list[AsyncSandbox]:
    stopped: list[AsyncSandbox] = []
    real_stop = AsyncSandbox.stop

    async def stop(self: AsyncSandbox, **kwargs: object) -> None:
        stopped.append(self)
        await real_stop(self, **kwargs)

    monkeypatch.setattr(AsyncSandbox, "stop", stop)
    return stopped


def _cohort(path: Path) -> tuple[Path, dict]:
    rows, cohort = prepare_dataset(
        [v1_record()],
        benchmark="videomme_v1",
        dataset_revision=REVISION,
        media=media(source=str(path / "videos" / "shapes.mp4"), sandbox_path="videos/shapes.mp4", sha256=CLIP_SHA256),
        setting="agentic",
        sandbox_root=str(path / "testbed"),
    )
    manifest = path / "cohort.json"
    manifest.write_text(cohort.model_dump_json())
    return manifest, rows[0]


def _server(host: Path, *, check: str = "import sys; sys.exit(0)", **fields) -> VideoWorkspaces:
    manifest, _ = _cohort(host)
    config = VideoMCQAResourcesServerConfig(
        name="videomme_v1",
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        cohort_manifest=manifest,
        **{
            "sandbox_provider": "sandbox",
            "sandbox_config": {"image": "unused-by-the-local-provider"},
            "sandbox_media_root": str(host / "testbed"),
            "sandbox_workdir": str(host / "testbed" / "work"),
            "video_roots": [str(host / "videos")],
            "video_tools": {"command": [sys.executable, "-c", check]},
            **fields,
        },
    )
    return VideoWorkspaces(config=config, server_client=MagicMock(spec=ServerClient))


def _seed(host: Path, session_id: str = "session", **binding: object) -> ResourcesSeedSessionRequest:
    _, row = _cohort(host)
    row = {**row, "video_binding": {**row["video_binding"], **binding}}
    task_data = {key: value for key, value in row.items() if key != "responses_create_params"}
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EpisodeId(rollout_id=f"rollout-{session_id}"),
        task_id=TaskId(taskset="videomme_v1:agentic", task_id=row["task_id"]),
        task_data=task_data,
    )


def test_seed_puts_the_checked_video_and_the_tool_settings_into_the_sandbox(host, stopped) -> None:
    server = _server(host)
    client = TestClient(server.setup_webserver())

    seeded = client.post("/seed_session", json=_seed(host).model_dump(mode="json"))

    assert seeded.status_code == 200, seeded.text
    assert seeded.json()["sandbox_access"]["workdir"] == str(host / "testbed" / "work")
    video = host / "testbed" / "videos" / "shapes.mp4"
    assert video.read_bytes() == CLIP.read_bytes()
    # Read-only for everyone once checked.
    assert stat.S_IMODE(video.stat().st_mode) == 0o444
    tools = json.loads((video_sandbox.TOOLS_DIR / "tools.json").read_text())
    assert tools["workspace_root"] == str(host / "testbed") and tools["cache_dir"] == "/tmp/video-mcqa/index"
    assert tools["profile"]["patch_size"] == 14 and tools["profile"]["downsample_ratio"] == 0.5
    assert (video_sandbox.TOOLS_DIR / "video.sha256").read_text() == f"{CLIP_SHA256}  {video}\n"
    # The row's prompt names the video where the seed put it.
    _, row = _cohort(host)
    assert f"Video: {video}" in row["responses_create_params"]["input"][0]["content"][0]["text"]

    # A repeated seed returns the same sandbox and uploads nothing again.
    video.chmod(0o644)
    video.write_bytes(b"left alone")
    again = client.post("/seed_session", json=_seed(host).model_dump(mode="json"))
    assert again.status_code == 200 and again.json() == seeded.json()
    assert video.read_bytes() == b"left alone"

    close = ResourcesCloseSessionRequest(resources_session_id="session", episode_id=_seed(host).episode_id)
    assert client.post("/close_session", json=close.model_dump(mode="json")).status_code == 200
    assert len(stopped) == 1 and server._lent_sandboxes.get("session") is None
    assert client.post("/close_session", json=close.model_dump(mode="json")).status_code == 200
    assert len(stopped) == 1


def test_public_video_seed_and_close_use_one_environment_workspace(host, stopped):
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from nemo_gym.config import GlobalConfigDictParser, get_first_server_config_dict
    from resources_servers.video_mcqa.workspace_config import VideoSandboxServerConfig
    from resources_servers.videomme_v1.app import VideoMMEV1ResourcesServer

    original = _server(host).config.model_dump(mode="json", exclude_defaults=True, exclude={"name"})
    original["entrypoint"] = "app.py"
    config = OmegaConf.create({"video": {"resources_servers": {"videomme_v1": original}}})
    GlobalConfigDictParser().place_workspace_servers(config)
    public_data = get_first_server_config_dict(config, "video")
    owner_name = public_data.workspace_environment.name
    owner_data = dict(get_first_server_config_dict(config, owner_name))
    owner_data.update(name=owner_name, port=8002)
    owner = VideoWorkspaces(config=VideoSandboxServerConfig(**owner_data), server_client=MagicMock(spec=ServerClient))
    public_config = VideoMCQAResourcesServerConfig(name="video", **public_data)
    assert public_config.sandbox_provider is None
    with TestClient(owner.setup_webserver()) as service:

        async def post(*, server_name, url_path, cookies, headers, json):
            assert server_name == owner_name
            service.cookies.clear()
            reply = service.post(url_path, headers=headers, cookies=cookies, json=json)
            return SimpleNamespace(
                status=reply.status_code, headers=reply.headers, read=AsyncMock(return_value=reply.content)
            )

        relay = MagicMock(spec=ServerClient)
        relay.post = post
        with TestClient(
            VideoMMEV1ResourcesServer(config=public_config, server_client=relay).setup_webserver()
        ) as public:
            seed = _seed(host)
            first = public.post("/seed_session", json=seed.model_dump(mode="json"))
            assert first.status_code == 200, first.text
            assert first.json()["sandbox_access"]["workdir"] == str(host / "testbed" / "work")
            again = public.post("/seed_session", json=seed.model_dump(mode="json"))
            assert again.json() == first.json()
            close = ResourcesCloseSessionRequest(
                resources_session_id=seed.resources_session_id, episode_id=seed.episode_id
            )
            assert public.post("/close_session", json=close.model_dump(mode="json")).status_code == 200
            assert public.post("/close_session", json=close.model_dump(mode="json")).status_code == 200
            assert len(stopped) == 1 and not owner._sessions


def _refused(server, seed: ResourcesSeedSessionRequest) -> str:
    client = TestClient(server.setup_webserver(), raise_server_exceptions=False)
    response = client.post("/seed_session", json=seed.model_dump(mode="json"))
    assert response.status_code == 422, response.text
    assert server._lent_sandboxes.get(seed.resources_session_id) is None
    return response.text


@pytest.mark.parametrize(
    ("binding", "message"),
    [
        ({"source": "/etc/hostname"}, "video_roots"),
        ({"source": "missing.mp4"}, "Cannot read"),
        ({"sandbox_path": "../outside.mp4"}, "valid video_binding"),
    ],
)
def test_a_row_whose_video_the_server_cannot_serve_is_refused_before_a_sandbox_starts(
    host, stopped, binding, message
) -> None:
    assert message in _refused(_server(host), _seed(host, **binding))
    assert stopped == []


def test_a_row_without_a_video_binding_is_refused(host, stopped) -> None:
    seed = _seed(host)
    seed = seed.model_copy(
        update={"task_data": {key: value for key, value in seed.task_data.items() if key != "video_binding"}}
    )
    assert "video_binding" in _refused(_server(host), seed)
    assert stopped == []


def test_a_video_without_the_rows_digest_is_refused_and_its_sandbox_stopped(host, stopped) -> None:
    assert "video_binding.sha256" in _refused(_server(host), _seed(host, sha256="0" * 64))
    assert len(stopped) == 1


def test_an_image_whose_tools_differ_from_this_repository_is_refused(host, stopped) -> None:
    with (video_sandbox.TOOLS_DIR / "video_tools" / "media.py").open("a") as stream:
        stream.write("# a stale image\n")
    assert "build the image" in _refused(_server(host), _seed(host))
    assert len(stopped) == 1


def test_tools_that_cannot_run_are_refused(host, stopped) -> None:
    server = _server(host, check="import sys; print('ffmpeg is not on PATH', file=sys.stderr); sys.exit(1)")
    assert "ffmpeg is not on PATH" in _refused(server, _seed(host))
    assert len(stopped) == 1


@pytest.mark.parametrize(
    "result",
    [
        SandboxExecResult(stdout=None, stderr=None, return_code=-1),
        SandboxExecResult(stdout=None, stderr=None, return_code=137),
    ],
    ids=["signal_sentinel", "killed"],
)
def test_a_check_that_did_not_finish_is_retried_and_its_sandbox_stopped(host, stopped, monkeypatch, result) -> None:
    monkeypatch.setattr(video_sandbox, "exec_as_root", AsyncMock(return_value=result))
    server = _server(host)
    client = TestClient(server.setup_webserver(), raise_server_exceptions=False)
    response = client.post("/seed_session", json=_seed(host).model_dump(mode="json"))
    assert response.status_code >= 500
    assert len(stopped) == 1 and server._lent_sandboxes.get("session") is None
    # The seed did not bind the session, so the Environment Server's retry seeds it again.
    assert "session" not in server._sessions


def test_a_check_the_provider_could_not_run_is_retried(host, stopped, monkeypatch) -> None:
    real_exec = AsyncSandbox.exec

    async def exec_(self, command, **kwargs):
        if "sha256sum" in command:
            return SandboxExecResult(stdout=None, stderr="lost", return_code=124, error_type="timeout")
        return await real_exec(self, command, **kwargs)

    monkeypatch.setattr(AsyncSandbox, "exec", exec_)
    server = _server(host)
    client = TestClient(server.setup_webserver(), raise_server_exceptions=False)
    assert client.post("/seed_session", json=_seed(host).model_dump(mode="json")).status_code >= 500
    assert len(stopped) == 1


def test_a_lending_server_lends_only_to_a_typed_episode_seed(host, stopped) -> None:
    client = TestClient(_server(host).setup_webserver())
    cookie_seed = {"task_id": "videomme_v1:one", "setting": "agentic"}
    assert client.post("/seed_session", json=cookie_seed).status_code == 422
    assert stopped == []


def test_lent_sandbox_follows_the_session_contract(host, stopped) -> None:
    server = _server(host)
    check_resources_session_contract(
        server.setup_webserver(),
        _seed(host, "contract"),
        keeps_state=True,
        holds_state=lambda resources_session_id: server._lent_sandboxes.get(resources_session_id) is not None,
    )


def test_shutdown_stops_every_sandbox_still_lent(host, stopped) -> None:
    server = _server(host)
    with TestClient(server.setup_webserver()) as client:
        for session in ("a", "b"):
            assert client.post("/seed_session", json=_seed(host, session).model_dump(mode="json")).status_code == 200
        assert stopped == []
    assert len(stopped) == 2


def test_without_a_sandbox_provider_the_server_stays_stateless_and_scales(host) -> None:
    manifest, _ = _cohort(host)
    config = VideoMCQAResourcesServerConfig(
        name="videomme_v1", host="0.0.0.0", port=8080, entrypoint="", cohort_manifest=manifest
    )
    server = VideoMMEV1ResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    seeded = TestClient(server.setup_webserver()).post("/seed_session", json=_seed(host).model_dump(mode="json"))
    assert seeded.status_code == 200 and seeded.json()["sandbox_access"] is None
    assert server.multiple_workers_unsupported_reason() is None
    assert _server(host).multiple_workers_unsupported_reason() == "lent sandboxes live in one worker's memory"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"sandbox_config": {}}, "Set sandbox_config.image"),
        ({"video_roots": []}, "Set video_roots"),
        ({"sandbox_workdir": "/workspace"}, "inside sandbox_media_root"),
        ({"sandbox_media_root": "relative"}, "absolute sandbox directory"),
        ({"sandbox_provider": None, "sandbox_network_access": "model_only"}, "set sandbox_provider"),
        ({"video_tools": {"profile": {"downsample_ratio": 0.3}}}, "reciprocal"),
    ],
)
def test_sandbox_settings_that_cannot_work_are_refused_at_startup(host, fields, message) -> None:
    with pytest.raises(ValueError, match=message):
        _server(host, **fields)


# Preloaded media: the "image" is the host directory that stands in for the sandbox, so its media root already holds
# the videos and the catalog, as an image built with them would.
def _preloaded(host: Path, *, catalog_entries: list[dict] | None = None) -> dict:
    """Videos and a catalog under the media root, and the row's preloaded_media naming them."""
    videos = host / "testbed" / "videos" / "set"
    videos.mkdir(parents=True, exist_ok=True)
    for name in ("a.mp4", "b.mp4"):
        shutil.copy(CLIP, videos / name)
    entries = catalog_entries or [
        {"path": str(videos / name), "bytes": CLIP.stat().st_size, "sha256": CLIP_SHA256}
        for name in ("a.mp4", "b.mp4")
    ]
    catalog = host / "testbed" / "videos" / "catalog.json"
    catalog.write_text(json.dumps({"videos": entries}))
    model_catalog = host / "videos" / "model_catalog.json"
    model_catalog.write_text(json.dumps([{"path": entry["path"], "duration_seconds": 4.0} for entry in entries]))
    return {
        "image": "set",
        "catalog": str(catalog),
        "catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest(),
        "files": [
            {
                "source": str(model_catalog),
                "sandbox_path": "video_catalog.json",
                "sha256": hashlib.sha256(model_catalog.read_bytes()).hexdigest(),
            }
        ],
    }


def _preloaded_seed(host: Path, media: dict, session_id: str = "session") -> ResourcesSeedSessionRequest:
    seed = _seed(host, session_id)
    task_data = {key: value for key, value in seed.task_data.items() if key != "video_binding"}
    return seed.model_copy(update={"task_data": {**task_data, "preloaded_media": media}})


def _preloaded_server(host: Path, **fields) -> VideoWorkspaces:
    return _server(host, sandbox_config={}, sandbox_preloaded_images={"set": "unused-by-the-local-provider"}, **fields)


def test_preloaded_media_is_checked_in_place_and_nothing_is_uploaded(host, stopped, monkeypatch) -> None:
    media = _preloaded(host)
    monkeypatch.setattr(video_sandbox, "upload_path", AsyncMock(side_effect=AssertionError("no upload")))
    server = _preloaded_server(host)
    client = TestClient(server.setup_webserver())
    seeded = client.post("/seed_session", json=_preloaded_seed(host, media).model_dump(mode="json"))

    assert seeded.status_code == 200, seeded.text
    testbed = host / "testbed"
    # The row's file is in the media root, checked and read-only; the videos are as the image holds them.
    model_catalog = testbed / "video_catalog.json"
    assert model_catalog.read_bytes() == (host / "videos" / "model_catalog.json").read_bytes()
    assert stat.S_IMODE(model_catalog.stat().st_mode) == 0o444
    assert (testbed / "videos" / "set" / "a.mp4").read_bytes() == CLIP.read_bytes()
    # The image's catalog is the seed's: it leaves the media root that the model's paths name.
    assert not (testbed / "videos" / "catalog.json").exists()
    kept = video_sandbox.TOOLS_DIR / video_sandbox.PRELOADED_CATALOG
    assert hashlib.sha256(kept.read_bytes()).hexdigest() == media["catalog_sha256"]
    assert (
        video_sandbox.TOOLS_DIR / "catalog.sha256"
    ).read_text() == f"{media['catalog_sha256']}  {media['catalog']}\n"
    assert json.loads((video_sandbox.TOOLS_DIR / "tools.json").read_text())["workspace_root"] == str(testbed)
    assert "set" in server._preloaded_sandboxes and server._lent_sandboxes.get("session") is None

    # A repeated seed returns the same sandbox; the close stops it.
    again = client.post("/seed_session", json=_preloaded_seed(host, media).model_dump(mode="json"))
    assert again.status_code == 200 and again.json() == seeded.json()
    close = ResourcesCloseSessionRequest(resources_session_id="session", episode_id=_seed(host).episode_id)
    assert client.post("/close_session", json=close.model_dump(mode="json")).status_code == 200
    assert len(stopped) == 1 and server._preloaded_sandboxes["set"].get("session") is None


def _preloaded_refused(server, seed: ResourcesSeedSessionRequest) -> str:
    client = TestClient(server.setup_webserver(), raise_server_exceptions=False)
    response = client.post("/seed_session", json=seed.model_dump(mode="json"))
    assert response.status_code == 422, response.text
    assert all(lender.get(seed.resources_session_id) is None for lender in server._preloaded_sandboxes.values())
    return response.text


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"image": "other"}, "set it in sandbox_preloaded_images"),
        ({"catalog": "videos/catalog.json"}, "absolute sandbox path"),
        ({"files": [{"source": "/etc/hostname", "sandbox_path": "x.json", "sha256": "0" * 64}]}, "video_roots"),
        ({"files": "file_sha256"}, "does not have its sha256"),
    ],
)
def test_a_preloaded_row_the_server_cannot_serve_is_refused_before_a_sandbox_starts(
    host, stopped, change, message
) -> None:
    media = _preloaded(host)
    if change == {"files": "file_sha256"}:
        change = {"files": [{**media["files"][0], "sha256": "0" * 64}]}
    assert message in _preloaded_refused(_preloaded_server(host), _preloaded_seed(host, {**media, **change}))
    assert stopped == []


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("catalog", "does not hold the row's catalog"),
        ("missing", "does not hold every file"),
        ("size", "does not hold every file"),
        ("outside", "does not hold every file"),
    ],
)
def test_an_image_without_the_rows_media_is_refused_and_its_sandbox_stopped(host, stopped, damage, message) -> None:
    media = _preloaded(host)
    videos = host / "testbed" / "videos" / "set"
    if damage == "catalog":
        media = {**media, "catalog_sha256": "0" * 64}
    elif damage == "missing":
        (videos / "b.mp4").unlink()
    elif damage == "size":
        with (videos / "a.mp4").open("ab") as stream:
            stream.write(b"\0")
    else:
        outside = [{"path": str(host / "videos" / "shapes.mp4"), "bytes": CLIP.stat().st_size, "sha256": CLIP_SHA256}]
        media = _preloaded(host, catalog_entries=outside)
    text = _preloaded_refused(_preloaded_server(host), _preloaded_seed(host, media))
    assert message in text
    if damage in ("missing", "size", "outside"):
        assert ("Cannot read" in text) or ("not a regular file of" in text) or ("not inside" in text)
    assert len(stopped) == 1


def test_a_row_names_its_video_one_way(host, stopped) -> None:
    seed = _preloaded_seed(host, _preloaded(host))
    both = seed.model_copy(
        update={"task_data": {**seed.task_data, "video_binding": _seed(host).task_data["video_binding"]}}
    )
    assert "not both" in _preloaded_refused(_preloaded_server(host), both)
    assert stopped == []


def test_each_image_lends_its_own_sandboxes_and_shutdown_stops_all(host, stopped) -> None:
    media = _preloaded(host)
    server = _server(host, sandbox_preloaded_images={"set": "image-a", "other": "image-b", "unset": None})
    assert set(server._preloaded_sandboxes) == {"set", "other"}
    with TestClient(server.setup_webserver()) as client:
        assert client.post("/seed_session", json=_seed(host, "upload").model_dump(mode="json")).status_code == 200
        preloaded = _preloaded_seed(host, media, "preloaded")
        assert client.post("/seed_session", json=preloaded.model_dump(mode="json")).status_code == 200
        assert server._lent_sandboxes.get("upload") is not None
        assert server._preloaded_sandboxes["set"].get("preloaded") is not None
        assert stopped == []
    assert len(stopped) == 2


def test_a_server_of_preloaded_images_only_needs_no_upload_image(host) -> None:
    assert _preloaded_server(host)._lent_sandboxes is not None
    with pytest.raises(ValueError, match="Set sandbox_config.image"):
        _server(host, sandbox_config={}, sandbox_preloaded_images={"set": None})
