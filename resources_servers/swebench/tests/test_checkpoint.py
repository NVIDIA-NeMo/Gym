# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SWE-bench server's checkpoints: episode sessions over a task sandbox, snapshotted, forked and graded once.

The fake provider behaves like OpenSandbox with durable snapshots: a checkpoint snapshots the agent's sandbox and
leaves it running, and a restore forks the snapshot under a new id.
"""

import asyncio
import time
from pathlib import Path
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pytest import MonkeyPatch

from nemo_gym.client import ServerClient
from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.sandbox import AsyncSandbox, SandboxAccess, SandboxExecResult, SandboxSpec
from nemo_gym.server_runtime import ResourcesSeedSessionRequest, write_participant_state
from resources_servers.swebench.app import SwebenchResourcesServer, SwebenchResourcesServerConfig
from resources_servers.swebench.testing.checkpoint_conformance import (
    FakeSnapshotProvider,
    checkpointing_config,
)


INSTANCE = {
    "repo": "astropy/astropy",
    "instance_id": "astropy__astropy-12907",
    "base_commit": "d16bfe05a744909de4b27f5875fe0d4ed41ce607",  # pragma: allowlist secret
    "patch": "diff --git a/x b/x",
    "test_patch": "diff --git a/t b/t",
    "problem_statement": "Something is wrong.",
    "hints_text": "",
    "created_at": "2022-03-03T15:14:54Z",
    "version": "4.3",
    "FAIL_TO_PASS": "[]",
    "PASS_TO_PASS": "[]",
    "environment_setup_commit": "298ccb478e6bf092953bca67a3d29dc6c35f6752",  # pragma: allowlist secret
    "difficulty": "<15 min fix",
    "subset": "verified",
    "split": "test",
}
RESPONSE = {
    "output": [],
    "id": "",
    "created_at": 0,
    "model": "",
    "object": "response",
    "parallel_tool_calls": False,
    "tool_choice": "auto",
    "tools": [],
}
VERIFY = {**INSTANCE, "responses_create_params": {"input": []}, "response": RESPONSE}
SEED_HEAD = "5eed5eed"
PATCH = "diff --git a/f b/f\n+fixed\n"


def git_results(command: str) -> Optional[SandboxExecResult]:
    if command.strip() == "git rev-parse HEAD":
        return SandboxExecResult(stdout=f"{SEED_HEAD}\n", stderr=None, return_code=0)
    if "git --no-pager diff --cached" in command:
        return SandboxExecResult(stdout=PATCH, stderr=None, return_code=0)
    return None


@pytest.fixture(autouse=True)
def offline(monkeypatch: MonkeyPatch) -> AsyncMock:
    """No Gym config, no multilingual patches, grading sandboxes on a provider of their own, and a grading that
    resolves every patch it is given."""
    monkeypatch.setattr("resources_servers.swebench.app.patch_swebench_multilingual_sandbox", AsyncMock())
    grading = AsyncMock(return_value={"resolved": True, "completed": True})
    monkeypatch.setattr("resources_servers.swebench.app.run_instance", grading)
    return grading


def make_server(global_config: dict, **config: Any) -> SwebenchResourcesServer:
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = global_config
    server = SwebenchResourcesServer(
        config=SwebenchResourcesServerConfig(
            host="",
            port=0,
            entrypoint="",
            name="swebench",
            apply_anti_cheating=False,
            **config,
        ),
        server_client=client,
    )
    if not server.config.private_patch_grader:
        from resources_servers.swebench.tests.grading_client import connect_patch_grader
        from resources_servers.swebench.tests.test_app import make_sandbox

        connect_patch_grader(server, make_sandbox)
    return server


def episode_seed(attempt: int = 0, session_id: str = "rs-1") -> ResourcesSeedSessionRequest:
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EpisodeId(rollout_id="r", attempt=attempt),
        task_id=TaskId(taskset="swebench", task_id=INSTANCE["instance_id"]),
        task_data={**INSTANCE, "responses_create_params": {"input": []}},
    )


def http(server: SwebenchResourcesServer) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=server.setup_webserver()), base_url="http://swebench")


def auth(config: dict) -> dict:
    return {"Authorization": f"Bearer {config['checkpoint']['control_auth_token']}"}


def control(checkpoint_id: str, **extra: Any) -> dict:
    return {"checkpoint_id": checkpoint_id, "deadline_ts": time.time() + 30, **extra}


def diffs(provider: FakeSnapshotProvider) -> int:
    return sum(
        "git --no-pager diff --cached" in command for box in provider.boxes.values() for command in box["commands"]
    )


async def seed(client: httpx.AsyncClient, body: ResourcesSeedSessionRequest) -> httpx.Response:
    reply = await client.post(
        f"/ng-rollout/{body.episode_id.capture_key}/seed_session", json=body.model_dump(mode="json")
    )
    assert reply.status_code == 200, reply.text
    return reply


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> FakeSnapshotProvider:
    provider = FakeSnapshotProvider(git_results)

    async def connect(access: SandboxAccess) -> AsyncSandbox:
        return await AsyncSandbox.connect(access.connection.descriptor, provider=provider, owns_provider=False)

    monkeypatch.setattr("resources_servers.swebench.app.borrow", connect)
    return provider


async def prepare(client, body, handle, *, restored=False):
    response = await client.post(
        f"/ng-rollout/{body.episode_id.capture_key}/prepare_sandbox",
        json=body.model_dump(exclude={"responses_create_params"})
        | {
            "sandbox_access": {
                "connection": {"provider_config_ref": "owner", "descriptor": {"sandbox_id": handle.sandbox_id}},
                "workdir": "/testbed",
            },
            "restored": restored,
        },
    )
    assert response.is_success, response.text


async def test_a_commit_during_grading_exports_the_patch_alone_and_a_restore_grades_it_again(
    tmp_path: Path, offline: AsyncMock, provider: FakeSnapshotProvider
) -> None:
    grading, finish = asyncio.Event(), asyncio.Event()

    async def slow_grading(**kwargs: Any) -> dict:
        grading.set()
        await finish.wait()
        return {"resolved": True, "completed": True}

    offline.side_effect = slow_grading
    handle = await provider.create(SandboxSpec(image="task"))
    config = checkpointing_config(tmp_path / "state")
    server = make_server(config)
    async with http(server) as client:
        await seed(client, episode_seed())
        await prepare(client, episode_seed(), handle)
        verifying = asyncio.create_task(
            client.post("/ng-rollout/r/verify", json=VERIFY, headers={"x-ng-checkpoint-close-follows": "1"})
        )
        await asyncio.wait_for(grading.wait(), 5)
        # A replayable verify does not hold up the checkpoint, and the patch is already captured.
        prepared = await client.post("/ng-control/v1/checkpoint/prepare", json=control("c1"), headers=auth(config))
        committed = await client.post(
            "/ng-control/v1/checkpoint/commit",
            json=control("c1", checkpoint_dir=str(tmp_path / "ckpt")),
            headers=auth(config),
        )
        await client.post("/ng-control/v1/checkpoint/resume", json=control("c1"), headers=auth(config))
        finish.set()
        await verifying
        # The environment server keeps the session cookie in its bookmark and sends it again after a restore.
        cookies = dict(client.cookies)
    assert prepared.json()["phase"] == "prepared", prepared.text
    assert committed.status_code == 200, committed.text
    assert provider.snapshots == {}, "a session past its capture exports its patch, not a sandbox"

    offline.side_effect = None
    await provider.close(handle)
    restored = make_server(config)
    async with http(restored) as client:
        client.cookies.update(cookies)
        for operation, body in (
            ("restore", control("r1", checkpoint_dir=str(tmp_path / "ckpt"), episode_ids=[{"rollout_id": "r"}])),
            ("resume", control("r1")),
        ):
            reply = await client.post(f"/ng-control/v1/checkpoint/{operation}", json=body, headers=auth(config))
            assert reply.status_code == 200, reply.text
        regraded = await client.post("/ng-rollout/r-a1/verify", json=VERIFY)

    assert regraded.status_code == 200, regraded.text
    assert regraded.json()["model_patch"] == PATCH
    assert diffs(provider) == 1, "the restored session grades the patch it captured before the crash"
    # Each grading ran under its own run id, so a replayed one never shares log files with the first.
    run_ids = [call.kwargs["run_id"] for call in offline.await_args_list]
    assert len(run_ids) == 2 and len(set(run_ids)) == 2


@pytest.mark.parametrize("old_storage", [False, True], ids=["environment-checkpoint", "resources-checkpoint"])
async def test_a_restored_session_captures_its_patch_against_the_commit_it_was_seeded_at(
    tmp_path: Path, provider: FakeSnapshotProvider, old_storage: bool
) -> None:
    config = checkpointing_config(tmp_path / "state")
    original = make_server(config)
    spec = SandboxSpec(image="task")
    task = await provider.create(spec)
    async with http(original) as client:
        await seed(client, episode_seed())
        await prepare(client, episode_seed(), task)
        state = (await original.export_session_states(["rs-1"], checkpoint_id="c1"))["rs-1"]
    snapshot = await provider.snapshot(task, name="checkpoint1")
    if old_storage:
        # V1 SWE saved the provider receipt alongside the logical session. Only the
        # Environment consumes it on upgrade; the Resources participant opens no box.
        state["sandboxes"] = {
            "task": {
                "version": 1,
                "provider_name": provider.name,
                "descriptor": {"sandbox_id": task.sandbox_id},
                "snapshot_id": snapshot,
                "snapshot_ready_ts": time.time(),
                "spec": {"image": "task"},
            }
        }
    write_participant_state(
        tmp_path / "ckpt",
        kind="resources",
        instance="swebench",
        checkpoint_id="c1",
        records=[{"episode_id": episode_seed().episode_id.model_dump(), "session_id": "rs-1", "state": state}],
    )
    await provider.close(task)
    # The agent committed its fix before the crash: HEAD moved in the sandbox, and so in every fork of it.
    provider._exec_results = lambda command: (
        SandboxExecResult(stdout="c0mm1773d\n", stderr=None, return_code=0)
        if command.strip() == "git rev-parse HEAD"
        else git_results(command)
    )
    restored = make_server(config)
    async with http(restored) as client:
        for operation, body in (
            ("restore", control("r1", checkpoint_dir=str(tmp_path / "ckpt"), episode_ids=[{"rollout_id": "r"}])),
            ("resume", control("r1")),
        ):
            reply = await client.post(f"/ng-control/v1/checkpoint/{operation}", json=body, headers=auth(config))
            assert reply.status_code == 200, reply.text
        assert provider.live() == []
        replacement = await provider.create_from_snapshot(snapshot, spec)
        await seed(client, episode_seed(attempt=1))
        await prepare(client, episode_seed(attempt=1), replacement, restored=True)
        verified = await client.post("/ng-rollout/r-a1/verify", json=VERIFY)

    assert provider.live() == [replacement.sandbox_id]
    await provider.close(replacement)
    assert verified.status_code == 200, verified.text
    assert verified.json()["model_patch"] == PATCH
    [(box, command)] = [
        (box, command)
        for box in provider.boxes.values()
        for command in box["commands"]
        if "git --no-pager diff" in command
    ]
    assert box["from_snapshot"] is not None, "the patch is captured in the fork"
    assert f"diff --cached {SEED_HEAD}" in command
    assert provider.created_from_image() == 1, "the replacement attempt's seed does not set the task up again"


def test_a_golden_patch_server_is_restart_only_and_needs_no_state_dir() -> None:
    server = make_server(
        {"checkpoint": {"enabled": True, "control_auth_token": "t"}},
        is_verifying_golden_patch=True,
    )
    # No state_dir is needed: the server never seeds an episode session, so it checkpoints nothing.
    server.setup_webserver()
    assert server.checkpoint_participant.mode == "restart_only"
