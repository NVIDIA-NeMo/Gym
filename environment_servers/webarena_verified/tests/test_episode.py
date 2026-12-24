# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from environment_servers.webarena_verified import app
from environment_servers.webarena_verified.protocol import CATALOG_SHA256, GRADER_VERSION, TASKSET
from nemo_gym.client.server_client import ServerClient
from nemo_gym.core import EpisodeId
from nemo_gym.server_runtime import CleanupContext


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "check_runtime", lambda config: None)
    client = ServerClient(
        head_server_config={"host": "localhost", "port": 1},
        global_config_dict=OmegaConf.create(
            {
                "policy_model": {
                    "responses_api_models": {"vllm_model": {"entrypoint": "app.py", "host": "localhost", "port": 8000}}
                }
            }
        ),
    )
    server = app.WebArenaVerifiedEnvironmentServer(
        server_client=client,
        config=app.Config(
            name="env",
            host="localhost",
            port=1,
            entrypoint="app.py",
            queue_timeout_seconds=2,
            cleanup_timeout_seconds=5,
            agent_server={"type": "responses_api_agents", "name": "agent"},
            model_server={"type": "responses_api_models", "name": "policy_model"},
            evidence_dir=tmp_path / "evidence",
            actor_dir=tmp_path,
            site_config=tmp_path / "sites.json",
            grader=Path("webarena-verified"),
            browser_python=Path(sys.executable),
            harness_root=tmp_path / "harness",
        ),
    )
    with TestClient(server.setup_webserver()) as http:
        yield http


@pytest.mark.parametrize("site,runner", [("reddit", "reddit"), ("gitlab", "gitlab"), ("shopping_admin", "magento")])
@pytest.mark.parametrize(
    "outcome", ["solved", "wrong_action", "reset_failed", "model_exception", "grader_error", "outside_subset"]
)
def test_episode_http_contract(endpoint, tmp_path, monkeypatch, site, runner, outcome):
    calls = []
    task_id = 42
    request = {
        "episode_id": {"rollout_id": "trial", "attempt": 1},
        "task": {"task_id": {"taskset": TASKSET, "task_id": str(task_id)}, "task_input": {"site": site}},
    }
    attempt = tmp_path / "evidence" / "trial-a1"
    folder = attempt / str(task_id)

    async def external(command, log, cleanup, **kwargs):
        calls.append(log.stem)
        if log.stem == "input":
            assert command[command.index("--sites") + 1] == site
            assert "--task-ids" not in command
            assert ("--task-type" in command) == (site == "shopping_admin")
            rows = [{"task_id": task_id, "sites": [site], "start_urls": ["http://fixture/"]}]
            rows += [{"task_id": 43, "sites": [site], "start_urls": ["http://fixture/other"]}]
            command[command.index("--output") + 1].write_text(
                json.dumps(rows[1:] if outcome == "outside_subset" else rows)
            )
        elif log.stem == "browser":
            assert command[1].name == f"run_webarena_{runner}.py"
            assert command[-3:] == ["--whole-page", "--full-forms", "--setup-v3"]
            assert command[command.index("--endpoint") + 1] == "http://localhost:8000/ng-rollout/trial-a1/v1"
            assert [row["task_id"] for row in json.loads(command[2].read_text())] == [task_id]
            if outcome == "reset_failed":
                raise RuntimeError("subprocess exit")
            folder.mkdir()
            stop = {"wrong_action": "invalid_action", "model_exception": "exception"}.get(outcome, "terminated")
            (folder / "episode.json").write_text(json.dumps({"stop_reason": stop}))
            (folder / "network.har").write_text('{"log":{"entries":[{}]}}')
            if stop == "terminated":
                (folder / "agent_response.json").write_text('{"status":"SUCCESS"}')
        else:
            assert command[1] == "eval-tasks" and command[-2:] == ["--task-ids", "42"]
            (folder / "eval_result.json").write_text(
                json.dumps(
                    {
                        "task_id": task_id,
                        "sites": [site],
                        "score": 1 if outcome == "solved" else 0,
                        "status": "success" if outcome == "solved" else "error",
                        "webarena_verified_version": GRADER_VERSION,
                        "webarena_verified_data_checksum": CATALOG_SHA256,
                    }
                )
            )

    monkeypatch.setattr(app, "execute", external)
    response = endpoint.post("/run", json=request)
    assert response.status_code == 200
    wire = response.json()
    if outcome in {"solved", "wrong_action"}:
        assert wire["failure"] is None
        assert wire["result"]["reward"] == (1.0 if outcome == "solved" else 0.0)
    else:
        assert wire["result"] is None
        stage = {
            "outside_subset": "seed",
            "reset_failed": "agent",
            "model_exception": "agent",
            "grader_error": "verification",
        }
        assert wire["failure"]["stage"] == stage[outcome]
        assert wire["failure"]["terminal"] is True
    assert ("browser" in calls) == (outcome != "outside_subset")
    assert ("grader" in calls) == (outcome in {"solved", "grader_error"})
    previous = calls.copy()
    assert endpoint.post("/run", json=request).json()["failure"]["stage"] == "seed"
    assert calls == previous


@pytest.mark.asyncio
async def test_cancellation_reaps_runner(tmp_path):
    pidfile = tmp_path / "pid"
    program = "import os,sys,time; open(sys.argv[1],'w').write(str(os.getpid())); time.sleep(60)"
    cleanup = CleanupContext(episode_id=EpisodeId(rollout_id="cleanup"), cleanup_timeout_seconds=5)
    task = asyncio.create_task(
        app.execute([sys.executable, "-c", program, pidfile], tmp_path / "process.log", cleanup)
    )
    try:
        async with asyncio.timeout(5):
            while not pidfile.is_file() or not pidfile.read_text():
                await asyncio.sleep(0.01)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    with pytest.raises(ProcessLookupError):
        os.kill(int(pidfile.read_text()), 0)


@pytest.mark.parametrize(
    "revision,changes,version",
    [
        ("other", "", app.GRADER_VERSION),
        ("a" * 40, " M eval/run_webarena_reddit.py", app.GRADER_VERSION),
        ("a" * 40, "", "1.0.0"),
    ],
)
def test_runtime_rejects_protocol_drift(revision, changes, version, tmp_path, monkeypatch):
    from types import SimpleNamespace

    replies = iter([revision, changes, f"webarena-verified {version}"])
    monkeypatch.setattr(app.subprocess, "check_output", lambda *args, **kwargs: next(replies))
    with pytest.raises(ValueError):
        app.check_runtime(
            SimpleNamespace(harness_root=tmp_path, harness_revision="a" * 40, grader="webarena-verified")
        )
