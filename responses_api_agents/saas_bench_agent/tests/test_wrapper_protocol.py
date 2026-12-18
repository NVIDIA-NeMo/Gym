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
"""Model stops are graded on live state; runtime failures never become fake zeros."""

import importlib
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APIConnectionError, APIStatusError

from responses_api_agents.saas_bench_agent.v11_runtime import RELEASE


@pytest.fixture
def wrapper(monkeypatch):
    for name in list(sys.modules):
        if name == "saas_bench" or name.startswith("saas_bench."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(RELEASE))
    return importlib.import_module("saas_bench.wrapper")


def actor_result(status="incomplete", origin="model", termination="invalid_output"):
    return {
        "status": status,
        "failure_origin": origin,
        "termination": termination,
        "harness_version": "wrapper-2.0.0",
        "mask_sample": False,
        "trajectory": [{"step": 1}],
    }


@pytest.mark.parametrize("score", [0.0, 0.25, 1.0])
def test_live_grader_runs_before_cleanup_for_model_stop(wrapper, monkeypatch, tmp_path, score):
    run = importlib.import_module("saas_bench.wrapper.native_run")
    actor = importlib.import_module("saas_bench.wrapper.actor")
    events = []

    class Slot:
        def __init__(self, *args):
            pass

        def start_apps(self, *args, **kwargs):
            events.append("prepare")

        def get_port_map(self, *args):
            return {"fixture": 30001}

        def stop_apps(self, *args):
            events.append("cleanup")

    monkeypatch.setenv("SAAS_BENCH_HARNESS", "wrapper")
    monkeypatch.setattr(run, "SlotManager", Slot)
    monkeypatch.setattr(run, "build_prompt", lambda *a, **k: ("prompt", None, []))
    monkeypatch.setattr(actor, "run_task", AsyncMock(return_value=actor_result()))

    def verify(*args, **kwargs):
        events.append("grade")
        return {"status": "PASS" if score == 1 else "FAIL", "score": score, "checks": []}

    monkeypatch.setattr(run, "run_verify", verify)
    result = run._run_one(
        {"task_id": "fixture", "meta": {"meta_data": {"sites": ["fixture"]}}, "verify_py_path": "verify.py"},
        0,
        {"fixture": {}},
        "policy",
        str(tmp_path),
        400,
        "localhost",
        True,
    )
    assert events == ["prepare", "grade", "cleanup"]
    assert result["verify_score"] == score
    verify_result = json.loads((tmp_path / "fixture_r0_verify.json").read_text())
    assert importlib.import_module("saas_bench.wrapper.core").scoreable(actor_result(), verify_result)


@pytest.mark.parametrize(
    "status,origin,termination",
    [
        ("error", "evaluation", "runtime_error"),
        ("incomplete", "model", "unrecognized"),
        ("error", "model", "invalid_output"),
    ],
)
def test_unknown_or_infrastructure_endings_are_not_scoreable(wrapper, status, origin, termination):
    core = importlib.import_module("saas_bench.wrapper.core")
    assert not core.scoreable(actor_result(status, origin, termination), {"status": "FAIL", "score": 0.0})


def test_unavailable_verifier_masks_even_a_gradeable_model_stop(wrapper):
    core = importlib.import_module("saas_bench.wrapper.core")
    assert not core.scoreable(actor_result(), {"status": "ERROR", "score": 0.0, "error": "database unavailable"})


@pytest.mark.parametrize(
    "code,origin",
    [(400, "model"), (413, "model"), (422, "model"), (401, "evaluation"), (429, "evaluation"), (503, "evaluation")],
)
def test_typed_provider_failures_are_distinct(wrapper, code, origin):
    outcomes = importlib.import_module("saas_bench.wrapper.outcomes")
    response = httpx.Response(code, request=httpx.Request("POST", "http://provider.invalid/v1"))
    error = APIStatusError("synthetic error", response=response, body=None)
    assert outcomes.call_failure(error, None)["origin"] == origin
    wrapped = RuntimeError("SDK wrapper")
    wrapped.__cause__ = error
    assert outcomes.call_failure(wrapped, None)["origin"] == origin
    assert outcomes.call_failure(APIConnectionError(request=response.request), None)["origin"] == "evaluation"


def test_training_model_stop_reaches_pending_judge_with_witnesses(wrapper, monkeypatch, tmp_path):
    worker = importlib.import_module("saas_bench.wrapper.training_worker")
    environment = importlib.import_module("saas_bench.grpo_environment")
    opcore = importlib.import_module("saas_bench.opencode.core")
    access = importlib.import_module("saas_bench.opencode.smoke_access_setup")
    cache = importlib.import_module("saas_bench.opencode.smoke_runtime_support")
    slots = importlib.import_module("saas_bench.opencode.worker")
    loader = importlib.import_module("saas_bench.loader")
    slot_module = importlib.import_module("saas_bench.slot")
    actor = importlib.import_module("saas_bench.wrapper.actor")
    root = tmp_path / "source"
    (root / "saas_bench").mkdir(parents=True)
    (root / "saas_bench/apps.yaml").write_text("apps: {fixture: {}}")
    output = tmp_path / "episode"
    task = {
        "task_id": "fixture",
        "source_sha256": "source",
        "input_paths": [],
        "meta": {"meta_data": {"sites": ["fixture"]}},
    }
    events = []

    class Slot:
        def __init__(self, *args):
            pass

        def start_apps(self, *args, **kwargs):
            events.append("prepare")

        def get_port_map(self, *args):
            return {"fixture": 30001}

        def stop_apps(self, *args):
            events.append("cleanup")

    async def run_actor(*args, **kwargs):
        folder = output / "browser/wrapper/fixture_r0"
        folder.mkdir(parents=True)
        (folder / "inner_served_responses.jsonl").write_text(json.dumps({"response_id": "served-1"}) + "\n")
        return {**actor_result(), "agent_output": "", "task_id": "fixture"}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(environment, "bind_environment", lambda config: {})
    monkeypatch.setattr(opcore, "inventory", lambda *a, **k: {"fixture": task})
    monkeypatch.setattr(cache, "configure_cache", lambda *a: None)
    monkeypatch.setattr(access, "install", lambda *a: None)
    monkeypatch.setattr(slots, "claim_slot", lambda *a: nullcontext(0))
    monkeypatch.setattr(loader, "build_prompt", lambda *a, **k: ("prompt", None, []))
    monkeypatch.setattr(slot_module, "SlotManager", Slot)
    monkeypatch.setattr(actor, "run_task", run_actor)
    monkeypatch.delenv("SAAS_NRT_ENROOT", raising=False)
    config = dict(
        source_root=str(root),
        output=str(output),
        task_id="fixture",
        harness="wrapper",
        training_reward_mode="llm_judge",
        cache_root=str(tmp_path / "cache"),
        tasks_dir="tasks",
        source_sha256="source",
        slot_lock_root=str(tmp_path / "slots"),
        slot_capacity=1,
        hostname="localhost",
        endpoint="http://policy.invalid",
        model="policy",
        command="opencode",
        agent_timeout=100,
        context_tokens=65536,
        output_tokens=4096,
        model_call_timeout_ms=1000,
        browser_executable="chrome",
        max_steps=400,
    )
    result = worker.execute(config)
    assert result["status"] == "completed" and result["training_judge_pending"]
    assert result["mask_sample"] is True  # A measured judgment is still required.
    assert result["actor_status"] == "incomplete" and result["inner_model_witnesses"][0]["response_id"] == "served-1"
    assert events == ["prepare", "cleanup"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,origin,returncode,admitted",
    [("incomplete", "model", 0, True), ("error", "evaluation", 0, False), ("completed", "model", 1, False)],
)
async def test_mcp_delegation_finishes_once_for_model_endings(
    wrapper, monkeypatch, tmp_path, status, origin, returncode, admitted
):
    server = importlib.import_module("saas_bench.wrapper.server")
    episode_path = tmp_path / "episode.json"
    episode_path.write_text(json.dumps({"native_arguments": {"task": {"task_id": "fixture"}}, "actor_timeout": 10}))
    launches = []

    async def launch(*args, **kwargs):
        launches.append(args)
        (tmp_path / "inner_result.json").write_text(json.dumps({"task_id": "fixture", **actor_result(status, origin)}))
        return SimpleNamespace(returncode=returncode, wait=AsyncMock(return_value=returncode))

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", launch)
    episode = server.Episode(episode_path)
    first = await episode.run()
    second = await episode.run()
    assert (first["status"] == "completed") is admitted
    assert first == second and len(launches) == 1


def test_empty_successful_completion_is_model_output_but_missing_response_is_not(wrapper):
    outcomes = importlib.import_module("saas_bench.wrapper.outcomes")
    error = RuntimeError("SDK rejected an empty completion")
    assert outcomes.call_failure(
        error, None, response_state={"finish_reason": "stop", "has_completion_text": False}
    ) == {"origin": "model", "termination": "invalid_output"}
    assert outcomes.call_failure(error, None, response_state={})["origin"] == "evaluation"


@pytest.mark.parametrize("ending", ["actor_error", "verifier_error", "task_failure"])
def test_evaluation_worker_keeps_actor_failures_retryable(wrapper, monkeypatch, tmp_path, ending):
    from unittest.mock import MagicMock

    from nemo_gym.client import ServerClient
    from resources_servers.saas_bench.app import SaasResources, SaasResourcesConfig
    from resources_servers.saas_bench.tests.test_app import request

    worker = importlib.import_module("saas_bench.wrapper.worker")
    opcore = importlib.import_module("saas_bench.opencode.core")
    slots = importlib.import_module("saas_bench.opencode.worker")
    run = importlib.import_module("saas_bench.wrapper.native_run")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SAAS_WRAPPER_PROFILE_PATH", raising=False)
    monkeypatch.setenv("SAAS_WRAPPER_ACTOR_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("SAAS_WRAPPER_ACTOR_API_KEY", "fixture-only")
    monkeypatch.setenv("SAAS_NRT_ENROOT", "0")
    task = {"task_id": "fixture", "source_sha256": "source"}
    monkeypatch.setattr(opcore, "inventory", lambda *args: {"fixture": task})
    monkeypatch.setattr(slots, "claim_slot", lambda *args: nullcontext(0))
    monkeypatch.setattr(run, "_load_apps_config", lambda *args: {})
    actor = actor_result() if ending != "actor_error" else actor_result("error", "evaluation", "runtime_error")
    verify = (
        {"status": "FAIL", "score": 0.25}
        if ending == "task_failure"
        else {
            "status": "ERROR",
            "score": 0.0,
            "error": "Wrapper actor did not complete" if ending == "actor_error" else "database unavailable",
        }
    )

    def run_episode(*args, **kwargs):
        path = tmp_path / "episode/native/fixture_r0_verify.json"
        path.write_text(json.dumps(verify))
        return actor

    monkeypatch.setattr(run, "_run_one", run_episode)
    result = worker.execute(
        {
            "output": str(tmp_path / "episode"),
            "source_root": str(tmp_path),
            "task_id": "fixture",
            "source_sha256": "source",
            "model": "policy",
            "max_steps": 10,
            "agent_timeout": 3600,
            "endpoint": "http://127.0.0.1:1/v1",
            "slot_capacity": 1,
        }
    )
    server = SaasResources(
        config=SaasResourcesConfig(
            host="127.0.0.1",
            port=1234,
            name="saas",
            entrypoint="app.py",
            domain="agent",
            verified=False,
            description="Fixture",
            model_name="policy",
            output_root=str(tmp_path),
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    response = server._response(request(result), result)
    if ending == "actor_error":
        assert result["verifier_diagnostics"] == {}
        assert response.failure_kind == "agent_run_error"
        assert response.failure_outcome_action == "retry"
    elif ending == "verifier_error":
        assert response.failure_kind == "verifier_error"
        assert response.failure_outcome_action == "fail"
        assert response.mask_sample
    else:
        assert not response.mask_sample and response.reward == 0.25
