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
"""A sandboxed episode resumed mid-episode (new relay, new worker) continues the exact token chain."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.models.token_capture import FRAGMENT_ROOT_HEADER
from responses_api_agents.nooa_agent.config import NOOASandboxConfig
from responses_api_agents.nooa_agent.local_sandbox_runner import SandboxedNOOARunner
from responses_api_agents.nooa_agent.runner import NOOARunRequest
from responses_api_agents.nooa_agent.tests.test_local_sandbox_runner import FAKE_WORKER, all_windows, sandboxed_agent
from responses_api_agents.nooa_agent.tests.test_strict_chain import FakeWindows
from responses_api_agents.nooa_agent.tests.test_token_capture_chain import (
    CAPTURE_PATH,
    ROLLOUT,
    FakeEngine,
    _check_chain,
    _gate,
    _Response,
)


async def run_segments(
    tmp_path: Path, monkeypatch, *, keep_state: bool
) -> tuple[FakeEngine, dict, list[dict], list[Any], list]:
    """Segment 1: 3 calls, then the worker exits. Segment 2: a new relay and worker, 2 calls."""
    engine = FakeEngine(turns=50)
    app, ledger = _gate(tmp_path, engine)
    workspace = tmp_path / "runs" / "episodes" / "e1"
    for name in ("code", "submission", "logs", "task/tmp"):
        (workspace / name).mkdir(parents=True)
    seed = {"workspace": str(workspace), "runs_root": str(tmp_path / "runs")}
    trusted = tmp_path / "registry" / "relay"
    trusted.mkdir(parents=True)
    monkeypatch.setattr(SandboxedNOOARunner, "command", lambda self, seed: [sys.executable, str(FAKE_WORKER)])
    sent: list[dict] = []
    results = []
    windows = [FakeWindows(), FakeWindows()]  # RL mode: the strict chain is on
    with TestClient(app) as client:

        async def post(*, server_name: str, url_path: str, json: Any, cookies=None, headers=None, **_: Any):
            body = json.model_dump(mode="json", exclude_unset=True)
            sent.append({"body": body, "headers": dict(headers or {})})
            response = await asyncio.to_thread(client.post, url_path, json=body, headers=headers or {})
            sent[-1]["response_id"] = response.json().get("id")
            return _Response(response.status_code, response.content)

        server_client = MagicMock()
        server_client.post = post
        plans = [{"calls": [{}, {}, {}], "result": False}, {"calls": [{}, {}], "resume": True}]
        for segment, plan in enumerate(plans):
            sandbox = NOOASandboxConfig(
                python=sys.executable,
                isolate=False,
                preflight=False,
                socket_dir=str(tmp_path / "sock"),
                stop_grace_secs=1,
                extra_env={"FAKE_PLAN": json.dumps(plan)},
            )
            runner = SandboxedNOOARunner(
                sandbox=sandbox, server_client=server_client, model_server_name="policy_model", max_policy_calls=4
            )
            path = trusted / f"e1-{segment if not keep_state else 0}.json"
            results.append(
                await runner.run(
                    NOOARunRequest(
                        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="task"),
                        model_url_path=CAPTURE_PATH,
                        rollout_id=ROLLOUT,
                        seed=seed,
                        resume_state_path=str(path),
                        windows=windows[segment],
                    )
                )
            )
    manifest = await ledger.manifest(ROLLOUT)
    await ledger.close()
    return engine, manifest, sent, results, windows


@pytest.mark.asyncio
async def test_resumed_episode_extends_the_saved_chain_exactly(tmp_path, monkeypatch) -> None:
    engine, manifest, sent, (first, second), windows = await run_segments(tmp_path, monkeypatch, keep_state=True)

    assert first.termination_reason == "worker_exited"
    # The policy budget (4) carries over: the resumed worker's 2nd call is the 5th.
    assert second.termination_reason == "policy_budget_exceeded"
    assert len(sent) == 4
    records = manifest["records"]
    assert not manifest["failures"] and len(records) == 4
    assert records[0]["parent_call_id"] is None
    for previous, record in zip(records, records[1:]):
        assert record["parent_call_id"] == previous["model_call_id"]  # across the resume too
    _check_chain(engine, records)  # token_in rows whose prompts start with the parent's exact tokens
    # Each request starts with the previous request plus its exact reply (the resumed one too).
    for previous, current in zip(sent, sent[1:]):
        assert previous["body"]["input"] == current["body"]["input"][: len(previous["body"]["input"])]
    assert all(FRAGMENT_ROOT_HEADER not in entry["headers"] for entry in sent)
    assert not [gap for gap in second.episode.observations.gaps if gap.code == "relay_assistant_turn_unmatched"]
    # The strict chain carries over: call 3 (open when segment 1 ended) is committed when the
    # resumed worker continues it, and no call is off the chain.
    served = [entry["response_id"] for entry in sent]
    assert windows[0].recorded == served[:2]  # call 3 was still open when segment 1 ended
    assert windows[1].close() == served[2:] and len(served) == 4
    assert not [gap for gap in second.episode.observations.gaps if gap.code == "relay_call_offchain"]
    # The state lives in the trusted dir, outside the workspace.
    assert (tmp_path / "registry" / "relay" / "e1-0.json").is_file()


@pytest.mark.asyncio
async def test_without_saved_state_the_resumed_call_is_not_linked(tmp_path, monkeypatch) -> None:
    # Control: a fresh relay cannot replay the old replies, so the chain breaks at the resume.
    _engine, manifest, sent, (_first, second), _windows = await run_segments(tmp_path, monkeypatch, keep_state=False)
    linked = {record["parent_call_id"] for record in manifest["records"]}
    assert len(sent) == 5 and sent[3]["body"]["input"][: len(sent[2]["body"]["input"])] != sent[2]["body"]["input"]
    assert manifest["failures"] or len(linked - {None}) < len(manifest["records"]) - 1
    assert any(gap.code == "relay_assistant_turn_unmatched" for gap in second.episode.observations.gaps)


@pytest.mark.asyncio
async def test_window_episode_keeps_relay_state_in_the_registry_dir(tmp_path, monkeypatch) -> None:
    registry = tmp_path / "registry"
    agent, kaggle, _requests = sandboxed_agent(
        tmp_path, monkeypatch, {"calls": [{"write": "a"}]}, episode_registry_dir=str(registry)
    )
    await all_windows(agent, episode_id="ep/1")
    state = json.loads((registry / "relay" / "ep%2F1.json").read_text())
    assert state["used"] == 1 and len(state["replies"]) == 1
    assert not any(kaggle.workspace.rglob("*relay*"))  # nothing of it in the agent's workspace
