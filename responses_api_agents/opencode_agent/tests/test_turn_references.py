# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from nemo_gym.models.token_capture import FileLineageStore
from nemo_gym.trajectory import TrajectoryRecord
from responses_api_agents.opencode_agent.app import _parse_opencode_session
from responses_api_agents.opencode_agent.sandbox import OpenCodeSandboxSession
from responses_api_agents.opencode_agent.tests.test_app import _session_db
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import seed, setup  # noqa: F401
from tests.helpers.single_agent_turn import _graded_trajectory
from tests.unit_tests.agents.utils.test_terminal_response import POLICY, Response, commit


@pytest.mark.parametrize("wrong_owner", [False, True])
@pytest.mark.parametrize("markers", [False, True])
async def test_existing_opencode_turns_reach_sat_without_compaction_helper(
    setup, tmp_path, monkeypatch, wrong_owner, markers
):
    agent, _ = setup
    agent.config.return_session_trajectory = False

    def reply(text, **extra):
        return (
            {"role": "assistant", "finish": "stop", **extra},
            [
                {"type": "step-start"},
                {"type": "text", "text": text},
                {"type": "step-finish"},
            ],
        )

    before = reply("before")
    if not markers:
        before = (before[0], [{"type": "text", "text": "before"}])
    database = _session_db(
        tmp_path,
        [
            ("user", [{"type": "text", "text": "task"}]),
            before,
            ("user", [{"type": "compaction", "auto": True}]),
            reply("summary", summary=True, parentID="m2"),
            reply("after"),
        ],
    )
    trajectory = TrajectoryRecord(task_id="task", rollout_id="rollout-1")
    observations = _parse_opencode_session(database, "root", trajectory, model_ref=POLICY)
    ledger = FileLineageStore(tmp_path / "ledger")
    for name, label in [("before", "m1"), ("helper", "m3"), ("after", "m4")]:
        await commit(
            ledger,
            mode="fingerprint",
            kind="assistant",
            call_id=name,
            response_id=f"reply-{name}",
            assistant_id=label,
            session_id="foreign" if wrong_owner and name == "after" else "root",
        )
    monkeypatch.setenv("NEMO_GYM_TOKEN_CAPTURE_CONTROL_TOKEN", "test")
    agent.server_client.global_config_dict = {
        "token_id_capture": {
            "enabled": True,
            "all_agents": True,
            "external_staging": True,
            "rebuild_response": False,
        }
    }
    agent.server_client.request = AsyncMock(return_value=Response(await ledger.manifest("rollout-1")))
    seeded = seed().model_copy(
        update={"episode_id": seed().episode_id.model_copy(update={"rollout_id": "rollout-1", "attempt": 0})}
    )
    state = OpenCodeSandboxSession(
        request=seeded, session=SimpleNamespace(), runtime=None, trajectory=trajectory, observations=observations
    )
    state.close = AsyncMock()
    receipt = await agent._close_agent_session_state(state)
    assert not agent.config.return_session_trajectory
    graded = await _graded_trajectory(receipt.trajectory)
    turns = graded["ng_trajectory"]["turns"]
    refs = [turn["model_calls"][0]["model_call_id"] for turn in turns if turn["model_calls"]]
    assert refs == (["before"] if wrong_owner else ["before", "after"])
    assert len(turns) == 2
    assert "helper" not in refs
