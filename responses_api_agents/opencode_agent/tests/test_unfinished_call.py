# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A model call the time limit cut off in an OpenCode 1 sandbox session (``exclude_unfinished_call_on_timeout``).

When the time limit stops OpenCode while it is still receiving a policy model call's response, the model server never
completed that call, so token capture has no record of it. With the option on, the reply leaves the call out and ends
with the last call whose response OpenCode received whole, so token capture can attribute the verified reply to a
captured call, and the run is verified as the timed-out run it is.
"""

import asyncio
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pydantic import BaseModel, ValidationError

from environment_servers.harbor.app import HarborEnvironmentServer
from environment_servers.single_agent_turn.app import (
    SingleAgentTurnEnvironmentServer,
    SingleAgentTurnEnvironmentServerConfig,
)
from nemo_gym.agents import (
    AgentOutcome,
    AgentOutcomePolicyConfig,
    OutcomeAction,
    agent_outcome_policy,
    reported_agent_outcome,
)
from nemo_gym.client import ServerClient
from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME, get_first_server_config_dict
from nemo_gym.core import AGENT_TIMEOUT, NeMoGymResponse
from nemo_gym.models.token_capture import (
    ParentResolutionStatus,
    TokenCaptureStore,
    TokenEntry,
    finalize_rollout_token_capture,
    stamp_lineage,
)
from nemo_gym.rollouts import RolloutCollectionConfig, RolloutCollectionHelper
from responses_api_agents.opencode_agent.app import OpenCodeAgentConfig
from responses_api_agents.opencode_agent.runtime import OPENCODE_V2_VERSION
from responses_api_agents.opencode_agent.tests.test_environment_routing import _resolved_config, _Response
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import (
    capture_observations,
    seed,
    setup,  # noqa: F401
)
from responses_api_agents.opencode_agent.tests.test_turn_limit import answered, root_invocation, run_session
from responses_api_agents.opencode_agent.unfinished_call import is_unfinished_call, unfinished_call_id


NO_TOKENS = {"input": 0, "output": 0, "reasoning": 0, "cache": {"read": 0, "write": 0}}
PROMPT = {"info": {"role": "user"}, "parts": [{"type": "text", "text": "task"}]}


def cut_off(index: int) -> dict:
    """The saved message of policy model call ``index`` as the time limit left it mid-response: the reasoning had
    ended and the model was writing a bash call's input. No finish reason, no error and no completion time."""
    return {
        "info": {"role": "assistant", "agent": "build", "time": {"created": 10 * index}, "tokens": NO_TOKENS},
        "parts": [
            {"type": "step-start"},
            {"type": "reasoning", "text": f"Step {index}", "time": {"start": 10 * index, "end": 10 * index + 1}},
            {
                "type": "tool",
                "callID": f"tool-{index}",
                "tool": "bash",
                "state": {"status": "pending", "input": {}, "raw": '{"command": "ec'},
            },
        ],
    }


def running_tools(index: int) -> dict:
    """The saved message of policy model call ``index`` whose response OpenCode received whole, as the time limit
    left it while the call's bash command ran: OpenCode records the finish reason once the call's tools return."""
    _, reasoning, tool, _ = answered(index)["parts"]
    return {
        "info": {"role": "assistant", "agent": "build", "time": {"created": 10 * index}, "tokens": NO_TOKENS},
        "parts": [
            {"type": "step-start"},
            {**reasoning, "time": {"start": 10 * index, "end": 10 * index + 1}},
            {**tool, "state": {"status": "running", "input": tool["state"]["input"], "time": {"start": 10 * index}}},
        ],
    }


def timed_out_run(last: dict | None = None) -> str:
    """The export of a run the time limit ended after two answered calls, in the middle of ``last`` when given."""
    messages = [PROMPT, answered(1), answered(2)]
    return json.dumps({"messages": messages + ([last] if last is not None else [])})


def gap_codes(record: dict) -> set[str]:
    return {gap["code"] for gap in record["gaps"]}


def tool_records(receipt: dict) -> dict[str, dict]:
    return {
        record.get("native_tool_call_id") or record["tool_call_id"]: record
        for record in receipt["agent_observations"]["records"]
        if record["kind"] == "tool_call"
    }


def run_timed_out(agent, sandbox, tmp_path, export: str, *, exclude: bool):
    """Run one session that the time limit ends with ``export`` saved; the reply's body and the close receipt."""
    agent.config.exclude_unfinished_call_on_timeout = exclude
    sandbox.events = export
    sandbox.result.update(return_code=None, timed_out=True)
    reply, receipt, _ = run_session(agent, sandbox, tmp_path)
    assert reply.status_code == 200, reply.text
    return reply.json(), receipt


def test_a_call_cut_off_mid_response_is_left_out_and_the_run_verified(setup, tmp_path):
    agent, sandbox = setup
    body, receipt = run_timed_out(agent, sandbox, tmp_path, timed_out_run(cut_off(3)), exclude=True)
    # A timed-out run, verified as it stands, reporting agent_timeout through ng_agent_outcome.
    assert body["status"] == "incomplete"
    assert "agent_stop_reason" not in body["metadata"]
    response = NeMoGymResponse.model_validate(body)
    assert reported_agent_outcome(response) == AgentOutcome(failure_kind=AGENT_TIMEOUT)
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY
    harbor = SimpleNamespace(config=SimpleNamespace(agent_outcome_policy=AgentOutcomePolicyConfig()))
    assert HarborEnvironmentServer._route_failed_response(harbor, response, handle=None) is None
    # The output ends with the second call's tool output: nothing of the cut-off call is left.
    assert [item["call_id"] for item in body["output"] if item["type"] == "function_call"] == ["tool-1", "tool-2"]
    assert (body["output"][-1]["type"], body["output"][-1]["call_id"]) == ("function_call_output", "tool-2")
    assert "Step 3" not in json.dumps(body["output"])
    # The usage is the two calls', with their cached and reasoning counts still measured.
    assert body["usage"]["total_tokens"] == 32
    assert body["usage"]["input_tokens_details"]["cached_tokens"] == 6
    assert body["usage"]["output_tokens_details"]["reasoning_tokens"] == 2
    assert "token_usage_detail_unavailable" not in gap_codes(receipt["agent_observations"])
    # The trajectory has a turn for each call OpenCode received whole, and no unreadable one.
    trajectory = receipt["trajectory"]
    assert [turn["source_message_id"] for turn in trajectory["turns"]] == ["message-1", "message-2"]
    assert "turns_unavailable" not in gap_codes(trajectory)
    assert set(tool_records(receipt)) == {"tool-1", "tool-2"}
    invocation = root_invocation(receipt)
    assert (invocation["status"], invocation["error_type"]) == ("incomplete", "timeout")


def test_by_default_a_call_cut_off_mid_response_stays_in_the_reply(setup, tmp_path):
    agent, sandbox = setup
    assert agent.config.exclude_unfinished_call_on_timeout is False
    body, receipt = run_timed_out(agent, sandbox, tmp_path, timed_out_run(cut_off(3)), exclude=False)
    assert body["status"] == "incomplete"
    assert "agent_stop_reason" not in body["metadata"]
    calls = [item["call_id"] for item in body["output"] if item["type"] == "function_call"]
    assert calls == ["tool-1", "tool-2", "tool-3"]
    assert (body["output"][-1]["call_id"], body["output"][-1]["status"]) == ("tool-3", "incomplete")
    # The cut-off call was stopped before OpenCode stored its usage, so response usage is unknown.
    assert body["usage"] is None
    assert "model_call_usage_unavailable" in gap_codes(receipt["agent_observations"])
    assert "token_usage_detail_unavailable" in gap_codes(receipt["agent_observations"])
    trajectory = receipt["trajectory"]
    assert [turn["source_message_id"] for turn in trajectory["turns"]] == ["message-1", "message-2", "message-3"]
    # The step the time limit cut is not reported as unreadable: the limit explains why it has no finish.
    assert "turns_unavailable" not in gap_codes(trajectory)
    assert tool_records(receipt)["tool-3"]["status"] == "incomplete"


@pytest.mark.parametrize("exclude", [False, True])
@pytest.mark.parametrize(
    ("last", "calls"),
    [
        # The time limit passed after the second call's tools returned, before another call started.
        (None, 2),
        # It passed while the third call's bash command ran, after the call's response had come in whole.
        (running_tools(3), 3),
    ],
)
def test_a_timeout_after_the_last_response_keeps_completed_calls(setup, tmp_path, exclude, last, calls):
    agent, sandbox = setup
    body, receipt = run_timed_out(agent, sandbox, tmp_path, timed_out_run(last), exclude=exclude)
    assert body["status"] == "incomplete"
    assert "agent_stop_reason" not in body["metadata"]
    assert reported_agent_outcome(NeMoGymResponse.model_validate(body)) == AgentOutcome(failure_kind=AGENT_TIMEOUT)
    expected = [f"tool-{index}" for index in range(1, calls + 1)]
    assert [item["call_id"] for item in body["output"] if item["type"] == "function_call"] == expected
    assert (body["output"][-1]["type"], body["output"][-1]["call_id"]) == ("function_call_output", expected[-1])
    if last is None:
        assert body["usage"]["total_tokens"] == 32
    else:
        # The third call was stopped while running tools before OpenCode stored its usage.
        assert body["usage"] is None
    trajectory = receipt["trajectory"]
    turns = [turn["source_message_id"] for turn in trajectory["turns"]]
    assert turns == [f"message-{index}" for index in range(1, calls + 1)]
    # A call still running its tools has no finish reason yet. The time limit cut that step, so its turn is not
    # reported as unreadable, with the exclusion or without it.
    assert "turns_unavailable" not in gap_codes(trajectory)
    assert set(tool_records(receipt)) == set(expected)
    invocation = root_invocation(receipt)
    assert (invocation["status"], invocation["error_type"]) == ("incomplete", "timeout")


def test_a_run_cut_off_in_its_first_call_is_verified_with_no_output(setup, tmp_path):
    """The run is classified from every message OpenCode saved: a timeout, not a run that made no model call."""
    agent, sandbox = setup
    export = json.dumps({"messages": [PROMPT, cut_off(1)]})
    body, receipt = run_timed_out(agent, sandbox, tmp_path, export, exclude=True)
    assert body["status"] == "incomplete"
    assert "agent_stop_reason" not in body["metadata"]
    assert reported_agent_outcome(NeMoGymResponse.model_validate(body)) == AgentOutcome(failure_kind=AGENT_TIMEOUT)
    assert body["output"] == []
    assert receipt["trajectory"]["turns"] == []
    assert root_invocation(receipt)["error_type"] == "timeout"


async def test_the_environment_server_verifies_a_cut_off_episode_once(setup, monkeypatch, tmp_path):
    """Through rollout collection and an environment server: one activation, one verification, whose reward is the
    episode's, and no mask."""
    agent, sandbox = setup
    sandbox.events = timed_out_run(cut_off(3))
    sandbox.result.update(return_code=None, timed_out=True)
    capture_observations(sandbox, tmp_path)
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    monkeypatch.setenv("NEMO_GYM_ALLOW_UNSUPPORTED_PAIRING", "1")
    config = _resolved_config()
    agent_name = "swebench_pro_opencode_agent"
    resources_name = "swebench_pro_opencode_resources_server"
    environment_name = config.environment_server_routes["swebench_pro:smoke"]
    agent.config = OpenCodeAgentConfig.model_validate(
        OmegaConf.to_container(get_first_server_config_dict(config, agent_name), resolve=True)
        | {"name": agent_name, "exclude_unfinished_call_on_timeout": True}
    )
    agent.server_client.global_config_dict = config
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = config
    client._resolve_base_url.side_effect = lambda name: f"http://{name}:8000"
    environment = SingleAgentTurnEnvironmentServer(
        config=SingleAgentTurnEnvironmentServerConfig.model_validate(
            OmegaConf.to_container(get_first_server_config_dict(config, environment_name), resolve=True)
            | {"name": environment_name}
        ),
        server_client=client,
    )
    paths, verified = [], []
    with (
        TestClient(agent.setup_webserver()) as agent_http,
        TestClient(environment.setup_webserver()) as environment_http,
    ):

        async def dispatch(*, server_name, url_path, json, cookies=None, headers=None, **_kwargs):
            body = json.model_dump(mode="json") if isinstance(json, BaseModel) else json
            paths.append(url_path)
            if server_name == environment_name:
                response = await asyncio.to_thread(environment_http.post, url_path, json=body)
                assert response.status_code == 200, response.text
                return _Response(response.json())
            if server_name == agent_name:
                agent_http.cookies.clear()
                agent_http.cookies.update(cookies or {})
                response = await asyncio.to_thread(agent_http.post, url_path, json=body, headers=headers)
                assert response.status_code == 200, response.text
                return _Response(response.json(), dict(response.cookies))
            assert server_name == resources_name
            if url_path == "/seed_session":
                return _Response(
                    {
                        "resources_session_id": body["resources_session_id"],
                        "sandbox_access": seed().sandbox_access.model_dump(mode="json"),
                    },
                    {"session": "resources-cookie"},
                )
            if url_path == "/verify":
                verified.append(body["response"])
                return _Response({**body, "reward": 0.5, "evaluation_completed": True, "mask_sample": False})
            assert url_path == "/close_session"
            return _Response({"resources_session_id": body["resources_session_id"]})

        client.post = AsyncMock(side_effect=dispatch)
        monkeypatch.setattr(RolloutCollectionHelper, "setup_server_client", lambda *args, **kwargs: client)
        materialized = {
            "task_id": {"taskset": "swebench_pro:smoke", "task_id": "case-1"},
            "task_input": {
                "responses_create_params": {"input": "Fix the code"},
                "task_data": {"instance_id": "case-1", "patch": "grader-only"},
            },
        }
        collection = RolloutCollectionConfig(
            input_jsonl_fpath="unused.jsonl",
            output_jsonl_fpath="unused-output.jsonl",
            environment_routing_mode=config.environment_routing_mode,
            environment_server_routes=dict(config.environment_server_routes),
            num_repeats=1,
        )
        rows = RolloutCollectionHelper._preprocess_raw_rows([(0, json.dumps(materialized), materialized)], collection)
        _, result = await next(RolloutCollectionHelper().run_examples(rows))
    assert result["failure"] is None, result
    assert result["result"]["reward"] == 0.5
    assert result["result"]["evaluation_completed"] is True
    assert result["result"]["mask_sample"] is False
    assert paths.count("/ng-rollout/0-0/v1/responses") == 1
    assert [reported_agent_outcome(NeMoGymResponse.model_validate(response)) for response in verified] == [
        AgentOutcome(failure_kind=AGENT_TIMEOUT)
    ]
    assert all("agent_stop_reason" not in response["metadata"] for response in verified)
    assert verified[0]["output"][-1]["call_id"] == "tool-2"


def captured(index: int, prompt: list[int], generation: list[int]) -> TokenEntry:
    """The record the model server wrote once it completed answered call ``index``: the bash call as served, and the
    call's tokens."""
    entry = TokenEntry(
        capture_key="0-0",
        model_call_id=f"c{index}",
        prompt_token_ids=prompt,
        generation_token_ids=generation,
        generation_log_probs=[-0.1] * len(generation),
        output_items=[
            {
                "type": "function_call",
                "call_id": f"tool-{index}",
                "name": "bash",
                "arguments": json.dumps({"command": f"echo {index}"}),
            }
        ],
        token_item_index=0,
    )
    parent = f"c{index - 1}" if index > 1 else None
    status = ParentResolutionStatus.RESOLVED if parent else ParentResolutionStatus.ROOT
    stamp_lineage(entry, parent, parent_resolution=status)
    return entry


async def finalize(directory: Path, reply: dict, *, mask_incomplete_when_attributed: bool) -> tuple[dict, dict]:
    """Capture what the model server saw of the cut-off run, then finalize the verified row as rollout collection
    does: the third call registered its capture and never committed it."""
    store = TokenCaptureStore(directory)
    for call in ("c1", "c2", "c3"):
        await store.begin_call("0-0", call)
    store.append(captured(1, [1, 2, 3], [10, 11]))
    store.append(captured(2, [1, 2, 3, 10, 11, 4, 5], [12, 13]))
    row = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.5, "response": reply}
    built = await finalize_rollout_token_capture(
        row, store, mask_incomplete_when_attributed=mask_incomplete_when_attributed
    )
    return row, built


@pytest.mark.parametrize(
    ("exclude", "mask_incomplete_when_attributed", "masked"),
    [
        # The reply ends with the second call, which capture holds whole: the row trains on the first two calls.
        (True, False, False),
        # The reply ends with the cut-off call, of which capture has no record: no captured call is attributed.
        (False, False, True),
        # The default masks any row with an uncommitted call, whatever the reply ends with.
        (True, True, True),
    ],
)
def test_token_capture_delivers_the_calls_the_reply_ends_with(
    setup, tmp_path, exclude, mask_incomplete_when_attributed, masked
):
    agent, sandbox = setup
    body, _ = run_timed_out(agent, sandbox, tmp_path, timed_out_run(cut_off(3)), exclude=exclude)
    capture = tmp_path / "capture"
    capture.mkdir()
    if masked:
        with pytest.warns(UserWarning, match="marked for masking"):
            row, built = asyncio.run(
                finalize(capture, body, mask_incomplete_when_attributed=mask_incomplete_when_attributed)
            )
        assert row["mask_sample"] is True
    else:
        row, built = asyncio.run(
            finalize(capture, body, mask_incomplete_when_attributed=mask_incomplete_when_attributed)
        )
        assert "mask_sample" not in row
        # The row's tokens are the two captured calls': the cut-off call has none.
        tokens = [token for item in row["response"]["output"] for token in item.get("generation_token_ids") or []]
        assert tokens == [10, 11, 12, 13]
    assert row["reward"] == 0.5
    assert built["metrics"]["capture_incomplete"] is True
    attribution = built["metrics"]["terminal_attribution"]
    assert (attribution["call_id"], attribution["chain"] == "delivered") == (
        ("c2", True) if exclude else (None, False)
    )


def test_the_option_needs_opencode_1(setup):
    agent, _ = setup
    settings = agent.config.model_dump() | {"exclude_unfinished_call_on_timeout": True}
    with pytest.raises(ValidationError, match="exclude_unfinished_call_on_timeout applies only to OpenCode 1"):
        OpenCodeAgentConfig(**(settings | {"opencode_version": OPENCODE_V2_VERSION}))
    assert OpenCodeAgentConfig(**settings).exclude_unfinished_call_on_timeout is True


CALL = {"role": "assistant", "agent": "build", "time": {"created": 1}}
ENDED = {"start": 1, "end": 2}
REASONING = {"type": "reasoning", "text": "Look", "time": ENDED}


@pytest.mark.parametrize(
    ("message", "unfinished"),
    [
        # Still receiving the response: nothing of it yet, text or reasoning not ended, or a tool's input unwritten.
        ({"info": CALL, "parts": []}, True),
        ({"info": CALL, "parts": [{"type": "step-start"}]}, True),
        ({"info": CALL, "parts": [REASONING, {"type": "text", "text": "Fi", "time": {"start": 2}}]}, True),
        ({"info": CALL, "parts": [{"type": "reasoning", "text": "Lo", "time": {"start": 1}}]}, True),
        ({"info": CALL, "parts": cut_off(1)["parts"]}, True),
        # The response came in whole: its tools were running, or the call was about to record its finish.
        ({"info": CALL, "parts": running_tools(1)["parts"]}, False),
        ({"info": CALL, "parts": [REASONING, {"type": "text", "text": "Fixed", "time": ENDED}]}, False),
        # The call ended.
        ({"info": CALL | {"finish": "tool-calls"}, "parts": []}, False),
        ({"info": CALL | {"error": {"name": "APIError"}}, "parts": []}, False),
        ({"info": CALL | {"time": {"created": 1, "completed": 2}}, "parts": []}, False),
        # Neither a compaction summary nor a user message is a policy call.
        ({"info": CALL | {"summary": True}, "parts": []}, False),
        ({"info": CALL | {"agent": "compaction"}, "parts": []}, False),
        ({"info": {"role": "user"}, "parts": []}, False),
    ],
)
def test_an_unfinished_call_is_one_whose_response_was_still_coming_in(message, unfinished):
    assert is_unfinished_call(message) is unfinished


def _save(connection: sqlite3.Connection, message_id: str, session_id: str, message: dict, created: int) -> None:
    connection.execute(
        "insert into message values (?, ?, ?, ?)", (message_id, session_id, json.dumps(message["info"]), created)
    )
    for index, part in enumerate(message["parts"]):
        connection.execute(
            "insert into part values (?, ?, ?, ?, ?)",
            (f"{message_id}-{index}", message_id, session_id, json.dumps(part), index),
        )


def test_unfinished_call_id_names_the_main_sessions_last_message_only_when_unfinished(tmp_path):
    database = tmp_path / "opencode.db"
    with sqlite3.connect(database) as connection:
        connection.executescript("""
            create table session(id text, parent_id text, time_created integer);
            create table message(id text, session_id text, data text, time_created integer);
            create table part(id text, message_id text, session_id text, data text, time_created integer);
            insert into session values ('root', null, 0), ('child', 'root', 1);
        """)
        _save(connection, "answered", "root", answered(1), 1)
        _save(connection, "cut", "root", cut_off(2), 2)
    assert unfinished_call_id(database) == "cut"
    with sqlite3.connect(database) as connection:
        # A subagent's later message is not the main session's last.
        _save(connection, "child-call", "child", answered(3), 3)
    assert unfinished_call_id(database) == "cut"
    with sqlite3.connect(database) as connection:
        # Once the bash call's input is whole and the tool runs, the response has come in whole.
        running = running_tools(2)["parts"][2]
        connection.execute("update part set data = ? where id = 'cut-2'", (json.dumps(running),))
    assert unfinished_call_id(database) is None
    with sqlite3.connect(database) as connection:
        # Saved data that is not a message reads as no call at all.
        connection.execute("insert into message values ('unreadable', 'root', 'not json', 4)")
    assert unfinished_call_id(database) is None
