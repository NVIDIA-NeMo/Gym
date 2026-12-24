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

import asyncio
import importlib
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from nemo_gym.client import ServerClient
from nemo_gym.config import GlobalConfigDictParser, ModelServerRef, ResourcesServerRef
from nemo_gym.core import (
    ModelCallSampling,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseOutputMessage,
    encode_model_sampling,
    model_sampling_context,
)
from nemo_gym.models.token_capture import ParentResolutionStatus, TokenEntry, resolve_terminal, stamp_lineage
from nemo_gym.models.token_capture.consumer import _assemble
from nemo_gym.models.token_capture.delivery import MASK_SAMPLE_KEY
from nemo_gym.trajectory import (
    AgentInvocation,
    AgentObservationBundle,
    ContextCompactionObservation,
    ToolCallObservation,
    TrajectoryRecord,
)
from responses_api_agents.opencode_agent.app import (
    OpenCodeAgent,
    OpenCodeAgentConfig,
    OpenCodeAgentRunRequest,
    OpenCodeAgentVerifyResponse,
    _extract_instruction,
    _parse_opencode_session,
    parse_opencode_session,
)
from responses_api_agents.opencode_agent.artifacts import parse_opencode_export
from responses_api_agents.opencode_agent.legacy_app import OpenCodeLegacyAgent
from responses_api_agents.opencode_agent.observability import split_gym_reasoning
from responses_api_agents.opencode_agent.runtime import OBSERVABILITY_PATCH


def _config(**kwargs) -> OpenCodeAgentConfig:
    return OpenCodeAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        resources_server=ResourcesServerRef(type="resources_servers", name=""),
        **kwargs,
    )


def _invocations(bundle: AgentObservationBundle) -> list[AgentInvocation]:
    return [record for record in bundle.records if isinstance(record, AgentInvocation)]


def _tool_calls(bundle: AgentObservationBundle) -> list[ToolCallObservation]:
    return [record for record in bundle.records if isinstance(record, ToolCallObservation)]


def _compactions(bundle: AgentObservationBundle) -> list[ContextCompactionObservation]:
    return [record for record in bundle.records if isinstance(record, ContextCompactionObservation)]


def _make_agent(**kwargs) -> OpenCodeAgent:
    agent = OpenCodeAgent(config=_config(**kwargs), server_client=MagicMock(spec=ServerClient))
    agent._ensure_local_runtime = AsyncMock()
    return agent


def _create_session_tables(con) -> None:
    """The subset of OpenCode's v1.17.11 sqlite schema the session adapter reads."""
    con.execute("create table session (id text, parent_id text, time_created integer)")
    con.execute("create table message (id text, session_id text, data text, time_created integer)")
    con.execute("create table part (id text, message_id text, session_id text, data text, time_created integer)")


def _session_db(tmp_path, messages, sessions=None) -> Path:
    """Build the subset of OpenCode's v1.17.11 artifact used by the adapter."""
    import sqlite3

    db = tmp_path / "opencode.db"
    con = sqlite3.connect(db)
    sessions = sessions or [("root", None)]
    _create_session_tables(con)
    for index, (session_id, parent_id) in enumerate(sessions):
        con.execute("insert into session values (?,?,?)", (session_id, parent_id, index))
    t = 0
    for mi, entry in enumerate(messages):
        session_id, role_or_message, parts = ("root", *entry) if len(entry) == 2 else entry
        mid = f"m{mi}"
        message = (
            {"role": role_or_message, "time": {"created": mi, "completed": mi + 1}}
            if isinstance(role_or_message, str)
            else role_or_message
        )
        con.execute("insert into message values (?,?,?,?)", (mid, session_id, json.dumps(message), mi))
        for p in parts:
            con.execute("insert into part values (?,?,?,?,?)", (f"p{t}", mid, session_id, json.dumps(p), t))
            t += 1
    con.commit()
    con.close()
    return db


def _local_recipe_agent(recipe: str, server_client: ServerClient) -> OpenCodeAgent:
    """The agent a shipped local recipe runs, from the entry point its config selects, not the compatibility class.

    Call it from the repository root: the recipe's config names its paths relative to it.
    """
    _, configs = GlobalConfigDictParser().load_extra_config_paths([f"environments/{recipe}/config.yaml"])
    config = OmegaConf.merge(
        *configs,
        {"policy_base_url": "http://unused.invalid/v1", "policy_api_key": "unused", "policy_model_name": "test"},
    )
    name = config[f"{recipe}_environment_server"].environment_servers.legacy_agent.agent_server.name
    settings = config[name].responses_api_agents.opencode_agent
    agent_config = OpenCodeAgentConfig.model_validate(
        OmegaConf.to_container(settings, resolve=True) | {"host": "localhost", "port": 8001, "name": name}
    )
    module = importlib.import_module(f"responses_api_agents.opencode_agent.{Path(agent_config.entrypoint).stem}")
    agent_class = getattr(module, "OpenCodeLegacyAgent", module.OpenCodeAgent)
    return agent_class(config=agent_config, server_client=server_client)


_LEGACY_RUN_BODY = OpenCodeAgentRunRequest.model_validate(
    {"responses_create_params": {"input": "solve"}, "_ng_task_index": 1, "_ng_rollout_index": 2}
)


class _RelayedReply:
    """The parts of a ServerClient reply the legacy relay reads."""

    ok = True
    cookies = {}

    def __init__(self, payload):
        self.payload = payload

    async def read(self):
        return json.dumps(self.payload).encode()


def _relayed_posts(agent: OpenCodeAgent) -> AsyncMock:
    """The legacy relay's ServerClient calls: the agent's own /v1/responses runs in process, /verify scores 1."""

    async def post(server_name, url_path, json=None, cookies=None, **kwargs):
        if url_path.endswith("/v1/responses"):
            response = await agent.responses(MagicMock(path_params={"rollout_id": "1-2"}), json)
            return _RelayedReply(response.model_dump(mode="json"))
        return _RelayedReply(json | {"reward": 1.0}) if url_path == "/verify" else _RelayedReply({})

    return AsyncMock(side_effect=post)


class TestSanity:
    def test_config_defaults(self) -> None:
        cfg = _config()
        assert cfg.concurrency == 8
        assert cfg.command == "opencode"
        assert cfg.thinking is True
        assert cfg.command_parts == ["opencode"]

    def test_semaphore_initialized(self) -> None:
        agent = _make_agent(concurrency=4)
        assert agent.sem._value == 4


class TestExtractInstruction:
    def test_user_only(self) -> None:
        user, system = _extract_instruction([NeMoGymEasyInputMessage(role="user", content="hello")])
        assert user == "hello"
        assert system is None

    def test_system_plus_user(self) -> None:
        items = [
            NeMoGymEasyInputMessage(role="system", content="be concise"),
            NeMoGymEasyInputMessage(role="user", content="hi"),
        ]
        user, system = _extract_instruction(items)
        assert user == "hi"
        assert system == "be concise"

    def test_empty(self) -> None:
        user, system = _extract_instruction([])
        assert user == ""
        assert system is None


GYM_REPLY = "<think>try 2 + 2</think>\n\nthe answer is 4"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (GYM_REPLY, ("try 2 + 2", "the answer is 4")),
        ("<think>call a tool first</think>", ("call a tool first", "")),
        (" <think>r</think> answer", (None, " <think>r</think> answer")),
        ("answer <think>r</think>", (None, "answer <think>r</think>")),
        ("<think>unclosed", (None, "<think>unclosed")),
    ],
)
def test_only_the_reasoning_block_a_reply_starts_with_is_split(text, expected) -> None:
    assert split_gym_reasoning(text) == expected


POLICY_REF = ModelServerRef(type="responses_api_models", name="policy")
# An earlier answer, then a tool-call turn whose Gym reply was only its reasoning block.
EARLIER_TURNS = [
    [{"type": "text", "text": "4"}],
    [
        {"type": "text", "text": "<think>check with a tool</think>"},
        {
            "type": "tool",
            "tool": "bash",
            "callID": "call-1",
            "state": {"status": "completed", "input": {"command": "echo 5"}, "output": "5"},
        },
    ],
]
# The final message's parts and the answer it must leave as the last assistant message.
FINAL_REPLIES = {
    "reasoning_only": ([{"type": "text", "text": "<think>r</think>"}], ""),
    "reply_with_answer": ([{"type": "text", "text": "<think>r</think>\n\n5"}], "5"),
    "reasoning_then_answer": ([{"type": "text", "text": "<think>r</think>"}, {"type": "text", "text": "5"}], "5"),
    "answer_then_reasoning": ([{"type": "text", "text": "5"}, {"type": "text", "text": "<think>r</think>"}], "5"),
    "typed_reasoning": ([{"type": "reasoning", "text": "r"}, {"type": "text", "text": "5"}], "5"),
}


async def judge_final_answer(output: list) -> tuple[float, str | None, bool]:
    """Verify ``output`` with the equivalence judge; return its reward, failure reason and whether it called its model."""
    from nemo_gym.core import NeMoGymResponse
    from resources_servers.equivalence_llm_judge.app import (
        LLMJudgeResourcesServer,
        LLMJudgeResourcesServerConfig,
        LLMJudgeVerifyRequest,
    )

    client = MagicMock(spec=ServerClient)
    client.post = AsyncMock(side_effect=AssertionError("the judge was called"))
    server = LLMJudgeResourcesServer(
        config=LLMJudgeResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            judge_model_server=ModelServerRef(type="responses_api_models", name="judge"),
            judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
            judge_prompt_template_fpath=str(
                Path(__file__).parents[3] / "resources_servers/equivalence_llm_judge/prompt_templates"
                "/equivalence_llm_judge.txt"
            ),
        ),
        server_client=client,
    )
    response = NeMoGymResponse(
        id="resp",
        created_at=0,
        model="policy",
        object="response",
        output=output,
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    request = LLMJudgeVerifyRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        response=response,
        expected_answer="4",
    )
    result = await server.verify(request)
    return result.reward, result.failure_reason, client.post.await_count > 0


@pytest.mark.parametrize("shape", FINAL_REPLIES)
async def test_export_keeps_an_empty_answer_only_for_a_final_reply_without_one(shape) -> None:
    final_parts, answer = FINAL_REPLIES[shape]
    export = {
        "messages": [
            {"info": {"role": "user"}, "parts": [{"type": "text", "text": "task"}]},
            *({"info": {"role": "assistant"}, "parts": parts} for parts in [*EARLIER_TURNS, final_parts]),
        ]
    }
    items = parse_opencode_export(export, gym_reasoning=True)
    assert [item.type for item in items[1:5]] == ["message", "reasoning", "function_call", "function_call_output"]
    assert [item.content[0].text for item in items if item.type == "message" and item.role == "assistant"] == [
        "4",
        answer,
    ]
    if not answer:
        assert items[-1].type == "message" and items[-1].content[0].text == ""
        assert await judge_final_answer(items[1:]) == (0.0, "empty_final_answer", False)


class TestParseOpencodeSession:
    @pytest.mark.parametrize("gym_reasoning", [True, False])
    def test_a_gym_reply_reasoning_block_is_not_the_answer(self, tmp_path, gym_reasoning) -> None:
        tool_turn = "<think>call a tool first</think>"
        db = _session_db(
            tmp_path, [("assistant", [{"type": "text", "text": tool_turn}, {"type": "text", "text": GYM_REPLY}])]
        )
        items, _ = parse_opencode_session(db, gym_reasoning=gym_reasoning)
        texts = [item.content[0].text for item in items]
        assert texts == (["the answer is 4"] if gym_reasoning else [tool_turn, GYM_REPLY])

    @pytest.mark.parametrize("model_ref", [ModelServerRef(type="responses_api_models", name="policy"), None])
    def test_a_gym_reply_reasoning_block_is_observed_as_reasoning(self, tmp_path, model_ref) -> None:
        db = _session_db(
            tmp_path,
            [("assistant", [{"type": "step-start"}, {"type": "text", "text": GYM_REPLY}, {"type": "step-finish"}])],
        )
        trajectory = TrajectoryRecord(task_id="0", rollout_id="0-0")
        [invocation] = _invocations(_parse_opencode_session(db, "fallback", trajectory, model_ref=model_ref))
        [turn] = trajectory.turns
        answers = [part["text"] for item in turn.answer if item["type"] == "message" for part in item["content"]]
        if model_ref is None:
            assert [item.type for item in invocation.conversation] == ["message"]
            assert invocation.conversation[0].content[0].text == GYM_REPLY
            assert turn.reasoning_content is None
            assert answers == [GYM_REPLY]
        else:
            assert [item.type for item in invocation.conversation] == ["reasoning", "message"]
            assert invocation.conversation[0].summary[0].text == "try 2 + 2"
            assert invocation.conversation[1].content[0].text == "the answer is 4"
            assert [part["text"] for part in turn.reasoning_content] == ["try 2 + 2"]
            assert answers == ["the answer is 4"]

    @pytest.mark.parametrize("shape", FINAL_REPLIES)
    async def test_a_final_reply_without_answer_text_is_graded_as_empty(self, tmp_path, shape) -> None:
        # Dropping the final message would leave the earlier answer "4" as the last assistant message.
        final_parts, answer = FINAL_REPLIES[shape]
        db = _session_db(tmp_path, [("assistant", parts) for parts in [*EARLIER_TURNS, final_parts]])
        items, _ = parse_opencode_session(db, gym_reasoning=True)
        assert [item.type for item in items[:3]] == ["message", "function_call", "function_call_output"]
        assert [item.content[0].text for item in items if item.type == "message"] == ["4", answer]
        if not answer:
            assert await judge_final_answer(items) == (0.0, "empty_final_answer", False)
        [invocation] = _invocations(_parse_opencode_session(db, "fallback", model_ref=POLICY_REF))
        observed = [item.content[0].text for item in invocation.conversation if item.type == "message"]
        assert observed == ["4", answer]

    def test_a_reasoning_only_reply_without_the_gym_split_stays_literal_text(self, tmp_path) -> None:
        db = _session_db(tmp_path, [("assistant", [{"type": "text", "text": "<think>r</think>"}])])
        items, _ = parse_opencode_session(db)
        assert [item.content[0].text for item in items] == ["<think>r</think>"]

    def test_missing_db(self, tmp_path) -> None:
        items, usage = parse_opencode_session(tmp_path / "nope.db")
        assert items == []
        assert usage == {"input_tokens": 0, "output_tokens": 0, "cached_tokens": None}

    def test_assistant_text(self, tmp_path) -> None:
        db = _session_db(tmp_path, [("assistant", [{"type": "text", "text": "the answer is 4"}])])
        items, _ = parse_opencode_session(db)
        assert len(items) == 1
        assert isinstance(items[0], NeMoGymResponseOutputMessage)
        assert items[0].content[0].text == "the answer is 4"

    def test_user_parts_ignored(self, tmp_path) -> None:
        db = _session_db(tmp_path, [("user", [{"type": "text", "text": "hi"}])])
        items, _ = parse_opencode_session(db)
        assert items == []

    def test_tool_call_and_output(self, tmp_path) -> None:
        db = _session_db(
            tmp_path,
            [
                (
                    "assistant",
                    [
                        {
                            "type": "tool",
                            "callID": "c1",
                            "tool": "bash",
                            "state": {
                                "status": "completed",
                                "input": {"command": "echo 6"},
                                "output": "6\n",
                                "time": {"start": 1000, "end": 1200},
                            },
                        },
                        {"type": "text", "text": "answer is 6"},
                    ],
                )
            ],
        )
        items, _ = parse_opencode_session(db)
        assert isinstance(items[0], NeMoGymResponseFunctionToolCall)
        assert items[0].name == "bash"
        assert json.loads(items[0].arguments)["command"] == "echo 6"
        assert isinstance(items[1], NeMoGymFunctionCallOutput)
        assert items[1].call_id == "c1"
        assert "6" in items[1].output
        assert isinstance(items[2], NeMoGymResponseOutputMessage)

    @pytest.mark.parametrize("state_status", ["error", "aborted"])
    def test_a_failed_tool_call_keeps_its_outcome_and_error_text(self, tmp_path, state_status: str) -> None:
        """OpenCode records a failed call with an error and no output.

        The transcript must say the call did not complete and carry the error the model saw,
        otherwise the model appears to have called a tool and received nothing at all.
        """
        db = _session_db(
            tmp_path,
            [
                (
                    "assistant",
                    [
                        {
                            "type": "tool",
                            "callID": "c1",
                            "tool": "bash",
                            "state": {
                                "status": state_status,
                                "input": {"command": "nope"},
                                "error": "command not found: nope",
                                "time": {"start": 1000, "end": 1200},
                            },
                        }
                    ],
                )
            ],
        )

        items, _ = parse_opencode_session(db)

        call, output = items
        assert isinstance(call, NeMoGymResponseFunctionToolCall)
        assert call.status == "incomplete"
        assert isinstance(output, NeMoGymFunctionCallOutput)
        assert output.call_id == "c1"
        assert output.status == "incomplete"
        assert output.output == "command not found: nope"

    def test_a_failed_tool_call_without_an_error_yields_no_output_item(self, tmp_path) -> None:
        """Nothing came back, so there is no output item; the call still reports the outcome."""
        db = _session_db(
            tmp_path,
            [("assistant", [{"type": "tool", "callID": "c1", "tool": "bash", "state": {"status": "error"}}])],
        )

        items, _ = parse_opencode_session(db)

        (call,) = items
        assert isinstance(call, NeMoGymResponseFunctionToolCall)
        assert call.status == "incomplete"

    @pytest.mark.parametrize(
        "cache,expected_input",
        [({}, 122), ({"read": 5760}, 5882), ({"write": 5760}, 5882), ({"read": 5000, "write": 760}, 5882)],
    )
    def test_step_finish_usage(self, tmp_path: Path, cache: dict[str, int], expected_input: int) -> None:
        db = _session_db(
            tmp_path,
            [("assistant", [{"type": "step-finish", "tokens": {"input": 122, "output": 22, "cache": cache}}])],
        )
        _, usage = parse_opencode_session(db)
        assert usage["input_tokens"] == expected_input
        assert usage["output_tokens"] == 22

    def test_reasoning_usage_reaches_response(self, tmp_path: Path) -> None:
        db = _session_db(
            tmp_path,
            [
                (
                    "assistant",
                    [
                        {"type": "text", "text": "done"},
                        {"type": "step-finish", "tokens": {"input": 100, "output": 3509, "reasoning": 4396}},
                        {"type": "step-finish", "tokens": {"input": 50, "output": 0, "reasoning": 10}},
                    ],
                )
            ],
        )
        items, usage = parse_opencode_session(db)
        agent = _make_agent()
        agent._run_opencode = AsyncMock(return_value=(items, usage, "model", None, None))
        episode = asyncio.run(
            agent._create_episode(NeMoGymResponseCreateParamsNonStreaming(input="solve"), collect_observations=False)
        )
        actual = episode.response.usage
        assert actual.input_tokens == 150
        assert actual.output_tokens == 7915
        assert actual.output_tokens_details.reasoning_tokens == 4406
        # No step reported a cache read, so the response does not claim zero.
        assert actual.input_tokens_details.cached_tokens is None
        assert actual.total_tokens == 8065

    @pytest.mark.parametrize(
        ("cache_reads", "expected"),
        [([5760, 40], 5800), ([5760, 0], None), ([5760, None], None), ([0], None)],
    )
    def test_step_finish_cached_tokens_sum_only_measured_cache_reads(
        self, tmp_path: Path, cache_reads: list[int | None], expected: int | None
    ) -> None:
        steps = [
            {
                "type": "step-finish",
                "tokens": {"input": 122, "output": 22, "cache": {} if read is None else {"read": read}},
            }
            for read in cache_reads
        ]
        db = _session_db(tmp_path, [("assistant", steps)])
        items, usage = parse_opencode_session(db)
        # OpenCode stores zero for a cache counter the backend did not report, so zero is not a measurement.
        assert usage["cached_tokens"] == expected
        agent = _make_agent()
        agent._run_opencode = AsyncMock(return_value=(items, usage, "model", None, None))
        episode = asyncio.run(
            agent._create_episode(NeMoGymResponseCreateParamsNonStreaming(input="solve"), collect_observations=False)
        )
        assert episode.response.usage.input_tokens_details.cached_tokens == expected

    def test_preserves_tree_parallel_tools_compaction_and_reasoning(self, tmp_path) -> None:
        db = _session_db(
            tmp_path,
            [
                (
                    "root",
                    "user",
                    [
                        {"type": "text", "text": "solve"},
                        {"type": "text", "text": "not replayed", "ignored": True},
                    ],
                ),
                (
                    "root",
                    "assistant",
                    [
                        {
                            "type": "tool",
                            "callID": "task-1",
                            "tool": "task",
                            "state": {
                                "status": "completed",
                                "input": {"prompt": "inspect"},
                                "output": "done",
                                "metadata": {"sessionId": "child"},
                                "time": {"start": 1785813051824, "end": 1785813053824},
                            },
                        },
                        {
                            "type": "tool",
                            "callID": "bash-1",
                            "tool": "bash",
                            "state": {
                                "status": "completed",
                                "input": {"command": "pwd"},
                                "output": "/workspace",
                                "time": {
                                    "start": 1785813052000,
                                    "end": 1785813052400,
                                    "compacted": 1785813052500,
                                },
                            },
                        },
                    ],
                ),
                ("child", "user", [{"type": "text", "text": "inspect"}]),
                ("child", "assistant", [{"type": "reasoning", "text": "checking files"}]),
                (
                    "child",
                    "user",
                    [{"type": "compaction", "auto": True, "overflow": True, "tail_start_id": "m3"}],
                ),
                (
                    "child",
                    {
                        "role": "assistant",
                        "summary": True,
                        "parentID": "m4",
                        "time": {"created": 5, "completed": 6},
                    },
                    [{"type": "text", "text": "condensed context"}],
                ),
            ],
            sessions=[("root", None), ("child", "root")],
        )

        bundle = _parse_opencode_session(db, "fallback", observation_schema_version="2.0")

        root, child = _invocations(bundle)
        assert child.parent_invocation_id == root.invocation_id
        assert child.spawned_by_tool_call_id == "call:p2"
        assert any(item.type == "reasoning" for item in child.conversation)
        assert all(getattr(item, "content", None) != "not replayed" for item in root.conversation)
        assert (
            next(
                item.output
                for item in root.conversation
                if isinstance(item, NeMoGymFunctionCallOutput) and item.call_id == "call:p3"
            )
            == "[Old tool result content cleared]"
        )
        tools = {tool.native_tool_call_id or tool.tool_call_id: tool for tool in _tool_calls(bundle)}
        assert {tool_id: tool.timings[0].duration_ms for tool_id, tool in tools.items()} == {
            "task-1": 2000,
            "bash-1": 400,
        }
        assert tools["task-1"].timings[0].started_at == 1785813051.824
        assert tools["task-1"].timings[0].completed_at == 1785813053.824
        compaction = _compactions(bundle)[0]
        assert compaction.trigger == "overflow"
        assert compaction.summary == "condensed context"
        assert compaction.first_kept_item_id == "p5"
        assert "compaction_model_call_boundary_unavailable" in {gap.code for gap in bundle.gaps}
        assert "model_call_ownership_unavailable" not in {gap.code for gap in bundle.gaps}

    def test_reports_unaddressable_compaction_boundary(self, tmp_path) -> None:
        db = _session_db(
            tmp_path,
            [
                ("user", [{"type": "text", "text": "keep this"}]),
                ("user", [{"type": "compaction", "tail_start_id": "m0"}]),
            ],
        )

        bundle = _parse_opencode_session(db, "fallback", observation_schema_version="2.0")

        assert _compactions(bundle)[0].first_kept_item_id is None
        assert any(gap.code == "compaction_first_kept_item_unavailable" and gap.detail == "m0" for gap in bundle.gaps)

    def test_preserves_parts_owned_by_session_when_message_is_unowned(self, tmp_path) -> None:
        import sqlite3

        db = _session_db(tmp_path, [("assistant", [{"type": "text", "text": "kept"}])])
        con = sqlite3.connect(db)
        con.execute("update message set session_id = NULL where id = 'm0'")
        con.commit()
        con.close()

        bundle = _parse_opencode_session(db, "fallback", observation_schema_version="2.0")

        root = _invocations(bundle)[0]
        assert root.status == "unknown"
        assert root.conversation[0].content[0].text == "kept"
        assert any(gap.code == "agent_artifact_record_unowned" and gap.detail == "m0" for gap in bundle.gaps)

    @pytest.mark.parametrize(
        "message_data",
        ["not json", json.dumps({"time": {"created": 0, "completed": 1}}), "owner-missing"],
        ids=["unreadable-message", "message-without-role", "no-session"],
    )
    def test_a_tool_part_left_out_for_its_message_leaves_tool_timing_unknown(self, tmp_path, message_data) -> None:
        """Its tool is known but cannot be placed, so the tool history read is not complete."""
        import sqlite3

        part = {
            "type": "tool",
            "callID": "c1",
            "tool": "bash",
            "state": {"status": "completed", "time": {"start": 1000040000, "end": 1000050000}},
        }
        db = _session_db(tmp_path, [("assistant", [part])])
        con = sqlite3.connect(db)
        if message_data == "owner-missing":
            con.execute("update message set session_id = NULL where id = 'm0'")
            con.execute("update part set session_id = NULL where id = 'p0'")
        else:
            con.execute("update message set data = ? where id = 'm0'", (message_data,))
        con.commit()
        con.close()

        bundle = _parse_opencode_session(db, "fallback", observation_schema_version="2.0")

        assert _tool_calls(bundle) == []
        assert ("tool_timing_unavailable", "p0") in [(gap.code, gap.detail) for gap in bundle.gaps]

    @pytest.mark.parametrize("call_id", ["absent", None, ""], ids=["absent", "null", "empty"])
    def test_a_tool_part_without_a_call_id_preserves_persisted_attempt(self, tmp_path, call_id) -> None:
        """A missing request ID does not erase the persisted attempt and its timing."""
        part = {
            "type": "tool",
            "tool": "bash",
            "state": {"status": "completed", "time": {"start": 1000040000, "end": 1000050000}},
        }
        if call_id != "absent":
            part["callID"] = call_id
        db = _session_db(tmp_path, [("assistant", [part])])

        bundle = _parse_opencode_session(db, "fallback", observation_schema_version="2.0")

        (observed,) = _tool_calls(bundle)
        assert observed.native_tool_call_id is None
        assert observed.span_id
        assert observed.timings[0].duration_ms == 10000
        assert any(gap.code == "tool_call_identity_unavailable" for gap in bundle.gaps)

    def test_an_unreadable_part_leaves_tool_timing_unknown(self, tmp_path) -> None:
        """The part may have been a tool call, so the tool history read is not complete."""
        import sqlite3

        db = _session_db(tmp_path, [("assistant", [{"type": "text", "text": "kept"}, {"type": "text", "text": "x"}])])
        con = sqlite3.connect(db)
        con.execute("update part set data = 'not json' where id = 'p1'")
        con.commit()
        con.close()

        bundle = _parse_opencode_session(db, "fallback", observation_schema_version="2.0")

        assert _invocations(bundle)[0].conversation[0].content[0].text == "kept"
        assert [(gap.code, gap.detail) for gap in bundle.gaps if gap.code != "tool_outcome_unavailable"] == [
            ("agent_artifact_record_unparseable", None),
            ("tool_timing_unavailable", "p1"),
        ]

    def test_reports_invalid_timing_and_unresolved_tree_edges(self, tmp_path) -> None:
        db = _session_db(
            tmp_path,
            [
                (
                    "root",
                    "assistant",
                    [
                        {
                            "type": "tool",
                            "callID": call_id,
                            "tool": "task",
                            "state": {
                                "status": "completed",
                                "metadata": {"sessionId": "child"},
                                "time": {"start": 2000, "end": 1000},
                            },
                        }
                        for call_id in ("task-1", "task-2")
                    ],
                )
            ],
            sessions=[("root", None), ("child", "missing-parent")],
        )

        bundle = _parse_opencode_session(db, "fallback", observation_schema_version="2.0")

        assert all(
            tool.timings[0].started_at == 2 and tool.timings[0].completed_at is None for tool in _tool_calls(bundle)
        )
        assert {gap.code for gap in bundle.gaps} >= {
            "tool_clock_discontinuity",
            "subagent_parent_unavailable",
            "subagent_spawn_ambiguous",
        }

    def test_reads_the_root_session_in_creation_order(self, tmp_path) -> None:
        """A sub-agent's session (stored with a parent_id) is left out, and parts
        that share a creation millisecond keep OpenCode's (time, id) order."""
        import sqlite3

        db = tmp_path / "opencode.db"
        con = sqlite3.connect(db)
        _create_session_tables(con)
        con.execute("insert into session values ('root', null, 1)")
        con.execute("insert into session values ('child', 'root', 2)")
        assistant = json.dumps({"role": "assistant"})
        con.execute("insert into message values ('m-root', 'root', ?, 1)", (assistant,))
        con.execute("insert into message values ('m-child', 'child', ?, 2)", (assistant,))
        text = lambda t: json.dumps({"type": "text", "text": t})  # noqa: E731
        # Two root parts created in the same millisecond, inserted out of id order.
        con.execute("insert into part values ('p-b', 'm-root', 'root', ?, 5)", (text("second"),))
        con.execute("insert into part values ('p-a', 'm-root', 'root', ?, 5)", (text("first"),))
        con.execute("insert into part values ('p-c', 'm-child', 'child', ?, 3)", (text("sub-agent"),))
        con.commit()
        con.close()

        items, _ = parse_opencode_session(db, root_session_only=True)
        assert [item.content[0].text for item in items] == ["first", "second"]
        everything, _ = parse_opencode_session(db)
        assert [item.content[0].text for item in everything] == ["sub-agent", "first", "second"]


class TestDeepMerge:
    def test_nested_merge(self) -> None:
        base = {"a": {"b": 1, "c": 2}}
        OpenCodeAgent._deep_merge(base, {"a": {"c": 3, "d": 4}})
        assert base == {"a": {"b": 1, "c": 3, "d": 4}}


class TestEnv:
    @pytest.mark.parametrize("capture_enabled", [False, True])
    def test_capture_plugin_preserves_user_config(self, capture_enabled: bool, tmp_path: Path) -> None:
        agent = _make_agent(opencode_config={"plugin": ["user-plugin"]})
        agent.server_client.global_config_dict = {"observability_enabled": capture_enabled}
        agent._write_opencode_config(tmp_path)
        config = json.loads((tmp_path / "opencode.json").read_text())
        assert OBSERVABILITY_PATCH.is_file()
        assert config["plugin"] == ["user-plugin"] + ([OBSERVABILITY_PATCH.as_uri()] if capture_enabled else [])
        assert agent.config.opencode_config == {"plugin": ["user-plugin"]}
        assert agent._build_opencode_config() == config

    def test_env_passthrough(self) -> None:
        agent = _make_agent(openai_api_key="k", openai_base_url="https://x/v1", env={"FOO": "bar", "EMPTY": ""})
        env = agent._env("/tmp/data")
        assert env["OPENAI_API_KEY"] == "k"
        assert env["OPENAI_BASE_URL"] == "https://x/v1"
        assert env["XDG_DATA_HOME"] == "/tmp/data"
        assert env["FOO"] == "bar"
        assert "EMPTY" not in env

    @pytest.mark.parametrize("effort", ["low", "none"])
    def test_local_row_effort_overrides_only_the_opencode_1_solver_option(self, effort: str) -> None:
        options = {"reasoningEffort": "high", "keep": True}
        agent = _make_agent(
            model="solver",
            opencode_version="1.19.6",
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
            opencode_config={"provider": {"nemo": {"models": {"solver": {"options": options}}}}},
        )
        with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
            with model_sampling_context(encode_model_sampling(ModelCallSampling(reasoning_effort=effort))):
                tagged = agent._build_opencode_config()
            original = agent._build_opencode_config()
        assert tagged["provider"]["nemo"]["models"]["solver"]["options"] == {"reasoningEffort": effort, "keep": True}
        assert original["provider"]["nemo"]["models"]["solver"]["options"] == {"reasoningEffort": "high", "keep": True}

    def test_model_server_builds_local_provider(self) -> None:
        agent = _make_agent(
            model="Qwen3.6-35B-A3B",
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        )
        with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
            env = agent._env("/tmp/data")
            config = agent._build_opencode_config()

        provider = config["provider"]["nemo"]
        assert agent._effective_model() == "nemo/Qwen3.6-35B-A3B"
        assert env["OPENAI_BASE_URL"] == "http://model/v1"
        assert provider["options"]["baseURL"] == "http://model/v1"
        assert provider["models"]["Qwen3.6-35B-A3B"]["limit"]["output"] == 131072

    def test_model_server_replayed_reasoning_is_accepted_by_gym_chat_completions(self) -> None:
        agent = _make_agent(model="m", model_server=ModelServerRef(type="responses_api_models", name="policy_model"))
        with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
            field = agent._build_opencode_config()["provider"]["nemo"]["models"]["m"]["interleaved"]["field"]

        # OpenCode replays an assistant turn after a tool call with the interleaved field set.
        replayed = {
            "role": "assistant",
            "content": "",
            field: "thinking",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "task", "arguments": "{}"}}],
        }
        body = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
            {
                "model": "m",
                "messages": [
                    {"role": "user", "content": "hi"},
                    replayed,
                    {"role": "tool", "tool_call_id": "c1", "content": "done"},
                ],
            }
        )
        assert body.messages[1]["reasoning_content"] == "thinking"


class TestWorkspaceRoot:
    def test_each_rollout_gets_its_own_directory(self, tmp_path: Path) -> None:
        agent = _make_agent(workspace_root=str(tmp_path))

        first = agent._workspace_root()
        second = agent._workspace_root()

        assert first != second
        assert first.is_dir() and second.is_dir()
        assert first.parent == tmp_path

    def test_a_name_collision_fails_the_rollout(self, tmp_path: Path) -> None:
        """Two live rollouts must never share a tree, so a collision raises instead of merging."""
        agent = _make_agent(workspace_root=str(tmp_path))
        fixed = uuid4()
        (tmp_path / f"opencode_{fixed.hex}").mkdir()

        with patch("responses_api_agents.opencode_agent.app.uuid4", return_value=fixed):
            with pytest.raises(FileExistsError):
                agent._workspace_root()


class TestRolloutObservability:
    def test_routes_model_server_without_mutating_config(self, tmp_path: Path) -> None:
        opencode_config = {"provider": {"openai": {"options": {"baseURL": "https://api.openai.com/v1"}}}}
        agent = _make_agent(
            model_server=ModelServerRef(type="responses_api_models", name="policy"),
            opencode_config=opencode_config,
            env={"OPENAI_BASE_URL": "https://wrong.invalid/v1"},
        )

        with patch.object(OpenCodeAgent, "resolve_model_base_url", return_value="http://policy/ng-rollout/1-2/v1"):
            agent._write_opencode_config(tmp_path, "1-2")
            env = agent._env(str(tmp_path), "1-2")

        written = json.loads((tmp_path / "opencode.json").read_text())
        assert written["provider"]["nemo"]["options"]["baseURL"] == "http://policy/ng-rollout/1-2/v1"
        assert written["provider"]["openai"]["options"]["baseURL"] == "https://api.openai.com/v1"
        assert env["OPENAI_BASE_URL"] == "http://policy/ng-rollout/1-2/v1"
        assert env["OPENAI_API_KEY"] == "EMPTY"  # pragma: allowlist secret
        assert agent.config.opencode_config == opencode_config

    @pytest.mark.parametrize("mode", ["append", "replace"])
    def test_padding_is_not_reported_as_artifact_evidence(self, tmp_path: Path, mode) -> None:
        _, usage = parse_opencode_session(tmp_path / "missing.db")
        observations = _parse_opencode_session(tmp_path / "missing.db", "1-2", observation_schema_version="2.0")
        agent = _make_agent(system_prompt="configured system", system_prompt_mode=mode)
        agent._run_opencode = AsyncMock(return_value=([], usage, "model", observations, None))
        body = NeMoGymResponseCreateParamsNonStreaming(
            instructions="request instructions",
            input=[
                NeMoGymEasyInputMessage(role="system", content="request system"),
                NeMoGymEasyInputMessage(role="user", content="old question"),
                NeMoGymEasyInputMessage(role="assistant", content="old answer"),
                NeMoGymEasyInputMessage(role="user", content="solve"),
            ],
        )

        episode = asyncio.run(agent._create_episode(body, rollout_id="1-2"))

        assert episode.response.output
        system = "configured system\n\nrequest system"
        if mode == "replace":
            system = "configured system\n\nrequest instructions\n\nrequest system"
        assert agent._run_opencode.await_args.args == ("solve", system)
        conversation = (
            [
                NeMoGymEasyInputMessage(role="system", content=system),
                NeMoGymEasyInputMessage(role="user", content="solve"),
            ]
            if mode == "replace"
            else [NeMoGymEasyInputMessage(role="user", content=system + "\n\nsolve")]
        )
        assert _invocations(episode.observations)[0].conversation == conversation
        assert "agent_transcript_unavailable" in {gap.code for gap in episode.observations.gaps}
        assert "model_call_ownership_unavailable" in {gap.code for gap in episode.observations.gaps}

    @pytest.mark.parametrize("recipe", [None, "opencode_reasoning_gym"])
    def test_legacy_run_attaches_artifact_observations_when_enabled(
        self, tmp_path: Path, recipe: str | None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db = _session_db(
            tmp_path,
            [("assistant", [{"type": "step-start"}, {"type": "text", "text": "done"}, {"type": "step-finish"}])],
        )
        items, usage = parse_opencode_session(db)
        agent = OpenCodeLegacyAgent(config=_config(), server_client=MagicMock(spec=ServerClient))
        if recipe is not None:
            monkeypatch.chdir(Path(__file__).resolve().parents[3])
            agent = _local_recipe_agent(recipe, agent.server_client)
        agent._ensure_local_runtime = AsyncMock()
        agent.server_client.global_config_dict = {"observability_enabled": True}

        async def run_opencode(*args, trajectory, **kwargs):
            observations = _parse_opencode_session(db, "1-2", trajectory, observation_schema_version="2.0")
            return items, usage, "model", observations, None

        agent._run_opencode = AsyncMock(side_effect=run_opencode)
        agent.server_client.post = _relayed_posts(agent)

        with TestClient(agent.setup_webserver()) as client:
            response = client.post("/run", json=_LEGACY_RUN_BODY.model_dump(mode="json"))
        assert response.status_code == 200, response.text
        result = OpenCodeAgentVerifyResponse.model_validate(response.json())

        assert result.reward == 1.0
        assert [call.kwargs["server_name"] for call in agent.server_client.post.await_args_list] == [
            agent.config.resources_server.name,
            agent.config.name,
            agent.config.resources_server.name,
        ]
        assert result.ng_agent_observations is not None
        assert _invocations(result.ng_agent_observations)[0].conversation
        assert agent._run_opencode.await_args.kwargs["rollout_id"] == "1-2"
        assert agent.server_client.post.await_args_list[1].kwargs["url_path"] == "/ng-rollout/1-2/v1/responses"
        verify_json = agent.server_client.post.await_args_list[2].kwargs["json"]
        assert "_ng_agent_observations" not in verify_json["response"]
        assert "_ng_trajectory" not in verify_json["response"]
        [turn] = TrajectoryRecord.model_validate(result.ng_trajectory).turns
        assert (turn.task_id, turn.rollout_id, turn.answer[0]["content"][0]["text"]) == ("1", "1-2", "done")
        assert not turn.model_calls


# Last assistant messages OpenCode saves when a run ends on a provider failure after its own retries, or on a
# context overflow; a run that exits for another reason leaves an ordinary one.
_ENDPOINT_OUTAGE = {
    "role": "assistant",
    "time": {"created": 1, "completed": 2},
    "error": {"name": "APIError", "data": {"message": "Service Unavailable", "statusCode": 503, "isRetryable": True}},
}
_REJECTED_REQUEST = {
    "role": "assistant",
    "time": {"created": 1, "completed": 2},
    "error": {"name": "APIError", "data": {"message": "prompt is too long", "statusCode": 400, "isRetryable": False}},
}
_CONTEXT_OVERFLOW = {
    "role": "assistant",
    "finish": "error",
    "time": {"created": 1, "completed": 2},
    "error": {"name": "ContextOverflowError", "data": {"message": "context window exceeded"}},
}


def _opencode_exiting(tmp_path: Path, last_assistant: dict | str, return_code: int):
    """Stand in for the OpenCode CLI: save a session that ends in ``last_assistant``, then exit with ``return_code``."""
    prepared = _session_db(tmp_path, [("user", [{"type": "text", "text": "solve"}]), (last_assistant, [])])

    async def create_process(*args, env, **kwargs):
        database = Path(env["XDG_DATA_HOME"]) / "opencode" / "opencode.db"
        database.parent.mkdir(parents=True)
        database.write_bytes(prepared.read_bytes())
        return MagicMock(returncode=return_code, communicate=AsyncMock(return_value=(b"", b"TypeError: boom")))

    return patch("responses_api_agents.opencode_agent.app.asyncio.create_subprocess_exec", side_effect=create_process)


@pytest.mark.parametrize(
    ("last_assistant", "return_code", "status", "error", "outcome", "error_type"),
    [
        (
            _ENDPOINT_OUTAGE,
            1,
            "failed",
            "HTTP 503: Service Unavailable",
            {"failure_kind": "model_request_error", "status_code": 503},
            "provider_error",
        ),
        (
            _REJECTED_REQUEST,
            1,
            "failed",
            "HTTP 400: prompt is too long",
            {"failure_kind": "model_request_error", "status_code": 400},
            "provider_error",
        ),
        (
            "assistant",
            1,
            "failed",
            "OpenCode exited with code 1\nstderr: TypeError: boom",
            {"failure_kind": "unknown"},
            "server_error",
        ),
        (_CONTEXT_OVERFLOW, 1, "incomplete", None, {"failure_kind": "model_context_limit"}, "context_limit"),
        (_CONTEXT_OVERFLOW, 0, "incomplete", None, {"failure_kind": "model_context_limit"}, "context_limit"),
        ("assistant", 0, None, None, None, None),
    ],
    ids=[
        "endpoint_outage",
        "rejected_request",
        "unexplained_exit",
        "context_overflow",
        "context_overflow_exit_0",
        "completed",
    ],
)
async def test_local_run_reports_how_opencode_ended(
    tmp_path, last_assistant, return_code, status, error, outcome, error_type
) -> None:
    agent = _make_agent(workspace_root=str(tmp_path / "work"))
    with _opencode_exiting(tmp_path, last_assistant, return_code):
        episode = await agent._create_episode(NeMoGymResponseCreateParamsNonStreaming(input="solve"), rollout_id="1-2")

    response = episode.response
    assert response.status == status
    assert (response.error.message if response.error else None) == error
    reported = response.metadata.get("ng_agent_outcome")
    assert (json.loads(reported) if reported else None) == outcome
    [root] = [record for record in _invocations(episode.observations) if record.parent_invocation_id is None]
    assert (root.status, root.error_type) == (status or "completed", error_type)


async def test_a_local_run_that_reaches_its_time_limit_excuses_the_step_it_cut(tmp_path) -> None:
    agent = _make_agent(workspace_root=str(tmp_path / "work"))
    answered = (
        {"role": "assistant", "time": {"created": 1, "completed": 2}},
        [{"type": "step-start"}, {"type": "text", "text": "known"}, {"type": "step-finish"}],
    )
    cut = ({"role": "assistant", "time": {"created": 3}}, [{"type": "step-start"}])
    prepared = _session_db(tmp_path, [("user", [{"type": "text", "text": "solve"}]), answered, cut])

    async def create_process(*args, env, **kwargs):
        database = Path(env["XDG_DATA_HOME"]) / "opencode" / "opencode.db"
        database.parent.mkdir(parents=True)
        database.write_bytes(prepared.read_bytes())
        # The first wait reaches the time limit; the second returns once the process is killed.
        return MagicMock(returncode=-9, communicate=AsyncMock(side_effect=[TimeoutError(), (b"", b"")]))

    trajectory = TrajectoryRecord(task_id="task", rollout_id="rollout")
    with patch("responses_api_agents.opencode_agent.app.asyncio.create_subprocess_exec", side_effect=create_process):
        _, _, _, observations, _ = await agent._run_opencode("solve", None, trajectory=trajectory)

    assert "agent_run_timeout" in {gap.code for gap in observations.gaps}
    assert [turn.source_message_id for turn in trajectory.turns] == ["m1"]
    assert not trajectory.gaps


@pytest.mark.parametrize(
    ("last_assistant", "graded"),
    [(_ENDPOINT_OUTAGE, False), ("assistant", False), (_REJECTED_REQUEST, True), (_CONTEXT_OVERFLOW, True)],
    ids=["endpoint_outage", "unexplained_exit", "rejected_request", "context_overflow"],
)
def test_legacy_recipe_scores_only_runs_the_outcome_policy_grades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, last_assistant: dict | str, graded: bool
) -> None:
    """A run that ends on an endpoint outage or an unexplained exit is not the model's 0: it is never verified."""
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    agent = _local_recipe_agent("opencode_reasoning_gym", MagicMock(spec=ServerClient))
    agent.config.workspace_root = str(tmp_path / "work")
    agent._ensure_local_runtime = AsyncMock()
    agent.server_client.global_config_dict = {"observability_enabled": True}
    agent.server_client.post = _relayed_posts(agent)

    with _opencode_exiting(tmp_path, last_assistant, 1), TestClient(agent.setup_webserver()) as client:
        response = client.post("/run", json=_LEGACY_RUN_BODY.model_dump(mode="json"))

    calls = agent.server_client.post.await_args_list
    verified = [call.kwargs["json"]["response"] for call in calls if call.kwargs["url_path"] == "/verify"]
    if graded:
        assert response.status_code == 200, response.text
        assert [item["status"] for item in verified] == [
            "failed" if last_assistant is _REJECTED_REQUEST else "incomplete"
        ]
    else:
        assert response.status_code == 502, response.text
        assert not verified
        assert response.json()["detail"].startswith(
            "HTTP 503: Service Unavailable" if last_assistant is _ENDPOINT_OUTAGE else "OpenCode exited with code 1"
        )


@pytest.mark.parametrize("agent_type", [OpenCodeAgent, OpenCodeLegacyAgent])
def test_direct_endpoint_cannot_silently_drop_row_effort(agent_type):
    from fastapi.testclient import TestClient

    agent = agent_type(config=_config(openai_base_url="http://model/v1"), server_client=MagicMock(spec=ServerClient))
    segment = encode_model_sampling(ModelCallSampling(reasoning_effort="low"))
    with patch.object(agent, "_ensure_local_runtime", AsyncMock()) as install:
        with TestClient(agent.setup_webserver()) as client:
            response = client.post(f"/ng-sampling/{segment}/v1/responses", json={"input": "task"})
    assert response.status_code == 409, response.text
    assert "model_server" in response.json()["detail"]
    install.assert_not_awaited()


def test_legacy_direct_endpoint_rejects_row_effort_before_seed():
    from fastapi.testclient import TestClient

    agent = OpenCodeLegacyAgent(
        config=_config(openai_base_url="http://model/v1"), server_client=MagicMock(spec=ServerClient)
    )
    body = _LEGACY_RUN_BODY.model_dump(mode="json") | {"_ng_model_sampling": {"reasoning_effort": "low"}}
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/run", json=body)
    assert response.status_code == 409, response.text
    assert "model_server" in response.json()["detail"]
    agent.server_client.post.assert_not_called()


class TestRepoDir:
    def test_creates_configured_repo_dir(self, tmp_path: Path) -> None:
        repo_dir = tmp_path / "nested" / "repo"
        agent = _make_agent(repo_dir=str(repo_dir))

        assert agent._repo_dir(tmp_path / "fallback") == repo_dir
        assert repo_dir.is_dir()

    async def test_preserves_configured_repo_and_cleans_workspace(self, tmp_path: Path) -> None:
        workspace = tmp_path / "workspace"
        repo_dir = tmp_path / "repo"
        process = MagicMock(returncode=0)
        process.communicate = AsyncMock(return_value=(b"", b""))
        agent = _make_agent(repo_dir=str(repo_dir))
        scored = [NeMoGymResponseOutputMessage(id="scored", content=[])]
        create_process = AsyncMock(return_value=process)

        with (
            patch.object(agent, "_workspace_root", return_value=workspace),
            patch(
                "responses_api_agents.opencode_agent.app.asyncio.create_subprocess_exec",
                create_process,
            ),
            patch(
                "responses_api_agents.opencode_agent.app.parse_opencode_session",
                return_value=(scored, {"input_tokens": 1, "output_tokens": 2}),
            ),
            patch(
                "responses_api_agents.opencode_agent.app._parse_opencode_session",
                side_effect=ValueError("invalid observation artifact"),
            ),
        ):
            output, usage, _, observations, _ = await agent._run_opencode(
                "fix the issue",
                None,
                collect_observations=True,
                trajectory=(trajectory := TrajectoryRecord(task_id="task", rollout_id="rollout")),
            )

        assert output == scored
        assert usage == {"input_tokens": 1, "output_tokens": 2}
        command = create_process.await_args.args
        assert "--title" not in command
        assert "agent_artifact_unavailable" in {gap.code for gap in observations.gaps}
        assert "turns_unavailable" in {gap.code for gap in trajectory.gaps}
        assert repo_dir.is_dir()
        assert not workspace.exists()

    @pytest.mark.parametrize("system", ["replacement instruction", ""])
    async def test_replacement_is_an_invocation_override_and_does_not_persist(self, tmp_path: Path, system) -> None:
        repo = tmp_path / "repo"
        configured = {"default_agent": "plan", "agent": {"build": {"temperature": 0.25}}, "tools": {"bash": False}}
        inherited = {"agent": {"build": {"top_p": 0.8}}, "permission": {"edit": "deny"}}
        agent = _make_agent(
            repo_dir=str(repo),
            workspace_root=str(tmp_path / "work"),
            system_prompt_mode="replace",
            opencode_config=configured,
            env={"OPENCODE_CONFIG_CONTENT": json.dumps(inherited)},
        )
        process = MagicMock(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))
        with (
            patch.object(agent, "_ensure_local_runtime", AsyncMock()),
            patch(
                "responses_api_agents.opencode_agent.app.asyncio.create_subprocess_exec", return_value=process
            ) as run,
            patch("responses_api_agents.opencode_agent.app.parse_opencode_session", return_value=([], {})),
        ):
            await agent._run_opencode("user task", system, collect_observations=False)
            first = run.call_args
            assert first.args[-1] == "user task"
            assert first.args[first.args.index("--agent") + 1] == "build"
            override = json.loads(first.kwargs["env"]["OPENCODE_CONFIG_CONTENT"])
            expected = {**inherited, "agent": {"build": {"top_p": 0.8, "prompt": system}}} if system else inherited
            assert override == expected
            assert json.loads((repo / "opencode.json").read_text()) == configured
            agent.config.system_prompt_mode = "append"
            await agent._run_opencode("next task", "next instruction", collect_observations=False)
            assert run.call_args.args[-1] == "next instruction\n\nnext task"
            assert json.loads(run.call_args.kwargs["env"]["OPENCODE_CONFIG_CONTENT"]) == inherited
            assert json.loads((repo / "opencode.json").read_text()) == configured
        assert agent.config.opencode_config == configured


@pytest.mark.parametrize("extra_args", [["--agent", "plan"], ["--agent=plan"], ["--agent", "build"]])
def test_replacement_rejects_explicit_agent_selectors(extra_args) -> None:
    with pytest.raises(ValueError, match="replacement selects the build agent"):
        _config(system_prompt_mode="replace", extra_args=extra_args)
    assert _config(extra_args=extra_args).extra_args == extra_args


@pytest.mark.parametrize("extra_args", [["--agent", "plan"], ["--agent=plan"]])
def test_mutated_replacement_selector_is_rejected_by_the_http_route(extra_args) -> None:
    from fastapi.testclient import TestClient

    agent = _make_agent(extra_args=extra_args)
    agent.config.system_prompt_mode = "replace"
    with patch.object(agent, "_ensure_local_runtime", AsyncMock()) as install:
        with TestClient(agent.setup_webserver()) as client:
            response = client.post("/v1/responses", json={"input": "task"})
    assert response.status_code == 422
    assert "remove --agent from extra_args" in response.json()["detail"]
    install.assert_not_awaited()


async def test_append_keeps_the_explicit_local_agent_selector(tmp_path) -> None:
    agent = _make_agent(workspace_root=str(tmp_path), extra_args=["--agent", "plan"])
    process = MagicMock(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))
    with (
        patch.object(agent, "_ensure_local_runtime", AsyncMock()),
        patch("responses_api_agents.opencode_agent.app.asyncio.create_subprocess_exec", return_value=process) as run,
        patch("responses_api_agents.opencode_agent.app.parse_opencode_session", return_value=([], {})),
    ):
        await agent._run_opencode("user task", None, collect_observations=False)
    assert run.call_args.args[-3:] == ("--agent", "plan", "user task")


@pytest.mark.parametrize("returncode", [None, 0], ids=["exits_during_the_kill", "exited_before_the_kill"])
async def test_timeout_tolerates_a_process_that_has_already_exited(tmp_path, returncode) -> None:
    """OpenCode can exit on its own as the timeout fires, and killing an exited process raises ProcessLookupError.

    The run must still end as a timeout instead of failing with that error.
    """
    agent = _make_agent(workspace_root=str(tmp_path))
    process = MagicMock(returncode=returncode)
    process.communicate = AsyncMock(side_effect=[asyncio.TimeoutError(), (b"", b"")])
    process.kill.side_effect = ProcessLookupError
    with patch("responses_api_agents.opencode_agent.app.asyncio.create_subprocess_exec", return_value=process):
        output, _, _, observations = await agent._run_opencode("user task", None, collect_observations=False)
    assert output == []
    assert [gap.code for gap in observations.gaps] == ["agent_run_timeout"]
    # A process that has not reported an exit is still killed.
    assert process.kill.called == (returncode is None)


async def test_timeout_does_not_wait_for_output_that_a_surviving_process_keeps_open(tmp_path) -> None:
    """A process that OpenCode started can outlive it and keep the output pipes open.

    The read of the remaining output then never ends on its own, so it is bounded, and the run ends as a timeout.
    """
    agent = _make_agent(workspace_root=str(tmp_path))
    reads = 0

    async def communicate():
        nonlocal reads
        reads += 1
        if reads == 1:
            raise asyncio.TimeoutError
        await asyncio.Event().wait()

    process = MagicMock(returncode=None, communicate=communicate)
    # A killed process has an exit code, which makes the run log the remaining error output.
    process.kill.side_effect = lambda: setattr(process, "returncode", -9)
    with (
        patch("responses_api_agents.opencode_agent.app.asyncio.create_subprocess_exec", return_value=process),
        patch("responses_api_agents.opencode_agent.app._TIMEOUT_DRAIN_SECONDS", 0.05),
    ):
        output, _, _, observations = await asyncio.wait_for(
            agent._run_opencode("user task", None, collect_observations=False), timeout=5
        )
    assert reads == 2
    assert output == []
    assert [gap.code for gap in observations.gaps] == ["agent_run_timeout"]


@pytest.mark.parametrize("model_server", [POLICY_REF, None], ids=["gym_model_server", "direct_endpoint"])
async def test_local_run_splits_a_reply_only_when_opencode_calls_a_gym_model_server(tmp_path, model_server) -> None:
    reply = "<think>r</think>\n\n4"
    prepared = _session_db(
        tmp_path,
        [
            ("user", [{"type": "text", "text": "task"}]),
            ("assistant", [{"type": "step-start"}, {"type": "text", "text": reply}, {"type": "step-finish"}]),
        ],
    )
    agent = _make_agent(workspace_root=str(tmp_path / "work"), model_server=model_server)

    async def run_opencode(*args, env, **kwargs):
        # The real CLI persists its session database under XDG_DATA_HOME; both artifact parsers then read it.
        database = Path(env["XDG_DATA_HOME"]) / "opencode" / "opencode.db"
        database.parent.mkdir(parents=True)
        database.write_bytes(prepared.read_bytes())
        return MagicMock(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))

    trajectory = TrajectoryRecord(task_id="task", rollout_id="rollout")
    with (
        patch.object(agent, "_resolve_model_base_url", return_value="http://policy/v1"),
        patch("responses_api_agents.opencode_agent.app.asyncio.create_subprocess_exec", side_effect=run_opencode),
    ):
        output, _, _, observations, _ = await agent._run_opencode(
            "task", None, rollout_id="rollout", collect_observations=True, trajectory=trajectory
        )

    root = next(invocation for invocation in _invocations(observations) if invocation.parent_invocation_id is None)
    assert root.agent_instance.startswith("opencode-agent:")
    [turn] = trajectory.turns
    answers = [part["text"] for item in turn.answer if item["type"] == "message" for part in item["content"]]
    if model_server is not None:
        assert [item.content[0].text for item in output] == ["4"]
        assert [item.type for item in root.conversation if item.type != "message" or item.role != "user"] == [
            "reasoning",
            "message",
        ]
        assert root.conversation[-2].summary[0].text == "r"
        assert root.conversation[-1].content[0].text == "4"
        assert [part["text"] for part in turn.reasoning_content] == ["r"] and answers == ["4"]
    else:
        assert [item.content[0].text for item in output] == [reply]
        assert all(item.type != "reasoning" for item in root.conversation)
        assert root.conversation[-1].content[0].text == reply
        assert turn.reasoning_content is None and answers == [reply]


@pytest.mark.parametrize("mode", ["append", "replace"])
def test_system_prompt_mode_is_validated(mode) -> None:
    assert _config(system_prompt_mode=mode).system_prompt_mode == mode
    with pytest.raises(ValueError, match="system_prompt_mode"):
        _config(system_prompt_mode="invalid")


class TestConfigYaml:
    def test_module_parses(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        compile(app_path.read_text(), str(app_path), "exec")

    @pytest.mark.parametrize("training_capture", [None, False, True])
    def test_config_yaml_parses(self, monkeypatch: pytest.MonkeyPatch, training_capture: bool | None) -> None:
        monkeypatch.chdir(Path(__file__).resolve().parents[3])
        cfg_path = Path(__file__).resolve().parent.parent / "configs" / "opencode_agent.yaml"
        _, configs = GlobalConfigDictParser().load_extra_config_paths([str(cfg_path)])
        data = OmegaConf.to_container(OmegaConf.merge(*configs, {"policy_model_name": "test-model"}), resolve=True)
        assert "opencode_agent" in data
        inner = data["opencode_agent"]["responses_api_agents"]["opencode_agent"]
        if training_capture is not None:
            inner["token_id_capture"] = training_capture
        config = OpenCodeAgentConfig.model_validate(inner | {"host": "localhost", "port": 8000, "name": "opencode"})
        assert config.entrypoint == "app.py"
        assert "execution_mode" not in type(config).model_fields
        assert config.thinking is True
        assert config.timeout == 10800
        assert config.model == "test-model"
        assert config.sandbox_provider is None
        assert config.sandbox_install_timeout_seconds == 600
        assert config.session_close_timeout_seconds == 60
        assert config.resources_server is None
        assert config.model_server.name == "policy_model"
        assert config.opencode_config["permission"]["bash"]["*"] == "allow"
        assert config.opencode_config["permission"]["bash"]["*git submodule update*"] == "deny"
        permission = config.opencode_config["permission"]
        assert [permission[tool] for tool in ("webfetch", "websearch", "skill")] == ["deny"] * 3
        assert list(permission).index("*") < list(permission).index("webfetch")
        assert "tools" not in config.opencode_config

        assert config.token_id_capture is (training_capture is True)
        client = MagicMock(spec=ServerClient)
        client.global_config_dict = {"observability_enabled": True, "token_id_capture": {"enabled": True}}
        agent = OpenCodeAgent(config=config, server_client=client)
        capture_path = "/training-token-capture" if training_capture else ""
        assert (
            agent.base_url_for_run("http://model", {"_ng_task_index": 0, "_ng_rollout_index": 0})
            == f"http://model/ng-rollout/0-0{capture_path}"
        )


@pytest.mark.parametrize(
    "exit_code,status", [(0, "completed"), (7, "failed"), (-15, "failed"), (None, "unknown"), (True, "unknown")]
)
@pytest.mark.parametrize("sandboxed", [False, True])
def test_bash_exit_code_is_execution_outcome(
    tmp_path: Path, exit_code: int | None, status: str, sandboxed: bool
) -> None:
    from responses_api_agents.opencode_sandboxed_agent.app import parse_opencode_observations

    db = _session_db(
        tmp_path,
        [
            (
                "assistant",
                [
                    {
                        "type": "tool",
                        "callID": "shell",
                        "tool": "bash",
                        "state": {
                            "status": "completed",
                            "input": {"command": "exit 7"},
                            "output": "stdout",
                            "metadata": {"exit": exit_code},
                        },
                    }
                ],
            )
        ],
    )
    parser = parse_opencode_observations if sandboxed else _parse_opencode_session
    bundle = parser(db, "fallback", **({} if sandboxed else {"observation_schema_version": "2.0"}))
    tool = _tool_calls(bundle)[0]
    assert tool.status == status
    assert tool.error_type == ("tool_error" if status == "failed" else None)
    assert any(gap.code == "tool_outcome_unavailable" for gap in bundle.gaps) == (status == "unknown")


_SHELL_TIMEOUT = (
    "\n\n<shell_metadata>\nshell tool terminated command after exceeding timeout 120000 ms. If this command is "
    "expected to take longer and is not waiting for interactive input, retry with a larger timeout value in "
    "milliseconds.\n</shell_metadata>"
)
_SHELL_ABORT = "\n\n<shell_metadata>\nUser aborted the command\n</shell_metadata>"


@pytest.mark.parametrize(
    "output,compacted,status,error_type",
    [
        ("partial" + _SHELL_TIMEOUT, False, "timeout", "tool_timeout"),
        ("partial" + _SHELL_TIMEOUT, True, "timeout", "tool_timeout"),
        ("partial" + _SHELL_ABORT, False, "cancelled", "tool_aborted"),
        (_SHELL_TIMEOUT + "\nlater output", False, "unknown", None),
        ("echo shell tool terminated command after exceeding timeout 5 ms.", False, "unknown", None),
    ],
)
@pytest.mark.parametrize("sandboxed", [False, True])
def test_bash_null_exit_takes_opencode_termination_report(
    tmp_path: Path, output: str, compacted: bool, status: str, error_type: str | None, sandboxed: bool
) -> None:
    from responses_api_agents.opencode_sandboxed_agent.app import parse_opencode_observations

    state = {"status": "completed", "input": {"command": "sleep 999"}, "output": output, "metadata": {"exit": None}}
    if compacted:
        state["time"] = {"start": 1, "end": 2, "compacted": 3}
    db = _session_db(tmp_path, [("assistant", [{"type": "tool", "callID": "shell", "tool": "bash", "state": state}])])
    parser = parse_opencode_observations if sandboxed else _parse_opencode_session
    bundle = parser(db, "fallback", **({} if sandboxed else {"observation_schema_version": "2.0"}))
    tool = _tool_calls(bundle)[0]
    assert (tool.status, tool.error_type) == (status, error_type)
    assert any(gap.code == "tool_outcome_unavailable" for gap in bundle.gaps) == (status == "unknown")
    outputs = [item.output for item in _invocations(bundle)[0].conversation if item.type == "function_call_output"]
    assert outputs == ["[Old tool result content cleared]" if compacted else output]


@pytest.mark.parametrize("sandboxed", [False, True])
def test_interrupted_tools_keep_only_the_output_opencode_recorded(tmp_path: Path, sandboxed: bool) -> None:
    from responses_api_agents.opencode_sandboxed_agent.app import parse_opencode_observations

    def tool(call_id: str, name: str, state: dict) -> dict:
        return {"type": "tool", "callID": call_id, "tool": name, "state": {"input": {}, **state}}

    db = _session_db(
        tmp_path,
        [
            (
                "assistant",
                [
                    tool("running", "bash", {"status": "running", "metadata": {"output": "line 1\n"}}),
                    tool("pending", "task", {"status": "pending", "metadata": {"model": "policy"}}),
                    tool(
                        "aborted",
                        "bash",
                        {
                            "status": "error",
                            "error": "Tool execution aborted",
                            "metadata": {"interrupted": True, "output": "streamed"},
                        },
                    ),
                    tool("failed", "read", {"status": "error", "error": "ENOENT"}),
                ],
            )
        ],
    )
    parser = parse_opencode_observations if sandboxed else _parse_opencode_session
    bundle = parser(db, "fallback", **({} if sandboxed else {"observation_schema_version": "2.0"}))
    outcomes = {
        tool.native_tool_call_id or tool.tool_call_id: (tool.status, tool.error_type) for tool in _tool_calls(bundle)
    }
    assert outcomes == {
        "running": ("incomplete", None),
        "pending": ("incomplete", None),
        "aborted": ("cancelled", "tool_aborted"),
        "failed": ("failed", "tool_error"),
    }
    native_ids = {tool.tool_call_id: tool.native_tool_call_id or tool.tool_call_id for tool in _tool_calls(bundle)}
    outputs = {
        native_ids[item.call_id]: item.output
        for item in _invocations(bundle)[0].conversation
        if item.type == "function_call_output"
    }
    assert outputs == {"running": "line 1\n", "aborted": "streamed", "failed": "ENOENT"}
    gaps = {(gap.code, gap.detail) for gap in bundle.gaps if gap.code.startswith("tool_output")}
    assert gaps == {("tool_output_partial", "running"), ("tool_output_unavailable", "pending")}


@pytest.mark.parametrize("sandboxed", [False, True])
@pytest.mark.parametrize("child_completed", [False, True])
@pytest.mark.parametrize(
    "name,state,tool_status,error_type,child_status,output",
    [
        (
            "task",
            {
                "status": "error",
                "error": "Tool execution aborted",
                "metadata": {"interrupted": True, "output": "partial"},
            },
            "cancelled",
            "tool_aborted",
            "incomplete",
            "partial",
        ),
        (
            "bash",
            {"status": "completed", "output": "partial" + _SHELL_TIMEOUT, "metadata": {"exit": None}},
            "timeout",
            "tool_timeout",
            "incomplete",
            "partial" + _SHELL_TIMEOUT,
        ),
        ("task", {"status": "error", "error": "failed"}, "failed", "tool_error", "failed", "failed"),
        ("task", {"status": "completed", "output": "done"}, "completed", None, "completed", "done"),
        (
            "task",
            {"status": "running", "metadata": {"output": "partial"}},
            "incomplete",
            None,
            "incomplete",
            "partial",
        ),
        (
            "task",
            {"status": "pending", "metadata": {"output": "partial"}},
            "incomplete",
            None,
            "incomplete",
            "partial",
        ),
        (
            "bash",
            {"status": "completed", "output": "partial", "metadata": {"exit": None}},
            "unknown",
            None,
            "unknown",
            "partial",
        ),
    ],
)
def test_child_invocation_fallback_preserves_tool_outcome(
    tmp_path, sandboxed, child_completed, name, state, tool_status, error_type, child_status, output
):
    from responses_api_agents.opencode_sandboxed_agent.app import parse_opencode_observations

    state = {**state, "input": {}, "metadata": {**state.get("metadata", {}), "sessionId": "child"}}
    messages = [
        ("root", "assistant", [{"type": "tool", "callID": "spawn", "tool": name, "state": state}]),
        ("child", "user", [{"type": "text", "text": "work"}]),
    ]
    if child_completed:
        messages.append(("child", "assistant", [{"type": "text", "text": "done"}]))
    db = _session_db(tmp_path, messages, sessions=[("root", None), ("child", "root")])
    parser = parse_opencode_observations if sandboxed else _parse_opencode_session
    bundle = parser(db, "fallback", **({} if sandboxed else {"observation_schema_version": "2.0"}))
    invocations = {item.invocation_id: item for item in _invocations(bundle)}
    assert invocations["child"].status == ("completed" if child_completed else child_status)
    assert invocations["child"].spawned_by_tool_call_id == ("spawn" if sandboxed else "call:p0")
    tool = _tool_calls(bundle)[0]
    assert (tool.status, tool.error_type) == (tool_status, error_type)
    assert [item.output for item in invocations["root"].conversation if item.type == "function_call_output"] == [
        output
    ]


@pytest.mark.parametrize("override", [{}, {"interleaved": True}])
def test_gym_provider_without_interleaved_field_keeps_only_an_override(override: dict) -> None:
    agent = _make_agent(
        model="policy",
        model_server=ModelServerRef(type="responses_api_models", name="policy"),
        opencode_config={"provider": {"nemo": {"models": {"policy": override}}}},
        interleaved_reasoning_field=None,
    )
    with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
        config = agent._build_opencode_config("1-2")
    model = config["provider"]["nemo"]["models"]["policy"]
    if override:
        assert model["interleaved"] is True
    else:
        assert "interleaved" not in model


@pytest.mark.parametrize("override,expected", [({}, {"field": "reasoning_content"}), ({"interleaved": True}, True)])
def test_gym_provider_preserves_interleaved_override(override: dict, expected: dict | bool) -> None:
    agent = _make_agent(
        model="policy",
        model_server=ModelServerRef(type="responses_api_models", name="policy"),
        opencode_config={"provider": {"nemo": {"models": {"policy": override}}}},
    )
    with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
        config = agent._build_opencode_config("1-2")
    assert config["provider"]["nemo"]["models"]["policy"]["interleaved"] == expected


@pytest.mark.parametrize("override,expected", [({}, {"field": "reasoning"}), ({"interleaved": True}, True)])
def test_gym_provider_uses_custom_interleaved_field_and_preserves_override(
    override: dict, expected: dict | bool
) -> None:
    agent = _make_agent(
        model="policy",
        model_server=ModelServerRef(type="responses_api_models", name="policy"),
        opencode_config={"provider": {"nemo": {"models": {"policy": override}}}},
        interleaved_reasoning_field="reasoning",
    )
    with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
        config = agent._build_opencode_config("1-2")
    assert config["provider"]["nemo"]["models"]["policy"]["interleaved"] == expected


@pytest.mark.parametrize("budget,expected", [(None, 1800), ("12.5", 12.5), ("3600", 1800), ("invalid", 1800)])
async def test_task_timeout_reaches_local_subprocess_wait(tmp_path: Path, budget: str | None, expected: float) -> None:
    agent = _make_agent(timeout=1800, workspace_root=str(tmp_path))
    body = NeMoGymResponseCreateParamsNonStreaming(
        input="task", metadata=None if budget is None else {"agent_timeout_sec": budget}
    )
    process = MagicMock(returncode=0)
    process.communicate = AsyncMock(return_value=(b"", b""))
    module = "responses_api_agents.opencode_agent.app"
    with (
        patch(f"{module}.asyncio.create_subprocess_exec", AsyncMock(return_value=process)),
        patch(f"{module}.asyncio.wait_for", wraps=asyncio.wait_for) as wait,
    ):
        episode = await agent._create_episode(body, collect_observations=False)
    wait.assert_awaited_once()
    assert wait.await_args.kwargs["timeout"] == expected
    assert episode.response.metadata == {"agent_timeout_sec": str(float(expected))}
    assert agent.config.timeout == 1800


def _token_entry(
    call_id: str,
    prompt: list[int],
    gen: list[int],
    item: dict,
    *,
    parent_call_id: str | None = None,
    response_id: str | None = None,
) -> TokenEntry:
    entry = TokenEntry(
        capture_key="r",
        model_call_id=call_id,
        prompt_token_ids=prompt,
        generation_token_ids=gen,
        generation_log_probs=[-0.1] * len(gen),
        output_items=[item],
        token_item_index=0,
        response_id=response_id,
    )
    status = ParentResolutionStatus.RESOLVED if parent_call_id else ParentResolutionStatus.ROOT
    stamp_lineage(entry, parent_call_id, parent_resolution=status)
    return entry


@pytest.mark.parametrize(("placeholder_tool", "attributed"), [("exec_command", True), ("apply_patch", False)])
def test_session_ending_on_an_unavailable_tool_attributes_the_served_call(
    placeholder_tool: str, attributed: bool
) -> None:
    """OpenCode exports a final call to a tool it does not offer as its `invalid` tool followed by the error.

    Token capture still names the served call as the rollout's terminal call when the placeholder names the served
    tool, so an auxiliary root does not mask the rollout.
    """
    unavailable = {"tool": placeholder_tool, "error": "unavailable"}
    export = {
        "messages": [
            {"info": {"role": "user"}, "parts": [{"type": "text", "text": "do it"}]},
            {"info": {"role": "assistant"}, "parts": [{"type": "step-start"}, {"type": "text", "text": "plan"}]},
            {
                "info": {"role": "assistant"},
                "parts": [
                    {"type": "step-start"},
                    {
                        "type": "tool",
                        "callID": "chatcmpl-tool-b",
                        "tool": "invalid",
                        "state": {"status": "error", "input": unavailable, "error": "unavailable"},
                    },
                ],
            },
        ]
    }
    output = _make_agent()._session_output(export, AgentObservationBundle(source="opencode"))
    response = {"id": "resp_minted_by_the_agent", "output": [item.model_dump() for item in output]}
    assert [item["type"] for item in response["output"]] == ["message", "function_call", "function_call_output"]

    plan = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "plan", "annotations": []}],
    }
    served = {
        "type": "function_call",
        "call_id": "chatcmpl-tool-b",
        "name": "exec_command",
        "arguments": '{"cmd": "ls"}',
    }
    title = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Title", "annotations": []}],
    }
    entries = [
        _token_entry("a", [1, 2], [3], plan),
        _token_entry("b", [1, 2, 3, 4], [5], served, parent_call_id="a"),
        _token_entry("aux", [90, 91], [92], title, response_id="resp_aux"),
    ]
    verdict = resolve_terminal(entries, response)
    built = _assemble("r", entries, "prefix_merging", "m", verified_response=response)
    if attributed:
        assert (verdict.model_call_id, verdict.method) == ("b", "item_id")
        assert built[MASK_SAMPLE_KEY] is False
    else:
        assert not verdict.attributed and "item_id_content_mismatch" in verdict.reason
        assert built[MASK_SAMPLE_KEY] is True


@pytest.mark.parametrize(("auxiliary", "later_step"), [("title", False), ("4", False), ("4", True)])
async def test_split_reply_delivers_the_scored_root(tmp_path, auxiliary, later_step):
    reply = "<think>r</think>\n\n4"
    parts = [{"type": "text", "text": reply}]
    if later_step:
        parts.extend(
            [{"type": "step-finish"}, {"type": "step-start"}, {"type": "text", "text": "<think>later</think>"}]
        )
    db = _session_db(tmp_path, [("assistant", parts)])
    agent = _make_agent(workspace_root=str(tmp_path / "work"), model_server=POLICY_REF, token_id_capture=True)
    agent.server_client.global_config_dict = {"token_id_capture": {"enabled": True}}

    async def run_opencode(*args, env, **kwargs):
        database = Path(env["XDG_DATA_HOME"]) / "opencode" / "opencode.db"
        database.parent.mkdir(parents=True)
        database.write_bytes(db.read_bytes())
        return MagicMock(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))

    with (
        patch.object(agent, "_resolve_model_base_url", return_value="http://policy/v1"),
        patch("responses_api_agents.opencode_agent.app.asyncio.create_subprocess_exec", side_effect=run_opencode),
    ):
        episode = await agent._create_episode(
            NeMoGymResponseCreateParamsNonStreaming(input="task"), rollout_id="r", collect_observations=False
        )
    response = episode.response.model_dump(mode="json")
    assert [i["content"][0]["text"] for i in response["output"]] == ["4"]
    entries = [
        _token_entry("aux", [1], [2], {"role": "assistant", "content": auxiliary}),
        _token_entry("scored", [3], [4], {"role": "assistant", "content": reply}),
    ]
    built = _assemble("r", entries, "prefix_merging", "m", verified_response=response)
    attribution = built["metrics"]["terminal_attribution"]
    assert attribution["call_id"] == "scored", attribution
    assert attribution["chain"] == "delivered" and not built[MASK_SAMPLE_KEY]
    assert [item["generation_token_ids"] for item in built["rebuilt_response"]["output"]] == [[4]]


@pytest.mark.parametrize(
    ("parts", "unknown_source"),
    [
        (
            [
                {"type": "text", "text": "earlier"},
                {"type": "step-start"},
                {"type": "text", "text": "<think>r</think>"},
            ],
            False,
        ),
        ([{"type": "text", "text": GYM_REPLY}, {"type": "text", "text": GYM_REPLY}], True),
        ([EARLIER_TURNS[1][1], {"type": "text", "text": GYM_REPLY}], True),
        ([{"type": "text", "text": " <think>literal</think>"}], False),
    ],
    ids=["next-step-without-answer", "two-text-parts", "tool-and-text", "literal"],
)
def test_only_a_complete_split_text_step_supplies_attribution(tmp_path, parts, unknown_source) -> None:
    db = _session_db(tmp_path, [("assistant", parts)])
    metadata = {}
    output, _ = parse_opencode_session(db, gym_reasoning=True, terminal_metadata=metadata)
    host = output, metadata
    export = {"messages": [{"info": {"role": "assistant"}, "parts": parts}]}
    metadata = {}
    output = _make_agent(model_server=POLICY_REF)._session_output(
        export, AgentObservationBundle(source="opencode"), terminal_metadata=metadata
    )
    for items, hint in (host, (output, metadata)):
        if not unknown_source:
            assert items and not hint
            continue
        bare = _token_entry("bare", [1], [2], {"role": "assistant", "content": "the answer is 4"})
        fragment = _token_entry("fragment", [3], [4], {"role": "assistant", "content": GYM_REPLY})
        response = {"output": [i.model_dump() for i in items], **hint}
        built = _assemble("r", [bare, fragment], "prefix_merging", "m", verified_response=response)
        attribution = built["metrics"]["terminal_attribution"]
        assert "terminal_text_source_unknown" in attribution["reason"]
        assert attribution["call_id"] is None and built[MASK_SAMPLE_KEY]


_TAGGED_FOUR = {"type": "text", "text": "<think>r</think>\n\n4"}
_REASON_ONLY = {"type": "text", "text": "<think>r</think>"}
_PLAIN_FOUR = {"type": "text", "text": "4"}


@pytest.mark.parametrize(
    ("parts", "other_text", "winner"),
    [
        pytest.param([_REASON_ONLY, _PLAIN_FOUR], "4", None, id="split-fragment"),
        pytest.param([_REASON_ONLY, {"type": "step-finish"}, _PLAIN_FOUR], "4", "other", id="plain-next-step"),
        pytest.param([{**_TAGGED_FOUR, "synthetic": True}], "4", None, id="synthetic-answer"),
        pytest.param([{**_TAGGED_FOUR, "ignored": True}], "4", None, id="ignored-answer"),
        pytest.param([{**_REASON_ONLY, "synthetic": True}, _TAGGED_FOUR], "4", "tagged", id="synthetic-neighbor"),
        pytest.param([{"type": "retry"}, _TAGGED_FOUR], "title", "tagged", id="retry"),
        pytest.param([{"type": "unrecognized"}, _TAGGED_FOUR], "title", None, id="unknown-part"),
        pytest.param([{"type": "text", "text": ""}, _TAGGED_FOUR], "4", "tagged", id="empty-prefix"),
        pytest.param([{"type": ["bad"]}, _TAGGED_FOUR], "4", None, id="malformed-type"),
        pytest.param([{"type": "text", "text": " "}, _TAGGED_FOUR], "4", None, id="space-prefix"),
        pytest.param([{"type": "text"}, _TAGGED_FOUR], "4", None, id="missing-text"),
    ],
)
@pytest.mark.parametrize("parser", ["host", "session"])
def test_attribution_uses_only_model_text_from_the_scored_step(
    tmp_path: Path, parser: str, parts: list[dict], other_text: str, winner: str | None
) -> None:
    step = [{"type": "step-start"}, *parts, {"type": "step-finish"}]
    if parser == "host":
        db = _session_db(tmp_path, [("assistant", step)])

        def parse(collector):
            return parse_opencode_session(db, gym_reasoning=True, terminal_metadata=collector)[0]
    else:
        export = {"messages": [{"info": {"role": "assistant"}, "parts": step}]}
        agent = _make_agent(model_server=POLICY_REF)

        def parse(collector):
            return agent._session_output(
                export, AgentObservationBundle(source="opencode"), terminal_metadata=collector
            )

    uncaptured = parse(None)
    assert uncaptured[-1].type == "message" and uncaptured[-1].content[0].text == "4"
    hint = {}
    output = parse(hint)
    assert [item.model_dump(exclude={"id"}) for item in output] == [
        item.model_dump(exclude={"id"}) for item in uncaptured
    ]
    entries = [
        _token_entry("other", [1], [2], {"role": "assistant", "content": other_text}),
        _token_entry("tagged", [3], [4], {"role": "assistant", "content": _TAGGED_FOUR["text"]}),
    ]
    response = {"output": [item.model_dump() for item in output], **hint}
    built = _assemble("r", entries, "prefix_merging", "m", verified_response=response)
    attribution = built["metrics"]["terminal_attribution"]
    assert attribution["call_id"] == winner, attribution
    if winner is None:
        assert "terminal_text_source_unknown" in attribution["reason"]
        assert built[MASK_SAMPLE_KEY] and attribution["chain"] != "delivered"
    else:
        assert not built[MASK_SAMPLE_KEY] and attribution["chain"] == "delivered"
        tokens = [item["generation_token_ids"] for item in built["rebuilt_response"]["output"]]
        assert tokens == ([[4]] if winner == "tagged" else [[2]])


def test_untranslated_opencode2_content_prevents_split_reply_attribution(tmp_path):
    from responses_api_agents.opencode_agent.tests.test_opencode2_store import ROOT, assistant, conversation

    content = [_TAGGED_FOUR, {"type": "unknown"}]
    export, _, _ = conversation(tmp_path, [(ROOT, "msg_a", *assistant(3, content))])
    assert export["messages"][0]["info"]["untranslatedContent"] is True
    host, session = {}, {}
    local, _ = parse_opencode_session(tmp_path / "sessions.db", gym_reasoning=True, terminal_metadata=host)
    remote = _make_agent(model_server=POLICY_REF)._session_output(
        export, AgentObservationBundle(source="opencode"), terminal_metadata=session
    )
    for items, hint in ((local, host), (remote, session)):
        assert items[-1].content[0].text == "4"
        entries = [
            _token_entry("bare", [1], [2], {"role": "assistant", "content": "4"}),
            _token_entry("fragment", [3], [4], {"role": "assistant", "content": _TAGGED_FOUR["text"]}),
        ]
        response = {"output": [item.model_dump() for item in items], **hint}
        built = _assemble("r", entries, "prefix_merging", "m", verified_response=response)
        attribution = built["metrics"]["terminal_attribution"]
        assert "terminal_text_source_unknown" in attribution["reason"]
        assert attribution["call_id"] is None and built[MASK_SAMPLE_KEY]
