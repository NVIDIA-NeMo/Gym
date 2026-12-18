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

import json

import pytest
from tau2.data_model.message import AssistantMessage, Message, MultiToolMessage, ToolCall, ToolMessage, UserMessage
from tau2.data_model.simulation import SimulationRun, TerminationReason

from nemo_gym.rollouts.trajectory_builder import _build_trajectory_record
from responses_api_agents.tau2.observability import build_tool_observations


def request(owner: str = "assistant", call_id: str = "call-1") -> AssistantMessage | UserMessage:
    cls = AssistantMessage if owner == "assistant" else UserMessage
    return cls(role=owner, tool_calls=[ToolCall(id=call_id, name="lookup", arguments={"query": "x"}, requestor=owner)])


def output(owner: str = "assistant", call_id: str = "call-1", **kwargs) -> ToolMessage:
    return ToolMessage(role="tool", id=call_id, requestor=owner, **({"content": "result"} | kwargs))


def trajectory(messages: list[Message]):
    result = SimulationRun(
        id="simulation",
        task_id="task",
        start_time="2026-10-08T10:00:00",
        end_time="2026-10-08T10:00:01",
        duration=1,
        num_steps=len(messages),
        termination_reason=TerminationReason.USER_STOP,
        messages=messages,
    )
    original = result.model_dump()
    bundle = build_tool_observations(result)
    assert result.model_dump() == original
    return _build_trajectory_record(
        {"_ng_task_index": 0, "_ng_rollout_index": 0}, {"ng_agent_observations": bundle.model_dump(mode="json")}
    )


def test_both_participants_can_use_the_same_tool_id() -> None:
    record = trajectory([request(), output(content="policy"), request("user"), output("user", content="simulator")])
    tools = {tool.invocation_id: tool for tool in record.tool_calls}
    assert tools["simulation:agent"].output == "policy"
    assert tools["simulation:user_simulator"].output == "simulator"
    assert len(record.invocations) == 2
    for invocation in record.invocations:
        assert invocation.parent_invocation_id is None
        assert invocation.status == "unknown"
        assert invocation.model_calls == []
        call = invocation.conversation[0]
        assert call.call_id == "call-1"
        assert call.name == "lookup"
        assert json.loads(call.arguments) == {"query": "x"}


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("content", ["result", "", None])
def test_native_outcome_and_output_without_fabricated_timing(failed: bool, content: str | None) -> None:
    record = trajectory([request(), output(error=failed, content=content)])
    (tool,) = record.tool_calls
    assert tool.output == content
    assert tool.status == ("failed" if failed else "completed")
    assert tool.started_at is tool.completed_at is tool.duration_ms is tool.timing_source is None
    assert tool.tool_name == "lookup"


@pytest.mark.parametrize(
    "messages",
    [
        [request()],
        [output()],
        [request(), request(), output()],
        [request(), output(), output()],
        [output(), request()],
        [request(call_id=""), output(call_id="")],
        [request(), output("user")],
    ],
)
def test_missing_or_ambiguous_joins_leave_explicit_gaps(messages: list[Message]) -> None:
    record = trajectory(messages)
    assert record.tool_calls == []
    assert any(gap.code in {"tau_tool_join_unavailable", "tau_tool_result_missing"} for gap in record.gaps)


def test_parallel_tool_outputs_keep_native_ids() -> None:
    first = request()
    first.tool_calls.append(ToolCall(id="call-2", name="other", arguments={}))
    record = trajectory(
        [
            first,
            MultiToolMessage(role="tool", tool_messages=[output(call_id="call-2", error=True), output()]),
        ]
    )
    assert {tool.tool_call_id: tool.status for tool in record.tool_calls} == {
        "call-1": "completed",
        "call-2": "failed",
    }


def test_conflicting_requestor_does_not_attribute_execution_to_policy() -> None:
    message = request()
    message.tool_calls[0].requestor = "user"
    record = trajectory([message, output("user")])
    assert not record.tool_calls
    assert any(gap.code == "tau_tool_requestor_mismatch" for gap in record.gaps)
