# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from responses_api_agents.claweval_agent.mcp_http import dispatch
from responses_api_agents.claweval_agent.mcp_server import MediaServer
from responses_api_agents.codex_agent.observability import parse_codex_observations
from responses_api_models.vllm_model.app import _ImageHistoryMiddleware, _limit_image_history


def test_claw_image_history_retains_recent_images_and_native_media():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}
    video = {"type": "video_url", "video_url": {"url": "https://example.com/video"}}
    text = {"type": "text", "text": "caption"}
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": [image, text]},
        {"role": "assistant", "content": "first"},
        {"role": "tool", "content": [image, video, text]},
        {"role": "assistant", "content": "second"},
        {"role": "tool", "content": [image, text]},
        {"role": "assistant", "content": "third"},
        {"role": "assistant", "content": "fourth"},
        {"role": "tool", "content": [image]},
    ]
    _limit_image_history(messages, 3, 1)
    assert messages[1]["content"] == [text]
    assert messages[3]["content"] == [video, text]
    assert messages[5]["content"] == [
        {"type": "text", "text": "[Image dropped: conversation image limit reached]"},
        text,
    ]
    assert messages[8]["content"] == [image]


@pytest.mark.asyncio
async def test_claw_image_history_route_preserves_capture_and_sampling_prefix():
    routed = []

    async def capture(scope, receive, send):
        routed.append(scope)

    middleware = _ImageHistoryMiddleware(capture)
    prefix = "/ng-rollout/0-0/training-token-capture/ng-sampling/null"
    path = f"{prefix}/v1/ng-image-history/3/256/responses"
    await middleware({"type": "http", "path": path}, None, None)
    await middleware({"type": "http", "path": f"{prefix}/v1/responses"}, None, None)
    assert routed[0]["path"] == routed[1]["path"] == f"{prefix}/v1/responses"
    assert routed[0]["state"]["image_history_limits"] == (3, 256)
    assert "state" not in routed[1]


@pytest.mark.parametrize("failed", [True, False])
def test_codex_claw_mcp_native_outcome(failed):
    def record(kind, payload):
        return json.dumps({"timestamp": "2026-12-03T12:00:00Z", "type": kind, "payload": payload})

    transcript = "\n".join(
        [
            record(
                "response_item",
                {"type": "function_call", "name": "mcp__claw__ReadMedia", "call_id": "call1", "arguments": "{}"},
            ),
            record(
                "event_msg",
                {
                    "type": "item_completed",
                    "item": {"type": "McpToolCall", "id": "call1", "status": "failed" if failed else "completed"},
                },
            ),
            record("response_item", {"type": "function_call_output", "call_id": "call1", "output": "result"}),
        ]
    )
    bundle = parse_codex_observations(transcript, "root", returncode=0, timed_out=False)
    tool = next(record for record in bundle.records if record.kind == "tool_call")
    assert tool.status == ("failed" if failed else "completed")
    assert not any(gap.code == "tool_outcome_unavailable" for gap in bundle.gaps)


def test_claw_web_search_is_only_exposed_to_tasks_with_a_grant(monkeypatch):
    media = MediaServer()
    tool = {"name": "web_search", "description": "Search", "inputSchema": {"type": "object"}}
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    assert "web_search" not in {spec["name"] for spec in dispatch(media, request)["result"]["tools"]}
    tools = dispatch(media, request, web_real_tools=(tool,))["result"]["tools"]
    assert tool in tools
    search = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "web_search", "arguments": {"query": "test"}},
    }
    invocations = []

    def provider(base, name, arguments):
        invocations.append((base, name, arguments))
        return {"isError": False, "content": [{"type": "text", "text": "results"}]}

    from responses_api_agents.claweval_agent import mcp_http

    monkeypatch.setattr(mcp_http, "_web_real_call", provider)
    monkeypatch.setattr(media, "_write_metrics", lambda: None)
    assert dispatch(media, search)["result"]["isError"] is True
    assert not invocations
    assert (
        dispatch(media, search, web_real_base="http://localhost:8080", web_real_tools=(tool,))["result"]["isError"]
        is False
    )
    assert invocations == [("http://localhost:8080", "web_search", {"query": "test"})]


def test_native_grader_counts_failed_calls_and_recovery(tmp_path, monkeypatch):
    pytest.importorskip("claw_eval")
    from claw_eval.graders.base import AbstractGrader

    from nemo_gym.trajectory.atif_export import transcript_to_atif
    from responses_api_agents.claweval_agent import judge_transport

    monkeypatch.setitem(__import__("sys").modules, "judge_transport", judge_transport)
    from responses_api_agents.claweval_agent.judge_claweval import load_grade_trace

    transcript = []
    for tool_id in ("first", "retry"):
        transcript += [
            {"type": "function_call", "name": "mcp__claw__ReadMedia", "call_id": tool_id, "arguments": "{}"},
            {"type": "function_call_output", "call_id": tool_id, "output": '{"sample": true}'},
        ]
    trajectory = transcript_to_atif(
        "Inspect the media",
        transcript,
        session_id="fixture",
        agent_name="agent",
        agent_version="1",
        model_name="model",
    )
    path = tmp_path / "trajectory.json"
    outcomes = [{"call_ids": ["first"], "status": "failed"}, {"call_ids": ["retry"], "status": "completed"}]
    trajectory.extra["nemo_gym"]["tool_outcomes"] = outcomes
    path.write_text(trajectory.model_dump_json())
    messages, dispatches = load_grade_trace(path)
    assert [dispatch.tool_use_id for dispatch in dispatches] == ["first", "retry"]
    assert [dispatch.tool_name for dispatch in dispatches] == ["ReadMedia", "ReadMedia"]
    assert dispatches[1].response_body == {"sample": True}
    assert [dispatch.response_status for dispatch in dispatches] == [400, 200]
    assert messages[-1].message.content[-1].is_error is False
    assert AbstractGrader.compute_robustness(dispatches[:1]) == 0.0
    assert AbstractGrader.compute_robustness(dispatches) == 1.0
    outcomes.pop()
    path.write_text(trajectory.model_dump_json())
    with pytest.raises(ValueError, match="no conclusive harness outcome"):
        load_grade_trace(path)
