# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from nemo_fabric import Fabric
from omegaconf import OmegaConf

from nemo_gym.client import ServerClient
from nemo_gym.config import (
    OBSERVABILITY_ENABLED_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    SKILLS_REF_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    ModelServerRef,
    ResourcesServerRef,
)
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.rollouts import enrich_run_result, read_rollout_timing
from responses_api_agents.nemo_fabric_agent.app import (
    NeMoFabricAgent,
    NeMoFabricAgentConfig,
    NeMoFabricAgentRunRequest,
    NeMoFabricAgentVerifyResponse,
    _atif_output_items,
    _atif_trajectories,
    _content_text,
    _extract_request_input,
    _fabric_output_items,
    _mapping,
    _normalized_usage,
    _skill_paths,
    _turns_used,
    _usage_value,
)


def _config(**kwargs) -> NeMoFabricAgentConfig:
    kwargs.setdefault("resources_server", ResourcesServerRef(type="resources_servers", name="resources"))
    kwargs.setdefault("model_server", ModelServerRef(type="responses_api_models", name="policy_model"))
    kwargs.setdefault("adapter_id", "nvidia.fabric.hermes")
    kwargs.setdefault("model_provider", "openai")
    kwargs.setdefault("model", "gym-policy-model")
    return NeMoFabricAgentConfig(host="0.0.0.0", port=8080, entrypoint="", name="fabric", **kwargs)


def _agent(**kwargs) -> NeMoFabricAgent:
    return NeMoFabricAgent(config=_config(**kwargs), server_client=MagicMock(spec=ServerClient))


class _FakeHttpResponse:
    ok = True

    def __init__(self, payload: dict, cookies: dict | None = None, headers: dict | None = None) -> None:
        self.payload = payload
        self.cookies = cookies or {}
        self.headers = headers or {}

    async def read(self) -> bytes:
        import orjson

        return orjson.dumps(self.payload)


class _FakeOutput(dict):
    def to_mapping(self) -> dict:
        return dict(self)


class _FakeResult:
    status = "succeeded"
    error = None

    def __init__(self) -> None:
        self.output = _FakeOutput(
            response="fabric answer",
            model="gym-policy-model",
            api_calls=2,
            usage={"input_tokens": 3, "output_tokens": 4, "cached_input_tokens": 1},
        )

    def to_mapping(self) -> dict:
        return {
            "status": self.status,
            "output": dict(self.output),
            "request_id": "request-1",
        }


def test_extract_request_input_keeps_multiturn_messages_structured() -> None:
    body = NeMoGymResponseCreateParamsNonStreaming.model_validate(
        {
            "input": [
                {"role": "system", "content": "system", "type": "message"},
                {"role": "user", "content": "old", "type": "message"},
                {"role": "developer", "content": "developer", "type": "message"},
                {"role": "user", "content": "latest", "type": "message"},
            ]
        }
    )

    request_input, instructions = _extract_request_input(body.input)
    assert [message["role"] for message in request_input] == ["user", "user"]
    assert instructions == "system\n\ndeveloper"


def test_extract_request_input_preserves_function_call_replay() -> None:
    body = NeMoGymResponseCreateParamsNonStreaming.model_validate(
        {
            "input": [
                {"type": "function_call", "call_id": "call-1", "name": "lookup", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call-1", "output": "result"},
            ]
        }
    )

    request_input, instructions = _extract_request_input(body.input)
    assert [item["type"] for item in request_input] == ["function_call", "function_call_output"]
    assert instructions is None


def test_content_and_response_normalizers_handle_generic_values() -> None:
    part = MagicMock(text="object")

    assert _content_text(None) == ""
    assert _content_text([{"text": "dict"}, part, {"ignored": True}]) == "dictobject"
    assert _extract_request_input("plain prompt") == ("plain prompt", None)
    assert _mapping(_FakeOutput(answer=1)) == {"answer": 1}
    assert _mapping(None) == {}
    assert _usage_value({"first": True, "second": -1, "third": 7}, "first", "second", "third") == 7
    assert _usage_value({}, "missing") == 0


def test_normalized_usage_supports_canonical_and_adapter_shapes() -> None:
    canonical = _normalized_usage(
        {
            "usage": {
                "input_tokens": 2,
                "output_tokens": 3,
                "metadata": {"reasoning_tokens": 1},
                "extensions": {"cached_input_tokens": 4},
            }
        },
        {},
    )
    adapter = _normalized_usage(
        {},
        {
            "usage": {
                "total": {
                    "inputTokens": 11,
                    "outputTokens": 7,
                    "reasoningOutputTokens": 5,
                    "cachedInputTokens": 4,
                    "totalTokens": 18,
                }
            }
        },
    )

    assert canonical == {
        "input_tokens": 2,
        "output_tokens": 3,
        "reasoning_tokens": 1,
        "cached_input_tokens": 4,
        "metadata": {"reasoning_tokens": 1},
        "extensions": {"cached_input_tokens": 4},
    }
    assert adapter["reasoningOutputTokens"] == 5


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ({"num_turns": 4}, 4),
        ({"api_calls": 5}, 5),
        ({"usage": {"api_calls": 6}}, 6),
        ({"turns_used": 3, "api_calls": 8}, 3),
        ({"num_turns": True}, 1),
        ({}, 1),
    ],
)
def test_turns_used_supports_adapter_shapes(output: dict, expected: int) -> None:
    assert _turns_used(output) == expected


def test_skill_paths_expands_gym_variant(tmp_path: Path) -> None:
    for name in ("alpha", "beta"):
        skill = tmp_path / name
        skill.mkdir()
        (skill / "SKILL.md").write_text(f"---\nname: {name}\n---\n")
    (tmp_path / "ignored").mkdir()

    assert _skill_paths(str(tmp_path)) == [str(tmp_path / "alpha"), str(tmp_path / "beta")]


def test_skill_paths_accepts_one_skill_and_rejects_invalid_roots(tmp_path: Path) -> None:
    assert _skill_paths(None) == []
    with pytest.raises(ValueError, match="not a directory"):
        _skill_paths(str(tmp_path / "missing"))

    (tmp_path / "SKILL.md").write_text("---\nname: root\n---\n")
    assert _skill_paths(str(tmp_path)) == [str(tmp_path)]
    (tmp_path / "SKILL.md").unlink()
    with pytest.raises(ValueError, match="contains no SKILL.md"):
        _skill_paths(str(tmp_path))


def test_fabric_config_injects_model_workspace_mcp_and_skills(tmp_path: Path) -> None:
    agent = _agent(
        system_prompt="agent instruction",
        harness_settings={"sandbox": "danger-full-access"},
        fabric_config={
            "runtime": {"max_turns": 3},
            "instructions": {"system": {"mode": "append"}, "project": {"enabled": False}},
            "mcp": {
                "servers": {"static": {"transport": "stdio", "url": "x"}},
                "tool_policy": {"default": "allow"},
            },
            "skills": {"validation": "strict"},
        },
    )

    config = agent._fabric_config(
        model_base_url="http://model/ng-rollout/1/v1",
        workspace=tmp_path,
        system_prompt="dataset instruction",
        mcp_servers={"dynamic": {"transport": "streamable-http", "url": "http://resources/mcp"}},
        skills=[str(tmp_path / "skill")],
    ).to_mapping()

    assert config["harness"] == {
        "adapter_id": "nvidia.fabric.hermes",
        "settings": {"sandbox": "danger-full-access"},
    }
    assert config["models"]["default"]["base_url"] == "http://model/ng-rollout/1/v1"
    assert config["environment"]["workspace"] == str(tmp_path)
    assert config["runtime"] == {"timeout_seconds": 600.0, "max_turns": 3}
    assert set(config["mcp"]["servers"]) == {"static", "dynamic"}
    assert config["mcp"]["tool_policy"] == {"default": "allow"}
    assert config["skills"]["paths"] == [str(tmp_path / "skill")]
    assert config["skills"]["validation"] == "strict"
    assert config["instructions"]["system"]["content"] == "dataset instruction"
    assert config["instructions"]["project"] == {"enabled": False}


@pytest.mark.parametrize(
    "preset_name",
    [
        "nemo_fabric_claude",
        "nemo_fabric_codex",
        "nemo_fabric_deepagents",
        "nemo_fabric_hermes",
        "nemo_fabric_mini_swe_agent",
        "nemo_fabric_openhands",
    ],
)
def test_harness_presets_pass_fabric_planning(preset_name: str, tmp_path: Path) -> None:
    configs_dir = Path(__file__).parents[1] / "configs"
    base = OmegaConf.load(configs_dir / "nemo_fabric_agent.yaml").nemo_fabric_agent
    preset = OmegaConf.load(configs_dir / f"{preset_name}.yaml")[preset_name]
    preset.pop("_inherit_from")
    OmegaConf.set_struct(base, True)
    merged = OmegaConf.to_container(OmegaConf.merge(base, preset), resolve=True)["responses_api_agents"][
        "nemo_fabric_agent"
    ]
    agent = _agent(
        adapter_id=merged["adapter_id"],
        model_provider=merged["model_provider"],
        harness_settings=merged.get("harness_settings", {}),
        fabric_config=merged.get("fabric_config", {}),
    )

    config = agent._fabric_config(
        model_base_url="http://model/v1",
        workspace=tmp_path,
        system_prompt=None,
        mcp_servers={},
        skills=[],
    )

    assert Fabric().plan(config, base_dir=tmp_path).adapter.adapter_id == merged["adapter_id"]


def test_rollout_mcp_metadata_is_optional_and_headers_are_optional(caplog) -> None:
    agent = _agent()
    agent.server_client.global_config_dict = {
        "resources": {"resources_servers": {"resources": {"host": "127.0.0.1", "port": 9001}}}
    }
    agent.server_client._build_server_base_url.return_value = "http://127.0.0.1:9001"

    assert agent._rollout_mcp_servers({}) == {}
    assert agent._rollout_mcp_servers({"mcp": {}}) == {
        "resources": {"transport": "streamable-http", "url": "http://127.0.0.1:9001/mcp"}
    }
    assert "has no session headers" in caplog.text


@pytest.mark.parametrize(
    ("answer_key", "completed", "finished_naturally"),
    [("response", True, True), ("output", False, False)],
)
@pytest.mark.parametrize(("skip_verification", "skip_reward"), [(False, 0.25), (True, 0.0), (True, 0.25)])
def test_run_preserves_fabric_result_and_verification_setting(
    answer_key: str,
    completed: bool,
    finished_naturally: bool,
    tmp_path: Path,
    skip_verification: bool,
    skip_reward: float,
) -> None:
    agent = _agent(cwd=str(tmp_path), skip_verification=skip_verification, skip_verification_reward=skip_reward)
    agent.server_client.global_config_dict = {
        "resources": {"resources_servers": {"resources": {"host": "127.0.0.1", "port": 9001}}},
        "policy_model": {"responses_api_models": {"policy_model": {"host": "127.0.0.1", "port": 9002}}},
        OBSERVABILITY_ENABLED_KEY_NAME: True,
    }
    agent.server_client._build_server_base_url.side_effect = lambda config: f"http://{config['host']}:{config['port']}"

    async def post(server_name, url_path, json=None, cookies=None, **kwargs):
        if url_path == "/seed_session":
            return _FakeHttpResponse(
                {
                    "mcp": {
                        "server_name": "resources",
                        "url_path": "/mcp",
                        "headers": {"X-NeMo-Gym-Session-Token": "token"},
                    }
                },
                cookies={"session": "seeded"},
            )
        assert not skip_verification, "Skipped verification must not call the verifier"
        assert url_path == "/verify"
        assert json["response"]["output"][0]["content"][0]["text"] == "fabric answer"
        return _FakeHttpResponse(json | {"reward": 1.0})

    agent.server_client.post = AsyncMock(side_effect=post)
    body = NeMoFabricAgentRunRequest.model_validate(
        {
            "responses_create_params": {"input": "question"},
            SKILLS_REF_KEY_NAME: None,
            TASK_INDEX_KEY_NAME: 3,
            ROLLOUT_INDEX_KEY_NAME: 7,
        }
    )
    request = MagicMock()
    request.cookies = {}

    fabric = MagicMock()
    fabric_result = _FakeResult()
    if answer_key == "output":
        fabric_result.output["output"] = fabric_result.output.pop("response")
    fabric_result.output.update(completed=completed, failed=not completed)
    fabric.run = AsyncMock(return_value=fabric_result)
    with patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric):
        result = asyncio.run(agent.run(request, body))

    assert result.reward == (skip_reward if skip_verification else 1.0)
    assert result.model_dump().get("verification_skipped", False) is skip_verification
    assert result.fabric_result["request_id"] == "request-1"
    assert result.turns_used == 2
    assert result.finished_naturally is finished_naturally
    assert result.response.usage.input_tokens == 3
    assert result.response.usage.output_tokens == 4
    called_config = fabric.run.call_args.args[0].to_mapping()
    called_request = fabric.run.call_args.kwargs["request"]
    assert called_request.request_id == "3-7"
    assert called_request.context == {"nemo_gym_rollout_id": "3-7"}
    dynamic = called_config["mcp"]["servers"]["resources"]
    assert dynamic["transport"] == "streamable-http"
    assert dynamic["custom_headers"] == {"X-NeMo-Gym-Session-Token": "token"}


@pytest.mark.parametrize(
    ("code", "metadata"),
    [
        ("mini_swe_agent_incomplete", {}),
        ("deepagents_recursion_limit_reached", {}),
        ("claude_result_failed", {"subtype": "error_max_turns"}),
    ],
)
def test_run_verifies_a_model_that_ran_out_of_turns(code: str, metadata: dict, tmp_path: Path) -> None:
    agent = _agent(cwd=str(tmp_path))
    verified = []

    async def post(server_name, url_path, json=None, cookies=None, **kwargs):
        if url_path == "/seed_session":
            return _FakeHttpResponse({})
        verified.append(json["response"])
        return _FakeHttpResponse(json | {"reward": 0.0})

    agent.server_client.post = AsyncMock(side_effect=post)
    body = NeMoFabricAgentRunRequest.model_validate({"responses_create_params": {"input": "question"}})
    request = MagicMock()
    request.cookies = {}
    out_of_turns = _FakeResult()
    out_of_turns.status = "failed"
    out_of_turns.error = MagicMock(code=code, metadata=metadata, message="ran out of turns")
    fabric = MagicMock()
    fabric.run = AsyncMock(return_value=out_of_turns)
    with (
        patch.object(NeMoFabricAgent, "resolve_model_base_url", return_value="http://127.0.0.1:9002"),
        patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric),
    ):
        result = asyncio.run(agent.run(request, body))

    assert len(verified) == 1
    assert result.reward == 0.0
    assert result.finished_naturally is False


def test_relay_config_enables_atif_under_the_relay_directory(tmp_path: Path) -> None:
    agent = _agent(relay=True)
    config = agent._fabric_config(
        model_base_url="http://model/v1",
        workspace=tmp_path / "workspace",
        system_prompt=None,
        mcp_servers={},
        skills=[],
        relay_dir=tmp_path / "relay",
    ).to_mapping()

    atif_dir = str(tmp_path / "relay" / "atif")
    assert config["runtime"]["artifacts"] == str(tmp_path / "relay" / "artifacts")
    assert config["telemetry"]["providers"] == {"relay": {}}
    assert config["relay"]["output_dir"] == atif_dir
    assert config["relay"]["observability"]["atif"]["enabled"] is True
    assert config["relay"]["observability"]["atif"]["output_directory"] == atif_dir


def test_relay_keeps_a_configured_artifacts_root(tmp_path: Path) -> None:
    agent = _agent(relay=True, fabric_config={"runtime": {"artifacts": str(tmp_path / "kept")}})
    config = agent._fabric_config(
        model_base_url="http://model/v1",
        workspace=tmp_path / "workspace",
        system_prompt=None,
        mcp_servers={},
        skills=[],
        relay_dir=tmp_path / "relay",
    ).to_mapping()

    assert config["runtime"]["artifacts"] == str(tmp_path / "kept")
    assert config["relay"]["output_dir"] == str(tmp_path / "relay" / "atif")


def test_relay_off_leaves_telemetry_unset(tmp_path: Path) -> None:
    config = (
        _agent()
        ._fabric_config(
            model_base_url="http://model/v1", workspace=tmp_path, system_prompt=None, mcp_servers={}, skills=[]
        )
        .to_mapping()
    )

    assert "relay" not in config
    assert "relay" not in (config.get("telemetry") or {}).get("providers", {})


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"ng_agent_observations": None},
        {
            "ng_agent_observations": {
                "schema_version": "2.0",
                "source": "stale",
                "records": [
                    {
                        "kind": "tool_call",
                        "invocation_id": "stale",
                        "tool_call_id": "stale",
                        "timings": [
                            {"boundary": "lifecycle", "timing_source": "stale", "started_at": 1.0, "completed_at": 2.0}
                        ],
                    }
                ],
            }
        },
    ],
    ids=["omitted", "null", "stale"],
)
@pytest.mark.parametrize("has_timing", [False, True])
def test_relay_run_builds_response_from_atif(tmp_path: Path, extra: dict, has_timing: bool) -> None:
    agent = _agent(cwd=str(tmp_path), relay=True, adapter_id="nvidia.fabric.mini-swe-agent")
    agent.server_client.global_config_dict = {
        "policy_model": {"responses_api_models": {"policy_model": {"host": "127.0.0.1", "port": 9002}}}
    }
    agent.server_client._build_server_base_url.side_effect = lambda config: f"http://{config['host']}:{config['port']}"
    verified_responses = []

    async def post(*, url_path, json, **kwargs):
        if url_path == "/verify":
            verified_responses.append(json["response"])
        return _FakeHttpResponse(json | {"reward": 1.0})

    agent.server_client.post = AsyncMock(side_effect=post)
    trajectory = {
        "trajectory_id": "default",
        "schema_version": "ATIF-v1.7",
        "steps": [
            {"step_id": 1, "source": "user", "message": "question"},
            {
                "step_id": 2,
                "source": "agent",
                "message": "Let me look.",
                "reasoning_content": "Check the directory first.",
                "tool_calls": [{"tool_call_id": "call_1", "function_name": "bash", "arguments": {"command": "ls"}}],
                "extra": {
                    "tool_invocations": [
                        {"invocation_id": "call_1", "start_timestamp": 10.125, "end_timestamp": 14.5},
                        {"invocation_id": "unmatched", "start_timestamp": 2, "end_timestamp": 4},
                    ]
                },
                "observation": {"results": [{"source_call_id": "call_1", "content": "README.txt"}]},
            },
            {"step_id": 3, "source": "agent", "message": "fabric answer"},
        ],
    }

    if not has_timing:
        del trajectory["steps"][1]["extra"]
    raw_results = []

    async def run(config, **kwargs):
        relay_dir = Path(config.to_mapping()["relay"]["output_dir"])
        relay_dir.mkdir(parents=True)
        path = relay_dir / "trajectory.json"
        path.write_text(json.dumps(trajectory))
        result = _FakeResult()
        result.output["relay_artifacts"] = [{"kind": "atif", "path": str(path)}, {"kind": "otel", "path": "x"}]
        raw_results.append(result.to_mapping())
        return result

    fabric = MagicMock()
    fabric.plan.return_value.to_mapping.return_value = {"adapter": {"telemetry": {"providers": {"relay": {}}}}}
    fabric.run = AsyncMock(side_effect=run)
    with patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric):
        body = NeMoFabricAgentRunRequest(responses_create_params={"input": "question"}, **extra)
        reply = asyncio.run(agent.run(MagicMock(cookies={}), body))
    response = reply.response

    assert [item.type for item in response.output] == [
        "reasoning",
        "message",
        "function_call",
        "function_call_output",
        "message",
    ]
    assert response.output[0].summary[0].text == "Check the directory first."
    assert response.output[2].call_id == "call_1"
    assert json.loads(response.output[2].arguments) == {"command": "ls"}
    assert response.output[3].call_id == "call_1"
    assert response.output[3].output == "README.txt"
    assert response.output[-1].content[0].text == "fabric answer"
    assert reply.reward == 1.0
    assert reply.finished_naturally and reply.turns_used == 2
    assert response.model_dump(mode="json") == verified_responses[0]
    assert {k: v for k, v in reply.fabric_result.items() if k != "relay_atif"} == raw_results[0]
    assert reply.fabric_result["relay_atif"] == [trajectory]
    if not has_timing:
        assert "ng_agent_observations" not in reply.model_dump(mode="json")
        return
    (observation,) = reply.ng_agent_observations.records
    (timing,) = observation.timings
    assert (observation.invocation_id, observation.tool_call_id) == ("default", "call_1")
    assert (timing.boundary, timing.started_at, timing.completed_at) == ("lifecycle", 10.125, 14.5)


def test_relay_is_skipped_for_adapters_without_relay_support(tmp_path: Path) -> None:
    agent = _agent(cwd=str(tmp_path), relay=True)
    agent.server_client.global_config_dict = {
        "policy_model": {"responses_api_models": {"policy_model": {"host": "127.0.0.1", "port": 9002}}}
    }
    agent.server_client._build_server_base_url.side_effect = lambda config: f"http://{config['host']}:{config['port']}"
    fabric = MagicMock()
    fabric.plan.return_value.to_mapping.return_value = {"adapter": {"telemetry": {"providers": {}}}}
    fabric.run = AsyncMock(return_value=_FakeResult())
    with patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric):
        for _ in range(2):
            _, fabric_result = asyncio.run(
                agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="question"))
            )

    assert fabric.plan.call_count == 1
    assert "relay" not in fabric.run.call_args.args[0].to_mapping()
    assert "relay_atif" not in fabric_result


@pytest.mark.parametrize("compatible", [False, True])
def test_relay_follows_the_hermes_compatibility_check(compatible: bool, tmp_path: Path) -> None:
    agent = _agent(cwd=str(tmp_path), relay=True, adapter_id="nvidia.fabric.hermes")
    fabric = MagicMock()
    fabric.plan.return_value.to_mapping.return_value = {"adapter": {"telemetry": {"providers": {"relay": {}}}}}
    fabric.run = AsyncMock(return_value=_FakeResult())
    check = MagicMock(
        returncode=0 if compatible else 1, stderr="" if compatible else "Hermes Agent without Relay support"
    )
    with (
        patch.object(NeMoFabricAgent, "resolve_model_base_url", return_value="http://127.0.0.1:9002"),
        patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric),
        patch("responses_api_agents.nemo_fabric_agent.app.subprocess.run", return_value=check) as run_check,
    ):
        _, fabric_result = asyncio.run(
            agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="question"))
        )

    run_check.assert_called_once()
    config = fabric.run.call_args.args[0].to_mapping()
    if compatible:
        assert "relay" in config["telemetry"]["providers"]
        assert config["relay"]["observability"]["atif"]["enabled"] is True
        assert fabric_result["relay_atif"] == []
    else:
        assert "relay" not in config
        assert "relay_atif" not in fabric_result


def test_atif_inlines_subagent_trajectories_and_skips_wrapper_steps() -> None:
    trajectory = {
        "steps": [
            {
                "source": "agent",
                "llm_call_count": 0,
                "message": "wrapper",
                "tool_calls": [{"tool_call_id": "wrap", "function_name": "DeepAgent", "arguments": {}}],
                "observation": {
                    "results": [{"source_call_id": "wrap", "subagent_trajectory_ref": [{"trajectory_id": "sub"}]}]
                },
            }
        ],
        "subagent_trajectories": [
            {
                "trajectory_id": "sub",
                "steps": [
                    {
                        "source": "agent",
                        "llm_call_count": 1,
                        "tool_calls": [{"tool_call_id": "c1", "function_name": "task", "arguments": {"x": 1}}],
                        "observation": {"results": [{"source_call_id": "c1", "content": "done"}]},
                    }
                ],
            }
        ],
    }

    items = _atif_output_items([trajectory], "answer")

    assert [item.type for item in items] == ["function_call", "function_call_output", "message"]
    assert items[0].name == "task"
    assert items[1].output == "done"


def test_send_model_base_url_false_leaves_base_url_out(tmp_path: Path) -> None:
    config = (
        _agent(send_model_base_url=False)
        ._fabric_config(
            model_base_url="http://model/v1", workspace=tmp_path, system_prompt=None, mcp_servers={}, skills=[]
        )
        .to_mapping()
    )

    assert "base_url" not in config["models"]["default"]


@pytest.mark.parametrize("native_output", ["README.txt", ""])
def test_relay_keeps_native_items_when_atif_lacks_tool_outputs(native_output: str, tmp_path: Path) -> None:
    agent = _agent(cwd=str(tmp_path), relay=True, adapter_id="nvidia.fabric.mini-swe-agent")
    agent.server_client.global_config_dict = {
        "policy_model": {"responses_api_models": {"policy_model": {"host": "127.0.0.1", "port": 9002}}}
    }
    agent.server_client._build_server_base_url.side_effect = lambda config: f"http://{config['host']}:{config['port']}"
    trajectory = {
        "steps": [
            {"source": "agent", "tool_calls": [{"tool_call_id": "c1", "function_name": "bash", "arguments": {}}]},
        ]
    }

    async def run(config, **kwargs):
        relay_dir = Path(config.to_mapping()["relay"]["output_dir"])
        relay_dir.mkdir(parents=True)
        (relay_dir / "t.json").write_text(json.dumps(trajectory))
        result = _FakeResult()
        result.output["relay_artifacts"] = [{"kind": "atif", "path": str(relay_dir / "t.json")}]
        result.output["messages"] = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "name": "bash", "args": {"command": "ls"}}],
            },
            {"role": "tool", "content": native_output},
            {"role": "assistant", "content": "fabric answer"},
        ]
        return result

    fabric = MagicMock()
    fabric.plan.return_value.to_mapping.return_value = {"adapter": {"telemetry": {"providers": {"relay": {}}}}}
    fabric.run = AsyncMock(side_effect=run)
    with patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric):
        response, fabric_result = asyncio.run(
            agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="question"))
        )

    assert [item.type for item in response.output] == ["function_call", "function_call_output", "message"]
    assert response.output[0].call_id == response.output[1].call_id == "c1"
    assert response.output[1].output == native_output
    assert fabric_result["relay_atif"] == [trajectory]


@pytest.mark.parametrize(
    ("native_output", "atif_results", "expected"),
    [
        # A Relay-only result for c2 cannot stand in for the native c1 result that ATIF lacks.
        ("kept", {"c2": "relay-only"}, {"c1": "kept"}),
        # Nor can it hide a native c1 result that ATIF reduced to empty.
        ("kept", {"c1": "", "c2": "relay-only"}, {"c1": "kept"}),
        ("", {"c2": "relay-only"}, {"c1": ""}),
        # ATIF that keeps every native result stays eligible, with its extra results.
        ("kept", {"c1": "kept", "c2": "relay-only"}, {"c1": "kept", "c2": "relay-only"}),
        ("", {"c1": "", "c2": ""}, {"c1": "", "c2": ""}),
    ],
)
def test_relay_selection_compares_tool_results_by_call_id(
    native_output: str, atif_results: dict[str, str], expected: dict[str, str], tmp_path: Path
) -> None:
    agent = _agent(cwd=str(tmp_path), relay=True, adapter_id="nvidia.fabric.mini-swe-agent")
    trajectory = {
        "steps": [
            {
                "source": "agent",
                "tool_calls": [
                    {"tool_call_id": key, "function_name": "bash", "arguments": {}} for key in ("c1", "c2")
                ],
                "observation": {
                    "results": [{"source_call_id": key, "content": text} for key, text in atif_results.items()]
                },
            }
        ]
    }

    async def run(config, **kwargs):
        relay_dir = Path(config.to_mapping()["relay"]["output_dir"])
        relay_dir.mkdir(parents=True)
        (relay_dir / "t.json").write_text(json.dumps(trajectory))
        result = _FakeResult()
        result.output["relay_artifacts"] = [{"kind": "atif", "path": str(relay_dir / "t.json")}]
        result.output["messages"] = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "bash", "args": {}}]},
            {"role": "tool", "content": native_output},
            {"role": "assistant", "content": "fabric answer"},
        ]
        return result

    fabric = MagicMock()
    fabric.plan.return_value.to_mapping.return_value = {"adapter": {"telemetry": {"providers": {"relay": {}}}}}
    fabric.run = AsyncMock(side_effect=run)
    with (
        patch.object(NeMoFabricAgent, "resolve_model_base_url", return_value="http://127.0.0.1:9002"),
        patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric),
    ):
        response, _ = asyncio.run(agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="question")))

    assert {item.call_id: item.output for item in response.output if item.type == "function_call_output"} == expected


@pytest.mark.parametrize("native_output", ["README.txt", ""])
@pytest.mark.parametrize("relay_only_call", [False, True])
def test_relay_preserves_native_text_by_call_id(native_output: str, relay_only_call: bool, tmp_path: Path) -> None:
    agent = _agent(cwd=str(tmp_path), relay=True, adapter_id="nvidia.fabric.claude")
    expected = {"c1": native_output, "c2": "second result"}
    calls = [{"tool_call_id": key, "function_name": "bash", "arguments": {}} for key in expected]
    results = [
        {"source_call_id": key, "extra": {"tool_result": {"stdout": text, "stderr": "", "interrupted": False}}}
        for key, text in expected.items()
    ]
    events = [
        {"message": {"content": [{"id": key, "name": "bash", "input": {}} for key in expected]}},
        # Native results may arrive in a different order than Relay's observations.
        {"message": {"content": [{"tool_use_id": key, "content": expected[key]} for key in reversed(expected)]}},
    ]
    if relay_only_call:
        calls.append({"tool_call_id": "c3", "function_name": "weather", "arguments": {}})
        results.append({"source_call_id": "c3", "extra": {"tool_result": {"temperature_f": 72}}})
        expected["c3"] = '{"temperature_f": 72}'
    trajectory = {"steps": [{"source": "agent", "tool_calls": calls, "observation": {"results": results}}]}

    async def run(config, **kwargs):
        relay_dir = Path(config.to_mapping()["relay"]["output_dir"])
        relay_dir.mkdir(parents=True)
        path = relay_dir / "trajectory.json"
        path.write_text(json.dumps(trajectory))
        result = _FakeResult()
        result.output.update(events=events, relay_artifacts=[{"kind": "atif", "path": str(path)}])
        return result

    fabric = MagicMock()
    fabric.plan.return_value.to_mapping.return_value = {"adapter": {"telemetry": {"providers": {"relay": {}}}}}
    fabric.run = AsyncMock(side_effect=run)
    with (
        patch.object(NeMoFabricAgent, "resolve_model_base_url", return_value="http://127.0.0.1:9002"),
        patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric),
    ):
        response, fabric_result = asyncio.run(
            agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="question"))
        )

    outputs = {item.call_id: item.output for item in response.output if item.type == "function_call_output"}
    assert outputs == expected
    assert list(outputs) == list(expected)
    assert fabric_result["relay_atif"] == [trajectory]


def test_relay_keeps_native_reasoning_that_atif_lacks(tmp_path: Path) -> None:
    agent = _agent(cwd=str(tmp_path), relay=True, adapter_id="nvidia.fabric.claude")
    # Relay's ATIF steps have no reasoning_content even when the model reasoned.
    trajectory = {
        "steps": [
            {
                "source": "agent",
                "reasoning_content": None,
                "tool_calls": [{"tool_call_id": "c1", "function_name": "Bash", "arguments": {"command": "ls"}}],
                "observation": {"results": [{"source_call_id": "c1", "content": "README.txt"}]},
            }
        ]
    }
    events = [
        {
            "message": {
                "content": [{"thinking": "List the files."}, {"id": "c1", "name": "Bash", "input": {"command": "ls"}}]
            }
        },
        {"message": {"content": [{"tool_use_id": "c1", "content": "README.txt"}]}},
    ]

    async def run(config, **kwargs):
        relay_dir = Path(config.to_mapping()["relay"]["output_dir"])
        relay_dir.mkdir(parents=True)
        path = relay_dir / "trajectory.json"
        path.write_text(json.dumps(trajectory))
        result = _FakeResult()
        result.output.update(events=events, relay_artifacts=[{"kind": "atif", "path": str(path)}])
        return result

    fabric = MagicMock()
    fabric.plan.return_value.to_mapping.return_value = {"adapter": {"telemetry": {"providers": {"relay": {}}}}}
    fabric.run = AsyncMock(side_effect=run)
    with (
        patch.object(NeMoFabricAgent, "resolve_model_base_url", return_value="http://127.0.0.1:9002"),
        patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric),
    ):
        response, _ = asyncio.run(agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="question")))

    assert [item.type for item in response.output] == ["reasoning", "function_call", "function_call_output", "message"]
    assert response.output[0].summary[0].text == "List the files."


def test_atif_keeps_tool_call_arguments_as_the_model_emitted_them() -> None:
    emitted = {"c1": '{"command": "ls', "c2": "[1, 2]", "c3": '{"value": 5}'}
    # Relay's record: arguments that are not a JSON object are wrapped, and the raw response keeps the original text.
    calls = [
        {"tool_call_id": "c1", "function_name": "bash", "arguments": {"raw": emitted["c1"]}},
        {"tool_call_id": "c2", "function_name": "bash", "arguments": {"value": [1, 2]}},
        {"tool_call_id": "c3", "function_name": "bash", "arguments": {"value": 5}},
    ]
    message = {
        "role": "assistant",
        "tool_calls": [
            {"id": key, "type": "function", "function": {"name": "bash", "arguments": text}}
            for key, text in emitted.items()
        ],
    }
    step = {"source": "agent", "tool_calls": calls, "extra": {"llm_response": {"choices": [{"message": message}]}}}

    items = _atif_output_items([{"steps": [step]}], "answer")

    assert {item.call_id: item.arguments for item in items if item.type == "function_call"} == emitted


def test_atif_unwraps_relay_serialized_tool_messages() -> None:
    # How Relay records a Deep Agents (LangChain) tool return.
    tool_message = {
        "__nv_pydantic__": "langchain_core.messages.tool.ToolMessage",
        "__nv_runtime_type__": "langchain_core.messages.tool.ToolMessage:1",
        "data": {"content": "[]", "name": "ls", "status": "success", "tool_call_id": "c1", "type": "tool"},
    }
    step = {
        "source": "agent",
        "tool_calls": [{"tool_call_id": "c1", "function_name": "ls", "arguments": {"path": "/"}}],
        "observation": {"results": [{"source_call_id": "c1", "extra": {"tool_result": tool_message}}]},
    }

    assert _atif_output_items([{"steps": [step]}], "answer")[1].output == "[]"
    tool_message["data"]["content"] = ["line 1\n", {"type": "text", "text": "line 2"}]
    assert _atif_output_items([{"steps": [step]}], "answer")[1].output == "line 1\nline 2"


def test_atif_skips_copied_context_steps() -> None:
    steps = [
        {"source": "agent", "is_copied_context": True, "message": "earlier turn"},
        {"source": "agent", "message": "new turn"},
    ]

    items = _atif_output_items([{"steps": steps}], "answer")

    assert [item.content[0].text for item in items] == ["new turn", "answer"]


def test_atif_keeps_relay_structured_tool_results() -> None:
    fixture = Path(__file__).parents[3] / "tests/unit_tests/trajectory/fixtures/relay_atif_v1_7_tool_trajectory.json"
    items = _atif_output_items([json.loads(fixture.read_text())], "answer")

    calls = [item for item in items if item.type == "function_call"]
    outputs = [item for item in items if item.type == "function_call_output"]
    assert [call.call_id for call in calls] == [output.call_id for output in outputs] == ["call-weather-1"]
    assert json.loads(outputs[0].output) == {"condition": "sunny", "temperature_f": 72}


@pytest.mark.parametrize(("value", "expected"), [(False, "false"), (0, "0"), (None, "null"), ("text", "text")])
def test_atif_structured_tool_result_presence_is_not_truthiness(value: Any, expected: str) -> None:
    step = {
        "source": "agent",
        "tool_calls": [{"tool_call_id": "c1", "function_name": "f", "arguments": {}}],
        "observation": {"results": [{"source_call_id": "c1", "extra": {"tool_result": value}}]},
    }

    assert _atif_output_items([{"steps": [step]}], "answer")[1].output == expected


def test_base_config_declares_relay_options() -> None:
    config = OmegaConf.load(Path(__file__).parents[1] / "configs/nemo_fabric_agent.yaml")
    agent = config.nemo_fabric_agent.responses_api_agents.nemo_fabric_agent
    assert agent.relay is False
    assert agent.send_model_base_url is True


def test_native_output_keeps_claude_thinking_and_codex_reasoning() -> None:
    claude = {
        "events": [
            {
                "type": "AssistantMessage",
                "message": {"content": [{"thinking": "Check the cases.", "signature": ""}, {"text": "Working."}]},
            }
        ]
    }
    codex = {"events": [{"type": "reasoning", "id": "rs_1", "summary": ["Plan the search."], "content": []}]}

    for output, text in ((claude, "Check the cases."), (codex, "Plan the search.")):
        items = _fabric_output_items(output, "answer")
        assert items[0].type == "reasoning"
        assert items[0].summary[0].text == text


def test_normalized_usage_fills_codex_reasoning_tokens_from_adapter_usage() -> None:
    usage = _normalized_usage(
        {"usage": {"input_tokens": 10, "output_tokens": 5}},
        {"usage": {"total": {"inputTokens": 99, "reasoningOutputTokens": 4}}},
    )

    assert _usage_value(usage, "input_tokens", "inputTokens") == 10
    assert _usage_value(usage, "reasoning_tokens", "reasoningOutputTokens") == 4


def test_atif_without_agent_steps_falls_back_to_fabric_output() -> None:
    assert _atif_output_items([{"steps": [{"source": "user", "message": "question"}]}], "answer") == []


def test_failed_fabric_result_raises(tmp_path: Path) -> None:
    agent = _agent(cwd=str(tmp_path))
    agent.server_client.global_config_dict = {
        "policy_model": {"responses_api_models": {"policy_model": {"host": "127.0.0.1", "port": 9002}}}
    }
    agent.server_client._build_server_base_url.side_effect = lambda config: f"http://{config['host']}:{config['port']}"
    failed = _FakeResult()
    failed.status = "failed"
    failed.error = MagicMock(message="adapter exploded")
    fabric = MagicMock()
    fabric.run = AsyncMock(return_value=failed)

    with patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric):
        with pytest.raises(RuntimeError, match="adapter exploded"):
            asyncio.run(agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="question")))


def test_responses_forwards_rollout_id_and_invalid_cwd_is_rejected(tmp_path: Path) -> None:
    agent = _agent(cwd=str(tmp_path / "missing"))
    agent.server_client.global_config_dict = {
        "policy_model": {"responses_api_models": {"policy_model": {"host": "127.0.0.1", "port": 9002}}}
    }
    agent.server_client._build_server_base_url.return_value = "http://127.0.0.1:9002"
    with pytest.raises(ValueError, match="configured cwd is not a directory"):
        asyncio.run(agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="question")))

    expected = MagicMock()
    agent._create_response = AsyncMock(return_value=(expected, {}))
    request = MagicMock()
    request.path_params = {"rollout_id": "rollout-7"}
    result = asyncio.run(agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="question")))

    assert result is expected
    assert agent._create_response.await_args.kwargs == {"rollout_id": "rollout-7"}


def test_fabric_output_items_preserve_tool_calls() -> None:
    """A harness tool call must reach the Responses trajectory, not just fabric_result."""
    output = {
        "response": "final",
        "messages": [
            {"role": "human", "content": "q"},
            {"role": "ai", "content": "", "tool_calls": [{"id": "call-1", "name": "task", "args": {"a": 1}}]},
            {"role": "tool", "content": "subagent result"},
            {"role": "ai", "content": "final"},
        ],
    }
    items = [item.model_dump() for item in _fabric_output_items(output, "final")]
    assert [item["type"] for item in items] == ["function_call", "function_call_output", "message"]
    assert items[0]["name"] == "task"
    assert items[0]["arguments"] == '{"a": 1}'
    assert items[0]["call_id"] == items[1]["call_id"] == "call-1"
    assert items[1]["output"] == "subagent result"
    assert items[2]["content"][0]["text"] == "final"


def test_fabric_output_items_single_turn_is_one_message() -> None:
    """No tool calls must still yield exactly one assistant message (no duplication)."""
    output = {"response": "42", "messages": [{"role": "human", "content": "q"}, {"role": "ai", "content": "42"}]}
    items = [item.model_dump() for item in _fabric_output_items(output, "42")]
    assert [item["type"] for item in items] == ["message"]
    assert items[0]["content"][0]["text"] == "42"


def test_fabric_output_items_preserve_mini_swe_reasoning_and_submission() -> None:
    output = {
        "messages": [
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "Verify the result before submitting.",
                "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n42"},
            {"role": "exit", "content": "42"},
        ],
    }
    items = [item.model_dump() for item in _fabric_output_items(output, "42")]
    assert [item["type"] for item in items] == ["reasoning", "function_call", "function_call_output", "message"]
    assert items[0]["summary"][0]["text"] == "Verify the result before submitting."
    assert items[1]["call_id"] == items[2]["call_id"] == "c1"
    assert items[2]["output"] == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n42"
    assert items[3]["content"][0]["text"] == "42"


def test_fabric_output_items_reads_openai_tool_call_shape() -> None:
    """hermes reports {call_id, function: {name, arguments}} rather than LangChain's {id, name, args}."""
    output = {
        "response": "done",
        "messages": [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"call_id": "c9", "function": {"name": "execute_code", "arguments": '{"code": "1+1"}'}}
                ],
            },
            {"role": "tool", "content": "2"},
            {"role": "assistant", "content": "done"},
        ],
    }
    items = [item.model_dump() for item in _fabric_output_items(output, "done")]
    assert [item["type"] for item in items] == ["function_call", "function_call_output", "message"]
    assert items[0]["name"] == "execute_code"
    assert items[0]["arguments"] == '{"code": "1+1"}'
    assert items[0]["call_id"] == items[1]["call_id"] == "c9"


def test_turns_used_counts_assistant_messages_when_adapter_reports_none() -> None:
    output = {
        "messages": [
            {"role": "human", "content": "q"},
            {"role": "ai", "content": "", "tool_calls": [{"id": "c1", "name": "t", "args": {}}]},
            {"role": "tool", "content": "r"},
            {"role": "ai", "content": "done"},
        ],
        "usage": {"completion_tokens": 10, "prompt_tokens": 20},
    }
    assert _turns_used(output) == 2


def test_turns_used_prefers_adapter_reported_count() -> None:
    output = {
        "api_calls": 4,
        "messages": [{"role": "ai", "content": "x"}],
    }
    assert _turns_used(output) == 4


def test_fabric_output_items_reads_claude_sdk_event_blocks() -> None:
    """Claude SDK content blocks carry no ``type``; they are identified by their keys."""
    output = {
        "response": "done",
        "events": [
            {"type": "SystemMessage", "message": {"content": None}},
            {
                "type": "AssistantMessage",
                "message": {"content": [{"id": "tu1", "name": "Bash", "input": {"command": "echo hi"}}]},
            },
            {
                "type": "UserMessage",
                "message": {"content": [{"tool_use_id": "tu1", "content": "hi", "is_error": False}]},
            },
            {"type": "AssistantMessage", "message": {"content": [{"text": "done"}]}},
        ],
    }
    items = [item.model_dump() for item in _fabric_output_items(output, "done")]
    assert [item["type"] for item in items] == ["function_call", "function_call_output", "message"]
    assert items[0]["name"] == "Bash"
    assert items[0]["arguments"] == '{"command": "echo hi"}'
    assert items[0]["call_id"] == items[1]["call_id"] == "tu1"
    assert items[1]["output"] == "hi"


@pytest.mark.parametrize("preset", [None, "/opt/adapter/bin/python"])
def test_fabric_runs_python_adapters_on_the_agent_interpreter(preset: str | None, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ADAPTER_PYTHON", preset or "unset")
    if preset is None:
        monkeypatch.delenv("ADAPTER_PYTHON")
    agent = _agent(cwd=str(tmp_path))
    agent.server_client.global_config_dict = {
        "policy_model": {"responses_api_models": {"policy_model": {"host": "127.0.0.1", "port": 9002}}}
    }
    agent.server_client._build_server_base_url.side_effect = lambda config: f"http://{config['host']}:{config['port']}"
    failed = _FakeResult()
    failed.status = "failed"
    failed.error = MagicMock(message="stop here")
    seen: list[str | None] = []

    async def run(*args, **kwargs):
        seen.append(os.environ.get("ADAPTER_PYTHON"))
        return failed

    fabric = MagicMock()
    fabric.run = AsyncMock(side_effect=run)
    with patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric):
        with pytest.raises(RuntimeError, match="stop here"):
            asyncio.run(agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="question")))

    assert seen == [preset or sys.executable]


def test_atif_trajectories_are_ordered_by_their_first_step(tmp_path: Path) -> None:
    artifacts = []
    # Relay names each file by session id, so the file order says nothing about when the session ran.
    for name, step, timestamp in [("aaa", "second", "2026-01-01T00:00:02Z"), ("zzz", "first", "2026-01-01T00:00:01Z")]:
        path = tmp_path / f"trajectory-{name}.atif.json"
        path.write_text(json.dumps({"steps": [{"source": "agent", "message": step, "timestamp": timestamp}]}))
        artifacts.append({"kind": "atif", "path": str(path)})

    trajectories = _atif_trajectories({"relay_artifacts": artifacts})

    assert [trajectory["steps"][0]["message"] for trajectory in trajectories] == ["first", "second"]


def test_atif_trajectories_skips_partial_or_undecodable_artifacts(tmp_path: Path) -> None:
    # Relay can leave a partial ATIF file, cut inside a multi-byte character or mid-JSON. Each one is skipped with a
    # warning so the rollout falls back to Fabric's own output, and a readable file is still returned.
    cut_utf8 = tmp_path / "cut_utf8.json"
    cut_utf8.write_bytes(b'{"steps": [{"source": "agent", "message": "\xe2\x82')
    truncated = tmp_path / "truncated.json"
    truncated.write_text('{"steps": [{"source": "agent"')
    whole = tmp_path / "whole.json"
    whole.write_text(json.dumps({"steps": []}))
    artifacts = [{"kind": "atif", "path": str(p)} for p in (cut_utf8, truncated, whole)]
    assert _atif_trajectories({"relay_artifacts": artifacts}) == [{"steps": []}]


def _timed_relay_trajectory(owner: str = "default", start: object = 10.125, end: object = 14.5) -> dict:
    return {
        "trajectory_id": owner,
        "steps": [
            {
                "tool_calls": [{"tool_call_id": "call_1", "function_name": "bash"}],
                "extra": {
                    "tool_invocations": [
                        {
                            "invocation_id": "call_1",
                            "start_timestamp": start,
                            "end_timestamp": end,
                        }
                    ]
                },
            }
        ],
    }


def _relay_observation_response(trajectories: list[dict]) -> dict:
    return NeMoFabricAgentVerifyResponse.model_validate(
        {
            "responses_create_params": {"input": "question"},
            "response": {
                "id": "resp_default",
                "created_at": 0,
                "model": "default",
                "object": "response",
                "output": [],
                "tools": [],
                "tool_choice": "auto",
                "parallel_tool_calls": True,
            },
            "reward": 1.0,
            "fabric_result": {"relay_atif": trajectories},
        }
    ).model_dump(mode="json")


def test_relay_timing_keeps_subagent_call_identity_and_deduplicates_snapshots() -> None:
    parent = _timed_relay_trajectory()
    parent["subagent_trajectories"] = [_timed_relay_trajectory("subagent", 20.0, 21.0)]
    reply = _relay_observation_response([parent, _timed_relay_trajectory()])
    bundle = reply["ng_agent_observations"]
    assert (bundle["schema_version"], bundle["source"]) == ("2.0", "nemo_fabric")
    records = {r["invocation_id"]: r for r in bundle["records"]}
    assert set(records) == {"default", "subagent"}
    for owner, start, end in [("default", 10.125, 14.5), ("subagent", 20.0, 21.0)]:
        assert records[owner]["tool_call_id"] == "call_1"
        assert records[owner]["tool_name"] == "bash"
        (timing,) = records[owner]["timings"]
        assert (timing["boundary"], timing["timing_source"]) == ("lifecycle", "nemo_relay")
        assert (timing["started_at"], timing["completed_at"]) == (start, end)
    assert reply["fabric_result"]["relay_atif"] == [parent, _timed_relay_trajectory()]


@pytest.mark.parametrize(
    "start,end",
    [
        (None, None),
        (None, 14.5),
        (10.0, None),
        (True, 14.5),
        ("10", 14.5),
        (float("nan"), 14.5),
        (10.0, float("inf")),
        (14.5, 10.0),
        (10**400, 14.5),
    ],
)
def test_relay_timing_omits_unusable_intervals(start: object, end: object) -> None:
    reply = _relay_observation_response([_timed_relay_trajectory(start=start, end=end)])
    assert "ng_agent_observations" not in reply


@pytest.mark.parametrize("kind", ["unmatched", "copied", "missing_owner", "conflicting"])
def test_relay_timing_rejects_unattributable_or_conflicting_evidence(kind: str) -> None:
    trajectory = _timed_relay_trajectory()
    trajectories = [trajectory]
    if kind == "unmatched":
        trajectory["steps"][0]["extra"]["tool_invocations"][0]["invocation_id"] = "unknown"
    elif kind == "copied":
        trajectory["steps"][0]["is_copied_context"] = True
    elif kind == "missing_owner":
        del trajectory["trajectory_id"]
    else:
        trajectories.extend([_timed_relay_trajectory(end=99.0), _timed_relay_trajectory()])
    assert "ng_agent_observations" not in _relay_observation_response(trajectories)


def test_fabric_without_relay_timing_keeps_the_response_shape() -> None:
    reply = _relay_observation_response([])
    assert "ng_agent_observations" not in reply


@pytest.mark.parametrize("metadata", [True, 1, 1.5])
@pytest.mark.parametrize("keep_valid", [False, True])
def test_relay_timing_ignores_scalar_metadata_without_losing_other_evidence(
    metadata: object, keep_valid: bool
) -> None:
    malformed = _timed_relay_trajectory("malformed")
    malformed["steps"][0]["extra"]["tool_invocations"] = metadata
    trajectories = [malformed]
    if keep_valid:
        trajectories.append(_timed_relay_trajectory())
    reply = _relay_observation_response(trajectories)
    assert reply["reward"] == 1.0
    assert reply["response"]["id"] == "resp_default"
    assert reply["response"]["output"] == []
    assert reply["fabric_result"]["relay_atif"] == trajectories
    if keep_valid:
        (record,) = reply["ng_agent_observations"]["records"]
        assert (record["invocation_id"], record["tool_call_id"]) == ("default", "call_1")
        (timing,) = record["timings"]
        assert (timing["started_at"], timing["completed_at"]) == (10.125, 14.5)
    else:
        assert "ng_agent_observations" not in reply


async def test_relay_timing_retains_reused_call_ids_through_collection() -> None:
    trajectory = {"trajectory_id": "default", "session_id": "default", "steps": []}
    for span_id, start, end in [("default-0", 10.0, 10.5), ("default-1", 11.0, 12.0)]:
        step = _timed_relay_trajectory(start=start, end=end)["steps"][0]
        step["extra"]["tool_ancestry"] = [{"function_id": span_id, "function_name": "bash"}]
        trajectory["steps"].append(step)
    reply = _relay_observation_response([trajectory])
    records = reply["ng_agent_observations"]["records"]
    assert sorted((r["span_id"], r["tool_call_id"], r["timings"][0]["started_at"]) for r in records) == [
        ("default-0", "call_1", 10.0),
        ("default-1", "call_1", 11.0),
    ]
    row = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
    await enrich_run_result(row, reply, capture_dirs=[], observability_enabled=True, trajectory_schema_version="2.0")
    tools = reply["ng_trajectory"]["tool_calls"]
    spans = {t["span_id"] for t in tools}
    assert len(tools) == len(spans) == 2
    assert read_rollout_timing(reply).tool_s == pytest.approx(1.5)
    await enrich_run_result(row, reply, capture_dirs=[], observability_enabled=True, trajectory_schema_version="2.0")
    assert {t["span_id"] for t in reply["ng_trajectory"]["tool_calls"]} == spans
    assert read_rollout_timing(reply).tool_s == pytest.approx(1.5)


@pytest.mark.parametrize("second_end", [14.5, 99.0])
def test_relay_timing_deduplicates_only_the_same_execution(second_end: float) -> None:
    first = _timed_relay_trajectory()
    first["steps"][0]["extra"]["tool_ancestry"] = [{"function_id": "default"}]
    second = _timed_relay_trajectory(end=second_end)
    second["steps"][0]["extra"]["tool_ancestry"] = [{"function_id": "default"}]
    reply = _relay_observation_response([first, second])
    if second_end == 14.5:
        (record,) = reply["ng_agent_observations"]["records"]
        assert record["span_id"] == "default"
    else:
        assert "ng_agent_observations" not in reply


@pytest.mark.parametrize("ancestry", [None, True, [], [{"function_id": "default"}, {}], [{"function_id": True}]])
def test_relay_timing_does_not_guess_unpaired_execution_identity(ancestry: object) -> None:
    trajectory = _timed_relay_trajectory()
    trajectory["steps"][0]["extra"]["tool_ancestry"] = ancestry
    (record,) = _relay_observation_response([trajectory])["ng_agent_observations"]["records"]
    assert record.get("span_id") is None
    assert record["tool_call_id"] == "call_1"
    assert record["timings"][0]["started_at"] == 10.125


@pytest.mark.parametrize(
    "sessions,expected",
    [
        (("default", "default"), 1.5),
        (("default", "default-other"), None),
        ((None, None), None),
        (("default", None), None),
        ((True, True), None),
    ],
)
async def test_relay_timing_aggregates_only_an_identified_shared_clock(
    sessions: tuple[object, object], expected: float | None
) -> None:
    first = _timed_relay_trajectory(start=10.0, end=10.5)
    second = _timed_relay_trajectory("default-subagent", start=11.0, end=12.0)
    for trajectory, session_id in zip([first, second], sessions):
        if session_id is not None:
            trajectory["session_id"] = session_id
    reply = _relay_observation_response([first, second])
    serialized = dict(reply)
    del serialized["ng_agent_observations"]
    rebuilt = NeMoFabricAgentVerifyResponse.model_validate(serialized).model_dump(mode="json")
    assert rebuilt["ng_agent_observations"] == reply["ng_agent_observations"]
    await enrich_run_result(
        {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0},
        reply,
        capture_dirs=[],
        observability_enabled=True,
        trajectory_schema_version="2.0",
    )
    measured = read_rollout_timing(reply).tool_s
    if expected is None:
        assert measured is None
    else:
        assert measured == pytest.approx(expected)


async def test_run_skip_verification_closes_seeded_session_and_keeps_concurrent_session_open(tmp_path: Path) -> None:
    agent = _agent(cwd=str(tmp_path), skip_verification=True, skip_verification_reward=0.4)
    agent.server_client.global_config_dict = {
        "resources": {"resources_servers": {"resources": {"host": "127.0.0.1", "port": 9001}}},
        "policy_model": {"responses_api_models": {"policy_model": {"host": "127.0.0.1", "port": 9002}}},
        OBSERVABILITY_ENABLED_KEY_NAME: True,
    }
    agent.server_client._build_server_base_url.side_effect = lambda config: f"http://{config['host']}:{config['port']}"

    open_sessions: dict[str, str] = {}
    close_calls: list[dict[str, Any]] = []
    verify_calls: list[dict[str, Any]] = []
    next_id = 0

    async def post(server_name, url_path, json=None, cookies=None, **kwargs):
        nonlocal next_id
        if url_path == "/seed_session":
            next_id += 1
            sid = f"fabric-session-{next_id}"
            cookie_val = f"cookie-{next_id}"
            open_sessions[sid] = cookie_val
            return _FakeHttpResponse(
                {"resources_session_id": sid},
                cookies={"resources_cookie": cookie_val},
                headers={"x-ng-checkpoint-resources-session-id": sid},
            )
        if url_path == "/close_session":
            close_calls.append({"server_name": server_name, "json": json, "cookies": dict(cookies or {})})
            sid = json["resources_session_id"]
            assert open_sessions.get(sid) == (cookies or {}).get("resources_cookie")
            del open_sessions[sid]
            return _FakeHttpResponse({"resources_session_id": sid})
        if url_path == "/verify":
            verify_calls.append(json)
            raise AssertionError("/verify must not be called when skip_verification=True")
        raise AssertionError(f"Unexpected path {url_path}")

    agent.server_client.post = AsyncMock(side_effect=post)

    second_started = asyncio.Event()
    release_second = asyncio.Event()
    both_seeded = asyncio.Event()

    async def fabric_run(config, *, request, **kwargs):
        if len(open_sessions) == 2:
            both_seeded.set()
        await both_seeded.wait()
        if request.request_id == "2-0":
            second_started.set()
            await release_second.wait()
        result = _FakeResult()
        result.output["response"] = f"answer-{request.request_id}"
        return result

    fabric = MagicMock()
    fabric.run = AsyncMock(side_effect=fabric_run)

    body_1 = NeMoFabricAgentRunRequest.model_validate(
        {"responses_create_params": {"input": "q1"}, TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0}
    )
    body_2 = NeMoFabricAgentRunRequest.model_validate(
        {"responses_create_params": {"input": "q2"}, TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0}
    )

    with patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric):
        task_1 = asyncio.create_task(agent.run(MagicMock(cookies={}), body_1))
        task_2 = asyncio.create_task(agent.run(MagicMock(cookies={}), body_2))

        await asyncio.wait_for(second_started.wait(), timeout=5)
        result_1 = await asyncio.wait_for(task_1, timeout=5)

        # Rollout 1 closed only its own session; rollout 2's session remains open while running.
        assert result_1.reward == 0.4
        assert result_1.verification_skipped is True
        assert result_1.response.output[-1].content[0].text == "answer-1-0"
        assert len(close_calls) == 1
        closed_sid_1 = close_calls[0]["json"]["resources_session_id"]
        assert close_calls[0]["json"]["episode_id"] == {"rollout_id": "1-0", "attempt": 0}
        assert len(open_sessions) == 1
        assert closed_sid_1 not in open_sessions

        release_second.set()
        result_2 = await asyncio.wait_for(task_2, timeout=5)

    assert result_2.reward == 0.4
    assert result_2.verification_skipped is True
    assert result_2.response.output[-1].content[0].text == "answer-2-0"
    assert verify_calls == []
    assert open_sessions == {}
    assert len(close_calls) == 2
    assert close_calls[1]["json"]["episode_id"] == {"rollout_id": "2-0", "attempt": 0}
    assert close_calls[0]["json"]["resources_session_id"] != close_calls[1]["json"]["resources_session_id"]
    assert close_calls[0]["cookies"] != close_calls[1]["cookies"]


@pytest.mark.parametrize("skip_verification", [True, False])
@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
@pytest.mark.parametrize("close_fails", [False, True])
async def test_run_closes_seeded_session_on_error_and_cancellation(
    tmp_path: Path, skip_verification: bool, error_type: type[BaseException], close_fails: bool
) -> None:
    agent = _agent(cwd=str(tmp_path), skip_verification=skip_verification)
    agent.server_client.global_config_dict = {
        "policy_model": {"responses_api_models": {"policy_model": {"host": "127.0.0.1", "port": 9002}}},
        OBSERVABILITY_ENABLED_KEY_NAME: True,
    }
    agent.server_client._build_server_base_url.side_effect = lambda config: f"http://{config['host']}:{config['port']}"
    closes: list[dict[str, Any]] = []

    async def post(server_name, url_path, json=None, cookies=None, **kwargs):
        if url_path == "/seed_session":
            return _FakeHttpResponse(
                {"resources_session_id": "sess-err"},
                cookies={"session": "seeded-cookie"},
            )
        if url_path == "/close_session":
            closes.append({"json": json, "cookies": dict(cookies or {})})
            if close_fails:
                raise ConnectionError("close failed")
            return _FakeHttpResponse({"resources_session_id": json["resources_session_id"]})
        raise AssertionError(f"Unexpected path {url_path}")

    agent.server_client.post = AsyncMock(side_effect=post)
    fabric = MagicMock()
    started = asyncio.Event()

    async def fabric_run(*args, **kwargs):
        if error_type is asyncio.CancelledError:
            started.set()
            await asyncio.Event().wait()
        raise RuntimeError("fabric failure")

    fabric.run = AsyncMock(side_effect=fabric_run)
    body = NeMoFabricAgentRunRequest.model_validate(
        {"responses_create_params": {"input": "q"}, TASK_INDEX_KEY_NAME: 5, ROLLOUT_INDEX_KEY_NAME: 2}
    )

    with patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric):
        if error_type is asyncio.CancelledError:
            task = asyncio.create_task(agent.run(MagicMock(cookies={}), body))
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(RuntimeError, match="fabric failure"):
                await agent.run(MagicMock(cookies={}), body)

    assert closes == [
        {
            "json": {"resources_session_id": "sess-err", "episode_id": {"rollout_id": "5-2", "attempt": 0}},
            "cookies": {"session": "seeded-cookie"},
        }
    ]


async def test_run_does_not_close_session_when_seed_fails(tmp_path: Path) -> None:
    agent = _agent(cwd=str(tmp_path), skip_verification=True)
    calls: list[str] = []

    async def post(server_name, url_path, **kwargs):
        calls.append(url_path)
        raise RuntimeError("seed failed")

    agent.server_client.post = AsyncMock(side_effect=post)
    body = NeMoFabricAgentRunRequest.model_validate({"responses_create_params": {"input": "q"}})

    with pytest.raises(RuntimeError, match="seed failed"):
        await agent.run(MagicMock(cookies={}), body)

    assert calls == ["/seed_session"]


async def test_run_skip_verification_returns_result_even_when_close_fails(tmp_path: Path) -> None:
    agent = _agent(cwd=str(tmp_path), skip_verification=True, skip_verification_reward=0.75)
    agent.server_client.global_config_dict = {
        "policy_model": {"responses_api_models": {"policy_model": {"host": "127.0.0.1", "port": 9002}}},
    }
    agent.server_client._build_server_base_url.side_effect = lambda config: f"http://{config['host']}:{config['port']}"
    calls: list[str] = []

    async def post(server_name, url_path, **kwargs):
        calls.append(url_path)
        if url_path == "/seed_session":
            return _FakeHttpResponse({"resources_session_id": "sess-close-fail"}, cookies={"session": "c"})
        raise RuntimeError("close failed")

    agent.server_client.post = AsyncMock(side_effect=post)
    fabric = MagicMock()
    fabric.run = AsyncMock(return_value=_FakeResult())
    body = NeMoFabricAgentRunRequest.model_validate({"responses_create_params": {"input": "q"}})

    with patch("responses_api_agents.nemo_fabric_agent.app.Fabric", return_value=fabric):
        result = await agent.run(MagicMock(cookies={}), body)

    assert result.reward == 0.75
    assert result.verification_skipped is True
    assert result.response.output[-1].content[0].text == "fabric answer"
    assert calls == ["/seed_session", "/close_session"]
