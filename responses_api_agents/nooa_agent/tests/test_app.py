# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Response and observation projection of the thin NOOA agent, without servers."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from nooa_bench.gym import CompactionRecord, GymEpisode, ModelCallRecord, ToolCallRecord
from pydantic import ValidationError

from nemo_gym.agents import (
    AGENT_OUTCOME_METADATA_KEY,
    AgentSeedSessionRequest,
    AgentSessionSetupError,
    OutcomeAction,
    agent_outcome_policy,
)
from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_runtime import DirectHTTPToolAccess
from responses_api_agents.nooa_agent import app as app_module
from responses_api_agents.nooa_agent.app import (
    NOOAAgent,
    NOOAAgentConfig,
    NOOASession,
    _task,
)


# The policy model every run has to declare; the agent has no defaults for these.
POLICY_MODEL = {
    "context_window": 262144,
    "max_output_tokens": 8192,
    "temperature": 1.0,
    "top_p": 1.0,
    "reasoning_effort": "none",
    "media_inputs": (),
}


TRAIN = {"prompt_token_ids": [1], "generation_token_ids": [2], "generation_log_probs": [-0.1]}
MESSAGE = {
    "type": "message",
    "id": "m",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "DONE", "annotations": []}],
    **TRAIN,
}
CALL = {
    "type": "function_call",
    "id": "f",
    "call_id": "c1",
    "name": "shell",
    "arguments": "{}",
    "status": "completed",
    **TRAIN,
}
USAGE = {
    "input_tokens": 10,
    "output_tokens": 2,
    "total_tokens": 12,
    "input_tokens_details": {"cached_tokens": 4},
    "output_tokens_details": {"reasoning_tokens": 1},
}


def _agent() -> NOOAAgent:
    config = NOOAAgentConfig(
        **POLICY_MODEL,
        host="127.0.0.1",
        port=1,
        entrypoint="app.py",
        name="nooa_agent",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
    )
    return NOOAAgent.model_construct(config=config)


def _episode(stop_reason="completed", calls=2, error=None) -> GymEpisode:
    records = [
        ModelCallRecord(
            "inv",
            {"input": []},
            {"id": f"r{i}", "output": [CALL if i < calls - 1 else MESSAGE], "usage": USAGE},
            200,
            1.0,
            2.0,
        )
        for i in range(calls)
    ]
    return GymEpisode(
        output_items=[CALL, {"type": "function_call_output", "call_id": "c1", "output": "ok"}, MESSAGE]
        if calls
        else [],
        conversation=[{"role": "user", "content": "task"}, CALL, MESSAGE],
        model_calls=records,
        tool_calls=[ToolCallRecord("inv", "c1", "shell", {"command": "ls"}, "ok", 1.0, 1.5, "completed")],
        return_value="DONE",
        stop_reason=stop_reason,
        error=error,
    )


def _body() -> NeMoGymResponseCreateParamsNonStreaming:
    return NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "task"}])


def test_response_drops_token_ids_when_the_model_server_captures_them():
    # Token ids on the output would make Gym keep it as it is, covering one call, instead of rebuilding
    # the whole chain of calls from the model server's records.
    response = _agent()._response(_episode(), _body(), "r-0", captured=True)
    assert [item.type for item in response.output] == ["function_call", "function_call_output", "message"]
    assert all(getattr(item, "generation_token_ids", None) is None for item in response.output)


def test_model_url_keeps_the_prefix_segments_in_the_order_the_model_server_reads(monkeypatch):
    from nemo_gym.core.correlation import parse_path
    from responses_api_agents.nooa_agent import app as app_module

    agent = _agent()
    asked = {}

    def resolve(name, **kwargs):
        asked.update(kwargs)
        return "http://model:8000/v1"

    object.__setattr__(agent, "resolve_model_base_url", resolve)
    trace = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"
    monkeypatch.setattr(app_module, "trace_context_path_segment", lambda: f"/ng-trace/{trace}")
    url = agent._model_url("/ng-rollout/3-0/training-token-capture/ng-sampling/abc/v1/responses")
    # The base must carry no segment of its own: the route already has this rollout's.
    assert asked == {"trace_context": False}
    context, rest = parse_path(url.removeprefix("http://model:8000"))
    assert (context.capture_key, context.token_capture, context.model_sampling) == ("3-0", True, "abc")
    assert context.trace_parent == trace and rest == "/v1"
    assert agent._model_url("/v1/responses").startswith("http://model:8000/ng-trace/")


def test_response_passes_training_fields_and_sums_usage():
    response = _agent()._response(_episode(), _body(), "r-0")
    assert response.status == "completed" and response.error is None
    assert [item.type for item in response.output] == ["function_call", "function_call_output", "message"]
    assert response.output[0].generation_token_ids == [2]
    assert response.usage.input_tokens == 20 and response.usage.input_tokens_details.cached_tokens == 8


@pytest.mark.parametrize(
    ("stop_reason", "limit"),
    [
        ("policy_budget_exceeded", "agent_limit"),
        ("max_output_tokens_exceeded", "model_output_limit"),
        ("max_iterations_exceeded", "agent_limit"),
        ("loop_detected", "agent_limit"),
        ("retry_limit_exceeded", "agent_limit"),
        ("text_only_limit_exceeded", "agent_limit"),
        ("result_validation_limit_exceeded", "agent_limit"),
        ("timeout_exceeded", "agent_timeout"),
    ],
)
def test_policy_limits_are_incomplete_not_failed(stop_reason, limit):
    """A stop of the policy itself leaves a sandbox Gym can grade; it is not an error of the run. The response
    names the limit that ended it, which is what rollout health reads to tell such a stop from a failed call."""
    response = _agent()._response(_episode(stop_reason=stop_reason), _body(), "r-0")
    assert response.status == "incomplete" and response.error is None
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == {"failure_kind": limit}


def test_every_incomplete_stop_names_its_limit():
    assert set(app_module._LIMIT_KINDS) == app_module._INCOMPLETE_STOP_REASONS


_SERVER = {
    "host": "127.0.0.1",
    "port": 1,
    "entrypoint": "app.py",
    "name": "nooa_agent",
    "model_server": {"type": "responses_api_models", "name": "policy_model"},
}


def test_the_defaults_are_benchagent_in_the_sandbox_with_traces_kept():
    config = NOOAAgentConfig(**POLICY_MODEL, **_SERVER)
    assert config.agent == "nooa_bench.gym:BenchAgentHarness"
    assert config.execution_mode == "sandboxed"
    assert config.timeout == 21420
    assert str(config.artifacts_dir) == "nooa-artifacts"


@pytest.mark.parametrize(
    ("setting", "advice"),
    [
        ({"nooa": {"agent_class": "nooa_atom.gym:AtomHarness"}}, "set `agent`"),
        ({"sandbox_runner_timeout_seconds": 600}, "set `timeout`"),
        ({"runtime_wheelhouse": "/wheels"}, "built on this host"),
        ({"runtime_wheelhouse_required": True}, "built on this host"),
        ({"embedded_local_shell": True}, "embedded execution mode, which was removed"),
    ],
)
def test_a_setting_this_agent_no_longer_takes_is_refused_with_its_replacement(setting, advice):
    """Ignoring such a setting would run another agent, or another limit, than the one the config asks for."""
    with pytest.raises(ValueError, match="no longer takes these settings") as refused:
        NOOAAgentConfig(**POLICY_MODEL, **_SERVER, **setting)
    assert advice in str(refused.value) and next(iter(setting)) in str(refused.value)


def test_the_embedded_execution_mode_is_refused_with_what_to_do_instead():
    """A config that asks for the removed mode does not start as if it had asked for the sandbox."""
    with pytest.raises(ValueError, match="`execution_mode: embedded` was removed") as refused:
        NOOAAgentConfig(**POLICY_MODEL, **_SERVER, execution_mode="embedded")
    assert "execution_mode: sandboxed" in str(refused.value) and "sandbox_provider" in str(refused.value)
    # The name the benchmark configs set still loads.
    assert NOOAAgentConfig(**POLICY_MODEL, **_SERVER, execution_mode="sandboxed").execution_mode == "sandboxed"


def test_a_setting_the_agent_does_not_know_is_refused():
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        NOOAAgentConfig(**POLICY_MODEL, **_SERVER, agnt="nooa_atom.gym:AtomHarness")


def test_errors_fail_with_zero_usage_when_nothing_finished():
    response = _agent()._response(_episode(stop_reason="error", calls=0, error="boom"), _body(), "r-0")
    assert response.status == "failed" and response.error.message == "boom"
    assert response.usage.total_tokens == 0
    # The verifier still sees the return value as a final message.
    assert response.output[-1].type == "message"


def test_evidence_has_one_invocation_per_id_and_no_model_call_refs():
    state = NOOASession(
        request=AgentSeedSessionRequest.model_validate(
            {
                "agent_session_id": "s",
                "episode_id": {"rollout_id": "r-0"},
                "task_id": {"task_id": "t", "taskset": "probe"},
            }
        )
    )
    state.episode = _episode()
    bundle = _agent()._evidence(state)
    invocations = [r for r in bundle.records if r.kind == "agent_invocation"]
    tools = [r for r in bundle.records if r.kind == "tool_call"]
    assert [i.invocation_id for i in invocations] == ["inv"]
    assert invocations[0].model_calls == []  # Gym joins the capture by x-session-id
    assert invocations[0].conversation[0].role == "user"
    assert [(t.tool_name, t.status) for t in tools] == [("shell", "completed")]
    assert bundle.gaps == []


def test_a_summary_that_was_not_applied_is_failed_or_aborted_by_what_came_after():
    """A summary the agent went on without is failed; one the end of the run overtook is aborted."""
    state = NOOASession(
        request=AgentSeedSessionRequest.model_validate(
            {
                "agent_session_id": "s",
                "episode_id": {"rollout_id": "r-0"},
                "task_id": {"task_id": "t", "taskset": "probe"},
            }
        )
    )

    def summary(response_id: str, started: float, completed: float) -> ModelCallRecord:
        answer = {"id": response_id, "output": [MESSAGE], "usage": USAGE}
        return ModelCallRecord("inv", {"input": []}, answer, 200, started, completed, purpose="compaction")

    episode = _episode()  # two policy calls, each started at 1.0
    episode.model_calls[1].started_at, episode.model_calls[1].completed_at = 5.0, 6.0
    episode.model_calls += [summary("early", 2.0, 4.0), summary("late", 6.5, 9.0)]
    state.episode = episode
    outcomes = {
        r.model_calls[0].response_id: r.outcome
        for r in _agent()._evidence(state).records
        if r.kind == "context_compaction"
    }
    assert outcomes == {"early": "failed", "late": "aborted"}


def test_a_retried_summary_is_one_event_that_lists_both_helper_calls():
    """The answer a summarizer could not use and its retry are one applied summary, not a failed one too."""
    state = NOOASession(
        request=AgentSeedSessionRequest.model_validate(
            {
                "agent_session_id": "s",
                "episode_id": {"rollout_id": "r-0"},
                "task_id": {"task_id": "t", "taskset": "probe"},
            }
        )
    )
    episode = _episode()
    episode.model_calls[1].started_at, episode.model_calls[1].completed_at = 8.0, 9.0
    for response_id, started in (("first", 2.0), ("retry", 4.0)):
        answer = {"id": response_id, "output": [MESSAGE], "usage": USAGE}
        episode.model_calls.append(
            ModelCallRecord("inv", {"input": []}, answer, 200, started, started + 1.5, purpose="compaction")
        )
    episode.compactions = [CompactionRecord("inv", "automatic", "the summary", [], 6.0, helper_response_id="retry")]
    state.episode = episode
    events = [r for r in _agent()._evidence(state).records if r.kind == "context_compaction"]
    assert [(e.outcome, [m.response_id for m in e.model_calls]) for e in events] == [("completed", ["first", "retry"])]


def test_evidence_without_an_episode_records_a_gap():
    state = NOOASession(
        request=AgentSeedSessionRequest.model_validate(
            {
                "agent_session_id": "s",
                "episode_id": {"rollout_id": "r-0"},
                "task_id": {"task_id": "t", "taskset": "probe"},
            }
        )
    )
    state.failure = "timeout_exceeded"
    bundle = _agent()._evidence(state)
    assert [g.code for g in bundle.gaps] == ["observation_capture_failed"]


def test_response_leaves_usage_unknown_when_the_provider_omitted_it():
    episode = _episode()
    del episode.model_calls[0].response["usage"]
    assert _agent()._response(episode, _body(), "r-0").usage is None


# -- task text ------------------------------------------------------------------------------------


def _params(**kwargs) -> NeMoGymResponseCreateParamsNonStreaming:
    return NeMoGymResponseCreateParamsNonStreaming(**kwargs)


def test_task_text_keeps_instructions_and_preamble_in_order():
    body = _params(
        instructions="Be brief.",
        input=[
            {"role": "system", "content": "You fix bugs."},
            {"role": "developer", "content": [{"type": "input_text", "text": "Use pytest."}]},
            {"role": "user", "content": "Fix the failing test."},
            {"role": "user", "content": [{"type": "input_text", "text": "Then stop."}]},
        ],
    )
    assert _task(body) == ("Be brief.\n\nYou fix bugs.\n\nUse pytest.\n\nFix the failing test.\n\nThen stop.", [])
    assert _task(_params(input="plain")) == ("plain", [])


_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cfc0f01f00050001ff8d4d9d0000000049454e44ae426082"
)


def _image_part(data: bytes = _PNG, label: str = "image/png") -> dict:
    import base64

    return {
        "type": "input_image",
        "image_url": f"data:{label};base64,{base64.b64encode(data).decode()}",
        "detail": "auto",
    }


def test_task_keeps_the_user_turns_images_in_order():
    body = _params(
        input=[
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "Fix what the screenshot shows."}, _image_part()],
            },
            {"role": "user", "content": [_image_part(), {"type": "input_text", "text": "And this one."}]},
        ]
    )
    text, media = _task(body)
    assert text == "Fix what the screenshot shows.\n\nAnd this one."
    assert [(file.media_type, file.data) for file in media] == [("image/png", _PNG), ("image/png", _PNG)]


@pytest.mark.parametrize(
    ("input", "reason"),
    [
        # An image the sandbox would have to fetch: there is no network to fetch it with.
        (
            [
                {
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": "https://example.com/a.png", "detail": "auto"}],
                }
            ],
            "base64 data URI",
        ),
        # Media outside the user turn.
        ([{"role": "system", "content": [_image_part()]}, {"role": "user", "content": "go"}], "only in user messages"),
        # Data that is not an image the agent can be shown.
        ([{"role": "user", "content": [_image_part(b"not an image")]}], "supported media type"),
    ],
    ids=["remote-url", "system-message", "not-an-image"],
)
def test_task_refuses_media_it_cannot_hand_to_the_agent(input, reason):
    with pytest.raises(HTTPException) as info:
        _task(_params(input=input))
    assert info.value.status_code == 422 and reason in info.value.detail


def test_a_task_with_images_is_refused_for_a_run_that_declares_no_image_input():
    agent = _agent()
    _, media = _task(
        _params(input=[{"role": "user", "content": [{"type": "input_text", "text": "look"}, _image_part()]}])
    )
    with pytest.raises(HTTPException) as info:
        agent._check_media(media)
    assert info.value.status_code == 422 and "media_inputs" in info.value.detail
    agent.config.media_inputs = ("image",)
    agent._check_media(media)  # declared: accepted
    _agent()._check_media([])  # no media: nothing to declare


@pytest.mark.parametrize(
    "input",
    [
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": [{"type": "output_text", "text": "b"}]}],
        [{"type": "function_call_output", "call_id": "c", "output": "x"}],
        [{"role": "system", "content": "only a preamble"}],
        [{"role": "user", "content": "a"}, {"role": "system", "content": "late"}],
    ],
)
def test_task_text_refuses_what_nooa_cannot_replay(input):
    with pytest.raises(HTTPException) as info:
        _task(_params(input=input))
    assert info.value.status_code == 422


# -- seed cleanup ---------------------------------------------------------------------------------


@dataclass
class _Provider:
    name: str = "opensandbox"
    closed: bool = False

    async def aclose(self):
        self.closed = True


@dataclass
class _Sandbox:
    disconnected: bool = False
    stopped: bool = False
    fail_disconnect: bool = False
    fail_stop: bool = False
    commands: list[str] = field(default_factory=list)

    async def exec(self, command, *, cwd=None, timeout_s=None):
        self.commands.append(command)
        return type("R", (), {"return_code": 0, "stdout": "", "stderr": "", "error_type": None})()

    async def disconnect(self):
        if self.fail_disconnect:
            raise ConnectionError("provider gone")
        self.disconnected = True

    async def stop(self, timeout_s=None):
        if self.fail_stop:
            raise ConnectionError("provider gone")
        self.stopped = True


def _seed_request(borrowed: bool = True) -> AgentSeedSessionRequest:
    data = {"agent_session_id": "s", "episode_id": {"rollout_id": "r-0"}, "task_id": {"task_id": "t", "taskset": "p"}}
    if borrowed:
        data["sandbox_access"] = {
            "connection": {"provider_config_ref": "opensandbox", "descriptor": {"id": "sb-1"}},
            "workdir": "/app",
        }
    return AgentSeedSessionRequest.model_validate(data)


@pytest.fixture
def seeding(monkeypatch, tmp_path):
    """A sandboxed-mode agent whose provider, sandbox and model URL are fakes."""
    config = NOOAAgentConfig(
        **POLICY_MODEL,
        host="127.0.0.1",
        port=1,
        entrypoint="app.py",
        name="nooa_agent",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        sandbox_provider="opensandbox",
    )
    agent = NOOAAgent.model_construct(config=config)
    provider, sandbox = _Provider(), _Sandbox()
    urls = {"model": "http://10.1.2.3:8000/v1"}

    class _FakeAsyncSandbox:
        def __init__(self, provider):
            self.provider = provider

        async def start(self, spec, *, take_ownership=None):
            if urls.get("start_fails"):
                raise RuntimeError("no capacity")
            # As the real start: the caller owns the container from here, before files are uploaded.
            take_ownership(sandbox)
            if urls.get("upload_fails"):
                raise RuntimeError("upload failed")
            return sandbox

        @classmethod
        async def connect(cls, descriptor, *, provider):
            return sandbox

    monkeypatch.setattr(app_module, "resolve_provider_config", lambda ref, cfg: {provider.name: {}})
    monkeypatch.setattr(app_module, "resolve_provider_metadata", lambda ref, cfg: {"team": "provider", "pool": "cpu"})
    monkeypatch.setattr(app_module, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(app_module, "create_provider", lambda cfg: provider)
    monkeypatch.setattr(app_module, "AsyncSandbox", _FakeAsyncSandbox)
    monkeypatch.setattr(
        NOOAAgent, "resolve_model_base_url", lambda self, name, rollout_id=None, **kwargs: urls["model"]
    )
    monkeypatch.setattr(NOOAAgent, "effective_tool_accesses", lambda self, body: [])
    return agent, provider, sandbox, urls, monkeypatch


def test_seed_releases_a_borrowed_sandbox_when_staging_fails(seeding):
    agent, provider, sandbox, _, monkeypatch = seeding

    async def failing_stage(*args, **kwargs):
        raise RuntimeError("sandbox image uses musl libc")

    monkeypatch.setattr(app_module, "stage_runtime", failing_stage)
    with pytest.raises(RuntimeError, match="musl"):
        asyncio.run(agent._seed_agent_session_state(_seed_request()))
    assert sandbox.disconnected and not sandbox.stopped


def test_seed_hands_unreleasable_state_to_the_base_server(seeding):
    agent, provider, sandbox, _, monkeypatch = seeding
    sandbox.fail_disconnect = True

    async def failing_stage(*args, **kwargs):
        raise RuntimeError("tar: not found")

    monkeypatch.setattr(app_module, "stage_runtime", failing_stage)
    with pytest.raises(AgentSessionSetupError) as info:
        asyncio.run(agent._seed_agent_session_state(_seed_request()))
    assert isinstance(info.value.error, RuntimeError) and isinstance(info.value.state, NOOASession)


def test_seed_closes_the_provider_when_an_owned_sandbox_fails_to_start(seeding):
    agent, provider, sandbox, urls, _ = seeding
    urls["start_fails"] = True
    with pytest.raises(RuntimeError, match="no capacity"):
        asyncio.run(agent._seed_agent_session_state(_seed_request(borrowed=False)))
    assert provider.closed


def test_seed_stops_an_owned_sandbox_whose_start_fails_after_it_was_created(seeding):
    agent, provider, sandbox, urls, _ = seeding
    urls["upload_fails"] = True
    with pytest.raises(RuntimeError, match="upload failed"):
        asyncio.run(agent._seed_agent_session_state(_seed_request(borrowed=False)))
    assert sandbox.stopped


def test_seed_keeps_an_owned_sandbox_it_could_not_stop_for_a_later_close(seeding):
    """A container that exists and could not be stopped must stay reachable, or nothing can stop it later."""
    agent, provider, sandbox, urls, _ = seeding
    urls["upload_fails"] = True
    sandbox.fail_stop = True
    with pytest.raises(AgentSessionSetupError) as info:
        asyncio.run(agent._seed_agent_session_state(_seed_request(borrowed=False)))
    assert isinstance(info.value.error, RuntimeError) and "upload failed" in str(info.value.error)
    assert info.value.state.sandbox is sandbox and info.value.state.owns_sandbox
    assert not provider.closed


def test_seed_refuses_a_loopback_model_url_before_touching_the_sandbox(seeding):
    agent, provider, sandbox, urls, _ = seeding
    urls["model"] = "http://127.0.0.1:8000/v1"
    with pytest.raises(HTTPException) as info:
        asyncio.run(agent._seed_agent_session_state(_seed_request()))
    assert info.value.status_code == 422 and "loopback" in info.value.detail
    assert sandbox.commands == [] and not sandbox.disconnected


def test_seed_stages_the_runtime_and_opens_a_session(seeding):
    agent, provider, sandbox, _, monkeypatch = seeding

    async def staged(*args, **kwargs):
        return "/tmp/nemo-gym-nooa-runtime/abcd/python/bin/python3"

    monkeypatch.setattr(app_module, "stage_runtime", staged)
    state = asyncio.run(agent._seed_agent_session_state(_seed_request()))
    assert state.runtime_python == "/tmp/nemo-gym-nooa-runtime/abcd/python/bin/python3"
    assert state.session is not None and state.session.session_dir.startswith("/tmp/nemo-gym-nooa/")


def _mcp_access(name: str, *, required: bool = True, url: str = "http://tools.internal:8000/mcp"):
    from nemo_gym.server_runtime import MCPStreamableHTTPConnection, MCPToolAccess

    return MCPToolAccess(
        name=name, required=required, connection=MCPStreamableHTTPConnection(url=url, headers={"X-Key": "k"})
    )


def test_seed_keeps_granted_mcp_servers_under_their_own_names(seeding):
    agent, provider, sandbox, _, monkeypatch = seeding

    async def staged(*args, **kwargs):
        return "/tmp/nemo-gym-nooa-runtime/abcd/python/bin/python3"

    monkeypatch.setattr(app_module, "stage_runtime", staged)
    grants = [_mcp_access("docs"), _mcp_access("issue-tracker", required=False)]
    monkeypatch.setattr(NOOAAgent, "effective_tool_accesses", lambda self, body: grants)
    state = asyncio.run(agent._seed_agent_session_state(_seed_request()))
    # The worker's format: NOOA's transport name, and the grant's own name as the key.
    assert state.mcp_servers == {
        "docs": {
            "url": "http://tools.internal:8000/mcp",
            "transport": "streamable-http",
            "headers": {"X-Key": "k"},
            "required": True,
        },
        "issue-tracker": {
            "url": "http://tools.internal:8000/mcp",
            "transport": "streamable-http",
            "headers": {"X-Key": "k"},
            "required": False,
        },
    }


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (["docs.v2"], "cannot be an attribute"),
        (["2fa"], "cannot be an attribute"),
        (["class"], "cannot be an attribute"),
        (["a__b"], "cannot be an attribute"),
        (["a-b", "a_b"], "would both be self.a_b"),
    ],
)
def test_seed_refuses_mcp_servers_the_agent_could_not_name(seeding, names, message):
    agent, provider, sandbox, _, monkeypatch = seeding
    # Optional grants are refused too: a server under an invented name would mislead the task.
    grants = [_mcp_access(name, required=False) for name in names]
    monkeypatch.setattr(NOOAAgent, "effective_tool_accesses", lambda self, body: grants)
    with pytest.raises(HTTPException) as info:
        asyncio.run(agent._seed_agent_session_state(_seed_request()))
    assert info.value.status_code == 422 and message in info.value.detail
    assert sandbox.commands == [] and not sandbox.disconnected  # refused before the sandbox is touched


def _stdio_and_sse_grants(
    *, required: bool = True, env: dict[str, str] | None = None, headers: dict[str, str] | None = None
):
    """The grants the `harbor` environment server gives for a task's own stdio and SSE servers, which carry no
    environment and no headers."""
    from nemo_gym.server_runtime import MCPSSEConnection, MCPStdioConnection, MCPToolAccess

    stdio = MCPStdioConnection(command="npx", args=["@playwright/mcp"], env=env or {})
    sse = MCPSSEConnection(url="http://docs:8000/sse", headers=headers or {})
    return [
        MCPToolAccess(name="playwright", required=required, connection=stdio),
        MCPToolAccess(name="docs", required=required, connection=sse),
    ]


def test_seed_writes_a_stdio_or_sse_grant_as_a_tasks_own_server_of_that_transport(seeding):
    agent, provider, sandbox, _, monkeypatch = seeding
    monkeypatch.setattr(app_module, "stage_runtime", _python)
    monkeypatch.setattr(NOOAAgent, "effective_tool_accesses", lambda self, body: _stdio_and_sse_grants())
    state = asyncio.run(agent._seed_agent_session_state(_seed_request()))
    declared = [
        {"name": "playwright", "transport": "stdio", "command": "npx", "args": ["@playwright/mcp"]},
        {"name": "docs", "transport": "sse", "url": "http://docs:8000/sse"},
    ]
    # What the worker got for these servers before they were granted, when it read them from the task's own file.
    assert state.mcp_servers == app_module.task_tool_context({}, {"mcp_servers": declared})
    assert state.mcp_servers == {
        "playwright": {"command": "npx", "args": ["@playwright/mcp"], "required": True},
        "docs": {"url": "http://docs:8000/sse", "transport": "sse", "required": True},
    }
    # The task's file names the same servers: each is configured once, from its grant.
    assert app_module.task_tool_context(state.mcp_servers, {"mcp_servers": declared}) == state.mcp_servers


def test_a_stdio_or_sse_grant_keeps_its_environment_and_headers_in_the_form_the_installed_worker_accepts():
    grants = _stdio_and_sse_grants(required=False, env={"MAGIC_LOG": "/tmp/m.log"}, headers={"X-Key": "k"})
    servers = app_module._mcp_grants(grants, transports=("streamable-http", "sse", "stdio"))
    assert servers == {
        "playwright": {
            "command": "npx",
            "args": ["@playwright/mcp"],
            "env": {"MAGIC_LOG": "/tmp/m.log"},
            "required": False,
        },
        "docs": {"url": "http://docs:8000/sse", "transport": "sse", "headers": {"X-Key": "k"}, "required": False},
    }
    # The installed Atom harness's own check takes both, with what they carry.
    atom = pytest.importorskip("nooa_atom.gym")
    assert atom._parse_mcp_grants(servers) == {
        "playwright": (
            {
                "command": "npx",
                "transport": "stdio",
                "args": ["@playwright/mcp"],
                "env": {"MAGIC_LOG": "/tmp/m.log"},
            },
            False,
        ),
        "docs": ({"url": "http://docs:8000/sse", "transport": "sse", "headers": {"X-Key": "k"}}, False),
    }


@pytest.mark.parametrize(
    ("transports", "message"),
    [
        (("streamable-http",), "'playwright' uses the stdio transport"),
        (("streamable-http", "stdio"), "'docs' uses the sse transport"),
    ],
)
def test_seed_refuses_a_required_grant_over_a_transport_the_worker_lacks_and_leaves_an_optional_one_out(
    seeding, transports, message
):
    agent, provider, sandbox, _, monkeypatch = seeding
    monkeypatch.setattr(app_module, "stage_runtime", _python)
    agent.config.task_mcp_transports = transports
    grants = _stdio_and_sse_grants()
    monkeypatch.setattr(NOOAAgent, "effective_tool_accesses", lambda self, body: grants)
    with pytest.raises(HTTPException) as info:
        asyncio.run(agent._seed_agent_session_state(_seed_request()))
    assert info.value.status_code == 422 and message in info.value.detail
    assert sandbox.commands == [] and not sandbox.disconnected  # refused before the sandbox is touched

    grants = _stdio_and_sse_grants(required=False)
    state = asyncio.run(agent._seed_agent_session_state(_seed_request()))
    assert list(state.mcp_servers) == (["playwright"] if "stdio" in transports else [])


# -- activation outcome and close -----------------------------------------------------------------


@dataclass
class _Session:
    """Stands in for SandboxSession: runs stage then collect and exposes the supervisor's receipt.

    It propagates collect()'s exception directly. The real session records it as capture_error and
    re-raises it from execute() (the supervisor exits 0 on a timed-out worker), so these tests cover
    how collect() classifies a missing result, not SandboxSession's propagation.
    """

    sandbox: object
    session_dir: str = "/tmp/nemo-gym-nooa/x"
    timed_out: bool = False
    cleanup_confirmed: bool = True
    artifacts: object = None
    closed: bool = False
    log: str = "Traceback: ModuleNotFoundError: nooa_atom"

    @property
    def cleanup(self):
        return {"cleanup_confirmed": True, "return_code": None, "error": None, "timed_out": self.timed_out}

    async def read_output_log(self):
        return self.log

    async def execute(self, *, stage_activation, collect, timeout, close_timeout):
        await stage_activation()
        return await collect()

    async def close(self, *, timeout):
        self.closed = True


def _sandboxed_state(session: _Session) -> NOOASession:
    state = NOOASession(
        request=_seed_request(), sandbox=session.sandbox, workdir="/app", runtime_python="/runtime/python3"
    )
    state.session = session
    return state


@pytest.fixture
def worker_without_result(monkeypatch):
    async def upload_text(sandbox, *, path, text):
        pass

    async def read_text(sandbox, *, path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(app_module, "upload_text", upload_text)
    monkeypatch.setattr(app_module, "read_text", read_text)
    monkeypatch.setattr(
        NOOAAgent, "resolve_model_base_url", lambda self, name, rollout_id=None, **kwargs: "http://h:1/v1"
    )


def test_a_timed_out_worker_is_a_504_with_the_log_tail(worker_without_result):
    state = _sandboxed_state(_Session(_Sandbox(), timed_out=True))
    with pytest.raises(HTTPException) as info:
        asyncio.run(_agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses"))
    assert info.value.status_code == 504 and "ModuleNotFoundError" in info.value.detail
    assert state.failure == "timeout_exceeded"


def test_a_timed_out_worker_that_checkpointed_is_graded_as_incomplete(monkeypatch):
    """The supervisor's TERM grace lets the worker write its partial episode; Gym then verifies
    the sandbox instead of failing the rollout (Terminal-Bench grades after an agent timeout)."""
    checkpoint = _episode(stop_reason="timeout_exceeded", calls=1, error="the agent was stopped before it finished")

    async def upload_text(sandbox, *, path, text):
        pass

    async def read_text(sandbox, *, path):
        return checkpoint.to_json()

    monkeypatch.setattr(app_module, "upload_text", upload_text)
    monkeypatch.setattr(app_module, "read_text", read_text)
    monkeypatch.setattr(
        NOOAAgent, "resolve_model_base_url", lambda self, name, rollout_id=None, **kwargs: "http://h:1/v1"
    )
    state = _sandboxed_state(_Session(_Sandbox(), timed_out=True))
    response = asyncio.run(_agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses"))
    assert response.status == "incomplete" and response.error is None
    assert state.failure is None
    evidence = _agent()._evidence(state)
    assert {r.status for r in evidence.records if hasattr(r, "stop_reason")} == {"incomplete"}
    assert evidence.gaps[0].code == "timeout_exceeded"
    # The invocation names the stop as a timeout, which rollout health reads.
    invocations = [record for record in evidence.records if record.kind == "agent_invocation"]
    assert invocations and all(i.status == "incomplete" and i.error_type == "timeout" for i in invocations)


def _receipt(verdict: str, *codes: str) -> str:
    return json.dumps({"phase": "pending", "verdict": verdict, "violations": [{"code": code} for code in codes]})


@pytest.mark.parametrize(
    ("stop_reason", "receipt", "refused"),
    [
        # No rule broken up to the stop: the work so far is graded, as without a policy.
        ("timeout_exceeded", _receipt("incomplete"), None),
        ("checkpoint", _receipt("incomplete"), None),
        # The worker was killed before it could take back a result that knows nothing of a broken rule.
        ("timeout_exceeded", _receipt("fail", "title_mutation"), "names a broken rule \\(title_mutation\\)"),
        ("checkpoint", _receipt("fail", "title_mutation"), "names a broken rule \\(title_mutation\\)"),
        ("checkpoint", _receipt("fail"), "names a broken rule \\(verdict fail\\)"),
        ("checkpoint", "not json", "receipt is not JSON"),
        ("checkpoint", None, "policy receipt cannot be read"),
    ],
)
def test_a_stopped_run_under_a_policy_is_graded_only_if_its_receipt_names_no_broken_rule(
    monkeypatch, stop_reason, receipt, refused
):
    """A killed worker can leave a result that was written before a rule was broken. The policy guard
    writes its receipt at once when a rule is broken, so Gym reads the receipt before it grades."""
    left = _episode(stop_reason=stop_reason, calls=1, error="the agent was stopped before it finished")
    left.runtime["benchmark_policy_required"] = "true"
    read: list[str] = []

    async def upload_text(sandbox, *, path, text):
        pass

    async def read_text(sandbox, *, path):
        read.append(path)
        if not path.endswith(".atom-policy.json"):
            return left.to_json()
        if receipt is None:
            raise FileNotFoundError(path)
        return receipt

    monkeypatch.setattr(app_module, "upload_text", upload_text)
    monkeypatch.setattr(app_module, "read_text", read_text)
    monkeypatch.setattr(
        NOOAAgent, "resolve_model_base_url", lambda self, name, rollout_id=None, **kwargs: "http://h:1/v1"
    )
    state = _sandboxed_state(_Session(_Sandbox(), timed_out=True))
    run = _agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses")
    if refused is None:
        response = asyncio.run(run)
        assert response.status == "incomplete" and state.failure is None
    else:
        with pytest.raises(RuntimeError, match=refused):
            asyncio.run(run)
        assert state.episode is None and "not graded" in state.failure
    # The receipt is the file beside the result.
    assert read[1] == read[0] + ".atom-policy.json"


def test_a_stopped_run_without_a_policy_reads_no_receipt(monkeypatch):
    left = _episode(stop_reason="timeout_exceeded", calls=1, error="the agent was stopped before it finished")
    read: list[str] = []

    async def upload_text(sandbox, *, path, text):
        pass

    async def read_text(sandbox, *, path):
        read.append(path)
        return left.to_json()

    monkeypatch.setattr(app_module, "upload_text", upload_text)
    monkeypatch.setattr(app_module, "read_text", read_text)
    monkeypatch.setattr(
        NOOAAgent, "resolve_model_base_url", lambda self, name, rollout_id=None, **kwargs: "http://h:1/v1"
    )
    state = _sandboxed_state(_Session(_Sandbox(), timed_out=True))
    response = asyncio.run(_agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses"))
    assert response.status == "incomplete" and len(read) == 1


def test_a_crashed_worker_surfaces_its_log_and_is_recorded_as_the_failure(worker_without_result):
    state = _sandboxed_state(_Session(_Sandbox(), timed_out=False))
    with pytest.raises(RuntimeError, match="without a result.*ModuleNotFoundError"):
        asyncio.run(_agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses"))
    assert state.failure.startswith("RuntimeError: NOOA worker exited without a result")
    assert _agent()._evidence(state).gaps[0].detail == state.failure


def test_close_reports_the_supervisors_confirmation():
    session = _Session(_Sandbox(), cleanup_confirmed=False)
    state = _sandboxed_state(session)
    response = asyncio.run(_agent()._close_agent_session_state(state))
    assert response.cleanup_confirmed is False and session.closed and state.closing


def test_closing_a_session_whose_seed_never_opened_the_workers_session_reports_no_confirmation():
    # The state a failed seed hands to the base server: a sandbox, and no harness process to confirm.
    sandbox = _Sandbox()
    state = NOOASession(request=_seed_request(), sandbox=sandbox, workdir="/app")
    response = asyncio.run(_agent()._close_agent_session_state(state))
    assert response.cleanup_confirmed is None and sandbox.disconnected


def test_responses_fences_closing_sessions_and_foreign_retries(monkeypatch):
    agent = _agent()
    state = _sandboxed_state(_Session(_Sandbox()))
    monkeypatch.setattr(NOOAAgent, "_agent_session_id_from_request", lambda self, request: "s")
    monkeypatch.setattr(NOOAAgent, "_require_agent_session", lambda self, session_id: state)
    monkeypatch.setattr(NOOAAgent, "url_path_for_request", lambda self, path, request: "/ng-rollout/r-0/v1/responses")
    request = type("Req", (), {"path_params": {"rollout_id": "r-0"}})()

    async def never(*args, **kwargs):
        await asyncio.sleep(3600)

    monkeypatch.setattr(NOOAAgent, "_execute", never)

    async def scenario():
        first = asyncio.create_task(agent.responses(request, _body()))
        await asyncio.sleep(0)
        with pytest.raises(HTTPException) as info:
            await agent.responses(request, _params(input="a different task"))
        assert info.value.status_code == 409 and "another activation" in info.value.detail
        async with state.lock:
            state.closing = True
        with pytest.raises(HTTPException) as info:
            await agent.responses(request, _body())
        assert info.value.status_code == 409 and "closing" in info.value.detail
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)

    asyncio.run(scenario())


def test_media_inputs_config_is_validated():
    base = {
        "host": "127.0.0.1",
        "port": 1,
        "entrypoint": "app.py",
        "name": "nooa_agent",
        "model_server": {"type": "responses_api_models", "name": "policy_model"},
    }
    base = {**base, **POLICY_MODEL}
    assert app_module.NOOAAgentConfig.model_validate(base).media_inputs == ()
    assert app_module.NOOAAgentConfig.model_validate({**base, "media_inputs": ["image"]}).media_inputs == ("image",)
    with pytest.raises(Exception, match="gif"):
        app_module.NOOAAgentConfig.model_validate({**base, "media_inputs": ["gif"]})


@pytest.mark.parametrize("missing", sorted(POLICY_MODEL))
def test_every_policy_model_setting_is_required(missing):
    """A run describes its model in full: there is no default to fall back on, for any of the six."""
    base = {
        "host": "127.0.0.1",
        "port": 1,
        "entrypoint": "app.py",
        "name": "nooa_agent",
        "model_server": {"type": "responses_api_models", "name": "policy_model"},
        **{key: value for key, value in POLICY_MODEL.items() if key != missing},
    }
    with pytest.raises(Exception, match=missing):
        app_module.NOOAAgentConfig.model_validate(base)


def test_declared_sampling_is_sent_unless_the_request_sets_its_own():
    agent = _agent()
    plain = NeMoGymResponseCreateParamsNonStreaming.model_validate({"input": "task"})
    assert agent._sampling(plain) == {"temperature": 1.0, "top_p": 1.0, "max_output_tokens": 8192}
    own = NeMoGymResponseCreateParamsNonStreaming.model_validate(
        {"input": "task", "temperature": 0.2, "max_output_tokens": 512, "reasoning": {"effort": "low"}}
    )
    assert agent._sampling(own) == {
        "temperature": 0.2,
        "top_p": 1.0,
        "max_output_tokens": 512,
        "reasoning": {"effort": "low"},
    }
    agent.config.reasoning_effort = "high"
    assert agent._sampling(plain)["reasoning"] == {"effort": "high"}


def test_a_timeout_result_the_supervisor_does_not_vouch_for_is_a_failure(monkeypatch):
    """A `timeout_exceeded` result without a timed-out receipt is a stop nobody asked for (or a forged
    file), not a gradable budget stop."""
    forged = _episode(stop_reason="timeout_exceeded", calls=1, error="the agent was stopped before it finished")

    async def upload_text(sandbox, *, path, text):
        pass

    async def read_text(sandbox, *, path):
        return forged.to_json()

    monkeypatch.setattr(app_module, "upload_text", upload_text)
    monkeypatch.setattr(app_module, "read_text", read_text)
    monkeypatch.setattr(
        NOOAAgent, "resolve_model_base_url", lambda self, name, rollout_id=None, **kwargs: "http://h:1/v1"
    )
    state = _sandboxed_state(_Session(_Sandbox(), timed_out=False))
    with pytest.raises(RuntimeError, match="supervisor did not stop it at the budget"):
        asyncio.run(_agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses"))
    assert state.failure.startswith("RuntimeError: NOOA worker reported a budget stop")
    assert _agent()._evidence(state).gaps[0].code == "observation_capture_failed"


# -- trace artifacts ------------------------------------------------------------------------------


def _artifact_agent(tmp_path) -> NOOAAgent:
    config = NOOAAgentConfig(
        **POLICY_MODEL,
        host="127.0.0.1",
        port=1,
        entrypoint="app.py",
        name="nooa_agent",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        artifacts_dir=tmp_path / "artifacts",
    )
    return NOOAAgent.model_construct(config=config)


def test_trace_artifacts_are_copied_out_under_the_rollout_id(tmp_path):
    import io
    import tarfile

    class Sandbox(_Sandbox):
        async def download(self, remote_path, local_path):
            with tarfile.open(local_path, "w:gz") as bundle:
                data = b'{"span": 1}\n'
                member = tarfile.TarInfo("traces/run.jsonl")
                member.size = len(data)
                bundle.addfile(member, io.BytesIO(data))

    state = NOOASession(request=_seed_request(), sandbox=Sandbox(), workdir="/app")
    asyncio.run(_artifact_agent(tmp_path)._collect_artifacts(state, "/tmp/session/artifacts"))
    assert state.artifact_failure is None
    assert (tmp_path / "artifacts" / "r-0" / "traces" / "run.jsonl").read_text() == '{"span": 1}\n'


def test_a_failed_trace_copy_is_a_gap_not_a_failed_run(tmp_path):
    class Sandbox(_Sandbox):
        async def download(self, remote_path, local_path):
            raise ConnectionError("provider gone")

    agent = _artifact_agent(tmp_path)
    state = NOOASession(request=_seed_request(), sandbox=Sandbox(), workdir="/app")
    asyncio.run(agent._collect_artifacts(state, "/tmp/session/artifacts"))
    assert state.artifact_failure == "ConnectionError: provider gone"
    state.episode = _episode()
    gaps = agent._evidence(state).gaps
    assert [(gap.code, gap.detail) for gap in gaps] == [
        ("trace_artifacts_unavailable", "ConnectionError: provider gone")
    ]


def test_a_slow_trace_copy_is_given_up_and_recorded_without_losing_the_result(tmp_path):
    """The copy shares the time the session has to collect the result; it must not use it all."""

    class Sandbox(_Sandbox):
        async def download(self, remote_path, local_path):
            await asyncio.sleep(30)

    agent = _artifact_agent(tmp_path)
    agent.config.close_timeout = 4
    state = NOOASession(request=_seed_request(), sandbox=Sandbox(), workdir="/app")

    async def collect() -> float:
        started = asyncio.get_running_loop().time()
        await agent._collect_artifacts(state, "/tmp/session/artifacts")
        return asyncio.get_running_loop().time() - started

    assert asyncio.run(collect()) < agent.config.close_timeout  # back inside the session's own limit
    assert state.artifact_failure.startswith("TimeoutError")
    state.episode = _episode()
    assert [gap.code for gap in agent._evidence(state).gaps] == ["trace_artifacts_unavailable"]


@pytest.mark.parametrize(
    ("episode", "task_context", "copy_fails", "refused"),
    [
        (_episode(), None, False, None),
        (_episode(), {"skills_dir": "/task/skills"}, False, "did not hand it to the agent"),
        (_episode(stop_reason="timeout_exceeded", calls=1), None, False, "supervisor did not stop it at the budget"),
        (_episode(stop_reason="loop_detected", calls=1), None, False, "could not confirm"),
        # A copy that fails is a gap of its own: the refusal is still what the run reports.
        (_episode(), {"skills_dir": "/task/skills"}, True, "did not hand it to the agent"),
    ],
    ids=["graded", "skills-not-bound", "unvouched-budget-stop", "unconfirmed-close", "refused-and-copy-failed"],
)
def test_a_refused_run_keeps_its_trace(worker, tmp_path, episode, task_context, copy_fails, refused):
    """The trace is what explains a run that is not graded, so it is copied out before the checks that refuse
    a result, once, and a refusal is raised whatever the copy did."""
    import io
    import tarfile

    downloads: list[str] = []

    class Sandbox(_Sandbox):
        async def download(self, remote_path, local_path):
            downloads.append(remote_path)
            if copy_fails:
                raise ConnectionError("provider gone")
            with tarfile.open(local_path, "w:gz") as bundle:
                data = b'{"span": 1}\n'
                member = tarfile.TarInfo("traces/run.jsonl")
                member.size = len(data)
                bundle.addfile(member, io.BytesIO(data))

    if episode.stop_reason == "loop_detected":
        episode.runtime["cleanup_unconfirmed"] = CLOSE_FAILED
    worker.result = episode.to_json()
    state = _sandboxed_state(_Session(Sandbox()))
    state.task_context = task_context
    run = _artifact_agent(tmp_path)._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses")
    if refused is None:
        asyncio.run(run)
        assert state.failure is None
    else:
        with pytest.raises(RuntimeError, match=refused):
            asyncio.run(run)
        assert state.episode is None and refused in state.failure
    assert downloads == ["/tmp/nemo-gym-nooa/x/artifacts.tar.gz"]
    trace = tmp_path / "artifacts" / "r-0" / "traces" / "run.jsonl"
    if copy_fails:
        assert not trace.exists() and state.artifact_failure == "ConnectionError: provider gone"
    else:
        assert trace.read_text() == '{"span": 1}\n' and state.artifact_failure is None


def test_the_response_id_is_the_root_agents_last_model_response():
    episode = _episode()
    episode.terminal_response_id = "resp_root_final"
    assert _agent()._response(episode, _body(), "r-0").id == "resp_root_final"
    # A rollout with no finished model response still has an id.
    assert _agent()._response(_episode(calls=0, stop_reason="error", error="boom"), _body(), "r-0").id == "nooa-r-0"


def test_the_runtime_cache_key_follows_a_local_nooa_checkout(tmp_path, monkeypatch):
    import subprocess

    from responses_api_agents.nooa_agent import app as app_module

    def git(*arguments):
        subprocess.run(["git", "-C", str(tmp_path), *arguments], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "module.py").write_text("VALUE = 1\n")
    git("add", "module.py")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "one")

    class Local:
        def read_text(self, name):
            return json.dumps({"url": tmp_path.as_uri(), "dir_info": {"editable": True}})

    class Pinned:
        def read_text(self, name):
            return json.dumps({"url": "https://example.com/nooa.tar.gz", "archive_info": {}})

    monkeypatch.setattr(app_module, "_NOOA_PACKAGES", ("nooa",))
    monkeypatch.setattr(app_module.importlib.metadata, "distribution", lambda package: Local())
    clean = app_module._local_source_state()
    assert clean is not None and clean == app_module._local_source_state()
    # An uncommitted edit is a different runtime: the cached one would run the old code.
    (tmp_path / "module.py").write_text("VALUE = 2\n")
    assert app_module._local_source_state() != clean
    # A NOOA pinned to a commit or an archive needs no such key: the requirement already names the code.
    monkeypatch.setattr(app_module.importlib.metadata, "distribution", lambda package: Pinned())
    assert app_module._local_source_state() is None


def test_the_final_text_is_the_agents_report_not_a_dump_of_its_result():
    """A verifier that grades the last assistant text (an answer tag, a number) must find the answer there."""
    from responses_api_agents.nooa_agent.app import _final_text

    result = {
        "solution_description": "Read the filings and added the two figures.",
        "evidence": "Both tables agree.",
        "how_to_verify": "Recompute from table 3.",
        "report": "<REASONING>12 + 30</REASONING><FINAL_ANSWER>42</FINAL_ANSWER>",
    }
    assert _final_text(result) == "<REASONING>12 + 30</REASONING><FINAL_ANSWER>42</FINAL_ANSWER>"
    # The exact output the task asked for wins over the report written around it.
    assert _final_text({**result, "value": "<FINAL_ANSWER>42</FINAL_ANSWER>"}) == "<FINAL_ANSWER>42</FINAL_ANSWER>"
    assert _final_text({**result, "value": ""}) == result["report"]
    assert _final_text(type("Result", (), {"report": "done: 42"})()) == "done: 42"
    # Anything without a report is given as it is: a plain agent's text answer, or another structure.
    assert _final_text("DONE") == "DONE"
    assert _final_text({"answer": 42}) == "{'answer': 42}"
    assert _final_text({"report": "  "}) == "{'report': '  '}"


@pytest.mark.parametrize(
    "timed_out, stop_reason, said",
    [(True, "timeout_exceeded", "killed at its budget"), (False, "error", "ended without a final result")],
)
def test_a_checkpoint_left_behind_is_settled_by_how_the_supervisor_saw_the_worker_end(timed_out, stop_reason, said):
    from responses_api_agents.nooa_agent.app import _settle_checkpoint

    episode = _episode(stop_reason="checkpoint", calls=2)
    settled = _settle_checkpoint(episode, timed_out=timed_out)
    assert settled.stop_reason == stop_reason and said in settled.error
    assert "2 model call(s)" in settled.error and len(settled.model_calls) == 2  # the records are kept
    # A finished result is left as it is.
    done = _episode(stop_reason="completed")
    assert _settle_checkpoint(done, timed_out=timed_out).stop_reason == "completed"


def test_a_result_of_another_payload_version_is_refused():
    from responses_api_agents.nooa_agent.app import PAYLOAD_VERSION, _check_payload_version

    episode = _episode()
    _check_payload_version(episode)  # a worker from before versions wrote none
    episode.runtime["payload_version"] = str(PAYLOAD_VERSION)
    _check_payload_version(episode)
    episode.runtime["payload_version"] = "2"
    with pytest.raises(RuntimeError, match="do not match"):
        _check_payload_version(episode)


def test_the_payload_names_its_version():
    from responses_api_agents.nooa_agent.app import PAYLOAD_VERSION

    agent = _agent()
    state = NOOASession(request=_seed_request(), sandbox=_Sandbox(), workdir="/app")
    payload = agent._payload(state, "task", "http://model/v1", _params(input="task"))
    assert payload["payload_version"] == PAYLOAD_VERSION == 1


# -- what the response says -----------------------------------------------------------------------


def _rejected(status_code: int, answer: dict | None) -> GymEpisode:
    """An episode that ended on a model request the upstream server refused."""
    episode = _episode(stop_reason="error", error="ModelRequestError: the request failed")
    episode.model_calls[-1].status_code, episode.model_calls[-1].response = status_code, answer
    return episode


@pytest.mark.parametrize("status_code", [400, 429, 503])
def test_a_refused_model_request_is_a_failed_response_that_names_the_upstream_status(status_code):
    """The environment server classifies the failure from this outcome, not from the agent's HTTP 200."""
    episode = _rejected(status_code, {"error": {"message": "the prompt is longer than the context window"}})
    response = _agent()._response(episode, _body(), "r-0")
    assert response.status == "failed"
    assert response.error.message == "the prompt is longer than the context window"
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == {
        "failure_kind": "model_request_error",
        "status_code": status_code,
    }


def test_a_refused_model_request_without_an_upstream_message_keeps_the_episodes_error():
    response = _agent()._response(_rejected(502, None), _body(), "r-0")
    assert response.status == "failed" and response.error.message == "ModelRequestError: the request failed"
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY])["status_code"] == 502


@pytest.mark.parametrize("stop_reason", ["completed", *sorted(app_module._INCOMPLETE_STOP_REASONS)])
def test_a_run_that_completed_or_stopped_at_a_limit_is_graded(stop_reason):
    """Gym grades these: what the sandbox holds is the agent's work on the task. A completed run states no
    outcome; a run a limit ended names the limit, and the Environment Server still verifies it."""
    response = _agent()._response(_episode(stop_reason=stop_reason, error="boom"), _body(), "r-0")
    assert response.status == ("completed" if stop_reason == "completed" else "incomplete")
    assert (AGENT_OUTCOME_METADATA_KEY in response.metadata) == (stop_reason != "completed")
    assert agent_outcome_policy(response) is OutcomeAction.VERIFY


@pytest.mark.parametrize("stop_reason", ["error", "checkpoint", "anything the worker may add"])
def test_a_run_that_broke_is_not_graded(stop_reason):
    """A failed response that states no outcome is graded as it is, which would score a crash 0."""
    response = _agent()._response(_episode(stop_reason=stop_reason, error="boom"), _body(), "r-0")
    assert response.status == "failed"
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == {"failure_kind": "unknown"}
    assert agent_outcome_policy(response) is not OutcomeAction.VERIFY


def test_the_response_model_is_the_requests_or_a_fixed_name():
    assert _agent()._response(_episode(), _body(), "r-0").model == "nooa"
    assert _agent()._response(_episode(), _params(input="task", model="served-policy"), "r-0").model == "served-policy"


def test_the_response_echoes_the_requests_tools_and_tool_settings():
    body = _params(input="task", tools=[_TOOL], tool_choice="required", parallel_tool_calls=False)
    response = _agent()._response(_episode(), body, "r-0")
    assert [(tool.type, tool.name) for tool in response.tools] == [("function", "lookup")]
    assert response.tool_choice == "required" and response.parallel_tool_calls is False
    assert _agent()._response(_episode(), _body(), "r-0").tools == []


def test_the_response_metadata_says_how_the_harness_ran_and_what_the_worker_reported():
    episode = _episode()
    episode.runtime = {"python": "/runtime/python3", "payload_version": "1"}
    assert _agent()._response(episode, _body(), "r-0").metadata == {
        "harness_execution": "sandboxed",
        "harness_python": "/runtime/python3",
        "harness_payload_version": "1",
    }


def test_a_run_that_ended_on_a_tool_output_gets_its_return_value_as_the_final_message():
    """A verifier that grades the last assistant text needs one, also when the policy's last item was a tool's."""
    episode = _episode()
    episode.output_items = episode.output_items[:2]
    output = _agent()._response(episode, _body(), "r-0").output
    assert [item.type for item in output] == ["function_call", "function_call_output", "message"]
    assert output[-1].id == "nooa_fallback" and output[-1].content[0].text == "DONE"
    # A run that ended on the policy's own message, or returned nothing, gets no second one.
    assert [item.id for item in _agent()._response(_episode(), _body(), "r-0").output if item.type == "message"] == [
        "m"
    ]
    episode.return_value = None
    assert [item.type for item in _agent()._response(episode, _body(), "r-0").output][-1] == "function_call_output"


# -- evidence details -----------------------------------------------------------------------------


def test_an_errored_run_records_its_stop_reason_as_the_gap_and_fails_its_invocations():
    state = NOOASession(request=_seed_request())
    state.episode = _episode(stop_reason="error", error="AgentError: the agent raised")
    bundle = _agent()._evidence(state)
    assert [(gap.code, gap.detail) for gap in bundle.gaps] == [("error", "AgentError: the agent raised")]
    invocations = [record for record in bundle.records if record.kind == "agent_invocation"]
    assert [(i.status, i.stop_reason, i.error_type) for i in invocations] == [("failed", "error", None)]


def test_a_tool_call_that_neither_completed_nor_failed_is_recorded_as_incomplete():
    state = NOOASession(request=_seed_request())
    state.episode = _episode()
    state.episode.tool_calls = [
        ToolCallRecord("inv", "c1", "shell", {}, "ok", 1.0, 1.5, "completed"),
        ToolCallRecord("inv", "c2", "shell", {}, "no", 2.0, 2.25, "failed"),
        ToolCallRecord("inv", "c3", "shell", {}, None, 3.0, 0.0, "running"),
    ]
    tools = [record for record in _agent()._evidence(state).records if record.kind == "tool_call"]
    assert [(t.tool_call_id, t.status) for t in tools] == [("c1", "completed"), ("c2", "failed"), ("c3", "incomplete")]
    # The duration is the harness's own clock: end minus start, and unknown for a call that never ended.
    assert [(t.duration_ms, t.completed_at, t.timing_source) for t in tools] == [
        (500.0, 1.5, "harness"),
        (250.0, 2.25, "harness"),
        (None, None, "harness"),
    ]


# -- config ranges --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("context_window", 0),
        ("max_output_tokens", 0),
        ("top_p", 0),
        ("top_p", 1.5),
        ("temperature", -0.1),
        ("reasoning_effort", "extreme"),
        ("max_policy_calls", 0),
        ("timeout", 0),
        ("close_timeout", 0),
        ("shell_timeout_seconds", 0),
    ],
)
def test_a_setting_outside_its_range_is_refused(setting, value):
    with pytest.raises(ValidationError) as refused:
        NOOAAgentConfig(**{**POLICY_MODEL, **_SERVER, setting: value})
    assert [error["loc"] for error in refused.value.errors()] == [(setting,)]


# -- seed refusals and owned sandboxes ------------------------------------------------------------


def _direct_access(name: str = "tools", cookies: dict[str, str] | None = None) -> DirectHTTPToolAccess:
    return DirectHTTPToolAccess(
        name=name, required=True, base_url="http://tools.internal:8000", headers={"X-Key": "k"}, cookies=cookies or {}
    )


async def _python(*args, **kwargs) -> str:
    return "/runtime/python3"


def test_seed_refuses_a_request_that_brings_no_sandbox_when_none_is_configured():
    with pytest.raises(HTTPException) as info:
        asyncio.run(_agent()._seed_agent_session_state(_seed_request(borrowed=False)))
    assert info.value.status_code == 422 and "sandbox_provider" in info.value.detail


def test_seed_refuses_two_direct_http_grants_before_touching_the_sandbox(seeding):
    agent, provider, sandbox, _, monkeypatch = seeding
    grants = [_direct_access("tools"), _direct_access("more-tools")]
    monkeypatch.setattr(NOOAAgent, "effective_tool_accesses", lambda self, body: grants)
    monkeypatch.setattr(app_module, "create_provider", lambda cfg: pytest.fail("a provider was created"))
    with pytest.raises(HTTPException) as info:
        asyncio.run(agent._seed_agent_session_state(_seed_request()))
    assert info.value.status_code == 422 and "at most one direct HTTP tool grant" in info.value.detail
    assert sandbox.commands == [] and not sandbox.disconnected


def test_seed_closes_the_provider_when_a_lent_sandbox_cannot_be_reached(seeding):
    agent, provider, sandbox, _, monkeypatch = seeding

    async def connect(descriptor, *, provider):
        raise ConnectionError("sandbox sb-1 is gone")

    monkeypatch.setattr(app_module.AsyncSandbox, "connect", connect)
    with pytest.raises(ConnectionError, match="sb-1 is gone"):
        asyncio.run(agent._seed_agent_session_state(_seed_request()))
    assert provider.closed and not sandbox.disconnected and not sandbox.stopped


@pytest.mark.parametrize(
    ("sandbox_config", "workdir"),
    [({"image": "python:3.13-slim"}, "/app"), ({"image": "python:3.13-slim", "workdir": "/work"}, "/work")],
)
def test_a_sandbox_the_agent_creates_takes_sandbox_config_and_works_in_app_by_default(
    seeding, sandbox_config, workdir
):
    agent, provider, sandbox, _, monkeypatch = seeding
    agent.config.sandbox_config = sandbox_config
    specs = []
    start = app_module.AsyncSandbox.start

    async def recording_start(self, spec, *, take_ownership=None):
        specs.append(spec)
        return await start(self, spec, take_ownership=take_ownership)

    monkeypatch.setattr(app_module.AsyncSandbox, "start", recording_start)
    monkeypatch.setattr(app_module, "stage_runtime", _python)
    state = asyncio.run(agent._seed_agent_session_state(_seed_request(borrowed=False)))
    assert [(spec.image, spec.workdir) for spec in specs] == [("python:3.13-slim", workdir)]
    assert state.owns_sandbox and state.workdir == workdir and state.session.owns_sandbox
    assert sandbox.commands[0] == f"mkdir -p -- {workdir}"  # an image need not have the folder


def test_a_sandbox_the_agent_creates_has_the_providers_labels_and_a_time_to_live(seeding):
    """A sandbox this server could not stop must be reclaimed by its provider, and carry the provider's labels."""
    agent, provider, sandbox, _, monkeypatch = seeding
    agent.config.timeout = 600
    agent.config.sandbox_config = {"image": "python:3.13-slim", "metadata": {"pool": "gpu", "run": "r1"}}
    specs = []
    start = app_module.AsyncSandbox.start

    async def recording_start(self, spec, *, take_ownership=None):
        specs.append(spec)
        return await start(self, spec, take_ownership=take_ownership)

    monkeypatch.setattr(app_module.AsyncSandbox, "start", recording_start)
    monkeypatch.setattr(app_module, "stage_runtime", _python)
    asyncio.run(agent._seed_agent_session_state(_seed_request(borrowed=False)))
    (spec,) = specs
    # The provider's defaults, with the config's own values winning.
    assert spec.metadata == {"team": "provider", "pool": "gpu", "run": "r1"}
    assert spec.ttl_s == 600 + 2400

    agent.config.sandbox_config = {"image": "python:3.13-slim", "ttl_s": 90}
    asyncio.run(agent._seed_agent_session_state(_seed_request(borrowed=False)))
    assert specs[-1].ttl_s == 90  # a time to live the config sets is kept


@pytest.mark.parametrize("policy", ["model_only", "model_and_tools"])
def test_a_sandbox_the_agent_creates_is_restricted_before_it_is_created(seeding, policy):
    """`network_access` is applied to the spec the sandbox is started from, never afterwards."""
    agent, provider, sandbox, _, monkeypatch = seeding
    agent.config.network_access = policy
    agent.config.sandbox_config = {"image": "python:3.13-slim"}
    grant = DirectHTTPToolAccess.model_validate(
        {"kind": "direct_http", "name": "tools", "required": False, "base_url": "http://tools.internal:8001"}
    )
    monkeypatch.setattr(NOOAAgent, "effective_tool_accesses", lambda self, body: [grant])
    specs = []
    start = app_module.AsyncSandbox.start

    async def recording_start(self, spec, *, take_ownership=None):
        specs.append(spec)
        return await start(self, spec, take_ownership=take_ownership)

    monkeypatch.setattr(app_module.AsyncSandbox, "start", recording_start)
    monkeypatch.setattr(app_module, "stage_runtime", _python)
    asyncio.run(agent._seed_agent_session_state(_seed_request(borrowed=False)))
    (spec,) = specs
    hosts = {rule["target"] for rule in spec.provider_options["network_policy"]["egress"]}
    assert "10.1.2.3" in hosts  # the model server
    assert ("tools.internal" in hosts) == (policy == "model_and_tools")


def test_a_stdio_grant_adds_no_host_to_the_network_of_a_sandbox_the_agent_creates(seeding):
    """The worker starts a stdio server inside the sandbox, so only the SSE server's host is allowed."""
    agent, provider, sandbox, _, monkeypatch = seeding
    agent.config.network_access = "model_and_tools"
    agent.config.sandbox_config = {"image": "python:3.13-slim"}
    monkeypatch.setattr(NOOAAgent, "effective_tool_accesses", lambda self, body: _stdio_and_sse_grants())
    specs = []
    start = app_module.AsyncSandbox.start

    async def recording_start(self, spec, *, take_ownership=None):
        specs.append(spec)
        return await start(self, spec, take_ownership=take_ownership)

    monkeypatch.setattr(app_module.AsyncSandbox, "start", recording_start)
    monkeypatch.setattr(app_module, "stage_runtime", _python)
    asyncio.run(agent._seed_agent_session_state(_seed_request(borrowed=False)))
    (spec,) = specs
    hosts = {rule["target"] for rule in spec.provider_options["network_policy"]["egress"]}
    assert hosts == {"10.1.2.3", "docs"}


def test_the_default_leaves_an_owned_sandbox_on_the_providers_network(seeding):
    agent, provider, sandbox, _, monkeypatch = seeding
    assert agent.config.network_access == "inherit"
    agent.config.sandbox_config = {"image": "python:3.13-slim"}
    specs = []
    start = app_module.AsyncSandbox.start

    async def recording_start(self, spec, *, take_ownership=None):
        specs.append(spec)
        return await start(self, spec, take_ownership=take_ownership)

    monkeypatch.setattr(app_module.AsyncSandbox, "start", recording_start)
    monkeypatch.setattr(app_module, "stage_runtime", _python)
    asyncio.run(agent._seed_agent_session_state(_seed_request(borrowed=False)))
    assert "network_policy" not in (specs[0].provider_options or {})


@pytest.mark.parametrize("case", ["borrowed", "unsupported_provider", "explicit_policy", "required_tool"])
def test_a_network_restriction_that_cannot_be_enforced_refuses_the_seed_before_any_sandbox(seeding, case):
    """A restriction that silently did not apply would let a knowledge benchmark's agent look answers up."""
    agent, provider, sandbox, _, monkeypatch = seeding
    agent.config.network_access = "model_only"
    agent.config.sandbox_config = {"image": "python:3.13-slim"}
    if case == "unsupported_provider":
        provider.name = "local"
        monkeypatch.setattr(app_module, "resolve_provider_config", lambda ref, cfg: {"local": {}})
        monkeypatch.setattr(app_module, "assert_model_url_reachable_from_sandbox", lambda *args, **kwargs: None)
    if case == "explicit_policy":
        agent.config.sandbox_config = {"image": "python:3.13-slim", "provider_options": {"network_policy": {}}}
    if case == "required_tool":
        grant = DirectHTTPToolAccess.model_validate(
            {"kind": "direct_http", "name": "tools", "required": True, "base_url": "http://tools.internal:8001"}
        )
        monkeypatch.setattr(NOOAAgent, "effective_tool_accesses", lambda self, body: [grant])
    started = []

    async def refuse_start(self, spec, *, take_ownership=None):
        started.append(spec)

    async def refuse_connect(descriptor, *, provider):
        started.append(descriptor)

    monkeypatch.setattr(app_module.AsyncSandbox, "start", refuse_start)
    monkeypatch.setattr(app_module.AsyncSandbox, "connect", refuse_connect)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(agent._seed_agent_session_state(_seed_request(borrowed=case == "borrowed")))
    assert refused.value.status_code == 422  # terminal: another attempt cannot fix the configuration
    assert started == []
    # A provider that was created for the refused seed is closed again.
    assert provider.closed or case == "borrowed"


def test_closing_stops_a_sandbox_the_agent_created(seeding):
    agent, provider, sandbox, _, monkeypatch = seeding
    monkeypatch.setattr(app_module, "stage_runtime", _python)
    state = asyncio.run(agent._seed_agent_session_state(_seed_request(borrowed=False)))
    assert state.sandbox is sandbox and state.session.owns_sandbox
    asyncio.run(agent._close_agent_session_state(state))
    assert sandbox.stopped and not sandbox.disconnected


# -- close receipts -------------------------------------------------------------------------------


def test_the_close_receipt_carries_the_episodes_resource_cookies_or_else_the_grants():
    def close(*, grant: bool, episode: GymEpisode | None):
        state = NOOASession(request=_seed_request(), sandbox=_Sandbox(), workdir="/app")
        state.tool_access = _direct_access(cookies={"sid": "granted"}) if grant else None
        state.episode = episode
        return asyncio.run(_agent()._close_agent_session_state(state)).resources_cookies

    ran = _episode()
    ran.resource_cookies = {"sid": "after-the-run"}
    assert close(grant=True, episode=ran) == {"sid": "after-the-run"}
    assert close(grant=True, episode=None) == {"sid": "granted"}
    # Without a grant the agent called no resources server: there are no cookies to hand back.
    assert close(grant=False, episode=ran) is None


async def test_closing_a_sandboxed_session_does_not_wait_for_its_activation_task():
    """Closing the session stops the worker's process group, whatever this server's own task does."""
    agent = _agent()
    agent.config.close_timeout = 0.05
    session = _Session(_Sandbox())
    state = _sandboxed_state(session)

    async def stubborn():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await asyncio.sleep(0.5)

    state.execution = asyncio.create_task(stubborn())
    await agent._close_agent_session_state(state)
    assert session.closed
    state.execution.cancel()


async def test_close_during_a_live_activation_cancels_it_and_reports_what_the_session_kept():
    """The episode was never returned to this server; the session's own copy is the evidence."""
    kept = _episode(stop_reason="timeout_exceeded", calls=1, error="the agent was stopped before it finished")
    session = _Session(_Sandbox(), artifacts=kept)
    state = _sandboxed_state(session)
    state.execution = asyncio.create_task(asyncio.sleep(3600))
    receipt = await _agent()._close_agent_session_state(state)
    assert state.execution.cancelled() and session.closed and state.closing
    assert state.episode is kept
    assert [gap.code for gap in receipt.agent_observations.gaps] == ["timeout_exceeded"]
    assert [record.kind for record in receipt.agent_observations.records] == ["agent_invocation", "tool_call"]


# -- activation: refusals and retries -------------------------------------------------------------


@pytest.fixture
def activating(monkeypatch):
    """An agent with one seeded session; `calls` counts how often `_execute` ran."""
    state = _sandboxed_state(_Session(_Sandbox()))
    box = SimpleNamespace(
        agent=_agent(),
        state=state,
        session_id="s",
        request=SimpleNamespace(path_params={"rollout_id": "r-0"}),
        calls=0,
        release=asyncio.Event(),
        result=object(),
        error=None,
    )

    async def execute(self, state, task, body, route):
        box.calls += 1
        await box.release.wait()
        if box.error is not None:
            raise box.error
        return box.result

    monkeypatch.setattr(NOOAAgent, "_agent_session_id_from_request", lambda self, request: box.session_id)
    monkeypatch.setattr(NOOAAgent, "_require_agent_session", lambda self, session_id: state)
    monkeypatch.setattr(NOOAAgent, "url_path_for_request", lambda self, path, request: "/ng-rollout/r-0/v1/responses")
    monkeypatch.setattr(NOOAAgent, "_execute", execute)
    return box


_TOOL = {"type": "function", "name": "lookup", "description": "Look a word up.", "parameters": {}, "strict": False}


async def test_a_request_without_an_agent_session_is_refused(activating):
    activating.session_id = None
    with pytest.raises(HTTPException) as info:
        await activating.agent.responses(activating.request, _body())
    assert info.value.status_code == 409 and "requires an agent session" in info.value.detail
    assert activating.calls == 0 and activating.state.execution is None


async def test_a_request_on_another_rollouts_route_is_refused(activating):
    activating.request.path_params["rollout_id"] = "r-1"
    with pytest.raises(HTTPException) as info:
        await activating.agent.responses(activating.request, _body())
    assert info.value.status_code == 409 and "does not match the rollout route" in info.value.detail
    assert activating.calls == 0 and activating.state.execution is None


async def test_a_request_with_tools_is_refused_without_a_direct_http_grant(activating):
    with pytest.raises(HTTPException) as info:
        await activating.agent.responses(activating.request, _params(input="task", tools=[_TOOL]))
    assert info.value.status_code == 422 and "direct HTTP grant" in info.value.detail
    assert activating.calls == 0 and activating.state.execution is None
    # With the grant the same request starts the activation.
    activating.state.tool_access = _direct_access()
    activating.release.set()
    assert await activating.agent.responses(activating.request, _params(input="task", tools=[_TOOL])) is not None
    assert activating.calls == 1


async def test_a_retry_of_the_same_request_joins_the_one_execution(activating):
    first = asyncio.create_task(activating.agent.responses(activating.request, _body()))
    second = asyncio.create_task(activating.agent.responses(activating.request, _body()))
    await asyncio.sleep(0.01)
    assert not first.done() and not second.done()
    activating.release.set()
    assert await first is activating.result and await second is activating.result
    # A retry after the answer gets the same answer; the agent does not run again.
    assert await activating.agent.responses(activating.request, _body()) is activating.result
    assert activating.calls == 1


async def test_a_waiter_that_gives_up_leaves_the_execution_running_for_the_retry(activating):
    """A client that times out and retries must find the run it started, not a cancelled one."""
    first = asyncio.create_task(activating.agent.responses(activating.request, _body()))
    second = asyncio.create_task(activating.agent.responses(activating.request, _body()))
    await asyncio.sleep(0.01)
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    assert first.cancelled() and not activating.state.execution.done()
    activating.release.set()
    assert await second is activating.result and activating.calls == 1


async def test_a_failed_execution_fails_the_retry_the_same_way_without_running_again(activating):
    activating.error = RuntimeError("NOOA worker exited without a result")
    activating.release.set()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="exited without a result"):
            await activating.agent.responses(activating.request, _body())
    assert activating.calls == 1


# -- the worker's budget, payload and result ------------------------------------------------------


@dataclass
class _BudgetSession(_Session):
    """A session that keeps the time each execution was given."""

    budgets: list[float] = field(default_factory=list)

    async def execute(self, *, stage_activation, collect, timeout, close_timeout):
        self.budgets.append(timeout)
        return await super().execute(
            stage_activation=stage_activation, collect=collect, timeout=timeout, close_timeout=close_timeout
        )


@pytest.fixture
def worker(monkeypatch):
    """A worker that leaves `result` behind; `payloads` are the inputs it was sent."""
    box = SimpleNamespace(result=_episode().to_json(), payloads=[])

    async def upload_text(sandbox, *, path, text):
        box.payloads.append(json.loads(text))

    async def read_text(sandbox, *, path):
        return box.result

    monkeypatch.setattr(app_module, "upload_text", upload_text)
    monkeypatch.setattr(app_module, "read_text", read_text)
    monkeypatch.setattr(
        NOOAAgent, "resolve_model_base_url", lambda self, name, rollout_id=None, **kwargs: "http://h:1/v1"
    )
    return box


@pytest.mark.parametrize(
    ("metadata", "budget"),
    [(None, 21420.0), ({"agent_timeout_sec": "900"}, 900.0), ({"agent_timeout_sec": "99999"}, 21420.0)],
    ids=["no-task-timeout", "shorter-task-timeout", "longer-task-timeout"],
)
def test_a_tasks_own_timeout_can_shorten_the_workers_budget_but_not_extend_it(worker, metadata, budget):
    session = _BudgetSession(_Sandbox())
    body = _params(input="task", metadata=metadata)
    asyncio.run(_agent()._execute(_sandboxed_state(session), "task", body, "/ng-rollout/r-0/v1/responses"))
    assert session.budgets == [budget]


def test_a_model_request_may_take_the_tasks_time_budget_unless_the_run_sets_a_limit():
    agent = _agent()
    state = _sandboxed_state(_Session(_Sandbox()))
    own_budget = _params(input="task", metadata={"agent_timeout_sec": "900"})
    assert agent._payload(state, "t", "http://h:1/v1", own_budget)["model_call"] == {
        "read_timeout_seconds": 900,
        "retries": 3,
    }
    agent.config.model_call_timeout, agent.config.model_call_retries = 600, 0
    assert agent._payload(state, "t", "http://h:1/v1", own_budget)["model_call"] == {
        "read_timeout_seconds": 600,
        "retries": 0,
    }


def test_the_worker_is_sent_the_model_the_limits_and_the_tools_of_the_run(worker):
    agent = _agent()
    agent.config.max_policy_calls = 40
    agent.config.agent_kwargs = {"turn_method": "handle_batch"}
    state = _sandboxed_state(_Session(_Sandbox()))
    state.workdir = "/work"
    state.tool_access = _direct_access(cookies={"sid": "granted"})
    state.mcp_servers = {"docs": {"url": "http://docs.internal/mcp", "transport": "streamable-http"}}
    body = _params(input="task", tools=[_TOOL], temperature=0.2)
    asyncio.run(agent._execute(state, "the task", body, "/ng-rollout/r-0/v1/responses"))
    (payload,) = worker.payloads
    sent = {key: payload[key] for key in payload if key not in {"payload_version", "cookies", "task_media"}}
    assert sent == {
        "task": "the task",
        "agent": "nooa_bench.gym:BenchAgentHarness",
        "omit_requests": True,
        "agent_kwargs": {"turn_method": "handle_batch"},
        "context_window": 262144,
        "replay_reasoning": True,
        "media_inputs": [],
        "sampling": {"temperature": 0.2, "top_p": 1.0, "max_output_tokens": 8192},
        "model_url": "http://h:1/ng-rollout/r-0/v1",
        "max_policy_calls": 40,
        # The whole time budget: a request that is still generating is not cut and sent again.
        "model_call": {"read_timeout_seconds": 21420, "retries": 3},
        "shell_timeout_seconds": 180,
        "workdir": "/work",
        "tools": [_TOOL],
        "tool_access": {
            "base_url": "http://tools.internal:8000/",
            "headers": {"X-Key": "k"},
            "cookies": {"sid": "granted"},
        },
        "mcp_servers": {"docs": {"url": "http://docs.internal/mcp", "transport": "streamable-http"}},
        # No task context was left in this sandbox, and the task row carries no metadata.
        "task_context": None,
        "task_metadata": None,
        # The worker's own trace goes where this server copies it from.
        "artifacts_dir": "/tmp/nemo-gym-nooa/x/artifacts",
        "trace_jsonl": True,
        "atif": False,
    }


BOUND = json.dumps([{"source": "/task/skills/pdf-forms", "declared": "pdf-forms", "attribute": "pdf_forms"}])


@pytest.mark.parametrize(
    ("task_context", "runtime", "refused"),
    [
        ({"skills_dir": "/task/skills"}, {"task_information": "skills_dir", "task_skill_bindings": BOUND}, None),
        # A worker from before the hand-over reports nothing; one that handed over other things does not count.
        ({"skills_dir": "/task/skills"}, {}, "did not hand it to the agent"),
        ({"skills_dir": "/task/skills"}, {"task_information": "task_metadata"}, "did not hand it to the agent"),
        # Handed over is not bound: the agent's own record of the skills it bound is needed too.
        ({"skills_dir": "/task/skills"}, {"task_information": "skills_dir"}, "no record of a skill the agent bound"),
        (
            {"skills_dir": "/task/skills"},
            {"task_information": "skills_dir", "task_skill_bindings": "[]"},
            "no record of a skill the agent bound",
        ),
        (
            {"skills_dir": "/task/skills"},
            {"task_information": "skills_dir", "task_skill_bindings": "not json"},
            "no record of a skill the agent bound",
        ),
        ({"mcp_servers": []}, {}, None),  # a task without skills needs no report
        (None, {}, None),
    ],
)
def test_a_result_of_a_task_with_skills_needs_the_record_that_the_agent_bound_them(
    worker, task_context, runtime, refused
):
    """A NOOA from before task information reached the agent ignores the task's skills folder. That it
    accepted the payload is no evidence of delivery: its result would be a normal episode of a task that ran
    without its skills, so the run fails and says why."""
    episode = _episode()
    episode.runtime.update(runtime)
    worker.result = episode.to_json()
    state = _sandboxed_state(_Session(_Sandbox()))
    # What the environment server left about the task in the sandbox, as the seed read it.
    state.task_context = task_context
    run = _agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses")
    if refused is None:
        asyncio.run(run)
        assert state.episode is not None and state.failure is None
        return
    with pytest.raises(RuntimeError, match=refused):
        asyncio.run(run)
    assert state.episode is None and refused in state.failure


NO_SKILL_FILE = "the task's skills_dir '/task/skills' holds no folder with a SKILL.md"


@pytest.mark.parametrize(
    ("calls", "runtime"),
    [
        # The worker could not read the skills folder: it never named the folder as handed to the agent.
        (0, {"task_skill_error": NO_SKILL_FILE}),
        # The folder was handed over and building the agent failed before a skill was bound.
        (0, {"task_information": "skills_dir"}),
        # The agent broke after model calls, in a result of a worker that reports nothing about skills.
        (2, {}),
    ],
    ids=["unreadable-folder", "nothing-bound", "failed-after-model-calls"],
)
def test_a_failed_run_of_a_task_with_skills_keeps_the_workers_own_error(worker, calls, runtime):
    """The worker's result is already a failure that is not graded, so the missing record of the skills must
    not replace the reason the worker gave."""
    episode = _episode(stop_reason="error", calls=calls, error=NO_SKILL_FILE)
    episode.runtime.update(runtime)
    worker.result = episode.to_json()
    state = _sandboxed_state(_Session(_Sandbox()))
    state.task_context = {"skills_dir": "/task/skills"}
    response = asyncio.run(_agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses"))
    assert response.status == "failed" and response.error.message == NO_SKILL_FILE
    assert state.failure is None and state.episode.error == NO_SKILL_FILE
    assert agent_outcome_policy(response) is not OutcomeAction.VERIFY


@pytest.mark.parametrize(
    ("status_code", "action"),
    [(400, OutcomeAction.VERIFY), (413, OutcomeAction.VERIFY), (422, OutcomeAction.VERIFY), (500, None)],
)
def test_a_run_that_ended_on_a_refused_model_request_still_needs_the_record_of_the_skills(worker, status_code, action):
    """Gym grades a failed run whose last model request was refused as too large or invalid, so such a result
    is held to the same rule as a finished one: with the record it is passed on, without it it is refused."""
    state = _sandboxed_state(_Session(_Sandbox()))
    state.task_context = {"skills_dir": "/task/skills"}
    episode = _rejected(status_code, {"error": {"message": "the request is too large"}})
    worker.result = episode.to_json()
    with pytest.raises(RuntimeError, match="did not hand it to the agent"):
        asyncio.run(_agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses"))
    assert state.episode is None

    episode.runtime.update(task_information="skills_dir", task_skill_bindings=BOUND)
    worker.result = episode.to_json()
    state = _sandboxed_state(_Session(_Sandbox()))
    state.task_context = {"skills_dir": "/task/skills"}
    response = asyncio.run(_agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses"))
    assert response.status == "failed" and state.failure is None
    if action is not None:
        assert agent_outcome_policy(response) is action


CLOSE_FAILED = "RuntimeError: the shell did not stop"


@pytest.mark.parametrize(
    ("stop_reason", "timed_out", "runtime", "refused"),
    [
        # A stop that Gym grades, and a close the worker confirmed: graded as before.
        ("timeout_exceeded", True, {}, None),
        ("policy_budget_exceeded", False, {}, None),
        # The same stops with a close that failed: what the agent started may still be running.
        ("timeout_exceeded", True, {"cleanup_unconfirmed": CLOSE_FAILED}, "run stopped (timeout_exceeded)"),
        (
            "policy_budget_exceeded",
            False,
            {"cleanup_unconfirmed": CLOSE_FAILED},
            "run stopped (policy_budget_exceeded)",
        ),
        ("loop_detected", False, {"cleanup_unconfirmed": CLOSE_FAILED}, "run stopped (loop_detected)"),
        # A checkpoint of a worker killed at its budget is settled as a budget stop first, then checked.
        ("checkpoint", True, {"cleanup_unconfirmed": CLOSE_FAILED}, "run stopped (timeout_exceeded)"),
        # A finished run is not affected: the worker turns a failed close after a finished turn into an error.
        ("completed", False, {"cleanup_unconfirmed": CLOSE_FAILED}, None),
    ],
)
def test_a_stopped_run_is_graded_only_if_the_worker_confirmed_that_the_harness_was_closed(
    worker, stop_reason, timed_out, runtime, refused
):
    """A stopped run is graded on the sandbox's state. When closing the harness failed after the stop, what
    the agent started may still be running there, so the run fails and says why, quoting the worker's record."""
    episode = _episode(stop_reason=stop_reason, calls=1)
    episode.runtime.update(runtime)
    worker.result = episode.to_json()
    state = _sandboxed_state(_Session(_Sandbox(), timed_out=timed_out))
    run = _agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses")
    if refused is None:
        response = asyncio.run(run)
        assert response.status == ("completed" if stop_reason == "completed" else "incomplete")
        assert state.failure is None
        assert agent_outcome_policy(response) is OutcomeAction.VERIFY
        # The worker's record stays readable on the response of a run that is not refused.
        assert response.metadata.get("harness_cleanup_unconfirmed") == runtime.get("cleanup_unconfirmed")
        return
    with pytest.raises(RuntimeError) as info:
        asyncio.run(run)
    message = str(info.value)
    assert refused in message and f"runtime.cleanup_unconfirmed: {CLOSE_FAILED}" in message
    assert "so the run is not graded" in message
    # The activation failed: there is no episode to grade, and the close reports the reason as a gap.
    assert state.episode is None and state.failure == f"RuntimeError: {message}"
    assert _agent()._evidence(state).gaps[0].detail == state.failure


def test_a_failed_run_with_an_unconfirmed_close_stays_a_failed_run_and_keeps_the_workers_record(worker):
    """A run that failed is not graded anyway; the record of the close reaches the response's metadata."""
    episode = _episode(stop_reason="error", calls=1, error="the agent raised")
    episode.runtime["cleanup_unconfirmed"] = CLOSE_FAILED
    worker.result = episode.to_json()
    state = _sandboxed_state(_Session(_Sandbox()))
    response = asyncio.run(_agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses"))
    assert response.status == "failed" and response.error.message == "the agent raised"
    assert response.metadata["harness_cleanup_unconfirmed"] == CLOSE_FAILED
    assert agent_outcome_policy(response) is not OutcomeAction.VERIFY


def test_a_run_without_grants_sends_the_worker_no_tool_access_and_no_mcp_servers():
    state = NOOASession(request=_seed_request(), sandbox=_Sandbox(), workdir="/app")
    payload = _agent()._payload(state, "task", "http://model/v1", _body())
    assert (payload["tool_access"], payload["mcp_servers"], payload["tools"]) == (None, None, [])
    assert payload["max_policy_calls"] is None


def test_a_result_of_another_payload_version_fails_the_run_and_says_which(worker):
    episode = _episode()
    episode.runtime["payload_version"] = "2"
    worker.result = episode.to_json()
    state = _sandboxed_state(_Session(_Sandbox()))
    with pytest.raises(RuntimeError, match="wrote result version 2, but this agent reads version 1"):
        asyncio.run(_agent()._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses"))
    assert state.episode is None and state.failure.startswith("RuntimeError: NOOA's worker wrote result version 2")
    assert _agent()._evidence(state).gaps[0].detail == state.failure


def test_a_checkpoint_the_supervisor_did_not_stop_at_the_budget_is_a_failed_run_that_keeps_its_records(worker):
    """The worker was killed without warning: nothing vouches for the sandbox, but the calls it made happened."""
    worker.result = _episode(stop_reason="checkpoint", calls=2).to_json()
    agent = _agent()
    agent.config.artifacts_dir = None
    state = _sandboxed_state(_Session(_Sandbox(), timed_out=False))
    response = asyncio.run(agent._execute(state, "task", _body(), "/ng-rollout/r-0/v1/responses"))
    assert response.status == "failed"
    assert (
        response.error.message == "the worker ended without a final result; its last checkpoint holds 2 model call(s)"
    )
    assert len(state.episode.model_calls) == 2 and response.usage.total_tokens == 24
    assert [item.type for item in response.output] == ["function_call", "function_call_output", "message"]
    # The sandbox may hold half-done work: the rollout is not graded.
    assert agent_outcome_policy(response) is not OutcomeAction.VERIFY
    evidence = agent._evidence(state)
    assert [gap.code for gap in evidence.gaps] == ["error"]
    assert [(r.kind, r.status) for r in evidence.records] == [
        ("agent_invocation", "failed"),
        ("tool_call", "completed"),
    ]
