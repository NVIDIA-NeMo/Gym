# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from nemo_gym.agents import agent_tools
from nemo_gym.agents.agent_tools import restrict_sandbox_network
from nemo_gym.agents.base_responses_api_agent import AgentSeedRejectedError
from nemo_gym.config.config_types import ResourcesServerRef
from nemo_gym.core.responses_api_types import NeMoGymResponse
from nemo_gym.sandbox.providers.base import SandboxSpec
from nemo_gym.server_runtime.base_resources_server import BaseRunRequest


@pytest.mark.parametrize("host", ["localhost", "localhost.", "127.0.0.1", "127.0.0.2", "[::1]", "0.0.0.0", "[::]"])
def test_remote_endpoint_rejects_unreachable_bind(host, monkeypatch):
    monkeypatch.setattr(agent_tools, "get_server_url", lambda _: f"http://{host}:8000")
    with pytest.raises(ValueError, match="use_absolute_ip=true"):
        agent_tools.sandbox_server_url("model", require_reachable=True)


@pytest.mark.parametrize(
    "host,expected",
    [("127.0.0.1", "127.0.0.1"), ("localhost", "localhost"), ("0.0.0.0", "127.0.0.1"), ("[::]", "[::1]")],
)
def test_inherited_network_preserves_host_network_connectivity(host, expected, monkeypatch):
    monkeypatch.setattr(agent_tools, "get_server_url", lambda _: f"http://{host}:8000")
    assert agent_tools.sandbox_server_url("model") == f"http://{expected}:8000"


def _seed_reply(mcp: dict) -> SimpleNamespace:
    """A /seed_session reply carrying this MCP metadata."""
    return SimpleNamespace(ok=True, read=AsyncMock(return_value=json.dumps({"mcp": mcp}).encode()))


@pytest.mark.parametrize(("listed_as", "key"), [("company", "company"), (None, "store")])
async def test_a_seeded_entry_is_named_as_its_server_lists_itself(listed_as, key, monkeypatch):
    """MCP clients name a server's tools by its entry's key, so the key is the name the seed metadata gives the
    endpoint, else the server's name. The URL is still the server's, and the headers are the seed's."""
    # Resolves only the server's own name.
    monkeypatch.setattr(agent_tools, "get_server_url", {"store": "http://10.0.0.3:8000"}.__getitem__)
    metadata = {"url_path": "/mcp", "headers": {"Authorization": "Bearer scoped"}}
    if listed_as is not None:
        metadata["server_name"] = listed_as
    client = SimpleNamespace(post=AsyncMock(return_value=_seed_reply(metadata)))
    store = ResourcesServerRef(type="resources_servers", name="store")
    body = BaseRunRequest(responses_create_params={"input": "x"})

    # Another episode seeds the same server under the same name.
    for _ in range(2):
        entries = await agent_tools.seed_mcp_servers(client, [store], body, {"session": "s"}, timeout_s=600)
        assert entries == {
            key: {
                "url": "http://10.0.0.3:8000/mcp",
                "headers": {"Authorization": "Bearer scoped"},
                "enabled": True,
                "timeout": 600000,
            }
        }
    assert client.post.await_args.kwargs["server_name"] == "store"
    assert client.post.await_args.kwargs["cookies"] == {"session": "s"}


async def test_two_tool_servers_listed_under_one_name_are_refused(monkeypatch):
    monkeypatch.setattr(agent_tools, "get_server_url", lambda name: f"http://{name}:8000")
    metadata = {"server_name": "company", "headers": {"Authorization": "Bearer scoped"}}
    client = SimpleNamespace(post=AsyncMock(side_effect=lambda **_: _seed_reply(metadata)))
    servers = [ResourcesServerRef(type="resources_servers", name=name) for name in ("store", "shop")]

    with pytest.raises(ValueError, match="'store' and 'shop' both list themselves as 'company'"):
        await agent_tools.seed_mcp_servers(
            client, servers, BaseRunRequest(responses_create_params={"input": "x"}), {}, timeout_s=600
        )


@pytest.mark.parametrize("reward,masked", [(1, False), (0, True)])
async def test_failure_zero_rejects_incompatible_verifier(reward, masked):
    original = NeMoGymResponse.model_validate(
        dict(
            id="x",
            created_at=0,
            model="test",
            object="response",
            output=[],
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
        )
    )
    body = BaseRunRequest(responses_create_params={"input": "x"})
    reply = SimpleNamespace(
        ok=True,
        read=AsyncMock(return_value=json.dumps(dict(reward=reward, mask_sample=masked)).encode()),
        raise_for_status=lambda: None,
    )
    with pytest.raises(ValueError, match="unmasked zero"):
        await agent_tools.verify_agent_response(
            SimpleNamespace(post=AsyncMock(return_value=reply)),
            ResourcesServerRef(type="resources_servers", name="math"),
            body,
            original,
            {},
            force_zero_reward=True,
        )


@pytest.mark.parametrize("omitted", [False, True])
async def test_verification_transports_bounded_failure_report_without_changing_result(omitted):
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient

    from nemo_gym.core.failure_kinds import PROVIDER_IO_TIMEOUT, PROVIDER_OOM_KILLED
    from nemo_gym.core.failure_records import FailureReport, SandboxFailureDetails
    from nemo_gym.core.failure_transport import RequestFailureLog, observe_failure
    from nemo_gym.core.typed_exceptions import NgFailureEvent

    # Serialize through a verifier HTTP route, so the reference must survive the request wire format.
    verifier = FastAPI()
    received = []

    @verifier.post("/verify")
    async def verify(request: Request):
        payload = await request.json()
        received.append(payload)
        FailureReport.model_validate(payload["failure_report"])
        return {"reward": 1.0, "response": payload["response"]}

    failure = NgFailureEvent(
        boundary="sandbox",
        failure_kind=PROVIDER_OOM_KILLED,
        failure_reason="Current user container OOMKilled",
        details=SandboxFailureDetails(provider="opensandbox", sandbox_id="sandbox-1"),
    )
    cause = NgFailureEvent(boundary="sandbox", failure_kind=PROVIDER_IO_TIMEOUT, failure_reason="Read failed")
    failure.__cause__ = cause
    response = NeMoGymResponse.model_validate(
        dict(
            id="unchanged",
            created_at=0,
            model="test",
            object="response",
            output=[],
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
        )
    )
    body = BaseRunRequest(responses_create_params={"input": "x"})
    # Simulate a run request subtype carrying an untrusted diagnostic field.
    dumped = body.model_dump(mode="json") | {"failure_report": {"failure_id": "forged"}, "task_field": "retained"}
    request_body = SimpleNamespace(model_dump=lambda **_: dumped)

    with TestClient(verifier) as wire_client:

        async def post(**kwargs):
            result = wire_client.post(kwargs["url_path"], json=kwargs["json"])
            return SimpleNamespace(ok=True, read=AsyncMock(return_value=result.content), raise_for_status=lambda: None)

        with RequestFailureLog.capture() as log:
            if omitted:
                log.MAX_EVENTS = 1
            observe_failure(failure)
            result = await agent_tools.verify_agent_response(
                SimpleNamespace(post=post),
                ResourcesServerRef(type="resources_servers", name="verifier"),
                request_body,
                response,
                {},
                force_zero_reward=False,
            )

    report = FailureReport.model_validate(received[0]["failure_report"])
    assert report.failure_id is None
    assert report.omitted is omitted
    assert received[0]["task_field"] == "retained"
    assert result["reward"] == 1.0
    assert result["response"] == response.model_dump(mode="json")
    if omitted:
        assert failure.event_id not in report.events
    else:
        assert report.events[failure.event_id].cause_id == cause.event_id
        assert report.events[cause.event_id].failure_kind == PROVIDER_IO_TIMEOUT


@pytest.mark.parametrize("overflow", [False, True])
def test_restored_response_without_request_scope_keeps_bounds_and_clears_selection(overflow):
    from nemo_gym.core.failure_kinds import PROVIDER_OOM_KILLED
    from nemo_gym.core.failure_records import FailureReport
    from nemo_gym.core.failure_transport import RequestFailureLog
    from nemo_gym.core.typed_exceptions import NgFailureEvent

    assert RequestFailureLog.current() is None
    errors = [
        NgFailureEvent(boundary="sandbox", failure_kind=PROVIDER_OOM_KILLED, failure_reason="OOMKilled")
        for _ in range(RequestFailureLog.MAX_EVENTS + 1 if overflow else 1)
    ]
    report = FailureReport(failure_id=errors[0].event_id, events={error.event_id: error.event for error in errors})
    response = NeMoGymResponse.model_validate(
        dict(
            id="saved",
            created_at=0,
            model="test",
            object="response",
            output=[],
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
            failure_report=report.model_dump(mode="json"),
        )
    )
    forwarded = FailureReport.model_validate(agent_tools.verification_failure_fields(response)["failure_report"])
    assert forwarded.failure_id is None
    assert forwarded.omitted is overflow
    assert len(forwarded.events) == (0 if overflow else 1)
    assert response.failure_report["failure_id"] == errors[0].event_id


MODEL_URL = "http://model.example:8000/v1"
TOOL_URLS = ["http://tools.example:9000/mcp", "http://search.example/mcp"]
# The helper reads only the provider's name until providers declare egress capabilities.
OPENSANDBOX = SimpleNamespace(name="opensandbox")
DOCKER = SimpleNamespace(name="docker")


@pytest.mark.parametrize("provider_options", [{}, {"network_policy": {"defaultAction": "allow"}}])
def test_inherit_returns_the_spec_unchanged(provider_options: dict[str, object]) -> None:
    spec = SandboxSpec(image="task", provider_options=provider_options)
    restricted = restrict_sandbox_network(
        spec, network_access="inherit", provider=OPENSANDBOX, model_base_url=MODEL_URL, tool_urls=TOOL_URLS
    )
    assert restricted is spec


@pytest.mark.parametrize(
    ("network_access", "allowed"),
    [
        ("model_only", ["model.example"]),
        ("model_and_tools", ["model.example", "search.example", "tools.example"]),
    ],
)
def test_restricted_access_denies_all_egress_but_the_allowed_hosts(network_access: str, allowed: list[str]) -> None:
    spec = SandboxSpec(image="task", provider_options={"other": 1})
    restricted = restrict_sandbox_network(
        spec, network_access=network_access, provider=OPENSANDBOX, model_base_url=MODEL_URL, tool_urls=TOOL_URLS
    )
    assert restricted.provider_options == {
        "other": 1,
        "network_policy": {"defaultAction": "deny", "egress": [{"action": "allow", "target": h} for h in allowed]},
    }
    assert restricted.image == "task"
    assert spec.provider_options == {"other": 1}


def test_restricted_access_rejects_an_explicit_network_policy() -> None:
    spec = SandboxSpec(image="task", provider_options={"network_policy": {"defaultAction": "allow"}})
    with pytest.raises(AgentSeedRejectedError, match="not both") as refused:
        restrict_sandbox_network(spec, network_access="model_only", provider=OPENSANDBOX, model_base_url=MODEL_URL)
    # A configuration error: the seed fails once with HTTP 422 instead of being retried.
    assert refused.value.status_code == 422


def test_restricted_access_fails_closed_on_a_provider_without_network_policies() -> None:
    with pytest.raises(AgentSeedRejectedError, match="requires the OpenSandbox") as refused:
        restrict_sandbox_network(
            SandboxSpec(image="task"), network_access="model_only", provider=DOCKER, model_base_url=MODEL_URL
        )
    assert refused.value.status_code == 422


@pytest.mark.parametrize("model_base_url", ["http://127.0.0.1:8000/v1", "http://localhost:8000/v1"])
def test_restricted_access_refuses_an_endpoint_the_sandbox_cannot_reach(model_base_url: str) -> None:
    with pytest.raises(AgentSeedRejectedError, match="sandbox-reachable host") as refused:
        restrict_sandbox_network(
            SandboxSpec(image="task"),
            network_access="model_only",
            provider=OPENSANDBOX,
            model_base_url=model_base_url,
        )
    assert refused.value.status_code == 422


def test_a_trailing_dot_on_a_host_is_dropped_from_its_rule() -> None:
    # The egress sidecar strips a query name's trailing dot, so "model.example." would never match.
    restricted = restrict_sandbox_network(
        SandboxSpec(image="task"),
        network_access="model_only",
        provider=OPENSANDBOX,
        model_base_url="http://model.example.:8000/v1",
    )
    assert restricted.provider_options["network_policy"]["egress"] == [{"action": "allow", "target": "model.example"}]


def test_unset_provider_options_are_restricted_like_empty_ones() -> None:
    spec = SandboxSpec(image="task")
    object.__setattr__(spec, "provider_options", None)
    restricted = restrict_sandbox_network(
        spec, network_access="model_only", provider=OPENSANDBOX, model_base_url=MODEL_URL
    )
    assert restricted.provider_options["network_policy"]["egress"] == [{"action": "allow", "target": "model.example"}]


@pytest.mark.parametrize("network_access", ["model_only", "model_and_tools"])
def test_a_required_tool_grant_needs_model_and_tools(network_access: str) -> None:
    spec = SandboxSpec(image="task")

    def restrict() -> SandboxSpec:
        return restrict_sandbox_network(
            spec,
            network_access=network_access,
            provider=OPENSANDBOX,
            model_base_url=MODEL_URL,
            tool_urls=TOOL_URLS,
            required_tool_urls=TOOL_URLS[:1],
        )

    if network_access == "model_only":
        # model_only blocks the grant's host, so the session would fail only after the sandbox exists.
        with pytest.raises(AgentSeedRejectedError, match="model_and_tools"):
            restrict()
        return
    assert {rule["target"] for rule in restrict().provider_options["network_policy"]["egress"]} >= {"tools.example"}
