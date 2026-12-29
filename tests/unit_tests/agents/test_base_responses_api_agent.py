# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import logging
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock

import anyio
import httpx
import pytest
from fastapi import Body, Request
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pydantic import ConfigDict

from nemo_gym.agents.base_responses_api_agent import (
    BaseResponsesAPIAgent,
    BaseResponsesAPIAgentConfig,
    ModelEndpoint,
    SimpleResponsesAPIAgent,
    assert_model_url_reachable_from_sandbox,
    is_loopback_host,
)
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import ModelServerRef
from nemo_gym.core.model_call_sampling import ModelCallSampling, encode_model_sampling
from nemo_gym.core.responses_api_types import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_runtime.base_resources_server import (
    AggregateMetricsRequest,
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)
from nemo_gym.server_runtime.request_handling.session_routing import SessionRoutingMiddleware


class TestBaseResponsesAPIAgent:
    def test_BaseResponsesAPIAgent(self) -> None:
        config = BaseResponsesAPIAgentConfig(host="", port=0, entrypoint="", name="")
        BaseResponsesAPIAgent(config=config)

    def test_SimpleResponsesAPIAgent(self) -> None:
        config = BaseResponsesAPIAgentConfig(host="", port=0, entrypoint="", name="")

        class TestSimpleResponsesAPIAgent(SimpleResponsesAPIAgent):
            async def responses(self, body=...):
                raise NotImplementedError

            async def run(self, body=...):
                raise NotImplementedError

        agent = TestSimpleResponsesAPIAgent(config=config, server_client=MagicMock(spec=ServerClient))
        agent.setup_webserver()

    def test_agent_without_run_starts_and_its_run_answers_422(self) -> None:
        # run() is deprecated: an agent that implements only agent sessions need not define it.
        config = BaseResponsesAPIAgentConfig(host="", port=0, entrypoint="", name="")

        class SessionOnlyAgent(SimpleResponsesAPIAgent):
            async def responses(self, body=...):
                raise NotImplementedError

        agent = SessionOnlyAgent(config=config, server_client=MagicMock(spec=ServerClient))
        with TestClient(agent.setup_webserver()) as client:
            response = client.post("/run", json={"responses_create_params": {"input": "hi"}})

        assert response.status_code == 422
        assert "SessionOnlyAgent does not implement /run" in response.json()["detail"]
        assert "drive it through agent sessions from an environment server" in response.json()["detail"]

    async def test_aggregate_metrics_skip_verification_warns_and_returns_empty_metrics(self) -> None:
        config = BaseResponsesAPIAgentConfig(
            host="",
            port=0,
            entrypoint="",
            name="",
            skip_verification=True,
        )

        class TestSimpleResponsesAPIAgent(SimpleResponsesAPIAgent):
            async def responses(self, body=...):
                raise NotImplementedError

            async def run(self, body=...):
                raise NotImplementedError

        agent = TestSimpleResponsesAPIAgent(config=config, server_client=MagicMock(spec=ServerClient))
        body = AggregateMetricsRequest(verify_responses=[])

        with pytest.warns(RuntimeWarning, match="skip_verification=True"):
            result = await agent.aggregate_metrics(body)

        assert result.group_level_metrics == []
        assert result.agent_metrics == {}
        assert result.key_metrics == {}

    def _agent(self, global_config: dict, *, token_id_capture: bool = False) -> SimpleResponsesAPIAgent:
        config = BaseResponsesAPIAgentConfig(
            host="", port=0, entrypoint="", name="", token_id_capture=token_id_capture
        )

        class _Agent(SimpleResponsesAPIAgent):
            async def responses(self, body=...):
                raise NotImplementedError

            async def run(self, body=...):
                raise NotImplementedError

        client = MagicMock(spec=ServerClient)
        client.global_config_dict = global_config
        return _Agent(config=config, server_client=client)

    def test_eval_capture_prefix_applies_to_every_agent(self) -> None:
        # Evaluation capture correlates every agent.
        # It does not depend on the agent's training-token opt-in.
        body = {"_ng_task_index": 0, "_ng_rollout_index": 0}
        assert self._agent({}).rollout_id_from_run(body) is None
        assert self._agent({"observability_enabled": True}).rollout_id_from_run(body) == "0-0"

    def test_token_capture_prefix_is_scoped_to_participating_agents(self) -> None:
        # Training-token capture requires both run-level enablement and agent opt-in.
        # Correlated calls preserve ``/ng-rollout/<id>/training-token-capture``.
        # Native agents carry token ids inline and do not opt in.
        body = {"_ng_task_index": 0, "_ng_rollout_index": 0}
        gc = {"token_id_capture": {"enabled": True}}
        assert self._agent(gc, token_id_capture=False).rollout_id_from_run(body) is None
        assert self._agent(gc, token_id_capture=True).rollout_id_from_run(body) == "0-0"
        # Agent opt-in alone does not enable capture.
        assert self._agent({}, token_id_capture=True).rollout_id_from_run(body) is None


class TestModelEndpoint:
    MODEL_SERVER = ModelServerRef(type="responses_api_models", name="policy_model")

    def _agent(self, *, token_capture: bool = False) -> SimpleResponsesAPIAgent:
        config = BaseResponsesAPIAgentConfig(host="", port=0, entrypoint="", name="", token_id_capture=token_capture)

        class _Agent(SimpleResponsesAPIAgent):
            async def responses(self, body=...):
                raise NotImplementedError

            async def run(self, body=...):
                raise NotImplementedError

        client = MagicMock(spec=ServerClient)
        client.global_config_dict = OmegaConf.create(
            {
                "policy_model": {"responses_api_models": {"vllm_model": {"host": "model-host", "port": 8000}}},
                "token_id_capture": {"enabled": token_capture},
            }
        )
        client._build_server_base_url.side_effect = lambda server: ServerClient._build_server_base_url(client, server)
        return _Agent(config=config, server_client=client)

    def test_session_endpoint_wins_over_model_server_and_base_url(self) -> None:
        session_endpoint = ModelEndpoint(base_url="http://127.0.0.1:4000/v1", model="served-model")
        endpoint = self._agent().model_endpoint(
            model_server=self.MODEL_SERVER,
            rollout_id="3-1",
            base_url="https://api.example.com/v1",
            session_endpoint=session_endpoint,
        )
        assert endpoint == session_endpoint

    def test_model_server_carries_the_rollout_prefix(self) -> None:
        endpoint = self._agent().model_endpoint(
            model_server=self.MODEL_SERVER, rollout_id="3-1", base_url="https://api.example.com/v1"
        )
        assert endpoint == ModelEndpoint(base_url="http://model-host:8000/ng-rollout/3-1/v1")

    def test_model_server_without_rollout_id_is_unprefixed(self) -> None:
        endpoint = self._agent().model_endpoint(model_server=self.MODEL_SERVER)
        assert endpoint == ModelEndpoint(base_url="http://model-host:8000/v1")

    def test_model_server_keeps_the_token_capture_route(self) -> None:
        endpoint = self._agent(token_capture=True).model_endpoint(model_server=self.MODEL_SERVER, rollout_id="3-1")
        assert endpoint == ModelEndpoint(base_url="http://model-host:8000/ng-rollout/3-1/training-token-capture/v1")

    def test_configured_base_url_is_used_verbatim(self) -> None:
        endpoint = self._agent(token_capture=True).model_endpoint(
            model_server=None, rollout_id="3-1", base_url="https://api.example.com/v1"
        )
        assert endpoint == ModelEndpoint(base_url="https://api.example.com/v1")

    @pytest.mark.parametrize("base_url", [None, ""])
    def test_no_endpoint_configured_raises(self, base_url: str | None) -> None:
        with pytest.raises(ValueError, match="No model endpoint"):
            self._agent().model_endpoint(model_server=None, rollout_id="3-1", base_url=base_url)


class TestModelSampling:
    """A trained agent's model URLs carry the rollout's sampling values, whichever way the agent builds them."""

    VALUES = {"temperature": 0.6, "top_p": 0.95, "max_output_tokens": 64}
    SEGMENT = encode_model_sampling(ModelCallSampling(**VALUES))

    def _agent(self, *, observability: bool = True) -> tuple[SimpleResponsesAPIAgent, dict]:
        """An agent that records the model URLs it builds, and the record."""
        config = BaseResponsesAPIAgentConfig(host="", port=0, entrypoint="", name="agent")
        seen: dict = {}

        class _RunRequest(BaseRunRequest):
            model_config = ConfigDict(extra="allow")

        class _Agent(SimpleResponsesAPIAgent):
            async def responses(self, request: Request, body: dict = Body()) -> dict:
                seen["responses"] = {
                    "model_path": self.url_path_for_request("/v1/responses", request),
                    "model_url": self.resolve_model_base_url("policy_model"),
                }
                return {}

            async def run(self, body: _RunRequest) -> dict:
                seen["run"] = {
                    "self_call": self.url_path_for_run("/v1/responses", body),
                    "harness_url": f"{self.base_url_for_run('http://model-host:8000', body)}/v1",
                    "model_url": self.resolve_model_base_url("policy_model", self.rollout_id_from_run(body)),
                }
                seen["untrained"] = {
                    "model_path": self.url_path_for_run("/v1/chat/completions", body, trained=False),
                    "harness_url": f"{self.base_url_for_run('http://model-host:8000', body, trained=False)}/v1",
                    "model_url": self.resolve_model_base_url(
                        "policy_model", self.rollout_id_from_run(body), trained=False
                    ),
                }
                return {}

        client = MagicMock(spec=ServerClient)
        client.global_config_dict = OmegaConf.create(
            {
                "observability_enabled": observability,
                "policy_model": {"responses_api_models": {"vllm_model": {"host": "model-host", "port": 8000}}},
            }
        )
        client._build_server_base_url.side_effect = lambda server: ServerClient._build_server_base_url(client, server)
        return _Agent(config=config, server_client=client), seen

    def test_a_run_with_values_puts_them_in_every_model_url_it_builds(self) -> None:
        agent, seen = self._agent()
        row = {"_ng_task_index": 3, "_ng_rollout_index": 1, "responses_create_params": {"input": "task"}}

        TestClient(agent.setup_webserver()).post("/run", json=row | {"_ng_model_sampling": self.VALUES})

        assert seen["run"] == {
            "self_call": f"/ng-rollout/3-1/ng-sampling/{self.SEGMENT}/v1/responses",
            "harness_url": f"http://model-host:8000/ng-rollout/3-1/ng-sampling/{self.SEGMENT}/v1",
            "model_url": f"http://model-host:8000/ng-rollout/3-1/ng-sampling/{self.SEGMENT}/v1",
        }

        # Without a rollout prefix the segment still travels; without values nothing changes.
        unprefixed, unprefixed_seen = self._agent(observability=False)
        TestClient(unprefixed.setup_webserver()).post("/run", json=row | {"_ng_model_sampling": self.VALUES})
        assert unprefixed_seen["run"]["self_call"] == f"/ng-sampling/{self.SEGMENT}/v1/responses"
        TestClient(unprefixed.setup_webserver()).post("/run", json=row)
        assert unprefixed_seen["run"] == {
            "self_call": "/v1/responses",
            "harness_url": "http://model-host:8000/v1",
            "model_url": "http://model-host:8000/v1",
        }

    def test_a_role_the_framework_does_not_train_gets_null_in_a_run_with_values(self) -> None:
        agent, seen = self._agent()
        row = {"_ng_task_index": 3, "_ng_rollout_index": 1, "responses_create_params": {"input": "task"}}

        TestClient(agent.setup_webserver()).post("/run", json=row | {"_ng_model_sampling": self.VALUES})

        assert seen["untrained"] == {
            "model_path": "/ng-rollout/3-1/ng-sampling/null/v1/chat/completions",
            "harness_url": "http://model-host:8000/ng-rollout/3-1/ng-sampling/null/v1",
            "model_url": "http://model-host:8000/ng-rollout/3-1/ng-sampling/null/v1",
        }

        # Gym-only evaluation sends no values, so no role gets a segment.
        TestClient(agent.setup_webserver()).post("/run", json=row)
        assert seen["untrained"] == {
            "model_path": "/ng-rollout/3-1/v1/chat/completions",
            "harness_url": "http://model-host:8000/ng-rollout/3-1/v1",
            "model_url": "http://model-host:8000/ng-rollout/3-1/v1",
        }

    @pytest.mark.parametrize("capture", ["", "/training-token-capture"])
    def test_an_activation_passes_its_segment_on_to_the_agents_model_calls(self, capture: str) -> None:
        agent, seen = self._agent()

        response = TestClient(agent.setup_webserver()).post(
            f"/ng-rollout/3-1{capture}/ng-sampling/{self.SEGMENT}/v1/responses", json={"input": "task"}
        )

        assert response.status_code == 200, response.text
        assert seen["responses"] == {
            "model_path": f"/ng-rollout/3-1{capture}/ng-sampling/{self.SEGMENT}/v1/responses",
            "model_url": f"http://model-host:8000/ng-sampling/{self.SEGMENT}/v1",
        }

    @pytest.mark.parametrize("effort", ["none", "medium"])
    def test_unsupported_effort_is_rejected_before_run_or_activation(self, effort: str) -> None:
        agent, seen = self._agent()
        sampling = {"reasoning_effort": effort, "max_output_tokens": 64}
        segment = encode_model_sampling(ModelCallSampling(**sampling))
        with TestClient(agent.setup_webserver()) as client:
            for path, body in [
                ("/run", {"responses_create_params": {"input": "task"}, "_ng_model_sampling": sampling}),
                (f"/ng-sampling/{segment}/v1/responses", {"input": "task"}),
                (f"/ng-rollout/3-1/training-token-capture/ng-sampling/{segment}/v1/responses", {"input": "task"}),
            ]:
                response = client.post(path, json=body)
                assert response.status_code == 409, response.text
                assert "reasoning_effort" in response.json()["detail"]
                assert "_Agent" in response.json()["detail"]
        assert seen == {}

    def test_effort_support_requires_a_concrete_opt_in(self) -> None:
        agent, _ = self._agent()

        class Supported(SimpleResponsesAPIAgent):
            supports_row_reasoning_effort: ClassVar[bool] = True

            async def responses(self, request: Request, body: dict = Body()) -> dict:
                return {"model_path": self.url_path_for_request("/v1/responses", request)}

        class AnotherHarness(Supported):
            pass

        segment = encode_model_sampling(ModelCallSampling(reasoning_effort="low"))
        path = f"/ng-rollout/3-1/ng-sampling/{segment}/v1/responses"
        supported = Supported(config=agent.config, server_client=agent.server_client)
        with TestClient(supported.setup_webserver()) as client:
            response = client.post(path, json={"input": "task"})
            assert response.status_code == 200
            assert response.json()["model_path"] == path
        other = AnotherHarness(config=agent.config, server_client=agent.server_client)
        with TestClient(other.setup_webserver()) as client:
            assert client.post(path, json={"input": "task"}).status_code == 409
            assert client.post("/ng-sampling/null/v1/responses", json={"input": "task"}).status_code == 200

    def test_an_invalid_segment_is_refused(self) -> None:
        agent, _ = self._agent()
        response = TestClient(agent.setup_webserver()).post(
            "/ng-rollout/3-1/ng-sampling/not+valid/v1/responses", json={"input": "task"}
        )

        assert response.status_code == 422


class TestRolloutTokenCapture:
    """A rollout that skips token capture sends none of its model calls with the training tag.

    The run captures every agent (RL's ``all_agents: true``); only the rollout's own setting skips capture.
    """

    def _agent(self) -> SimpleResponsesAPIAgent:
        class _Agent(SimpleResponsesAPIAgent):
            async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming = Body()) -> dict:
                # A harness builds its model URL from the agent's own capture setting, as Claude Code does.
                return {"model_base_url": self.resolve_model_base_url("policy_model", "3-1")}

            async def run(self, body: BaseRunRequest = Body()) -> dict:
                # A harness's URL follows the request's capture setting; the run's URL helpers read the row.
                return {
                    "model_url_path": self.url_path_for_run("/v1/responses", body),
                    "model_base_url": self.resolve_model_base_url("policy_model", self.rollout_id_from_run(body)),
                }

        client = MagicMock(spec=ServerClient)
        client.global_config_dict = OmegaConf.create(
            {
                "policy_model": {"responses_api_models": {"vllm_model": {"host": "model-host", "port": 8000}}},
                "token_id_capture": {"enabled": True, "all_agents": True},
            }
        )
        client._build_server_base_url.side_effect = lambda server: ServerClient._build_server_base_url(client, server)
        config = BaseResponsesAPIAgentConfig(host="", port=0, entrypoint="", name="agent")
        return _Agent(config=config, server_client=client)

    def _client(self) -> TestClient:
        return TestClient(self._agent().setup_webserver())

    @pytest.mark.parametrize(
        ("row", "model_url_path", "model_base_url"),
        [
            (
                {},
                "/ng-rollout/3-1/training-token-capture/v1/responses",
                "http://model-host:8000/ng-rollout/3-1/training-token-capture/v1",
            ),
            (
                {"_ng_skip_token_capture": False},
                "/ng-rollout/3-1/training-token-capture/v1/responses",
                "http://model-host:8000/ng-rollout/3-1/training-token-capture/v1",
            ),
            (
                {"_ng_skip_token_capture": None},
                "/ng-rollout/3-1/training-token-capture/v1/responses",
                "http://model-host:8000/ng-rollout/3-1/training-token-capture/v1",
            ),
            # The rollout keeps its prefix and drops only the training tag.
            (
                {"_ng_skip_token_capture": True},
                "/ng-rollout/3-1/v1/responses",
                "http://model-host:8000/ng-rollout/3-1/v1",
            ),
        ],
    )
    def test_a_run_follows_its_rollout_setting(self, row: dict, model_url_path: str, model_base_url: str) -> None:
        reply = self._client().post(
            "/run", json={"responses_create_params": {"input": "task"}, "_ng_rollout_id": "3-1", **row}
        )

        assert reply.status_code == 200, reply.text
        assert reply.json() == {"model_url_path": model_url_path, "model_base_url": model_base_url}

    def test_a_run_with_a_setting_that_is_not_a_boolean_is_refused(self) -> None:
        reply = self._client().post(
            "/run",
            json={
                "responses_create_params": {"input": "task"},
                "_ng_rollout_id": "3-1",
                "_ng_skip_token_capture": "yes",
            },
        )

        assert reply.status_code == 422

    @pytest.mark.parametrize(
        ("activation_path", "model_base_url"),
        [
            (
                "/ng-rollout/3-1/training-token-capture/v1/responses",
                "http://model-host:8000/ng-rollout/3-1/training-token-capture/v1",
            ),
            # The caller that built the path decided not to capture: the agent's own setting does not override it.
            ("/ng-rollout/3-1/v1/responses", "http://model-host:8000/ng-rollout/3-1/v1"),
            # A call that names no rollout keeps the agent's own setting.
            ("/v1/responses", "http://model-host:8000/ng-rollout/3-1/training-token-capture/v1"),
            # The rollout's sampling values ride along either way; only the training tag follows the path.
            (
                f"/ng-rollout/3-1/ng-sampling/{TestModelSampling.SEGMENT}/v1/responses",
                f"http://model-host:8000/ng-rollout/3-1/ng-sampling/{TestModelSampling.SEGMENT}/v1",
            ),
            (
                f"/ng-rollout/3-1/training-token-capture/ng-sampling/{TestModelSampling.SEGMENT}/v1/responses",
                f"http://model-host:8000/ng-rollout/3-1/training-token-capture/ng-sampling/{TestModelSampling.SEGMENT}/v1",
            ),
        ],
    )
    def test_an_activation_follows_the_training_tag_of_its_path(
        self, activation_path: str, model_base_url: str
    ) -> None:
        reply = self._client().post(activation_path, json={"input": "task"})

        assert reply.status_code == 200, reply.text
        assert reply.json() == {"model_base_url": model_base_url}

    def test_every_rollout_route_without_the_training_tag_turns_capture_off(self) -> None:
        # Covers activation routes added later, such as one per agent instance: each must turn capture off.
        app = self._agent().setup_webserver()
        paths = [
            path
            for route in app.routes
            if (path := getattr(route, "path", "")).startswith("/ng-rollout/{rollout_id}/")
            and path.endswith("/v1/responses")
            and "training-token-capture" not in path
        ]
        assert "/ng-rollout/{rollout_id}/v1/responses" in paths
        client = TestClient(app)
        for path in paths:
            url = path.replace("{rollout_id}", "3-1")
            url = "/".join("x" if part.startswith("{") else part for part in url.split("/"))
            reply = client.post(url, json={"input": "task"})

            assert reply.status_code == 200, (path, reply.text)
            assert "training-token-capture" not in reply.json()["model_base_url"], path

    def test_the_run_url_helpers_read_the_row_where_the_run_route_sets_no_context(self) -> None:
        # Some agents register their own /run route; the URL helpers still read the row's setting.
        agent = self._agent()
        captured_row = {"_ng_rollout_id": "3-1"}
        uncaptured_row = {"_ng_rollout_id": "3-1", "_ng_skip_token_capture": True}

        assert agent.url_path_for_run("/v1/responses", captured_row) == (
            "/ng-rollout/3-1/training-token-capture/v1/responses"
        )
        assert agent.url_path_for_run("/v1/responses", uncaptured_row) == "/ng-rollout/3-1/v1/responses"
        assert (
            agent.base_url_for_run("http://model-host:8000", uncaptured_row) == "http://model-host:8000/ng-rollout/3-1"
        )


class TestCallsModelFromSandbox:
    def test_default_is_false_and_a_declaration_is_a_class_var_not_a_field(self) -> None:
        class InSandbox(SimpleResponsesAPIAgent):
            calls_model_from_sandbox: ClassVar[bool] = True

        class Inherits(InSandbox):
            pass

        assert BaseResponsesAPIAgent.calls_model_from_sandbox is False
        assert SimpleResponsesAPIAgent.calls_model_from_sandbox is False
        assert InSandbox.calls_model_from_sandbox is True
        assert Inherits.calls_model_from_sandbox is True
        assert "calls_model_from_sandbox" not in InSandbox.model_fields
        assert "calls_model_from_sandbox" not in BaseResponsesAPIAgentConfig.model_fields


class TestAssertModelUrlReachableFromSandbox:
    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:8000/v1",
            "http://127.0.0.1:8000/ng-rollout/0-0/v1",
            "http://127.5.6.7:8000/v1",
            "http://localhost:8000/v1",
            "http://LOCALHOST:8000/v1",
            "http://[::1]:8000/v1",
        ],
    )
    @pytest.mark.parametrize("provider_name", ["opensandbox", "e2b", "daytona", None])
    def test_loopback_on_remote_provider_raises_with_fix(self, url: str, provider_name: str | None) -> None:
        with pytest.raises(ValueError, match=r"\+\+use_absolute_ip=true") as excinfo:
            assert_model_url_reachable_from_sandbox(url, provider_name=provider_name)
        assert url in str(excinfo.value)
        assert "reachable model URL" in str(excinfo.value)

    def test_loopback_on_docker_warns_and_passes(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger="nemo_gym.agents.base_responses_api_agent"):
            assert_model_url_reachable_from_sandbox("http://127.0.0.1:8000/v1", provider_name="docker")
        warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "use_absolute_ip" in warnings[0].getMessage()
        assert "host network" in warnings[0].getMessage()

    def test_loopback_on_host_local_provider_passes_silently(self, caplog: pytest.LogCaptureFixture) -> None:
        # The ``local`` provider runs on the host itself, so loopback is the host.
        with caplog.at_level(logging.WARNING, logger="nemo_gym.agents.base_responses_api_agent"):
            assert_model_url_reachable_from_sandbox("http://127.0.0.1:8000/v1", provider_name="local")
        assert not caplog.records

    @pytest.mark.parametrize(
        "url",
        [
            "http://10.0.0.5:8000/v1",
            "http://model-server.internal:8000/ng-rollout/0-0/v1",
            "https://api.example.com/v1",
            "http://[fd00::1]:8000/v1",
        ],
    )
    @pytest.mark.parametrize("provider_name", ["opensandbox", "docker", None])
    def test_non_loopback_passes(self, url: str, provider_name: str | None, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger="nemo_gym.agents.base_responses_api_agent"):
            assert_model_url_reachable_from_sandbox(url, provider_name=provider_name)
        assert not caplog.records

    @pytest.mark.parametrize("url", ["", "not a url", "http://", "http://[bad"])
    def test_unparseable_hosts_are_not_loopback(self, url: str) -> None:
        assert is_loopback_host(url) is False
        assert_model_url_reachable_from_sandbox(url, provider_name="opensandbox")


class _StatefulCookieResourcesServer(SimpleResourcesServer):
    """Real stateful SimpleResourcesServer using cookie-seeded session hooks."""

    live: set[str] = set()

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self.live

    async def initialize_session_state(self, session_id: str, body: BaseSeedSessionRequest) -> None:
        self.live.add(session_id)

    async def release_session_state(self, session_id: str) -> None:
        self.live.discard(session_id)

    async def verify(self, body: BaseVerifyRequest) -> BaseVerifyResponse:
        raise AssertionError("/verify must not be called")


class _HttpxResponseAdapter:
    def __init__(self, response: httpx.Response) -> None:
        self._response = response
        self.ok = response.is_success
        self.status = response.status_code
        self.headers = response.headers
        self.cookies = dict(response.cookies.items())

    async def read(self) -> bytes:
        return self._response.content

    def raise_for_status(self) -> None:
        self._response.raise_for_status()


class TestCloseResourcesSessionForRun:
    def _agent(self, *, close_timeout: float = 5.0) -> SimpleResponsesAPIAgent:
        config = BaseResponsesAPIAgentConfig(
            host="",
            port=0,
            entrypoint="",
            name="agent",
            session_close_timeout_seconds=close_timeout,
        )

        class _Agent(SimpleResponsesAPIAgent):
            async def responses(self, body=...):
                raise NotImplementedError

        client = MagicMock(spec=ServerClient)
        client.global_config_dict = {"observability_enabled": True}
        return _Agent(config=config, server_client=client)

    async def test_closes_cookie_seeded_session_on_routed_stateful_resources_server(self) -> None:
        resources_client = MagicMock(spec=ServerClient)
        resources_client.global_config_dict = {}
        resources = _StatefulCookieResourcesServer(
            config=BaseResourcesServerConfig(host="127.0.0.1", port=0, entrypoint="", name="resources"),
            server_client=resources_client,
            live=set(),
        )
        app = resources.setup_webserver()
        app.add_middleware(
            SessionRoutingMiddleware,
            kind=resources.owned_session_routing()["kind"],
            session_cookie=resources.get_session_cookie_name(),
            secret_key=resources.session_secret,
        )

        agent = self._agent()
        seen_closes: list[tuple[int, dict[str, Any], dict[str, str]]] = []

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://resources") as http:

            async def post(*, server_name, url_path, json=None, cookies=None, **kwargs):
                http.cookies.clear()
                resp = await http.post(url_path, json=json, cookies=cookies or {})
                if url_path == "/close_session":
                    seen_closes.append((resp.status_code, json, dict(cookies or {})))
                return _HttpxResponseAdapter(resp)

            agent.server_client.post = AsyncMock(side_effect=post)

            # Seed two concurrent rollouts (checkpointing off -> no x-ng-checkpoint-resources-session-id header).
            seed_1 = await post(server_name="resources", url_path="/seed_session", json={})
            seed_2 = await post(server_name="resources", url_path="/seed_session", json={})
            sid_1 = await agent.resources_session_id_from_seed(seed_1)
            sid_2 = await agent.resources_session_id_from_seed(seed_2)

            assert sid_1 is not None and sid_2 is not None and sid_1 != sid_2
            assert resources.live == {sid_1, sid_2}

            class _ExtraRunRequest(BaseRunRequest):
                model_config = ConfigDict(extra="allow")

            body_1 = _ExtraRunRequest.model_validate(
                {"responses_create_params": {"input": "a"}, "_ng_task_index": 1, "_ng_rollout_index": 0}
            )
            body_2 = _ExtraRunRequest.model_validate(
                {"responses_create_params": {"input": "b"}, "_ng_task_index": 2, "_ng_rollout_index": 0}
            )

            # Closing rollout 1 gets 200 (no 409 routing conflict) and leaves rollout 2's session open.
            await agent.close_resources_session_for_run(
                resources_server_name="resources",
                body=body_1,
                cookies=seed_1.cookies,
                resources_session_id=sid_1,
            )
            assert resources.live == {sid_2}
            assert resources.session_is_closed(sid_1)
            assert not resources.session_is_closed(sid_2)

            # Closing rollout 2 releases the remaining session.
            await agent.close_resources_session_for_run(
                resources_server_name="resources",
                body=body_2,
                cookies=seed_2.cookies,
                resources_session_id=sid_2,
            )
            assert resources.live == set()
            assert [status for status, _, _ in seen_closes] == [200, 200]
            assert seen_closes[0][1] == {
                "resources_session_id": sid_1,
                "episode_id": {"rollout_id": "1-0", "attempt": 0},
            }
            assert seen_closes[0][2] == seed_1.cookies
            assert seen_closes[1][1] == {
                "resources_session_id": sid_2,
                "episode_id": {"rollout_id": "2-0", "attempt": 0},
            }
            assert seen_closes[1][2] == seed_2.cookies

    async def test_close_runs_inside_cancelled_anyio_scope_and_logs_failures(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        agent = self._agent()
        closed = asyncio.Event()

        async def post(**kwargs):
            await asyncio.sleep(0)
            closed.set()
            raise RuntimeError("close endpoint unreachable")

        agent.server_client.post = AsyncMock(side_effect=post)
        body = BaseRunRequest.model_validate({"responses_create_params": {"input": "q"}})

        with caplog.at_level(logging.WARNING, logger="nemo_gym.agents.base_responses_api_agent"):
            with anyio.CancelScope() as scope:
                scope.cancel()
                await agent.close_resources_session_for_run(
                    resources_server_name="resources",
                    body=body,
                    cookies={"session": "s"},
                    resources_session_id="sess-1",
                )

        assert closed.is_set()
        assert "could not close the resources session" in caplog.text
