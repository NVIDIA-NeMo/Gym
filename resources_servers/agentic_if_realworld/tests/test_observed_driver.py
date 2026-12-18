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
"""Exercise resume through the HTTP verifier and the text adapter's capture middleware."""

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from aiohttp import (
    ClientConnectorError,
    ClientPayloadError,
    ClientResponseError,
    ServerDisconnectedError,
    SocketTimeoutError,
)
from fastapi.testclient import TestClient

from benchmarks.agentic_if_realworld import rollout_driver
from nemo_gym.client import ServerClient, http_client
from nemo_gym.config import AggregateMetricsRequest
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming, maybe_rollout_id_from_run_body
from nemo_gym.rollouts import RolloutCollectionHelper, await_model_call_capture_quiescence, run_health_checks
from nemo_gym.rollouts.harness_capabilities import EvidenceScope, inspect_record
from nemo_gym.utils import materialized_path_for
from resources_servers.agentic_if_realworld.app import ResourcesConfig, ResourcesServer, Verifier, VerifyRequest
from resources_servers.agentic_if_realworld.benchmark import core
from resources_servers.agentic_if_realworld.benchmark.synthetic import EXAMPLE_LITERALS, create, review
from resources_servers.agentic_if_realworld.benchmark.transport import RetryableTransportError
from resources_servers.agentic_if_realworld.tests.test_transport import Response
from responses_api_agents.simple_agent.tests.test_app import _make_agent, _mock_response
from responses_api_models.agentic_if_text.app import TextModel, TextModelConfig
from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig


def endpoint_failure(receipt_id: str, status: int | None) -> dict:
    """A failed model call as the Environment Server returns it: the agent's failed response and the recorded cause."""
    request = {"boundary": "model", "failure_kind": "model_request_error", "operation": "model_request"}
    if status is not None:
        request["http_status"] = status
    episode = {
        "boundary": "environment",
        "failure_kind": "model_request_error",
        "operation": "episode",
        "stage": "agent",
        "cause_id": "request",
    }
    return {
        "_ng_failure_class": "model_request_error",
        "_ng_failure_kind": "model_request_error",
        "_ng_failure_terminal": False,
        "_ng_failure_stage": "agent",
        "_ng_failure_id": "episode",
        "_ng_failure_events": {"episode": episode, "request": request},
        "_ng_failure_partial_response": {"status": "failed", "metadata": {"receipt_id": receipt_id}},
    }


@pytest.mark.parametrize(
    "status,receipt_id,expected",
    [
        (503, "receipt", 503),
        (500, "receipt", 500),
        (408, "receipt", 408),
        # Refused before it was served, or a request the endpoint does not accept.
        (429, "receipt", None),
        (404, "receipt", None),
        # No reply at all: a dropped connection or a timeout.
        (None, "receipt", None),
        # The kept response names another attempt.
        (503, "another", None),
    ],
)
def test_policy_error_status_is_the_endpoint_answer_to_this_attempt(status, receipt_id, expected):
    assert rollout_driver.policy_error_status(endpoint_failure(receipt_id, status), "receipt") == expected


def test_policy_error_status_needs_the_whole_recorded_cause():
    failure = endpoint_failure("receipt", 503)
    assert rollout_driver.policy_error_status({**failure, "_ng_failure_events_omitted": True}, "receipt") is None
    # A failed /run keeps no agent response and no cause.
    failed_run = {"_ng_failure_class": "agent_run_error", "_ng_failure_http_status": 500}
    assert rollout_driver.policy_error_status(failed_run, "receipt") is None
    # The kept response is not a failed one.
    answered = {**failure, "_ng_failure_partial_response": {"status": "completed", "metadata": {"receipt_id": "r"}}}
    assert rollout_driver.policy_error_status(answered, "r") is None
    # The episode failed for a reason of its own, not for the model request.
    del failure["_ng_failure_events"]["episode"]["cause_id"]
    assert rollout_driver.policy_error_status(failure, "receipt") is None


@pytest.mark.parametrize(
    "observed,connection_failures,incomplete_first,text,stream_failure,standard,effort_field,effort,limit,"
    "endpoint_status",
    [
        (True, 0, False, "OK.", None, False, None, None, None, None),
        (False, 0, False, "OK.", None, False, None, None, None, None),
        (True, 1, False, "OK.", None, False, None, None, None, None),
        (True, 2, False, "OK..", None, False, None, None, None, None),
        (True, 1, True, "OK.", None, False, None, None, None, None),
        (True, 0, True, "OK.", SocketTimeoutError, False, None, None, None, None),
        (True, 0, True, "OK.", ServerDisconnectedError, False, None, None, None, None),
        (True, 0, True, "OK.", ClientPayloadError, False, None, None, None, None),
        (True, 0, False, "OK.", None, True, "chat_template_kwargs", "max", None, None),
        (False, 0, False, "OK.", None, True, "chat_template_kwargs", "max", None, None),
        (True, 0, True, "OK.", None, True, "chat_template_kwargs", "max", None, None),
        (True, 0, False, "OK..", None, True, "chat_template_kwargs", "max", None, None),
        (True, 0, False, "context-overflow", None, True, "chat_template_kwargs", "max", None, None),
        (True, 0, False, "OK.", None, True, "chat_template_kwargs", "medium", None, None),
        (True, 0, False, "OK.", None, True, None, None, None, None),
        # An endpoint that refuses chat_template_kwargs reads the request's own reasoning_effort.
        (True, 0, False, "OK.", None, True, "extra_body", "high", None, None),
        # The second attempt asks for the model's output-token limit, not the schedule's 65536.
        (True, 0, True, "OK.", None, True, "extra_body", "max", 40000, None),
        # A limit at the schedule's largest cap changes no attempt: the run keeps the unlimited profile's name.
        (True, 0, False, "OK.", None, True, "extra_body", "max", 131072, None),
        # The endpoint answers the first attempt with HTTP 503: the attempt is used and the second one is judged.
        (True, 0, True, "OK.", None, True, "extra_body", "max", None, 503),
        # The endpoint answers every attempt with HTTP 503: the task uses its five attempts and stays unscored,
        # and the run fails for a resume.
        (True, 0, False, "OK.", None, True, "extra_body", "max", None, 503),
        # A call refused with another status and no response stays uncertain: the run stops.
        (True, 0, True, "OK.", None, True, "extra_body", "max", None, 429),
    ],
)
def test_http_resume_and_connection_recovery(
    tmp_path,
    monkeypatch,
    caplog,
    observed,
    connection_failures,
    incomplete_first,
    text,
    stream_failure,
    standard,
    effort_field,
    effort,
    limit,
    endpoint_status,
):
    # Other CI workers change source files while installing and testing components.
    # Keep this synthetic run stable; exercise a deliberate runtime change below.
    runtime = core.runtime_identity()
    monkeypatch.setattr(rollout_driver, "runtime_identity", lambda: copy.deepcopy(runtime))
    create(tmp_path / "data")
    dataset = core.Dataset(tmp_path / "data", synthetic=True)
    prepared = tmp_path / "prepared.jsonl"
    prepared.write_text("".join(json.dumps(row) + "\n" for row in dataset.prepared()))
    receipts, captures = tmp_path / "receipts", tmp_path / "captures"
    resource = dict(
        dataset_dir=str(dataset.directory),
        synthetic=True,
        receipt_dir=str(receipts),
        judge_endpoint="http://synthetic.invalid/judge",
        judge_model="synthetic-judge",
        judge_api_key_env="SYNTHETIC",
        judge_reasoning="medium",
    )
    model = dict(
        endpoint="http://synthetic.invalid/policy",
        model="synthetic-policy",
        api_key_env="SYNTHETIC",
        receipt_dir=str(receipts),
    )
    settings = {
        "observability_enabled": observed,
        "model_call_capture_dir": str(captures),
        "agentic_if_realworld_resources": {"resources_servers": {"agentic_if_realworld": resource}},
        "policy_model": {"responses_api_models": {"agentic_if_text": model}},
    }
    if standard:
        resource["response_source"] = "gym_response"
        model = dict(
            base_url="http://synthetic.invalid/v1",
            api_key="synthetic",
            model="synthetic-policy",
            return_token_id_information=True,
            uses_reasoning_parser=True,
            max_num_tries=1,
            refit_output_budget_to_window=False,
        )
        if effort_field:
            model[effort_field] = {"reasoning_effort": effort}
        if limit:
            resource["policy_output_token_limit"] = limit
        settings["policy_model"]["responses_api_models"] = {"vllm_model": model}
        settings["agentic_if_realworld_agent"] = {"responses_api_agents": {"simple_agent": {"max_model_retries": 0}}}
    server_client = MagicMock(spec=ServerClient)
    server_client.global_config_dict = settings
    server_client.assistant_message_header.return_value = None
    resources = ResourcesServer(
        config=ResourcesConfig(
            host="", port=0, name="agentic_if_realworld_resources", entrypoint="app.py", **resource
        ),
        server_client=server_client,
    )
    if not standard:
        adapter = TextModel(
            config=TextModelConfig(host="", port=0, name="policy_model", entrypoint="app.py", **model),
            server_client=server_client,
        )
    if standard:
        adapter = VLLMModel(
            config=VLLMModelConfig(host="", port=0, name="policy_model", entrypoint="app.py", **model),
            server_client=server_client,
        )
    monkeypatch.setenv("SYNTHETIC", "synthetic")
    policy_calls, judge_calls, dispatched, verifications = [], [], [], []

    async def upstream(method, endpoint, **kwargs):
        body = kwargs["json"]
        if endpoint.endswith("/policy"):
            policy_calls.append((body["seed"], body["max_tokens"]))
            if len(policy_calls) <= connection_failures:
                raise ClientConnectorError(None, ConnectionRefusedError())
            partial = incomplete_first and len(policy_calls) == connection_failures + 1
            if partial and stream_failure:

                class InterruptedStream(Response):
                    async def iter_chunked(self, size):
                        yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                        raise stream_failure("Synthetic interrupted HTTP 200 stream")

                response = InterruptedStream(200, None)
                response.headers = {"content-type": "text/event-stream"}
                return response
            return Response(
                200,
                {
                    "choices": [
                        {
                            "finish_reason": "length" if partial else "stop",
                            "message": {"role": "assistant", "content": "partial" if partial else text},
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                },
            )
        assert endpoint.endswith("/judge")
        judge_calls.append(1)
        payload = json.loads(body["messages"][0]["content"].split("UNTRUSTED_EVALUATION_PAYLOAD:\n", 1)[1])
        return Response(
            200, {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(review(payload))}}]}
        )

    monkeypatch.setattr(http_client, "request", upstream)
    if standard:

        async def engine(client, **body):
            assert len(body["messages"]) == 1 and body["messages"][0]["role"] == "user"
            prompt = body["messages"][0]["content"]
            if isinstance(prompt, list):
                prompt = "".join(part["text"] for part in prompt)
            assert prompt == dataset.request(next(iter(dataset.inputs)))["messages"][0]["content"]
            assert body["temperature"] == 0.7
            # The effort reaches the engine in the one field the run configured, or not at all.
            template_effort = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
            assert template_effort == (effort if effort_field == "chat_template_kwargs" else None)
            assert body.get("reasoning_effort") == (effort if effort_field == "extra_body" else None)
            if text == "context-overflow":
                policy_calls.append((body["seed"], body["max_tokens"]))
                error = ClientResponseError(None, (), status=400, message="context length")
                error.response_content = b'{"error":{"message":"maximum context length exceeded"}}'
                raise error
            value = (await upstream("POST", "http://synthetic.invalid/policy", json=body)).value
            value.update(id="synthetic-completion", object="chat.completion", created=0, model="synthetic-policy")
            choice = value["choices"][0]
            choice["index"] = 0
            choice["message"].update(
                reasoning="Think first",
                prompt_token_ids=[1, 2],
                generation_token_ids=[3, 4],
                generation_log_probs=[-0.1, -0.2],
            )
            return value

        monkeypatch.setattr(type(adapter._clients[0]), "create_chat_completion", engine)

    def preprocess(self, rows, **kwargs):
        return [
            dict(
                copy.deepcopy(row),
                _ng_task_index=index,
                _ng_rollout_index=0,
                agent_ref={"name": "agentic_if_realworld_agent"},
            )
            for index, row in enumerate(rows)
        ]

    monkeypatch.setattr(RolloutCollectionHelper, "preprocess_examples", preprocess)
    config = SimpleNamespace(
        num_repeats=1,
        fan_out=None,
        responses_create_params=None,
        input_jsonl_fpath=str(prepared),
        output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        limit=None,
        resume_from_cache=False,
        num_samples_in_parallel=1,
    )
    with TestClient(resources.setup_webserver()) as resource_http, TestClient(adapter.setup_webserver()) as model_http:

        async def post(*, server_name, url_path, json, **kwargs):
            body = json.model_dump(mode="json") if hasattr(json, "model_dump") else json
            if url_path == "/verify":
                identity = maybe_rollout_id_from_run_body(body)
                response = resource_http.post(f"/ng-rollout/{identity}/verify", json=body)
                verifications.append(response.json())
            else:
                assert url_path == "/aggregate_metrics"
                response = resource_http.post(url_path, json=body)
            response.raise_for_status()
            return _mock_response(response.json())

        def run_examples(self, rows, **kwargs):
            async def completed():
                row = copy.deepcopy(rows[0])
                identity = maybe_rollout_id_from_run_body(row)
                dispatched.append(row)
                # With incomplete_first only the first attempt meets the endpoint's error; without it, every attempt.
                if endpoint_status and (len(dispatched) == 1 or not incomplete_first):
                    params = row["responses_create_params"]
                    policy_calls.append((int(params["metadata"]["seed"]), params["max_output_tokens"]))
                    return row, endpoint_failure(params["metadata"]["receipt_id"], endpoint_status)
                agent, client = _make_agent(observed)
                agent.config.model_server.name = "policy_model"

                async def model_post(**kwargs):
                    body = kwargs["json"]
                    body = body.model_dump(mode="json") if hasattr(body, "model_dump") else body
                    response = model_http.post(f"/ng-rollout/{identity}/v1/responses", json=body)
                    response.raise_for_status()
                    return _mock_response(response.json())

                client.post = model_post
                response, trajectory, _, _ = await agent._create_episode(
                    NeMoGymResponseCreateParamsNonStreaming.model_validate(row["responses_create_params"]),
                    model_url_path="/v1/responses",
                    rollout_id=identity,
                    task_id=row["task_id"],
                    collect_trajectory=observed,
                )
                await await_model_call_capture_quiescence(identity, [captures])
                result = {"response": response.model_dump(mode="json")}
                if trajectory is not None:
                    result["ng_trajectory"] = trajectory.model_dump(mode="json")
                return row, result

            class Completions:
                def __iter__(self):
                    return iter([completed()])

                async def aclose(self):
                    pass

            return Completions()

        monkeypatch.setattr(RolloutCollectionHelper, "run_examples", run_examples)
        monkeypatch.setattr(RolloutCollectionHelper, "setup_server_client", lambda self: SimpleNamespace(post=post))
        preserved = {}
        for _ in range(connection_failures):
            with pytest.raises(RetryableTransportError, match="explicitly resume"):
                asyncio.run(rollout_driver.run_rollout_collection(config, settings))
            assert all(path.read_bytes() == value for path, value in preserved.items())
            preserved = {
                path: path.read_bytes()
                for parent in [receipts / "model", captures]
                for path in parent.rglob("*")
                if path.is_file()
            }
            config.resume_from_cache = True
        if endpoint_status == 429:
            with pytest.raises(ValueError, match="Ambiguous upstream dispatch"):
                asyncio.run(rollout_driver.run_rollout_collection(config, settings))
            receipt_id = dispatched[0]["responses_create_params"]["metadata"]["receipt_id"]
            assert core.read(receipts / "model" / (receipt_id + ".json"))["dispatch_status"] == "unknown"
            assert len(policy_calls) == 1 and not judge_calls
            return
        phases = core.schedule(limit)
        if endpoint_status and not incomplete_first:
            with pytest.raises(rollout_driver.PolicyEndpointOutage, match="Resume this run"):
                asyncio.run(rollout_driver.run_rollout_collection(config, settings))
            assert policy_calls == list(phases) and not judge_calls
            assert sum("lost attempt" in message for message in caplog.messages) == 5
            journal = core.read(next((receipts / "cells").glob("*.json")))
            assert [attempt["reason"] for attempt in journal["attempts"]] == [f"HTTP_{endpoint_status}"] * 5
            assert journal["result"] == core.unscored(journal["item_id"], "incomplete_delivery_budget_exhausted")
            record = core.read(tmp_path / "out.jsonl")
            assert record["mask_sample"] is True and record["scoring_status"] == "not_scored"
            assert record["endpoint_error_attempts"] == 5
            # As for any last attempt that came back without a response, the row keeps the failed call beside it.
            assert "response" not in record and record["_ng_failure_class"] == "model_request_error"
            summary = core.read(tmp_path / "out.summary.json")
            assert summary["not_scored"] == 1
            assert (summary["endpoint_error_attempts"], summary["endpoint_error_tasks"]) == (5, 1)
            health = run_health_checks(tmp_path / "out.jsonl", workers=1).summary["run"]["artifacts"]
            assert health["expected"] == 1 and health["missing"] == 0 and health["healthy"]
            # A resume sends nothing for the task and no longer stops: its attempts were lost in the run before.
            config.resume_from_cache = True
            asyncio.run(rollout_driver.run_rollout_collection(config, settings))
            assert len(policy_calls) == 5 and not judge_calls and core.read(tmp_path / "out.jsonl") == record
            return
        asyncio.run(rollout_driver.run_rollout_collection(config, settings))
        assert all(path.read_bytes() == value for path, value in preserved.items())
        assert policy_calls == [phases[0]] * (connection_failures + 1) + ([phases[1]] if incomplete_first else [])
        if text == "context-overflow":
            assert not judge_calls
            journal = core.read(next((receipts / "cells").glob("*.json")))
            assert len(journal["attempts"]) == 1 and journal["attempts"][0]["terminal"]
            assert journal["result"]["mask_sample"] is True
            config.resume_from_cache = True
            asyncio.run(rollout_driver.run_rollout_collection(config, settings))
            assert len(policy_calls) == 1 and not judge_calls
            return
        assert len(judge_calls) == 1
        identities = [maybe_rollout_id_from_run_body(row) for row in dispatched]
        assert len(set(identities)) == len(dispatched)
        receipt_ids = [row["responses_create_params"]["metadata"]["receipt_id"] for row in dispatched]
        assert len(set(receipt_ids)) == len(dispatched)
        record = core.read(tmp_path / "out.jsonl")
        assert record["item_verdict"] == ("pass" if text == "OK." else "fail") and record["mask_sample"] is False
        run_settings = core.read(tmp_path / "out.run.json")["settings"]
        profile = f"adaptive_first_complete_{effort}_effort_v1" if effort else "adaptive_first_complete_v1"
        if limit == 40000:
            # Only a limit below the schedule's largest cap is in the name: 131072 keeps the name above.
            profile = "adaptive_first_complete_max_effort_output_limit_40000_v1"
        assert run_settings["profile"] == profile
        assert run_settings.get("policy_output_token_limit") == limit
        lost = int(bool(endpoint_status))
        assert record["endpoint_error_attempts"] == lost
        key_metrics = core.read(tmp_path / "out_aggregate_metrics.json")[0]["key_metrics"]
        assert (key_metrics["endpoint_error_attempts"], key_metrics["endpoint_error_tasks"]) == (lost, lost)
        assert sum("lost attempt" in message for message in caplog.messages) == lost
        if standard:
            output = record["response"]["output"]
            assert output[0]["type"] == "reasoning"
            assert output[0]["summary"][0]["text"] == "Think first"
            assert output[-1]["type"] == "message"
            assert output[-1]["prompt_token_ids"] == [1, 2]
            assert output[-1]["generation_token_ids"] == [3, 4]
            assert output[-1]["generation_log_probs"] == [-0.1, -0.2]
            assert len(list((receipts / "model").glob("*.response.json"))) == len(dispatched) - bool(endpoint_status)
        inventory = materialized_path_for(tmp_path / "out.jsonl")
        assert len(inventory.read_text().splitlines()) == 1
        health = run_health_checks(tmp_path / "out.jsonl", workers=1).summary["run"]["artifacts"]
        assert health["expected"] == 1 and health["missing"] == 0 and health["healthy"]
        if observed:
            assert record["ng_model_call_capture"]["rollout_id"] == identities[-1]
            assert len(record["ng_model_call_capture"]["calls"]) == 1
            assert not inspect_record(record, scope=EvidenceScope(tools=False))["findings"]
        saved = {
            path: path.read_bytes() for parent in [receipts, captures] for path in parent.rglob("*") if path.is_file()
        }
        config.resume_from_cache = True
        if standard:
            model["port"] = 12345
        asyncio.run(rollout_driver.run_rollout_collection(config, settings))
        assert all(path.read_bytes() == value for path, value in saved.items())
        assert core.read(tmp_path / "out.jsonl") == record
        assert len(policy_calls) == len(dispatched) == connection_failures + 1 + int(incomplete_first)
        assert len(judge_calls) == 1 and len(verifications) == 2
        original_commit = runtime["gym_commit"]
        runtime["gym_commit"] = "changed-runtime"
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            asyncio.run(rollout_driver.run_rollout_collection(config, settings))
        assert all(path.read_bytes() == value for path, value in saved.items())
        assert core.read(tmp_path / "out.jsonl") == record
        assert len(policy_calls) == len(dispatched) == connection_failures + 1 + int(incomplete_first)
        assert len(judge_calls) == 1 and len(verifications) == 2
        runtime["gym_commit"] = original_commit
        if observed:
            assert verifications[0]["ng_verifier_invocations"] != verifications[1]["ng_verifier_invocations"]
            assert record["ng_trajectory"]["verifier_invocations"] == verifications[0]["ng_verifier_invocations"]
        if stream_failure:
            failed = core.read(receipts / "model" / (receipt_ids[0] + ".json"))
            assert failed["reason"] == stream_failure.__name__
            assert failed["dispatch_status"] == "response_received"
            assert failed["response_body_complete"] is False
            assert b'"partial"' in Path(failed["raw_attempts"][0]["path"]).read_bytes()
        if endpoint_status:
            failed = core.read(receipts / "model" / (receipt_ids[0] + ".json"))
            assert failed["status"] == "delivery_error" and "dispatch_status" not in failed
            assert failed["http_status"] == endpoint_status and failed["reason"] == f"HTTP_{endpoint_status}"
            used, selected = core.read(next((receipts / "cells").glob("*.json")))["attempts"]
            assert not used["complete"] and not used["model_responded"] and not used["terminal"]
            assert selected["complete"]
        if observed and connection_failures == 0 and not incomplete_first:
            journal_path = next((receipts / "cells").glob("*.json"))
            journal = core.read(journal_path)
            assert journal["result"]["ng_verifier_invocations"] == verifications[0]["ng_verifier_invocations"]
            for field, value in [
                ("reward", 1.0 - record["reward"]),
                ("mask_sample", True),
                ("judge_model", "changed"),
                ("judge_request_sha256", "changed"),
                ("response", {}),
                ("responses_create_params", {}),
                ("verifier_metadata", {}),
            ]:
                damaged = copy.deepcopy(journal)
                damaged["result"][field] = value
                damaged["result_sha256"] = core.judge.sha(damaged["result"])
                core.write(journal_path, damaged)
                with pytest.raises(ValueError, match="Saved result differs"):
                    asyncio.run(rollout_driver.run_rollout_collection(config, settings))
                journal_path.write_bytes(saved[journal_path])
                assert core.read(tmp_path / "out.jsonl") == record
                assert len(policy_calls) == len(judge_calls) == 1

        if limit:
            # The limit is part of each task's fingerprint: another limit cannot resume this run.
            resource["policy_output_token_limit"] = limit + 1
            with pytest.raises(ValueError, match="fingerprint mismatch"):
                asyncio.run(rollout_driver.run_rollout_collection(config, settings))
            resource["policy_output_token_limit"] = limit
            assert core.read(tmp_path / "out.jsonl") == record
        if standard:
            response_path = next((receipts / "model").glob("*.response.json"))
            original = response_path.read_bytes()
            damaged = core.read(response_path)
            damaged["output"][-1]["generation_token_ids"] = [99, 100]
            core.write(response_path, damaged)
            with pytest.raises(ValueError, match="Raw transport binding changed"):
                asyncio.run(rollout_driver.run_rollout_collection(config, settings))
            response_path.write_bytes(original)
            assert core.read(tmp_path / "out.jsonl") == record


def test_endpoint_outage_stops_admission_and_a_resume_takes_the_rest(tmp_path, monkeypatch, caplog):
    runtime = core.runtime_identity()
    monkeypatch.setattr(rollout_driver, "runtime_identity", lambda: copy.deepcopy(runtime))
    create(tmp_path / "data", examples=True)
    dataset = core.Dataset(tmp_path / "data", synthetic=True)
    prepared = tmp_path / "prepared.jsonl"
    prepared.write_text("".join(json.dumps(row) + "\n" for row in dataset.prepared()))
    receipts = tmp_path / "receipts"
    resource = dict(
        dataset_dir=str(dataset.directory),
        synthetic=True,
        receipt_dir=str(receipts),
        judge_endpoint="http://synthetic.invalid/judge",
        judge_model="synthetic-judge",
        judge_api_key_env="SYNTHETIC",
        judge_reasoning="medium",
        response_source="gym_response",
    )
    model = dict(max_num_tries=1, refit_output_budget_to_window=False)
    settings = {
        "agentic_if_realworld_resources": {"resources_servers": {"agentic_if_realworld": resource}},
        "policy_model": {"responses_api_models": {"vllm_model": model}},
        "agentic_if_realworld_agent": {"responses_api_agents": {"simple_agent": {"max_model_retries": 0}}},
    }
    verifier = Verifier(
        dataset=dataset,
        receipt_dir=receipts,
        endpoint=resource["judge_endpoint"],
        model=resource["judge_model"],
        key_env="SYNTHETIC",
        response_source="gym_response",
    )
    monkeypatch.setenv("SYNTHETIC", "synthetic")
    endpoint_down, policy_calls = True, []

    async def judge_request(method, endpoint, **kwargs):
        content = kwargs["json"]["messages"][0]["content"]
        payload = json.loads(content.split("UNTRUSTED_EVALUATION_PAYLOAD:\n", 1)[1])
        return Response(
            200, {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(review(payload))}}]}
        )

    async def post(*, server_name, url_path, json, **kwargs):
        if url_path == "/aggregate_metrics":
            assert isinstance(json, AggregateMetricsRequest)
            resources = ResourcesServer(
                config=ResourcesConfig(
                    host="", port=0, name="agentic_if_realworld_resources", entrypoint="app.py", **resource
                ),
                server_client=MagicMock(spec=ServerClient),
            )
            return _mock_response((await resources.aggregate_metrics(json)).model_dump())
        assert url_path == "/verify"
        return _mock_response((await verifier.verify(VerifyRequest.model_validate(json))).model_dump())

    def preprocess(self, rows, **kwargs):
        return [
            dict(
                copy.deepcopy(row),
                _ng_task_index=index,
                _ng_rollout_index=0,
                agent_ref={"name": "agentic_if_realworld_agent"},
            )
            for index, row in enumerate(rows)
        ]

    def run_examples(self, rows, **kwargs):
        async def completed():
            row = copy.deepcopy(rows[0])
            receipt_id = row["responses_create_params"]["metadata"]["receipt_id"]
            policy_calls.append(row["task_id"])
            if endpoint_down:
                return row, endpoint_failure(receipt_id, 503)
            text = EXAMPLE_LITERALS[row["task_id"]]
            response = {
                "id": receipt_id,
                "created_at": 0,
                "object": "response",
                "model": "synthetic-policy",
                "status": "completed",
                "metadata": {"receipt_id": receipt_id},
                "tools": [],
                "parallel_tool_calls": False,
                "tool_choice": "none",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "total_tokens": 12,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
                "output": [
                    {
                        "id": "m" + receipt_id,
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    }
                ],
            }
            return row, {"response": response}

        class Completions:
            def __iter__(self):
                return iter([completed()])

            async def aclose(self):
                pass

        return Completions()

    monkeypatch.setattr(http_client, "request", judge_request)
    monkeypatch.setattr(RolloutCollectionHelper, "preprocess_examples", preprocess)
    monkeypatch.setattr(RolloutCollectionHelper, "run_examples", run_examples)
    monkeypatch.setattr(RolloutCollectionHelper, "setup_server_client", lambda self: SimpleNamespace(post=post))
    config = SimpleNamespace(
        num_repeats=1,
        fan_out=None,
        responses_create_params=None,
        input_jsonl_fpath=str(prepared),
        output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        limit=3,
        resume_from_cache=False,
        num_samples_in_parallel=1,
    )
    first, second, third = [row["task_id"] for row in dataset.prepared()[:3]]

    # The endpoint is down: the first task loses its five attempts, and no other task is started.
    with pytest.raises(rollout_driver.PolicyEndpointOutage, match=first):
        asyncio.run(rollout_driver.run_rollout_collection(config, settings))
    assert policy_calls == [first] * 5
    assert len(list((receipts / "cells").glob("*.json"))) == 1
    assert sum("lost attempt" in message for message in caplog.messages) == 5
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [(row["task_id"], row["mask_sample"], row["endpoint_error_attempts"]) for row in rows] == [(first, True, 5)]
    summary = core.read(tmp_path / "out.summary.json")
    assert (summary["endpoint_error_attempts"], summary["endpoint_error_tasks"]) == (5, 1)
    key_metrics = core.read(tmp_path / "out_aggregate_metrics.json")[0]["key_metrics"]
    assert (key_metrics["endpoint_error_attempts"], key_metrics["endpoint_error_tasks"]) == (5, 1)

    # The endpoint serves again: a resume sends nothing for the first task and runs the other two.
    endpoint_down = False
    config.resume_from_cache = True
    asyncio.run(rollout_driver.run_rollout_collection(config, settings))
    assert policy_calls == [first] * 5 + [second, third]
    rows = {row["task_id"]: row for row in map(json.loads, (tmp_path / "out.jsonl").read_text().splitlines())}
    assert rows[first]["mask_sample"] is True and rows[first]["scoring_status"] == "not_scored"
    assert [rows[task]["item_verdict"] for task in (second, third)] == ["pass", "pass"]
    assert [rows[task]["endpoint_error_attempts"] for task in (second, third)] == [0, 0]
    summary = core.read(tmp_path / "out.summary.json")
    assert (summary["pass"], summary["endpoint_error_attempts"], summary["endpoint_error_tasks"]) == (2, 5, 1)
