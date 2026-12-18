# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from copy import deepcopy
from http.cookies import SimpleCookie
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from omegaconf import OmegaConf

from environment_servers.single_agent_turn.app import SingleAgentTurnEnvironmentServer
from environment_servers.single_agent_turn_legacy.app import (
    SingleAgentTurnLegacyEnvironmentServer,
    SingleAgentTurnLegacyEnvironmentServerConfig,
)
from nemo_gym.client import ServerClient
from nemo_gym.data import load_task_data_schema, validate_jsonl_rows
from nemo_gym.rollouts import RolloutCollectionHelper
from nemo_gym.server_runtime import SingleAgentTurnTaskInput
from resources_servers.stem_judge.app import StemJudgeConfig, StemJudgeResourcesServer, StemJudgeVerifyRequest
from resources_servers.stem_judge.task_data import reference_of
from resources_servers.stem_judge.tests.test_app import _msg, _request, _response, _server, _split
from responses_api_agents.simple_agent.app import SimpleAgent, SimpleAgentConfig


SERVER_DIR = Path(__file__).resolve().parents[1]


def deployment():
    config = OmegaConf.merge(
        OmegaConf.load(SERVER_DIR / "configs/stem_judge.yaml"),
        OmegaConf.load(SERVER_DIR / "configs/question_bank.yaml"),
    )
    resource = "stem_judge"
    agent_name = f"{resource}_simple_agent"
    environment = f"{resource}_environment_server"
    config.policy_model = {"responses_api_models": {"test": {"host": "model", "port": 8000}}}
    for name in (agent_name, resource, environment):
        instance = next(iter(next(iter(config[name].values())).values()))
        instance.host, instance.port = "localhost", 8000
    return (
        config,
        resource,
        agent_name,
        SingleAgentTurnLegacyEnvironmentServerConfig(
            name=environment, **config[environment].environment_servers.single_agent_turn_legacy
        ),
    )


@pytest.mark.parametrize(
    "coordinates,expected_calls",
    [
        ([{"_ng_group_id": "g"}, {"_ng_group_id": "g", "_ng_group_attempt": 0}], 1),
        ([{"_ng_group_id": "g", "_ng_group_attempt": i} for i in range(2)], 2),
        ([{}, {}], 2),
        ([{"_ng_group_id": "g", "_ng_group_attempt": False}] * 2, 2),
        ([{"task_data": {"_ng_group_id": "authored", "_ng_group_attempt": 0}}] * 2, 2),
        pytest.param(
            [
                {"_ng_group_id": "g"},
                {
                    "episode_id": {"rollout_id": "typed"},
                    "task": {
                        "task_id": {"taskset": "stem_judge", "task_id": "typed"},
                        "task_input": {
                            "responses_create_params": {"input": [{"role": "user", "content": "What is 1+1?"}]},
                            "task_data": {"expected_answer": "2", "_ng_group_id": "g", "_ng_group_attempt": 0},
                        },
                    },
                },
            ],
            2,
            id="typed-task-and-flat-rollout-stay-independent",
        ),
    ],
)
async def test_question_bank_group_through_run(monkeypatch, coordinates, expected_calls):
    config, resource, agent_name, relay_config = deployment()
    apps = {}
    judge_calls = []
    release = asyncio.Event()
    policy = _split(r"\boxed{2}")
    judgment = _response(_msg('{"verdict":"correct","reason_code":"match","evidence":"same answer"}'))

    # Use the deployed wrapper, agent, verifier and their HTTP contracts. Only model generation is synthetic.
    async def transport(*, method, url, _server_name, json=None, data=None, headers=None, cookies=None, **_):
        if _server_name == "policy_model":
            if (json.get("text") or {}).get("format", {}).get("type") == "json_object":
                judge_calls.append(json)
                await release.wait()
                result = judgment
            else:
                result = policy
            response = httpx.Response(200, json=result.model_dump(mode="json"), request=httpx.Request(method, url))
        else:
            if url.endswith("/seed_session") and not any("episode_id" in item for item in coordinates):
                assert "_ng_group_id" not in json["task_data"] or "task_data" in coordinates[0]
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=apps[_server_name]), cookies=cookies
            ) as http:
                response = await http.request(method, url, json=json, content=data, headers=headers)
                assert response.is_success, (method, url, response.text)
        return SimpleNamespace(
            status=response.status_code,
            ok=response.is_success,
            headers=response.headers,
            cookies=SimpleCookie(dict(response.cookies)),
            read=AsyncMock(return_value=response.content),
        )

    monkeypatch.setattr("nemo_gym.client.server_client.request", transport)
    client = ServerClient(head_server_config={"host": "head", "port": 1}, global_config_dict=config)
    resources_config = dict(config[resource].resources_servers.stem_judge)
    for key in ("answer_prompt_template_fpath", "rubric_prompt_template_fpath"):
        resources_config[key] = str(SERVER_DIR / resources_config.get(key, StemJudgeConfig.model_fields[key].default))
    verifier = StemJudgeResourcesServer(
        config=StemJudgeConfig(name=resource, **resources_config), server_client=client
    )
    agent = SimpleAgent(
        config=SimpleAgentConfig(name=agent_name, **config[agent_name].responses_api_agents.simple_agent),
        server_client=client,
    )
    wrapper = SingleAgentTurnLegacyEnvironmentServer(config=relay_config, server_client=client)
    apps.update({resource: verifier.setup_webserver(), agent_name: agent.setup_webserver()})

    row = {
        "_ng_task_index": 0,
        "task_source": resource,
        "responses_create_params": {"input": [{"role": "user", "content": "What is 1+1?"}]},
        "expected_answer": "2",
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=wrapper.setup_webserver()), base_url="http://env"
    ) as http:
        calls = asyncio.gather(
            *[
                http.post(
                    "/run",
                    json=coordinate if "episode_id" in coordinate else row | {"_ng_rollout_index": i} | coordinate,
                )
                for i, coordinate in enumerate(coordinates)
            ]
        )
        try:
            async with asyncio.timeout(5):
                while len(judge_calls) + sum(p.waiters - 1 for p in verifier._pending_judge_calls.values()) != 2:
                    if calls.done():
                        pytest.fail(f"Rollout ended before judging: {[r.text for r in calls.result()]}")
                    await asyncio.sleep(0.001)
        finally:
            release.set()
            replies = await calls
    assert len(judge_calls) == expected_calls
    for reply in replies:
        reply.raise_for_status()
        record = reply.json()
        result = record.get("result", record)
        assert result["reward"] == 1 and not result["mask_sample"]


@pytest.mark.parametrize("native", [False, True])
async def test_authored_group_does_not_enable_stem_sharing_when_forwarding_is_disabled(native):
    config, resource, _, relay = deployment()
    relay.forward_verifier_group = False
    client = ServerClient(head_server_config={"host": "head", "port": 1}, global_config_dict=config)
    adapter = SingleAgentTurnLegacyEnvironmentServer(config=relay, server_client=client)
    answer = _split(r"\boxed{2}")
    row = {
        "_ng_task_index": 0,
        "responses_create_params": {"input": "1+1?"},
        "expected_answer": "2",
        "task_data": {"_ng_group_id": "authored", "_ng_group_attempt": 0},
    }
    requests = [
        adapter._episode_request_from_row(row | {"_ng_rollout_index": i, "_ng_group_id": str(i)}) for i in range(2)
    ]
    if native:
        # The typed environment builds its verify body directly, without the legacy forwarding hook.
        adapter = SingleAgentTurnEnvironmentServer(config=relay, server_client=client)
    verifier = _training_verifier(config, resource, "invalid", "invalid")
    grades = await asyncio.gather(
        *(
            verifier.verify(StemJudgeVerifyRequest.model_validate(adapter._verify_body(req, answer)))
            for req in requests
        )
    )
    assert verifier.server_client.post.await_count == 2
    assert all(grade.judge_evaluations[0].shared_call_id is None for grade in grades)


def _training_verifier(config, source, *replies):
    fields = {"host": "localhost", "port": 8000, **config[source].resources_servers.stem_judge}
    verifier = StemJudgeConfig(name=source, **fields)
    for field in ("answer_prompt_template_fpath", "rubric_prompt_template_fpath"):
        setattr(verifier, field, str(SERVER_DIR / getattr(verifier, field)))
    return _server(verifier, *replies)


@pytest.mark.parametrize(
    ("source", "agent_prefix", "expected_answer", "judge_verdict", "status", "reward"),
    [
        ("question_bank_math", "math_with_judge", "2", None, "math_verified", 1),
        ("question_bank_math", "math_with_judge", "5", "incorrect", "judged", 0),
        ("question_bank_semantic", "stem_judge", "2", "unresolved", "judge_unresolved", 0),
    ],
)
async def test_training_routes(source, agent_prefix, expected_answer, judge_verdict, status, reward):
    config = OmegaConf.load(SERVER_DIR / "configs/question_bank_training.yaml")
    rows = [{"task_source": source}]
    RolloutCollectionHelper.resolve_task_sources(rows, config)
    agent = rows[0]["agent_ref"]["name"]
    assert agent == f"{agent_prefix}_simple_agent"
    relay = config[f"{agent_prefix}_environment_server"].environment_servers.single_agent_turn_legacy
    assert relay.agent_server.name == agent and relay.forward_verifier_group
    assert (
        relay.resources_server.name == config[agent].responses_api_agents.simple_agent.resources_server.name == source
    )
    reply = json.dumps({"verdict": judge_verdict, "reason_code": "comparison", "evidence": "selected box"})
    server = _training_verifier(config, source, reply)
    result = await server.verify(_request(_split(r"discard-this \boxed{5} then \boxed{2}"), expected=expected_answer))
    assert (result.grading_status, result.reward, result.mask_sample) == (
        status,
        reward,
        judge_verdict == "unresolved",
    )
    if judge_verdict is None:
        server.server_client.post.assert_not_awaited()
    else:
        server.server_client.post.assert_awaited_once()
        call = server.server_client.post.await_args.kwargs
        assert call["server_name"] == "judge_model"
        params = call["json"]
        assert "discard-this" not in params.input[-1].content
        assert params.max_output_tokens == 32768 and params.temperature == 1
        assert params.reasoning["effort"] == "high" and params.text["format"]["type"] == "json_object"


def test_nested_proof_without_reference_passes_strict_dataset_validation():
    criterion = {"id": "proof", "points": 1, "criterion": "shows a proof"}
    row = {"task_data": {"verifier_metadata": {"question": "Prove the claim.", "rubric": [criterion]}}}
    report = validate_jsonl_rows("stem_judge", load_task_data_schema(SERVER_DIR), "train.jsonl", [json.dumps(row)])
    assert report.clean, report.summary()


@pytest.mark.parametrize("same", [False, True])
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("wrapper", [None, "verifier_metadata", "task_data"])
def test_duplicate_legacy_containers_match_dataset_and_runtime_validation(same, depth, wrapper):
    outer = {"expected_answer": "2"}
    if wrapper is not None:
        outer = {wrapper: outer}
    inner = outer.copy() if same else {"question": "Q"}
    row = {
        "verifier_metadata": outer,
        "task_data": {"verifier_metadata": inner} if depth == 1 else {"task_data": {"verifier_metadata": inner}},
        "responses_create_params": {"input": "1+1?"},
    }
    report = validate_jsonl_rows("stem_judge", load_task_data_schema(SERVER_DIR), "train.jsonl", [json.dumps(row)])
    request = row | {"response": _split(r"\boxed{2}").model_dump()}
    if same:
        assert report.clean, report.summary()
        assert SingleAgentTurnTaskInput.model_validate(row).task_data["verifier_metadata"] == outer
        assert StemJudgeVerifyRequest.model_validate(request).expected_answer == "2"
    else:
        assert report.conflicting_keys == {"verifier_metadata": 1}
        if depth == 1:
            with pytest.raises(ValueError, match="Conflicting task field 'verifier_metadata'"):
                SingleAgentTurnTaskInput.model_validate(row)
        with pytest.raises(ValueError, match="Conflicting task field 'verifier_metadata'"):
            StemJudgeVerifyRequest.model_validate(request)


@pytest.mark.parametrize(
    "wrappers",
    [
        ("task_data",),
        ("verifier_metadata",),
        ("task_data", "task_data"),
        ("task_data", "verifier_metadata"),
        ("verifier_metadata", "task_data"),
        ("verifier_metadata", "verifier_metadata"),
        ("verifier_metadata", "task_data", "task_data"),
        ("verifier_metadata", "task_data", "verifier_metadata"),
    ],
)
async def test_wrapped_proof_requires_judgment_on_collection_and_replay(wrappers):
    task = {"rubric": [{"id": "proof", "points": 1, "criterion": "shows a proof"}]}
    for wrapper in reversed(wrappers):
        task = {wrapper: task}
    # Validate a proof without a scalar fallback so a dropped rubric fails strict preparation.
    report = validate_jsonl_rows("stem_judge", load_task_data_schema(SERVER_DIR), "train.jsonl", [json.dumps(task)])
    assert report.clean, report.summary()
    task[wrappers[0]]["expected_answer"] = "2"
    config = OmegaConf.load(SERVER_DIR / "configs/question_bank_training.yaml")
    answer = _split(r"\boxed{2}")
    request = {"responses_create_params": {"input": "Prove the claim."}, **task}
    collected = SingleAgentTurnTaskInput.model_validate(request).task_data
    for fields in (collected, task):
        server = _training_verifier(config, "question_bank_math", '{"proof":false}')
        result = await server.verify(
            StemJudgeVerifyRequest(
                **fields, responses_create_params=request["responses_create_params"], response=answer
            )
        )
        assert result.grading_status == "judged" and result.reward == 0
        server.server_client.post.assert_awaited_once()


@pytest.mark.parametrize("rubric,container", [(True, "task_data"), (True, "verifier_metadata"), (False, "task_data")])
async def test_nested_grading_fields_match_collection_on_replay(rubric, container):
    config = OmegaConf.load(SERVER_DIR / "configs/question_bank_training.yaml")
    source = "question_bank_math" if rubric else "question_bank_semantic"
    prefix = "math_with_judge" if rubric else "stem_judge"
    name = f"{prefix}_environment_server"
    relay_config = SingleAgentTurnLegacyEnvironmentServerConfig(
        name=name, host="localhost", port=8000, **config[name].environment_servers.single_agent_turn_legacy
    )
    client = ServerClient(head_server_config={"host": "head", "port": 1}, global_config_dict=config)
    adapter = SingleAgentTurnLegacyEnvironmentServer(config=relay_config, server_client=client)
    question = (
        "Prove the claim.\n\nSolve the problem step by step. "
        + r"Put your final answer, and only your final answer, in \boxed{}."
    )
    nested = {"verifier_metadata": {"question": question}} if container == "task_data" else {"question": question}
    if rubric:
        nested["rubric"] = [{"id": "proof", "points": 1, "criterion": "shows a proof"}]
    row = {
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
        "task_source": source,
        "expected_answer": "2",
        "responses_create_params": {"input": question},
        container: nested,
    }
    original = deepcopy(row)
    answer = _split(r"\boxed{2}")
    collected = adapter._verify_body(adapter._episode_request_from_row(row), answer)
    # Native flat replay sends the original row and the saved policy response to /verify.
    replay = row | {"response": answer.model_dump(mode="json")}
    replies = (
        "malformed rubric verdict"
        if rubric
        else '{"verdict":"unresolved","reason_code":"comparison","evidence":"unknown"}'
    )
    prompts = []
    for payload in (collected, replay):
        server = _training_verifier(config, source, replies)
        result = await server.verify(StemJudgeVerifyRequest.model_validate(payload))
        assert result.reward == 0 and result.mask_sample
        assert result.grading_status == ("judge_unparsed" if rubric else "judge_unresolved")
        server.server_client.post.assert_awaited_once()
        prompts.append(server.server_client.post.await_args.kwargs["json"].input[-1].content)
    assert question in prompts[0] and prompts[1] == prompts[0]
    assert row == original


@pytest.mark.parametrize("outer,inner", [(True, 1), (1, True), (1.0, 1), (False, 0)])
@pytest.mark.parametrize("wrapped", [False, True])
def test_equal_metadata_values_keep_the_collected_reference_spelling(outer, inner, wrapped):
    def fields(value):
        metadata = {"metadata": {"expected_answer": value}}
        return {"verifier_metadata": metadata} if wrapped else metadata

    row = {**fields(outer), "task_data": fields(inner), "responses_create_params": {"input": "Q?"}}
    report = validate_jsonl_rows("stem_judge", load_task_data_schema(SERVER_DIR), "train.jsonl", [json.dumps(row)])
    assert report.clean, report.summary()
    collected = SingleAgentTurnTaskInput.model_validate(row).task_data
    answer = {"responses_create_params": row["responses_create_params"], "response": _split(r"\boxed{1}")}
    for fields in (collected, row):
        assert reference_of(StemJudgeVerifyRequest.model_validate(fields | answer)) == str(outer)


def test_alternating_wrappers_cannot_hide_a_reference_conflict():
    row = {
        "verifier_metadata": {"expected_answer": "2", "task_data": {"verifier_metadata": {"expected_answer": "3"}}},
        "responses_create_params": {"input": "Q?"},
    }
    report = validate_jsonl_rows("stem_judge", load_task_data_schema(SERVER_DIR), "train.jsonl", [json.dumps(row)])
    assert not report.clean and "expected_answer" in report.summary()
    with pytest.raises(ValueError, match="Conflicting task field 'expected_answer'"):
        StemJudgeVerifyRequest.model_validate(row | {"response": _split(r"\boxed{2}")})


def test_repeated_task_data_preserves_extras_and_rejects_conflicting_references():
    inner = {"expected_answer": "2", "task_source": "math", "_ng_group_id": "authored"}
    row = _request(_split(r"\boxed{2}"), task_data={"task_data": inner})
    assert row.task_data == {"task_data": {"task_source": "math", "_ng_group_id": "authored"}}
    assert "task_source" not in row.model_dump() and "_ng_group_id" not in row.model_dump()
    with pytest.raises(ValueError, match="Conflicting task field 'expected_answer'"):
        _request(_split(r"\boxed{2}"), expected="3", task_data={"task_data": inner})
    circular = {}
    circular["task_data"] = circular
    with pytest.raises(ValueError, match="Circular task_data"):
        _request(_split(r"\boxed{2}"), task_data=circular)
