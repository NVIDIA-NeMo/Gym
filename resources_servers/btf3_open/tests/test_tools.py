# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tools against a tiny made-up release, indexed by futuresearch-btf itself: the model gets exactly the text
upstream's `call_tool` returns, and the episode hooks follow the reference agent's turn rule."""

import inspect
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from fastapi.testclient import TestClient
from futuresearch_btf import Release
from futuresearch_btf.agent import FINAL_ATTEMPTS, LAST_TURN, NUDGE, NUDGE_CLOSED_BOOK, OUT_OF_BUDGET, run_question

from nemo_gym.client import ServerClient
from nemo_gym.core import ENVIRONMENT_SERVER_FAILED, SESSION_LOST, EpisodeId, NeMoGymResponse, TaskId
from nemo_gym.server_runtime import (
    TOOL_CALL_ID_HEADER,
    TOOL_ERROR_HEADER,
    ResourcesSeedSessionRequest,
    check_resources_session_contract,
)

from ..app import (
    END_RESEARCH_PATH,
    FORECAST_ALREADY_RECORDED,
    Btf3OpenResourcesServer,
    Btf3OpenResourcesServerConfig,
    Btf3OpenVerifier,
    Btf3OpenVerifyRequest,
)
from .made_up_release import QUESTION_ID


REPO_ROOT = Path(__file__).resolve().parents[3]


def _server(release: Path | None, **config) -> Btf3OpenResourcesServer:
    settings = {"host": "0.0.0.0", "port": 8080, "entrypoint": "", "name": "btf3_open"}
    if release is not None:
        settings |= {"release_dir": str(release), "research": True}
    return Btf3OpenResourcesServer(
        config=Btf3OpenResourcesServerConfig(**(settings | config)), server_client=MagicMock(spec=ServerClient)
    )


def _seed(
    session_id: str = "session", *, closed_book: bool = False, questions_revision: str | None = None
) -> ResourcesSeedSessionRequest:
    metadata = {
        "question_id": QUESTION_ID,
        "resolution": 1.0,
        "present_date": "2030-05-01 00:00:00",
        "closed_book": closed_book,
        "release_index": 0,
        "release_questions": 2,
        "questions_revision": questions_revision,
    }
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EpisodeId(rollout_id=f"rollout-{session_id}"),
        task_id=TaskId(taskset="btf3_open", task_id=QUESTION_ID),
        task_data={"verifier_metadata": metadata},
    )


def _seeded(server: Btf3OpenResourcesServer, *, closed_book: bool = False) -> TestClient:
    client = TestClient(server.setup_webserver())
    seeded = client.post("/seed_session", json=_seed(closed_book=closed_book).model_dump(mode="json"))
    assert seeded.status_code == 200, seeded.text
    return client


def test_tool_outputs_are_upstreams_text(release: Path) -> None:
    client = _seeded(_server(release))
    upstream = Release(release)
    for name, args in (
        ("search", {"query": "widget report"}),
        ("search", {"query": "widget report", "max_results": 3}),
        ("search", {"query": ""}),
        ("read_page", {"doc_id": "11111111-aaaa-4aaa-8aaa-111111111111", "page": 2}),
        ("read_page", {"url": "https://example.gov/widget-report-published"}),
    ):
        reply = client.post(f"/{name}", json=args)
        expected = upstream.call_tool(QUESTION_ID, name, args, toolset=3)
        assert reply.text == expected.text, (name, args)
        assert reply.headers[TOOL_ERROR_HEADER] == ("true" if expected.is_error else "false")


def test_search_sees_only_the_window(release: Path) -> None:
    results = json.loads(_seeded(_server(release)).post("/search", json={"query": "widget report"}).text)
    # The page captured after the question was posed is never found.
    assert [result["doc_id"][:8] for result in results] == ["11111111"]


def test_arguments_that_are_not_an_object_are_the_models_mistake(release: Path) -> None:
    reply = _seeded(_server(release)).post("/search", json=["widget"])
    assert reply.text == Release(release).call_tool(QUESTION_ID, "search", '["widget"]', toolset=3).text
    assert reply.headers[TOOL_ERROR_HEADER] == "true"


def test_a_closed_book_session_offers_only_submit_forecast(release: Path) -> None:
    client = _seeded(_server(release), closed_book=True)
    reply = client.post("/search", json={"query": "widget"})
    assert reply.text == Release(release).call_tool(QUESTION_ID, "search", {"query": "widget"}, closed_book=True).text
    assert client.post("/submit_forecast", json={"probability": 0.4, "rationale": "r"}).text == "forecast recorded"


def test_after_end_research_the_research_tools_give_upstreams_refusal(release: Path) -> None:
    client = _seeded(_server(release))
    assert client.post(END_RESEARCH_PATH).json() == {"research_ended": True}
    for name in ("search", "read_page"):
        reply = client.post(f"/{name}", json={"query": "widget", "doc_id": "11111111"})
        assert reply.text == json.dumps({"error": OUT_OF_BUDGET})
    assert client.post("/submit_forecast", json={"probability": 0.7, "rationale": "r"}).text == "forecast recorded"


def test_the_task_ends_at_the_first_accepted_forecast(release: Path) -> None:
    client = _seeded(_server(release))
    assert client.get("/task_state").json()["task_ended"] is False
    refused = client.post("/submit_forecast", json={"probability": 1.5, "rationale": "r"})
    assert refused.headers[TOOL_ERROR_HEADER] == "true"
    assert client.get("/task_state").json()["task_ended"] is False
    assert client.post("/submit_forecast", json={"probability": 0.6, "rationale": "r"}).text == "forecast recorded"
    assert client.get("/task_state").json()["task_ended"] is True
    later = client.post("/search", json={"query": "widget"})
    assert json.loads(later.text) == {"error": FORECAST_ALREADY_RECORDED}


def test_end_research_is_not_a_tool_route() -> None:
    # Two path segments: a tool call posts to /<tool name>, so no tool name reaches it.
    assert END_RESEARCH_PATH == "/episode/end_research"
    assert END_RESEARCH_PATH in _server(None).run_token_routes()


def test_a_tool_call_without_a_session_is_a_lost_session(release: Path) -> None:
    response = TestClient(_server(release).setup_webserver()).post("/search", json={"query": "q"})
    assert response.status_code == 404


def _verify_request(tool_output: str) -> Btf3OpenVerifyRequest:
    """A verify request whose one tool call was answered with `tool_output`."""
    response = NeMoGymResponse.model_validate(
        {
            "id": "r",
            "created_at": 0,
            "model": "m",
            "object": "response",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {"type": "function_call", "call_id": "c1", "name": "search", "arguments": "{}", "id": "f1"},
                {"type": "function_call_output", "call_id": "c1", "output": tool_output},
            ],
        }
    )
    return Btf3OpenVerifyRequest.model_validate(
        {
            "responses_create_params": {"input": [{"role": "user", "content": "q"}]},
            "verifier_metadata": _seed().task_data["verifier_metadata"],
            "response": response.model_dump(),
        }
    )


async def test_a_tool_fault_masks_the_episode(release: Path) -> None:
    server = _server(release)

    def broken(*args, **kwargs):
        raise OSError("pages.parquet is unreadable")

    server._release.call_tool = broken
    output = _seeded(server).post("/search", json={"query": "widget"}).text
    assert json.loads(output)["failure_kind"] == ENVIRONMENT_SERVER_FAILED

    result = await Btf3OpenVerifier().verify(_verify_request(output))
    assert result.mask_sample and result.failure_kind == ENVIRONMENT_SERVER_FAILED
    assert result.forecast_status == "masked"


async def test_a_session_lost_mid_episode_masks_the_episode(release: Path) -> None:
    # A Resources Server that restarted holds no session: the episode's next tool call is answered 404, and the agent
    # passes that body to the model as the call's output.
    lost = TestClient(_server(release).setup_webserver()).post("/search", json={"query": "widget"})
    assert lost.status_code == 404

    result = await Btf3OpenVerifier().verify(_verify_request(lost.text))
    assert result.mask_sample and result.failure_kind == SESSION_LOST


def test_a_resent_accepted_forecast_gets_the_same_answer(release: Path) -> None:
    client = _seeded(_server(release))
    forecast = {"probability": 0.6, "rationale": "r"}
    first = client.post("/submit_forecast", json=forecast, headers={TOOL_CALL_ID_HEADER: "call-7"})
    assert first.text == "forecast recorded"
    # The agent resends a call whose answer was lost in transit, under the same call id.
    resent = client.post("/submit_forecast", json=forecast, headers={TOOL_CALL_ID_HEADER: "call-7"})
    assert (resent.text, resent.headers[TOOL_ERROR_HEADER]) == ("forecast recorded", "false")
    another = client.post("/submit_forecast", json=forecast, headers={TOOL_CALL_ID_HEADER: "call-8"})
    assert json.loads(another.text) == {"error": FORECAST_ALREADY_RECORDED}


def test_a_tool_the_benchmark_does_not_offer_gets_upstreams_refusal(release: Path) -> None:
    client = _seeded(_server(release))
    for name in ("web_search", "get_question", "end_research"):
        reply = client.post(f"/{name}", json={"query": "widget"})
        assert reply.text == Release(release).call_tool(QUESTION_ID, name, {"query": "widget"}, toolset=3).text
        assert reply.headers[TOOL_ERROR_HEADER] == "true"
    # A model calling a tool named end_research does not end its research.
    assert client.post("/search", json={"query": "widget"}).text.startswith("[")


def test_a_row_prepared_from_another_revision_is_refused(release: Path) -> None:
    server = _server(release)
    server._revisions = {"questions": "a" * 40, "corpus": None}
    client = TestClient(server.setup_webserver())
    refused = client.post("/seed_session", json=_seed(questions_revision="b" * 40).model_dump(mode="json"))
    assert refused.status_code == 422 and "prepare the benchmark again" in refused.text
    accepted = client.post("/seed_session", json=_seed("other", questions_revision="a" * 40).model_dump(mode="json"))
    assert accepted.status_code == 200, accepted.text


def test_the_server_follows_the_session_contract(release: Path) -> None:
    server = _server(release)
    check_resources_session_contract(
        server.setup_webserver(),
        _seed("contract"),
        keeps_state=True,
        holds_state=lambda resources_session_id: resources_session_id in server._sessions,
    )


def test_a_release_without_questions_fails_at_startup(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="questions.parquet"):
        _server(tmp_path)


def test_the_benchmark_configs_carry_the_reference_agents_turn_rule() -> None:
    max_turns = inspect.signature(run_question).parameters["max_turns"].default
    for config_name, nudge in (("config.yaml", NUDGE), ("config_closed_book.yaml", NUDGE_CLOSED_BOOK)):
        config = yaml.safe_load((REPO_ROOT / "benchmarks" / "btf3_open" / config_name).read_text())
        episode = next(
            block["environment_servers"]["btf_forecast"]
            for block in config.values()
            if isinstance(block, dict) and "btf_forecast" in block.get("environment_servers", {})
        )
        assert (episode["max_turns"], episode["final_attempts"]) == (max_turns, FINAL_ATTEMPTS), config_name
        assert episode["max_episode_steps"] == max_turns + FINAL_ATTEMPTS, config_name
        assert (episode["nudge"], episode["last_turn_message"]) == (nudge, LAST_TURN), config_name
