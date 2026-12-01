# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rollout lifecycle of the Toolathlon-Verified resources server, with a stand-in task container."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.core import SESSION_LOST, EpisodeId, TaskId
from nemo_gym.server_runtime import (
    END_ACTIVATION_HEADER,
    TOOL_ERROR_HEADER,
    ResourcesSeedRejectedError,
    ResourcesSeedSessionRequest,
    ResourcesSessionLostError,
)
from nemo_gym.server_runtime.testing.session_conformance import check_resources_session_contract
from nemo_gym.verification import exercise_verifier_fixture
from resources_servers.toolathlon_verified.app import (
    TIME_LIMIT_MESSAGE,
    UNAVAILABLE_MESSAGE,
    VERIFIER_FIXTURE,
    ToolathlonSeedRequest,
    ToolathlonVerifyRequest,
)
from resources_servers.toolathlon_verified.sandbox import PREPROCESS_LOG, ToolResult
from resources_servers.toolathlon_verified.tests.conftest import TASK, TOOLS, World


def metadata(**update: Any) -> dict[str, Any]:
    return {"task_id": TASK, "tools": list(TOOLS), "account_lock": None} | update


def message(text: str) -> dict[str, Any]:
    return {
        "id": "message-1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def call(name: str, call_id: str = "call-1") -> list[dict[str, Any]]:
    return [
        {"type": "function_call", "id": f"fc-{call_id}", "call_id": call_id, "name": name, "arguments": "{}"},
        {"type": "function_call_output", "call_id": call_id, "output": "ok"},
    ]


def verify_body(output: list[dict[str, Any]], **update: Any) -> ToolathlonVerifyRequest:
    return ToolathlonVerifyRequest.model_validate(
        {
            "responses_create_params": {"input": [{"role": "user", "content": "Tidy the desk."}]},
            "verifier_metadata": metadata(**update),
            "response": {
                "id": "response-1",
                "object": "response",
                "created_at": 0,
                "model": "policy_model",
                "output": output,
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        }
    )


def http_request(session_id: str, arguments: Any = None) -> Any:
    async def json() -> Any:
        if arguments is ValueError:
            raise ValueError("not JSON")
        return {} if arguments is None else arguments

    return SimpleNamespace(session={SESSION_ID_KEY: session_id}, json=json)


async def seed(world: World, session_id: str = "session-1", **update: Any) -> None:
    body = ToolathlonSeedRequest.model_validate({"verifier_metadata": metadata(**update)})
    await world.server.seed_session(body, request=http_request(session_id))


async def verify(world: World, output: list[dict[str, Any]], session_id: str = "session-1", **update: Any) -> Any:
    return await world.server.verify(http_request(session_id), verify_body(output, **update))


def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE, reward_range=(0.0, 1.0), higher_is_better=True, determinism="stochastic"
        )
    )


@pytest.mark.asyncio
async def test_a_rollout_runs_setup_relays_tools_and_is_graded_by_the_task_evaluation(world: World) -> None:
    await seed(world)
    assert world.steps == ["copy_checkout", "preprocess", "stash_grading_files", "start_bridge"]
    assert world.specs[0].image == "toolathlon-task-image.sqsh"
    assert world.specs[0].metadata == {"sandbox-api": "fake", "toolathlon-task": TASK}
    # The task archive is uploaded and then deleted from the host; the project archive is kept for later rollouts.
    assert world.archives[0][1] is True and world.archives[0][0].exists()

    reply = await world.server.call_tool("filesystem_read_file", http_request("session-1", {"path": "a.txt"}))
    assert reply.body == b"filesystem_read_file ok"
    assert TOOL_ERROR_HEADER not in reply.headers and END_ACTIVATION_HEADER not in reply.headers
    assert world.tool_calls == [("filesystem_read_file", {"path": "a.txt"})]

    result = await verify(world, call("filesystem_read_file") + [message("Done.")])
    assert (result.reward, result.mask_sample, result.evaluation_pass) == (1.0, False, True)
    assert result.agent_status == "success" and result.tool_calls == 1
    assert world.trajectories[0]["status"] == "success"
    assert world.trajectories[0]["messages"][-1] == {"role": "assistant", "content": "Done."}
    assert (world.running, world.stopped) == (0, 1)
    assert not world.server.has_session_state("session-1")


@pytest.mark.asyncio
async def test_a_task_the_evaluation_fails_scores_zero_unmasked(world: World) -> None:
    world.evaluation = {"pass": False, "failure": "Processed.xlsx is missing"}
    await seed(world)
    result = await verify(world, [message("Done.")])
    assert (result.reward, result.mask_sample, result.failure_kind) == (0.0, False, None)
    assert result.evaluation_completed and result.evaluation_details == "Processed.xlsx is missing"


@pytest.mark.asyncio
async def test_a_rollout_that_ran_out_of_steps_scores_zero_without_running_the_evaluation(world: World) -> None:
    await seed(world)
    result = await verify(world, call("filesystem_read_file"))
    assert (result.reward, result.mask_sample, result.agent_status) == (0.0, False, "max_turns_reached")
    assert result.evaluation_completed and "evaluate" not in world.steps
    assert world.stopped == 1


@pytest.mark.asyncio
async def test_claim_done_ends_the_rollout_and_counts_as_finishing_the_task(world: World) -> None:
    await seed(world)
    reply = await world.server.call_tool("local_claim_done", http_request("session-1"))
    assert reply.headers[END_ACTIVATION_HEADER] == "true"
    result = await verify(world, call("local_claim_done"))
    assert (result.reward, result.agent_status) == (1.0, "success")


@pytest.mark.asyncio
async def test_a_failed_preprocess_masks_the_rollout_and_ends_it_at_the_first_tool_call(world: World) -> None:
    world.failing_steps["preprocess"] = ("preprocess_failed", "preprocess: exit 1")
    await seed(world)
    # The container is released at once: the masked rollout needs neither it nor a sandbox slot.
    assert (world.running, world.stopped) == (0, 1)
    reply = await world.server.call_tool("filesystem_read_file", http_request("session-1"))
    assert reply.body == UNAVAILABLE_MESSAGE.encode()
    assert reply.headers[END_ACTIVATION_HEADER] == "true" and not world.tool_calls
    result = await verify(world, call("filesystem_read_file"))
    assert (result.reward, result.mask_sample) == (0.0, True)
    assert result.failure_kind == "toolathlon_verified:preprocess_failed"
    assert not result.evaluation_completed


@pytest.mark.asyncio
async def test_a_preprocess_that_fails_on_an_expired_token_names_the_account_failure(world: World) -> None:
    world.failing_steps["preprocess"] = ("preprocess_failed", "preprocess: exit 1")
    world.logs[PREPROCESS_LOG] = "google.auth.exceptions.RefreshError: ('invalid_grant: Token has been expired')"
    await seed(world)
    result = await verify(world, [message("Done.")])
    assert result.mask_sample and result.failure_kind == "toolathlon_verified:google_oauth_expired"


@pytest.mark.asyncio
async def test_a_container_that_serves_fewer_tools_than_the_row_offers_is_masked(world: World) -> None:
    world.served_tools = ["local_claim_done"]
    await seed(world)
    result = await verify(world, [message("Done.")])
    assert result.mask_sample and result.failure_kind == "toolathlon_verified:tools_unavailable"
    assert "filesystem_read_file" in result.failure_reason


@pytest.mark.asyncio
async def test_a_tool_the_row_does_not_offer_is_refused_without_reaching_the_container(world: World) -> None:
    await seed(world)
    reply = await world.server.call_tool("terminal_run_command", http_request("session-1"))
    assert reply.headers[TOOL_ERROR_HEADER] == "true" and END_ACTIVATION_HEADER not in reply.headers
    assert not world.tool_calls


@pytest.mark.asyncio
async def test_arguments_that_are_not_a_json_object_are_refused(world: World) -> None:
    await seed(world)
    for arguments in (ValueError, ["a"]):
        reply = await world.server.call_tool("filesystem_read_file", http_request("session-1", arguments))
        assert reply.headers[TOOL_ERROR_HEADER] == "true"
    assert not world.tool_calls


@pytest.mark.asyncio
async def test_a_tool_error_reaches_the_model_and_is_flagged(world: World) -> None:
    world.tool_results["filesystem_read_file"] = ToolResult("An error occurred while running the tool.", True)
    await seed(world)
    reply = await world.server.call_tool("filesystem_read_file", http_request("session-1"))
    assert reply.body == b"An error occurred while running the tool."
    assert reply.headers[TOOL_ERROR_HEADER] == "true" and END_ACTIVATION_HEADER not in reply.headers


@pytest.mark.asyncio
async def test_a_tool_call_after_the_time_limit_ends_the_rollout_which_scores_zero_unmasked(world: World) -> None:
    await seed(world)
    world.server._sessions["session-1"].ready_at -= world.server.config.task_time_limit_s + 1
    reply = await world.server.call_tool("filesystem_read_file", http_request("session-1"))
    assert reply.body == TIME_LIMIT_MESSAGE.encode() and reply.headers[END_ACTIVATION_HEADER] == "true"
    assert not world.tool_calls
    result = await verify(world, call("filesystem_read_file"))
    assert (result.reward, result.mask_sample) == (0.0, False)
    assert result.failure_kind == "toolathlon_verified:task_time_limit" and result.evaluation_completed


@pytest.mark.asyncio
async def test_an_account_failure_in_a_tool_output_masks_the_rollout(world: World) -> None:
    world.served_tools = TOOLS + ["local_web_search"]
    world.tool_results["local_web_search"] = ToolResult("Error: HTTP 400 Not enough credits", False)
    tools = TOOLS + ["local_web_search"]
    await seed(world, tools=tools)
    await world.server.call_tool("local_web_search", http_request("session-1", {"query": "x"}))
    result = await verify(world, [message("Done.")], tools=tools)
    assert result.mask_sample and result.failure_kind == "toolathlon_verified:search_credits_exhausted"
    assert result.account_errors == ["search_credits_exhausted"]


@pytest.mark.asyncio
async def test_account_failures_are_reported_but_scored_when_masking_is_off(world: World) -> None:
    world.server.config.mask_account_errors = False
    world.tool_results["filesystem_read_file"] = ToolResult("Not enough credits", False)
    await seed(world)
    await world.server.call_tool("filesystem_read_file", http_request("session-1"))
    result = await verify(world, [message("Done.")])
    # The marker belongs to the search tool, so another tool's output with the same text is not an account failure.
    assert (result.reward, result.mask_sample, result.account_errors) == (1.0, False, [])


@pytest.mark.asyncio
async def test_a_container_lost_during_a_tool_call_ends_and_masks_the_rollout(world: World) -> None:
    await seed(world)
    world.failing_steps["call_tool"] = ("sandbox_unreachable", "exec failed")
    reply = await world.server.call_tool("filesystem_read_file", http_request("session-1"))
    assert reply.body == UNAVAILABLE_MESSAGE.encode() and reply.headers[END_ACTIVATION_HEADER] == "true"
    result = await verify(world, call("filesystem_read_file"))
    assert result.mask_sample and result.failure_kind == "toolathlon_verified:sandbox_unreachable"


@pytest.mark.asyncio
async def test_an_evaluation_that_was_rate_limited_masks_the_rollout_instead_of_scoring_zero(world: World) -> None:
    reason = "Failed to read sheet 'report': <HttpError 429 ... \"Quota exceeded for quota metric 'Read requests'\">"
    world.evaluation = {"pass": False, "failure": reason}
    await seed(world)
    result = await verify(world, [message("Done.")])
    assert result.mask_sample and result.failure_kind == "toolathlon_verified:evaluation_rate_limited"
    assert "Quota exceeded" in result.failure_reason
    world.server.config.mask_account_errors = False
    await seed(world)
    result = await verify(world, [message("Done.")])
    assert (result.reward, result.mask_sample, result.failure_kind) == (0.0, False, None)


@pytest.mark.asyncio
async def test_an_evaluation_that_cannot_run_masks_the_rollout(world: World) -> None:
    await seed(world)
    world.failing_steps["evaluate"] = ("evaluation_failed", "no evaluation result")
    result = await verify(world, [message("Done.")])
    assert result.mask_sample and result.failure_kind == "toolathlon_verified:evaluation_failed"
    assert world.stopped == 1


@pytest.mark.asyncio
async def test_a_sandbox_that_fails_to_start_is_started_again_before_the_rollout_is_masked(world: World) -> None:
    world.failing_starts = 2
    await seed(world)
    assert len(world.specs) == 3 and world.running == 1
    result = await verify(world, [message("Done.")])
    assert (result.reward, result.mask_sample) == (1.0, False)

    world.failing_starts = 3
    await seed(world, "session-2")
    assert len(world.specs) == 6 and world.running == 0
    result = await verify(world, [message("Done.")], "session-2")
    assert result.mask_sample and result.failure_kind == "toolathlon_verified:sandbox_start_failed"
    assert "Too many open files" in result.failure_reason
    # The slot of the failed rollout is free again.
    await seed(world, "session-3")
    await seed(world, "session-4")


@pytest.mark.asyncio
async def test_a_task_the_checkout_does_not_have_is_refused_at_seed(world: World) -> None:
    with pytest.raises(ResourcesSeedRejectedError):
        await seed(world, task_id="no-such-task")
    assert not world.specs


@pytest.mark.asyncio
async def test_a_tool_call_or_verify_without_a_session_reports_a_lost_session(world: World) -> None:
    with pytest.raises(ResourcesSessionLostError):
        await world.server.call_tool("filesystem_read_file", http_request("never-seeded"))
    result = await verify(world, [message("Done.")], session_id="never-seeded")
    assert (result.reward, result.mask_sample, result.failure_kind) == (0.0, True, SESSION_LOST)


@pytest.mark.asyncio
async def test_a_repeated_verify_returns_the_first_result_without_grading_again(world: World) -> None:
    await seed(world)
    first = await verify(world, [message("Done.")])
    again = await verify(world, [message("Done.")])
    assert again.reward == first.reward == 1.0 and world.steps.count("evaluate") == 1


@pytest.mark.asyncio
async def test_rollouts_that_share_an_account_lock_run_one_after_another(world: World) -> None:
    await seed(world, "session-1", account_lock="shared-repo")
    waiting = asyncio.create_task(seed(world, "session-2", account_lock="shared-repo"))
    await asyncio.sleep(0.05)
    assert not waiting.done() and world.running == 1
    lock_dir = world.server.config.account_lock_dir
    assert lock_dir and __import__("pathlib").Path(lock_dir, "shared-repo", "owner.json").is_file()
    await verify(world, [message("Done.")], "session-1", account_lock="shared-repo")
    await asyncio.wait_for(waiting, 5)
    assert world.peak_running == 1 and world.running == 1
    await verify(world, [message("Done.")], "session-2", account_lock="shared-repo")
    assert not Path(lock_dir, "shared-repo").exists()


@pytest.mark.asyncio
async def test_rollouts_without_an_account_lock_run_together_up_to_the_sandbox_limit(world: World) -> None:
    await seed(world, "session-1")
    await seed(world, "session-2")
    third = asyncio.create_task(seed(world, "session-3"))
    await asyncio.sleep(0.05)
    assert not third.done() and world.peak_running == 2
    await verify(world, [message("Done.")], "session-1")
    await asyncio.wait_for(third, 5)
    assert world.peak_running == 2


@pytest.mark.asyncio
async def test_a_container_that_does_not_stop_stays_owned_until_a_later_release(world: World) -> None:
    await seed(world)
    world.stop_error = RuntimeError("provider unavailable")
    result = await verify(world, [message("Done.")])
    assert result.reward == 1.0 and world.server.session_release_pending("session-1")
    world.stop_error = None
    await world.server.release_session_state("session-1")
    assert world.stopped == 1 and not world.server.has_session_state("session-1")


def test_metrics_report_the_pass_rate_and_how_rollouts_ended(world: World) -> None:
    rows = [
        {"reward": 1.0, "evaluation_completed": True, "agent_status": "success"},
        {"reward": 0.0, "evaluation_completed": True, "agent_status": "max_turns_reached"},
        {"reward": 0.0, "evaluation_completed": True, "agent_status": "success"},
        {
            "reward": 0.0,
            "evaluation_completed": True,
            "agent_status": "max_turns_reached",
            "failure_kind": "toolathlon_verified:task_time_limit",
        },
    ]
    metrics = world.server.compute_metrics([rows[:2], rows[2:]])
    assert metrics == {
        "toolathlon_verified/scored_rollouts": 4,
        "toolathlon_verified/pass_rate": 0.25,
        "toolathlon_verified/ran_out_of_steps": 2,
        "toolathlon_verified/ran_out_of_time": 1,
    }
    assert world.server.get_key_metrics(metrics | {"mean/reward": 0.25}) == metrics
    assert world.server.compute_metrics([])["toolathlon_verified/pass_rate"] is None


def test_session_lifecycle_meets_the_resources_session_contract(world: World) -> None:
    seed_request = ResourcesSeedSessionRequest(
        resources_session_id="contract-session",
        episode_id=EpisodeId(rollout_id="rollout-1"),
        task_id=TaskId(taskset="toolathlon_verified", task_id=TASK),
        task_data={"task_id": TASK, "verifier_metadata": metadata()},
    )
    check_resources_session_contract(
        world.server.setup_webserver(),
        seed_request,
        keeps_state=True,
        holds_state=world.server.has_session_state,
        verify_body=verify_body([message("Done.")]).model_dump(mode="json"),
    )
    assert world.running == 0


def test_tool_calls_reach_the_session_through_the_http_route(world: World) -> None:
    client = TestClient(world.server.setup_webserver())
    seeded = client.post("/seed_session", json={"verifier_metadata": metadata()})
    assert seeded.status_code == 200
    reply = client.post("/filesystem_read_file", json={"path": "a.txt"})
    assert (reply.status_code, reply.text) == (200, "filesystem_read_file ok")
    assert world.tool_calls == [("filesystem_read_file", {"path": "a.txt"})]


def test_startup_fails_when_the_checkout_is_not_configured(world: World) -> None:
    world.server.config.toolathlon_checkout = "/nonexistent/Toolathlon"
    world.server._checkout = None
    with pytest.raises(ValueError, match="not a Toolathlon checkout"):
        with TestClient(world.server.setup_webserver()):
            pass
