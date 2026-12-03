# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A worker acknowledgement, not a harness claim, authorizes the prefix score."""

import json
from contextlib import nullcontext
from pathlib import Path

import pytest
import yaml

from nemo_gym.models import VLLMWorkerCaptureHandler
from nemo_gym.models.model_call_capture import CaptureStore, _CaptureMiddleware
from nemo_gym.models.token_capture import (
    CaptureAdmissionError,
    FileLineageStore,
    current_capture_context,
    resolve_parent,
)
from nemo_gym.models.token_capture.scored_cutoff import verifier_text
from resources_servers.stem_judge.tests import test_app as stem_test
from tests.helpers.single_agent_turn import _agent_response, _Client, _environment_server, _request, _Response
from tests.unit_tests.models.test_external_capture_handlers import _staged_coords


stem_config = stem_test.config


async def serve(
    store,
    key,
    cid,
    answer,
    *,
    reason="length",
    previous=None,
    model_server="policy",
    length=3,
    delivery="ok",
    snapshot=None,
    observed=None,
):
    history = [{"role": "user", "content": "Solve"}]
    if previous:
        history += [{"role": "assistant", "content": previous}, {"role": "user", "content": "continue"}]

    async def app(_scope, receive, send):
        await receive()
        context = current_capture_context()
        await resolve_parent(history)
        handler = VLLMWorkerCaptureHandler()
        coords = _staged_coords(
            capture_key=key,
            model_call_id=cid,
            parent_call_id=context.capture_admission.parent_call_id,
            prev_len=context.capture_admission.prev_len,
            delta_len=length - context.capture_admission.prev_len,
            cum_len=length,
            staging_key=f"{key}/{cid}",
        )
        if snapshot is not None:
            for field in ("digest", "extras_digest", "chain_hash", "cumulative_hash", "weight_version"):
                coords[field] = getattr(snapshot, field)
        reply = {
            "id": f"resp-{cid}",
            "model": "unit",
            "choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": reason}],
            "ng_commit_coords": coords,
        }
        handler.prepare_response(reply)
        await handler.finalize_response(reply)

        if delivery in ("json", "http_error"):
            await send({"type": "http.response.start", "status": 200 if delivery == "json" else 500, "headers": []})
            await send({"type": "http.response.body", "body": json.dumps(reply).encode()})
            return
        if delivery == "disconnect_after_terminal":
            await send(
                {"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]}
            )
            await send({"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": True})
            await send({"type": "http.response.body", "body": b""})
            return
        await send(
            {"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]}
        )
        if delivery == "error":
            await send({"type": "http.response.body", "body": b"event: error\n\n", "more_body": True})
            await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})
        elif delivery != "absent":
            await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})

    async def transport(message):
        if message["type"] == "http.response.body" and (
            delivery == "disconnect" or (delivery == "disconnect_after_terminal" and not message.get("body"))
        ):
            raise ConnectionError("disconnected")

    async def receive():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    from types import SimpleNamespace
    from unittest.mock import patch

    path = f"/ng-rollout/{key}/training-token-capture/v1/chat/completions"
    capture = _CaptureMiddleware(
        app,
        store=observed,
        model_server_name=model_server,
        lineage_store=store,
        external_staging=True,
        token_capture_enabled=True,
    )
    with patch("nemo_gym.models.model_call_capture.uuid4", return_value=SimpleNamespace(hex=cid)):
        await capture({"type": "http", "path": path, "raw_path": path.encode(), "headers": []}, receive, transport)


async def test_armed_siblings_fence_before_any_later_model_dispatch(tmp_path):
    env = FileLineageStore(tmp_path, scored_context_window=8)
    worker = FileLineageStore(tmp_path, scored_context_window=8)
    key = "rollout-a2"
    env.arm_context_cutoff(key, "policy")
    await serve(worker, key, "first", "Part 1", reason="stop", length=3)
    assert env.read_context_cutoff(key)[1] is None
    await serve(worker, key, "second", "Part 2", previous="Part 1", length=8)
    sealed = env.read_context_cutoff(key)[1]
    assert (await env.manifest(key))["attempted_call_ids"] == ["first", "second"]
    assert [item.content[0].text for item in sealed.output] == ["Part 1", "Part 2"]
    assert sealed.id == "resp-second"
    assert sealed.incomplete_details.reason == "max_output_tokens"
    with pytest.raises(CaptureAdmissionError, match="closed"):
        await serve(worker, key, "late", "Conflicting answer", previous="Part 2", length=10)
    assert env.read_context_cutoff(key)[1] == sealed
    await worker.retire([key])
    assert not env._ledger_path(key).exists()


@pytest.mark.parametrize("variant", ["short", "stop", "pending", "failed", "unarmed", "other_model", "second_root"])
async def test_no_cutoff_for_unproven_or_unaccounted_attempts(tmp_path, variant):
    store = FileLineageStore(tmp_path, scored_context_window=3)
    key = "r"
    if variant != "unarmed":
        store.arm_context_cutoff(key, "policy")
    if variant == "pending":
        await store.begin_call(key, "earlier")
    if variant == "failed":
        await store.record_failure(key, "earlier", "unresolved_parent")
    if variant == "second_root":
        await serve(store, key, "earlier", "first", reason="stop", length=2)
    await serve(
        store,
        key,
        "a",
        "answer",
        reason="stop" if variant == "stop" else "length",
        length=2 if variant == "short" else 3,
        model_server="other" if variant == "other_model" else "policy",
    )
    assert store.read_context_cutoff(key)[1] is None


def test_verifier_text_excludes_tools_reasoning_and_private_scaffolding():
    assert verifier_text(
        {
            "model": "unit",
            "output": [
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "bad"}]},
                {"type": "function_call", "arguments": "bad"},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
            ],
        }
    ) == {"model": "unit", "messages": [["answer"]]}


@pytest.mark.parametrize(
    ("answer", "reward", "mask"), [("incorrect", 0, False), ("correct", 1, False), ("?", 0, True)]
)
async def test_actual_environment_grades_only_frozen_answer_and_preserves_native_verdict(
    tmp_path, answer, reward, mask
):
    key = _request().episode_id.capture_key
    worker = FileLineageStore(tmp_path, scored_context_window=3)

    class Client(_Client):
        async def post(self, server_name, url_path, **kwargs):
            if url_path.endswith("/v1/responses"):
                await serve(worker, key, "terminal", answer)
                # Native harness's eventual payload deliberately disagrees with the sealed prefix.
                self.responses[0] = _Response(
                    {
                        **_agent_response().model_dump(mode="json"),
                        "id": "later-native-response",
                    }
                )
            if url_path == "/verify":
                body = kwargs["json"]
                assert body["response"]["id"] == "resp-terminal"
                assert "ng_agent_observations" not in body and "ng_trajectory" not in body
                text = body["response"]["output"][0]["content"][0]["text"]
                assert text == answer
                self.responses[0] = _Response(
                    {
                        **body,
                        "reward": float(text == "correct"),
                        "mask_sample": text == "?",
                        "grading_status": "unknown" if text == "?" else "graded",
                        "instance_config": {"mask_sample": text == "?"},
                    }
                )
            return await super().post(server_name, url_path, **kwargs)

    server, client = _environment_server(token_capture=True, client_type=Client)
    server._cutoff_store = FileLineageStore(tmp_path, scored_context_window=3)
    server._cutoff_model_server = "policy"
    reply = await server.run_request(_request())
    assert reply.failure is None, reply.failure
    result = reply.result
    assert result.reward == reward and result.mask_sample is mask
    assert result.instance_config["mask_sample"] is mask
    assert result.terminal_response_id == result.response.id == "resp-terminal"
    assert "context_cutoff" not in result.model_dump(mode="json")
    assert (await worker.manifest(key))["attempted_call_ids"] == ["terminal"]
    assert [path for _, path, _ in client.calls].count("/verify") == 1
    assert client.calls[-1][1] == "/close_session"


async def test_sealed_prefix_survives_a_hung_or_failed_agent_and_wins_before_next_turn(tmp_path, monkeypatch):
    import asyncio

    from environment_servers.single_agent_turn.app import SingleAgentTurnEnvironmentServer

    store = FileLineageStore(tmp_path, scored_context_window=3)
    server, _ = _environment_server(token_capture=True)
    server._cutoff_model_server = "policy"
    stopped = asyncio.Event()

    async def stuck(self, request, handles):
        try:
            await serve(store, request.episode_id.capture_key, "c", "answer")
            await asyncio.Future()
        finally:
            stopped.set()

    monkeypatch.setattr(SingleAgentTurnEnvironmentServer, "_invoke_agent", stuck)
    response = await asyncio.wait_for(server._invoke_until_context_cutoff(_request(), None, store), 7)
    assert stopped.is_set() and response.id == "resp-c"
    assert store._ledger_path(_request().episode_id.capture_key).stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("resource_kind", ["math_with_judge", "stem_judge", "other"])
def test_only_configured_math_training_resources_can_arm_their_episode(tmp_path, resource_kind):
    from environment_servers.single_agent_turn.app import SingleAgentTurnEnvironmentServer

    server, client = _environment_server(token_capture=True)
    scope = client.global_config_dict
    scope["token_id_capture"] = {
        "enabled": True,
        "external_staging": True,
        "lineage_store_kwargs": {"root": str(tmp_path)},
    }
    scope["training_context_cutoff_window"] = 131072
    scope["resources"]["resources_servers"] = {resource_kind: {"entrypoint": "app.py"}}
    scope["agent"]["responses_api_agents"]["test"]["model_server"] = {"name": "policy"}
    actual = SingleAgentTurnEnvironmentServer(config=server.config, server_client=client)
    assert (actual._cutoff_store is not None) == (resource_kind != "other")


async def test_stem_grades_the_committed_full_cap_and_the_training_receipt_rebuilds(tmp_path, stem_config):
    from nemo_gym.models.token_capture.staging import RolloutManifest, RolloutReceipt, verify_and_linearize
    from resources_servers.stem_judge import app as stem
    from tests.unit_tests.models.test_token_capture_staging_rebuild import _snapshot

    store = FileLineageStore(tmp_path, scored_context_window=3)
    store.arm_context_cutoff("r", "policy")
    staged = _snapshot("cut", token_ids=[4, 5, 6], masks=[0.0, 1.0, 1.0], logprobs=[0.0, -0.2, -0.1], rollout_id="r")
    await serve(store, "r", "cut", r"\boxed{2}", snapshot=staged)
    _, response = store.read_context_cutoff("r")
    preset = yaml.safe_load((Path(stem.__file__).parent / "configs/question_bank.yaml").read_text())
    judge = stem_test._server(stem_config.model_copy(update=preset["stem_judge"]["resources_servers"]["stem_judge"]))
    grade = await judge.verify(stem_test._request(response))
    assert (
        grade.grading_status == "truncated"
        and grade.reward == 0
        and grade.evaluation_completed
        and not grade.mask_sample
    )
    judge.server_client.post.assert_not_awaited()
    live = RolloutManifest.model_validate(await store.manifest("r"))
    receipt = RolloutReceipt(
        capture_key="r",
        terminal_model_call_id="cut",
        terminal_selection="declared",
        manifest=live.records,
        attempted_call_ids=live.attempted_call_ids,
    )
    selected = verify_and_linearize(receipt, [staged])
    assert list(selected.token_ids) == [4, 5, 6] and list(selected.token_mask) == [0.0, 1.0, 1.0]


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize(
    "delivery", ["ok", "json", "http_error", "absent", "error", "disconnect", "disconnect_after_terminal"]
)
async def test_cutoff_uses_the_actual_terminal_http_send(tmp_path, delivery, observed):
    store = FileLineageStore(tmp_path, scored_context_window=3)
    store.arm_context_cutoff("r", "policy")
    preview = CaptureStore(tmp_path / "eval") if observed else None
    with pytest.raises(ConnectionError) if delivery.startswith("disconnect") else nullcontext():
        await serve(store, "r", "cut", "answer", delivery=delivery, observed=preview)
    assert (store.read_context_cutoff("r")[1] is not None) == (delivery in ("ok", "json", "disconnect_after_terminal"))
    with pytest.raises(CaptureAdmissionError):
        await serve(store, "r", "later", "changing the answer")


async def test_unconfirmed_fenced_attempt_cannot_use_harness_fallback_answer(tmp_path):
    store = FileLineageStore(tmp_path, scored_context_window=3)
    key = _request().episode_id.capture_key

    class Client(_Client):
        async def post(self, server_name, url_path, **kwargs):
            if url_path.endswith("/v1/responses"):
                await serve(store, key, "undelivered", "answer", delivery="error")
            if url_path == "/v1/agent_sessions/close":
                # Failure unwind has no verifier request.
                self.responses.pop(1)
            return await super().post(server_name, url_path, **kwargs)

    env, client = _environment_server(token_capture=True, client_type=Client)
    env._cutoff_store, env._cutoff_model_server = store, "policy"
    result = await env.run_request(_request())
    assert result.result is None and result.failure.terminal is False
    assert "no verified delivery" in result.failure.failure_reason
    assert not any(path == "/verify" for _, path, _ in client.calls)
    assert [path for _, path, _ in client.calls][-2:] == ["/v1/agent_sessions/close", "/close_session"]


async def test_restore_cannot_verify_an_older_answer_after_unacknowledged_fence(tmp_path, monkeypatch):
    from environment_servers.single_agent_turn.app import SessionHandles, SingleAgentTurnEnvironmentServer

    store = FileLineageStore(tmp_path, scored_context_window=3)
    request = _request()
    key = request.episode_id.capture_key
    store.arm_context_cutoff(key, "policy")
    await serve(store, key, "cut", "undelivered", delivery="absent")
    env, client = _environment_server(token_capture=True)
    env._cutoff_store, env._cutoff_model_server = store, "policy"
    continuation = {
        "next": "verify",
        "handles": SessionHandles.new().model_dump(),
        "response": _agent_response().model_dump(mode="json"),
    }
    client.responses = [_Response({"resources_session_id": "resources-session"})]
    monkeypatch.setattr(
        SingleAgentTurnEnvironmentServer, "checkpoint_continuation", lambda self, request: continuation
    )
    episode = await env.run_request(request)
    assert episode.result is None and "cutoff is unavailable" in episode.failure.failure_reason
    assert [path for _, path, _ in client.calls] == ["/close_session"]
