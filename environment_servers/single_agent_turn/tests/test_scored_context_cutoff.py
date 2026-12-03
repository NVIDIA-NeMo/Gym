# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A worker acknowledgement, not a harness claim, authorizes the prefix score."""

import pytest

from nemo_gym.models import VLLMWorkerCaptureHandler
from nemo_gym.models.model_call_capture import _cutoff_delivery_sender
from nemo_gym.models.token_capture import (
    CaptureAdmissionError,
    CaptureContext,
    FileLineageStore,
    reset_token_sink,
    resolve_parent,
    set_token_sink,
)
from nemo_gym.models.token_capture.records import ModelRef
from nemo_gym.models.token_capture.scored_cutoff import delivered_output
from tests.helpers.single_agent_turn import _agent_response, _Client, _environment_server, _request, _Response
from tests.unit_tests.models.test_external_capture_handlers import _staged_coords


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
):
    history = [{"role": "user", "content": "Solve"}]
    if previous:
        history += [{"role": "assistant", "content": previous}, {"role": "user", "content": "continue"}]
    context = CaptureContext(
        capture_key=key,
        model_call_id=cid,
        token_sink=None,
        lineage_store=store,
        external_staging=True,
        model_ref=ModelRef(name=model_server),
    )
    reset = set_token_sink(context)
    try:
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

        async def transport(message):
            if delivery == "disconnect" and message["type"] == "http.response.body":
                raise ConnectionError("disconnected")

        send = _cutoff_delivery_sender(context, "chat", transport)
        await send(
            {"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]}
        )
        if delivery == "error":
            await send({"type": "http.response.body", "body": b"event: error\n\ndata: [DONE]\n\n"})
        elif delivery != "absent":
            await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})
    finally:
        reset_token_sink(reset)


async def test_armed_siblings_fence_before_any_later_model_dispatch(tmp_path):
    env = FileLineageStore(tmp_path, scored_context_window=8)
    worker = FileLineageStore(tmp_path, scored_context_window=8)
    key = "rollout-a2"
    env.arm_context_cutoff(key, "policy")
    await serve(worker, key, "first", "Part 1", reason="stop", length=3)
    assert env.sealed_context_cutoff(key) is None
    await serve(worker, key, "second", "Part 2", previous="Part 1", length=8)
    sealed = env.sealed_context_cutoff(key)
    assert (await env.manifest(key))["attempted_call_ids"] == ["first", "second"]
    assert [item.content[0].text for item in sealed.response.output] == ["Part 1", "Part 2"]
    assert sealed.response.id == "resp-second"
    assert sealed.response.incomplete_details.reason == "max_output_tokens"
    with pytest.raises(CaptureAdmissionError, match="closed"):
        await serve(worker, key, "late", "Conflicting answer", previous="Part 2", length=10)
    assert env.sealed_context_cutoff(key) == sealed
    await worker.retire([key])
    assert not env.cutoff_signal_path(key).exists()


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
    assert store.sealed_context_cutoff(key) is None


def test_verifier_text_excludes_tools_reasoning_and_private_scaffolding():
    assert delivered_output(
        {
            "model": "unit",
            "output": [
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "bad"}]},
                {"type": "function_call", "arguments": "bad"},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
            ],
        }
    ).messages == [["answer"]]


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
    response, seal = await asyncio.wait_for(server._invoke_until_context_cutoff(_request(), None, store), 7)
    assert stopped.is_set() and response.id == seal.response.id == "resp-c"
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


async def test_pinned_stem_resource_grades_true_full_cap_as_truncated_even_with_correct_box(tmp_path):
    from pathlib import Path
    from unittest.mock import AsyncMock, MagicMock

    import yaml

    from nemo_gym.client import ServerClient
    from resources_servers.stem_judge import app as stem

    root = Path(stem.__file__).parent
    base = yaml.safe_load((root / "configs/stem_judge.yaml").read_text())["stem_judge"]["resources_servers"][
        "stem_judge"
    ]
    preset = yaml.safe_load((root / "configs/question_bank.yaml").read_text())["stem_judge"]["resources_servers"][
        "stem_judge"
    ]
    config = {**base, **preset, "host": "localhost", "port": 12345}
    for field in ("answer_prompt_template_fpath", "rubric_prompt_template_fpath"):
        config[field] = str(root / config[field])
    client = MagicMock(spec=ServerClient)
    client.post = AsyncMock()
    resource = stem.StemJudgeResourcesServer(config=stem.StemJudgeConfig.model_validate(config), server_client=client)
    from nemo_gym.models.token_capture.staging import RolloutManifest, RolloutReceipt, verify_and_linearize
    from tests.unit_tests.models.test_token_capture_staging_rebuild import _snapshot

    store = FileLineageStore(tmp_path, scored_context_window=3)
    request = _request()
    request.task.task_input.task_data["expected_answer"] = "2"
    key = request.episode_id.capture_key
    staged = _snapshot("cut", token_ids=[4, 5, 6], masks=[0.0, 1.0, 1.0], logprobs=[0.0, -0.2, -0.1], rollout_id=key)

    class Client(_Client):
        async def post(self, server_name, url_path, **kwargs):
            if url_path.endswith("/v1/responses"):
                await serve(store, key, "cut", r"\boxed{2}", snapshot=staged)
                # The native fixture returns a different ordinary agent result after the seal.
            if url_path == "/verify":
                verdict = await resource.verify(stem.StemJudgeVerifyRequest.model_validate(kwargs["json"]))
                self.responses[0] = _Response(verdict.model_dump(mode="json"))
            return await super().post(server_name, url_path, **kwargs)

    env, _ = _environment_server(token_capture=True, client_type=Client)
    env._cutoff_store, env._cutoff_model_server = store, "policy"
    episode = await env.run_request(request)
    assert episode.failure is None, episode.failure
    verdict = episode.result
    assert verdict.grading_status == "truncated"
    assert verdict.reward == 0 and verdict.evaluation_completed and verdict.mask_sample is False
    assert verdict.response.id == verdict.terminal_response_id == "resp-cut"

    live = RolloutManifest.model_validate(await store.manifest(key))
    physical = RolloutReceipt(
        capture_key=key,
        terminal_model_call_id="cut",
        terminal_selection="declared",
        manifest=live.records,
        attempted_call_ids=live.attempted_call_ids,
    )
    assert "context_cutoff" not in verdict.model_dump(mode="json")
    selected = verify_and_linearize(physical, [staged])
    assert list(selected.token_ids) == [4, 5, 6]
    assert list(selected.token_mask) == [0.0, 1.0, 1.0]
    client.post.assert_not_awaited()


@pytest.mark.parametrize("delivery", ["absent", "error", "disconnect"])
async def test_failed_or_unconfirmed_terminal_http_send_never_becomes_a_score(tmp_path, delivery):
    store = FileLineageStore(tmp_path, scored_context_window=3)
    store.arm_context_cutoff("r", "policy")
    if delivery == "disconnect":
        with pytest.raises(ConnectionError):
            await serve(store, "r", "cut", "answer", delivery=delivery)
    else:
        await serve(store, "r", "cut", "answer", delivery=delivery)
    assert store.sealed_context_cutoff("r") is None
    assert not store.cutoff_signal_path("r").exists()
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
