# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nemo_gym.agents.utils.terminal_response import captured_terminal_response_id
from nemo_gym.config.config_types import ModelServerRef
from nemo_gym.models.token_capture.control_routes import install_rollout_control_routes
from nemo_gym.models.token_capture.external_capture import VLLMWorkerCaptureHandler
from nemo_gym.models.token_capture.lineage import FileLineageStore
from nemo_gym.models.token_capture.records import ModelRef
from nemo_gym.models.token_capture.replay import replay_context
from nemo_gym.models.token_capture.sink import CaptureContext, reset_token_sink, set_token_sink
from nemo_gym.models.token_capture.staging.records import CaptureAdmission, CommitCoords


POLICY = ModelServerRef(type="responses_api_models", name="policy")


class Response:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status

    async def json(self):
        return self.payload


def client(payload, monkeypatch):
    monkeypatch.setenv("NEMO_GYM_TOKEN_CAPTURE_CONTROL_TOKEN", "test-control")
    return SimpleNamespace(
        global_config_dict={
            "token_id_capture": {"enabled": True, "external_staging": True, "rebuild_response": False}
        },
        request=AsyncMock(return_value=Response(payload)),
    )


async def commit(
    ledger,
    *,
    mode,
    kind,
    output_items=None,
    capture_key="rollout-1",
    call_id="c1",
    response_id="served-root",
    session_id="root",
    assistant_id="saved-assistant",
):
    context = CaptureContext(
        capture_key=capture_key,
        model_call_id=call_id,
        token_sink=None,
        lineage_store=ledger,
        external_staging=True,
        request_items=[{"role": "user", "content": "go"}],
        capture_admission=CaptureAdmission(capture_key=capture_key, model_call_id=call_id, mode="text"),
    )
    context.parent_resolution_mode = mode
    context.client_session_id = session_id
    context.client_assistant_message_id = assistant_id if kind == "assistant" else None
    context.model_ref = ModelRef(name="policy")
    if mode == "source_history":
        context.capture_admission = context.capture_admission.model_copy(
            update={"request_replay": replay_context(context.request_items)}
        )
    coords = CommitCoords(
        capture_key=capture_key,
        model_call_id=call_id,
        prev_len=0,
        weight_version=7,
        delta_len=3,
        cum_len=3,
        digest="0" * 64,
        extras_digest="1" * 64,
        staging_key=f"{capture_key}/{call_id}",
        chain_hash="2" * 64,
        cumulative_hash="3" * 64,
    )
    payload = {"id": response_id, "ng_commit_coords": coords.model_dump(mode="json")}
    if kind == "assistant":
        payload.update(
            object="chat.completion",
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "42"},
                }
            ],
        )
    else:
        payload.update(
            object="response",
            status="completed",
            output=output_items
            if output_items is not None
            else [
                {
                    "id": "provider-message",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "42", "annotations": []}],
                }
            ],
        )
    handler = VLLMWorkerCaptureHandler()
    token = set_token_sink(context)
    try:
        handler.prepare_response(payload)
        await handler.finalize_response(payload)
    finally:
        reset_token_sink(token)
    assert context.committed
    return await ledger.manifest(capture_key)


@pytest.mark.parametrize("mode", ["fingerprint", "source_history"])
@pytest.mark.parametrize("kind", ["assistant", "output"])
async def test_real_commit_and_authenticated_manifest_without_observability(tmp_path, monkeypatch, mode, kind):
    ledger = FileLineageStore(tmp_path)
    original = await commit(ledger, mode=mode, kind=kind)
    # Re-open the process-shared ledger; the join cannot rely on one worker's memory.
    ledger = FileLineageStore(tmp_path)
    app = FastAPI()
    install_rollout_control_routes(app, ledger, auth_token="test-control")
    server_client = client(original, monkeypatch)
    with TestClient(app) as http:

        async def request(**kwargs):
            response = http.get(kwargs["url_path"], headers=kwargs["headers"])
            return Response(response.json(), response.status_code)

        server_client.request = AsyncMock(side_effect=request)
        identity = await captured_terminal_response_id(
            server_client=server_client,
            capture_key="rollout-1",
            model_ref=POLICY,
            invocation_id="root",
            native_message_id="saved-assistant" if kind == "assistant" else "provider-message",
            message_kind=kind,
        )
    assert identity == "served-root"
    assert "observability_enabled" not in server_client.global_config_dict
    assert "model_call_capture_dir" not in server_client.global_config_dict
    assert await ledger.manifest("rollout-1") == original
    assert (
        original["records"][0]["output_items"] is None
        if mode == "fingerprint"
        else original["records"][0]["output_items"]
    )


@pytest.mark.parametrize("case", ["child", "helper", "retry"])
async def test_later_call_does_not_replace_the_exact_root(tmp_path, monkeypatch, case):
    payload = await commit(FileLineageStore(tmp_path), mode="fingerprint", kind="assistant")
    other = deepcopy(payload["records"][0])
    other.update(model_call_id="later", response_id="served-later", admitted_at=999999.0)
    if case == "child":
        other["client_session_id"] = "root.child"
    else:
        other["client_assistant_message_id"] = "different-message"
    payload["records"].append(other)
    assert (
        await captured_terminal_response_id(
            server_client=client(payload, monkeypatch),
            capture_key="rollout-1",
            model_ref=POLICY,
            invocation_id="root",
            native_message_id="saved-assistant",
            message_kind="assistant",
        )
        == "served-root"
    )


@pytest.mark.parametrize(
    "damage",
    [
        "pending",
        "failure",
        "duplicate",
        "wrong_owner",
        "wrong_model",
        "wrong_session",
        "missing_label",
        "foreign_source",
        "failed",
        "duplicate_response",
    ],
)
async def test_incomplete_ambiguous_or_foreign_manifest_abstains(tmp_path, monkeypatch, damage):
    payload = await commit(FileLineageStore(tmp_path), mode="fingerprint", kind="assistant")
    record = payload["records"][0]
    if damage == "pending":
        payload["attempted_call_ids"].append("pending")
        payload["pending_call_ids"].append("pending")
    elif damage == "failure":
        payload["failures"] = [{"model_call_id": "failed", "reason": "incomplete"}]
    elif damage == "duplicate":
        other = deepcopy(record)
        other.update(model_call_id="duplicate", response_id="other")
        payload["records"].append(other)
    elif damage == "wrong_owner":
        payload["capture_key"] = "other"
    elif damage == "wrong_model":
        record["model_ref"]["name"] = "other"
    elif damage == "wrong_session":
        record["client_session_id"] = "other"
    elif damage == "missing_label":
        record.pop("client_assistant_message_id")
    elif damage == "foreign_source":
        record["source_capture_key"] = "older-attempt"
    elif damage == "failed":
        record["response_status"] = "failed"
    elif damage == "duplicate_response":
        other = deepcopy(record)
        other.update(model_call_id="other", client_session_id="child")
        payload["records"].append(other)
    assert (
        await captured_terminal_response_id(
            server_client=client(payload, monkeypatch),
            capture_key="rollout-1",
            model_ref=POLICY,
            invocation_id="root",
            native_message_id="saved-assistant",
            message_kind="assistant",
        )
        is None
    )
