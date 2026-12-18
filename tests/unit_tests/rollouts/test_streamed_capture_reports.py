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
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

import nemo_gym.rollouts.rollout_collection as collection
from nemo_gym.client.server_client import ServerClient
from nemo_gym.core.failure_transport import FailureReportRow
from nemo_gym.models.base_responses_api_model import BaseResponsesAPIModelConfig
from nemo_gym.models.model_call_capture import CaptureStore
from nemo_gym.rollouts.rollout_store import RolloutStore
from tests.unit_tests.core.test_streamed_failure_reports import (
    FINAL,
    RECOVERED,
    _keepalive_client,
    _LateChat,
    _LateResponses,
)
from tests.unit_tests.rollouts.test_rollout_collection import FakeResponse, failing_row, install_fake_server_client


@pytest.mark.parametrize("dialect", ["responses", "chat", "messages"])
@pytest.mark.parametrize("fail", [False, True])
async def test_actual_stream_capture_survives_collection_and_store(tmp_path, monkeypatch, dialect, fail):
    capture = tmp_path / "capture"
    global_config = {"observability_enabled": True, "model_call_capture_dir": str(capture)}
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: global_config)
    monkeypatch.setattr("nemo_gym.models.base_responses_api_model._CHAT_KEEPALIVE_SECONDS", 0.005)
    # The Messages route calls the server's ``responses()``, and ``stream_keepalive_s`` holds its stream open too.
    cls = _LateChat if dialect == "chat" else _LateResponses
    server = cls(
        config=BaseResponsesAPIModelConfig(
            host="0.0.0.0",
            port=8099,
            entrypoint="",
            name="",
            **({} if dialect == "chat" else {"stream_keepalive_s": 0.005}),
        ),
        server_client=MagicMock(spec=ServerClient, global_config_dict=global_config),
    )
    object.__setattr__(server, "fail", fail)
    app = server.setup_webserver()
    server.setup_exception_middleware(app)
    model_http = _keepalive_client(server, app)
    calls = []

    async def dispatch(*args, **kwargs):
        row = kwargs["json"]
        rollout_id = row.get("_ng_rollout_id", "0-0")
        suffix = "chat/completions" if dialect == "chat" else dialect
        body = {"stream": True, "input" if dialect == "responses" else "messages": [{"role": "user", "content": "hi"}]}
        if dialect == "messages":
            body["max_tokens"] = 8
        reply = model_http.post(f"/ng-rollout/{rollout_id}/v1/{suffix}", json=body)
        assert reply.status_code == 200
        calls.append(reply)
        # The agent's already-settled response is a separate operation from this model-call report.
        return FakeResponse(
            200,
            {
                "response": {"id": "settled-answer", "status": "completed", "output": []},
                "reward": 0.0,
                "evaluation_completed": True,
            },
        )

    post = AsyncMock(side_effect=dispatch)
    install_fake_server_client(monkeypatch, post)
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(failing_row(0)) + "\n")
    output = tmp_path / "rollouts.jsonl"
    config = collection.RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(output),
        disable_aggregation=True,
        disable_health_check=True,
    )
    await collection.RolloutCollectionHelper().run_from_config(config)
    store = RolloutStore.read(output)
    [saved] = store.selected("success")
    report = FailureReportRow.report(saved)
    assert RECOVERED.event_id in report.events
    assert (FINAL.event_id in report.events) is fail
    assert report.failure_id is None and not report.omitted
    assert saved["reward"] == 0.0 and saved["response"]["id"] == "settled-answer"
    assert store.pending() == []
    [model_call] = saved["ng_model_call_capture"]["calls"]
    [trajectory_call] = saved["ng_trajectory"]["model_calls"]
    # The Responses route reports a failure without an HTTP status in a stream at any time. The other routes
    # raise it before their stream opens, and its call keeps that category and selection after a keepalive event.
    selected = fail and dialect != "responses"
    assert model_call["error_category"] == (None if not fail else "exception" if selected else "upstream_error")
    for call_report in (model_call["failure_report"], trajectory_call["response_metadata"]["failure_report"]):
        assert call_report["failure_id"] == (FINAL.event_id if selected else None)
    before = store.coverage()
    await collection.RolloutCollectionHelper().run_from_config(config.model_copy(update={"resume_from_cache": True}))
    assert post.await_count == len(calls) == 1
    assert RolloutStore.read(output).coverage() == before


@pytest.mark.parametrize(
    "mutation", ["null", "malformed", "omitted", "truncated", "nonterminal", "conflict", "omitted_then_valid"]
)
def test_capture_report_negatives_preserve_episode_selection_and_saved_zero(tmp_path, mutation):
    from nemo_gym.core.failure_transport import FailureHeader, report_for_current_request
    from nemo_gym.core.typed_exceptions import NgFailureEvent
    from nemo_gym.rollouts.model_calls import merge_model_call_capture_into_record

    episode = NgFailureEvent(
        boundary="resources_server",
        failure_kind="judge_failed",
        failure_reason="saved judge error",
        operation="verify",
        operation_id="verify-operation",
    )
    selected = report_for_current_request(episode)
    valid = report_for_current_request(RECOVERED).model_dump(mode="json")
    field = FailureHeader.STREAM_FIELD
    payload = {"type": "response.completed", field: valid}
    if mutation == "null":
        payload[field] = None
    if mutation == "malformed":
        payload[field] = {"events": 4}
    if mutation == "omitted":
        payload[field] = {"omitted": True}
    if mutation == "nonterminal":
        payload["type"] = "response.in_progress"
    if mutation == "malformed_type":
        payload["type"] = []
    raw = "data: " + json.dumps(payload) + "\n\n"
    if mutation == "truncated":
        raw = raw[:-2]
    if mutation == "omitted_then_valid":
        raw = 'data: {"type":"response.completed","' + field + '":{"omitted":true}}\n\n' + raw
    if mutation == "conflict":
        altered = json.loads(json.dumps(payload))
        altered[field]["events"][RECOVERED.event_id]["failure_reason"] = "contradiction"
        raw += "data: " + json.dumps(altered) + "\n\n"
    capture = tmp_path / "capture"
    CaptureStore(capture).record(
        "0-0",
        {"model_call_id": "bounded-call", "dialect": "responses", "response_raw": raw, "response": {}, "request": {}},
    )
    row = {
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
        "reward": 0.0,
        "response": {"id": "saved"},
        **FailureReportRow.fields(selected),
    }
    result = merge_model_call_capture_into_record(row, [capture])
    report = FailureReportRow.report(result)
    assert report.omitted is True and report.failure_id == episode.event_id
    assert result["reward"] == 0.0 and result["response"] == {"id": "saved"}


@pytest.mark.parametrize(
    "raw",
    [
        'data: {"type":"response.completed","nemo_gym_failure_report":' + "[" * 1500 + "0" + "]" * 1500 + "}\n\n",
        'data: {"choices":[{"finish_reason":null}],"nemo_gym_failure_report":{}}\n\n',
    ],
)
def test_malformed_saved_stream_diagnostics_do_not_change_score_or_crash(tmp_path, raw):
    from nemo_gym.rollouts.model_calls import merge_model_call_capture_into_record

    capture = tmp_path / "capture"
    CaptureStore(capture).record(
        "0-0",
        {"model_call_id": "malformed-call", "dialect": "chat", "response_raw": raw, "response": {}, "request": {}},
    )
    row = {"_ng_task_index": 0, "_ng_rollout_index": 0, "reward": 0.0, "response": {"id": "saved"}}
    result = merge_model_call_capture_into_record(row, [capture])
    assert FailureReportRow.report(result).omitted
    assert result["reward"] == 0.0 and result["response"] == {"id": "saved"}


def test_unencodable_capture_text_is_omitted_at_the_reader_boundary():
    from nemo_gym.core.failure_transport import StreamFailureReportReader

    reader = StreamFailureReportReader()
    reader.feed_text("\ud800")
    assert reader.finish().omitted
