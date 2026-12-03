# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import shlex
from copy import deepcopy

import pytest

from nemo_gym.models import VLLMWorkerCaptureHandler
from nemo_gym.models.token_capture import (
    CaptureContext,
    FileLineageStore,
    InMemoryLineageStore,
    register_call_intent,
    reset_token_sink,
    resolve_parent,
    set_token_sink,
)
from nemo_gym.models.token_capture.staging import (
    RolloutManifest,
    RolloutReceipt,
    RolloutTokenCapture,
    StagedCallBaseSnapshot,
    StageResult,
    verify_and_linearize,
)
from responses_api_agents.hermes_agent.tests.test_sandbox_runner import _completion, _ModelServer, _payload, _run
from responses_api_agents.hermes_agent.tests.test_tool_name_replay import (
    _export_response,
    _run_vanilla,
)


async def _rebuild_captured_calls(requests, responses, ledger):
    """Exercise the capture and consumer contracts using reversible synthetic byte IDs."""

    class Stage:
        def __init__(self):
            self.rows = {}

        def stage(self, record):
            key = f"{record.capture_key}/{record.model_call_id}"
            self.rows[key] = record.model_copy(deep=True)
            return StageResult(ok=True, staging_key=key)

    def encode(value):
        return list(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())

    stage = Stage()
    worker = RolloutTokenCapture(sink=stage, weight_version_fn=lambda: 1)
    handler = VLLMWorkerCaptureHandler()
    expected = {}
    for index, (request, response) in enumerate(zip(requests, responses, strict=True)):
        call_id = f"call-{index}"
        context = CaptureContext(
            capture_key="duplicate-replay",
            model_call_id=call_id,
            token_sink=None,
            lineage_store=ledger,
            external_staging=True,
            parent_resolution_mode="source_history",
        )
        token = set_token_sink(context)
        try:
            await resolve_parent(request["messages"])
            await register_call_intent()
            admission = context.capture_admission
            assert admission.mode == "text" and admission.parent_call_id is None
            assert admission.root_reason == ("first_call" if index == 0 else "no_prefix_match")
            handler.prepare_request(deepcopy(request))
            prompt = encode(request["messages"])
            sample = {
                key: value
                for key, value in response["choices"][0]["message"].items()
                if key not in {"prompt_token_ids", "generation_token_ids", "generation_log_probs"}
            }
            generated = encode(sample)
            active = worker.begin_call(context.capture_admission)
            coordinates = worker.complete_call(
                active,
                prompt_token_ids=prompt,
                generated_token_ids=generated,
                generated_logprobs=[-0.1] * len(generated),
            )
            served = deepcopy(response)
            served["ng_commit_coords"] = coordinates.model_dump(mode="json")
            handler.prepare_response(served)
            await handler.finalize_response(served)
            assert context.committed
            expected[call_id] = (prompt, generated)
        finally:
            reset_token_sink(token)

    manifest = RolloutManifest.model_validate(await ledger.manifest("duplicate-replay"))
    assert not manifest.failures and not manifest.pending_call_ids
    assert [record.response_id for record in manifest.records] == ["sample-duplicate", "sample-final"]
    snapshots = [
        StagedCallBaseSnapshot.model_validate(stage.rows[record.staging_key].model_dump(exclude={"extras"}))
        for record in manifest.records
    ]
    # A forest consumer selects both complete calls, with each genuinely changed prompt as its own root.
    rows = [
        verify_and_linearize(
            RolloutReceipt(
                capture_key="duplicate-replay",
                terminal_model_call_id=record.model_call_id,
                manifest=manifest.records,
                terminal_selection="declared",
            ),
            snapshots,
        )
        for record in manifest.records
    ]
    for row in rows:
        assert len(row.model_call_ids) == 1
        prompt, generated = expected[row.model_call_ids[0]]
        assert row.token_ids == prompt + generated
        assert row.token_mask == [0.0] * len(prompt) + [1.0] * len(generated)
    return [json.loads(bytes(row.token_ids[row.prompt_len :])) for row in rows]


@pytest.mark.parametrize("reserialized", [False, True])
@pytest.mark.parametrize("provider_ids", [False, True])
def test_identical_calls_collapse_exactly_as_pinned_hermes(tmp_path, reserialized, provider_ids):
    marker = tmp_path / "executions.txt"
    arguments = {"command": f"printf x >> {shlex.quote(str(marker))}", "timeout": 10}
    source_ids = ("chatcmpl-tool-a", "chatcmpl-tool-b") if provider_ids else ("call-first", "call-second")
    calls = [
        {"id": call_id, "type": "function", "function": {"name": "terminal", "arguments": json.dumps(arguments)}}
        for call_id in source_ids
    ]
    if reserialized:
        calls[1]["function"]["arguments"] = json.dumps(dict(reversed(list(arguments.items()))), separators=(",", ":"))
    first = _completion(
        {
            "content": None,
            "tool_calls": calls,
            "prompt_token_ids": [21],
            "generation_token_ids": [22, 23],
            "generation_log_probs": [-0.1, -0.2],
        }
    ) | {"id": "sample-duplicate"}
    final = _completion({"content": "done"}) | {"id": "sample-final"}
    histories = []
    for run in (_run_vanilla, _run):
        with _ModelServer([first, final]) as model:
            output = run(_payload(model.base_url, max_turns=3), tmp_path)
        assert marker.read_text() == "x"
        marker.unlink()
        assert output["result"]["completed"]
        assert len(model.requests) == 2
        assert all(
            request["metadata"]["ng_capture_parent_resolution"] == "source_history" for request in model.requests
        )
        histories.append([request["messages"] for request in model.requests])
    assert histories[0] == histories[1]
    assistant = next(message for message in histories[1][1] if message.get("tool_calls"))
    assert len(assistant["tool_calls"]) == 1
    retained_id = assistant["tool_calls"][0]["id"]
    if provider_ids:
        assert retained_id != source_ids[0]
    else:
        assert retained_id == source_ids[0]
    results = [message for message in histories[1][1] if message.get("role") == "tool"]
    assert [message["tool_call_id"] for message in results] == [retained_id]
    saved = next(message for message in output["result"]["messages"] if message.get("tool_calls"))
    assert len(saved["tool_calls"]) == 1
    assert not any(key in saved for key in ("generation_token_ids", "generation_log_probs"))
    response = _export_response(output["result"])
    assert len([item for item in response.output if item.type == "function_call"]) == 1
    assert len([item for item in response.output if item.type == "function_call_output"]) == 1
    assert response.id == "sample-final"
    for ledger in (InMemoryLineageStore(), FileLineageStore(tmp_path / "ledger")):
        samples = asyncio.run(_rebuild_captured_calls(model.requests, [first, final], ledger))
        assert samples[0]["tool_calls"] == calls
        assert len(samples[0]["tool_calls"]) == 2
        assert samples[1] == {"role": "assistant", "content": "done"}
