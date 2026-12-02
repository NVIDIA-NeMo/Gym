# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reading only how each call's conversation opens (``CaptureStore.iter_openings``), in either capture format."""

import base64
import hashlib
from pathlib import Path
from typing import Any

import orjson
import pytest

from nemo_gym.models.capture_format import CAPTURE_FORMAT_KEY, OPENING_FIELDS
from nemo_gym.models.model_call_capture import CaptureStore


_POLICY = {"type": "responses_api_models", "name": "policy_model"}


def _image(seed: int, size: int = 6000) -> str:
    payload = hashlib.sha256(str(seed).encode()).digest() * (size // 32)
    return "data:image/png;base64," + base64.b64encode(payload).decode()


def _opening_message() -> dict:
    return {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Solve the task on screen."},
            {"type": "input_image", "image_url": _image(0)},
        ],
    }


def _step(index: int) -> dict:
    return {
        "type": "function_call_output",
        "call_id": f"call_{index}",
        "output": [
            {"type": "input_text", "text": f"tool output {index} " + "x" * 300},
            {"type": "input_image", "image_url": _image(1000 + index)},
        ],
    }


def _record_session(store: CaptureStore, rollout_id: str = "0-0", calls: int = 5) -> None:
    """A Responses agent conversation that opens with a screenshot, interleaved with a user simulator's Chat
    conversation, a call with no history and one whose request was not JSON.

    In the delta format the agent's later calls inherit its instructions and extend its history.
    """
    agent: list[Any] = [_opening_message()]
    simulator: list[Any] = [{"role": "system", "content": "You play the customer. " * 20}]
    instructions = "You are a computer-use agent. " * 20
    for index in range(calls):
        agent = agent + [_step(index)]
        store.record(
            rollout_id,
            {
                "model_call_id": f"agent-{index}",
                "model_ref": _POLICY,
                "request": {"model": "policy", "instructions": instructions, "input": agent},
            },
        )
        simulator = simulator + [{"role": "user", "content": f"reply {index}"}]
        store.record(
            rollout_id,
            {"model_call_id": f"simulator-{index}", "request": {"model": "simulator", "messages": simulator}},
        )
    store.record(rollout_id, {"model_call_id": "empty", "request": {"instructions": "Be terse. " * 40, "input": []}})
    store.record(rollout_id, {"model_call_id": "raw", "request": None, "request_raw": "not json"})


def _expected_opening(request: Any) -> dict | None:
    if not isinstance(request, dict):
        return None
    return {
        name: value[:1] if isinstance(value, list) else value
        for name, value in request.items()
        if name in OPENING_FIELDS
    }


@pytest.mark.parametrize("capture_format", ["full", "delta"])
def test_each_opening_is_the_rebuilt_requests_opening(tmp_path: Path, capture_format: str) -> None:
    store = CaptureStore(tmp_path, capture_format=capture_format)
    _record_session(store)

    rebuilt = [
        (index, exchange["model_call_id"], exchange["request"]) for index, exchange in store.iter_available("0-0")
    ]
    openings = list(store.iter_openings("0-0"))

    assert [(index, exchange["model_call_id"]) for index, exchange in openings] == [
        (index, model_call_id) for index, model_call_id, _ in rebuilt
    ]
    for (_, exchange), (_, _, request) in zip(openings, rebuilt, strict=True):
        assert exchange["request"] == _expected_opening(request)
        assert "request_raw" not in exchange
    # The agent's opening carries its screenshot, read back from its blob in the delta format.
    assert openings[0][1]["request"]["input"] == [_opening_message()]


@pytest.mark.parametrize("capture_format", ["full", "delta"])
def test_calls_of_one_conversation_share_their_opening(tmp_path: Path, capture_format: str) -> None:
    store = CaptureStore(tmp_path, capture_format=capture_format)
    _record_session(store)

    agent = [exchange for _, exchange in store.iter_openings("0-0") if exchange["model_call_id"].startswith("agent")]

    first = agent[0]["request"]["input"][0]
    assert all(exchange["request"]["input"][0] is first for exchange in agent)


def test_only_the_blobs_an_opening_holds_are_read(tmp_path: Path) -> None:
    """Blobs later in the history are never read: with them gone, every opening still reads, the full reader not."""
    store = CaptureStore(tmp_path, capture_format="delta")
    _record_session(store)
    expected = [exchange["request"] for _, exchange in store.iter_openings("0-0")]
    opening_blob = hashlib.sha256(_image(0).encode()).hexdigest()
    later_blobs = [path for path in store.blob_dir_for("0-0").iterdir() if path.name != opening_blob]
    assert later_blobs
    for path in later_blobs:
        path.unlink()

    assert [exchange["request"] for _, exchange in store.iter_openings("0-0")] == expected
    assert any(exchange is None for _, exchange in store.iter_available("0-0"))


def _write_lines(store: CaptureStore, *lines: dict) -> None:
    store.path_for("0-0").write_bytes(b"".join(orjson.dumps(line, option=orjson.OPT_APPEND_NEWLINE) for line in lines))


_VALID = {"model_call_id": "valid", "request": {"input": [{"role": "user", "content": "task"}]}}


@pytest.mark.parametrize(
    "spec",
    [
        {"version": 2, "blobs": 42},
        {"version": 2, "blobs": [[["request", [], 0], "0" * 64]]},
        {"version": 2, "blobs": [["request", "0" * 64]]},
        {"version": 2, "base_model_call_id": "unknown", "history_key": "input", "shared_prefix": 1},
        {"version": 2, "blobs": [[["request", "input", 0, "content"], "0" * 64]]},
        {"version": 99},
    ],
    ids=["blobs_not_a_list", "list_path_step", "path_not_a_list", "unknown_base", "missing_blob", "unknown_version"],
)
def test_a_line_whose_opening_cannot_be_rebuilt_is_unreadable_alone(tmp_path: Path, spec: dict) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    damaged = {"model_call_id": "damaged", "request": {"input": [{"role": "user", "content": None}]}}
    _write_lines(store, {**damaged, CAPTURE_FORMAT_KEY: spec}, _VALID)

    assert list(store.iter_openings("0-0")) == [(0, None), (1, {**_VALID})]


def test_a_shared_prefix_longer_than_the_base_history_is_unreadable(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    spec = {"version": 2, "base_model_call_id": "valid", "history_key": "input", "shared_prefix": 2}
    extended = {"model_call_id": "next", "request": {"input": []}, CAPTURE_FORMAT_KEY: spec}
    _write_lines(store, _VALID, extended)

    assert [exchange is None for _, exchange in store.iter_openings("0-0")] == [False, True]
