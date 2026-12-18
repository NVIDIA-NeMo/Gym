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
"""Reading only the key of how each call's conversation opens (``CaptureStore.iter_openings``), in either format."""

import base64
import hashlib
from pathlib import Path
from typing import Any

import orjson
import pytest

from nemo_gym.models.capture_format import CAPTURE_FORMAT_KEY, OPENING_KEY, opening_key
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


@pytest.mark.parametrize("capture_format", ["full", "delta"])
def test_each_opening_key_is_the_rebuilt_requests_key(tmp_path: Path, capture_format: str) -> None:
    """Keys read without the history or blobs equal the keys of the requests rebuilt in full, images included."""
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
        # A request that was not a JSON object (the raw call) has no opening to key.
        assert exchange["request"] == ({OPENING_KEY: opening_key(request)} if isinstance(request, dict) else None)
        assert "request_raw" not in exchange


def test_an_opening_image_gives_one_key_inline_and_as_a_blob() -> None:
    message = _opening_message()
    blobbed = {**message, "content": [message["content"][0], {"type": "input_image", "image_url": None}]}
    digest = hashlib.sha256(_image(0).encode()).hexdigest()
    stand_in = {
        **message,
        "content": [message["content"][0], {"type": "input_image", "image_url": f"sha256:{digest}"}],
    }

    assert opening_key({"input": [message]}) == opening_key({"input": [stand_in]})
    assert opening_key({"input": [message]}) != opening_key({"input": [blobbed]})
    assert opening_key({"input": [message]}) != opening_key({"input": [_step(0)]})


@pytest.mark.parametrize("capture_format", ["full", "delta"])
def test_calls_of_one_conversation_share_their_key(tmp_path: Path, capture_format: str) -> None:
    store = CaptureStore(tmp_path, capture_format=capture_format)
    _record_session(store)

    keys: dict[str, set] = {}
    for _, exchange in store.iter_openings("0-0"):
        conversation = exchange["model_call_id"].split("-")[0]
        if conversation in ("agent", "simulator"):
            keys.setdefault(conversation, set()).add(exchange["request"][OPENING_KEY])

    assert len(keys["agent"]) == len(keys["simulator"]) == 1
    assert keys["agent"] != keys["simulator"]
    # The agent's opening is its instructions, as for the comparison the key serves.
    assert keys["agent"] == {opening_key({"instructions": "You are a computer-use agent. " * 20})}


def test_no_blob_is_read(tmp_path: Path) -> None:
    """With every blob gone, every opening key still reads; the full reader cannot rebuild those lines."""
    store = CaptureStore(tmp_path, capture_format="delta")
    _record_session(store)
    expected = [exchange["request"] for _, exchange in store.iter_openings("0-0")]
    for path in store.blob_dir_for("0-0").iterdir():
        path.unlink()

    assert [exchange["request"] for _, exchange in store.iter_openings("0-0")] == expected
    assert any(exchange is None for _, exchange in store.iter_available("0-0"))


def _write_lines(store: CaptureStore, *lines: dict) -> None:
    store.path_for("0-0").write_bytes(b"".join(orjson.dumps(line, option=orjson.OPT_APPEND_NEWLINE) for line in lines))


_VALID = {"model_call_id": "valid", "request": {"input": [{"role": "user", "content": "task"}]}}
_VALID_OPENING = {**_VALID, "request": {OPENING_KEY: opening_key(_VALID["request"])}}


@pytest.mark.parametrize(
    "spec",
    [
        {"version": 2, "blobs": 42},
        {"version": 2, "blobs": [[["request", [], 0], "0" * 64]]},
        {"version": 2, "blobs": [["request", "0" * 64]]},
        {"version": 2, "blobs": [[["request", "input", 0, "content"], "not a digest"]]},
        {"version": 2, "base_model_call_id": "unknown", "history_key": "input", "shared_prefix": 1},
        {"version": 99},
    ],
    ids=["blobs_not_a_list", "list_path_step", "path_not_a_list", "bad_digest", "unknown_base", "unknown_version"],
)
def test_a_line_whose_opening_cannot_be_rebuilt_is_unreadable_alone(tmp_path: Path, spec: dict) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    damaged = {"model_call_id": "damaged", "request": {"input": [{"role": "user", "content": None}]}}
    _write_lines(store, {**damaged, CAPTURE_FORMAT_KEY: spec}, _VALID)

    assert list(store.iter_openings("0-0")) == [(0, None), (1, _VALID_OPENING)]


def test_a_shared_prefix_longer_than_the_base_history_is_unreadable(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    spec = {"version": 2, "base_model_call_id": "valid", "history_key": "input", "shared_prefix": 2}
    extended = {"model_call_id": "next", "request": {"input": []}, CAPTURE_FORMAT_KEY: spec}
    _write_lines(store, _VALID, extended)

    assert [exchange is None for _, exchange in store.iter_openings("0-0")] == [False, True]
