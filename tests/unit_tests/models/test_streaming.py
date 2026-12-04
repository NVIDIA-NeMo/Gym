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
"""Tests for the streaming support that the three dialects of a model server share."""

import pytest

from nemo_gym.core.responses_api_types import SSE_KEEPALIVE
from nemo_gym.models.anthropic_converter import ANTHROPIC_PING_SSE
from nemo_gym.models.responses_streaming import synthesize_responses_keepalive_sse
from nemo_gym.models.streaming import is_keepalive_chunk


RESPONSES_CREATED_EVENT, RESPONSES_IN_PROGRESS_EVENT = (
    event.encode() for event in synthesize_responses_keepalive_sse("resp_r", include_created=True)
)
MESSAGES_PING_EVENT = ANTHROPIC_PING_SSE.encode()
# Every keepalive event that a model server sends, by the dialect of its stream.
KEEPALIVE_EVENTS = {
    "chat comment": SSE_KEEPALIVE,
    "responses created": RESPONSES_CREATED_EVENT,
    "responses in_progress": RESPONSES_IN_PROGRESS_EVENT,
    "messages ping": MESSAGES_PING_EVENT,
}
# The first event of an answer, by the dialect of its stream.
CHAT_ANSWER_EVENT = b'data: {"answer":"done"}\n\n'
RESPONSE_COMPLETED_EVENT = (
    b'event: response.completed\ndata: {"type": "response.completed", "response": {"id": "resp_r"}}\n\n'
)
MESSAGE_START_EVENT = b'event: message_start\ndata: {"type": "message_start"}\n\n'


@pytest.mark.parametrize("chunk", KEEPALIVE_EVENTS.values(), ids=KEEPALIVE_EVENTS)
def test_one_keepalive_event_of_each_dialect_is_a_keepalive_chunk(chunk: bytes) -> None:
    assert is_keepalive_chunk(chunk)


@pytest.mark.parametrize(
    "chunk",
    [
        pytest.param(b"", id="empty"),
        pytest.param(CHAT_ANSWER_EVENT, id="chat answer"),
        pytest.param(b"data: [DONE]\n\n", id="chat done"),
        pytest.param(RESPONSE_COMPLETED_EVENT, id="responses completed"),
        pytest.param(MESSAGE_START_EVENT, id="messages message_start"),
        # A chunk that carries an event of the answer after a keepalive event is part of the answer.
        pytest.param(SSE_KEEPALIVE + CHAT_ANSWER_EVENT, id="chat comment and answer"),
        pytest.param(RESPONSES_IN_PROGRESS_EVENT + RESPONSE_COMPLETED_EVENT, id="responses event and completed"),
        pytest.param(MESSAGES_PING_EVENT + MESSAGE_START_EVENT, id="messages ping and message_start"),
        # Two keepalive events in one chunk are not one keepalive event.
        pytest.param(SSE_KEEPALIVE + SSE_KEEPALIVE, id="two chat comments"),
        pytest.param(RESPONSES_CREATED_EVENT + RESPONSES_IN_PROGRESS_EVENT, id="responses created and in_progress"),
        pytest.param(MESSAGES_PING_EVENT + MESSAGES_PING_EVENT, id="two messages pings"),
        # A keepalive event in another encoding than the one a model server writes is not recognized.
        pytest.param(b'event: ping\ndata: {"type":"ping"}\n\n', id="messages ping with compact data"),
    ],
)
def test_a_chunk_that_is_not_one_keepalive_event_is_no_keepalive_chunk(chunk: bytes) -> None:
    assert not is_keepalive_chunk(chunk)
