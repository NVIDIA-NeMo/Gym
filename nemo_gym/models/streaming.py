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
"""Streaming support shared by the three dialects of a Gym model server.

``chat_streaming`` and ``responses_streaming`` each hold the support of one dialect, and ``anthropic_converter``
writes the events of a Messages stream. This module holds what applies to a stream of any dialect: the check that
tells a keepalive event from a chunk of the answer.
"""

from nemo_gym.core.responses_api_types import SSE_KEEPALIVE
from nemo_gym.models.anthropic_converter import ANTHROPIC_PING_SSE
from nemo_gym.models.responses_streaming import is_responses_lifecycle_chunk


# The chunk of a ping event, with which ``stream_keepalive_s`` holds a Messages stream open.
# Like SSE_KEEPALIVE, it starts no answer.
_ANTHROPIC_PING = ANTHROPIC_PING_SSE.encode()


def is_keepalive_chunk(chunk: bytes) -> bool:
    """Whether ``chunk`` is exactly one keepalive event as a Gym model server writes it.

    A model server holds a stream open with these events while the backend computes. None of them carries model
    output. The function recognizes the encodings that Gym emits:

    - Chat Completions: the comment ``SSE_KEEPALIVE``, compared byte for byte.
    - Responses: one event whose first line is ``event: response.created`` or ``event: response.in_progress``
      (``is_responses_lifecycle_chunk``). Its data is not compared. A buffered Responses stream opens with
      ``response.created`` too.
    - Messages: the ``ping`` event ``ANTHROPIC_PING_SSE``, compared byte for byte.

    A chunk that carries another event as well is part of the answer. A keepalive event in any other encoding is not
    recognized. For example, the function returns ``False`` for a ``ping`` whose data line is the compact
    ``data: {"type":"ping"}``, as another server may write it.

    The checkpoint gate asks about the chunks of an event stream and publishes a call's ledger row at the first
    non-empty chunk that is no keepalive event. Model-call capture asks about every chunk and measures the time to
    first token at the first such chunk. Both therefore take a keepalive event that the function does not recognize
    for the start of the answer.
    """
    return chunk in (SSE_KEEPALIVE, _ANTHROPIC_PING) or is_responses_lifecycle_chunk(chunk)
