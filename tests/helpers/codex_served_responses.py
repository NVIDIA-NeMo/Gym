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
"""Responses SSE streams and the served response each forwarder must read from them, for both forwarders' tests."""

import json


def event(type_: str, response: dict | None = None, *, newline: bytes = b"\n") -> bytes:
    payload = {"type": type_} if response is None else {"type": type_, "response": response}
    frame = (
        b"event: " + type_.encode() + b"\n" + b"data: " + json.dumps(payload, ensure_ascii=False).encode() + b"\n\n"
    )
    return frame.replace(b"\n", newline)


CREATED = event("response.created", {"id": "resp_1", "status": "in_progress", "output": []})
ITEM = b'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message"}}\n\n'
COMPLETED = event("response.completed", {"id": "resp_1", "status": "completed", "output": [{"text": "café"}]})
OVERSIZE = 9 * 1024 * 1024

# name -> (stream, served response or None)
CASES = {
    "created_then_completed": (CREATED + ITEM + COMPLETED, {"response_id": "resp_1", "status": "completed"}),
    "terminal_only": (ITEM + COMPLETED, {"response_id": "resp_1", "status": "completed"}),
    "crlf_and_comment": (
        (b": keepalive\n\n" + CREATED + COMPLETED).replace(b"\n", b"\r\n"),
        {"response_id": "resp_1", "status": "completed"},
    ),
    "cr_incomplete": (
        event("response.incomplete", {"id": "resp_2", "status": "incomplete"}, newline=b"\r"),
        {"response_id": "resp_2", "status": "incomplete"},
    ),
    "status_from_event_type": (
        event("response.completed", {"id": "resp_1"}),
        {"response_id": "resp_1", "status": "completed"},
    ),
    "multiline_data": (
        b'data: {"type": "response.completed",\ndata: "response": {"id": "resp_1", "status": "completed"}}\n\n',
        {"response_id": "resp_1", "status": "completed"},
    ),
    "done_marker_after_terminal": (COMPLETED + b"data: [DONE]\n\n", {"response_id": "resp_1", "status": "completed"}),
    "failed": (
        event("response.failed", {"id": "resp_3", "status": "failed"}),
        {"response_id": "resp_3", "status": "failed"},
    ),
    "conflicting_ids": (CREATED + event("response.completed", {"id": "resp_9", "status": "completed"}), None),
    "no_terminal": (CREATED + ITEM, None),
    "unterminated_terminal": (CREATED + COMPLETED.rstrip(b"\n"), None),
    "two_terminals": (COMPLETED + COMPLETED, None),
    "terminal_without_id": (event("response.completed", {"status": "completed"}), None),
    "oversized_comment_first": (
        b": " + b"x" * OVERSIZE + b"\n\n" + COMPLETED,
        {"response_id": "resp_1", "status": "completed"},
    ),
    "oversized_terminal": (
        CREATED + event("response.completed", {"id": "resp_1", "status": "completed", "pad": "y" * OVERSIZE}),
        None,
    ),
    "oversized_unterminated": (CREATED + b"data: " + b"y" * OVERSIZE, None),
}
# The cases whose stream holds an event over the readers' 8 MiB cap, so each reader reports a skipped event.
OVERSIZED_CASES = {"oversized_comment_first", "oversized_terminal", "oversized_unterminated"}


def chunkings(stream: bytes) -> list[int]:
    """Chunk sizes to feed a stream in: single bytes split every CRLF and multi-byte character."""
    sizes = [1, 2, 3, 7, 64, len(stream)] if len(stream) < 100_000 else [4096, 65536, len(stream)]
    return sorted(set(sizes))
