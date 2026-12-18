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
"""Canonical text projection and the content digests receipts are made of."""

import hashlib
import json
from typing import Any


def content_text(content: object) -> str:
    """Read a text-only input, rejecting unsupported multimodal/history inputs."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") == "input_text" and isinstance(part.get("text"), str)
        for part in content
    ):
        return "\n".join(part["text"] for part in content)
    raise ValueError("agentic IF rows require text-only messages")


def digest(value: object) -> str:
    """Stable content identity independent of mapping insertion order."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def actor_input_digest(messages: list[dict[str, Any]]) -> str:
    """Hash model-visible text, invariant to API message/content-block defaults."""
    return digest([{"role": item["role"], "content": content_text(item["content"])} for item in messages])
