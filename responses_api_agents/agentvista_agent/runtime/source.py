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
"""Verify the public upstream execution/tool/judge dependency before an episode."""

import hashlib
import json
from pathlib import Path


def source_pin() -> dict:
    return json.loads(Path(__file__).with_name("source-pin.json").read_text())


def verify_source(source: Path) -> dict:
    """Reject missing or modified upstream files without modifying the checkout."""
    pin = source_pin()
    for name, expected in pin["files"].items():
        try:
            actual = hashlib.sha256((source / name).read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"Missing pinned AgentVista source file: {name}") from exc
        if actual != expected:
            raise ValueError(f"AgentVista source differs from pinned revision: {name}")
    return {"repository": pin["repository"], "revision": pin["revision"], "files_verified": len(pin["files"])}
