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
"""Task-data schema for WebVoyager screenshot-trajectory judging."""

from typing import Any, Dict, List, Optional

from pydantic import Field

from resources_servers.visual_browser.task_data import TaskData as WebTaskRow


class TaskData(WebTaskRow):
    final_answer: str = Field(default="", json_schema_extra={"consumed_by": ["verify"]})
    screenshots: List[str] = Field(default_factory=list, max_length=200, json_schema_extra={"consumed_by": ["verify"]})
    page_urls: List[str] = Field(default_factory=list, max_length=200, json_schema_extra={"consumed_by": ["verify"]})
    response: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional stored rollout response used to recover judge evidence during reverification.",
        json_schema_extra={"consumed_by": ["verify", "provenance"]},
    )
