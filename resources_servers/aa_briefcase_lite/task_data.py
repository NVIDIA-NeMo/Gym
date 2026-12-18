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
"""Flat fields emitted by the AA-Briefcase-Lite prepare script.

The verifier requires only task_id. The remaining fields feed the Stirrup task
strategy during generation; deliverables_dir is injected at verify time.
"""

from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str
    week: Optional[int] = None
    dataset_dir: Optional[str] = None
    dataset_revision: Optional[str] = None
    task_md_path: Optional[str] = None
    deliverable_filenames: Optional[List[str]] = None
    shared_files: Optional[List[str]] = None
    week_files: Optional[List[str]] = None
    scenario_overview_path: Optional[str] = None
    week_overview_path: Optional[str] = None
