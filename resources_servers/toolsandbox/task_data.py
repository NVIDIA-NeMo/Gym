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
"""Task-data schema for the toolsandbox server.

Same pointer shape as aviary (imported, not redefined): the row's only task datum is
``task_idx``, here an index into the deterministic sorted registry of vendored ToolSandbox
scenarios built in-process at runtime — the task definition lives in code, OUT of the row
(wire-required by ToolSandboxSeedSessionRequest). verify() is a cached-reward lookup keyed by
env_id (milestone similarity computed at /close, defaulting to 0.0).
"""

from resources_servers.aviary.task_data import TaskData as AviaryTaskData


class TaskData(AviaryTaskData):
    """ToolSandbox pointer row; ``task_idx`` indexes the vendored scenario registry."""
