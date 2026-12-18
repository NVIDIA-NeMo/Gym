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
"""Task-data schema for the officeenv_sandbox server: the OfficeEnv server's rows
(``resources_servers/officeenv/task_data.py``), and what a task needs in its sandbox."""

from typing import Optional

from pydantic import Field

from resources_servers.officeenv.task_data import TaskData as OfficeEnvTaskData


class TaskData(OfficeEnvTaskData):
    sandbox_needs: Optional[list[str]] = Field(
        default=None,
        description=(
            "What the task needs in its sandbox beyond the shell, curl and Python with pandas and openpyxl: "
            "documents, office (app.py's TOOL_SETS). The episode gets the first configured image that provides them "
            "all, and a row none provides is refused (400 unsupported_needs)."
        ),
    )
