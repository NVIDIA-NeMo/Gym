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
"""Task-data schema for the videomme_v1 server: the shared video MCQA rows (video_mcqa), with four choices."""

from typing import Self

from pydantic import model_validator

from resources_servers.video_mcqa.task_data import TaskData as SharedTaskData


class TaskData(SharedTaskData):
    """VideoMME-v1 rows: four choices, and no VideoMME-v2 level or group."""

    @model_validator(mode="after")
    def four_choices(self) -> Self:
        if self.option_count != 4:
            raise ValueError("VideoMME-v1 questions have four choices")
        return self
