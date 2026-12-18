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

import pytest
from pydantic import ValidationError

from resources_servers.gdpval.task_data import TaskData


@pytest.mark.parametrize("path", ["../x", "reference_files/../../x", "a/../b", "/abs/../x"])
def test_reference_paths_cannot_leave_their_target_directory(path: str) -> None:
    with pytest.raises(ValidationError, match="leaves its target directory"):
        TaskData(task_id="t", reference_files=[path])


@pytest.mark.parametrize("path", ["reference_files/abc/brief.txt", "/abs/brief.txt", "brief..txt"])
def test_reference_paths_inside_their_target_directory_are_accepted(path: str) -> None:
    assert TaskData(task_id="t", reference_files=[path]).reference_files == [path]
