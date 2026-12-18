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

from nemo_gym.web.api_models import WebSeedSessionRequest, WebStepRequest
from nemo_gym.web.models import WebAction, WebBenchmark, WebTask


def test_backend_neutral_requests_preserve_task_and_operation_identity() -> None:
    task = WebTask(benchmark=WebBenchmark.WEBARENA, task_id=42)
    seed = WebSeedSessionRequest(task=task)
    step = WebStepRequest(
        operation_id="task-42-step-1",
        action=WebAction(name="noop", script="noop()"),
    )

    assert seed.task.task_id == "42"
    assert step.operation_id == "task-42-step-1"
