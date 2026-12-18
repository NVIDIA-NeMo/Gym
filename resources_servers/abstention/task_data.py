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
"""Task-data schema for the abstention server.

Judge-QA family heir: extends simpleqa's ``JudgeQATaskDataCore`` (optional id + question) with
the ground truth under the name ``answer`` instead of the family's ``expected_answer``. The LLM
judge grades the extracted ``\\boxed{}`` answer against it; an abstention-token match
short-circuits the judge. Required-ness mirrors ``AbstentionRunRequest`` (app.py): every task
field is Optional on the wire (verify() reads ``body.answer or ""`` / ``body.question or ""``)
with ``extra="allow"``.
"""

from typing import Optional

from pydantic import Field

from resources_servers.simpleqa.task_data import JudgeQATaskDataCore


class TaskData(JudgeQATaskDataCore):
    answer: Optional[str] = Field(
        default=None,
        description=(
            "Ground-truth answer the LLM judge grades the extracted \\boxed{} answer against; verify() "
            "falls back to '' when absent. Family twin of simpleqa's expected_answer under another name."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )
