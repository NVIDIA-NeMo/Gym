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
"""Task-data schema for the lc_niah server.

Rows are graphwalks-derived long-context needle-in-a-haystack tasks, so the shared core
(``expected_answer`` + ``n_tokens``) is imported from ``resources_servers.graphwalks.task_data``
instead of redefined. Only ``expected_answer`` is typed on the wire (LCNIAHRunRequest,
extra='allow'); every other task field arrives as an untyped extra and is therefore Optional
here even though committed rows always carry it.
"""

from typing import Optional

from pydantic import Field

from resources_servers.graphwalks.task_data import GraphWalksCore


class TaskData(GraphWalksCore):
    problem_type: Optional[str] = Field(
        default=None,
        description="Task family ('parents' | 'bfs'); untyped wire extra, unread by verify().",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    question: Optional[str] = Field(
        default=None,
        description="The bare question text (also embedded in the prompt); untyped wire extra, unread.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    source: Optional[str] = Field(
        default=None,
        description="Origin dataset tag, e.g. 'graphwalks'; untyped wire extra, unread.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
