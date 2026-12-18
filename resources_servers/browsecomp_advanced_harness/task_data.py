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
"""Task-data schema for the browsecomp_advanced_harness server.

This server reuses the tavily_search lineage: its app.py redeclares ``TavilySearchRunRequest``
with the identical two required fields (question, ground_truth), so the task schema is imported
from tavily_search rather than redefined. Rows additionally carry tools inside
``responses_create_params`` (framework-owned, not typed here). verify() branches on server
config.use_judge — LLM judge against ground_truth, or (when use_judge=false) exact string
equality between ground_truth and the span extracted from the last assistant message by a fixed
"Answer: ... Confidence:" pattern; ground_truth is never interpreted as a regex.
"""

from resources_servers.tavily_search.task_data import TaskData as TavilySearchTaskData


class TaskData(TavilySearchTaskData):
    """BrowseComp rows validate against the shared tavily_search task schema (no extra fields)."""
