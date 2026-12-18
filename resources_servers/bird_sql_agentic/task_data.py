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
"""Task-data schema for the bird_sql_agentic server.

This server uses the same task rows as bird_sql, so the schema is imported from bird_sql
rather than redefined.
"""

from resources_servers.bird_sql.task_data import TaskData as BirdSqlTaskData


class TaskData(BirdSqlTaskData):
    """bird_sql_agentic rows validate against the shared bird_sql task schema (no extra fields)."""
