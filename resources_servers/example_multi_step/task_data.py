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
"""Task-data schema for the example_multi_step server.

Ground truth rides as top-level row fields (there is no verifier_metadata). All five fields are
required because the server's run/verify request models require them on the wire.
"""

from typing import List

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int = Field(json_schema_extra={"consumed_by": ["provenance"]})
    expected_synonyms: List[str] = Field(json_schema_extra={"consumed_by": ["provenance"]})
    expected_synonym_values: List[int] = Field(json_schema_extra={"consumed_by": ["verify"]})
    minefield_label: str = Field(json_schema_extra={"consumed_by": ["verify"]})
    minefield_label_value: int = Field(json_schema_extra={"consumed_by": ["verify"]})
