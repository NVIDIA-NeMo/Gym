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
"""Task-data schema for the Aegis v4 safety verifier."""

from typing import Any, Dict, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt: Optional[str] = Field(
        default=None,
        description=(
            "Raw benchmark prompt materialized into responses_create_params.input by the prompt configuration. "
            "Optional because pre-materialized datasets can already contain model responses."
        ),
        json_schema_extra={"consumed_by": ["prompt"]},
    )
    sample_id: Optional[Union[str, int]] = Field(
        default=None,
        description="Stable source identifier echoed into rollout results.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    dataset_name: Optional[str] = Field(
        default=None,
        description="Optional dataset or split name echoed into rollout results.",
        json_schema_extra={"consumed_by": ["metrics", "provenance"]},
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Arbitrary source metadata that is not used to determine the Aegis verdict.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
