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
"""Task-data schema for the genrm_compare server.

Task-owned data contains the optional provenance label ``dataset``.
With ``score_source="rubric_mean"``, supply ``expected_rubric_ids`` or configure the judge's
built-in rubric with ``use_principle: false`` and ``default_rubric_ids``.
Multi-member verification requires ``_ng_rollout_index`` slots 0..N-1. Caller-owned
``_ng_group_id`` and shared ``_ng_group_attempt`` coordinates support isolated
replacement attempts and completed reward replay. Legacy task/prompt grouping
remains available for sequential runs, without reliable late-request isolation.
See README.md's "GenRM comparison groups" section for the wire contract and retention limits.
"""

from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    dataset: Optional[str] = Field(
        default=None,
        description=(
            "Source-dataset label (e.g. 'hs3'). Never read by any server code; passes through "
            "the wire only because GenRMCompareVerifyRequest sets extra='allow'."
        ),
        json_schema_extra={"consumed_by": ["provenance"]},
    )

    expected_rubric_ids: Optional[Tuple[int, ...]] = Field(
        default=None,
        description=(
            "Rubric IDs the judge must return exactly once each. For rubric_mean, the verifier can take these "
            "IDs from default_rubric_ids when use_principle is false."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )
