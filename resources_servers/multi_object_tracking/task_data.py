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
"""Multi-object tracking task fields.

`MultiObjectTrackingVerifierMetadata` is the model `app.py` validates `verifier_metadata` with; `TaskData` is the
whole row: the same fields plus the row's top-level `task_id`.
"""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from resources_servers.got10k.task_data import Got10kTarget


class MultiObjectTrackingObject(BaseModel):
    """One tracked object: its id in the prompt and its ground truth per requested frame."""

    model_config = ConfigDict(extra="allow")

    # The id the prompt gives the object ("box 1", "box 2", ...) and the answer must repeat.
    id: int
    # Same shape as the single-object server: prompt-local frame, pixel xywh box, visibility.
    targets: list[Got10kTarget] = Field(min_length=1)


class MultiObjectTrackingVerifierMetadata(BaseModel):
    """One clip: the image size and, per tracked object, the ground truth of every requested image."""

    model_config = ConfigDict(extra="allow")

    # Bookkeeping; not read by the verifier.
    sequence: str | None = Field(default=None, json_schema_extra={"legacy_location": "verifier_metadata"})
    split: str | None = Field(default=None, json_schema_extra={"legacy_location": "verifier_metadata"})
    image_width: float = Field(gt=0, json_schema_extra={"legacy_location": "verifier_metadata"})
    image_height: float = Field(gt=0, json_schema_extra={"legacy_location": "verifier_metadata"})
    objects: list[MultiObjectTrackingObject] = Field(
        min_length=1, json_schema_extra={"legacy_location": "verifier_metadata"}
    )

    @field_validator("objects")
    @classmethod
    def _require_unique_ids(cls, objects: list[MultiObjectTrackingObject]) -> list[MultiObjectTrackingObject]:
        ids = [obj.id for obj in objects]
        if len(set(ids)) != len(ids):
            raise ValueError(f"object ids must be unique within a row, got {ids}")
        return objects


class TaskData(MultiObjectTrackingVerifierMetadata):
    # The row's own ID, beside `verifier_metadata`. The verifier does not read it.
    task_id: str | None = None
