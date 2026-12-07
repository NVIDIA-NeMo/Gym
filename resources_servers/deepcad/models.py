# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Literal

from pydantic import Field

from nemo_gym.server_runtime import BaseMultiRewardVerifyResponse, BaseVerifyRequest
from resources_servers.deepcad.task_data import TaskData


class DeepCADVerifyRequest(BaseVerifyRequest):
    verifier_metadata: TaskData


class DeepCADVerifyResponse(BaseMultiRewardVerifyResponse):
    evaluation_completed: bool = True
    source_operations: list[str] = Field(default_factory=list)
    matched_operations: list[str] = Field(default_factory=list)
    operation_bonus: float = 0.0
    verification_metric: Literal["geometry", "mixed_iou"] = "geometry"
    brep_iou: float | None = None
    octree_iou: float | None = None
    boundary_iou: float | None = None
    mixed_iou: float | None = None
    reference_time_s: float | None = None
    iou_backend: Literal["brep", "voxel"] | None = None
    alignment: Literal["rescale"] = "rescale"
    raw_metrics: dict[str, float | None] = Field(default_factory=dict)
    volume_iou: float = 0.0
    intersection_volume: float | None = None
    union_volume: float | None = None
    prediction_volume: float | None = None
    reference_volume: float | None = None
    scoring_method: str | None = None
    voxel_resolution: int | None = None
    intersection_voxels: int | None = None
    union_voxels: int | None = None
    prediction_voxels: int | None = None
    reference_voxels: int | None = None
    voxel_iou: float = 0.0
    reference_cache_hit: bool | None = None
    scorer_version: str | None = None
    scoring_time_s: float | None = None
