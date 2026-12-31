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
"""The trajectory data model: the records of what happened in a rollout, and their ATIF export and import."""

# Public API
from typing import TYPE_CHECKING

from nemo_gym._public_api import lazy_exports


if TYPE_CHECKING:
    from nemo_gym.trajectory.atif_export import (
        AtifExportError,
        AtifImageFiles,
        encode_atif_trajectory,
        transcript_to_atif,
    )
    from nemo_gym.trajectory.model_call_record import (
        ModelCallRecord,
        build_model_call_record,
        extract_cache_write_tokens,
    )
    from nemo_gym.trajectory.row_media import (
        NG_ROW_MEDIA_KEY,
        RowMediaReferences,
        RowMediaUnavailable,
        reference_row_media,
        restore_row_media,
        rollouts_media_location,
        row_media_dirs,
    )
    from nemo_gym.trajectory.tool_timing import normalize_operation_timing, normalize_tool_calls, tool_attempt_id
    from nemo_gym.trajectory.trajectory_format import project_bundle_v1, project_trajectory_v1
    from nemo_gym.trajectory.trajectory_record import (
        NG_AGENT_OBSERVATIONS_KEY,
        NG_AGENT_SANDBOX_OBSERVATION_KEY,
        NG_TRAJECTORY_KEY,
        NG_VERIFIER_INVOCATIONS_KEY,
        AgentEpisode,
        AgentInvocation,
        AgentObservationBundle,
        ContextCompactionObservation,
        ModelCallPayloadRef,
        ModelCallRef,
        ObservationGap,
        SandboxObservation,
        ToolCallObservation,
        TrajectoryModelCall,
        TrajectoryRecord,
        TrajectoryResponseMetadata,
        TrajectoryTokenStats,
        TrajectoryToolCall,
        TrajectoryTurn,
        VerifierGradingRecord,
        VerifierInvocation,
        failure_observations,
        grading_result_binding,
        join_agent_model_calls,
        join_assistant_message_calls,
    )


# What code outside the library, such as servers, imports from this package. Each name's submodule loads
# on first use. Code inside nemo_gym imports the submodules directly.
_PUBLIC_API = {
    "normalize_operation_timing": "tool_timing",
    "normalize_tool_calls": "tool_timing",
    "tool_attempt_id": "tool_timing",
    "project_bundle_v1": "trajectory_format",
    "project_trajectory_v1": "trajectory_format",
    "AgentEpisode": "trajectory_record",
    "AgentInvocation": "trajectory_record",
    "AgentObservationBundle": "trajectory_record",
    "AtifExportError": "atif_export",
    "AtifImageFiles": "atif_export",
    "ContextCompactionObservation": "trajectory_record",
    "ModelCallPayloadRef": "trajectory_record",
    "ModelCallRecord": "model_call_record",
    "ModelCallRef": "trajectory_record",
    "NG_AGENT_OBSERVATIONS_KEY": "trajectory_record",
    "NG_AGENT_SANDBOX_OBSERVATION_KEY": "trajectory_record",
    "NG_ROW_MEDIA_KEY": "row_media",
    "NG_TRAJECTORY_KEY": "trajectory_record",
    "NG_VERIFIER_INVOCATIONS_KEY": "trajectory_record",
    "ObservationGap": "trajectory_record",
    "RowMediaReferences": "row_media",
    "RowMediaUnavailable": "row_media",
    "SandboxObservation": "trajectory_record",
    "ToolCallObservation": "trajectory_record",
    "TrajectoryModelCall": "trajectory_record",
    "TrajectoryRecord": "trajectory_record",
    "TrajectoryResponseMetadata": "trajectory_record",
    "TrajectoryTokenStats": "trajectory_record",
    "TrajectoryToolCall": "trajectory_record",
    "TrajectoryTurn": "trajectory_record",
    "VerifierGradingRecord": "trajectory_record",
    "VerifierInvocation": "trajectory_record",
    "build_model_call_record": "model_call_record",
    "encode_atif_trajectory": "atif_export",
    "extract_cache_write_tokens": "model_call_record",
    "failure_observations": "trajectory_record",
    "grading_result_binding": "trajectory_record",
    "join_agent_model_calls": "trajectory_record",
    "join_assistant_message_calls": "trajectory_record",
    "reference_row_media": "row_media",
    "restore_row_media": "row_media",
    "rollouts_media_location": "row_media",
    "row_media_dirs": "row_media",
    "transcript_to_atif": "atif_export",
}
__getattr__, __dir__ = lazy_exports(__name__, _PUBLIC_API)
__all__ = sorted(_PUBLIC_API)
