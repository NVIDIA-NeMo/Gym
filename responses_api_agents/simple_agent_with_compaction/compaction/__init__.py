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

"""Semantic context compaction for multi-turn Gym rollouts."""

from responses_api_agents.simple_agent_with_compaction.compaction.config import (
    CompactionScheduleConfig,
    ContextGuardConfig,
    ContextHistoryConfig,
    HistoryPolicyConfig,
    ImageRecencyConfig,
    ReasoningRecencyConfig,
    RecencyHistoryPolicyConfig,
)
from responses_api_agents.simple_agent_with_compaction.compaction.controller import (
    HistoryController,
    TurnChunkedHistoryController,
    build_guard_outcome_records,
    evaluate_context_guards,
    pending_observation_group_ids,
)
from responses_api_agents.simple_agent_with_compaction.compaction.history import (
    CanonicalHistory,
    ContextMeasurements,
    FinalizedChunkRecord,
    GenerationContract,
    GuardOutcomeRecord,
    MaterializedHistoryView,
    MediaOccurrence,
    ObservedCompletion,
    PolicyDecisionEvidence,
    PolicyDecisionRecord,
    PolicyOutputSpan,
    PreparedHistoryView,
    RewriteBoundaryEvent,
    SemanticHistory,
    TransformationLineageDeltaRecord,
    UnitLineageRecord,
    build_lineage_delta,
    canonical_digest,
    capture_observed_completion,
    normalize_semantic_items,
    register_semantic_part_kind,
    stable_id,
    unregister_semantic_part_kind,
)
from responses_api_agents.simple_agent_with_compaction.compaction.materialization import (
    descriptor_is_append_compatible,
    materialize_history_view,
    ordered_media_is_append_compatible,
)
from responses_api_agents.simple_agent_with_compaction.compaction.policies import (
    HistoryPolicy,
    IdentityHistoryPolicy,
    RecencyHistoryPolicy,
    build_history_policy,
    register_history_policy,
    unregister_history_policy,
)
from responses_api_agents.simple_agent_with_compaction.compaction.session import (
    ContextCompactedResponse,
    ContextCompactedTransportResponse,
    ContextCompactionContract,
    ContextCompactionSession,
    ModelCallMetadata,
    PreparedContextCompactionCall,
    TransportContextCompactionContract,
    build_generation_contract,
    build_transport_response,
)


__all__ = [
    "CanonicalHistory",
    "CompactionScheduleConfig",
    "ContextCompactedResponse",
    "ContextCompactedTransportResponse",
    "ContextCompactionContract",
    "ContextCompactionSession",
    "ContextGuardConfig",
    "ContextHistoryConfig",
    "ContextMeasurements",
    "FinalizedChunkRecord",
    "GenerationContract",
    "GuardOutcomeRecord",
    "HistoryController",
    "HistoryPolicy",
    "HistoryPolicyConfig",
    "IdentityHistoryPolicy",
    "ImageRecencyConfig",
    "MaterializedHistoryView",
    "MediaOccurrence",
    "ModelCallMetadata",
    "ObservedCompletion",
    "PolicyDecisionEvidence",
    "PolicyDecisionRecord",
    "PolicyOutputSpan",
    "PreparedContextCompactionCall",
    "PreparedHistoryView",
    "ReasoningRecencyConfig",
    "RecencyHistoryPolicy",
    "RecencyHistoryPolicyConfig",
    "RewriteBoundaryEvent",
    "SemanticHistory",
    "TransformationLineageDeltaRecord",
    "TransportContextCompactionContract",
    "TurnChunkedHistoryController",
    "UnitLineageRecord",
    "build_generation_contract",
    "build_guard_outcome_records",
    "build_history_policy",
    "build_lineage_delta",
    "build_transport_response",
    "canonical_digest",
    "capture_observed_completion",
    "descriptor_is_append_compatible",
    "evaluate_context_guards",
    "materialize_history_view",
    "normalize_semantic_items",
    "ordered_media_is_append_compatible",
    "pending_observation_group_ids",
    "register_history_policy",
    "register_semantic_part_kind",
    "stable_id",
    "unregister_history_policy",
    "unregister_semantic_part_kind",
]
