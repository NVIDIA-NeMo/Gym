# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Environment manifest API backed by the shared lower-layer schema."""

from nemo_gym._moved_paths import moved_names_getattr
from nemo_gym.core.environment_manifest import (
    CALLABLE_PATTERN,
    CAPABILITIES_AND_DOMAINS_PATH,
    GITHUB_LOGIN_MAX_LENGTH,
    GITHUB_LOGIN_PATTERN,
    JSON_SCHEMA_DIALECT,
    LEGACY_MODALITY_REMOVED_IN,
    MANIFEST_SCHEMA_ID,
    SOURCE_PATTERN,
    AdoptedFrom,
    DatasetKind,
    Determinism,
    EnvironmentKind,
    EnvironmentManifest,
    EnvironmentState,
    EvaluationReward,
    IntegrationProfile,
    Lifecycle,
    ManifestDataset,
    ManifestError,
    ManifestRequirements,
    Modality,
    PromptSource,
    Reward,
    SessionModel,
    dump_manifest,
    legacy_modality,
    load_manifest,
    manifest_json_schema,
    resolve_manifest_config_path,
    validate_manifest_location,
)


__all__ = [
    "AdoptedFrom",
    "CALLABLE_PATTERN",
    "CAPABILITIES_AND_DOMAINS_PATH",
    "DatasetKind",
    "Determinism",
    "EnvironmentKind",
    "EnvironmentManifest",
    "EnvironmentState",
    "EvaluationReward",
    "GITHUB_LOGIN_MAX_LENGTH",
    "GITHUB_LOGIN_PATTERN",
    "IntegrationProfile",
    "JSON_SCHEMA_DIALECT",
    "LEGACY_MODALITY_REMOVED_IN",
    "Lifecycle",
    "MANIFEST_SCHEMA_ID",
    "ManifestDataset",
    "ManifestError",
    "ManifestRequirements",
    "Modality",
    "PromptSource",
    "Reward",
    "SOURCE_PATTERN",
    "SessionModel",
    "dump_manifest",
    "legacy_modality",
    "load_manifest",
    "manifest_json_schema",
    "resolve_manifest_config_path",
    "validate_manifest_location",
]


__getattr__ = moved_names_getattr(__name__)
