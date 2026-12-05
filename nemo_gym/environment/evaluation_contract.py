# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full static validation for selected evaluation manifests."""

from pathlib import Path

from nemo_gym.config.config_types import ConfigError
from nemo_gym.core.evaluation_contract import (
    EvaluationContract,
    _source_path,
)
from nemo_gym.core.evaluation_contract import (
    _source_location as _source_location,
)
from nemo_gym.core.evaluation_contract import load_evaluation_contract as _load_source_contract
from nemo_gym.core.evaluation_contract import (
    resolve_evaluation_contract as resolve_evaluation_contract,
)
from nemo_gym.core.evaluation_contract import (
    validate_score_mode as validate_score_mode,
)
from nemo_gym.environment.manifest import EvaluationReward, load_manifest
from nemo_gym.environment.validation import validate_environment


def load_evaluation_contract(manifest_path: str | Path) -> EvaluationContract:
    path = _source_path(str(manifest_path)).expanduser().resolve()
    manifest = load_manifest(path)
    if not isinstance(manifest.reward, EvaluationReward):
        raise ConfigError("Selected evaluation manifest is not evaluation_only")
    report = validate_environment(path, validate_datasets=False)
    contract = _load_source_contract(path)
    components = {
        (component.name, component.boundary, component.implementation)
        for component in report.components
        if component.role in {"resources_server", "agent_server"}
    }
    if (
        components != set(contract.components)
        or Path(report.config_path).resolve() != _source_path(contract.config_path).resolve()
    ):
        raise ConfigError("Selected evaluation component mapping does not match static validation")
    return contract
