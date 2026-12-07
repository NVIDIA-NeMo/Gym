# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve evaluation scoring authority from a selected, validated workload, never a result row."""

import hashlib
import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Literal

from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, ValidationError

from nemo_gym import component_search_roots
from nemo_gym.config.config_types import ConfigError
from nemo_gym.core.environment_manifest import (
    EvaluationReward,
    ManifestDataset,
    ManifestError,
    load_manifest,
    resolve_manifest_config_path,
    validate_manifest_location,
)
from nemo_gym.core.evaluation_score import is_evaluation_score


SELECTION_KEY = "evaluation_manifest_path"
_DATASET_FIELDS = ("name", "type", "jsonl_fpath", "prepare_script", "prompt_config", "num_repeats")


def _datasets_sha256(datasets) -> str:
    try:
        normalized = []
        for item in datasets:
            values = item.model_dump() if isinstance(item, ManifestDataset) else item
            normalized.append(
                ManifestDataset.model_validate(
                    {key: values[key] for key in _DATASET_FIELDS if key in values}
                ).model_dump(mode="json")
            )
    except (KeyError, TypeError, ValidationError, ValueError) as error:
        raise ConfigError("Selected evaluation datasets are invalid") from error
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _selected_datasets(config, agent_name: str, resources_name: str):
    resources_with_data = [
        (name, settings.get("datasets"))
        for name, block in config.items()
        if isinstance(block, Mapping)
        for settings in (block.get("resources_servers") or {}).values()
        if settings.get("datasets")
    ]
    agents_with_data = [
        (name, settings.get("datasets"))
        for name, block in config.items()
        if isinstance(block, Mapping)
        for settings in (block.get("responses_api_agents") or {}).values()
        if settings.get("datasets")
    ]
    if len(resources_with_data) + len(agents_with_data) != 1:
        raise ConfigError("Evaluation scoring requires exactly one dataset-bearing agent or resources instance")
    if agents_with_data:
        owner, datasets = agents_with_data[0]
        if owner != agent_name:
            raise ConfigError("Selected evaluation datasets belong to a different agent")
        return owner, datasets
    owner, datasets = resources_with_data[0]
    if owner != resources_name:
        raise ConfigError("Selected evaluation datasets belong to different resources")
    routed_agents = [
        name
        for name, block in config.items()
        if isinstance(block, Mapping)
        for settings in (block.get("responses_api_agents") or {}).values()
        if (settings.get("resources_server") or {}).get("name") == resources_name
    ]
    if routed_agents != [agent_name]:
        raise ConfigError("Selected evaluation resources datasets require one routed agent")
    return owner, datasets


def _require_selected_dataset_routes(datasets, selected_name: str) -> None:
    for item in datasets:
        if item.get("agent") not in (None, selected_name):
            raise ConfigError("Selected evaluation dataset pins a different agent")
        if item.get("taskset") is not None:
            raise ConfigError("Evaluation scoring does not support taskset-routed datasets")


def _model_routes(*instances) -> tuple[tuple[str, str, str, str], ...]:
    routes = []
    for instance_name, settings in instances:
        for key, reference in settings.items():
            if not key.endswith("model_server"):
                continue
            if not hasattr(reference, "get") or not isinstance(reference.get("name"), str):
                raise ConfigError(f"Selected evaluation model route is invalid: {instance_name}.{key}")
            routes.append((instance_name, key, reference.get("type", "responses_api_models"), reference["name"]))
    return tuple(sorted(routes))


def _source_location(path: Path) -> str:
    for root in component_search_roots():
        try:
            return str(path.relative_to(root.resolve()))
        except ValueError:
            continue
    return str(path)


def _source_path(location: str) -> Path:
    path = Path(location)
    if path.is_absolute():
        return path
    for root in component_search_roots():
        candidate = root / path
        if candidate.is_file():
            return candidate
    raise ConfigError(f"Selected evaluation source is unavailable: {location}")


@lru_cache(maxsize=128)
def _validated_source_contract(manifest_path: Path, manifest_sha256: str, config_path: Path, config_sha256: str):
    # The caller has just checked both source digests. Keep parsing independent
    # of request count while preserving the per-request source-identity check.
    return load_evaluation_contract(manifest_path)


class EvaluationContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["evaluation_only"] = "evaluation_only"
    manifest_path: str
    manifest_sha256: str
    config_path: str
    config_sha256: str
    # (instance name, boundary, implementation), bound to the selected source config.
    components: tuple[tuple[str, str, str], ...]
    agent_name: str
    resources_name: str
    datasets_owner_name: str
    grading_mode: str | None = None
    model_server: str | None = None
    model_routes: tuple[tuple[str, str, str, str], ...] = ()
    datasets_sha256: str
    rollout_driver: str | None = None
    environment_names: tuple[str, ...] = ()

    def validate_sources(self) -> None:
        resolved = []
        for location, digest in (
            (self.manifest_path, self.manifest_sha256),
            (self.config_path, self.config_sha256),
        ):
            path = _source_path(location).resolve()
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ConfigError("Selected evaluation manifest/config content changed")
            resolved.append(path)
        actual = _validated_source_contract(resolved[0], self.manifest_sha256, resolved[1], self.config_sha256)
        for field in (
            "manifest_sha256",
            "config_path",
            "config_sha256",
            "components",
            "agent_name",
            "resources_name",
            "datasets_owner_name",
            "grading_mode",
            "model_server",
            "model_routes",
            "datasets_sha256",
            "rollout_driver",
            "environment_names",
        ):
            if getattr(self, field) != getattr(actual, field):
                raise ConfigError("Selected evaluation contract does not match source")
        for path, digest in zip(resolved, (self.manifest_sha256, self.config_sha256)):
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ConfigError("Selected evaluation source changed during validation")

    def owns(self, row: dict) -> bool:
        environment = row.get("_ng_environment_server")
        if environment is not None:
            return environment in self.environment_names
        return (row.get("agent_ref") or {}).get("name") == self.agent_name

    def allows_worker(self, name: str) -> bool:
        return name in (self.agent_name, self.resources_name, *self.environment_names)


def load_evaluation_contract(manifest_path: str | Path) -> EvaluationContract:
    path = _source_path(str(manifest_path)).expanduser().resolve()
    manifest_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        manifest = load_manifest(path)
    except ManifestError as error:
        raise ConfigError(f"Invalid selected evaluation manifest: {error}") from error
    validate_manifest_location(path, manifest)
    if not isinstance(manifest.reward, EvaluationReward):
        raise ConfigError("Selected evaluation manifest is not evaluation_only")
    if manifest.dataset_owner is not None or manifest.harbor_target is not None:
        raise ConfigError("Evaluation scoring does not support dataset_owner or harbor_target selection")
    config_path = resolve_manifest_config_path(path, manifest)
    config_digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    source_config = OmegaConf.load(config_path)
    config = OmegaConf.to_container(source_config, resolve=False)
    if not isinstance(config, dict):
        raise ConfigError("Selected evaluation config is invalid")
    components = []
    roles = {}
    for role, boundary in (("resources_server", "resources_servers"), ("agent_server", "responses_api_agents")):
        implementation = getattr(manifest, role)
        matches = [
            (name, boundary, implementation)
            for name, block in config.items()
            if isinstance(block, dict) and implementation in block.get(boundary, {})
        ]
        if len(matches) != 1:
            raise ConfigError("Evaluation scoring requires an explicit agent/resources component binding")
        components.extend(matches)
        roles[role] = matches[0][0]
    datasets_owner_name, selected_datasets = _selected_datasets(
        source_config, roles["agent_server"], roles["resources_server"]
    )
    resources_settings = source_config[roles["resources_server"]]["resources_servers"][manifest.resources_server]
    if resources_settings.get("grading_mode") != manifest.grading_mode:
        raise ConfigError("Selected evaluation manifest grading_mode does not match source config")
    source_agent_settings = source_config[roles["agent_server"]]["responses_api_agents"][manifest.agent_server]
    _require_selected_dataset_routes(selected_datasets, roles["agent_server"])
    datasets_sha256 = _datasets_sha256(selected_datasets)
    if datasets_sha256 != _datasets_sha256(manifest.datasets):
        raise ConfigError("Selected evaluation manifest datasets do not match source config")
    if source_config.get("rollout_collection_driver") != manifest.rollout_driver:
        raise ConfigError("Selected evaluation manifest rollout_driver does not match source config")
    model_ref = source_agent_settings.get("model_server") or {}
    if model_ref.get("name") != manifest.model_server:
        raise ConfigError("Selected evaluation manifest model_server does not match source config")
    resource_ref = source_agent_settings.get("resources_server") or {}
    if (
        resource_ref.get("name") != roles["resources_server"]
        or resource_ref.get("type", "resources_servers") != "resources_servers"
    ):
        raise ConfigError("Selected evaluation source agent routes to different resources")
    model_routes = _model_routes(
        (roles["agent_server"], source_agent_settings),
        (roles["resources_server"], resources_settings),
    )
    environments = []
    for name, block in config.items():
        if not isinstance(block, dict):
            continue
        for settings in block.get("environment_servers", {}).values():
            if any(
                isinstance(ref, dict)
                and ref.get("name") == roles["agent_server"]
                and (ref.get("type") == "responses_api_agents" or key == "agent_server")
                for key, ref in settings.items()
            ):
                environments.append(name)
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest_digest:
        raise ConfigError("Selected evaluation manifest changed during validation")
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != config_digest:
        raise ConfigError("Selected evaluation config changed during validation")
    return EvaluationContract(
        manifest_path=_source_location(path),
        manifest_sha256=manifest_digest,
        config_path=_source_location(config_path),
        config_sha256=config_digest,
        components=tuple(components),
        agent_name=roles["agent_server"],
        resources_name=roles["resources_server"],
        datasets_owner_name=datasets_owner_name,
        grading_mode=manifest.grading_mode,
        model_server=manifest.model_server,
        model_routes=model_routes,
        datasets_sha256=datasets_sha256,
        rollout_driver=manifest.rollout_driver,
        environment_names=tuple(sorted(set(environments))),
    )


def resolve_evaluation_contract(global_config) -> EvaluationContract | None:
    if global_config is None or not global_config.get(SELECTION_KEY):
        return None
    contract = load_evaluation_contract(str(global_config[SELECTION_KEY]))
    for name, boundary, implementation in contract.components:
        live = global_config.get(name, {}).get(boundary, {})
        if set(live) != {implementation}:
            raise ConfigError(f"Selected evaluation component mapping does not match runtime: {name}")
    agent = contract.agent_name
    resources = contract.resources_name
    datasets_owner_name, selected_datasets = _selected_datasets(global_config, agent, resources)
    if datasets_owner_name != contract.datasets_owner_name:
        raise ConfigError("Selected evaluation runtime dataset owner does not match manifest")
    resources_settings = global_config[resources]["resources_servers"][
        next(iter(global_config[resources]["resources_servers"]))
    ]
    if resources_settings.get("grading_mode") != contract.grading_mode:
        raise ConfigError("Selected evaluation runtime grading_mode does not match manifest")
    settings = global_config[agent]["responses_api_agents"][next(iter(global_config[agent]["responses_api_agents"]))]
    if _model_routes((agent, settings), (resources, resources_settings)) != contract.model_routes:
        raise ConfigError("Selected evaluation runtime model routes do not match source config")
    if (settings.get("model_server") or {}).get("name") != contract.model_server:
        raise ConfigError("Selected evaluation runtime model_server does not match manifest")
    _require_selected_dataset_routes(selected_datasets, agent)
    if _datasets_sha256(selected_datasets) != contract.datasets_sha256:
        raise ConfigError("Selected evaluation runtime datasets do not match manifest")
    if global_config.get("rollout_collection_driver") != contract.rollout_driver:
        raise ConfigError("Selected evaluation runtime rollout_driver does not match manifest")
    reference = settings.get("resources_server") or {}
    if reference.get("name") != resources or reference.get("type", "resources_servers") != "resources_servers":
        raise ConfigError("Selected evaluation agent routes to different resources")
    for name in contract.environment_names:
        live = global_config.get(name, {}).get("environment_servers", {})
        if not any(settings.get("agent_server", {}).get("name") == agent for settings in live.values()):
            raise ConfigError(f"Selected evaluation environment route does not match runtime: {name}")
    return contract


def validate_score_mode(result: dict, contract: EvaluationContract | None) -> None:
    if contract is not None:
        contract.validate_sources()
    if "reward" not in result:
        return
    tagged = is_evaluation_score(result["reward"])
    if isinstance(result["reward"], dict) and result["reward"].get("kind") == "evaluation_score" and not tagged:
        raise ConfigError("Malformed evaluation score encoding")
    if result.get("_ng_failure_class") is not None:
        if tagged:
            raise ConfigError("A failed rollout cannot carry an evaluation score")
        return
    if contract is not None:
        if not tagged:
            raise ConfigError("Evaluation-only route requires an explicit exact EvaluationScore")
    elif tagged:
        raise ConfigError("Evaluation-only score requires a trusted manifest binding")


def contract_for_row(global_config, row: dict) -> EvaluationContract | None:
    contract = resolve_evaluation_contract(global_config)
    return contract if contract is not None and contract.owns(row) else None
