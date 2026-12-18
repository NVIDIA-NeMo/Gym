# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed contract for an environment ``manifest.yaml``."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, Mapping

import yaml
from pydantic import (
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from nemo_gym.config.config_types import ConfigError, Domain
from nemo_gym.data import catalog
from nemo_gym.data.catalog import (
    CatalogMetadata,
    CatalogModel,
    GitHubLogin,
    License,
    ListedCapability,
    ListedDomain,
    ManifestRequirements,
    NonEmptyString,
)


# Keep existing imports working for tools that read the taxonomy or generate catalog schemas.
CAPABILITIES_AND_DOMAINS_PATH = catalog.CAPABILITIES_AND_DOMAINS_PATH
GITHUB_LOGIN_MAX_LENGTH = catalog.GITHUB_LOGIN_MAX_LENGTH
GITHUB_LOGIN_PATTERN = catalog.GITHUB_LOGIN_PATTERN
BoolOrUnknown = catalog.BoolOrUnknown
_ManifestModel = CatalogModel
_PRIVATE_LICENSE_VALUES = catalog._PRIVATE_LICENSE_VALUES
JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
MANIFEST_SCHEMA_ID = "environment-manifest.schema.json"
SOURCE_PATTERN = r"^(?:(?:https?|ssh|git|file)://\S+|[^@\s]+@[^:\s]+:\S+)$"
CALLABLE_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
Source = Annotated[str, StringConstraints(strip_whitespace=True, pattern=SOURCE_PATTERN)]
GitRef = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\s]+$")]
PythonCallable = Annotated[str, StringConstraints(strip_whitespace=True, pattern=CALLABLE_PATTERN)]


class EnvironmentKind(StrEnum):
    ENVIRONMENT = "environment"
    BENCHMARK = "benchmark"


class IntegrationProfile(StrEnum):
    CUSTOM_GYM_VERIFIER = "custom-gym-verifier"
    CUSTOM_GYM_AGENT_LOOP = "custom-gym-agent-loop"
    EXTERNAL_AGENT_LOOP = "external-agent-loop"
    EXTERNAL_ROLLOUT_DRIVER = "external-rollout-driver"


class Determinism(StrEnum):
    SEEDED = "seeded"
    STOCHASTIC = "stochastic"
    UNKNOWN = "unknown"


class SessionModel(StrEnum):
    EPISODE = "episode"
    STEP = "step"


class EnvironmentState(StrEnum):
    NONE = "none"
    PER_SESSION = "per_session"


class Lifecycle(StrEnum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"


class DatasetKind(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    EXAMPLE = "example"
    BENCHMARK = "benchmark"


class PromptSource(StrEnum):
    TEMPLATE = "template"
    PREPARED = "prepared"
    AGENT = "agent"


class Modality(StrEnum):
    """A kind of input the model receives."""

    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


# Before `modality` was a list it was one free-text value. Gym still reads that text, and `gym env validate` asks for
# the list instead, until this release.
LEGACY_MODALITY_REMOVED_IN = "0.9.0"
_LEGACY_MODALITY_WORDS = {"multimodal": ["text", "image"], "vision": ["text", "image"]}


def legacy_modality(value: object) -> list[str] | None:
    """The list that a ``modality`` written as text stands for, or None when it is not text.

    ``text, image`` reads as written. One word other than ``text`` named the input beyond the text prompt, so
    ``image`` reads as ``[text, image]``; ``multimodal`` and ``vision`` read as ``[text, image]``, the input they
    meant in Gym's manifests. Any other word is kept, so the schema rejects it and names the values it takes.
    """
    if not isinstance(value, str):
        return None
    words = [word.strip().casefold() for word in value.split(",") if word.strip()]
    if len(words) != 1:
        return words
    word = words[0]
    if word in _LEGACY_MODALITY_WORDS:
        return list(_LEGACY_MODALITY_WORDS[word])
    if word in {modality.value for modality in Modality} - {Modality.TEXT.value}:
        return [Modality.TEXT.value, word]
    return [word]


_PROFILE_REQUIRED_FIELDS = {
    IntegrationProfile.CUSTOM_GYM_VERIFIER: ("model_server", "resources_server"),
    IntegrationProfile.CUSTOM_GYM_AGENT_LOOP: ("model_server",),
    IntegrationProfile.EXTERNAL_AGENT_LOOP: (),
    IntegrationProfile.EXTERNAL_ROLLOUT_DRIVER: ("rollout_driver",),
}
_BENCHMARK_REQUIRED_FIELDS = ("canonical_split",)


class Reward(CatalogModel):
    range: tuple[FiniteFloat, FiniteFloat] = Field(description="Inclusive lower and upper reward endpoints.")
    higher_is_better: bool

    @model_validator(mode="after")
    def validate_range(self) -> "Reward":
        if self.range[0] > self.range[1]:
            raise ValueError("reward.range must be ordered with lower <= upper")
        return self


class ManifestDataset(CatalogModel):
    model_config = ConfigDict(
        json_schema_extra={
            "allOf": [
                {
                    "if": {"properties": {"type": {"const": "benchmark"}}, "required": ["type"]},
                    "then": {
                        "properties": {
                            "prepare_script": {"minLength": 1, "type": "string"},
                        },
                        "required": ["prepare_script"],
                    },
                }
            ]
        },
    )

    name: NonEmptyString
    type: DatasetKind
    jsonl_fpath: NonEmptyString
    prepare_script: NonEmptyString | None = None
    prompt_config: NonEmptyString | None = None
    num_repeats: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_benchmark_dataset(self) -> "ManifestDataset":
        if self.type == DatasetKind.BENCHMARK:
            if self.prepare_script is None:
                raise ValueError("a benchmark dataset requires: prepare_script")
        return self


class AdoptedFrom(CatalogModel):
    source: Source
    ref: GitRef
    reconciled: date


def _profile_schema_conditions() -> list[dict[str, Any]]:
    nonempty_string = {"minLength": 1, "type": "string"}
    nonempty_datasets = {"minItems": 1, "type": "array"}

    def requires(profile: IntegrationProfile, fields: tuple[str, ...]) -> dict[str, Any]:
        return {
            "if": {
                "properties": {"integration_profile": {"const": profile.value}},
                "required": ["integration_profile"],
            },
            "then": {"properties": {field: nonempty_string for field in fields}, "required": list(fields)},
        }

    # A Harbor-backed manifest's rows come from its target, so it declares no datasets of its own.
    no_harbor_target = {"harbor_target": {"type": "null"}}
    return [
        {
            "if": {"properties": no_harbor_target},
            "then": {"properties": {"datasets": nonempty_datasets}, "required": ["datasets"]},
            "else": {
                "properties": {
                    "datasets": {"maxItems": 0, "type": "array"},
                    "prompt_source": {"enum": [PromptSource.PREPARED.value, PromptSource.AGENT.value]},
                },
                "required": ["prompt_source"],
            },
        },
        {
            "if": {"properties": {"kind": {"const": "benchmark"}}, "required": ["kind"]},
            "then": {"properties": {"canonical_split": nonempty_string}, "required": list(_BENCHMARK_REQUIRED_FIELDS)},
        },
        {
            "if": {"properties": {"kind": {"const": "benchmark"}, **no_harbor_target}, "required": ["kind"]},
            "then": {
                "properties": {
                    "datasets": {
                        **nonempty_datasets,
                        "contains": {
                            "properties": {"type": {"const": "benchmark"}},
                            "required": ["type"],
                        },
                    },
                },
            },
        },
        {
            "if": {
                "properties": {"kind": {"const": "benchmark"}, "prompt_source": {"const": "template"}},
                "required": ["kind"],
            },
            "then": {
                "properties": {"standard_prompt_config": nonempty_string},
                "required": ["standard_prompt_config"],
            },
        },
        {
            "if": {"properties": {"prompt_source": {"const": "prepared"}}, "required": ["prompt_source"]},
            "then": {"properties": {"standard_prompt_config": {"type": "null"}}},
        },
        {
            "if": {
                "properties": {"prompt_source": {"enum": ["prepared", "agent"]}},
                "required": ["prompt_source"],
            },
            "then": {
                "properties": {
                    "datasets": {"items": {"properties": {"prompt_config": {"type": "null"}}}},
                },
            },
        },
        *(requires(profile, fields) for profile, fields in _PROFILE_REQUIRED_FIELDS.items() if fields),
        {
            "if": {
                "properties": {"integration_profile": {"const": IntegrationProfile.EXTERNAL_ROLLOUT_DRIVER.value}},
                "required": ["integration_profile"],
            },
            "else": {"properties": {"rollout_driver": {"type": "null"}}},
        },
    ]


class EnvironmentManifest(CatalogMetadata):
    """Authored metadata plus a read-only mirror of the resolved Gym composition."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_default=True,
        title="NeMo Gym Environment Manifest",
        json_schema_extra={"allOf": _profile_schema_conditions()},
    )

    name: NonEmptyString
    version: NonEmptyString = Field(
        description="Version of the resolved composition; Semantic Versioning is recommended."
    )
    experimental: bool = Field(
        default=True,
        description="Manual experimental flag; false does not imply certificate-backed validation.",
    )
    kind: EnvironmentKind
    integration_profile: IntegrationProfile
    domain: Domain
    description: NonEmptyString
    modality: list[Modality] = Field(
        min_length=1,
        json_schema_extra={"uniqueItems": True},
        description="Every kind of input the model receives: text, image, audio or video.",
    )
    licensing: License = Field(
        default="unknown",
        description="SPDX license expression, internal, proprietary, or unknown.",
    )
    authors: list[NonEmptyString] = Field(min_length=1, json_schema_extra={"uniqueItems": True})
    maintainers: list[GitHubLogin] | None = Field(
        default=None,
        min_length=1,
        json_schema_extra={"uniqueItems": True},
        description="GitHub logins of the people who maintain the environment now.",
    )
    capabilities: list[ListedCapability] | Literal["unknown"] | None = Field(
        default=None,
        json_schema_extra={"uniqueItems": True},
        description=(
            "Skills the environment exercises, from the capability taxonomy, each written <capability> or "
            "<capability>/<specialization>, for example coding/code_generation. The first entry is the main "
            "capability. By convention its top level (the part before the slash) is the environment's coarse "
            "category, which readers and tools such as catalogs can group by; `gym list` groups by `domain`. An "
            "empty list when none applies, or unknown."
        ),
    )
    domains: list[ListedDomain] | Literal["unknown"] | None = Field(
        default=None,
        json_schema_extra={"uniqueItems": True},
        description=(
            "Fields of expertise the tasks need, from the domain list, with the main domain first; an empty "
            "list when none applies, or unknown."
        ),
    )
    overlaps_with: list[NonEmptyString] | None = Field(
        default=None,
        min_length=1,
        json_schema_extra={"uniqueItems": True},
        description=(
            "Benchmarks that training on this environment would invalidate, for example because their tasks overlap "
            "with its data."
        ),
    )
    primary_metric: NonEmptyString | None = Field(
        default=None,
        description=(
            "The headline score: its exact key in the run's aggregate metrics, such as mean/reward or "
            "pass@1[avg-of-4]/accuracy, not a display label; unknown when it hasn't been established."
        ),
    )
    requirements: ManifestRequirements | None = None
    reward: Reward
    determinism: Determinism = Determinism.UNKNOWN

    config_path: NonEmptyString = Field(default="config.yaml", description="Config path relative to the manifest.")
    harbor_target: NonEmptyString | None = Field(
        default=None,
        description="Harbor task folder, entry or reference the config's harbor_target names; its tasks are the rows.",
    )
    dataset_owner: NonEmptyString | None = None
    resources_server: NonEmptyString | None
    agent_server: NonEmptyString
    datasets: list[ManifestDataset] = Field(
        default_factory=list, description="Required unless harbor_target is set, whose tasks are the rows."
    )
    model_server: NonEmptyString | None = None
    rollout_driver: PythonCallable | None = None
    grading_mode: NonEmptyString | None = None

    session_model: SessionModel | None = None
    state: EnvironmentState | None = None
    sandbox: NonEmptyString | None = None
    canonical_split: NonEmptyString | None = None
    prompt_source: PromptSource = PromptSource.TEMPLATE
    standard_prompt_config: NonEmptyString | None = Field(
        default=None,
        description="Required for template benchmarks; informational agent template; absent for prepared prompts.",
    )
    adopted_from: AdoptedFrom | None = None
    lifecycle: Lifecycle = Lifecycle.ACTIVE

    @field_validator("modality", mode="before")
    @classmethod
    def read_modality_text(cls, value: object) -> object:
        """Read a manifest written before ``modality`` was a list; ``gym env validate`` asks for the list."""
        legacy = legacy_modality(value)
        return value if legacy is None else legacy

    @model_validator(mode="after")
    def validate_contract(self) -> "EnvironmentManifest":
        missing = [
            field for field in _PROFILE_REQUIRED_FIELDS[self.integration_profile] if getattr(self, field) is None
        ]
        if self.harbor_target is None and not self.datasets:
            missing.append("datasets")
        if self.kind == EnvironmentKind.BENCHMARK:
            missing.extend(field for field in _BENCHMARK_REQUIRED_FIELDS if getattr(self, field) is None)
            if self.prompt_source == PromptSource.TEMPLATE and self.standard_prompt_config is None:
                missing.append("standard_prompt_config")
        if missing:
            raise ValueError("manifest requires: " + ", ".join(dict.fromkeys(missing)))
        if self.harbor_target is not None:
            if self.datasets:
                raise ValueError("a manifest with harbor_target declares no datasets: its rows are the target's tasks")
            if self.prompt_source == PromptSource.TEMPLATE:
                raise ValueError(
                    "a manifest with harbor_target needs prompt_source prepared or agent: "
                    "its rows carry each task's instruction"
                )
        if self.prompt_source == PromptSource.PREPARED and self.standard_prompt_config is not None:
            raise ValueError("standard_prompt_config is forbidden for prepared prompts")
        if self.prompt_source != PromptSource.TEMPLATE and any(
            dataset.prompt_config is not None for dataset in self.datasets
        ):
            raise ValueError("dataset.prompt_config is only valid for template prompts")
        if self.integration_profile != IntegrationProfile.EXTERNAL_ROLLOUT_DRIVER and self.rollout_driver is not None:
            raise ValueError("rollout_driver is only valid for the external-rollout-driver profile")
        names = [dataset.name for dataset in self.datasets]
        if len(names) != len(set(names)):
            raise ValueError("dataset names must be unique")
        if (
            self.kind == EnvironmentKind.BENCHMARK
            and self.harbor_target is None
            and not any(dataset.type == DatasetKind.BENCHMARK for dataset in self.datasets)
        ):
            raise ValueError("a benchmark manifest requires a benchmark dataset")
        return self


class ManifestError(ConfigError):
    """A manifest could not be read, parsed, or validated."""


def resolve_manifest_config_path(manifest_path: str | Path, manifest: EnvironmentManifest) -> Path:
    """Resolve a relative config without leaving its benchmarks/environments tree.

    Standalone manifests are confined to their own directory. Resolve symlinks
    before checking containment so a linked config cannot escape the catalog.
    """
    path = Path(manifest_path).absolute()
    config_path = Path(manifest.config_path)
    if config_path.is_absolute():
        raise ManifestError(f"Manifest '{path}' config_path must be relative.")
    catalog = next((parent for parent in path.parents if parent.name in {"benchmarks", "environments"}), path.parent)
    resolved = (path.parent / config_path).resolve()
    if not resolved.is_relative_to(catalog.resolve()):
        raise ManifestError(f"Manifest '{path}' config_path escapes catalog tree '{catalog}'.")
    return resolved


def _validation_error(path: Path, error: ValidationError) -> ManifestError:
    issues = []
    for item in error.errors(include_url=False, include_context=False, include_input=False):
        location = ".".join(str(part) for part in item["loc"]) or "manifest"
        issues.append(f"  - {location}: {item['msg']}")
    return ManifestError(f"Invalid environment manifest '{path}':\n" + "\n".join(issues))


def load_manifest(path: str | Path) -> EnvironmentManifest:
    manifest_path = Path(path)
    try:
        data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ManifestError(f"Environment manifest '{manifest_path}' was not found.") from error
    except (OSError, UnicodeError) as error:
        raise ManifestError(f"Could not read environment manifest '{manifest_path}': {error}") from error
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ManifestError(f"Malformed YAML in environment manifest '{manifest_path}'{location}.") from error
    if not isinstance(data, dict):
        raise ManifestError(f"Invalid environment manifest '{manifest_path}': expected a YAML mapping.")
    try:
        return EnvironmentManifest.model_validate(data)
    except ValidationError as error:
        raise _validation_error(manifest_path, error) from error


def dump_manifest(manifest: EnvironmentManifest | Mapping[str, Any]) -> str:
    if not isinstance(manifest, EnvironmentManifest):
        try:
            manifest = EnvironmentManifest.model_validate(manifest)
        except ValidationError as error:
            raise _validation_error(Path("<memory>"), error) from error
    data = manifest.model_dump(mode="json", exclude_none=True)
    # Keep existing scaffold/sync output stable; extensions are authored only when needed.
    if manifest.config_path == "config.yaml":
        data.pop("config_path")
    if manifest.prompt_source == PromptSource.TEMPLATE:
        data.pop("prompt_source")
    # Required nullable composition fields must survive a load/dump round trip.
    data["resources_server"] = manifest.resources_server
    return yaml.safe_dump(
        data,
        sort_keys=False,
        allow_unicode=True,
    )


def manifest_json_schema() -> dict[str, Any]:
    schema = EnvironmentManifest.model_json_schema(mode="validation")
    return {
        "$schema": JSON_SCHEMA_DIALECT,
        "$id": MANIFEST_SCHEMA_ID,
        **schema,
    }
