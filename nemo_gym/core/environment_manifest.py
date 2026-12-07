# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed contract for an environment ``manifest.yaml``."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal, Mapping, NamedTuple

import yaml
from packaging.licenses import InvalidLicenseExpression, canonicalize_license_expression
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictBool,
    StringConstraints,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from nemo_gym.config.config_types import ConfigError, Domain
from nemo_gym.utils.text import did_you_mean


JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
MANIFEST_SCHEMA_ID = "environment-manifest.schema.json"
_PRIVATE_LICENSE_VALUES = frozenset({"internal", "proprietary", "unknown"})
SOURCE_PATTERN = r"^(?:(?:https?|ssh|git|file)://\S+|[^@\s]+@[^:\s]+:\S+)$"
CALLABLE_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
# A GitHub login, optionally followed by the underscore and the 3- to 8-character shortcode that GitHub appends to a
# managed user's login (`mona-cat_octo`). Either way a login is at most 39 characters.
GITHUB_LOGIN_PATTERN = r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})(?:_[A-Za-z0-9]{3,8})?$"
GITHUB_LOGIN_MAX_LENGTH = 39
# A yes-or-no answer that an author can also give as "unknown": the value hasn't been established. An absent field
# means the manifest doesn't state it. Strict, so Gym accepts the same values as the JSON Schema; YAML still reads a
# bare `yes` or `no` as a boolean.
BoolOrUnknown = StrictBool | Literal["unknown"]

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
License = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Source = Annotated[str, StringConstraints(strip_whitespace=True, pattern=SOURCE_PATTERN)]
GitRef = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\s]+$")]
PythonCallable = Annotated[str, StringConstraints(strip_whitespace=True, pattern=CALLABLE_PATTERN)]
GitHubLogin = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=GITHUB_LOGIN_MAX_LENGTH, pattern=GITHUB_LOGIN_PATTERN),
]

CAPABILITIES_AND_DOMAINS_PATH = Path(__file__).parents[1] / "environment" / "capabilities_and_domains.yaml"


class _CapabilitiesAndDomains(NamedTuple):
    capability_taxonomy_version: str
    domain_list_version: str
    # Each capability with its specializations, in the file's order.
    capabilities: Mapping[str, tuple[str, ...]]
    domains: tuple[str, ...]

    def capability_names(self) -> list[str]:
        """Every value `capabilities` accepts: each capability, followed by `<capability>/<specialization>`."""
        return [
            name
            for capability, specializations in self.capabilities.items()
            for name in (capability, *(f"{capability}/{specialization}" for specialization in specializations))
        ]


@cache
def _capabilities_and_domains() -> _CapabilitiesAndDomains:
    """The capability taxonomy and domain list, read once from :data:`CAPABILITIES_AND_DOMAINS_PATH`."""
    data = yaml.safe_load(CAPABILITIES_AND_DOMAINS_PATH.read_text(encoding="utf-8"))
    return _CapabilitiesAndDomains(
        capability_taxonomy_version=data["capability_taxonomy_version"],
        domain_list_version=data["domain_list_version"],
        capabilities={name: tuple(body["specializations"]) for name, body in data["capabilities"].items()},
        domains=tuple(data["domains"]),
    )


def _check_capability(value: str) -> str:
    lists = _capabilities_and_domains()
    capability, slash, specialization = value.partition("/")
    specializations = lists.capabilities.get(capability)
    if specializations is not None and (not slash or specialization in specializations):
        return value
    if specializations is not None:
        raise ValueError(
            f"'{specialization}' is not a specialization of '{capability}' in the capability taxonomy "
            f"({lists.capability_taxonomy_version}). Its specializations are: {', '.join(specializations)}."
        )
    raise ValueError(
        f"'{value}' is not in the capability taxonomy ({lists.capability_taxonomy_version}); write "
        f"<capability> or <capability>/<specialization>.{did_you_mean(value, lists.capability_names())} "
        "The values are listed in nemo_gym/environment/capabilities_and_domains.yaml."
    )


def _check_domain(value: str) -> str:
    lists = _capabilities_and_domains()
    if value in lists.domains:
        return value
    raise ValueError(
        f"'{value}' is not in the domain list ({lists.domain_list_version}).{did_you_mean(value, lists.domains)} "
        "The values are listed in nemo_gym/environment/capabilities_and_domains.yaml."
    )


def _list_capabilities(schema: dict[str, Any]) -> None:
    schema["enum"] = _capabilities_and_domains().capability_names()


def _list_domains(schema: dict[str, Any]) -> None:
    schema["enum"] = list(_capabilities_and_domains().domains)


# Items are checked by EnvironmentManifest.validate_listed_values once the field is known to be a list, so a bad
# item gives one error rather than one per branch of `list | "unknown"`. The schema lists the values for editors.
# The lists are read when a manifest is first validated or the schema is built, not when this module is imported.
ListedCapability = Annotated[str, Field(json_schema_extra=_list_capabilities)]
ListedDomain = Annotated[str, Field(json_schema_extra=_list_domains)]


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


class _ManifestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_default=True)


class Reward(_ManifestModel):
    range: tuple[FiniteFloat, FiniteFloat] = Field(description="Inclusive lower and upper reward endpoints.")
    higher_is_better: bool

    @model_validator(mode="after")
    def validate_range(self) -> "Reward":
        if self.range[0] > self.range[1]:
            raise ValueError("reward.range must be ordered with lower <= upper")
        return self


class EvaluationReward(_ManifestModel):
    """Benchmark evaluation without optimization bounds or an overall direction."""

    mode: Literal["evaluation_only"]


class ManifestDataset(_ManifestModel):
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


class AdoptedFrom(_ManifestModel):
    source: Source
    ref: GitRef
    reconciled: date


class ManifestRequirements(_ManifestModel):
    """What a run needs beyond the model under test. Each field also takes "unknown"."""

    gpu: BoolOrUnknown | None = Field(
        default=None,
        description="Whether the environment itself needs a GPU, for example to score answers.",
    )
    # The same words as a Harbor task's `network_mode`, so a cluster with restricted egress can tell an environment
    # that calls a few named services, which it can allowlist, from one that needs the open internet.
    network: Literal["no-network", "allowlist", "public", "unknown"] | None = Field(
        default=None,
        description=(
            "Outbound network access a run needs: no-network; allowlist (only specific services, such as a search "
            "API or a hosted judge model); or public (the open internet, for example browsing or downloads)."
        ),
    )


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


class EnvironmentManifest(_ManifestModel):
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
    reward: Reward | EvaluationReward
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

    @field_validator("authors", "maintainers", "capabilities", "domains", "overlaps_with", "modality")
    @classmethod
    def validate_unique_items(cls, value: list[str] | str | None, info: ValidationInfo) -> list[str] | str | None:
        if isinstance(value, list) and len(value) != len(set(value)):
            raise ValueError(f"{info.field_name} must be unique")
        return value

    @field_validator("capabilities", "domains")
    @classmethod
    def validate_listed_values(cls, value: list[str] | str | None, info: ValidationInfo) -> list[str] | str | None:
        if not isinstance(value, list):
            return value
        check = _check_capability if info.field_name == "capabilities" else _check_domain
        for item in value:
            if item == "unknown":
                raise ValueError(
                    f"unknown is the whole value, as in `{info.field_name}: unknown`, not an item in a list; "
                    "an empty list means none applies"
                )
            check(item)
        return value

    @field_validator("licensing")
    @classmethod
    def validate_licensing(cls, value: str) -> str:
        if value in _PRIVATE_LICENSE_VALUES:
            return value
        try:
            return canonicalize_license_expression(value)
        except InvalidLicenseExpression as error:
            raise ValueError(
                "licensing must be an SPDX license expression, internal, proprietary, or unknown"
            ) from error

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


def validate_manifest_location(manifest_path: Path, manifest: EnvironmentManifest) -> None:
    catalog = next(
        (parent for parent in manifest_path.resolve().parents if parent.name in {"environments", "benchmarks"}),
        None,
    )
    catalog_name = manifest_path.parent.relative_to(catalog).as_posix() if catalog else manifest_path.parent.name
    if manifest.name != catalog_name:
        raise ManifestError(
            f"Manifest identity name '{manifest.name}' does not match its catalog path '{catalog_name}'."
        )
    expected_kind = {
        "environments": EnvironmentKind.ENVIRONMENT,
        "benchmarks": EnvironmentKind.BENCHMARK,
    }.get(catalog.name if catalog else None)
    if expected_kind is not None and manifest.kind != expected_kind:
        raise ManifestError(
            f"Manifest kind '{manifest.kind.value}' does not match its location under '{catalog.name}/'."
        )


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
