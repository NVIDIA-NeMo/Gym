# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selection fields and validation shared by catalog entries and task folders."""

from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal, Mapping, NamedTuple

import yaml
from packaging.licenses import InvalidLicenseExpression, canonicalize_license_expression
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, ValidationInfo, field_validator

from nemo_gym.utils.text import did_you_mean


_PRIVATE_LICENSE_VALUES = frozenset({"internal", "proprietary", "unknown"})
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
GitHubLogin = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=GITHUB_LOGIN_MAX_LENGTH, pattern=GITHUB_LOGIN_PATTERN),
]

CAPABILITIES_AND_DOMAINS_PATH = Path(__file__).resolve().parents[1] / "environment" / "capabilities_and_domains.yaml"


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


# Items are checked by CatalogMetadata.validate_listed_values once the field is known to be a list, so a bad
# item gives one error rather than one per branch of `list | "unknown"`. The schema lists the values for editors.
# The lists are read when a manifest is first validated or the schema is built, not when this module is imported.
ListedCapability = Annotated[str, Field(json_schema_extra=_list_capabilities)]
ListedDomain = Annotated[str, Field(json_schema_extra=_list_domains)]


class CatalogModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_default=True)


class ManifestRequirements(CatalogModel):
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


class CatalogMetadata(CatalogModel):
    """Shared validation for selection fields on environments and tasksets."""

    @field_validator(
        "authors", "maintainers", "capabilities", "domains", "overlaps_with", "modality", check_fields=False
    )
    @classmethod
    def validate_unique_items(cls, value: list[str] | str | None, info: ValidationInfo) -> list[str] | str | None:
        if isinstance(value, list) and len(value) != len(set(value)):
            raise ValueError(f"{info.field_name} must be unique")
        return value

    @field_validator("capabilities", "domains", check_fields=False)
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

    @field_validator("licensing", check_fields=False)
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
