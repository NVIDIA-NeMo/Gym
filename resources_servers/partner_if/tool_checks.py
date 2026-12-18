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
"""Deterministic checks of new calls against the task's advertised functions."""

from typing import TYPE_CHECKING

from jsonschema.exceptions import SchemaError
from jsonschema.protocols import Validator
from jsonschema.validators import validator_for
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import specification_with

from resources_servers.partner_if.evidence import EvidenceUnavailable


if TYPE_CHECKING:
    from resources_servers.partner_if.checks import CheckContext


SINGLE_ADVERTISED_TOOL_CALL = "single_advertised_tool_call_v1"


class InvalidAdvertisedToolRegistry(EvidenceUnavailable):
    """The advertised functions cannot be used to score the candidate."""


def _check_references(schema: dict, validator: type) -> None:
    """Resolve schema references without traversing instance data or retrieving URLs."""
    specification = specification_with(
        validator.META_SCHEMA["$id"] if "$id" in validator.META_SCHEMA else validator.META_SCHEMA["id"]
    )
    resource = Resource.from_contents(schema, default_specification=specification)
    registry = Registry().with_resource("", resource).crawl()
    pending = [(resource, registry.resolver().in_subresource(resource))]
    visited = set()
    while pending:
        current, resolver = pending.pop()
        if id(current.contents) in visited:
            continue
        visited.add(id(current.contents))
        validator.check_schema(current.contents)
        if isinstance(current.contents, dict):
            dialect = validator_for(current.contents, default=validator)
            dialect.check_schema(current.contents)
            for keyword in ("$ref", "$dynamicRef", "$recursiveRef"):
                if keyword in dialect.VALIDATORS and keyword in current.contents:
                    resolved = resolver.lookup(current.contents[keyword])
                    target = Resource.from_contents(resolved.contents, default_specification=specification)
                    pending.append((target, resolved.resolver))
        pending.extend((child, resolver.in_subresource(child)) for child in current.subresources())


def advertised_tool_validators(tools: list[dict]) -> dict[str, Validator]:
    """Validate the entire advertised registry and prepare its offline argument validators."""
    if not tools:
        raise InvalidAdvertisedToolRegistry("The advertised function registry is missing")
    validators = {}
    for tool in tools:
        name = tool.get("name")
        schema = tool.get("parameters")
        if (
            tool.get("type") != "function"
            or not isinstance(name, str)
            or not name
            or name in validators
            or not isinstance(schema, dict)
        ):
            raise InvalidAdvertisedToolRegistry("Expected unique named functions with JSON parameter schemas")
        try:
            validator = validator_for(schema)
            validator.check_schema(schema)
            _check_references(schema, validator)
        except SchemaError as error:
            raise InvalidAdvertisedToolRegistry("The advertised function has an invalid parameter schema") from error
        except Unresolvable as error:
            raise InvalidAdvertisedToolRegistry(
                "The advertised parameter schema contains an unresolved reference"
            ) from error
        except RecursionError as error:
            raise InvalidAdvertisedToolRegistry(
                "The advertised parameter schema exceeded the validator recursion limit"
            ) from error
        # Dataset schemas may use local references, but must never fetch remote resources while grading.
        validators[name] = validator(schema, registry=Registry())
    return validators


def single_advertised_tool_call(context: "CheckContext") -> tuple[bool, str]:
    """Require one call to an advertised function with schema-valid object arguments.

    The adapter keeps supplied history in context and newly emitted calls in trajectory.
    Code strings are data: neither their syntax nor their execution is assessed here.
    """
    evidence = context.evidence
    if evidence.trajectory_error:
        raise EvidenceUnavailable(evidence.trajectory_error)
    validators = advertised_tool_validators(evidence.tools)
    calls = [event for event in evidence.trajectory if event.kind == "tool_call"]
    if len(calls) != 1:
        return False, f"Expected exactly one new function call; received {len(calls)}"
    call = calls[0]
    if call.tool_name not in validators:
        return False, "The new function call names a function absent from the advertised registry"
    if not isinstance(call.arguments, dict):
        return False, "Function arguments must be a JSON object"
    try:
        valid = validators[call.tool_name].is_valid(call.arguments)
    except Unresolvable as error:
        raise EvidenceUnavailable("The advertised parameter schema contains an unresolved reference") from error
    except RecursionError as error:
        raise EvidenceUnavailable("The advertised parameter schema exceeded the validator recursion limit") from error
    if not valid:
        return False, "Function arguments do not satisfy the advertised JSON parameter schema"
    return True, "Exactly one new call to an advertised function with schema-valid arguments"
