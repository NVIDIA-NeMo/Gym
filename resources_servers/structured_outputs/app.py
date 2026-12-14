# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import csv
import io
import json
import re
import tomllib
from collections import defaultdict
from enum import StrEnum
from statistics import mean
from typing import Any, Dict, List, Literal, Optional, Tuple

import xmltodict
import yaml
from fastapi import FastAPI
from openapi_schema_validator import validate as validate_against_schema_openapi

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)


# [CUSTOM] ifstruct's JSON-as-YAML rule (domyn-evals suites/ifstruct/ifstruct/validator.py).
def _contains_flow_mapping(node: yaml.nodes.Node) -> bool:
    """True if any non-empty mapping in the tree is flow style ({...}).

    Flow sequences of scalars ([a, b]) and the empty mapping ({}) are idiomatic YAML; ifstruct also
    rejects {}, but it is the only way to write an empty object.
    """
    if isinstance(node, yaml.MappingNode):
        if node.flow_style and node.value:
            return True
        return any(_contains_flow_mapping(k) or _contains_flow_mapping(v) for k, v in node.value)
    if isinstance(node, yaml.SequenceNode):
        return any(_contains_flow_mapping(item) for item in node.value)
    return False


def is_flow_style_yaml(content: str) -> bool:
    """True if a YAML answer is really JSON: a flow-style root collection or any flow-style mapping."""
    try:
        root = yaml.compose(content, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, RecursionError):
        return False
    if root is None:
        return False
    return getattr(root, "flow_style", None) is True or _contains_flow_mapping(root)


# [CUSTOM] Markdown code fences, following ifstruct (domyn-evals suites/ifstruct): a fence is optional unless
# the row requires or forbids one, and a language tag must match the requested format. The whole answer
# must be the one fenced block; text outside it is not stripped and fails to parse.
FENCE_RE = re.compile(r"\A```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)\n?[ \t]*```\Z", re.S)
FENCE_LANGUAGES = {
    "json": {"json"},
    "yaml": {"yaml", "yml"},
    "xml": {"xml"},
    "toml": {"toml"},
    "csv": {"csv"},
}
# Wording the training prompts use to forbid fences (C3 mix: 6,380 of 53,111 text-mode rows).
NO_FENCE_RE = re.compile(
    r"must not be in markdown|without styling it in backticks|not in ```[a-z]*``` format|"
    r"no markdown fenc|without markdown fenc",
    re.I,
)


class _Yaml12CoreLoader(yaml.SafeLoader):
    """[CUSTOM] SafeLoader with YAML 1.2 core-schema implicit types: no timestamps, no base-60 numbers, and only
    true/false (any case) as booleans. Everything else that PyYAML would coerce stays a string."""


_Yaml12CoreLoader.yaml_implicit_resolvers = {
    first: [(tag, regexp) for tag, regexp in resolvers if tag not in (
        "tag:yaml.org,2002:timestamp", "tag:yaml.org,2002:bool", "tag:yaml.org,2002:int", "tag:yaml.org,2002:float")]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Yaml12CoreLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)
_Yaml12CoreLoader.add_implicit_resolver(
    "tag:yaml.org,2002:int", re.compile(r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$"), list("-+0123456789")
)
_Yaml12CoreLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"),
    list("-+.0123456789"),
)
def _yaml12_int(loader: yaml.SafeLoader, node: yaml.nodes.ScalarNode) -> int:
    text = loader.construct_scalar(node)
    if text[:2] in ("0o", "0x"):
        return int(text, 0)
    return int(text, 10)  # "007" is 7 in YAML 1.2 (int(text, 0) rejects leading zeros)


_Yaml12CoreLoader.add_constructor("tag:yaml.org,2002:int", _yaml12_int)


# Keywords whose value is one schema, or a list / map of schemas: strictify walks only into these, never into
# a `properties` map itself (a property may be named "properties", "items", ...).
_SUBSCHEMA = ("items", "additionalItems", "not", "if", "then", "else", "contains", "propertyNames",
              "unevaluatedItems", "unevaluatedProperties")
_SUBSCHEMA_LISTS = ("allOf", "anyOf", "oneOf", "prefixItems")
_SUBSCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")


def split_code_fence(text: str) -> Optional[Tuple[str, str]]:
    """(language tag, body) if the text is exactly one fenced block, else None."""
    match = FENCE_RE.match(text)
    return (match.group(1).lower(), match.group(2)) if match else None


def prompt_forbids_code_fence(responses_create_params: Any) -> bool:
    messages = (responses_create_params or {}).get("input") or []
    if isinstance(messages, str):
        return bool(NO_FENCE_RE.search(messages))
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            parts = [content]
        else:
            parts = [part.get("text") or "" for part in content or [] if isinstance(part, dict)]
        if any(NO_FENCE_RE.search(part) for part in parts):
            return True
    return False


class StructuredOutputsResourcesServerConfig(BaseResourcesServerConfig):
    xml_coerce_types: bool = True
    # [CUSTOM] Fixes from the 2026-12 code+IF environment audit. honor_nullable and yaml_core_schema are on by default
    # (false restores the old grading); keep_schema_required is opt-in, because upstream grades strictly by design
    # (every property required, as tests/test_app.py checks). With honor_nullable on, strictify always takes the
    # corrected walk, which no longer corrupts a schema with a property named "properties".
    # keep_schema_required: grade against the `required` lists of the schema the prompt shows. strictify_schema
    # used to make every property required, so leaving out a field the prompt marks optional scored 0 (2,237 of
    # 4,131 SO rows have optional fields). additionalProperties is still set to false. Also stops strictify from
    # walking into a `properties` map, which corrupted schemas with a property named "properties".
    keep_schema_required: bool = False
    # honor_nullable: OAS 3.0 `nullable: true` (also the string "true") allows null. The validator is OAS 3.1,
    # which ignores `nullable`, so a schema the prompt shows as nullable rejected null.
    honor_nullable: bool = True
    # yaml_core_schema: parse YAML with YAML 1.2 core rules. yaml.safe_load is YAML 1.1: an unquoted date
    # becomes a date object, `15:00` the integer 900 and `yes` a boolean, so `type: string` fails.
    yaml_core_schema: bool = True


class SchemaType(StrEnum):
    JSON = "json"
    YAML = "yaml"
    XML = "xml"
    TOML = "toml"
    CSV = "csv"


class StructuredOutputsVerifyRequest(BaseVerifyRequest):
    schema_str: str
    schema_type: SchemaType = SchemaType.JSON
    problem_type: Optional[str] = None
    schema_repr: Optional[str] = None
    source_format: Optional[str] = None
    num_turns: Optional[int] = None
    source_record_id: Optional[str] = None
    response_mode: Optional[str] = "text"
    tool_name: Optional[str] = None
    tool_schema_mode: Optional[str] = None
    tool_payload_key: Optional[str] = None
    tool_choice: Optional[str] = None
    parallel_tool_calls: Optional[bool] = None
    source_schema_type: Optional[str] = None
    num_tools: Optional[int] = None
    num_distractors: Optional[int] = None
    has_distractors: Optional[bool] = None
    instruction_layout: Optional[str] = None
    instruction_detail_level: Optional[str] = None
    system_instruction_style: Optional[str] = None
    tool_name_style: Optional[str] = None
    distractor_style: Optional[str] = None
    tool_union_mode: Optional[str] = None
    # [CUSTOM] Markdown code fence policy for text answers; None = "forbidden" if the prompt says so
    # (see NO_FENCE_RE), else "optional".
    code_block: Optional[Literal["required", "optional", "forbidden"]] = None


class StructuredOutputsVerifyResponse(BaseVerifyResponse):
    schema_str: str
    schema_type: SchemaType
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    problem_type: Optional[str] = None
    schema_repr: Optional[str] = None
    source_format: Optional[str] = None
    num_turns: Optional[int] = None
    source_record_id: Optional[str] = None
    response_mode: Optional[str] = "text"
    tool_name: Optional[str] = None
    tool_schema_mode: Optional[str] = None
    tool_payload_key: Optional[str] = None
    tool_choice: Optional[str] = None
    parallel_tool_calls: Optional[bool] = None
    source_schema_type: Optional[str] = None
    num_tools: Optional[int] = None
    num_distractors: Optional[int] = None
    has_distractors: Optional[bool] = None
    instruction_layout: Optional[str] = None
    instruction_detail_level: Optional[str] = None
    system_instruction_style: Optional[str] = None
    tool_name_style: Optional[str] = None
    distractor_style: Optional[str] = None
    tool_union_mode: Optional[str] = None
    # [CUSTOM] Markdown code fence policy for text answers; None = "forbidden" if the prompt says so
    # (see NO_FENCE_RE), else "optional".
    code_block: Optional[Literal["required", "optional", "forbidden"]] = None


class StructuredOutputsResourcesServer(SimpleResourcesServer):
    config: StructuredOutputsResourcesServerConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        return app

    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        by_fmt: Dict[str, List[float]] = defaultdict(list)
        by_problem: Dict[str, List[float]] = defaultdict(list)
        by_repr: Dict[str, List[float]] = defaultdict(list)
        by_response_mode: Dict[str, List[float]] = defaultdict(list)
        by_tool_schema_mode: Dict[str, List[float]] = defaultdict(list)
        by_tool_choice: Dict[str, List[float]] = defaultdict(list)
        by_parallel_tool_calls: Dict[str, List[float]] = defaultdict(list)
        by_num_tools: Dict[str, List[float]] = defaultdict(list)
        by_has_distractors: Dict[str, List[float]] = defaultdict(list)
        by_instruction_layout: Dict[str, List[float]] = defaultdict(list)
        by_instruction_detail_level: Dict[str, List[float]] = defaultdict(list)
        by_system_instruction_style: Dict[str, List[float]] = defaultdict(list)
        by_tool_name_style: Dict[str, List[float]] = defaultdict(list)
        by_distractor_style: Dict[str, List[float]] = defaultdict(list)
        by_tool_union_mode: Dict[str, List[float]] = defaultdict(list)

        for rollouts in tasks:
            for r in rollouts:
                reward = r.get("reward", 0.0)
                by_fmt[r.get("schema_type", "unknown")].append(reward)
                pt = r.get("problem_type")
                if pt:
                    by_problem[pt].append(reward)
                sr = r.get("schema_repr")
                if sr:
                    by_repr[sr].append(reward)
                response_mode = r.get("response_mode")
                if response_mode:
                    by_response_mode[response_mode].append(reward)
                tool_schema_mode = r.get("tool_schema_mode")
                if tool_schema_mode:
                    by_tool_schema_mode[tool_schema_mode].append(reward)
                tool_choice = r.get("tool_choice")
                if tool_choice:
                    by_tool_choice[tool_choice].append(reward)
                parallel_tool_calls = r.get("parallel_tool_calls")
                if parallel_tool_calls is not None:
                    by_parallel_tool_calls[str(bool(parallel_tool_calls)).lower()].append(reward)
                num_tools = r.get("num_tools")
                if num_tools is not None:
                    by_num_tools[str(num_tools)].append(reward)
                has_distractors = r.get("has_distractors")
                if has_distractors is not None:
                    by_has_distractors[str(bool(has_distractors)).lower()].append(reward)
                instruction_layout = r.get("instruction_layout")
                if instruction_layout:
                    by_instruction_layout[instruction_layout].append(reward)
                instruction_detail_level = r.get("instruction_detail_level")
                if instruction_detail_level:
                    by_instruction_detail_level[instruction_detail_level].append(reward)
                system_instruction_style = r.get("system_instruction_style")
                if system_instruction_style:
                    by_system_instruction_style[system_instruction_style].append(reward)
                tool_name_style = r.get("tool_name_style")
                if tool_name_style:
                    by_tool_name_style[tool_name_style].append(reward)
                distractor_style = r.get("distractor_style")
                if distractor_style:
                    by_distractor_style[distractor_style].append(reward)
                tool_union_mode = r.get("tool_union_mode")
                if tool_union_mode:
                    by_tool_union_mode[tool_union_mode].append(reward)

        metrics = {f"mean/reward_{k}": mean(v) for k, v in by_fmt.items() if v}
        metrics.update({f"mean/reward_{k}": mean(v) for k, v in by_problem.items() if v})
        metrics.update({f"mean/reward_repr_{k}": mean(v) for k, v in by_repr.items() if v})
        metrics.update({f"mean/reward_response_mode_{k}": mean(v) for k, v in by_response_mode.items() if v})
        metrics.update({f"mean/reward_tool_schema_mode_{k}": mean(v) for k, v in by_tool_schema_mode.items() if v})
        metrics.update({f"mean/reward_tool_choice_{k}": mean(v) for k, v in by_tool_choice.items() if v})
        metrics.update(
            {f"mean/reward_parallel_tool_calls_{k}": mean(v) for k, v in by_parallel_tool_calls.items() if v}
        )
        metrics.update({f"mean/reward_num_tools_{k}": mean(v) for k, v in by_num_tools.items() if v})
        metrics.update({f"mean/reward_has_distractors_{k}": mean(v) for k, v in by_has_distractors.items() if v})
        metrics.update({f"mean/reward_instruction_layout_{k}": mean(v) for k, v in by_instruction_layout.items() if v})
        metrics.update(
            {f"mean/reward_instruction_detail_level_{k}": mean(v) for k, v in by_instruction_detail_level.items() if v}
        )
        metrics.update(
            {f"mean/reward_system_instruction_style_{k}": mean(v) for k, v in by_system_instruction_style.items() if v}
        )
        metrics.update({f"mean/reward_tool_name_style_{k}": mean(v) for k, v in by_tool_name_style.items() if v})
        metrics.update({f"mean/reward_distractor_style_{k}": mean(v) for k, v in by_distractor_style.items() if v})
        metrics.update({f"mean/reward_tool_union_mode_{k}": mean(v) for k, v in by_tool_union_mode.items() if v})
        return metrics

    async def verify(self, body: StructuredOutputsVerifyRequest) -> StructuredOutputsVerifyResponse:
        schema_type = body.schema_type
        schema_str = body.schema_str

        if schema_type not in list(SchemaType):
            raise NotImplementedError(f"SchemaType must be one of {list(SchemaType)}, got {schema_type} !")

        if body.response_mode == "tool_call":
            response_obj, error_type, error_message = self.extract_tool_call_payload(body)
            if error_type is not None:
                return StructuredOutputsVerifyResponse(
                    **body.model_dump(), reward=0.0, error_type=error_type, error_message=error_message
                )

            reward, error_type, error_message = self.evaluate_structured_object_response(schema_str, response_obj)
            return StructuredOutputsVerifyResponse(
                **body.model_dump(), reward=reward, error_type=error_type, error_message=error_message
            )

        # get model generation.
        assistant_responses = []
        for output_item in body.response.output:
            if output_item.type != "message":
                continue

            for content_item in output_item.content:
                if content_item.type != "output_text":
                    continue

                assistant_responses.append(content_item.text)
        response_text = "".join(assistant_responses)

        code_block = body.code_block
        if code_block is None:
            params = body.responses_create_params
            params = params.model_dump() if hasattr(params, "model_dump") else params
            code_block = "forbidden" if prompt_forbids_code_fence(params) else "optional"
        reward, error_type, error_message = self.evaluate_structured_output_response(
            schema_type, schema_str, response_text, code_block=code_block
        )
        return StructuredOutputsVerifyResponse(
            **body.model_dump(), reward=reward, error_type=error_type, error_message=error_message
        )

    # ----- Helpers ----- #
    def extract_tool_call_payload(
        self, body: StructuredOutputsVerifyRequest
    ) -> Tuple[Optional[Any], Optional[str], Optional[str]]:
        if body.response.error is not None:
            return None, "api_error", str(body.response.error)[:200]

        function_calls = [output_item for output_item in body.response.output if output_item.type == "function_call"]
        if not function_calls:
            return None, "missing_tool_call", "No function_call item found in assistant response"
        if len(function_calls) > 1:
            called_names = ", ".join(function_call.name for function_call in function_calls)
            return None, "multiple_tool_calls", f"Expected exactly one function_call, got: {called_names}"

        selected_call = None
        if body.tool_name:
            for function_call in function_calls:
                if function_call.name == body.tool_name:
                    selected_call = function_call
                    break
            if selected_call is None:
                called_names = ", ".join(function_call.name for function_call in function_calls)
                return None, "wrong_tool_name", f"Expected tool '{body.tool_name}', got: {called_names}"
        else:
            selected_call = function_calls[0]

        arguments = selected_call.arguments
        if isinstance(arguments, str):
            try:
                parsed_arguments = json.loads(arguments)
            except json.JSONDecodeError as e:
                return None, "tool_arguments_parse_error", f"{type(e).__name__}: {str(e)[:200]}"
        elif isinstance(arguments, dict):
            parsed_arguments = arguments
        else:
            return None, "tool_arguments_parse_error", f"Unsupported arguments type: {type(arguments).__name__}"

        if body.tool_payload_key:
            if not isinstance(parsed_arguments, dict) or body.tool_payload_key not in parsed_arguments:
                return None, "missing_tool_payload_key", f"Missing tool payload key: {body.tool_payload_key}"
            return parsed_arguments[body.tool_payload_key], None, None

        return parsed_arguments, None, None

    def parse_content(self, schema_type: SchemaType, content: str):
        match schema_type.lower():
            case SchemaType.JSON:
                parsed = json.loads(content)
            case SchemaType.YAML:
                if self.config.yaml_core_schema:
                    parsed = yaml.load(content, Loader=_Yaml12CoreLoader)  # noqa: S506 (SafeLoader subclass)
                else:
                    parsed = yaml.safe_load(content)
            case SchemaType.XML:
                parsed = xmltodict.parse(content)
            case SchemaType.TOML:
                parsed = tomllib.loads(content)
            case SchemaType.CSV:
                parsed = list(csv.DictReader(io.StringIO(content)))
            case _:
                parsed = None
        return parsed

    def strictify_schema(self, schema: Dict[str, Any]):
        """Make a schema strict as per OpenAPI guidelines"""
        if self.config.keep_schema_required or self.config.honor_nullable:
            self._strictify_schema_walk(schema)
            return
        if isinstance(schema, Dict):
            if "properties" in schema:
                schema["required"] = list(schema["properties"])
                schema["additionalProperties"] = False
            for k, v in schema.items():
                self.strictify_schema(v)

    def _strictify_schema_walk(self, schema: Any) -> None:
        """[CUSTOM] strictify_schema under keep_schema_required / honor_nullable (see the config).

        Walks only real subschema positions. With keep_schema_required, an object keeps its own `required` and only
        gets additionalProperties=false; without it, every property is made required as before. With
        honor_nullable, `nullable: true` adds "null" to the type (and None to an enum).
        """
        if not isinstance(schema, dict):
            return
        if self.config.honor_nullable and schema.get("nullable") in (True, "true", "True"):
            schema.pop("nullable")
            declared = schema.get("type")
            if isinstance(declared, str):
                schema["type"] = [declared, "null"]
            elif isinstance(declared, list) and "null" not in declared:
                schema["type"] = [*declared, "null"]
            if isinstance(schema.get("enum"), list) and None not in schema["enum"]:
                schema["enum"] = [*schema["enum"], None]
        if isinstance(schema.get("properties"), dict):
            if not self.config.keep_schema_required:
                schema["required"] = list(schema["properties"])
            schema["additionalProperties"] = False
        for key in _SUBSCHEMA:
            self._strictify_schema_walk(schema.get(key))
        for key in _SUBSCHEMA_LISTS:
            for sub in schema.get(key) or []:
                self._strictify_schema_walk(sub)
        for key in _SUBSCHEMA_MAPS:
            sub_map = schema.get(key)
            if isinstance(sub_map, dict):
                for sub in sub_map.values():
                    self._strictify_schema_walk(sub)
        additional = schema.get("additionalProperties")
        if isinstance(additional, dict):
            self._strictify_schema_walk(additional)

    def coerce_xml_types(self, data: Any, schema: Dict[str, Any]) -> Any:
        """Recursively coerce xmltodict string values to match the JSON schema types.

        xmltodict.parse() returns all leaf values as strings. This method walks the
        parsed data alongside the schema and converts values where possible.
        On conversion failure the original value is returned so that schema
        validation can report the error.
        """
        if not isinstance(schema, dict) or "type" not in schema:
            return data

        schema_type = schema["type"]

        # Nullable/union types, e.g. ["integer", "null"]: an empty tag is null when
        # allowed, otherwise use the first type the value coerces to (as for CSV).
        if isinstance(schema_type, list):
            if data is None and "null" in schema_type:
                return None
            for t in schema_type:
                if t == "null":
                    continue
                result = self.coerce_xml_types(data, {**schema, "type": t})
                if result is not data or t == "string":
                    return result
            return data

        if schema_type == "object" and isinstance(data, dict):
            properties = schema.get("properties", {})
            coerced = {}
            for key, value in data.items():
                if key in properties:
                    coerced[key] = self.coerce_xml_types(value, properties[key])
                else:
                    coerced[key] = value
            return coerced

        if schema_type == "array":
            items_schema = schema.get("items", {})
            # xmltodict represents repeated child elements as {"tagName": [values]},
            # e.g. <skills><string>a</string><string>b</string></skills> becomes
            # {"string": ["a", "b"]}. For single elements, xmltodict gives
            # {"string": "python"} instead of a list. In both cases, unwrap the
            # single-key dict since we're at an array schema position -- a dict here
            # is always the xmltodict wrapping artifact, not a meaningful structure.
            if isinstance(data, dict) and len(data) == 1:
                data = next(iter(data.values()))
            if not isinstance(data, list):
                data = [data] if data is not None else []
            return [self.coerce_xml_types(item, items_schema) for item in data]

        # xmltodict returns None for empty tags like <field/> or <field></field>.
        # Coerce to "" only for string types (parity with JSON/YAML where "" is valid).
        # Non-string types (integer, boolean, etc.) intentionally left as None so
        # they fail validation -- 0 and False are meaningful values, not "empty".
        if data is None and schema_type == "string":
            return ""

        if isinstance(data, str):
            try:
                if schema_type == "integer":
                    return int(data)
                if schema_type == "number":
                    return float(data)
                if schema_type == "boolean":
                    lower = data.lower()
                    if lower in ("true", "1"):
                        return True
                    if lower in ("false", "0"):
                        return False
            except (ValueError, AttributeError):
                pass

        return data

    def coerce_csv_types(self, rows: Any, schema: Dict[str, Any]) -> Any:
        """Coerce CSV string values to match JSON Schema types.

        csv.DictReader returns all values as strings.  Walk rows alongside the
        items schema and convert values where possible.  On conversion failure
        the original string is kept so that schema validation reports the error.
        `rows` is a list of rows for an array schema, or a single row (dict) for an
        object schema.
        """
        if isinstance(rows, dict):
            return self._coerce_csv_row(rows, schema.get("properties", {}))

        items_schema = schema.get("items", schema)
        properties = items_schema.get("properties", {})
        return [self._coerce_csv_row(row, properties) for row in rows]

    def _coerce_csv_row(self, row: Dict[str, str], properties: Dict[str, Any]) -> Dict[str, Any]:
        coerced: Dict[str, Any] = {}
        for key, value in row.items():
            prop_schema = properties.get(key, {})
            prop_type = prop_schema.get("type", "string")
            coerced[key] = self._coerce_csv_scalar(value, prop_type)
        return coerced

    def _coerce_csv_scalar(self, value: str, target_type) -> Any:
        """Coerce a single CSV string to the target JSON Schema type."""
        if isinstance(target_type, list):
            if (value is None or value == "") and "null" in target_type:
                return None
            for t in target_type:
                if t == "null":
                    continue
                result = self._coerce_csv_scalar(value, t)
                if not isinstance(result, str) or t == "string":
                    return result
            return value

        if value is None or value == "":
            return value

        try:
            if target_type == "integer":
                return int(value)
            if target_type == "number":
                return float(value)
            if target_type == "boolean":
                lower = value.lower()
                if lower in ("true", "1"):
                    return True
                if lower in ("false", "0"):
                    return False
            # CSV cells are flat, so nested arrays/objects can only be written as JSON.
            if target_type in ("array", "object"):
                decoded = json.loads(value)
                if isinstance(decoded, list if target_type == "array" else dict):
                    return decoded
        except (ValueError, AttributeError):
            pass
        return value

    def evaluate_structured_object_response(
        self, schema_str: str, response_obj: Any
    ) -> Tuple[float, Optional[str], Optional[str]]:
        """Returns (reward, error_type, error_message) for already-parsed tool-call arguments."""
        try:
            schema = json.loads(schema_str)
        except Exception as e:
            return 0.0, "schema_error", str(e)[:200]

        self.strictify_schema(schema)

        try:
            validate_against_schema_openapi(response_obj, schema)
            return 1.0, None, None
        except Exception as e:
            return 0.0, "validation_error", f"{type(e).__name__}: {str(e)[:200]}"

    def evaluate_structured_output_response(
        self, schema_type: SchemaType, schema_str: str, response_text: str, code_block: str = "forbidden"
    ) -> Tuple[float, Optional[str], Optional[str]]:
        """Returns (reward, error_type, error_message)."""
        # [CUSTOM] The answer arrives with the chat template's separator after </think> ("\n\n").
        # Surrounding whitespace means nothing in any format, but a leading blank line makes
        # csv.DictReader read an empty header, so every CSV answer used to score 0.
        response_text = response_text.strip() if response_text else response_text
        if not response_text:
            return 0.0, "empty_response", "No assistant response text"

        # [CUSTOM] Code fence policy (see split_code_fence). The default "forbidden" keeps direct callers'
        # old behaviour, where a fenced answer failed to parse.
        fence = split_code_fence(response_text)
        if fence is not None:
            language, fenced_body = fence
            if code_block == "forbidden":
                return 0.0, "code_block_forbidden", "The prompt asked for no code fence"
            if language and language not in FENCE_LANGUAGES.get(schema_type.lower(), {language}):
                return 0.0, "code_block_language", f"```{language} fence for a {schema_type} request"
            response_text = fenced_body.strip()
        elif code_block == "required":
            return 0.0, "code_block_missing", "The prompt asked for a fenced code block"

        try:
            schema = json.loads(schema_str)
        except Exception as e:
            return 0.0, "schema_error", str(e)[:200]

        self.strictify_schema(schema)

        try:
            response_obj = self.parse_content(schema_type, response_text)
        except Exception as e:
            return 0.0, "parse_error", f"{type(e).__name__}: {str(e)[:200]}"

        # [CUSTOM] JSON parses as YAML, so without this a JSON answer to a YAML request passed:
        # in C6/C7 validation such answers grew from ~5/78 to 40-52/78 YAML prompts by step 430-440,
        # and ifstruct (which rejects them) fell 0.61 -> 0.49 on YAML. Same rule as ifstruct.
        if schema_type.lower() == SchemaType.YAML and is_flow_style_yaml(response_text):
            return 0.0, "json_as_yaml", "Flow-style (JSON) output for a YAML request; write block-style YAML"

        candidates = self.candidate_objects(schema_type, response_obj, schema)
        if not candidates:
            return 0.0, "validation_error", "CSV for an object schema must have exactly one data row"

        # Report the last reading's error: it is the most lenient one tried.
        error = None
        for candidate in candidates:
            try:
                if schema_type == SchemaType.XML and self.config.xml_coerce_types:
                    candidate = self.coerce_xml_types(candidate, schema)
                if schema_type == SchemaType.CSV:
                    candidate = self.coerce_csv_types(candidate, schema)
                validate_against_schema_openapi(candidate, schema)
                return 1.0, None, None
            except Exception as e:
                error = f"{type(e).__name__}: {str(e)[:200]}"
        return 0.0, "validation_error", error

    def candidate_objects(self, schema_type: SchemaType, response_obj: Any, schema: Dict[str, Any]) -> List[Any]:
        """Readings of a parsed document to validate, in order; any one passing is a pass.

        Some formats cannot express every schema's top level as-is:
        - XML always has exactly one root element, which xmltodict keeps as a
          wrapping key ({"person": {...}}). Try the document as-is first (the schema
          may name the root), then with the root unwrapped.
        - TOML's top level is always a table, so an array schema can only be
          written as a single key holding the array (e.g. [[items]]).
        - CSV is a list of rows; an object schema is written as a single data row.
        """
        top_type = schema.get("type")
        single_value = (
            next(iter(response_obj.values())) if isinstance(response_obj, dict) and len(response_obj) == 1 else None
        )

        if schema_type == SchemaType.XML and single_value is not None:
            return [response_obj, single_value]
        if schema_type == SchemaType.TOML and top_type == "array" and isinstance(single_value, list):
            return [single_value]
        if schema_type == SchemaType.CSV and top_type == "object":
            return [response_obj[0]] if len(response_obj) == 1 else []
        return [response_obj]


if __name__ == "__main__":
    StructuredOutputsResourcesServer.run_webserver()
