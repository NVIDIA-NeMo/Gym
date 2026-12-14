# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from typing import Any, Dict, List, Optional

from pydantic import Field

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)


class XlamFcResourcesServerConfig(BaseResourcesServerConfig):
    # [CUSTOM] 2026-12 code+IF environment audit; off by default (old behaviour). Compares arguments the way BFCL
    # accepts equivalent calls: a label argument equal to the schema default may be omitted, schema defaults stored
    # as strings ("20", "true") match the typed value, strings match ignoring case and surrounding whitespace, and an
    # extra optional argument left empty ([], "", null) is allowed. On the code+IF mix this turns ~1,200 failing
    # finished rollouts into passes (6.9% of FC failures).
    lenient_argument_match: bool = False


class XlamFcVerifyRequest(BaseVerifyRequest):
    expected_answers: List[Dict[str, Any]] = Field(default_factory=list)


class XlamFcVerifyResponse(BaseVerifyResponse):
    num_expected: int = 0
    num_predicted: int = 0
    num_correct: int = 0
    predicted_calls: List[Dict[str, Any]] = Field(default_factory=list)


class XlamFcResourcesServer(SimpleResourcesServer):
    config: XlamFcResourcesServerConfig

    @staticmethod
    def _normalize_arguments(arguments: Any) -> Dict[str, Any]:
        if isinstance(arguments, str):
            try:
                return json.loads(arguments)
            except json.JSONDecodeError:
                return {}
        elif isinstance(arguments, dict):
            return arguments
        else:
            return {}

    @staticmethod
    def _coerce_like(value: Any, like: Any) -> Any:
        """[CUSTOM] A string schema default ("20", "1.5", "true") as the type of the value it is compared to."""
        if not isinstance(value, str) or isinstance(like, str):
            return value
        text = value.strip()
        if isinstance(like, bool):
            return {"true": True, "false": False}.get(text.lower(), value)
        if isinstance(like, (int, float)):
            try:
                return float(text) if any(c in text for c in ".eE") else int(text)
            except ValueError:
                return value
        return value

    @staticmethod
    def _same_value(a: Any, b: Any, coerce: bool = False) -> bool:
        """BFCL-style comparison for schema defaults: numbers by value, strings case-insensitively."""
        if coerce:
            a, b = XlamFcResourcesServer._coerce_like(a, b), XlamFcResourcesServer._coerce_like(b, a)
        if isinstance(a, bool) or isinstance(b, bool):
            return a is b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a == b
        if isinstance(a, str) and isinstance(b, str):
            return a.strip().lower() == b.strip().lower()
        return a == b

    @staticmethod
    def _lenient_equal(predicted: Any, expected: Any) -> bool:
        """[CUSTOM] lenient_argument_match value comparison: strings ignoring case and surrounding whitespace,
        numbers by value ("1" and 1 included), lists and dicts element by element."""
        if isinstance(predicted, list) and isinstance(expected, list):
            return len(predicted) == len(expected) and all(
                XlamFcResourcesServer._lenient_equal(p, e) for p, e in zip(predicted, expected)
            )
        if isinstance(predicted, dict) and isinstance(expected, dict):
            return predicted.keys() == expected.keys() and all(
                XlamFcResourcesServer._lenient_equal(predicted[k], expected[k]) for k in expected
            )
        if isinstance(predicted, str) and isinstance(expected, str):
            return " ".join(predicted.split()).lower() == " ".join(expected.split()).lower()
        return XlamFcResourcesServer._same_value(predicted, expected, coerce=True)

    @staticmethod
    def _function_calls_match(
        predicted: Dict[str, Any],
        expected: Dict[str, Any],
        properties: Optional[Dict[str, Any]] = None,
        lenient: bool = False,
    ) -> bool:
        if predicted.get("name") != expected.get("name"):
            return False

        predicted_args = XlamFcResourcesServer._normalize_arguments(predicted.get("arguments", {}))
        expected_args = XlamFcResourcesServer._normalize_arguments(expected.get("arguments", {}))

        for key, expected_value in expected_args.items():
            if key not in predicted_args:
                # [CUSTOM] lenient: the label spells out the schema default, the call leaves it to the default.
                schema = (properties or {}).get(key)
                if (
                    lenient
                    and isinstance(schema, dict)
                    and "default" in schema
                    and XlamFcResourcesServer._same_value(expected_value, schema["default"], coerce=True)
                ):
                    continue
                return False
            if lenient:
                if not XlamFcResourcesServer._lenient_equal(predicted_args[key], expected_value):
                    return False
            elif predicted_args[key] != expected_value:
                return False

        # [CUSTOM] Arguments beyond the label, as BFCL grades them: an extra argument passes only if the tool
        # schema gives it a default and the call repeats that default. Extra arguments used to be ignored, and
        # labels leave unprompted defaults out, so invented optional arguments were free in training while
        # BFCL fails them (C3-160 -> C7-430: 86 -> 125 BFCL failures on optional arguments given a value).
        for key, value in predicted_args.items():
            if key in expected_args:
                continue
            schema = (properties or {}).get(key)
            # [CUSTOM] lenient: an optional argument of the schema left empty says nothing beyond the label.
            if lenient and isinstance(schema, dict) and value in ([], "", None, {}):
                continue
            if not isinstance(schema, dict) or "default" not in schema:
                return False
            if not XlamFcResourcesServer._same_value(value, schema["default"], coerce=lenient):
                return False

        return True

    @staticmethod
    def _tool_properties(body: BaseVerifyRequest) -> Dict[str, Dict[str, Any]]:
        """Tool name -> its parameters' JSON-schema properties, from the request's tool list."""
        params = body.responses_create_params
        tools = (params.model_dump() if hasattr(params, "model_dump") else params or {}).get("tools") or []
        properties = {}
        for tool in tools:
            if isinstance(tool, dict) and tool.get("name"):
                properties[tool["name"]] = ((tool.get("parameters") or {}).get("properties")) or {}
        return properties

    def _extract_function_calls_from_response(self, body: BaseVerifyRequest) -> List[Dict[str, Any]]:
        function_calls = []

        for output_item in body.response.output:
            if output_item.type == "function_call":
                function_call = {
                    "name": output_item.name,
                    "arguments": self._normalize_arguments(output_item.arguments),
                }
                function_calls.append(function_call)

        return function_calls

    def _calculate_reward(
        self,
        predicted_calls: List[Dict[str, Any]],
        expected_answers: List[Dict[str, Any]],
        tool_properties: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> tuple[float, int]:
        if not expected_answers:
            return (1.0, 0) if not predicted_calls else (0.0, 0)

        num_correct = 0
        matched_predicted_indices = set()

        for expected_call in expected_answers:
            for i, predicted_call in enumerate(predicted_calls):
                if i in matched_predicted_indices:
                    continue

                properties = (tool_properties or {}).get(expected_call.get("name"))
                if self._function_calls_match(
                    predicted_call, expected_call, properties, lenient=self.config.lenient_argument_match
                ):
                    num_correct += 1
                    matched_predicted_indices.add(i)
                    break

        reward = 1.0 if num_correct == len(expected_answers) == len(predicted_calls) else 0.0
        return reward, num_correct

    async def verify(self, body: XlamFcVerifyRequest) -> XlamFcVerifyResponse:
        predicted_calls = self._extract_function_calls_from_response(body)

        reward, num_correct = self._calculate_reward(
            predicted_calls, body.expected_answers, self._tool_properties(body)
        )

        return XlamFcVerifyResponse(
            **body.model_dump(),
            reward=reward,
            num_expected=len(body.expected_answers),
            num_predicted=len(predicted_calls),
            num_correct=num_correct,
            predicted_calls=predicted_calls,
        )


if __name__ == "__main__":
    XlamFcResourcesServer.run_webserver()
