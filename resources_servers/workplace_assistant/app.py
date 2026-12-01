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
import math
from typing import Any, Dict

import pandas as pd
from fastapi import Request
from pydantic import BaseModel, ConfigDict, model_serializer, model_validator

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesToolset,
    ToolResult,
    ToolsetResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.workplace_assistant.utils import get_tools, is_correct


_TOOLKITS = ["email", "calendar", "analytics", "project_management", "customer_relationship_manager"]


def _encode_frame(frame: pd.DataFrame) -> dict[str, Any]:
    # Column by column, so each cell becomes a plain Python value.
    # Float NaN (empty CSV cells) and None (values a tool call stored) both serialize as null,
    # so NaN positions are listed separately to restore them exactly.
    columns = []
    for name, series in frame.items():
        values = series.tolist()
        columns.append(
            {
                "name": name,
                "dtype": str(series.dtype),
                "values": [None if isinstance(value, float) and math.isnan(value) else value for value in values],
                "nan": [i for i, value in enumerate(values) if isinstance(value, float) and math.isnan(value)],
            }
        )
    return {"index": frame.index.tolist(), "columns": columns}


def _decode_frame(payload: dict[str, Any]) -> pd.DataFrame:
    index = payload["index"]
    data = {}
    for column in payload["columns"]:
        values = list(column["values"])
        if len(values) != len(index):
            raise ValueError(f"column {column['name']!r} has {len(values)} values for {len(index)} rows")
        for position in column["nan"]:
            values[position] = float("nan")
        data[column["name"]] = pd.Series(values, dtype=object).astype(column["dtype"])
    frame = pd.DataFrame(data)
    # Tools append rows by label (``.loc[len(frame)]``), so the index labels are part of the state.
    frame.index = pd.RangeIndex(len(index)) if index == list(range(len(index))) else pd.Index(index)
    return frame


def _export_tool_env(tool_env: dict[str, Any]) -> dict[str, Any]:
    return {
        name: {
            attribute: _encode_frame(frame)
            for attribute, frame in vars(container).items()
            if isinstance(frame, pd.DataFrame)
        }
        for name, container in tool_env["containers"].items()
    }


def _restore_tool_env(state: dict[str, Any]) -> dict[str, Any]:
    tool_env = get_tools(_TOOLKITS)
    containers = tool_env["containers"]
    if set(state) != set(containers):
        raise ValueError(f"expected containers {sorted(containers)}, got {sorted(state)}")
    for name, frames in state.items():
        container = containers[name]
        expected = {attribute for attribute, value in vars(container).items() if isinstance(value, pd.DataFrame)}
        if set(frames) != expected:
            raise ValueError(f"expected {name} tables {sorted(expected)}, got {sorted(frames)}")
        for attribute, payload in frames.items():
            setattr(container, attribute, _decode_frame(payload))
    return tool_env


class WorkbenchResourcesServerConfig(BaseResourcesServerConfig):
    pass


class WorkbenchResponse(BaseModel):
    model_config = ConfigDict(extra="allow")


class WorkbenchVerifyRequest(BaseVerifyRequest):
    ground_truth: list[Dict[str, str]] | str
    id: int
    category: str
    environment_name: str


class WorkbenchVerifyResponse(BaseVerifyResponse):
    pass


class WorkbenchSessionState(BaseModel):
    """A session's in-memory tables, with the tool functions bound to them.

    Its JSON is the tables (``_export_tool_env``), and validating that JSON rebuilds the tables and their tools.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tool_env: dict[str, Any]

    @model_validator(mode="before")
    @classmethod
    def _rebuild_from_tables(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "tool_env" in data:
            return data
        try:
            return {"tool_env": _restore_tool_env(data)}
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid workplace assistant state: {error}") from error

    @model_serializer
    def _encode_tables(self) -> dict[str, Any]:
        return _export_tool_env(self.tool_env)


class WorkbenchTools(ResourcesToolset):
    """The workplace tools, each looked up by name in the session's tool environment."""

    state: WorkbenchSessionState

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        args = {key: value for key, value in arguments.items() if value is not None}
        try:
            result = self.state.tool_env["functions"][name](**args)
        except Exception as e:
            # Returned to the model, so that it can correct its call.
            result = f"Error executing tool '{name}': {str(e)}"
        return ToolResult(output=WorkbenchResponse(output=result).model_dump(mode="json"))


class WorkbenchResourcesServer(ToolsetResourcesServer):
    # Each session's tool environment is a set of in-memory tables, exported whole at a checkpoint.
    # /verify keeps the default "wait" because it discards the session's tool environment.
    config: WorkbenchResourcesServerConfig
    session_state_model = WorkbenchSessionState
    toolset = WorkbenchTools

    # Register all 27 workplace tools as MCP tools via the catch-all route when expose_tools_over_mcp is enabled.
    def mcp_tools(self, harvested, catchall):
        specs = get_tools(_TOOLKITS)["schemas"]
        return harvested + [catchall.tool(s["name"], s["parameters"], s.get("description")) for s in specs]

    async def seed_state(self, body: BaseSeedSessionRequest) -> WorkbenchSessionState:
        return WorkbenchSessionState(tool_env=get_tools(_TOOLKITS))

    async def verify(self, request: Request, body: WorkbenchVerifyRequest) -> WorkbenchVerifyResponse:
        session_id = request.session[SESSION_ID_KEY]
        try:
            ground_truth = body.ground_truth
            response = body.response.output

            total_score = 0.0

            # Convert list of ResponseFunctionToolCall objects into list of dictionaries
            predicted_function_calls = []

            for message in response:
                if message.type == "function_call":
                    predicted_function_calls.append(message.model_dump())

            predicted_chat_content = []

            for message in response:
                if message.type == "output_text":
                    predicted_chat_content.append(message.model_dump())

            total_score += is_correct(predicted_function_calls, ground_truth, None) * 1.0
            return WorkbenchVerifyResponse(**body.model_dump(), reward=total_score)
        finally:
            # The verifier reads only the response, so the session's tables go now.
            async with self.session_lock(session_id):
                await self.release_session_state(session_id)


if __name__ == "__main__":
    WorkbenchResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = WorkbenchResourcesServer.run_webserver()  # noqa: F401
