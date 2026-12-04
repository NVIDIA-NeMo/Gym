# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Own the isolated backend of each sandboxed Partner IF mock-tool session."""

from typing import ClassVar

from fastapi import FastAPI, HTTPException
from pydantic import JsonValue, PrivateAttr

from nemo_gym.server_runtime.workspace_sessions import WorkspaceCheckpointIdentity
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.partner_if.mock_tools_app import EpisodeBackend, MockToolsResourcesServer, MockToolsServerConfig
from resources_servers.partner_if.tool_sandbox import ToolSandboxes, UnservedToolsError


class MockToolWorkspaceConfig(MockToolsServerConfig):
    resources_name: str | None = None


class MockToolWorkspaces(WorkspaceCheckpointIdentity, MockToolsResourcesServer):
    legacy_session_class: ClassVar[str] = "MockToolsResourcesServer"
    config: MockToolWorkspaceConfig
    _sandboxes: ToolSandboxes = PrivateAttr()

    def _configure_workspace_provider(self) -> None:
        self._sandboxes = ToolSandboxes(
            self.config.sandbox_provider, self.config.sandbox_config, server_name=self.checkpoint_owner_name
        )

    def register_protocol_routes(self, app: FastAPI) -> None:
        super().register_protocol_routes(app)
        app.post("/call_tool")(self.call_tool)

    async def _start_backend(self, task_id: str, row: dict[str, JsonValue]) -> EpisodeBackend:
        try:
            return await self._sandboxes.start(task_id, self._bundles[task_id], row, set(self._tools[task_id]))
        except UnservedToolsError as error:
            raise HTTPException(422, str(error)) from error


if __name__ == "__main__":
    MockToolWorkspaces.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = MockToolWorkspaces.run_webserver()
