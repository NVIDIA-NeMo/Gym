# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public scoring and execution-tool endpoints for CritPt. Only the Environment Server parses submitted code."""

from typing import ClassVar, Literal

from fastapi import FastAPI, Request, Response

from nemo_gym.server_runtime import ReverifyMode
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.critpt_custom_grader.metrics import CritPtMetrics


class CritPtInterfaceConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    answer_source: Literal["output_text", "finish_tool"] = "output_text"
    workspace_code_exec: bool = False


class CritPtCustomGraderServer(CritPtMetrics, CheckpointedWorkspaceResourcesServer):
    ray_enabled = False
    config: CritPtInterfaceConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        if self.config.answer_source == "finish_tool":
            app.post("/finish")(self.finish)
            if self.config.workspace_code_exec:
                app.post("/code_exec")(self.code_exec)
        return app

    async def seed_session(self, request: Request) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", None, raw_body=True
        )

    async def verify(self, request: Request) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", None, raw_body=True
        )

    async def finish(self, request: Request) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "finish", None, raw_body=True
        )

    async def code_exec(self, request: Request) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "code_exec", None, raw_body=True
        )


if __name__ == "__main__":
    CritPtCustomGraderServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = CritPtCustomGraderServer.run_webserver()
