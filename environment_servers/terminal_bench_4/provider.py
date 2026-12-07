# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session-only Environment Server for externally driven and multi-worker Terminal-Bench deployments."""

from fastapi import FastAPI

from environment_servers.terminal_bench_4.sessions import TerminalBench4SessionConfig, TerminalBench4Sessions
from nemo_gym.config.config_types import BaseRunServerInstanceConfig
from nemo_gym.server_runtime import SimpleServer
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


class TerminalBenchWorkspaceConfig(BaseRunServerInstanceConfig):
    task_sessions: TerminalBench4SessionConfig


class TerminalBenchWorkspaceProvider(SimpleServer):
    config: TerminalBenchWorkspaceConfig

    def setup_webserver(self) -> FastAPI:
        app = FastAPI()
        TerminalBench4Sessions(config=self.config.task_sessions, server_client=self.server_client).install(
            app, prefix="/task_workspaces"
        )
        return app


if __name__ == "__main__":
    TerminalBenchWorkspaceProvider.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = TerminalBenchWorkspaceProvider.run_webserver()
