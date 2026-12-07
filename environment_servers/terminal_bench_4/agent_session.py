# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terminal-Bench episodes using the single_agent_turn_legacy protocol."""

from fastapi import FastAPI

from environment_servers.single_agent_turn_legacy.app import (
    SingleAgentTurnLegacyEnvironmentServer,
    SingleAgentTurnLegacyEnvironmentServerConfig,
)
from environment_servers.terminal_bench_4.sessions import TerminalBench4SessionConfig, TerminalBench4Sessions
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


class TerminalBench4EnvironmentConfig(SingleAgentTurnLegacyEnvironmentServerConfig):
    task_sessions: TerminalBench4SessionConfig


class TerminalBench4Environment(SingleAgentTurnLegacyEnvironmentServer):
    config: TerminalBench4EnvironmentConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        sessions = TerminalBench4Sessions(config=self.config.task_sessions, server_client=self.server_client)
        sessions.install(app, prefix="/task_workspaces")
        return app


if __name__ == "__main__":
    TerminalBench4Environment.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = TerminalBench4Environment.run_webserver()
