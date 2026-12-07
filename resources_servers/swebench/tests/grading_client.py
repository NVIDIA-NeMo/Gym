# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-process patch grading transport for tests of the task service and its checkpoint protocol."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.config import EnvironmentServerRef
from resources_servers.swebench.app import SwebenchResourcesServer, SWEBenchVerifyRequest


def connect_patch_grader(task_server, workspace):
    """Serve each submitted patch in a private grading session, with a workspace supplied by the test."""
    task_server.config.grading_environment_server = EnvironmentServerRef(type="environment_servers", name="grader")
    config = task_server.config.model_copy(update={"submitted_patch_grader": True, "is_verifying_golden_patch": False})
    grader = SwebenchResourcesServer(config=config, server_client=task_server.server_client)

    async def submit(*, server_name, url_path, json):
        assert (server_name, url_path) == ("grader", "/reverify")
        session = SimpleNamespace(session={SESSION_ID_KEY: uuid4().hex})
        sandbox = workspace()
        try:
            result = await grader._verify(session, SWEBenchVerifyRequest.model_validate(json), grader=sandbox)
        finally:
            await sandbox.stop()
        return SimpleNamespace(ok=True, read=AsyncMock(return_value=result.model_dump_json().encode()))

    task_server.server_client.post = AsyncMock(side_effect=submit)
    return grader
