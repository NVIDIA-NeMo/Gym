# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connect the two components' real grading routes for the session and scoring tests."""

from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock

from pydantic import BaseModel

from resources_servers.vibench.app import VibenchResourcesServer
from resources_servers.vibench.grading import GradeTicket, VibenchGrader


class _Reply:
    ok = True

    def __init__(self, value: BaseModel | Path):
        self.value = value
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def read(self) -> bytes:
        assert isinstance(self.value, BaseModel)
        return self.value.model_dump_json().encode()

    async def iter_chunked(self, size: int) -> AsyncIterator[bytes]:
        assert isinstance(self.value, Path)
        with self.value.open("rb") as stream:
            while chunk := stream.read(size):
                yield chunk


def connect_grader(resources: VibenchResourcesServer, grader: VibenchGrader) -> None:
    async def post(*, server_name: str, url_path: str, json: dict, **kwargs) -> _Reply:
        ticket = GradeTicket.model_validate(json)
        if url_path == "/vibench_grade":
            assert server_name == resources.config.grading_environment_server.name
            assert kwargs == {"_resend_after_disconnect": False}
            return _Reply(await grader.evaluate(ticket))
        assert server_name == resources.config.name
        if url_path == "/vibench_grade_input":
            return _Reply(await resources.grade_input(ticket))
        assert url_path == "/vibench_grade_archive"
        return _Reply(Path((await resources.grade_archive(ticket)).path))

    grader.client.post = AsyncMock(side_effect=post)
    resources.server_client.post = AsyncMock(side_effect=post)
    resources.server_client.grader = grader
