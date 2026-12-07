# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Use a private native execution lease on the shared host."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from nemo_gym.client import ServerClient, get_response_json, raise_for_status
from nemo_gym.server_runtime.workspace_trials import workspace_agent_headers


@dataclass(frozen=True)
class NativeWorkspace:
    client: ServerClient
    owner: str
    output: Path

    async def request(self, stage: Literal["agent", "verify", "cleanup", "stop", "image"]) -> dict:
        reply = await self.client.post(
            server_name=self.owner,
            url_path=f"/native/{self.output.name}/{stage}",
            headers=workspace_agent_headers(),
            json={},
            allow_redirects=False,
            _resend_after_disconnect=False,
        )
        await raise_for_status(reply)
        return await get_response_json(reply)
