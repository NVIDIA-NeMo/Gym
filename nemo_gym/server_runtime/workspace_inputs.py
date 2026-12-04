# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare binary inputs in the environment's workspace without overwriting an agent's saved work."""

from dataclasses import dataclass
from pathlib import PurePosixPath

from nemo_gym.sandbox.access import SandboxAccess
from nemo_gym.sandbox.utils import upload_bytes
from nemo_gym.server_runtime.base_resources_server import ResourcesSessionConflictError
from nemo_gym.server_runtime.sandbox_borrow import borrow


@dataclass
class WorkspaceInputs:
    """Validated seed files held until the first successful preparation. The caller holds the session lock."""

    files: dict[str, bytes]
    prepared_access: SandboxAccess | None = None

    async def prepare(self, access: SandboxAccess, *, restored: bool) -> None:
        if access == self.prepared_access:
            return
        if self.prepared_access is not None and not restored:
            raise ResourcesSessionConflictError("The session is already bound to another workspace")
        if self.files and not restored:
            async with await borrow(access) as workspace:
                for name, data in self.files.items():
                    await upload_bytes(workspace, path=str(PurePosixPath(access.workdir) / name), data=data)
        self.prepared_access = access
        self.files.clear()
