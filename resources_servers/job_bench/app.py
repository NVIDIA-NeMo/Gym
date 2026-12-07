# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public task and grading endpoints for job-bench."""

from typing import Annotated

from fastapi import Request, Response
from pydantic import BeforeValidator

from nemo_gym.server_runtime import ResourcesSeedSessionRequest, reject_partial_typed_seed
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.job_bench.models import (
    JobBenchRequest,
    JobBenchVerifyRequest,
)
from resources_servers.job_bench.models import (
    JobBenchSeedResponse as JobBenchSeedResponse,
)
from resources_servers.job_bench.models import (
    JobBenchVerifyResponse as JobBenchVerifyResponse,
)


class JobBenchConfig(CheckpointedWorkspaceResourcesConfig):
    """Location of the Environment Server managing this benchmark's workspaces."""


class JobBenchResourcesServer(CheckpointedWorkspaceResourcesServer):
    config: JobBenchConfig
    grading_may_use_uninstrumented_model = True

    async def seed_session(
        self,
        request: Request,
        body: ResourcesSeedSessionRequest | Annotated[JobBenchRequest, BeforeValidator(reject_partial_typed_seed)],
    ) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: JobBenchVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    JobBenchResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = JobBenchResourcesServer.run_webserver()
