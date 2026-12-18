# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from resources_servers.deepswe.task_schema import (
    AgentConfig,
    EnvironmentConfig,
    NetworkMode,
    Task,
    TaskConfig,
    VerifierCollectConfig,
    VerifierConfig,
    VerifierEnvironmentMode,
)
from resources_servers.deepswe_external1.task_data import TaskData


class InlineTask(Task):
    """In-memory view for DeepSWE's collector and grader, without task-store paths or I/O."""

    def __init__(self, data: TaskData) -> None:
        self.data = data
        agent, verifier = data.agent, data.verifier
        self.config = TaskConfig(
            metadata={"task_id": data.task_id, "base_commit_hash": data.base_commit},
            environment=EnvironmentConfig(
                docker_image=data.image,
                cpus=agent.cpus,
                memory_mb=agent.memory_mb,
                storage_mb=agent.storage_mb,
                env=agent.env,
            ),
            agent=AgentConfig(timeout_sec=agent.timeout_sec, network_mode=NetworkMode.NO_NETWORK),
            verifier=VerifierConfig(
                timeout_sec=verifier.timeout_sec,
                network_mode=NetworkMode.NO_NETWORK,
                environment_mode=VerifierEnvironmentMode.SEPARATE,
                environment=EnvironmentConfig(
                    docker_image=data.verifier_image,
                    cpus=verifier.cpus,
                    memory_mb=verifier.memory_mb,
                    storage_mb=verifier.storage_mb,
                    env=verifier.env,
                ),
                collect=[
                    VerifierCollectConfig(
                        command=(
                            f"set -eu; cd {data.workdir}; mkdir -p /logs/artifacts; "
                            f"git config --global --add safe.directory {data.workdir}; "
                            "git diff --binary --no-ext-diff --no-textconv --no-color "
                            f"{data.base_commit} HEAD -- . > /logs/artifacts/model.patch"
                        ),
                        timeout_sec=data.collect_timeout_sec,
                    )
                ],
            ),
        )
