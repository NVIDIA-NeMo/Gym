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
"""Backend task identity: the backend fields every IF receipt binds."""

from resources_servers.agentic_if.task_variants.builder import digest


def backend_task_digest(row: dict) -> str:
    """Bind execution and grading inputs independently of actor prompt overrides.

    Collector routing, timestamps and rollout IDs are deliberately not task
    identity. This is an integrity checksum, never an authentication signature.
    """
    keys = (
        "instance_id",
        "task_id",
        "repo",
        "base_commit",
        "image_name",
        "image_url",
        "pre_commands",
        "f2p_patch",
        "f2p_script",
        "sandbox_spec",
        "docker_image",
        "verifier_image",
        "oracle_image",
        "workdir",
        "workspace_root",
        "environment",
        "agent",
        "agent_user",
        "verifier",
        "patch",
        "test_patch",
        "install_config",
        "FAIL_TO_PASS",
        "PASS_TO_PASS",
        "task_name",
        "task_folder",
        # Rows with package references are rejected, but sealed receipts hash these keys as null.
        "task_ref",
        "dataset_ref",
    )
    return digest({key: row.get(key) for key in keys})
