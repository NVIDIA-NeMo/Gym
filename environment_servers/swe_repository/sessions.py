# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Repository task and grading workspaces on the Environment Server."""

from nemo_gym.server_runtime.workspace_sessions import WorkspaceCheckpointIdentity
from resources_servers.swebench.repo_task_sessions import RepoTaskSessionResourcesServer


class RepositoryWorkspaces(WorkspaceCheckpointIdentity, RepoTaskSessionResourcesServer):
    """Host repository tasks and grading on the Environment Server."""
