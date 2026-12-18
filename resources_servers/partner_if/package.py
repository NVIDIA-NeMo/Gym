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
"""Package paths that configs name, and the native task bundles staged from them."""

from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, Field

from nemo_gym import _resolve_under_cwd_or_install
from resources_servers.partner_if.grading_contract import GradingContract, StrictModel


def resolve_repo_path(path: Path) -> Path:
    """Servers start inside their own directories, so resolve relative package paths like Gym's other
    read paths: under NEMO_GYM_EXTRA_ROOTS (a benchmark plugin root), the cwd, then the Gym root."""
    return _resolve_under_cwd_or_install(path)


RepoPath = Annotated[Path, AfterValidator(resolve_repo_path)]


class TaskBundle(StrictModel):
    """A native task's packaged contract and the documents staged for its actor."""

    contract: GradingContract
    documents: dict[str, str] = Field(default_factory=dict)
