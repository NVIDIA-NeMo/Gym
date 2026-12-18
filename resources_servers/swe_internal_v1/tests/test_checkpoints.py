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
"""swe_internal_v1's episode sessions in partial-rollout checkpoints (``RepoTaskSessionResourcesServer``)."""

from pathlib import Path
from runpy import run_path

import pytest


# gym env test runs from the server directory, whose local tests package shadows the root tests package.
_helpers = run_path(str(Path(__file__).resolve().parents[3] / "tests/helpers/swe_repo_task_checkpoints.py"))


@pytest.mark.parametrize("scenario", [*_helpers["SCENARIOS"], "restore_applies_the_restoring_job_s_egress_rule"])
async def test_checkpoints(monkeypatch, tmp_path, scenario):
    # The seed reads HEAD: the patch is taken against the commit the image's checkout is at.
    await _helpers["check_repo_task_checkpoints"](
        monkeypatch, tmp_path, "swe_internal_v1", "SweInternalV1", scenario, records_base_commit=True
    )
