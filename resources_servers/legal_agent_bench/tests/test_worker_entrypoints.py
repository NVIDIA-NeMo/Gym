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
"""Worker imports must expose an app without starting unrelated entrypoints."""

import runpy
from pathlib import Path
from unittest.mock import patch, sentinel

import pytest


@pytest.mark.parametrize("worker", [False, True])
@pytest.mark.parametrize(
    "entrypoint",
    [
        "resources_servers/legal_agent_bench/app.py",
        "responses_api_agents/legal_agent_bench_native/app.py",
    ],
)
def test_worker_entrypoint_exports_app_only_when_selected(
    monkeypatch: pytest.MonkeyPatch, entrypoint: str, worker: bool
) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("IS_NEMO_GYM_FASTAPI_WORKER", "1" if worker else "0")
    monkeypatch.setenv("IS_NEMO_GYM_FASTAPI_ENTRYPOINT", entrypoint)
    with patch("nemo_gym.server_runtime.SimpleServer.run_webserver", return_value=sentinel.app) as start:
        namespace = runpy.run_path(str(root / entrypoint), run_name="lab_worker_test")
    if worker:
        start.assert_called_once_with()
        assert namespace["app"] is sentinel.app
    else:
        start.assert_not_called()
        assert "app" not in namespace
