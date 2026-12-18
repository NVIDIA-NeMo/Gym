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
"""Exercise swe_internal_v1's episode adapter and failure accounting."""

from pathlib import Path
from runpy import run_path

import pytest


# gym env test runs from the server directory, whose local tests package shadows the root tests package.
_helpers = run_path(str(Path(__file__).resolve().parents[3] / "tests/helpers/swe_resource_sessions.py"))
check_swe_resource_episode = _helpers["check_swe_resource_episode"]
check_swe_session_config = _helpers["check_swe_session_config"]
check_swe_verifier_interruption = _helpers["check_swe_verifier_interruption"]


@pytest.mark.parametrize(
    "scenario",
    [
        "correct",
        "incorrect",
        "timeout",
        "legacy_timeout",
        "provider_error",
        "logs_disabled",
        "incomplete",
        "capture_unavailable",
        "git_failure",
        "stop_retry",
        "close_without_verify",
        "task_mismatch",
        "legacy",
        "conformance",
    ],
)
def test_episode(monkeypatch, tmp_path, scenario):
    check_swe_resource_episode(monkeypatch, tmp_path, "swe_internal_v1", "SweInternalV1", scenario)


@pytest.mark.parametrize("error_type", ["sandbox", "timeout"])
async def test_interrupted_grading(tmp_path, error_type):
    await check_swe_verifier_interruption(tmp_path, "swe_internal_v1", "SweInternalV1", error_type)


def test_session_config():
    check_swe_session_config("swe_internal_v1")
