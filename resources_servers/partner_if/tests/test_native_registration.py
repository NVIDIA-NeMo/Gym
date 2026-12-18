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
"""Adapters that own sandboxes install the sandbox SDK in their own environments."""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement


def test_the_sandbox_owning_server_installs_the_sdk_in_its_own_environment():
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    requirements = map(Requirement, project["project"]["dependencies"])
    extras = {extra for requirement in requirements if requirement.name == "nemo-gym" for extra in requirement.extras}
    assert "sandbox" in extras
