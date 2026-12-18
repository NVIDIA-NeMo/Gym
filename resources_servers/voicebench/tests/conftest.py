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
"""Provision the same IFEval tokenizer resources as server startup."""

import pytest

from resources_servers.voicebench.app import _ensure_nltk


def pytest_configure(config: pytest.Config) -> None:
    _ensure_nltk(None)


@pytest.fixture(autouse=True)
def _no_global_config(monkeypatch):
    """Servers read the judge endpoint from the global config, which would parse pytest's own argv."""
    monkeypatch.setattr("resources_servers.voicebench.app.get_global_config_dict", lambda: {})
