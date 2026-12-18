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
"""Service-free verifier fixture. Its contracts use code checks only, so no judge is called."""

from unittest.mock import MagicMock

from nemo_gym.client import ServerClient


def create_fixture_server(server_class: type, config_class: type, **config: object):
    """The caller passes its own classes: the fixture loader imports the app module in isolation. `config` sets the
    server's own fields, such as its entrypoint."""
    config = {
        "name": "partner_if",
        "host": "127.0.0.1",
        "port": 0,
        "entrypoint": "app.py",
        "judge_model_server": {"type": "responses_api_models", "name": "partner_if_judge"},
    } | config
    return server_class(config=config_class(**config), server_client=MagicMock(spec=ServerClient))
