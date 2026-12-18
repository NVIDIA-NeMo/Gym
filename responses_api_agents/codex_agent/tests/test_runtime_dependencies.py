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

from datetime import timedelta


def test_opensandbox_sdk_is_available_in_agent_environment() -> None:
    # Session tests fake the provider, so only this test loads the SDK in this server's venv.
    # Import here so a missing extra fails this test instead of aborting collection.
    from opensandbox.config import ConnectionConfig

    connection = ConnectionConfig(
        domain="sandbox.example:8080", protocol="http", request_timeout=timedelta(seconds=30)
    )
    assert connection.domain == "sandbox.example:8080"
    assert connection.request_timeout == timedelta(seconds=30)
