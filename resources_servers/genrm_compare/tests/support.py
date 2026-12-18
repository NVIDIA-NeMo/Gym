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
"""Helpers shared by the GenRM tests."""

from typing import Optional

from starlette.requests import Request

from nemo_gym.client import SESSION_ID_KEY


def request_with_session(session_id: Optional[str] = None) -> Request:
    """A request as the session middleware leaves it, for calling ``verify`` directly."""
    return Request({"type": "http", "session": {} if session_id is None else {SESSION_ID_KEY: session_id}})
