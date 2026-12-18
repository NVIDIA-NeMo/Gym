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

import pytest
from pydantic import TypeAdapter, ValidationError

from nemo_gym.server_runtime.tool_access import (
    DirectHTTPToolAccess,
    MCPStreamableHTTPConnection,
    MCPToolAccess,
    ToolAccess,
)


def test_tool_access_supports_named_direct_http_and_mcp_servers() -> None:
    accesses = TypeAdapter(list[ToolAccess]).validate_python(
        [
            {
                "kind": "direct_http",
                "name": "typed-tools",
                "required": True,
                "base_url": "http://resources:8000",
                "cookies": {"session": "value"},
            },
            {
                "kind": "mcp",
                "name": "task-tools",
                "required": True,
                "connection": {
                    "transport": "streamable_http",
                    "url": "http://resources:8000/mcp",
                    "headers": {"Authorization": "Bearer scoped"},
                },
            },
        ]
    )

    assert isinstance(accesses[0], DirectHTTPToolAccess)
    assert isinstance(accesses[1], MCPToolAccess)
    assert isinstance(accesses[1].connection, MCPStreamableHTTPConnection)


@pytest.mark.parametrize(
    ("name", "taken"),
    [
        ("company", True),
        ("company.tools", True),
        ("company_x", True),
        ("company-x", True),
        ("", False),
        (".company", False),
        ("_company", False),
        ("-company", False),
    ],
)
def test_an_mcp_grants_name_starts_with_a_letter_or_a_digit(name: str, taken: bool) -> None:
    def grant() -> MCPToolAccess:
        return MCPToolAccess(
            name=name, required=True, connection=MCPStreamableHTTPConnection(url="http://resources:8000/mcp")
        )

    if taken:
        assert grant().name == name
    else:
        with pytest.raises(ValidationError, match="name"):
            grant()


def test_mcp_http_connection_requires_an_absolute_url() -> None:
    with pytest.raises(ValidationError, match="valid URL"):
        MCPStreamableHTTPConnection(url="/mcp")


def test_tool_access_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        MCPStreamableHTTPConnection(url="http://resources:8000/mcp", unknown=True)
