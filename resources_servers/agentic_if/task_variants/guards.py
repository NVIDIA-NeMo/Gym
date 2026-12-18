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
"""Read-first guards: per-tool refusals of an edit or write to a file the agent has not read, or that changed since."""

import re
from collections.abc import Collection
from typing import Literal

from pydantic import RootModel, model_validator


class ReadFirstGuard(RootModel[dict[Literal["edit", "write"], dict[Literal["unread", "changed"], str]]]):
    """Optional per-tool refusals, with the authored path placeholder kept literal."""

    @model_validator(mode="after")
    def validate_messages(self) -> "ReadFirstGuard":
        if not self.root or any(not cases for cases in self.root.values()):
            raise ValueError("read_first requires non-empty tool/case objects")
        for cases in self.root.values():
            for message in cases.values():
                if not message.strip():
                    raise ValueError("read_first messages must not be blank")
                if set(re.findall(r"\{\{(\w+)\}\}", message)) - {"path"}:
                    raise ValueError("read_first messages support only the {{path}} placeholder")
        return self

    def validate_tools(self, selected: Collection[str]) -> None:
        """Reject configurations whose execution path cannot enforce the guard."""
        missing = ({"read"} | self.root.keys()) - set(selected)
        if missing:
            raise ValueError(f"read_first requires exposed built-in tools: {sorted(missing)}")
