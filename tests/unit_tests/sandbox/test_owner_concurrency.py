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
"""A provider block's ``owner_concurrency``: how many sandboxes one owner starts and stops at once."""

import pytest

from nemo_gym.sandbox.config import resolve_provider_config, resolve_provider_owner_concurrency


class TestOwnerConcurrency:
    @pytest.mark.parametrize("settings", [{}, {"owner_concurrency": None}, {"owner_concurrency": {}}])
    def test_a_block_without_limits_is_unbounded(self, settings: dict) -> None:
        concurrency = resolve_provider_owner_concurrency({"docker": {}, **settings})

        assert (concurrency.starts, concurrency.stops) == (None, None)

    def test_a_named_block_sets_starts_and_stops_apart(self) -> None:
        named = {"docker_sandbox": {"docker": {}, "owner_concurrency": {"starts": 64, "stops": 16}}}

        concurrency = resolve_provider_owner_concurrency("docker_sandbox", named)

        assert (concurrency.starts, concurrency.stops) == (64, 16)
        assert resolve_provider_config("docker_sandbox", named) == {"docker": {}}, "it is not a provider key"

    @pytest.mark.parametrize("value", [{"starts": 0}, {"stops": -1}, {"start": 4}, False, 0, [], ""])
    def test_an_invalid_value_is_refused(self, value: object) -> None:
        with pytest.raises(ValueError, match="owner_concurrency"):
            resolve_provider_owner_concurrency({"docker": {}, "owner_concurrency": value})
