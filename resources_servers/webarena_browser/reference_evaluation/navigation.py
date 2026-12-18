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
"""Local-site navigation boundary used by reference WebArena evaluators."""

from __future__ import annotations

from typing import Any


async def goto(page: Any, url: str, **kwargs: Any) -> Any:
    """Navigate an async Playwright page.

    The internal source routes this call through its public-web Cloudflare
    helper. WebArena and VisualWebArena use self-hosted sites and do not need
    CAPTCHA/proxy intervention during evaluation, so their Gym evaluator keeps
    that concern out of the scoring package.
    """

    return await page.goto(url, **kwargs)


def resolve_after_navigation_sync(_page: Any) -> bool:
    """No-op counterpart of the public-web obstruction resolver."""

    return False
