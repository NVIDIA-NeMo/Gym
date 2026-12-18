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
"""Evaluator-facing view of public benchmark account credentials."""

from __future__ import annotations

from resources_servers.webarena_browser.site_auth import benchmark_credentials


def _credential(site: str) -> dict[str, str]:
    credentials = benchmark_credentials(site)
    if credentials is None:
        raise RuntimeError(f"site {site!r} has no benchmark credentials")
    return {"username": credentials[0], "password": credentials[1]}


# The reference helpers currently consume this mapping for Magento API auth.
# Values are the benchmark-image accounts (or WA_* process overrides), never
# user credentials.
DEFAULT_CREDENTIALS = {
    site: _credential(site) for site in ("shopping", "shopping_admin", "reddit", "gitlab", "classifieds")
}
