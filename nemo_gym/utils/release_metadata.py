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

"""HTTP lookups for upstream harness release metadata."""

import math
import os
import time
from threading import Lock

import requests


class GitHubMetadataUnavailable(RuntimeError):
    """GitHub denied the request or exhausted the current caller's API quota."""

    def __init__(self, retry_after: int | None = None) -> None:
        self.retry_after = retry_after
        if retry_after is None:
            message = "GitHub denied the release lookup (HTTP 403); check GITHUB_TOKEN and its repository access"
        else:
            message = f"GitHub API rate limit exceeded; retry in {retry_after}s or configure GITHUB_TOKEN with quota"
        super().__init__(message)


_github_lock = Lock()
_github_retry_at = 0.0
_github_retry_token: str | None = None


def get_release_metadata(url: str) -> requests.Response:
    """Fetch release metadata, respecting the GitHub API quota shared by sessions in this process."""
    if not url.startswith("https://api.github.com/"):
        return requests.get(url, timeout=20)

    token = os.environ.get("GITHUB_TOKEN") or None
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    global _github_retry_at, _github_retry_token
    with _github_lock:
        remaining = math.ceil(_github_retry_at - time.monotonic())
        if token == _github_retry_token and remaining > 0:
            raise GitHubMetadataUnavailable(remaining)
    response = requests.get(url, headers=headers, timeout=20)
    if response.status_code not in (403, 429):
        return response
    retry_after = response.headers.get("Retry-After", "")
    exhausted = response.headers.get("X-RateLimit-Remaining") == "0"
    if response.status_code == 403 and not (exhausted or retry_after or "rate limit" in response.text.lower()):
        raise GitHubMetadataUnavailable()
    reset = response.headers.get("X-RateLimit-Reset", "")
    delay = max(1, int(retry_after)) if retry_after.isdigit() else 0
    if exhausted and reset.isdigit():
        delay = max(delay, 1, math.ceil(int(reset) - time.time()))
    # GitHub asks secondary-limit callers to wait at least a minute when it supplies no retry time.
    delay = delay or 60
    with _github_lock:
        if _github_retry_token == token:
            delay = max(delay, math.ceil(_github_retry_at - time.monotonic()))
        _github_retry_at = time.monotonic() + delay
        _github_retry_token = token
    raise GitHubMetadataUnavailable(delay)
