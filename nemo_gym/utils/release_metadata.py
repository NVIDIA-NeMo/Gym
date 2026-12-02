# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP lookups for upstream harness release metadata."""

import math
import os
import time
from collections.abc import Mapping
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


def github_metadata_token() -> str | None:
    """Return the token for a GitHub API request, or raise during its rate-limit window."""
    token = os.environ.get("GITHUB_TOKEN") or None
    with _github_lock:
        remaining = math.ceil(_github_retry_at - time.monotonic())
        if token == _github_retry_token and remaining > 0:
            raise GitHubMetadataUnavailable(remaining)
    return token


def raise_github_metadata_limit(token: str | None, status: int, headers: Mapping[str, str], body: str) -> None:
    """Handle a GitHub 403 or 429 and share its retry window with both HTTP clients."""
    global _github_retry_at, _github_retry_token
    retry_after = headers.get("Retry-After", "")
    exhausted = headers.get("X-RateLimit-Remaining") == "0"
    if status == 403 and not (exhausted or retry_after or "rate limit" in body.lower()):
        raise GitHubMetadataUnavailable()
    reset = headers.get("X-RateLimit-Reset", "")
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


def get_release_metadata(url: str) -> requests.Response:
    """Fetch release metadata, respecting the GitHub API quota shared by sessions in this process."""
    if not url.startswith("https://api.github.com/"):
        return requests.get(url, timeout=20)
    token = github_metadata_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = requests.get(url, headers=headers, timeout=20)
    if response.status_code in (403, 429):
        raise_github_metadata_limit(token, response.status_code, response.headers, response.text)
    return response
