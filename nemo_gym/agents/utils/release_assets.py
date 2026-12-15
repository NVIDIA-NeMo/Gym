# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read publisher checksums for an opt-in harness release before staging it in the sandbox."""

import asyncio
import re

from aiohttp import ClientTimeout
from fastapi import HTTPException

from nemo_gym.agents.base_responses_api_agent import AgentSeedRejectedError
from nemo_gym.client import request
from nemo_gym.utils.release_metadata import (
    GitHubMetadataUnavailable,
    github_metadata_token,
    raise_github_metadata_limit,
)


_RELEASES: dict[str, dict[str, str]] = {}
_RELEASE_LOCK = asyncio.Lock()


async def release_checksums(repository: str, version: str) -> dict[str, str]:
    """Return verified-format SHA-256 values by filename for a tagged release."""
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?", version):
        raise AgentSeedRejectedError(f"Expected an exact release, got {version!r}")
    kimi = repository == "moonshot-ai/kimi-code"
    url = (
        f"https://code.kimi.com/kimi-code/binaries/{version}/manifest.json"
        if kimi
        else f"https://api.github.com/repos/{repository}/releases/tags/v{version}"
    )
    if url in _RELEASES:
        return _RELEASES[url]
    async with _RELEASE_LOCK:
        if url in _RELEASES:
            return _RELEASES[url]
        try:
            token = None if kimi else github_metadata_token()
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            async with await request(
                "GET", url, headers=headers, timeout=ClientTimeout(total=30), _max_num_tries=1
            ) as response:
                if response.status == 404:
                    raise AgentSeedRejectedError(f"Release {repository} {version} was not found")
                if not kimi and response.status in (403, 429):
                    raise_github_metadata_limit(token, response.status, response.headers, await response.text())
                response.raise_for_status()
                metadata = await response.json(content_type=None)
        except GitHubMetadataUnavailable as error:
            raise HTTPException(
                503, str(error), headers={"Retry-After": str(error.retry_after)} if error.retry_after else None
            ) from error
        if kimi and metadata["version"] == version:
            candidates = {asset["filename"]: asset.get("checksum") for asset in metadata["platforms"].values()}
        elif not kimi and metadata["tag_name"] == f"v{version}":
            candidates = {
                asset["name"]: (asset.get("digest") or "").removeprefix("sha256:")
                for asset in metadata["assets"]
                if (asset.get("digest") or "").startswith("sha256:")
            }
        else:
            raise AgentSeedRejectedError(f"Unexpected version in release metadata for {repository} {version}")
        digests = {
            name: digest
            for name, digest in candidates.items()
            if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
        }
        if not digests:
            raise AgentSeedRejectedError(f"No published SHA-256 checksums for {repository} {version}")
        _RELEASES[url] = digests
    return _RELEASES[url]
