# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ClientResponseError
from fastapi import HTTPException

from nemo_gym.agents.base_responses_api_agent import AgentSeedRejectedError
from nemo_gym.agents.utils import release_assets
from nemo_gym.utils import release_metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [404, 503])
async def test_release_lookup_only_refuses_unavailable_versions(monkeypatch, status):
    response = MagicMock(status=status)
    response.__aenter__.return_value = response
    response.raise_for_status.side_effect = ClientResponseError(MagicMock(), (), status=status)
    request = AsyncMock(return_value=response)
    monkeypatch.setattr(release_assets, "request", request)
    with pytest.raises(AgentSeedRejectedError if status == 404 else ClientResponseError) as error:
        await release_assets.release_checksums("example/goose", "2.0.0")
    if status == 404:
        assert error.value.status_code == 422
    else:
        assert error.value.status == status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "repository, metadata",
    [
        ("example/goose", {"tag_name": "v2.0.0", "assets": [{"name": "linux.tar.gz", "digest": None}]}),
        ("moonshot-ai/kimi-code", {"version": "2.0.0", "platforms": {"linux": {"filename": "kimi"}}}),
    ],
)
async def test_release_without_a_checksum_is_a_permanent_refusal(monkeypatch, repository, metadata):
    response = MagicMock(status=200)
    response.__aenter__.return_value = response
    response.json = AsyncMock(return_value=metadata)
    monkeypatch.setattr(release_assets, "request", AsyncMock(return_value=response))
    with pytest.raises(AgentSeedRejectedError, match="No published SHA-256") as error:
        await release_assets.release_checksums(repository, "2.0.0")
    assert error.value.status_code == 422


@pytest.mark.asyncio
async def test_concurrent_seeds_share_the_release_lookup(monkeypatch):
    digest = "a" * 64
    request_started, finish = asyncio.Event(), asyncio.Event()
    response = MagicMock(status=200)
    response.__aenter__.return_value = response

    async def read_manifest(**_):
        request_started.set()
        await finish.wait()
        return {"tag_name": "v2.0.0", "assets": [{"name": "goose", "digest": f"sha256:{digest}"}]}

    response.json = read_manifest
    request = AsyncMock(return_value=response)
    monkeypatch.setattr(release_assets, "request", request)
    cached = {"goose": "b" * 64}
    cached_url = "https://api.github.com/repos/example/goose/releases/tags/v1.0.0"
    monkeypatch.setattr(release_assets, "_RELEASES", {cached_url: cached})
    monkeypatch.setattr(release_assets, "_RELEASE_LOCK", asyncio.Lock())
    first = asyncio.create_task(release_assets.release_checksums("example/goose", "2.0.0"))
    await request_started.wait()
    assert await asyncio.wait_for(release_assets.release_checksums("example/goose", "1.0.0"), timeout=2) == cached
    second = asyncio.create_task(release_assets.release_checksums("example/goose", "2.0.0"))
    await asyncio.sleep(0)  # Both seeds reach the lookup before the publisher replies.
    finish.set()
    assert await asyncio.gather(first, second) == [{"goose": digest}] * 2
    request.assert_awaited_once()
    assert request.await_args.kwargs["_max_num_tries"] == 1


@pytest.mark.asyncio
async def test_github_digest_lookup_respects_shared_token_and_backoff(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setattr(release_metadata, "_github_retry_at", 0)
    monkeypatch.setattr(release_metadata, "_github_retry_token", None)
    throttled = MagicMock(status=429, headers={"Retry-After": "27"})
    throttled.__aenter__.return_value = throttled
    throttled.text = AsyncMock(return_value="")
    missing = MagicMock(status=404)
    missing.__aenter__.return_value = missing
    request = AsyncMock(side_effect=[throttled, missing])
    monkeypatch.setattr(release_assets, "request", request)

    for _ in range(2):
        with pytest.raises(HTTPException) as error:
            await release_assets.release_checksums("example/prime", "2.0.0")
        assert error.value.status_code == 503
        assert error.value.headers["Retry-After"] == "27"
    request.assert_awaited_once()
    assert request.await_args.kwargs["headers"] == {"Authorization": "Bearer test-token"}

    with pytest.raises(AgentSeedRejectedError):
        await release_assets.release_checksums("moonshot-ai/kimi-code", "3.0.0")
    assert request.await_args.kwargs["headers"] == {}
