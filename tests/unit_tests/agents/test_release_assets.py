# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ClientResponseError

from nemo_gym.agents.base_responses_api_agent import AgentSeedRejectedError
from nemo_gym.agents.utils import release_assets


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [404, 429, 503])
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
