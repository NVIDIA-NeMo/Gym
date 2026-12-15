# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from yarl import URL

from resources_servers.sec_local_index import tdm


@pytest.fixture
def policy():
    props = [
        {"type": "domain", "value": "blocked.example"},
        {"type": "youtube_channel", "value": "https://www.youtube.com/@example"},
        {"type": "publisher_name", "value": "Some Publisher"},
    ]
    return tdm.TdmPolicy(json.dumps({"format_version": "1.0", "notices": [{"properties": props}]}).encode())


def test_registry_must_load_when_configured(tmp_path):
    assert tdm.TdmPolicy.load(None) is None
    with pytest.raises(FileNotFoundError):
        tdm.TdmPolicy.load(str(tmp_path / "missing"))
    with pytest.raises(ValueError):
        tdm.TdmPolicy(b'{"format_version":"1.0","notices":[]}')


@pytest.mark.parametrize(
    "url",
    [
        "https://BLOCKED.example.:443/a",
        "https://sub.blocked.example/",
        "https://allowed.example@blocked.example/",
        "https://web.archive.org/web/20251212id_/https%3A%2F%2Fblocked.example/a",
        "https://web.archive.org/web/2025/https:/sub.blocked.example/a",
        "https://m.youtube.com/@example/videos",
        "file:///secret",
        "",
        None,
    ],
)
def test_drop_whole_hit(policy, url):
    ok = {"url": "https://unblocked.example/report", "title": "Report"}
    assert policy.filter_results(
        [{"url": url, "snippet": "hidden"}, ok, {"url": ok["url"], "publisher": "SOME PUBLISHER"}]
    ) == [ok]


async def test_redirect_checked_before_request(policy, monkeypatch):
    first = MagicMock(status=302, url=URL("https://ok.example"), headers={"Location": "/next"})
    second = MagicMock(status=301, url=URL("https://ok.example/next"), headers={"Location": "//blocked.example/x"})
    get = AsyncMock(side_effect=[first, second])
    monkeypatch.setattr(tdm, "request", get)
    with pytest.raises(tdm.SourceBlocked):
        await policy.get("https://ok.example", headers={}, timeout=5)
    assert [c.kwargs["url"] for c in get.await_args_list] == ["https://ok.example", "https://ok.example/next"]
    assert all(c.kwargs["allow_redirects"] is False for c in get.await_args_list)
    second.release.assert_called_once()
