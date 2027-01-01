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

import hashlib
import json
from io import BytesIO
from unittest.mock import MagicMock
from zipfile import ZipFile

import pytest

from .. import assets


@pytest.fixture
def package(tmp_path, monkeypatch):
    for key in ("AMB_DATA_ARCHIVE", "AMB_DATA_URL", "AMB_HOSTED_PROTOCOL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(assets, "ARCHIVE", tmp_path / "cache" / "archive.zip")
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("sample.txt", "synthetic")
    data = buf.getvalue()
    monkeypatch.setattr(assets, "SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(assets, "SIZE", len(data))
    assets._archive.cache_clear()
    yield data
    assets._archive.cache_clear()


def test_missing_data_never_substitutes_examples(package):
    with pytest.raises(FileNotFoundError, match="AMB_DATA_ARCHIVE"):
        assets.install()


def test_local_and_cached_archive(package, monkeypatch, tmp_path):
    f = tmp_path / "source.zip"
    f.write_bytes(package)
    monkeypatch.setenv("AMB_DATA_ARCHIVE", str(f))
    assets.install()
    assert assets.asset("sample.txt") == b"synthetic"
    monkeypatch.delenv("AMB_DATA_ARCHIVE")
    assets.install()
    assert assets.ARCHIVE.read_bytes() == package
    assets.ARCHIVE.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        assets.install()


def test_reject_altered_data_before_replacing_cache(package, monkeypatch, tmp_path):
    f = tmp_path / "input.zip"
    f.write_bytes(package)
    monkeypatch.setenv("AMB_DATA_ARCHIVE", str(f))
    assets.install()
    for altered in (package[:-1], package + b"extra", b"X" + package[1:]):
        f.write_bytes(altered)
        with pytest.raises(ValueError, match="SHA-256"):
            assets.install()
        assert assets.ARCHIVE.read_bytes() == package


def test_https_download(package, monkeypatch):
    opener = MagicMock()
    opener.open.return_value = BytesIO(package)
    monkeypatch.setattr(assets, "build_opener", lambda redirect: opener)
    monkeypatch.setenv("AMB_DATA_URL", "https://example.org/amb.zip")
    assets.install()
    opener.open.assert_called_once_with("https://example.org/amb.zip", timeout=60)
    assert assets.asset("sample.txt") == b"synthetic"


@pytest.mark.parametrize("url", ["http://example.org", "file:///tmp/data", "https://user@example.org/data"])
def test_reject_unsafe_source_and_redirect(package, monkeypatch, url):
    monkeypatch.setenv("AMB_DATA_URL", url)
    with pytest.raises(ValueError, match="HTTPS"):
        assets.install()
    with pytest.raises(ValueError, match="HTTPS"):
        assets._SecureRedirect().redirect_request(None, None, 302, "", {}, url)


def test_independent_hosted_protocol(package, monkeypatch, tmp_path):
    path = tmp_path / "protocol.json"
    protocol = {"input": [{"role": "system", "content": "Synthetic example"}], "tools": []}
    path.write_text(json.dumps(protocol))
    monkeypatch.setenv("AMB_HOSTED_PROTOCOL", str(path))
    monkeypatch.setattr(assets, "PROTOCOL_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    assert assets.hosted_protocol() == protocol
    assert not assets.ARCHIVE.exists()
    path.write_text("{}")
    with pytest.raises(ValueError, match="protocol revision"):
        assets.hosted_protocol()


def test_archive_and_standalone_protocol_match_despite_row_key_order(package, monkeypatch):
    system = {"role": "system", "content": "Synthetic instruction"}
    user = {"role": "user", "content": "Do not include this task in the protocol"}
    # Public rows serialize parallel_tool_calls before tools. The protocol pins a different order.
    params = {"input": [system, user], "parallel_tool_calls": True, "tools": []}
    expected = {"input": [system], "tools": [], "parallel_tool_calls": True}
    raw = (json.dumps(expected, ensure_ascii=False) + "\n").encode()
    monkeypatch.setattr(assets, "PROTOCOL_SHA256", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(assets, "install", lambda: None)
    monkeypatch.setattr(assets, "public_rows", lambda: json.dumps({"responses_create_params": params}).encode())
    assert assets.hosted_protocol() == expected
