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

"""Load a separately licensed archive. Only explicit preparation can use the network."""

import hashlib
import json
import os
from functools import cache
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
from zipfile import ZipFile


DATA = Path(__file__).resolve().parents[2] / "benchmarks/agent_money_bench/data"
ARCHIVE = DATA / "amb-public-10-cc-by-nc-4.0.zip"
SHA256 = "a6b7b3b06a1dc71914f2635a951fe1c5634fff720e8fb31fd29cdf76203f5f20"  # pragma: allowlist secret
SIZE = 3511537
PROTOCOL_SHA256 = "ac60681561395b3ee7cbf65ab47dd774a8b1e501c3670cb74f885c7867543eb8"  # pragma: allowlist secret


def write_atomic(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        try:
            out.write(data)
            out.close()
            Path(out.name).replace(path)
        finally:
            Path(out.name).unlink(missing_ok=True)
    return path


def _check_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username is not None:
        raise ValueError("Use an HTTPS data URL without embedded credentials")


class _SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _checked(data: bytes) -> bytes:
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected AMB archive size or SHA-256. Obtain the pinned CC BY-NC 4.0 archive.")
    return data


def _read(path: Path) -> bytes:
    with path.open("rb") as src:
        return _checked(src.read(SIZE + 1))


def install() -> None:
    local = os.environ.get("AMB_DATA_ARCHIVE")
    url = os.environ.get("AMB_DATA_URL")
    if local and url:
        raise ValueError("Set only one of AMB_DATA_ARCHIVE and AMB_DATA_URL")
    if local:
        data = _read(Path(local).expanduser())
    elif url:
        _check_url(url)
        with build_opener(_SecureRedirect()).open(url, timeout=60) as src:
            data = _checked(src.read(SIZE + 1))
    elif ARCHIVE.is_file():
        _read(ARCHIVE)
        return
    else:
        raise FileNotFoundError(
            "Obtain the CC BY-NC 4.0 public archive from BlockRunAI (research@blockrun.ai). "
            "Set AMB_DATA_ARCHIVE to its path or AMB_DATA_URL to its HTTPS URL."
        )
    write_atomic(ARCHIVE, data)
    _archive.cache_clear()


@cache
def _archive() -> bytes:
    return _read(ARCHIVE)


def asset(member: str) -> bytes:
    with ZipFile(BytesIO(_archive())) as archive:
        return archive.read(member)


def public_rows() -> bytes:
    rows = asset("tasks.jsonl")
    ids = [json.loads(line)["verifier_metadata"]["case_id"] for line in rows.splitlines()]
    if len(ids) != 10 or ids != list(json.loads(asset("cases.json"))):
        raise ValueError("Unexpected AMB task list")
    return rows


def hosted_protocol() -> dict:
    """Authorized API users can supply only the protocol, without a public data install."""
    if path := os.environ.get("AMB_HOSTED_PROTOCOL"):
        raw = Path(path).expanduser().read_bytes()
    else:
        install()
        common = json.loads(public_rows().splitlines()[0])["responses_create_params"]
        common = dict(
            input=common["input"][:1], tools=common["tools"], parallel_tool_calls=common["parallel_tool_calls"]
        )
        raw = (json.dumps(common, ensure_ascii=False) + "\n").encode()
    if hashlib.sha256(raw).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Unexpected AMB Eval API protocol revision")
    return json.loads(raw)
