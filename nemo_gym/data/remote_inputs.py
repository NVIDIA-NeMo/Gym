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
"""Fetch a run input given as a local path, an http(s) URL, or an NGC file reference.

An NGC reference names one file of a model or resource version, in this form:
``ngc://<org>[/<team>]/<name>:<version>/<path>``. That one file is downloaded from the NGC registry API over HTTPS
with an NGC API key (``nvapi-...``) from ``NGC_API_KEY`` or ``NGC_CLI_API_KEY``; no NGC CLI is needed. The id does not
say whether the artifact is a resource or a model, so the resource is tried first and the model second, as the downloader
does.

Downloads land in a cache directory, in a folder named by the file's sha256 when one is pinned (a pinned file is then
fetched once and reused) and by the source otherwise (fetched again on every call).
"""

import hashlib
import os
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlparse

import requests

from nemo_gym import _resolve_under_cwd_or_install
from nemo_gym.config.config_types import ConfigError


NGC_SCHEME = "ngc://"
HTTP_SCHEMES = ("http://", "https://")
NGC_API_URL = "https://api.ngc.nvidia.com/v2"
_CHUNK_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class FetchedInput:
    """A run input on local disk, with the source it was given as and its sha256."""

    source: str
    path: Path
    sha256: str


def remote_inputs_dir_for(remote_inputs_dir: str | None, output_fpath: Path) -> Path:
    """The download directory of a run: the configured one, else `remote_inputs` beside the run's output.

    Absolute, because the paths of files fetched into it are handed to servers that run in other directories.
    """
    directory = Path(remote_inputs_dir) if remote_inputs_dir else Path(output_fpath).parent / "remote_inputs"
    return directory.absolute()


def is_remote(source: str) -> bool:
    return source.startswith(HTTP_SCHEMES) or source.startswith(NGC_SCHEME)


def _normalize_sha256(sha256: str | None) -> str | None:
    if sha256 is None:
        return None
    value = sha256.removeprefix("sha256:").lower()
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ConfigError(f"Not a sha256 hex digest: {sha256!r}")
    return value


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class NgcFileRef:
    artifact: str  # <org>[/<team>]/<name>:<version>
    path: str  # file path inside the version

    @property
    def org(self) -> str:
        return self.artifact.split("/")[0]

    @property
    def team(self) -> str | None:
        parts = self.artifact.split("/")
        return parts[1] if len(parts) == 3 else None

    @property
    def name(self) -> str:
        return self.artifact.split("/")[-1].split(":", 1)[0]

    @property
    def version(self) -> str:
        return self.artifact.split(":", 1)[1]


def parse_ngc_ref(source: str) -> NgcFileRef:
    segments = [segment for segment in source.removeprefix(NGC_SCHEME).split("/") if segment]
    version_index = next((i for i, segment in enumerate(segments) if ":" in segment), None)
    form = "ngc://<org>[/<team>]/<name>:<version>/<path>"
    if version_index is None or version_index not in (1, 2):
        raise ConfigError(f"An NGC reference pins its version as {form}; got {source!r}")
    if version_index + 1 >= len(segments):
        raise ConfigError(f"An NGC reference names a file after '<name>:<version>' ({form}); got {source!r}")
    path = "/".join(segments[version_index + 1 :])
    if ".." in path.split("/"):
        raise ConfigError(f"An NGC file path cannot contain '..': {source!r}")
    return NgcFileRef(artifact="/".join(segments[: version_index + 1]), path=path)


def _write_body(response: requests.Response, dest: Path) -> None:
    with dest.open("wb") as f:
        for chunk in response.iter_content(chunk_size=_CHUNK_BYTES):
            f.write(chunk)


def _download_http(url: str, dest: Path) -> None:
    with requests.get(url, stream=True, timeout=(30, 300)) as response:
        if response.status_code != 200:
            raise ConfigError(f"Download of {url} failed: HTTP {response.status_code}")
        _write_body(response, dest)


def _ngc_api_key() -> str:
    key = os.environ.get("NGC_API_KEY") or os.environ.get("NGC_CLI_API_KEY")
    if not key:
        raise ConfigError("An ngc:// input needs an NGC API key (nvapi-...) in NGC_API_KEY or NGC_CLI_API_KEY.")
    return key


def _download_ngc(ref: NgcFileRef, dest: Path) -> None:
    """Download the one file ``ref`` names from the NGC registry API, as a resource file, else as a model file.

    The key is the Bearer credential. The API redirects to a signed URL on another host, and requests drops the
    Authorization header on a redirect to another host, so the key is sent to the NGC API only.
    """
    team = f"/team/{ref.team}" if ref.team else ""
    headers = {"Authorization": f"Bearer {_ngc_api_key()}"}
    statuses = []
    for kind in ("resources", "models"):
        url = f"{NGC_API_URL}/org/{ref.org}{team}/{kind}/{ref.name}/versions/{ref.version}/files/{quote(ref.path)}"
        with requests.get(url, headers=headers, stream=True, timeout=(30, 300)) as response:
            if response.status_code == 200:
                _write_body(response, dest)
                return
            statuses.append(f"{kind[:-1]}: HTTP {response.status_code}")
    hint = " (is the key an NGC personal or service API key with access to it?)" if "HTTP 401" in str(statuses) else ""
    raise ConfigError(f"ngc://{ref.artifact}/{ref.path} was not downloaded ({'; '.join(statuses)}){hint}")


def fetch_input(source: str, *, cache_dir: Path, sha256: str | None = None) -> FetchedInput:
    """Return ``source`` as a local file, downloading it into ``cache_dir`` when it is remote.

    With ``sha256`` the file must have that digest, a remote one is downloaded only if the cache lacks it, and a
    mismatch is an error. Without it, a remote file is downloaded again on every call.
    """
    expected = _normalize_sha256(sha256)
    if not is_remote(source):
        path = _resolve_under_cwd_or_install(source)
        if not path.is_file():
            raise ConfigError(f"Input file not found: {source!r}")
        actual = file_sha256(path)
        if expected is not None and actual != expected:
            raise ConfigError(f"{source} has sha256 {actual}, expected {expected}")
        return FetchedInput(source=source, path=path, sha256=actual)

    name = Path(parse_ngc_ref(source).path if source.startswith(NGC_SCHEME) else urlparse(source).path).name
    if not name:
        raise ConfigError(f"The input URL names no file: {source!r}")
    folder = expected or "source-" + hashlib.sha256(source.encode()).hexdigest()[:16]
    dest = Path(cache_dir) / folder / name
    if expected is not None and dest.is_file() and file_sha256(dest) == expected:
        return FetchedInput(source=source, path=dest, sha256=expected)

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    partial.unlink(missing_ok=True)
    print(f"Downloading {source} to {dest}")
    try:
        if source.startswith(NGC_SCHEME):
            _download_ngc(parse_ngc_ref(source), partial)
        else:
            _download_http(source, partial)
        actual = file_sha256(partial)
        if expected is not None and actual != expected:
            raise ConfigError(f"{source} has sha256 {actual}, expected {expected}")
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Fetched {source}: {dest.stat().st_size} bytes, sha256 {actual}")
    return FetchedInput(source=source, path=dest, sha256=actual)


def extract_archive(archive: FetchedInput, dest: Path) -> Path:
    """Extract a tar archive (optionally compressed) into ``dest`` unless it already holds this archive's files.

    A marker records the sha256 of the archive whose extraction completed; anything else in ``dest`` is removed first.
    """
    marker = dest / ".extracted_sha256"
    if marker.is_file() and marker.read_text().strip() == archive.sha256:
        return dest
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    print(f"Extracting {archive.source} into {dest}")
    try:
        with tarfile.open(archive.path) as tar:
            # The "data" filter refuses absolute paths, links out of dest and special files.
            tar.extractall(dest, filter="data")
    except tarfile.TarError as e:
        raise ConfigError(f"Cannot extract {archive.source} (a tar archive is expected): {e}") from e
    marker.write_text(archive.sha256 + "\n")
    return dest
