# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import tarfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pytest import MonkeyPatch

from nemo_gym.config.config_types import ConfigError
from nemo_gym.data.remote_inputs import (
    extract_archive,
    fetch_input,
    parse_ngc_ref,
    remote_inputs_dir_for,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _http_response(body: bytes, status: int = 200) -> MagicMock:
    response = MagicMock(status_code=status)
    response.__enter__.return_value = response
    response.iter_content.return_value = [body]
    return response


class TestNgcRef:
    @pytest.mark.parametrize(
        "ref, artifact, path, team",
        [
            ("ngc://example/sample-team/traces:v1/a.jsonl", "example/sample-team/traces:v1", "a.jsonl", "sample-team"),
            ("ngc://org/data:v2/dir/b.tar", "org/data:v2", "dir/b.tar", None),
        ],
    )
    def test_parse(self, ref: str, artifact: str, path: str, team: str | None) -> None:
        parsed = parse_ngc_ref(ref)

        assert (parsed.artifact, parsed.path, parsed.team) == (artifact, path, team)

    @pytest.mark.parametrize(
        "ref, error",
        [
            ("ngc://org/team/data/a.jsonl", "pins its version"),
            ("ngc://org/team/data:v1", "names a file"),
            ("ngc://org/team/data:v1/../x", "cannot contain"),
        ],
    )
    def test_refused(self, ref: str, error: str) -> None:
        with pytest.raises(ConfigError, match=error):
            parse_ngc_ref(ref)


class TestFetchLocal:
    def test_a_local_file_is_used_in_place(self, tmp_path: Path) -> None:
        path = tmp_path / "rows.jsonl"
        path.write_bytes(b"{}\n")

        fetched = fetch_input(str(path), cache_dir=tmp_path / "cache", sha256=_sha(b"{}\n"))

        assert fetched.path == path and fetched.sha256 == _sha(b"{}\n")
        assert not (tmp_path / "cache").exists()

    def test_a_missing_file_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="Input file not found"):
            fetch_input(str(tmp_path / "nope.jsonl"), cache_dir=tmp_path)

    def test_a_bad_pin_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="Not a sha256"):
            fetch_input("x", cache_dir=tmp_path, sha256="abc")


class TestFetchHttp:
    url = "https://example.com/data/rows.jsonl"

    def test_a_pinned_download_is_reused(self, tmp_path: Path) -> None:
        body = b'{"a": 1}\n'
        with patch("nemo_gym.data.remote_inputs.requests.get", return_value=_http_response(body)) as get:
            first = fetch_input(self.url, cache_dir=tmp_path, sha256="sha256:" + _sha(body))
            second = fetch_input(self.url, cache_dir=tmp_path, sha256=_sha(body))

        assert get.call_count == 1
        assert first.path == second.path == tmp_path / _sha(body) / "rows.jsonl"
        assert first.path.read_bytes() == body

    def test_an_unpinned_download_is_fetched_each_time(self, tmp_path: Path) -> None:
        with patch(
            "nemo_gym.data.remote_inputs.requests.get", side_effect=[_http_response(b"1"), _http_response(b"2")]
        ):
            fetch_input(self.url, cache_dir=tmp_path)
            fetched = fetch_input(self.url, cache_dir=tmp_path)

        assert fetched.path.read_bytes() == b"2" and fetched.sha256 == _sha(b"2")

    def test_a_digest_mismatch_leaves_nothing_behind(self, tmp_path: Path) -> None:
        with patch("nemo_gym.data.remote_inputs.requests.get", return_value=_http_response(b"wrong")):
            with pytest.raises(ConfigError, match="has sha256"):
                fetch_input(self.url, cache_dir=tmp_path, sha256=_sha(b"right"))

        assert not any(path.is_file() for path in tmp_path.rglob("*"))

    def test_an_http_error_is_reported(self, tmp_path: Path) -> None:
        with patch("nemo_gym.data.remote_inputs.requests.get", return_value=_http_response(b"", status=404)):
            with pytest.raises(ConfigError, match="HTTP 404"):
                fetch_input(self.url, cache_dir=tmp_path)


class TestFetchNgc:
    ref = "ngc://example/sample-team/turbo:v1/sub/rows.jsonl"
    api = "https://api.ngc.nvidia.com/v2/org/example/team/sample-team"

    @pytest.fixture(autouse=True)
    def _key(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.delenv("NGC_CLI_API_KEY", raising=False)
        monkeypatch.setenv("NGC_API_KEY", "nvapi-test")

    def test_only_the_named_file_of_the_resource_is_fetched(self, tmp_path: Path) -> None:
        with patch("nemo_gym.data.remote_inputs.requests.get", return_value=_http_response(b"x\n")) as get:
            fetched = fetch_input(self.ref, cache_dir=tmp_path, sha256=_sha(b"x\n"))

        assert fetched.path == tmp_path / _sha(b"x\n") / "rows.jsonl"
        assert fetched.path.read_bytes() == b"x\n"
        get.assert_called_once()
        assert get.call_args.args[0] == f"{self.api}/resources/turbo/versions/v1/files/sub/rows.jsonl"
        assert get.call_args.kwargs["headers"] == {"Authorization": "Bearer nvapi-test"}

    def test_a_model_is_fetched_after_the_resource_try(self, tmp_path: Path) -> None:
        responses = [_http_response(b"", status=404), _http_response(b"x\n")]
        with patch("nemo_gym.data.remote_inputs.requests.get", side_effect=responses) as get:
            fetched = fetch_input(self.ref, cache_dir=tmp_path)

        assert fetched.path.read_bytes() == b"x\n"
        assert [call.args[0] for call in get.call_args_list] == [
            f"{self.api}/resources/turbo/versions/v1/files/sub/rows.jsonl",
            f"{self.api}/models/turbo/versions/v1/files/sub/rows.jsonl",
        ]

    def test_an_org_without_a_team_and_a_path_needing_quoting(self, tmp_path: Path) -> None:
        with patch("nemo_gym.data.remote_inputs.requests.get", return_value=_http_response(b"x")) as get:
            fetch_input("ngc://org/data:v2/a b.jsonl", cache_dir=tmp_path)

        assert (
            get.call_args.args[0]
            == "https://api.ngc.nvidia.com/v2/org/org/resources/data/versions/v2/files/a%20b.jsonl"
        )

    def test_the_cli_key_variable_is_read(self, tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.delenv("NGC_API_KEY")
        monkeypatch.setenv("NGC_CLI_API_KEY", "nvapi-cli")
        with patch("nemo_gym.data.remote_inputs.requests.get", return_value=_http_response(b"x")) as get:
            fetch_input(self.ref, cache_dir=tmp_path)

        assert get.call_args.kwargs["headers"] == {"Authorization": "Bearer nvapi-cli"}

    def test_a_file_in_neither_kind_is_an_error(self, tmp_path: Path) -> None:
        responses = [_http_response(b"", status=401), _http_response(b"", status=401)]
        with patch("nemo_gym.data.remote_inputs.requests.get", side_effect=responses):
            with pytest.raises(ConfigError, match="resource: HTTP 401; model: HTTP 401.*API key"):
                fetch_input(self.ref, cache_dir=tmp_path)

        assert not any(path.is_file() for path in tmp_path.rglob("*"))

    def test_a_key_is_required(self, tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.delenv("NGC_API_KEY")

        with pytest.raises(ConfigError, match="needs an NGC API key"):
            fetch_input(self.ref, cache_dir=tmp_path)


def _archive(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


class TestExtractArchive:
    def test_extracts_once_per_archive(self, tmp_path: Path) -> None:
        first = fetch_input(str(_archive(tmp_path / "a.tar", {"v1.mp4": b"1"})), cache_dir=tmp_path)
        dest = extract_archive(first, tmp_path / "media")
        (dest / "v1.mp4").write_bytes(b"touched")

        extract_archive(first, dest)
        assert (dest / "v1.mp4").read_bytes() == b"touched"

        second = fetch_input(str(_archive(tmp_path / "b.tar", {"v2.mp4": b"2"})), cache_dir=tmp_path)
        extract_archive(second, dest)
        assert sorted(path.name for path in dest.glob("*.mp4")) == ["v2.mp4"]

    def test_a_path_out_of_the_destination_is_refused(self, tmp_path: Path) -> None:
        archive = fetch_input(str(_archive(tmp_path / "bad.tar", {"../escape.mp4": b"x"})), cache_dir=tmp_path)

        with pytest.raises(ConfigError, match="Cannot extract"):
            extract_archive(archive, tmp_path / "media")
        assert not (tmp_path / "escape.mp4").exists()


def test_the_download_dir_defaults_beside_the_output(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    assert remote_inputs_dir_for(None, Path("results") / "rollouts.jsonl") == tmp_path / "results" / "remote_inputs"
    assert remote_inputs_dir_for("/shared/cache", tmp_path / "rollouts.jsonl") == Path("/shared/cache")
