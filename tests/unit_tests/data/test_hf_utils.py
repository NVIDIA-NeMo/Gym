# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from pathlib import Path

import httpx
import pytest
from datasets.exceptions import DatasetNotFoundError
from huggingface_hub.errors import GatedRepoError, RemoteEntryNotFoundError, RepositoryNotFoundError

import nemo_gym.data.hf_utils
from nemo_gym.cli.utils import exit_cleanly_on_config_error
from nemo_gym.config.config_types import ConfigError, DownloadJsonlDatasetHuggingFaceConfig
from nemo_gym.data.hf_utils import HfApi, HuggingFaceDatasetAccessError, download_hf_dataset_as_jsonl


class TestHFUtils:
    def test_sanity(self) -> None:
        HfApi()


def _response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code, request=httpx.Request("GET", "https://huggingface.co/datasets/org/repo"))


class _FakeDataset:
    def to_json(self, path: str) -> None:
        Path(path).write_text('{"responses_create_params": {"input": "q"}}\n')


_GATED = "Could not access dataset 'org/gated'"
_REPO_LINE = (
    "The repository is private, gated, or does not exist. "
    "If it is gated, accept its terms at https://huggingface.co/datasets/org/gated.\n"
)
_NO_TOKEN_MESSAGE = (
    f"{_GATED} without a Hugging Face token. Public datasets download without one; a private or gated one needs one.\n"
    + _REPO_LINE
    + "Check the repository id. If it is right, set a read token (https://huggingface.co/settings/tokens) in env.yaml:\n"
    "  hf_token: <your_hf_token>"
)
_HF_TOKEN_MESSAGE = (
    f"{_GATED} with the `hf_token` that is set.\n"
    + _REPO_LINE
    + "Check the repository id and that this token has read access to it, or set one that does:\n"
    "  hf_token: <your_hf_token>"
)
_IMPLICIT_TOKEN_MESSAGE = (
    f"{_GATED} with the Hugging Face token from HF_TOKEN or the token file.\n"
    + _REPO_LINE
    + "Check the repository id and that this token has read access to it, or set one that does in env.yaml "
    "(it takes precedence):\n"
    "  hf_token: <your_hf_token>"
)


def _config(
    path: str, tmp_path: Path, hf_token: str | None, repo_id: str = "org/public"
) -> DownloadJsonlDatasetHuggingFaceConfig:
    """A download config for each of the four download paths."""
    fields = {
        "artifact": {"artifact_fpath": "train.jsonl", "output_fpath": str(tmp_path / "out.jsonl")},
        "split_to_file": {"split": "train", "output_fpath": str(tmp_path / "train.jsonl")},
        "split_to_dir": {"split": "train", "output_dirpath": str(tmp_path)},
        "all_splits_to_dir": {"output_dirpath": str(tmp_path)},
    }[path]
    return DownloadJsonlDatasetHuggingFaceConfig(repo_id=repo_id, hf_token=hf_token, **fields)


class TestDownloadHFDatasetAsJsonl:
    @pytest.mark.parametrize("path", ["artifact", "split_to_file", "split_to_dir", "all_splits_to_dir"])
    @pytest.mark.parametrize(
        ("hf_token", "sent"),
        [
            (None, None),
            # `+hf_token=$HF_TOKEN` with HF_TOKEN unset gives ""; sent as-is, "Bearer " fails every request.
            ("", None),
            ("   ", None),
            ("hf_x", "hf_x"),  # pragma: allowlist secret
        ],
    )
    def test_token_reaches_every_download_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, hf_token: str | None, sent: str | None
    ) -> None:
        """Public repositories download with no token, and a configured token reaches the Hub on every path."""
        tokens = []
        cached_file = tmp_path / "cached.jsonl"
        cached_file.write_text("{}\n")

        def fake_hf_hub_download(*, token: str | None, **_: object) -> str:
            tokens.append(token)
            return str(cached_file)

        def fake_load_dataset(repo_id: str, *, token: str | None, split: str | None = None) -> object:
            tokens.append(token)
            return _FakeDataset() if split else {"train": _FakeDataset()}

        monkeypatch.setattr(nemo_gym.data.hf_utils, "hf_hub_download", fake_hf_hub_download)
        monkeypatch.setattr(nemo_gym.data.hf_utils, "load_dataset", fake_load_dataset)

        download_hf_dataset_as_jsonl(_config(path, tmp_path, hf_token))

        assert tokens == [sent]

    @pytest.mark.parametrize(
        ("hf_token", "implicit_disabled", "expected", "looked_up"),
        [
            (None, False, _NO_TOKEN_MESSAGE + "\nor export HF_TOKEN.", True),
            # With implicit tokens off, HF_TOKEN is ignored: do not suggest it, and do not look a token up.
            (None, True, _NO_TOKEN_MESSAGE, False),
            # A blank hf_token (spaces only) is sent as no token, so the message must not say a token was set.
            ("   ", False, _NO_TOKEN_MESSAGE + "\nor export HF_TOKEN.", True),
            ("hf_x", False, _HF_TOKEN_MESSAGE, False),  # pragma: allowlist secret
            ("hf_x", True, _HF_TOKEN_MESSAGE, False),  # pragma: allowlist secret
        ],
    )
    def test_refused_download_names_hf_token(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        hf_token: str | None,
        implicit_disabled: bool,
        expected: str,
        looked_up: bool,
    ) -> None:
        lookups = []

        def get_token() -> None:
            lookups.append(True)
            return None

        def refuse(repo_id: str, **_: object) -> None:
            raise DatasetNotFoundError(f"Dataset '{repo_id}' is a gated dataset on the Hub.")

        monkeypatch.setattr(nemo_gym.data.hf_utils, "load_dataset", refuse)
        monkeypatch.setattr(nemo_gym.data.hf_utils, "get_token", get_token)
        monkeypatch.setattr(nemo_gym.data.hf_utils.constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", implicit_disabled)

        with pytest.raises(HuggingFaceDatasetAccessError) as exc_info:
            download_hf_dataset_as_jsonl(_config("split_to_file", tmp_path, hf_token, repo_id="org/gated"))

        assert str(exc_info.value) == expected
        assert lookups == ([True] if looked_up else [])
        assert isinstance(exc_info.value.__cause__, DatasetNotFoundError)
        assert isinstance(exc_info.value, PermissionError)

    def test_refused_with_implicit_token_names_its_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(repo_id: str, **_: object) -> None:
            raise DatasetNotFoundError(f"Dataset '{repo_id}' is a gated dataset on the Hub.")

        monkeypatch.setattr(nemo_gym.data.hf_utils, "load_dataset", refuse)
        monkeypatch.setattr(nemo_gym.data.hf_utils, "get_token", lambda: "hf_cached")
        monkeypatch.setattr(nemo_gym.data.hf_utils.constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False)

        with pytest.raises(HuggingFaceDatasetAccessError) as exc_info:
            download_hf_dataset_as_jsonl(_config("split_to_file", tmp_path, None, repo_id="org/gated"))

        assert str(exc_info.value) == _IMPLICIT_TOKEN_MESSAGE

    @pytest.mark.parametrize("error_type", [GatedRepoError, RepositoryNotFoundError])
    def test_refused_artifact_names_hf_token(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[RepositoryNotFoundError]
    ) -> None:
        def refuse(**_: object) -> None:
            raise error_type("refused", response=_response(401))

        monkeypatch.setattr(nemo_gym.data.hf_utils, "hf_hub_download", refuse)
        monkeypatch.setattr(nemo_gym.data.hf_utils, "get_token", lambda: None)
        monkeypatch.setattr(nemo_gym.data.hf_utils.constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", True)

        with pytest.raises(HuggingFaceDatasetAccessError) as exc_info:
            download_hf_dataset_as_jsonl(_config("artifact", tmp_path, None, repo_id="org/gated"))

        assert str(exc_info.value) == _NO_TOKEN_MESSAGE
        assert isinstance(exc_info.value.__cause__, error_type)

    def test_cli_prints_the_message_without_a_traceback(self, capsys: pytest.CaptureFixture[str]) -> None:
        @exit_cleanly_on_config_error
        def command() -> None:
            raise HuggingFaceDatasetAccessError(_NO_TOKEN_MESSAGE)

        assert issubclass(HuggingFaceDatasetAccessError, ConfigError)
        with pytest.raises(SystemExit) as exc_info:
            command()

        assert exc_info.value.code == 1
        out = capsys.readouterr().out
        assert "Error:" in out and "hf_token: <your_hf_token>" in out and "Traceback" not in out

    @pytest.mark.parametrize(
        "error",
        [
            RemoteEntryNotFoundError("no such file in the repository", response=_response(404)),
            ConnectionError("network down"),
        ],
    )
    def test_other_artifact_errors_pass_through(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
    ) -> None:
        def fail(**_: object) -> None:
            raise error

        monkeypatch.setattr(nemo_gym.data.hf_utils, "hf_hub_download", fail)

        with pytest.raises(type(error)) as exc_info:
            download_hf_dataset_as_jsonl(_config("artifact", tmp_path, None))
        assert not isinstance(exc_info.value, HuggingFaceDatasetAccessError)

    @pytest.mark.parametrize(
        "error",
        [
            # What `datasets` raises on the split path for 403, 429 and 5xx responses, and with the network down.
            FileNotFoundError("Couldn't find any data file at org/public."),
            ConnectionError("Couldn't reach 'org/public' on the Hub (LocalEntryNotFoundError)"),
            ValueError('Unknown split "test".'),
        ],
    )
    def test_other_split_errors_pass_through(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
    ) -> None:
        def fail(repo_id: str, **_: object) -> None:
            raise error

        monkeypatch.setattr(nemo_gym.data.hf_utils, "load_dataset", fail)

        with pytest.raises(type(error)) as exc_info:
            download_hf_dataset_as_jsonl(_config("split_to_file", tmp_path, None))
        assert not isinstance(exc_info.value, HuggingFaceDatasetAccessError)
