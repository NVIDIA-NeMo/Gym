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
from nemo_gym.config.config_types import DownloadJsonlDatasetHuggingFaceConfig
from nemo_gym.data.hf_utils import HfApi, HuggingFaceDatasetAccessError, download_hf_dataset_as_jsonl


class TestHFUtils:
    def test_sanity(self) -> None:
        HfApi()


def _response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code, request=httpx.Request("GET", "https://huggingface.co/datasets/org/repo"))


class _FakeDataset:
    def to_json(self, path: str) -> None:
        Path(path).write_text('{"responses_create_params": {"input": "q"}}\n')


class TestDownloadHFDatasetAsJsonl:
    def test_public_split_downloads_without_token(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = []

        def fake_load_dataset(repo_id: str, *, split: str, token: str | None) -> _FakeDataset:
            calls.append((repo_id, split, token))
            return _FakeDataset()

        monkeypatch.setattr(nemo_gym.data.hf_utils, "load_dataset", fake_load_dataset)
        output = tmp_path / "validation.jsonl"

        download_hf_dataset_as_jsonl(
            DownloadJsonlDatasetHuggingFaceConfig(repo_id="org/public", split="validation", output_fpath=str(output))
        )

        assert calls == [("org/public", "validation", None)]
        assert output.read_text().startswith('{"responses_create_params"')

    @pytest.mark.parametrize(
        ("hf_token", "cached_token", "expected"),
        [
            (None, None, "without a Hugging Face token"),
            ("hf_fake", None, "with the Hugging Face token in use"),  # pragma: allowlist secret
            (None, "hf_cached", "with the Hugging Face token in use"),  # pragma: allowlist secret
        ],
    )
    def test_refused_split_names_hf_token(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        hf_token: str | None,
        cached_token: str | None,
        expected: str,
    ) -> None:
        def refuse(repo_id: str, **_: object) -> None:
            raise DatasetNotFoundError(f"Dataset '{repo_id}' is a gated dataset on the Hub.")

        monkeypatch.setattr(nemo_gym.data.hf_utils, "load_dataset", refuse)
        monkeypatch.setattr(nemo_gym.data.hf_utils, "get_token", lambda: cached_token)
        monkeypatch.setattr(nemo_gym.data.hf_utils.constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False)

        with pytest.raises(HuggingFaceDatasetAccessError) as exc_info:
            download_hf_dataset_as_jsonl(
                DownloadJsonlDatasetHuggingFaceConfig(
                    repo_id="org/gated",
                    split="train",
                    output_fpath=str(tmp_path / "train.jsonl"),
                    hf_token=hf_token,
                )
            )

        message = str(exc_info.value)
        assert expected in message
        assert "env.yaml:\n  hf_token: <your_hf_token>" in message
        assert "https://huggingface.co/datasets/org/gated" in message
        assert isinstance(exc_info.value.__cause__, DatasetNotFoundError)

    @pytest.mark.parametrize(
        ("hf_token", "implicit_disabled", "expected"),
        [
            (None, True, "without a Hugging Face token"),
            ("hf_fake", True, "with the Hugging Face token in use"),  # pragma: allowlist secret
            (None, False, "with the Hugging Face token in use"),
        ],
    )
    def test_disabled_implicit_token_is_not_looked_up(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        hf_token: str | None,
        implicit_disabled: bool,
        expected: str,
    ) -> None:
        """With HF_HUB_DISABLE_IMPLICIT_TOKEN the client sends no implicit token, so the message must not look one up
        (the lookup can raise); an explicit token still counts, and with the flag off a cached token counts."""
        lookups = []

        def get_token() -> str:
            lookups.append(True)
            return "hf_cached"  # pragma: allowlist secret

        def refuse(repo_id: str, **_: object) -> None:
            raise DatasetNotFoundError(f"Dataset '{repo_id}' is a gated dataset on the Hub.")

        monkeypatch.setattr(nemo_gym.data.hf_utils, "load_dataset", refuse)
        monkeypatch.setattr(nemo_gym.data.hf_utils, "get_token", get_token)
        monkeypatch.setattr(nemo_gym.data.hf_utils.constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", implicit_disabled)

        with pytest.raises(HuggingFaceDatasetAccessError, match=expected) as exc_info:
            download_hf_dataset_as_jsonl(
                DownloadJsonlDatasetHuggingFaceConfig(
                    repo_id="org/gated", split="train", output_fpath=str(tmp_path / "train.jsonl"), hf_token=hf_token
                )
            )

        assert isinstance(exc_info.value.__cause__, DatasetNotFoundError)
        assert lookups == ([] if implicit_disabled or hf_token else [True])

    @pytest.mark.parametrize("error_type", [GatedRepoError, RepositoryNotFoundError])
    def test_refused_artifact_names_hf_token(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[RepositoryNotFoundError]
    ) -> None:
        def refuse(**_: object) -> None:
            raise error_type("refused", response=_response(401))

        monkeypatch.setattr(nemo_gym.data.hf_utils, "hf_hub_download", refuse)
        monkeypatch.setattr(nemo_gym.data.hf_utils, "get_token", lambda: None)

        with pytest.raises(HuggingFaceDatasetAccessError, match="without a Hugging Face token"):
            download_hf_dataset_as_jsonl(
                DownloadJsonlDatasetHuggingFaceConfig(
                    repo_id="org/private", artifact_fpath="train.jsonl", output_fpath=str(tmp_path / "train.jsonl")
                )
            )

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
            download_hf_dataset_as_jsonl(
                DownloadJsonlDatasetHuggingFaceConfig(
                    repo_id="org/public", artifact_fpath="missing.jsonl", output_fpath=str(tmp_path / "x.jsonl")
                )
            )
        assert not isinstance(exc_info.value, HuggingFaceDatasetAccessError)

    def test_empty_token_downloads_as_no_token(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """`+hf_token=$HF_TOKEN` with HF_TOKEN unset gives an empty string; the Hub client would send `Bearer ` and the
        request would fail, so an empty token must be passed as None."""
        calls = []

        def fake_load_dataset(repo_id: str, *, split: str, token: str | None) -> _FakeDataset:
            calls.append(token)
            return _FakeDataset()

        monkeypatch.setattr(nemo_gym.data.hf_utils, "load_dataset", fake_load_dataset)

        download_hf_dataset_as_jsonl(
            DownloadJsonlDatasetHuggingFaceConfig(
                repo_id="org/public", split="validation", output_fpath=str(tmp_path / "v.jsonl"), hf_token=""
            )
        )

        assert calls == [None]

    @pytest.mark.parametrize(
        "error",
        [
            # What `datasets` raises on the split path for 403, 429 and 5xx responses, and with the network down.
            FileNotFoundError("Couldn't find any data file at org/public."),
            ConnectionError("Couldn't reach 'org/public' on the Hub (LocalEntryNotFoundError)"),
        ],
    )
    def test_other_split_errors_pass_through(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
    ) -> None:
        def fail(repo_id: str, **_: object) -> None:
            raise error

        monkeypatch.setattr(nemo_gym.data.hf_utils, "load_dataset", fail)

        with pytest.raises(type(error)) as exc_info:
            download_hf_dataset_as_jsonl(
                DownloadJsonlDatasetHuggingFaceConfig(
                    repo_id="org/public", split="train", output_fpath=str(tmp_path / "train.jsonl")
                )
            )
        assert not isinstance(exc_info.value, HuggingFaceDatasetAccessError)

    def test_unknown_split_passes_through(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def unknown_split(repo_id: str, **_: object) -> None:
            raise ValueError('Unknown split "test".')

        monkeypatch.setattr(nemo_gym.data.hf_utils, "load_dataset", unknown_split)

        with pytest.raises(ValueError, match="Unknown split") as exc_info:
            download_hf_dataset_as_jsonl(
                DownloadJsonlDatasetHuggingFaceConfig(
                    repo_id="org/public", split="test", output_fpath=str(tmp_path / "test.jsonl")
                )
            )
        assert not isinstance(exc_info.value, HuggingFaceDatasetAccessError)
