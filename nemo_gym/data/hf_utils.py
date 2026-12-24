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
import json
import shutil
from pathlib import Path
from typing import Literal

import yaml
from datasets import load_dataset
from datasets.exceptions import DatasetNotFoundError
from huggingface_hub import CommitOperationAdd, DatasetCard, HfApi, constants, get_token, hf_hub_download
from huggingface_hub.errors import RemoteEntryNotFoundError, RepositoryNotFoundError
from huggingface_hub.utils import HfHubHTTPError

from nemo_gym.config.config_types import (
    ConfigError,
    DownloadJsonlDatasetHuggingFaceConfig,
    UploadJsonlDatasetHuggingFaceConfig,
)
from nemo_gym.config.global_config import HF_TOKEN_KEY_NAME
from nemo_gym.config.server_metadata import visit_resources_server


class HuggingFaceDatasetAccessError(ConfigError, PermissionError):
    """Hugging Face refused access to a dataset repository: it is private, gated, or does not exist.

    A `ConfigError`, so the CLI prints the message without a traceback: the fix is a token setting.
    """


TokenSource = Literal["hf_token", "implicit"]


def hf_dataset_access_error_message(
    repo_id: str, *, token_source: TokenSource | None, implicit_tokens_enabled: bool
) -> str:
    """Say why a dataset repository could not be read and how to set `hf_token` for it.

    `token_source` is the token the Hub client sent: the configured `hf_token`, an implicit one (`HF_TOKEN` or the
    Hugging Face token file), or None.
    """
    setting = f"  {HF_TOKEN_KEY_NAME}: <your_hf_token>"
    if token_source == "hf_token":
        cause = f"Could not access dataset {repo_id!r} with the `{HF_TOKEN_KEY_NAME}` that is set."
        fix = f"Check the repository id and that this token has read access to it, or set one that does:\n{setting}"
    elif token_source == "implicit":
        cause = f"Could not access dataset {repo_id!r} with the Hugging Face token from HF_TOKEN or the token file."
        fix = (
            "Check the repository id and that this token has read access to it, or set one that does in env.yaml "
            f"(it takes precedence):\n{setting}"
        )
    else:
        cause = (
            f"Could not access dataset {repo_id!r} without a Hugging Face token. "
            "Public datasets download without one; a private or gated one needs one."
        )
        fix = (
            "Check the repository id. If it is right, set a read token (https://huggingface.co/settings/tokens) "
            f"in env.yaml:\n{setting}"
        )
        if implicit_tokens_enabled:
            fix += "\nor export HF_TOKEN."
    return (
        f"{cause}\n"
        "The repository is private, gated, or does not exist. "
        f"If it is gated, accept its terms at https://huggingface.co/datasets/{repo_id}.\n"
        f"{fix}"
    )


def _token_source(token: str | None) -> TokenSource | None:
    """Which token the Hub client sent: the explicit one, else an implicit one unless implicit tokens are off."""
    if token:
        return "hf_token"
    # With implicit tokens disabled the client sent none, so do not look one up (the lookup can itself fail).
    if not constants.HF_HUB_DISABLE_IMPLICIT_TOKEN and get_token():
        return "implicit"
    return None


def create_huggingface_client(token: str) -> HfApi:  # pragma: no cover
    client = HfApi(token=token)
    return client


def check_jsonl_format(file_path: str) -> bool:  # pragma: no cover
    """Check for the presence of the expected keys in the dataset"""
    required_keys = {"responses_create_params"}
    missing_keys_info = []

    try:
        with open(file_path, "r") as f:
            for line_number, line in enumerate(f, start=1):
                json_obj = json.loads(line)
                missing_keys = required_keys - json_obj.keys()
                if missing_keys:
                    missing_keys_info.append((line_number, missing_keys))

        if missing_keys_info:
            print(f"[Nemo-Gym] - Missing keys across {len(missing_keys_info)} lines: {missing_keys}")
            return False

    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"[Nemo-Gym] - Error reading or parsing the JSON file: {e}")
        return False

    return True


def download_hf_dataset_as_jsonl(
    config: DownloadJsonlDatasetHuggingFaceConfig,
) -> None:  # pragma: no cover
    """
    Download a HF dataset and save as JSONL.
    If `artifact_fpath` is provided, downloads that specific file using `hf_hub_download`.
    Otherwise, uses datasets.load_dataset() to handle structured datasets.

    `hf_token` is optional: public repositories download without one. When Hugging Face refuses access, this raises
    `HuggingFaceDatasetAccessError` naming `hf_token` and how to set it.
    """
    # An empty or blank `hf_token` (e.g. `+hf_token=$HF_TOKEN` with HF_TOKEN unset) means no token: sent as-is it
    # becomes an invalid Authorization header that fails every request, public ones included.
    token = (config.hf_token or "").strip() or None
    try:
        # artifact_fpath - download raw jsonl file
        if config.artifact_fpath:
            downloaded_path = hf_hub_download(
                repo_id=config.repo_id,
                filename=config.artifact_fpath,
                repo_type="dataset",
                token=token,
            )
            output_file = (
                Path(config.output_fpath or config.output_dirpath) / Path(config.artifact_fpath).name
                if config.output_dirpath
                else Path(config.output_fpath)
            )
            output_file.parent.mkdir(parents=True, exist_ok=True)

            # We copy the downloaded file from the cache to the target path
            # to allow renaming (e.g., artifact_fpath="something.jsonl" -> output_fpath="train.jsonl")
            shutil.copy(downloaded_path, output_file)
            print(f"[Nemo-Gym] - Downloaded {config.artifact_fpath} to: {output_file}")
            return

        # no artifact_fpath - use load_dataset() with split (if provided)
        if config.output_fpath:
            # Exact output path specified
            output_file = Path(config.output_fpath)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            ds = load_dataset(config.repo_id, split=config.split, token=token)
            ds.to_json(str(output_file))
            print(f"[Nemo-Gym] - Downloaded {config.split} split to: {output_file}")
        else:
            # Output directory specified
            output_dir = Path(config.output_dirpath)
            output_dir.mkdir(parents=True, exist_ok=True)

            if config.split:
                ds = load_dataset(config.repo_id, split=config.split, token=token)
                output_file = output_dir / f"{config.split}.jsonl"
                ds.to_json(str(output_file))
                print(f"[Nemo-Gym] - Downloaded {config.split} split to: {output_file}")
            else:
                # Download all
                ds = load_dataset(config.repo_id, token=token)
                for split_name, split_data in ds.items():
                    output_file = output_dir / f"{split_name}.jsonl"
                    split_data.to_json(str(output_file))
                    print(f"[Nemo-Gym] - Downloaded {split_name} split to: {output_file}")

    except (DatasetNotFoundError, RepositoryNotFoundError) as e:
        raise HuggingFaceDatasetAccessError(
            hf_dataset_access_error_message(
                config.repo_id,
                token_source=_token_source(token),
                implicit_tokens_enabled=not constants.HF_HUB_DISABLE_IMPLICIT_TOKEN,
            )
        ) from e
    except Exception as e:
        print(f"[Nemo-Gym] - Error downloading/converting dataset: {e}")
        raise


def upload_jsonl_dataset(
    config: UploadJsonlDatasetHuggingFaceConfig,
) -> None:  # pragma: no cover
    client = create_huggingface_client(config.hf_token)
    with open(config.resource_config_path, "r") as f:
        data = yaml.safe_load(f)

    domain = d.lower() + "-" if (d := visit_resources_server(data).to_dict().get("domain")) else ""
    resources_server = config.resource_config_path.split("/")[1]
    dataset_name = config.dataset_name or resources_server
    prefix = config.hf_dataset_prefix + "-" if config.hf_dataset_prefix else ""
    collection_id = (
        f"{config.hf_organization}/{config.hf_collection_name.lower().replace(' ', '-')}-{config.hf_collection_slug}"
    )

    repo_id = f"{config.hf_organization}/{prefix}{domain}{dataset_name}"

    # Dataset format check - only strict check for training data
    is_training = config.split.lower() == "train"
    if is_training and not check_jsonl_format(config.input_jsonl_fpath):
        print("[Nemo-Gym] - JSONL file format check failed.")
        return

    # Repo creation
    try:
        client.create_repo(repo_id=repo_id, token=config.hf_token, repo_type="dataset", private=True, exist_ok=True)
        print(f"[Nemo-Gym] - Repo '{repo_id}' is ready for use")
    except HfHubHTTPError as e:
        if config.create_pr and "403" in str(e):
            print(f"[Nemo-Gym] - Repo '{repo_id}' exists (no create permission, will create PR)")
        else:
            print(f"[Nemo-Gym] - Error creating repo: {e}")
            raise

    # Collection id + addition
    try:
        collection = client.get_collection(collection_id)
        if any(item.item_id.lower() == repo_id.lower() and item.item_type == "dataset" for item in collection.items):
            print(
                f"[Nemo-Gym] - Dataset '{dataset_name}' under Repo '{repo_id}' is already in Collection '{collection_id}'"
            )
        else:
            client.add_collection_item(collection_slug=collection_id, item_id=repo_id, item_type="dataset")
            print(f"[Nemo-Gym] - Dataset '{repo_id}' added to collection '{collection_id}'")
    except HfHubHTTPError as e:
        print(f"[Nemo-Gym] - Error adding to collection: {e}")
        raise

    # Commit the data and discovery metadata together, including when creating a PR.
    try:
        parent_commit = client.repo_info(repo_id, repo_type="dataset", revision=config.revision).sha
        try:
            card_path = hf_hub_download(
                repo_id=repo_id,
                filename="README.md",
                repo_type="dataset",
                revision=parent_commit,
                token=config.hf_token,
            )
            card = DatasetCard.load(card_path)
        except RemoteEntryNotFoundError:
            card = DatasetCard("")
        card.data.tags = list(dict.fromkeys([*(card.data.get("tags") or []), "rl-environment", "nemo-gym"]))
        commit_info = client.create_commit(
            repo_id=repo_id,
            operations=[
                CommitOperationAdd(
                    path_in_repo=Path(config.input_jsonl_fpath).name,
                    path_or_fileobj=config.input_jsonl_fpath,
                ),
                CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card).encode("utf-8")),
            ],
            token=config.hf_token,
            repo_type="dataset",
            create_pr=config.create_pr,
            revision=config.revision,
            parent_commit=parent_commit,
            commit_message=config.commit_message or f"Upload {Path(config.input_jsonl_fpath).name}",
            commit_description=config.commit_description,
        )
        if config.create_pr:
            print(f"[Nemo-Gym] - Pull Request created: {commit_info.pr_url}")
        else:
            print("[Nemo-Gym] - Dataset upload successful")
    except HfHubHTTPError as e:
        print(f"[Nemo-Gym] - Error uploading file: {e}")
        raise
