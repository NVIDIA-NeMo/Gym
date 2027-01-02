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
"""The rows of a rollouts file that its run selected, for a reader that goes through the file once.

A rollouts file keeps every result its run saved. When a resume or a re-judgment supersedes one, the new row is
appended and the superseded one stays. The run selects one row per rollout: the last one saved for the latest attempt
that its manifest allocated.

``RolloutStore`` owns this rule and validates the run while it applies it. For that it reads every file of the run and
keeps all materialized inputs in memory, and it lives in a package above the exporters. An exporter reads every row
anyway, so it applies the rule in the same pass, with nothing more than the manifest.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from nemo_gym.config.config_types import ConfigError
from nemo_gym.config.global_config import ATTEMPT_INDEX_KEY_NAME
from nemo_gym.core.episode_context import maybe_rollout_id_from_run_body


# `rollouts.rollout_records.RUN_ID_KEY`, in a package above this one.
_RUN_ID_KEY = "_ng_run_id"


class _ManifestSelection(BaseModel):
    """The fields of ``RunManifest`` that say which attempts the run selected, with its defaults for older manifests."""

    schema_version: Literal[2] = 2
    selection_policy: Literal["latest_allocated"] = "latest_allocated"
    # By rollout id, the number its next attempt would get.
    next_attempt: dict[str, int]


class RowSelection:
    """Tells a reader of a rollouts file which rows to keep, one row at a time."""

    def __init__(self, latest_attempts: Mapping[str, int] | None) -> None:
        # The latest attempt of each rollout id. None: the file has no run manifest, so no row supersedes another.
        self._latest_attempts = latest_attempts

    @classmethod
    def read(cls, rollouts_fpath: Path) -> "RowSelection":
        """The selection of the run that wrote ``rollouts_fpath``, read from the manifest beside that file.

        A file without a manifest keeps all its rows: a failures sidecar, a merged file, or a run older than manifests.
        """
        output = rollouts_fpath.resolve()
        # Named as `rollouts.rollout_recovery.manifest_path_for` names it, in a package above this one.
        manifest_fpath = output.with_name(f"{output.stem}_manifest.json")
        try:
            manifest = _ManifestSelection.model_validate_json(manifest_fpath.read_bytes())
        except FileNotFoundError:
            return cls(None)
        except ValidationError as error:
            raise ConfigError(
                f"Cannot tell which rows of {rollouts_fpath} its run selected: "
                f"{manifest_fpath} is not a supported run manifest: {error}"
            ) from error
        return cls({rollout_id: following - 1 for rollout_id, following in manifest.next_attempt.items()})

    def key(self, row: Mapping[str, Any], line_no: int) -> str | int | None:
        """The key under which to keep ``row``, or None when a newer attempt of its rollout superseded it.

        A later row with the same key supersedes the row kept before. ``line_no`` is the key of a row that no other row
        can supersede: any row of a file without a manifest, and a row that names no rollout. Raises ``ValueError`` for a
        malformed rollout id or attempt number.
        """
        if self._latest_attempts is None:
            return line_no
        rollout_id = maybe_rollout_id_from_run_body(
            {name: value for name, value in row.items() if name != ATTEMPT_INDEX_KEY_NAME}
        )
        if rollout_id is None:
            return line_no
        attempt = row.get(ATTEMPT_INDEX_KEY_NAME, 0)
        if type(attempt) is not int or attempt < 0:
            raise ValueError(f"{ATTEMPT_INDEX_KEY_NAME} must be a non-negative integer; got {attempt!r}")
        # A row imported from before run manifests has no run id. Its attempt number can be missing or reused, so only a
        # later row supersedes it.
        if _RUN_ID_KEY in row and attempt < self._latest_attempts.get(rollout_id, 0):
            return None
        return rollout_id
