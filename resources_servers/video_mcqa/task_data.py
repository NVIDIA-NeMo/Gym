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
"""Task-data schemas of the prepared video multiple-choice rows.

Mirrors the wire: ``VideoMCQAVerifyRequest`` and ``VideoMMEV2VerifyRequest`` read ``task_id`` and ``setting``
top-level and ``verifier_metadata`` as task.py's ``VerifierMetadata``, whose fields (``task_id`` aside, which both
places carry) only that container holds. Agentic rows (``prepare.py --setting agentic``) also carry a
``video_binding``: the video that the resources server puts into each episode's sandbox. ``annotation_warnings`` is
preparation provenance (``duplicate_option_text``), outside model inputs. ``VideoMCQATaskData`` is the shared shape
that VideoMME-v2 uses; ``TaskData``, the rows of this server (a VideoMME-v1, LVBench or question-set cohort), has no
VideoMME-v2 level or group. VideoMME-v1 and LVBench add their four choices. An agentic row whose videos are too
large to upload for every episode names a ``preloaded_media`` instead: media its sandbox image already holds.
"""

from pathlib import PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_NESTED = {"legacy_location": "verifier_metadata"}


def _text(value: str) -> str:
    if not value.strip() or "\x00" in value:
        raise ValueError("must be a nonempty string without NUL bytes")
    return value


Text = Annotated[str, AfterValidator(_text)]
NestedText = Annotated[Text, Field(json_schema_extra=_NESTED)]


class FileBinding(BaseModel):
    """A host file the resources server checks and copies into the episode's sandbox (sandbox.py).

    ``source`` is a host path (relative paths start at the Gym repository root), ``sandbox_path`` is relative to the
    sandbox's media root, and ``sha256`` is the digest the copy in the sandbox must have.
    """

    model_config = ConfigDict(extra="forbid")

    source: Text
    sandbox_path: Text
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def relative_path(self) -> Self:
        path = PurePosixPath(self.sandbox_path)
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or any(char in self.sandbox_path for char in "\r\n\\")
        ):
            raise ValueError("sandbox video binding must be a safe workspace-relative path")
        return self


class VideoBinding(FileBinding):
    """The source video the resources server checks and copies into the episode's sandbox (sandbox.py)."""


class PreloadedMedia(BaseModel):
    """Media that the sandbox image already holds, for videos too large to upload for every episode (sandbox.py).

    ``image`` names the image in the resources server's ``sandbox_preloaded_images``, which maps it to an image
    reference. ``catalog`` is the absolute sandbox path of the image's catalog: a JSON object whose ``videos`` list
    gives each preloaded file's absolute ``path`` inside the sandbox's media root and its size in ``bytes``. The seed
    checks that the catalog has ``catalog_sha256`` and every file it lists that size, and copies only ``files`` into
    the sandbox: host files the model reads besides the media, such as a description of the videos.
    """

    model_config = ConfigDict(extra="forbid")

    image: Text
    catalog: Text
    catalog_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    files: list[FileBinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def sandbox_paths(self) -> Self:
        path = PurePosixPath(self.catalog)
        if not path.is_absolute() or ".." in path.parts or any(char in self.catalog for char in "\r\n\\"):
            raise ValueError("catalog must be an absolute sandbox path")
        if len({file.sandbox_path for file in self.files}) != len(self.files):
            raise ValueError("files must go to distinct sandbox paths")
        return self


class VideoMCQATaskData(BaseModel):
    """One prepared question; extra keys are kept, as the verify request keeps them, and reported."""

    model_config = ConfigDict(extra="allow")

    task_id: Text
    setting: Literal["single_turn", "agentic"]
    expected_answer: str = Field(json_schema_extra=_NESTED)
    option_count: int = Field(ge=2, le=len(LABELS), json_schema_extra=_NESTED)
    question: NestedText
    options: list[Text] = Field(min_length=2, max_length=len(LABELS), json_schema_extra=_NESTED)
    dataset_source: NestedText
    dataset_revision: str = Field(pattern=r"^[0-9a-f]{40}$", json_schema_extra=_NESTED)
    video_id: NestedText
    video_source: NestedText
    video_sha256: str = Field(pattern=r"^[0-9a-f]{64}$", json_schema_extra=_NESTED)
    level: int | None = Field(default=None, ge=1, json_schema_extra=_NESTED)
    group_id: Text | None = Field(default=None, json_schema_extra=_NESTED)
    video_binding: VideoBinding | None = None
    preloaded_media: PreloadedMedia | None = None
    annotation_warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def answer_and_binding(self) -> Self:
        if self.expected_answer not in tuple(LABELS[: self.option_count]):
            raise ValueError("expected_answer must be one available uppercase choice label")
        if len(self.options) != self.option_count:
            raise ValueError("options must hold one text per choice, in label order")
        if self.setting == "agentic" and (self.video_binding is None) == (self.preloaded_media is None):
            raise ValueError("An agentic row needs the video_binding or the preloaded_media its agent reads")
        return self


class TaskData(VideoMCQATaskData):
    """Rows of a VideoMME-v1, LVBench or question-set cohort: no VideoMME-v2 level or group."""

    @model_validator(mode="after")
    def ungrouped(self) -> Self:
        if self.level is not None or self.group_id is not None:
            raise ValueError("VideoMME-v1/LVBench and question sets have no v2 group or level")
        return self
