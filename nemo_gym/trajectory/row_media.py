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
"""Rollout rows that store each large ``data:`` URL once, by reference (``row_media: reference``).

A finished row can hold the same screenshot several times: in the agent's observation records, in the
trajectory's invocation conversation and in its tool call outputs, and, with inline model-call payloads, in every
later request. With ``row_media: reference`` the evidence keys of a row (``ROW_MEDIA_KEYS``) keep ``null`` where an
image field (``ROW_MEDIA_FIELDS``) held a data URL of at least ``BLOB_MIN_CHARS`` characters, the URL is written once
per rollout as a blob named by its SHA-256, and the row lists every replaced place under ``ng_row_media``, outside
the payload:

.. code-block:: json

    {"ng_trajectory": {"tool_calls": [{"output": [{"type": "input_image", "image_url": null}]}]},
     "ng_row_media": {"version": 1, "root": "model_call_capture_dir", "dir": "blobs/3-0",
                      "blobs": [[["ng_trajectory", "tool_calls", 0, "output", 0, "image_url"], "9f2c...e1"]]}}

``root`` says which directory ``dir`` is relative to: the run's ``model_call_capture_dir``, whose ``blobs/<rollout
id>`` the delta capture format also uses, so an image the model was sent is not stored again; or the directory of
the rollouts file when the run has no capture dir. The harness output (``response``) and the task input are never
changed. :func:`restore_row_media` gives back the row exactly as it was before.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from nemo_gym.trajectory.trajectory_record import (
    NG_AGENT_OBSERVATIONS_KEY,
    NG_TRAJECTORY_KEY,
    NG_VERIFIER_INVOCATIONS_KEY,
    ObservationModel,
)
from nemo_gym.utils.data_url_blobs import (
    BLOB_DIR_NAME,
    BLOB_MIN_CHARS,
    SHA256_HEX_PATTERN,
    extract_data_urls,
    fsync_directory,
    write_blob,
)


logger = logging.getLogger(__name__)

RowMedia = Literal["inline", "reference"]
RowMediaRoot = Literal["model_call_capture_dir", "rollouts_dir"]

NG_ROW_MEDIA_KEY = "ng_row_media"
ROW_MEDIA_VERSION = 1
CAPTURE_ROOT: RowMediaRoot = "model_call_capture_dir"
ROLLOUTS_ROOT: RowMediaRoot = "rollouts_dir"
# The evidence keys Gym attaches to a row. The harness output and the task input stay as the harness returned them:
# verification recovery and training read them.
ROW_MEDIA_KEYS = (NG_AGENT_OBSERVATIONS_KEY, NG_TRAJECTORY_KEY, "ng_model_call_capture", NG_VERIFIER_INVOCATIONS_KEY)
# The image fields whose data URLs are referenced, as the keys that end their path: a Responses image or screenshot
# keeps its URL in ``image_url``, a Chat Completions image part in ``image_url.url``. Their schemas accept null. Other
# data URLs stay inline, since their fields must stay strings: a file's ``file_data``, a video's URL, and a URL held as
# text (a tool output or message that is the URL itself).
ROW_MEDIA_FIELDS = frozenset({("image_url",), ("image_url", "url")})
# One name of a relative path: any file name a rollouts file can have (spaces, "@" and "+" included), but no
# separator, and no leading dot, so "." and ".." can never step out of the root.
_DIR_PART = re.compile(r"[^/\\\x00.][^/\\\x00]*")
# The stem suffix of a run's failures sidecar (``failures_path_for``).
_FAILURES_SUFFIX = "_failures"


class RowMediaConfig(BaseModel):
    """The run-wide ``row_media`` setting from Gym's global config: ``inline`` (the default) or ``reference``."""

    row_media: RowMedia = "inline"


def row_media_from_config(global_config_dict: Any) -> RowMedia:
    """Whether written rows keep large data URLs inline or reference them."""
    return RowMediaConfig.model_validate(global_config_dict).row_media


class RowMediaUnavailable(ValueError):
    """A row's referenced media cannot be read, or a reader that needs it inline was given references."""


class RowMediaReferences(ObservationModel):
    """The ``ng_row_media`` key of a row: where its data URLs are stored and every place each one was."""

    version: Literal[1] = ROW_MEDIA_VERSION
    root: RowMediaRoot
    dir: str = Field(description="This row's blob directory, relative to ``root``.")
    blobs: list[tuple[list[str | int], str]] = Field(
        description="``[path, sha256]`` per replaced data URL: the path of keys and list indexes from the row."
    )

    @field_validator("dir")
    @classmethod
    def _relative_dir(cls, value: str) -> str:
        parts = value.split("/")
        if not all(_DIR_PART.fullmatch(part) for part in parts):
            raise ValueError(f"row media dir {value!r} must be a relative path of plain names")
        return value

    @field_validator("blobs")
    @classmethod
    def _valid_blobs(cls, value: list[tuple[list[str | int], str]]) -> list[tuple[list[str | int], str]]:
        for path, digest in value:
            if not path or not SHA256_HEX_PATTERN.fullmatch(digest):
                raise ValueError("each row media blob needs a nonempty path and a sha256 digest")
        return value


@dataclass(frozen=True)
class RowMediaLocation:
    """Where one rollout's row media goes: a ``root`` kind, that root's directory, and the relative ``dir``."""

    root: RowMediaRoot
    base: Path
    dir: str

    @property
    def directory(self) -> Path:
        return self.base / self.dir


def capture_media_location(capture_dir: Path, rollout_id: str) -> RowMediaLocation:
    """The capture store's blob directory of ``rollout_id``, which delta capture lines also use."""
    return RowMediaLocation(CAPTURE_ROOT, Path(capture_dir), f"{BLOB_DIR_NAME}/{_dir_part(rollout_id)}")


def rollouts_media_location(rollouts_fpath: Path, rollout_id: str) -> RowMediaLocation:
    """``<dir>/<stem>_blobs/<rollout_id>`` next to the rollouts file, for a run without a capture dir."""
    rollouts_fpath = Path(rollouts_fpath)
    return RowMediaLocation(
        ROLLOUTS_ROOT, rollouts_fpath.parent, f"{_dir_part(rollouts_fpath.stem + '_blobs')}/{_dir_part(rollout_id)}"
    )


def _dir_part(name: str) -> str:
    if not _DIR_PART.fullmatch(name):
        raise ValueError(f"{name!r} cannot name a row media directory")
    return name


@dataclass(frozen=True)
class RowMediaStats:
    """What :func:`reference_row_media` did to one row."""

    references: int = 0
    unique: int = 0
    referenced_chars: int = 0
    written_blobs: int = 0
    written_bytes: int = 0


def row_media_references(record: Any) -> RowMediaReferences | None:
    """The validated ``ng_row_media`` of a row, or ``None`` when its media is inline."""
    if not isinstance(record, dict) or record.get(NG_ROW_MEDIA_KEY) is None:
        return None
    try:
        return RowMediaReferences.model_validate(record[NG_ROW_MEDIA_KEY])
    except ValueError as error:
        raise RowMediaUnavailable(f"{NG_ROW_MEDIA_KEY} is malformed: {error}") from error


def reference_row_media(
    record: dict[str, Any], location: RowMediaLocation, *, min_chars: int = BLOB_MIN_CHARS
) -> RowMediaStats:
    """Store each data URL of the row's evidence keys once under ``location`` and reference it, in place.

    Each distinct URL is written durably before the row changes, so a row never names a blob that is not there;
    blobs already present (another copy in this row, or the delta capture of the same rollout) are not written
    again. The row keeps ``null`` in each replaced place and lists it under ``ng_row_media``, after its other keys.
    A row that already references some media keeps those references and adds the new ones. Raises ``OSError``
    when a blob cannot be written or its directory cannot be synced; the row is then unchanged.
    """
    existing = row_media_references(record)
    if existing is not None and (existing.root, existing.dir) != (location.root, location.dir):
        raise ValueError(f"row already references its media in {existing.root}/{existing.dir}")
    found: list[list[Any]] = []
    digests: dict[int, str] = {}
    replaced: dict[str, Any] = {}
    for key in ROW_MEDIA_KEYS:
        if key in record:
            value = extract_data_urls(
                record[key], [key], found, min_chars=min_chars, digests=digests, fields=ROW_MEDIA_FIELDS
            )
            if value is not record[key]:
                replaced[key] = value
    if not found:
        return RowMediaStats()
    unique: dict[str, str] = {}
    for _, digest, text in found:
        unique.setdefault(digest, text)
    written = written_bytes = 0
    directory = location.directory
    for digest, text in unique.items():
        if write_blob(directory, digest, text):
            written += 1
            written_bytes += len(text)
    # One directory fsync makes every blob's name durable before the row names them, including blobs that were
    # already there: their writer's fsync may have failed after the rename.
    fsync_directory(directory)
    record.update(replaced)
    entries = [list(entry) for entry in existing.blobs] if existing is not None else []
    entries.extend([path, digest] for path, digest, _ in found)
    # Re-added last, so the listing follows the payload it describes.
    record.pop(NG_ROW_MEDIA_KEY, None)
    record[NG_ROW_MEDIA_KEY] = {
        "version": ROW_MEDIA_VERSION,
        "root": location.root,
        "dir": location.dir,
        "blobs": entries,
    }
    return RowMediaStats(
        references=len(found),
        unique=len(unique),
        referenced_chars=sum(len(text) for _, _, text in found),
        written_blobs=written,
        written_bytes=written_bytes,
    )


def restore_row_media(
    record: dict[str, Any],
    *,
    capture_dirs: Sequence[Path] = (),
    rollouts_dir: Path | None = None,
    in_place: bool = False,
) -> dict[str, Any]:
    """The row with every referenced data URL back in its place and no ``ng_row_media``: the row as written.

    ``capture_dirs`` are the run's ``model_call_capture_dir`` candidates and ``rollouts_dir`` the directory of the
    rollouts file (:func:`row_media_dirs` finds both from a rollouts file). Without ``in_place`` only the
    containers on a restored path are copied, so the caller's row is unchanged. Each blob is read once, checked
    against its SHA-256, and its text shared by every place that names it, so the restored row is fixed by the row's
    own bytes. A row without ``ng_row_media`` is returned as it is. Raises ``RowMediaUnavailable`` naming the blob
    and the directories searched when one cannot be read or does not match its digest.
    """
    references = row_media_references(record)
    if references is None:
        return record
    bases = (
        [Path(directory) for directory in capture_dirs]
        if references.root == CAPTURE_ROOT
        else ([Path(rollouts_dir)] if rollouts_dir is not None else [])
    )
    candidates = [base / references.dir for base in bases]
    texts: dict[str, str] = {}

    def text_for(digest: str) -> str:
        text = texts.get(digest)
        if text is None:
            for directory in candidates:
                blob = directory / digest
                try:
                    data = blob.read_bytes()
                except FileNotFoundError:
                    continue
                except OSError as error:
                    raise RowMediaUnavailable(f"row media blob {blob} is unreadable: {error}") from error
                # Bytes that match the digest are the UTF-8 text that was hashed.
                if hashlib.sha256(data).hexdigest() != digest:
                    raise RowMediaUnavailable(f"row media blob {blob} is unreadable: it does not match its SHA-256")
                text = data.decode("utf-8")
                break
            if text is None:
                searched = ", ".join(str(directory) for directory in candidates) or "no directory"
                raise RowMediaUnavailable(
                    f"row media blob {digest} is not in {searched}. This row keeps its images in the run's "
                    f"{references.root} (row_media: reference): pass that directory to restore_row_media, or to "
                    "gym eval export atif as +model_call_capture_dir=<dir>."
                )
            texts[digest] = text
        return text

    restored = record if in_place else dict(record)
    copied = {id(restored)}
    for path, digest in references.blobs:
        target: Any = restored
        for step in path[:-1]:
            child = _step(target, step, path)
            if not isinstance(child, (dict, list)):
                raise RowMediaUnavailable(f"row media path {path!r} does not resolve at {step!r}")
            if not in_place and id(child) not in copied:
                child = child.copy()
                target[step] = child
                copied.add(id(child))
            target = child
        last = path[-1]
        if _step(target, last, path) is not None:
            raise RowMediaUnavailable(f"row media path {path!r} does not name a placeholder")
        target[last] = text_for(digest)
    restored.pop(NG_ROW_MEDIA_KEY, None)
    return restored


def _step(value: Any, step: str | int, path: list[Any]) -> Any:
    if isinstance(value, dict) and isinstance(step, str) and step in value:
        child = value[step]
    elif isinstance(value, list) and type(step) is int and 0 <= step < len(value):
        child = value[step]
    else:
        raise RowMediaUnavailable(f"row media path {path!r} does not resolve at {step!r}")
    return child


def prune_row_media(projection: dict[str, Any]) -> None:
    """Keep only the ``ng_row_media`` entries whose place is still a placeholder in a projection of a row, in place.

    A projection that leaves out payloads (the exporters' view) drops some referenced places; the listing then names
    only what the projection kept, and goes when nothing is left.
    """
    references = projection.get(NG_ROW_MEDIA_KEY)
    if not isinstance(references, dict) or not isinstance(references.get("blobs"), list):
        return
    kept = []
    for entry in references["blobs"]:
        path = entry[0] if isinstance(entry, list) and entry and isinstance(entry[0], list) else None
        if path and _is_placeholder(projection, path):
            kept.append(entry)
    if kept:
        projection[NG_ROW_MEDIA_KEY] = {**references, "blobs": kept}
    else:
        projection.pop(NG_ROW_MEDIA_KEY)


def _is_placeholder(value: Any, path: list[Any]) -> bool:
    for step in path:
        if isinstance(value, dict) and isinstance(step, str) and step in value:
            value = value[step]
        elif isinstance(value, list) and type(step) is int and 0 <= step < len(value):
            value = value[step]
        else:
            return False
    return value is None


def referenced_paths(record: Any, prefixes: Iterable[str] = ROW_MEDIA_KEYS) -> list[list[Any]]:
    """The places of the row's referenced data URLs under the given top-level keys."""
    references = row_media_references(record)
    if references is None:
        return []
    keys = set(prefixes)
    return [list(path) for path, _ in references.blobs if path[0] in keys]


def require_inline_media(record: Any, *, reader: str, prefixes: Iterable[str] = ROW_MEDIA_KEYS) -> None:
    """Raise ``RowMediaUnavailable`` when ``record`` keeps data URLs that ``reader`` reads by reference only."""
    paths = referenced_paths(record, prefixes)
    if paths:
        raise RowMediaUnavailable(
            f"{reader} needs images inline, but this row stores {len(paths)} by reference (row_media: reference), "
            f"for example at {paths[0]!r}. Restore them first with nemo_gym.trajectory.restore_row_media."
        )


def row_media_stand_ins(record: dict[str, Any], prefixes: Iterable[str] = ROW_MEDIA_KEYS) -> dict[str, Any]:
    """The row with ``sha256:<digest>`` in each referenced place under ``prefixes`` instead of null, reading no blob.

    For readers that compare media but never read it, such as the rollout health checks: two different images stay
    different and two copies of one image stay equal, as they are with the media inline. Only the containers on a
    replaced path are copied, so the caller's row is unchanged. A row without a valid ``ng_row_media`` is returned as
    it is, and an entry that names no placeholder is skipped.
    """
    try:
        references = row_media_references(record)
    except RowMediaUnavailable:
        return record
    keys = set(prefixes)
    entries = [(path, digest) for path, digest in references.blobs if path[0] in keys] if references else []
    view = dict(record) if entries else record
    copied = {id(view)}
    for path, digest in entries:
        if not _is_placeholder(view, path):
            continue
        target: Any = view
        for step in path[:-1]:
            child = target[step]
            if id(child) not in copied:
                child = child.copy()
                target[step] = child
                copied.add(id(child))
            target = child
        target[path[-1]] = f"sha256:{digest}"
    return view


def link_row_media(record: Any, source_dir: Path, destination_dir: Path) -> int:
    """Make the blobs a row keeps beside its rollouts file available beside a copy of the row in ``destination_dir``.

    A row with ``root: rollouts_dir`` names its blob directory relative to the directory of the rollouts file it is
    in. A step that writes such a row unchanged into a rollouts file in another directory (merging shards, seeding a
    recovery's output) calls this first: each blob is hard-linked, or copied where a link cannot be made, to the same
    relative place under ``destination_dir``, durably, so the copy restores without its images being read into the
    row. Returns how many blobs were added. A row with inline media or media in the capture dir, or one copied within
    its own directory, needs nothing. A blob missing at the source is skipped with a warning: the copy is then as
    restorable as the row it copies.
    """
    references = row_media_references(record)
    if references is None or references.root != ROLLOUTS_ROOT:
        return 0
    source, target = Path(source_dir) / references.dir, Path(destination_dir) / references.dir
    if source.resolve() == target.resolve():
        return 0
    added = 0
    for digest in dict.fromkeys(digest for _, digest in references.blobs):
        if (target / digest).exists():
            continue
        if not target.is_dir():
            # The row's first blob here: create its directory durably, as ``write_blob`` does.
            target.mkdir(parents=True, exist_ok=True)
            fsync_directory(target.parent.parent)
            fsync_directory(target.parent)
        try:
            os.link(source / digest, target / digest)
        except FileExistsError:
            continue
        except FileNotFoundError:
            logger.warning("Row media blob %s is missing; its copy in %s cannot restore it", source / digest, target)
            continue
        except OSError:
            # Another file system, or one without hard links: write a copy, atomically.
            write_blob(target, digest, (source / digest).read_bytes().decode("utf-8"))
        added += 1
    if target.is_dir():
        # Also when every blob was already there: an earlier copy's directory fsync may have failed after the link.
        fsync_directory(target)
    return added


def row_media_dirs(rollouts_fpath: Path) -> tuple[list[Path], Path]:
    """``(capture_dirs, rollouts_dir)`` for :func:`restore_row_media` on rows of ``rollouts_fpath``.

    The capture dir is read from the run's saved config next to the file (``<stem>_resolved_config.yaml``); a file
    without one, such as a ``run_examples`` shard, gets none.
    """
    from nemo_gym.utils.path_utils import resolved_config_path_for

    rollouts_fpath = Path(rollouts_fpath)
    capture_dirs: list[Path] = []
    config_fpath = resolved_config_path_for(rollouts_fpath)
    if not config_fpath.is_file() and rollouts_fpath.stem.endswith(_FAILURES_SUFFIX):
        # A failures sidecar shares its run's saved config.
        main_fpath = rollouts_fpath.with_name(rollouts_fpath.stem.removesuffix(_FAILURES_SUFFIX) + ".jsonl")
        config_fpath = resolved_config_path_for(main_fpath)
    if config_fpath.is_file():
        from omegaconf import OmegaConf

        try:
            value = OmegaConf.select(OmegaConf.load(config_fpath), "model_call_capture_dir")
        except Exception as error:  # A config that cannot be read names no capture dir; restoring then says so.
            logger.warning("Could not read model_call_capture_dir from %s: %s", config_fpath, error)
            value = None
        if isinstance(value, str) and value:
            capture_dirs.append(Path(value))
    return capture_dirs, rollouts_fpath.parent
