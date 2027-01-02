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
"""Model call capture: the middleware that records each model call a model server handles, and the store it writes to.

Capture is opt-in and off by default.
A pure-ASGI middleware records each correlated /v1/responses, /v1/chat/completions, and /v1/messages exchange.
It records failed calls too, and writes each exchange to the rollout's CaptureStore.
It forwards bytes downstream unchanged, so it composes with streaming (SSE) responses.
Capture is best-effort and never alters the response.
A call is correlated by a /ng-rollout/<rollout_id>/v1/... base_url prefix, which the middleware strips before routing.
"""

import asyncio
import errno
import fcntl
import json
import logging
import os
import re
import shutil
import stat
import time
import warnings
import zlib
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, closing, contextmanager, nullcontext
from pathlib import Path
from typing import Any, Literal, NotRequired, Optional, TypedDict
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import orjson
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from nemo_gym.core.correlation import CorrelationPathError, client_session_id, resolve
from nemo_gym.core.episode_context import CALLER_SERVER_HEADER, VERIFIER_INVOCATION_HEADER, rollout_context
from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.core.failure_transport import FailureHeader, RequestFailureLog, StreamFailureReportReader
from nemo_gym.core.responses_api_types import SSE_KEEPALIVE, TOKEN_METADATA_FIELDS
from nemo_gym.models._checkpoint import (
    attach_capture_context,
    ledger_removal_refusal,
)
from nemo_gym.models.capture_format import (
    BLOB_DIR_NAME,
    CAPTURE_FORMAT_KEY,
    CaptureDecodeError,
    CaptureFormat,
    CaptureOpeningReader,
    CaptureReader,
    DeltaCaptureWriter,
)
from nemo_gym.models.streaming import is_keepalive_chunk
from nemo_gym.models.token_capture.config import token_capture_config
from nemo_gym.models.token_capture.control_routes import install_rollout_control_routes
from nemo_gym.models.token_capture.lineage import FileLineageStore, InMemoryLineageStore
from nemo_gym.models.token_capture.protocols import (
    CaptureLedger,
    LineageResolver,
    ParentResolutionMode,
    installed_lineage_store,
    installed_token_sink,
)
from nemo_gym.models.token_capture.records import UNCOMMITTED_CALL_REASON, CallIdentity, ModelRef, agent_kind_of
from nemo_gym.models.token_capture.sink import CaptureContext, reset_token_sink, set_token_sink
from nemo_gym.models.token_capture.store import make_token_store
from nemo_gym.server_runtime.request_handling.rollout_context import scope_with_routed_path


logger = logging.getLogger(__name__)


_SSE_KEEPALIVE = SSE_KEEPALIVE


class ModelExecutionOutcome(TypedDict):
    error_category: NotRequired[str]
    upstream_attempted: bool
    response_source: Literal["upstream", "local"] | None
    upstream_status_code: int | None
    local_response_reason: str | None
    # Why generation stopped, as the chat backend reported it: a Responses payload cannot say it unless cut short.
    finish_reason: NotRequired[str]
    # Set when the adapter lowered the call's output budget to fit the engine's context window and sent it again.
    requested_max_tokens: NotRequired[int]
    applied_max_tokens: NotRequired[int]
    # The same refit as one event: ``requested_max_tokens``, the engine's ``window`` and ``applied_max_tokens``.
    output_budget_refit: NotRequired[dict[str, int]]


def start_model_execution(request: Request, *, upstream_attempted: bool) -> ModelExecutionOutcome:
    """Keep adapter-owned execution facts separate from the served response and capture settings."""
    outcome = ModelExecutionOutcome(
        upstream_attempted=upstream_attempted,
        response_source=None,
        upstream_status_code=None,
        local_response_reason=None,
    )
    request.state.nemo_gym_model_execution = outcome
    return outcome


def note_finish_reason(request: Request, finish_reason: str | None) -> None:
    """Note why a chat backend stopped generating with the call's execution facts, which capture saves.

    A Responses payload converted from a chat completion cannot say it unless generation was cut short.
    """
    if finish_reason is None:
        return
    execution = getattr(request.state, "nemo_gym_model_execution", None)
    if not isinstance(execution, dict):
        execution = start_model_execution(request, upstream_attempted=True)
    execution["finish_reason"] = finish_reason


def note_stream_failure(request: Request, failure: BaseException) -> None:
    """Note the failure that a route reports in the terminal event of a stream, which capture saves with the call.

    Such a stream sent its HTTP status 200 before the backend call failed. Capture saves the call as it saves one
    whose route raises the failure: with the failure's category and failure report, and with the HTTP status of the
    backend beside the 200.
    """
    request.state.nemo_gym_stream_failure = failure


ModelCallPayloads = Literal["inline", "reference", "none"]


class ModelCallCaptureConfig(BaseModel):
    """Run-wide model-call capture settings from Gym's global config."""

    observability_enabled: bool = False
    trajectory_schema_version: Literal["1.0", "2.0"] = "1.0"
    model_call_capture_dir: Optional[Path] = None
    # Which model servers write evaluation capture records. None (the default) records every model server; a list
    # records only the named servers, e.g. the judge and simulator servers and not the policy. Unlisted servers still
    # strip the rollout prefix and keep token capture.
    model_call_capture_servers: Optional[list[str]] = None
    # Sample by logical rollout ID so all Gym attempts of a rollout share the same decision.
    model_call_capture_sample_every: int = Field(default=1, ge=1)
    # Stop recording new calls while the capture directory's filesystem has less free space than
    # this (checked at most every 30 s per process). 0 disables the check.
    model_call_capture_min_free_gib: float = Field(default=0.0, ge=0)
    # How a capture file stores each call: ``full`` lines (the default), or ``delta`` lines that store only what
    # earlier calls of the rollout did not already hold. See ``nemo_gym/models/capture_format.py``.
    model_call_capture_format: CaptureFormat = "full"
    # Where rollout rows keep each call's request: ``inline`` copies it (the default), ``reference`` names its
    # capture line instead, ``none`` keeps call metadata only.
    model_call_payloads: ModelCallPayloads = "inline"

    @model_validator(mode="after")
    def validate_capture_dir(self) -> "ModelCallCaptureConfig":
        if not self.observability_enabled:
            return self
        if self.model_call_capture_dir is None:
            raise ValueError("model_call_capture_dir is required when observability_enabled=true")
        if not self.model_call_capture_dir.is_absolute():
            raise ValueError("model_call_capture_dir must be an absolute path")
        return self

    def records_server(self, model_server_name: Optional[str]) -> bool:
        """Whether this model server writes evaluation capture records."""
        return self.model_call_capture_servers is None or model_server_name in self.model_call_capture_servers


class _CaptureGate:
    """Per-rollout sampling and a free-space floor for the evaluation capture store."""

    _SPACE_CHECK_INTERVAL_S = 30.0

    def __init__(self, root: Path, *, sample_every: int, min_free_gib: float) -> None:
        self._root = root
        self._sample_every = sample_every
        self._min_free_bytes = int(min_free_gib * 2**30)
        self._space_checked_at: Optional[float] = None
        self._space_ok = True

    @staticmethod
    def group_of(capture_key: str) -> str:
        try:
            return EpisodeId.from_capture_key(capture_key).rollout_id
        except ValueError:
            # A caller can use an opaque correlation key outside Gym's episode ID grammar.
            return capture_key

    def samples(self, rollout_id: str) -> bool:
        if self._sample_every <= 1:
            return True
        return zlib.crc32(self.group_of(rollout_id).encode()) % self._sample_every == 0

    def has_space(self) -> bool:
        if not self._min_free_bytes:
            return True
        now = time.monotonic()
        if self._space_checked_at is None or now - self._space_checked_at >= self._SPACE_CHECK_INTERVAL_S:
            self._space_checked_at = now
            try:
                stat = os.statvfs(self._root)
                space_ok = stat.f_bavail * stat.f_frsize >= self._min_free_bytes
            except OSError:
                space_ok = False
            if space_ok != self._space_ok:
                logger.warning(
                    "Model-call capture at %s %s: free space is %s the %.1f GiB floor.",
                    self._root,
                    "resumed" if space_ok else "paused",
                    "back above" if space_ok else "below",
                    self._min_free_bytes / 2**30,
                )
            self._space_ok = space_ok
        return self._space_ok


# Earlier Gym versions claimed each call with its own `<rollout id>.<call token>.capture.pending` file.
_PENDING_SUFFIX = ".capture.pending"
_CLAIMS_SUFFIX = ".capture.claims"
_CLAIM_APPEND_ATTEMPTS = 5
# A claims lock is held for one read or one append; a reader that waits longer counts the claims as outstanding.
_CLAIMS_LOCK_WAIT_S = 5.0
# A claims file this process cannot create or write, as in an archived run: no call can claim there either.
_READ_ONLY_ERRNOS = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})


def _pending_marker_rollout_id(name: str) -> Optional[str]:
    """The rollout id an earlier Gym version's pending marker names; its call token has no dot."""
    if not name.endswith(_PENDING_SUFFIX):
        return None
    return name.removesuffix(_PENDING_SUFFIX).rsplit(".", 1)[0]


def _is_live(handle: Any, path: Path) -> bool:
    """Whether a locked file (a claims file, a capture, a blob directory) is still the one at ``path``, not one since
    deleted. ``handle`` is an open file or a file descriptor."""
    opened = os.fstat(handle if isinstance(handle, int) else handle.fileno())
    if opened.st_nlink == 0:
        return False
    try:
        current = os.stat(path)
    except FileNotFoundError:
        return False
    return (current.st_dev, current.st_ino) == (opened.st_dev, opened.st_ino)


def _lock_within(handle: Any, operation: int, wait_s: float) -> bool:
    """Take a ``flock`` without waiting longer than ``wait_s``; False if another holder kept it that long.

    ``handle`` is an open file or a file descriptor.
    """
    descriptor = handle if isinstance(handle, int) else handle.fileno()
    deadline = time.monotonic() + wait_s
    delay = 0.001
    while True:
        try:
            fcntl.flock(descriptor, operation | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.05)


def _file_identity(status: os.stat_result) -> tuple[int, int, int]:
    return status.st_dev, status.st_ino, status.st_size


def _has_outstanding_claim(content: bytes) -> bool:
    claimed: set[str] = set()
    released: set[str] = set()
    for line in content.splitlines():
        try:
            entry = orjson.loads(line)
        except orjson.JSONDecodeError:
            continue  # A torn claim was never forwarded; a torn release leaves its claim outstanding.
        if isinstance(entry, dict) and isinstance(entry.get("claim"), str):
            claimed.add(entry["claim"])
        elif isinstance(entry, dict) and isinstance(entry.get("release"), str):
            released.add(entry["release"])
    return bool(claimed - released)


def _validate_rollout_id(rollout_id: str) -> str:
    # "." and ".." would name the capture directory or its parent as a rollout's blob directory.
    if (
        not rollout_id
        or rollout_id in (".", "..")
        or any(not (char.isascii() and (char.isalnum() or char in "._-")) for char in rollout_id)
    ):
        raise ValueError(f"Invalid rollout id: {rollout_id!r}")
    return rollout_id


class CaptureStore:
    """Append-only, rollout-keyed JSONL sink for model exchanges.

    ``capture_format`` chooses how this store writes (``full`` or ``delta``, see ``capture_format.py``). Readers
    accept both formats, line by line, and always return full exchanges.
    """

    def __init__(self, root: str | Path, *, create: bool = True, capture_format: CaptureFormat = "full") -> None:
        self._root = Path(root)
        if create:
            self._root.mkdir(parents=True, exist_ok=True)
        if capture_format not in ("full", "delta"):
            raise ValueError(f"Unknown model-call capture format: {capture_format!r}")
        self._delta_writer = DeltaCaptureWriter(self._root / BLOB_DIR_NAME) if capture_format == "delta" else None

    @property
    def root(self) -> Path:
        return self._root

    def path_for(self, rollout_id: str) -> Path:
        return self._root / f"{_validate_rollout_id(rollout_id)}.capture.jsonl"

    def blob_dir_for(self, rollout_id: str) -> Path:
        """Where the delta format keeps this rollout's large data URLs, one file per content hash."""
        return self._root / BLOB_DIR_NAME / _validate_rollout_id(rollout_id)

    def incomplete_path_for(self, rollout_id: str) -> Path:
        return self._root / f"{_validate_rollout_id(rollout_id)}.capture.incomplete"

    def mark_incomplete(self, rollout_id: str) -> None:
        self.incomplete_path_for(rollout_id).touch(exist_ok=True)

    def is_incomplete(self, rollout_id: str) -> bool:
        return self.incomplete_path_for(rollout_id).exists()

    def claims_path_for(self, rollout_id: str) -> Path:
        return self._root / f"{_validate_rollout_id(rollout_id)}{_CLAIMS_SUFFIX}"

    def _append_claim_line(self, rollout_id: str, entry: dict[str, str]) -> None:
        path = self.claims_path_for(rollout_id)
        # The leading newline ends a torn previous append, so it cannot swallow this entry.
        line = b"\n" + orjson.dumps(entry, option=orjson.OPT_APPEND_NEWLINE)
        for _ in range(_CLAIM_APPEND_ATTEMPTS):
            # No fsync: readers on other nodes see the line without one, and a crash that loses it ends the call too.
            with path.open("ab") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    # A file deleted after this open would hide the line; append to its replacement instead.
                    if _is_live(handle, path):
                        handle.write(line)
                        handle.flush()
                        return
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        raise OSError(f"The claims file of rollout {rollout_id} was deleted on every attempt.")

    def mark_pending(self, rollout_id: str, model_call_id: str) -> None:
        """Claim a write before it is queued, so a reader can tell 'not yet' from 'never'.

        ``_record`` releases the claim through ``clear_pending`` once the write has finished or failed.
        """
        try:
            self._append_claim_line(rollout_id, {"claim": model_call_id})
        except OSError:
            logger.warning("Could not take the capture claim for rollout %s.", rollout_id, exc_info=True)

    def clear_pending(self, rollout_id: str, model_call_id: str) -> None:
        """Release a claim: its write has finished or failed."""
        try:
            self._append_claim_line(rollout_id, {"release": model_call_id})
        except OSError:
            logger.warning("Could not release the capture claim for rollout %s.", rollout_id, exc_info=True)

    def has_pending(self, rollout_id: str, *, lock_wait_s: float = _CLAIMS_LOCK_WAIT_S) -> bool:
        """True while a claimed write of this rollout has not been released. Reads only the claims file.

        A claims lock still held after ``lock_wait_s`` counts as a claim outstanding.
        """
        path = self.claims_path_for(rollout_id)
        for _ in range(_CLAIM_APPEND_ATTEMPTS):
            try:
                handle = path.open("rb")
            except FileNotFoundError:
                return False
            with handle:
                if not _lock_within(handle, fcntl.LOCK_SH, lock_wait_s):
                    return True
                try:
                    # A file deleted after this open can hide a claim taken in its replacement.
                    if _is_live(handle, path):
                        return _has_outstanding_claim(handle.read())
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return True

    def delete_claims_if_settled(
        self,
        rollout_id: str,
        *,
        lock_wait_s: float = _CLAIMS_LOCK_WAIT_S,
        while_locked: Optional[Callable[[], None]] = None,
    ) -> bool:
        """Delete the claims file if no claim in it is outstanding; False while one is.

        The read and the unlink hold the claims file's lock, and an appender skips a deleted file, so a claim
        taken at any point stays visible. A lock still held after ``lock_wait_s`` keeps the file.
        ``while_locked`` runs under that lock before the check, so True means no call claimed or released while it
        ran. It does not run if the lock is not taken. Where this process cannot write (an archived run), nothing is
        deleted: the claims are read under a shared lock, and a missing claims file counts as settled.
        """
        path = self.claims_path_for(rollout_id)
        for _ in range(_CLAIM_APPEND_ATTEMPTS):
            try:
                # Created for ``while_locked`` if missing, so a call that claims meanwhile waits on this lock.
                handle = path.open("r+b" if while_locked is None else "a+b")
            except FileNotFoundError:
                return True
            except OSError as error:
                if error.errno not in _READ_ONLY_ERRNOS:
                    raise
                return self._claims_settled_read_only(rollout_id, lock_wait_s, while_locked)
            with handle:
                if not _lock_within(handle, fcntl.LOCK_EX, lock_wait_s):
                    return False
                try:
                    if not _is_live(handle, path):
                        continue
                    if while_locked is not None:
                        while_locked()
                    handle.seek(0)
                    if _has_outstanding_claim(handle.read()):
                        return False
                    try:
                        path.unlink()
                    except OSError:
                        logger.warning("Could not delete the capture claims of rollout %s.", rollout_id, exc_info=True)
                    return True
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return while_locked is None and not self.has_pending(rollout_id, lock_wait_s=lock_wait_s)

    def _claims_settled_read_only(
        self, rollout_id: str, lock_wait_s: float, while_locked: Optional[Callable[[], None]]
    ) -> bool:
        """``delete_claims_if_settled`` for claims this process cannot write: a read under a shared lock."""
        try:
            handle = self.claims_path_for(rollout_id).open("rb")
        except FileNotFoundError:
            if while_locked is not None:
                while_locked()
            return True
        with handle:
            if not _lock_within(handle, fcntl.LOCK_SH, lock_wait_s):
                return False
            try:
                if while_locked is not None:
                    while_locked()
                return not _has_outstanding_claim(handle.read())
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def capture_identity(
        self, rollout_id: str, *, lock_wait_s: float = _CLAIMS_LOCK_WAIT_S
    ) -> Optional[tuple[int, int, int]]:
        """The capture's device, inode and size between appends; None if it is missing or its lock stays held."""
        try:
            handle = self.path_for(rollout_id).open("rb")
        except FileNotFoundError:
            return None
        with handle:
            if not _lock_within(handle, fcntl.LOCK_SH, lock_wait_s):
                return None
            try:
                return _file_identity(os.fstat(handle.fileno()))
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def delete_capture_if_unchanged(
        self, rollout_id: str, snapshot: tuple[int, int, int], *, lock_wait_s: float = _CLAIMS_LOCK_WAIT_S
    ) -> bool:
        """Delete this rollout's capture files if the capture is still ``snapshot`` and no claim is outstanding.

        ``snapshot`` is the ``capture_identity`` taken before the capture was read, so every row it covers was read.
        The claims file's lock is held throughout: no call can claim meanwhile, and with no claim outstanding no write
        is still on its way to the capture, so a row that landed after the snapshot keeps every file. When the rollout
        has blobs, their directory's lock is taken too, waiting up to ``lock_wait_s`` for readers to finish: a reader
        still reading a delta capture, this one or one it replaced, needs its blobs, which an open file handle does not
        keep. A reader still reading after ``lock_wait_s`` keeps every file. A capture without blobs is deleted at
        once, as its readers' open handles keep every line they need.
        """
        claims = self.claims_path_for(rollout_id)
        for _ in range(_CLAIM_APPEND_ATTEMPTS):
            # Created if the merge already deleted it, so a call claimed meanwhile waits on this lock.
            with claims.open("a+b") as handle:
                if not _lock_within(handle, fcntl.LOCK_EX, lock_wait_s):
                    return False
                try:
                    if not _is_live(handle, claims):
                        continue
                    handle.seek(0)
                    if _has_outstanding_claim(handle.read()):
                        return False
                    # Only blobs need readers gone: an open file keeps its own lines readable after the unlink, so a
                    # capture without blobs (full format, or delta without images) is deleted at once.
                    with self._blobs_removable(rollout_id, lock_wait_s) as removable:
                        if not removable:
                            return False
                        try:
                            current = _file_identity(os.stat(self.path_for(rollout_id)))
                        except FileNotFoundError:
                            return False
                        if current != snapshot:
                            return False
                        self.path_for(rollout_id).unlink()
                        self.incomplete_path_for(rollout_id).unlink(missing_ok=True)
                        # The delta format's blobs: only this rollout's capture lines name them.
                        shutil.rmtree(self.blob_dir_for(rollout_id), ignore_errors=True)
                        claims.unlink()
                        return True
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return False

    def delete_claims(self, rollout_id: str) -> None:
        """Delete the claims file whatever it holds, before the rollout ID is reused."""
        self.claims_path_for(rollout_id).unlink(missing_ok=True)

    def clear_all_pending(self, rollout_id: str) -> None:
        """Deprecated: use ``delete_claims``. Drops every claim of this rollout, outstanding or not."""
        warnings.warn(
            "CaptureStore.clear_all_pending is deprecated; use CaptureStore.delete_claims.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.delete_claims(rollout_id)
        self.remove_pending_markers({rollout_id})

    def remove_pending_markers(self, rollout_ids: set[str]) -> None:
        """Remove earlier Gym versions' per-call pending markers of these rollouts, listing the directory once."""
        try:
            with os.scandir(self._root) as entries:
                stale = [entry.path for entry in entries if _pending_marker_rollout_id(entry.name) in rollout_ids]
        except FileNotFoundError:
            return  # A store opened with ``create=False`` on a missing directory has no markers.
        for marker in stale:
            Path(marker).unlink(missing_ok=True)

    def delete(self, rollout_id: str, *, blobs: bool = True) -> None:
        """Remove a rollout's capture file, its incomplete marker, its claims file and its blobs, whatever they hold.

        The blobs stay while a reader still reads any capture of the rollout, this one or one it replaced: an open
        file keeps its lines, but a delta line read later needs its blobs. Nothing waits for that reader; blobs are
        written once under their digest, so a capture written again for the rollout reuses them, and a later deletion
        removes them once no reader holds them. ``blobs=False`` keeps the blob directory in any case, so rows that
        reference their media there still restore. Earlier Gym versions' per-call pending markers stay:
        ``remove_pending_markers`` removes them in one listing.
        """
        with self._blobs_removable(rollout_id, 0) as removable:
            self.path_for(rollout_id).unlink(missing_ok=True)
            self.incomplete_path_for(rollout_id).unlink(missing_ok=True)
            self.delete_claims(rollout_id)
            if blobs and removable:
                shutil.rmtree(self.blob_dir_for(rollout_id), ignore_errors=True)

    @contextmanager
    def _blobs_held(self, rollout_id: str) -> Iterator[None]:
        """A shared lock on the rollout's blob directory while a reader reads its capture.

        The directory outlives a capture deleted and written again for a retry, so the lock covers every capture of
        the rollout a reader may still be reading. Taken before the capture is opened, so every line that named blobs
        before the reader started has the reader counted. A rollout with no blob directory yet takes no lock.
        """
        with self._blob_dir_locked(rollout_id, fcntl.LOCK_SH, None):
            yield

    @contextmanager
    def _blobs_removable(self, rollout_id: str, wait_s: float) -> Iterator[bool]:
        """Whether the rollout's blob directory may be removed now: no reader holds it (waiting up to ``wait_s``),
        or there is none. While true, the exclusive lock is held, so no reader starts until the removal is done."""
        with self._blob_dir_locked(rollout_id, fcntl.LOCK_EX, wait_s) as locked:
            yield locked

    @contextmanager
    def _blob_dir_locked(self, rollout_id: str, operation: int, wait_s: float | None) -> Iterator[bool]:
        """Hold ``operation`` on the rollout's blob directory, waiting up to ``wait_s`` (``None``: as long as it takes).

        True while the lock is held on the directory now at the path, or when there is none; False when another holder
        kept it past ``wait_s``. A directory removed while this waited is not the rollout's any more, so the lock is
        taken again on whatever the path names now.
        """
        path = self.blob_dir_for(rollout_id)
        for _ in range(_CLAIM_APPEND_ATTEMPTS):
            try:
                directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
            except FileNotFoundError:
                yield True
                return
            try:
                if wait_s is None:
                    fcntl.flock(directory, operation)
                elif not _lock_within(directory, operation, wait_s):
                    yield False
                    return
                if _is_live(directory, path):
                    yield True
                    return
            finally:
                os.close(directory)
        yield False

    def record(self, rollout_id: str, exchange: dict[str, Any]) -> None:
        """Append one exchange and fsync (durable across a killed box).

        ``flock`` serializes appends to the same rollout across worker processes and threads while
        allowing independent rollouts to write concurrently. This does blocking file IO + fsync,
        so callers run it off the event loop (the capture middleware uses ``asyncio.to_thread``).
        In the delta format, the blobs a line names are written durably before the line.

        A writer killed mid-append leaves a partial last line. The next append ends it first, so the new line
        starts a line of its own: glued to the partial line it would be unreadable with it, and in the delta
        format so would every later line that extends it.
        """
        path = self.path_for(rollout_id)
        writer = self._delta_writer
        # Serialized and hashed before the lock, so a large request never holds up other writers or readers.
        full_line = orjson.dumps(exchange, default=str, option=orjson.OPT_APPEND_NEWLINE) if writer is None else b""
        prepared = writer.prepare(exchange) if writer is not None else None
        # Readable as well: the last byte shows a partial line, and the delta writer reads back its base line's head.
        with path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                offset = os.fstat(handle.fileno()).st_size
                if offset and os.pread(handle.fileno(), 1, offset - 1) != b"\n":
                    handle.write(b"\n")
                    offset += 1
                if writer is None:
                    line = full_line
                else:
                    assert prepared is not None
                    line = writer.encode(rollout_id, prepared, handle.fileno())
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
                if writer is not None:
                    writer.remember(rollout_id, prepared, offset)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _raw_lines(self, rollout_id: str, *, missing_ok: bool = True) -> Iterator[bytes]:
        """The lines of a rollout's capture as stored, line endings included, read under a shared lock.

        The file read is the one the path names once the lock is held: cleanup after a merge can delete the capture
        and its blobs between this open and this lock, and that capture then reads as missing; a capture replaced
        meanwhile is opened again. A missing capture yields no line, or raises ``FileNotFoundError`` without
        ``missing_ok``.
        """
        path = self.path_for(rollout_id)
        for _ in range(_CLAIM_APPEND_ATTEMPTS):
            try:
                handle = path.open("rb")
            except FileNotFoundError:
                break
            with handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
                try:
                    if not _is_live(handle, path):
                        if path.exists():
                            continue  # replaced: read the capture now there
                        break
                    # Not ``yield from handle``: closing this generator would close the file before the unlock.
                    for line in handle:
                        yield line
                    return
                finally:
                    # A reader abandoned mid-file is finalized late, maybe after its file; closing it unlocks too.
                    if not handle.closed:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        if not missing_ok:
            raise FileNotFoundError(f"The model-call capture of rollout {rollout_id} is unavailable: {path}")

    def _lines(self, rollout_id: str) -> Iterator[bytes]:
        """The non-empty lines of a rollout's capture, stripped.

        Callers close it (``closing``) when they stop early, so the shared lock is released then and not when the
        generator is collected: cleanup after a merge waits on that lock.
        """
        with closing(self._raw_lines(rollout_id)) as lines:
            for line in lines:
                stripped = line.strip()
                if stripped:
                    yield stripped

    def iter_available(self, rollout_id: str, *, payloads: bool = True) -> Iterator[tuple[int, dict[str, Any] | None]]:
        """Yield ``(capture_index, exchange)`` for each line in append order, one at a time.

        ``capture_index`` is the line's position, as in ``read_available``. ``exchange`` is ``None`` for a line
        that cannot be read: damaged JSON, or a delta line whose base call or blob cannot be resolved. Without
        ``payloads`` each exchange is a metadata view: its request keeps its small fields but not its history,
        and ``request_raw`` is dropped, so memory stays flat however long the conversation grew. Treat yielded
        exchanges as read-only: later calls of the same rollout can share their objects.
        """
        return self._iter_decoded(rollout_id, CaptureReader(self.blob_dir_for(rollout_id), payloads=payloads))

    def iter_openings(self, rollout_id: str) -> Iterator[tuple[int, dict[str, Any] | None]]:
        """``iter_available`` with each request replaced by ``{OPENING_KEY: opening_key(request)}``.

        No history is rebuilt and no blob is read (``CaptureOpeningReader``), so memory grows with the number of
        calls, not with what their requests hold. A line is ``None`` only when its opening cannot be read.
        """
        return self._iter_decoded(rollout_id, CaptureOpeningReader())

    def _iter_decoded(
        self, rollout_id: str, reader: CaptureReader | CaptureOpeningReader
    ) -> Iterator[tuple[int, dict[str, Any] | None]]:
        # Closed here, not by the garbage collector, when the caller stops early, so the lock is released at once.
        # A reader that reads blobs holds them, so no deletion removes them meanwhile; an opening reader reads none.
        blobs = nullcontext() if isinstance(reader, CaptureOpeningReader) else self._blobs_held(rollout_id)
        with blobs, closing(self._lines(rollout_id)) as lines:
            for capture_index, line in enumerate(lines):
                try:
                    parsed = orjson.loads(line)
                except orjson.JSONDecodeError:
                    yield capture_index, None
                    continue
                if not isinstance(parsed, dict):
                    yield capture_index, None
                    continue
                try:
                    exchange = reader.decode(parsed)
                except CaptureDecodeError:
                    logger.debug("Capture line %d of rollout %s cannot be rebuilt.", capture_index, rollout_id)
                    exchange = None
                yield capture_index, exchange

    def read(self, rollout_id: str) -> list[dict[str, Any]]:
        """Every exchange of a rollout; raises on a line that cannot be read.

        Treat the exchanges as read-only: calls of the same rollout can share their history items.
        """
        reader = CaptureReader(self.blob_dir_for(rollout_id))
        exchanges: list[dict[str, Any]] = []
        with self._blobs_held(rollout_id), closing(self._lines(rollout_id)) as lines:
            for line in lines:
                parsed = orjson.loads(line)
                exchanges.append(reader.decode(parsed) if isinstance(parsed, dict) else parsed)
        return exchanges

    def read_available(self, rollout_id: str) -> tuple[list[tuple[int, dict[str, Any]]], int]:
        """Read valid exchanges without letting one damaged line hide the rest.

        Treat the exchanges as read-only: calls of the same rollout can share their history items.
        """
        exchanges: list[tuple[int, dict[str, Any]]] = []
        invalid_count = 0
        for capture_index, exchange in self.iter_available(rollout_id):
            if exchange is None:
                invalid_count += 1
            else:
                exchanges.append((capture_index, exchange))
        return exchanges, invalid_count

    def copy_full(self, rollout_id: str, destination: Path) -> None:
        """Copy a rollout's capture to ``destination`` as full-format lines that need no blobs or other lines.

        Full-format and unreadable lines are copied byte for byte; delta lines are written rebuilt. An existing
        ``destination`` is replaced only once the copy is complete, so a copy that fails leaves it as it was; the copy
        is written owner-only beside it and then given its permissions, so its contents are never more readable than
        the file it replaces. A new ``destination`` gets the permissions a plain ``open`` would give it, and a copy
        that fails leaves none. Raises ``FileNotFoundError`` when the capture is missing or was deleted before its
        lock was taken, and ``ValueError`` when ``destination`` is the capture itself.
        """
        source = self.path_for(rollout_id)
        existing = destination.exists()
        if existing and source.exists() and os.path.samefile(destination, source):
            raise ValueError(f"{destination} is the capture of rollout {rollout_id}; copy it to another file")
        mode: int | None = None
        if existing:
            mode = stat.S_IMODE(destination.stat().st_mode)
            written = destination.with_name(f".{destination.name}.{os.getpid()}.{uuid4().hex}.tmp")
            descriptor = os.open(written, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        else:
            written = destination
            descriptor = os.open(written, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        reader = CaptureReader(self.blob_dir_for(rollout_id))
        marker = orjson.dumps(CAPTURE_FORMAT_KEY)
        try:
            with (
                os.fdopen(descriptor, "wb") as output,
                self._blobs_held(rollout_id),
                closing(self._raw_lines(rollout_id, missing_ok=False)) as lines,
            ):
                for line in lines:
                    exchange = None
                    if marker in line:
                        try:
                            parsed = orjson.loads(line)
                            if isinstance(parsed, dict) and CAPTURE_FORMAT_KEY in parsed:
                                exchange = reader.decode(parsed)
                        except (orjson.JSONDecodeError, CaptureDecodeError):
                            exchange = None
                    if exchange is None:
                        output.write(line)
                    else:
                        output.write(orjson.dumps(exchange, default=str, option=orjson.OPT_APPEND_NEWLINE))
                if mode is not None:
                    os.fchmod(output.fileno(), mode)
            if written != destination:
                os.replace(written, destination)
        except BaseException:
            written.unlink(missing_ok=True)
            raise


# Request-state key under which the capture middleware leaves the agent instance the stripped prefix named.
AGENT_INSTANCE_STATE_KEY = "nemo_gym_agent_instance"

_OBSERVED_PATHS = {
    "/v1/responses": "responses",
    "/v1/chat/completions": "chat",
    "/v1/messages": "messages",
}


_TERMINAL_SSE_LINES: dict[str, dict[bytes, str]] = {
    "responses": {
        b"event: response.completed": "complete",
        b"event: response.incomplete": "incomplete",
        b"event: response.failed": "error",
        b"event: error": "error",
    },
    "chat": {b"data: [DONE]": "complete", b"event: error": "error"},
    "messages": {b"event: message_stop": "complete", b"event: error": "error"},
}


def _headers_content_type(headers: list) -> bytes:
    for key, value in headers:
        if key.lower() == b"content-type":
            return value
    return b""


def _unique_request_header(headers: list, name: bytes) -> Optional[str]:
    values = {value.decode("latin-1") for key, value in headers if key.lower() == name and value}
    return values.pop() if len(values) == 1 else None


def _preserve_capture_prefix_on_redirect(
    message: dict[str, Any],
    *,
    capture_prefix: str,
    request_headers: list[tuple[bytes, bytes]],
) -> dict[str, Any]:
    """Keep rollout correlation on root-relative and same-origin redirects."""
    status = int(message.get("status") or 0)
    if not 300 <= status < 400:
        return message

    request_host = next(
        (value.decode("latin-1") for key, value in request_headers if key.lower() == b"host"),
        "",
    )
    headers = list(message.get("headers") or [])
    changed = False
    for index, (key, value) in enumerate(headers):
        if key.lower() != b"location":
            continue
        location = value.decode("latin-1")
        parts = urlsplit(location)
        if parts.netloc and parts.netloc != request_host:
            continue
        if not parts.path.startswith("/") or parts.path.startswith(f"{capture_prefix}/"):
            continue
        headers[index] = (
            key,
            urlunsplit(parts._replace(path=f"{capture_prefix}{parts.path}")).encode("latin-1"),
        )
        changed = True

    if not changed:
        return message
    return {**message, "headers": headers}


def _consume_terminal_sse_event(buffer: bytearray, dialect: str) -> Optional[str]:
    blocks = re.split(rb"\r?\n\r?\n", bytes(buffer))
    buffer[:] = blocks.pop()
    terminal_lines = _TERMINAL_SSE_LINES[dialect]
    for block in blocks:
        lines = block.splitlines()
        for line in lines:
            field, separator, value = line.partition(b":")
            normalized = field + b": " + value.lstrip() if separator else line
            if normalized in terminal_lines:
                return terminal_lines[normalized]
        if dialect == "chat":
            for line in lines:
                if not line.startswith(b"data:"):
                    continue
                try:
                    payload = json.loads(line[5:].lstrip())
                except Exception:
                    continue
                if isinstance(payload, dict) and payload.get("error") is not None:
                    return "error"
    return None


def make_capture_store(config: ModelCallCaptureConfig) -> Optional[CaptureStore]:
    """Build a CaptureStore when observability is enabled; otherwise None."""
    if not config.observability_enabled:
        return None
    root = config.model_call_capture_dir
    assert root is not None  # enforced by ModelCallCaptureConfig
    try:
        return CaptureStore(root, capture_format=config.model_call_capture_format)
    except Exception:
        logger.warning("Could not initialize model-call capture at %s; disabling it.", root, exc_info=True)
        return None


def _classify_status(status_code: int) -> Optional[str]:
    """Normalized error_category from an HTTP status (None when < 400)."""
    if status_code < 400:
        return None
    if status_code in (408, 504):
        return "timeout"
    if status_code == 429:
        return "rate_limit"
    if status_code in (401, 403):
        return "auth"
    if status_code == 404:
        return "not_found"
    if status_code < 500:
        return "client_error"
    return "upstream_error"


def _classify_exception(exc: BaseException) -> str:
    """Normalized error_category for an exception raised while calling the model."""
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    if isinstance(exc, asyncio.TimeoutError):
        return "timeout"
    name = type(exc).__name__.lower()
    if "timeout" in name:
        return "timeout"
    if "conn" in name:
        return "connection"
    return "exception"


def _classify_failure(exc: BaseException, status_code: Optional[int]) -> str:
    """Normalized error_category of a failed call: from its HTTP status, or from ``exc`` without an error status."""
    return (_classify_status(status_code) if isinstance(status_code, int) else None) or _classify_exception(exc)


def _exception_http_details(exc: BaseException) -> tuple[Optional[int], bytes]:
    def read_attr(value: Any, name: str) -> Any:
        try:
            return getattr(value, name, None)
        except Exception:
            return None

    response = read_attr(exc, "response")
    status = read_attr(exc, "status")
    if not isinstance(status, int):
        status = read_attr(exc, "status_code")
    if not isinstance(status, int) and response is not None:
        status = read_attr(response, "status_code")

    body = read_attr(exc, "response_content")
    if body is None and response is not None:
        body = read_attr(response, "content")
        if body is None:
            body = read_attr(response, "text")
    if isinstance(body, str):
        body = body.encode()
    return (status if isinstance(status, int) else None, bytes(body) if isinstance(body, (bytes, bytearray)) else b"")


# --- SSE reconstruction: rebuild a final response object from a streamed body ---
def _parse_sse_events(raw: bytes) -> list[dict[str, Any]]:
    """Parse an SSE byte stream into its JSON ``data:`` payloads (best-effort; non-JSON skipped)."""
    events: list[dict[str, Any]] = []
    for block in re.split(r"\r?\n\r?\n", raw.decode("utf-8", errors="replace")):
        data_lines = [line[5:].lstrip() for line in block.splitlines() if line.startswith("data:")]
        if not data_lines:
            continue
        payload = "\n".join(data_lines)
        if payload == "[DONE]":
            continue
        try:
            parsed = json.loads(payload)
        except Exception:
            continue
        if isinstance(parsed, dict):
            events.append(parsed)
    return events


def _reconstruct_anthropic_sse(events: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Rebuild a complete Anthropic Messages response from its streamed events."""
    message: Optional[dict[str, Any]] = None
    blocks: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    tool_json: dict[int, str] = {}
    for event in events:
        etype = event.get("type")
        if etype == "message_start":
            msg = event.get("message") or {}
            message = {
                k: msg.get(k)
                for k in ("id", "type", "role", "model", "stop_reason", "native_stop_reason", "native_finish_reason")
                if msg.get(k) is not None
            }
            usage.update(msg.get("usage") or {})
        elif etype == "content_block_start":
            blocks[event.get("index", len(blocks))] = dict(event.get("content_block") or {})
        elif etype == "content_block_delta":
            idx = event.get("index", 0)
            block = blocks.setdefault(idx, {})
            delta = event.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta":
                block["type"] = block.get("type") or "text"
                block["text"] = (block.get("text") or "") + (delta.get("text") or "")
            elif dtype == "thinking_delta":
                block["type"] = block.get("type") or "thinking"
                block["thinking"] = (block.get("thinking") or "") + (delta.get("thinking") or "")
            elif dtype == "input_json_delta":
                tool_json[idx] = tool_json.get(idx, "") + (delta.get("partial_json") or "")
        elif etype == "message_delta":
            usage.update(event.get("usage") or {})
            stop = (event.get("delta") or {}).get("stop_reason")
            if message is not None and stop:
                message["stop_reason"] = stop
    if message is None and not blocks:
        return None
    content = []
    for idx in sorted(blocks):
        block = blocks[idx]
        if block.get("type") == "tool_use" and idx in tool_json and not block.get("input"):
            try:
                block["input"] = json.loads(tool_json[idx]) if tool_json[idx] else {}
            except Exception:
                block["input"] = {"_raw": tool_json[idx]}
        content.append(block)
    result: dict[str, Any] = {**(message or {}), "type": "message", "content": content}
    if usage:
        result["usage"] = usage
    return result


def _reconstruct_chat_sse(events: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Rebuild a Chat Completions response from streamed chunks."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    refusal_parts: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    usage: Optional[dict[str, Any]] = None
    model: Optional[str] = None
    response_id: Optional[str] = None
    role = "assistant"
    finish_reason: Optional[str] = None
    stop_reason: Optional[str | int] = None
    native_finish_reason: Optional[str] = None
    saw_choice = False
    for chunk in events:
        model = chunk.get("model") or model
        if isinstance(chunk.get("id"), str):
            response_id = chunk["id"]
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            saw_choice = True
            delta = choice.get("delta") or {}
            role = delta.get("role") or role
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("refusal"):
                refusal_parts.append(delta["refusal"])
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning:
                reasoning_parts.append(reasoning)
            for tc in delta.get("tool_calls") or []:
                slot = tool_calls.setdefault(
                    tc.get("index", 0), {"id": None, "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            if choice.get("stop_reason") is not None:
                stop_reason = choice["stop_reason"]
            if choice.get("native_finish_reason") is not None:
                native_finish_reason = choice["native_finish_reason"]
    if not saw_choice:
        return None
    message: dict[str, Any] = {"role": role, "content": "".join(content_parts) or None}
    if reasoning_parts:
        message["reasoning_content"] = "".join(reasoning_parts)
    if refusal_parts:
        message["refusal"] = "".join(refusal_parts)
    if tool_calls:
        message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
    result: dict[str, Any] = {
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }
    if stop_reason is not None:
        result["choices"][0]["stop_reason"] = stop_reason
    if native_finish_reason is not None:
        result["choices"][0]["native_finish_reason"] = native_finish_reason
    if response_id is not None:
        result["id"] = response_id
    if usage:
        result["usage"] = usage
    return result


def _stream_report(failure_log: Optional[RequestFailureLog], error: BaseException | None) -> Optional[dict]:
    """The bounded ``FailureHeader.STREAM_FIELD`` value for a stream's request log; ``None`` with nothing to report."""
    return FailureHeader.stream_value(failure_log.reply_report(error)) if failure_log is not None else None


def _with_report_field(payload: dict[str, Any], report: Optional[dict]) -> dict[str, Any]:
    return payload if report is None else {**payload, FailureHeader.STREAM_FIELD: report}


# A report goes on the event types on which ``StreamFailureReportReader`` accepts one.
_REPORT_EVENT_TYPES = StreamFailureReportReader._TERMINAL_TYPES


def _is_chat_done(event: str | bytes) -> bool:
    text = event.decode("utf-8", errors="replace") if isinstance(event, bytes) else event
    return text.strip() == "data: [DONE]"


def _with_stream_report(event: str | bytes, report: Optional[dict]) -> str | bytes:
    """``event`` with the report added to its data object when it is a terminal Responses or Messages event or a
    Chat chunk."""
    if report is None:
        return event
    text = event.decode("utf-8") if isinstance(event, bytes) else event
    lines = text.split("\n")
    for index, line in enumerate(lines):
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        payload = json.loads(line[len("data: ") :])
        if payload.get("type", "chat.completion.chunk") not in _REPORT_EVENT_TYPES and "choices" not in payload:
            return event
        lines[index] = "data: " + json.dumps(_with_report_field(payload, report))
        joined = "\n".join(lines)
        return joined.encode("utf-8") if isinstance(event, bytes) else joined
    return event


def _reconstruct_responses_sse(events: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Rebuild a Responses API response: the terminal envelope carries the full response object."""
    for event in reversed(events):
        if event.get("type") in ("response.completed", "response.incomplete", "response.failed") and isinstance(
            event.get("response"), dict
        ):
            return event["response"]
    for event in reversed(events):
        if isinstance(event.get("response"), dict):
            return event["response"]
    return None


def _reconstruct_streamed_response(raw: bytes, dialect: str) -> Optional[dict[str, Any]]:
    """Best-effort: reassemble a final response object from a streamed (SSE) body, by dialect."""
    events = _parse_sse_events(raw)
    if not events:
        return None
    if dialect == "messages":
        return _reconstruct_anthropic_sse(events)
    if dialect == "responses":
        return _reconstruct_responses_sse(events)
    return _reconstruct_chat_sse(events)


def _drop_resent_token_metadata(request: dict[str, Any]) -> None:
    """Drop the token metadata that a request's message history re-sends inside ``provider_specific_fields``.

    litellm-based harnesses re-send each answer's token metadata there, so each line would repeat every earlier
    prompt's token IDs. The model server never reads these copies, and each answer's own line keeps its token metadata.
    """
    messages = request.get("messages")
    for message in messages if isinstance(messages, list) else ():
        fields = message.get("provider_specific_fields") if isinstance(message, dict) else None
        if isinstance(fields, dict):
            for field in TOKEN_METADATA_FIELDS:
                fields.pop(field, None)


def _record(
    store: CaptureStore,
    dialect: str,
    model_server_name: Optional[str],
    request_bytes: bytes,
    *,
    verifier_invocation_id: Optional[str] = None,
    client_session_id: Optional[str] = None,
    agent_instance: Optional[str] = None,
    client_assistant_message_id: Optional[str] = None,
    rollout_id: str,
    model_call_id: str,
    started_at: float,
    completed_at: float,
    response_body: Any,
    status_code: Optional[int],
    error_category: Optional[str],
    latency_ms: float,
    ttft_ms: Optional[float] = None,
    response_raw: Optional[str] = None,
    execution: Optional[ModelExecutionOutcome] = None,
    failure: BaseException | None = None,
    upstream_status_code: Optional[int] = None,
    local_status_code: Optional[int] = None,
    caller_server: Optional[str] = None,
) -> None:
    """Append one exchange (success or failure). Best-effort: never raises.

    ``upstream_status_code`` is saved where ``execution`` states no status of the backend. ``local_status_code`` is
    the status of a failure that this server raised itself and reported in a stream.
    """
    request_body = None
    request_raw = None
    if request_bytes:
        try:
            parsed_request = json.loads(request_bytes)
            if isinstance(parsed_request, dict):
                _drop_resent_token_metadata(parsed_request)
                request_body = parsed_request
            else:
                request_raw = request_bytes.decode("utf-8", errors="replace")
        except Exception:
            request_raw = request_bytes.decode("utf-8", errors="replace")

    try:
        exchange = {
            "model_call_id": model_call_id,
            "dialect": dialect,
            "model_ref": {"type": "responses_api_models", "name": model_server_name} if model_server_name else None,
            "started_at": started_at,
            "completed_at": completed_at,
            "latency_ms": round(latency_ms, 2),
            "latency_ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
            "status_code": status_code,
            "error_category": error_category,
            "request": request_body,
            "response": response_body,
        }
        if verifier_invocation_id is not None:
            exchange["verifier_invocation_id"] = verifier_invocation_id
        if caller_server is not None:
            exchange["caller_server"] = caller_server
        if client_session_id is not None:
            exchange["client_session_id"] = client_session_id
        if agent_instance is not None:
            exchange["agent_instance"] = agent_instance
            exchange["agent_kind"] = agent_kind_of(agent_instance)
        if execution is not None:
            exchange.update(execution)
            if execution["local_response_reason"] == "context_length_exceeded":
                exchange["error_category"] = "context_length_exceeded"
        if exchange.get("upstream_status_code") is None and upstream_status_code is not None:
            exchange["upstream_status_code"] = upstream_status_code
        if local_status_code is not None:
            exchange["local_status_code"] = local_status_code
        if client_assistant_message_id is not None:
            exchange["client_assistant_message_id"] = client_assistant_message_id
        if request_raw is not None:
            exchange["request_raw"] = request_raw
        if response_raw is not None:
            exchange["response_raw"] = response_raw
        observations = RequestFailureLog.current()
        if observations is not None:
            exchange["failure_report"] = observations.reply_report(failure).model_dump(mode="json")
            exchange["model_operations"] = [o.model_dump(mode="json") for o in observations.model_operations.values()]
        store.record(rollout_id, exchange)
    except Exception:
        logger.warning("Model-call capture failed for one %s call.", dialect, exc_info=True)
        try:
            store.mark_incomplete(rollout_id)
        except Exception:
            logger.warning("Could not mark rollout %s capture as incomplete.", rollout_id, exc_info=True)
    finally:
        # Released only after the write returns, so a reader that sees no open claim also sees the row.
        try:
            store.clear_pending(rollout_id, model_call_id)
        except Exception:
            logger.warning("Could not release the capture claim for rollout %s.", rollout_id, exc_info=True)


async def _write_after_claim(claim: asyncio.Future, write: Awaitable[None]) -> None:
    """Run ``write`` once ``claim`` has finished, whatever its outcome.

    A release appended before its claim could be deleted as settled, and the claim that lands next would stay
    outstanding.
    """
    await asyncio.wait({claim})
    await write


async def _fail_uncommitted_external_call(context: CaptureContext | None) -> None:
    """Record a failure when an admitted worker call returns without commit coordinates.

    A call the engine refused is skipped: ``capture_engine_refusal`` already wrote its definite reason.
    """
    if (
        context is None
        or not context.external_staging
        or context.capture_admission is None
        or context.committed
        or context.refused
        or (context.parent_resolution_mode == "source_history" and not context.intent_registered)
        # A checkpoint gate owns a deferred row: it publishes it when the response starts,
        # and a call whose response never starts made no answer to record, so it is not poisoned.
        or context.deferred_commit is not None
        or context.engine_refusal_recorded
        or context.lineage_store is None
    ):
        return
    ledger = context.lineage_store
    if not isinstance(ledger, CaptureLedger):
        logger.error(
            "Cannot poison uncommitted call %s for rollout %s: the lineage resolver is not a CaptureLedger.",
            context.model_call_id,
            context.capture_key,
        )
        return
    try:
        # A disconnected caller must not cancel the write before it reaches the ledger.
        await asyncio.shield(
            ledger.record_failure(
                context.capture_key, context.model_call_id, UNCOMMITTED_CALL_REASON, identity=context.identity
            )
        )
    except Exception:
        logger.exception(
            "Could not poison uncommitted call %s for rollout %s.",
            context.model_call_id,
            context.capture_key,
        )


class _CaptureMiddleware:
    """Pure-ASGI per-rollout capture.

    Always strips an optional ``/ng-rollout/<id>`` path prefix before routing (used as the capture
    key) so the prefix is a stable routing feature independent of capture.
    When ``store`` is set it buffers the request body and a copy of the response while forwarding both
    downstream unchanged, so it composes with streaming (SSE) responses -- it never consumes or rewraps
    the stream. SSE chunks are forwarded immediately except for the terminal event, which is released
    after the capture is durable. Every chunk is also buffered for post-hoc reassembly, so a very long
    stream is held in memory until it completes. When ``store`` is None it avoids buffering evaluation
    records, while still persisting external capture failures before terminal events are forwarded.
    """

    def __init__(
        self,
        app: Any,
        *,
        store: CaptureStore | None,
        model_server_name: str | None,
        token_store: Any = None,
        configured_sink: Any = None,
        lineage_store: LineageResolver | None = None,
        delta_records: bool = False,
        external_staging: bool = False,
        parent_resolution_mode: ParentResolutionMode = "fingerprint",
        allow_system_suffix: bool = False,
        token_capture_enabled: bool = False,
        assistant_message_header: bytes | None = None,
        non_generating_requests: frozenset[tuple[str, str]] = frozenset(),
        capture_gate: "_CaptureGate | None" = None,
    ) -> None:
        self._app = app
        self._store = store
        # Sampling and free-space floor, applied per call before it is recorded.
        self._capture_gate = capture_gate
        self._model_server_name = model_server_name
        # Every capture record names the serving model server from this server's own configuration.
        self._model_ref = ModelRef(name=model_server_name) if model_server_name else None
        self._assistant_message_header: bytes | None = (
            assistant_message_header.lower() if assistant_message_header else None
        )
        # This store records training tokens for correlated training-capture calls.
        self._token_store = token_store
        # Built from token_id_capture.sink, once, in this process.
        self._configured_sink = configured_sink
        self._lineage_store: LineageResolver | None = lineage_store
        self._delta_records = delta_records
        # A framework inference worker owns record staging; the lineage store
        # doubles as the per-rollout capture ledger.
        self._external_staging = external_staging
        self._parent_resolution_mode = parent_resolution_mode
        self._allow_system_suffix = allow_system_suffix
        self._capture_ledger: CaptureLedger | None = (
            lineage_store if external_staging and isinstance(lineage_store, CaptureLedger) else None
        )
        # Capture may have no destination in this process.
        # A framework may stage records from its inference worker.
        # This process still resolves the capture identity.
        self._token_capture_enabled = token_capture_enabled
        self._non_generating_requests = non_generating_requests

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self._app(scope, receive, send)
            return

        path = scope.get("path", "")
        rollout_from_path: Optional[str] = None
        agent_instance: Optional[str] = None
        token_capture_requested = False
        capture_prefix = ""
        try:
            # Under run_webserver the trace middleware has already resolved this path, so this reads its result;
            # a stack without it resolves here.
            resolved = resolve(scope)
        except CorrelationPathError as error:
            # 404, not 400: the agent outcome policy grades a 400 as the model's request error.
            logger.warning(f"Refusing a malformed correlation prefix: {error}")
            await JSONResponse({"detail": str(error)}, status_code=404)(scope, receive, send)
            return
        if resolved is not None and resolved[0].capture_key is not None:
            correlation, rest = resolved
            rollout_from_path = correlation.capture_key
            agent_instance = correlation.agent_instance
            token_capture_requested = correlation.token_capture
            capture_prefix = path[: len(path) - len(rest)]
            path = rest
            scope = scope_with_routed_path(scope, path)
            # Handlers that build their own capture context (context measurement) need the stripped name.
            scope["state"][AGENT_INSTANCE_STATE_KEY] = agent_instance

        method = str(scope.get("method") or "").upper()
        dialect = _OBSERVED_PATHS.get(path)
        known_non_generating = (method, path) in self._non_generating_requests

        # State is shared with the handler even through middleware scope copies.
        request_state = scope.setdefault("state", {})

        # Forward when no active store needs this correlated endpoint.
        # The prefix is already stripped.
        # An unprefixed call is forwarded rather than mixed with unrelated calls under a shared key.
        # Prefer the configured sink.
        # Then use the installed sink.
        # Finally use the file store.
        # Configured sinks are built in each server process.
        # Launcher-installed sinks do not reach spawned workers.
        # Installed sinks are resolved for each request.
        token_sink = self._configured_sink or installed_token_sink() or self._token_store
        capture_wanted = token_capture_requested and (token_sink is not None or self._token_capture_enabled)
        if token_capture_requested and dialect is None and token_sink is not None:
            marked_incomplete = False
            response_started = False

            async def _mark_unobserved_incomplete(reason: str) -> None:
                nonlocal marked_incomplete
                if marked_incomplete:
                    return
                marked_incomplete = True
                try:
                    await token_sink.mark_incomplete(
                        rollout_from_path, "", identity=CallIdentity(agent_instance, self._model_ref)
                    )
                    logger.warning(
                        f"Marked rollout {rollout_from_path} incomplete because unclassified model request "
                        f"{method} {path} {reason}. Declare the exact request on the model server only if its "
                        "response cannot contain policy-generated content."
                    )
                except Exception:
                    logger.warning(
                        f"Could not mark rollout {rollout_from_path} incomplete for unobserved path {path}.",
                        exc_info=True,
                    )

            async def _send_unobserved(message: dict[str, Any]) -> None:
                nonlocal response_started
                if message.get("type") == "http.response.start":
                    response_started = True
                    status = int(message.get("status") or 0)
                    safe_without_capture = status in {404, 405}
                    if not known_non_generating and not safe_without_capture:
                        await _mark_unobserved_incomplete(f"returned HTTP {status}")
                    message = _preserve_capture_prefix_on_redirect(
                        message,
                        capture_prefix=capture_prefix,
                        request_headers=list(scope.get("headers") or []),
                    )
                await send(message)

            try:
                with rollout_context(rollout_from_path):
                    await self._app(scope, receive, _send_unobserved)
            except asyncio.CancelledError:
                if not known_non_generating and not response_started:
                    await _mark_unobserved_incomplete("was cancelled before starting a response")
                raise
            except Exception:
                if not known_non_generating and not response_started:
                    await _mark_unobserved_incomplete("failed before starting a response")
                raise
            if not known_non_generating and not response_started:
                await _mark_unobserved_incomplete("completed without starting a response")
            return
        store = self._store
        gate = self._capture_gate
        if store is not None and gate is not None and rollout_from_path is not None and dialect is not None:
            if not gate.samples(rollout_from_path):
                store = None
            elif not gate.has_space():
                # Free space can change between calls, leaving an otherwise plausible partial record.
                try:
                    store.mark_incomplete(rollout_from_path)
                except (OSError, ValueError):
                    logger.warning(
                        "Could not mark rollout %s capture as incomplete.", rollout_from_path, exc_info=True
                    )
                store = None
        if (store is None and not capture_wanted) or rollout_from_path is None or dialect is None:
            # Publish the id to this handler's current_rollout_id() even on the plain
            # forward path -- this is the common case for a model server with capture
            # disabled, and the id is already known here from the prefix above.
            with rollout_context(rollout_from_path):
                await self._app(scope, receive, send)
            return

        rollout_id = rollout_from_path
        model_call_id = uuid4().hex
        request_state["nemo_gym_model_call_identity"] = {"rollout_id": rollout_id, "model_call_id": model_call_id}
        verifier_invocation_id = _unique_request_header(
            scope.get("headers") or [], VERIFIER_INVOCATION_HEADER.encode("ascii")
        )
        caller_server = _unique_request_header(scope.get("headers") or [], CALLER_SERVER_HEADER.encode("ascii"))
        session_id = client_session_id(scope)
        client_assistant_message_id = (
            _unique_request_header(scope.get("headers") or [], self._assistant_message_header)
            if self._assistant_message_header is not None
            else None
        )

        # Give the model server a token sink keyed to this call.
        # The sink records token ids from the complete response.
        # Middleware cannot recover token ids from SSE.
        # The context exists even without a local destination.
        # External staging uses the identity resolved here.
        sink_token = None
        capture_context = None
        if capture_wanted:
            capture_context = CaptureContext(
                capture_key=rollout_id,
                model_call_id=model_call_id,
                token_sink=token_sink,
                lineage_store=self._capture_ledger if self._external_staging else self._lineage_store,
                delta_records=self._delta_records,
                external_staging=self._external_staging,
                parent_resolution_mode=self._parent_resolution_mode,
                allow_system_suffix=self._allow_system_suffix,
                admitted_at=time.time(),
                agent_instance=agent_instance,
                model_ref=self._model_ref,
            )
            sink_token = set_token_sink(capture_context)
            attach_capture_context(capture_context)

        # Training-only capture has no evaluation record.
        # Persist capture failure before forwarding a terminal event or finishing a JSON response.
        if store is None:
            streaming = False
            sse_event_buffer = bytearray()

            async def _send_training_only(message: dict[str, Any]) -> None:
                nonlocal streaming
                if message.get("type") == "http.response.start":
                    streaming = _headers_content_type(message.get("headers") or []).startswith(b"text/event-stream")
                elif message.get("type") == "http.response.body":
                    terminal = None
                    if streaming:
                        sse_event_buffer.extend(message.get("body", b"") or b"")
                        terminal = _consume_terminal_sse_event(sse_event_buffer, dialect)
                    if terminal is not None or not message.get("more_body", False):
                        await _fail_uncommitted_external_call(capture_context)
                await send(message)

            try:
                with rollout_context(rollout_id):
                    await self._app(scope, receive, _send_training_only)
            finally:
                await _fail_uncommitted_external_call(capture_context)
                if sink_token is not None:
                    reset_token_sink(sink_token)
            return

        request_body = bytearray()

        async def _receive() -> dict[str, Any]:
            message = await receive()
            if message.get("type") == "http.request":
                request_body.extend(message.get("body", b"") or b"")
            return message

        state: dict[str, Any] = {
            "status": None,
            "streaming": False,
            "body": bytearray(),
            "ttft_ms": None,
            "stream_terminal": None,
        }
        started_at = time.time()
        start = time.perf_counter()
        deferred_response_messages: list[dict[str, Any]] = []
        sse_event_buffer = bytearray()
        defer_response = False

        async def _send(message: dict[str, Any]) -> None:
            nonlocal defer_response
            message_type = message.get("type")
            if message_type == "http.response.start":
                state["status"] = message.get("status")
                content_type = _headers_content_type(message.get("headers") or [])
                state["streaming"] = content_type.startswith(b"text/event-stream")
            elif message_type == "http.response.body":
                chunk = message.get("body", b"") or b""
                # Keepalive events open and hold a stream long before the first chunk of the answer.
                if chunk and not is_keepalive_chunk(chunk) and state["ttft_ms"] is None:
                    state["ttft_ms"] = (time.perf_counter() - start) * 1000.0
                state["body"].extend(chunk)  # buffered for both shapes; SSE is reassembled below
                if state["streaming"] and chunk and not defer_response:
                    sse_event_buffer.extend(chunk)
                    terminal = _consume_terminal_sse_event(sse_event_buffer, dialect)
                    defer_response = terminal is not None
                    if terminal is not None:
                        state["stream_terminal"] = terminal
                if state["streaming"] and (defer_response or not message.get("more_body", False)):
                    deferred_response_messages.append(dict(message))
                    return
            await send(message)  # forward unchanged -> streaming is preserved

        async def _flush_deferred_response() -> None:
            for message in deferred_response_messages:
                await send(message)

        # Off the event loop, since it waits on the claims file's lock. A task, so a call cancelled while
        # claiming still claims, and its release can wait for the claim.
        claim = asyncio.ensure_future(asyncio.to_thread(store.mark_pending, rollout_id, model_call_id))
        try:
            # Claimed before the call is forwarded and held for its whole lifetime, so a reader never snapshots
            # before the row lands.
            await asyncio.shield(claim)
            with rollout_context(rollout_id):
                await self._app(scope, _receive, _send)
        except (Exception, asyncio.CancelledError) as exc:
            completed_at = time.time()
            exception_status, exception_body = _exception_http_details(exc)
            upstream_status = state["status"] or exception_status
            upstream_body = bytes(state["body"]) or exception_body
            error_category = _classify_failure(exc, upstream_status)
            # Offload the blocking write+fsync so it never stalls the event loop. Shielded: a cancel that
            # lands while the write is still queued behind busy threads would drop it, and its claim with it.
            try:
                write = asyncio.to_thread(
                    _record,
                    store,
                    dialect,
                    self._model_server_name,
                    bytes(request_body),
                    verifier_invocation_id=verifier_invocation_id,
                    client_session_id=session_id,
                    agent_instance=agent_instance,
                    client_assistant_message_id=client_assistant_message_id,
                    rollout_id=rollout_id,
                    model_call_id=model_call_id,
                    started_at=started_at,
                    completed_at=completed_at,
                    response_body=None,
                    status_code=upstream_status,
                    error_category=error_category,
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    ttft_ms=state["ttft_ms"],
                    response_raw=upstream_body.decode("utf-8", errors="replace") if upstream_body else None,
                    execution=request_state.get("nemo_gym_model_execution"),
                    failure=exc,
                    caller_server=caller_server,
                )
                await asyncio.shield(_write_after_claim(claim, write))
            except Exception:
                logger.warning("Model-call capture finalization failed.", exc_info=True)
            finally:
                await _fail_uncommitted_external_call(capture_context)
                await _flush_deferred_response()
            raise
        finally:
            # The sink is only needed while the model server produces the response.
            await _fail_uncommitted_external_call(capture_context)
            if sink_token is not None:
                reset_token_sink(sink_token)

        completed_at = time.time()
        latency_ms = (time.perf_counter() - start) * 1000.0
        status = state["status"]
        body_bytes = bytes(state["body"])
        streaming = state["streaming"]
        stream_terminal = state["stream_terminal"]
        ttft_ms = state["ttft_ms"]
        request_bytes = bytes(request_body)
        model_server_name = self._model_server_name
        stream_failure: BaseException | None = request_state.get("nemo_gym_stream_failure")

        def _parse_and_record() -> None:
            # Off the event loop: body parse + SSE reassembly is best-effort and fully guarded, so a
            # malformed body can never surface as an ASGI error after the response was already sent.
            response_body = None
            if body_bytes:
                try:
                    response_body = (
                        _reconstruct_streamed_response(body_bytes, dialect) if streaming else json.loads(body_bytes)
                    )
                    if not isinstance(response_body, dict):
                        response_body = None
                    elif streaming and "nemo_gym_internal_usage" in request_state:
                        # Keep unknown detail counts as None, as non-streaming capture does.
                        response_body["usage"] = request_state["nemo_gym_internal_usage"]
                except Exception:
                    response_body = None
            error_category = _classify_status(status) if status is not None else None
            upstream_status = local_status = None
            if error_category is None and stream_failure is not None:
                # The route reported this failure in the stream; save it as a failure that a route raises.
                failure_status, _ = _exception_http_details(stream_failure)
                error_category = _classify_failure(stream_failure, failure_status)
                # The status of an HTTPException is this server's own; every other status is the backend's.
                if isinstance(stream_failure, HTTPException):
                    local_status = failure_status
                else:
                    upstream_status = failure_status
            if error_category is None:
                error_category = {
                    "error": "upstream_error",
                    "incomplete": "incomplete",
                }.get(stream_terminal)
            if error_category is None and streaming and stream_terminal is None:
                error_category = "stream_truncated"
            # A 2xx whose body we couldn't parse/reassemble isn't a clean success -- flag it so it
            # doesn't silently count as a success with null tokens in reliability/cost sums.
            if error_category is None and body_bytes and response_body is None:
                error_category = "capture_parse_error"
            response_raw = (
                body_bytes.decode("utf-8", errors="replace")
                if body_bytes and (streaming or response_body is None)
                else None
            )
            _record(
                store,
                dialect,
                model_server_name,
                request_bytes,
                verifier_invocation_id=verifier_invocation_id,
                client_session_id=session_id,
                agent_instance=agent_instance,
                client_assistant_message_id=client_assistant_message_id,
                rollout_id=rollout_id,
                model_call_id=model_call_id,
                started_at=started_at,
                completed_at=completed_at,
                response_body=response_body,
                status_code=status,
                error_category=error_category,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                response_raw=response_raw,
                execution=request_state.get("nemo_gym_model_execution"),
                failure=stream_failure,
                upstream_status_code=upstream_status,
                local_status_code=local_status,
                caller_server=caller_server,
            )

        try:
            # Shielded: cancellation here strands the queued write and the row is
            # lost silently -- no log line, no incomplete marker. The error path
            # above already treats CancelledError as recoverable; match it.
            await asyncio.shield(asyncio.to_thread(_parse_and_record))
        except asyncio.CancelledError:
            logger.warning("Model-call capture finalization was cancelled; the write continues detached.")
            raise
        except Exception:
            logger.warning("Model-call capture finalization failed.", exc_info=True)
        finally:
            await _flush_deferred_response()


def install_model_call_capture(
    app: Any,
    config: ModelCallCaptureConfig,
    *,
    model_server_name: str | None = None,
    assistant_message_header: bytes | None = None,
    global_config_dict: Any = None,
    num_workers: int | None = None,
    non_generating_requests: frozenset[tuple[str, str]] = frozenset(),
) -> CaptureLedger | None:
    """Install model-call capture middleware and return the capture ledger when staging is external.

    Always strip ``/ng-rollout/<id>/...`` before routing.
    Evaluation capture records requests and responses for that path.
    Non-terminal SSE chunks continue immediately.
    The terminal event follows the durable evaluation write.
    Training capture uses ``/ng-rollout/<id>/training-token-capture/...``.
    That path provides a request-scoped token sink.
    The model server records token ids from its complete response.
    Consumers access records through ``TokenSource.freeze``.
    """
    capture_settings = token_capture_config(global_config_dict) if global_config_dict is not None else None
    token_store = make_token_store(global_config_dict) if global_config_dict is not None else None
    # Build this sink at app startup.
    # Each uvicorn worker constructs its own sink.
    # Spawned workers do not inherit a launcher-installed sink.
    configured_sink = capture_settings.build_sink() if capture_settings is not None else None
    configured_lineage = capture_settings.build_lineage_store() if capture_settings is not None else None
    lineage_store = configured_lineage or installed_lineage_store()
    default_lineage = None
    if lineage_store is None and token_store is not None:
        default_lineage = FileLineageStore(token_store.root)
        lineage_store = default_lineage
    if capture_settings is not None and capture_settings.enabled and (num_workers or 1) > 1:
        if lineage_store is None or not lineage_store.is_process_shared():
            raise ValueError(
                "token_id_capture with num_workers > 1 requires a process-shared lineage resolver "
                "over the same backend used by the token sink"
            )
    external_staging = capture_settings is not None and capture_settings.token_id_capture.external_staging
    if external_staging:
        if lineage_store is None:
            raise ValueError(
                "token_id_capture.external_staging requires a lineage resolver that implements CaptureLedger"
            )
        if isinstance(lineage_store, InMemoryLineageStore):
            # The in-memory index evicts rollouts under memory bounds, which is
            # acceptable for a resolution cache but not for a completeness
            # ledger. External staging requires a non-evicting store.
            raise ValueError(
                "token_id_capture.external_staging requires a non-evicting lineage store "
                "(e.g. FileLineageStore); InMemoryLineageStore cannot serve as the capture ledger"
            )
        if not isinstance(lineage_store, CaptureLedger):
            raise ValueError(
                "token_id_capture.external_staging requires the lineage store to implement "
                "the CaptureLedger protocol (record, record_failure, manifest, has_rows, retire, delete)"
            )
        capture_ledger: CaptureLedger = lineage_store
        install_rollout_control_routes(
            app,
            capture_ledger,
            auth_token=capture_settings.token_id_capture.resolve_control_auth_token(),
            refuse_removal=lambda: ledger_removal_refusal(app),
        )

    owned_endpoints = [
        endpoint
        for endpoint in (configured_sink, token_store, configured_lineage, default_lineage)
        if endpoint is not None
    ]

    async def _close_capture_endpoints() -> None:
        for endpoint in owned_endpoints:
            await endpoint.close()

    if owned_endpoints:
        original_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def _capture_lifespan(application):
            try:
                async with original_lifespan(application) as state:
                    yield state
            finally:
                await _close_capture_endpoints()

        app.router.lifespan_context = _capture_lifespan

    if config.observability_enabled and config.model_call_capture_servers and global_config_dict is not None:
        unknown = [
            name
            for name in config.model_call_capture_servers
            if not isinstance(entry := global_config_dict.get(name), Mapping) or "responses_api_models" not in entry
        ]
        if unknown:
            logger.warning("Unknown model_call_capture_servers entries in this configuration: %s", unknown)

    # Only the configured servers record, through the sampling and free-space gate.
    store = make_capture_store(config) if config.records_server(model_server_name) else None
    capture_gate = (
        _CaptureGate(
            store.root,
            sample_every=config.model_call_capture_sample_every,
            min_free_gib=config.model_call_capture_min_free_gib,
        )
        if store is not None
        else None
    )
    app.add_middleware(
        _CaptureMiddleware,
        store=store,
        capture_gate=capture_gate,
        assistant_message_header=assistant_message_header,
        model_server_name=model_server_name,
        token_store=token_store,
        configured_sink=configured_sink,
        lineage_store=lineage_store,
        delta_records=(capture_settings.token_id_capture.delta_records if capture_settings is not None else False),
        external_staging=external_staging,
        parent_resolution_mode=(
            capture_settings.token_id_capture.parent_resolution if capture_settings is not None else "fingerprint"
        ),
        allow_system_suffix=(
            capture_settings.token_id_capture.allow_system_suffix if capture_settings is not None else False
        ),
        token_capture_enabled=capture_settings.enabled if capture_settings is not None else False,
        non_generating_requests=non_generating_requests,
    )
    return capture_ledger if external_staging else None
