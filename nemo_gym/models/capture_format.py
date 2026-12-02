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
"""The line formats of a model-call capture file, and how the delta format is written and read back.

The ``full`` format stores each exchange as one JSON line, request history and all. An agent re-sends its whole
conversation on every call, so a rollout's capture grows with the square of its length.

The opt-in ``delta`` format stores each line's request history (Responses ``input``, Chat or Messages ``messages``)
as the new items only, plus the ``model_call_id`` of an earlier line of the same file whose history shares the
first ``shared_prefix`` items. Other request fields equal to that line's (``tools``, ``instructions``) are named
in ``inherited_keys`` and left ``null``. Base64 ``data:`` URLs of at least ``BLOB_MIN_CHARS`` characters are
stored once per rollout under ``blobs/<rollout_id>/<sha256>`` next to the captures; the line lists the JSON path
of each one it replaced and leaves ``null`` there. All of this sits under one ``capture_format`` key, which a
``full`` line never has, so no value inside an exchange can be mistaken for a reference.

Readers rebuild the full exchange. Consecutive calls share the item objects of their common prefix, and each
blob is read once, so a fully read rollout holds about its unique content rather than every copy of it.
"""

import hashlib
import logging
import math
import os
import re
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import orjson


logger = logging.getLogger(__name__)

CaptureFormat = Literal["full", "delta"]

CAPTURE_FORMAT_KEY = "capture_format"
# Starts at 2: captures written by this format before it was upstreamed already carry it, and stay readable.
DELTA_FORMAT_VERSION = 2
BLOB_DIR_NAME = "blobs"
# Shorter data URLs (icons, tiny crops) are cheaper inline than as a file.
BLOB_MIN_CHARS = 1024
# The request fields that hold a conversation's history, by dialect: Responses, then Chat and Messages.
HISTORY_KEYS = ("input", "messages")

# Earlier calls of one rollout a writer compares a new request against. Calls interleave (subagents,
# judges, user simulators), so the base is the best prefix match among these, not just the last call.
_RECENT_CALLS_PER_ROLLOUT = 6
# Rollouts whose recent calls a writer remembers. Past this the least recently written rollout is forgotten,
# and its next call is stored in full: a model-server process serving more rollouts at once stores every line in
# full. A forgotten rollout that writes again is logged once per writer.
_RECENT_ROLLOUTS = 1024
_DIGEST_SIZE = 16
# Request fields other than the history are inherited from the base when equal and at least this long.
_INHERIT_MIN_CHARS = 256
_DATA_URL = re.compile(r"data:[\w.+-]+/[\w.+-]+[;,]")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class CaptureDecodeError(ValueError):
    """A capture line names a base call, blob or format this reader cannot resolve."""


def history_key(request: Any) -> str | None:
    """The request field holding the conversation history, when it is a list."""
    if not isinstance(request, dict):
        return None
    return next((key for key in HISTORY_KEYS if isinstance(request.get(key), list)), None)


def _digest(value: Any) -> bytes:
    return hashlib.blake2b(orjson.dumps(value, default=str), digest_size=_DIGEST_SIZE).digest()


def _common_prefix_items(left: bytes, right: bytes) -> int:
    """The number of leading item digests two concatenated digest strings share."""
    low, high = 0, min(len(left), len(right)) // _DIGEST_SIZE
    while low < high:
        middle = (low + high + 1) // 2
        end = middle * _DIGEST_SIZE
        if left[:end] == right[:end]:
            low = middle
        else:
            high = middle - 1
    return low


def _inheritable(value: Any) -> bool:
    return (isinstance(value, (list, dict)) and bool(value)) or (
        isinstance(value, str) and len(value) >= _INHERIT_MIN_CHARS
    )


@dataclass(frozen=True, slots=True)
class _WrittenCall:
    """What a writer remembers of a call it wrote: enough to verify the line and match a later prefix."""

    model_call_id: str
    offset: int
    history_key: str
    item_digests: bytes
    value_digests: dict[str, bytes]


@dataclass(slots=True)
class PreparedExchange:
    """Digests of one exchange's request, computed before the file lock is taken."""

    exchange: dict[str, Any]
    history_key: str | None = None
    item_digests: bytes = b""
    value_digests: dict[str, bytes] = field(default_factory=dict)


class DeltaCaptureWriter:
    """Encodes exchanges in the delta format. One per ``CaptureStore`` and process.

    A writer only ever names a base it wrote itself, and checks under the file lock that the base line is still at
    the offset it was written to, so a capture deleted and recreated for a retry, or written by other processes in
    between, never resolves to the wrong line. Without a usable base the line stores the whole history.
    """

    def __init__(self, blob_root: Path) -> None:
        self._blob_root = blob_root
        self._lock = threading.Lock()
        self._recent: OrderedDict[str, deque[_WrittenCall]] = OrderedDict()
        # Recently forgotten rollouts, to notice when one is still active; bounded like ``_recent``.
        self._forgotten: OrderedDict[str, None] = OrderedDict()
        self._warned_forgotten = False
        # Rollouts whose blob directory this writer made durable in its parents; bounded like ``_recent``.
        self._durable_blob_dirs: OrderedDict[str, None] = OrderedDict()

    def prepare(self, exchange: dict[str, Any]) -> PreparedExchange:
        """Hash the request's history items and large fields; the costly part, done outside the file lock."""
        prepared = PreparedExchange(exchange=exchange)
        request = exchange.get("request")
        key = history_key(request)
        if key is None:
            return prepared
        prepared.history_key = key
        prepared.item_digests = b"".join(_digest(item) for item in request[key])
        prepared.value_digests = {
            name: _digest(value) for name, value in request.items() if name != key and _inheritable(value)
        }
        return prepared

    def encode(self, rollout_id: str, prepared: PreparedExchange, fd: int) -> bytes:
        """The line to append, holding the file lock on ``fd``; blobs it references are durable on return."""
        base, shared = self._choose_base(rollout_id, prepared, fd)
        exchange = prepared.exchange
        spec: dict[str, Any] = {"version": DELTA_FORMAT_VERSION}
        line: dict[str, Any] = dict(exchange)
        if base is not None:
            key = prepared.history_key
            assert key is not None
            request = dict(exchange["request"])
            request[key] = request[key][shared:]
            inherited = [
                name for name, digest in prepared.value_digests.items() if base.value_digests.get(name) == digest
            ]
            for name in inherited:
                request[name] = None
            line["request"] = request
            spec.update(base_model_call_id=base.model_call_id, history_key=key, shared_prefix=shared)
            if inherited:
                spec["inherited_keys"] = inherited
        blobs: list[list[Any]] = []
        line = _extract_blobs(line, [], blobs)
        if blobs:
            directory = self._blob_root / rollout_id
            for _, digest, text in blobs:
                _write_blob(directory, digest, text)
            self._make_blob_names_durable(rollout_id, directory)
            spec["blobs"] = [[path, digest] for path, digest, _ in blobs]
        line[CAPTURE_FORMAT_KEY] = spec
        return orjson.dumps(line, default=str, option=orjson.OPT_APPEND_NEWLINE)

    def _make_blob_names_durable(self, rollout_id: str, directory: Path) -> None:
        """Fsync the blob directory before a line names its blobs, whether or not this line wrote them.

        A blob found already there may be left by a write whose directory fsync failed, so its name is durable only
        after a fsync that succeeds now. The directory's own entries in its parents are fsynced once per rollout
        and writer. A failed fsync raises, so the line is not appended.
        """
        with self._lock:
            parents_durable = rollout_id in self._durable_blob_dirs
        if not parents_durable:
            _fsync_directory(directory.parent.parent)
            _fsync_directory(directory.parent)
        _fsync_directory(directory)
        if not parents_durable:
            with self._lock:
                self._durable_blob_dirs[rollout_id] = None
                while len(self._durable_blob_dirs) > _RECENT_ROLLOUTS:
                    self._durable_blob_dirs.popitem(last=False)

    def remember(self, rollout_id: str, prepared: PreparedExchange, offset: int) -> None:
        """Record a line that is now durable at ``offset`` as a candidate base for later calls."""
        model_call_id = prepared.exchange.get("model_call_id")
        if prepared.history_key is None or not isinstance(model_call_id, str) or not model_call_id:
            return
        written = _WrittenCall(
            model_call_id=model_call_id,
            offset=offset,
            history_key=prepared.history_key,
            item_digests=prepared.item_digests,
            value_digests=prepared.value_digests,
        )
        with self._lock:
            recent = self._recent.pop(rollout_id, None)
            if recent is None:
                recent = deque(maxlen=_RECENT_CALLS_PER_ROLLOUT)
                was_forgotten = rollout_id in self._forgotten
                self._forgotten.pop(rollout_id, None)
                if was_forgotten and not self._warned_forgotten:
                    self._warned_forgotten = True
                    logger.warning(
                        "The delta capture writer forgot rollout %s while it was still writing: this process writes "
                        "more than %d rollouts at once, so such rollouts' lines are stored in full.",
                        rollout_id,
                        _RECENT_ROLLOUTS,
                    )
            recent.append(written)
            self._recent[rollout_id] = recent
            while len(self._recent) > _RECENT_ROLLOUTS:
                forgotten, _ = self._recent.popitem(last=False)
                self._forgotten[forgotten] = None
                if len(self._forgotten) > _RECENT_ROLLOUTS:
                    self._forgotten.popitem(last=False)

    def _choose_base(self, rollout_id: str, prepared: PreparedExchange, fd: int) -> tuple[_WrittenCall | None, int]:
        if prepared.history_key is None:
            return None, 0
        with self._lock:
            recent = list(self._recent.get(rollout_id, ()))
        candidates = sorted(
            (
                (_common_prefix_items(prepared.item_digests, call.item_digests), position, call)
                for position, call in enumerate(recent)
                if call.history_key == prepared.history_key
            ),
            key=lambda candidate: (candidate[0], candidate[1]),
            reverse=True,
        )
        for shared, _, call in candidates:
            if shared == 0:
                break
            if _line_starts_with_call(fd, call):
                return call, shared
        return None, 0


def _line_starts_with_call(fd: int, call: _WrittenCall) -> bool:
    """Whether the line at ``call.offset`` is still the one this writer wrote there."""
    try:
        head = os.pread(fd, 128, call.offset)
    except OSError:
        return False
    return head.startswith(b"{") and orjson.dumps(call.model_call_id) in head


def _extract_blobs(value: Any, path: list[Any], blobs: list[list[Any]]) -> Any:
    """``value`` with large data URLs replaced by ``None``; appends ``[path, sha256, text]`` per replacement.

    Containers are copied only where something inside them changed, so the caller's exchange is never modified.
    """
    if isinstance(value, str):
        if len(value) >= BLOB_MIN_CHARS and _DATA_URL.match(value):
            blobs.append([list(path), hashlib.sha256(value.encode("utf-8")).hexdigest(), value])
            return None
        return value
    if isinstance(value, dict):
        changed: dict[str, Any] | None = None
        for key, item in value.items():
            if not isinstance(item, (str, dict, list)):
                continue
            path.append(key)
            replaced = _extract_blobs(item, path, blobs)
            path.pop()
            if replaced is not item:
                changed = changed if changed is not None else dict(value)
                changed[key] = replaced
        return changed if changed is not None else value
    if isinstance(value, list):
        changed_list: list[Any] | None = None
        for index, item in enumerate(value):
            if not isinstance(item, (str, dict, list)):
                continue
            path.append(index)
            replaced = _extract_blobs(item, path, blobs)
            path.pop()
            if replaced is not item:
                changed_list = changed_list if changed_list is not None else list(value)
                changed_list[index] = replaced
        return changed_list if changed_list is not None else value
    return value


def _write_blob(directory: Path, digest: str, text: str) -> bool:
    """Write a blob once and atomically; True when this call wrote it.

    The blob's own data is fsynced here. Its name is durable once the caller fsyncs ``directory`` (and, for a new
    directory, its parents), which it does before writing a line that names the blob, so such a line never names
    a partial or missing file.
    """
    target = directory / digest
    if target.exists():
        return False
    temporary = directory / f".{digest}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        handle = temporary.open("wb")
    except FileNotFoundError:
        # The rollout's first blob: create its directory only then.
        directory.mkdir(parents=True, exist_ok=True)
        handle = temporary.open("wb")
    try:
        with handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return True


def _fsync_directory(directory: Path) -> None:
    directory_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


class CaptureReader:
    """Rebuilds the exchanges of one rollout's capture file, line by line in file order.

    With ``payloads`` the reader returns full exchanges. It keeps each delta line's rebuilt request so later lines
    can extend it, shares the prefix items of a full-format line with the earlier call it continues, and reads each
    blob once. Without ``payloads`` it returns metadata views: the request keeps only its small fields (no history,
    tools or instructions) and ``request_raw`` is dropped, so nothing grows with the conversation.
    """

    def __init__(self, blob_dir: Path, *, payloads: bool = True) -> None:
        self._blob_dir = blob_dir
        self._payloads = payloads
        self._requests: dict[str, dict[str, Any]] = {}
        self._blobs: dict[str, str] = {}
        self._recent_histories: deque[tuple[str, list[Any]]] = deque(maxlen=_RECENT_CALLS_PER_ROLLOUT)

    def decode(self, line: dict[str, Any]) -> dict[str, Any]:
        """The exchange a parsed line stores; raises ``CaptureDecodeError`` when it cannot be rebuilt."""
        if CAPTURE_FORMAT_KEY not in line:
            return self._full_line(line)
        spec = line.pop(CAPTURE_FORMAT_KEY)
        if not isinstance(spec, dict) or spec.get("version") != DELTA_FORMAT_VERSION:
            raise CaptureDecodeError(f"unsupported capture format {spec!r}")
        request = line.get("request")
        base_id = spec.get("base_model_call_id")
        inherited = spec.get("inherited_keys") or []
        key = spec.get("history_key") if base_id is not None else history_key(request)
        if base_id is not None and (not isinstance(request, dict) or key not in HISTORY_KEYS):
            raise CaptureDecodeError("a delta line needs a request with a history field")
        if not isinstance(inherited, list) or not all(isinstance(name, str) for name in inherited):
            raise CaptureDecodeError("inherited_keys must be a list of field names")
        skipped = {key, *inherited} if not self._payloads else set()
        blobs = spec.get("blobs") or []
        if not isinstance(blobs, list):
            raise CaptureDecodeError("blobs must be a list of blob references")
        for entry in blobs:
            if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], list):
                raise CaptureDecodeError("malformed blob reference")
            path, digest = entry
            if not all(isinstance(step, str) or type(step) is int for step in path):
                raise CaptureDecodeError(f"blob path {path!r} has a step that is neither a key nor an index")
            if path[:1] == ["request"] and len(path) > 1 and path[1] in skipped:
                continue
            _set_path(line, path, self._blob(digest))
        if not self._payloads:
            return _metadata_view(line, drop={key, *inherited})
        if base_id is not None:
            base = self._requests.get(base_id) if isinstance(base_id, str) else None
            if base is None:
                raise CaptureDecodeError(f"base call {base_id!r} is not an earlier readable line of this capture")
            shared = spec.get("shared_prefix")
            base_items = base.get(key)
            if not isinstance(base_items, list) or type(shared) is not int or not 0 <= shared <= len(base_items):
                raise CaptureDecodeError("shared_prefix does not fit the base call's history")
            if not isinstance(request.get(key), list):
                raise CaptureDecodeError("a delta line's history must be a list")
            request[key] = base_items[:shared] + request[key]
            for name in inherited:
                if name not in base:
                    raise CaptureDecodeError(f"inherited field {name!r} is not on the base call")
                request[name] = base[name]
        model_call_id = line.get("model_call_id")
        if isinstance(request, dict) and isinstance(model_call_id, str):
            # A copy, so a caller replacing a field of the returned request cannot change what later lines extend.
            self._requests[model_call_id] = dict(request)
        return line

    def _full_line(self, line: dict[str, Any]) -> dict[str, Any]:
        request = line.get("request")
        key = history_key(request)
        if not self._payloads:
            return _metadata_view(line, drop={key})
        if key is not None:
            items = request[key]
            # Reuse the item objects of the earlier call this one continues, so equal items are held once.
            best: list[Any] = []
            best_shared = 0
            for previous_key, previous in reversed(self._recent_histories):
                if previous_key != key:
                    continue
                shared = 0
                for left, right in zip(items, previous):
                    if left is not right and not _same_json(left, right):
                        break
                    shared += 1
                if shared > best_shared:
                    best, best_shared = previous, shared
                if shared == len(previous):
                    break
            if best_shared:
                items[:best_shared] = best[:best_shared]
            self._recent_histories.append((key, items))
        return line

    def _blob(self, digest: Any) -> str:
        if not isinstance(digest, str) or not _SHA256_HEX.fullmatch(digest):
            raise CaptureDecodeError(f"malformed blob digest {digest!r}")
        text = self._blobs.get(digest)
        if text is None:
            path = self._blob_dir / digest
            try:
                try:
                    data = path.read_bytes()
                except FileNotFoundError:
                    raise
                except OSError as error:
                    # A transient error (a stale handle, a busy mount) would cost every later line of the chain.
                    logger.warning("Reading capture blob %s failed (%s); retrying once.", path, error)
                    data = path.read_bytes()
                text = data.decode("utf-8")
            except (OSError, UnicodeDecodeError) as error:
                raise CaptureDecodeError(f"blob {digest} is unreadable: {error}") from error
            # A blob is named by its content's hash: a damaged or replaced file fails here, not in a consumer.
            if hashlib.sha256(data).hexdigest() != digest:
                raise CaptureDecodeError(f"blob {digest} does not hold the content its name is the hash of")
            self._blobs[digest] = text
        return text


def _same_json(left: Any, right: Any) -> bool:
    """Whether two parsed JSON values serialize the same: Python's ``==`` also equates ``1``, ``1.0`` and ``true``,
    ``0.0`` and ``-0.0``, and ignores key order, so sharing on it alone could return an item the line does not hold."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return list(left) == list(right) and all(_same_json(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return left == right and math.copysign(1.0, left) == math.copysign(1.0, right)
    return left == right


def _metadata_view(line: dict[str, Any], *, drop: set[str | None]) -> dict[str, Any]:
    """The line without its request payload: the request keeps only its small fields, whatever the format."""
    line.pop("request_raw", None)
    request = line.get("request")
    if isinstance(request, dict):
        line["request"] = {
            name: value for name, value in request.items() if name not in drop and not _inheritable(value)
        }
    return line


def _set_path(value: Any, path: list[Any], replacement: str) -> None:
    if not path:
        raise CaptureDecodeError("a blob path cannot be empty")
    target = value
    for step in path[:-1]:
        target = _step(target, step)
    last = path[-1]
    if isinstance(target, dict) and isinstance(last, str) and target.get(last, ...) is None:
        target[last] = replacement
    elif isinstance(target, list) and type(last) is int and 0 <= last < len(target) and target[last] is None:
        target[last] = replacement
    else:
        raise CaptureDecodeError(f"blob path {path!r} does not name a placeholder")


def _step(value: Any, step: Any) -> Any:
    if isinstance(value, dict) and isinstance(step, str) and step in value:
        return value[step]
    if isinstance(value, list) and type(step) is int and 0 <= step < len(value):
        return value[step]
    raise CaptureDecodeError(f"blob path step {step!r} does not resolve")


# The request fields a conversation's opening is read from, in order: its instructions or system prompt when set,
# or else the first item of its history (``messages`` before ``input``).
OPENING_FIELDS = ("instructions", "system", *HISTORY_KEYS)
# The field a reader of openings (``CaptureOpeningReader``) leaves in each exchange's request.
OPENING_KEY = "opening_key"


def opening_key(request: Any) -> str | None:
    """A key for how a request's conversation opens: two calls continue one conversation only if their keys are equal.

    The opening is the request's ``instructions`` or ``system`` prompt when set, or else the first item of its
    history (``messages``, else ``input``). Large ``data:`` URLs count by their SHA-256, the name of the blob the delta
    format stores them in, so an image inline and the same image in a blob give one key. None when there is no
    opening.
    """
    if not isinstance(request, dict):
        return None
    for name in ("instructions", "system"):
        if request.get(name):
            return _value_key(request[name])
    items = request.get("messages", request.get("input"))
    if isinstance(items, list):
        return _value_key(items[0]) if items else None
    return _value_key(items) if items else None


def _value_key(value: Any) -> str:
    return hashlib.blake2b(orjson.dumps(_media_as_digests(value), default=str), digest_size=_DIGEST_SIZE).hexdigest()


def _media_as_digests(value: Any) -> Any:
    """``value`` with each data URL a delta line would store as a blob replaced by ``sha256:<digest>``."""
    if isinstance(value, str):
        if len(value) >= BLOB_MIN_CHARS and _DATA_URL.match(value):
            return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()
        return value
    if isinstance(value, dict):
        return {name: _media_as_digests(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_media_as_digests(item) for item in value]
    return value


class CaptureOpeningReader:
    """Reads the ``opening_key`` of each line's request, line by line in file order, without rebuilding any history.

    Each returned exchange's request is ``{OPENING_KEY: key}`` and ``request_raw`` is dropped. A delta line takes the
    parts of its opening it does not hold from the earlier call it extends. No blob is read: an image in an opening
    counts by the digest its blob is named by. The reader keeps a few keys per call, so its memory grows with the
    number of calls, not with what their requests hold. A line raises ``CaptureDecodeError`` when its opening cannot
    be rebuilt. Treat the exchanges as read-only.
    """

    def __init__(self) -> None:
        # Per call: for each opening field it has, ("value", key) for instructions, system and a history that is not
        # a list, or ("list", key of the first item, length) for a history list. Keys are None for empty fields.
        self._fields: dict[str, dict[str, tuple[Any, ...]]] = {}

    def decode(self, line: dict[str, Any]) -> dict[str, Any]:
        """The exchange a parsed line stores, its request replaced by ``{OPENING_KEY: key}``."""
        spec = line.pop(CAPTURE_FORMAT_KEY, None)
        line.pop("request_raw", None)
        request = line.get("request")
        base: dict[str, tuple[Any, ...]] | None = None
        key, shared, inherited = None, 0, []
        if spec is not None:
            if not isinstance(spec, dict) or spec.get("version") != DELTA_FORMAT_VERSION:
                raise CaptureDecodeError(f"unsupported capture format {spec!r}")
            inherited = spec.get("inherited_keys") or []
            if not isinstance(inherited, list) or not all(isinstance(name, str) for name in inherited):
                raise CaptureDecodeError("inherited_keys must be a list of field names")
            base_id = spec.get("base_model_call_id")
            if base_id is not None:
                key = spec.get("history_key")
                if not isinstance(request, dict) or key not in HISTORY_KEYS or not isinstance(request.get(key), list):
                    raise CaptureDecodeError("a delta line needs a request with a history field")
                base = self._fields.get(base_id) if isinstance(base_id, str) else None
                if base is None:
                    raise CaptureDecodeError(f"base call {base_id!r} is not an earlier readable line of this capture")
                shared = spec.get("shared_prefix")
                held = base.get(key, ())
                if type(shared) is not int or len(held) != 3 or not 0 <= shared <= held[2]:
                    raise CaptureDecodeError("shared_prefix does not fit the base call's history")
            blobs = spec.get("blobs", [])
            if not isinstance(blobs, list):
                raise CaptureDecodeError("blobs must be a list of blob references")
            for entry in blobs:
                if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], list):
                    raise CaptureDecodeError("malformed blob reference")
                path, digest = entry
                if not all(isinstance(step, str) or type(step) is int for step in path):
                    raise CaptureDecodeError(f"malformed blob path {path!r}")
                if not isinstance(digest, str) or not _SHA256_HEX.fullmatch(digest):
                    raise CaptureDecodeError(f"malformed blob digest {digest!r}")
                if _in_opening(path, request, extended=key if shared else None):
                    # The image counts by the digest its blob is named by, as ``opening_key`` counts it inline.
                    _set_path(line, path, f"sha256:{digest}")
        if not isinstance(request, dict):
            line["request"] = None
            return line
        fields: dict[str, tuple[Any, ...]] = {}
        for name in OPENING_FIELDS:
            if base is not None and name == key:
                items = request[name]
                first = base[name][1] if shared else (_value_key(items[0]) if items else None)
                fields[name] = ("list", first, shared + len(items))
            elif base is not None and name in inherited:
                if name not in base:
                    raise CaptureDecodeError(f"inherited field {name!r} is not on the base call")
                fields[name] = base[name]
            elif name in request:
                value = request[name]
                if isinstance(value, list) and name in HISTORY_KEYS:
                    fields[name] = ("list", _value_key(value[0]) if value else None, len(value))
                else:
                    fields[name] = ("value", _value_key(value) if value else None)
        model_call_id = line.get("model_call_id")
        if isinstance(model_call_id, str):
            self._fields[model_call_id] = fields
        line["request"] = {OPENING_KEY: _opening_key_of(fields)}
        return line


def _opening_key_of(fields: dict[str, tuple[Any, ...]]) -> str | None:
    """``opening_key`` from the keys of a request's opening fields, in the same order."""
    for name in ("instructions", "system"):
        if name in fields and fields[name][1] is not None:
            return fields[name][1]
    history = fields.get("messages", fields.get("input"))
    return history[1] if history is not None else None


def _in_opening(path: list[Any], request: Any, *, extended: str | None) -> bool:
    """Whether a delta line's blob ``path`` lies inside the part of its request an opening can be read from.

    ``extended`` names the history whose first item the line takes from the call it extends.
    """
    if len(path) < 2 or path[0] != "request" or path[1] not in OPENING_FIELDS or not isinstance(request, dict):
        return False
    if path[1] not in HISTORY_KEYS or not isinstance(request.get(path[1]), list):
        return True
    return path[1] != extended and len(path) > 2 and type(path[2]) is int and path[2] == 0
