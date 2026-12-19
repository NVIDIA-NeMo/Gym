# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The delta capture format: what it writes, and that every reader gets back the exchanges it was given."""

import base64
import copy
import fcntl
import gc
import hashlib
import os
import stat
import threading
import time
import tracemalloc
from pathlib import Path

import orjson
import pytest

from nemo_gym.models.capture_format import BLOB_MIN_CHARS, CAPTURE_FORMAT_KEY, CaptureReader
from nemo_gym.models.model_call_capture import CaptureStore, ModelCallCaptureConfig, make_capture_store


def _image(seed: int, size: int = 6000) -> str:
    payload = hashlib.sha256(str(seed).encode()).digest() * (size // 32)
    return "data:image/png;base64," + base64.b64encode(payload).decode()


def _tool_output(index: int, image: str | None = None) -> dict:
    output: list[dict] = [{"type": "input_text", "text": f"tool output {index} " + "x" * 200}]
    if image is not None:
        output.append({"type": "input_image", "image_url": image, "detail": "auto"})
    return {"type": "function_call_output", "call_id": f"call_{index}", "output": output}


def _responses_exchange(call_id: str, history: list, *, text: str = "ok") -> dict:
    return {
        "model_call_id": call_id,
        "dialect": "responses",
        "model_ref": {"type": "responses_api_models", "name": "policy_model"},
        "started_at": 1.0,
        "completed_at": 2.0,
        "latency_ms": 1000.0,
        "status_code": 200,
        "error_category": None,
        "request": {
            "model": "policy",
            "instructions": "You are a coding agent. " * 40,
            "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}],
            "input": list(history),
            "stream": True,
        },
        "response": {"id": f"resp-{call_id}", "output": [{"type": "message", "content": text}]},
        "response_raw": f"event: response.completed\ndata: {call_id}\n\n",
    }


def _chat_exchange(call_id: str, messages: list) -> dict:
    return {
        "model_call_id": call_id,
        "dialect": "chat",
        "status_code": 200,
        "request": {"model": "policy", "messages": list(messages), "tools": [{"type": "function"}]},
        "response": {"choices": [{"message": {"role": "assistant", "content": call_id}}]},
    }


def _session(*, calls: int = 12, compact_at: int | None = 7, images: bool = True) -> list[dict]:
    """A session whose every call re-sends the whole history, earlier images included, with one compaction."""
    history: list = [{"role": "user", "content": "Solve the task."}]
    exchanges = []
    for index in range(calls):
        if index == compact_at:
            history = [{"role": "user", "content": "Summary of the work so far."}, history[-1]]
        history = history + [
            {"type": "function_call", "call_id": f"call_{index}", "name": "shell", "arguments": "{}"},
            _tool_output(index, _image(index // 2 % 4) if images and index % 2 == 0 else None),
        ]
        exchanges.append(_responses_exchange(f"c{index}", history, text=f"step {index}"))
    return exchanges


def _write(store: CaptureStore, rollout_id: str, exchanges: list[dict]) -> list[dict]:
    """Record each exchange; return what a reader must get back (the exchange as written, JSON-normalized)."""
    expected = []
    for exchange in exchanges:
        expected.append(orjson.loads(orjson.dumps(exchange)))
        store.record(rollout_id, exchange)
    return expected


def _stored_lines(store: CaptureStore, rollout_id: str) -> list[dict]:
    return [orjson.loads(line) for line in store.path_for(rollout_id).read_bytes().splitlines() if line.strip()]


def _names(fd: int, path: Path) -> bool:
    """Whether the open file descriptor ``fd`` is the file or directory at ``path`` (any POSIX system, no /proc)."""
    try:
        status = path.stat()
    except FileNotFoundError:
        return False
    opened = os.fstat(fd)
    return (opened.st_dev, opened.st_ino) == (status.st_dev, status.st_ino)


def test_delta_round_trip_with_images_and_compaction(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    expected = _write(store, "0-0", _session())

    assert store.read("0-0") == expected
    # Byte-identical once rebuilt: the key order of every exchange is kept.
    assert [orjson.dumps(exchange) for exchange in store.read("0-0")] == [orjson.dumps(item) for item in expected]
    lines = _stored_lines(store, "0-0")
    specs = [line[CAPTURE_FORMAT_KEY] for line in lines]
    assert all(spec["version"] == 2 for spec in specs)
    # The first call and the call after the compaction store their history in full; every other call extends the
    # previous one by the two items it added, and inherits the unchanged instructions and tools.
    assert [spec.get("base_model_call_id") for spec in specs] == [
        None,
        *[f"c{i}" for i in range(6)],
        None,
        *[f"c{i}" for i in range(7, 11)],
    ]
    assert all(len(line["request"]["input"]) == 2 for line, spec in zip(lines, specs) if "base_model_call_id" in spec)
    assert {tuple(spec.get("inherited_keys", ())) for spec in specs if "base_model_call_id" in spec} == {
        ("instructions", "tools")
    }
    # Four distinct screenshots, stored once each however often the history repeats them.
    assert len(list(store.blob_dir_for("0-0").iterdir())) == 4
    assert b"data:image" not in store.path_for("0-0").read_bytes()


def test_delta_is_a_fraction_of_the_full_format(tmp_path: Path) -> None:
    full, delta = CaptureStore(tmp_path / "full"), CaptureStore(tmp_path / "delta", capture_format="delta")
    exchanges = _session(calls=30, compact_at=None)
    _write(full, "0-0", exchanges)
    _write(delta, "0-0", exchanges)

    full_bytes = full.path_for("0-0").stat().st_size
    delta_bytes = delta.path_for("0-0").stat().st_size + sum(
        path.stat().st_size for path in delta.blob_dir_for("0-0").iterdir()
    )
    assert delta_bytes * 10 < full_bytes
    assert delta.read("0-0") == full.read("0-0")


def test_interleaved_conversations_each_extend_their_own_history(tmp_path: Path) -> None:
    """Calls of a subagent and a judge land between the policy's calls; each line extends its own conversation."""
    store = CaptureStore(tmp_path, capture_format="delta")
    policy: list = [{"role": "user", "content": "policy task"}]
    judge: list = [{"role": "system", "content": "judge rubric"}]
    exchanges = []
    for index in range(6):
        policy = policy + [_tool_output(index)]
        exchanges.append(_responses_exchange(f"p{index}", policy))
        if index % 2:
            judge = judge + [{"role": "user", "content": f"grade {index}"}]
            exchanges.append(_chat_exchange(f"j{index}", judge))
    expected = _write(store, "0-0", exchanges)

    assert store.read("0-0") == expected
    bases = {
        line["model_call_id"]: line[CAPTURE_FORMAT_KEY].get("base_model_call_id")
        for line in _stored_lines(store, "0-0")
    }
    assert bases == {
        "p0": None,
        "p1": "p0",
        "j1": None,
        "p2": "p1",
        "p3": "p2",
        "j3": "j1",
        "p4": "p3",
        "p5": "p4",
        "j5": "j3",
    }


def test_chat_dialect_round_trip(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    messages: list = [{"role": "system", "content": "s"}]
    exchanges = []
    for index in range(5):
        messages = messages + [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": _image(index)}}]},
            {"role": "assistant", "content": f"a{index}"},
        ]
        exchanges.append(_chat_exchange(f"c{index}", messages))
    expected = _write(store, "0-0", exchanges)

    assert store.read("0-0") == expected
    assert _stored_lines(store, "0-0")[3][CAPTURE_FORMAT_KEY]["history_key"] == "messages"


def test_a_changed_request_field_is_stored_not_inherited(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    exchanges = _session(calls=4, compact_at=None)
    for index, exchange in enumerate(exchanges):
        exchange["request"]["instructions"] = f"phase {index % 3} " * 60
        exchange["request"]["tools"] = [{"type": "function", "name": "shell", "description": f"v{index // 2} " * 40}]
    expected = _write(store, "0-0", exchanges)

    assert store.read("0-0") == expected


def test_a_chat_call_never_extends_a_responses_call(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    first = {"role": "user", "content": "Solve the task. " * 20}
    exchanges = [
        _responses_exchange("p0", [first, {"role": "assistant", "content": "a"}]),
        _chat_exchange("j0", [first, {"role": "user", "content": "grade"}]),
    ]
    expected = _write(store, "0-0", exchanges)

    assert store.read("0-0") == expected


def test_replacing_a_yielded_requests_history_does_not_change_later_calls(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    expected = _write(store, "0-0", _session(calls=4, compact_at=None))

    read = []
    for _, exchange in store.iter_available("0-0"):
        read.append(copy.deepcopy(exchange))
        exchange["request"]["input"] = []  # a consumer dropping what it no longer needs

    assert read == expected


def test_full_format_reads_never_swap_in_an_item_that_only_compares_equal(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path)
    earlier = [{"role": "user", "content": "hi", "n": 1, "ok": True}]
    later = [{"content": "hi", "role": "user", "n": 1.0, "ok": 1}]  # == earlier in Python, different JSON
    lines = [
        orjson.dumps({"model_call_id": call_id, "request": {"input": items}}) + b"\n"
        for call_id, items in (("a", earlier), ("b", later))
    ]
    store.path_for("0-0").write_bytes(b"".join(lines))

    assert [orjson.dumps(exchange) for exchange in store.read("0-0")] == [line.rstrip(b"\n") for line in lines]


@pytest.mark.parametrize("rollout_id", [".", ".."])
def test_a_rollout_id_cannot_name_the_capture_directory(tmp_path: Path, rollout_id: str) -> None:
    store = CaptureStore(tmp_path)
    with pytest.raises(ValueError, match="Invalid rollout id"):
        store.delete(rollout_id)


def test_a_rollout_forgotten_while_still_writing_is_logged_once(tmp_path: Path, monkeypatch, caplog) -> None:
    monkeypatch.setattr("nemo_gym.models.capture_format._RECENT_ROLLOUTS", 2)
    store = CaptureStore(tmp_path, capture_format="delta")
    exchanges = _session(calls=2, compact_at=None)
    expected = {}
    for rollout_id in ("0-0", "1-0", "2-0", "0-0", "1-0"):  # 0-0 and 1-0 are forgotten, then write again
        index = 0 if rollout_id not in expected else 1
        expected.setdefault(rollout_id, []).append(orjson.loads(orjson.dumps(exchanges[index])))
        store.record(rollout_id, exchanges[index])

    assert [record.getMessage() for record in caplog.records].count(caplog.records[0].getMessage()) == 1
    assert "forgot rollout 0-0" in caplog.records[0].getMessage()
    assert {rollout_id: store.read(rollout_id) for rollout_id in expected} == expected


def test_a_blob_read_that_fails_once_is_retried(tmp_path: Path, monkeypatch) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    expected = _write(store, "0-0", _session(calls=4, compact_at=None))
    real_read_bytes = Path.read_bytes
    failures = []

    def flaky_read_bytes(path: Path) -> bytes:
        if path.parent == store.blob_dir_for("0-0") and not failures:
            failures.append(path)
            raise OSError(5, "Input/output error")
        return real_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", flaky_read_bytes)

    assert store.read_available("0-0") == (list(enumerate(expected)), 0)
    assert len(failures) == 1


def test_an_unknown_capture_format_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="zstd"):
        CaptureStore(tmp_path, capture_format="zstd")


@pytest.mark.parametrize(
    "request_fields",
    [
        {"request": {"model": "m", "input": "a plain string prompt"}},
        {"request": {"model": "m", "input": []}},
        {"request": None, "request_raw": "not json"},
        {"request": {"model": "m"}},
    ],
    ids=["string input", "empty history", "raw request", "no history"],
)
def test_requests_without_a_history_list_are_stored_as_they_are(tmp_path: Path, request_fields: dict) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    exchanges = [{"model_call_id": f"c{index}", "status_code": 200, **request_fields} for index in range(3)]
    expected = _write(store, "0-0", exchanges)

    assert store.read("0-0") == expected
    assert all("base_model_call_id" not in line[CAPTURE_FORMAT_KEY] for line in _stored_lines(store, "0-0"))


def test_short_and_lookalike_strings_stay_inline(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    small = "data:image/png;base64," + "A" * 16
    sse = "data: " + "y" * BLOB_MIN_CHARS
    exchange = _responses_exchange("c0", [{"role": "user", "content": [small, sse, '"capture_format": 2']}])
    expected = _write(store, "0-0", [exchange])

    assert store.read("0-0") == expected
    assert not store.blob_dir_for("0-0").exists()


def test_full_and_delta_lines_mix_in_one_file(tmp_path: Path) -> None:
    """A full-format writer (another model server, an older Gym) and a delta writer can share a rollout's file."""
    full, delta = CaptureStore(tmp_path), CaptureStore(tmp_path, capture_format="delta")
    exchanges = _session(calls=8, compact_at=None)
    expected = []
    for index, exchange in enumerate(exchanges):
        expected += _write(full if index in (0, 3) else delta, "0-0", [exchange])

    assert full.read("0-0") == expected
    lines = _stored_lines(full, "0-0")
    assert [CAPTURE_FORMAT_KEY in line for line in lines] == [False, True, True, False, True, True, True, True]


def test_two_writers_of_one_file_only_extend_lines_they_wrote(tmp_path: Path) -> None:
    """Writers in different processes share no state; each names only bases it wrote and checked under the lock."""
    first, second = (CaptureStore(tmp_path, capture_format="delta") for _ in range(2))
    exchanges = _session(calls=8, compact_at=None)
    expected = []
    for index, exchange in enumerate(exchanges):
        expected += _write(first if index % 2 == 0 else second, "0-0", [exchange])

    assert first.read("0-0") == expected
    bases = [line[CAPTURE_FORMAT_KEY].get("base_model_call_id") for line in _stored_lines(first, "0-0")]
    assert bases == [None, None, "c0", "c1", "c2", "c3", "c4", "c5"]


def test_a_recreated_capture_never_extends_a_line_of_the_deleted_one(tmp_path: Path) -> None:
    """A retry deletes the rollout's capture before dispatch; the writer must notice its remembered base is gone."""
    store = CaptureStore(tmp_path, capture_format="delta")
    exchanges = _session(calls=4, compact_at=None)
    _write(store, "0-0", exchanges[:3])
    CaptureStore(tmp_path).delete("0-0")
    assert not store.blob_dir_for("0-0").exists()

    expected = _write(store, "0-0", exchanges[3:])

    assert store.read("0-0") == expected
    assert "base_model_call_id" not in _stored_lines(store, "0-0")[0][CAPTURE_FORMAT_KEY]


def test_concurrent_threads_write_readable_lines(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    exchanges = _session(calls=16, compact_at=None)
    threads = [threading.Thread(target=store.record, args=("0-0", exchange)) for exchange in exchanges]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    expected = {exchange["model_call_id"]: orjson.loads(orjson.dumps(exchange)) for exchange in exchanges}
    read = store.read("0-0")
    assert {exchange["model_call_id"]: exchange for exchange in read} == expected


def test_a_crash_between_blob_and_line_leaves_a_readable_capture(tmp_path: Path, monkeypatch) -> None:
    """Blobs are durable before their line; a write that dies in between leaves only an unreferenced blob."""
    store = CaptureStore(tmp_path, capture_format="delta")
    exchanges = _session(calls=4, compact_at=None)
    expected = _write(store, "0-0", exchanges[:2])

    real_fsync = os.fsync

    def fail_on_line_fsync(fd: int) -> None:
        # Blob file, blob directory, then the line: fail the line's fsync, after its blob is durable.
        if _names(fd, store.path_for("0-0")):
            raise OSError("killed")
        real_fsync(fd)

    monkeypatch.setattr("nemo_gym.models.model_call_capture.os.fsync", fail_on_line_fsync)
    with pytest.raises(OSError, match="killed"):
        store.record("0-0", exchanges[2])
    monkeypatch.undo()
    # The killed write's line may or may not have reached the file; drop it, as a torn tail would be.
    path = store.path_for("0-0")
    path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:2]))

    expected += _write(store, "0-0", exchanges[3:])
    assert store.read("0-0") == expected
    assert len(list(store.blob_dir_for("0-0").iterdir())) == 2  # the dead write's blob is kept, harmlessly


def test_a_line_that_reached_the_file_before_a_crash_finds_its_blobs(tmp_path: Path, monkeypatch) -> None:
    """A line whose fsync never returned may still be in the file; the blobs it names are already there."""
    store = CaptureStore(tmp_path, capture_format="delta")
    exchanges = _session(calls=3, compact_at=None)
    _write(store, "0-0", exchanges[:2])
    real_fsync = os.fsync

    def fail_on_line_fsync(fd: int) -> None:
        if _names(fd, store.path_for("0-0")):
            raise OSError("killed")
        real_fsync(fd)

    monkeypatch.setattr("nemo_gym.models.model_call_capture.os.fsync", fail_on_line_fsync)
    with pytest.raises(OSError, match="killed"):
        store.record("0-0", exchanges[2])
    monkeypatch.undo()

    assert store.read_available("0-0")[1] == 0


def test_a_line_whose_write_failed_is_never_a_base(tmp_path: Path, monkeypatch) -> None:
    """A full disk tears a line after its head landed: the writer must not extend it, or the next line is lost."""
    store = CaptureStore(tmp_path, capture_format="delta")
    exchanges = _session(calls=4, compact_at=None)
    expected = _write(store, "0-0", exchanges[:2])
    path = store.path_for("0-0")
    start = path.stat().st_size
    real_fsync = os.fsync

    def torn_line(fd: int) -> None:
        if _names(fd, path):
            os.ftruncate(fd, start + (os.fstat(fd).st_size - start) // 2)
            raise OSError(28, "No space left on device")
        real_fsync(fd)

    monkeypatch.setattr("nemo_gym.models.model_call_capture.os.fsync", torn_line)
    with pytest.raises(OSError):
        store.record("0-0", exchanges[2])
    monkeypatch.undo()
    expected += _write(store, "0-0", exchanges[3:])

    read, invalid = store.read_available("0-0")
    assert invalid == 1  # only the torn line
    assert [exchange for _, exchange in read] == expected


@pytest.mark.parametrize("capture_format", ["full", "delta"])
def test_a_partial_line_left_by_a_killed_writer_costs_only_itself(tmp_path: Path, capture_format: str) -> None:
    """Another process sharing the file dies mid-append. The next line must not be glued to its partial line:
    glued, that line is unreadable, and in the delta format so is every later line that extends it."""
    store = CaptureStore(tmp_path, capture_format=capture_format)
    exchanges = _session(calls=6, compact_at=None)
    expected = _write(store, "0-0", exchanges[:2])
    with store.path_for("0-0").open("ab") as handle:
        handle.write(b'{"model_call_id": "killed", "request": {"input": [')

    expected += _write(store, "0-0", exchanges[2:])

    read = list(store.iter_available("0-0"))
    assert [index for index, exchange in read if exchange is None] == [2]
    assert [exchange for _, exchange in read if exchange is not None] == expected
    if capture_format == "delta":
        # The writer still extends its own lines across the damaged one.
        lines = store.path_for("0-0").read_bytes().splitlines()
        del lines[2]
        bases = [orjson.loads(line)[CAPTURE_FORMAT_KEY].get("base_model_call_id") for line in lines]
        assert bases == [None, "c0", "c1", "c2", "c3", "c4"]


def test_unresolvable_lines_are_reported_without_hiding_the_rest(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    expected = _write(store, "0-0", _session(calls=5, compact_at=None))
    path = store.path_for("0-0")
    lines = path.read_bytes().splitlines(keepends=True)
    # Damage the second line: lines extending it can no longer be rebuilt, but their metadata still reads.
    lines[1] = b'{"broken":\n'
    path.write_bytes(b"".join(lines))

    exchanges, invalid = store.read_available("0-0")
    assert [index for index, _ in exchanges] == [0] and invalid == 4
    metadata = list(store.iter_available("0-0", payloads=False))
    assert [index for index, exchange in metadata if exchange is not None] == [0, 2, 3, 4]
    assert metadata[2][1]["response"] == expected[2]["response"]


def test_a_missing_blob_makes_only_its_line_unreadable(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    _write(store, "0-0", _session(calls=4, compact_at=None))
    for blob in store.blob_dir_for("0-0").iterdir():
        blob.unlink()

    exchanges, invalid = store.read_available("0-0")
    assert exchanges == [] and invalid == 4
    # Metadata never needed the screenshots.
    assert all(exchange is not None for _, exchange in store.iter_available("0-0", payloads=False))


def test_a_blob_reference_cannot_leave_the_blob_directory(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path)
    (tmp_path / "secret").write_text("x")
    # The directory exists, so only the digest check stops `../../secret` from resolving.
    store.blob_dir_for("0-0").mkdir(parents=True)
    line = {
        "model_call_id": "c0",
        "request": {"input": [{"image_url": None}]},
        CAPTURE_FORMAT_KEY: {"version": 2, "blobs": [[["request", "input", 0, "image_url"], "../../secret"]]},
    }
    store.path_for("0-0").write_bytes(orjson.dumps(line) + b"\n")

    assert store.read_available("0-0") == ([], 1)


def test_a_metadata_view_drops_the_history_but_keeps_the_answer(tmp_path: Path) -> None:
    for capture_format in ("full", "delta"):
        store = CaptureStore(tmp_path / capture_format, capture_format=capture_format)
        expected = _write(store, "0-0", _session(calls=4, compact_at=None))

        for (index, exchange), original in zip(store.iter_available("0-0", payloads=False), expected, strict=True):
            assert exchange["response"] == original["response"]
            assert exchange["response_raw"] == original["response_raw"]
            assert exchange["request"] == {"model": "policy", "stream": True} or index == 0
            assert "input" not in exchange["request"]


def test_copy_full_writes_a_self_contained_full_format_file(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "captures", capture_format="delta")
    expected = _write(store, "0-0", _session(calls=5))
    destination = tmp_path / "copy.capture.jsonl"

    store.copy_full("0-0", destination)

    assert [orjson.loads(line) for line in destination.read_bytes().splitlines()] == expected


def test_reading_shares_history_items_so_memory_follows_unique_content(tmp_path: Path) -> None:
    """Reading N calls of a growing history costs about the history once, not N copies of it."""
    full, delta = CaptureStore(tmp_path / "full"), CaptureStore(tmp_path / "delta", capture_format="delta")
    history: list = [{"role": "user", "content": "task"}]
    for index in range(80):
        history = history + [{"type": "function_call_output", "call_id": f"c{index}", "output": "z" * 4000}]
        exchange = {"model_call_id": f"c{index}", "request": {"model": "m", "input": list(history)}}
        full.record("0-0", exchange)
        delta.record("0-0", exchange)

    def peak(read) -> int:
        gc.collect()
        tracemalloc.start()
        try:
            result = read()
            return tracemalloc.get_traced_memory()[1], result
        finally:
            tracemalloc.stop()

    unshared_peak, unshared = peak(
        lambda: [orjson.loads(line) for line in full.path_for("0-0").read_bytes().splitlines()]
    )
    delta_peak, from_delta = peak(lambda: delta.read("0-0"))
    full_peak, from_full = peak(lambda: full.read("0-0"))

    assert from_delta == unshared == from_full
    assert from_delta[10]["request"]["input"][3] is from_delta[50]["request"]["input"][3]
    assert from_full[10]["request"]["input"][3] is from_full[50]["request"]["input"][3]
    # The unshared parse holds ~80 x 40 x 4 kB = 13 MB; the shared reads hold the 320 kB history once.
    assert delta_peak * 8 < unshared_peak
    assert full_peak * 4 < unshared_peak


def test_delete_removes_the_capture_its_markers_and_its_blobs(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    _write(store, "0-0", _session(calls=3, compact_at=None))
    _write(store, "0-1", _session(calls=3, compact_at=None))
    store.mark_incomplete("0-0")
    store.mark_pending("0-0", "call")

    store.delete("0-0")

    assert not store.path_for("0-0").exists() and not store.is_incomplete("0-0") and not store.has_pending("0-0")
    assert not store.blob_dir_for("0-0").exists()
    assert store.blob_dir_for("0-1").is_dir() and len(store.read("0-1")) == 3


def _two_image_calls() -> list[dict]:
    """Two calls whose second line names a blob of its own, read only when that line is decoded."""
    first = [{"role": "user", "content": "task"}, _tool_output(0, _image(0))]
    return [_responses_exchange("c0", first), _responses_exchange("c1", first + [_tool_output(1, _image(1))])]


def test_cleanup_before_a_retry_keeps_the_blobs_a_reader_still_needs(tmp_path: Path) -> None:
    """The cleanup before a rollout is dispatched again deletes its capture; a reader that holds it reads the rest of
    its lines from the open file, and the delta lines among them still find their blobs."""
    store = CaptureStore(tmp_path, capture_format="delta")
    expected = _write(store, "0-0", _two_image_calls())
    reader = store.iter_available("0-0")
    read = [next(reader)]

    started = time.monotonic()
    store.delete("0-0")
    waited = time.monotonic() - started
    read += list(reader)

    assert [exchange for _, exchange in read] == expected
    assert waited < 1  # nothing waits for the reader
    assert not store.path_for("0-0").exists() and store.blob_dir_for("0-0").is_dir()
    # The retry's capture reuses the kept blobs.
    retried = _write(store, "0-0", _two_image_calls())
    assert store.read("0-0") == retried


def test_a_reader_keeps_its_blobs_through_retries_and_the_cleanup_after_a_merge(tmp_path: Path) -> None:
    """A reader of a capture deleted for a retry still needs its blobs, which the retry's capture shares: neither the
    cleanup after the retry's merge nor a further deletion may remove them while the reader reads."""
    store = CaptureStore(tmp_path, capture_format="delta")
    expected = _write(store, "0-0", _two_image_calls())
    reader = store.iter_available("0-0")
    read = [next(reader)]

    store.delete("0-0")
    _write(store, "0-0", _two_image_calls())
    retried = store.capture_identity("0-0")
    started = time.monotonic()
    assert store.delete_capture_if_unchanged("0-0", retried, lock_wait_s=0.2) is False
    assert time.monotonic() - started < 1
    assert store.path_for("0-0").exists() and store.blob_dir_for("0-0").is_dir()
    store.delete("0-0")
    assert not store.path_for("0-0").exists() and store.blob_dir_for("0-0").is_dir()
    read += list(reader)

    assert [exchange for _, exchange in read] == expected
    # Once the reader is done, the cleanup after a merge removes the blobs with the capture.
    _write(store, "0-0", _two_image_calls())
    assert store.delete_capture_if_unchanged("0-0", store.capture_identity("0-0"), lock_wait_s=1) is True
    assert not store.blob_dir_for("0-0").exists()


def test_a_reader_that_waited_on_a_removed_blob_directory_holds_the_one_that_replaced_it(
    tmp_path: Path, monkeypatch
) -> None:
    """A reader can open the blob directory just before a deletion removes it and a retry writes a new one; its lock
    on the removed directory would not hold back the cleanup of the new capture it then reads."""
    store = CaptureStore(tmp_path, capture_format="delta")
    _write(store, "0-0", _two_image_calls())
    expected: list[dict] = []
    real_flock = fcntl.flock

    def flock_after_a_retry(descriptor: int, operation: int) -> None:
        if operation == fcntl.LOCK_SH and not expected and stat.S_ISDIR(os.fstat(descriptor).st_mode):
            store.delete("0-0")
            expected.extend(_write(store, "0-0", _two_image_calls()))
        real_flock(descriptor, operation)

    monkeypatch.setattr("nemo_gym.models.model_call_capture.fcntl.flock", flock_after_a_retry)
    reader = store.iter_available("0-0")
    read = [next(reader)]

    assert store.delete_capture_if_unchanged("0-0", store.capture_identity("0-0"), lock_wait_s=0.2) is False
    read += list(reader)
    assert expected and [exchange for _, exchange in read] == expected


def test_an_export_is_owner_only_while_written_and_keeps_the_permissions_it_replaces(
    tmp_path: Path, monkeypatch
) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    _write(store, "0-0", _two_image_calls())
    previous_umask = os.umask(0o022)
    try:
        created = tmp_path / "created.capture.jsonl"
        store.copy_full("0-0", created)
        assert stat.S_IMODE(created.stat().st_mode) == 0o644  # what a plain open gives a new file

        replaced = tmp_path / "replaced.capture.jsonl"
        replaced.write_bytes(b"an earlier export\n")
        replaced.chmod(0o600)
        real_decode = CaptureReader.decode
        modes: list[int] = []

        def decode_and_look(self, line):
            modes.extend(stat.S_IMODE(path.stat().st_mode) for path in tmp_path.glob(".replaced.*.tmp"))
            return real_decode(self, line)

        monkeypatch.setattr("nemo_gym.models.model_call_capture.CaptureReader.decode", decode_and_look)
        store.copy_full("0-0", replaced)
    finally:
        os.umask(previous_umask)

    assert modes and set(modes) == {0o600}
    assert stat.S_IMODE(replaced.stat().st_mode) == 0o600
    assert replaced.read_bytes() == created.read_bytes()


def test_an_export_to_the_capture_itself_is_refused_and_leaves_it_intact(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    _write(store, "0-0", _two_image_calls())
    capture = store.path_for("0-0")
    before = capture.read_bytes()
    alias = tmp_path / "alias.capture.jsonl"
    os.link(capture, alias)

    for destination in (capture, alias):
        with pytest.raises(ValueError, match="is the capture"):
            store.copy_full("0-0", destination)

    assert capture.read_bytes() == before


def test_an_export_that_fails_leaves_an_earlier_export_as_it_was(tmp_path: Path, monkeypatch) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    _write(store, "0-0", _two_image_calls())
    destination = tmp_path / "export.capture.jsonl"
    destination.write_bytes(b"an earlier export\n")

    with pytest.raises(FileNotFoundError):
        store.copy_full("missing", destination)
    monkeypatch.setattr(
        "nemo_gym.models.model_call_capture.CaptureReader.decode",
        lambda self, line: (_ for _ in ()).throw(RuntimeError("disk gone")),
    )
    with pytest.raises(RuntimeError, match="disk gone"):
        store.copy_full("0-0", destination)

    assert destination.read_bytes() == b"an earlier export\n"
    assert sorted(path.name for path in tmp_path.iterdir() if path.name.startswith(".")) == []


def test_a_metadata_read_skips_the_blobs_of_request_fields_it_drops(tmp_path: Path) -> None:
    """A metadata view drops the tool schema anyway, so a missing blob inside it must not cost the line."""
    store = CaptureStore(tmp_path, capture_format="delta")
    tool = {"type": "function", "function": {"name": "see", "parameters": {"properties": {"image": {"default": ""}}}}}
    tool["function"]["parameters"]["properties"]["image"]["default"] = _image(5)
    exchange = {**_chat_exchange("c0", [{"role": "user", "content": "look"}]), "request": {}}
    exchange["request"] = {"model": "policy", "messages": [{"role": "user", "content": "look"}], "tools": [tool]}
    _write(store, "0-0", [exchange])
    for blob in store.blob_dir_for("0-0").iterdir():
        blob.unlink()

    [(index, view)] = list(store.iter_available("0-0", payloads=False))

    assert index == 0 and view is not None
    assert view["response"] == exchange["response"]
    assert "tools" not in view["request"] and view["request"]["model"] == "policy"
    assert store.read_available("0-0") == ([], 1)  # the full read still needs the blob


def test_cleanup_after_a_merge_waits_for_a_reader_still_reading_the_capture(tmp_path: Path) -> None:
    """An open capture file keeps its lines readable after an unlink, but not the blobs a later delta line names."""
    store = CaptureStore(tmp_path, capture_format="delta")
    expected = _write(store, "0-0", _two_image_calls())
    snapshot = store.capture_identity("0-0")
    reader = store.iter_available("0-0")
    read = [next(reader)]
    deleted: list[bool] = []
    cleanup = threading.Thread(
        target=lambda: deleted.append(store.delete_capture_if_unchanged("0-0", snapshot, lock_wait_s=10))
    )
    cleanup.start()
    cleanup.join(timeout=0.3)
    assert cleanup.is_alive()  # waiting on the reader's lock, the blobs still there

    read += list(reader)
    cleanup.join(timeout=10)

    assert [exchange for _, exchange in read] == expected
    assert deleted == [True]
    assert not store.path_for("0-0").exists() and not store.blob_dir_for("0-0").exists()


def _run_before_the_readers_lock(monkeypatch, store: CaptureStore, rollout_id: str, action) -> list:
    """Run ``action`` once, right after a reader opens the capture and before it takes its shared lock."""
    real_open = Path.open
    ran: list = []

    def open_then_act(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        if self == store.path_for(rollout_id) and args[:1] == ("rb",) and not ran:
            ran.append(None)
            ran[0] = action()
        return handle

    monkeypatch.setattr(Path, "open", open_then_act)
    return ran


def test_a_reader_that_opened_the_capture_before_cleanup_reads_it_as_missing(tmp_path: Path, monkeypatch) -> None:
    """Cleanup can take the capture's lock between a reader's open and its lock; the reader must then read the
    capture as deleted. Without blobs nothing holds cleanup back (a reader with blobs holds them first)."""
    store = CaptureStore(tmp_path, capture_format="delta")
    _write(store, "0-0", _session(calls=2, compact_at=None, images=False))
    snapshot = store.capture_identity("0-0")
    cleanup = lambda: store.delete_capture_if_unchanged("0-0", snapshot, lock_wait_s=1)  # noqa: E731
    ran = _run_before_the_readers_lock(monkeypatch, store, "0-0", cleanup)

    assert store.read_available("0-0") == ([], 0)
    assert ran == [True]


def test_an_export_that_opened_the_capture_before_cleanup_fails_and_leaves_no_file(
    tmp_path: Path, monkeypatch
) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    _write(store, "0-0", _session(calls=2, compact_at=None, images=False))
    snapshot = store.capture_identity("0-0")
    cleanup = lambda: store.delete_capture_if_unchanged("0-0", snapshot, lock_wait_s=1)  # noqa: E731
    ran = _run_before_the_readers_lock(monkeypatch, store, "0-0", cleanup)
    destination = tmp_path / "export.capture.jsonl"

    with pytest.raises(FileNotFoundError):
        store.copy_full("0-0", destination)
    assert ran == [True] and not destination.exists()


def test_a_reader_that_opened_a_capture_replaced_before_its_lock_reads_the_new_one(
    tmp_path: Path, monkeypatch
) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    first, second = _two_image_calls()
    _write(store, "0-0", [first])

    def replace() -> None:
        store.delete("0-0")
        store.record("0-0", second)

    _run_before_the_readers_lock(monkeypatch, store, "0-0", replace)

    assert store.read("0-0") == [orjson.loads(orjson.dumps(second))]


@pytest.mark.parametrize("capture_format", ["full", "delta"])
def test_cleanup_after_a_merge_does_not_wait_for_readers_of_a_capture_without_blobs(
    tmp_path: Path, capture_format: str
) -> None:
    """Only blobs need readers gone: a reader's open file keeps every line it needs, so cleanup neither waits nor
    holds the claims lock (and with it new calls) behind the reader, as before the delta format."""
    store = CaptureStore(tmp_path, capture_format=capture_format)
    expected = _write(store, "0-0", _session(calls=4, compact_at=None, images=False))
    assert not store.blob_dir_for("0-0").exists()
    snapshot = store.capture_identity("0-0")
    reader = store.iter_available("0-0")
    read = [next(reader)]

    started = time.monotonic()
    deleted = store.delete_capture_if_unchanged("0-0", snapshot, lock_wait_s=5)
    waited = time.monotonic() - started
    read += list(reader)

    assert deleted is True and waited < 1
    assert not store.path_for("0-0").exists()
    assert [exchange for _, exchange in read] == expected


def test_cleanup_after_a_merge_keeps_the_capture_when_a_reader_holds_it_too_long(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    _write(store, "0-0", _two_image_calls())
    snapshot = store.capture_identity("0-0")
    reader = store.iter_available("0-0")
    next(reader)

    assert store.delete_capture_if_unchanged("0-0", snapshot, lock_wait_s=0.05) is False
    assert store.path_for("0-0").exists() and store.blob_dir_for("0-0").is_dir()
    reader.close()


def test_a_blob_left_by_a_failed_directory_fsync_is_made_durable_before_a_line_names_it(
    tmp_path: Path, monkeypatch
) -> None:
    """The blob's rename landed but its directory fsync failed; a later writer finds the file and must not trust it."""
    exchange = _responses_exchange("c0", [{"role": "user", "content": "task"}, _tool_output(0, _image(0))])
    blob_dir = CaptureStore(tmp_path).blob_dir_for("0-0")
    capture = CaptureStore(tmp_path).path_for("0-0")
    real_fsync = os.fsync
    synced: list[Path | None] = []

    def fsync(fd: int, *, fail_blob_dir: bool) -> None:
        path = next((known for known in (blob_dir, capture) if _names(fd, known)), None)
        if fail_blob_dir and path == blob_dir:
            raise OSError(5, "Input/output error")
        synced.append(path)
        real_fsync(fd)

    monkeypatch.setattr("nemo_gym.models.capture_format.os.fsync", lambda fd: fsync(fd, fail_blob_dir=True))
    with pytest.raises(OSError):
        CaptureStore(tmp_path, capture_format="delta").record("0-0", exchange)
    assert len(list(blob_dir.iterdir())) == 1  # the renamed blob stays
    assert not capture.exists() or capture.read_bytes() == b""

    # A fresh writer whose barrier fails again appends nothing.
    with pytest.raises(OSError):
        CaptureStore(tmp_path, capture_format="delta").record("0-0", exchange)
    assert not capture.exists() or capture.read_bytes() == b""

    monkeypatch.setattr("nemo_gym.models.capture_format.os.fsync", lambda fd: fsync(fd, fail_blob_dir=False))
    synced.clear()
    store = CaptureStore(tmp_path, capture_format="delta")
    expected = _write(store, "0-0", [exchange])

    assert blob_dir in synced and synced.index(blob_dir) < synced.index(capture)
    assert store.read("0-0") == expected


def test_a_recreated_blob_directory_is_made_durable_in_its_parents(tmp_path: Path, monkeypatch) -> None:
    """A retry deletes the rollout's capture and blobs; the same writer must fsync the recreated directory's entries in
    its parents before a line names its blobs, not trust the fsyncs it made for the deleted one."""
    store = CaptureStore(tmp_path, capture_format="delta")
    first = _two_image_calls()[:1]
    _write(store, "0-0", first)
    store.delete("0-0")
    blob_dir, capture = store.blob_dir_for("0-0"), store.path_for("0-0")
    real_fsync = os.fsync
    synced: list[Path | None] = []

    def fsync(fd: int) -> None:
        synced.append(
            next((known for known in (tmp_path, blob_dir.parent, blob_dir, capture) if _names(fd, known)), None)
        )
        real_fsync(fd)

    monkeypatch.setattr("nemo_gym.models.capture_format.os.fsync", fsync)
    expected = _write(store, "0-0", first)

    assert {tmp_path, blob_dir.parent, blob_dir} <= set(synced[: synced.index(capture)])
    assert store.read("0-0") == expected


@pytest.mark.parametrize("payloads", [True, False])
@pytest.mark.parametrize(
    "spec",
    [{"version": 2, "blobs": 42}, {"version": 2, "blobs": [[["request", [], 0], "0" * 64]]}],
    ids=["blobs not a list", "path step not a key or index"],
)
def test_malformed_format_metadata_makes_only_its_line_unreadable(tmp_path: Path, spec: dict, payloads: bool) -> None:
    store = CaptureStore(tmp_path)
    damaged = {"model_call_id": "bad", "request": {"input": [{"image_url": None}]}, CAPTURE_FORMAT_KEY: spec}
    intact = {"model_call_id": "ok", "status_code": 200, "request": {"model": "m", "input": []}}
    store.path_for("0-0").write_bytes(orjson.dumps(damaged) + b"\n" + orjson.dumps(intact) + b"\n")

    read = list(store.iter_available("0-0", payloads=payloads))

    assert [index for index, exchange in read if exchange is None] == [0]
    assert read[1][1]["model_call_id"] == "ok"
    if payloads:
        with pytest.raises(ValueError):
            store.read("0-0")


def test_a_blob_whose_content_does_not_match_its_name_is_refused(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, capture_format="delta")
    expected = _write(store, "0-0", _two_image_calls())
    damaged = next(blob for blob in store.blob_dir_for("0-0").iterdir() if blob.read_text() == _image(1))
    damaged.write_text(_image(7))  # valid UTF-8, another image

    read, invalid = store.read_available("0-0")

    assert invalid == 1 and read == [(0, expected[0])]


def test_full_format_reads_keep_the_sign_of_zero(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path)
    lines = [
        orjson.dumps({"model_call_id": call_id, "request": {"input": [{"role": "user", "x": zero}]}}) + b"\n"
        for call_id, zero in (("a", 0.0), ("b", -0.0))
    ]
    store.path_for("0-0").write_bytes(b"".join(lines))

    assert [orjson.dumps(exchange) for exchange in store.read("0-0")] == [line.rstrip(b"\n") for line in lines]


def test_the_capture_format_is_read_from_the_global_config(tmp_path: Path) -> None:
    config = ModelCallCaptureConfig.model_validate(
        {"observability_enabled": True, "model_call_capture_dir": str(tmp_path), "model_call_capture_format": "delta"}
    )
    store = make_capture_store(config)
    assert store is not None
    store.record("0-0", _responses_exchange("c0", [{"role": "user", "content": "hi"}]))
    assert CAPTURE_FORMAT_KEY in _stored_lines(store, "0-0")[0]

    assert ModelCallCaptureConfig.model_validate({}).model_call_capture_format == "full"
    with pytest.raises(ValueError):
        ModelCallCaptureConfig.model_validate({"model_call_capture_format": "zstd"})
