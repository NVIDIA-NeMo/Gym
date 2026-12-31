# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Images through the in-sandbox runner: the pixels each model call carries, and what the trajectory keeps.

The stub model server records every request, so each test checks the exact image parts the model was sent (decoded,
compared pixel for pixel with the file or the row's image) and that the trajectory holds the same data URL, in the
order the model got it.
"""

import asyncio
import base64
import errno
import io
import json
import os
import struct
import threading
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import stirrup.core.agent as stirrup_agent
from PIL import Image
from stirrup.core.models import ImageContentBlock

from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymResponse
from nemo_gym.trajectory import AtifExportError, AtifImageFiles, transcript_to_atif
from responses_api_agents.stirrup_agent import sandbox_runner
from responses_api_agents.stirrup_agent.app import _observations
from responses_api_agents.stirrup_agent.nemo_agent import NeMoAgent
from responses_api_agents.stirrup_agent.sandbox_runner import Observer, run
from responses_api_agents.stirrup_agent.tests.fakes import _call, _ModelServer


@pytest.fixture(autouse=True)
def restore_run_tool(monkeypatch):
    """The runner replaces ``run_tool`` on Stirrup's agent classes for its process; undo that after each test."""
    for cls in (stirrup_agent.Agent, NeMoAgent):
        monkeypatch.setattr(cls, "run_tool", cls.run_tool)


def _png(color: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> bytes:
    image = Image.new("RGB", size, color)
    # A second color in one corner, so a transposed or mirrored image does not compare equal.
    image.paste((255 - color[0], 255 - color[1], 255 - color[2]), (0, 0, size[0] // 4, size[1] // 4))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _data_url(data: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def _pixels(data: bytes) -> tuple[tuple[int, int], bytes]:
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
        return rgb.size, rgb.tobytes()


def _decoded(url: str) -> bytes:
    assert url.startswith("data:image/png;base64,"), url[:40]
    return base64.b64decode(url.split(",", 1)[1])


def _sent_images(request: dict) -> list[tuple[int, str, str]]:
    """(message index, role, data URL) of every image part in one chat request, in order."""
    return [
        (index, message["role"], part["image_url"]["url"])
        for index, message in enumerate(request["messages"])
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    ]


def _kept_images(items: list[dict]) -> list[str]:
    """The data URL of every input_image part in trajectory items, in order."""
    urls = []
    for item in items:
        content = item.get("output") if item.get("type") == "function_call_output" else item.get("content")
        if isinstance(content, list):
            urls += [part["image_url"] for part in content if part.get("type") == "input_image"]
    return urls


def _payload(
    model_url: str,
    workdir: Path,
    content,
    *,
    view_image: bool = True,
    code_exec: bool = True,
    view_image_roots: tuple[str, ...] = (),
) -> dict:
    return {
        "input": [{"role": "user", "content": content}],
        "instructions": None,
        "tools": [],
        "finish_tool_names": None,
        "code_exec": code_exec,
        "view_image": view_image,
        "view_image_roots": list(view_image_roots),
        "tool_access": None,
        "workdir": str(workdir),
        "max_turns": 10,
        "min_compaction_summary_words": 1,
        "client": {"model": "policy", "base_url": model_url, "max_tokens": 32768, "temperature": 0.0},
    }


def _run(
    tmp_path: Path,
    content,
    answers: list,
    *,
    view_image: bool = True,
    code_exec: bool = True,
    view_image_roots: tuple[str, ...] = (),
) -> tuple[dict, _ModelServer]:
    workdir = tmp_path / "root"
    workdir.mkdir(exist_ok=True)
    model = _ModelServer(answers)
    try:
        payload = _payload(
            model.base_url,
            workdir,
            content,
            view_image=view_image,
            code_exec=code_exec,
            view_image_roots=view_image_roots,
        )
        output = asyncio.run(run(payload, tmp_path, Observer()))
    finally:
        model.close()
    return output, model


FINISH = _call("finish", json.dumps({"reason": "done", "paths": []}))


def _view(path: str) -> dict:
    return _call("view_image", json.dumps({"path": path}))


def _description(model: _ModelServer) -> str:
    """The view_image tool's description, as the first model request carries it."""
    tools = {tool["function"]["name"]: tool["function"] for tool in model.requests[0]["tools"]}
    return tools["view_image"]["description"]


def _place(tmp_path: Path, where: str, name: str) -> tuple[Path, str, tuple[str, ...]]:
    """Where a test's file goes, in the working directory or in a directory ``view_image_roots`` adds: the file's
    location, the path the model names it by, and the ``view_image_roots`` the run needs."""
    if where == "working-directory":
        (tmp_path / "root").mkdir(exist_ok=True)
        return tmp_path / "root" / name, name, ()
    (tmp_path / "tmp").mkdir(exist_ok=True)
    return tmp_path / "tmp" / name, str(tmp_path / "tmp" / name), (str(tmp_path / "tmp"),)


def _two_calls(*paths: str) -> dict:
    calls = [
        {
            "id": f"call-{i}",
            "type": "function",
            "function": {"name": "view_image", "arguments": json.dumps({"path": p})},
        }
        for i, p in enumerate(paths)
    ]
    return {"role": "assistant", "content": None, "tool_calls": calls}


def test_an_initial_image_reaches_the_first_model_call_and_the_trajectory(tmp_path):
    red = _png((200, 30, 30))
    content = [
        {"type": "input_image", "image_url": _data_url(red)},
        {"type": "input_text", "text": "What color is it?"},
    ]

    output, model = _run(tmp_path, content, [FINISH])

    [(index, role, url)] = _sent_images(model.requests[0])
    assert role == "user"
    assert _pixels(_decoded(url)) == _pixels(red)
    assert _kept_images(output["input_items"]) == [url]
    [user] = [item for item in output["input_items"] if item["role"] == "user"]
    assert [part["type"] for part in user["content"]] == ["input_image", "input_text"]


def test_an_image_viewed_after_a_tool_call_reaches_the_next_model_call_and_the_trajectory(tmp_path):
    (tmp_path / "root").mkdir()
    receipt = _png((30, 120, 200))
    (tmp_path / "root" / "receipt.png").write_bytes(receipt)

    output, model = _run(
        tmp_path, "Check the receipt.", [_call("view_image", json.dumps({"path": "receipt.png"})), FINISH]
    )

    assert "view_image" in [tool["function"]["name"] for tool in model.requests[0]["tools"]]
    assert _sent_images(model.requests[0]) == []
    [(index, role, url)] = _sent_images(model.requests[1])
    messages = model.requests[1]["messages"]
    # The tool's text answer first, then the image in a user message, as Stirrup's text_only_tool_responses sends it.
    assert role == "user" and messages[index - 1]["role"] == "tool"
    assert messages[index - 1]["tool_call_id"] == "call-view_image"
    assert _pixels(_decoded(url)) == _pixels(receipt)

    kinds = [(item["type"], item.get("role") or item.get("name")) for item in output["output_items"]]
    assert kinds[:3] == [("function_call", "view_image"), ("function_call_output", None), ("message", "user")]
    assert _kept_images(output["output_items"]) == [url]
    assert output["observations"]["tool_calls"][0]["status"] == "completed"


@pytest.mark.parametrize("one_turn", [False, True], ids=["two-turns", "one-turn"])
def test_two_images_keep_their_order(tmp_path, one_turn):
    (tmp_path / "root").mkdir()
    first, second = _png((250, 200, 0)), _png((0, 160, 80), size=(48, 64))
    (tmp_path / "root" / "a.png").write_bytes(first)
    (tmp_path / "root" / "b.png").write_bytes(second)
    if one_turn:
        answers = [_two_calls("a.png", "b.png"), FINISH]
    else:
        answers = [
            _call("view_image", json.dumps({"path": "a.png"})),
            _call("view_image", json.dumps({"path": "b.png"})),
            FINISH,
        ]

    output, model = _run(tmp_path, "Compare the two.", answers)

    sent = [url for _, _, url in _sent_images(model.requests[-1])]
    assert [_pixels(_decoded(url)) for url in sent] == [_pixels(first), _pixels(second)]
    assert _kept_images(output["output_items"]) == sent


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


# A 64 x 48 RGB PNG whose chunks and checksums are valid but whose pixel data is no zlib stream: Pillow opens and
# verifies it, and fails only on reading the pixels, as encoding the image for a model request does.
_UNDECODABLE_PNG = (
    b"\x89PNG\r\n\x1a\n"
    + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 48, 8, 2, 0, 0, 0))
    + _png_chunk(b"IDAT", b"\x78\x9c" + b"\xff" * 40)
    + _png_chunk(b"IEND", b"")
)


@pytest.mark.parametrize(
    ("path", "files", "message"),
    [
        ("missing.png", {}, "Image `missing.png` not found."),
        ("notes.png", {"notes.png": b"total: 12 boxes\n" * 5000}, "`notes.png` is not an image file"),
        ("scans", {"scans": None}, "`scans` is a directory, not an image file."),
        ("notes.txt/a.png", {"notes.txt": b"total\n"}, "Image `notes.txt/a.png` cannot be read: Not a directory."),
        ("broken.png", {"broken.png": b"\x89PNG\r\n\x1a\nnot a picture"}, "Image `broken.png` cannot be decoded"),
        ("damaged.png", {"damaged.png": _UNDECODABLE_PNG}, "Image `damaged.png` cannot be decoded"),
    ],
    ids=["missing", "not-an-image", "directory", "file-as-directory", "png-signature-only", "undecodable-pixels"],
)
def test_a_file_that_cannot_be_shown_is_a_failed_call_and_the_model_goes_on(tmp_path, path, files, message):
    """A wrong path or a damaged image is the model's to recover from: the call fails with a sentence that says why
    (never the file's contents), no pixels reach the model, and the next turn's finish ends the run as usual."""
    (tmp_path / "root").mkdir()
    for name, data in files.items():
        if data is None:
            (tmp_path / "root" / name).mkdir()
        else:
            (tmp_path / "root" / name).write_bytes(data)

    output, model = _run(tmp_path, "Check it.", [_call("view_image", json.dumps({"path": path})), FINISH])

    assert len(model.requests) == 2
    assert all(_sent_images(request) == [] for request in model.requests)
    [result] = [item for item in output["output_items"] if item["type"] == "function_call_output"][:1]
    assert message in result["output"] and len(result["output"]) < 200
    assert _kept_images(output["output_items"]) == []
    calls = [(call["tool_name"], call["status"]) for call in output["observations"]["tool_calls"]]
    assert calls == [("view_image", "failed"), ("finish", "completed")]
    assert output["observations"]["status"] == "completed"


def test_a_large_image_reaches_the_model_downscaled_to_one_megapixel_and_the_trajectory_keeps_what_it_got(tmp_path):
    (tmp_path / "root").mkdir()
    scan = _png((240, 240, 230), size=(1600, 1200))
    (tmp_path / "root" / "scan.png").write_bytes(scan)

    output, model = _run(tmp_path, "Read it.", [_call("view_image", json.dumps({"path": "scan.png"})), FINISH])

    [(_, _, url)] = _sent_images(model.requests[1])
    (width, height), _ = _pixels(_decoded(url))
    assert width * height <= 1_000_000 and width / height == pytest.approx(1600 / 1200, rel=0.01)
    assert _kept_images(output["output_items"]) == [url]


def test_without_the_option_the_model_has_no_view_image_tool(tmp_path):
    output, model = _run(tmp_path, "Hello.", [FINISH], view_image=False)

    assert "view_image" not in [tool["function"]["name"] for tool in model.requests[0]["tools"]]


@pytest.mark.parametrize("absolute", [False, True], ids=["relative-path", "absolute-path"])
def test_view_image_works_without_the_shell_tool(tmp_path, absolute):
    """With ``code_exec: false`` the model still views a file by its path in the working directory or its absolute
    path."""
    (tmp_path / "root").mkdir()
    receipt = _png((30, 120, 200))
    (tmp_path / "root" / "receipt.png").write_bytes(receipt)
    path = str(tmp_path / "root" / "receipt.png") if absolute else "receipt.png"

    output, model = _run(
        tmp_path, "Check the receipt.", [_call("view_image", json.dumps({"path": path})), FINISH], code_exec=False
    )

    names = [tool["function"]["name"] for tool in model.requests[0]["tools"]]
    assert "view_image" in names and "code_exec" not in names
    [(_, _, url)] = _sent_images(model.requests[1])
    assert _pixels(_decoded(url)) == _pixels(receipt)
    assert _kept_images(output["output_items"]) == [url]


def _failed_view(output: dict) -> str:
    """The answer of the run's one ``view_image`` call, checked to be a failed call the run went on from."""
    calls = [(call["tool_name"], call["status"]) for call in output["observations"]["tool_calls"]]
    assert calls == [("view_image", "failed"), ("finish", "completed")]
    [result] = [item for item in output["output_items"] if item["type"] == "function_call_output"][:1]
    return result["output"]


@pytest.mark.parametrize("where", ["absolute", "parent", "symlink", "absolute-missing"])
def test_a_path_outside_the_working_directory_is_refused_whether_or_not_the_file_exists(tmp_path, where):
    """The model sees image files in the working directory only. A path that resolves outside it (absolute, through
    ``..`` or a symbolic link) fails the call with one answer, the same for a file that exists and one that does not,
    so the call tells nothing about the rest of the sandbox."""
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "chart.png").write_bytes(_png((10, 200, 10)))
    (root / "link.png").symlink_to(tmp_path / "outside" / "chart.png")
    path = {
        "absolute": str(tmp_path / "outside" / "chart.png"),
        "parent": "../outside/chart.png",
        "symlink": "link.png",
        "absolute-missing": str(tmp_path / "outside" / "nothing.png"),
    }[where]

    output, model = _run(tmp_path, "Check it.", [_call("view_image", json.dumps({"path": path})), FINISH])

    assert all(_sent_images(request) == [] for request in model.requests)
    assert f"Image `{path}` is outside the workspace." in _failed_view(output)


def test_an_image_outside_the_working_directory_is_shown_only_from_a_directory_view_image_roots_adds(tmp_path):
    """By default an absolute path outside the working directory, such as a page a task rendered to /tmp, is refused.
    With its directory in ``view_image_roots`` the same call shows the file, and the tool's description names the
    directory."""
    renders = tmp_path / "tmp"
    renders.mkdir()
    page = _png((90, 30, 160))
    (renders / "page-1.png").write_bytes(page)
    path = str(renders / "page-1.png")

    default, default_model = _run(tmp_path, "Read the page.", [_view(path), FINISH])
    added, added_model = _run(tmp_path, "Read the page.", [_view(path), FINISH], view_image_roots=(str(renders),))

    assert _description(default_model) == "View an image file (PNG, JPEG, GIF, WebP, BMP or TIFF) in the workspace."
    assert all(_sent_images(request) == [] for request in default_model.requests)
    assert f"Image `{path}` is outside the workspace." in _failed_view(default)
    assert _description(added_model) == (
        f"View an image file (PNG, JPEG, GIF, WebP, BMP or TIFF) in the workspace or {renders}."
    )
    [(_, _, url)] = _sent_images(added_model.requests[1])
    assert _pixels(_decoded(url)) == _pixels(page)
    assert _kept_images(added["output_items"]) == [url]


@pytest.mark.parametrize("how", ["absolute", "parent"])
def test_the_root_directory_lets_the_model_view_an_image_anywhere(tmp_path, how):
    """``/`` in ``view_image_roots`` allows any path, as the view_image of Stirrup's E2B backend reads. A relative path
    is still taken from the working directory."""
    (tmp_path / "elsewhere").mkdir()
    chart = _png((10, 200, 10))
    (tmp_path / "elsewhere" / "chart.png").write_bytes(chart)
    path = {"absolute": str(tmp_path / "elsewhere" / "chart.png"), "parent": "../elsewhere/chart.png"}[how]

    output, model = _run(tmp_path, "Check it.", [_view(path), FINISH], view_image_roots=("/",))

    assert _description(model) == (
        "View an image file (PNG, JPEG, GIF, WebP, BMP or TIFF) by its path, relative to the workspace or absolute."
    )
    [(_, _, url)] = _sent_images(model.requests[1])
    assert _pixels(_decoded(url)) == _pixels(chart)
    assert _kept_images(output["output_items"]) == [url]


@pytest.mark.parametrize("where", ["symlink-out", "sibling-name", "missing"])
def test_a_path_outside_every_added_directory_is_refused_whether_or_not_the_file_exists(tmp_path, where):
    """With ``view_image_roots`` set, a path still has to resolve inside the working directory or one of the added
    directories: a symbolic link out of one is refused, ``tmp2`` is not inside ``tmp`` (paths compare component by
    component, not as strings), and a file outside gets the same answer whether it exists or not."""
    renders, pages, private, sibling = (tmp_path / name for name in ("tmp", "srv", "private", "tmp2"))
    for directory in (renders, pages, private, sibling):
        directory.mkdir()
    (private / "chart.png").write_bytes(_png((10, 200, 10)))
    (sibling / "chart.png").write_bytes(_png((10, 200, 10)))
    (renders / "link.png").symlink_to(private / "chart.png")
    path = {
        "symlink-out": str(renders / "link.png"),
        "sibling-name": str(sibling / "chart.png"),
        "missing": str(private / "nothing.png"),
    }[where]

    output, model = _run(tmp_path, "Check it.", [_view(path), FINISH], view_image_roots=(str(renders), str(pages)))

    assert _description(model) == (
        f"View an image file (PNG, JPEG, GIF, WebP, BMP or TIFF) in the workspace, {renders} or {pages}."
    )
    assert all(_sent_images(request) == [] for request in model.requests)
    assert f"Image `{path}` is outside the workspace, {renders} and {pages}." in _failed_view(output)


@pytest.mark.parametrize("where", ["working-directory", "added-directory"])
def test_a_directory_swapped_for_a_link_out_just_before_the_open_is_refused(tmp_path, monkeypatch, where):
    """The path is checked before the open, and the file the open reached after it. Here a directory of the path turns
    into a symbolic link to a directory outside as the second view of the file opens it: the first view shows the
    file, the second gets the answer for a path outside, and the outside file's pixels never reach the model."""
    chart, path, roots = _place(tmp_path, where, "pages/chart.png")
    pages = chart.parent
    pages.mkdir()
    inside, outside = _png((30, 120, 200)), _png((200, 30, 30))
    chart.write_bytes(inside)
    (tmp_path / "private" / "pages").mkdir(parents=True)
    (tmp_path / "private" / "pages" / "chart.png").write_bytes(outside)
    target = str(chart.resolve())
    opens = []
    real_open = os.open

    def racing_open(file, flags, *args, **kwargs):
        if os.fspath(file) == target:
            opens.append(file)
            if len(opens) == 2:
                # After the runner's check of the path, before its open: what a concurrent writer can do.
                pages.rename(pages.with_name("pages.moved"))
                pages.symlink_to(tmp_path / "private" / "pages", target_is_directory=True)
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(sandbox_runner.os, "open", racing_open)

    output, model = _run(tmp_path, "Check it twice.", [_view(path), _view(path), FINISH], view_image_roots=roots)

    assert len(opens) == 2
    sent = {_pixels(_decoded(url)) for request in model.requests for _, _, url in _sent_images(request)}
    assert sent == {_pixels(inside)}
    calls = [(call["tool_name"], call["status"]) for call in output["observations"]["tool_calls"]]
    assert calls == [("view_image", "completed"), ("view_image", "failed"), ("finish", "completed")]
    answers = [item["output"] for item in output["output_items"] if item["type"] == "function_call_output"]
    assert f"Image `{path}` is outside the workspace" in answers[1]


def _without_proc(monkeypatch) -> None:
    """Make /proc/self/fd missing, as it is on macOS."""
    readlink = os.readlink

    def without_proc(path, *args, **kwargs):
        if os.fspath(path).startswith("/proc/"):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
        return readlink(path, *args, **kwargs)

    monkeypatch.setattr(sandbox_runner.os, "readlink", without_proc)


class _FcntlWithGetPath:
    """``fcntl`` as macOS has it, for F_GETPATH only: it answers ``answer``, then NULs, in the caller's buffer."""

    F_GETPATH = 50

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls: list[tuple[int, bytes]] = []

    def fcntl(self, fd: int, cmd: int, arg: bytes) -> bytes:
        self.calls.append((cmd, arg))
        path = os.fsencode(self.answer)
        return path + bytes(len(arg) - len(path))


@pytest.mark.parametrize("answer", ["inside", "outside"])
def test_without_proc_the_opened_file_is_checked_through_fcntl_f_getpath(tmp_path, monkeypatch, answer):
    """macOS has no /proc, so there the runner asks fcntl's F_GETPATH which file the open reached. A stand-in plays
    F_GETPATH here, so this runs on Linux too: the call shows the file or refuses it by the path the stand-in gives."""
    (tmp_path / "root").mkdir()
    receipt = _png((30, 120, 200))
    (tmp_path / "root" / "receipt.png").write_bytes(receipt)
    where = {"inside": tmp_path / "root" / "receipt.png", "outside": tmp_path / "private" / "receipt.png"}[answer]
    stand_in = _FcntlWithGetPath(str(where.resolve()))
    _without_proc(monkeypatch)
    monkeypatch.setattr(sandbox_runner, "fcntl", stand_in)

    output, model = _run(tmp_path, "Check it.", [_view("receipt.png"), FINISH])

    assert stand_in.calls == [(stand_in.F_GETPATH, bytes(1024))]
    if answer == "inside":
        [(_, _, url)] = _sent_images(model.requests[1])
        assert _pixels(_decoded(url)) == _pixels(receipt)
    else:
        assert all(_sent_images(request) == [] for request in model.requests)
        assert "Image `receipt.png` is outside the workspace." in _failed_view(output)


def test_a_view_ends_the_run_where_the_opened_file_cannot_be_checked(tmp_path, monkeypatch):
    """Without /proc and without fcntl's F_GETPATH, the runner cannot tell which file an open reached. The run fails,
    rather than read the file unchecked or answer the model that it is missing."""
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "receipt.png").write_bytes(_png((30, 120, 200)))
    _without_proc(monkeypatch)
    monkeypatch.setattr(sandbox_runner, "fcntl", SimpleNamespace())

    with pytest.raises(RuntimeError, match="view_image cannot check the file it opened"):
        _run(tmp_path, "Check it.", [_view("receipt.png"), FINISH])


def test_a_run_without_a_working_directory_finishes_when_view_image_is_off(tmp_path):
    """A session can have no working directory. A run without view_image that does not use the shell needs none, and
    finishes as it always did."""
    model = _ModelServer([FINISH])
    try:
        payload = {**_payload(model.base_url, tmp_path / "root", "Hello.", view_image=False), "workdir": None}
        output = asyncio.run(run(payload, tmp_path, Observer()))
    finally:
        model.close()

    assert output["observations"]["status"] == "completed"
    assert output["stop_reason"] is None


@pytest.mark.parametrize("workdir", [None, ""], ids=["none", "empty"])
def test_view_image_without_a_working_directory_stops_the_run_before_it_starts(tmp_path, workdir):
    """view_image reads files from the working directory, so a run with the tool and without one stops before the
    first model call, with a message that says why, rather than at the tool's first call."""
    model = _ModelServer([FINISH])
    try:
        payload = {**_payload(model.base_url, tmp_path / "root", "Hello."), "workdir": workdir}
        with pytest.raises(ValueError, match="view_image needs the session's working directory"):
            asyncio.run(run(payload, tmp_path, Observer()))
    finally:
        model.close()

    assert model.requests == []


@pytest.mark.parametrize("where", ["working-directory", "added-directory"])
def test_a_fifo_is_refused_at_once_and_never_read(tmp_path, where):
    """A FIFO named like an image would hold a read until something writes to it, and the run with it. The call
    refuses it from its type, without reading, in a directory ``view_image_roots`` adds as in the working directory."""
    fifo, path, roots = _place(tmp_path, where, "pipe.png")
    os.mkfifo(fifo)
    # A writer that frees a reader blocked on the FIFO, so this test ends even where the call does read it: opening the
    # write end without blocking succeeds only once a reader has it open.
    stop = threading.Event()

    def writer() -> None:
        while not stop.wait(0.2):
            try:
                fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            except OSError:
                continue
            try:
                os.write(fd, b"not a picture")
            except OSError:
                pass
            finally:
                os.close(fd)

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    try:
        output, model = _run(tmp_path, "Check it.", [_view(path), FINISH], view_image_roots=roots)
    finally:
        stop.set()
        thread.join()

    assert all(_sent_images(request) == [] for request in model.requests)
    assert f"`{path}` is a special file, not an image file." in _failed_view(output)


@pytest.mark.parametrize("where", ["working-directory", "added-directory"])
def test_a_file_over_the_size_limit_is_refused_before_it_is_read(tmp_path, monkeypatch, where):
    monkeypatch.setattr(sandbox_runner, "_MAX_IMAGE_BYTES", 4096)
    scan, path, roots = _place(tmp_path, where, "scan.png")
    noise = io.BytesIO()
    Image.frombytes("RGB", (64, 64), os.urandom(64 * 64 * 3)).save(noise, format="PNG")
    assert len(noise.getvalue()) > 4096
    scan.write_bytes(noise.getvalue())

    output, model = _run(tmp_path, "Read it.", [_view(path), FINISH], view_image_roots=roots)

    assert all(_sent_images(request) == [] for request in model.requests)
    assert f"Image `{path}` is too large to view" in _failed_view(output)


def test_an_image_that_does_not_fit_in_memory_is_a_failed_call(tmp_path, monkeypatch):
    """Running out of memory while decoding one image fails that call; the run goes on."""

    def out_of_memory(self, *args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(ImageContentBlock, "to_base64_url", out_of_memory)
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "scan.png").write_bytes(_png((240, 240, 230)))

    output, model = _run(tmp_path, "Read it.", [_call("view_image", json.dumps({"path": "scan.png"})), FINISH])

    assert all(_sent_images(request) == [] for request in model.requests)
    assert "Image `scan.png` is too large to view." in _failed_view(output)


def _counting_encodes(monkeypatch) -> list[bool]:
    """Record each PNG encoding of an image block: whether it ran on the main thread, where the run's loop runs."""
    encodes: list[bool] = []
    encode = ImageContentBlock.to_base64_url

    def counted(self, *args, **kwargs):
        encodes.append(threading.current_thread() is threading.main_thread())
        return encode(self, *args, **kwargs)

    monkeypatch.setattr(ImageContentBlock, "to_base64_url", counted)
    return encodes


def test_a_viewed_image_is_encoded_once_off_the_event_loop_for_every_request_and_the_response(tmp_path, monkeypatch):
    """The call reads and encodes the file in a worker thread, and the three requests that carry the image and the
    response's output items reuse that one encoding."""
    encodes = _counting_encodes(monkeypatch)
    (tmp_path / "root").mkdir()
    receipt = _png((30, 120, 200), size=(400, 300))
    (tmp_path / "root" / "receipt.png").write_bytes(receipt)
    answers = [
        _call("view_image", json.dumps({"path": "receipt.png"})),
        _call("view_image", json.dumps({"path": "missing-1.png"})),
        _call("view_image", json.dumps({"path": "missing-2.png"})),
        FINISH,
    ]

    output, model = _run(tmp_path, "Check the receipt.", answers)

    urls = [url for request in model.requests[1:] for _, _, url in _sent_images(request)]
    assert len(urls) == 3 and len(set(urls)) == 1
    assert _pixels(_decoded(urls[0])) == _pixels(receipt)
    assert _kept_images(output["output_items"]) == urls[:1]
    assert encodes == [False]


def test_an_image_in_the_task_input_is_encoded_once_for_every_request_and_the_response(tmp_path, monkeypatch):
    encodes = _counting_encodes(monkeypatch)
    content = [
        {"type": "input_image", "image_url": _data_url(_png((200, 30, 30)))},
        {"type": "input_text", "text": "What color is it?"},
    ]
    answers = [_call("view_image", json.dumps({"path": "missing.png"})), FINISH]

    output, model = _run(tmp_path, content, answers)

    urls = [url for request in model.requests for _, _, url in _sent_images(request)]
    assert len(urls) == 2 and len(set(urls)) == 1
    assert _kept_images(output["input_items"]) == urls[:1]
    assert len(encodes) == 1


def test_a_trajectory_with_images_is_a_valid_response_and_observation(tmp_path):
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "receipt.png").write_bytes(_png((10, 10, 10)))
    content = [{"type": "input_image", "image_url": _data_url(_png((1, 2, 3)))}, {"type": "input_text", "text": "Go."}]

    output, _ = _run(tmp_path, content, [_call("view_image", json.dumps({"path": "receipt.png"})), FINISH])

    response = NeMoGymResponse(
        id="r",
        created_at=0,
        model="policy",
        object="response",
        output=output["input_items"] + output["output_items"],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    assert len(_kept_images(response.model_dump(mode="json")["output"])) == 2
    bundle = _observations(output, ModelServerRef(type="responses_api_models", name="policy_model"))
    assert bundle.gaps == []


def test_atif_export_keeps_the_viewed_image_when_given_a_place_for_its_file(tmp_path: Path) -> None:
    """Harbor supplies an image store. The reward-hacking judge still exports without one."""
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "receipt.png").write_bytes(_png((10, 10, 10)))
    viewed, _ = _run(tmp_path, "Check it.", [_call("view_image", json.dumps({"path": "receipt.png"})), FINISH])
    text_only, _ = _run(tmp_path, "Check it.", [FINISH])

    def export(output: dict, *, images: AtifImageFiles | None = None):
        # As Harbor exports a turn: the row's input, then the response's output items.
        row_input = [{"role": "user", "content": "Check it."}]
        output_items = output["input_items"] + output["output_items"]
        return transcript_to_atif(
            row_input, output_items, session_id="s", agent_name="stirrup", agent_version="0", images=images
        )

    assert export(text_only).steps
    with pytest.raises(AtifExportError, match="image content parts need a place for their files"):
        export(viewed)

    images = AtifImageFiles()
    trajectory = export(viewed, images=images)
    [image] = [
        part
        for step in trajectory.steps
        if step.observation
        for result in step.observation.results
        if isinstance(result.content, list)
        for part in result.content
        if part.type == "image"
    ]
    [url] = _kept_images(viewed["output_items"])
    assert image.source.media_type == "image/png"
    assert images.files == {image.source.path: _decoded(url)}
