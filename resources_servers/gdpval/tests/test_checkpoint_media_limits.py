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
"""Reference evidence and provider limits must survive the real comparison path."""

import base64
import shutil
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import fitz
import pytest
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from resources_servers.gdpval import app, comparison
from resources_servers.gdpval.media_conversion import audio_video_block


def _block(kind="image_url", mime="image/png", data=b"0123456789ab"):
    return {"type": kind, kind: {"url": f"data:{mime};base64," + base64.b64encode(data).decode()}}


def _preflight(blocks, **limits):
    judge = comparison.Judge(name="judge", client=None, model="test", **limits)
    return comparison.preflight_judge_transport(
        judge, "Compare the submissions", {"refs": blocks, "submission_a": [], "submission_b": []}
    )


def _section(root, **kwargs):
    cleanup = []
    try:
        return comparison.build_file_section(str(root), cleanup, **kwargs)
    finally:
        for path in cleanup:
            shutil.rmtree(path)


async def test_benchmark_panel_prepares_pdf_comparison_before_dispatch(tmp_path, monkeypatch):
    candidate = tmp_path / "candidate"
    reference = tmp_path / "reference/task_task/repeat_0"
    for directory in (candidate, reference):
        directory.mkdir(parents=True)
        (directory / "finish_params.json").write_text("{}")
        (directory / "submission.txt").write_text("A completed submission")
    with fitz.open() as document:
        document.new_page().insert_text((40, 40), "Candidate report")
        document.save(candidate / "report.pdf")
    benchmark = OmegaConf.load(Path(__file__).resolve().parents[3] / "benchmarks/gdpval/config.yaml")
    fields = OmegaConf.to_container(benchmark.gdpval_resources_server.resources_servers.gdpval, resolve=True)
    fields.update(
        reward_mode="comparison",
        reference_models={"ref": {"deliverables_dir": str(tmp_path / "reference"), "elo": 1000}},
        preconvert_office_to_pdf=False,
    )
    server = app.GDPValResourcesServer(
        config=app.GDPValResourcesServerConfig(name="resources", host="127.0.0.1", port=8080, **fields),
        server_client=MagicMock(spec=ServerClient),
    )
    body = app.GDPValVerifyRequest(
        task_id="task",
        prompt="Compare the completed reports",
        deliverables_dir=str(candidate),
        responses_create_params={"input": []},
        response={
            "id": "response",
            "created_at": 0,
            "model": "test",
            "object": "response",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        },
    )
    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content="BOXED[B]"))])
    monkeypatch.setattr("openai.OpenAI", lambda **_: client)
    monkeypatch.setattr(app, "get_server_url", lambda _: "http://localhost:9999")
    planner = MagicMock(wraps=comparison.plan_native_pdf_overflow)
    monkeypatch.setattr(comparison, "plan_native_pdf_overflow", planner)

    result = await server._verify_comparison(body)

    assert result.judge_response["total_judged"] == 4
    assert client.chat.completions.create.call_count == 4
    planner.assert_called_once()
    assert planner.call_args.kwargs["native_pdf_bytes_per_document"] == 50_000_000
    assert any(block.get("type") == "image_url" for block in planner.call_args.args[0]["submission_b"])


def test_recursive_inputs_keep_paths_and_pdf_provenance(tmp_path):
    for directory, text in (("a", "first input"), ("b", "second input")):
        folder = tmp_path / directory
        folder.mkdir()
        (folder / "notes.txt").write_text(text)
    (tmp_path / "a" / "report.docx").write_bytes(b"Office source with an existing render")
    with fitz.open() as document:
        document.new_page().insert_text((40, 40), "Rendered report")
        document.save(tmp_path / "a" / "report.docx.pdf")
    with zipfile.ZipFile(tmp_path / "b" / "inputs.zip", "w") as archive:
        archive.writestr("nested/notes.txt", "archived input")
    (tmp_path / "a" / "history.json").write_text("hidden run state")

    shallow = _section(tmp_path)
    assert shallow == [{"type": "text", "text": "None"}]
    blocks = _section(tmp_path, recursive=True)
    text = "".join(block.get("text", "") for block in blocks)
    assert all(label in text for label in ("a/notes.txt", "b/notes.txt", "b/inputs.zip!/nested/notes.txt"))
    assert all(value in text for value in ("first input", "second input", "archived input"))
    assert "hidden run state" not in text
    assert text.count("a/report.docx:\n") == 1
    assert "a/report.docx.pdf:\n" not in text
    assert sum(block.get("type") == "image_url" for block in blocks) == 1
    assert _preflight(blocks)["eligible"]


def test_missing_nested_office_render_is_logged_and_skipped(tmp_path, caplog):
    folder = tmp_path / "asset"
    folder.mkdir()
    (folder / "input.docx").write_bytes(b"unrendered input")
    with caplog.at_level("INFO", logger=comparison.LOGGER.name):
        blocks = _section(tmp_path, recursive=True)
    assert _preflight(blocks)["eligible"]
    assert "Skipping unrendered Office judge file" in caplog.text
    assert "asset/input.docx" in caplog.text


@pytest.mark.parametrize("name", ["input.docx", "inputs.zip"])
def test_unrendered_office_file_does_not_block_supported_submission(tmp_path, name, caplog):
    (tmp_path / "submission.txt").write_text("Readable submission")
    if name.endswith(".zip"):
        with zipfile.ZipFile(tmp_path / name, "w") as archive:
            archive.writestr("nested/input.docx", b"Office source without a PDF sidecar")
    else:
        (tmp_path / name).write_bytes(b"Source without a supported representation")
    with caplog.at_level("INFO", logger=comparison.LOGGER.name):
        blocks = _section(tmp_path)
    receipt = comparison.preflight_judge_transport(
        comparison.Judge(name="judge", client=None, model="test"),
        "Compare the submissions",
        {"refs": [], "submission_a": blocks, "submission_b": []},
    )
    assert receipt["eligible"]
    assert "Readable submission" in "".join(block.get("text", "") for block in blocks)
    assert "input.docx" in caplog.text


@pytest.mark.parametrize("archived", [False, True])
def test_unsupported_files_are_logged_and_supported_evidence_is_judged(tmp_path, caplog, archived):
    files = {"design.step": b"CAD", "poster.psd": b"8BPS\x00", "notes.txt": b"Readable submission"}
    if archived:
        files["nested.zip"] = b"Nested archive is not expanded"
        with zipfile.ZipFile(tmp_path / "submission.zip", "w") as archive:
            for name, content in files.items():
                archive.writestr(name, content)
    else:
        for name, content in files.items():
            (tmp_path / name).write_bytes(content)
    with caplog.at_level("INFO", logger=comparison.LOGGER.name):
        blocks = _section(tmp_path)
    text = "".join(block.get("text", "") for block in blocks)
    assert "Readable submission" in text
    assert "design.step" not in text and "poster.psd" not in text
    assert "design.step" in caplog.text and "poster.psd" in caplog.text
    if archived:
        assert "nested.zip" not in text and "nested.zip" in caplog.text
    assert _preflight(blocks)["eligible"]


def test_omission_survives_exhausted_text_budget(tmp_path, monkeypatch):
    (tmp_path / "large.wav").write_bytes(b"larger than the file limit")
    (tmp_path / "notes.txt").write_text("valid evidence" * 10)
    monkeypatch.setattr(comparison, "MAX_FILE_BYTES_FOR_JUDGE", 1)
    monkeypatch.setattr(comparison, "MAX_SECTION_TEXT_CHARS_FOR_JUDGE", 1)
    receipt = _preflight(_section(tmp_path, media_mode="images_and_text", audio_capable=True))
    assert receipt["reasons"] == ["lossy_attachment_omission"]
    assert any("large.wav" in marker for marker in receipt["loss_markers"])


@pytest.mark.parametrize("problem", ["unsafe", "duplicate", "corrupt", "crc", "member_limit", "size"])
def test_unreadable_zip_members_are_logged_without_blocking_other_files(tmp_path, monkeypatch, caplog, problem):
    (tmp_path / "submission.txt").write_text("Readable submission")
    path = tmp_path / "inputs.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("first.txt", "original-evidence")
        if problem == "unsafe":
            archive.writestr("../escaped.txt", "missing evidence")
        elif problem == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate name"):
                archive.writestr("first.txt", "different evidence")
        elif problem == "member_limit":
            archive.writestr("second.txt", "missing evidence")
    if problem == "corrupt":
        path.write_bytes(b"invalid ZIP")
    elif problem == "crc":
        path.write_bytes(path.read_bytes().replace(b"original-evidence", b"modified-evidence"))
    elif problem == "member_limit":
        monkeypatch.setattr(comparison, "MAX_ZIP_MEMBERS_FOR_JUDGE", 1)
    elif problem == "size":
        monkeypatch.setattr(comparison, "MAX_ZIP_MEMBER_BYTES_FOR_JUDGE", 1)
    with caplog.at_level("WARNING", logger=comparison.LOGGER.name):
        blocks = _section(tmp_path, recursive=True)
    assert _preflight(blocks)["eligible"]
    assert "Readable submission" in "".join(block.get("text", "") for block in blocks)
    assert "Skipping unreadable or unsupported ZIP evidence" in caplog.text
    assert not (tmp_path.parent / "escaped.txt").exists()


@pytest.mark.parametrize(
    ("blocks", "limits", "reason"),
    [
        ([_block()], {"max_image_base64_bytes": 15}, "provider_image_byte_cap"),
        ([_block(), _block()], {"max_total_image_base64_bytes": 32}, "provider_total_image_byte_cap"),
        ([_block("video_url", "video/mp4")] * 2, {"max_video_files": 1}, "provider_video_count_cap"),
    ],
)
def test_exact_provider_limits_reject_before_dispatch(blocks, limits, reason):
    receipt = _preflight(blocks, **limits)
    assert not receipt["eligible"]
    assert receipt["reasons"] == [reason]


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("count", [10, 11])
def test_native_and_mixed_video_encodings_share_the_ten_video_limit(mixed, count):
    videos = [
        audio_video_block(
            "video/mp4",
            f"clip-{index}".encode(),
            ext="mp4",
            file_type="VIDEO",
            openai_native=mixed and index % 2 == 1,
        )
        for index in range(count)
    ]
    receipt = _preflight(
        [*videos, _block(), _block(mime="application/pdf")],
        max_video_files=10,
        max_image_base64_bytes=16,
        max_total_image_base64_bytes=17,
    )
    assert receipt["video_file_count"] == count
    assert receipt["total_image_base64_bytes"] == receipt["largest_image_base64_bytes"] == 16
    assert receipt["eligible"] is (count <= 10)
    assert receipt["reasons"] == ([] if count <= 10 else ["provider_video_count_cap"])


def test_pdf_bytes_do_not_count_as_image_bytes_and_exact_image_limit_fits():
    receipt = _preflight(
        [_block(), _block(mime="application/pdf", data=b"large native PDF" * 10)],
        max_image_base64_bytes=16,
        max_total_image_base64_bytes=17,
        max_video_files=0,
    )
    assert receipt["eligible"]
    assert receipt["total_image_base64_bytes"] == receipt["largest_image_base64_bytes"] == 16
    assert receipt["video_file_count"] == 0


def test_provider_override_cannot_bypass_image_limit():
    blocks = [{"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}]
    receipt = _preflight(
        [],
        max_image_base64_bytes=16,
        create_overrides={"messages": [{"role": "user", "content": blocks}]},
    )
    assert receipt["reasons"] == ["provider_image_size_unknown"]


@pytest.mark.parametrize(
    "limits", [{"max_image_base64_bytes": 0}, {"max_total_image_base64_bytes": -1}, {"max_video_files": -1}]
)
def test_invalid_provider_limit_configuration_fails(limits):
    with pytest.raises(ValidationError):
        app.JudgePanelMember(**limits)


@pytest.mark.asyncio
async def test_actual_selected_judge_receives_caps_and_nested_inputs(tmp_path, monkeypatch):
    candidate = tmp_path / "candidate"
    reference = tmp_path / "reference" / "task_task" / "repeat_0"
    for path in (candidate, reference):
        path.mkdir(parents=True)
        (path / "finish_params.json").write_text("{}")
        (path / "submission.txt").write_text("A completed submission")
    inputs = reference / "reference_files" / "asset"
    inputs.mkdir(parents=True)
    (inputs / "picture.png").write_bytes(base64.b64decode("iVBORw0KGgo="))
    config = app.GDPValResourcesServerConfig(
        name="resources",
        host="127.0.0.1",
        port=8080,
        entrypoint="app.py",
        reward_mode="comparison",
        reference_models={"ref": {"deliverables_dir": str(tmp_path / "reference"), "elo": 1000}},
        judge_model_server={"type": "responses_api_models", "name": "judge"},
        judge_panel=[{"name": "limited", "max_image_base64_bytes": 1}],
        judge_reference_files_recursive=True,
        preconvert_office_to_pdf=False,
        tavily_api_key="test-key",
        sandbox_provider="test",
        sandbox_config={},
        persist_deliverables_dir="unused",
    )
    server = app.GDPValResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    body = app.GDPValVerifyRequest(
        task_id="task",
        prompt="Use the supplied image",
        deliverables_dir=str(candidate),
        responses_create_params={"input": []},
        response={
            "id": "response",
            "created_at": 0,
            "model": "test",
            "object": "response",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        },
    )
    monkeypatch.setattr(app, "get_server_url", lambda _: "http://localhost:9999")
    client = MagicMock()
    monkeypatch.setattr("openai.OpenAI", lambda **_: client)
    result = await server._verify_comparison(body)
    assert result.model_dump()["_ng_failure_class"] == "transport_ineligible"
    assert result.model_dump()["_ng_failure_terminal"] is True
    client.chat.completions.create.assert_not_called()
