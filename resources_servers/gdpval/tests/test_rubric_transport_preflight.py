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
"""Visual rubric scoring checks each sampled member's request against its transport caps."""

import json
import random
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from resources_servers.gdpval import file_reader
from resources_servers.gdpval.file_reader import convert_deliverables_to_content_blocks
from resources_servers.gdpval.judge_panel import ResolvedJudge
from resources_servers.gdpval.scoring import JudgeTransportError, RubricRender, score_with_rubric_visual


TOTAL_PAGES = 10
SERVER_DPI = 144
TEXT_BLOCK = {"type": "text", "text": "[note] attached"}


def _image(size: int) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * size}}


def _images_and_text(dpi: int, max_pages: int) -> list[dict]:
    """A 10-page document: one image per page (base64 length is 100 x dpi), cut with the real marker."""
    shown = min(TOTAL_PAGES, max_pages)
    blocks = [_image(100 * dpi) for _ in range(shown)]
    if TOTAL_PAGES > max_pages:
        blocks.append({"type": "text", "text": f"[truncated: rendered {shown} of {TOTAL_PAGES} pages]"})
    return blocks


def _render(server_mode: str = "images_and_text") -> tuple[RubricRender, list[dict]]:
    builds: list[tuple[str, int, int]] = []

    def build(mode: str, dpi: int, max_pages: int) -> list[dict]:
        builds.append((mode, dpi, max_pages))
        return [TEXT_BLOCK] if mode == "native_pdf" else _images_and_text(dpi, max_pages)

    render = RubricRender(
        build=build,
        media_mode=server_mode,
        render_dpi=SERVER_DPI,
        max_pages=TOTAL_PAGES,
        include_text=True,
        max_images=450,
    )
    render.builds = builds  # type: ignore[attr-defined]
    base = [TEXT_BLOCK] if server_mode == "native_pdf" else _images_and_text(SERVER_DPI, TOTAL_PAGES)
    return render, base


def _raster_member(name: str, *, cap: int, tiers=(144, 96), weight: float = 1.0) -> ResolvedJudge:
    return ResolvedJudge(
        name=name,
        base_url="http://judge/v1",
        model=name,
        weight=weight,
        media_mode="images_and_text",
        raster_dpi_tiers=tiers,
        max_total_image_base64_bytes=cap,
    )


def _native_member(name: str, *, weight: float = 1.0, wire_cap: int | None = None) -> ResolvedJudge:
    return ResolvedJudge(
        name=name,
        base_url="http://judge/v1",
        model=name,
        weight=weight,
        media_mode="native_pdf",
        max_serialized_request_bytes=wire_cap,
    )


async def _score(judges, render, base, *, rng=None, seed=0):
    response = MagicMock()
    response.choices = [MagicMock(finish_reason="stop", message=MagicMock(content='{"overall_score": 1}'))]
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=response)
    with (
        patch("openai.AsyncOpenAI", return_value=client),
        patch("resources_servers.gdpval.scoring._render_template", return_value="judge prompt"),
    ):
        score, metadata = await score_with_rubric_visual(
            deliverable_content_blocks=base,
            rubric_json=[],
            rubric_pretty="rubric",
            task_prompt="task",
            judge_prompt_template="unused.j2",
            judges=judges,
            rng=rng or random.Random(seed),
            render=render,
        )
    return score, metadata, client


def _sent_blocks(client) -> list[dict]:
    kwargs = client.chat.completions.create.call_args.kwargs
    return kwargs["messages"][1]["content"][1:]  # drop the judge prompt text block


@pytest.mark.asyncio
async def test_request_that_fits_is_sent_unchanged_and_records_nothing() -> None:
    render, base = _render()
    cap = 100 * SERVER_DPI * TOTAL_PAGES + 1
    _, metadata, client = await _score([_raster_member("gpt", cap=cap)], render, base)

    assert _sent_blocks(client) == base
    assert render.builds == []  # type: ignore[attr-defined]
    assert "judge_transport" not in metadata


@pytest.mark.asyncio
async def test_dpi_steps_down_until_the_request_fits() -> None:
    render, base = _render()
    # 144 dpi = 144_000 image chars, 96 dpi = 96_000: only the second tier fits.
    _, metadata, client = await _score([_raster_member("gpt", cap=100_000)], render, base)

    sent = _sent_blocks(client)
    assert sent == _images_and_text(96, TOTAL_PAGES)
    assert not any("[truncated" in str(block.get("text", "")) for block in sent)
    transport = metadata["judge_transport"]
    assert transport["judge"] == "gpt"
    assert transport["render_dpi"] == 96
    assert transport["pages_cut"] is False
    assert transport["resampled_from"] == []
    assert [a["render_dpi"] for a in transport["attempts"]] == [144, 96]
    assert transport["attempts"][0]["reasons"] == ["provider_total_image_byte_cap"]
    assert transport["attempts"][1]["reasons"] == []


@pytest.mark.asyncio
async def test_pages_are_cut_with_the_truncation_marker_when_the_lowest_dpi_still_overflows() -> None:
    render, base = _render()
    # 96 dpi x 10 pages = 96_000 does not fit 50_000; five pages (48_000) do.
    _, metadata, client = await _score([_raster_member("gpt", cap=50_000)], render, base)

    sent = _sent_blocks(client)
    assert sent == _images_and_text(96, 5)
    assert sent[-1] == {"type": "text", "text": "[truncated: rendered 5 of 10 pages]"}
    transport = metadata["judge_transport"]
    assert transport["pages_cut"] is True
    assert transport["render_dpi"] == 96
    assert transport["attempts"][-1]["max_pages_per_file"] == 5
    assert transport["attempts"][-1]["reasons"] == []


@pytest.mark.asyncio
async def test_member_that_cannot_fit_is_replaced_by_another_that_can() -> None:
    render, base = _render(server_mode="native_pdf")
    # The raster member is sampled first (weight) but cannot take even one page; the native member can.
    judges = [_raster_member("gpt", cap=10, weight=1000.0), _native_member("claude", weight=1e-9)]
    _, metadata, client = await _score(judges, render, base)

    assert client.chat.completions.create.call_args.kwargs["model"] == "claude"
    assert _sent_blocks(client) == base
    transport = metadata["judge_transport"]
    assert transport["judge"] == "claude"
    assert transport["resampled_from"] == ["gpt"]
    assert transport["rejected"][0]["attempts"][0]["reasons"] == ["provider_total_image_byte_cap"]


@pytest.mark.asyncio
async def test_resampling_is_deterministic_for_a_seed() -> None:
    picks = []
    for _ in range(2):
        render, base = _render(server_mode="native_pdf")
        judges = [_raster_member("gpt", cap=10), _native_member("claude"), _native_member("gemini")]
        _, metadata, client = await _score(judges, render, base, seed=7)
        picks.append((client.chat.completions.create.call_args.kwargs["model"], metadata.get("judge_transport", {})))
    assert picks[0][0] == picks[1][0]
    assert picks[0][1].get("resampled_from") == picks[1][1].get("resampled_from")


@pytest.mark.asyncio
async def test_payload_fitting_no_member_fails_without_calling_a_judge() -> None:
    render, base = _render()
    judges = [_raster_member("gpt", cap=10), _native_member("claude", wire_cap=10)]
    response = MagicMock()
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=response)
    with (
        patch("openai.AsyncOpenAI", return_value=client),
        patch("resources_servers.gdpval.scoring._render_template", return_value="judge prompt"),
        pytest.raises(JudgeTransportError, match="fits no judge") as raised,
    ):
        await score_with_rubric_visual(
            deliverable_content_blocks=base,
            rubric_json=[],
            rubric_pretty="rubric",
            task_prompt="task",
            judge_prompt_template="unused.j2",
            judges=judges,
            rng=random.Random(0),
            render=render,
        )

    client.chat.completions.create.assert_not_called()
    detail = str(raised.value)
    assert "provider_wire_cap" in detail and "provider_total_image_byte_cap" in detail
    json.loads(detail[detail.index("rejected: ") + len("rejected: ") : -1])


def _pdf(path, *, pages: int, width: float = 612, height: float = 792, text: str = "") -> None:
    fitz = pytest.importorskip("fitz")
    document = fitz.open()
    for index in range(pages):
        document.new_page(width=width, height=height).insert_text((72, 72), text or f"page {index + 1}")
    document.save(path)
    document.close()


def _deliverable_render(
    directory, *, media_mode: str, max_pages: int, include_text: bool = False
) -> tuple[RubricRender, list[dict]]:
    """The server's own rendering of a deliverables directory, as GDPValResourcesServer builds it."""

    def build(mode: str, dpi: int, pages: int) -> list[dict]:
        return convert_deliverables_to_content_blocks(
            str(directory), media_mode=mode, render_dpi=dpi, max_pages=pages, include_text=include_text
        )

    render = RubricRender(
        build=build,
        media_mode=media_mode,
        render_dpi=SERVER_DPI,
        max_pages=max_pages,
        include_text=False,
        max_images=450,
    )
    return render, build(media_mode, SERVER_DPI, max_pages)


@pytest.mark.asyncio
async def test_a_page_too_large_to_raster_steps_down_to_a_tier_that_shows_it(tmp_path) -> None:
    # 4000 x 2600 points: 41.6 MP at 144 dpi, over the rasterizer's page limit; 10.4 MP at 72 dpi.
    _pdf(tmp_path / "plan.pdf", pages=1, width=4000, height=2600)
    render, base = _deliverable_render(tmp_path, media_mode="images_and_text", max_pages=TOTAL_PAGES)
    omission = "[page 1 omitted: raster dimensions too large]"
    assert [block.get("text") for block in base if block["type"] == "text"][-1] == omission
    assert not [block for block in base if block["type"] == "image_url"]

    _, metadata, client = await _score([_raster_member("gpt", cap=10**9, tiers=(144, 72))], render, base)

    sent = _sent_blocks(client)
    assert [block for block in sent if block["type"] == "image_url"]
    assert omission not in [block.get("text") for block in sent]
    transport = metadata["judge_transport"]
    assert transport["render_dpi"] == 72
    assert [a["reasons"] for a in transport["attempts"]] == [["render_omission"], []]
    assert "render_omission" not in transport


@pytest.mark.asyncio
async def test_a_page_too_large_to_raster_steps_down_when_text_fills_the_budget(tmp_path, monkeypatch) -> None:
    # The notes' text fills the aggregate text budget before the poster's omission note comes.
    monkeypatch.setattr(file_reader, "MAX_TOTAL_TEXT_BLOCK_CHARS", 200)
    _pdf(tmp_path / "a_notes.pdf", pages=1, text="x" * 150)
    _pdf(tmp_path / "b_notes.pdf", pages=1, text="y" * 150)
    _pdf(tmp_path / "c_poster.pdf", pages=1, width=4000, height=2600)
    render, base = _deliverable_render(
        tmp_path, media_mode="images_and_text", max_pages=TOTAL_PAGES, include_text=True
    )
    omission = "[page 1 omitted: raster dimensions too large]"
    assert omission in [block.get("text") for block in base]

    _, metadata, client = await _score([_raster_member("gpt", cap=10**9, tiers=(144, 72))], render, base)

    sent = _sent_blocks(client)
    assert len([block for block in sent if block["type"] == "image_url"]) == 3
    assert omission not in [block.get("text") for block in sent]
    assert metadata["judge_transport"]["render_dpi"] == 72


@pytest.mark.asyncio
async def test_a_page_no_tier_can_raster_is_still_judged_from_the_first_rendering() -> None:
    omitted = [{"type": "text", "text": "[page 1 omitted: raster dimensions too large]"}]
    render = RubricRender(
        build=lambda mode, dpi, max_pages: list(omitted),
        media_mode="images_and_text",
        render_dpi=SERVER_DPI,
        max_pages=TOTAL_PAGES,
        include_text=True,
        max_images=450,
    )
    _, metadata, client = await _score([_raster_member("gpt", cap=10**9)], render, list(omitted))

    assert _sent_blocks(client) == omitted
    transport = metadata["judge_transport"]
    assert (transport["render_dpi"], transport["pages_cut"], transport["render_omission"]) == (144, False, True)


@pytest.mark.asyncio
async def test_an_overflow_plan_the_member_cannot_render_falls_back_to_another_member(tmp_path) -> None:
    _pdf(tmp_path / "report.pdf", pages=3)
    render, base = _deliverable_render(tmp_path, media_mode="native_pdf", max_pages=1)
    overflow = ResolvedJudge(
        name="gpt",
        base_url="http://judge/v1",
        model="gpt",
        weight=1000.0,
        media_mode="native_pdf_overflow_images",
        max_native_pdf_pages=1,
        max_native_pdf_bytes_per_document=10**9,
    )
    # Two pages overflow the native cap, but the server renders at most one page per file: the plan is ineligible.
    _, metadata, client = await _score([overflow, _native_member("claude", weight=1e-9)], render, base)

    assert client.chat.completions.create.call_args.kwargs["model"] == "claude"
    assert _sent_blocks(client) == base
    transport = metadata["judge_transport"]
    assert transport["resampled_from"] == ["gpt"]
    assert transport["rejected"][0]["attempts"][0]["reasons"] == ["native_pdf_overflow_unavailable"]
