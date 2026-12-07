# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GDPVal rubric scoring via LLM judge.

Separated from the task strategy so it can be tested / reused
independently.  Provides three scoring modes:

- ``score_with_rubric`` — text-based (sends extracted text to any LLM)
- ``score_with_rubric_visual`` — multimodal (sends PDF renders to Gemini)
- ``score_with_rubric_structured`` — structured scoring with tagged output
  format, multi-trial averaging, and formatting retries
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from resources_servers.gdpval.judge_panel import ResolvedJudge, merge_create_kwargs, sample_judge


# Marks metadata the SCORER produced on failure. Keyed separately from a
# plain "error" field because on the success path the metadata IS the judge's
# own parsed JSON, and a judge that emits its own "error" must not be discarded.
SCORING_ERROR_KEY = "scoring_error"

# Errors that cannot succeed when the same judge request is retried unchanged.
# This is shared by rubric and comparison scoring so inner retry policy and the
# outer rollout failure router cannot disagree about deterministic payload or
# context failures.
PERMANENT_JUDGE_ERROR_MARKERS = (
    "request size is too large",
    "request size budget exhausted",
    "request body is too large",
    "request entity too large",
    "payload too large",
    "content length limit exceeded",
    "http 413",
    "error code: 413",
    "status code: 413",
    "contextwindowexceeded",
    "context window exceeded",
    "maximum context length",
    "maximum number of tokens allowed",
    "input is too long",
    "too many tokens",
    # OpenAI's request-wide image cap ("Total image size is 140.25MB, which exceeds the allowed limit of 50MB."),
    # returned as a 400 that the model-server proxy re-raises as a 500.
    "which exceeds the allowed limit",
)

# Throttle signals veto a permanent classification: provider 429 bodies often
# contain permanent-sounding phrases ("you have sent too many tokens this
# minute") yet succeed on retry. Misclassifying a throttle as permanent stamps
# the trial terminal and silently drops the task from the benchmark.
THROTTLE_ERROR_MARKERS = (
    "http 429",
    "error code: 429",
    "status code: 429",
    "too many requests",
    "rate limit",
    "rate-limit",
    "retry-after",
    "retry after",
)

# Transient judge failures worth retrying with backoff. Model-server proxies surface
# upstream errors as 500s whose text carries the original status and body.
RUBRIC_RETRYABLE_ERROR_MARKERS = ("429", "502", "503", "504", "rate", "too many requests", "bad gateway")

# Per-request rubric judge timeout; the SDK retry is disabled (max_retries=0).
# The SDK default is 600s with 2 silent retries, so one slow request (a
# multi-page PDF rasterised to images) burns 30 minutes and then surfaces as a
# bare transient 500 that never mentions a timeout. Retries do not help: a
# request too slow once is too slow three times. Comparison mode has its own
# default (300 s, ``comparison.JUDGE_REQUEST_TIMEOUT_SECONDS``) under the same
# environment variable.
JUDGE_REQUEST_TIMEOUT_SECONDS = float(os.environ.get("GDPVAL_JUDGE_REQUEST_TIMEOUT_SECONDS", "1800"))


def is_permanent_judge_error(error: BaseException | str) -> bool:
    """Whether retrying the same judge request is guaranteed to fail again."""

    if isinstance(error, str):
        lowered = error.lower()
        if any(marker in lowered for marker in THROTTLE_ERROR_MARKERS):
            return False
        return any(marker in lowered for marker in PERMANENT_JUDGE_ERROR_MARKERS)

    parts: list[str] = []
    seen: set[int] = set()
    pending: list[BaseException] = [error]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        parts.append(str(current))
        statuses = {getattr(current, "status", None), getattr(current, "status_code", None)}
        if 429 in statuses:
            return False
        if 413 in statuses:
            return True
        for attr in ("response_content", "body"):
            value = getattr(current, attr, None)
            if isinstance(value, bytes):
                parts.append(value.decode("utf-8", errors="replace"))
            elif value is not None:
                parts.append(str(value))
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)

    text = "\n".join(parts).lower()
    if any(marker in text for marker in THROTTLE_ERROR_MARKERS):
        return False
    return any(marker in text for marker in PERMANENT_JUDGE_ERROR_MARKERS)


# ---------------------------------------------------------------------------
# Structured scoring constants (structured format)
# ---------------------------------------------------------------------------
FINAL_SCORE_TAG = "FINAL_SCORE"
MAX_POSSIBLE_SCORE_TAG = "MAX_POSSIBLE_SCORE"

STRUCTURED_JUDGE_PROMPT = (
    "Given a task description, reference files, an evaluation rubric, and submission file(s) for the task-- "
    "score the submission file(s) according to the rubric. Make sure the final overall score doesn't exceed "
    "the maximum score possible according to the points possible for each criterion and the sum of those "
    "points. For each criterion, give an explanation for the number of points you awarded. Then, list your "
    "awarded points in the format: 'CRITERION_NUMBER[criterion_number]: GRADE[numeric_grade] out of "
    "MAX_POSSIBLE_POINTS[max_possible_points]'. Lastly, give your final overall score in the format: "
    f"'{FINAL_SCORE_TAG}[final_score] out of {MAX_POSSIBLE_SCORE_TAG}[max_possible_score]' "
    "Each value must be surrounded by the appropriate tag with square brackets [] around each number as "
    "described above. Double check that there are no math errors in any of your score calculations.\n"
)

_FINAL_SCORE_RE = re.compile(rf"{FINAL_SCORE_TAG}\[\s*([+-]?\d+(?:\.\d+)?)\s*\]")
_MAX_SCORE_RE = re.compile(rf"{MAX_POSSIBLE_SCORE_TAG}\[\s*([+-]?\d+(?:\.\d+)?)\s*\]")


def parse_structured_score(response_text: str) -> tuple[float | None, float | None]:
    """Extract ``FINAL_SCORE[x]`` and ``MAX_POSSIBLE_SCORE[y]`` from judge response.

    Returns ``(score, max_possible_score)`` or ``(None, None)`` if not found.
    """
    score_match = _FINAL_SCORE_RE.search(response_text)
    max_match = _MAX_SCORE_RE.search(response_text)
    score = float(score_match.group(1)) if score_match else None
    max_score = float(max_match.group(1)) if max_match else None
    return score, max_score


def _render_template(template_path: str, **kwargs) -> str:
    from jinja2 import Environment

    path = Path(template_path)
    if not path.is_file():
        raise FileNotFoundError(f"Template not found at '{template_path}'.")
    template_source = path.read_text()
    return Environment().from_string(template_source).render(**kwargs)


def _score_from_truncated_json(text: str) -> float:
    """Extract a score from truncated judge JSON by averaging parsed criterion scores."""
    scores = [float(m) for m in re.findall(r'"score"\s*:\s*([\d.]+)', text)]
    if not scores:
        return 0.0
    return max(0.0, min(1.0, sum(scores) / len(scores)))


_BINARY_SCORE_KEYS = ("overall_score", "total_score", "score", "average_score", "final_score")


def _coerce_usable_score(value: Any) -> float | None:
    """Return a finite numeric judge score, or ``None`` for unusable values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


def _extract_binary_score(result: Any) -> tuple[float | None, str | None, list[float]]:
    """Extract a binary-rubric score without inventing zeros for missing fields."""
    if not isinstance(result, dict):
        return None, None, []

    for key in _BINARY_SCORE_KEYS:
        score = _coerce_usable_score(result.get(key))
        if score is not None:
            return score, key, []

    criteria_scores = result.get("criteria_scores")
    if not isinstance(criteria_scores, list):
        return None, None, []
    scores = [
        score
        for criterion in criteria_scores
        if isinstance(criterion, dict)
        for score in [_coerce_usable_score(criterion.get("score"))]
        if score is not None
    ]
    if not scores:
        return None, None, []
    return sum(scores) / len(scores), "criteria_scores", scores


def _no_score_metadata(
    result: Any,
    *,
    judge_name: str,
    raw_response_text: str,
    include_raw_responses: bool,
) -> dict:
    """Preserve a parsed reply while tagging it as lacking a usable score."""
    metadata = dict(result) if isinstance(result, dict) else {"parsed_response": result}
    metadata[SCORING_ERROR_KEY] = "no_score_in_response"
    metadata["judge_name"] = judge_name
    if include_raw_responses:
        metadata["raw_responses"] = [raw_response_text]
    return metadata


async def score_with_rubric(
    deliverable_text: str,
    rubric_json: Any,
    rubric_pretty: str,
    task_prompt: str,
    judge_prompt_template: str,
    judges: list[ResolvedJudge],
    rng: Optional[random.Random] = None,
    include_raw_responses: bool = False,
) -> tuple[float, dict | None]:
    """Score a deliverable against a rubric using an LLM judge.

    Returns ``(score, judge_response)`` where *score* is a float in [0, 1]
    and *judge_response* is the parsed JSON dict from the judge (or ``None``
    on failure).

    One member of *judges* is sampled for this scoring call (see
    ``judge_panel.sample_judge``); its ``create_overrides`` (reasoning settings,
    ``max_tokens``, etc.) are merged into ``client.chat.completions.create``.
    Pass *rng* (a seeded ``random.Random``) for reproducible selection.
    """
    from openai import AsyncOpenAI

    judge = sample_judge(judges, rng or random.Random())

    rubric_str = rubric_pretty if rubric_pretty else json.dumps(rubric_json, indent=2)

    judge_prompt = _render_template(
        judge_prompt_template,
        task_prompt=task_prompt,
        rubric=rubric_str,
        deliverable_text=deliverable_text,
    )

    client = AsyncOpenAI(
        base_url=judge.base_url,
        api_key=judge.api_key,
        timeout=JUDGE_REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
    )

    max_retries = 5
    base_delay = 2.0

    try:
        response = None
        for attempt in range(max_retries + 1):
            try:
                create_kwargs: dict = merge_create_kwargs(
                    {
                        "model": judge.model,
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are an expert evaluator. You must respond with valid JSON only.",
                            },
                            {"role": "user", "content": judge_prompt},
                        ],
                        "temperature": 0.1,
                        "max_tokens": 65535,
                    },
                    judge.create_overrides,
                )
                response = await client.chat.completions.create(**create_kwargs)
                break
            except Exception as retry_err:
                if is_permanent_judge_error(retry_err):
                    raise
                err_str = str(retry_err)
                is_retryable = any(marker in err_str.lower() for marker in RUBRIC_RETRYABLE_ERROR_MARKERS)
                if is_retryable and attempt < max_retries:
                    delay = base_delay * (2**attempt) + asyncio.get_event_loop().time() % 1
                    print(
                        f"Rubric judge rate-limited (attempt {attempt + 1}/{max_retries + 1}), retrying in {delay:.1f}s...",
                        flush=True,
                    )
                    await asyncio.sleep(delay)
                else:
                    raise

        content = response.choices[0].message.content
        if content is None:
            print(
                f"Rubric judge returned no text content. "
                f"Finish reason: {response.choices[0].finish_reason}. "
                f"Tool calls: {response.choices[0].message.tool_calls}",
                flush=True,
            )
            return 0.0, None

        response_text = content.strip()
        raw_response_text = response_text
        print(
            f"Rubric judge response length: {len(response_text)} chars, "
            f"finish_reason: {response.choices[0].finish_reason}",
            flush=True,
        )

        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()

        try:
            result = json.loads(response_text)
        except json.JSONDecodeError:
            score = _score_from_truncated_json(response_text)
            print(f"Rubric JSON was truncated, computed partial score: {score}", flush=True)
            # A salvage, not a judgement: criteria the judge never emitted are
            # simply absent, so the number is biased low. Tag it so the caller
            # can flag the row instead of averaging it in as a real score.
            return score, {SCORING_ERROR_KEY: "truncated_json", "partial_score": score}

        print(
            f"Rubric judge parsed keys: {list(result.keys()) if isinstance(result, dict) else '<non-object JSON>'}",
            flush=True,
        )
        score, score_source, criteria_scores = _extract_binary_score(result)
        if criteria_scores:
            print(f"Criteria scores: {criteria_scores}", flush=True)
        if score_source in _BINARY_SCORE_KEYS:
            print(f"Found score under key '{score_source}': {score}", flush=True)
        elif score_source == "criteria_scores":
            print(f"No overall score key found, computed mean of criteria: {score}", flush=True)

        if score is None:
            print(f"Could not extract score. Full result: {json.dumps(result)[:1000]}", flush=True)
            return 0.0, _no_score_metadata(
                result,
                judge_name=judge.name,
                raw_response_text=raw_response_text,
                include_raw_responses=include_raw_responses,
            )

        print(f"Rubric final score: {score} (judge: {judge.name})", flush=True)
        if isinstance(result, dict):
            result["judge_name"] = judge.name
            if include_raw_responses:
                result["raw_responses"] = [raw_response_text]
        return max(0.0, min(1.0, score)), result

    except Exception as e:
        import traceback

        print(f"Rubric scoring failed: {e}", flush=True)
        traceback.print_exc()
        if is_permanent_judge_error(e):
            raise
        return 0.0, None


# ---------------------------------------------------------------------------
# Per-member transport preflight (visual rubric scoring)
# ---------------------------------------------------------------------------

_VISUAL_SYSTEM_PROMPT = "You are an expert evaluator. You must respond with valid JSON only."

# File-reader omission notes ("[attachment omitted ...]") and the page-cut marker are lossy by
# design and already reach the judge today; they must not make a task unjudgeable.
_RUBRIC_IGNORED_REASONS = frozenset({"lossy_attachment_omission"})
# A page the rasterizer dropped for its size, or for the payload budget, may render at a lower DPI tier.
_RENDER_OMISSION_PREFIXES = ("[remaining rendered pages omitted: aggregate judge payload budget]",)


def _is_render_omission(block: dict) -> bool:
    text = str(block.get("text", "")) if block.get("type") == "text" else ""
    first_line = text.splitlines()[0] if text else ""
    return first_line.startswith(_RENDER_OMISSION_PREFIXES) or (
        first_line.startswith("[page ") and first_line.endswith("omitted: raster dimensions too large]")
    )


class JudgeTransportError(ValueError):
    """The deliverable payload fits no panel member's transport caps.

    The text carries a permanent-error marker so the rollout is stamped as a permanent
    judge failure instead of being retried against the same payload.
    """


@dataclass
class RubricRender:
    """How the deliverable blocks were built, and how to rebuild them for another member.

    ``build(media_mode, render_dpi, max_pages)`` re-renders the deliverables;
    the other fields describe the rendering that produced the blocks handed to
    ``score_with_rubric_visual`` (the server-level one).
    """

    build: Callable[[str, int, int], list[dict]]
    media_mode: str
    render_dpi: int
    max_pages: int
    include_text: bool
    max_images: int


def _with_transport(metadata: Any, transport: Optional[dict[str, Any]]) -> Any:
    if transport is not None and isinstance(metadata, dict):
        metadata["judge_transport"] = transport
    return metadata


def _visual_messages(content: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": _VISUAL_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _fit_member_transport(
    judge: ResolvedJudge,
    judge_text: str,
    base_blocks: list[dict],
    render: RubricRender,
    *,
    telemetry: Any = None,
    telemetry_context: Optional[dict[str, Any]] = None,
) -> tuple[Optional[list[dict]], dict[str, Any]]:
    """Find the richest deliverable rendering *judge* can take.

    The attempt order is: the member's own media mode at its first DPI tier (the
    server-level blocks are reused untouched when they already are that rendering),
    each further ``raster_dpi_tiers`` step, then the lowest tier with the pages cut
    per file (the existing ``[truncated: rendered N of M pages]`` marker tells the
    judge). A raster rendering that dropped a page for its size or for the payload
    budget is taken only when no attempt shows every page; the first such rendering
    is then sent, as before the preflight. Returns ``(blocks, record)``; blocks is
    ``None`` when nothing fits.
    """
    from resources_servers.gdpval.comparison import (
        apply_native_pdf_overflow,
        filter_media_eligible_judges,
        native_pdf_stats,
        plan_native_pdf_overflow,
        preflight_request_transport,
    )

    mode = judge.media_mode
    raster = mode == "images_and_text"
    text_block = {"type": "text", "text": judge_text}
    attempts: list[dict[str, Any]] = []
    lossy: Optional[tuple[list[dict], dict[str, Any]]] = None

    def _attempt(blocks: list[dict], *, dpi: Optional[int], max_pages: Optional[int]) -> Optional[list[dict]]:
        plan = None
        source = blocks
        if (
            mode == "native_pdf_overflow_images"
            and judge.max_native_pdf_pages
            and judge.max_native_pdf_bytes_per_document
        ):
            plan = plan_native_pdf_overflow(
                {"deliverables": blocks},
                native_page_cap=judge.max_native_pdf_pages,
                native_pdf_bytes_per_document=judge.max_native_pdf_bytes_per_document,
                image_cap=render.max_images,
                render_page_cap=render.max_pages,
            )
            # An ineligible plan excludes the member below; applying it could fail before another member is tried.
            if plan["selected"] and plan["eligible"]:
                blocks = apply_native_pdf_overflow(
                    {"deliverables": blocks},
                    plan,
                    render_dpi=render.render_dpi,
                    max_pages=render.max_pages,
                    include_text=render.include_text,
                )["deliverables"]
        stats = native_pdf_stats(source)
        image_blocks = sum(
            1
            for block in source
            if block.get("type") == "image_url"
            and str((block.get("image_url") or {}).get("url", "")).startswith("data:image/")
        )
        _eligible, exclusions = filter_media_eligible_judges(
            [judge],
            native_stats=stats,
            estimated_images=stats["pages"] + image_blocks,
            image_cap=render.max_images,
            overflow_plan=plan,
        )
        receipt = preflight_request_transport(
            judge,
            _visual_messages([text_block, *blocks]),
            telemetry=telemetry,
            telemetry_context={**(telemetry_context or {}), "render_dpi": dpi, "max_pages": max_pages},
            ignore_reasons=_RUBRIC_IGNORED_REASONS,
        )
        reasons = [exclusion["reason"] for exclusion in exclusions] + list(receipt["reasons"])
        omitted = raster and any(_is_render_omission(block) for block in blocks)
        attempts.append(
            {
                "render_dpi": dpi,
                "max_pages_per_file": max_pages,
                "serialized_request_bytes": receipt["serialized_request_bytes"],
                "reasons": reasons + (["render_omission"] if omitted else []),
            }
        )
        if reasons:
            return None
        if omitted:
            nonlocal lossy
            if lossy is None:
                lossy = (blocks, {"render_dpi": dpi, "max_pages": max_pages})
            return None
        return blocks

    def _record(blocks: Optional[list[dict]], **fit: Any) -> tuple[Optional[list[dict]], dict[str, Any]]:
        return blocks, {"judge": judge.name, "media_mode": mode, "attempts": attempts, **fit}

    if not raster:
        # A native member reads the PDFs as they are; the server-level native blocks are that rendering.
        native = (
            base_blocks
            if render.media_mode != "images_and_text"
            else render.build("native_pdf", render.render_dpi, render.max_pages)
        )
        return _record(_attempt(native, dpi=None, max_pages=None), render_dpi=None, pages_cut=False)

    tiers = tuple(judge.raster_dpi_tiers) or (render.render_dpi,)
    if any(dpi < 36 or dpi > 600 for dpi in tiers):
        raise ValueError(f"invalid raster DPI tiers for {judge.name}: {tiers}")

    def _blocks(dpi: int, max_pages: int) -> list[dict]:
        if render.media_mode == "images_and_text" and dpi == render.render_dpi and max_pages == render.max_pages:
            return base_blocks
        return render.build("images_and_text", dpi, max_pages)

    for dpi in tiers:
        fitted = _attempt(_blocks(dpi, render.max_pages), dpi=dpi, max_pages=render.max_pages)
        if fitted is not None:
            return _record(fitted, render_dpi=dpi, pages_cut=False, dpi_stepped_down=dpi != tiers[0])

    # Lowest tier, pages cut per file. Halve the per-file page budget until the request fits; a file
    # that is cut carries the "[truncated: rendered N of M pages]" marker.
    dpi = tiers[-1]
    pages = render.max_pages
    previous_images = -1
    while pages > 1:
        pages //= 2
        blocks = _blocks(dpi, pages)
        images = sum(1 for block in blocks if block.get("type") == "image_url")
        if images == previous_images:
            continue
        previous_images = images
        fitted = _attempt(blocks, dpi=dpi, max_pages=pages)
        if fitted is not None:
            return _record(fitted, render_dpi=dpi, pages_cut=True, dpi_stepped_down=dpi != tiers[0])
    if lossy is not None:
        blocks, fit = lossy
        return _record(
            blocks,
            render_dpi=fit["render_dpi"],
            pages_cut=fit["max_pages"] != render.max_pages,
            dpi_stepped_down=fit["render_dpi"] != tiers[0],
            render_omission=True,
        )
    return _record(None, render_dpi=None, pages_cut=False)


async def score_with_rubric_visual(
    deliverable_content_blocks: list[dict],
    rubric_json: Any,
    rubric_pretty: str,
    task_prompt: str,
    judge_prompt_template: str,
    judges: list[ResolvedJudge],
    rng: Optional[random.Random] = None,
    include_raw_responses: bool = False,
    render: Optional[RubricRender] = None,
    telemetry: Any = None,
    telemetry_context: Optional[dict[str, Any]] = None,
) -> tuple[float, dict | None]:
    """Score deliverables visually using a multimodal judge (e.g., Gemini 3 Pro).

    Instead of extracted text, sends PDF renders and images as base64 content
    blocks so the judge can verify formatting, tables, charts, and structure.

    *deliverable_content_blocks* is a list of OpenAI-compatible content blocks
    (text and image_url) produced by ``file_reader.convert_deliverables_to_content_blocks()``.

    One member of *judges* is sampled for this scoring call; its
    ``create_overrides`` are merged into ``client.chat.completions.create``.
    Pass *rng* (a seeded ``random.Random``) for reproducible selection.

    With *render* given, the sampled member's request is preflighted against its
    transport caps (see :func:`_fit_member_transport`): a request that does not fit
    is re-rendered at lower DPI, then page-cut, and a member that still cannot take
    it is replaced by another member sampled from the rest of the panel. When
    nothing fits, :class:`JudgeTransportError` is raised. Whatever was changed is
    recorded under ``judge_transport`` in the returned metadata; a request that
    fits as-is is sent unchanged and records nothing.

    Returns ``(score, judge_response)`` — same contract as ``score_with_rubric``.
    """
    from openai import AsyncOpenAI

    rng = rng or random.Random()
    judge = sample_judge(judges, rng)

    rubric_str = rubric_pretty if rubric_pretty else json.dumps(rubric_json, indent=2)

    judge_text = _render_template(
        judge_prompt_template,
        task_prompt=task_prompt,
        rubric=rubric_str,
        deliverable_text="[Deliverable files are attached below as PDFs/images.]",
    )

    transport: Optional[dict[str, Any]] = None
    if render is not None:
        remaining = list(judges)
        rejected: list[dict[str, Any]] = []
        while True:
            fitted, fit = await asyncio.to_thread(
                _fit_member_transport,
                judge,
                judge_text,
                deliverable_content_blocks,
                render,
                telemetry=telemetry,
                telemetry_context=telemetry_context,
            )
            if fitted is not None:
                break
            rejected.append(fit)
            remaining = [member for member in remaining if member is not judge]
            if not remaining:
                raise JudgeTransportError(
                    "request size is too large: the deliverable payload fits no judge on the panel "
                    f"(rejected: {json.dumps(rejected, default=str)[:2000]})"
                )
            judge = sample_judge(remaining, rng)
        deliverable_content_blocks = fitted
        if rejected or fit.get("pages_cut") or fit.get("dpi_stepped_down") or fit.get("render_omission"):
            transport = {**fit, "resampled_from": [item["judge"] for item in rejected], "rejected": rejected}

    # Build multimodal content: prompt text + file content blocks
    content: list[dict] = [{"type": "text", "text": judge_text}]
    content.extend(deliverable_content_blocks)

    client = AsyncOpenAI(
        base_url=judge.base_url,
        api_key=judge.api_key,
        timeout=JUDGE_REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
    )

    max_retries = 5
    base_delay = 2.0

    try:
        response = None
        for attempt in range(max_retries + 1):
            try:
                create_kwargs: dict = merge_create_kwargs(
                    {
                        "model": judge.model,
                        "messages": _visual_messages(content),
                        "temperature": 0.1,
                        "max_tokens": 65535,
                    },
                    judge.create_overrides,
                )
                response = await client.chat.completions.create(**create_kwargs)
                break
            except Exception as retry_err:
                if is_permanent_judge_error(retry_err):
                    raise
                err_str = str(retry_err)
                is_retryable = any(marker in err_str.lower() for marker in RUBRIC_RETRYABLE_ERROR_MARKERS)
                if is_retryable and attempt < max_retries:
                    delay = base_delay * (2**attempt) + asyncio.get_event_loop().time() % 1
                    print(
                        f"Visual judge rate-limited (attempt {attempt + 1}/{max_retries + 1}), retrying in {delay:.1f}s...",
                        flush=True,
                    )
                    await asyncio.sleep(delay)
                else:
                    raise

        response_text = (response.choices[0].message.content or "").strip()
        raw_response_text = response_text
        print(
            f"Visual judge response length: {len(response_text)} chars, "
            f"finish_reason: {response.choices[0].finish_reason}, "
            f"content_blocks_sent: {len(content)}",
            flush=True,
        )

        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()

        try:
            result = json.loads(response_text)
        except json.JSONDecodeError:
            score = _score_from_truncated_json(response_text)
            print(f"Visual judge JSON was truncated, computed partial score: {score}", flush=True)
            # A salvage, not a judgement: criteria the judge never emitted are
            # simply absent, so the number is biased low. Tag it so the caller
            # can flag the row instead of averaging it in as a real score.
            return score, _with_transport({SCORING_ERROR_KEY: "truncated_json", "partial_score": score}, transport)

        print(
            f"Visual judge parsed keys: {list(result.keys()) if isinstance(result, dict) else '<non-object JSON>'}",
            flush=True,
        )
        score, score_source, criteria_scores = _extract_binary_score(result)
        if criteria_scores:
            print(f"Criteria scores: {criteria_scores}", flush=True)
        if score_source in _BINARY_SCORE_KEYS:
            print(f"Found score under key '{score_source}': {score}", flush=True)
        elif score_source == "criteria_scores":
            print(f"No overall score key found, computed mean of criteria: {score}", flush=True)

        if score is None:
            print(f"Could not extract score. Full result: {json.dumps(result)[:1000]}", flush=True)
            return 0.0, _with_transport(
                _no_score_metadata(
                    result,
                    judge_name=judge.name,
                    raw_response_text=raw_response_text,
                    include_raw_responses=include_raw_responses,
                ),
                transport,
            )

        print(f"Visual judge final score: {score} (judge: {judge.name})", flush=True)
        if isinstance(result, dict):
            result["judge_name"] = judge.name
            if include_raw_responses:
                result["raw_responses"] = [raw_response_text]
            _with_transport(result, transport)
        return max(0.0, min(1.0, score)), result

    except Exception as e:
        import traceback

        print(f"Visual rubric scoring failed: {e}", flush=True)
        traceback.print_exc()
        if is_permanent_judge_error(e):
            raise
        return 0.0, None


# ---------------------------------------------------------------------------
# Structured rubric scoring (structured format)
# ---------------------------------------------------------------------------


async def score_with_rubric_structured(
    deliverable_text: str,
    rubric_json: Any,
    rubric_pretty: str,
    task_prompt: str,
    judges: list[ResolvedJudge],
    rng: Optional[random.Random] = None,
    num_trials: int = 2,
    formatting_retries: int = 3,
    deliverable_content_blocks: list[dict] | None = None,
    include_raw_responses: bool = False,
) -> tuple[float, dict | None]:
    """Score a deliverable using structured tagged output format.

    Uses ``FINAL_SCORE[x] out of MAX_POSSIBLE_SCORE[y]`` tags for reliable
    parsing.  Runs *num_trials* scoring rounds (each with up to
    *formatting_retries* retries on parse failure) and averages the results.
    A judge is sampled from *judges* per trial ("sample between the judges"),
    so the averaged score pools the panel; pass *rng* for reproducibility.

    Returns ``(normalized_score, metadata)`` where *normalized_score* is in
    [0, 1] and *metadata* contains per-trial scores and percentages.
    """
    from openai import AsyncOpenAI

    rng = rng or random.Random()
    # One AsyncOpenAI client per distinct upstream (base_url, api_key), reused
    # across trials that sample the same judge.
    client_cache: dict[tuple[str, str], Any] = {}

    def _client_for(judge: ResolvedJudge) -> Any:
        key = (judge.base_url, judge.api_key)
        if key not in client_cache:
            client_cache[key] = AsyncOpenAI(
                base_url=judge.base_url,
                api_key=judge.api_key,
                timeout=JUDGE_REQUEST_TIMEOUT_SECONDS,
                max_retries=0,
            )
        return client_cache[key]

    # Compute max possible score from rubric. Different upstream formats name
    # the per-criterion point field differently — accept either ``score`` or
    # ``weight`` so multiple datasets can mix in the same training run without
    # a per-source pre-pass.
    def _criterion_points(item: Any) -> float:
        if not isinstance(item, dict):
            return 0
        for key in ("score", "weight"):
            v = item.get(key)
            if isinstance(v, (int, float)):
                return max(v, 0)
        return 0

    if isinstance(rubric_json, str):
        rubric_json = json.loads(rubric_json) if rubric_json else []
    if isinstance(rubric_json, list):
        max_possible = sum(_criterion_points(item) for item in rubric_json)
    elif isinstance(rubric_json, dict) and "criteria" in rubric_json:
        max_possible = sum(_criterion_points(c) for c in rubric_json["criteria"])
    else:
        max_possible = 0

    rubric_str = rubric_pretty if rubric_pretty else json.dumps(rubric_json, indent=2)
    if max_possible > 0:
        rubric_str += f"\nTotal possible score: {max_possible}\n"

    # Build message content
    content: list[dict] = []
    task_text = STRUCTURED_JUDGE_PROMPT + f"<TASK_DESCRIPTION_START>\n{task_prompt}\n<TASK_DESCRIPTION_END>\n\n"

    if deliverable_content_blocks:
        content.append({"type": "text", "text": task_text + "<SUBMISSION_START>\n"})
        content.extend(deliverable_content_blocks)
        content.append({"type": "text", "text": "\n<SUBMISSION_END>\n\n"})
    else:
        content.append(
            {
                "type": "text",
                "text": task_text + f"<SUBMISSION_START>\n{deliverable_text}\n<SUBMISSION_END>\n\n",
            }
        )

    content.append({"type": "text", "text": f"<RUBRIC_START>\n{rubric_str}\n<RUBRIC_END>\n\n"})

    messages = [{"role": "user", "content": content}]

    scores: list[float] = []
    max_scores: list[float] = []
    percentages: list[float] = []
    trial_responses: list[str] = []
    trial_judges: list[str] = []

    for trial in range(num_trials):
        trial_num = trial + 1
        parsed_ok = False
        judge = sample_judge(judges, rng)
        client = _client_for(judge)
        create_kwargs = merge_create_kwargs(
            {"model": judge.model, "messages": messages, "temperature": 0.3, "max_tokens": 65535},
            judge.create_overrides,
        )

        for retry in range(formatting_retries):
            try:
                response = await client.chat.completions.create(**create_kwargs)
                resp_text = (response.choices[0].message.content or "").strip()
            except Exception as e:
                if is_permanent_judge_error(e):
                    raise
                err_str = str(e).lower()
                is_retryable = any(m in err_str for m in (*RUBRIC_RETRYABLE_ERROR_MARKERS, "timeout"))
                if is_retryable and retry < formatting_retries - 1:
                    delay = 5.0 * (2**retry)
                    print(
                        f"[structured-rubric] trial {trial_num} retry {retry + 1}: {e}, retrying in {delay:.0f}s",
                        flush=True,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise

            score, parsed_max = parse_structured_score(resp_text)

            if score is not None and parsed_max is not None:
                # Validate max matches computed max (if we have one)
                if max_possible > 0 and abs(parsed_max - max_possible) > 0.01:
                    print(
                        f"[structured-rubric] trial {trial_num} retry {retry + 1}: "
                        f"max_possible mismatch (parsed={parsed_max}, expected={max_possible})",
                        flush=True,
                    )
                    continue

                scores.append(score)
                max_scores.append(parsed_max)
                percentages.append((score / parsed_max) * 100 if parsed_max > 0 else 0)
                trial_responses.append(resp_text)
                trial_judges.append(judge.name)
                parsed_ok = True
                print(
                    f"[structured-rubric] trial {trial_num}: score={score}/{parsed_max} ({percentages[-1]:.1f}%)",
                    flush=True,
                )
                break
            else:
                print(
                    f"[structured-rubric] trial {trial_num} retry {retry + 1}/{formatting_retries}: "
                    f"failed to parse FINAL_SCORE/MAX_POSSIBLE_SCORE tags",
                    flush=True,
                )

        if not parsed_ok:
            print(f"[structured-rubric] trial {trial_num}: all retries exhausted, skipping trial", flush=True)

    if not scores:
        print("[structured-rubric] no valid scores from any trial", flush=True)
        no_valid_metadata: dict = {
            "error": "no_valid_scores",  # pre-existing key, read by operators
            SCORING_ERROR_KEY: "no_valid_scores",
            "num_trials": num_trials,
        }
        if include_raw_responses:
            no_valid_metadata["raw_responses"] = trial_responses
        return 0.0, no_valid_metadata

    avg_score = sum(scores) / len(scores)
    avg_pct = sum(percentages) / len(percentages)
    effective_max = max_scores[0] if max_scores else max_possible

    # Normalize to [0, 1]
    normalized = avg_score / effective_max if effective_max > 0 else 0.0
    normalized = max(0.0, min(1.0, normalized))

    metadata = {
        "scoring_method": "structured_rubric",
        "scores": scores,
        "max_possible_scores": max_scores,
        "score_percentages": percentages,
        "average_score": avg_score,
        "overall_score_percentage": avg_pct,
        "max_possible_score": effective_max,
        "num_trials_completed": len(scores),
        "num_trials_requested": num_trials,
        "trial_judges": trial_judges,
    }
    if include_raw_responses:
        metadata["raw_responses"] = trial_responses

    print(
        f"[structured-rubric] final: avg={avg_score:.1f}/{effective_max} ({avg_pct:.1f}%), "
        f"normalized={normalized:.3f}, trials={len(scores)}/{num_trials}",
        flush=True,
    )
    return normalized, metadata
