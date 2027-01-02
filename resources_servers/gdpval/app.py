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
"""GDPVal resources server.

Scores Stirrup agent deliverables for the GDPVal benchmark. Two modes,
selected via ``reward_mode`` config:

- ``rubric``: score deliverables against a per-task rubric using an LLM
  judge. Reward in [0.0, 1.0].
- ``comparison``: pairwise-judge the eval deliverable against a reference
  rollout's deliverable for the same ``task_id``. Reward in {0.0, 0.5, 1.0}.
  ``aggregate_metrics`` then reduces win/loss/tie counts into an ELO rating.

Scoring internals live in ``scoring.py`` (rubric) and ``comparison.py``
(pairwise judge + ELO math).

Both modes grade with a multi-judge *panel* (``judge_panel``): a set of frontier
judges (e.g. GPT-5.5, Gemini 3.1 Pro Preview, Claude Opus 4.8, each at their own
reasoning settings) that are sampled per comparison/scoring call. Panel sampling
+ seeding lives in ``judge_panel.py``. A single judge is just the degenerate
one-member panel synthesized from ``judge_model_server`` when ``judge_panel`` is
unset — there is one panel-based code path either way.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import stat
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, ClassVar, Dict, List, Literal, Optional, Set, Tuple, Union

import anyio
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from nemo_gym.artifacts import NG_FAILURE_CLASS_KEY
from nemo_gym.client import SESSION_ID_KEY, get_server_url
from nemo_gym.config import AggregateMetrics, AggregateMetricsRequest, ModelServerRef
from nemo_gym.core import (
    AGENT_LIMIT,
    AGENT_TIMEOUT,
    JUDGE_FAILED,
    MODEL_CONTEXT_LIMIT,
    SESSION_EXPIRED,
    SESSION_LOST,
    EpisodeId,
    FailureClass,
    OutcomeAction,
    TaskId,
)
from nemo_gym.environment import is_deliverable
from nemo_gym.rollouts import NG_TERMINAL_KEY
from nemo_gym.sandbox import AsyncSandbox, DirectSandboxConnection, SandboxAccess
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesCloseSessionRequest,
    ResourcesCloseSessionResponse,
    ResourcesSeedRejectedError,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    ResourcesSessionConflictError,
    ResourcesSessionFences,
    ResourcesSessionLocks,
    ResourcesSessionLostError,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
)
from nemo_gym.verification.judge import judge_call_failed
from resources_servers.gdpval import persisted_layout
from resources_servers.gdpval.judge_panel import (
    ResolvedJudge,
    dir_media_modalities,
    make_rng,
    panel_summary,
)
from resources_servers.gdpval.judge_telemetry import JudgeTelemetrySink, classify_judge_error
from resources_servers.gdpval.judge_usage import empty_usage, estimated_cost_usd, merge_usage
from resources_servers.gdpval.reference_files import download_reference_files
from resources_servers.gdpval.s3_references import S3ReferenceCache, is_s3_uri
from resources_servers.gdpval.scoring import SCORING_ERROR_KEY, RubricRender, is_permanent_judge_error
from resources_servers.gdpval.task_data import TaskData
from resources_servers.gdpval.task_sandbox import (
    DEFAULT_RENDER_BUDGET_S,
    WORKDIR,
    GDPValSandboxConfig,
    collect_deliverables,
    missing_files,
    stage_reference_files,
    start_task_sandbox,
)
from resources_servers.gdpval.tavily_search import TavilySearch, fetch_web_page, web_client
from resources_servers.gdpval.web_guard import (
    BLOCKED_MESSAGE,
    DEFAULT_BLOCKED_WEB_PATTERNS,
    WebGuard,
    load_web_exclusions,
)


LOGGER = logging.getLogger(__name__)


def _is_invalid_judge_result(judge_result: Any) -> bool:
    """True when the judge did not actually produce a usable judgement.

    A missing result is obviously invalid, but the scorers also return a
    *populated* metadata dict on failure -- ``no_valid_scores`` when every trial
    failed to parse, ``truncated_json`` when only a partial score was salvaged,
    ``no_score_in_response`` when the reply carried no score. Each yields 0.0 or a
    biased-low partial, and testing only for ``None`` lands them in the mean
    looking like real scores, indistinguishable from a poor deliverable.
    """
    if judge_result is None:
        return True
    return isinstance(judge_result, dict) and bool(judge_result.get(SCORING_ERROR_KEY))


_DEFAULT_JUDGE_PROMPT_FPATH = str(Path(__file__).parent / "prompts" / "judge_prompt.j2")
_DEFAULT_WEB_EXCLUSIONS_FPATH = str(Path(__file__).parent / "search_exclusions.json")
_DEFAULT_REFERENCE_ELO = 1000.0


def _safe_output_text(response: Any) -> str:
    """Extract concatenated assistant text from a response without relying on
    ``response.output_text`` — that property raises ``AttributeError`` when
    ``output[*].content`` contains raw strings (e.g. input messages carried
    through by the Stirrup agent)."""
    parts: List[str] = []
    output = getattr(response, "output", None) or []
    for item in output:
        d = item.model_dump() if hasattr(item, "model_dump") else dict(item)
        if d.get("type") != "message":
            continue
        if d.get("role") and d.get("role") != "assistant":
            continue
        content = d.get("content") or []
        if isinstance(content, str):
            parts.append(content)
            continue
        for c in content:
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, dict) and c.get("type") == "output_text":
                parts.append(c.get("text") or "")
    return "\n".join(p for p in parts if p)


class ReferenceModelConfig(BaseModel):
    """A single reference model for comparison-mode pairwise ELO.

    ``deliverables_dir`` is a directory tree of the reference model's
    deliverables, laid out as ``<deliverables_dir>/task_<task_id>/`` (optionally
    with ``repeat_<n>/`` subdirs) containing the same files the agent would
    persist (deliverable artifacts + finish_params.json + reference_files/).
    It may also be an ``s3://`` URI with that layout; /verify then downloads
    only the judged task (see ``s3_references.py``).
    ``elo`` is the reference's known rating (e.g. a published Arena/AA number),
    held fixed when the eval model's MLE rating is fit.
    """

    deliverables_dir: str
    elo: float = _DEFAULT_REFERENCE_ELO


class JudgePanelMember(BaseModel):
    """One judge in a multi-judge panel.

    Each member is a distinct frontier model + reasoning configuration. For every
    comparison/scoring call one member is sampled (see
    ``judge_panel.sample_judge``). Members may share the single
    ``judge_model_server`` proxy and differ only by ``model`` + reasoning knobs,
    or point at distinct servers via ``model_server``.
    """

    # Human-readable label used in logs and the per-judge metrics breakdown,
    # e.g. "gpt-5.5", "gemini-3.1-pro", "claude-opus-4.8". Defaults to ``model``.
    name: Optional[str] = None
    # Upstream model id as the judge endpoint expects (e.g. "openai/gpt-5.5").
    # Falls back to ``create_params_overrides.model`` then the legacy default.
    model: Optional[str] = None
    # Defaults to the server-level ``judge_model_server`` when omitted.
    model_server: Optional[ModelServerRef] = None
    # Provider-specific generation/reasoning knobs merged into
    # ``chat.completions.create`` (e.g. ``{reasoning_effort: high}`` or
    # ``{extra_body: {...}}``). A ``None`` value drops the matching default.
    create_params_overrides: Dict[str, Any] = {}
    # Relative sampling weight; defaults to equal weighting across the panel.
    weight: float = 1.0
    # Per-modality media capability, tracked SEPARATELY because a judge can read
    # one but not the other:
    #   - Gemini (e.g. Gemini 3.1 Pro Preview): audio AND video.
    #   - self-hosted MiniMax-M3: video ONLY (no audio tower in its config).
    #   - GPT / Claude: neither.
    # Tasks are routed per the modalities they contain: video goes to
    # video-capable members; audio deliverables a judge can't read are dropped
    # with a warning (video/images/text are still graded). The removed
    # ``handles_audio_video`` flag is migrated onto both (see below).
    handles_audio: bool = False
    handles_video: bool = False
    # Representation and request limits are provider-specific. Keeping them on
    # the panel member prevents one global knob from breaking a different API.
    # They apply to comparison mode and to visual rubric mode (which preflights the
    # sampled member, steps its DPI down, cuts pages, then re-samples).
    media_mode: Optional[Literal["native_pdf", "images_and_text", "native_pdf_overflow_images"]] = None
    max_native_pdf_pages: Optional[int] = None
    max_native_pdf_documents: Optional[int] = None
    max_native_pdf_bytes: Optional[int] = None
    # Provider limit for one native PDF document. Unlike the aggregate
    # max_native_pdf_bytes eligibility ceiling, overflow mode rasterizes only
    # documents above this lossless representation threshold.
    max_native_pdf_bytes_per_document: Optional[int] = None
    max_image_base64_bytes: Optional[int] = Field(default=None, gt=0)
    max_total_image_base64_bytes: Optional[int] = Field(default=None, gt=0)
    max_video_files: Optional[int] = Field(default=None, ge=0)
    # Tried in order for images_and_text. The first lossless projection below
    # max_serialized_request_bytes wins; otherwise this member is excluded.
    raster_dpi_tiers: Tuple[int, ...] = ()
    max_serialized_request_bytes: Optional[int] = None
    # USD per million tokens. With input and output set, each verify response and the aggregate metrics
    # carry an estimated judge cost next to the token counts (see judge_usage.py). Comparison mode only.
    input_usd_per_mtok: Optional[float] = Field(default=None, ge=0)
    cached_input_usd_per_mtok: Optional[float] = Field(default=None, ge=0)
    output_usd_per_mtok: Optional[float] = Field(default=None, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _migrate_handles_audio_video(cls, data: Any) -> Any:
        """Map the removed ``handles_audio_video`` flag onto both modality flags.

        Unknown keys are otherwise ignored, so an overlay that still sets the old
        flag would silently lose audio/video routing.
        """
        if not isinstance(data, dict) or "handles_audio_video" not in data:
            return data
        data = dict(data)
        legacy = data.pop("handles_audio_video")
        conflicting = sorted(key for key in ("handles_audio", "handles_video") if key in data)
        if conflicting:
            raise ValueError(
                f"judge panel member sets the removed handles_audio_video together with {conflicting}; "
                "set only handles_audio and handles_video"
            )
        LOGGER.warning(
            "judge panel member %r: handles_audio_video is deprecated; "
            "applying it as handles_audio and handles_video. Set those two flags instead.",
            data.get("name") or data.get("model"),
        )
        data["handles_audio"] = legacy
        data["handles_video"] = legacy
        return data


def _strict_comparison_trial_failure(
    *,
    attempted_matchups: int,
    num_trials: int,
    total_judged: int,
    total_invalid: int,
    ref_errors: Dict[str, List[str]],
) -> Optional[str]:
    """Describe an incomplete strict comparison result, or return ``None``."""

    expected_judged = num_trials * attempted_matchups
    if attempted_matchups <= 0 or ref_errors or total_invalid != 0 or total_judged != expected_judged:
        return (
            f"matchups={attempted_matchups} judged={total_judged}/{expected_judged} "
            f"invalid={total_invalid} "
            f"reference_errors={sum(len(errors) for errors in ref_errors.values())}"
        )
    return None


class GDPValResourcesServerConfig(BaseResourcesServerConfig):
    # /verify without a session judges the persisted deliverable named by the request's deliverables_dir.
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    reward_mode: Literal["rubric", "comparison"] = "rubric"

    # Comparison-mode: one or more reference models the eval deliverable is
    # pairwise-judged against. The eval model's ELO is then estimated globally
    # via an anchored Bradley-Terry MLE over all references (see
    # ``comparison.calculate_mle_elo``). Keyed by an arbitrary reference id used
    # in the per-reference aggregate metrics.
    #
    #   reference_models:
    #     kimi_k2.5_thinking: {deliverables_dir: /gdpval/refs/kimi, elo: 1290}
    #     glm5.1:            {deliverables_dir: /gdpval/refs/glm5.1, elo: 1535}
    #
    # For back-compat the legacy single-reference fields
    # ``reference_deliverables_dir`` + ``reference_elo`` are still honored when
    # ``reference_models`` is empty (treated as a single reference id
    # ``"reference"``).
    reference_models: Dict[str, ReferenceModelConfig] = {}
    default_reference_ids: list[str] | None = None

    # Legacy single-reference fields. Prefer ``reference_models``.
    reference_deliverables_dir: Optional[str] = None

    # Pairwise judge trials per task. 4 is the historical default; alternates
    # swap/no-swap to debias position effects.
    num_comparison_trials: int = 4

    # Fail the whole verify request unless every planned comparison trial
    # produced a valid vote. This keeps incomplete panel responses out of
    # Stirrup's resume cache and prevents a later multistage plan from being
    # selected from fewer votes than the configured scientific contract.
    strict_comparison_trials: bool = False

    # Stage 1 only: explicit imported task IDs with no finish marker may count
    # as audited losses. Missing paths outside this list remain failures.
    count_eval_missing_as_loss: bool = False
    missing_eval_task_ids: List[str] = Field(default_factory=list)

    # ELO assigned to the (legacy single) reference model in pairwise mode.
    # Ignored when ``reference_models`` is set (each carries its own ``elo``).
    reference_elo: float = _DEFAULT_REFERENCE_ELO

    # Office→PDF preconversion for deliverables before pairwise judging.
    # Most office docs render poorly as raw text; PDFs let multimodal judges
    # read tables/charts. Costs ~5-30s per Office file.
    preconvert_office_to_pdf: bool = True
    preconvert_max_concurrent: int = 4
    # Command that runs LibreOffice for every Office->PDF conversion (comparison
    # preconvert and rubric rendering), e.g. a container prefix
    # [apptainer, exec, --bind, /path/to/data, --bind, /tmp, /path/to/libreoffice.sif, libreoffice]
    # or a wrapper script. It must see persist_deliverables_dir, the reference
    # deliverables, the temp directory and any other deliverables directory that
    # /verify gets at the same absolute paths. When set, startup checks it with
    # --version and probe conversions in the temp directory, persist_deliverables_dir
    # and the writable reference directories, and fails if the check fails; the host
    # javaldx check and apt install are skipped. None uses `libreoffice` on PATH.
    libreoffice_command: Optional[List[str]] = Field(default=None, min_length=1)
    # Command that runs LibreOffice inside the task sandbox, e.g. [libreoffice]. When set, /verify
    # renders each Office file to its <name>.pdf sidecar in the sandbox before the sandbox stops, so
    # the server needs no LibreOffice of its own and the host install and startup check are skipped.
    # Without libreoffice_command, comparison mode then converts nothing on the host: references must
    # carry their PDFs. The agent controls that sandbox, so it can forge its own renders; see the README.
    sandbox_libreoffice_command: Optional[List[str]] = Field(default=None, min_length=1)
    # Seconds that sandbox rendering may take per rollout, all files together. A run of LibreOffice is
    # capped at 150 s; files left when the budget runs out are judged without a render.
    sandbox_render_budget_s: float = Field(default=DEFAULT_RENDER_BUDGET_S, gt=0)
    # Where /verify caches the tasks of s3:// reference deliverables; None uses a directory under the temp dir.
    reference_cache_dir: Optional[str] = None

    # How deliverable/reference files are presented to the judge:
    # - ``"native_pdf"`` (default): PDFs and (preconverted) Office docs are sent
    #   as ``application/pdf`` data URLs. Works for frontier judges (Gemini/GPT/
    #   Claude) that decode PDFs server-side.
    # - ``"images_and_text"``: each PDF/Office page is rasterized to a PNG image
    #   block and the extracted text is attached alongside. Required for image-
    #   only local VLM judges (e.g. a gym-spawned Kimi K2.6) that cannot decode a
    #   raw PDF data URL. Applies to every judge mode (rubric text/visual/
    #   structured and pairwise comparison). See ``media_conversion.py``.
    judge_media_mode: Literal["native_pdf", "images_and_text"] = "native_pdf"
    # ``images_and_text`` render knobs (ignored in ``native_pdf`` mode).
    judge_pdf_render_dpi: int = 144
    judge_pdf_max_pages: int = 50
    # Attach the extracted text copy alongside the page images. Off → images only.
    judge_pdf_include_text: bool = True
    # Exact request-wide image cap for raster and PDF-overflow transports.
    judge_max_images_per_request: int = 450
    # Show the judges the task's input files. GDPval stores each one a directory down
    # (reference_files/<hash>/<name>), so without recursion the judges see none of them.
    # Submission directories stay shallow either way.
    judge_reference_files_recursive: bool = True
    # Use the eval tree's prepared copies of the original benchmark inputs,
    # persisted from host downloads separately from model-authored submissions.
    # Enable only after validating those inputs during preparation.
    judge_reference_files_from_eval: bool = False
    # Whether the (single) local judge natively reads audio / video, tracked
    # SEPARATELY because MiniMax-M3 — the reference self-hosted judge — reads video
    # but NOT audio (its config has an image + video tower but no audio config). So
    # for MiniMax-M3 set ``judge_handles_video: true`` and leave
    # ``judge_handles_audio`` false. In ``images_and_text`` mode a readable
    # modality is forwarded to the judge using the vLLM-standard ``video_url`` /
    # ``input_audio`` content types instead of a filename-only stub; an unreadable
    # modality is stubbed. Among frontier judges only Gemini reads AV — mark that
    # per-member on the panel via ``handles_audio`` / ``handles_video`` rather than
    # these server-level flags.
    judge_handles_audio: bool = False
    judge_handles_video: bool = False

    # What to do when a task carries VIDEO files but NO available judge can read
    # video. Grading video with a video-blind judge yields unreliable scores.
    # Defaults to ``"warn"`` — log a prominent warning and fall back to grading
    # with the (video-blind) panel. Set to ``"error"`` to instead fail the task
    # hard. NOTE: this guards VIDEO only. AUDIO is always handled leniently — if a
    # task has audio deliverables no judge can read (e.g. any task judged solely by
    # MiniMax-M3, which has no audio tower), those audio files are dropped with a
    # warning and the rest of the deliverable (video/images/text) is still graded.
    on_missing_av_judge: Literal["error", "warn"] = "warn"

    judge_model_server: ModelServerRef
    judge_responses_create_params_overrides: Dict[str, Any] = {}
    judge_prompt_template_fpath: Optional[str] = None

    # Multi-judge panel. Every comparison/scoring call samples one member. A
    # single judge is just the degenerate case: when this is None a one-member
    # panel is synthesized from ``judge_model_server`` +
    # ``judge_responses_create_params_overrides`` (see ``_effective_panel``), so
    # there is a single panel-based code path with no separate single-judge
    # branch. Applies to every judge mode (rubric text/visual/structured and
    # pairwise comparison, including multi-stage ELO).
    judge_panel: Optional[List[JudgePanelMember]] = None
    # Seed for reproducible per-call judge sampling. The RNG is seeded per
    # (task_id, mode/ref_repeat) so reruns of the same task draw the same
    # judges. Leave None to seed only on those identity parts (still stable per
    # task); set an int to additionally shift the whole stream.
    judge_sampling_seed: Optional[int] = None

    # Rubric-mode scoring backend:
    # - ``"binary"`` (default, legacy): judge emits a JSON ``{criteria_scores:
    #   [{score: 0|1, ...}], overall_score: float}``; reward is the overall
    #   score (0-1). Treats every criterion as equal weight.
    # - ``"structured"``: judge emits ``CRITERION_NUMBER[N]: GRADE[X] out of
    #   MAX_POSSIBLE_POINTS[Y]`` tagged output and ``FINAL_SCORE[…] / MAX_POSSIBLE_SCORE[…]``.
    #   Honors per-criterion point weights when the rubric carries them in
    #   ``rubric_json[i].score`` or ``rubric_json[i].weight``. For datasets
    #   without weights, every criterion contributes max-points 1, giving a
    #   signal equivalent to binary mode. Multi-trial averaged for stability.
    #   The tagged output is also more compact than the JSON-with-rationale
    #   format used by binary mode, so it rarely runs into the judge's
    #   ``finish_reason: length`` truncation on rubrics with many criteria.
    rubric_scoring_mode: Literal["binary", "structured"] = "binary"
    rubric_structured_num_trials: int = 2
    rubric_structured_formatting_retries: int = 3

    # When True, every judge call's raw response text is preserved on
    # ``verify_response.judge_response`` (per-trial in comparison mode under
    # ``per_ref_repeat[i].raw_responses``; under top-level ``raw_responses``
    # in rubric modes). Off by default — raw responses are 10-50 KB each and
    # multiply by num_trials × num_ref_repeats × num_tasks. Turn on for debug
    # runs to post-mortem judge verdicts.
    persist_raw_judge_responses: bool = False

    # Optional structured JSONL telemetry for comparison-judge preflight,
    # provider attempts, retry recovery, and invalid responses. Each resources
    # server process writes ``judge-events.<pid>.jsonl`` in this directory. The
    # log contains request shape and relative file labels, never file contents,
    # prompts, base64, credentials, or absolute paths.
    judge_telemetry_output_dir: Optional[str] = None

    # Keys for the ``web_search`` tool: a key, a list of keys, or a comma-separated string
    # with optional surrounding ``[...]``. Each call makes ``tavily_max_sweeps × len(keys)``
    # attempts at most, rotating keys on 401/403/429 and 5xx.
    tavily_api_key: Union[str, List[str]]
    tavily_max_sweeps: int = Field(default=1, ge=1)
    # Case-insensitive regexes that web_search and fetch_web_page refuse in a query or URL and drop
    # from search results, so the agent cannot look up GDPval's published answers. The current
    # task's id is always added. An empty list leaves only the task id. See web_guard.py.
    blocked_web_patterns: List[str] = Field(default_factory=lambda: list(DEFAULT_BLOCKED_WEB_PATTERNS))
    # Sites web_search and fetch_web_page refuse outright, in the format of benchmarks/hle/search_exclusions.json.
    # None uses search_exclusions.json beside this file (Hugging Face and the sites hosting GDPval submissions).
    web_exclusions_fpath: Optional[str] = None

    # /verify writes each rollout's files to ``<persist_deliverables_dir>/task_<task_id>/repeat_<n>/``.
    persist_deliverables_dir: str | None = None
    # False persists the deliverables without judging them, e.g. to collect a reference set; the rows are masked
    # with failure_kind gdpval:judging_disabled.
    judge_deliverables: bool = True
    # Names a top-level sandbox provider block.
    sandbox_provider: str
    sandbox_config: GDPValSandboxConfig


# Tool descriptions and request-model titles reproduce the tool JSON of the certified runs.
FINISH_TOOL_DESCRIPTION = (
    "Signal task completion with a reason. Use when the task is finished or cannot proceed further. "
    "Note that you will need a separate turn to finish."
)
ABANDON_TASK_FINISH_TOOL_DESCRIPTION = (
    "Signal that you do not believe the task can be completed, with a brief reason, instead of submitting "
    "files. Use only when required inputs are missing, a hard dependency is unavailable, or the request is "
    "incoherent. Do not use it to escape difficulty. Note that you will need a separate turn to finish."
)
WEB_SEARCH_TOOL_DESCRIPTION = "Search the web using Tavily. Returns top results with content snippets."
FETCH_WEB_PAGE_TOOL_DESCRIPTION = "Fetch and extract the main content from a web page as markdown."


class FinishRequest(BaseModel):
    """Same shape as stirrup.tools.finish.FinishParams, with ``paths`` coercion."""

    model_config = ConfigDict(title="CoercingFinishParams")

    reason: Annotated[str, Field(description="Reason for finishing.")]
    paths: Annotated[
        list[str],
        Field(description="List of file paths created or modified. Do not include directories, only files."),
    ]

    @field_validator("paths", mode="before")
    @classmethod
    def _coerce_paths(cls, v):
        # Some tool-call parsers deliver the list as a JSON-encoded string or a bare filename.
        if isinstance(v, list):
            return [str(p) for p in v]
        if isinstance(v, str):
            stripped = v.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, list):
                    return [str(p) for p in parsed]
            if stripped:
                return [stripped]
            return []
        return v


class AbandonTaskFinishRequest(BaseModel):
    """Early-exit finish tool: abandon the task without submitting deliverables."""

    model_config = ConfigDict(title="AbandonFinishParams")

    reason: Annotated[str, Field(description="Brief reason the task cannot be completed.")]


class WebSearchRequest(BaseModel):
    model_config = ConfigDict(title="_SearchParams")

    query: Annotated[str, Field(description="Natural language search query.")]


class FetchWebPageRequest(BaseModel):
    model_config = ConfigDict(title="_FetchParams")

    url: Annotated[str, Field(description="Full HTTP or HTTPS URL of the web page to fetch.")]


class GDPValVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(populate_by_name=True)

    task_id: str
    sector: Optional[str] = None
    occupation: Optional[str] = None
    prompt: Optional[str] = None
    rubric_json: Optional[Any] = None
    rubric_pretty: Optional[str] = None
    reference_file_urls: Optional[List[str]] = None
    deliverables_dir: Optional[str] = None
    # Optional per-request filter (comparison mode): judge the eval deliverable
    # only against this subset of the configured ``reference_models``. An unknown
    # id counts as a missing reference; ``None`` (default) judges against every
    # configured reference. Used by the multi-stage ELO driver to select a different set of
    # reference models per judgementstage without reconfiguring the server.
    reference_ids: Optional[List[str]] = None
    # Without a session or ``deliverables_dir``: score the deliverable an earlier rollout of this task repeat
    # persisted, or answer 404 when there is none.
    reuse_cached_deliverable: bool = False
    # Preserve multistage identity through /verify so the incrementally tagged output remains auditable.
    stage_index: Optional[int] = None
    expected_final_stage_index: Optional[int] = None
    expected_stage_row_count: Optional[int] = None
    accepted_stage_row_count: Optional[int] = None
    ng_task_index: Optional[int] = Field(default=None, alias="_ng_task_index", exclude_if=lambda value: value is None)
    ng_rollout_index: Optional[int] = Field(
        default=None, alias="_ng_rollout_index", exclude_if=lambda value: value is None
    )
    ng_attempt_index: Optional[int] = Field(
        default=None, alias="_ng_attempt_index", exclude_if=lambda value: value is None
    )


# The reference model has no deliverable for this task, so no battle can be
# scored. An infrastructure gap, not a model outcome. Kept here rather than in
# nemo_gym: the class name is GDPVal vocabulary.
REFERENCE_MISSING_FAILURE_CLASS = "reference_missing"
EVAL_MISSING_FAILURE_CLASS = "eval_missing"
# Sandbox rendering is on, so the server converts nothing, and a reference deliverable has an Office file without a
# PDF. Judging would show the judge an empty reference; the reference set needs its PDFs.
REFERENCE_UNRENDERED_FAILURE_CLASS = "reference_unrendered"
TRANSPORT_INELIGIBLE_FAILURE_CLASS = "transport_ineligible"
PERMANENT_JUDGE_ERROR_FAILURE_CLASS = "permanent_judge_error"


def _gdpval_failure(failure_class: str, *, terminal: bool = False, reason: str | None = None) -> dict[str, Any]:
    """Route a GDPVal-specific failure to the failures file as a masked sample.

    A terminal one is an omission under the stage's coverage floors and is not retried. A multi-stage resume judges
    again only the classes the orchestrator lists as reverifiable.
    """
    failure = {NG_FAILURE_CLASS_KEY: failure_class, "failure_kind": f"gdpval:{failure_class}", "mask_sample": True}
    if terminal:
        failure[NG_TERMINAL_KEY] = True
    if reason is not None:
        failure["failure_reason"] = reason
    return failure


def _permanent_judge_failure(
    body: "GDPValVerifyRequest", verify_mode: str, judge_response: Dict[str, Any]
) -> "GDPValVerifyResponse":
    """A masked terminal failure for a payload the judge will refuse every time (too large, context exceeded)."""
    return GDPValVerifyResponse(
        **body.model_dump(),
        reward=0.0,
        verify_mode=verify_mode,
        judge_response=judge_response,
        **_gdpval_failure(PERMANENT_JUDGE_ERROR_FAILURE_CLASS, terminal=True),
    )


# The agent ran out of wall time: the model's result, with no deliverable to judge. The row is not masked. In comparison
# mode it is scored as a loss against every reference (`_no_deliverable_loss`), so it stays in the denominator and the
# Elo fit; in rubric mode it is a zero. It keeps no outcome action, so recovery still runs a timeout whose window held a
# server-side fault again (`is_infrastructure_agent_timeout`) and settles a clean one as the model's final result.
_AGENT_TIMEOUT = {
    "failure_kind": AGENT_TIMEOUT,
    "failure_outcome_attribution": FailureClass.MODEL,
    "failure_reason": "The agent ran out of wall time before it delivered",
}

# The ``judge_response.manual_imputation`` values of a row scored as a loss without a judgment.
_IMPUTED_LOSS_KINDS = frozenset({"eval_missing_as_loss", "model_failure_as_loss"})

# The rubric judge's submission text for collected files that hold no extractable text.
_NO_READABLE_SUBMISSION_TEXT = "[The submitted files contain no readable text.]"

# Stop reasons the agent reports when the model itself ended the run without a deliverable.
_MODEL_STOP_FAILURE_KINDS = {
    "context_limit": MODEL_CONTEXT_LIMIT,
    "max_iterations": AGENT_LIMIT,
    "max_turns": AGENT_LIMIT,
}


def _model_stop_failure(body: "GDPValVerifyRequest") -> Optional[Dict[str, Any]]:
    """The row fields of a run the model ended itself (context or turn limit); None for any other stop."""
    kind = _MODEL_STOP_FAILURE_KINDS.get((body.response.metadata or {}).get("stop_reason"))
    if kind is None:
        return None
    return {
        "failure_kind": kind,
        "failure_outcome_action": OutcomeAction.COUNT_AS_ZERO,
        "failure_outcome_attribution": FailureClass.MODEL,
        "failure_reason": f"The agent stopped without a deliverable ({kind})",
    }


# judge_deliverables=false saves the deliverables without judging them, so the row is masked under this kind.
JUDGING_DISABLED = "gdpval:judging_disabled"


# Recovered by `gym eval reverify --judge-failed-only`, which judges the persisted deliverable again.
_JUDGE_FAILED = {NG_FAILURE_CLASS_KEY: JUDGE_FAILED, "failure_kind": JUDGE_FAILED, "mask_sample": True}


class TransportIneligibleError(ValueError):
    """Every judge was excluded by deterministic media/transport eligibility."""


class GDPValVerifyResponse(GDPValVerifyRequest, BaseVerifyResponse):
    # Underscore-prefixed harness keys (``_ng_failure_class``,
    # ``_ng_failure_terminal``) cannot be declared as pydantic fields, and the
    # default ``extra="ignore"`` drops them silently -- a verify response that
    # tried to stamp a failure class was serialised without it.
    model_config = ConfigDict(extra="allow")

    verify_mode: Literal["rubric", "comparison"] = "rubric"
    judge_response: Optional[Dict[str, Any]] = None
    # Majority-decision flags across all (ref_repeat × trial) judge votes —
    # kept for back-compat with older verify responses (still bool-valued).
    win: Optional[bool] = None
    loss: Optional[bool] = None
    tie: Optional[bool] = None
    # Raw judge vote counts aggregated over every reference (model × repeat ×
    # trial). ``aggregate_metrics`` prefers these so the win rate reflects all
    # comparisons rather than treating each verify call as a single vote.
    total_wins: Optional[int] = None
    total_losses: Optional[int] = None
    total_ties: Optional[int] = None
    # Per-reference-model vote breakdown for multi-reference comparison mode.
    # Maps reference id -> {wins, losses, ties, reference_elo, ref_repeat_count}.
    # ``aggregate_metrics`` uses these to build the per-reference battle table
    # that the anchored Bradley-Terry MLE is fit over.
    per_reference: Optional[Dict[str, Dict[str, Any]]] = None


@dataclass
class _TaskSession:
    episode_id: EpisodeId
    task_id: TaskId
    # The repeat directory's key (persisted_layout.repeat_key_from_rollout_id).
    repeat: str
    sandbox: Optional[AsyncSandbox]
    reference_dir: Path
    # The finish or abandon_task_finish call the agent made.
    finish_call: Optional[Dict[str, Any]] = None
    deliverables_dir: Optional[str] = None


async def resolve_deliverables(
    server: "GDPValResourcesServer", request: Request, body: GDPValVerifyRequest
) -> Tuple[GDPValVerifyRequest, Optional[Dict[str, Any]]]:
    """The request with the deliverables to judge, or the masked fields of a row that cannot be judged."""
    if (body.response.metadata or {}).get("stop_reason") == "wall_time":
        return body, {"reward": 0.0, **_AGENT_TIMEOUT}
    session = server._sessions.get(request.session.get(SESSION_ID_KEY))
    if session is not None:
        body = body.model_copy(update={"deliverables_dir": await server._collect_deliverables(session)})
    elif body.reuse_cached_deliverable and body.deliverables_dir is None:
        body = body.model_copy(update={"deliverables_dir": server._cached_deliverables_dir(body)})
    elif body.deliverables_dir is None:
        # A session that is gone (a restart, a checkpoint restore) took its files with it, and judging the
        # transcript alone would score the agent as if it had submitted nothing.
        return body, dict(
            lost_session_verification("No live GDPVal session and no deliverables_dir: there is nothing to judge")
        )
    if not server.config.judge_deliverables:
        return body, {
            "reward": 0.0,
            "mask_sample": True,
            "failure_kind": JUDGING_DISABLED,
            "failure_reason": "judge_deliverables is false, so the deliverables were saved without judging",
        }
    return body, None


class GDPValResourcesServer(SimpleResourcesServer):
    # Its judge calls go through an external SDK client that notes no model request.
    grading_may_use_uninstrumented_model = True

    config: GDPValResourcesServerConfig

    # The agent's working directory in the task sandbox, ``WORKDIR`` when None; a server whose image starts elsewhere sets it.
    _sandbox_workdir: ClassVar[Optional[str]] = None

    def model_post_init(self, context: Any) -> None:
        if self.config.persist_deliverables_dir is None:
            self.config.persist_deliverables_dir = str(
                persisted_layout.default_root(self._global_config().get("output_jsonl_fpath"))
            )
        self._judge_prompt_fpath: str = self.config.judge_prompt_template_fpath or _DEFAULT_JUDGE_PROMPT_FPATH
        self._judge_telemetry = JudgeTelemetrySink(self.config.judge_telemetry_output_dir)
        self._tavily = TavilySearch(api_keys=self.config.tavily_api_key, max_sweeps=self.config.tavily_max_sweeps)
        self._web_domains, self._web_url_substrings = load_web_exclusions(
            self.config.web_exclusions_fpath or _DEFAULT_WEB_EXCLUSIONS_FPATH
        )
        if self.config.num_workers not in (None, 1):
            raise ValueError("GDPVal sessions are process-local and require num_workers=1")
        self._sessions: Dict[str, _TaskSession] = {}
        # Sessions whose seed failed and whose sandbox did not stop; the session's close or the shutdown stops them.
        self._failed_seeds: dict[str, _TaskSession] = {}
        # (task_id, repeat) of the persisted directory each live session will write, to the session holding it.
        self._claimed_directories: Dict[Tuple[str, str], str] = {}
        self._locks = ResourcesSessionLocks()
        self._fences: ResourcesSessionFences[EpisodeId] = ResourcesSessionFences(
            self.config.session_close_retry_window_seconds
        )
        # Normalize the reference-model set: prefer the multi-reference
        # ``reference_models`` mapping; fall back to the legacy single-reference
        # fields (treated as a single reference id ``"reference"``).
        self._references: Dict[str, ReferenceModelConfig] = {}
        if self.config.reward_mode == "comparison":
            if self.config.reference_models:
                self._references = dict(self.config.reference_models)
            elif self.config.reference_deliverables_dir:
                self._references = {
                    "reference": ReferenceModelConfig(
                        deliverables_dir=self.config.reference_deliverables_dir,
                        elo=self.config.reference_elo,
                    )
                }
            else:
                raise ValueError(
                    "reward_mode=comparison requires reference_deliverables_dir or reference_models to be set"
                )
        reference_cache_dir = Path(
            self.config.reference_cache_dir or Path(tempfile.gettempdir()) / "gdpval-reference-cache"
        )
        self._s3_references = S3ReferenceCache(reference_cache_dir)
        if self.config.libreoffice_command is not None:
            from resources_servers.gdpval.setup_libreoffice import ensure_libreoffice

            # Also probe where /verify persists the deliverables it converts: a command that cannot see that
            # directory fails the first conversion attempt of every Office file.
            persist_dir = self.config.persist_deliverables_dir
            probe_dirs = [Path(persist_dir)] if persist_dir else []
            # /verify also converts reference deliverables in place.
            for ref_id, ref in self._references.items():
                if is_s3_uri(ref.deliverables_dir):
                    # Downloaded per task at /verify into the cache, which the server owns and converts in.
                    probe_dirs.append(reference_cache_dir)
                    continue
                ref_dir = Path(ref.deliverables_dir)
                if not ref_dir.is_dir():
                    raise RuntimeError(f"Reference {ref_id!r}: deliverables_dir {ref_dir} is not a directory")
                if os.access(ref_dir, os.W_OK):
                    probe_dirs.append(ref_dir)
                else:
                    LOGGER.info(
                        "Not probing reference %r: the server cannot write %s, so its Office files need PDFs already",
                        ref_id,
                        ref_dir,
                    )
            probe_dirs = list(dict.fromkeys(probe_dirs))
            if not ensure_libreoffice(self.config.libreoffice_command, probe_dirs=probe_dirs):
                raise RuntimeError(
                    f"libreoffice_command {self.config.libreoffice_command} failed its startup check "
                    "(--version and a probe conversion); the warning above gives the cause. The command must see "
                    "persist_deliverables_dir, the reference deliverables and the temp directory at the same paths, "
                    'and must not leave files that the server cannot delete. See "Office to PDF conversion" in '
                    "resources_servers/gdpval/README.md."
                )
        elif self.config.preconvert_office_to_pdf and self.config.sandbox_libreoffice_command is None:
            from resources_servers.gdpval.setup_libreoffice import ensure_libreoffice

            if not ensure_libreoffice() and self.config.reward_mode == "comparison":
                raise RuntimeError(
                    "preconvert_office_to_pdf=True and reward_mode='comparison' but libreoffice "
                    "could not be ensured on the host. Office deliverables would reach the multimodal "
                    "judge as filename-only stubs, biasing the win rate. Install libreoffice in the "
                    "deployment container, or set preconvert_office_to_pdf=false to opt out."
                )
        super().model_post_init(context)

    @property
    def _renders_only_in_sandbox(self) -> bool:
        # Without a libreoffice_command, sandbox rendering means the server never runs LibreOffice in comparison mode,
        # even when the host has it: that is what keeps model-written files away from it.
        return self.config.sandbox_libreoffice_command is not None and self.config.libreoffice_command is None

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        parent_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            try:
                async with parent_lifespan(app) as maybe_state:
                    yield maybe_state
            finally:
                await self.shutdown()

        app.router.lifespan_context = lifespan
        app.post("/finish", description=FINISH_TOOL_DESCRIPTION)(self.finish)
        app.post("/abandon_task_finish", description=ABANDON_TASK_FINISH_TOOL_DESCRIPTION)(self.abandon_task_finish)
        app.post("/web_search", description=WEB_SEARCH_TOOL_DESCRIPTION)(self.web_search)
        app.post("/fetch_web_page", description=FETCH_WEB_PAGE_TOOL_DESCRIPTION)(self.fetch_web_page)
        return app

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> ResourcesSeedSessionResponse:
        session_id = body.resources_session_id
        # The cookie is set only on success: a refusal's reply passes through the session middleware too, and must
        # not hand the caller a cookie for a session that another episode holds.
        async with self._locks.locked(session_id):
            self._fences.raise_if_fenced(session_id)
            session = self._sessions.get(session_id)
            if session is not None:
                if (session.episode_id, session.task_id) != (body.episode_id, body.task_id):
                    raise ResourcesSessionConflictError(
                        "resources_session_id is already bound to another episode or task"
                    )
                request.session[SESSION_ID_KEY] = session_id
                return await self._seed_response(session_id, session)
            # A seed never replaces a failed seed's sandbox that still runs, so no sandbox is left without an owner,
            # and only the failed seed's own episode and task may stop it.
            failed_seed = self._failed_seeds.get(session_id)
            if failed_seed is not None and (failed_seed.episode_id, failed_seed.task_id) != (
                body.episode_id,
                body.task_id,
            ):
                raise ResourcesSessionConflictError("resources_session_id is already bound to another episode or task")
            await self._release_failed_seed(session_id)
            try:
                task = TaskData.model_validate(body.task_data)
            except ValidationError as error:
                raise ResourcesSeedRejectedError(f"task_data is not a GDPVal task: {error}") from error
            if body.task_id.task_id != task.task_id:
                raise ResourcesSeedRejectedError("TaskId does not match the GDPVal task_id")
            repeat = persisted_layout.repeat_key_from_rollout_id(body.episode_id.rollout_id)
            directory = (task.task_id, repeat)
            owner = self._claimed_directories.get(directory)
            if owner is not None:
                raise ResourcesSessionConflictError(
                    f"Session {owner} already holds task {task.task_id} repeat {repeat}; "
                    "a second live session would overwrite its deliverables",
                )
            self._claimed_directories[directory] = session_id
            reference_dir = Path(tempfile.mkdtemp(prefix="gdpval_ref_files_"))
            try:
                reference_files = await self._download_reference_files(task, reference_dir)
                sandbox = await start_task_sandbox(
                    self.config.sandbox_provider,
                    self.config.sandbox_config,
                    task_id=task.task_id,
                    workdir=self._sandbox_workdir,
                )
            except BaseException:
                self._claimed_directories.pop(directory, None)
                shutil.rmtree(reference_dir, ignore_errors=True)
                raise
            session = _TaskSession(body.episode_id, body.task_id, repeat, sandbox, reference_dir)
            # The session holds the sandbox from here, so a failed upload or reply stops it on the same path.
            try:
                await stage_reference_files(sandbox, reference_dir, reference_files, self._sandbox_workdir)
                response = await self._seed_response(session_id, session)
            except BaseException:
                self._claimed_directories.pop(directory, None)
                try:
                    await self._release(session)
                except Exception:
                    self._failed_seeds[session_id] = session
                    LOGGER.exception("Failed to stop the sandbox of a failed GDPVal seed for session %s", session_id)
                raise
            self._sessions[session_id] = session
            request.session[SESSION_ID_KEY] = session_id
            return response

    async def _download_reference_files(self, task: TaskData, reference_dir: Path) -> List[str]:
        # The prompt lists every reference file, so a task without all of them cannot start.
        expected = [path.lstrip("/") for path in task.reference_files or []]
        downloaded = await asyncio.to_thread(
            download_reference_files, task.reference_files or [], task.reference_file_urls or [], reference_dir
        )
        missing = sorted(set(expected) - set(downloaded))
        if missing:
            raise RuntimeError(f"Could not download the reference files {missing} of task {task.task_id}")
        return downloaded

    async def _seed_response(self, session_id: str, session: _TaskSession) -> ResourcesSeedSessionResponse:
        return ResourcesSeedSessionResponse(
            resources_session_id=session_id,
            sandbox_access=SandboxAccess(
                connection=DirectSandboxConnection(
                    provider_config_ref=self.config.sandbox_provider,
                    descriptor=await session.sandbox.serialize(),
                ),
                workdir=self._sandbox_workdir or WORKDIR,
            ),
        )

    async def close_resources_session(
        self, request: Request, body: ResourcesCloseSessionRequest
    ) -> ResourcesCloseSessionResponse:
        session_id = body.resources_session_id
        async with self._locks.locked(session_id):
            fenced_episode = self._fences.get(session_id)
            failed_seed = self._failed_seeds.get(session_id)
            if failed_seed is not None and failed_seed.episode_id != body.episode_id:
                raise ResourcesSessionConflictError("episode_id does not match the seeded resources session")
            await self._release_failed_seed(session_id)
            if fenced_episode is None:
                session = self._sessions.get(session_id)
                if session is not None:
                    if session.episode_id != body.episode_id:
                        raise ResourcesSessionConflictError("episode_id does not match the seeded resources session")
                    try:
                        await self._release(session)
                    finally:
                        # A failed stop must not hold the directory: every later seed of it would get a terminal 409.
                        self._claimed_directories.pop((session.task_id.task_id, session.repeat), None)
                    del self._sessions[session_id]
                self._fences.fence(session_id, body.episode_id)
            elif fenced_episode != body.episode_id:
                raise ResourcesSessionConflictError("episode_id does not match the closed resources session")
        request.session.pop(SESSION_ID_KEY, None)
        return ResourcesCloseSessionResponse(resources_session_id=session_id)

    async def _release(self, session: _TaskSession) -> None:
        if session.sandbox is not None:
            await session.sandbox.stop()
            session.sandbox = None
        # Shielded like the stop, so a close that a disconnect cancels still removes the reference files and then,
        # with no await left, its record and fence; otherwise a re-seed would find a record without a sandbox.
        with anyio.CancelScope(shield=True):
            await asyncio.to_thread(shutil.rmtree, session.reference_dir, ignore_errors=True)

    async def shutdown(self) -> None:
        for session_id, session in list(self._sessions.items()):
            try:
                await self._release(session)
            except Exception:
                LOGGER.exception("Failed to stop the sandbox of GDPVal session %s", session_id)
        self._sessions.clear()
        for session_id in list(self._failed_seeds):
            try:
                await self._release_failed_seed(session_id)
            except Exception:
                LOGGER.exception("Failed to stop the sandbox of failed GDPVal seed %s", session_id)
        self._failed_seeds.clear()
        self._claimed_directories.clear()

    async def _release_failed_seed(self, session_id: str) -> None:
        """Stop the sandbox a failed seed of ``session_id`` left running; it stays tracked until its stop succeeds."""
        session = self._failed_seeds.get(session_id)
        if session is not None:
            await self._release(session)
            del self._failed_seeds[session_id]

    def _cached_deliverables_dir(self, body: GDPValVerifyRequest) -> str:
        directory = persisted_layout.repeat_dir(
            self.config.persist_deliverables_dir, body.task_id, body.ng_rollout_index or 0
        )
        marker = directory / persisted_layout.FINISH_PARAMS_FILE
        comparison = self.config.reward_mode == "comparison"
        strict = comparison and self.config.strict_comparison_trials
        finished = stat.S_ISREG(persisted_layout.file_mode(marker)) if strict else marker.is_file()
        if finished:
            if any(is_deliverable(path) for path in directory.iterdir()):
                return str(directory)
            # A 404 redispatches the policy. When reusing a comparison, preserve a recorded empty
            # submission, but never treat the loss of a file the agent actually submitted as an empty answer.
            if comparison and body.stage_index is not None:
                finish = json.loads(marker.read_bytes())
                if finish is None or (isinstance(finish, dict) and "reason" in finish and not finish.get("paths")):
                    return str(directory)
        raise HTTPException(status_code=404, detail=f"No cached deliverable at {directory}")

    def _get_session(self, request: Request) -> _TaskSession:
        session = self._sessions.get(request.session.get(SESSION_ID_KEY))
        if session is None:
            raise ResourcesSessionLostError("No seeded GDPVal session for this request")
        return session

    async def finish(self, request: Request, body: FinishRequest) -> str:
        session = self._get_session(request)
        if session.sandbox is None:
            raise ResourcesSessionConflictError("The task sandbox is no longer available")
        missing = await missing_files(session.sandbox, body.paths, self._sandbox_workdir)
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"ERROR: Files do not exist: {missing}. Verify paths and ensure files were saved.",
            )
        session.finish_call = {"tool": "finish", **body.model_dump()}
        return body.reason

    async def abandon_task_finish(self, request: Request, body: AbandonTaskFinishRequest) -> str:
        self._get_session(request).finish_call = {"tool": "abandon_task_finish", **body.model_dump()}
        return body.reason

    def _web_guard(self, request: Request) -> WebGuard:
        # A call outside a seeded session still gets the pattern guard, just without a task id.
        session = self._sessions.get(request.session.get(SESSION_ID_KEY))
        return WebGuard(
            self.config.blocked_web_patterns,
            session.task_id.task_id if session else None,
            self._web_domains,
            self._web_url_substrings,
        )

    async def web_search(self, request: Request, body: WebSearchRequest) -> str:
        guard = self._web_guard(request)
        if guard.blocks(body.query):
            return f"<error>{BLOCKED_MESSAGE}</error>"
        async with web_client() as client:
            return await self._tavily.search(body.query, client, guard)

    async def fetch_web_page(self, request: Request, body: FetchWebPageRequest) -> str:
        guard = self._web_guard(request)
        async with web_client() as client:
            client.event_hooks["request"].append(guard.check_request)
            return await fetch_web_page(body.url, client)

    async def _collect_deliverables(self, session: _TaskSession) -> str:
        # The first /verify of a session copies the files out and stops the sandbox; later ones rescore them.
        if session.deliverables_dir is None:
            task_dir = persisted_layout.repeat_dir(
                self.config.persist_deliverables_dir, session.task_id.task_id, session.repeat
            )
            await collect_deliverables(
                session.sandbox,
                session.finish_call,
                session.reference_dir,
                task_dir,
                self._sandbox_workdir,
                render_libreoffice_command=self.config.sandbox_libreoffice_command,
                render_budget_s=self.config.sandbox_render_budget_s,
            )
            await self._release(session)
            session.deliverables_dir = str(task_dir)
        return session.deliverables_dir

    def _effective_panel(self) -> List[JudgePanelMember]:
        """The panel to grade with — always a non-empty list of members.

        A single judge is just the degenerate case: when ``judge_panel`` is unset
        we synthesize a one-member panel from the legacy single-judge fields
        (``judge_model_server`` + ``judge_responses_create_params_overrides``), so
        every code path downstream is panel-based.
        """
        if self.config.judge_panel:
            return self.config.judge_panel
        # Degenerate 1-member panel: inherit the legacy create-params overrides
        # (model/api_key are split out during resolution, the rest become the
        # member's reasoning/generation knobs). The single judge inherits the
        # server-level per-modality media flags so routing / the missing-video
        # check treat a self-hosted MiniMax-M3 judge as video-capable (but not
        # audio-capable).
        return [
            JudgePanelMember(
                create_params_overrides=dict(self.config.judge_responses_create_params_overrides or {}),
                handles_audio=self.config.judge_handles_audio,
                handles_video=self.config.judge_handles_video,
            )
        ]

    def _resolve_judges(self) -> List[ResolvedJudge]:
        """Resolve the (always non-empty) panel to concrete upstream coordinates.

        Every judge — including the single-judge special case (see
        :meth:`_effective_panel`) — is resolved through this one loop. Members may
        share ``judge_model_server`` (differing only by model + reasoning) or
        point at their own ``model_server``. Per-member ``model`` / ``api_key``
        fall back to the legacy ``judge_responses_create_params_overrides`` then to
        sane defaults.
        """
        legacy_overrides = dict(self.config.judge_responses_create_params_overrides or {})

        def _url(server: ModelServerRef) -> str:
            return get_server_url(server.name) + "/v1"

        judges: List[ResolvedJudge] = []
        for i, member in enumerate(self._effective_panel()):
            server = member.model_server or self.config.judge_model_server
            overrides = dict(member.create_params_overrides or {})
            model = member.model or overrides.pop("model", None) or legacy_overrides.get("model", "judge")
            api_key = overrides.pop("api_key", None) or legacy_overrides.get("api_key", "sk-dummy")
            judges.append(
                ResolvedJudge(
                    name=member.name or model or f"judge_{i}",
                    base_url=_url(server),
                    model=model,
                    api_key=api_key,
                    create_overrides=overrides or None,
                    weight=member.weight,
                    handles_audio=member.handles_audio,
                    handles_video=member.handles_video,
                    media_mode=member.media_mode or self.config.judge_media_mode,
                    max_native_pdf_pages=member.max_native_pdf_pages,
                    max_native_pdf_documents=member.max_native_pdf_documents,
                    max_native_pdf_bytes=member.max_native_pdf_bytes,
                    max_native_pdf_bytes_per_document=member.max_native_pdf_bytes_per_document,
                    max_image_base64_bytes=member.max_image_base64_bytes,
                    max_total_image_base64_bytes=member.max_total_image_base64_bytes,
                    max_video_files=member.max_video_files,
                    raster_dpi_tiers=tuple(member.raster_dpi_tiers),
                    max_serialized_request_bytes=member.max_serialized_request_bytes,
                    input_usd_per_mtok=member.input_usd_per_mtok,
                    cached_input_usd_per_mtok=member.cached_input_usd_per_mtok,
                    output_usd_per_mtok=member.output_usd_per_mtok,
                )
            )
        # Transport routing (needed/sections_by_judge, per-judge receipts, and
        # vote pooling) all key on the resolved name. Two members collapsing to
        # one name would silently send one judge the other's payload
        # representation and merge their votes.
        names = [judge.name for judge in judges]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                "judge panel members must resolve to unique names (set an explicit "
                f"'name' on members sharing a model): duplicates={duplicates}"
            )
        return judges

    @staticmethod
    def _judge_usage_summary(
        per_judge_usage: Dict[str, Dict[str, Any]], resolved_judges: List[ResolvedJudge]
    ) -> Dict[str, Any]:
        prices = {judge.name: judge for judge in resolved_judges}
        total = empty_usage()
        estimates: List[Optional[float]] = []
        per_judge: Dict[str, Dict[str, Any]] = {}
        for name, usage in per_judge_usage.items():
            merge_usage(total, usage)
            judge = prices.get(name)
            estimate = (
                estimated_cost_usd(
                    usage,
                    input_usd_per_mtok=judge.input_usd_per_mtok,
                    cached_input_usd_per_mtok=judge.cached_input_usd_per_mtok,
                    output_usd_per_mtok=judge.output_usd_per_mtok,
                )
                if judge is not None
                else None
            )
            estimates.append(estimate)
            per_judge[name] = {**usage, **({"estimated_cost_usd": estimate} if estimate is not None else {})}
        if estimates and all(estimate is not None for estimate in estimates):
            total["estimated_cost_usd"] = sum(estimates)
        return {"per_judge": per_judge, "total": total}

    def _route_media_judges(
        self, judges: List[ResolvedJudge], *, task_id: str, modalities: Set[str], label: str
    ) -> Tuple[List[ResolvedJudge], bool, bool]:
        """Route a media-bearing task to capable judges, per modality.

        *modalities* is the subset of ``{"audio", "video"}`` the task carries.

        Routing prefers judges that can read EVERY modality present, so an
        audio+video (or audio-only) task lands on a fully-capable member (e.g.
        Gemini) when one exists. When no single judge covers everything, the two
        modalities are handled with different strictness:

        - **Video** is guarded: the panel is narrowed to the video-capable
          member(s). If NONE can read video, grading it with a video-blind judge
          is unreliable, so this warns and keeps the panel
          (``on_missing_av_judge="warn"``, default) or raises (``"error"``).
        - **Audio** is best-effort: if no (routed) judge can read it — the common
          MiniMax-M3 case, which has no audio tower — the audio files are dropped
          downstream with a warning and the rest of the deliverable
          (video/images/text) is still graded. Never fatal.

        Returns ``(routed_judges, audio_capable, video_capable)`` where the
        capability booleans describe the *routed* panel and gate how deliverable
        files are converted for the judge.
        """

        def _reads(judge: ResolvedJudge, modality: str) -> bool:
            return getattr(judge, f"handles_{modality}", False)

        fully_capable = [j for j in judges if all(_reads(j, m) for m in modalities)]
        if fully_capable:
            routed = fully_capable
            if [j.name for j in routed] != [j.name for j in judges]:
                print(
                    f"[gdpval] task {task_id} has {'/'.join(sorted(modalities))} {label}; routing to "
                    f"judge(s) {[j.name for j in routed]} that read those modalities",
                    flush=True,
                )
        else:
            # No single judge covers every modality. Guard video hard; audio is
            # handled leniently below.
            routed = judges
            if "video" in modalities:
                video_judges = [j for j in routed if _reads(j, "video")]
                if video_judges:
                    if [j.name for j in video_judges] != [j.name for j in routed]:
                        print(
                            f"[gdpval] task {task_id} has video {label}; routing to "
                            f"video-capable judge(s) {[j.name for j in video_judges]}",
                            flush=True,
                        )
                    routed = video_judges
                else:
                    msg = (
                        f"task {task_id} has video {label} but no configured judge can read video "
                        f"(panel: {[j.name for j in routed]}). Among frontier judges only Gemini reads "
                        f"video; a self-hosted MiniMax-M3 judge does too (set judge_handles_video=true, "
                        f"or handles_video=true on a panel member). Grading video with a video-blind "
                        f"judge produces meaningless scores."
                    )
                    if self.config.on_missing_av_judge == "error":
                        raise ValueError(f"[gdpval] {msg}")
                    LOGGER.warning("%s Falling back to the full panel — scores for this task are UNRELIABLE.", msg)

        video_capable = any(_reads(j, "video") for j in routed)
        audio_capable = any(_reads(j, "audio") for j in routed)

        if "audio" in modalities and not audio_capable:
            LOGGER.warning(
                "[gdpval] task %s has audio %s but the routed judge(s) %s cannot read audio "
                "(e.g. MiniMax-M3 has no audio tower); audio files will NOT be judged. The rest "
                "of the deliverable (video/images/text) is still graded.",
                task_id,
                label,
                [j.name for j in routed],
            )
        return routed, audio_capable, video_capable

    async def verify(self, request: Request, body: GDPValVerifyRequest) -> GDPValVerifyResponse:
        body, masked = await resolve_deliverables(self, request, body)
        if masked is not None:
            if self.config.reward_mode == "comparison" and not masked.get("mask_sample"):
                return await self._verify_comparison(body, model_failure=masked)
            return GDPValVerifyResponse(**body.model_dump(), verify_mode=self.config.reward_mode, **masked)
        if self.config.reward_mode == "comparison":
            return await self._verify_comparison(body)

        try:
            return await self._verify_rubric(body)
        except Exception as error:
            if not is_permanent_judge_error(error):
                raise
            return _permanent_judge_failure(body, "rubric", {"error": "permanent_judge_error", "detail": repr(error)})

    async def _verify_rubric(self, body: GDPValVerifyRequest) -> GDPValVerifyResponse:
        if not (body.rubric_json or body.rubric_pretty):
            return GDPValVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                verify_mode="rubric",
                judge_response={"scoring_error": "missing_rubric"},
                **_gdpval_failure("missing_rubric", terminal=True),
            )

        directory = Path(body.deliverables_dir) if body.deliverables_dir else None
        if directory is not None and not directory.is_dir():
            # The persisted files are gone (a cleaned persist dir, a reverify on another host). Grading the
            # agent's final message instead would score its claims about files nobody can see.
            return GDPValVerifyResponse(
                **(body.model_dump() | lost_session_verification(f"deliverables_dir {directory} is not a directory")),
                verify_mode="rubric",
            )
        # Collection publishes the finish marker atomically with the submitted files, so a directory with the
        # marker holds the whole submission: its files are graded, never the agent's claims about them. A
        # directory without the marker (a hand-made text deliverable) still falls back to the response text below.
        collected = directory is not None and (directory / persisted_layout.FINISH_PARAMS_FILE).is_file()
        if collected and not any(is_deliverable(path) for path in directory.iterdir()):
            return GDPValVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                verify_mode="rubric",
                judge_response={"manual_imputation": "no_deliverable_as_zero"},
                **(_model_stop_failure(body) or {}),
            )

        judges = self._resolve_judges()
        # Route tasks with audio/video deliverables per modality: video goes to
        # video-capable judge(s) (error/warn when none); audio a judge can't read
        # is dropped downstream with a warning.
        modalities = dir_media_modalities(body.deliverables_dir)
        audio_capable = any(getattr(j, "handles_audio", False) for j in judges)
        video_capable = any(getattr(j, "handles_video", False) for j in judges)
        if modalities:
            judges, audio_capable, video_capable = self._route_media_judges(
                judges, task_id=body.task_id, modalities=modalities, label="deliverables"
            )
        # Seed per task so a rerun samples the same judge(s); the ``rubric`` tag
        # keeps the stream distinct from the comparison path.
        rng = make_rng(self.config.judge_sampling_seed, body.task_id, "rubric")

        deliverable_text = _safe_output_text(body.response)
        deliverable_content_blocks: Optional[List[Dict[str, Any]]] = None
        render: Optional[RubricRender] = None

        if body.deliverables_dir and Path(body.deliverables_dir).is_dir():
            from resources_servers.gdpval.file_reader import (
                convert_deliverables_to_content_blocks,
                read_deliverable_files,
            )

            # Office/PDF text extraction and page rasterization are CPU-bound and
            # can run for seconds on a large deliverable; keep them off the event
            # loop so co-located requests aren't stalled.
            read = await asyncio.to_thread(read_deliverable_files, body.deliverables_dir)
            if read:
                deliverable_text = read
            elif collected:
                # Submitted files with no extractable text (a blank workbook, a scanned PDF): the judge sees the
                # files' renders, if any, and this note, not the agent's description of the files.
                deliverable_text = _NO_READABLE_SUBMISSION_TEXT

            def build_blocks(media_mode: str, render_dpi: int, max_pages: int) -> List[Dict[str, Any]]:
                return convert_deliverables_to_content_blocks(
                    body.deliverables_dir,
                    media_mode=media_mode,
                    render_dpi=render_dpi,
                    max_pages=max_pages,
                    include_text=self.config.judge_pdf_include_text,
                    audio_capable=audio_capable,
                    video_capable=video_capable,
                    libreoffice_command=self.config.libreoffice_command,
                )

            render = RubricRender(
                build=build_blocks,
                media_mode=self.config.judge_media_mode,
                render_dpi=self.config.judge_pdf_render_dpi,
                max_pages=self.config.judge_pdf_max_pages,
                include_text=self.config.judge_pdf_include_text,
                max_images=self.config.judge_max_images_per_request,
            )
            blocks = await asyncio.to_thread(build_blocks, render.media_mode, render.render_dpi, render.max_pages)
            if blocks:
                deliverable_content_blocks = blocks

        task_prompt = body.prompt or ""
        rubric_pretty = body.rubric_pretty or ""

        # Visual scoring when deliverable renders (PDFs/images) are available —
        # the judge model is expected to be multimodal (configured via
        # ``judge_model_server`` in the benchmark YAML). Falls back to text
        # scoring only when no content blocks could be built.
        if self.config.rubric_scoring_mode == "structured":
            from resources_servers.gdpval.scoring import score_with_rubric_structured

            reward, judge_result = await score_with_rubric_structured(
                deliverable_text=deliverable_text,
                rubric_json=body.rubric_json,
                rubric_pretty=rubric_pretty,
                task_prompt=task_prompt,
                judges=judges,
                rng=rng,
                num_trials=self.config.rubric_structured_num_trials,
                formatting_retries=self.config.rubric_structured_formatting_retries,
                deliverable_content_blocks=deliverable_content_blocks,
                include_raw_responses=self.config.persist_raw_judge_responses,
            )
        elif deliverable_content_blocks:
            from resources_servers.gdpval.scoring import score_with_rubric_visual

            reward, judge_result = await score_with_rubric_visual(
                render=render,
                telemetry=self._judge_telemetry,
                telemetry_context={"task_id": body.task_id, "stage_index": body.stage_index},
                deliverable_content_blocks=deliverable_content_blocks,
                rubric_json=body.rubric_json,
                rubric_pretty=rubric_pretty,
                task_prompt=task_prompt,
                judge_prompt_template=self._judge_prompt_fpath,
                judges=judges,
                rng=rng,
                include_raw_responses=self.config.persist_raw_judge_responses,
            )
        else:
            from resources_servers.gdpval.scoring import score_with_rubric

            reward, judge_result = await score_with_rubric(
                deliverable_text=deliverable_text,
                rubric_json=body.rubric_json,
                rubric_pretty=rubric_pretty,
                task_prompt=task_prompt,
                judge_prompt_template=self._judge_prompt_fpath,
                judges=judges,
                rng=rng,
                include_raw_responses=self.config.persist_raw_judge_responses,
            )

        return GDPValVerifyResponse(
            **body.model_dump(),
            reward=float(reward),
            verify_mode="rubric",
            judge_response=judge_result,
            **(_JUDGE_FAILED if _is_invalid_judge_result(judge_result) else {}),
        )

    async def _preconvert_and_log(self, target_dir: Path, *, label: str) -> None:
        from resources_servers.gdpval.preconvert import preconvert_dir_async

        n_ok, n_fail, errors = await preconvert_dir_async(
            target_dir,
            max_concurrent=self.config.preconvert_max_concurrent,
            libreoffice_command=self.config.libreoffice_command,
        )
        if n_ok or n_fail:
            LOGGER.info("preconvert %s: ok=%d fail=%d", label, n_ok, n_fail)
        if n_fail:
            for msg in errors[:5]:
                LOGGER.warning("preconvert %s: %s", label, msg)

    def _no_deliverable_loss(
        self,
        body: GDPValVerifyRequest,
        ref_dirs_by_id: Dict[str, List[Path]],
        ref_errors: Dict[str, List[str]],
        imputation: str,
        failure_fields: Optional[Dict[str, Any]] = None,
    ) -> GDPValVerifyResponse:
        """A row with no deliverable, scored as every comparison trial lost against every reference."""
        per_reference = {
            ref_id: {
                "wins": 0,
                "losses": self.config.num_comparison_trials * len(dirs),
                "ties": 0,
                "reference_elo": self._references[ref_id].elo,
                "ref_repeat_count": len(dirs),
            }
            for ref_id, dirs in ref_dirs_by_id.items()
        }
        total_losses = sum(counts["losses"] for counts in per_reference.values())
        return GDPValVerifyResponse(
            **body.model_dump(),
            reward=0.0,
            verify_mode="comparison",
            judge_response={
                "manual_imputation": imputation,
                "per_reference": per_reference,
                "total_wins": 0,
                "total_losses": total_losses,
                "total_ties": 0,
                "total_judged": total_losses,
                "total_invalid": 0,
                "ref_errors": ref_errors,
            },
            win=False,
            loss=True,
            tie=False,
            total_wins=0,
            total_losses=total_losses,
            total_ties=0,
            per_reference=per_reference,
            **{key: value for key, value in (failure_fields or {}).items() if key != "reward"},
        )

    async def _verify_comparison(
        self, body: GDPValVerifyRequest, *, model_failure: Optional[Dict[str, Any]] = None
    ) -> GDPValVerifyResponse:
        from openai import OpenAI

        from resources_servers.gdpval.comparison import (
            JUDGE_REQUEST_TIMEOUT_SECONDS,
            Judge,
            apply_native_pdf_overflow,
            build_file_section,
            clean_up_paths,
            filter_media_eligible_judges,
            native_pdf_stats,
            plan_native_pdf_overflow,
            preflight_judge_transport,
            preview_trial_judges,
            run_trials,
            task_attempted,
        )

        eval_task_dir = Path(body.deliverables_dir) if body.deliverables_dir else None

        # Optional per-request reference subset (multi-stage ELO). When set, only
        # the named references are judged this call; an unknown id counts as missing.
        requested = body.reference_ids if body.reference_ids is not None else self.config.default_reference_ids
        if requested is None:
            requested = list(self._references)
        active_references = {rid: cfg for rid, cfg in self._references.items() if rid in requested}

        # Resolve, per reference model, the available (attempted) repeat dirs
        # for this task. In strict mode a storage error here or on the eval deliverable raises: a file that could not
        # be checked is not a missing one, which would end as a terminal failure or a scored loss.
        strict = self.config.strict_comparison_trials
        ref_dirs_by_id: Dict[str, List[Path]] = {}
        for ref_id, ref_cfg in active_references.items():
            ref_root = ref_cfg.deliverables_dir
            if is_s3_uri(ref_root):
                ref_root = await self._s3_references.local_root(ref_root, body.task_id)
            ref_task_root = persisted_layout.task_dir(ref_root, body.task_id)
            repeats = persisted_layout.repeat_dirs(ref_task_root, raise_storage_errors=strict)
            dirs = [d for d in repeats if task_attempted(str(d), raise_storage_errors=strict)]
            if dirs:
                ref_dirs_by_id[ref_id] = dirs

        # Strict mode needs every planned comparison, so one missing reference fails the row. It need not raise: a
        # masked row adds no votes to the fit.
        missing = [ref_id for ref_id in requested if ref_id not in ref_dirs_by_id]
        if not ref_dirs_by_id or (missing and strict):
            reason = (
                f"No finished reference deliverable for task {body.task_id} "
                f"from: {', '.join(missing) or 'no reference requested'}"
            )
            print(f"[gdpval] {reason}", flush=True)
            # Not a model outcome: no reference deliverable exists, so no battle
            # can be scored. Stamped as a terminal failure rather than returned
            # as a zero-reward success -- a success row carrying no battle
            # evidence is rejected outright by the non-final-stage coverage gate
            # (_partial_stage_outcome), which no partial_completion setting can
            # relax, so one missing reference file used to kill the whole run.
            # Terminal because retrying cannot make the file appear; as an
            # omission it is then governed by the stage's partial_completion
            # fractions like any other unusable row.
            return GDPValVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                verify_mode="comparison",
                judge_response={"error": "reference_missing"},
                **_gdpval_failure(REFERENCE_MISSING_FAILURE_CLASS, terminal=True, reason=reason),
            )

        # References left out of the row's score, each with why: no deliverable here, or a failed judge call below.
        # With multiple references a single failed matchup must NOT discard the whole rollout — we skip just that
        # (ref × repeat) and keep every reference that judged successfully.
        ref_errors: Dict[str, List[str]] = {ref_id: ["no finished deliverable"] for ref_id in missing}

        if model_failure is not None:
            # The model delivered nothing (it ran out of time): a battle it lost against every reference, never a
            # masked row, so the pairwise fit keeps it.
            return self._no_deliverable_loss(body, ref_dirs_by_id, ref_errors, "model_failure_as_loss", model_failure)

        if eval_task_dir is None or not task_attempted(str(eval_task_dir), raise_storage_errors=strict):
            print(f"[gdpval] eval deliverable missing for task {body.task_id}", flush=True)
            model_stop = _model_stop_failure(body)
            if model_stop is not None:
                return self._no_deliverable_loss(body, ref_dirs_by_id, ref_errors, "model_failure_as_loss", model_stop)
            if (
                self.config.count_eval_missing_as_loss
                and body.stage_index == 1
                and body.task_id in self.config.missing_eval_task_ids
            ):
                return self._no_deliverable_loss(body, ref_dirs_by_id, ref_errors, "eval_missing_as_loss")
            if self.config.strict_comparison_trials:
                raise RuntimeError(f"strict comparison trial contract failed for task {body.task_id}: eval_missing")
            # Terminal for the same reason as reference_missing above: a
            # zero-reward success row carries no battle evidence and is rejected
            # by the coverage gate.
            return GDPValVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                verify_mode="comparison",
                judge_response={"error": "eval_missing"},
                **_gdpval_failure(EVAL_MISSING_FAILURE_CLASS, terminal=True),
            )

        if self.config.preconvert_office_to_pdf and self._renders_only_in_sandbox:
            from resources_servers.gdpval.preconvert import find_convertible_files

            # The sandbox rendered the eval submission; references are judged only from the PDFs they carry.
            unrendered = [
                (ref_id, str(path))
                for ref_id, dirs in ref_dirs_by_id.items()
                for ref_dir in dirs
                for path, _ in find_convertible_files(ref_dir, recursive=False)
            ]
            if unrendered:
                paths = [path for _, path in unrendered]
                reason = (
                    f"Reference Office files without a PDF for task {body.task_id} "
                    f"from: {', '.join(dict.fromkeys(ref_id for ref_id, _ in unrendered))}"
                )
                print(f"[gdpval] {reason}: {paths}", flush=True)
                return GDPValVerifyResponse(
                    **body.model_dump(),
                    reward=0.0,
                    verify_mode="comparison",
                    judge_response={"error": "reference_unrendered", "unrendered": paths},
                    **_gdpval_failure(REFERENCE_UNRENDERED_FAILURE_CLASS, terminal=True, reason=reason),
                )
        elif self.config.preconvert_office_to_pdf:
            await self._preconvert_and_log(eval_task_dir, label=f"eval/{body.task_id}")
            for ref_id, dirs in ref_dirs_by_id.items():
                for ref_dir in dirs:
                    await self._preconvert_and_log(ref_dir, label=f"ref/{ref_id}/{body.task_id}/{ref_dir.name}")

        clean_up_list: List[Path] = []
        # Build the judge panel. Members may share a single proxy server (so we
        # reuse one OpenAI client per distinct upstream) and differ only by model
        # + reasoning settings. run_trials samples one member per trial.
        resolved_judges = self._resolve_judges()
        client_cache: Dict[tuple, Any] = {}

        def _client_for(judge: ResolvedJudge) -> Any:
            key = (judge.base_url, judge.api_key)
            if key not in client_cache:
                client_cache[key] = OpenAI(
                    base_url=judge.base_url,
                    api_key=judge.api_key,
                    timeout=JUDGE_REQUEST_TIMEOUT_SECONDS,
                    # comparison.send_judge_request owns the retry policy; the
                    # SDK default would multiply every explicit attempt by 3.
                    max_retries=0,
                )
            return client_cache[key]

        judges = [
            Judge(
                name=rj.name,
                client=_client_for(rj),
                model=rj.model,
                create_overrides=rj.create_overrides or None,
                weight=rj.weight,
                handles_audio=rj.handles_audio,
                handles_video=rj.handles_video,
                media_mode=rj.media_mode,
                max_native_pdf_pages=rj.max_native_pdf_pages,
                max_native_pdf_documents=rj.max_native_pdf_documents,
                max_native_pdf_bytes=rj.max_native_pdf_bytes,
                max_native_pdf_bytes_per_document=rj.max_native_pdf_bytes_per_document,
                max_image_base64_bytes=rj.max_image_base64_bytes,
                max_total_image_base64_bytes=rj.max_total_image_base64_bytes,
                max_video_files=rj.max_video_files,
                raster_dpi_tiers=rj.raster_dpi_tiers,
                max_serialized_request_bytes=rj.max_serialized_request_bytes,
            )
            for rj in resolved_judges
        ]

        # Route tasks with audio/video files (in the eval submission or any
        # reference) per modality: video to video-capable judge(s) (error/warn
        # when none); audio no judge can read is dropped downstream with a
        # warning. Detection peeks into zips.
        modalities: Set[str] = set(dir_media_modalities(eval_task_dir))
        for dirs in ref_dirs_by_id.values():
            for d in dirs:
                modalities |= dir_media_modalities(d)
        av_routed = bool(modalities)
        audio_capable = any(getattr(j, "handles_audio", False) for j in judges)
        video_capable = any(getattr(j, "handles_video", False) for j in judges)
        if modalities:
            judges, audio_capable, video_capable = self._route_media_judges(
                judges, task_id=body.task_id, modalities=modalities, label="files"
            )

        total_wins = 0
        total_losses = 0
        total_ties = 0
        total_invalid = 0
        # Per-reference-model vote tallies + a flat list of every (ref × repeat)
        # matchup for back-compat with the single-reference judge_response shape.
        per_reference: Dict[str, Dict[str, Any]] = {}
        per_ref_results: List[Dict[str, Any]] = []
        # eval-perspective per-judge tally pooled across every reference × repeat.
        per_judge_totals: Dict[str, Dict[str, int]] = {}
        per_judge_usage: Dict[str, Dict[str, Any]] = {}
        attempted_matchups = 0
        transport_ineligible_matchups = 0
        permanent_error_matchups = 0
        last_error: Optional[Exception] = None
        # Cache each semantic side independently by representation and DPI.
        # Native sections are also the exact source for provider-cap preflight.
        section_cache: Dict[Tuple[str, str, int], List[dict]] = {}

        async def _section(path: Optional[Path], mode: str, render_dpi: int) -> List[dict]:
            key = (str(path) if path is not None else "<none>", mode, render_dpi)
            if key not in section_cache:
                # In raster mode a PDF longer than judge_pdf_max_pages would
                # otherwise carry a DPI-independent truncation marker that
                # excludes the judge at every tier. Render up to the request
                # image budget; genuinely over-budget documents still truncate
                # and are excluded on real caps.
                page_cap = self.config.judge_pdf_max_pages
                if mode == "images_and_text":
                    page_cap = max(page_cap, self.config.judge_max_images_per_request)
                section_cache[key] = await asyncio.to_thread(
                    build_file_section,
                    str(path) if path is not None else None,
                    clean_up_list,
                    media_mode=mode,
                    render_dpi=render_dpi,
                    max_pages=page_cap,
                    include_text=self.config.judge_pdf_include_text,
                    audio_capable=audio_capable,
                    video_capable=video_capable,
                    recursive=bool(
                        self.config.judge_reference_files_recursive and path and path.name == "reference_files"
                    ),
                )
            return section_cache[key]

        def _image_count(*sections: List[dict]) -> int:
            return sum(
                1
                for section in sections
                for block in section
                if block.get("type") == "image_url"
                and str((block.get("image_url") or {}).get("url", "")).startswith("data:image/")
            )

        try:
            # Judge the eval submission against every reference model, and within
            # each model against every available reference repeat. Raw vote
            # counts (not just per-matchup majority) are summed so the win rate
            # averages over reference variance instead of anchoring on one sample.
            for ref_id, dirs in ref_dirs_by_id.items():
                ref_wins = ref_losses = ref_ties = 0
                ref_judged_repeats = 0
                for ref_dir in dirs:
                    refs_root = eval_task_dir if self.config.judge_reference_files_from_eval else ref_dir
                    refs_subdir = refs_root / "reference_files"
                    attempted_matchups += 1
                    # Seed per (task, ref_id, ref_repeat) so judge sampling is
                    # reproducible and each reference subset draws independently —
                    # this makes multi-stage ELO reruns replayable per stage.
                    rng = make_rng(self.config.judge_sampling_seed, body.task_id, ref_id, ref_dir.name)
                    telemetry_context = {
                        "task_id": body.task_id,
                        "stage_index": body.stage_index,
                        "reference_model": ref_id,
                        "reference_repeat": ref_dir.name,
                    }
                    try:
                        matchup_judges = list(judges)
                        media_exclusions: List[Dict[str, Any]] = []
                        render_dpi = self.config.judge_pdf_render_dpi
                        native = {
                            "refs": await _section(
                                refs_subdir if refs_subdir.is_dir() else None,
                                "native_pdf",
                                render_dpi,
                            ),
                            "submission_a": await _section(ref_dir, "native_pdf", render_dpi),
                            "submission_b": await _section(eval_task_dir, "native_pdf", render_dpi),
                        }
                        native_stats = await asyncio.to_thread(native_pdf_stats, *native.values())
                        estimated_images = native_stats["pages"] + _image_count(*native.values())
                        overflow_judges = [
                            judge for judge in matchup_judges if judge.media_mode == "native_pdf_overflow_images"
                        ]
                        overflow_plan: Optional[Dict[str, Any]] = None
                        if overflow_judges:
                            caps = {
                                judge.max_native_pdf_pages
                                for judge in overflow_judges
                                if judge.max_native_pdf_pages is not None
                            }
                            if len(caps) != 1:
                                raise ValueError(f"overflow judges require one explicit native page cap, got {caps}")
                            byte_caps = {
                                judge.max_native_pdf_bytes_per_document
                                for judge in overflow_judges
                                if judge.max_native_pdf_bytes_per_document is not None
                            }
                            if len(byte_caps) != 1:
                                raise ValueError(
                                    f"overflow judges require one explicit native PDF byte cap, got {byte_caps}"
                                )
                            overflow_plan = await asyncio.to_thread(
                                plan_native_pdf_overflow,
                                native,
                                native_page_cap=caps.pop(),
                                native_pdf_bytes_per_document=byte_caps.pop(),
                                image_cap=self.config.judge_max_images_per_request,
                                render_page_cap=self.config.judge_pdf_max_pages,
                            )
                        matchup_judges, media_exclusions = filter_media_eligible_judges(
                            matchup_judges,
                            native_stats=native_stats,
                            estimated_images=estimated_images,
                            image_cap=self.config.judge_max_images_per_request,
                            overflow_plan=overflow_plan,
                        )
                        if not matchup_judges:
                            raise TransportIneligibleError("media routing excluded every judge")

                        sections_by_judge: Dict[str, Dict[str, List[dict]]] = {}
                        transport_receipts: Dict[str, Dict[str, Any]] = {}
                        failed_names: Set[str] = set()
                        # Sampling is replayed from the untouched RNG after any
                        # pre-dispatch exclusion. Only modes that can actually be
                        # sampled are materialized, avoiding needless raster work.
                        while True:
                            active = [judge for judge in matchup_judges if judge.name not in failed_names]
                            if not active:
                                raise TransportIneligibleError("transport preflight excluded every judge")
                            schedule = preview_trial_judges(active, self.config.num_comparison_trials, rng)
                            needed = {judge.name: judge for judge in schedule}
                            new_failure = False
                            for judge_name, judge in needed.items():
                                if judge_name in sections_by_judge or judge_name in failed_names:
                                    continue
                                candidates: List[Tuple[Optional[int], Dict[str, List[dict]]]] = []
                                attempted_preflights: List[Dict[str, Any]] = []
                                if judge.media_mode == "native_pdf":
                                    candidates.append((None, native))
                                elif judge.media_mode == "native_pdf_overflow_images":
                                    if overflow_plan is None:
                                        raise ValueError("overflow mode selected without a plan")
                                    transformed = native
                                    if overflow_plan.get("selected"):
                                        transformed = await asyncio.to_thread(
                                            apply_native_pdf_overflow,
                                            native,
                                            overflow_plan,
                                            render_dpi=render_dpi,
                                            max_pages=self.config.judge_pdf_max_pages,
                                            include_text=self.config.judge_pdf_include_text,
                                        )
                                    candidates.append((render_dpi, transformed))
                                elif judge.media_mode == "images_and_text":
                                    tiers = judge.raster_dpi_tiers or (render_dpi,)
                                    if any(dpi < 36 or dpi > 600 for dpi in tiers):
                                        raise ValueError(f"invalid raster DPI tiers for {judge.name}: {tiers}")
                                    # Build and preflight one tier at a time. A
                                    # 300-page task can allocate tens of MiB per
                                    # tier, so eagerly materializing every tier
                                    # defeats the purpose of adaptive routing.
                                    for dpi in tiers:
                                        candidate_sections = {
                                            "refs": await _section(
                                                refs_subdir if refs_subdir.is_dir() else None,
                                                "images_and_text",
                                                dpi,
                                            ),
                                            "submission_a": await _section(ref_dir, "images_and_text", dpi),
                                            "submission_b": await _section(eval_task_dir, "images_and_text", dpi),
                                        }
                                        receipt = await asyncio.to_thread(
                                            preflight_judge_transport,
                                            judge,
                                            body.prompt or "",
                                            candidate_sections,
                                            telemetry=self._judge_telemetry,
                                            telemetry_context={**telemetry_context, "render_dpi": dpi},
                                        )
                                        receipt["render_dpi"] = dpi
                                        attempted_preflights.append(receipt)
                                        if receipt["eligible"]:
                                            sections_by_judge[judge_name] = candidate_sections
                                            transport_receipts[judge_name] = receipt
                                            break
                                        # Do not retain rejected raster payloads;
                                        # only the small receipt survives.
                                        for path in (
                                            refs_subdir if refs_subdir.is_dir() else None,
                                            ref_dir,
                                            eval_task_dir,
                                        ):
                                            section_cache.pop(
                                                (
                                                    str(path) if path is not None else "<none>",
                                                    "images_and_text",
                                                    dpi,
                                                ),
                                                None,
                                            )
                                else:
                                    raise ValueError(f"unknown judge media mode: {judge.media_mode}")

                                if judge_name in sections_by_judge:
                                    continue
                                for dpi, candidate_sections in candidates:
                                    receipt = await asyncio.to_thread(
                                        preflight_judge_transport,
                                        judge,
                                        body.prompt or "",
                                        candidate_sections,
                                        telemetry=self._judge_telemetry,
                                        telemetry_context={**telemetry_context, "render_dpi": dpi},
                                    )
                                    receipt["render_dpi"] = dpi
                                    attempted_preflights.append(receipt)
                                    if receipt["eligible"]:
                                        sections_by_judge[judge_name] = candidate_sections
                                        transport_receipts[judge_name] = receipt
                                        break
                                if judge_name not in sections_by_judge:
                                    failed_names.add(judge_name)
                                    new_failure = True
                                    media_exclusions.append(
                                        {
                                            "mode": judge.media_mode,
                                            "judges": [judge.name],
                                            "reason": "transport_preflight",
                                            "attempts": attempted_preflights,
                                        }
                                    )
                            if not new_failure:
                                matchup_judges = active
                                break

                        result = await asyncio.to_thread(
                            run_trials,
                            judges=matchup_judges,
                            task_prompt=body.prompt or "",
                            refs=native["refs"],
                            submission_a=native["submission_a"],
                            submission_b=native["submission_b"],
                            sections_by_judge=sections_by_judge,
                            num_trials=self.config.num_comparison_trials,
                            return_raw_responses=self.config.persist_raw_judge_responses,
                            rng=rng,
                            telemetry=self._judge_telemetry,
                            telemetry_context=telemetry_context,
                            transport_by_judge=transport_receipts,
                            # Filled as responses come back, so a matchup that fails keeps what it was billed.
                            usage_by_judge=per_judge_usage,
                        )
                        result["transport_by_judge"] = transport_receipts
                        if media_exclusions:
                            result["media_routing_exclusions"] = media_exclusions
                        if overflow_plan and overflow_plan.get("selected"):
                            result["native_pdf_overflow"] = overflow_plan
                    except Exception as e:  # noqa: BLE001 — isolate per-matchup judge failures
                        last_error = e
                        self._judge_telemetry.emit(
                            "judge_matchup_failed",
                            **telemetry_context,
                            error=classify_judge_error(e, retryable=False),
                        )
                        if isinstance(e, TransportIneligibleError):
                            transport_ineligible_matchups += 1
                        elif is_permanent_judge_error(e):
                            permanent_error_matchups += 1
                        ref_errors.setdefault(ref_id, []).append(f"{ref_dir.name}: {e!r}")
                        print(
                            f"[gdpval] judge failed for task {body.task_id} ref {ref_id}/{ref_dir.name}: {e!r}",
                            flush=True,
                        )
                        continue
                    finally:
                        # Reference-side payloads are matchup-local; only the
                        # eval side repeats across matchups. Evicting the rest
                        # bounds cache residency to one matchup plus the eval
                        # sections instead of every reference x repeat.
                        eval_key_prefix = str(eval_task_dir)
                        for cache_key in [k for k in section_cache if k[0] != eval_key_prefix]:
                            section_cache.pop(cache_key, None)
                    # ``run_trials`` casts submission_a=ref, submission_b=eval, so
                    # ``win_count_b`` is eval wins.
                    ref_wins += result["win_count_b"]
                    ref_losses += result["win_count_a"]
                    ref_ties += result["tie_count"]
                    total_invalid += result.get("invalid_count", 0)
                    ref_judged_repeats += 1
                    # Fold per-judge counts into eval-perspective panel totals
                    # (B=eval, A=ref) so the per-member balance is auditable.
                    for jname, jc in (result.get("per_judge") or {}).items():
                        agg = per_judge_totals.setdefault(
                            jname, {"wins": 0, "losses": 0, "ties": 0, "trials": 0, "invalid_count": 0}
                        )
                        agg["wins"] += jc.get("win_count_b", 0)
                        agg["losses"] += jc.get("win_count_a", 0)
                        agg["ties"] += jc.get("tie_count", 0)
                        agg["trials"] += jc.get("trials", 0)
                        agg["invalid_count"] += jc.get("invalid_count", 0)
                    per_ref_results.append({"ref_id": ref_id, "ref_repeat": ref_dir.name, **result})

                # Only record references that produced at least one valid matchup;
                # a reference whose every repeat failed contributes no votes (and
                # must not appear as a 0/0/0 battle in aggregate_metrics).
                if ref_judged_repeats > 0:
                    per_reference[ref_id] = {
                        "wins": ref_wins,
                        "losses": ref_losses,
                        "ties": ref_ties,
                        "reference_elo": self._references[ref_id].elo,
                        "ref_repeat_count": ref_judged_repeats,
                    }
                    total_wins += ref_wins
                    total_losses += ref_losses
                    total_ties += ref_ties
        finally:
            clean_up_paths(clean_up_list)

        # Every matchup failed → this rollout is genuinely unjudgeable. Surface
        # it as a failure (matches pre-resilience behavior) rather than emitting
        # a fake neutral reward that would pollute the metrics.
        if attempted_matchups > 0 and not per_reference:
            if transport_ineligible_matchups == attempted_matchups:
                # Deterministic eligibility exclusion of every judge on every
                # matchup: retrying the same payload cannot succeed, so a
                # generic 500 would only burn attempts and silently drop the
                # task. Terminal: an omission under the stage's coverage floors.
                return GDPValVerifyResponse(
                    **body.model_dump(),
                    reward=0.0,
                    verify_mode="comparison",
                    judge_response={"error": "transport_ineligible", "ref_errors": ref_errors},
                    **_gdpval_failure(TRANSPORT_INELIGIBLE_FAILURE_CLASS, terminal=True),
                )
            if transport_ineligible_matchups + permanent_error_matchups == attempted_matchups:
                # Every error is one the same payload will hit again, so a retry cannot succeed.
                return _permanent_judge_failure(
                    body,
                    "comparison",
                    {
                        "error": "permanent_judge_error",
                        "ref_errors": ref_errors,
                        # Responses that came back before the errors were billed.
                        "judge_usage": self._judge_usage_summary(per_judge_usage, resolved_judges),
                    },
                )
            # The judge could not grade this deliverable, which says nothing about the model. Raised as a judge
            # failure, it leaves the score as a masked row that keeps the saved answer, and recovery grades that
            # answer again. A bare error would end as an untyped HTTP 500 that reruns the whole episode.
            raise judge_call_failed(
                f"all {attempted_matchups} judge matchup(s) failed for task {body.task_id}; last error: {last_error!r}",
                operation="gdpval.comparison",
            ) from last_error

        total_judged = total_wins + total_losses + total_ties
        strict_failure = _strict_comparison_trial_failure(
            attempted_matchups=attempted_matchups,
            num_trials=self.config.num_comparison_trials,
            total_judged=total_judged,
            total_invalid=total_invalid,
            ref_errors=ref_errors,
        )
        if self.config.strict_comparison_trials and strict_failure is not None:
            raise RuntimeError(f"strict comparison trial contract failed for task {body.task_id}: {strict_failure}")
        if total_wins > total_losses:
            reward = 1.0
        elif total_losses > total_wins:
            reward = 0.0
        else:
            reward = 0.5

        return GDPValVerifyResponse(
            **body.model_dump(),
            reward=reward,
            verify_mode="comparison",
            judge_response={
                "per_reference": per_reference,
                "per_ref_repeat": per_ref_results,
                "total_wins": total_wins,
                "total_losses": total_losses,
                "total_ties": total_ties,
                "total_judged": total_judged,
                "total_invalid": total_invalid,
                "reference_count": len(per_reference),
                # Back-compat: total matchups across all references × repeats.
                "ref_repeat_count": len(per_ref_results),
                # References that were skipped: no deliverable, or a repeat
                # whose judge calls failed. Empty when every matchup succeeded.
                "ref_errors": ref_errors,
                # Multi-judge panel that graded this rollout + the pooled
                # per-member vote tally (eval-perspective).
                "judge_panel": panel_summary(judges),
                "per_judge": per_judge_totals,
                # Token usage and cost of this rollout's judge calls, per judge and in total.
                "judge_usage": self._judge_usage_summary(per_judge_usage, resolved_judges),
                # True when this task's audio/video content forced routing to the
                # AV-capable judge subset (``judge_panel`` above reflects it).
                "av_routed": av_routed,
            },
            win=reward == 1.0,
            loss=reward == 0.0,
            tie=reward == 0.5,
            total_wins=total_wins,
            total_losses=total_losses,
            total_ties=total_ties,
            per_reference=per_reference,
        )

    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        if self.config.reward_mode != "comparison":
            return await super().aggregate_metrics(body)

        from resources_servers.gdpval.comparison import (
            calculate_elo,
            calculate_mle_elo,
            predict_win_rate,
        )

        # Prefer the raw judge vote counts (``total_wins``/``total_losses``/
        # ``total_ties``) when present so the win rate reflects every
        # eval×ref×repeat×trial comparison. Fall back to the bool flags for
        # verify responses produced before this field existed — those count as
        # one vote each.
        def _votes(vr: Dict[str, Any]) -> tuple[int, int, int]:
            tw, tl, tt = vr.get("total_wins"), vr.get("total_losses"), vr.get("total_ties")
            if tw is not None or tl is not None or tt is not None:
                return int(tw or 0), int(tl or 0), int(tt or 0)
            return int(bool(vr.get("win"))), int(bool(vr.get("loss"))), int(bool(vr.get("tie")))

        # Pool a set of verify responses into total win stats + per-reference
        # battle totals (ref_id -> [wins, losses, ties, ref_elo]). Factored out
        # so it can be applied to all rollouts (descriptive metrics) and, for
        # multi-stage runs, to each stage's rollouts independently.
        def _accumulate(verify_responses: List[Dict[str, Any]]) -> tuple[int, int, int, Dict[str, List[Any]]]:
            w_total = l_total = t_total = 0
            ref_totals: Dict[str, List[Any]] = {}
            for vr in verify_responses:
                w, ls, t = _votes(vr)
                w_total += w
                l_total += ls
                t_total += t
                for ref_id, counts in (vr.get("per_reference") or {}).items():
                    entry = ref_totals.setdefault(ref_id, [0, 0, 0, None])
                    entry[0] += int(counts.get("wins", 0) or 0)
                    entry[1] += int(counts.get("losses", 0) or 0)
                    entry[2] += int(counts.get("ties", 0) or 0)
                    if entry[3] is None:
                        # Prefer the ELO from config; fall back to whatever the
                        # verify response recorded at judging time.
                        cfg_ref = self._references.get(ref_id)
                        entry[3] = cfg_ref.elo if cfg_ref is not None else counts.get("reference_elo")
            return w_total, l_total, t_total, ref_totals

        # Fit the anchored Bradley-Terry MLE over a per-reference battle table.
        # Returns ``(eval_elo, normalized_elo, num_references)``; the elos are
        # ``None`` when no reference had both a known anchor ELO and a judged
        # game, or when the MLE could not produce a rating.
        def _fit_mle(ref_totals: Dict[str, List[Any]]) -> tuple[Optional[float], Optional[float], int]:
            stage_battles = [
                (float(ref_elo), rw, rl, rt)
                for (rw, rl, rt, ref_elo) in ref_totals.values()
                if ref_elo is not None and (rw + rl + rt) > 0
            ]
            if not stage_battles:
                return None, None, 0
            fit = calculate_mle_elo(stage_battles)
            if fit is None:
                return None, None, len(stage_battles)
            return fit[0], fit[1], len(stage_battles)

        # Multi-stage runs tag each rollout with the stage that produced it
        # (``stage_index``, stamped by the multi-stage orchestrator). Detect them
        # up front: a task may recur across stages (judged against a different
        # reference subset each time), so the same ``(task_index, rollout_index)``
        # appears once per stage — distinguished only by ``stage_index``.
        staged: Dict[int, List[Dict[str, Any]]] = {}
        expected_stage_row_counts: Dict[int, Set[int]] = {}
        accepted_stage_row_counts: Dict[int, Set[Optional[int]]] = {}
        expected_final_stage_values: Set[int] = set()
        expected_final_stage_rows = 0
        for vr in body.verify_responses:
            stage_index = vr.get("stage_index")
            if stage_index is not None:
                normalized_stage_index = int(stage_index)
                staged.setdefault(normalized_stage_index, []).append(vr)
                expected_stage_row_count = vr.get("expected_stage_row_count")
                if expected_stage_row_count is not None:
                    expected_stage_row_counts.setdefault(normalized_stage_index, set()).add(
                        int(expected_stage_row_count)
                    )
                accepted_stage_row_count = vr.get("accepted_stage_row_count")
                accepted_stage_row_counts.setdefault(normalized_stage_index, set()).add(
                    int(accepted_stage_row_count) if accepted_stage_row_count is not None else None
                )
            expected_final_stage_index = vr.get("expected_final_stage_index")
            if expected_final_stage_index is not None:
                expected_final_stage_values.add(int(expected_final_stage_index))
                expected_final_stage_rows += 1

        expected_stage_declared = bool(expected_final_stage_values)
        expected_stage_consistent = len(expected_final_stage_values) <= 1
        expected_final_stage_index = (
            next(iter(expected_final_stage_values)) if len(expected_final_stage_values) == 1 else None
        )

        # RewardProfiler (the base aggregation) keys rollouts by
        # ``(task_index, rollout_index)`` and rejects duplicates. Multi-stage
        # rollouts collide on that key by design, so feed the base profiler the
        # selected headline stage alone, whose keys are unique, instead of the
        # pooled set. New orchestrators declare ``expected_final_stage_index``;
        # old artifacts retain max-observed-stage behavior for compatibility.
        # If a declared stage is absent, max-observed is used only for the base
        # diagnostic profile — it is never promoted to the comparison headline.
        base_body = body
        if staged:
            base_stage_index = (
                expected_final_stage_index
                if expected_stage_consistent and expected_final_stage_index in staged
                else max(staged)
            )
            base_body = AggregateMetricsRequest(verify_responses=staged[base_stage_index])

        # Pooled (across every stage / reference) win stats — always emitted as
        # descriptive metrics regardless of staging.
        wins, losses, ties, per_ref_totals = _accumulate(list(body.verify_responses))

        judged = wins + losses + ties
        if judged == 0 and not staged:
            return await super().aggregate_metrics(base_body)

        base = await super().aggregate_metrics(base_body)
        # Total win stats (always emitted).
        extra: Dict[str, Any] = {
            "comparison/wins": wins,
            "comparison/losses": losses,
            "comparison/ties": ties,
            "comparison/judged": judged,
        }
        if judged:
            extra["comparison/win_rate"] = (wins + 0.5 * ties) / judged

        # Per-reference win stats (always emitted when present).
        for ref_id, (rw, rl, rt, ref_elo) in per_ref_totals.items():
            r_judged = rw + rl + rt
            # Keep every emitted metric numeric (downstream coerces each metric
            # into a float ``Score``): use 0.0 rather than NaN when unjudged.
            r_win_rate = (rw + 0.5 * rt) / r_judged if r_judged else 0.0
            extra[f"comparison/ref/{ref_id}/wins"] = rw
            extra[f"comparison/ref/{ref_id}/losses"] = rl
            extra[f"comparison/ref/{ref_id}/ties"] = rt
            extra[f"comparison/ref/{ref_id}/judged"] = r_judged
            extra[f"comparison/ref/{ref_id}/win_rate"] = r_win_rate
            if ref_elo is not None:
                extra[f"comparison/ref/{ref_id}/reference_elo"] = ref_elo

        # When stages are present, fit each stage independently. New runs name
        # the required headline stage explicitly; a missing/unfit required stage
        # is degraded and deliberately emits no ``comparison/eval_elo`` rather
        # than silently substituting an earlier or pooled fit. Old artifacts
        # without the expectation field retain max-observed-stage behavior.
        if staged:
            extra["comparison/num_stages"] = len(staged)
            stage_fits: Dict[int, tuple[Optional[float], Optional[float], int]] = {}
            # Per stage, the rows its fit used: judged ones and losses imputed for a missing evaluation.
            stage_fit_rows: Dict[int, int] = {}
            for stage_index in sorted(staged):
                stage_responses = staged[stage_index]
                _, _, _, stage_ref_totals = _accumulate(stage_responses)
                stage_elo, stage_norm, stage_nref = _fit_mle(stage_ref_totals)
                stage_fits[stage_index] = (stage_elo, stage_norm, stage_nref)
                prefix = f"comparison/stage_{stage_index}"
                if stage_elo is not None:
                    extra[f"{prefix}/eval_elo"] = stage_elo
                    extra[f"{prefix}/normalized_elo"] = stage_norm
                extra[f"{prefix}/num_references"] = stage_nref
                extra[f"{prefix}/num_tasks"] = len({vr.get("task_id") for vr in stage_responses})
                imputed, judged_rows = [], []
                for vr in stage_responses:
                    judge_response = vr.get("judge_response")
                    if (
                        isinstance(judge_response, dict)
                        and judge_response.get("manual_imputation") in _IMPUTED_LOSS_KINDS
                    ):
                        imputed.append(vr)
                    elif sum(_votes(vr)) > 0:
                        judged_rows.append(vr)
                extra[f"{prefix}/judged_tasks"] = len({vr.get("task_id") for vr in judged_rows})
                extra[f"{prefix}/judged_votes"] = sum(sum(_votes(vr)) for vr in judged_rows)
                extra[f"{prefix}/imputed_loss_tasks"] = len({vr.get("task_id") for vr in imputed})
                extra[f"{prefix}/imputed_loss_votes"] = sum(_votes(vr)[1] for vr in imputed)
                stage_fit_rows[stage_index] = len(
                    {
                        (vr.get("_ng_task_index", vr.get("task_id")), vr.get("_ng_rollout_index", 0))
                        for vr in judged_rows + imputed
                    }
                )

            headline_stage_index: Optional[int] = None
            headline: Optional[tuple[Optional[float], Optional[float], int]] = None
            if expected_stage_declared:
                extra["comparison/expected_final_stage_declared_rows"] = expected_final_stage_rows
                extra["comparison/expected_final_stage_consistent"] = int(expected_stage_consistent)
                if expected_final_stage_index is not None:
                    extra["comparison/expected_final_stage_index"] = expected_final_stage_index

                final_stage_present = expected_stage_consistent and expected_final_stage_index in staged
                # A lost session's masked sample stays in the stage for coverage, but it holds no measurement, so it
                # is not an observed row when deciding whether the final stage is complete.
                final_stage_rows = [
                    vr
                    for vr in staged.get(expected_final_stage_index, [])
                    if vr.get("failure_kind") not in (SESSION_LOST, SESSION_EXPIRED)
                ]
                observed_final_stage_count = len(
                    {
                        (
                            vr.get("_ng_task_index", vr.get("task_id")),
                            vr.get("_ng_rollout_index", 0),
                        )
                        for vr in final_stage_rows
                    }
                )
                expected_count_values = expected_stage_row_counts.get(expected_final_stage_index, set())
                expected_count_consistent = len(expected_count_values) == 1
                expected_final_stage_count = next(iter(expected_count_values)) if expected_count_consistent else None
                final_stage_complete = (
                    final_stage_present
                    and expected_final_stage_count is not None
                    and observed_final_stage_count == expected_final_stage_count
                )
                # A final stage the orchestrator accepted under its
                # partial-completion policy stamps the accepted row count on
                # every row it kept; the count must match what is observed.
                accepted_count_values = accepted_stage_row_counts.get(expected_final_stage_index, set())
                final_stage_partial_accepted = (
                    final_stage_present
                    and not final_stage_complete
                    and len(accepted_count_values) == 1
                    and next(iter(accepted_count_values)) == observed_final_stage_count
                )
                final_stage_accepted = final_stage_complete or final_stage_partial_accepted
                candidate = stage_fits.get(expected_final_stage_index)
                final_stage_fit = candidate is not None and candidate[0] is not None
                if final_stage_accepted and final_stage_fit:
                    headline_stage_index = expected_final_stage_index
                    headline = candidate
                    if expected_final_stage_count is not None:
                        # The headline ELO covers the final stage's fit rows of the rows that stage planned.
                        extra["metric_coverage/trials"] = stage_fit_rows[expected_final_stage_index]
                        extra["metric_coverage/expected"] = int(expected_final_stage_count)
                extra["comparison/final_stage_present"] = int(final_stage_present)
                extra["comparison/final_stage_complete"] = int(final_stage_complete)
                extra["comparison/final_stage_partial_accepted"] = int(final_stage_partial_accepted)
                extra["comparison/final_stage_fit"] = int(final_stage_fit)
                extra["comparison/final_stage_degraded"] = int(not (final_stage_accepted and final_stage_fit))
                extra["comparison/observed_final_stage_row_count"] = observed_final_stage_count
                extra["comparison/expected_final_stage_row_count_consistent"] = int(expected_count_consistent)
                if expected_final_stage_count is not None:
                    extra["comparison/expected_final_stage_row_count"] = expected_final_stage_count
            else:
                # Backward compatibility for artifacts generated before the
                # expected-stage field was introduced.
                headline_stage_index = max(staged)
                headline = stage_fits[headline_stage_index]
                if headline[0] is None:
                    headline = _fit_mle(per_ref_totals)
                    headline_stage_index = None

            if headline is not None and headline[0] is not None:
                eval_elo, normalized_elo, num_references = headline
                if headline_stage_index is not None:
                    extra["comparison/headline_stage_index"] = headline_stage_index
                extra["comparison/eval_elo"] = eval_elo
                extra["comparison/normalized_elo"] = normalized_elo
                extra["comparison/num_references"] = num_references
                for ref_id, (rw, rl, rt, ref_elo) in per_ref_totals.items():
                    if ref_elo is not None:
                        extra[f"comparison/ref/{ref_id}/predicted_win_rate"] = predict_win_rate(
                            eval_elo, float(ref_elo)
                        )
        else:
            # ELO estimate. With per-reference battles we fit an anchored
            # Bradley-Terry MLE across all references; otherwise fall back to the
            # legacy single-anchor closed form.
            eval_elo, normalized_elo, num_references = _fit_mle(per_ref_totals)
            if eval_elo is not None:
                extra["comparison/eval_elo"] = eval_elo
                extra["comparison/normalized_elo"] = normalized_elo
                # Number of references the MLE was fit over (>1 ⇒ multi-reference
                # Bradley-Terry). All metric values must stay numeric — downstream
                # coerces each into a float ``Score`` — so we encode the method as a
                # count rather than a descriptive string.
                extra["comparison/num_references"] = num_references
                # Predicted (model-implied) win rate vs each reference, useful to
                # eyeball MLE fit against the observed per-reference win rate.
                for ref_id, (rw, rl, rt, ref_elo) in per_ref_totals.items():
                    if ref_elo is not None:
                        extra[f"comparison/ref/{ref_id}/predicted_win_rate"] = predict_win_rate(
                            eval_elo, float(ref_elo)
                        )
            else:
                eval_elo, normalized_elo = calculate_elo((wins + 0.5 * ties) / judged, self.config.reference_elo)
                extra["comparison/eval_elo"] = eval_elo
                extra["comparison/normalized_elo"] = normalized_elo
                extra["comparison/reference_elo"] = self.config.reference_elo
                extra["comparison/num_references"] = 1

        extra.update(_judge_usage_metrics(body.verify_responses))

        merged_agent = {**base.agent_metrics, **extra}
        merged_key = {**base.key_metrics, **extra}
        return AggregateMetrics(
            group_level_metrics=base.group_level_metrics,
            agent_metrics=merged_agent,
            key_metrics=merged_key,
            repeat_level_metrics=base.repeat_level_metrics,
        )


def _judge_usage_metrics(verify_responses: List[Dict[str, Any]]) -> Dict[str, float]:
    """Sum the judge usage of every rollout into ``comparison/judge_usage/...`` metrics.

    Each judge is under ``per_judge/<name>/`` and their sum under ``total/``, so no judge name can
    collide with the total. An estimated cost is reported only when every rollout that used the judge
    carried one, so a partial sum never passes for the whole.
    """
    per_judge: Dict[str, Dict[str, Any]] = {}
    estimates: Dict[str, List[Optional[float]]] = {}
    for vr in verify_responses:
        summary = (vr.get("judge_response") or {}).get("judge_usage") or {}
        for name, usage in (summary.get("per_judge") or {}).items():
            merge_usage(per_judge.setdefault(name, empty_usage()), usage)
            estimates.setdefault(name, []).append(usage.get("estimated_cost_usd"))
    if not per_judge:
        return {}
    total = empty_usage()
    metrics: Dict[str, float] = {}
    for name, usage in per_judge.items():
        merge_usage(total, usage)
        for field, value in usage.items():
            metrics[f"comparison/judge_usage/per_judge/{name}/{field}"] = value
        if all(estimate is not None for estimate in estimates[name]):
            metrics[f"comparison/judge_usage/per_judge/{name}/estimated_cost_usd"] = sum(estimates[name])
    for field, value in total.items():
        metrics[f"comparison/judge_usage/total/{field}"] = value
    every_estimate = [estimate for values in estimates.values() for estimate in values]
    if all(estimate is not None for estimate in every_estimate):
        metrics["comparison/judge_usage/total/estimated_cost_usd"] = sum(every_estimate)
    return metrics


if __name__ == "__main__":
    GDPValResourcesServer.run_webserver()
