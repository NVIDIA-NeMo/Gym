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
"""
Finance Agent v2 (FABv2) Resource Server.

Tools-only reuse of Vals's finance-agent-v2: the upstream ``finance_agent.tools.*``
classes are imported (never reimplemented) and each is exposed as an HTTP endpoint.
The public release ships no official grader — Vals's is privately licensed and not
reproduced — so ``/verify`` uses our own: each ``rubric`` criterion is judged
separately and decided by majority vote. With ``frontier_finance_grader`` set, the
official FrontierFinance grader scores the row's ``rubrics`` instead (see
``frontier_finance_grading.py``).

Upstream tool surface (``finance_agent.tools``):
  - web_search (TavilyWebSearch)              — needs Tavily key
  - edgar_search (EDGARSearch)                — needs sec-api.io key
  - parse_html_page (ParseHtmlPage)           — writes to per-session storage
  - retrieve_information (RetrieveInformation) — LLM over stored docs
  - calculator (Calculator)                   — no key (simpleeval)
  - price_history (PriceHistory)              — needs Tiingo key, or local pricing data
  - submit_final_result (SubmitFinalResult)

Tools implement ``async execute(args, state, logger)`` and share a per-session
``state`` dict, which this server scopes by HTTP session cookie.
"""

import asyncio
import contextvars
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Dict, List, Literal, NamedTuple, Optional, Sequence, Union

import yaml
from fastapi import Body, FastAPI, Response

# Upstream Vals finance-agent-v2 tool classes (installed from pyproject.toml and uv.lock).
from finance_agent.tools import (
    MAX_END_DATE,
    Calculator,
    EDGARSearch,
    ParseHtmlPage,
    PriceHistory,
    RetrieveInformation,
    SubmitFinalResult,
    TavilyWebSearch,
)
from pydantic import BaseModel, Field
from starlette.requests import Request

from nemo_gym.client import SESSION_ID_KEY, get_response_json
from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    VERIFIER_ERROR,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import JudgeError
from resources_servers.finance_agent_v2.frontier_finance_grading import (
    FrontierFinanceGrader,
    FrontierFinanceGraderConfig,
    FrontierFinanceVerifyResponse,
    frontier_finance_key_metrics,
    frontier_finance_metrics,
    frontier_finance_repeat_metrics,
)
from resources_servers.finance_agent_v2.local_tools import LocalEDGARSearch, LocalParseHtmlPage, LocalPriceHistory
from resources_servers.finance_agent_v2.task_data import AsOfDateField, FrontierFinanceTaskFields
from resources_servers.sec_local_index.cache import ToolCache
from resources_servers.sec_local_index.local_edgar_search import LocalEdgarSearch, default_sidecar_path


# Support both package import (tests: resources_servers.finance_agent_v2.app) and flat
# script execution (the nemo-gym entrypoint runs app.py directly, so relative imports
# would fail).
try:
    from .cached_tools import (
        CachedEDGARSearch,
        CachedParseHtmlPage,
        CachedPriceHistory,
    )
except ImportError:  # pragma: no cover - exercised only under flat entrypoint execution
    from cached_tools import (
        CachedEDGARSearch,
        CachedParseHtmlPage,
        CachedPriceHistory,
    )

logger = logging.getLogger(__name__)


# Shared locks on the staged generation folders that this process reads. They stay open for the life of the process,
# so no stager removes a generation while this server can still open a connection to it. The lock is on the folder
# itself, so no file inside it can be removed and recreated under a live lock, and systemd-tmpfiles skips it.
_STAGED_GENERATIONS_IN_USE: list[int] = []


def _stage_fingerprint(path: Path) -> str:
    """Identity of a source file version: a rebuild, a replacement or an in-place rewrite changes at least one part."""
    stat = path.stat()
    return f"{path.name}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}"


def _stage_generation(sources: list[Path]) -> str:
    return hashlib.sha256("|".join(_stage_fingerprint(s) for s in sources).encode()).hexdigest()[:16]


def stage_local_edgar_files(index_path: str, metadata_path: str | None, stage_dir: str) -> tuple[str, str | None]:
    """Copy the local EDGAR index and its metadata sidecar into a generation folder under stage_dir; return its paths.

    A runtime SQLite database should not be read in place on shared storage, so the server reads a node-local copy.
    Each source index gets its own subfolder of stage_dir, named by a hash of its absolute path, so two indexes with
    the same file name never overwrite each other's copy. In that subfolder, each version of the index and sidecar
    gets its own generation folder, named by a hash of their inode, size, modification time and change time. A
    generation folder never changes after it is staged: a new version goes into a new folder, through a ``.partial``
    folder and a rename, under a lock on the subfolder, so concurrent server processes on a node copy it once. A
    server that reads a generation holds a shared lock on it for its whole life. A later start removes the
    generations that no process holds. The index (and a configured sidecar) must exist.
    """
    index = Path(index_path)
    if not index.is_file():
        raise FileNotFoundError(f"Local EDGAR index not found: {index}")
    sidecar = Path(metadata_path) if metadata_path else default_sidecar_path(index)
    if metadata_path and not sidecar.is_file():
        raise FileNotFoundError(f"Local EDGAR metadata sidecar not found: {sidecar}")
    sources = [source for source in (index, sidecar) if source.is_file()]
    source_dir = Path(stage_dir) / hashlib.sha256(os.path.abspath(index_path).encode()).hexdigest()[:16]
    source_dir.mkdir(parents=True, exist_ok=True)
    with open(source_dir / ".stage.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        generation = _stage_generation(sources)
        stage = source_dir / generation
        if not stage.is_dir():
            partial = source_dir / f"{generation}.partial"
            shutil.rmtree(partial, ignore_errors=True)
            partial.mkdir()
            try:
                for source in sources:
                    started = time.monotonic()
                    shutil.copy2(source, partial / source.name)
                    logger.info(
                        "edgar_search: staged %s to %s in %.0f s",
                        source,
                        stage / source.name,
                        time.monotonic() - started,
                    )
                if _stage_generation(sources) != generation:
                    raise RuntimeError(
                        f"Local EDGAR index or its sidecar changed while it was copied; start again: {index}"
                    )
                os.replace(partial, stage)
            finally:
                shutil.rmtree(partial, ignore_errors=True)
        in_use = os.open(stage, os.O_RDONLY | os.O_DIRECTORY)
        fcntl.flock(in_use, fcntl.LOCK_SH)
        _STAGED_GENERATIONS_IN_USE.append(in_use)
        for old in source_dir.iterdir():
            if old == stage or not old.is_dir():
                continue
            if old.name.endswith(".partial"):
                shutil.rmtree(old, ignore_errors=True)
                continue
            old_fd = os.open(old, os.O_RDONLY | os.O_DIRECTORY)
            try:
                try:
                    fcntl.flock(old_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue  # a running server still reads this generation
                shutil.rmtree(old, ignore_errors=True)
                logger.info("edgar_search: removed unused staged generation %s", old)
            finally:
                os.close(old_fd)
    return str(stage / index.name), (str(stage / sidecar.name) if metadata_path else None)


# Ceiling on the escalated judge output budget (see _judge_attempt). A correct judge
# never reaches it: gpt-5.2 answers this prompt in ~200 output tokens at effort=high.
_JUDGE_MAX_OUTPUT_TOKENS_CAP = 32768
# Failed-reply text kept per criterion for debugging; bounded because these ride
# along in every rollout row.
_MAX_FAILED_REPLY_SAMPLES = 3
_FAILED_REPLY_SAMPLE_CHARS = 600
_SUBMIT_TOOL = "submit_final_result"
_DATE_CAPPED_TOOLS = frozenset({"web_search", "edgar_search", "price_history"})
_TOOL_ERROR_TYPE_HEADER = "x-nemo-gym-tool-error-type"
_RETRIEVAL_USAGE_HEADER = "x-nemo-gym-retrieval-usage"

# Per-call bucket for capturing retrieval LLM usage inside _run_retrieval()
# without altering the upstream RetrieveInformation tool interface.
_ACTIVE_RETRIEVAL_USAGE: contextvars.ContextVar[Optional[List[Dict[str, Any]]]] = contextvars.ContextVar(
    "_finance_agent_v2_retrieval_usage",
    default=None,
)

_EXTERNAL_ERROR_RE = re.compile(
    r"RetryExhaustedError:|Retrieval LLM HTTP|Retrieval LLM returned no output|"
    r"HTTP\s*(?:429|5\d\d)\b|status(?:_code)?\s*[=:]?\s*(?:429|5\d\d)\b|"
    r"rate.?limit|too many requests|timed?\s*out|timeout|connection\s*(?:refused|reset|error|closed)|"
    r"temporarily unavailable|service unavailable|bad gateway|not configured|is not available|"
    r"unauthorized|invalid api key",
    re.IGNORECASE,
)
_INVALID_ARGS_RE = re.compile(
    r"missing\s+\d*\s*required|unexpected keyword argument|takes \d+ positional|"
    r"invalid\s+(?:start_date|end_date|date|url|form|asset_class|ticker)|"
    r"expected\s+YYYY-MM-DD|is later than end_date|is required|cannot be empty|"
    r"asset_class\s+'.+'\s+is not available",
    re.IGNORECASE,
)
_TOOL_USAGE_ERROR_RE = re.compile(
    r"not found in (?:the )?data storage|must include at least one key|\{\{key|"
    r"invalid expression|division by zero|ZeroDivisionError|NameNotDefined|"
    r"FeatureNotAvailable|FunctionNotDefined|InvalidExpression|SyntaxError",
    re.IGNORECASE,
)


def _extract_tool_error_text(output_obj: Any) -> Optional[str]:
    """Return error text if an upstream ToolResult represents an error, else None."""
    raw = getattr(output_obj, "output", "")
    text = raw if isinstance(raw, str) else str(raw)
    if text.startswith("ERROR:"):
        return text
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
        return parsed["error"]
    if getattr(output_obj, "success", True) is False:
        return text or "tool returned success=False"
    return None


def _classify_tool_error(error_text: str, *, exc: Optional[Exception] = None) -> str:
    """Rule-based tool error classifier with fail-safe fallback to ``unknown_error``."""
    if exc is not None and isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError, OSError)):
        return "external_error"
    if _EXTERNAL_ERROR_RE.search(error_text):
        return "external_error"
    if _TOOL_USAGE_ERROR_RE.search(error_text):
        return "tool_usage_error"
    if _INVALID_ARGS_RE.search(error_text):
        return "invalid_args"
    if exc is not None and isinstance(exc, TypeError):
        return "invalid_args"
    return "unknown_error"


def _extract_retrieval_usage(llm_response_obj: NeMoGymResponse) -> Optional[Dict[str, Any]]:
    """Extract token usage from one retrieval LLM Responses API reply."""
    usage = getattr(llm_response_obj, "usage", None)
    if usage is None:
        return None
    output_details = getattr(usage, "output_tokens_details", None)
    raw_reasoning = getattr(output_details, "reasoning_tokens", None) if output_details is not None else None
    return {
        "calls": 1,
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "reasoning_tokens": int(raw_reasoning) if raw_reasoning is not None else None,
    }


def _merge_retrieval_usages(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Combine one or more retrieval LLM usage records emitted within a single tool call."""
    calls = sum(int(r.get("calls", 1)) for r in records)
    inp = sum(int(r.get("input_tokens", 0)) for r in records)
    outp = sum(int(r.get("output_tokens", 0)) for r in records)
    all_have_reasoning = all(r.get("reasoning_tokens") is not None for r in records)
    reas = sum(int(r["reasoning_tokens"]) for r in records) if all_have_reasoning else None
    return {
        "calls": calls,
        "input_tokens": inp,
        "output_tokens": outp,
        "reasoning_tokens": reas,
    }


class FinanceAgentV2ResourcesServerConfig(BaseResourcesServerConfig):
    """Configuration for the Finance Agent v2 resource server."""

    # verify() reads only the request body and config, never the per-session tool
    # state (which it clears but does not read), so `gym eval reverify` is safe.
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    # --- Tool API keys (external services the upstream tools call) -----------
    tavily_api_key: Optional[str] = Field(default=None, description="Tavily API key for the web_search tool.")
    sec_api_key: Optional[str] = Field(default=None, description="sec-api.io API key for the edgar_search tool.")

    # --- SEC data source -----------------------------------------------------
    edgar_search_mode: Literal["live", "local"] = Field(
        description="Where edgar_search reads filings from. 'live' queries sec-api.io and needs sec_api_key. "
        "'local' reads local_edgar_index_path. Other tools are unaffected.",
    )
    local_edgar_index_path: Optional[str] = Field(
        default=None,
        description="Read-only SQLite FTS5 index backing edgar_search in local mode.",
    )
    local_edgar_metadata_path: Optional[str] = Field(
        default=None,
        description="Metadata sidecar for the local index, built by "
        "resources_servers/sec_local_index/scripts/build_local_edgar_metadata.py. Defaults to the index path "
        "plus '.metadata' when that file exists. Searches are far slower without it.",
    )
    local_edgar_stage_dir: str | None = Field(
        default=None,
        description="Node-local directory to copy the local index (and its metadata sidecar) into once at "
        "startup; the server then reads the copy. Each source index gets its own subfolder of this directory, and "
        "each version of it its own generation folder in that subfolder. For an index on shared storage, where a "
        "runtime database should not be read in place. Must be on a node-local disk: on NFS or Lustre, file locks "
        "can cover only one node. Copies for other index paths are never removed automatically.",
    )
    sec_dump_path: Optional[str] = Field(
        default=None,
        description="Root of the downloaded filing corpus. parse_html_page reads SEC filings from it after the "
        "cache and before the network. Only used in local mode, since the index is what maps a URL to its file.",
    )
    pricing_data_api_key: Optional[str] = Field(default=None, description="Tiingo API key for the price_history tool.")
    price_history_mode: Literal["live", "local"] = Field(
        default="live",
        description="Where price_history reads prices from. 'live' queries Tiingo and needs pricing_data_api_key. "
        "'local' reads local_pricing_dir and never uses the network.",
    )
    local_pricing_dir: Optional[str] = Field(
        default=None,
        description="Directory containing equity/<TICKER>.jsonl daily records, one JSON object per line with "
        "date, open, high, low and close. Used by price_history in local mode.",
    )

    # --- Retrieval model (powers retrieve_information) -----------------------
    retrieval_model_server: Optional[ModelServerRef] = Field(
        default=None, description="Model server for retrieve_information LLM calls."
    )
    retrieval_responses_create_params: Optional[NeMoGymResponseCreateParamsNonStreaming] = Field(
        default=None, description="Parameters for retrieval model requests (temperature, top_p, etc.)."
    )
    retrieval_system_prompt: Optional[str] = Field(
        default=None,
        description="Inline retrieval system prompt. Takes priority over retrieval_system_prompt_fpath.",
    )
    retrieval_system_prompt_fpath: Optional[str] = Field(
        default="prompt_templates/finance_agent_v2_retrieval.yaml",
        description="Fallback file path for retrieval system prompt. Null, with no inline prompt, sends "
        "the retrieval request without a system message, as the upstream Vals tool does.",
    )
    retrieval_max_output_tokens: Optional[int] = Field(
        default=None,
        description="Max output tokens for retrieve_information LLM calls. None leaves it unset "
        "so the call inherits the full generation budget (eval); set an int to cap it (training).",
    )

    # --- Judge model (powers /verify scoring, path A) ------------------------
    judge_model_server: Optional[ModelServerRef] = Field(
        default=None, description="Reference to the judge model server."
    )
    judge_responses_create_params: Optional[NeMoGymResponseCreateParamsNonStreaming] = Field(
        default=None, description="Parameters for judge model requests."
    )
    rubric_judge_prompt_template: Optional[str] = Field(
        default=None,
        description="Inline rubric judge prompt template. Takes priority over "
        "rubric_judge_prompt_template_fpath. Supports {question}, {generated_answer}, "
        "{criterion} placeholders and grades one criterion per call.",
    )
    rubric_judge_prompt_template_fpath: str = Field(
        default="prompt_templates/finance_agent_v2_rubric_judge.yaml",
        description="Fallback file path for the rubric judge prompt template.",
    )
    judge_call_timeout: Optional[float] = Field(
        default=60.0,
        description="Per-call timeout in seconds for judge LLM requests. None disables.",
    )

    # --- Scoring behavior ----------------------------------------------------
    # Each criterion is judged repeatedly and decided by majority vote. Only a reply
    # parsing to an integer 0/1 counts as a success; everything else is retried.
    judge_required_successes: int = Field(
        default=3,
        description="Successful (parsed) judge verdicts needed per criterion before "
        "voting. Keep odd so the majority cannot tie.",
    )
    judge_max_attempts: int = Field(
        default=10,
        description="Hard cap on judge calls per criterion. Whichever comes first, "
        "judge_required_successes or this, ends the criterion. Falling short leaves "
        "the criterion unresolved (score null).",
    )
    judge_max_concurrency: int = Field(
        default=4,
        description="Max concurrent judge calls per rollout, across criteria. Bounds "
        "wall time (a question has ~9 criteria x 3-10 calls) without stampeding the "
        "judge endpoint. 1 makes judging fully sequential.",
    )

    # --- Tool response caching -----------------------------------------------
    # Disk cache for pricing, edgar_search, and sec.gov documents. Stores the raw
    # upstream response and reuses its serializer, so a hit is byte-identical to live.
    use_cache: bool = Field(
        default=True,
        description="Enable the on-disk tool response cache. True: serve hits and "
        "persist misses (read+write); False: run tools fully live.",
    )
    cache_dir: Optional[str] = Field(
        default=None,
        description="Root dir for the tool response cache (used when use_cache is True). "
        "None falls back to ~/.cache/nemo_gym/finance_agent_v2. Relative paths resolve from cwd.",
    )

    # --- Rollout controls ----------------------------------------------------
    max_rollout_time_seconds: Optional[float] = Field(
        default=None,
        description="Per-rollout wall-clock budget in seconds. When exceeded, tool calls return an "
        "error asking the model to submit immediately. None disables.",
    )
    max_tool_calls: Optional[int] = Field(
        default=None,
        gt=0,
        description="Tool calls allowed per rollout, or null for no limit. Past it, every tool except "
        "submit_final_result returns an error asking the model to submit.",
    )
    max_tool_time_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Wall-clock seconds of tool calling allowed per rollout (time during which at least one "
        "tool call is running), or null for no limit. Model generation time does not count. Past it, every tool except submit_final_result returns an error "
        "asking the model to submit.",
    )
    max_end_date: Optional[str] = Field(
        default="2026-03-01",
        description="Informational only. The upstream finance_agent tools self-clamp dates to their "
        "own MAX_END_DATE (2026-03-01); this server does not re-clamp. A row's as_of_date caps "
        "web_search, edgar_search and price_history dates further.",
    )

    # --- FrontierFinance grading ---------------------------------------------
    frontier_finance_grader: Optional[FrontierFinanceGraderConfig] = Field(
        default=None,
        description="When set, /verify grades each row's `rubrics` with the official FrontierFinance "
        "grader and judge panel instead of grading `rubric` with judge_model_server.",
    )


# ============================================================================
# Request / Response models
# ============================================================================


class FinanceAgentV2SeedSessionRequest(AsOfDateField, BaseSeedSessionRequest):
    pass


class FinanceAgentV2RunRequest(FrontierFinanceTaskFields, BaseRunRequest):
    """Run request with question and (optional) expected answer.

    ``expected_answer`` / ``rubric`` are optional to support an unlabeled
    dry-run that exercises the agent + tools path before labels are available.
    The FrontierFinance fields are unused unless ``frontier_finance_grader`` is set.
    """

    question: str = ""
    expected_answer: Optional[str] = None


class FinanceAgentV2VerifyRequest(FinanceAgentV2RunRequest, BaseVerifyRequest):
    """Verify request for Finance Agent v2 tasks."""

    # The scoring input: every criterion is judged separately (see verify()).
    rubric: Optional[str] = Field(
        default=None,
        description="JSON string of the dataset's rubric criteria — the scoring input. "
        "Each entry has 'criteria' (the claim to grade), 'operator', and optionally "
        "'modifiers' with 'severity' (weight) and 'category' ('must_pass' marks a "
        "dealbreaker). Absent/empty means an unlabeled dry run, which cannot be scored.",
    )


class RubricJudgement(BaseModel):
    """Per-criterion verdict plus everything needed to audit it.

    ``score`` is None when the judge never produced enough parsable verdicts. That is
    a judge failure, not a "not met": verify() masks the row instead of scoring it.
    """

    criteria: str
    operator: Optional[str] = None
    # Upstream weights, recorded per criterion so Partial Credit can be recomputed
    # from the rollout alone. Never shown to the judge; applied after grading.
    severity: float = 1.0
    must_pass: bool = False
    score: Optional[int] = None
    # Successful verdicts in call order.
    votes: List[int] = Field(default_factory=list)
    votes_for: int = 0
    votes_against: int = 0
    # False when the judge contradicted itself; aggregated into a disagreement rate.
    unanimous: Optional[bool] = None
    attempts_used: int = 0
    parse_failures: int = 0
    api_failures: int = 0
    # One entry per successful vote, in the same order as ``votes``.
    evidence: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)
    # First few failed replies, clipped: a parse failure is only diagnosable from
    # the raw text.
    failed_reply_samples: List[str] = Field(default_factory=list)
    error: Optional[str] = None


def cap_tool_dates(args: Dict[str, Any], as_of_date: str) -> Dict[str, Any]:
    """Return ``args`` with ``end_date`` and ``start_date`` no later than ``as_of_date`` (YYYY-MM-DD)."""
    capped = dict(args)
    end_date = capped.get("end_date")
    if not isinstance(end_date, str) or not end_date or end_date > as_of_date:
        capped["end_date"] = as_of_date
    start_date = capped.get("start_date")
    if isinstance(start_date, str) and start_date > as_of_date:
        capped["start_date"] = as_of_date
    return capped


def aggregate_rubric_scores(judgements: Sequence[RubricJudgement]) -> Dict[str, Any]:
    """Aggregate per-criterion verdicts into Vals's Partial Credit and friends.

    Partial Credit is the severity-weighted pass fraction, forced to 0.0 when any
    ``must_pass`` criterion failed. Only an affirmative pass counts, so an unresolved
    criterion weighs as a miss and gates like one here; verify() never returns such a
    score, it masks the row as a judge failure.

    Kept module-level and free of server state so stored verdicts can be rescored
    offline through this exact code rather than a second implementation that drifts.
    """
    total = len(judgements)
    passed = sum(1 for j in judgements if j.score == 1)
    unresolved = sum(1 for j in judgements if j.score is None)

    weight_total = sum(j.severity for j in judgements)
    weight_passed = sum(j.severity for j in judgements if j.score == 1)
    weighted_fraction = (weight_passed / weight_total) if weight_total else None

    dealbreakers_total = sum(1 for j in judgements if j.must_pass)
    dealbreakers_failed = sum(1 for j in judgements if j.must_pass and j.score != 1)

    return {
        "rubric_total": total,
        "rubric_passed": passed,
        "rubric_unresolved": unresolved,
        "rubric_fraction": (passed / total) if total else None,
        "rubric_all_pass": unresolved == 0 and passed == total,
        "rubric_partial_credit": 0.0 if dealbreakers_failed else (weighted_fraction or 0.0),
        "rubric_weighted_fraction": weighted_fraction,
        "rubric_weight_total": weight_total,
        "rubric_weight_passed": weight_passed,
        "rubric_dealbreakers_total": dealbreakers_total,
        "rubric_dealbreakers_failed": dealbreakers_failed,
    }


class _JudgeAttempt(NamedTuple):
    """One judge call's outcome.

    ``score`` None means retry; ``starved`` marks the failures a larger output budget
    can fix (hit max_output_tokens or emitted nothing), which gates escalation.
    """

    score: Optional[int]
    error: Optional[str]
    reply: str
    starved: bool


class FinanceAgentV2VerifyResponse(BaseVerifyResponse):
    """Verify response for Finance Agent v2 tasks.

    ``reward`` is Vals's Partial Credit: the severity-weighted pass fraction, forced
    to 0.0 if any ``must_pass`` criterion failed. It is therefore graded, not binary,
    and **not comparable to rewards from runs scored before Aug 2026**, which were
    all-or-nothing. That older number survives as ``rubric_all_pass``.
    """

    expected_answer: Optional[str] = None
    # Full per-criterion record — the debugging trail and the disagreement signal.
    rubric_judgements: Optional[List[RubricJudgement]] = None
    rubric_total: Optional[int] = None
    rubric_passed: Optional[int] = None
    rubric_unresolved: Optional[int] = None
    # Unweighted pass fraction, kept for continuity with pre-Aug-2026 runs.
    rubric_fraction: Optional[float] = None
    rubric_all_pass: Optional[bool] = None
    # The reward, restated under its Vals name so the leaderboard metric is greppable.
    rubric_partial_credit: Optional[float] = None
    # Partial Credit before gating; the gap between the two is what the dealbreakers
    # cost.
    rubric_weighted_fraction: Optional[float] = None
    rubric_weight_total: Optional[float] = None
    rubric_weight_passed: Optional[float] = None
    rubric_dealbreakers_total: Optional[int] = None
    rubric_dealbreakers_failed: Optional[int] = None
    # Set when scoring could not complete (no rubric, no judge); such rows are also
    # masked, so they never read as a genuine miss.
    judge_error: Optional[str] = None


# ============================================================================
# Retrieval LLM shim
# ============================================================================


class _NemoGymRetrievalLLM:
    """Duck-typed ``model_library.base.LLM`` substitute for RetrieveInformation.

    The upstream ``RetrieveInformation`` tool only calls ``await llm.query(prompt)``
    and reads ``.output_text_str`` / ``.metadata`` off the result, so we avoid
    pulling in model_library's registry/LLM machinery and instead route the call
    through nemo-gym's configured retrieval model server.
    """

    def __init__(self, server: "FinanceAgentV2ResourcesServer"):
        self._server = server

    async def query(self, prompt: str) -> SimpleNamespace:
        return await self._server._run_retrieval(prompt)


# ============================================================================
# Resource server
# ============================================================================


class FinanceAgentV2ResourcesServer(SimpleResourcesServer):
    """Exposes the upstream Vals finance-agent-v2 tools as HTTP endpoints."""

    config: FinanceAgentV2ResourcesServerConfig

    # Tool name -> upstream Tool instance (None when the tool is unavailable,
    # e.g. a required API key was not configured).
    _tools: Dict[str, Any]

    def model_post_init(self, context):
        # session_id -> {key -> stored text}; shared `state` dict the upstream
        # parse_html_page / retrieve_information tools read and write.
        self._data_storage: Dict[str, Dict[str, str]] = {}
        self._session_start_times: Dict[str, float] = {}
        self._as_of_dates: Dict[str, str] = {}
        self._tool_call_counts: Dict[str, int] = {}
        self._tool_seconds: Dict[str, float] = {}
        self._tools_running: Dict[str, int] = {}
        self._tools_busy_since: Dict[str, float] = {}
        self._tool_limits_hit: Dict[str, str] = {}
        self._frontier_finance_grader: Optional[FrontierFinanceGrader] = (
            FrontierFinanceGrader(self, self.config.frontier_finance_grader)
            if self.config.frontier_finance_grader
            else None
        )

        # Shared disk cache for pricing / edgar / SEC docs (disabled when use_cache is False).
        self._cache = ToolCache(self.config.cache_dir, use_cache=self.config.use_cache, app_name="finance_agent_v2")
        if self._cache.enabled:
            logger.info("Tool response cache enabled at %s", self._cache.root)

        # Retrieval system prompt (inline takes priority over file).
        self._retrieval_system_prompt: Optional[str] = None
        if self.config.retrieval_system_prompt:
            self._retrieval_system_prompt = self.config.retrieval_system_prompt.strip()
        elif self.config.retrieval_system_prompt_fpath is not None:
            with open(self.config.retrieval_system_prompt_fpath, "r") as f:
                self._retrieval_system_prompt = yaml.safe_load(f)["retrieval_system_prompt"].strip()

        # Rubric judge prompt: rendered once per criterion by verify().
        if self.config.rubric_judge_prompt_template:
            self._rubric_judge_prompt_template = self.config.rubric_judge_prompt_template.strip()
        else:
            with open(self.config.rubric_judge_prompt_template_fpath, "r") as f:
                self._rubric_judge_prompt_template = yaml.safe_load(f)["rubric_judge_prompt_template"].strip()

        self._local_edgar: Optional[LocalEdgarSearch] = None
        if self.config.edgar_search_mode == "local":
            if not self.config.local_edgar_index_path:
                raise ValueError(
                    "edgar_search_mode is 'local' but local_edgar_index_path is not set. Local mode serves "
                    "edgar_search entirely from that index; without it every search would fail mid-rollout."
                )
            index_path, metadata_path = self.config.local_edgar_index_path, self.config.local_edgar_metadata_path
            if self.config.local_edgar_stage_dir:
                index_path, metadata_path = stage_local_edgar_files(
                    index_path, metadata_path, self.config.local_edgar_stage_dir
                )
            self._local_edgar = LocalEdgarSearch(
                index_path,
                max_end_date=MAX_END_DATE,
                metadata_path=metadata_path,
            )
            logger.info(
                "edgar_search: local mode, index %s (coverage %s)",
                index_path,
                self._local_edgar.coverage,
            )
        elif not self.config.sec_api_key:
            raise ValueError("edgar_search_mode is 'live' but sec_api_key is not set.")

        self._local_prices: Optional[LocalPriceHistory] = None
        if self.config.price_history_mode == "local":
            if not self.config.local_pricing_dir:
                raise ValueError(
                    "price_history_mode is 'local' but local_pricing_dir is not set. Local mode never calls "
                    "Tiingo; without it every price_history call would fail mid-rollout."
                )
            self._local_prices = LocalPriceHistory(self.config.local_pricing_dir)
            logger.info(
                "price_history: local mode, %s (%d tickers)",
                self.config.local_pricing_dir,
                self._local_prices.ticker_count,
            )

        self._tools = self._build_tools()

    # ------------------------------------------------------------------
    # Tool construction
    # ------------------------------------------------------------------
    def _build_tools(self) -> Dict[str, Any]:
        """Instantiate upstream Vals tools, skipping any whose key is missing.

        Tools requiring an unavailable key (or model server) are registered as
        ``None`` so their endpoint returns a helpful "unavailable" error rather
        than failing to start the server.
        """
        tools: Dict[str, Any] = {}
        cache = self._cache

        # No-key tools: always available. parse_html_page is cached (sec.gov docs
        # only) when the cache is on; behavior/output is otherwise identical.
        tools["calculator"] = Calculator()
        tools["submit_final_result"] = SubmitFinalResult()

        if self._local_edgar is not None and self.config.sec_dump_path:
            tools["parse_html_page"] = LocalParseHtmlPage(self._local_edgar, self.config.sec_dump_path, cache=cache)
        else:
            tools["parse_html_page"] = CachedParseHtmlPage(cache) if cache.enabled else ParseHtmlPage()

        # Gated on the configured key so availability is deterministic: upstream
        # TavilyWebSearch otherwise falls back to os.getenv and becomes env-dependent.
        # The key still reaches it from the shell via the config's oc.env resolver.
        if self.config.tavily_api_key:
            tools["web_search"] = self._try_build("web_search", lambda: TavilyWebSearch(self.config.tavily_api_key))
        else:
            logger.info("No tavily_api_key configured — web_search will be unavailable")
            tools["web_search"] = None

        # edgar_search: local index, or sec-api.io.
        if self._local_edgar is not None:
            tools["edgar_search"] = self._try_build(
                "edgar_search",
                lambda: LocalEDGARSearch(self._local_edgar, max_end_date=MAX_END_DATE),
            )
        else:
            tools["edgar_search"] = self._try_build(
                "edgar_search",
                lambda: (
                    CachedEDGARSearch(sec_api_key=self.config.sec_api_key, cache=cache)
                    if cache.enabled
                    else EDGARSearch(sec_api_key=self.config.sec_api_key)
                ),
            )

        # price_history: local records, or Tiingo.
        if self._local_prices is not None:
            tools["price_history"] = self._local_prices
        elif self.config.pricing_data_api_key:
            tools["price_history"] = self._try_build(
                "price_history",
                lambda: (
                    CachedPriceHistory(self.config.pricing_data_api_key, cache)
                    if cache.enabled
                    else PriceHistory(self.config.pricing_data_api_key)
                ),
            )
        else:
            logger.info("No pricing_data_api_key configured — price_history will be unavailable")
            tools["price_history"] = None

        # retrieve_information (LLM over stored docs).
        if self.config.retrieval_model_server:
            tools["retrieve_information"] = RetrieveInformation(llm=_NemoGymRetrievalLLM(self))
        else:
            logger.info("No retrieval_model_server configured — retrieve_information will be unavailable")
            tools["retrieve_information"] = None

        available = sorted(name for name, tool in tools.items() if tool is not None)
        logger.info("Finance Agent v2 tools available: %s", ", ".join(available))
        return tools

    @staticmethod
    def _try_build(name: str, factory) -> Any:
        try:
            return factory()
        except Exception as e:  # noqa: BLE001 — missing key / init failure -> tool unavailable
            logger.warning("Tool '%s' unavailable: %s: %s", name, type(e).__name__, e)
            return None

    # ------------------------------------------------------------------
    # Session helpers
    # ------------------------------------------------------------------
    def _get_session_storage(self, session_id: str) -> Dict[str, str]:
        if session_id not in self._data_storage:
            self._data_storage[session_id] = {}
        return self._data_storage[session_id]

    def _check_time_budget(self, session_id: str) -> Optional[str]:
        """Return an error message if the rollout exceeded its time budget, else None."""
        if not self.config.max_rollout_time_seconds:
            return None
        start = self._session_start_times.get(session_id)
        if start is None:
            return None
        elapsed = time.monotonic() - start
        if elapsed > self.config.max_rollout_time_seconds:
            logger.warning(
                "Session %s exceeded time budget (%.0fs > %.0fs)",
                session_id,
                elapsed,
                self.config.max_rollout_time_seconds,
            )
            return json.dumps(
                {
                    "error": f"Time budget exhausted ({elapsed:.0f}s / {self.config.max_rollout_time_seconds:.0f}s). "
                    "No further tool calls will be executed. Call submit_final_result immediately with your best answer."
                }
            )
        return None

    def _tool_limit_error(self, session_id: str) -> Optional[str]:
        used_calls = self._tool_call_counts.get(session_id, 0)
        max_calls = self.config.max_tool_calls
        if max_calls is not None and used_calls >= max_calls:
            limit = "max_tool_calls"
            reason = f"Tool call limit reached ({used_calls} / {max_calls})"
        else:
            used_seconds = self._tool_time_used(session_id)
            max_seconds = self.config.max_tool_time_seconds
            if max_seconds is None or used_seconds < max_seconds:
                return None
            limit = "max_tool_time_seconds"
            reason = f"Tool time limit reached ({used_seconds:.0f}s / {max_seconds:.0f}s)"
        if session_id in self._tool_call_counts:
            self._tool_limits_hit.setdefault(session_id, limit)
        return json.dumps(
            {
                "error": f"{reason}. No further tool calls will be executed. Call submit_final_result "
                "immediately with your best answer."
            }
        )

    def _end_session(self, session_id: str) -> None:
        for state in (
            self._data_storage,
            self._session_start_times,
            self._as_of_dates,
            self._tool_call_counts,
            self._tool_seconds,
            self._tools_running,
            self._tools_busy_since,
            self._tool_limits_hit,
        ):
            state.pop(session_id, None)

    def _tool_usage(self, session_id: str) -> Dict[str, Any]:
        if session_id not in self._tool_call_counts:
            return {}
        return {
            "tool_calls_used": self._tool_call_counts[session_id],
            "tool_seconds_used": self._tool_time_used(session_id),
            "tool_limit_hit": self._tool_limits_hit.get(session_id),
        }

    async def seed_session(self, request: Request, body: FinanceAgentV2SeedSessionRequest) -> BaseSeedSessionResponse:
        """Start per-question state for this session. A repeat seed of a live session changes nothing.

        The agent forwards any tool name the model emits, so the model can reach this endpoint mid-rollout.
        """
        session_id = request.session[SESSION_ID_KEY]
        if session_id in self._tool_call_counts:
            logger.warning("seed_session: session %s is already seeded; keeping its state", session_id)
            return await super().seed_session(body)
        if body.as_of_date:
            self._as_of_dates[session_id] = body.as_of_date
        else:
            self._as_of_dates.pop(session_id, None)
        self._tool_call_counts[session_id] = 0
        self._tool_seconds[session_id] = 0.0
        self._data_storage[session_id] = {}
        self._session_start_times[session_id] = time.monotonic()
        logger.debug("seed_session: reset data storage for session %s", session_id)
        if len(self._data_storage) > 128:
            logger.warning(
                "data_storage has %d active sessions — possible leak (verify cleanup failing?)",
                len(self._data_storage),
            )
        return await super().seed_session(body)

    # ------------------------------------------------------------------
    # Webserver wiring
    # ------------------------------------------------------------------
    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        for tool_name in self._tools:
            app.post(f"/{tool_name}")(self._make_tool_handler(tool_name))

        available = ", ".join(sorted(self._tools))

        @app.post("/{tool_name}")
        async def handle_unknown_tool(tool_name: str, response: Response):
            response.headers[_TOOL_ERROR_TYPE_HEADER] = "invalid_tool"
            return {
                "results": json.dumps({"error": f"Tool '{tool_name}' does not exist. Available tools: {available}"})
            }

        return app

    def _make_tool_handler(self, tool_name: str):
        async def handler(request: Request, response: Response, body: dict = Body(default={})):
            return await self._dispatch_tool(tool_name, request, body, response=response)

        return handler

    async def _dispatch_tool(
        self,
        tool_name: str,
        request: Request,
        args: dict,
        response: Optional[Response] = None,
    ) -> Dict[str, str]:
        session_id = request.session.get(SESSION_ID_KEY, "")

        if timeout_msg := self._check_time_budget(session_id):
            if response is not None:
                response.headers[_TOOL_ERROR_TYPE_HEADER] = "budget_limit"
            return {"results": timeout_msg}

        if tool_name == _SUBMIT_TOOL:
            return await self._run_tool(tool_name, session_id, args, response=response)
        if limit_error := self._tool_limit_error(session_id):
            if response is not None:
                response.headers[_TOOL_ERROR_TYPE_HEADER] = "budget_limit"
            return {"results": limit_error}
        if session_id in self._tool_call_counts:
            self._tool_call_counts[session_id] += 1
        as_of_date = self._as_of_dates.get(session_id)
        if as_of_date and tool_name in _DATE_CAPPED_TOOLS and isinstance(args, dict):
            args = cap_tool_dates(args, as_of_date)
        self._tool_started(session_id)
        try:
            return await self._run_tool(tool_name, session_id, args, response=response)
        finally:
            self._tool_finished(session_id)

    def _tool_started(self, session_id: str) -> None:
        if session_id not in self._tool_seconds:
            return
        if not self._tools_running.get(session_id):
            self._tools_busy_since[session_id] = time.monotonic()
        self._tools_running[session_id] = self._tools_running.get(session_id, 0) + 1

    def _tool_finished(self, session_id: str) -> None:
        running = self._tools_running.get(session_id)
        if not running or session_id not in self._tool_seconds:
            return
        if running > 1:
            self._tools_running[session_id] = running - 1
            return
        del self._tools_running[session_id]
        self._tool_seconds[session_id] += time.monotonic() - self._tools_busy_since.pop(session_id)

    def _tool_time_used(self, session_id: str) -> float:
        """Wall-clock seconds during which at least one of the session's tool calls was running."""
        used = self._tool_seconds.get(session_id, 0.0)
        if self._tools_running.get(session_id):
            used += time.monotonic() - self._tools_busy_since[session_id]
        return used

    async def _run_tool(
        self,
        tool_name: str,
        session_id: str,
        args: Any,
        response: Optional[Response] = None,
    ) -> Dict[str, str]:
        tool = self._tools.get(tool_name)
        if tool is None:
            if response is not None:
                response.headers[_TOOL_ERROR_TYPE_HEADER] = "external_error"
            return {
                "results": json.dumps(
                    {
                        "error": f"Tool '{tool_name}' is not available (required API key or model server not configured)."
                    }
                )
            }

        state = self._get_session_storage(session_id)
        if not isinstance(args, dict):
            args = {}

        retrieval_usages: List[Dict[str, Any]] = []
        usage_token = _ACTIVE_RETRIEVAL_USAGE.set(retrieval_usages)
        try:
            output = await tool.execute(args, state, logger)
        except Exception as e:  # noqa: BLE001 — surface as a tool error, never 500 the agent
            logger.warning("Tool '%s' raised %s: %s", tool_name, type(e).__name__, e)
            err_msg = f"{type(e).__name__}: {e}"
            if response is not None:
                response.headers[_TOOL_ERROR_TYPE_HEADER] = _classify_tool_error(err_msg, exc=e)
                if retrieval_usages:
                    response.headers[_RETRIEVAL_USAGE_HEADER] = json.dumps(_merge_retrieval_usages(retrieval_usages))
            return {"results": json.dumps({"error": err_msg})}
        finally:
            _ACTIVE_RETRIEVAL_USAGE.reset(usage_token)

        if response is not None:
            err_text = _extract_tool_error_text(output)
            response.headers[_TOOL_ERROR_TYPE_HEADER] = (
                _classify_tool_error(err_text) if err_text is not None else "none"
            )
            if retrieval_usages:
                response.headers[_RETRIEVAL_USAGE_HEADER] = json.dumps(_merge_retrieval_usages(retrieval_usages))
        return {"results": output.output}

    # ------------------------------------------------------------------
    # Retrieval LLM call (used by RetrieveInformation via the shim)
    # ------------------------------------------------------------------
    async def _run_retrieval(self, prompt: str) -> SimpleNamespace:
        """Send an already-substituted retrieval prompt to the retrieval model server.

        The upstream RetrieveInformation tool performs the {{key}} substitution
        itself before calling this, so ``prompt`` is the final user content.
        """
        if not self.config.retrieval_model_server:
            raise RuntimeError("retrieve_information is not configured (retrieval_model_server is unset).")

        retrieval_params = (
            self.config.retrieval_responses_create_params or NeMoGymResponseCreateParamsNonStreaming(input=[])
        ).model_copy(deep=True)
        retrieval_params.input = [NeMoGymEasyInputMessage(role="user", content=prompt)]
        if self._retrieval_system_prompt is not None:
            retrieval_params.input.insert(
                0, NeMoGymEasyInputMessage(role="system", content=self._retrieval_system_prompt)
            )
        if retrieval_params.max_output_tokens is None and self.config.retrieval_max_output_tokens is not None:
            retrieval_params.max_output_tokens = self.config.retrieval_max_output_tokens

        llm_response = await self.server_client.post(
            server_name=self.config.retrieval_model_server.name,
            url_path="/v1/responses",
            json=retrieval_params,
        )
        if not llm_response.ok:
            body_text = (await llm_response.text())[:500]
            raise RuntimeError(f"Retrieval LLM HTTP {llm_response.status}: {body_text}")

        llm_response_obj = NeMoGymResponse.model_validate(await get_response_json(llm_response))
        usage_bucket = _ACTIVE_RETRIEVAL_USAGE.get()
        if usage_bucket is not None:
            usage_record = _extract_retrieval_usage(llm_response_obj)
            if usage_record is not None:
                usage_bucket.append(usage_record)

        result_text = ""
        for output_item in llm_response_obj.output:
            if getattr(output_item, "type", None) == "message":
                for content_item in getattr(output_item, "content", []):
                    if getattr(content_item, "type", None) == "output_text":
                        result_text += getattr(content_item, "text", "")

        if not result_text:
            diagnostic_parts: List[str] = []
            incomplete_details = getattr(llm_response_obj, "incomplete_details", None)
            if incomplete_details is not None and getattr(incomplete_details, "reason", None):
                diagnostic_parts.append(f"incomplete_details.reason={incomplete_details.reason}")
            status = getattr(llm_response_obj, "status", None)
            if status:
                diagnostic_parts.append(f"status={status}")
            diagnostic = (" (" + ", ".join(diagnostic_parts) + ")") if diagnostic_parts else ""
            raise RuntimeError(f"Retrieval LLM returned no output.{diagnostic}")

        return SimpleNamespace(output_text_str=result_text, metadata={})

    # ------------------------------------------------------------------
    # Verify
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_modifiers(entry: Dict[str, Any]) -> tuple[float, bool]:
        """Read ``(severity, must_pass)`` off one rubric entry's ``modifiers``.

        Defaults to ``(1.0, False)``, which degenerates to the unweighted mean this
        server computed before Aug 2026, keeping pre-modifier datasets reverifiable to
        the same numbers. A bad severity is coerced rather than raised — one malformed
        weight should not discard a completed trajectory — and zero is excluded because
        a zero-weight criterion still gates when it is a dealbreaker.
        """
        modifiers = entry.get("modifiers")
        if not isinstance(modifiers, dict):
            return 1.0, False
        raw = modifiers.get("severity")
        try:
            severity = float(raw)
        except (TypeError, ValueError):
            severity = 1.0
        if not severity > 0 or severity != severity or severity == float("inf"):
            logger.warning("Rubric criterion has unusable severity %r — weighting it 1.0", raw)
            severity = 1.0
        return severity, modifiers.get("category") == "must_pass"

    @classmethod
    def _parse_rubric(cls, rubric: Optional[str]) -> List[Dict[str, Any]]:
        """Parse the dataset's rubric JSON into criteria dicts with their weights.

        Returns [] for anything unusable, which verify() treats as an unscorable dry
        run rather than a zero.
        """
        if not rubric:
            return []
        try:
            parsed = json.loads(rubric)
        except (json.JSONDecodeError, TypeError):
            logger.warning("Rubric is not valid JSON — cannot score")
            return []
        if not isinstance(parsed, list):
            logger.warning("Rubric JSON is %s, expected a list — cannot score", type(parsed).__name__)
            return []

        criteria: List[Dict[str, Any]] = []
        for entry in parsed:
            if not isinstance(entry, dict):
                continue
            text = entry.get("criteria")
            if isinstance(text, str) and text.strip():
                severity, must_pass = cls._parse_modifiers(entry)
                criteria.append(
                    {
                        "criteria": text.strip(),
                        "operator": entry.get("operator"),
                        "severity": severity,
                        "must_pass": must_pass,
                    }
                )
        return criteria

    @staticmethod
    def _json_objects(text: str) -> List[str]:
        """Return the top-level ``{...}`` spans of ``text``, in order.

        Brace counting with string tracking, not a regex: the judge quotes the answer
        verbatim, and finance answers carry LaTeX subscripts like ``EBITDAR_{WMT}``.
        A ``{.*?}`` match ends at that inner brace and, since findall does not
        backtrack, misaligns every later candidate — which cost one question its whole
        score in the first 27Q run.
        """
        spans: List[str] = []
        depth = 0
        start = -1
        in_string = False
        escaped = False
        for i, ch in enumerate(text):
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}" and depth:
                depth -= 1
                if depth == 0:
                    spans.append(text[start : i + 1])
        return spans

    @classmethod
    def _extract_score(cls, judge_text: str) -> Optional[int]:
        """Pull the binary ``score`` out of a judge reply, or None if unusable.

        Accepts a bare JSON object or one fenced in markdown, and scans candidate
        objects from the end so a worked example quoted mid-reasoning cannot
        outrank the judge's actual verdict. Only integer 0/1 counts — a string
        ``"pass"`` or a float is a parse failure, because silently coercing those
        would let a confused judge vote.
        """
        if not judge_text or not judge_text.strip():
            return None

        for blob in reversed(cls._json_objects(judge_text)):
            try:
                payload = json.loads(blob)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(payload, dict) or "score" not in payload:
                continue
            score = payload["score"]
            # bool is an int subclass in Python; True/False is not a verdict.
            if isinstance(score, int) and not isinstance(score, bool) and score in (0, 1):
                return score
            return None
        return None

    @staticmethod
    def _judge_reply_text(judge_response: NeMoGymResponse) -> str:
        """Concatenate the visible text of a judge response."""
        text = ""
        for item in judge_response.output:
            if getattr(item, "type", None) != "message":
                continue
            for part in getattr(item, "content", []) or []:
                chunk = getattr(part, "text", None)
                if isinstance(chunk, str):
                    text += chunk
        return text

    async def _judge_attempt(self, prompt: str, budget_escalations: int) -> _JudgeAttempt:
        """Make one judge call.

        ``budget_escalations`` counts prior attempts that ran out of output budget;
        each doubles ``max_output_tokens`` and stretches the timeout. Keyed to that
        failure rather than the attempt number, because the ordinary failure is an
        unparseable reply, which a bigger budget does not fix.
        """
        params = (
            self.config.judge_responses_create_params or NeMoGymResponseCreateParamsNonStreaming(input=[])
        ).model_copy(deep=True)
        params.input = [NeMoGymEasyInputMessage(role="user", content=prompt)]

        timeout = self.config.judge_call_timeout
        if budget_escalations and params.max_output_tokens:
            params.max_output_tokens = min(
                params.max_output_tokens * 2**budget_escalations, _JUDGE_MAX_OUTPUT_TOKENS_CAP
            )
            if timeout is not None:
                timeout *= min(2**budget_escalations, 4)

        try:
            response = await asyncio.wait_for(
                self.server_client.post(
                    server_name=self.config.judge_model_server.name,
                    url_path="/v1/responses",
                    json=params,
                ),
                timeout=timeout,
            )
            judge_response = NeMoGymResponse.model_validate(await get_response_json(response))
        except Exception as e:  # noqa: BLE001
            return _JudgeAttempt(None, f"judge call failed: {type(e).__name__}: {e}", "", False)

        reply = self._judge_reply_text(judge_response)
        score = self._extract_score(reply)
        if score is not None:
            return _JudgeAttempt(score, None, reply, False)

        incomplete_reason = getattr(getattr(judge_response, "incomplete_details", None), "reason", None)
        if incomplete_reason:
            error = f"judge reply incomplete (incomplete_details.reason={incomplete_reason})"
        elif not reply.strip():
            error = "judge returned empty output"
        else:
            error = "judge reply had no integer 0/1 score"
        starved = incomplete_reason == "max_output_tokens" or not reply.strip()
        return _JudgeAttempt(None, error, reply, starved)

    async def _judge_criterion(
        self, question: str, generated_answer: str, criterion: Dict[str, Any]
    ) -> RubricJudgement:
        """Judge one criterion, voting over repeated calls.

        Calls until ``judge_required_successes`` replies parse to a 0/1 or
        ``judge_max_attempts`` is spent. Falling short leaves ``score`` None
        (unresolved) — a judge failure, not a "not met".
        """
        prompt = (
            self._rubric_judge_prompt_template.replace("{question}", question)
            .replace("{generated_answer}", generated_answer)
            .replace("{criterion}", criterion["criteria"])
        )

        record = RubricJudgement(
            criteria=criterion["criteria"],
            operator=criterion.get("operator"),
            severity=criterion.get("severity", 1.0),
            must_pass=criterion.get("must_pass", False),
        )
        needed = max(1, self.config.judge_required_successes)
        last_error: Optional[str] = None
        budget_escalations = 0

        max_attempts = max(1, self.config.judge_max_attempts)
        for attempt in range(max_attempts):
            if len(record.votes) >= needed:
                break
            record.attempts_used += 1
            result = await self._judge_attempt(prompt, budget_escalations)

            if result.score is None:
                last_error = result.error
                if result.reply:
                    record.parse_failures += 1
                else:
                    record.api_failures += 1
                if result.starved:
                    budget_escalations += 1
                if len(record.failed_reply_samples) < _MAX_FAILED_REPLY_SAMPLES:
                    record.failed_reply_samples.append(f"{result.error}: {result.reply[:_FAILED_REPLY_SAMPLE_CHARS]}")
                logger.warning(
                    "Rubric judge attempt %d failed (%s) for criterion: %.80s",
                    record.attempts_used,
                    result.error,
                    criterion["criteria"],
                )
                # Between failures only, capped so a flaky judge cannot stretch one
                # criterion past the rollout budget.
                if attempt < max_attempts - 1:
                    await asyncio.sleep(min(2**attempt, 8))
                continue

            record.votes.append(result.score)
            payload = self._extract_json_payload(result.reply)
            record.evidence.append(str(payload.get("extracted_evidence", ""))[:1000])
            record.reasons.append(str(payload.get("reason", ""))[:1000])

        record.votes_for = sum(record.votes)
        record.votes_against = len(record.votes) - record.votes_for

        if len(record.votes) < needed:
            record.error = last_error or f"only {len(record.votes)}/{needed} successful judge verdicts"
            logger.error(
                "Criterion unresolved after %d attempts (%s): %.80s",
                record.attempts_used,
                record.error,
                criterion["criteria"],
            )
            return record

        record.score = 1 if record.votes_for * 2 > len(record.votes) else 0
        record.unanimous = record.votes_for == 0 or record.votes_against == 0
        if not record.unanimous:
            logger.info(
                "Judge disagreed %d-%d on criterion: %.80s",
                record.votes_for,
                record.votes_against,
                criterion["criteria"],
            )
        return record

    @classmethod
    def _extract_json_payload(cls, judge_text: str) -> Dict[str, Any]:
        """Return the scored JSON object from a reply, or {} if not found.

        Mirrors _extract_score's last-object-wins scan so the recorded evidence
        and reason come from the same object the verdict came from.
        """
        for blob in reversed(cls._json_objects(judge_text or "")):
            try:
                payload = json.loads(blob)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(payload, dict) and "score" in payload:
                return payload
        return {}

    async def verify(
        self, request: Request, body: FinanceAgentV2VerifyRequest
    ) -> Union[FinanceAgentV2VerifyResponse, FrontierFinanceVerifyResponse]:
        """Score the agent's answer against the dataset's rubric criteria.

        Each criterion is judged independently by majority vote, then aggregated into
        Partial Credit, which becomes the reward. A criterion the judge never resolved
        (call failures, no parseable verdict, or a reply cut at its token limit) raises
        JudgeError, so judge_failsafe masks the row: a judge outage is not the model's
        fault. A rollout with no submission scores 0, unmasked, even when the agent
        stopped on a failed policy call or an aborted tool. With ``frontier_finance_grader``
        set, the FrontierFinance grader scores ``rubrics`` instead.
        """
        session_id = request.session.get(SESSION_ID_KEY)
        tool_usage = self._tool_usage(session_id) if session_id else {}
        if session_id:
            self._end_session(session_id)

        if self._frontier_finance_grader is not None:
            return await self._frontier_finance_grader.verify(body, tool_usage)

        question = ""
        for msg in body.responses_create_params.input or []:
            if getattr(msg, "role", None) == "user":
                content = getattr(msg, "content", None)
                if isinstance(content, str):
                    question = content

        generated_answer = ""
        for output_item in reversed(body.response.output):
            if getattr(output_item, "type", None) == "function_call":
                if getattr(output_item, "name", None) == "submit_final_result":
                    # Arguments are model-authored, so nothing about their shape is
                    # guaranteed. Anything that is not a string answer is treated as
                    # no submission, which scores zero, rather than raising here.
                    try:
                        args = json.loads(getattr(output_item, "arguments", "{}"))
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                    if isinstance(args, dict) and isinstance(args.get("final_result"), str):
                        generated_answer = args["final_result"]
                    break

        criteria = self._parse_rubric(body.rubric)

        # A genuine failure, not a judge failure: the loop nudges the agent until
        # max_steps. Return before spending on the judge. The score fields are
        # written as explicit zeros rather than left unset, so this rollout counts
        # in every mean the way it already counts in mean/reward.
        if not generated_answer:
            return FinanceAgentV2VerifyResponse(
                **body.model_dump(),
                reward=0.0,
                rubric_fraction=0.0,
                rubric_all_pass=False,
                rubric_partial_credit=0.0,
                rubric_weighted_fraction=0.0,
                rubric_total=len(criteria),
            )

        if len(generated_answer) > 50_000:
            generated_answer = generated_answer[:50_000] + "\n[answer truncated]"

        # Missing task data or judge configuration is not the model's fault: mask.
        if not criteria:
            reason = "no usable rubric criteria — unlabeled dry run, not scorable"
            return FinanceAgentV2VerifyResponse(
                **body.model_dump(),
                reward=0.0,
                judge_error=reason,
                mask_sample=True,
                failure_kind=VERIFIER_ERROR,
                failure_reason=reason,
            )

        if not self.config.judge_model_server:
            reason = "no judge_model_server configured — cannot score the rubric"
            return FinanceAgentV2VerifyResponse(
                **body.model_dump(),
                reward=0.0,
                rubric_total=len(criteria),
                judge_error=reason,
                mask_sample=True,
                failure_kind=VERIFIER_ERROR,
                failure_reason=reason,
            )

        # Criteria are independent; a question is ~9 criteria x 3-10 calls, so judge
        # them concurrently but under a semaphore to spare the judge endpoint.
        semaphore = asyncio.Semaphore(max(1, self.config.judge_max_concurrency))

        async def judge_one(criterion: Dict[str, Any]) -> RubricJudgement:
            async with semaphore:
                return await self._judge_criterion(question, generated_answer, criterion)

        judgements = await asyncio.gather(*(judge_one(c) for c in criteria))

        # An unresolved criterion is a judge failure, so the row has no valid reward.
        # judge_failsafe masks it as judge_failed; the message keeps the first cause.
        unresolved = [j for j in judgements if j.score is None]
        if unresolved:
            logger.error("Unresolved criteria, failed judge replies: %s", [j.failed_reply_samples for j in unresolved])
            raise JudgeError(f"{len(unresolved)}/{len(judgements)} criteria unresolved (e.g. {unresolved[0].error})")

        scores = aggregate_rubric_scores(judgements)

        logger.info(
            "Rubric verdict: %d/%d passed, %d/%d dealbreakers failed, partial_credit=%.3f",
            scores["rubric_passed"],
            scores["rubric_total"],
            scores["rubric_dealbreakers_failed"],
            scores["rubric_dealbreakers_total"],
            scores["rubric_partial_credit"],
        )

        return FinanceAgentV2VerifyResponse(
            **body.model_dump(),
            reward=scores["rubric_partial_credit"],
            rubric_judgements=list(judgements),
            **scores,
        )

    # ------------------------------------------------------------------
    # Aggregate metrics
    # ------------------------------------------------------------------
    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Rubric-level metrics on top of the RewardProfiler baseline.

        Partial Credit alone cannot separate a genuine miss from a judge that never
        answered, nor broad sloppiness from one tripped dealbreaker. So:

        - ``rubric_weighted_fraction`` is Partial Credit before gating; the pair
          prices what the dealbreakers cost.
        - ``rubric_all_pass`` is the strict rate, i.e. what reward meant pre-Aug 2026.
        - ``criterion_pass_rate`` pools criteria, so rubric length does not skew it.
        - ``judge_disagreement_rate`` is the share of resolved criteria the judge
          contradicted itself on; a rise means a less decisive judge, not a worse model.
        - the ``rubric/*`` counters keep judge failures out of the score.
        """
        rollouts = [r for task in tasks for r in task]
        if not rollouts:
            return {}
        if self._frontier_finance_grader is not None:
            return frontier_finance_metrics(rollouts)

        # Gave up: nothing was judged and the judge did not fail either. A
        # pre-weighting rollout also carries no judgements, but it does carry a
        # score, so a nonzero fraction rules it out — and one that scored zero
        # belongs in the means at zero regardless of which bucket it lands in.
        give_ups = [
            r
            for r in rollouts
            if not r.get("rubric_judgements") and not r.get("judge_error") and not r.get("rubric_fraction")
        ]

        def _scores(field: str, zero: Any) -> List[Any]:
            """Values of ``field`` across rollouts, scoring a give-up as ``zero``.

            Scoring writes those zeros itself; rollouts collected before it did are
            filled in here, so a give-up weighs in every mean the way it has always
            weighed in mean/reward. Dropping it would score a run on the subset of
            questions it managed to answer.
            """
            scored = [r[field] for r in rollouts if r.get(field) is not None]
            return scored + [zero] * sum(1 for r in give_ups if r.get(field) is None)

        fractions = _scores("rubric_fraction", 0.0)
        all_pass_flags = [bool(flag) for flag in _scores("rubric_all_pass", False)]
        partial_credits = _scores("rubric_partial_credit", 0.0)
        weighted_fractions = _scores("rubric_weighted_fraction", 0.0)
        # Scored rollouts only: one with no submission was never eligible to trip a
        # dealbreaker, so counting it would dilute the rate.
        gated = [r for r in rollouts if r.get("rubric_dealbreakers_total")]

        criteria: List[Dict[str, Any]] = []
        for r in rollouts:
            for j in r.get("rubric_judgements") or []:
                if isinstance(j, dict):
                    criteria.append(j)

        resolved = [j for j in criteria if j.get("score") is not None]
        unresolved = len(criteria) - len(resolved)
        # Only resolved criteria carry a meaningful unanimity flag.
        contested = sum(1 for j in resolved if j.get("unanimous") is False)
        judge_error_rollouts = sum(1 for r in rollouts if r.get("judge_error"))
        no_submission = len(give_ups)

        metrics: Dict[str, Any] = {
            "rubric/rollouts": len(rollouts),
            "rubric/criteria_total": len(criteria),
            "rubric/criteria_resolved": len(resolved),
            "rubric/criteria_unresolved": unresolved,
            "rubric/rollouts_with_judge_error": judge_error_rollouts,
            "rubric/rollouts_without_submission": no_submission,
            "rubric/parse_failures": sum(int(j.get("parse_failures") or 0) for j in criteria),
            "rubric/api_failures": sum(int(j.get("api_failures") or 0) for j in criteria),
        }
        if partial_credits:
            metrics["mean/rubric_partial_credit"] = sum(partial_credits) / len(partial_credits)
        if weighted_fractions:
            metrics["mean/rubric_weighted_fraction"] = sum(weighted_fractions) / len(weighted_fractions)
        if fractions:
            metrics["mean/rubric_fraction"] = sum(fractions) / len(fractions)
        if all_pass_flags:
            metrics["mean/rubric_all_pass"] = sum(all_pass_flags) / len(all_pass_flags)
        if gated:
            # "Tripped", not "zeroed by": a rollout that failed everything would
            # score 0.0 with or without the gate.
            metrics["mean/rubric_dealbreaker_tripped"] = sum(
                1 for r in gated if r.get("rubric_dealbreakers_failed")
            ) / len(gated)
            metrics["rubric/dealbreakers_total"] = sum(int(r.get("rubric_dealbreakers_total") or 0) for r in gated)
            metrics["rubric/dealbreakers_failed"] = sum(int(r.get("rubric_dealbreakers_failed") or 0) for r in gated)
        if resolved:
            metrics["mean/criterion_pass_rate"] = sum(1 for j in resolved if j.get("score") == 1) / len(resolved)
            metrics["mean/judge_disagreement_rate"] = contested / len(resolved)
        if criteria:
            metrics["rubric/mean_attempts_per_criterion"] = sum(
                int(j.get("attempts_used") or 0) for j in criteria
            ) / len(criteria)
        return metrics

    def compute_repeat_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Apply the full-run rubric scoring rules to each repeat's means."""
        if self._frontier_finance_grader is not None:
            return frontier_finance_repeat_metrics(self.compute_metrics(tasks))
        return {name: value for name, value in self.compute_metrics(tasks).items() if name.startswith("mean/")}

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Headline metrics: the usual mean/* plus the submission and dealbreaker counters.

        A judge failure does not reach these metrics: verify() masks the row, so it
        leaves the score, and Gym reports it as a masked failure.
        """
        if self._frontier_finance_grader is not None:
            return frontier_finance_key_metrics(agent_metrics)
        key = {k: v for k, v in agent_metrics.items() if k.startswith("mean/") and not k.startswith("mean/obs_")}
        for k in (
            "rubric/rollouts_without_submission",
            "rubric/dealbreakers_failed",
        ):
            if k in agent_metrics:
                key[k] = agent_metrics[k]
        return key


def _configure_logging() -> None:
    # Root stays at WARNING: at INFO the HTTP client logs a line per model call.
    logging.basicConfig(level=logging.WARNING)
    for _logger_name in (__name__, "resources_servers"):
        logging.getLogger(_logger_name).setLevel(os.environ.get("NEMO_GYM_LOG_LEVEL", "INFO").upper())


if __name__ == "__main__":
    _configure_logging()
    FinanceAgentV2ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    _configure_logging()
    app = FinanceAgentV2ResourcesServer.run_webserver()  # noqa: F401
