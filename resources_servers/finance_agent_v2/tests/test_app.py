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
"""Tests for the Finance Agent v2 (FABv2) resource server.

These exercise the tools-only wrapper without hitting external services: each
upstream tool's network layer (and the retrieval / judge model servers) is
mocked. Requires the upstream `finance_agent` package to be importable (installed
via the resource server's requirements.txt).
"""

import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    JUDGE_FAILED,
    VERIFIER_ERROR,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.server_runtime import ReverifyMode
from nemo_gym.verification import JudgeError, judge_failsafe
from resources_servers.finance_agent_v2.app import (
    FinanceAgentV2ResourcesServer,
    FinanceAgentV2ResourcesServerConfig,
    FinanceAgentV2VerifyRequest,
    RubricJudgement,
    aggregate_rubric_scores,
    stage_local_edgar_files,
)
from resources_servers.finance_agent_v2.cached_tools import (
    CachedParseHtmlPage,
    CachedPriceHistory,
)
from resources_servers.finance_agent_v2.local_tools import LocalEDGARSearch, LocalParseHtmlPage, LocalPriceHistory
from resources_servers.sec_local_index import local_edgar_search
from resources_servers.sec_local_index.local_edgar_search import default_sidecar_path
from resources_servers.sec_local_index.scripts.build_local_edgar_metadata import build as build_sidecar
from resources_servers.sec_local_index.tests.index_fixtures import build_index


_PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompt_templates"
_BENCHMARK_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "finance_agent_v2"
_TEST_SESSION_ID = "test-session"


def _prompt_fpaths() -> dict:
    return {
        "rubric_judge_prompt_template_fpath": str(_PROMPT_DIR / "finance_agent_v2_rubric_judge.yaml"),
        "retrieval_system_prompt_fpath": str(_PROMPT_DIR / "finance_agent_v2_retrieval.yaml"),
    }


def _make_server(**overrides) -> FinanceAgentV2ResourcesServer:
    cfg_kwargs = dict(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="finance_agent_v2_test",
        tavily_api_key="dummy-tavily",  # pragma: allowlist secret
        sec_api_key="dummy-sec",  # pragma: allowlist secret
        edgar_search_mode="live",
        pricing_data_api_key="dummy-tiingo",  # pragma: allowlist secret
        retrieval_model_server=ModelServerRef(type="responses_api_models", name="policy"),
        judge_model_server=ModelServerRef(type="responses_api_models", name="judge"),
        judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        # Default tests run without the disk cache; cache-specific tests opt in.
        use_cache=False,
        **_prompt_fpaths(),
    )
    cfg_kwargs.update(overrides)
    config = FinanceAgentV2ResourcesServerConfig(**cfg_kwargs)
    return FinanceAgentV2ResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def _mock_request(session_id: str = _TEST_SESSION_ID) -> MagicMock:
    req = MagicMock()
    req.session = {SESSION_ID_KEY: session_id}
    return req


# ---------------------------------------------------------------------------
# verify() helpers (mirror the v1 construction pattern)
# ---------------------------------------------------------------------------


def _msg(text: str) -> dict:
    return {
        "id": "msg_1",
        "content": [{"annotations": [], "text": text, "type": "output_text"}],
        "role": "assistant",
        "status": "completed",
        "type": "message",
    }


def _tool_call(name: str, arguments: str) -> dict:
    return {
        "id": "tc_1",
        "call_id": "call_1",
        "name": name,
        "arguments": arguments,
        "type": "function_call",
        "status": "completed",
    }


def _make_response(*output_items) -> NeMoGymResponse:
    return NeMoGymResponse(
        id="resp_test",
        created_at=0.0,
        model="test",
        object="response",
        output=list(output_items),
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )


def _make_verify_request(response: NeMoGymResponse, expected_answer=None, rubric=None) -> FinanceAgentV2VerifyRequest:
    return FinanceAgentV2VerifyRequest(
        question="What was revenue?",
        expected_answer=expected_answer,
        rubric=rubric,
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            input=[{"role": "user", "content": "What was revenue?"}]
        ),
        response=response,
    )


def _judge_response_json(text: str, incomplete_reason: str | None = None) -> str:
    output = (
        [
            {
                "id": "judge_msg",
                "content": [{"annotations": [], "text": text, "type": "output_text"}],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            }
        ]
        if text
        else []
    )
    return NeMoGymResponse(
        id="judge_resp",
        created_at=0.0,
        model="judge",
        object="response",
        output=output,
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
        status="incomplete" if incomplete_reason else "completed",
        incomplete_details={"reason": incomplete_reason} if incomplete_reason else None,
    ).model_dump_json()


# ---------------------------------------------------------------------------
# Rubric judge helpers
# ---------------------------------------------------------------------------

# Deliberately chosen so no criterion text is a substring of the answer: the
# rendered prompt contains both, and several assertions below check which
# criterion a given prompt is about.
_ANSWER = "Total revenue reached $391.0B for the year and the stock reacted favorably."
_C1 = "Revenue was $391.0 billion"
_C2 = "Market sentiment was positive"
_C3 = "Free cash flow was $60.9 billion"

# Where the template puts the criterion. The judge stub keys off it so it can
# tell which criterion a concurrent call is grading.
_CRITERION_MARKER = "RUBRIC CRITERION (grade only this):"


def _verdict(score: int, evidence: str = "the relevant span", reason: str = "matches") -> str:
    return json.dumps({"extracted_evidence": evidence, "score": score, "reason": reason})


class _Starved:
    """Scripted reply for a judge that hit max_output_tokens and emitted nothing."""


# The verdict that broke the first 27Q run: gpt-5.2 quoted the answer's LaTeX-style
# subscripts as evidence, putting literal braces inside a JSON string value.
_LATEX_EVIDENCE_VERDICT = (
    '{\n  "extracted_evidence": "\u201cEBITDAR_{WMT}=29,348+12,973+2,347=44,668\u201d and '
    '\u201cFCCR_{WMT}=44,668/4,596=9.72\u00d7\u201d",\n  "score": 1,\n'
    '  "reason": "The answer states WMT EBITDAR as 44,668 ($ millions)."\n}'
)


def _rubric(*criteria: str) -> str:
    return json.dumps([{"operator": "finance_agent_v2_operator", "criteria": c} for c in criteria])


def _submitted_request(rubric) -> FinanceAgentV2VerifyRequest:
    resp = _make_response(_tool_call("submit_final_result", json.dumps({"final_result": _ANSWER})))
    return _make_verify_request(resp, rubric=rubric)


class _JudgeStub:
    """Scripted judge endpoint, keyed by criterion rather than by call order.

    Criteria are judged concurrently, so calls do not arrive in a fixed order and
    an index-keyed script would be flaky.     ``script`` maps criterion text to the
    replies its successive calls get, where a reply is an int (turned into a
    well-formed verdict), a str (returned verbatim, for parse-failure cases), a
    ``_Starved`` instance (empty reply truncated at max_output_tokens), or an
    exception instance (raised, for API-failure cases).
    """

    def __init__(self, script: dict) -> None:
        self._script = {criterion: list(replies) for criterion, replies in script.items()}
        self.calls: Counter = Counter()
        self.prompts: list[str] = []
        # max_output_tokens per call, in call order, to assert on retry escalation.
        self.budgets: list = []
        self.max_in_flight = 0
        self._in_flight = 0

    async def post(self, *, server_name, url_path, json) -> MagicMock:  # noqa: A002
        params = json
        prompt = params.input[0].content
        self.prompts.append(prompt)
        self.budgets.append(params.max_output_tokens)

        criterion_section = prompt.rsplit(_CRITERION_MARKER, 1)[-1]
        criterion = next((c for c in self._script if c in criterion_section), None)
        assert criterion is not None, f"judge called with an unscripted criterion: {criterion_section[:200]!r}"
        self.calls[criterion] += 1

        self._in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            # Yield so concurrent criteria actually overlap. Without this every
            # call would finish before the next started and the semaphore's
            # effect would be invisible to max_in_flight.
            for _ in range(3):
                await asyncio.sleep(0)

            queue = self._script[criterion]
            reply = queue.pop(0) if queue else "ran out of scripted replies"
            if isinstance(reply, BaseException):
                raise reply
            response = MagicMock()
            if isinstance(reply, _Starved):
                response.read = AsyncMock(return_value=_judge_response_json("", incomplete_reason="max_output_tokens"))
                return response
            if isinstance(reply, int):
                reply = _verdict(reply)
            response.read = AsyncMock(return_value=_judge_response_json(reply))
            return response
        finally:
            self._in_flight -= 1


def _rubric_server(script: dict, **overrides) -> tuple[FinanceAgentV2ResourcesServer, _JudgeStub]:
    server = _make_server(**overrides)
    stub = _JudgeStub(script)
    server.server_client.post = stub.post
    return server, stub


@pytest.fixture
def no_sleep(monkeypatch):
    """Drop the retry backoff so failure-path tests do not sleep for real.

    Patches ``asyncio.sleep`` itself, so tests that rely on ``sleep(0)`` to
    interleave concurrent work (the semaphore test) must not use this.
    """
    import resources_servers.finance_agent_v2.app as app_mod

    async def _sleep(*_args, **_kwargs):
        return None

    monkeypatch.setattr(app_mod.asyncio, "sleep", _sleep)


# ============================================================================
# Initialization / tool registration
# ============================================================================


class TestInitialization:
    def test_server_instantiates(self) -> None:
        assert _make_server() is not None

    @pytest.mark.asyncio
    async def test_declares_stateless_reverification(self) -> None:
        """verify() reads only the request body and config, so rescoring stored
        rollouts with `gym eval reverify` needs no --force."""
        assert await _make_server().get_reverify_mode() == ReverifyMode.STATELESS

    def test_all_tools_available_with_keys(self) -> None:
        server = _make_server()
        for name in [
            "calculator",
            "parse_html_page",
            "submit_final_result",
            "web_search",
            "edgar_search",
            "price_history",
            "retrieve_information",
        ]:
            assert server._tools.get(name) is not None, f"{name} should be available"

    def test_tools_unavailable_without_keys(self) -> None:
        server = _make_server(tavily_api_key=None, pricing_data_api_key=None, retrieval_model_server=None)
        assert server._tools["web_search"] is None
        assert server._tools["price_history"] is None
        assert server._tools["retrieve_information"] is None
        # No-key tools remain available.
        assert server._tools["calculator"] is not None
        assert server._tools["parse_html_page"] is not None
        assert server._tools["submit_final_result"] is not None


# ============================================================================
# Tool surface / caching wiring
# ============================================================================


class TestToolSurface:
    def test_server_registers_every_tool_the_benchmark_advertises(self) -> None:
        """The dataset's tool list and this registry come from the same package by
        different paths (committed snapshot vs. live instantiation). A tool advertised
        but not registered means an "unknown tool" error for the whole run."""
        spec = json.loads((_BENCHMARK_DIR / "upstream_spec.json").read_text(encoding="utf-8"))
        advertised = set(spec["valid_tools"]) | {spec["submit_tool"]}

        assert advertised <= set(_make_server()._tools)

    def test_cache_disabled_by_default_uses_plain_tools(self) -> None:
        server = _make_server()
        assert server._cache.enabled is False
        # Plain upstream classes (not the Cached* subclasses).
        assert not isinstance(server._tools["parse_html_page"], CachedParseHtmlPage)
        assert not isinstance(server._tools["price_history"], CachedPriceHistory)

    def test_cache_enabled_swaps_in_cached_tools(self, tmp_path) -> None:
        server = _make_server(use_cache=True, cache_dir=str(tmp_path))
        assert server._cache.enabled is True
        assert isinstance(server._tools["parse_html_page"], CachedParseHtmlPage)
        assert isinstance(server._tools["price_history"], CachedPriceHistory)


# ============================================================================
# edgar_search_mode
# ============================================================================


class TestEdgarSearchMode:
    def test_the_mode_is_required(self) -> None:
        with pytest.raises(ValidationError, match="edgar_search_mode"):
            _make_server(edgar_search_mode=None)

    def test_live_without_a_key_fails_at_startup(self) -> None:
        with pytest.raises(ValueError, match="sec_api_key is not set"):
            _make_server(edgar_search_mode="live", sec_api_key=None)

    def test_local_does_not_need_a_key(self, tmp_path) -> None:
        server = _make_server(
            edgar_search_mode="local",
            sec_api_key=None,
            local_edgar_index_path=str(build_index(tmp_path / "index.sqlite")),
        )

        assert isinstance(server._tools["edgar_search"], LocalEDGARSearch)

    def test_live_uses_sec_api(self) -> None:
        server = _make_server(edgar_search_mode="live")

        assert not isinstance(server._tools["edgar_search"], LocalEDGARSearch)
        assert not isinstance(server._tools["parse_html_page"], LocalParseHtmlPage)

    def test_local_uses_the_index(self, tmp_path) -> None:
        server = _make_server(
            edgar_search_mode="local", local_edgar_index_path=str(build_index(tmp_path / "index.sqlite"))
        )

        assert isinstance(server._tools["edgar_search"], LocalEDGARSearch)

    def test_a_corpus_is_what_moves_filing_reads_off_the_network(self, tmp_path) -> None:
        server = _make_server(
            edgar_search_mode="local",
            local_edgar_index_path=str(build_index(tmp_path / "index.sqlite")),
            sec_dump_path=str(tmp_path / "corpus"),
        )

        assert isinstance(server._tools["parse_html_page"], LocalParseHtmlPage)

    def test_live_wins_over_a_configured_index(self, tmp_path) -> None:
        """Eval against sec-api.io while the training index stays configured."""
        server = _make_server(
            edgar_search_mode="live",
            local_edgar_index_path=str(build_index(tmp_path / "index.sqlite")),
        )

        assert not isinstance(server._tools["edgar_search"], LocalEDGARSearch)

    def test_local_without_an_index_fails_at_startup(self) -> None:
        """Refused at boot rather than per search, which would surface as a
        rollout of failed tool calls."""
        with pytest.raises(ValueError, match="local_edgar_index_path is not set"):
            _make_server(edgar_search_mode="local")

    def test_an_unknown_mode_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="Input should be 'live' or 'local'"):
            _make_server(edgar_search_mode="offline")

    def test_an_index_needing_a_sidecar_fails_at_startup(self, tmp_path, monkeypatch) -> None:
        """A tool registered as unavailable would let rollouts run and be scored
        without edgar_search, so this has to fail the whole server instead."""
        monkeypatch.setattr(local_edgar_search, "SLOW_METADATA_LIMIT_BYTES", 1)

        with pytest.raises(ValidationError, match="no metadata sidecar"):
            _make_server(edgar_search_mode="local", local_edgar_index_path=str(build_index(tmp_path / "index.sqlite")))


# ============================================================================
# local_edgar_stage_dir
# ============================================================================


def _source_index(tmp_path: Path) -> Path:
    source = tmp_path / "shared"
    source.mkdir()
    return build_index(source / "index.sqlite")


def _identity(path: Path) -> tuple[int, int]:
    """A staged file is never rewritten, so an unchanged identity means that the same copy is still in place."""
    stat = path.stat()
    return stat.st_ino, stat.st_mtime_ns


def _per_source(stage: Path, index: Path) -> Path:
    """The stage folder that stage_local_edgar_files keeps for one configured index path."""
    return stage / hashlib.sha256(os.path.abspath(index).encode()).hexdigest()[:16]


def _rewrite_header(index: Path, user_version: int) -> None:
    """Change the index content in place without changing its size: the user version is a field in the header.

    A real rebuild ends long after the previous one, so the modification time moves forward by one second.
    """
    connection = sqlite3.connect(index)
    connection.execute(f"PRAGMA user_version = {user_version}")
    connection.commit()
    connection.close()
    mtime_ns = index.stat().st_mtime_ns + 10**9
    os.utime(index, ns=(mtime_ns, mtime_ns))


class TestLocalEdgarStaging:
    def test_the_server_reads_the_staged_copy(self, tmp_path) -> None:
        index = _source_index(tmp_path)
        stage = tmp_path / "node_local"

        server = _make_server(
            edgar_search_mode="local", local_edgar_index_path=str(index), local_edgar_stage_dir=str(stage)
        )

        staged = server._local_edgar.index_path
        assert staged.parent.parent == _per_source(stage, index)
        assert staged.name == "index.sqlite"
        assert staged.read_bytes() == index.read_bytes()

    def test_without_a_stage_dir_the_index_is_read_in_place(self, tmp_path) -> None:
        index = _source_index(tmp_path)

        server = _make_server(edgar_search_mode="local", local_edgar_index_path=str(index))

        assert server._local_edgar.index_path == index

    def test_the_default_sidecar_is_staged_beside_the_index(self, tmp_path) -> None:
        index = _source_index(tmp_path)
        build_sidecar(index, default_sidecar_path(index))
        stage = tmp_path / "node_local"

        server = _make_server(
            edgar_search_mode="local", local_edgar_index_path=str(index), local_edgar_stage_dir=str(stage)
        )

        assert server._local_edgar.metadata_path == server._local_edgar.index_path.parent / "index.sqlite.metadata"

    def test_a_configured_sidecar_is_staged_and_returned(self, tmp_path) -> None:
        index = _source_index(tmp_path)
        sidecar = tmp_path / "shared" / "custom.metadata"
        build_sidecar(index, sidecar)
        stage = tmp_path / "node_local"

        staged_index, staged_sidecar = stage_local_edgar_files(str(index), str(sidecar), str(stage))

        assert Path(staged_index).parent.parent == _per_source(stage, index)
        assert staged_sidecar == str(Path(staged_index).parent / "custom.metadata")
        assert Path(staged_sidecar).read_bytes() == sidecar.read_bytes()

    def test_an_unchanged_source_is_copied_once(self, tmp_path) -> None:
        index = _source_index(tmp_path)
        stage = tmp_path / "node_local"
        first, _ = stage_local_edgar_files(str(index), None, str(stage))
        first_identity = _identity(Path(first))

        second, _ = stage_local_edgar_files(str(index), None, str(stage))

        assert second == first
        assert _identity(Path(second)) == first_identity

    def test_a_changed_source_is_staged_beside_the_copy_in_use(self, tmp_path) -> None:
        """Same size is not enough: an index rebuilt in place keeps its size. The copy in use must not change."""
        index = _source_index(tmp_path)
        stage = tmp_path / "node_local"
        first, _ = stage_local_edgar_files(str(index), None, str(stage))
        first_bytes, first_identity = Path(first).read_bytes(), _identity(Path(first))
        _rewrite_header(index, user_version=7)

        second, _ = stage_local_edgar_files(str(index), None, str(stage))

        assert Path(second).parent != Path(first).parent
        assert Path(second).read_bytes() == index.read_bytes() != first_bytes
        # This process still holds the first generation, so it stays as it was.
        assert _identity(Path(first)) == first_identity
        assert Path(first).read_bytes() == first_bytes

    def test_a_changed_sidecar_is_staged_with_its_index_in_a_new_generation(self, tmp_path) -> None:
        """The index and the sidecar of one generation always come from the same source version."""
        index = _source_index(tmp_path)
        sidecar = tmp_path / "shared" / "custom.metadata"
        build_sidecar(index, sidecar)
        stage = tmp_path / "node_local"
        first_index, first_sidecar = stage_local_edgar_files(str(index), str(sidecar), str(stage))
        first_sidecar_bytes = Path(first_sidecar).read_bytes()
        build_sidecar(index, sidecar)
        mtime_ns = sidecar.stat().st_mtime_ns + 10**9
        os.utime(sidecar, ns=(mtime_ns, mtime_ns))

        second_index, second_sidecar = stage_local_edgar_files(str(index), str(sidecar), str(stage))

        assert Path(second_index).parent == Path(second_sidecar).parent != Path(first_index).parent
        assert Path(second_index).read_bytes() == index.read_bytes()
        assert Path(second_sidecar).read_bytes() == sidecar.read_bytes()
        assert Path(first_sidecar).read_bytes() == first_sidecar_bytes

    def test_a_replacement_with_equal_size_and_modification_time_is_staged_again(self, tmp_path) -> None:
        """A copy is not reused for a different file that only matches the size and modification time."""
        index = _source_index(tmp_path)
        stage = tmp_path / "node_local"
        first, _ = stage_local_edgar_files(str(index), None, str(stage))
        replacement = build_index(tmp_path / "replacement.sqlite")
        _rewrite_header(replacement, user_version=7)
        os.utime(replacement, ns=(index.stat().st_atime_ns, index.stat().st_mtime_ns))
        os.replace(replacement, index)

        second, _ = stage_local_edgar_files(str(index), None, str(stage))

        assert second != first
        assert Path(second).read_bytes() == index.read_bytes()

    def test_a_reader_keeps_its_corpus_after_another_server_stages_a_new_version(self, tmp_path) -> None:
        index = _source_index(tmp_path)
        stage = tmp_path / "node_local"
        server_a = _make_server(
            edgar_search_mode="local", local_edgar_index_path=str(index), local_edgar_stage_dir=str(stage)
        )
        corpus_a = index.read_bytes()
        _rewrite_header(index, user_version=7)

        server_b = _make_server(
            edgar_search_mode="local", local_edgar_index_path=str(index), local_edgar_stage_dir=str(stage)
        )

        assert server_a._local_edgar.index_path.read_bytes() == corpus_a
        assert server_b._local_edgar.index_path.read_bytes() == index.read_bytes() != corpus_a

    def test_a_later_start_removes_only_the_generations_that_no_process_reads(self, tmp_path) -> None:
        index = _source_index(tmp_path)
        stage = tmp_path / "node_local"
        in_use, _ = stage_local_edgar_files(str(index), None, str(stage))
        unused = _per_source(stage, index) / "0123456789abcdef"
        unused.mkdir()
        (unused / "index.sqlite").write_bytes(b"an old version that no server reads")
        leftover = _per_source(stage, index) / "fedcba9876543210.partial"
        leftover.mkdir()
        _rewrite_header(index, user_version=7)

        current, _ = stage_local_edgar_files(str(index), None, str(stage))

        assert Path(in_use).is_file()
        assert Path(current).is_file()
        assert not unused.exists()
        assert not leftover.exists()

    def test_a_failed_copy_leaves_no_partial_folder(self, tmp_path, monkeypatch) -> None:
        index = _source_index(tmp_path)
        stage = tmp_path / "node_local"

        def fail_copy(source, target) -> None:
            raise OSError(28, "No space left on device")

        monkeypatch.setattr("shutil.copy2", fail_copy)
        with pytest.raises(OSError, match="No space left on device"):
            stage_local_edgar_files(str(index), None, str(stage))

        assert sorted(p.name for p in _per_source(stage, index).iterdir()) == [".stage.lock"]

    def test_a_source_that_changes_during_the_copy_fails_the_start(self, tmp_path, monkeypatch) -> None:
        """A copy of a source rewritten mid-copy can mix two versions, so it is never renamed into place."""
        index = _source_index(tmp_path)
        stage = tmp_path / "node_local"
        copy2 = shutil.copy2

        def copy_then_rebuild(source, target) -> None:
            copy2(source, target)
            _rewrite_header(index, user_version=7)

        monkeypatch.setattr("shutil.copy2", copy_then_rebuild)
        with pytest.raises(RuntimeError, match="changed while it was copied"):
            stage_local_edgar_files(str(index), None, str(stage))

        assert sorted(p.name for p in _per_source(stage, index).iterdir()) == [".stage.lock"]

    @pytest.mark.parametrize("same_size_and_mtime", [True, False])
    def test_sources_with_the_same_file_name_are_staged_apart(self, tmp_path, same_size_and_mtime) -> None:
        """Each source keeps its own copy, with equal or different size and modification time."""
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        a = _source_index(tmp_path / "a")
        b = _source_index(tmp_path / "b")
        if same_size_and_mtime:
            _rewrite_header(b, user_version=7)
            os.utime(b, ns=(a.stat().st_atime_ns, a.stat().st_mtime_ns))
        else:
            with open(b, "ab") as handle:
                handle.write(b"\0" * 4096)
        stage = tmp_path / "node_local"

        staged_a, _ = stage_local_edgar_files(str(a), None, str(stage))
        staged_b, _ = stage_local_edgar_files(str(b), None, str(stage))

        assert staged_a != staged_b
        assert a.read_bytes() != b.read_bytes()
        assert Path(staged_a).read_bytes() == a.read_bytes()
        assert Path(staged_b).read_bytes() == b.read_bytes()

    def test_a_missing_index_fails_naming_the_source(self, tmp_path) -> None:
        missing = tmp_path / "shared" / "index.sqlite"

        with pytest.raises(FileNotFoundError, match="Local EDGAR index not found: .*shared/index.sqlite"):
            stage_local_edgar_files(str(missing), None, str(tmp_path / "node_local"))

    def test_a_missing_configured_sidecar_fails_naming_the_source(self, tmp_path) -> None:
        index = _source_index(tmp_path)

        with pytest.raises(FileNotFoundError, match="metadata sidecar not found: .*shared/absent.metadata"):
            stage_local_edgar_files(str(index), str(tmp_path / "shared" / "absent.metadata"), str(tmp_path / "stage"))


# ============================================================================
# price_history_mode
# ============================================================================


class TestPriceHistoryMode:
    def test_live_is_the_default(self) -> None:
        server = _make_server()

        assert not isinstance(server._tools["price_history"], LocalPriceHistory)

    def test_local_does_not_need_a_key(self, tmp_path) -> None:
        (tmp_path / "equity").mkdir()
        server = _make_server(price_history_mode="local", local_pricing_dir=str(tmp_path), pricing_data_api_key=None)

        assert isinstance(server._tools["price_history"], LocalPriceHistory)

    def test_local_wins_over_the_cache(self, tmp_path) -> None:
        (tmp_path / "prices" / "equity").mkdir(parents=True)
        server = _make_server(
            price_history_mode="local",
            local_pricing_dir=str(tmp_path / "prices"),
            use_cache=True,
            cache_dir=str(tmp_path / "cache"),
        )

        assert isinstance(server._tools["price_history"], LocalPriceHistory)

    def test_local_without_a_directory_fails_at_startup(self) -> None:
        with pytest.raises(ValueError, match="local_pricing_dir is not set"):
            _make_server(price_history_mode="local")

    def test_local_with_a_missing_directory_fails_at_startup(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="does not exist"):
            _make_server(price_history_mode="local", local_pricing_dir=str(tmp_path / "missing"))


# ============================================================================
# Tool dispatch
# ============================================================================


class TestToolDispatch:
    @pytest.mark.asyncio
    async def test_calculator(self) -> None:
        server = _make_server()
        out = await server._dispatch_tool("calculator", _mock_request(), {"expression": "(5000 - 3200) * 0.21"})
        assert out["results"] == str((5000 - 3200) * 0.21)

    @pytest.mark.asyncio
    async def test_unavailable_tool_returns_error(self) -> None:
        server = _make_server(pricing_data_api_key=None)
        out = await server._dispatch_tool(
            "price_history",
            _mock_request(),
            {"ticker": "AAPL", "start_date": "2024-01-01", "end_date": "2024-02-01", "asset_class": "equity"},
        )
        assert "not available" in json.loads(out["results"])["error"]

    @pytest.mark.asyncio
    async def test_time_budget_exhausted(self) -> None:
        server = _make_server(max_rollout_time_seconds=0.001)
        server._session_start_times[_TEST_SESSION_ID] = time.monotonic() - 10
        out = await server._dispatch_tool("calculator", _mock_request(), {"expression": "1+1"})
        assert "Time budget exhausted" in json.loads(out["results"])["error"]

    @pytest.mark.asyncio
    async def test_tool_exception_surfaced_as_error(self) -> None:
        server = _make_server()
        # RetrieveInformation with a prompt lacking {{key}} -> upstream returns a
        # ToolOutput with an error string (not a 500).
        out = await server._dispatch_tool("retrieve_information", _mock_request(), {"prompt": "no placeholder here"})
        assert "ERROR" in out["results"]

    @pytest.mark.asyncio
    async def test_parse_html_then_retrieve_share_state(self) -> None:
        """parse_html_page writes to the per-session state; retrieve_information reads it."""
        server = _make_server()
        req = _mock_request()

        # Mock the upstream HTML fetch so no network is hit.
        server._tools["parse_html_page"]._parse_html_page = AsyncMock(
            return_value="NVIDIA 10-K: shares outstanding 24.3 billion"
        )
        parse_out = await server._dispatch_tool(
            "parse_html_page", req, {"url": "https://example.com/10k", "key": "nvda_10k"}
        )
        assert "SUCCESS" in parse_out["results"]
        # State was populated under the session.
        assert server._get_session_storage(_TEST_SESSION_ID)["nvda_10k"].startswith("NVIDIA 10-K")

        # Mock the retrieval LLM round-trip; the tool must find the shared key.
        server._run_retrieval = AsyncMock(
            return_value=SimpleNamespace(output_text_str="24.3 billion shares", metadata={})
        )
        retrieve_out = await server._dispatch_tool(
            "retrieve_information", req, {"prompt": "How many shares? {{nvda_10k}}"}
        )
        assert retrieve_out["results"] == "24.3 billion shares"
        # The substituted prompt (with the document text) reached the LLM.
        sent_prompt = server._run_retrieval.call_args.args[0]
        assert "shares outstanding 24.3 billion" in sent_prompt

    @staticmethod
    async def _sent_retrieval_body(server: FinanceAgentV2ResourcesServer) -> dict:
        failed = MagicMock(ok=False, status=500)
        failed.text = AsyncMock(return_value="stop")
        server.server_client.post = AsyncMock(return_value=failed)
        with pytest.raises(RuntimeError):
            await server._run_retrieval("prompt")
        return server.server_client.post.call_args.kwargs["json"].model_dump(exclude_unset=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "request_params, fallback, expected",
        [
            ({}, None, "absent"),
            ({}, 8192, 8192),
            ({"max_output_tokens": 4096}, None, 4096),
            ({"max_output_tokens": 4096}, 8192, 4096),
            ({"max_output_tokens": None}, None, None),
            ({"max_output_tokens": None}, 8192, 8192),
        ],
    )
    async def test_retrieval_output_budget(self, request_params, fallback, expected) -> None:
        server = _make_server(
            retrieval_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[], **request_params),
            retrieval_max_output_tokens=fallback,
        )
        body = await self._sent_retrieval_body(server)
        if expected == "absent":
            assert "max_output_tokens" not in body
        else:
            assert body["max_output_tokens"] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "overrides, expected_roles",
        [
            ({}, ["system", "user"]),
            ({"retrieval_system_prompt_fpath": None}, ["user"]),
            ({"retrieval_system_prompt_fpath": None, "retrieval_system_prompt": "Inline."}, ["system", "user"]),
        ],
    )
    async def test_retrieval_system_message(self, overrides, expected_roles) -> None:
        server = _make_server(**overrides)
        body = await self._sent_retrieval_body(server)
        assert [message["role"] for message in body["input"]] == expected_roles
        assert body["input"][-1]["content"] == "prompt"

    @pytest.mark.asyncio
    async def test_retrieve_missing_key_errors(self) -> None:
        server = _make_server()
        out = await server._dispatch_tool(
            "retrieve_information", _mock_request(), {"prompt": "Use {{missing}} please"}
        )
        assert "not found in the data storage" in out["results"]


# ============================================================================
# Session lifecycle
# ============================================================================


class TestSession:
    @pytest.mark.asyncio
    async def test_seed_resets_state(self) -> None:
        server = _make_server()
        req = _mock_request()
        server._get_session_storage(_TEST_SESSION_ID)["stale"] = "old"
        await server.seed_session(req, MagicMock())
        assert server._get_session_storage(_TEST_SESSION_ID) == {}
        assert _TEST_SESSION_ID in server._session_start_times


# ============================================================================
# verify(): per-criterion rubric judge
# ============================================================================


class TestRubricParsing:
    @pytest.mark.parametrize(
        "rubric",
        [
            None,
            "",
            "not json",
            json.dumps({"criteria": "a dict, not a list"}),
            json.dumps([]),
            json.dumps([{"operator": "op"}]),  # no criteria key
            json.dumps([{"criteria": "   "}]),  # blank criteria
        ],
    )
    def test_unusable_rubrics_yield_no_criteria(self, rubric) -> None:
        assert FinanceAgentV2ResourcesServer._parse_rubric(rubric) == []

    def test_parses_criteria_and_operator(self) -> None:
        rubric = json.dumps(
            [
                {"operator": "finance_agent_v2_operator", "criteria": " Revenue was $391.0 billion "},
                {"criteria": "Sentiment was positive"},
            ]
        )
        # No modifiers: the pre-Aug-2026 schema, which must degenerate to unweighted
        # and ungating so old datasets still reverify to the numbers they were scored at.
        assert FinanceAgentV2ResourcesServer._parse_rubric(rubric) == [
            {
                "criteria": "Revenue was $391.0 billion",
                "operator": "finance_agent_v2_operator",
                "severity": 1.0,
                "must_pass": False,
            },
            {"criteria": "Sentiment was positive", "operator": None, "severity": 1.0, "must_pass": False},
        ]

    def test_parses_severity_and_must_pass(self) -> None:
        rubric = json.dumps(
            [
                {"criteria": _C1, "modifiers": {"severity": 3.0, "category": "must_pass"}},
                {"criteria": _C2, "modifiers": {"severity": 2.0}},
                {"criteria": _C3, "modifiers": {"category": "nice_to_have"}},
            ]
        )
        parsed = FinanceAgentV2ResourcesServer._parse_rubric(rubric)
        assert [(c["severity"], c["must_pass"]) for c in parsed] == [(3.0, True), (2.0, False), (1.0, False)]

    @pytest.mark.parametrize(
        "modifiers",
        [
            {},
            {"severity": None},
            {"severity": "high"},  # not a number
            {"severity": 0},  # a zero-weight criterion that still gates reads as a bug
            {"severity": -2.0},
            {"severity": float("nan")},
            {"severity": float("inf")},
            "not a dict",
        ],
    )
    def test_unusable_severity_falls_back_to_one(self, modifiers) -> None:
        """A malformed weight on one criterion must not throw away a finished rollout."""
        rubric = json.dumps([{"criteria": _C1, "modifiers": modifiers}])
        assert FinanceAgentV2ResourcesServer._parse_rubric(rubric)[0]["severity"] == 1.0

    def test_must_pass_survives_an_unusable_severity(self) -> None:
        rubric = json.dumps([{"criteria": _C1, "modifiers": {"severity": "high", "category": "must_pass"}}])
        parsed = FinanceAgentV2ResourcesServer._parse_rubric(rubric)[0]
        assert (parsed["severity"], parsed["must_pass"]) == (1.0, True)


def _judgement(score, severity=1.0, must_pass=False, criteria=None) -> RubricJudgement:
    return RubricJudgement(
        criteria=criteria or f"criterion s={severity} mp={must_pass} score={score}",
        score=score,
        severity=severity,
        must_pass=must_pass,
    )


class TestPartialCredit:
    """The aggregation Vals's leaderboard number is defined by.

    Exercised directly rather than only through verify() so the arithmetic is
    pinned without a judge in the loop.
    """

    def test_unweighted_ungated_matches_a_plain_mean(self) -> None:
        """The pre-Aug-2026 behaviour, which old datasets must still degenerate to."""
        scores = aggregate_rubric_scores([_judgement(1), _judgement(1), _judgement(0), _judgement(0)])
        assert scores["rubric_partial_credit"] == 0.5
        assert scores["rubric_fraction"] == 0.5
        assert scores["rubric_all_pass"] is False

    def test_severity_weights_the_fraction(self) -> None:
        """Failing the 3.0 criterion costs far more than failing a 1.0 one."""
        judgements = [_judgement(1, severity=1.0), _judgement(1, severity=1.0), _judgement(0, severity=3.0)]
        scores = aggregate_rubric_scores(judgements)
        assert scores["rubric_weight_total"] == 5.0
        assert scores["rubric_weight_passed"] == 2.0
        assert scores["rubric_partial_credit"] == pytest.approx(0.4)
        # The unweighted view still says 2 of 3, which is the point of keeping both.
        assert scores["rubric_fraction"] == pytest.approx(2 / 3)

    def test_failed_dealbreaker_forfeits_everything(self) -> None:
        judgements = [_judgement(1, severity=3.0), _judgement(1, severity=3.0), _judgement(0, must_pass=True)]
        scores = aggregate_rubric_scores(judgements)
        assert scores["rubric_partial_credit"] == 0.0
        # The ungated fraction is what the gate cost — 86% of the weight passed.
        assert scores["rubric_weighted_fraction"] == pytest.approx(6 / 7)
        assert scores["rubric_dealbreakers_failed"] == 1

    def test_passed_dealbreaker_does_not_gate(self) -> None:
        scores = aggregate_rubric_scores([_judgement(1, must_pass=True), _judgement(0)])
        assert scores["rubric_partial_credit"] == 0.5
        assert (scores["rubric_dealbreakers_total"], scores["rubric_dealbreakers_failed"]) == (1, 0)

    def test_unresolved_dealbreaker_gates_like_a_failure(self) -> None:
        """An absent verdict is not a pass, so it cannot be treated as one. verify()
        pairs this with judge_error so the row stays filterable."""
        scores = aggregate_rubric_scores([_judgement(None, must_pass=True), _judgement(1)])
        assert scores["rubric_partial_credit"] == 0.0
        assert scores["rubric_dealbreakers_failed"] == 1
        assert scores["rubric_unresolved"] == 1

    def test_unresolved_criterion_weighs_as_a_miss(self) -> None:
        scores = aggregate_rubric_scores([_judgement(None, severity=2.0), _judgement(1, severity=2.0)])
        assert scores["rubric_partial_credit"] == 0.5
        assert scores["rubric_all_pass"] is False

    def test_all_pass_scores_one(self) -> None:
        scores = aggregate_rubric_scores([_judgement(1, severity=3.0, must_pass=True), _judgement(1)])
        assert scores["rubric_partial_credit"] == 1.0
        assert scores["rubric_all_pass"] is True

    def test_no_criteria_is_zero_not_a_crash(self) -> None:
        scores = aggregate_rubric_scores([])
        assert scores["rubric_partial_credit"] == 0.0
        assert scores["rubric_weighted_fraction"] is None
        assert scores["rubric_fraction"] is None


class TestScoreExtraction:
    @pytest.mark.parametrize("score", [0, 1])
    def test_bare_json(self, score) -> None:
        assert FinanceAgentV2ResourcesServer._extract_score(_verdict(score)) == score

    def test_fenced_json(self) -> None:
        assert FinanceAgentV2ResourcesServer._extract_score(f"Here:\n```json\n{_verdict(1)}\n```") == 1

    def test_last_object_wins(self) -> None:
        """A worked example quoted while reasoning must not outrank the verdict."""
        text = f"I recall the format {_verdict(0)} but for this answer: {_verdict(1)}"
        assert FinanceAgentV2ResourcesServer._extract_score(text) == 1

    @pytest.mark.parametrize("text", [_LATEX_EVIDENCE_VERDICT, f"```json\n{_LATEX_EVIDENCE_VERDICT}\n```"])
    def test_braces_inside_quoted_evidence(self, text) -> None:
        """Regression: the 27Q run lost a whole question to this reply shape.

        LaTeX subscripts in the quoted evidence (``EBITDAR_{WMT}``) end a ``{.*?}``
        match on the inner brace, so extraction has to be brace-balanced.
        """
        assert FinanceAgentV2ResourcesServer._extract_score(text) == 1
        assert "EBITDAR_{WMT}" in FinanceAgentV2ResourcesServer._extract_json_payload(text)["extracted_evidence"]

    def test_nested_object_scores(self) -> None:
        assert FinanceAgentV2ResourcesServer._extract_score('{"detail": {"unit": "millions"}, "score": 0}') == 0

    def test_escaped_quote_before_brace(self) -> None:
        """An escaped quote must not end string tracking early."""
        assert FinanceAgentV2ResourcesServer._extract_score('{"extracted_evidence": "a \\" b_{c}", "score": 1}') == 1

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "   ",
            "The criterion is satisfied.",  # no JSON at all
            '{"score": "pass"}',  # strings are not verdicts
            '{"score": 1.0}',  # nor floats
            '{"score": true}',  # nor bools
            '{"score": 2}',  # nor out-of-range ints
            '{"reason": "no score key"}',
            "{not valid json}",
            '{"extracted_evidence": "x", "score": 1',  # truncated: never closed
        ],
    )
    def test_unusable_replies(self, text) -> None:
        assert FinanceAgentV2ResourcesServer._extract_score(text) is None


class TestVerifyRubricJudge:
    @pytest.mark.asyncio
    async def test_all_criteria_pass(self) -> None:
        server, stub = _rubric_server({_C1: [1, 1, 1], _C2: [1, 1, 1]})
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1, _C2)))

        assert res.reward == 1.0
        assert (res.rubric_total, res.rubric_passed, res.rubric_unresolved) == (2, 2, 0)
        assert res.rubric_fraction == 1.0
        assert res.rubric_all_pass is True
        assert res.judge_error is None
        assert stub.calls[_C1] == 3
        assert all(j.unanimous for j in res.rubric_judgements)

    @pytest.mark.asyncio
    async def test_one_criterion_fails_earns_partial_credit(self) -> None:
        """Reward is graded, not binary: missing one of three non-gating criteria
        keeps two thirds of the credit."""
        server, _ = _rubric_server({_C1: [1, 1, 1], _C2: [0, 0, 0], _C3: [1, 1, 1]})
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1, _C2, _C3)))

        assert res.reward == pytest.approx(2 / 3)
        assert res.rubric_partial_credit == pytest.approx(2 / 3)
        assert res.rubric_passed == 2
        assert res.rubric_fraction == pytest.approx(2 / 3)
        assert res.rubric_all_pass is False
        assert res.judge_error is None
        by_criterion = {j.criteria: j for j in res.rubric_judgements}
        assert by_criterion[_C2].score == 0
        assert by_criterion[_C2].votes == [0, 0, 0]

    @pytest.mark.asyncio
    async def test_severity_and_dealbreakers_flow_from_rubric_to_reward(self) -> None:
        """End-to-end: the dataset's modifiers reach the reward, and the judge never
        sees them (it must grade a criterion the same whether or not it is fatal)."""
        rubric = json.dumps(
            [
                {"criteria": _C1, "modifiers": {"severity": 3.0}},
                {"criteria": _C2, "modifiers": {"severity": 1.0, "category": "must_pass"}},
            ]
        )
        server, stub = _rubric_server({_C1: [1, 1, 1], _C2: [0, 0, 0]})
        res = await server.verify(_mock_request(), _submitted_request(rubric))

        assert res.reward == 0.0  # the dealbreaker gates
        assert res.rubric_weighted_fraction == pytest.approx(0.75)  # 3 of 4 weight passed
        assert (res.rubric_dealbreakers_total, res.rubric_dealbreakers_failed) == (1, 1)
        by_criterion = {j.criteria: j for j in res.rubric_judgements}
        assert (by_criterion[_C1].severity, by_criterion[_C1].must_pass) == (3.0, False)
        assert (by_criterion[_C2].severity, by_criterion[_C2].must_pass) == (1.0, True)
        assert not any("severity" in p or "must_pass" in p for p in stub.prompts)

    @pytest.mark.asyncio
    async def test_weighting_is_backward_compatible_without_modifiers(self) -> None:
        """A rubric with no modifiers scores exactly as it did before weighting."""
        server, _ = _rubric_server({_C1: [1, 1, 1], _C2: [0, 0, 0]})
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1, _C2)))

        assert res.reward == 0.5 == res.rubric_fraction
        assert res.rubric_dealbreakers_total == 0

    @pytest.mark.asyncio
    async def test_majority_vote_resolves_and_flags_disagreement(self) -> None:
        server, _ = _rubric_server({_C1: [1, 1, 0], _C2: [0, 0, 1]})
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1, _C2)))

        by_criterion = {j.criteria: j for j in res.rubric_judgements}
        assert by_criterion[_C1].score == 1
        assert (by_criterion[_C1].votes_for, by_criterion[_C1].votes_against) == (2, 1)
        assert by_criterion[_C1].unanimous is False
        assert by_criterion[_C2].score == 0
        assert (by_criterion[_C2].votes_for, by_criterion[_C2].votes_against) == (1, 2)
        assert by_criterion[_C2].unanimous is False
        # A 2-1 pass still counts as a pass.
        assert res.rubric_passed == 1

    @pytest.mark.asyncio
    async def test_stops_at_required_successes(self) -> None:
        """The attempt cap is a ceiling, not a target: 3 clean verdicts end it."""
        server, stub = _rubric_server({_C1: [1] * 10})
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1)))

        assert stub.calls[_C1] == 3
        assert res.rubric_judgements[0].attempts_used == 3

    @pytest.mark.asyncio
    async def test_unparseable_replies_are_retried(self, no_sleep) -> None:
        server, stub = _rubric_server({_C1: ["I think it passes.", '{"score": "pass"}', 1, 1, 1]})
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1)))

        judgement = res.rubric_judgements[0]
        assert judgement.score == 1
        assert judgement.parse_failures == 2
        assert judgement.api_failures == 0
        assert judgement.attempts_used == 5
        assert stub.calls[_C1] == 5
        assert res.reward == 1.0

    @pytest.mark.asyncio
    async def test_api_errors_are_retried(self, no_sleep) -> None:
        server, _ = _rubric_server({_C1: [RuntimeError("connection reset"), TimeoutError(), 0, 0, 0]})
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1)))

        judgement = res.rubric_judgements[0]
        assert judgement.score == 0
        assert judgement.api_failures == 2
        assert judgement.parse_failures == 0
        assert res.reward == 0.0
        assert res.judge_error is None  # resolved, just not satisfied

    @pytest.mark.asyncio
    async def test_empty_reply_counts_as_api_failure(self, no_sleep) -> None:
        """No visible text usually means the token budget went to hidden reasoning,
        which is an infrastructure failure rather than a bad verdict."""
        server, _ = _rubric_server({_C1: ["", 1, 1, 1]})
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1)))

        assert res.rubric_judgements[0].api_failures == 1
        assert res.rubric_judgements[0].parse_failures == 0

    @pytest.mark.asyncio
    async def test_starved_reply_escalates_output_budget(self, no_sleep) -> None:
        """Running out of output budget is the one failure a bigger budget fixes."""
        server, stub = _rubric_server(
            {_C1: [_Starved(), _Starved(), 1, 1, 1]},
            judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[], max_output_tokens=1000),
        )
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1)))

        # Doubles per starved attempt, then holds once replies come back.
        assert stub.budgets == [1000, 2000, 4000, 4000, 4000]
        assert res.rubric_judgements[0].score == 1
        assert "max_output_tokens" in res.rubric_judgements[0].failed_reply_samples[0]

    @pytest.mark.asyncio
    async def test_parse_failure_does_not_escalate_budget(self, no_sleep) -> None:
        """An unparseable reply is not a budget problem, so retries must not inflate
        the budget (nor, as an earlier version did, degrade reasoning effort)."""
        server, stub = _rubric_server(
            {_C1: ["I think it passes.", 1, 1, 1]},
            judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[], max_output_tokens=1000),
        )
        await server.verify(_mock_request(), _submitted_request(_rubric(_C1)))

        assert stub.budgets == [1000] * 4

    @pytest.mark.asyncio
    async def test_failed_replies_sampled_for_debugging(self, no_sleep) -> None:
        """Failed reply text is what identifies a parse bug, so keep a bounded sample."""
        server, _ = _rubric_server({_C1: ["nope"] * 5 + [1, 1, 1]})
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1)))

        samples = res.rubric_judgements[0].failed_reply_samples
        assert len(samples) == 3  # capped, though 5 attempts failed
        assert res.rubric_judgements[0].parse_failures == 5
        assert all("no integer 0/1 score" in s and "nope" in s for s in samples)

    @pytest.mark.asyncio
    async def test_exhausted_attempts_leave_criterion_unresolved(self, no_sleep) -> None:
        """Never reaching 3 verdicts is a judge failure, not a miss: the judge
        answered every time without a verdict, so verify raises a JudgeError
        for judge_failsafe to mask, rather than scoring the row."""
        server, stub = _rubric_server({_C1: [1, 1] + ["garbage"] * 20, _C2: [1, 1, 1]})
        with pytest.raises(JudgeError) as raised:
            await server.verify(_mock_request(), _submitted_request(_rubric(_C1, _C2)))

        assert stub.calls[_C1] == 10  # judge_max_attempts, then gives up
        assert "1/2 criteria unresolved" in str(raised.value)
        assert "no integer 0/1 score" in str(raised.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "replies, cause",
        [
            # judge transport down
            ([RuntimeError("connection reset")] * 20, "judge call failed: RuntimeError: connection reset"),
            ([TimeoutError()] * 20, "judge call failed: TimeoutError"),
            # judge output cut at its own max_output_tokens
            ([_Starved()] * 20, "judge reply incomplete (incomplete_details.reason=max_output_tokens)"),
        ],
    )
    async def test_judge_outage_is_a_judge_failure(self, no_sleep, replies, cause) -> None:
        server, _ = _rubric_server({_C1: replies, _C2: [1, 1, 1]})
        with pytest.raises(JudgeError) as raised:
            await server.verify(_mock_request(), _submitted_request(_rubric(_C1, _C2)))

        assert f"1/2 criteria unresolved (e.g. {cause}" in str(raised.value)

    @pytest.mark.asyncio
    async def test_judge_reply_truncated_mid_verdict_is_unparseable(self, no_sleep) -> None:
        """A partial reply cut at the judge's token limit carries no verdict."""
        server, _ = _rubric_server({_C1: ['{"extracted_evidence": "x", "score": 1'] * 20})
        with pytest.raises(JudgeError) as raised:
            await server.verify(_mock_request(), _submitted_request(_rubric(_C1)))

        assert "1/1 criteria unresolved (e.g. judge reply had no integer 0/1 score)" in str(raised.value)

    @pytest.mark.asyncio
    async def test_unresolved_dealbreaker_is_masked_not_zeroed(self, no_sleep) -> None:
        rubric = json.dumps(
            [
                {"criteria": _C1, "modifiers": {"category": "must_pass"}},
                {"criteria": _C2},
            ]
        )
        server, _ = _rubric_server({_C1: ["garbage"] * 20, _C2: [1, 1, 1]})
        with pytest.raises(JudgeError):
            await server.verify(_mock_request(), _submitted_request(rubric))

    @pytest.mark.asyncio
    async def test_judge_failsafe_masks_an_unresolved_row(self, no_sleep) -> None:
        """The served verify (wrapped in judge_failsafe) returns the row masked, out of training."""
        server, _ = _rubric_server({_C1: [RuntimeError("judge down")] * 20})
        wrapped = judge_failsafe(server.verify)
        res = await wrapped(request=_mock_request(), body=_submitted_request(_rubric(_C1)))

        row = json.loads(res.body)
        assert row["mask_sample"] is True
        assert row["failure_kind"] == JUDGE_FAILED
        assert row["reward"] == 0.0
        assert "criteria unresolved" in row["failure_reason"]

    @pytest.mark.asyncio
    async def test_judged_failure_is_trained_not_masked(self, no_sleep) -> None:
        """A criterion the judge resolved as not met is the model's miss: scored, never masked."""
        server, _ = _rubric_server({_C1: [0, 0, 0], _C2: [1, 1, 1]})
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1, _C2)))

        assert res.reward == 0.5
        assert res.mask_sample is False
        assert res.judge_error is None

    @pytest.mark.asyncio
    async def test_evidence_and_reason_recorded_per_vote(self) -> None:
        server, _ = _rubric_server({_C1: [_verdict(1, evidence="revenue of $391.0B", reason="exact match"), 1, 1]})
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1)))

        judgement = res.rubric_judgements[0]
        assert judgement.evidence[0] == "revenue of $391.0B"
        assert judgement.reasons[0] == "exact match"
        assert len(judgement.evidence) == len(judgement.votes) == 3

    @pytest.mark.asyncio
    async def test_prompt_carries_question_answer_and_single_criterion(self) -> None:
        server, stub = _rubric_server({_C1: [1, 1, 1], _C2: [1, 1, 1]})
        await server.verify(_mock_request(), _submitted_request(_rubric(_C1, _C2)))

        prompts_for_c1 = [p for p in stub.prompts if _C1 in p]
        assert prompts_for_c1
        prompt = prompts_for_c1[0]
        assert "What was revenue?" in prompt
        assert _ANSWER in prompt
        # One criterion per call: the judge never sees the rest of the rubric.
        assert _C2 not in prompt
        # The guardrail that keeps the question from becoming extra requirements.
        assert "Use the question only for scope/disambiguation" in prompt
        # Placeholders were all substituted.
        for placeholder in ("{question}", "{generated_answer}", "{criterion}"):
            assert placeholder not in prompt

    @pytest.mark.asyncio
    async def test_no_submission_is_zero_without_judge_spend(self) -> None:
        server, stub = _rubric_server({_C1: [1, 1, 1]})
        request = _make_verify_request(
            _make_response(_msg("It's $391 billion but I won't submit.")), rubric=_rubric(_C1)
        )
        res = await server.verify(_mock_request(), request)

        assert res.reward == 0.0
        assert res.judge_error is None  # a real failure, not a judge problem
        assert res.mask_sample is False  # the model's fault, so it is trained
        assert res.rubric_judgements is None
        assert sum(stub.calls.values()) == 0
        # Scored zero rather than left unset, so every mean sees this rollout the
        # way mean/reward already does.
        assert res.rubric_partial_credit == 0.0
        assert res.rubric_all_pass is False
        assert res.rubric_fraction == 0.0
        assert res.rubric_weighted_fraction == 0.0
        # The criteria it failed to answer still count, so mean/rubric_total covers
        # the same rollouts as the score means.
        assert res.rubric_total == 1

    @pytest.mark.parametrize(
        "arguments",
        [
            '["final_result", "x"]',  # decodes to a list, not an object
            '"just a string"',
            "17",
            '{"final_result": {"answer": "$391B"}}',  # not a string
            '{"final_result": 391}',
            '{"final_result": null}',
            "{not json at all",
        ],
    )
    @pytest.mark.asyncio
    async def test_a_malformed_submission_scores_zero_instead_of_raising(self, arguments: str) -> None:
        """Tool arguments are model-authored, so verify has to survive any shape
        the model emits rather than failing the whole rollout."""
        server, stub = _rubric_server({_C1: [1, 1, 1]})
        request = _make_verify_request(
            _make_response(_tool_call("submit_final_result", arguments)), rubric=_rubric(_C1)
        )
        res = await server.verify(_mock_request(), request)

        assert res.reward == 0.0
        assert res.rubric_partial_credit == 0.0
        assert res.judge_error is None
        assert sum(stub.calls.values()) == 0  # no judge spend on an unusable answer

    @pytest.mark.asyncio
    async def test_no_submission_and_no_rubric_is_still_a_give_up(self) -> None:
        """An unscorable rubric must not reclassify a give-up as a judge problem:
        the no-submission result is the model's, and outranks the missing rubric."""
        server, stub = _rubric_server({_C1: [1, 1, 1]})
        request = _make_verify_request(_make_response(_msg("No submission here.")), rubric="not json")
        res = await server.verify(_mock_request(), request)

        assert res.reward == 0.0
        assert res.judge_error is None
        assert res.mask_sample is False
        assert res.rubric_partial_credit == 0.0
        assert res.rubric_total == 0
        assert sum(stub.calls.values()) == 0

    @pytest.mark.asyncio
    async def test_agent_stop_reason_reaches_the_rollout(self) -> None:
        """verify() must pass the agent's stop_reason through, or the results file
        cannot tell a truncated trajectory from a wrong answer."""
        response = _make_response(_tool_call("submit_final_result", json.dumps({"final_result": _ANSWER})))
        response.metadata = {"stop_reason": "max_time", "steps": "42"}
        server, _ = _rubric_server({_C1: [1, 1, 1]})

        res = await server.verify(_mock_request(), _make_verify_request(response, rubric=_rubric(_C1)))

        assert res.response.metadata == {"stop_reason": "max_time", "steps": "42"}

    @pytest.mark.asyncio
    async def test_missing_rubric_is_flagged_as_unscorable(self) -> None:
        server, stub = _rubric_server({})
        res = await server.verify(_mock_request(), _submitted_request(None))

        assert res.reward == 0.0
        assert res.judge_error is not None
        # Missing task data is not the model's fault.
        assert res.mask_sample is True
        assert res.failure_kind == VERIFIER_ERROR
        assert sum(stub.calls.values()) == 0

    @pytest.mark.asyncio
    async def test_no_judge_server_is_flagged_as_unscorable(self) -> None:
        server = _make_server(judge_model_server=None)
        res = await server.verify(_mock_request(), _submitted_request(_rubric(_C1)))

        assert res.reward == 0.0
        assert res.rubric_total == 1
        assert res.judge_error is not None
        assert res.mask_sample is True
        assert res.failure_kind == VERIFIER_ERROR

    @pytest.mark.asyncio
    @pytest.mark.parametrize("concurrency", [1, 2, 4])
    async def test_concurrency_semaphore_is_respected(self, concurrency) -> None:
        criteria = [_C1, _C2, _C3, "Margin expanded"]
        server, stub = _rubric_server({c: [1, 1, 1] for c in criteria}, judge_max_concurrency=concurrency)
        res = await server.verify(_mock_request(), _submitted_request(_rubric(*criteria)))

        assert res.reward == 1.0
        assert stub.max_in_flight == concurrency


# ============================================================================
# Aggregate metrics
# ============================================================================


class TestAggregateMetrics:
    def _rollout(self, **overrides) -> dict:
        rollout = {
            "reward": 1.0,
            "rubric_total": 2,
            "rubric_passed": 2,
            "rubric_unresolved": 0,
            "rubric_fraction": 1.0,
            "rubric_all_pass": True,
            "rubric_partial_credit": 1.0,
            "rubric_weighted_fraction": 1.0,
            "rubric_dealbreakers_total": 1,
            "rubric_dealbreakers_failed": 0,
            "judge_error": None,
            "rubric_judgements": [
                {"criteria": _C1, "score": 1, "unanimous": True, "attempts_used": 3},
                {"criteria": _C2, "score": 1, "unanimous": True, "attempts_used": 3},
            ],
        }
        rollout.update(overrides)
        return rollout

    def test_empty_input(self) -> None:
        assert _make_server().compute_metrics([]) == {}

    def test_pools_criteria_across_rollouts(self) -> None:
        partial = self._rollout(
            reward=0.0,
            rubric_passed=1,
            rubric_fraction=0.5,
            rubric_all_pass=False,
            rubric_partial_credit=0.0,
            rubric_weighted_fraction=0.5,
            rubric_dealbreakers_failed=1,
            rubric_judgements=[
                {"criteria": _C1, "score": 1, "unanimous": False, "attempts_used": 3, "parse_failures": 1},
                {"criteria": _C2, "score": 0, "unanimous": True, "attempts_used": 4, "api_failures": 1},
            ],
        )
        metrics = _make_server().compute_metrics([[self._rollout()], [partial]])

        assert metrics["mean/rubric_fraction"] == 0.75
        assert metrics["mean/rubric_all_pass"] == 0.5
        assert metrics["mean/rubric_partial_credit"] == 0.5
        # Reported next to partial credit so the cost of the gate is visible: half
        # the weight passed in the second rollout, and the dealbreaker took it all.
        assert metrics["mean/rubric_weighted_fraction"] == 0.75
        assert metrics["mean/rubric_dealbreaker_tripped"] == 0.5
        assert metrics["rubric/dealbreakers_failed"] == 1
        # Denominator is criteria, not questions.
        assert metrics["rubric/criteria_total"] == 4
        assert metrics["mean/criterion_pass_rate"] == 0.75
        assert metrics["mean/judge_disagreement_rate"] == 0.25
        assert metrics["rubric/parse_failures"] == 1
        assert metrics["rubric/api_failures"] == 1
        assert metrics["rubric/mean_attempts_per_criterion"] == pytest.approx(3.25)

    def test_unresolved_criteria_excluded_from_rates_but_counted(self) -> None:
        unresolved = self._rollout(
            reward=0.0,
            rubric_passed=1,
            rubric_unresolved=1,
            rubric_fraction=0.5,
            rubric_all_pass=False,
            judge_error="1/2 criteria unresolved",
            rubric_judgements=[
                {"criteria": _C1, "score": 1, "unanimous": True, "attempts_used": 3},
                {"criteria": _C2, "score": None, "unanimous": None, "attempts_used": 10},
            ],
        )
        metrics = _make_server().compute_metrics([[unresolved]])

        assert metrics["rubric/criteria_unresolved"] == 1
        assert metrics["rubric/criteria_resolved"] == 1
        assert metrics["mean/criterion_pass_rate"] == 1.0
        assert metrics["rubric/rollouts_with_judge_error"] == 1

    def test_no_submission_rollout_counted_separately(self) -> None:
        no_submit = {"reward": 0.0, "rubric_judgements": None, "judge_error": None}
        metrics = _make_server().compute_metrics([[no_submit]])

        assert metrics["rubric/rollouts_without_submission"] == 1
        assert metrics["rubric/criteria_total"] == 0
        assert "mean/criterion_pass_rate" not in metrics
        # A rollout with nothing to grade had no dealbreaker to trip, so counting it
        # would dilute the rate with rows that were never eligible to fail one.
        assert "mean/rubric_dealbreaker_tripped" not in metrics
        # Scored zero even though the fields are absent, which is what lets a run
        # collected before verify() wrote them be re-aggregated without rejudging.
        assert metrics["mean/rubric_partial_credit"] == 0.0
        assert metrics["mean/rubric_all_pass"] == 0.0
        assert metrics["mean/rubric_fraction"] == 0.0
        assert metrics["mean/rubric_weighted_fraction"] == 0.0

    def test_give_up_is_not_double_counted_once_verify_writes_the_zeros(self) -> None:
        """Rollouts collected after the fix carry explicit zeros, so the aggregator
        must not add a second one for the same rollout."""
        scored_give_up = {
            "reward": 0.0,
            "rubric_judgements": None,
            "judge_error": None,
            "rubric_fraction": 0.0,
            "rubric_all_pass": False,
            "rubric_partial_credit": 0.0,
            "rubric_weighted_fraction": 0.0,
        }
        metrics = _make_server().compute_metrics([[self._rollout()], [scored_give_up]])

        assert metrics["rubric/rollouts_without_submission"] == 1
        assert metrics["mean/rubric_partial_credit"] == 0.5
        assert metrics["mean/rubric_all_pass"] == 0.5

    def test_repeat_metrics_include_legacy_give_up_as_zero(self) -> None:
        give_up = {"reward": 0.0, "rubric_judgements": None, "judge_error": None}
        metrics = _make_server().compute_repeat_metrics([[self._rollout()], [give_up]])

        assert metrics["mean/rubric_fraction"] == 0.5
        assert metrics["mean/rubric_partial_credit"] == 0.5
        assert "rubric/rollouts" not in metrics

    def test_judge_errors_stay_out_of_the_means_that_give_ups_join(self) -> None:
        """A give-up is a model result and scores zero; a judge failure is not, and
        must not be averaged in as if the model had answered badly."""
        broken = {"reward": 0.0, "rubric_judgements": None, "judge_error": "judge unreachable"}
        give_up = {"reward": 0.0, "rubric_judgements": None, "judge_error": None}
        metrics = _make_server().compute_metrics([[self._rollout()], [give_up], [broken]])

        assert metrics["rubric/rollouts_with_judge_error"] == 1
        assert metrics["rubric/rollouts_without_submission"] == 1
        # Two rollouts in the mean, not three: 1.0 and the give-up's zero.
        assert metrics["mean/rubric_partial_credit"] == 0.5
        assert metrics["mean/rubric_fraction"] == 0.5

    def test_legacy_rollouts_omit_the_weighted_metrics(self) -> None:
        """Pre-weighting rollouts have no partial credit to average; inventing one
        from their binary reward would mislabel a scoring change as a model result."""
        legacy = {"reward": 1.0, "rubric_fraction": 1.0, "rubric_all_pass": True, "rubric_judgements": []}
        metrics = _make_server().compute_metrics([[legacy]])

        assert metrics["mean/rubric_fraction"] == 1.0
        assert "mean/rubric_partial_credit" not in metrics
        assert "mean/rubric_weighted_fraction" not in metrics
        # It answered and scored, so it is not a give-up however few judgements it
        # kept — otherwise the zero-fill above would rewrite its score.
        assert metrics["rubric/rollouts_without_submission"] == 0

    def test_key_metrics_promote_judge_health(self) -> None:
        agent_metrics = {
            "mean/reward": 0.5,
            "mean/rubric_fraction": 0.75,
            "mean/rubric_partial_credit": 0.5,
            "std/reward": 0.1,
            "rubric/criteria_unresolved": 2,
            "rubric/rollouts_with_judge_error": 1,
            "rubric/rollouts_without_submission": 0,
            "rubric/dealbreakers_failed": 4,
            "rubric/parse_failures": 3,
        }
        key = _make_server().get_key_metrics(agent_metrics)

        assert key["mean/reward"] == 0.5
        assert key["mean/rubric_fraction"] == 0.75
        assert key["mean/rubric_partial_credit"] == 0.5
        assert "std/reward" not in key
        assert "rubric/criteria_unresolved" not in key
        assert "rubric/rollouts_with_judge_error" not in key
        # Dealbreakers explain most of the gap between weighted and gated scores.
        assert key["rubric/dealbreakers_failed"] == 4
        assert "rubric/parse_failures" not in key


class TestToolErrorAndRetrievalUsageHeaders:
    """Observability headers emitted by finance_agent_v2 for tool errors and retrieval tokens."""

    def test_error_type_headers_for_unknown_unconfigured_and_budget_limit(self) -> None:
        from fastapi.testclient import TestClient

        from resources_servers.finance_agent_v2.app import _TOOL_ERROR_TYPE_HEADER

        server = _make_server(max_tool_calls=1, tavily_api_key=None)
        client = TestClient(server.setup_webserver())
        assert client.post("/seed_session", json={"question": "q"}).status_code == 200

        # Unknown tool -> invalid_tool
        r_unknown = client.post("/not_a_real_tool", json={})
        assert r_unknown.headers.get(_TOOL_ERROR_TYPE_HEADER) == "invalid_tool"

        # Unconfigured tool -> external_error (also consumes 1 tool call)
        r_unconf = client.post("/web_search", json={"search_query": "AAPL"})
        assert r_unconf.headers.get(_TOOL_ERROR_TYPE_HEADER) == "external_error"

        # Tool call budget exhausted -> budget_limit
        r_budget = client.post("/calculator", json={"expression": "1+1"})
        assert r_budget.headers.get(_TOOL_ERROR_TYPE_HEADER) == "budget_limit"

    def test_retrieve_information_emits_retrieval_usage_header_even_on_empty_output(self) -> None:
        from fastapi.testclient import TestClient

        from resources_servers.finance_agent_v2.app import (
            _RETRIEVAL_USAGE_HEADER,
            _TOOL_ERROR_TYPE_HEADER,
        )

        server = _make_server(
            retrieval_model_server=ModelServerRef(type="responses_api_models", name="ret_model"),
        )
        client = TestClient(server.setup_webserver())
        assert client.post("/seed_session", json={"question": "q"}).status_code == 200
        # Seed a stored document for the session
        session_id = next(iter(server._data_storage))
        server._data_storage[session_id]["doc1"] = "Revenue was $100B."

        # 1) Normal retrieval response with reasoning_tokens
        ok_resp = MagicMock(ok=True, status=200)
        ok_resp.read = AsyncMock(
            return_value=json.dumps(
                {
                    "id": "resp_ret_1",
                    "created_at": 1.0,
                    "model": "ret_model",
                    "object": "response",
                    "output": [
                        {
                            "type": "message",
                            "id": "m1",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "Revenue is $100B.", "annotations": []}],
                        }
                    ],
                    "tools": [],
                    "parallel_tool_calls": False,
                    "tool_choice": "auto",
                    "usage": {
                        "input_tokens": 300,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens": 75,
                        "output_tokens_details": {"reasoning_tokens": 55},
                        "total_tokens": 375,
                    },
                }
            ).encode()
        )
        server.server_client.post = AsyncMock(return_value=ok_resp)

        r_ok = client.post("/retrieve_information", json={"prompt": "Extract revenue from {{doc1}}"})
        assert r_ok.status_code == 200
        assert r_ok.headers.get(_TOOL_ERROR_TYPE_HEADER) == "none"
        usage_ok = json.loads(r_ok.headers[_RETRIEVAL_USAGE_HEADER])
        assert usage_ok == {"calls": 1, "input_tokens": 300, "output_tokens": 75, "reasoning_tokens": 55}

        # 2) Empty output (e.g. truncated after reasoning) -> external_error, yet tokens still captured!
        empty_resp = MagicMock(ok=True, status=200)
        empty_resp.read = AsyncMock(
            return_value=json.dumps(
                {
                    "id": "resp_ret_2",
                    "created_at": 2.0,
                    "model": "ret_model",
                    "object": "response",
                    "output": [],
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "tools": [],
                    "parallel_tool_calls": False,
                    "tool_choice": "auto",
                    "usage": {
                        "input_tokens": 450,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens": 2048,
                        "output_tokens_details": {"reasoning_tokens": 2048},
                        "total_tokens": 2498,
                    },
                }
            ).encode()
        )
        server.server_client.post = AsyncMock(return_value=empty_resp)

        r_empty = client.post("/retrieve_information", json={"prompt": "Extract revenue from {{doc1}}"})
        assert r_empty.status_code == 200
        assert r_empty.headers.get(_TOOL_ERROR_TYPE_HEADER) == "external_error"
        usage_empty = json.loads(r_empty.headers[_RETRIEVAL_USAGE_HEADER])
        assert usage_empty == {"calls": 1, "input_tokens": 450, "output_tokens": 2048, "reasoning_tokens": 2048}

        # 3) Missing key -> tool_usage_error, no retrieval usage header
        r_missing_key = client.post("/retrieve_information", json={"prompt": "Read {{no_such_key}}"})
        assert r_missing_key.headers.get(_TOOL_ERROR_TYPE_HEADER) == "tool_usage_error"
        assert _RETRIEVAL_USAGE_HEADER not in r_missing_key.headers

    def test_get_key_metrics_excludes_obs_means(self) -> None:
        from resources_servers.finance_agent_v2.frontier_finance_grading import frontier_finance_key_metrics

        agent_metrics = {
            "mean/reward": 0.6,
            "mean/rubric_partial_credit": 0.6,
            "mean/obs_tool_calls_total": 5.0,
            "mean/obs_agent_output_tokens": 1200.0,
            "frontier_finance/num_records": 10,
        }
        v2_key = _make_server().get_key_metrics(agent_metrics)
        assert "mean/reward" in v2_key
        assert "mean/rubric_partial_credit" in v2_key
        assert "mean/obs_tool_calls_total" not in v2_key
        assert "mean/obs_agent_output_tokens" not in v2_key

        ff_key = frontier_finance_key_metrics(agent_metrics)
        assert "mean/reward" in ff_key
        assert "frontier_finance/num_records" in ff_key
        assert "mean/obs_tool_calls_total" not in ff_key
        assert "mean/obs_agent_output_tokens" not in ff_key
