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
"""Tests for the stem_judge server: length guards, the boxed/free answer contract,
verdict and rubric parsing, and the shipped config."""

import asyncio
import hashlib
import json
import multiprocessing as mp
import os
import signal
import socket
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import yaml
from anyio import CancelScope
from pydantic import ValidationError
from pytest import approx, fixture, mark, raises

from nemo_gym.client import ServerClient
from nemo_gym.core import (
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputRefusal,
    NeMoGymResponseOutputText,
    NeMoGymResponseReasoningItem,
    NeMoGymSummary,
    RequestFailureLog,
    model_sampling_context,
    rollout_context,
    verifier_invocation_context,
)
from nemo_gym.data import load_task_data_schema, validate_jsonl_rows
from nemo_gym.server_runtime import ReverifyMode, verifier_observability
from nemo_gym.trajectory import VerifierInvocation, grading_result_binding
from nemo_gym.verification import judge_failsafe
from resources_servers.stem_judge.app import (
    MathVerifyConfig,
    RubricCriterion,
    StemJudgeConfig,
    StemJudgeResourcesServer,
    StemJudgeVerifyRequest,
    final_answer,
    last_boxed,
    parse_criteria,
    parse_verdict,
    render_reference,
    render_rubric,
    rubric_fraction,
)
from resources_servers.stem_judge.task_data import TaskData


SERVER_DIR = Path(__file__).resolve().parents[1]
RUBRIC = [
    {"id": "r1", "points": 3, "criterion": "Final period T = 2π√(L/g)(1 + θ0²/16)"},
    {"id": "r2", "points": 2, "criterion": "Expands the period integral to second order"},
    {"id": "r3", "points": -2, "criterion": "Gives the small-angle period as the final answer"},
]


def _msg(text: str) -> NeMoGymResponseOutputMessage:
    return NeMoGymResponseOutputMessage(
        id="msg",
        content=[NeMoGymResponseOutputText(annotations=[], text=text, type="output_text")],
        role="assistant",
        status="completed",
        type="message",
    )


def _reasoning(text: str = "scratch work") -> NeMoGymResponseReasoningItem:
    return NeMoGymResponseReasoningItem(id="rs", summary=[NeMoGymSummary(text=text, type="summary_text")])


def _response(*output, truncated: bool = False) -> NeMoGymResponse:
    extra = {"incomplete_details": {"reason": "max_output_tokens"}} if truncated else {}
    return NeMoGymResponse(
        id="resp",
        created_at=0.0,
        model="m",
        object="response",
        output=list(output),
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
        **extra,
    )


def _failed_response(*output) -> NeMoGymResponse:
    """A judge reply whose operation failed: status "failed" with an error, as a provider adapter passes it on."""
    error = {"code": "server_error", "message": "judge failed"}
    return NeMoGymResponse.model_validate({**_response(*output).model_dump(), "status": "failed", "error": error})


def _split(answer: str, **kwargs) -> NeMoGymResponse:
    """A response as our model server returns it: reasoning item, then the answer."""
    return _response(_reasoning(), _msg(answer), **kwargs)


@fixture
def config() -> StemJudgeConfig:
    """The shipped config, so a change to its defaults shows up here."""
    with open(SERVER_DIR / "configs" / "stem_judge.yaml") as f:
        shipped = yaml.safe_load(f)["stem_judge"]["resources_servers"]["stem_judge"]
    for key in ("answer_prompt_template_fpath", "rubric_prompt_template_fpath"):
        shipped[key] = str(SERVER_DIR / shipped[key])
    return StemJudgeConfig(host="0.0.0.0", port=8080, **shipped)


def _server(config: StemJudgeConfig, *judge_replies: str | NeMoGymResponse) -> StemJudgeResourcesServer:
    """A server whose judge returns these replies in order; a str is a complete one-message reply."""
    client = MagicMock(spec=ServerClient)
    post = MagicMock()
    replies = [_response(_msg(r)) if isinstance(r, str) else r for r in judge_replies]
    post.read = AsyncMock(side_effect=[r.model_dump_json() for r in replies])
    client.post = AsyncMock(return_value=post)
    return StemJudgeResourcesServer(config=config, server_client=client)


def _request(response: NeMoGymResponse, expected: str = "2", **row) -> StemJudgeVerifyRequest:
    return StemJudgeVerifyRequest(
        responses_create_params=deepcopy(
            NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Q: 1+1?"}])
        ),
        response=response,
        expected_answer=expected,
        **row,
    )


def _judge_prompt(server: StemJudgeResourcesServer) -> str:
    return server.server_client.post.await_args.kwargs["json"].input[-1].content


class TestAnswerOptions:
    @mark.parametrize("preset", [False, True], ids=["v11", "cross-domain-json"])
    async def test_extra_rules_only_extend_the_rendered_guidelines(self, config, preset):
        if preset:
            config.guideline_scope = "cross_domain"
            config.verdict_mode = "yes_no_unresolved"
            config.verdict_format = "json"
        reply = '{"verdict":"correct","reason_code":"equal","evidence":"2 equals 2"}' if preset else "Judgement: yes"
        req = _request(_split(r"\boxed{2}"))
        base = _server(config, reply)
        await base.verify(req)
        original = _judge_prompt(base)
        if not preset:
            template = (SERVER_DIR / "prompt_templates" / "stem_v11.txt").read_text().strip()
            assert original == template.format(question="Q: 1+1?", expected_answer="2", generated_answer=r"\boxed{2}")

        rules = [r"Compare \frac{a}{b} exactly.", 'Treat {"id": "{question}"} as literal text.']
        server = _server(config.model_copy(update={"extra_answer_rules": rules}), reply)
        result = await server.verify(req)
        prompt = _judge_prompt(server)
        assert "take precedence" in prompt and all(rule in prompt for rule in rules)
        assert prompt.index(rules[0]) < prompt.index(rules[1])
        assert prompt.split("</rule>")[0] == original.split("</rule>")[0]
        assert result.reward == 1 and result.judge_evaluations[0].verdict_label == "Judgement: yes"

    async def test_additional_rule_reaches_model_even_on_a_math_match(self, config):
        config.math_verify = MathVerifyConfig()
        config.boxed_judge_input = "box"
        config.extra_answer_rules = ["Reject answers that omit the unit."]
        server = _server(config, "Judgement: no")
        result = await server.verify(_request(_split(r"\boxed{2}")))
        assert result.grading_status == "judged" and result.reward == 0
        assert config.extra_answer_rules[0] in _judge_prompt(server)

    def test_extra_rules_require_nonblank_text_and_an_insertion_point(self, config, tmp_path):
        with raises(ValidationError, match="extra_answer_rules"):
            StemJudgeConfig.model_validate(config.model_dump() | {"extra_answer_rules": ["  "]})
        template = tmp_path / "custom.txt"
        template.write_text("Question: {question}")
        config.answer_prompt_template_fpath = str(template)
        _server(config)
        config.extra_answer_rules = ["Check the unit."]
        with raises(ValueError, match="</rule>"):
            _server(config)

    async def test_extra_answer_rules_leave_rubric_prompt_intact(self, config):
        body = _request(_split("Proof."), answer_format="free", rubric=RUBRIC)
        reply = '{"r1":true,"r2":true,"r3":false}'
        base = _server(config, reply)
        extended = _server(config.model_copy(update={"extra_answer_rules": ["Apply the archive alias."]}), reply)
        await base.verify(body)
        await extended.verify(body)
        assert _judge_prompt(extended) == _judge_prompt(base)

    @mark.parametrize(
        "text,exact,command",
        [
            (r"\boxed{1} then \boxed {2}", "1", "2"),
            (r"\boxed{1} then \boxed {2", "1", None),
            (r"\boxed{1} then \boxed{}", None, None),
            (r"\boxed{\frac{1}{2}} and a literal \\boxed{7}", "7", r"\frac{1}{2}"),
            (r"\boxed {\{a,b\}}", None, r"\{a,b\}"),
            (r"\boxed{1} then \boxedExtra{2}", "1", "1"),
        ],
    )
    def test_box_parser(self, text, exact, command):
        assert last_boxed(text) == exact
        assert last_boxed(text, last_command=True) == command

    @mark.parametrize("scope", ["stem", "cross_domain"])
    @mark.parametrize("mode", ["binary", "yes_no_unresolved"])
    async def test_scope_and_verdict_are_independent(self, config, scope, mode):
        server = _server(
            config.model_copy(update={"guideline_scope": scope, "verdict_mode": mode}), "Judgement: 'yes'"
        )
        result = await server.verify(_request(_split(r"\boxed{2}")))
        prompt = _judge_prompt(server)
        assert ("any subject" in prompt) == (scope == "cross_domain")
        assert ("Never solve the original problem" in prompt) == (scope == "cross_domain")
        assert ("Judgement: 'unresolved'" in prompt) == (mode == "yes_no_unresolved")
        assert ("Your final judgement must be in the following format:" in prompt) == (mode == "binary")
        assert result.reward == 1.0

    @mark.parametrize(
        "reply,verdict,status,known",
        [
            ("Judgement: 'yes'\nJudgement: 'no'", "no", "judged", True),
            ("Judgement: 'no'</think>\nJudgement: 'unresolved'", "unresolved", "judge_unresolved", False),
            ("Judgement: 'yes'\nI cannot decide", "unresolved", "judge_unparsed", False),
            ("Judgement: 'yesterday'", "unresolved", "judge_unparsed", False),
        ],
    )
    async def test_saved_no_and_abstention(self, config, reply, verdict, status, known):
        server = _server(config.model_copy(update={"verdict_mode": "yes_no_unresolved"}), reply)
        result = await server.verify(
            _request(_split(r"\boxed{3}"), verdict="yes", correctness=True, evaluation_completed=True)
        )
        saved = json.loads(result.model_dump_json())
        assert saved["verdict"] == verdict and saved["grading_status"] == status
        assert saved["evaluation_completed"] is (status != "judge_unparsed")
        assert saved["failure_kind"] == ("judge_unparseable" if status == "judge_unparsed" else None)
        assert saved["mask_sample"] is (not known)
        assert saved["correctness"] is (False if known else None)
        assert saved["reward"] == 0.0
        assert saved["judge_evaluations"][0]["verdict_label"] == (
            None if status == "judge_unparsed" else f"Judgement: {verdict}"
        )
        assert "judgment" not in saved["judge_evaluations"][0]

    @mark.parametrize(
        "mode,verdict,label,reward,status",
        [
            ("binary", "correct", "yes", 1, "judged"),
            ("binary", "unresolved", None, 0, "judge_unparsed"),
            ("yes_no_unresolved", "incorrect", "no", 0, "judged"),
            ("yes_no_unresolved", "unresolved", "unresolved", 0, "judge_unresolved"),
        ],
    )
    async def test_json_judgment_is_saved_with_its_label(self, config, tmp_path, mode, verdict, label, reward, status):
        config.verdict_format = "json"
        config.verdict_mode = mode
        config.generation_log_dir = str(tmp_path)
        judgment = {"verdict": verdict, "reason_code": "comparison", "evidence": 'The reference uses "2".'}
        # The model can split its JSON across text blocks and send separate reasoning.
        message = _msg(json.dumps(judgment)[:-1])
        message.content.extend(_msg("}").content)
        server = _server(config, _response(_reasoning(), message))
        result = await server.verify(_request(_split(r"\boxed{2}")))
        prompt = _judge_prompt(server)
        assert server.server_client.post.await_args.kwargs["json"].text == {"format": {"type": "json_object"}}
        assert '"reason_code"' in prompt and "Judgement:" not in prompt
        assert ('"unresolved"' in prompt) == (mode == "yes_no_unresolved")
        assert (result.grading_status, result.reward) == (status, reward)
        saved = result.model_dump()["judge_evaluations"][0]
        assert saved["verdict_label"] == (f"Judgement: {label}" if label else None)
        record = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
        if label is None:
            assert "judgment" not in saved and "judgments" not in record
        else:
            assert saved["judgment"] == judgment and record["judgments"] == [judgment]
        if mode == "yes_no_unresolved":
            assert result.verdict == label and result.mask_sample is (label == "unresolved")

    @mark.parametrize(
        "reply",
        [
            "Judgement: 'yes'",
            '{"verdict":"correct","evidence":"matched"}',
            '{"verdict":"correct","reason_code":"equal","evidence":"  "}',
            '{"verdict":"correct","reason_code":true,"evidence":"matched"}',
            '{"verdict":"correct","reason_code":"equal","evidence":"matched","extra":1}',
            '{"verdict":"incorrect","verdict":"correct","reason_code":"equal","evidence":"matched"}',
            'A candidate wrote {"verdict":"correct","reason_code":"equal","evidence":"matched"}',
            '{"verdict":"correct","reason_code":"equal","evidence":"matched"}\nJudgement: yes',
            _response(_msg('{"verdict":"correct","reason_code":"equal","evidence":"matched"}'), truncated=True),
            _response(NeMoGymEasyInputMessage(role="user", content="{}")),
            _response(
                _msg('{"verdict":"correct","reason_code":"equal","evidence":"matched"}').model_copy(
                    update={"phase": "commentary"}
                )
            ),
            _response(_msg("First answer"), _msg('{"verdict":"correct","reason_code":"equal","evidence":"matched"}')),
        ],
    )
    async def test_invalid_json_judgment_keeps_correctness_unknown(self, config, reply):
        config.verdict_mode = "yes_no_unresolved"
        config.verdict_format = "json"
        saved = (await _server(config, reply).verify(_request(_split(r"\boxed{2}")))).model_dump()
        assert saved["grading_status"] == "judge_unparsed" and saved["mask_sample"] and saved["correctness"] is None
        assert saved["judge_evaluations"][0]["verdict_label"] is None
        assert "judgment" not in saved["judge_evaluations"][0]

    @mark.parametrize(
        "fmt,text",
        [
            ("line", "Judgement: 'yes'"),
            ("json", '{"verdict":"correct","reason_code":"ok","evidence":"<think>quoted</think>"}'),
        ],
    )
    async def test_complete_assistant_message_shapes(self, config, fmt, text):
        config.verdict_format = fmt
        config.verdict_mode = "yes_no_unresolved"
        split = _msg(text[:3])
        split.content.append(NeMoGymResponseOutputText(annotations=[], text=text[3:], type="output_text"))
        for message, expected in [
            (split, "judged"),
            (NeMoGymEasyInputMessage(role="assistant", content=text), "judged"),
            (NeMoGymEasyInputMessage(role="assistant", content=[{"type": "input_text", "text": text}]), "judged"),
            (NeMoGymEasyInputMessage(role="user", content=text), "judge_unparsed"),
            (_msg(text).model_copy(update={"phase": "commentary"}), "judge_unparsed"),
            (_msg(text).model_copy(update={"status": "incomplete"}), "judge_unparsed"),
        ]:
            result = await _server(config, _response(message)).verify(_request(_split(r"\boxed{2}")))
            assert result.grading_status == expected
            assert result.mask_sample is (expected == "judge_unparsed")

    @mark.parametrize(
        "fmt,text",
        [
            ("line", "Judgement: 'yes'"),
            ("json", '{"verdict":"correct","reason_code":"equal","evidence":"2 equals 2"}'),
        ],
    )
    async def test_commentary_before_final_verdict(self, config, fmt, text):
        config.verdict_mode = "yes_no_unresolved"
        config.verdict_format = fmt
        commentary = _msg("Interim decision").model_copy(update={"phase": "commentary"})
        final = _msg(text).model_copy(update={"phase": "final_answer"})
        server = _server(config, _response(commentary, _reasoning(), final))
        result = await server.verify(_request(_split(r"\boxed{2}")))
        assert result.reward == 1 and not result.mask_sample

    @mark.parametrize("verdict,status", [("yes", "judged"), ("no", "judged"), ("unresolved", "judge_unresolved")])
    async def test_math_match_skips_model_and_nonmatch_uses_the_same_box(self, config, verdict, status):
        config.box_parser = "last_command"
        config.boxed_judge_input = "box"
        config.verdict_mode = "yes_no_unresolved"
        config.math_verify = MathVerifyConfig()
        server = _server(config, f"Judgement: '{verdict}'")
        response = _split(r"\boxed{5} then \boxed {\frac{4}{2}}")
        result = await server.verify(_request(response))
        assert (result.reward, result.grading_status, result.judge_evaluations) == (1, "math_verified", [])
        server.server_client.post.assert_not_awaited()
        result = await server.verify(_request(response, expected="5"))
        server.server_client.post.assert_awaited_once()
        assert (result.reward, result.grading_status, result.verdict) == (float(verdict == "yes"), status, verdict)
        assert result.mask_sample is (verdict == "unresolved")
        assert _judge_prompt(server).endswith("**Student Solution**:\n" + r"\frac{4}{2}")

    @mark.parametrize(
        "options,reference,box,library_match",
        [
            ({"units": True, "bidirectional": False}, "3t", "3", True),
            ({}, "3t", "3", False),
            ({}, "0m", "0s", False),
            ({}, "0m", "0", False),
            ({}, "0m", "0m", True),
            ({}, "2", r"2 \text{ (or 3)}", False),
            ({}, r"12\,\text{J}", r"12\,\text{kJ}", False),
            ({"units": False}, "3t", "t+t+t", True),
            ({}, "0.0000001", "0.0000002", True),
            ({"precision": 12}, "0.0000001", "0.0000002", False),
            ({"units": False, "precision": 12}, "1/2", "0.5", True),
            ({"bidirectional": False}, "1", "9=1", False),
            ({}, "1", "9=1", False),
            ({"bidirectional": True}, "1", "x=2=1", False),
            ({"bidirectional": True}, "x=1", "x=2=1", False),
            ({"bidirectional": True}, "1", "x=y=1", False),
            ({"bidirectional": True}, "1", "x=2-1=1", True),
            ({"bidirectional": True}, "1", "x=1", True),
            ({"bidirectional": True}, "1", "1", True),
            ({"bidirectional": True}, "1", "2", False),
            ({}, "(1,2)", r"\{1,2\}", False),
            ({"bidirectional": True}, r"\{1,2\}", "(1,2)", False),
            ({"bidirectional": True}, "(1,2)", "(1,1+1)", True),
            ({"bidirectional": True}, r"\{1,2\}", r"\{2,1\}", True),
            ({"bidirectional": True}, r"\(\frac{1}{2}\)", "0.5", True),
            ({}, "x", "x'", False),
            ({}, "x'", "x", False),
            ({}, r"\{1,2\}", r"\{1,2,\ldots\}", False),
            ({}, "1", "x+y=1", False),
            ({}, "1", "x/y=1", False),
            ({"bidirectional": False}, "x/y=1", "1", False),
            ({}, "1", "x=@=1", False),
            ({}, "@", "@", False),
            ({}, "x=1", "y=1", False),
            ({"units": True}, "3", "x=3t", False),
            ({}, "(1,2)", "(2,1)", False),
            ({}, r"\{1,234\}", r"\{1234\}", False),
            ({}, "0.099609375", "10000000000000000.0+0.1-10000000000000000.0", False),
            ({}, "0.1", "10000000000000000.0+0.1-10000000000000000.0", True),
            ({"precision": 30}, "x+1", "x+1+1/100000000000000000000", False),
            ({"precision": 1000000000}, "1/3", "0.333333", False),
        ],
    )
    async def test_math_options_route_boxed_answers(self, config, options, reference, box, library_match):
        config.boxed_judge_input = "box"
        config.math_verify = MathVerifyConfig(**options)
        server = _server(config, "Judgement: 'no'")
        result = await server.verify(_request(_split(r"\boxed{" + box + "}"), expected=reference))
        assert result.grading_status == ("math_verified" if library_match else "judged")
        assert result.reward == float(library_match)
        assert result.model_dump().get("library_reward") == (1.0 if library_match else None)
        assert server.server_client.post.await_count == (0 if library_match else 1)
        if not library_match:
            assert _judge_prompt(server).endswith("**Student Solution**:\n" + box)

    @mark.parametrize("precision", [-1, 1.5, True])
    def test_math_precision_requires_nonnegative_decimal_places(self, precision):
        with raises(ValidationError, match="precision"):
            MathVerifyConfig(precision=precision)

    @mark.parametrize("tokens,truncated,can_grade", [(16, False, True), (17, False, False), (12, True, False)])
    @mark.parametrize("request_limit,response_limit", [(16, None), (None, 16), (16, 32), (32, 16)])
    async def test_three_way_judge_checks_completion_evidence(
        self, config, tokens, truncated, can_grade, request_limit, response_limit
    ):
        config.verdict_mode = "yes_no_unresolved"
        config.judge_responses_create_params.max_output_tokens = request_limit
        data = _response(_msg("Judgement: yes"), truncated=truncated).model_dump()
        data.update(
            status="completed",
            max_output_tokens=response_limit,
            usage={
                "input_tokens": 3,
                "output_tokens": tokens,
                "total_tokens": 3 + tokens,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        )
        server = _server(config, NeMoGymResponse.model_validate(data))
        result = await server.verify(_request(_split(r"\boxed{2}")))
        assert result.evaluation_completed is can_grade
        assert result.mask_sample is (not can_grade)
        assert result.reward == float(can_grade)

    async def test_three_way_unparsed_rubric_masks_training(self, config):
        config.verdict_mode = "yes_no_unresolved"
        result = await _server(config, "inconclusive").verify(
            _request(_split("proof"), answer_format="free", rubric=RUBRIC)
        )
        assert result.grading_status == "judge_unparsed" and result.correctness is None
        assert result.evaluation_completed is False
        assert result.mask_sample and result.instance_config["mask_sample"]

    async def test_partial_judge_text_is_logged_without_grading_it(self, config, tmp_path):
        config.verdict_mode = "yes_no_unresolved"
        config.generation_log_dir = str(tmp_path)
        partial = _msg("Judgement: yes").model_copy(update={"status": "incomplete"})
        reply = _response(partial).model_copy(update={"status": "incomplete"})
        result = await _server(config, reply).verify(_request(_split(r"\boxed{2}")))
        assert result.mask_sample and result.grading_status == "judge_unparsed"
        saved_log = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
        assert saved_log["judge_generations"] == ["Judgement: yes"]

    async def test_math_worker_unavailable_defers_to_judge(self, config, monkeypatch):
        config.boxed_judge_input = "box"
        config.math_verify = MathVerifyConfig()
        server = _server(config, "Judgement: 'yes'")
        monkeypatch.setattr(server._math_library, "matches", AsyncMock(side_effect=OSError))
        result = await server.verify(_request(_split(r"\boxed{2}")))
        server.server_client.post.assert_awaited_once()
        assert (result.reward, result.grading_status) == (1, "judged")

    async def test_math_timeout_defers_to_stem_verdict_without_a_thread(self, config, monkeypatch):
        def slow_worker(*_):
            time.sleep(1)
            return True

        monkeypatch.setattr("resources_servers.stem_judge.boxed_math._score_box", slow_worker)
        monkeypatch.setattr(
            asyncio.get_running_loop(), "run_in_executor", MagicMock(side_effect=RuntimeError("no threads"))
        )
        config.boxed_judge_input = "box"
        config.math_verify = MathVerifyConfig(timeout_seconds=0.02)
        server = _server(config, "Judgement: 'yes'")
        result = await server.verify(_request(_split(r"\boxed{2}")))
        server.server_client.post.assert_awaited_once()
        assert (result.reward, result.grading_status) == (1, "judged")

    async def test_failed_fork_closes_descriptors_and_later_math_can_score(self, config, monkeypatch):
        def unavailable():
            raise BlockingIOError("process limit reached")

        config.boxed_judge_input = "box"
        config.math_verify = MathVerifyConfig()
        server = _server(config, "Judgement: yes", "Judgement: yes")
        req = _request(_split(r"\boxed{2}"))
        with monkeypatch.context() as patch:
            patch.setattr(os, "fork", unavailable)
            before = set(os.listdir("/dev/fd"))
            for _ in range(2):
                assert (await server.verify(req)).grading_status == "judged"
            assert set(os.listdir("/dev/fd")) == before
        assert (await server.verify(req)).grading_status == "math_verified"
        assert server.server_client.post.await_count == 2

    async def test_math_worker_is_reaped_if_read_fails(self, config, monkeypatch):
        fork = os.fork
        children = []

        def record_fork():
            pid = fork()
            if pid:
                children.append(pid)
            return pid

        async def unavailable_reader(*_):
            raise OSError("Cannot read the result")

        monkeypatch.setattr(os, "fork", record_fork)
        monkeypatch.setattr(asyncio.get_running_loop(), "sock_recv", unavailable_reader)
        config.boxed_judge_input = "box"
        config.math_verify = MathVerifyConfig()
        server = _server(config, "Judgement: yes")
        result = await server.verify(_request(_split(r"\boxed{2}")))
        (pid,) = children
        with raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
        assert result.grading_status == "judged" and result.reward == 1
        server.server_client.post.assert_awaited_once()

    async def test_cancellation_after_timeout_holds_slot_until_child_is_collected(self, config, monkeypatch):
        waitpid = os.waitpid
        collecting = asyncio.Event()
        can_collect = False
        collected = []

        def delayed_waitpid(pid, options):
            assert options == os.WNOHANG
            collecting.set()
            if not can_collect:
                return 0, 0
            result = waitpid(pid, options)
            if result[0]:
                collected.append(result)
            return result

        monkeypatch.setattr("resources_servers.stem_judge.boxed_math._score_box", lambda *_: time.sleep(5))
        monkeypatch.setattr(os, "waitpid", delayed_waitpid)
        config.math_verify = MathVerifyConfig(timeout_seconds=0.02, max_concurrency=1)
        library = _server(config)._math_library
        task = asyncio.create_task(library.matches("2", "2"))
        try:
            await asyncio.wait_for(collecting.wait(), timeout=2)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done() and library.slots.locked()
        finally:
            can_collect = True
            await asyncio.gather(task, return_exceptions=True)
        assert task.cancelled() and not library.slots.locked()
        ((pid, status),) = collected
        assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL
        with raises(ChildProcessError):
            waitpid(pid, os.WNOHANG)

    async def test_disconnected_request_waits_between_child_polls(self, monkeypatch):
        from resources_servers.stem_judge.boxed_math import _reap

        sleep = asyncio.sleep
        waited = []

        async def record_sleep(delay):
            await sleep(delay)
            if delay > 0:
                waited.append(delay)

        polls = iter([(0, 0), (0, 0), (0, 0), (123, 0)])
        monkeypatch.setattr(os, "waitpid", lambda *_: next(polls))
        monkeypatch.setattr(asyncio, "sleep", record_sleep)
        with CancelScope() as request:
            request.cancel()
            await _reap(123)
        assert request.cancelled_caught and waited

    async def test_cancelling_symbolic_workers_keeps_the_loop_responsive(self, config, monkeypatch, tmp_path):
        def unresponsive_worker(reference, *_):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            (tmp_path / reference).write_text(str(os.getpid()))
            time.sleep(15)

        monkeypatch.setattr("resources_servers.stem_judge.boxed_math._score_box", unresponsive_worker)
        config.math_verify = MathVerifyConfig(max_concurrency=3)
        library = _server(config)._math_library
        tasks = [asyncio.create_task(library.matches(str(i), "2")) for i in range(3)]
        try:
            async with asyncio.timeout(5):
                while len(list(tmp_path.iterdir())) < len(tasks):
                    await asyncio.sleep(0.01)
            for task in tasks:
                task.cancel()
            loop = asyncio.get_running_loop()
            start = loop.time()
            await asyncio.sleep(0.05)  # An unrelated request must still be able to run during cleanup.
            assert loop.time() - start < 0.75
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            assert all(isinstance(outcome, asyncio.CancelledError) for outcome in outcomes)
            for marker in tmp_path.iterdir():
                with raises(ChildProcessError):
                    os.waitpid(int(marker.read_text()), os.WNOHANG)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def test_scorer_releases_inherited_socket_when_server_worker_dies(self, monkeypatch):
        from resources_servers.stem_judge.boxed_math import BoxedMathVerifier

        peer, inherited = socket.socketpair()

        def busy_parser(*args, **kwargs):
            inherited.sendall(b"1")
            time.sleep(10)
            raise ValueError("scorer outlived server")

        def run_server():
            peer.close()
            asyncio.run(BoxedMathVerifier(MathVerifyConfig(timeout_seconds=1), "stem").matches("2", "2"))

        monkeypatch.setattr("resources_servers.stem_judge.boxed_math.parse", busy_parser)
        owner = mp.get_context("fork").Process(target=run_server)
        with peer, inherited:
            owner.start()
            try:
                inherited.close()
                peer.settimeout(5)
                assert peer.recv(1) == b"1"
                owner.kill()
                assert peer.recv(1) == b""  # The scorer also released its copy of the socket.
            finally:
                if owner.is_alive():
                    owner.kill()
                owner.join()
                owner.close()

    @mark.parametrize(
        "row,view,reply",
        [
            ({"answer_format": "free"}, "box", "Judgement: 'no'"),
            ({}, "final_answer", "Judgement: 'no'"),
            ({"rubric": RUBRIC}, "box", '{"r1":false,"r2":false,"r3":false}'),
        ],
    )
    async def test_math_precheck_skips_rubrics_and_whole_answers(self, config, row, view, reply):
        config.boxed_judge_input = view
        config.math_verify = MathVerifyConfig()
        server = _server(config, reply)
        result = await server.verify(_request(_split(r"\boxed{2}"), **row))
        server.server_client.post.assert_awaited_once()
        assert result.reward == 0 and result.grading_status == "judged"

    async def test_question_bank_preset_uses_json_and_the_environment_selects_math(self, config):
        preset = yaml.safe_load((SERVER_DIR / "configs/question_bank.yaml").read_text())
        config = StemJudgeConfig.model_validate(
            config.model_dump() | preset["stem_judge"]["resources_servers"]["stem_judge"]
        )
        row = _request(_split(r"\boxed{2}"), math_equivalence=True)  # Older rows may still carry the flag.
        judgment = {"verdict": "correct", "reason_code": "equal", "evidence": "2 equals 2"}
        server = _server(config, _response(NeMoGymEasyInputMessage(role="assistant", content=json.dumps(judgment))))
        result = await server.verify(row)
        server.server_client.post.assert_awaited_once()
        assert result.verdict == "yes" and result.judge_evaluations[0].judgment.model_dump() == judgment

        server = _server(config.model_copy(update={"math_verify": MathVerifyConfig()}))
        result = await server.verify(row.model_copy(update={"math_equivalence": False}))
        server.server_client.post.assert_not_awaited()
        assert result.grading_status == "math_verified" and result.reward == 1

    async def test_reverify_drops_stale_answer_evidence(self, config):
        server = _server(config, "Judgement: 'yes'")
        result = await server.verify(
            _request(
                _split(r"\boxed{2}"),
                mask_sample=True,
                evaluation_completed=False,
                correctness=None,
                verdict="unresolved",
                library_reward=0.0,
            )
        )
        saved = result.model_dump()
        assert saved["reward"] == 1 and saved["mask_sample"] is False
        assert saved["judge_evaluations"][0]["verdict_label"] == "Judgement: yes"
        assert {"evaluation_completed", "correctness", "verdict", "library_reward"}.isdisjoint(saved)

    def test_policy_template_renders_only_the_question(self):
        from nemo_gym.data import fill_prompt, load_prompt_config

        template = load_prompt_config(str(SERVER_DIR / "prompt_templates" / "boxed_final_answer.yaml"))
        messages = fill_prompt(template, {"question": "Compute 2 + 3.", "expected_answer": "private reference"})
        assert messages == [
            {
                "role": "user",
                "content": (
                    "Compute 2 + 3.\n\nSolve the problem step by step. "
                    r"Put your final answer, and only your final answer, in \boxed{}."
                ),
            }
        ]


@fixture
def question_bank_config(config):
    preset = yaml.safe_load((SERVER_DIR / "configs/question_bank.yaml").read_text())
    return StemJudgeConfig.model_validate(
        config.model_dump() | preset["stem_judge"]["resources_servers"]["stem_judge"]
    )


class TestQuestionBankJudging:
    @mark.parametrize("wording", ["the problem", "the following problem"])
    async def test_strip_only_policy_suffix(self, question_bank_config, wording):
        suffix = f"Solve {wording} step by step. " + r"Put your final answer, and only your final answer, in \boxed{}."
        question = "Show your work. Round the result to two decimal places."
        judgment = '{"verdict":"correct","reason_code":"match","evidence":"same value"}'
        for policy, original, expected in [
            (question + "\n\n" + suffix, None, question),
            (question + "\n\n" + suffix, {"legacy": question}, question),
            (question + "\r\n\r\n" + suffix, question, question),
            (question + "\n\n" + suffix, question + "\n\n" + suffix, question + "\n\n" + suffix),
            (question + "\n\n" + suffix, question + "\n\n" + suffix + "\n", question + "\n\n" + suffix),
            (question + "\n\n" + suffix + " Include units.", None, question + "\n\n" + suffix + " Include units."),
            (
                "Question: " + question + "\n\n" + suffix,
                question + "\r\n\r\n" + suffix,
                "Question: " + question + "\n\n" + suffix,
            ),
            (
                "Question: " + question + "\n\n" + suffix + "\n\n" + suffix,
                question + "\n\n" + suffix,
                "Question: " + question + "\n\n" + suffix,
            ),
        ]:
            row = _request(_split(r"\boxed{2}"), question=original)
            row.responses_create_params.input = policy
            server = _server(question_bank_config, judgment)
            result = await server.verify(row)
            assert (
                _judge_prompt(server).split("**Question**:\n")[-1].split("\n\n**Reference Answer(s)**:")[0] == expected
            )
            assert result.responses_create_params.input == policy

    @mark.parametrize("question_container", [None, "verifier_metadata", "task_data"])
    @mark.parametrize("custom_regex", [None, r"Task: (.*)"])
    async def test_suffix_authorship_survives_question_extraction(
        self, question_bank_config, custom_regex, question_container
    ):
        question_bank_config.extract_problem_from_prompt = True
        question_bank_config.question_extract_regex = custom_regex
        prefix = "Task: " if custom_regex else "Answer: {your final answer}\n"
        suffix = (
            "\n\nSolve the problem step by step. " + r"Put your final answer, and only your final answer, in \boxed{}."
        )
        authored = "Prove the claim." + suffix
        server = _server(question_bank_config)
        for appended in ("", suffix):
            fields = {"question": prefix + authored}
            row = _request(_split(r"\boxed{2}"), **({question_container: fields} if question_container else fields))
            row.responses_create_params.input = prefix + authored + appended
            assert server._judge_question(row) == authored

    async def test_custom_extraction_retains_authored_suffix_in_original_coordinates(self, question_bank_config):
        suffix = (
            "\n\nSolve the problem step by step. " + r"Put your final answer, and only your final answer, in \boxed{}."
        )
        raw = "[Geometry] Prove the claim." + suffix
        row = _request(_split(r"\boxed{2}"), question=raw)
        for pattern, appended in [
            (r"^Question: \[[^\]]+\] (.*)", ""),
            (r"^Question: \[[^\]]+\] (.*)", suffix),
            (r"^Question: \[[^\]]+\] (.*)(?=\n\nSolve the problem)", suffix),
            (r"^Question: \[[^\]]+\] (.*)(?=\nEND)", "\nEND"),
        ]:
            question_bank_config.question_extract_regex = pattern
            row.responses_create_params.input = "Question: " + raw + appended
            assert _server(question_bank_config)._judge_question(row) == "Prove the claim." + suffix

    async def test_overlapping_siblings_keep_individual_rows_and_fresh_retries(self, question_bank_config):
        judgment = '{"verdict":"correct","reason_code":"match","evidence":"same box"}'
        server = _server(question_bank_config, judgment, judgment)
        rows = [_request(_split(prefix + r"\boxed{2}"), id=i, _ng_group_id="g") for i, prefix in enumerate(["A", "B"])]
        first, second = await asyncio.gather(*(server.verify(row) for row in rows))
        server.server_client.post.assert_awaited_once()
        for i, result in enumerate((first, second)):
            assert result.id == i and result.response == rows[i].response
            assert result.verdict == "yes" and result.reward == 1 and not result.mask_sample
        await server.verify(rows[0])
        assert server.server_client.post.await_count == 2

    async def test_replay_preserves_separate_physical_judge_calls_within_one_group(self, question_bank_config):
        yes = '{"verdict":"correct","reason_code":"equal","evidence":"same answer"}'
        no = '{"verdict":"incorrect","reason_code":"different","evidence":"different answer"}'
        rows = [_request(_split(r"\boxed{2}"), _ng_group_id="g") for _ in range(2)]
        server = _server(question_bank_config, yes, no)
        first = await asyncio.gather(*(server.verify(row) for row in rows))
        second = await asyncio.gather(*(server.verify(row) for row in rows))
        assert first[0].judge_evaluations[0].shared_call_id and second[0].judge_evaluations[0].shared_call_id
        assert first[0].judge_evaluations[0].shared_call_id == first[1].judge_evaluations[0].shared_call_id
        assert second[0].judge_evaluations[0].shared_call_id == second[1].judge_evaluations[0].shared_call_id
        assert first[0].judge_evaluations[0].shared_call_id != second[0].judge_evaluations[0].shared_call_id
        replay = _server(question_bank_config, yes, no)
        grades = await asyncio.gather(
            *(
                replay.verify(StemJudgeVerifyRequest.model_validate_json(old.model_dump_json()))
                for old in [*first, *second]
            )
        )
        assert [grade.reward for grade in grades] == [1, 1, 0, 0]
        assert replay.server_client.post.await_count == 2
        recovery = _server(question_bank_config, yes, no)
        sparse = [_request(_split(r"\boxed{2}"), _ng_group_id="g", judge_evaluations=[]) for _ in rows]
        independent = await asyncio.gather(*(recovery.verify(row) for row in sparse))
        assert [grade.reward for grade in independent] == [1, 0]
        assert recovery.server_client.post.await_count == 2 and all(
            r.judge_evaluations[0].shared_call_id is None for r in independent
        )

    async def test_failed_regrade_cannot_echo_a_prior_shared_call(self, question_bank_config, monkeypatch):
        monkeypatch.setattr("nemo_gym.verification.judge._judge_retry_wait_s", lambda _: 0)
        answer = _request(
            _split(r"\boxed{2}"),
            _ng_group_id="g",
            _ng_replay_shared_judge_call_id="previous",
            judge_evaluations=[{"shared_call_id": "previous"}],
            grading_status="judged",
            correctness=True,
            evaluation_completed=True,
            verdict="yes",
            reward=1.0,
        )
        failed = _server(question_bank_config)
        failed.server_client.post = AsyncMock(side_effect=ConnectionError("judge unavailable"))
        saved = json.loads((await judge_failsafe(failed.verify)(answer)).body)
        assert saved["_ng_failure_class"] == "judge_failed"
        assert "_ng_replay_shared_judge_call_id" not in saved and "judge_evaluations" not in saved
        assert not {"grading_status", "correctness", "evaluation_completed", "verdict"} & saved.keys()
        assert saved["reward"] == 0 and saved["mask_sample"]
        rows = [StemJudgeVerifyRequest.model_validate(saved) for _ in range(2)]
        retry = _server(question_bank_config, "invalid", "invalid")
        results = await asyncio.gather(*(retry.verify(row) for row in rows))
        assert retry.server_client.post.await_count == 2 and all(
            r.judge_evaluations[0].shared_call_id is None for r in results
        )

    @mark.parametrize("settings", [{}, {"mask_sample": False}, {"mask_sample": True}, {"mask_sample": None}])
    async def test_direct_retry_restores_instance_after_repeated_judge_outages(self, question_bank_config, settings):
        instance = {"source": "dataset", **settings}
        row = _request(_split(r"\boxed{2}"), instance_config=instance)
        failed = _server(question_bank_config)
        failed.server_client.post = AsyncMock(side_effect=RuntimeError("judge unavailable"))
        for _ in range(2):
            saved = json.loads((await judge_failsafe(failed.verify)(row)).body)
            assert saved["_ng_failure_class"] == "judge_failed" and saved["instance_config"]["mask_sample"]
            row = StemJudgeVerifyRequest.model_validate(saved)
        server = _server(question_bank_config, '{"verdict":"correct","reason_code":"match","evidence":"same answer"}')
        graded = await server.verify(row)
        assert graded.reward == 1 and not graded.mask_sample
        assert graded.instance_config == instance and "prior_instance_mask" not in graded.model_dump()

    async def test_skipped_verify_cannot_attest_to_a_shared_call(self, question_bank_config):
        skipped = _request(
            _split(r"\boxed{2}"),
            _ng_group_id="g",
            verification_skipped=True,
            grading_status="judged",
            judge_evaluations=[{"shared_call_id": "authored"}],
        )
        server = _server(question_bank_config, "invalid", "invalid")
        grades = await asyncio.gather(server.verify(skipped), server.verify(skipped))
        assert server.server_client.post.await_count == 2
        for grade in grades:
            assert grade.judge_evaluations[0].shared_call_id is None
            assert "verification_skipped" not in grade.model_dump()

    async def test_saved_legacy_grading_fields_survive_retries(self, question_bank_config):
        answer = _request(_split(r"\boxed{2}"), verifier_metadata={"answer_format": None, "category": "math"})
        masked = await _server(question_bank_config, "invalid").verify(answer)
        retry = StemJudgeVerifyRequest.model_validate_json(masked.model_dump_json())
        assert retry.answer_format == "boxed" and retry.verifier_metadata == {"category": "math"}
        # Older servers echoed their resolved defaults while leaving the authored fields in verifier_metadata.
        archived = masked.model_dump(mode="json") | {
            "rubric": None,
            "verifier_metadata": {"answer_format": None, "rubric": RUBRIC},
        }
        retry = StemJudgeVerifyRequest.model_validate(archived)
        assert retry.rubric and [item.id for item in retry.rubric] == [item["id"] for item in RUBRIC]
        archived["rubric"] = [c.model_dump(mode="json") for c in retry.rubric]
        archived["verifier_metadata"]["rubric"] = [
            dict(item, points=str(item["points"]), source="original annotation") for item in RUBRIC
        ]
        assert StemJudgeVerifyRequest.model_validate(archived).rubric == retry.rubric
        with raises(ValueError, match="Conflicting task field"):
            _request(_split(r"\boxed{2}"), answer_format="boxed", verifier_metadata={"answer_format": "free"})

    @mark.parametrize("key,used,other", [("expected_answer", "2", "3"), ("answer_format", "boxed", "free")])
    async def test_saved_grade_keeps_resolved_defaults_and_rejects_conflicting_literals(
        self, question_bank_config, key, used, other
    ):
        graded = await _server(question_bank_config, "invalid").verify(_request(_split(r"\boxed{3}"), expected="2"))
        archived = graded.model_dump(mode="json")
        assert archived[key] == used
        assert (
            getattr(StemJudgeVerifyRequest.model_validate(archived | {"verifier_metadata": {key: None}}), key) == used
        )
        with raises(ValueError, match=f"Conflicting task field '{key}'"):
            StemJudgeVerifyRequest.model_validate(archived | {"verifier_metadata": {key: other}})

    @mark.parametrize("reference", ["2", 2])
    def test_archived_failure_cannot_replace_the_reference_from_metadata(self, reference):
        body = _request(_split(r"\boxed{3}"), expected=None, metadata={"expected_answer": reference}).model_dump()
        archived = body | {"_ng_failure_class": "judge_failed"}
        conflicting = {"verifier_metadata": {"expected_answer": "3"}}
        with raises(ValueError, match="Conflicting task field 'expected_answer'"):
            StemJudgeVerifyRequest.model_validate(archived | conflicting)
        agreed = StemJudgeVerifyRequest.model_validate(archived | {"verifier_metadata": {"expected_answer": "2"}})
        assert agreed.expected_answer == "2"
        body.pop("expected_answer")  # A fresh nested reference takes precedence over the fallback.
        assert StemJudgeVerifyRequest.model_validate(body | conflicting).expected_answer == "3"

    @mark.parametrize(
        "prior,expected_mask", [(None, {"mask_sample": True}), ("false", {"mask_sample": False}), ("absent", {})]
    )
    async def test_archived_mask_merges_original_task_settings(self, question_bank_config, prior, expected_mask):
        body = _request(_split(r"\boxed{2}")).model_dump()
        archived = body | {
            "task_data": {"instance_config": {"mask_sample": False, "source": "dataset"}},
            "instance_config": {"mask_sample": True},
            "mask_sample": True,
            "reward": 0.0,
            "judge_evaluations": [],
            "grading_status": "judge_unparsed",
        }
        if prior is not None:
            archived["prior_instance_mask"] = prior
        retry = StemJudgeVerifyRequest.model_validate_json(json.dumps(archived))
        server = _server(question_bank_config, '{"verdict":"correct","reason_code":"match","evidence":"same answer"}')
        graded = await server.verify(retry)
        assert graded.reward == 1 and not graded.mask_sample
        assert graded.instance_config == {"source": "dataset"} | expected_mask
        with raises(ValueError, match="Conflicting task field 'instance_config'"):
            StemJudgeVerifyRequest.model_validate(
                body
                | {
                    "task_data": archived["task_data"],
                    "instance_config": archived["instance_config"],
                }
            )

    @mark.parametrize("source", ["verify_response", "sidecar", "sidecar_legacy_class"])
    async def test_old_failsafe_result_with_nested_rubric_can_be_regraded(self, question_bank_config, source):
        # The old judge_failsafe serialized the original task containers alongside default
        # fields, then added its own instance mask without ever producing a grading_status.
        body = _request(_split(r"\boxed{2}")).model_dump()
        archived = body | {
            "_ng_failure_class": "judge_failed",
            "_ng_failure_judge_error": "old outage",
            "_ng_failure_id": "old-event",
            "_ng_failure_events": {"old-event": {}},
            "_ng_failure_events_omitted": True,
            "failure_report": {"failure_id": "old-event"},
            "reward": 0.0,
            "mask_sample": True,
            "instance_config": {"mask_sample": True},
            "task_data": {"instance_config": {"mask_sample": False, "source": "dataset"}},
            "rubric": None,
            "verifier_metadata": {"rubric": RUBRIC},
        }
        if source != "verify_response":
            archived.pop("reward")
            archived["error"] = "old outage"
            if source == "sidecar_legacy_class":
                archived["_ng_failure_legacy_class"] = archived["_ng_failure_class"]
                archived["_ng_failure_class"] = "judge_transport"
        request = StemJudgeVerifyRequest.model_validate_json(json.dumps(archived))
        server = _server(question_bank_config, '{"r1":true,"r2":true,"r3":false}')
        graded = await server.verify(request)
        server.server_client.post.assert_awaited_once()
        assert graded.grading_status == "judged" and graded.rubric_score == 1
        assert graded.instance_config == {"source": "dataset", "mask_sample": True}
        assert graded.judge_evaluations[0].shared_call_id is None
        assert not any(key.startswith("_ng_failure") for key in graded.model_dump())
        assert "failure_report" not in graded.model_dump() and "error" not in graded.model_dump()

    @mark.parametrize(
        "change", ["group", "attempt", "candidate", "reference", "sampling", "ungrouped", "observed", "checkpoint"]
    )
    async def test_independent_judge_calls(self, question_bank_config, change):
        judgment = '{"verdict":"incorrect","reason_code":"different","evidence":"different value"}'
        server = _server(question_bank_config, judgment, judgment)
        server.server_client.checkpoint_enabled.return_value = change == "checkpoint"

        async def grade(i):
            extra = {} if change == "ungrouped" else {"_ng_group_id": str(i) if change == "group" else "g"}
            row = _request(
                _split(r"\boxed{3}" if change == "candidate" and i else r"\boxed{2}"),
                expected="3" if change == "reference" and i else "2",
                _ng_group_attempt=i if change == "attempt" else 0,
                **extra,
            )
            with rollout_context(f"row-{i}"), model_sampling_context("null" if change == "sampling" and i else None):
                if change == "observed":
                    with verifier_invocation_context(f"verify-{i}"):
                        return await server.verify(row)
                return await server.verify(row)

        results = await asyncio.gather(grade(0), grade(1))
        assert [r.verdict for r in results] == ["no", "no"]
        assert server.server_client.post.await_count == 2

    @mark.parametrize("cancel_both", [True, False])
    async def test_cancel_waiters(self, question_bank_config, cancel_both):
        server = _server(question_bank_config, '{"verdict":"correct","reason_code":"match","evidence":"same box"}')
        started, release, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()
        post = server.server_client.post

        async def hold(**kwargs):
            started.set()
            try:
                await release.wait()
                return post.return_value
            finally:
                stopped.set()

        post.side_effect = hold
        row = _request(_split(r"\boxed{2}"), _ng_group_id="g")
        first = asyncio.create_task(server.verify(row))
        await asyncio.wait_for(started.wait(), 1)
        second = asyncio.create_task(server.verify(row))
        await asyncio.sleep(0)
        first.cancel()
        with raises(asyncio.CancelledError):
            await first
        assert not stopped.is_set()
        if cancel_both:
            second.cancel()
            with raises(asyncio.CancelledError):
                await second
        else:
            release.set()
            assert (await second).verdict == "yes"
        assert stopped.is_set() and not server._pending_judge_calls
        post.assert_awaited_once()

    @mark.parametrize("recover", [True, False])
    async def test_shared_retries_keep_attempt_ids_for_each_request(self, question_bank_config, monkeypatch, recover):
        monkeypatch.setattr("nemo_gym.verification.judge._judge_retry_wait_s", lambda attempt: 0)
        judgment = '{"verdict":"correct","reason_code":"match","evidence":"same box"}'
        server = _server(question_bank_config, judgment)
        post = server.server_client.post
        post.side_effect = (
            [ConnectionError("lost"), post.return_value] if recover else [ConnectionError("lost") for _ in range(3)]
        )

        async def grade(i):
            with RequestFailureLog.capture() as log:
                row = _request(_split(r"\boxed{2}"), id=i, _ng_group_id="g")
                result = await judge_failsafe(server.verify)(row)
                if recover:
                    assert result.reward == 1
                else:
                    assert json.loads(result.body)["mask_sample"]
                return set(log.report.events)

        first, second = await asyncio.gather(grade(0), grade(1))
        assert first and first == second
        assert post.await_count == (2 if recover else 3)

    async def test_shared_failure_masks_each_sibling_and_can_retry(self, question_bank_config):
        server = _server(question_bank_config, '{"verdict":"correct","reason_code":"match","evidence":"same box"}')
        post = server.server_client.post
        post.side_effect = [RuntimeError("judge unavailable"), post.return_value]
        rows = [_request(_split(r"\boxed{2}"), id=i, _ng_group_id="g") for i in range(2)]
        failures = await asyncio.gather(*(judge_failsafe(server.verify)(row) for row in rows))
        for i, response in enumerate(failures):
            failed = json.loads(response.body)
            assert failed["id"] == i and failed["mask_sample"] and failed["_ng_failure_class"] == "judge_failed"
        post.assert_awaited_once()
        assert (await server.verify(rows[0])).verdict == "yes"
        assert post.await_count == 2


class TestShippedConfig:
    def test_defaults(self, config: StemJudgeConfig) -> None:
        assert config.name == "stem_judge"
        assert config.default_answer_format == "boxed"
        assert config.boxed_judge_input == "final_answer"
        assert (config.max_box_chars, config.max_answer_chars) == (None, 16000)
        assert (config.rubric_reward, config.rubric_pass_fraction) == ("fraction", 1.0)

    def test_example_rows_are_valid_requests(self) -> None:
        rows = [json.loads(line) for line in (SERVER_DIR / "data" / "example.jsonl").read_text().splitlines()]
        requests = [StemJudgeVerifyRequest(**row, response=_split("\\boxed{2}")) for row in rows]
        assert [r.answer_format for r in requests] == [None, "free", "free", None, None]
        assert [r.rubric is not None for r in requests] == [False, False, True, False, False]

    def test_answer_template_is_stem_v11(self) -> None:
        # Pins the stem_v11 prompt as it was measured offline.
        digest = hashlib.sha256((SERVER_DIR / "prompt_templates" / "stem_v11.txt").read_bytes()).hexdigest()
        assert digest == "9b9dd45f94b114c0ea03c7a4bf91a41b37f6f62bbcbafea5eac0b99be8598498"  # pragma: allowlist secret


class TestFinalAnswer:
    def test_the_message_is_the_answer(self) -> None:
        assert final_answer(_split("  The answer is 2.  ")) == ("The answer is 2.", "ok")
        assert final_answer(_response(_msg("The answer is 2."))) == ("The answer is 2.", "ok")

    @mark.parametrize("answer", ["", "Answer: 2"])
    def test_truncated(self, answer: str) -> None:
        assert final_answer(_split(answer, truncated=True)) == (None, "truncated")

    @mark.parametrize("response", [_split("  "), _response(_reasoning())])
    def test_empty(self, response: NeMoGymResponse) -> None:
        assert final_answer(response) == (None, "empty_final_answer")


class TestParsing:
    @mark.parametrize(
        "text, expected",
        [
            ("x \\boxed{\\frac{4}{2}} y", "\\frac{4}{2}"),
            ("\\boxed{1} then \\boxed{2}", "2"),
            ("\\boxed{1} then \\boxed{2", None),
            ("\\boxed{ }", None),
            ("\\boxed{f=\\left\\{ x \\right.}", "f=\\left\\{ x \\right."),
            ("\\boxed{\\{1, 2\\}}", "\\{1, 2\\}"),
            ("no box", None),
        ],
    )
    def test_last_boxed(self, text: str, expected) -> None:
        assert last_boxed(text) == expected

    @mark.parametrize(
        "text, expected",
        [
            ("Judgement: 'yes'", "yes"),
            ("**Judgement:** 'no'", "no"),
            ("Judgement: yes\nOn reflection, Judgement: 'no'", "no"),
            ("Final Answer: \\boxed{yes}", "yes"),
            ("The student is right.", None),
        ],
    )
    def test_verdict(self, text: str, expected) -> None:
        assert parse_verdict(text) == expected

    @mark.parametrize(
        "text",
        # The stem_v11 patterns took 2.6 s on the first and 11.5 s on the second: a regression fails, not hangs.
        ["Answer:" + "\n" * 60 + "z", "\n" * 20000, "Verdict:" + " *" * 3000, "Judgement" + "*" * 50000],
    )
    def test_degenerate_judge_text_does_not_backtrack(self, text: str) -> None:
        # Backtracking on these runs would stall the event loop (the stem_v11 patterns took seconds on 60 newlines).
        started = time.perf_counter()
        assert parse_verdict(text) is None
        assert time.perf_counter() - started < 0.5

    @mark.parametrize(
        "text, expected",
        [
            ("Verdict = no", "no"),
            ("Judgment: yes", "yes"),
            ("**Final Judgement**: no", "no"),
            ("Answer: $\\boxed{\\text{No}}$", "no"),
            ("Conclusion:  'Yes'", "yes"),
            ("Answer: 2/3", None),
            ("Answer: yesterday", None),
        ],
    )
    def test_fallback_verdict(self, text: str, expected) -> None:
        assert parse_verdict(text) == expected

    def test_only_text_after_the_judges_think_block_counts(self) -> None:
        reasoning = 'Maybe Judgement: \'yes\' unless the sign matters. {"r1": true, "r2": true}</think>'
        assert parse_verdict(reasoning + "The sign is wrong.\n**Final Verdict:** no") == "no"
        assert parse_criteria(reasoning + "Not parseable.", ["r1", "r2"]) is None

    def test_criteria(self) -> None:
        ids = ["r1", "r2"]
        assert parse_criteria('Criteria: {"r1": true, "r2": false}', ids) == {"r1": True, "r2": False}
        assert parse_criteria('```json\n{"r1": "True", "r2": "false"}\n```', ids) == {"r1": True, "r2": False}
        # The last object that marks every id wins.
        text = '{"r1": false, "r2": false} draft {"r1": true} final {"r1": true, "r2": true}'
        assert parse_criteria(text, ids) == {"r1": True, "r2": True}

    @mark.parametrize(
        "text",
        ['{"r1": true}', '{"r1": true, "r2": "maybe"}', '{"r1": 1, "r2": 0}', "r1: met, r2: not met", ""],
    )
    def test_criteria_unparsed(self, text: str) -> None:
        assert parse_criteria(text, ["r1", "r2"]) is None

    @mark.parametrize(
        "cid, reply",
        [("r}", '{"r}": true}'), ("r{", 'Marks: {"r{": true}'), ('a"}', '{"a\\"}": true} done')],
    )
    def test_braces_and_quotes_inside_criterion_ids(self, cid: str, reply: str) -> None:
        assert parse_criteria(reply, [cid]) == {cid: True}

    def test_latex_after_the_criteria_does_not_hide_them(self) -> None:
        text = 'Criteria: {"r1": true, "r2": false}' + " $x^{2}$" * 100
        assert parse_criteria(text, ["r1", "r2"]) == {"r1": True, "r2": False}

    def test_deeply_nested_json_is_unparsed_quickly(self) -> None:
        started = time.perf_counter()
        assert parse_criteria('{"a":' * 20000 + "1" + "}" * 20000, ["r1"]) is None
        assert time.perf_counter() - started < 0.5

    @mark.parametrize(
        "expected, rendered",
        [
            ("- (π^2/9) m_t^2 m_H^2 / m_1^2", "-(π^2/9) m_t^2 m_H^2 / m_1^2"),
            ("  - g^4 N / (4π)", "  -g^4 N / (4π)"),
            ("- \\Theta(t^2 - r^2) f\n  \\times g", "-\\Theta(t^2 - r^2) f\n  \\times g"),
            ("-3.2 eV", "-3.2 eV"),
            ("x - y", "x - y"),
            (
                "- Molecular formula: C2H6O\n- Molar mass: 46 g/mol",
                "- Molecular formula: C2H6O\n- Molar mass: 46 g/mol",
            ),
            ("", ""),
        ],
    )
    def test_render_reference(self, expected: str, rendered: str) -> None:
        assert render_reference(expected) == rendered

    def test_render_reference_is_linear_in_blank_lines(self) -> None:
        started = time.perf_counter()
        assert render_reference("- 5" + "\n" * 20000) == "-5" + "\n" * 20000
        assert time.perf_counter() - started < 0.5

    def test_render_and_score(self) -> None:
        rubric = [RubricCriterion(**c) for c in RUBRIC]
        assert render_rubric(rubric).splitlines()[2] == (
            "[r3] (penalty, -2 points) Gives the small-angle period as the final answer"
        )
        assert rubric_fraction(rubric, {"r1": True, "r2": False, "r3": False}) == approx(0.6)
        assert rubric_fraction(rubric, {"r1": False, "r2": False, "r3": True}) == approx(0.0)
        assert rubric_fraction(rubric, {"r1": True, "r2": True, "r3": True}) == approx(0.6)


class TestRequestValidation:
    @mark.parametrize(
        "row",
        [
            {"rubric": []},
            {"rubric": [{"id": "r1", "points": 1, "criterion": "a"}, {"id": "r1", "points": 1, "criterion": "b"}]},
            {"rubric": [{"id": "r1", "points": 0, "criterion": "a"}, {"id": "r2", "points": 1, "criterion": "b"}]},
            {"rubric": [{"id": "r1", "points": float("nan"), "criterion": "a"}]},
            {"rubric": [{"id": "r1", "points": float("inf"), "criterion": "a"}]},
            {"rubric": [{"id": "r1", "points": -1, "criterion": "a"}]},
            {"answer_format": "boxd"},
        ],
    )
    def test_bad_rows_are_rejected(self, row: dict) -> None:
        with raises(ValidationError):
            _request(_split("x"), **row)

    @mark.parametrize(
        "expected, metadata",
        [(None, None), ("  ", None), (None, {"expected_answer": None}), (None, {"expected_answer": []})],
    )
    def test_answer_row_needs_a_reference(self, expected, metadata) -> None:
        with raises(ValidationError, match="needs a non-empty expected_answer"):
            _request(_split("x"), expected=expected, metadata=metadata)

    def test_reference_from_metadata_and_rubric_rows_without_one(self) -> None:
        assert _request(_split("x"), expected=None, metadata={"expected_answer": 0}).expected_answer is None
        _request(_split("x"), expected=None, rubric=RUBRIC)

    def test_bad_question_regex_is_rejected_at_startup(self, config: StemJudgeConfig) -> None:
        with raises(ValidationError):
            StemJudgeConfig(**{**config.model_dump(), "question_extract_regex": "(unclosed"})


class TestVerify:
    async def test_content_filtered_policy_answer_is_gradable_but_judge_verdict_is_incomplete(self, config):
        def filtered(text):
            return NeMoGymResponse.model_validate(
                {
                    **_response(_msg(text)).model_dump(),
                    "status": "incomplete",
                    "incomplete_details": {"reason": "content_filter"},
                }
            )

        answer = _request(filtered(r"\boxed{2}"))
        server = _server(config, "Judgement: yes")
        result = await server.verify(answer)
        assert result.grading_status == "judged" and result.reward == 1
        assert _judge_prompt(server).endswith(r"\boxed{2}")

        config.verdict_mode = "yes_no_unresolved"
        result = await _server(config, filtered("Judgement: yes")).verify(answer)
        assert result.grading_status == "judge_unparsed" and result.mask_sample

    @mark.parametrize("last,status", [("Final Verdict: no", "judged"), ("I cannot decide.", "judge_unparsed")])
    async def test_binary_verdict_uses_the_closing_block(self, config, last, status):
        reply = _msg("Tentative Judgement: 'yes'.")
        reply.content.extend(_msg(last).content)
        result = await _server(config, _response(reply)).verify(_request(_split(r"\boxed{3}")))
        assert (result.reward, result.grading_status) == (0, status)

    @mark.parametrize("rubric", [False, True])
    async def test_base_grader_reads_closing_message_after_unphased_text(self, config, rubric):
        final = '{"r1":true,"r2":true,"r3":false}' if rubric else "Judgement: yes"
        server = _server(config, _response(_msg("Considering."), _reasoning(), _msg(final)))
        row = {"rubric": RUBRIC, "answer_format": "free"} if rubric else {}
        result = await server.verify(_request(_split(r"\boxed{2}"), **row))
        assert (result.grading_status, result.reward) == ("judged", 1)

    @mark.parametrize(
        "reply,masked", [("Judgement: unresolved", True), ("unparseable", True), ("Judgement: no", False)]
    )
    async def test_training_mask_preserves_task_settings(self, config, reply, masked):
        config.verdict_mode = "yes_no_unresolved"
        instance = {"source": "archive"}
        result = await _server(config, reply).verify(_request(_split(r"\boxed{2}"), instance_config=instance))
        assert result.mask_sample is masked and result.instance_config.get("mask_sample", False) is masked
        assert result.instance_config["source"] == "archive"

    @mark.parametrize(
        "task_settings",
        [
            {},
            {"mask_sample": False},
            {"mask_sample": True},
            {"mask_sample": None},
            {"mask_sample": 0},
            {"mask_sample": 1},
        ],
    )
    async def test_rubric_reverification_restores_input_mask(self, question_bank_config, task_settings):
        instance = {"source": "archive", **task_settings}
        server = _server(question_bank_config, "unparseable", "unparseable", '{"r1":true,"r2":true,"r3":false}')
        row = _request(_split("two"), answer_format="free", rubric=RUBRIC, instance_config=instance)
        for _ in range(2):
            unknown = await server.verify(row)
            assert unknown.mask_sample and unknown.instance_config["mask_sample"]
            row = StemJudgeVerifyRequest.model_validate_json(unknown.model_dump_json())
        graded = await server.verify(row)
        assert graded.reward == 1 and not graded.mask_sample
        assert graded.instance_config == instance
        if "mask_sample" in instance:
            assert type(graded.instance_config["mask_sample"]) is type(instance["mask_sample"])
        assert "prior_instance_mask" not in graded.model_dump()

    @mark.parametrize("marker,expected", [("absent", {}), ("false", {"mask_sample": False})])
    async def test_saved_legacy_mask_marker_is_restored(self, question_bank_config, marker, expected):
        server = _server(question_bank_config, '{"r1":true,"r2":true,"r3":false}')
        row = _request(
            _split("two"),
            rubric=RUBRIC,
            answer_format="free",
            instance_config={"mask_sample": True},
            prior_instance_mask=marker,
        )
        result = await server.verify(row)
        assert result.reward == 1 and not result.mask_sample
        assert result.instance_config == expected

    async def test_rubric_does_not_score_an_earlier_block(self, config):
        reply = _msg('{"r1":true,"r2":true,"r3":false}')
        reply.content.extend(_msg("I cannot grade this rubric.").content)
        result = await _server(config, _response(reply)).verify(
            _request(_split("proof"), answer_format="free", rubric=RUBRIC)
        )
        assert result.grading_status == "judge_unparsed" and result.rubric_score is None

    async def test_policy_answer_before_trailing_reasoning_is_graded_and_logged(self, config, tmp_path):
        config.generation_log_dir = str(tmp_path)
        server = _server(config, "Judgement: yes")
        answer = r"\boxed{2}"
        result = await server.verify(_request(_response(_msg(answer), _reasoning())))
        assert (result.reward, result.grading_status) == (1, "judged")
        assert _judge_prompt(server).endswith(answer)
        assert json.loads(next(tmp_path.glob("*.jsonl")).read_text())["generation"] == answer

    async def test_policy_text_with_refusal_is_graded_but_mixed_judge_verdict_is_unparseable(self, config):
        refusal = NeMoGymResponseOutputRefusal(type="refusal", refusal="Declined another part.")
        policy = _msg("First line.")
        policy.content.extend([refusal, *_msg(r"\boxed{2}").content])
        server = _server(config, "Judgement: yes")
        result = await server.verify(_request(_response(policy)))
        assert result.reward == 1 and result.grading_status == "judged"
        assert _judge_prompt(server).endswith("First line.\n" + r"\boxed{2}")

        judge = _msg("Judgement: yes")
        judge.content.append(refusal)
        config.verdict_mode = "yes_no_unresolved"
        result = await _server(config, _response(judge)).verify(_request(_response(policy)))
        assert result.grading_status == "judge_unparsed" and result.mask_sample
        assert final_answer(_response(policy.model_copy(update={"content": [refusal]}))) == (
            None,
            "empty_final_answer",
        )

    async def test_boxed_row_judges_the_final_answer(self, config: StemJudgeConfig) -> None:
        server = _server(config, "Reasoning...\nJudgement: 'yes'")
        res = await server.verify(_request(_split("First 1+1 = 2, so \\boxed{\\frac{4}{2}}.")))
        assert (res.reward, res.grading_status, res.answer_format) == (approx(1.0), "judged", "boxed")
        assert res.judge_evaluations[0].verdict_label == "Judgement: yes"
        assert "**Student Solution**:\nFirst 1+1 = 2, so \\boxed{\\frac{4}{2}}." in _judge_prompt(server)
        assert "**Question**:\nQ: 1+1?" in _judge_prompt(server)

    async def test_boxed_row_judges_only_the_box(self, config: StemJudgeConfig) -> None:
        server = _server(config.model_copy(update={"boxed_judge_input": "box"}), "Judgement: 'yes'")
        await server.verify(_request(_split("First 1+1 = 2, so \\boxed{\\frac{4}{2}}.")))
        assert _judge_prompt(server).endswith("**Student Solution**:\n\\frac{4}{2}")
        assert "First 1+1" not in _judge_prompt(server)

    async def test_free_row_length_gate(self, config: StemJudgeConfig) -> None:
        server = _server(config, "Judgement: 'yes'")
        res = await server.verify(_request(_split("y" * 16001), answer_format="free"))
        assert (res.reward, res.grading_status) == (approx(0.0), "answer_too_long")
        server.server_client.post.assert_not_awaited()
        server = _server(config.model_copy(update={"max_answer_chars": None}), "Judgement: 'yes'")
        assert (await server.verify(_request(_split("y" * 16001), answer_format="free"))).reward == approx(1.0)

    @mark.parametrize(
        "response, status",
        [
            (_split("The answer is 2."), "no_boxed"),
            (_split("y" * 16001 + " \\boxed{2}"), "answer_too_long"),
            (_split("\\boxed{2}", truncated=True), "truncated"),
            (_response(_reasoning()), "empty_final_answer"),
        ],
    )
    async def test_gates_skip_the_judge(self, config: StemJudgeConfig, response, status: str) -> None:
        server = _server(config, "Judgement: 'yes'")
        res = await server.verify(_request(response))
        assert (res.reward, res.grading_status, res.judge_evaluations) == (approx(0.0), status, [])
        server.server_client.post.assert_not_awaited()

    async def test_box_cap(self, config: StemJudgeConfig) -> None:
        server = _server(config, "Judgement: 'yes'")
        res = await server.verify(_request(_split("\\boxed{" + "x" * 2001 + "}")))
        assert res.reward == approx(1.0)
        server = _server(config.model_copy(update={"max_box_chars": 2000}), "Judgement: 'yes'")
        res = await server.verify(_request(_split("\\boxed{" + "x" * 2001 + "}")))
        assert (res.reward, res.grading_status) == (approx(0.0), "box_too_long")
        server.server_client.post.assert_not_awaited()

    async def test_answer_cap_off_when_the_judge_sees_only_the_box(self, config: StemJudgeConfig) -> None:
        server = _server(config.model_copy(update={"boxed_judge_input": "box"}), "Judgement: 'yes'")
        res = await server.verify(_request(_split("y" * 16001 + " \\boxed{2}")))
        assert res.reward == approx(1.0)

    async def test_leading_minus_reference_keeps_its_sign(self, config: StemJudgeConfig) -> None:
        server = _server(config, "Judgement: 'yes'")
        res = await server.verify(_request(_split("\\boxed{-2}"), expected="- 2"))
        assert "**Reference Answer(s)**:\n-2\n" in _judge_prompt(server)
        assert res.expected_answer == "- 2"

    async def test_free_row_needs_no_box(self, config: StemJudgeConfig) -> None:
        server = _server(config, "Judgement: 'yes'")
        res = await server.verify(_request(_split("Two, because 1+1=2."), answer_format="free"))
        assert (res.reward, res.answer_format) == (approx(1.0), "free")
        assert "**Student Solution**:\nTwo, because 1+1=2." in _judge_prompt(server)

    @mark.parametrize(
        "judge, reward, status", [("Judgement: 'no'", 0.0, "judged"), ("I agree.", 0.0, "judge_unparsed")]
    )
    async def test_judge_no_or_unparsed(self, config: StemJudgeConfig, judge: str, reward: float, status: str) -> None:
        server = _server(config, judge)
        res = await server.verify(_request(_split("\\boxed{3}")))
        assert (res.reward, res.grading_status) == (approx(reward), status)
        assert server.server_client.post.await_count == 1

    async def test_reference_from_metadata(self, config: StemJudgeConfig) -> None:
        server = _server(config, "Judgement: 'yes'")
        res = await server.verify(_request(_split("\\boxed{0}"), expected=None, metadata={"expected_answer": 0}))
        assert "**Reference Answer(s)**:\n0\n" in _judge_prompt(server)
        assert res.expected_answer == "0"

    @mark.parametrize(
        "question_input",
        [
            [{"role": "user", "content": [{"type": "input_text", "text": "Q: 1+1?"}]}],
            "Q: 1+1?",
        ],
    )
    async def test_question_from_content_list_or_string_input(self, config: StemJudgeConfig, question_input) -> None:
        server = _server(config, "Judgement: 'yes'")
        req = _request(_split("\\boxed{2}"))
        req.responses_create_params = NeMoGymResponseCreateParamsNonStreaming(input=question_input)
        await server.verify(req)
        assert "**Question**:\nQ: 1+1?\n" in _judge_prompt(server)

    async def test_reasoning_only_judge_reply_is_unparsed(self, config: StemJudgeConfig) -> None:
        server = _server(config, _response(_reasoning("Judgement: 'yes'")))
        res = await server.verify(_request(_split("\\boxed{3}")))
        assert (res.reward, res.grading_status) == (approx(0.0), "judge_unparsed")

    async def test_system_message_and_regex_precedence(self, config: StemJudgeConfig) -> None:
        update = {"judge_system_message": "Be strict.", "extract_problem_from_prompt": True}
        update["question_extract_regex"] = r"Problem:\s*(.*)"
        server = _server(config.model_copy(update=update), "Judgement: 'yes'")
        req = _request(_split("\\boxed{2}"))
        req.responses_create_params.input[0].content = "Answer: {your final answer}\nProblem: What is 1+1?"
        await server.verify(req)
        judge_input = server.server_client.post.await_args.kwargs["json"].input
        assert (judge_input[0].role, judge_input[0].content) == ("system", "Be strict.")
        assert "**Question**:\nWhat is 1+1?\n" in judge_input[-1].content

    async def test_cut_off_judge_reply_is_unparsed(self, config: StemJudgeConfig) -> None:
        cut_off = _response(_msg("The student writes Judgement: 'yes', but"), truncated=True)
        server = _server(config, cut_off.model_copy(update={"status": "incomplete"}))
        res = await server.verify(_request(_split("\\boxed{3}")))
        assert (res.reward, res.grading_status) == (approx(0.0), "judge_unparsed")

    @mark.parametrize("question", [{}, {"question": None}])
    async def test_row_fields_are_kept_and_cannot_override_the_grade(self, config: StemJudgeConfig, question) -> None:
        server = _server(config, "Judgement: 'no'")
        row = {"id": "row-7", "subject": "physics", "reward": 1.0, "grading_status": "judged", "mask_sample": True}
        res = await server.verify(_request(_split("\\boxed{3}"), **row, **question))
        saved = json.loads(res.model_dump_json())
        assert {k: saved[k] for k in ("question",) if k in saved} == question
        assert (res.reward, res.grading_status, res.mask_sample) == (approx(0.0), "judged", False)
        assert (res.id, res.subject) == ("row-7", "physics")

    async def test_failed_judge_call_masks_the_row(self, config: StemJudgeConfig) -> None:
        # A judge outage is not a wrong answer: the row is masked, not scored 0.
        server = _server(config)
        server.server_client.post = AsyncMock(side_effect=RuntimeError("judge unavailable"))
        request = _request(_split("\\boxed{2}"))
        failed = json.loads((await judge_failsafe(server.verify)(request)).body)
        assert (failed["_ng_failure_class"], failed["mask_sample"]) == ("judge_failed", True)
        assert "judge unavailable" in failed["_ng_failure_judge_error"]
        assert failed["response"] == request.response.model_dump(mode="json")

    async def test_rubric_fraction(self, config: StemJudgeConfig) -> None:
        server = _server(config, 'Checked each.\nCriteria: {"r1": true, "r2": false, "r3": false}')
        res = await server.verify(_request(_split("T = 2π√(L/g)(1+θ0²/16)"), answer_format="free", rubric=RUBRIC))
        assert (res.reward, res.rubric_score, res.grading_status) == (approx(0.6), approx(0.6), "judged")
        assert res.judge_evaluations[0].criteria_met == {"r1": True, "r2": False, "r3": False}
        prompt = _judge_prompt(server)
        assert "[r1] (3 points) Final period" in prompt
        assert "**Reference Answer**:\n2" in prompt
        assert prompt.endswith("**Student Solution**:\nT = 2π√(L/g)(1+θ0²/16)")

    async def test_saved_rubric_grade_has_no_empty_verdict_label(self, config: StemJudgeConfig) -> None:
        # Gym's rollout recovery reads a saved verdict_label of None as a judge reply without a verdict.
        server = _server(config, '{"r1": true, "r2": false, "r3": false}', "no marks")
        parsed, unparsed = [
            (await server.verify(_request(_split("T"), answer_format="free", rubric=RUBRIC))).model_dump()
            for _ in range(2)
        ]
        assert "verdict_label" not in parsed["judge_evaluations"][0]
        assert parsed["judge_evaluations"][0]["criteria_met"] == {"r1": True, "r2": False, "r3": False}
        assert unparsed["judge_evaluations"][0]["verdict_label"] is None

    async def test_reverify_mode(self, config: StemJudgeConfig) -> None:
        assert await _server(config).get_reverify_mode() == ReverifyMode.STATELESS

    async def test_rubric_with_a_brace_in_a_criterion_id(self, config: StemJudgeConfig) -> None:
        server = _server(config, '{"r}": true}')
        rubric = [{"id": "r}", "points": 1, "criterion": "c"}]
        res = await server.verify(_request(_split("T"), answer_format="free", rubric=rubric))
        assert (res.grading_status, res.rubric_score, res.reward) == ("judged", approx(1.0), approx(1.0))

    @mark.parametrize("output", [[], [_msg("Judgement: 'yes'")]])
    async def test_failed_judge_response_masks_the_row(self, config: StemJudgeConfig, output) -> None:
        failed = _failed_response(*output)
        server = _server(config, failed)
        request = _request(_split("\\boxed{2}"))
        result = json.loads((await judge_failsafe(server.verify)(request)).body)
        assert (result["_ng_failure_class"], result["mask_sample"], result["reward"]) == ("judge_failed", True, 0.0)
        assert result["response"] == request.response.model_dump(mode="json")

    async def test_rubric_row_without_a_reference(self, config: StemJudgeConfig) -> None:
        server = _server(config, '{"r1": true, "r2": true, "r3": false}')
        await server.verify(_request(_split("T"), expected=None, answer_format="free", rubric=RUBRIC))
        assert "**Reference Answer**:\n(none)\n" in _judge_prompt(server)

    async def test_rubric_threshold_tolerates_float_rounding(self, config: StemJudgeConfig) -> None:
        rubric = [{"id": f"r{i}", "points": p, "criterion": "c"} for i, p in enumerate((0.7, 0.1, 0.2))]
        threshold = config.model_copy(update={"rubric_reward": "threshold", "rubric_pass_fraction": 0.8})
        server = _server(threshold, '{"r0": true, "r1": true, "r2": false}')
        res = await server.verify(_request(_split("T"), answer_format="free", rubric=rubric))
        assert res.reward == approx(1.0)

    async def test_rubric_threshold(self, config: StemJudgeConfig) -> None:
        threshold = config.model_copy(update={"rubric_reward": "threshold", "rubric_pass_fraction": 0.5})
        for marks, reward in (('"r1": true, "r2": false', 1.0), ('"r1": false, "r2": true', 0.0)):
            server = _server(threshold, '{%s, "r3": false}' % marks)
            res = await server.verify(_request(_split("T"), answer_format="free", rubric=RUBRIC))
            assert res.reward == approx(reward)

    async def test_rubric_unparsed(self, config: StemJudgeConfig) -> None:
        server = _server(config, 'Criteria: {"r1": true, "r2": false}')
        res = await server.verify(_request(_split("T"), answer_format="free", rubric=RUBRIC))
        assert (res.reward, res.grading_status, res.rubric_score) == (approx(0.0), "judge_unparsed", None)

    async def test_rubric_row_still_follows_its_answer_format(self, config: StemJudgeConfig) -> None:
        server = _server(config, '{"r1": true, "r2": true, "r3": false}')
        res = await server.verify(_request(_split("T without a box"), rubric=RUBRIC))
        assert res.grading_status == "no_boxed"

    async def test_extract_problem_from_prompt(self, config: StemJudgeConfig) -> None:
        server = _server(config.model_copy(update={"extract_problem_from_prompt": True}), "Judgement: 'yes'")
        req = _request(_split("\\boxed{2}"))
        req.responses_create_params.input[0].content = "Preamble.\nAnswer: {your final answer}\nWhat is 1+1?"
        await server.verify(req)
        assert "**Question**:\nWhat is 1+1?\n" in _judge_prompt(server)

    async def test_generation_log_keeps_replies_without_a_closing_message(self, config, tmp_path) -> None:
        reasoning_only = _response(_reasoning("Still checking the units"))
        server = _server(config.model_copy(update={"generation_log_dir": str(tmp_path)}), reasoning_only)
        res = await server.verify(_request(_split("\\boxed{2}")))
        assert res.grading_status == "judge_unparsed"
        (record,) = [json.loads(line) for f in tmp_path.glob("*.jsonl") for line in f.read_text().splitlines()]
        assert (record["grading_status"], record["judge_generations"]) == ("judge_unparsed", [""])

    def test_bad_custom_template_fails_at_startup(self, config: StemJudgeConfig, tmp_path) -> None:
        template = tmp_path / "bad.txt"
        template.write_text("Question: {question}\nReference: {reference}")
        with raises(KeyError):
            _server(config.model_copy(update={"answer_prompt_template_fpath": str(template)}))

    async def test_generation_log(self, config: StemJudgeConfig, tmp_path) -> None:
        server = _server(config.model_copy(update={"generation_log_dir": str(tmp_path)}), "Judgement: 'yes'")
        await server.verify(_request(_split("so \\boxed{2}")))
        await server.verify(_request(_split("no box")))
        records = [json.loads(line) for f in tmp_path.glob("*.jsonl") for line in f.read_text().splitlines()]
        assert [(r["grading_status"], r["reward"], r["verdicts"]) for r in records] == [
            ("judged", 1.0, ["Judgement: yes"]),
            ("no_boxed", 0.0, []),
        ]
        assert records[0]["judged_generation"] == "so \\boxed{2}"


class TestGradingObservation:
    """The real verify and call_judge record the grading for the active verifier invocation."""

    @mark.parametrize(
        "fmt,reply,status",
        [
            ("line", "Judgement: 'unresolved'", "completed"),
            (
                "json",
                '{"verdict":"unresolved","reason_code":"conflict","evidence":"References disagree."}',
                "completed",
            ),
            ("line", "I cannot parse this.", "incomplete"),
        ],
    )
    async def test_masked_verifier_evidence_distinguishes_abstentions(self, config, fmt, reply, status):
        config.verdict_mode, config.verdict_format = "yes_no_unresolved", fmt
        server = _server(config, reply)
        verify = verifier_observability.observe_verifier(server.verify, enabled=True)
        with rollout_context("rejudge"):
            result = await verify(_request(_split(r"\boxed{3}")))
        (observed,) = result.ng_verifier_invocations
        assert result.correctness is None and result.mask_sample
        assert observed.status == status
        (operation,) = observed.grading_operations
        assert operation.outcome == ("completed" if status == "completed" else "unknown")

    async def test_direct_retry_drops_incomplete_invocation_when_observation_is_off(self, question_bank_config):
        server = _server(question_bank_config, "invalid", '{"verdict":"correct","reason_code":"match","evidence":"2"}')
        with rollout_context("original"):
            verify = verifier_observability.observe_verifier(server.verify, enabled=True)
            saved = await verify(_request(_split(r"\boxed{2}")))
        assert saved.ng_verifier_invocations[0].status == "incomplete"
        graded = await server.verify(StemJudgeVerifyRequest.model_validate_json(saved.model_dump_json()))
        assert graded.reward == 1 and not graded.model_dump().get("ng_verifier_invocations")

    async def _observe(
        self, config: StemJudgeConfig, server: StemJudgeResourcesServer, request: StemJudgeVerifyRequest
    ):
        invocation = VerifierInvocation(invocation_id="verify-stem")
        token = verifier_observability._active_verifier.set(invocation)
        try:
            result = await server.verify(request)
        except BaseException as error:
            result = error
        finally:
            verifier_observability._active_verifier.reset(token)
        return result, invocation

    @mark.parametrize(
        "judge, row, outcome",
        [
            ("Judgement: 'no'", {}, "completed"),
            ('{"r1": true, "r2": false, "r3": false}', {"answer_format": "free", "rubric": RUBRIC}, "completed"),
            ("I agree.", {}, "unknown"),
            ('{"r1": true}', {"answer_format": "free", "rubric": RUBRIC}, "unknown"),
        ],
    )
    async def test_parsed_grades_complete_and_unparsed_stay_unknown(self, config, judge, row, outcome) -> None:
        server = _server(config, judge)
        result, invocation = await self._observe(config, server, _request(_split("\\boxed{3}"), **row))
        (operation,) = invocation.grading_operations
        assert operation.outcome == outcome
        assert [d.response_id for d in operation.dependencies] == ["resp"]
        if outcome == "completed":
            assert operation.result_binding_sha256 == grading_result_binding(result)

    async def test_a_failed_judge_response_is_a_failed_grading(self, config: StemJudgeConfig) -> None:
        failed = _failed_response()
        result, invocation = await self._observe(config, _server(config, failed), _request(_split("\\boxed{3}")))
        assert isinstance(result, BaseException)
        (operation,) = invocation.grading_operations
        assert operation.outcome == "failed"

    async def test_a_cut_off_reply_stays_unknown(self, config: StemJudgeConfig) -> None:
        cut_off = _response(_msg("Judgement: 'yes'"), truncated=True).model_copy(update={"status": "incomplete"})
        _, invocation = await self._observe(config, _server(config, cut_off), _request(_split("\\boxed{3}")))
        (operation,) = invocation.grading_operations
        assert operation.outcome == "unknown"

    async def test_a_failed_judge_transport_is_a_failed_grading(self, config: StemJudgeConfig, monkeypatch) -> None:
        monkeypatch.setattr("nemo_gym.verification.judge._judge_retry_wait_s", lambda attempt: 0)
        server = _server(config)
        server.server_client.post = AsyncMock(side_effect=ConnectionError("judge down"))
        result, invocation = await self._observe(config, server, _request(_split("\\boxed{3}")))
        assert isinstance(result, BaseException)
        assert server.server_client.post.await_count == 3  # a lost connection is retried before it fails
        (operation,) = invocation.grading_operations
        assert (operation.outcome, operation.dependencies) == ("failed", [])

    async def test_a_gated_row_records_no_judge_grading(self, config: StemJudgeConfig) -> None:
        _, invocation = await self._observe(config, _server(config), _request(_split("no box")))
        assert not invocation.grading_operations


class TestTaskDataSchema:
    """task_data.TaskData is the row contract; the runtime request inherits it."""

    @mark.parametrize(
        "row, valid",
        [
            ({"expected_answer": "2"}, True),
            ({"metadata": {"expected_answer": 0}}, True),
            ({"rubric": RUBRIC, "answer_format": "free"}, True),
            ({"expected_answer": "2", "id": "row-1", "subject": "physics"}, True),
            ({}, False),
            ({"metadata": {"expected_answer": []}}, False),
            ({"rubric": [RUBRIC[0], RUBRIC[0]]}, False),
            ({"rubric": [{"id": "r1", "points": float("nan"), "criterion": "c"}]}, False),
        ],
    )
    def test_schema_and_runtime_agree(self, row: dict, valid: bool) -> None:
        def accepts(build) -> bool:
            try:
                build()
                return True
            except ValidationError:
                return False

        assert accepts(lambda: TaskData.model_validate(row)) is valid
        fields = {k: v for k, v in row.items() if k != "expected_answer"}
        assert accepts(lambda: _request(_split("x"), expected=row.get("expected_answer"), **fields)) is valid

    def test_example_rows_validate_against_the_schema(self) -> None:
        adapter = load_task_data_schema(SERVER_DIR)
        assert adapter.json_schema()["properties"]["question"]["consumed_by"] == ["verify"]
        rows = (SERVER_DIR / "data" / "example.jsonl").read_text().splitlines()
        report = validate_jsonl_rows("stem_judge", adapter, "example.jsonl", rows)
        assert (report.rows, report.clean) == (5, True), report.summary()
