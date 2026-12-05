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
"""A NOOA episode through receipt-mode token capture forms one exact token chain.

Real pieces: the NOOA CodeAct agent, ``GymResponsesLLM``, the vLLM model server with
external staging, the capture middleware and the file ledger. Fake piece: the engine.
It renders a chat template that differs from what the model generated (as real
templates do around reasoning and tool calls) and splices the parent's exact tokens in
front of the rendered tail, like the NeMo RL vLLM worker.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import MagicMock

import aiohttp
import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import NeMoGymAsyncOpenAI, ServerClient
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.models import VLLMWorkerCaptureHandler
from nemo_gym.models.model_call_capture import _CaptureMiddleware
from nemo_gym.models.token_capture import (
    FRAGMENT_ROOT_HEADER,
    NG_CAPTURE_FIELD,
    NG_COMMIT_COORDS_FIELD,
    FileLineageStore,
)
from nemo_gym.models.token_capture.staging import (
    CallRecord,
    CaptureAdmission,
    RolloutReceipt,
    RolloutTokenCapture,
    StagedCallSnapshot,
    StageResult,
    verify_and_linearize,
)
from responses_api_agents.nooa_agent.config import NOOAInvocationConfig
from responses_api_agents.nooa_agent.gym_llm import AppendOnlyHistory, PolicyContextFull, _new_items
from responses_api_agents.nooa_agent.runner import InProcessNOOARunner, NOOARunRequest
from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig


ROLLOUT = "episode-1"
PREFILL_GAP = "public_assistant_metadata_unavailable"
CAPTURE_PATH = f"/ng-rollout/{ROLLOUT}/training-token-capture/v1/responses"
SPECIALS = {"<|im_end|>": 1, "<|im_start|>": 2, "<think>": 3, "</think>": 4, "<tool_call>": 5, "</tool_call>": 6}
EOS = 1


def encode(text: str) -> list[int]:
    tokens: list[int] = []
    position = 0
    while position < len(text):
        special = next((name for name in SPECIALS if text.startswith(name, position)), None)
        if special is not None:
            tokens.append(SPECIALS[special])
            position += len(special)
        else:
            tokens.append(100 + ord(text[position]))
            position += 1
    return tokens


def _tool_call_text(name: str, arguments: str, *, generated: bool) -> str:
    # The model writes parameter values with a trailing blank line; the template strips it.
    params = "".join(
        f"<parameter={key}>\n{value}\n{chr(10) if generated else ''}</parameter>\n"
        for key, value in json.loads(arguments).items()
    )
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def render(messages: list[dict], tools: list[dict] | None, *, add_generation_prompt: bool, keep_thinking: bool) -> str:
    """A Nemotron-like chat template. History reasoning has no newlines around it."""
    text = ""
    for message in messages:
        role, content = message["role"], message.get("content") or ""
        if role == "system":
            text += f"<|im_start|>system\n{content}"
            if tools:
                text += "\n# Tools\n" + json.dumps(tools, sort_keys=True)
            text += "<|im_end|>\n"
        elif role == "tool":
            text += f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
        elif role == "assistant":
            reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            text += "<|im_start|>assistant\n"
            if reasoning and keep_thinking:
                text += f"<think>{reasoning}</think>"
            text += content
            for call in message.get("tool_calls") or []:
                text += _tool_call_text(call["function"]["name"], call["function"]["arguments"], generated=False)
            text += "<|im_end|>\n"
        else:
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content)
            text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    if add_generation_prompt:
        text += "<|im_start|>assistant\n<think>\n"
    return text


def splice_prefix_tokens(model_prefix: list[int], template_prefix: list[int], template: list[int]) -> list[int]:
    """NeMo RL's ``splice_prefix_tokens``: cut at the N-th EOS, keep the model's exact tokens."""
    cut_end = len(model_prefix)
    ended_on_eos = model_prefix[-1] == EOS
    if ended_on_eos:
        cut_end -= 1
    needed = template_prefix.count(EOS)
    seen, cut_start = 0, -1
    for position, token in enumerate(template):
        if token == EOS:
            seen += 1
            if seen == needed:
                cut_start = position
                break
    assert cut_start >= 0, "EOS boundary not found"
    boundary = [model_prefix[cut_end]] if ended_on_eos else [template[cut_start]]
    return model_prefix[:cut_end] + boundary + template[cut_start + 1 :]


def verify_generation_prefix(required: list[int], prompt_token_ids: list[int]) -> None:
    """Port of ``VLLMModel._verify_generation_prefix``: the engine prompt starts with the parent's tokens."""
    if not required:
        raise RuntimeError("A requested token prefix was removed before generation.")
    if prompt_token_ids[: len(required)] != required:
        raise RuntimeError("generation prompt_token_ids do not start with required_prefix_token_ids")


class FakeEngine:
    """A capture-aware engine: splice, generate a scripted CodeAct turn, stage, acknowledge."""

    def __init__(self, turns: int, *, text_turn: int | None = None, fail_turns: tuple[int, ...] = ()) -> None:
        self.turns = turns
        self.text_turn = text_turn
        self.fail_turns = set(fail_turns)
        self.context_full = False
        self.requests = 0
        self.staged: dict[str, Any] = {}
        self.prompts: dict[str, list[int]] = {}
        self.native: dict[str, bool] = {}
        self.capture = RolloutTokenCapture(sink=self, weight_version_fn=lambda: 3)
        self.turn = 0

    def stage(self, record, *, attachments=None):
        key = f"{record.rollout_id}/{record.model_call_id}"
        self.staged[key] = record
        return StageResult(ok=True, staging_key=key)

    def _error(self, status: int, message: str) -> aiohttp.ClientResponseError:
        error = aiohttp.ClientResponseError(MagicMock(), (), status=status, message=message)
        error.response_content = json.dumps({"object": "error", "message": message}).encode()
        return error

    async def create_chat_completion(self, **body: Any) -> dict[str, Any]:
        self.requests += 1
        if self.context_full:
            raise self._error(400, "This model's maximum context length is 64 tokens.")
        if self.requests in self.fail_turns:
            raise self._error(503, "engine restarting")
        self.turn += 1
        turn = self.turn
        messages, tools = body["messages"], body.get("tools")
        keep_thinking = not (body.get("chat_template_kwargs") or {}).get("truncate_history_thinking", True)
        template = encode(render(messages, tools, add_generation_prompt=True, keep_thinking=keep_thinking))
        admission = CaptureAdmission.model_validate(body[NG_CAPTURE_FIELD]) if NG_CAPTURE_FIELD in body else None
        prefix = None
        prompt = template
        if admission is not None and admission.mode == "token_in":
            prefix = [t for key in admission.staging_chain for t in self.staged[key].token_ids_delta]
            last = max(i for i, message in enumerate(messages) if message["role"] == "assistant")
            template_prefix = encode(
                render(messages[: last + 1], tools, add_generation_prompt=False, keep_thinking=keep_thinking)
            )
            prompt = splice_prefix_tokens(prefix, template_prefix, template)
            verify_generation_prefix(prefix, prompt)
        message, finish, generated = self._policy(turn)
        gen_ids = encode(generated) + [EOS]
        payload: dict[str, Any] = {
            "id": f"chatcmpl-{turn}",
            "object": "chat.completion",
            "created": 0,
            "model": "fake",
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        }
        if admission is not None:
            if prefix is not None:
                self.native[admission.model_call_id] = template[: len(prefix)] == prefix
            self.prompts[admission.model_call_id] = prompt
            active = self.capture.begin_call(admission, prefix_token_ids=prefix)
            coords = self.capture.complete_call(
                active,
                prompt_token_ids=prompt,
                generated_token_ids=gen_ids,
                generated_logprobs=[-0.25] * len(gen_ids),
            )
            payload[NG_COMMIT_COORDS_FIELD] = coords.model_dump(mode="json")
        return payload

    def _policy(self, turn: int) -> tuple[dict[str, Any], str, str]:
        reasoning = f"Plan for step {turn}."
        if turn == self.text_turn:
            content = f"I am thinking about step {turn}."
            return (
                {"role": "assistant", "content": content, "reasoning_content": reasoning},
                "stop",
                f"\n{reasoning}\n</think>\n{content}",
            )
        if turn < self.turns:
            name, arguments = "execute_python", json.dumps({"code": f"value_{turn} = {turn}\nprint(value_{turn})"})
        else:
            name, arguments = "return_result", json.dumps({"result": "done"})
        call = {"id": f"call-{turn}", "type": "function", "function": {"name": name, "arguments": arguments}}
        return (
            {"role": "assistant", "content": "", "reasoning_content": reasoning, "tool_calls": [call]},
            "tool_calls",
            f"\n{reasoning}\n</think>\n" + _tool_call_text(name, arguments, generated=True),
        )


class _Response:
    """The subset of aiohttp's ClientResponse that Gym's helpers read."""

    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self.ok = status < 400
        self._body = body
        self.cookies = {}
        self.content = self

    async def read(self) -> bytes:
        return self._body

    def raise_for_status(self) -> None:
        if not self.ok:
            raise aiohttp.ClientResponseError(MagicMock(), (), status=self.status, message=self._body.decode())


def _gate(tmp_path, engine: FakeEngine) -> tuple[_CaptureMiddleware, FileLineageStore]:
    config = VLLMModelConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="policy_model",
        base_url="http://localhost:9999/v1",
        api_key="dummy_key",  # pragma: allowlist secret
        model="fake",
        return_token_id_information=False,
        uses_reasoning_parser=True,
        propagate_context_overflow_errors=True,
        chat_template_kwargs={"truncate_history_thinking": False},
    )
    model = VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))
    backend = MagicMock(spec=NeMoGymAsyncOpenAI)
    backend.create_chat_completion = engine.create_chat_completion
    model._clients = [backend]
    model._external_capture_handler = VLLMWorkerCaptureHandler()
    ledger = FileLineageStore(tmp_path / "ledger")
    app = _CaptureMiddleware(
        model.setup_webserver(),
        store=None,
        model_server_name="policy_model",
        lineage_store=ledger,
        external_staging=True,
        token_capture_enabled=True,
    )
    return app, ledger


async def _run_episode(tmp_path, engine: FakeEngine, *, max_calls: int = 50):
    app, ledger = _gate(tmp_path, engine)
    sent: list[dict[str, Any]] = []
    with TestClient(app) as client:

        async def post(*, server_name: str, url_path: str, json: Any, cookies=None, headers=None, **kwargs: Any):
            body = json.model_dump(mode="json", exclude_unset=True)
            sent.append({"body": body, "headers": dict(headers or {})})
            response = await asyncio.to_thread(client.post, url_path, json=body, headers=headers or {})
            return _Response(response.status_code, response.content)

        server_client = MagicMock()
        server_client.post = post
        runner = InProcessNOOARunner(
            invocation=NOOAInvocationConfig(
                agent_class="responses_api_agents.nooa_agent.task_agent:TaskAgent",
                invocation_adapter="responses_api_agents.nooa_agent.task_agent:invoke_solve_task",
            ),
            server_client=server_client,
            model_server_name="policy_model",
            max_policy_calls=max_calls,
        )
        result = await runner.run(
            NOOARunRequest(
                responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                    input=[{"role": "user", "content": "Compute the values."}]
                ),
                model_url_path=CAPTURE_PATH,
                rollout_id=ROLLOUT,
            )
        )
    manifest = await ledger.manifest(ROLLOUT)
    await ledger.close()
    return result, manifest, sent


def _check_chain(engine: FakeEngine, records: list[dict]) -> None:
    """Every row after a root extends its parent; tokens rebuild exactly from staged deltas."""
    by_id = {record["model_call_id"]: record for record in records}
    cumulative: dict[str, list[int]] = {}
    for record in records:
        staged = engine.staged[record["staging_key"]]
        parent = record["parent_call_id"]
        if parent is None:
            assert record["mode"] == "text" and record["prev_len"] == 0
            cumulative[record["model_call_id"]] = list(staged.token_ids_delta)
            continue
        assert record["mode"] == "token_in"
        assert record["prev_len"] == by_id[parent]["cum_len"]
        assert record["cum_len"] > record["prev_len"]
        required = cumulative[parent]
        verify_generation_prefix(required, engine.prompts[record["model_call_id"]])
        cumulative[record["model_call_id"]] = required + list(staged.token_ids_delta)
        assert len(cumulative[record["model_call_id"]]) == record["cum_len"]


def _linearize(engine: FakeEngine, records: list[dict], terminal: str):
    receipt = RolloutReceipt(
        rollout_id=ROLLOUT,
        terminal_model_call_id=terminal,
        manifest=[CallRecord.model_validate(record) for record in records],
        terminal_selection="declared",
    )
    snapshots = [StagedCallSnapshot.model_validate(engine.staged[r["staging_key"]].model_dump()) for r in records]
    return verify_and_linearize(receipt, snapshots)


@pytest.mark.asyncio
async def test_ten_turn_nooa_episode_is_one_exact_token_chain(tmp_path) -> None:
    # Turn 4 is a plain-text reply: NOOA keeps it and appends a correction.
    engine = FakeEngine(turns=10, text_turn=4)
    result, manifest, sent = await _run_episode(tmp_path, engine)

    assert result.return_value == "done"
    assert not manifest["failures"]
    records = manifest["records"]
    assert len(records) == 10 == len(sent)
    assert records[0]["parent_call_id"] is None
    for previous, record in zip(records, records[1:]):
        assert record["parent_call_id"] == previous["model_call_id"]
        assert record["mode"] == "token_in"
        assert record["cum_len"] > previous["cum_len"]
    _check_chain(engine, records)
    # The template alone would break the chain; the splice keeps it exact.
    assert not any(engine.native.values())
    # NOOA rebuilds its messages every call; the client keeps each request append-only.
    for previous, current in zip(sent, sent[1:]):
        assert previous["body"]["input"] == current["body"]["input"][: len(previous["body"]["input"])]
    assert all(FRAGMENT_ROOT_HEADER not in entry["headers"] for entry in sent)
    # CodeAct's prefill turn is a caller-authored assistant example (no replay metadata).
    assert {gap.code for gap in result.episode.observations.gaps} <= {PREFILL_GAP}

    row = _linearize(engine, records, records[-1]["model_call_id"])
    assert len(row.token_ids) == records[-1]["cum_len"]
    generated = sum(len(engine.staged[r["staging_key"]].token_ids_delta) for r in records)
    assert 0 < sum(row.token_mask) < generated


@pytest.mark.asyncio
async def test_failed_call_is_retried_against_the_last_successful_call(tmp_path) -> None:
    engine = FakeEngine(turns=5, fail_turns=(3,))
    result, manifest, sent = await _run_episode(tmp_path, engine)

    assert result.return_value == "done"
    records = manifest["records"]
    assert len(records) == 5
    assert not [f for f in manifest["failures"] if f["reason"] != "request_finished_without_staged_coordinates"]
    for previous, record in zip(records, records[1:]):
        assert record["parent_call_id"] == previous["model_call_id"]
    _check_chain(engine, records)


@pytest.mark.asyncio
async def test_history_rewrite_starts_an_explicit_fragment_root(tmp_path, monkeypatch) -> None:
    from responses_api_agents.nooa_agent import gym_llm

    real = gym_llm._responses_input
    builds = []

    def archive_first_tool_output(messages, gaps=None, **kwargs):
        # From call 4 on, NOOA's history lacks the first tool output (a non-user item).
        items, instructions = real(messages, gaps, **kwargs)
        builds.append(1)
        if len(builds) >= 4:
            items = [item for item in items if item.get("call_id") != "call-1"]
        return items, instructions

    monkeypatch.setattr(gym_llm, "_responses_input", archive_first_tool_output)
    engine = FakeEngine(turns=6)
    result, manifest, sent = await _run_episode(tmp_path, engine)

    assert result.return_value == "done"
    assert not manifest["failures"]
    records = manifest["records"]
    roots = [r for r in records if r["parent_call_id"] is None]
    assert [r["model_call_id"] for r in roots] == [records[0]["model_call_id"], records[3]["model_call_id"]]
    assert sent[3]["headers"][FRAGMENT_ROOT_HEADER] == "history_rewritten"
    assert [gap.code for gap in result.episode.observations.gaps if gap.code != PREFILL_GAP] == [
        "capture_fragment_root"
    ]
    _check_chain(engine, records)
    # Calls after the break continue from the fragment root, and a later window still linearizes.
    assert records[4]["parent_call_id"] == records[3]["model_call_id"]
    row = _linearize(engine, records, records[-1]["model_call_id"])
    assert len(row.token_ids) == records[-1]["cum_len"]


@pytest.mark.asyncio
async def test_context_full_ends_the_episode_without_history_archival(tmp_path) -> None:
    engine = FakeEngine(turns=20)
    original = engine.create_chat_completion

    async def fill_after_three(**body):
        if engine.turn == 3:
            engine.context_full = True
        return await original(**body)

    engine.create_chat_completion = fill_after_three
    result, manifest, sent = await _run_episode(tmp_path, engine)

    assert result.termination_reason == "context_full"
    records = manifest["records"]
    assert len(records) == 3 and all(r["parent_call_id"] is not None for r in records[1:])
    # NOOA did not archive history and retry with a shorter, rewritten request.
    assert all(FRAGMENT_ROOT_HEADER not in entry["headers"] for entry in sent)
    for previous, current in zip(sent, sent[1:]):
        assert previous["body"]["input"] == current["body"]["input"][: len(previous["body"]["input"])]


def test_new_items_keeps_moved_user_blocks_in_place() -> None:
    context = {"role": "user", "content": "<context>\nstate A\n</context>"}
    sent = [{"role": "user", "content": "task"}, context, {"type": "function_call", "call_id": "c1"}]
    nooa = [sent[0], sent[2], {"type": "function_call_output", "call_id": "c1", "output": "ok"}, context]
    assert _new_items(sent, nooa) == [nooa[2]]
    changed = {"role": "user", "content": "<context>\nstate B\n</context>"}
    assert _new_items(sent, nooa[:3] + [changed]) == [nooa[2], changed]
    # A dropped model or tool item is a rewrite.
    assert _new_items(sent, [sent[0], context]) is None


def test_append_only_history_reasons() -> None:
    history = AppendOnlyHistory()
    first = history.project([{"role": "user", "content": "task"}], "system", [])
    assert first.conversation is None and first.fragment_reason is None
    output = [{"type": "function_call", "call_id": "c1", "name": "execute_python", "arguments": "{}"}]
    history.commit(first, "system", [], output)
    follow = [*first.items, *output, {"type": "function_call_output", "call_id": "c1", "output": "ok"}]
    assert history.project(follow, "changed system", []).fragment_reason == "instructions_changed"
    assert history.project(follow, "system", [{"name": "new"}]).fragment_reason == "tools_changed"
    assert history.project(follow, "system", []).fragment_reason is None
    # A second conversation without model output is a normal root.
    other = history.project([{"role": "user", "content": "summarize"}], "other", [])
    assert other.conversation is None and other.fragment_reason is None


def test_policy_context_full_hides_nooa_context_markers() -> None:
    error = PolicyContextFull("400: This model's maximum context length is 64 tokens")
    message = str(error).lower()
    assert "context length" not in message and "context window" not in message
    assert error.__cause__ is None and error.__context__ is None
