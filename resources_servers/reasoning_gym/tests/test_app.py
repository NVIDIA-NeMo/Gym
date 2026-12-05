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

import ast
import asyncio
import builtins
import contextlib
import errno
import faulthandler
import fcntl
import gc
import inspect
import logging
import mmap
import multiprocessing
import os
import resource
import select
import signal
import socket
import string
import sys
import time
import tokenize
import types
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Callable, Iterable, Optional
from unittest.mock import MagicMock

import pytest
import reasoning_gym
import sympy
from fastapi.testclient import TestClient
from pydantic import ValidationError
from reasoning_gym.factory import DATASETS
from reasoning_gym.games.countdown import CountdownConfig, CountdownDataset
from sympy.parsing import sympy_parser

from nemo_gym.client import ServerClient
from nemo_gym.core import (
    VERIFIER_ERROR,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
)
from nemo_gym.telemetry import resources_operation
from resources_servers.reasoning_gym.app import (
    _PARSE_EXPR_ALLOWED_NAMES,
    ReasoningGymResourcesServer,
    ReasoningGymResourcesServerConfig,
    ReasoningGymVerifyRequest,
    _cap_private_memory,
    _is_arithmetic,
    _limit_cpu_time,
    _normalize_task_answer,
    _scores_in_process,
    _skip_core_dumps,
    _wait_until_gone,
)


@pytest.fixture(autouse=True)
def _end_the_run_if_a_test_hangs():
    # Some tests wait on the event loop for child processes, and a wait that never ends would hang the whole run. After
    # two minutes the run exits with status 1 instead: pytest -v names the test that hung, and with -s every thread's
    # stack is printed.
    faulthandler.dump_traceback_later(120, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


class TestApp:
    @pytest.fixture
    def config(self) -> ReasoningGymResourcesServerConfig:
        return ReasoningGymResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
        )

    @pytest.fixture
    def server(self, config) -> ReasoningGymResourcesServer:
        return ReasoningGymResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    def _create_response(self, text: str, msg_id: str = "test_msg") -> NeMoGymResponse:
        return NeMoGymResponse(
            id="test_response_id",
            created_at=1234567890.0,
            model="test_model",
            object="response",
            output=[
                NeMoGymResponseOutputMessage(
                    id=msg_id,
                    role="assistant",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            type="output_text",
                            text=text,
                            annotations=[],
                        )
                    ],
                )
            ],
            parallel_tool_calls=False,
            tool_choice="none",
            tools=[],
        )

    @pytest.mark.asyncio
    async def test_reasoning_gym_verify_correct_answer(self, server):
        dataset = reasoning_gym.create_dataset("knights_knaves", size=1, seed=42)
        entry = dataset[0]

        response = self._create_response(text=entry["answer"], msg_id="test_msg_1")

        verify_request = ReasoningGymVerifyRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                input=[{"role": "user", "content": entry["question"]}]
            ),
            response=response,
            question=entry["question"],
            answer=entry["answer"],
            metadata=entry["metadata"],
        )

        verify_response = await server.verify(verify_request)

        assert verify_response.reward >= 0.9, f"Expected high reward for correct answer, got {verify_response.reward}"

    @pytest.mark.asyncio
    async def test_reasoning_gym_verify_incorrect_answer(self, server):
        dataset = reasoning_gym.create_dataset("knights_knaves", size=1, seed=42)
        entry = dataset[0]

        response = self._create_response(text="This is completely wrong", msg_id="test_msg_2")

        verify_request = ReasoningGymVerifyRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                input=[{"role": "user", "content": entry["question"]}]
            ),
            response=response,
            question=entry["question"],
            answer=entry["answer"],
            metadata=entry["metadata"],
        )

        verify_response = await server.verify(verify_request)

        assert verify_response.reward <= 0.1, f"Expected low reward for incorrect answer, got {verify_response.reward}"

    @pytest.mark.asyncio
    async def test_reasoning_gym_verify_multiple_tasks(self, server):
        tasks_to_test = ["knights_knaves", "leg_counting", "basic_arithmetic"]

        for task_name in tasks_to_test:
            dataset = reasoning_gym.create_dataset(task_name, size=1, seed=42)
            entry = dataset[0]

            response = self._create_response(text=entry["answer"], msg_id=f"test_msg_{task_name}")

            verify_request = ReasoningGymVerifyRequest(
                responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                    input=[{"role": "user", "content": entry["question"]}]
                ),
                response=response,
                question=entry["question"],
                answer=entry["answer"],
                metadata=entry["metadata"],
            )

            verify_response = await server.verify(verify_request)

            assert verify_response.reward >= 0.9, f"Task {task_name} failed: reward={verify_response.reward}"
            assert verify_response.task_name == task_name


def _knights_knaves_entry() -> tuple[dict, str, str]:
    """A fixed knights_knaves entry with its gold answer and a fully inverted (wrong) answer."""
    entry = reasoning_gym.create_dataset("knights_knaves", size=1, seed=42)[0]
    gold = entry["answer"]
    terms = entry["metadata"]["knight_knave_terms"]
    wrong = (
        gold.replace(terms["a_knight"], "\0")
        .replace(terms["a_knave"], terms["a_knight"])
        .replace("\0", terms["a_knave"])
    )
    assert wrong != gold
    return entry, gold, wrong


def _rotate_matrix_entry() -> tuple[dict, str]:
    """A fixed rotate_matrix entry: its gold answer is a grid of newline-separated rows, scored by exact match."""
    entry = reasoning_gym.create_dataset("rotate_matrix", size=1, seed=42)[0]
    gold = entry["answer"]
    assert "\n" in gold
    return entry, gold


def _entry_with_gold(name: str, predicate, max_seed: int = 400) -> tuple[dict, str]:
    """The first entry of dataset ``name`` (seeds 0..max_seed) whose gold answer satisfies ``predicate``."""
    for seed in range(max_seed):
        entry = reasoning_gym.create_dataset(name, size=1, seed=seed)[0]
        if predicate(entry["answer"]):
            return entry, entry["answer"]
    raise AssertionError(f"no {name} gold in {max_seed} seeds satisfies the predicate")


def _message(index: int, text: str) -> dict:
    return {
        "id": f"msg_{index}",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _tool_round_trip(index: int, status: str) -> list[dict]:
    """A DeepAgents ``write_todos`` call and its output, as nemo_fabric_agent emits them between messages."""
    return [
        {
            "id": f"fc_{index}",
            "type": "function_call",
            "call_id": f"call_{index}",
            "name": "write_todos",
            "arguments": f'{{"todos": [{{"content": "Analyze the puzzle", "status": "{status}"}}]}}',
            "status": "completed",
        },
        {
            "id": f"fco_{index}",
            "type": "function_call_output",
            "call_id": f"call_{index}",
            "output": f"Updated todo list to [{{'content': 'Analyze the puzzle', 'status': '{status}'}}]",
            "status": "completed",
        },
    ]


def _verify_request(entry: dict, output: list[dict]) -> ReasoningGymVerifyRequest:
    response = NeMoGymResponse(
        id="resp_fixed",
        created_at=0.0,
        model="fixed-text-control",
        object="response",
        output=output,
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    return ReasoningGymVerifyRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            input=[{"role": "user", "content": entry["question"]}]
        ),
        response=response,
        question=entry["question"],
        answer=entry["answer"],
        metadata=entry["metadata"],
    )


class TestAnswerExtraction:
    """Deterministic trajectories from NVBug 6900506: the answer the agent ended on must be the one scored."""

    @pytest.fixture
    def server(self) -> ReasoningGymResourcesServer:
        config = ReasoningGymResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
        return ReasoningGymResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "task, gold, answer, expected",
        [
            ("prime_factorization", "2 × 23 × 31 × 701", r"2 \times 23 \times 31 \times 701", 1.0),
            ("prime_factorization", "2 × 23 × 31 × 701", r"2 \times 23 \times 31 \times 703", 0.01),
            ("coin_flip", "4294965651/4294967296", r"\frac{4294965651}{4294967296}\approx 0.9999996169935912", 1.0),
            ("coin_flip", "1/2", r"\frac{1}{2}\approx 0.1", 0.0),
            ("coin_flip", "1/2", r"\frac{1}{0}", 0.0),
            ("coin_flip", "1/2", r"\frac{1}{2} or 0.1", 0.0),
            ("pool_matrix", "4.32 4.52\n3.96 4.04", r"\begin{matrix}4.32 & 4.52\\3.96 & 4.04\end{matrix}", 1.0),
            ("pool_matrix", "1 2\n3 4", r"\begin{array}{cc}1 & 2\\3 & 4\end{array}", 1.0),
            ("pool_matrix", "1 2\n3 4", r"\begin{matrix}1 & 2\\3 & 5\end{matrix}", 0.1),
            ("pool_matrix", "1 2\n3 4", r"\begin{matrix}1 & 2\end{matrix}", 0.0),
            ("pool_matrix", "1 2\n3 4", r"\begin{matrix}1 & 2\\3\end{matrix}", 0.0),
        ],
    )
    async def test_task_specific_answer_formats(self, server, task, gold, answer, expected):
        entry = {"question": "Return the answer in a box.", "answer": gold, "metadata": {"source_dataset": task}}
        result = await server.verify(_verify_request(entry, [_message(0, rf"\boxed{{{answer}}}")]))
        assert result.reward == expected

    @pytest.mark.parametrize("task", ["sentence_reordering", "rotate_matrix", "polynomial_expansion"])
    def test_other_task_grammars_are_unchanged(self, task):
        answer = r"\frac{1}{2} \times x"
        assert _normalize_task_answer(task, answer) == answer

    @staticmethod
    def _narration(gold: str, wrong: str) -> str:
        return f"{wrong}\n\nReasoning:\n- Suppose otherwise ... contradiction.\n\nSo only: {gold}\n\n"

    @pytest.mark.asyncio
    async def test_multi_message_trajectory_scores_the_final_message(self, server):
        # Case A: nemo_fabric_agent's item order for a DeepAgents run that plans with write_todos.
        entry, gold, wrong = _knights_knaves_entry()
        output = [
            _message(0, "\n\n"),
            *_tool_round_trip(1, "in_progress"),
            _message(2, self._narration(gold, wrong)),
            *_tool_round_trip(3, "completed"),
            _message(4, gold),
        ]
        result = await server.verify(_verify_request(entry, output))
        assert result.extracted_answer == gold
        assert result.reward == 1.0

    @pytest.mark.asyncio
    async def test_multipart_final_message_keeps_every_content_part(self, server):
        # One assistant message whose answer is split over two output_text parts: the parts are fragments of one
        # reply, so the whole message is scored, not its last part.
        entry, gold, wrong = _knights_knaves_entry()
        split = len(gold) // 2
        message = _message(0, gold[:split])
        message["content"].append({"type": "output_text", "text": gold[split:], "annotations": []})
        result = await server.verify(_verify_request(entry, [message]))
        assert result.extracted_answer == gold
        assert result.reward == 1.0

    @pytest.mark.asyncio
    @pytest.mark.xfail(
        strict=True,
        reason=(
            "A single untagged message with reasoning before the answer has no delimiter the verifier can use; "
            "the environment must ask for <answer> tags (environments/nemo_fabric_deepagents_reasoning_gym/config.yaml)."
        ),
    )
    async def test_single_message_reasoning_then_answer_line_is_not_recoverable(self, server):
        # Case B: Gym's shipped nemo_fabric_deepagents_reasoning_gym example_rollouts have this shape.
        entry, gold, wrong = _knights_knaves_entry()
        output = [_message(0, f"Suppose {wrong[:-1]}. Then the first statement is false: contradiction.\n\n{gold}")]
        result = await server.verify(_verify_request(entry, output))
        assert result.reward == 1.0

    @pytest.mark.asyncio
    async def test_multi_message_trajectory_with_tagged_final_answer(self, server):
        # Case C: the same trajectory with the tag instruction the sibling environments use.
        entry, gold, wrong = _knights_knaves_entry()
        output = [
            _message(0, "\n\n"),
            *_tool_round_trip(1, "in_progress"),
            _message(2, self._narration(gold, wrong)),
            *_tool_round_trip(3, "completed"),
            _message(4, f"<answer>{gold}</answer>"),
        ]
        result = await server.verify(_verify_request(entry, output))
        assert result.extracted_answer == gold
        assert result.reward == 1.0

    @pytest.mark.asyncio
    async def test_bare_gold_control(self, server):
        # Case D.
        entry, gold, _ = _knights_knaves_entry()
        result = await server.verify(_verify_request(entry, [_message(0, gold)]))
        assert result.extracted_answer == gold
        assert result.reward == 1.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "label, build",
        [
            ("answer_tags", lambda gold, wrong: [_message(0, f"<answer>{gold}</answer>")]),
            ("boxed_plain", lambda gold, wrong: [_message(0, f"\\boxed{{{gold}}}")]),
            ("boxed_latex_spaces", lambda gold, wrong: [_message(0, "\\boxed{" + gold.replace(" ", "\\ ") + "}")]),
            ("boxed_text_wrapper", lambda gold, wrong: [_message(0, f"$$\n\\boxed{{\\text{{{gold}}}}}\n$$")]),
            ("boxed_dollar_inside", lambda gold, wrong: [_message(0, f"\\boxed{{${gold}$}}")]),
            (
                "boxed_draft_then_final_same_message",
                lambda gold, wrong: [_message(0, f"Draft: \\boxed{{{wrong}}}. Final: \\boxed{{{gold}}}")],
            ),
            (
                "boxed_draft_message_then_final_message",
                lambda gold, wrong: [
                    _message(0, f"Draft: \\boxed{{{wrong}}}"),
                    _message(1, f"Final: \\boxed{{{gold}}}"),
                ],
            ),
        ],
    )
    async def test_boxed_answers_score_like_tagged_answers(self, server, label, build):
        # Hermes and 11 sibling environments tell the model it may answer in \boxed{...}.
        entry, gold, wrong = _knights_knaves_entry()
        result = await server.verify(_verify_request(entry, build(gold, wrong)))
        assert result.extracted_answer == gold, label
        assert result.reward == 1.0, label

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "label, build",
        [
            ("boxed_rows", lambda gold: f"\\boxed{{{gold}}}"),
            (
                "boxed_rows_indented_block",
                lambda gold: "\\boxed{\n" + "\n".join("    " + row for row in gold.splitlines()) + "\n}",
            ),
            ("boxed_rows_latex_spaces", lambda gold: "\\boxed{" + gold.replace(" ", "\\ ") + "}"),
            (
                "boxed_rows_indented_block_in_text_wrapper",
                lambda gold: "\\boxed{\\text{\n" + "\n".join("    " + row for row in gold.splitlines()) + "\n}}",
            ),
            (
                "boxed_rows_indented_block_in_dollars",
                lambda gold: "\\boxed{$\n" + "\n".join("    " + row for row in gold.splitlines()) + "\n$}",
            ),
            (
                "boxed_rows_each_in_text_wrapper",
                lambda gold: "\\boxed{\n" + "\n".join("    \\text{" + row + "}" for row in gold.splitlines()) + "\n}",
            ),
        ],
    )
    async def test_boxed_grid_answers_keep_their_rows(self, server, label, build):
        # rotate_matrix, binary_matrix and pool_matrix oracles are newline-separated rows scored by exact match, so
        # the box normalization may remove a common indent but never join rows. The indent is removed also when a
        # \text{} or $ wrapper sits around the block (the wrapper itself is at column 0) or on each row.
        entry, gold = _rotate_matrix_entry()
        result = await server.verify(_verify_request(entry, [_message(0, build(gold))]))
        assert result.extracted_answer == gold, label
        assert result.reward == 1.0, label

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "name, predicate",
        [
            ("futoshiki", lambda gold: "   " in gold),  # cells and ∧/∨ markers aligned with runs of spaces
            ("emoji_mystery", lambda gold: "  " in gold),  # a sentence with a double space
        ],
    )
    async def test_boxed_answers_keep_runs_of_spaces(self, server, name, predicate):
        # Runs of spaces inside a line are part of these oracles: a boxed gold must score like the tagged gold.
        entry, gold = _entry_with_gold(name, predicate)
        boxed = await server.verify(_verify_request(entry, [_message(0, f"\\boxed{{{gold}}}")]))
        tagged = await server.verify(_verify_request(entry, [_message(0, f"<answer>{gold}</answer>")]))
        assert tagged.reward == 1.0, name
        assert boxed.reward == tagged.reward, name

    def test_last_balanced_box_wins_and_latex_text_is_normalized(self, server):
        extract = server._extract_answer_from_response
        gold = "Zoey is a fool, and Riley is a sage."

        def response_of(*texts: str):
            return NeMoGymResponse(
                id="r",
                created_at=0.0,
                model="m",
                object="response",
                output=[_message(i, t) for i, t in enumerate(texts)],
                parallel_tool_calls=False,
                tool_choice="auto",
                tools=[],
            )

        assert extract(response_of("\\boxed{\\textbf{\\text{" + gold + "}}}")) == gold
        assert extract(response_of("\\boxed{x} then \\boxed{\\mathrm{" + gold + "}}")) == gold
        assert extract(response_of("\\boxed{unbalanced", gold)) == gold
        # \, is a space between words but a thousands separator between digits.
        assert extract(response_of("\\boxed{" + gold.replace(" ", "\\,") + "}")) == gold
        assert extract(response_of("\\boxed{1\\,000}")) == "1000"
        # Dedent and right-strip only: runs of spaces inside a line (codeio string outputs such as "L   L") and the
        # relative indent of later lines are part of the answer.
        assert extract(response_of("\\boxed{\n    L\n    L L\n    L   L\n}")) == "L\nL L\nL   L"
        assert extract(response_of("\\boxed{a  b}")) == "a  b"
        assert extract(response_of("\\boxed{\n    x\n      y\n}")) == "x\n  y"
        assert extract(response_of("first message", "", "   ")) == "first message"


# Tasks whose reasoning_gym 0.1.25 scorer runs the answer as Python: the first five pass it to sympy's parse_expr,
# which eval()s it with Python's builtins in scope, and the last four eval() it to read a Python list.
_CODE_RUNNING_SCORER_TASKS = [
    "countdown",
    "puzzle24",
    "simple_integration",
    "intermediate_integration",
    "polynomial_multiplication",
    "binary_matrix",
    "spiral_matrix",
    "string_insertion",
    "n_queens",
]
_PARSE_EXPR_SCORER_TASKS = _CODE_RUNNING_SCORER_TASKS[:5]
_EVAL_SCORER_TASKS = _CODE_RUNNING_SCORER_TASKS[5:]


def _payload(shape: str, code: str) -> str:
    """An answer that runs ``code`` when an unguarded scorer of the tasks it is tested on reads it."""
    return {
        # Gets past every check but the one on names Python binds: no underscore, string, dot or bracket.
        "builtin_name": "eval(" + "+".join(f"chr({ord(c)})" for c in code) + ")",
        # Gets past every check but the one on dots: Integer(n).p is a Python int whose bytes spell the code, and
        # x.match parses the string they make.
        "attribute": "x.match(" + "+".join(f"({ord(c)}).p.to_bytes().decode()" for c in code) + ")",
        # Gets past every check but the one on strings: an undefined function sympifies its string argument.
        "string_argument": f"f({code!r})",
        # parse_expr returns a quoted answer as a string, and the integration scorers differentiate it, which
        # sympifies the string, also inside a list.
        "quoted": repr(code),
        "in_list": f"[{code!r}]",
        "lambda": f"(lambda: {code})()",
        # Runs under an eval() without builtins too: __import__ is reached through a class every process loads.
        "no_builtins": "[c for c in ().__class__.__base__.__subclasses__() if c.__name__ == '_wrap_close'][0]"
        + code.replace("__import__", ".__init__.__globals__['__builtins__']['__import__']", 1),
    }[shape]


class TestScorersDoNotRunAnswers:
    @pytest.fixture
    def server(self) -> ReasoningGymResourcesServer:
        config = ReasoningGymResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
        return ReasoningGymResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("task_name", _CODE_RUNNING_SCORER_TASKS)
    @pytest.mark.parametrize(
        "spelling",
        [
            "plain",
            # Python reads identifiers in NFKC form, so full-width letters still name __import__.
            "full_width",
        ],
    )
    async def test_python_in_the_answer_does_not_run(self, server, task_name, spelling, tmp_path):
        sentinel = tmp_path / "answer_ran"
        importer = "__import__" if spelling == "plain" else "__ｉｍｐｏｒｔ__"
        payload = f"{importer}('pathlib').Path({str(sentinel)!r}).touch()"
        entry = reasoning_gym.create_dataset(task_name, size=1, seed=42)[0]

        result = await server.verify(_verify_request(entry, [_message(0, f"<answer>{payload}</answer>")]))

        assert not sentinel.exists(), f"the {task_name} scorer ran the answer"
        assert result.extracted_answer == payload
        # Scored like an answer the task cannot read.
        assert result.reward == reasoning_gym.get_score_answer_fn(task_name)(answer=None, entry=entry)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "task_name, shape",
        [
            *[
                (task, shape)
                for task in _PARSE_EXPR_SCORER_TASKS
                for shape in ("builtin_name", "attribute", "string_argument", "lambda")
            ],
            *[
                (task, shape)
                for task in ("simple_integration", "intermediate_integration")
                for shape in ("quoted", "in_list")
            ],
            *[(task, shape) for task in _EVAL_SCORER_TASKS for shape in ("builtin_name", "lambda", "no_builtins")],
        ],
    )
    async def test_other_payload_shapes_do_not_run(self, server, task_name, shape, tmp_path):
        # Each of these answers runs on the task's unguarded scorer.
        sentinel = tmp_path / "answer_ran"
        payload = _payload(shape, f"__import__('pathlib').Path({str(sentinel)!r}).touch()")
        entry = reasoning_gym.create_dataset(task_name, size=1, seed=42)[0]

        result = await server.verify(_verify_request(entry, [_message(0, f"<answer>{payload}</answer>")]))

        assert not sentinel.exists(), f"the {task_name} scorer ran the answer"
        assert result.reward == reasoning_gym.get_score_answer_fn(task_name)(answer=None, entry=entry)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "task_name, answer, no_answer_score",
        [
            # A lone carriage return before a non-ASCII character makes the tokenizer raise UnicodeDecodeError.
            ("countdown", "8\r÷2", 0.01),
            ("simple_integration", "1+\r√2", 0.0),
            # A lone surrogate makes it raise UnicodeEncodeError.
            ("polynomial_multiplication", "x+\ud800", 0.0),
        ],
    )
    async def test_answer_the_tokenizer_cannot_read_scores_as_no_answer(
        self, server, task_name, answer, no_answer_score
    ):
        entry = reasoning_gym.create_dataset(task_name, size=1, seed=42)[0]
        result = await server.verify(_verify_request(entry, [_message(0, f"<answer>{answer}</answer>")]))
        assert result.reward == no_answer_score

    def test_answer_the_tokenizer_cannot_read_is_scored_over_http(self, server):
        # An exception from the guard made /verify answer HTTP 500, which stops a rollout collection.
        entry = reasoning_gym.create_dataset("countdown", size=1, seed=42)[0]
        request = _verify_request(entry, [_message(0, "<answer>8\r÷2</answer>")])
        client = TestClient(server.setup_webserver(), raise_server_exceptions=False)
        response = client.post("/verify", json=request.model_dump(mode="json"))
        assert response.status_code == 200, response.text
        assert response.json()["reward"] == 0.01

    @pytest.mark.asyncio
    @pytest.mark.parametrize("task_name", _CODE_RUNNING_SCORER_TASKS)
    async def test_gold_answers_keep_full_marks(self, server, task_name):
        for seed in range(5):
            entry = reasoning_gym.create_dataset(task_name, size=1, seed=seed)[0]
            result = await server.verify(_verify_request(entry, [_message(0, f"<answer>{entry['answer']}</answer>")]))
            assert result.reward == 1.0, (task_name, seed, entry["answer"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rewrite",
        [
            # Other spellings of a correct antiderivative: Euler's number as E, and other names for the constant,
            # which parse_expr reads as new symbols.
            lambda gold: gold.replace("exp(x)", "E**x"),
            lambda gold: gold.replace("+ C", "+ K"),
            lambda gold: f"({gold.replace(' + C', '')}) + c_1",
        ],
    )
    async def test_rewritten_antiderivatives_keep_full_marks(self, server, rewrite):
        entry = reasoning_gym.create_dataset("intermediate_integration", size=1, seed=0)[0]
        answer = rewrite(entry["answer"])
        assert answer != entry["answer"]
        result = await server.verify(_verify_request(entry, [_message(0, f"<answer>{answer}</answer>")]))
        assert result.reward == 1.0, answer

    @pytest.mark.asyncio
    @pytest.mark.parametrize("task_name", ["simple_integration", "intermediate_integration"])
    async def test_unevaluated_integral_does_not_score(self, server, task_name):
        # sympy differentiates Integral(f, x) back to f, so copying the integrand into it scored 1.0 on every task.
        entry = reasoning_gym.create_dataset(task_name, size=1, seed=0)[0]
        answer = f"Integral({entry['metadata']['integrand']}, {entry['metadata']['variable']}) + C"
        result = await server.verify(_verify_request(entry, [_message(0, f"<answer>{answer}</answer>")]))
        assert result.reward == 0.0, answer

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "task_name, as_python_literal, partial_credit",
        [
            ("binary_matrix", lambda gold: str([[int(v) for v in row.split()] for row in gold.splitlines()]), 0.1),
            ("spiral_matrix", lambda gold: str([int(v) for v in gold.split()]), 0.1),
            ("string_insertion", lambda gold: str(list(gold)), 0.1),
            ("n_queens", lambda gold: str([row.split() for row in gold.splitlines()]), 0.5),
        ],
    )
    async def test_python_literal_answers_keep_partial_credit(
        self, server, task_name, as_python_literal, partial_credit
    ):
        # These scorers read a Python list for partial credit; a literal must still be read.
        entry = reasoning_gym.create_dataset(task_name, size=1, seed=42)[0]
        answer = as_python_literal(entry["answer"])
        result = await server.verify(_verify_request(entry, [_message(0, f"<answer>{answer}</answer>")]))
        assert result.reward == partial_credit, answer


class TestArithmeticGuard:
    @pytest.mark.parametrize(
        "answer",
        [
            # Each answer breaks one rule only, so it passes the guard if that rule goes.
            "eval(1)",  # a name Python binds
            "Integral(x)",  # a name sympy binds that no task allows
            "1 if x else 2",  # keywords
            "ｅｖａｌ(1)",  # Python reads names in NFKC form, so this is eval
            "_x",  # a name that starts with an underscore
            "x.p",  # attribute access
            "a[0]",  # brackets
            "f(1, 2)",  # a comma
            "7 % 3",  # an operator that is not + - * / ** ^ ( )
            "f('1')",  # a string
            "'unterminated",  # an answer the tokenizer rejects
        ],
    )
    def test_refuses(self, answer):
        for task_name, allowed_names in _PARSE_EXPR_ALLOWED_NAMES.items():
            assert not _is_arithmetic(answer, allowed_names), task_name

    @pytest.mark.parametrize(
        "task_name, answer",
        [
            ("countdown", "(25 - 5) * 4 / 2 + 7"),
            ("polynomial_multiplication", "-3*x**2 + 2*x*y^2 - 1/2"),
            ("intermediate_integration", "-cos(x)**2/2 + E**x + log(Abs(x)) + K"),
        ],
    )
    def test_accepts_arithmetic(self, task_name, answer):
        assert _is_arithmetic(answer, _PARSE_EXPR_ALLOWED_NAMES[task_name])

    def test_stops_at_the_first_refused_token(self, monkeypatch):
        # The guard runs in the server's event loop: a long answer that starts with a refused name is not read to its
        # end.
        read = []
        generate_tokens = tokenize.generate_tokens

        def counting(readline):
            for token in generate_tokens(readline):
                read.append(token)
                yield token

        monkeypatch.setattr(tokenize, "generate_tokens", counting)
        assert not _is_arithmetic("eval" + "+1" * 1000, frozenset())
        assert len(read) == 1

    @pytest.mark.parametrize("task_name", _PARSE_EXPR_SCORER_TASKS)
    def test_only_integration_tasks_accept_sympy_functions(self, task_name):
        # An antiderivative needs sin, exp, E and the like; an arithmetic or polynomial answer needs none.
        accepted = _is_arithmetic("sqrt(x) + exp(1)", _PARSE_EXPR_ALLOWED_NAMES[task_name])
        assert accepted == task_name.endswith("_integration")


# About 11 s of big-integer arithmetic on one server core. Scored to the end, it gets 0.05 from countdown (a number,
# but not made from the task's numbers); countdown's no-answer score is 0.01.
_SLOW_COUNTDOWN_ANSWER = "9**(9**7*3)*0 + 1"
# 2**(10**10) alone takes 1.25 GB.
_LARGE_COUNTDOWN_ANSWER = "2**(10**10)*0 + 1"
# A countdown answer that scores 0.05 when scored to the end: not the reference answer.
_WRONG_COUNTDOWN_ANSWER = "1+1"


def _kill_this_process() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def _outlast_the_timeout() -> None:
    time.sleep(30)


def _burn_cpu() -> None:
    while True:
        pass


def _die_on_the_answer(answer: str, entry: dict) -> None:
    """Kill the child that scores the model's answer, but not the one that scores the reference answer."""
    if answer != entry["answer"]:
        _kill_this_process()


class TestScoringInProcess:
    @pytest.mark.parametrize("task_name", ["countdown", "puzzle24", "polynomial_multiplication"])
    def test_gold_answers_are_scored_in_process(self, task_name):
        for entry in reasoning_gym.create_dataset(task_name, size=20, seed=42):
            assert _scores_in_process(task_name, entry["answer"], entry), entry["answer"]

    @pytest.mark.parametrize(
        "task_name, answer",
        [
            ("countdown", "9" * 120 + " * " + "9" * 120 + " / (1 - 2)"),
            ("countdown", "+".join(["1"] * 128)),  # 255 characters
            ("polynomial_multiplication", "x**64 * y ** 64 - 3*x^2 + 1"),
        ],
    )
    def test_bounded_answers_are_scored_in_process(self, task_name, answer):
        assert _scores_in_process(task_name, answer, {"answer": "x"})

    @pytest.mark.parametrize(
        "task_name, answer",
        [
            ("countdown", "9**9**9"),
            ("countdown", "2**(10**10)"),
            ("puzzle24", "2**3 * 3"),
            ("countdown", "x + 1"),
            ("countdown", "1e99999999"),  # sympy expands it exactly: minutes
            ("countdown", "2.5 * 4"),
            ("countdown", "+".join(["1"] * 129)),  # 257 characters
            ("polynomial_multiplication", "x**65"),
            ("polynomial_multiplication", "x**64**2"),
            ("polynomial_multiplication", "(x + 1)**64"),
            ("polynomial_multiplication", "2**64 * x"),
            ("polynomial_multiplication", "xy**2"),
            ("polynomial_multiplication", "x**64.0"),
            ("countdown", "'24' + ''"),  # a string, which the guard refuses before this check
            ("simple_integration", "x**2/2 + C"),
            ("intermediate_integration", "x + C"),
        ],
    )
    def test_answers_without_a_cost_bound_go_to_a_child(self, task_name, answer):
        assert not _scores_in_process(task_name, answer, {"answer": "x"})

    @pytest.mark.parametrize(
        "reference",
        [
            " + ".join(f"{k}*x**{k}" for k in range(1, 40)),  # a harder dataset config makes it kilobytes long
            "__import__('os').getpid()*0 + x",
            "9**(9**7*2)*0 + x",
            "x**2 + 'unterminated",  # the tokenizer cannot read it
            "O(1/(x-1)/(y-1)/(z-1)/(w-1)/(v-1)/(u-1)/(t-1)/(s-1)/(r-1)/(q-1))",  # sympy's O: 3 s to parse
            # A fullwidth O: parse_expr reads it as a new function, but the rule compares names in NFKC form, as the
            # guard does.
            "\uff2f(x*y)",
        ],
        ids=["long", "code", "costly", "unreadable", "bound_name", "bound_name_in_another_form"],
    )
    def test_polynomial_answer_goes_to_a_child_unless_its_reference_fits_the_rule(self, reference):
        # The polynomial scorer parses the reference answer too, on the same event loop, without the guard: it must fit
        # the answer's rule. The answer itself would qualify.
        assert _scores_in_process("polynomial_multiplication", "x", {"answer": "x**2 + 1"})
        assert not _scores_in_process("polynomial_multiplication", "x", {"answer": reference})

    def test_every_one_letter_name_parse_expr_binds_goes_to_a_child(self):
        # The rule refuses what `from sympy import *` binds, as parse_expr's namespace does; this asks parse_expr
        # itself. The README lists these letters.
        bound = {letter for letter in string.ascii_letters if sympy.parse_expr(letter) != sympy.Symbol(letter)}
        assert bound == {"E", "I", "N", "O", "Q", "S"}
        for letter in bound:
            assert not _scores_in_process("polynomial_multiplication", "x", {"answer": f"{letter}*x"}), letter

    @pytest.mark.asyncio
    async def test_answer_scored_in_process_starts_no_child(self, monkeypatch, server):
        def no_child(process):
            raise AssertionError("started a scorer child")

        monkeypatch.setattr(multiprocessing.process.BaseProcess, "start", no_child)
        entry = reasoning_gym.create_dataset("countdown", size=1, seed=42)[0]
        request = _verify_request(entry, [_message(0, f"<answer>{entry['answer']}</answer>")])
        assert (await asyncio.wait_for(server.verify(request), 60)).reward == 1.0

    @pytest.fixture
    def server(self) -> ReasoningGymResourcesServer:
        config = ReasoningGymResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
        return ReasoningGymResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


class TestScorerChild:
    @pytest.fixture(autouse=True)
    def _every_guarded_answer_in_a_child(self, monkeypatch):
        # These tests are about the child, and some make the scorer kill its process: no answer is scored in process.
        monkeypatch.setattr("resources_servers.reasoning_gym.app._scores_in_process", lambda *_: False)

    @staticmethod
    def _server(**limits) -> ReasoningGymResourcesServer:
        config = ReasoningGymResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="", **limits)
        return ReasoningGymResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    @staticmethod
    def _request(task_name: str, answer: str | None = None, seed: int = 42) -> ReasoningGymVerifyRequest:
        """A request for the task's entry at ``seed``, answered with ``answer`` or else the gold answer."""
        entry = reasoning_gym.create_dataset(task_name, size=1, seed=seed)[0]
        return _verify_request(entry, [_message(0, f"<answer>{answer or entry['answer']}</answer>")])

    @staticmethod
    def _scorers_first(monkeypatch, act: Callable[[str, dict], Any]) -> None:
        """Make each scorer call ``act(answer, entry)`` before it scores an answer, in the child; a non-None result is
        the score. The reference answer, which a child scores after an answer's child gave no score, is
        ``entry["answer"]``.
        """
        get_score_answer_fn = reasoning_gym.get_score_answer_fn

        def patched(task_name):
            score_fn = get_score_answer_fn(task_name)

            def score(answer, entry):
                result = act(answer, entry) if answer is not None else None
                return score_fn(answer=answer, entry=entry) if result is None else result

            return score

        monkeypatch.setattr(reasoning_gym, "get_score_answer_fn", patched)

    @staticmethod
    def _record_operations(monkeypatch) -> list[tuple[str, str, Optional[str]]]:
        """Record each scorer child's resources operation as (operation, executor, outcome); outcome None means ok."""
        operations = []

        @contextlib.asynccontextmanager
        async def recorded(limit, *, operation, executor):
            async with resources_operation(limit, operation=operation, executor=executor) as op:
                try:
                    yield op
                finally:
                    operations.append((operation, executor, op.outcome))

        monkeypatch.setattr("resources_servers.reasoning_gym.app.resources_operation", recorded)
        return operations

    @staticmethod
    def _let_the_cpu_limit_decide(monkeypatch) -> None:
        """Raise the wall-clock backstop to 30 times the timeout, so that a child burning CPU always reaches its CPU
        limit first. With the usual five, at a 1 s timeout, one that gets under 40% of a core reaches the backstop."""
        monkeypatch.setattr("resources_servers.reasoning_gym.app._WALL_BACKSTOP_FACTOR", 30)

    @pytest.mark.parametrize("timeout", [float("inf"), float("nan"), 0.0])
    def test_scorer_timeout_must_be_finite_and_positive(self, timeout):
        # An infinite timeout used to pass, and then every guarded answer failed with HTTP 500.
        with pytest.raises(ValidationError, match="scorer_timeout_seconds"):
            self._server(scorer_timeout_seconds=timeout)

    @pytest.mark.asyncio
    async def test_slow_answer_scores_as_no_answer_at_its_cpu_limit(self, monkeypatch, caplog):
        # The answer needs about 11 s of CPU; its child stops at its CPU limit, 2 s at a 1 s timeout, and not before.
        self._let_the_cpu_limit_decide(monkeypatch)
        operations = self._record_operations(monkeypatch)
        child_seconds = []
        score_in_capped_child = ReasoningGymResourcesServer._score_in_capped_child

        async def timed(self, *args, **kwargs):
            start = time.monotonic()
            try:
                return await score_in_capped_child(self, *args, **kwargs)
            finally:
                child_seconds.append(time.monotonic() - start)

        monkeypatch.setattr(ReasoningGymResourcesServer, "_score_in_capped_child", timed)
        server = self._server(scorer_timeout_seconds=1.0)
        with caplog.at_level(logging.DEBUG, logger="resources_servers.reasoning_gym.app"):
            result = await asyncio.wait_for(server.verify(self._request("countdown", _SLOW_COUNTDOWN_ANSWER)), 60)
        assert result.reward == 0.01
        assert not result.mask_sample
        (record,) = [record for record in caplog.records if "reference answer scores in full" in record.getMessage()]
        assert record.getMessage().startswith("A countdown answer's scorer child reached its CPU time limit,")
        assert child_seconds[0] >= 1.9  # its CPU time cannot exceed its wall time
        # Its child, then the reference answer's.
        assert operations == [("verify", "subprocess", "timeout"), ("verify", "subprocess", None)]

    @pytest.mark.asyncio
    async def test_slow_answer_does_not_hold_up_other_requests(self):
        server = self._server(scorer_timeout_seconds=3.0)
        slow = asyncio.create_task(server.verify(self._request("countdown", _SLOW_COUNTDOWN_ANSWER)))
        await asyncio.sleep(0.2)

        start = time.monotonic()
        others = await asyncio.wait_for(
            asyncio.gather(server.verify(self._request("countdown")), server.verify(self._request("knights_knaves"))),
            60,
        )

        assert time.monotonic() - start < 2
        assert not slow.done()
        assert [result.reward for result in others] == [1.0, 1.0]
        assert (await asyncio.wait_for(slow, 60)).reward == 0.01

    @pytest.mark.asyncio
    async def test_answers_wait_for_a_free_child(self):
        server = self._server(scorer_timeout_seconds=2.0, scorer_max_concurrency=1)
        slow = asyncio.create_task(server.verify(self._request("countdown", _SLOW_COUNTDOWN_ANSWER)))
        await asyncio.sleep(0.2)

        start = time.monotonic()
        result = await asyncio.wait_for(server.verify(self._request("countdown")), 60)

        # The gold answer's child started only once the slow answer's child was gone.
        assert time.monotonic() - start > 1
        assert result.reward == 1.0
        assert (await asyncio.wait_for(slow, 60)).reward == 0.01

    @pytest.mark.asyncio
    async def test_slot_is_freed_only_once_the_child_is_gone(self):
        # A request cancelled again while it waits for its killed child to exit keeps its slot until the child is
        # gone; otherwise more children than the limit could run at once.
        server = self._server(scorer_timeout_seconds=30.0)
        verify = asyncio.create_task(server.verify(self._request("countdown", _SLOW_COUNTDOWN_ANSWER)))
        await asyncio.sleep(0.5)
        (child,) = multiprocessing.active_children()
        pid = child.pid
        verify.cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        verify.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(verify, 60)
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)  # already reaped
        assert server._scorer_slots.active == 0

    @pytest.mark.asyncio
    async def test_slot_is_held_until_the_child_is_reaped(self, monkeypatch):
        # Freed while a dead child is still exiting, the slot would let more children than the limit exist at once.
        server = self._server()
        held = []

        async def record_held_slots(process):
            held.append(server._scorer_slots.active)
            return await _wait_until_gone(process)

        monkeypatch.setattr("resources_servers.reasoning_gym.app._wait_until_gone", record_held_slots)
        self._scorers_first(monkeypatch, _die_on_the_answer)
        await asyncio.wait_for(server.verify(self._request("countdown", _WRONG_COUNTDOWN_ANSWER)), 60)
        assert held == [1, 1]  # the answer's child, then the reference answer's

    @pytest.mark.asyncio
    async def test_waiting_for_a_child_outlasts_a_cancellation_without_blocking(self):
        # The wait for a killed child ends only once the child has exited, raises the cancellation then, and keeps
        # the event loop running meanwhile.
        process = multiprocessing.get_context("fork").Process(target=time.sleep, args=(0.5,), daemon=True)
        process.start()
        wait = asyncio.create_task(_wait_until_gone(process))
        await asyncio.sleep(0.1)
        wait.cancel()
        ticks = 0
        while not wait.done():
            ticks += 1
            await asyncio.sleep(0.01)
        with pytest.raises(asyncio.CancelledError):
            await wait
        assert ticks > 10
        with pytest.raises(ValueError, match="closed"):
            _ = process.exitcode  # reaped and closed

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts descriptors in /proc")
    @pytest.mark.asyncio
    @pytest.mark.parametrize("answer", [None, _SLOW_COUNTDOWN_ANSWER], ids=["scored", "timed_out"])
    async def test_no_child_or_descriptor_is_left_behind(self, monkeypatch, answer):
        # A connection collected unclosed would close its descriptor whenever the collector ran: kept open, it shows.
        monkeypatch.setattr(Connection, "__del__", lambda self: None)
        server = self._server(scorer_timeout_seconds=1.0)
        descriptors = len(os.listdir("/proc/self/fd"))
        await asyncio.wait_for(server.verify(self._request("countdown", answer)), 60)
        with pytest.raises(ChildProcessError):
            os.waitpid(-1, os.WNOHANG)  # no child left, running or exited
        assert len(os.listdir("/proc/self/fd")) == descriptors

    @pytest.mark.asyncio
    async def test_memory_cap_counts_from_what_the_child_inherits_and_spares_the_server(self, monkeypatch):
        # Under a 32 MB cap the child can still map 16 MB more than it inherited; the patched scorer scores 1 if it
        # can. A new private mapping always counts against the cap, unlike an allocation the inherited heap may hold
        # or a shared mapping. The server's own limit stays as it was.
        before = resource.getrlimit(resource.RLIMIT_DATA)
        self._scorers_first(monkeypatch, lambda *_: float(len(mmap.mmap(-1, 16 << 20, flags=mmap.MAP_PRIVATE)) > 0))
        result = await asyncio.wait_for(self._server(scorer_memory_limit_mb=32).verify(self._request("countdown")), 60)
        assert result.reward == 1.0
        assert resource.getrlimit(resource.RLIMIT_DATA) == before

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the memory cap is set on Linux only")
    @pytest.mark.asyncio
    async def test_child_with_a_full_heap_can_still_grow_its_stack(self, monkeypatch):
        # The cap counts the heap, not the stack. The patched scorer fills the heap to the cap, then recurses through C
        # (sorted with a key calls back into Python), which grows the stack: under a cap on the whole address space the
        # child died with SIGSEGV here. Now it lives, whether the recursion finishes or runs out of memory, so it
        # sends a score.
        def fill_heap_then_recurse(*_):
            held = []
            with contextlib.suppress(MemoryError):
                while True:
                    held.append(bytearray(64 * 1024))
            del held[:1]

            def deep(n):
                return 0 if n == 0 else sorted([n], key=lambda v: deep(v - 1))[0]

            return float(deep(200) == 0)

        self._scorers_first(monkeypatch, fill_heap_then_recurse)
        result = await asyncio.wait_for(self._server(scorer_memory_limit_mb=32).verify(self._request("countdown")), 60)
        assert not result.mask_sample

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the memory cap is set on Linux only")
    @pytest.mark.asyncio
    async def test_child_that_filled_the_memory_cap_still_sends_its_score(self, monkeypatch):
        # sympy's caches keep what a scorer built, so a heap filled to the cap stays full after the scorer is done; the
        # score must still reach the server, without a death and a re-check. The patched scorer fills the heap at every
        # allocation size, keeps it, and scores 0.5.
        held = []

        def fill_the_heap_and_keep_it(answer, entry):
            if answer == entry["answer"]:
                return None
            for size in (1 << 16, 1 << 12, 1 << 8, 1 << 4):
                with contextlib.suppress(MemoryError):
                    while True:
                        held.append(bytearray(size))
            return 0.5

        self._scorers_first(monkeypatch, fill_the_heap_and_keep_it)
        operations = self._record_operations(monkeypatch)
        server = self._server(scorer_memory_limit_mb=32)
        result = await asyncio.wait_for(server.verify(self._request("countdown", _WRONG_COUNTDOWN_ANSWER)), 60)
        assert result.reward == 0.5
        assert operations == [("verify", "subprocess", None)]

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the memory cap is set on Linux only")
    @pytest.mark.asyncio
    async def test_answer_that_needs_too_much_memory_scores_as_no_answer(self):
        # Without the cap the child computes until its CPU limit, 21 s.
        server = self._server(scorer_memory_limit_mb=32, scorer_timeout_seconds=20.0)
        start = time.monotonic()
        result = await asyncio.wait_for(server.verify(self._request("countdown", _LARGE_COUNTDOWN_ANSWER)), 60)
        assert result.reward == 0.01
        assert time.monotonic() - start < 10

    @pytest.mark.asyncio
    async def test_scorer_error_in_the_child_scores_zero(self, monkeypatch):
        # A scorer error scores 0, as it did in the server process, not countdown's no-answer score of 0.01.
        def fail(*_):
            raise ValueError("scorer failed")

        self._scorers_first(monkeypatch, fail)
        result = await asyncio.wait_for(self._server().verify(self._request("countdown")), 60)
        assert result.reward == 0.0
        assert not result.mask_sample

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "die, cause",
        [
            (lambda *_: os.kill(os.getpid(), signal.SIGKILL), "killed by SIGKILL"),  # as the OOM killer does
            (lambda *_: os._exit(3), "exited with code 3"),
            (lambda *_: sys.exit(4), "exited with code 4"),  # an exception past the scorer's own handling
            pytest.param(
                lambda *_: os.kill(os.getpid(), signal.SIGRTMIN + 1),
                f"killed by signal {int(getattr(signal, 'SIGRTMIN', 0)) + 1}",
                marks=pytest.mark.skipif(not hasattr(signal, "SIGRTMIN"), reason="Linux real-time signals"),
            ),
        ],
        ids=["killed", "exited", "raised_system_exit", "killed_by_an_unnamed_signal"],
    )
    async def test_scorer_that_dies_on_the_reference_too_masks_the_sample(self, monkeypatch, die, cause):
        # Every child dies, also the one that scores the reference answer: the server failed, not the model, so the
        # sample is left out, at once rather than at the timeout.
        self._scorers_first(monkeypatch, die)
        start = time.monotonic()
        result = await asyncio.wait_for(
            self._server(scorer_timeout_seconds=30.0).verify(self._request("countdown")), 60
        )
        assert time.monotonic() - start < 10
        assert result.mask_sample
        assert result.failure_kind == VERIFIER_ERROR
        assert result.failure_reason.count(cause) == 2  # the answer's child, then the reference answer's
        assert result.reward == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "signal_number, level, outcome",
        [(signal.SIGKILL, logging.WARNING, "crashed"), (signal.SIGXCPU, logging.DEBUG, "timeout")],
        ids=["killed", "cpu_limit"],
    )
    async def test_answer_whose_child_gives_no_score_scores_as_no_answer(
        self, monkeypatch, caplog, signal_number, level, outcome
    ):
        # A fresh child scores the reference answer in full, so the answer caused it: it gets the no-answer score and
        # is not left out of scores. A death is logged as a warning, the CPU limit, which ends slow answers, at debug
        # level. Each child is one verify operation in the metrics.
        def end_on_the_answer(answer, entry):
            if answer != entry["answer"]:
                os.kill(os.getpid(), signal_number)

        operations = self._record_operations(monkeypatch)
        self._scorers_first(monkeypatch, end_on_the_answer)
        with caplog.at_level(logging.DEBUG, logger="resources_servers.reasoning_gym.app"):
            result = await asyncio.wait_for(
                self._server().verify(self._request("countdown", _WRONG_COUNTDOWN_ANSWER)), 60
            )
        assert not result.mask_sample
        assert result.reward == 0.01
        (record,) = [record for record in caplog.records if "reference answer scores in full" in record.getMessage()]
        assert record.levelno == level
        assert operations == [("verify", "subprocess", outcome), ("verify", "subprocess", None)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "update, on_the_reference, reason",
        [
            ({"answer": None}, None, "there is no reference answer"),
            ({}, lambda: 0.5, "the reference answer scores 0.5"),
            ({}, lambda: os._exit(3), "the reference answer's scorer child exited with code 3"),
            ({}, _outlast_the_timeout, "the reference answer's scorer child reached the wall-clock backstop"),
            ({}, _burn_cpu, "the reference answer's scorer child reached its CPU time limit"),
        ],
        ids=[
            "no_reference",
            "reference_scores_less",
            "reference_dies",
            "reference_stuck",
            "reference_uses_too_much_cpu",
        ],
    )
    async def test_answer_that_kills_its_child_is_masked_unless_the_reference_scores_in_full(
        self, monkeypatch, update, on_the_reference, reason
    ):
        # Without a reference answer that scores in full the same way, the death says nothing about the answer.
        def act(answer, entry):
            if answer != entry["answer"]:
                _kill_this_process()
            return on_the_reference() if on_the_reference else None

        if on_the_reference is _burn_cpu:
            self._let_the_cpu_limit_decide(monkeypatch)

        self._scorers_first(monkeypatch, act)
        request = self._request("countdown", _WRONG_COUNTDOWN_ANSWER).model_copy(update=update)
        result = await asyncio.wait_for(self._server(scorer_timeout_seconds=1.0).verify(request), 60)
        assert result.mask_sample
        assert result.failure_kind == VERIFIER_ERROR
        assert result.failure_reason == f"the answer's scorer child was killed by SIGKILL (exit code -9), and {reason}"
        assert result.reward == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("end_the_answer", [_kill_this_process, _outlast_the_timeout], ids=["killed", "too_slow"])
    async def test_reference_that_the_guard_would_refuse_is_still_checked(self, monkeypatch, end_the_answer):
        # reasoning_gym writes unevaluated Integral(...) references for some intermediate_integration rows (this one:
        # 3*Integral(x**3*cos(3*x), x) + C). The guard refuses such an answer, but the reference is dataset data and
        # scores in full, so an answer that gives no score gets the no-answer score instead of masking the row.
        def end_the_answer_only(answer, entry):
            if answer != entry["answer"]:
                end_the_answer()

        self._scorers_first(monkeypatch, end_the_answer_only)
        request = self._request("intermediate_integration", "x", seed=5)
        assert "Integral(" in request.answer
        result = await asyncio.wait_for(self._server(scorer_timeout_seconds=1.0).verify(request), 60)
        assert not result.mask_sample
        assert result.reward == 0.0

    @pytest.mark.asyncio
    async def test_answer_is_judged_by_its_cpu_time(self, monkeypatch):
        # On a busy host a correct answer's child can take longer than the timeout on the wall clock while using little
        # CPU. Judged by the wall clock, it would get the no-answer score once its reference, judged by CPU time,
        # passed. Here every child takes 1.5 s against a 1 s timeout, sleeping as a child waiting for a core does, and
        # a correct answer written differently from the reference still scores in full, in its own child.
        reference = reasoning_gym.create_dataset("polynomial_multiplication", size=1, seed=42)[0]["answer"]
        operations = self._record_operations(monkeypatch)
        self._scorers_first(monkeypatch, lambda *_: time.sleep(1.5))
        server = self._server(scorer_timeout_seconds=1.0)
        request = self._request("polynomial_multiplication", f"{reference} + 0")
        result = await asyncio.wait_for(server.verify(request), 60)
        assert result.reward == 1.0
        assert not result.mask_sample
        assert operations == [("verify", "subprocess", None)]

    @pytest.mark.asyncio
    async def test_correct_answer_whose_child_reaches_the_backstop_scores_as_no_answer_with_a_warning(
        self, monkeypatch, caplog
    ):
        # A child reaches the wall-clock backstop only if it gets too little CPU or is stuck, so a correct answer can
        # lose its score to a busy host. It still gets the no-answer score once its reference passes, since masking it
        # would let answers that load the host leave samples out, and it is logged as a warning, unlike the CPU limit.
        # Here the answer's child sleeps past the backstop, using no CPU.
        reference = reasoning_gym.create_dataset("polynomial_multiplication", size=1, seed=42)[0]["answer"]
        operations = self._record_operations(monkeypatch)
        self._scorers_first(
            monkeypatch, lambda answer, entry: None if answer == entry["answer"] else _outlast_the_timeout()
        )
        request = self._request("polynomial_multiplication", f"{reference} + 0")
        with caplog.at_level(logging.DEBUG, logger="resources_servers.reasoning_gym.app"):
            result = await asyncio.wait_for(self._server(scorer_timeout_seconds=1.0).verify(request), 60)
        assert result.reward == 0.0
        assert not result.mask_sample
        (record,) = [record for record in caplog.records if "reference answer scores in full" in record.getMessage()]
        assert record.levelno == logging.WARNING
        assert record.getMessage() == (
            "A polynomial_multiplication answer's scorer child reached the wall-clock backstop, and the reference "
            "answer scores in full: the answer scores 0.0"
        )
        # Its child, then the reference answer's.
        assert operations == [("verify", "subprocess", "timeout"), ("verify", "subprocess", None)]

    @pytest.mark.asyncio
    async def test_reference_is_judged_by_its_cpu_time(self, monkeypatch):
        # Slow answers' children can load the server so that the reference takes longer than the timeout on the wall
        # clock; its CPU limit judges it instead. Here it takes 1.5 s against a 1 s timeout and still scores in full.
        def act(answer, entry):
            if answer != entry["answer"]:
                _kill_this_process()
            time.sleep(1.5)

        self._scorers_first(monkeypatch, act)
        server = self._server(scorer_timeout_seconds=1.0)
        result = await asyncio.wait_for(server.verify(self._request("countdown", _WRONG_COUNTDOWN_ANSWER)), 60)
        assert not result.mask_sample
        assert result.reward == 0.01

    @pytest.mark.asyncio
    async def test_answer_and_reference_that_both_run_out_of_time_mask_the_sample(self, monkeypatch, caplog):
        # The server is too slow to score even the reference answer, so the answer's timeout says nothing about it.
        self._scorers_first(monkeypatch, lambda *_: _outlast_the_timeout())
        with caplog.at_level(logging.WARNING, logger="resources_servers.reasoning_gym.app"):
            result = await asyncio.wait_for(
                self._server(scorer_timeout_seconds=1.0).verify(self._request("countdown", _WRONG_COUNTDOWN_ANSWER)),
                60,
            )
        assert result.mask_sample
        assert result.failure_reason == (
            "the answer's scorer child reached the wall-clock backstop, and the reference answer's scorer child "
            "reached the wall-clock backstop"
        )
        assert f"Masking a countdown sample: {result.failure_reason}" in caplog.messages

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fail", [_kill_this_process, _outlast_the_timeout], ids=["killed", "ran_out_of_time"])
    async def test_reference_answer_keeps_its_score_when_its_first_child_gives_none(self, monkeypatch, tmp_path, fail):
        # The answer is the reference answer. Its child gives no score once, then the reference's child scores it in
        # full: the answer gets that score, not the no-answer score.
        first_call = tmp_path / "first_call"

        def fail_once(answer, entry):
            if not first_call.exists():
                first_call.touch()
                fail()

        self._scorers_first(monkeypatch, fail_once)
        result = await asyncio.wait_for(
            self._server(scorer_timeout_seconds=1.0).verify(self._request("countdown")), 60
        )
        assert not result.mask_sample
        assert result.reward == 1.0

    @pytest.mark.asyncio
    async def test_reference_check_never_holds_a_second_slot(self, monkeypatch):
        # Holding the answer's slot while waiting for another, answers without a score could take every slot and wait
        # for each other forever. One slot is enough.
        self._scorers_first(monkeypatch, _die_on_the_answer)
        server = self._server(scorer_max_concurrency=1)
        result = await asyncio.wait_for(server.verify(self._request("countdown", _WRONG_COUNTDOWN_ANSWER)), 20)
        assert result.reward == 0.01
        assert server._scorer_slots.active == 0

    @pytest.mark.asyncio
    async def test_reference_is_checked_in_a_child_even_when_it_could_be_scored_here(self, monkeypatch):
        # The check asks whether a child can score at all, so the reference always goes to a child, even one the
        # in-server path would take. Here no child can score: the sample is masked, not scored as no answer. 2**3 needs
        # a child; the countdown reference does not.
        monkeypatch.setattr("resources_servers.reasoning_gym.app._scores_in_process", _scores_in_process)
        server_pid = os.getpid()
        self._scorers_first(monkeypatch, lambda *_: _kill_this_process() if os.getpid() != server_pid else None)
        result = await asyncio.wait_for(self._server().verify(self._request("countdown", "2**3")), 60)
        assert result.mask_sample
        assert result.failure_reason == (
            "the answer's scorer child was killed by SIGKILL (exit code -9), and the reference answer's scorer child "
            "was killed by SIGKILL (exit code -9)"
        )

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts descriptors in /proc")
    @pytest.mark.asyncio
    async def test_failed_fork_is_logged_and_fails_the_request(self, monkeypatch, caplog):
        def no_more_processes(process):
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")

        monkeypatch.setattr(multiprocessing.process.BaseProcess, "start", no_more_processes)
        server = self._server()
        descriptors = len(os.listdir("/proc/self/fd"))
        with caplog.at_level(logging.WARNING), pytest.raises(BlockingIOError):
            await asyncio.wait_for(server.verify(self._request("countdown")), 60)
        assert "Could not start a scorer child process" in caplog.text
        assert server._scorer_slots.active == 0
        assert len(os.listdir("/proc/self/fd")) == descriptors

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the child's limits are set on Linux only")
    def test_child_limits_stay_within_finite_hard_limits(self):
        # A server may run under hard limits lower than what its children ask for; asking for more would fail every
        # child. Checked in a forked helper, because a lowered hard limit cannot be raised again.
        def lower_the_hard_limits_then_apply_the_childs(connection):
            with open("/proc/self/status") as status:
                data_kb = next(int(line.split()[1]) for line in status if line.startswith("VmData:"))
            data_hard = data_kb * 1024 + (64 << 20)  # below the 512 MB the child adds
            resource.setrlimit(resource.RLIMIT_DATA, (data_hard, data_hard))
            resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            try:
                _cap_private_memory(512)
                _limit_cpu_time(11)
                _skip_core_dumps()
            except ValueError as error:
                connection.send(repr(error))
                return
            connection.send(
                [
                    resource.getrlimit(resource.RLIMIT_DATA) == (data_hard, data_hard),
                    resource.getrlimit(resource.RLIMIT_CPU),
                    resource.getrlimit(resource.RLIMIT_CORE),
                ]
            )

        context = multiprocessing.get_context("fork")
        reader, writer = context.Pipe(duplex=False)
        helper = context.Process(target=lower_the_hard_limits_then_apply_the_childs, args=(writer,), daemon=True)
        helper.start()
        writer.close()
        try:
            assert reader.poll(30), "the helper sent nothing"
            assert reader.recv() == [True, (5, 5), (0, 0)]
        finally:
            helper.kill()
            helper.join(30)
            reader.close()

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the child's CPU limit is set on Linux only")
    @pytest.mark.asyncio
    @pytest.mark.parametrize("limit, expected", [(resource.RLIMIT_CPU, 4.0), (resource.RLIMIT_CORE, 1.0)])
    async def test_child_cpu_time_is_limited_just_past_the_timeout(self, monkeypatch, limit, expected):
        # The CPU limit ends a slow answer's child, and a child whose server died, without a core file even where this
        # process may write one: a core limit of 1 byte, which also skips core_pattern pipe handlers. The patched
        # scorer reports the child's soft limit as its score.
        core_soft, core_hard = resource.getrlimit(resource.RLIMIT_CORE)
        core_soft_for_test = 1 << 20 if core_hard == resource.RLIM_INFINITY else min(1 << 20, core_hard)
        resource.setrlimit(resource.RLIMIT_CORE, (core_soft_for_test, core_hard))
        try:
            self._scorers_first(monkeypatch, lambda *_: float(resource.getrlimit(limit)[0]))
            result = await asyncio.wait_for(
                self._server(scorer_timeout_seconds=2.5).verify(self._request("countdown")), 60
            )
            server_core_limit = resource.getrlimit(resource.RLIMIT_CORE)
        finally:
            resource.setrlimit(resource.RLIMIT_CORE, (core_soft, core_hard))
        if limit == resource.RLIMIT_CORE and core_hard == 0:
            expected = 0.0  # a hard limit of 0 keeps 0
        assert result.reward == expected
        assert server_core_limit == (core_soft_for_test, core_hard)  # set in the child only

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
    @pytest.mark.asyncio
    async def test_server_can_read_a_running_childs_memory(self, monkeypatch, tmp_path):
        # Gym's memory profiler reads each child's smaps_rollup. A child that is not dumpable refuses it, and the
        # profiler then drops the PSS of the whole server tree. The patched scorer says when the child is set up
        # and scoring, then waits, at most 10 s, for the test to let it go.
        scoring, read = tmp_path / "scoring", tmp_path / "read"

        def wait_for_the_test(*_):
            scoring.touch()
            deadline = time.monotonic() + 10
            while not read.exists() and time.monotonic() < deadline:
                time.sleep(0.01)

        self._scorers_first(monkeypatch, wait_for_the_test)
        verify = asyncio.create_task(self._server().verify(self._request("countdown")))
        try:
            deadline = time.monotonic() + 10
            while not scoring.exists() and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            (child,) = multiprocessing.active_children()
            assert "Pss:" in Path(f"/proc/{child.pid}/smaps_rollup").read_text()
        finally:
            read.touch()
            await asyncio.wait_for(verify, 60)

    @pytest.mark.asyncio
    async def test_child_leaves_the_servers_objects_out_of_its_collections(self, monkeypatch):
        # Otherwise a child forked when the server is due a full collection walks the server's heap itself. The patched
        # scorer reports whether the inherited objects are frozen.
        self._scorers_first(monkeypatch, lambda *_: float(gc.get_freeze_count() > 0))
        result = await asyncio.wait_for(self._server().verify(self._request("countdown")), 60)
        assert result.reward == 1.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "signal_number",
        [signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT],
        ids=["SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT"],
    )
    async def test_stop_signals_reaching_the_child(self, monkeypatch, tmp_path, signal_number):
        # Gym stops a server with SIGINT to its process group, which reaches the scorer children too. They ignore it,
        # so an answer scored within the server's 0.5 s shutdown grace keeps its score, 0.05 here. The other stop
        # signals still end a child (multiprocessing ends children left at the server's exit with SIGTERM; a batch
        # scheduler may send any of them). An answer cannot send a signal, so the sample is masked at once, without
        # checking the reference. The child starts from the server's Python handlers.
        operations = self._record_operations(monkeypatch)
        scoring = tmp_path / "scoring"

        def act(*_):
            scoring.touch()  # the child has set its own signal handlers by now
            time.sleep(1.0)

        self._scorers_first(monkeypatch, act)
        previous_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
        # uvicorn handles SIGTERM in Python too; a child that kept that handler would run it instead of dying.
        previous_sigterm = signal.signal(signal.SIGTERM, lambda *_: None)
        try:
            verify = asyncio.create_task(self._server().verify(self._request("countdown", _WRONG_COUNTDOWN_ANSWER)))
            async with asyncio.timeout(30):
                while not scoring.exists():
                    await asyncio.sleep(0.01)
            for child in multiprocessing.active_children():
                os.kill(child.pid, signal_number)
            result = await asyncio.wait_for(verify, 60)
        finally:
            signal.signal(signal.SIGINT, previous_sigint)
            signal.signal(signal.SIGTERM, previous_sigterm)
        if signal_number == signal.SIGINT:
            assert not result.mask_sample
            assert result.reward == 0.05
            assert operations == [("verify", "subprocess", None)]
        else:
            assert result.mask_sample
            assert result.failure_reason == (
                f"the answer's scorer child was killed by {signal_number.name} (exit code -{int(signal_number)}), "
                "which an answer cannot cause"
            )
            assert operations == [("verify", "subprocess", "crashed")]

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the child closes inherited sockets on Linux")
    @pytest.mark.asyncio
    @pytest.mark.parametrize("lowest_descriptor", [0, 64], ids=["low_descriptor", "descriptor_above_63"])
    async def test_child_does_not_hold_the_servers_connections(self, monkeypatch, tmp_path, lowest_descriptor):
        # A forked child inherits every descriptor. Holding a connection the server closed, it would hide the close
        # from the client until the child exits; the client reuses the connection and then gets a reset. A busy
        # server's connections have high descriptor numbers.
        scoring = tmp_path / "scoring"
        self._scorers_first(monkeypatch, lambda *_: scoring.touch())  # the child has closed its sockets by now
        ours, peer = socket.socketpair()
        peer.setblocking(False)
        moved = socket.socket(fileno=fcntl.fcntl(ours.fileno(), fcntl.F_DUPFD, lowest_descriptor))
        ours.close()
        ours = moved
        server = self._server(scorer_timeout_seconds=2.0)
        slow = asyncio.create_task(server.verify(self._request("countdown", _SLOW_COUNTDOWN_ANSWER)))
        try:
            async with asyncio.timeout(30):
                while not scoring.exists():
                    await asyncio.sleep(0.01)
            ours.close()
            assert peer.recv(1) == b"", "the scorer child still holds the closed connection"
        finally:
            peer.close()
            await asyncio.wait_for(slow, 60)

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the child closes inherited descriptors on Linux")
    @pytest.mark.asyncio
    async def test_child_keeps_the_pipe_that_tells_the_server_it_exited(self, monkeypatch):
        # The child closes sockets only. Without the write end of this pipe, the server would see the child gone while
        # it still runs, and then wait for it with its event loop blocked.
        self._scorers_first(monkeypatch, lambda *_: time.sleep(1.0))
        verify = asyncio.create_task(self._server().verify(self._request("countdown")))
        await asyncio.sleep(0.5)
        (child,) = multiprocessing.active_children()
        readable, _, _ = select.select([child.sentinel], [], [], 0)
        assert not readable, "the running child's exit pipe reads as closed"
        assert (await asyncio.wait_for(verify, 60)).reward == 1.0


# Every call in reasoning_gym 0.1.25 that can run a string as code, as (file, function, callee). The guards in app.py
# were written against this list.
_AUDITED_STRING_EVALUATING_CALLS = {
    # On the model's answer: guarded in app.py.
    ("algebra/intermediate_integration.py", "IntermediateIntegrationDataset.score_answer", "parse_expr"),
    ("algebra/polynomial_multiplication.py", "PolynomialMultiplicationDataset.score_answer", "parse_expr"),
    ("algebra/simple_integration.py", "SimpleIntegrationDataset.score_answer", "parse_expr"),
    ("algorithmic/binary_matrix.py", "BinaryMatrixDataset.score_answer", "eval"),
    ("algorithmic/spiral_matrix.py", "SpiralMatrixDataset.score_answer", "eval"),
    ("algorithmic/string_insertion.py", "StringInsertionDataset.score_answer", "eval"),
    ("games/countdown.py", "CountdownDataset.score_answer", "parse_expr"),
    ("games/n_queens.py", "NQueensDataset.score_answer", "eval"),
    ("games/puzzle24.py", "Puzzle24Dataset.score_answer", "parse_expr"),
    # On the entry's gold answer or problem, which come from the dataset.
    ("algorithmic/number_sorting.py", "NumberSortingDataset.score_answer", "eval"),
    ("arithmetic/bitwise_arithmetic.py", "verify_solution", "eval"),
    # While generating questions.
    ("arithmetic/basic_arithmetic.py", "eval_floordiv", "eval"),
    ("arithmetic/bitwise_arithmetic.py", "generate_problem", "eval"),
    ("arithmetic/gsm_symbolic/generators_00_49.py", "generate_32.generate_example", "eval"),
    ("arithmetic/gsm_symbolic/generators_50_99.py", "generate_69.generate_from_variables", "eval"),
    ("code/codeio.py", "CodeIODataset._generate_io_pair", "exec"),
    # propositional_logic's own parser, which runs nothing.
    ("logic/propositional_logic.py", "Expression.from_string", "parse_expr"),
    ("logic/propositional_logic.py", "parse_expr", "parse_expr"),
}


class _StringEvaluatingCalls(ast.NodeVisitor):
    """Uses of Python's eval, exec, compile and __import__ and of sympy's string parsers, by function.

    A use is a call or a reference passed on as a value (``map(eval, parts)``), through a plain name, an import alias
    (``from sympy import sympify as to_expr``) or an attribute (``builtins.eval``, ``sympy.parse_expr``).
    """

    _BUILTINS = frozenset({"eval", "exec", "compile", "__import__"})
    _PARSERS = frozenset({"parse_expr", "sympify", "S", "parse_latex", "eval_expr", "lambdify"})
    _CALLS = _BUILTINS | _PARSERS
    # re.compile is everywhere, and sympy's S stands for its constants (S.Zero) far more often than it parses.
    _ATTRIBUTE_CALLS = _CALLS - {"compile"}
    _VALUES = _CALLS - {"S"}
    _ATTRIBUTE_VALUES = _VALUES - {"compile"}

    def __init__(self, file: str):
        self.file, self.scope, self.found, self.aliases = file, [], set(), {}

    def _visit_scope(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _visit_scope

    def _found(self, name: str) -> None:
        self.found.add((self.file, ".".join(self.scope), name))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.asname and alias.name in self._CALLS:
                self.aliases[alias.asname] = alias.name

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and self.aliases.get(func.id, func.id) in self._CALLS:
            self._found(self.aliases.get(func.id, func.id))
        elif isinstance(func, ast.Attribute) and func.attr in self._ATTRIBUTE_CALLS:
            self._found(func.attr)
            self.visit(func.value)
        else:
            self.visit(func)
        for argument in (*node.args, *node.keywords):
            self.visit(argument)

    def visit_Name(self, node: ast.Name) -> None:
        # Reached only for a name that is not called.
        name = self.aliases.get(node.id, node.id)
        if name in self._VALUES:
            self._found(name)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # Reached only for an attribute that is not called.
        if node.attr in self._ATTRIBUTE_VALUES:
            self._found(node.attr)
        self.visit(node.value)


@pytest.mark.parametrize(
    "source, name",
    [
        ("def score_answer(answer):\n    return sympy.parse_expr(answer)\n", "parse_expr"),
        ("from sympy import sympify as to_expr\ndef score_answer(answer):\n    return to_expr(answer)\n", "sympify"),
        ("import builtins\ndef score_answer(answer):\n    return builtins.eval(answer)\n", "eval"),
        ("def score_answer(answer):\n    return list(map(eval, answer.split()))\n", "eval"),
    ],
    ids=["attribute_call", "aliased_import", "builtins_attribute", "passed_as_a_value"],
)
def test_upgrade_scan_sees_every_way_to_reach_an_evaluator(source, name):
    calls = _StringEvaluatingCalls("x.py")
    calls.visit(ast.parse(source))
    assert calls.found == {("x.py", "score_answer", name)}


def test_every_task_name_of_a_parse_expr_scorer_is_guarded():
    # A version that registers an audited scorer under another name would leave that name unguarded.
    root = Path(reasoning_gym.__file__).resolve().parent
    parse_expr_scorers = {
        (file, function) for file, function, callee in _AUDITED_STRING_EVALUATING_CALLS if callee == "parse_expr"
    }
    unguarded = []
    for task_name, (dataset_class, _) in DATASETS.items():
        score_answer = dataset_class.score_answer
        try:
            file = Path(inspect.getsourcefile(score_answer)).resolve().relative_to(root).as_posix()
        except (TypeError, ValueError):  # defined outside reasoning_gym
            continue
        if (file, score_answer.__qualname__) in parse_expr_scorers and task_name not in _PARSE_EXPR_ALLOWED_NAMES:
            unguarded.append(task_name)
    assert not unguarded, f"add {unguarded} to the guard in app.py (_PARSE_EXPR_ALLOWED_NAMES)"


def test_reasoning_gym_runs_strings_where_the_guards_expect():
    root = Path(reasoning_gym.__file__).parent
    found = set()
    for path in root.rglob("*.py"):
        calls = _StringEvaluatingCalls(path.relative_to(root).as_posix())
        calls.visit(ast.parse(path.read_text(encoding="utf-8")))
        found |= calls.found
    assert found == _AUDITED_STRING_EVALUATING_CALLS, (
        "reasoning-gym changed where it runs strings as code. Re-audit which scorers run the model's answer, update "
        "the guards in app.py (_EVAL_SCORER_MODULES and _PARSE_EXPR_ALLOWED_NAMES) and this list."
    )


# Tasks reasoning_gym registers that cannot build an entry with their default settings, so the check below cannot score
# answers with them. composite only mixes other tasks' entries, which verify() scores by their own task's name.
_TASKS_WITHOUT_A_DEFAULT_ENTRY = frozenset({"composite"})
_MARKER = "zzmarker"


def _carries_the_marker(source: object) -> bool:
    """Whether code about to run carries the marker: in a string, or in a code object's constants and names, nested
    code objects included. parse_expr and sympify with evaluate=False pass eval_expr a code object."""
    if isinstance(source, str):
        return _MARKER in source
    if isinstance(source, (tuple, frozenset)):
        return any(_carries_the_marker(item) for item in source)
    if isinstance(source, types.CodeType):
        return _carries_the_marker(source.co_consts) or any(_MARKER in name for name in source.co_names)
    return False


def _scorers_that_run_the_answer(monkeypatch, task_names: Iterable[str]) -> tuple[set[str], set[str]]:
    """Score marker answers with each task. Returns the tasks whose scorer passed one to sympy's eval_expr, where
    parse_expr, sympify and simplify run strings, or to Python's eval, exec or compile (sympy's lambdify execs its
    text); and the tasks that could not build an entry.
    """
    ran, cannot_build, current = set(), set(), None
    builtin_compile = builtins.compile

    def spy(run: Callable) -> Callable:
        def spying(source, *args, **kwargs):
            if _carries_the_marker(source):
                ran.add(current)
            return run(source, *args, **kwargs)

        return spying

    def spy_compile(source, filename, mode, flags=0, *args, **kwargs):
        # ast.parse, which ast.literal_eval calls, compiles to a syntax tree only, which runs nothing.
        if not flags & ast.PyCF_ONLY_AST and _carries_the_marker(source):
            ran.add(current)
        return builtin_compile(source, filename, mode, flags, *args, **kwargs)

    monkeypatch.setattr(sympy_parser, "eval_expr", spy(sympy_parser.eval_expr))
    monkeypatch.setattr(builtins, "eval", spy(builtins.eval))
    monkeypatch.setattr(builtins, "exec", spy(builtins.exec))
    monkeypatch.setattr(builtins, "compile", spy_compile)
    for current in sorted(task_names):
        try:
            entry = reasoning_gym.create_dataset(current, size=1, seed=0)[0]
        except Exception:
            cannot_build.add(current)
            continue
        for answer in (_MARKER, f"[{_MARKER}]", f"{_MARKER} + 1"):
            with contextlib.suppress(Exception):
                reasoning_gym.get_score_answer_fn(current)(answer=answer, entry=entry)
    return ran, cannot_build


def test_no_unguarded_scorer_runs_the_answer_as_code(monkeypatch):
    # The scans above read reasoning_gym's source; this watches its scorers run. A new task whose scorer wraps a
    # guarded one (calling super().score_answer, say) passes the scans, but its answers would run here unguarded.
    ran, cannot_build = _scorers_that_run_the_answer(monkeypatch, DATASETS.keys() - _PARSE_EXPR_ALLOWED_NAMES.keys())
    assert not ran, f"these tasks' scorers run the answer as code; guard them in app.py: {sorted(ran)}"
    assert cannot_build == _TASKS_WITHOUT_A_DEFAULT_ENTRY, (
        "this check cannot build an entry for some tasks, so it cannot score with them: audit their scorers by hand "
        f"and update _TASKS_WITHOUT_A_DEFAULT_ENTRY. Changed: {sorted(cannot_build ^ _TASKS_WITHOUT_A_DEFAULT_ENTRY)}"
    )


class _WrappedCountdown(CountdownDataset):
    def score_answer(self, answer, entry):
        return super().score_answer(answer, entry)


class _UnevaluatedCountdown(CountdownDataset):
    def score_answer(self, answer, entry):
        return float(sympy_parser.parse_expr(answer, evaluate=False) == 0)


class _LambdifiedCountdown(CountdownDataset):
    def score_answer(self, answer, entry):
        return float(sympy.lambdify(sympy.Symbol("x"), answer)(0) == 0)


class _EvaluatedCountdown(CountdownDataset):
    def score_answer(self, answer, entry):
        return float(eval(answer) == 0)


class _ExecutedCountdown(CountdownDataset):
    def score_answer(self, answer, entry):
        namespace = {}
        exec(f"value = {answer}", namespace)
        return float(namespace["value"] == 0)


class _CompiledCountdown(CountdownDataset):
    def score_answer(self, answer, entry):
        # Runs the compiled answer without exec or eval.
        return float(types.FunctionType(compile(answer, "<answer>", "eval"), {})() == 0)


@pytest.mark.parametrize(
    "dataset_class",
    [
        _WrappedCountdown,
        _UnevaluatedCountdown,
        _LambdifiedCountdown,
        _EvaluatedCountdown,
        _ExecutedCountdown,
        _CompiledCountdown,
    ],
    ids=[
        "wraps_a_guarded_scorer",
        "parses_without_evaluating",
        "lambdifies_the_answer",
        "evals_the_answer",
        "execs_the_answer",
        "compiles_the_answer",
    ],
)
def test_behavioural_check_sees_a_new_task_that_runs_the_answer(monkeypatch, dataset_class):
    monkeypatch.setitem(DATASETS, "countdown_v2", (dataset_class, CountdownConfig))
    ran, cannot_build = _scorers_that_run_the_answer(monkeypatch, ["countdown_v2"])
    assert ran == {"countdown_v2"}
    assert not cannot_build
