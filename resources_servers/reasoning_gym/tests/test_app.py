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

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
import reasoning_gym

from nemo_gym.openai_utils import (
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
)
from nemo_gym.server_utils import SESSION_ID_KEY, ServerClient
from resources_servers.reasoning_gym.app import (
    ReasoningGymResourcesServer,
    ReasoningGymResourcesServerConfig,
    ReasoningGymVerifyRequest,
)


class _FakeRequest:
    """Minimal stand-in for fastapi.Request -- just what execute_tool()/verify() read."""

    def __init__(self, session: dict, body: dict):
        self.session = session
        self._body = body

    async def json(self):
        return self._body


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

        response = self._create_response(text=f"<answer>{entry['answer']}</answer>", msg_id="test_msg_1")

        verify_request = ReasoningGymVerifyRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                input=[{"role": "user", "content": entry["question"]}]
            ),
            response=response,
            question=entry["question"],
            answer=entry["answer"],
            metadata=entry["metadata"],
        )

        verify_response = await server.verify(None, verify_request)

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

        verify_response = await server.verify(None, verify_request)

        assert verify_response.reward <= 0.1, f"Expected low reward for incorrect answer, got {verify_response.reward}"

    @pytest.mark.asyncio
    async def test_reasoning_gym_verify_multiple_tasks(self, server):
        tasks_to_test = ["knights_knaves", "leg_counting", "basic_arithmetic"]

        for task_name in tasks_to_test:
            dataset = reasoning_gym.create_dataset(task_name, size=1, seed=42)
            entry = dataset[0]

            response = self._create_response(
                text=f"<answer>{entry['answer']}</answer>", msg_id=f"test_msg_{task_name}"
            )

            verify_request = ReasoningGymVerifyRequest(
                responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                    input=[{"role": "user", "content": entry["question"]}]
                ),
                response=response,
                question=entry["question"],
                answer=entry["answer"],
                metadata=entry["metadata"],
            )

            verify_response = await server.verify(None, verify_request)

            assert verify_response.reward >= 0.9, f"Task {task_name} failed: reward={verify_response.reward}"
            assert verify_response.task_name == task_name

    def test_config_with_tools(self) -> None:
        """Test that tool-related config fields are accepted and construct the server."""
        config = ReasoningGymResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="reasoning_gym",
            nemo_skills_tools=["nemo_skills.mcp.servers.python_tool::DirectPythonTool"],
            nemo_skills_tool_overrides={"DirectPythonTool": {"exec_timeout_s": 10}},
            sandbox_host="127.0.0.1",
            sandbox_port="6000",
        )
        server = ReasoningGymResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

        assert server.config.nemo_skills_tools == ["nemo_skills.mcp.servers.python_tool::DirectPythonTool"]
        assert server.config.sandbox_host == "127.0.0.1"
        assert server.config.sandbox_port == "6000"

    @pytest.mark.asyncio
    async def test_execute_tool_dispatches_and_tracks_timing(self, server) -> None:
        """execute_tool() should dispatch to the ToolManager and record per-session timing."""
        server.tool_manager = MagicMock()
        server.tool_manager.execute_tool = AsyncMock(
            return_value=json.dumps({"process_status": "completed", "stdout": "4\n"})
        )
        server._tool_name_map = {"stateful_python_code_exec": "stateful_python_code_exec"}

        request = _FakeRequest(session={SESSION_ID_KEY: "test-session"}, body={"code": "print(2+2)"})
        response = await server.execute_tool("stateful_python_code_exec", request)

        assert json.loads(response.body)["process_status"] == "completed"
        server.tool_manager.execute_tool.assert_called_once_with(
            raw_name="stateful_python_code_exec",
            args={"code": "print(2+2)"},
            extra_args={"request_id": "test-session"},
        )
        assert "test-session" in server._timing_by_session
        assert len(server._timing_by_session["test-session"]) == 1
        assert server._timing_by_session["test-session"][0]["is_internal_timeout"] is False

    @pytest.mark.asyncio
    async def test_execute_tool_unknown_tool(self, server) -> None:
        """Requesting a tool name not in the loaded tool map should error, not crash."""
        server.tool_manager = MagicMock()
        server._tool_name_map = {}

        request = _FakeRequest(session={SESSION_ID_KEY: "test-session"}, body={})
        response = await server.execute_tool("not_a_real_tool", request)

        assert "error" in json.loads(response.body)

    @pytest.mark.asyncio
    async def test_execute_tool_records_internal_timeout(self, server) -> None:
        """A sandbox-reported timeout (process_status == 'timeout') should be tracked, not raised."""
        server.tool_manager = MagicMock()
        server.tool_manager.execute_tool = AsyncMock(
            return_value=json.dumps({"process_status": "timeout", "stdout": "", "stderr": "Client timed out\n"})
        )
        server._tool_name_map = {"stateful_python_code_exec": "stateful_python_code_exec"}

        request = _FakeRequest(session={SESSION_ID_KEY: "timeout-session"}, body={"code": "while True: pass"})
        response = await server.execute_tool("stateful_python_code_exec", request)

        assert json.loads(response.body)["process_status"] == "timeout"
        assert server._timing_by_session["timeout-session"][0]["is_internal_timeout"] is True


def _message(text: str, msg_id: str = "msg") -> NeMoGymResponseOutputMessage:
    return NeMoGymResponseOutputMessage(id=msg_id, content=[NeMoGymResponseOutputText(text=text, annotations=[])])


def _tool_call(call_id: str = "call_1") -> NeMoGymResponseFunctionToolCall:
    return NeMoGymResponseFunctionToolCall(
        arguments='{"code": "print(1)"}', call_id=call_id, name="stateful_python_code_exec"
    )


def _tool_output(call_id: str = "call_1") -> NeMoGymFunctionCallOutput:
    return NeMoGymFunctionCallOutput(call_id=call_id, output='{"process_status": "completed", "stdout": "1"}')


class TestScoring:
    """[CUSTOM-REASONING-GYM-SCORING 2026-11-27] agentic rollout audit items #16 and #32."""

    def _server(self, **config_kwargs) -> ReasoningGymResourcesServer:
        config = ReasoningGymResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="", **config_kwargs)
        return ReasoningGymResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    async def _verify(self, server, task_name: str, output: list, entry: dict | None = None, seed: int = 42):
        if entry is None:
            entry = reasoning_gym.create_dataset(task_name, size=1, seed=seed)[0]
        response = NeMoGymResponse(
            id="resp",
            created_at=0.0,
            model="m",
            object="response",
            output=output,
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        )
        request = ReasoningGymVerifyRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                input=[{"role": "user", "content": entry["question"]}]
            ),
            response=response,
            question=entry["question"],
            answer=entry["answer"],
            metadata=entry["metadata"],
        )
        return await server.verify(None, request), entry

    def _entry(self, task_name: str, seed: int = 42) -> dict:
        return reasoning_gym.create_dataset(task_name, size=1, seed=seed)[0]

    @pytest.mark.asyncio
    async def test_tagged_answer_in_final_message(self) -> None:
        entry = self._entry("leg_counting")
        output = [_tool_call(), _tool_output(), _message(f"Counting legs... <answer>{entry['answer']}</answer>")]
        result, _ = await self._verify(self._server(), "leg_counting", output, entry)
        assert result.reward == 1.0
        assert result.extracted_answer == entry["answer"]

    @pytest.mark.asyncio
    async def test_literal_tag_mention_ignored(self) -> None:
        entry = self._entry("leg_counting")
        text = f"I'll wrap it in <answer> tags. Final: <answer>{entry['answer']}</answer>"
        result, _ = await self._verify(self._server(), "leg_counting", [_message(text)], entry)
        assert result.extracted_answer == entry["answer"]
        assert result.reward == 1.0

    @pytest.mark.asyncio
    async def test_more_than_one_tag_scores_zero(self) -> None:
        """Several answers are not graded, even when the last one is right."""
        entry = self._entry("leg_counting")
        for text in (
            f"Draft <answer>999</answer>, final <answer>{entry['answer']}</answer>",
            f"<answer>{entry['answer']}</answer> <answer>{entry['answer']}</answer>",
        ):
            result, _ = await self._verify(self._server(), "leg_counting", [_message(text)], entry)
            assert result.extracted_answer is None
            assert result.reward == 0.0

    @pytest.mark.asyncio
    async def test_answer_before_more_tool_use_is_not_final(self) -> None:
        """A tagged answer followed by more tool calls (rollout cut by the step cap) scores 0."""
        entry = self._entry("leg_counting")
        output = [_message(f"<answer>{entry['answer']}</answer>"), _tool_call(), _tool_output()]
        result, _ = await self._verify(self._server(), "leg_counting", output, entry)
        assert result.reward == 0.0
        assert result.extracted_answer is None

    @pytest.mark.asyncio
    async def test_earlier_message_tag_not_used(self) -> None:
        entry = self._entry("leg_counting")
        output = [
            _message(f"Maybe <answer>{entry['answer']}</answer>", msg_id="m1"),
            _tool_call(),
            _tool_output(),
            _message("I am not sure anymore.", msg_id="m2"),
        ]
        result, _ = await self._verify(self._server(), "leg_counting", output, entry)
        assert result.reward == 0.0

    @pytest.mark.asyncio
    async def test_untagged_exact_answer_scores_zero(self) -> None:
        """Only the <answer> tag is graded: a bare exact answer and a \\boxed{} one score 0."""
        entry = self._entry("leg_counting")
        for text in (entry["answer"], f"\n\n{entry['answer']}", f"Final: \\boxed{{{entry['answer']}}}"):
            result, _ = await self._verify(self._server(), "leg_counting", [_message(text)], entry)
            assert result.reward == 0.0
            assert result.extracted_answer is None

    @pytest.mark.asyncio
    async def test_tagged_substring_credit_is_not_rewarded(self) -> None:
        """The default scorer gives len(oracle)/len(answer) when the oracle is a substring: 0 reward."""
        entry = self._entry("leg_counting")
        other = int(entry["answer"]) + 1
        text = f"<answer>{entry['answer']} or {other}</answer>"
        result, _ = await self._verify(self._server(), "leg_counting", [_message(text)], entry)
        assert 0.0 < result.score < 1.0
        assert result.reward == 0.0

    @pytest.mark.asyncio
    async def test_untagged_long_text_gets_no_substring_credit(self) -> None:
        """Old behaviour: whole text graded, default scorer gave len(oracle)/len(text) > 0."""
        entry = self._entry("leg_counting")
        text = f"After counting every animal carefully, the total number of legs is {entry['answer']}."
        result, _ = await self._verify(self._server(), "leg_counting", [_message(text)], entry)
        assert result.reward == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "text, expected_reward",
        [
            ("<answer>{answer}</answer>", 1.0),
            ("<answer> {lower} </answer>", 1.0),
            ("<answer>{other}</answer>", 0.0),
            ("<answer>I have no idea.</answer>", 0.0),
            ("I have no idea.", 0.0),  # the library scorer gave 1.0 to any non-empty answer
        ],
    )
    async def test_game_of_life_halting_needs_the_right_answer(self, text, expected_reward) -> None:
        entry = self._entry("game_of_life_halting")
        other = "False" if entry["answer"] == "True" else "True"
        text = text.format(answer=entry["answer"], lower=entry["answer"].lower(), other=other)
        result, _ = await self._verify(self._server(), "game_of_life_halting", [_message(text)], entry)
        assert result.reward == expected_reward

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "text, expected_reward",
        [
            ("<answer>{answer}</answer>", 1.0),
            ("<answer>The 3 boxes hold {answer} in total</answer>", 0.0),  # was graded on the 3
            ("Final answer: {answer}. Wait, that's wrong.", 0.0),  # the retraction scored 1.0
        ],
    )
    async def test_gsm_symbolic_grades_only_a_bare_number(self, text, expected_reward) -> None:
        entry = self._entry("gsm_symbolic")
        text = text.format(answer=entry["answer"])
        result, _ = await self._verify(self._server(), "gsm_symbolic", [_message(text)], entry)
        assert result.reward == expected_reward

    @pytest.mark.asyncio
    @pytest.mark.parametrize("task_name", ["knights_knaves", "survo", "kakurasu", "sokoban"])
    @pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
    @pytest.mark.parametrize(
        "template, expected_reward",
        [
            ("<answer>{answer}</answer>", 1.0),
            ("<answer>\n{answer}\n</answer>", 1.0),
            ("{answer}", 0.0),  # untagged: only the tag is graded
            ("<answer>\n```\n{answer}\n```\n</answer>", 1.0),  # in a code block
            ("<answer>{answer}\nWait, that's wrong.</answer>", 0.0),  # retracted: was 1.0
            ("<answer>Either\n{answer}\nor something else</answer>", 0.0),  # hedged: was 1.0
        ],
    )
    async def test_answer_must_be_only_the_expected_format(self, task_name, seed, template, expected_reward) -> None:
        entry = self._entry(task_name, seed=seed)
        text = template.format(answer=entry["answer"])
        result, _ = await self._verify(self._server(), task_name, [_message(text)], entry)
        assert result.reward == expected_reward

    @staticmethod
    def _flip_roles(text: str) -> str:
        """knights_knaves text with every role swapped (knight <-> knave, hero <-> villain, ...)."""
        from reasoning_gym.logic.knights_knaves import KNIGHT_KNAVE_PAIRS

        swap = {}
        for pair in KNIGHT_KNAVE_PAIRS:
            good, bad = pair[0].split()[1], pair[1].split()[1]
            swap[good], swap[bad] = bad, good
        flipped = " ".join(
            swap.get(word.rstrip(".,"), word.rstrip(".,")) + word[len(word.rstrip(".,")) :] for word in text.split()
        )
        assert flipped != text
        return flipped

    @staticmethod
    def _wrong_answer(task_name: str, entry: dict) -> str:
        if task_name == "knights_knaves":
            return TestScoring._flip_roles(entry["answer"])
        rows = entry["answer"].strip().split("\n")  # survo / kakurasu: same rows, wrong order
        return "\n".join(rows[1:] + rows[:1])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("task_name", ["knights_knaves", "survo", "kakurasu"])
    @pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
    @pytest.mark.parametrize("between", ["\nWait, no:\n", "\n"])  # with or without a retraction in words
    async def test_right_then_wrong_answer_scores_zero(self, task_name, seed, between) -> None:
        entry = self._entry(task_name, seed=seed)
        text = f"<answer>{entry['answer']}{between}{self._wrong_answer(task_name, entry)}</answer>"
        result, _ = await self._verify(self._server(), task_name, [_message(text)], entry)
        assert result.reward == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
    async def test_sokoban_moves_after_a_retraction_score_zero(self, seed) -> None:
        """Without words in between, two lines of moves are one longer sequence: the simulator decides."""
        entry = self._entry("sokoban", seed=seed)
        text = f"<answer>{entry['answer']}\nWait, no:\n{entry['answer'][::-1]}</answer>"
        result, _ = await self._verify(self._server(), "sokoban", [_message(text)], entry)
        assert result.reward == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
    async def test_knights_knaves_rejects_a_word_read_as_a_name(self, seed) -> None:
        """In "<right statement>, nope a <other role>" the library reads "nope" as a name (was 0.65)."""
        entry = self._entry("knights_knaves", seed=seed)
        first = entry["answer"].split(",")[0]
        other_role = self._flip_roles(first).split()[-1]
        text = f"<answer>{first}, nope a {other_role}</answer>"
        result, _ = await self._verify(self._server(), "knights_knaves", [_message(text)], entry)
        assert result.reward == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("task_name", ["survo", "kakurasu"])
    @pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
    async def test_grid_with_blank_lines_between_rows(self, task_name, seed) -> None:
        entry = self._entry(task_name, seed=seed)
        text = "<answer>" + "\n\n".join(entry["answer"].strip().split("\n")) + "</answer>"
        result, _ = await self._verify(self._server(), task_name, [_message(text)], entry)
        assert result.reward == 1.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
    async def test_kakurasu_grid_with_commas(self, seed) -> None:
        entry = self._entry("kakurasu", seed=seed)
        grid = "\n".join(row.replace(" ", ", ") for row in entry["answer"].strip().split("\n"))
        result, _ = await self._verify(self._server(), "kakurasu", [_message(f"<answer>{grid}</answer>")], entry)
        assert result.reward == 1.0

    @pytest.mark.asyncio
    async def test_partial_credit_is_not_rewarded(self) -> None:
        """knights_knaves gives 0.3 + 0.7 * matching/n for a clean, partly wrong answer: the reward is binary."""
        entry = next(e for e in reasoning_gym.create_dataset("knights_knaves", size=20, seed=7) if "," in e["answer"])
        first, rest = entry["answer"].split(",", 1)
        flipped = self._flip_roles(first)
        result, _ = await self._verify(
            self._server(), "knights_knaves", [_message(f"<answer>{flipped},{rest}</answer>")], entry
        )
        assert 0.0 < result.score < 1.0
        assert result.reward == 0.0

    @pytest.mark.asyncio
    async def test_floor_credit_zeroed(self) -> None:
        """puzzle24 gives 0.01 to any answer, even garbage: reward must be 0, score keeps the raw value."""
        result, _ = await self._verify(self._server(), "puzzle24", [_message("<answer>banana</answer>")])
        assert result.score == pytest.approx(0.01)
        assert result.reward == 0.0

    @pytest.mark.asyncio
    async def test_no_final_message_scores_zero(self) -> None:
        result, _ = await self._verify(self._server(), "puzzle24", [_tool_call(), _tool_output()])
        assert result.reward == 0.0
        assert result.extracted_answer is None

    @pytest.mark.asyncio
    async def test_simple_geometry_trailing_zero(self) -> None:
        entry = self._entry("simple_geometry", seed=1)
        assert "." not in entry["answer"]
        result, _ = await self._verify(
            self._server(), "simple_geometry", [_message(f"<answer>{entry['answer']}.0</answer>")], entry
        )
        assert result.reward == 1.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prefix", ["≈", "≈ ", "~", "\\approx "])
    async def test_coin_flip_approx_prefix(self, prefix: str) -> None:
        entry = self._entry("coin_flip", seed=1)
        result, _ = await self._verify(
            self._server(), "coin_flip", [_message(f"<answer>{prefix}{entry['answer']}</answer>")], entry
        )
        assert result.reward == 1.0

    @pytest.mark.parametrize(
        "answer,oracle,expected",
        [
            ("83.0", "83", "83"),
            ("-4.50", "-4.5", "-4.5"),
            ("0101", "101", "0101"),  # bit strings / zero-padded values are not numbers
            ("83.1", "83", "83.1"),
            ("≈0.25", "0.25", "0.25"),
            ("~x", "~x", "~x"),  # oracle itself starts with the prefix: leave it alone
            ("A", None, "A"),
        ],
    )
    def test_normalize_answer(self, answer, oracle, expected) -> None:
        assert ReasoningGymResourcesServer._normalize_answer(answer, oracle) == expected

    @pytest.mark.asyncio
    async def test_futoshiki_grid_without_constraint_rows_is_correct(self) -> None:
        """[2026-12-10] The library gives 0.9 to the right numbers in another layout."""
        entry = self._entry("futoshiki")
        number_rows = [line for line in entry["answer"].splitlines() if any(c.isdigit() for c in line)]
        compact = "\n".join(" ".join(c for c in line if c.isdigit()) for line in number_rows)
        for answer in (entry["answer"], compact, f"```\n{compact}\n```"):
            result, _ = await self._verify(
                self._server(), "futoshiki", [_message(f"<answer>{answer}</answer>")], entry
            )
            assert result.reward == 1.0, answer

    @pytest.mark.asyncio
    async def test_futoshiki_wrong_or_hedged_grid_scores_zero(self) -> None:
        entry = self._entry("futoshiki")
        number_rows = [line for line in entry["answer"].splitlines() if any(c.isdigit() for c in line)]
        compact = "\n".join(" ".join(c for c in line if c.isdigit()) for line in number_rows)
        first, second = compact[0], compact[2]
        swapped = second + compact[1] + first + compact[3:]
        for answer in (swapped, f"{compact}\nor maybe\n{swapped}", f"{compact}\nI am not sure about row 2"):
            result, _ = await self._verify(
                self._server(), "futoshiki", [_message(f"<answer>{answer}</answer>")], entry
            )
            assert result.reward == 0.0, answer

    @pytest.mark.asyncio
    async def test_caesar_cipher_final_period_is_correct(self) -> None:
        entry = self._entry("caesar_cipher")
        for answer, reward in ((f"{entry['answer']}.", 1.0), (f"{entry['answer']} X.", 0.0)):
            result, _ = await self._verify(
                self._server(), "caesar_cipher", [_message(f"<answer>{answer}</answer>")], entry
            )
            assert result.reward == reward, answer

    @pytest.mark.asyncio
    async def test_codeio_json_in_code_block_is_correct(self) -> None:
        entry = self._entry("codeio")
        for answer, reward in ((f"```json\n{entry['answer']}\n```", 1.0), ('```json\n{"other": 1}\n```', 0.0)):
            result, _ = await self._verify(self._server(), "codeio", [_message(f"<answer>{answer}</answer>")], entry)
            assert result.reward == reward, answer


class TestProxyTimeoutConfig:
    """[CUSTOM-REASONING-GYM-TIMEOUT 2026-11-27]"""

    def _config(self, exec_timeout_s, **kwargs) -> ReasoningGymResourcesServerConfig:
        return ReasoningGymResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            nemo_skills_tools=["nemo_skills.mcp.servers.python_tool::DirectPythonTool"],
            nemo_skills_tool_overrides={"DirectPythonTool": {"exec_timeout_s": exec_timeout_s}},
            **kwargs,
        )

    def test_exec_timeout_at_or_above_proxy_timeout_rejected(self) -> None:
        with pytest.raises(ValueError, match="sandbox_proxy_request_timeout_s"):
            self._config(150, sandbox_sif_path="/x.sif", sandbox_proxy_request_timeout_s=150)

    def test_exec_timeout_below_proxy_timeout_accepted(self) -> None:
        config = self._config(120, sandbox_sif_path="/x.sif")
        assert config.sandbox_proxy_request_timeout_s > 120

    def test_check_skipped_without_launched_sandbox(self) -> None:
        """No sif path -> no proxy is started by this server, so nothing to check."""
        self._config(500)
