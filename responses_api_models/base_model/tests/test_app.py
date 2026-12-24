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

"""Wire tests for the base-model server.

A base model has no chat template, so the transcript IS the interface. The
separator shape is load-bearing: the stop markers are "\\nUser:" / "\\nAssistant:",
so if rendering ever emits a blank line between turns (or drops the leading
newline) the stop list stops matching turn boundaries and the model runs on into
a hallucinated conversation.
"""

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_gym.client import ServerClient


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BM = _load("base_model_app", Path(__file__).parent.parent / "app.py")


class TestRenderTranscript:
    def test_roles_are_labelled(self):
        rendered = BM.render_transcript(
            [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A1"},
            ]
        )
        assert rendered == "\nSystem: SYS\nUser: U1\nAssistant: A1"

    def test_exactly_one_newline_precedes_each_marker(self):
        # Blank lines between turns would stop the stop-markers from matching.
        rendered = BM.render_transcript([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}])
        assert "\n\n" not in rendered
        for marker in ("\nUser:", "\nAssistant:"):
            assert marker in rendered

    def test_stop_markers_align_with_rendered_boundaries(self):
        rendered = BM.render_transcript(
            [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}, {"role": "tool", "content": "t"}]
        )
        for stop in ("\nUser:", "\nAssistant:", "\nTool Result:"):
            assert stop in rendered, f"{stop!r} does not match the rendered transcript"

    def test_tool_calls_render_as_tool_call_turn(self):
        rendered = BM.render_transcript([{"role": "assistant", "tool_calls": [{"id": "1"}]}])
        assert rendered.startswith("\nAssistant (tool call): ")
        assert '"id": "1"' in rendered

    def test_unknown_role_is_skipped(self):
        assert BM.render_transcript([{"role": "developer", "content": "x"}]) == ""

    def test_observation_content_is_verbatim(self):
        observation = "<returncode>0</returncode>\n<output>\nhi\n</output>"
        assert BM.render_transcript([{"role": "user", "content": observation}]) == f"\nUser: {observation}"


class TestMessageText:
    def test_plain_string(self):
        assert BM.message_text("hello") == "hello"

    def test_responses_api_content_parts(self):
        assert BM.message_text([{"type": "output_text", "text": "a"}, {"type": "output_text", "text": "b"}]) == "ab"

    def test_none_is_empty(self):
        assert BM.message_text(None) == ""


class TestWireConstants:
    def test_prefill_opens_the_action_fence(self):
        # Pre-opening the envelope is what stops the model echoing the steer's
        # literal "<your command>" placeholder back as its action.
        assert BM.DEFAULT_PREFILL == "```mswea_bash_command\n"

    def test_primer_opens_an_assistant_turn(self):
        assert BM.DEFAULT_PRIMER == "\nAssistant: "

    def test_steer_names_the_repo_root(self):
        # The single most costly misconfiguration in this harness: a steer that
        # names the wrong root yields a perfect command against a missing path.
        assert "/testbed" in BM.MINI_BASH_STEER

    def test_stop_list_entries_are_turn_boundaries(self):
        assert all(entry.startswith("\n") for entry in BM.DEFAULT_STOP)
        assert "\nUser:" in BM.DEFAULT_STOP and "\nAssistant:" in BM.DEFAULT_STOP

    def test_backticks_stop_list_fits_the_openai_cap(self):
        # Servers that enforce the cap 400 every request with a fifth entry.
        assert len(BM.WIRE_DEFAULTS["backticks"]["stop"]) <= 4

    def test_every_dropped_marker_is_absent_from_a_backticks_transcript(self):
        # Only a message with tool_calls renders the tool-call marker, and the
        # backticks wire never sends one: the marker cannot end a turn there.
        transcript = BM.render_transcript(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "THOUGHT\n```mswea_bash_command\nls\n```"},
                {"role": "user", "content": "<returncode>0</returncode>"},
            ]
        )
        assert "\nAssistant (tool call):" not in transcript
        assert "\nAssistant (tool call):" not in BM.DEFAULT_STOP


class TestParseBashToolCall:
    """The function-calling parser. Its one hard rule: a generation cut inside a
    string is a truncated command and must FAIL, never be completed."""

    NESTED = '[{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{\\"command\\": \\"ls -la\\"}"}}]'

    def test_balanced_nested_call_with_string_arguments(self):
        assert BM.parse_bash_tool_calls(self.NESTED) == [{"name": "bash", "arguments": {"command": "ls -la"}}]

    def test_flat_shape_with_object_arguments(self):
        raw = '[{"name": "bash", "arguments": {"command": "pwd"}}]'
        assert BM.parse_bash_tool_calls(raw)[0]["arguments"] == {"command": "pwd"}

    def test_unbalanced_outer_brackets_recovered_when_strings_terminated(self):
        # The call is complete; only the closing "}}]" is missing.
        raw = '[{"function": {"name": "bash", "arguments": "{\\"command\\": \\"ls\\"}"'
        assert BM.parse_bash_tool_calls(raw)[0]["arguments"] == {"command": "ls"}

    def test_truncated_inside_command_string_fails(self):
        # Cut mid-heredoc: completing it would hang the shell or corrupt a file.
        raw = '[{"function": {"name": "bash", "arguments": "{\\"command\\": \\"cat > f <<\'EOF\'\\nline'
        assert BM.parse_bash_tool_calls(raw) == []

    def test_hallucinated_next_turn_is_ignored(self):
        raw = self.NESTED + '\nTool Result: {"returncode": 0}\nAssistant (tool call): [{'
        assert BM.parse_bash_tool_calls(raw)[0]["arguments"] == {"command": "ls -la"}

    def test_other_tool_name_is_rejected(self):
        assert BM.parse_bash_tool_calls('[{"name": "python", "arguments": {"command": "x"}}]') == []

    @pytest.mark.parametrize("name", [None, 0, 1, True, [], ["bash"], {}, {"name": "bash"}])
    @pytest.mark.parametrize("nested", [False, True])
    def test_non_string_names_are_rejected(self, name: object, nested: bool) -> None:
        call = {"name": name, "arguments": {"command": "pwd"}}
        malformed = {"function": call} if nested else call
        assert BM.parse_bash_tool_calls(json.dumps([malformed])) == []
        valid = {"name": "bash", "arguments": {"command": "ls"}}
        assert BM.parse_bash_tool_calls(json.dumps([malformed, valid])) == [valid]

    def test_empty_command_is_rejected(self):
        assert BM.parse_bash_tool_calls('[{"name": "bash", "arguments": {"command": "  "}}]') == []

    def test_raw_newline_inside_string_tolerated(self):
        # strict=False: a literal newline where JSON wants "\n" is admitted, not repaired.
        raw = '[{"name": "bash", "arguments": {"command": "echo a\necho b"}}]'
        assert BM.parse_bash_tool_calls(raw)[0]["arguments"]["command"] == "echo a\necho b"

    def test_every_bash_call_is_kept_in_order(self):
        raw = '[{"name": "bash", "arguments": {"command": "one"}}, {"name": "bash", "arguments": {"command": "two"}}]'
        assert [c["arguments"]["command"] for c in BM.parse_bash_tool_calls(raw)] == ["one", "two"]

    def test_calls_beyond_the_cap_are_dropped(self):
        # The reference caps a base model's calls per turn at 3.
        raw = "[" + ", ".join(f'{{"name": "bash", "arguments": {{"command": "c{i}"}}}}' for i in range(5)) + "]"
        assert [c["arguments"]["command"] for c in BM.parse_bash_tool_calls(raw)] == ["c0", "c1", "c2"]
        assert len(BM.parse_bash_tool_calls(raw, max_calls=5)) == 5

    def test_no_array_is_none(self):
        assert BM.parse_bash_tool_calls("I think the fix is to edit foo.py") == []


class TestParseToolCalls:
    """The generic parser, for tool sets other than `bash` (here AutomationBench's)."""

    NAMES = ("api_search", "api_fetch", "base64_encode")

    def test_calls_to_any_listed_tool_are_kept_in_order(self):
        raw = (
            '[{"name": "api_search", "arguments": {"query": "gmail send"}}, '
            '{"function": {"name": "api_fetch", "arguments": "{\\"method\\": \\"GET\\", \\"url\\": \\"https://x\\"}"}}]'
        )
        assert BM.parse_tool_calls(raw, self.NAMES) == [
            {"name": "api_search", "arguments": {"query": "gmail send"}},
            {"name": "api_fetch", "arguments": {"method": "GET", "url": "https://x"}},
        ]

    def test_arguments_pass_through_unchanged(self):
        # Nested objects and empty objects are the tool's business, not the parser's.
        raw = (
            '[{"name": "api_fetch", "arguments": {"method": "POST", "url": "u", "params": {}, "body": {"a": [1, 2]}}}]'
        )
        assert BM.parse_tool_calls(raw, self.NAMES)[0]["arguments"] == {
            "method": "POST",
            "url": "u",
            "params": {},
            "body": {"a": [1, 2]},
        }

    def test_unlisted_tool_is_dropped(self):
        raw = '[{"name": "bash", "arguments": {"command": "ls"}}, {"name": "api_search", "arguments": {"query": "q"}}]'
        assert [c["name"] for c in BM.parse_tool_calls(raw, self.NAMES)] == ["api_search"]

    def test_non_object_arguments_are_dropped(self):
        assert BM.parse_tool_calls('[{"name": "api_search", "arguments": "not json"}]', self.NAMES) == []

    def test_truncated_inside_a_string_fails(self):
        assert BM.parse_tool_calls('[{"name": "api_fetch", "arguments": {"url": "https://x', self.NAMES) == []

    def test_calls_completed_before_a_cut_are_kept(self):
        raw = (
            '[{"function": {"name": "api_search", "arguments": "{\\"query\\": \\"a\\"}"}}, '
            '{"name": "api_fetch", "arguments": {"url": "u"}}, '
            '{"function": {"name": "api_fetch", "arguments": "{\\"url\\": \\"trunc'
        )
        assert BM.parse_tool_calls(raw, self.NAMES) == [
            {"name": "api_search", "arguments": {"query": "a"}},
            {"name": "api_fetch", "arguments": {"url": "u"}},
        ]

    def test_a_cut_inside_the_first_call_still_fails(self):
        assert BM.parse_tool_calls('[{"name": "api_fetch", "arguments": {"url": "tr', self.NAMES) == []

    FIRST = '{"name": "api_search", "arguments": {"query": "a"}}'

    @pytest.mark.parametrize(
        "cut",
        [
            '{"name"',  # after a key
            '{"name": "api_fetch", "arguments": ',  # after a colon
            '{"name": "api_search", "arguments": {"query": "b", "exact": tr',  # inside a literal
            '{"name": "api_search", "arguments": {"query": "b"',  # after a value: arguments may be partial
            '{"name": "api_search", "arguments": {"query": "b", "limit": 10',  # inside a number
        ],
    )
    def test_a_truncated_generation_keeps_only_its_completed_calls(self, cut):
        raw = f"[{self.FIRST}, {cut}"
        assert BM.parse_tool_calls(raw, self.NAMES, truncated=True) == [
            {"name": "api_search", "arguments": {"query": "a"}}
        ]

    @pytest.mark.parametrize("tail", ["", "\nTool result: [", " and then"])
    def test_a_cut_on_or_after_the_closing_bracket_keeps_the_whole_batch(self, tail):
        raw = f"[{self.FIRST}, {self.FIRST}]{tail}"
        assert (
            BM.parse_tool_calls(raw, self.NAMES, truncated=True)
            == [{"name": "api_search", "arguments": {"query": "a"}}] * 2
        )

    def test_an_unclosed_array_the_model_stopped_on_is_kept_whole(self):
        # Not truncated: the model stopped, so brackets it left open are closed as before.
        raw = f'[{self.FIRST}, {{"name": "api_search", "arguments": {{"query": "b"}}'
        assert BM.parse_tool_calls(raw, self.NAMES) == [
            {"name": "api_search", "arguments": {"query": "a"}},
            {"name": "api_search", "arguments": {"query": "b"}},
        ]

    def test_an_unparseable_close_falls_back_to_the_completed_calls(self):
        assert BM.parse_tool_calls(f'[{self.FIRST}, {{"name"', self.NAMES) == [
            {"name": "api_search", "arguments": {"query": "a"}}
        ]

    def test_bash_parser_stays_strict_about_cuts(self):
        raw = '[{"name": "bash", "arguments": {"command": "ls"}}, {"name": "bash", "arguments": {"command": "ca'
        assert BM.parse_bash_tool_calls(raw) == []

    def test_cap_applies(self):
        raw = "[" + ", ".join(f'{{"name": "api_search", "arguments": {{"query": "q{i}"}}}}' for i in range(6)) + "]"
        assert len(BM.parse_tool_calls(raw, self.NAMES)) == 3
        assert len(BM.parse_tool_calls(raw, self.NAMES, max_calls=6)) == 6


class TestCloseJsonPrefix:
    def test_cuts_at_first_complete_value(self):
        assert BM.close_json_prefix("[1, 2] trailing [3]") == "[1, 2]"

    def test_brackets_inside_strings_do_not_count(self):
        assert BM.close_json_prefix('["a]b", "c{d"]') == '["a]b", "c{d"]'

    def test_escaped_quote_does_not_end_string(self):
        assert BM.close_json_prefix('["a\\"b"') == '["a\\"b"]'

    def test_closes_open_brackets_in_order(self):
        assert BM.close_json_prefix('[{"a": [1') == '[{"a": [1]}]'

    def test_unterminated_string_is_none(self):
        assert BM.close_json_prefix('[{"a": "unfinish') is None

    def test_mismatched_bracket_is_none(self):
        assert BM.close_json_prefix("[}") is None


class TestClientSideStop:
    """A server that misses a stop string must not hand the harness invented turns."""

    def _complete(self, wire, text, finish_reason, server_stop_limit=None, sent=None):
        defaults = BM.WIRE_DEFAULTS[wire]
        server = BM.BaseModelServer.__new__(BM.BaseModelServer)
        cfg = dict(
            wire=wire,
            tool_definitions_json=None,
            extra_body={},
            openai_model="m",
            max_tokens=1024,
            temperature=0.6,
            server_stop_limit=server_stop_limit,
        )
        object.__setattr__(
            server,
            "config",
            type("C", (), cfg | dict(top_p=None, stream=False, debug=False, render_assistant_text=False))(),
        )
        server._steer, server._primer, server._prefill = defaults["steer"], defaults["primer"], defaults["prefill"]
        server._stop = list(defaults["stop"])
        server._semaphore = asyncio.Semaphore(1)

        async def create_completion(**kwargs):
            if sent is not None:
                sent.update(kwargs)
            return {"choices": [{"text": text, "finish_reason": finish_reason}], "usage": {}}

        server._client = SimpleNamespace(create_completion=create_completion)
        generated, _usage, finish = asyncio.run(server._complete([{"role": "user", "content": "task"}], {}))
        return generated.removeprefix(defaults["prefill"]), finish

    def test_server_stop_limit_sends_fewer_but_cuts_on_all(self):
        # vLLM >= 0.31 rejects more than four stop strings: the fifth fence marker is only cut client-side.
        sent = {}
        text = "ls\n```\nAssistant (tool call): [{...}]"
        assert self._complete("fence", text, "length", server_stop_limit=4, sent=sent) == ("ls\n```", "stop")
        assert sent["stop"] == BM.DEFAULT_STOP and len(BM.FENCE_STOP) == 5

    def test_without_a_limit_the_whole_stop_list_is_sent(self):
        sent = {}
        self._complete("fence", "ls\n```", "stop", sent=sent)
        assert sent["stop"] == BM.FENCE_STOP

    def test_leaked_role_marker_ends_the_turn(self):
        # Seen from a server that ignored "\nUser:" after a fence: a whole invented exchange.
        leaked = "ls\n```\nUser: [Execution results]\nAssistant: Here are the files\n```mswea_bash_command\ncat x\n```"
        assert self._complete("backticks", leaked, "length") == ("ls\n```", "stop")

    def test_earliest_stop_wins(self):
        assert self._complete("backticks", "a\nAssistant: b\nUser: c", "length") == ("a", "stop")

    def test_clean_completion_is_untouched(self):
        assert self._complete("backticks", "ls\n```", "stop") == ("ls\n```", "stop")
        assert self._complete("backticks", "cat big_file", "length") == ("cat big_file", "length")

    def test_function_calling_sends_no_stops_so_nothing_is_cut(self):
        # Tool-call JSON routinely contains "\nUser:"-like text; that wire has no stop list.
        call = 'function": {"name": "bash", "arguments": "{\\"command\\": \\"ls\\"}"}}]\nUser: invented'
        assert "\nUser:" in call
        assert self._complete("function_calling", call, "stop") == (call, "stop")


class TestFunctionCallingWire:
    TOOLS = '[{"type": "function", "function": {"name": "bash"}}]'

    def _server(self, **overrides):
        # Build the prompt without constructing the web server: mirror
        # model_post_init's wire resolution on a bare object.
        cfg = dict(wire="function_calling", tool_definitions_json=self.TOOLS, render_assistant_text=False) | overrides
        defaults = BM.WIRE_DEFAULTS[cfg["wire"]]
        server = BM.BaseModelServer.__new__(BM.BaseModelServer)
        object.__setattr__(server, "config", type("C", (), cfg)())
        server._steer, server._primer, server._prefill = defaults["steer"], defaults["primer"], defaults["prefill"]
        server._stop = list(defaults["stop"])
        return server

    def test_stop_list_is_off_on_function_calling(self):
        # INVERTS vs backticks: tool-call JSON routinely contains "\nUser:"-like text.
        assert BM.WIRE_DEFAULTS["function_calling"]["stop"] == []
        assert BM.WIRE_DEFAULTS["backticks"]["stop"] == BM.DEFAULT_STOP

    def test_prompt_order_is_header_transcript_steer_primer_prefill(self):
        prompt = self._server().build_prompt([{"role": "user", "content": "task"}])
        assert prompt == (
            f"\nTool definitions:\n{self.TOOLS}\n\n"
            "\nUser: task" + BM.BASH_TOOL_STEER + "\nAssistant (tool call): " + '[{"'
        )

    def test_steer_names_app_root_and_bash_tool(self):
        assert "/app" in BM.BASH_TOOL_STEER and "`bash`" in BM.BASH_TOOL_STEER
        assert "/testbed" not in BM.BASH_TOOL_STEER

    def test_assistant_tool_call_turn_renders_calls_only(self):
        calls = [{"id": "c", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]
        rendered = BM.render_transcript([{"role": "assistant", "content": "ignored prose", "tool_calls": calls}])
        assert rendered.startswith("\nAssistant (tool call): [")
        assert "ignored prose" not in rendered

    def test_assistant_text_renders_before_its_calls_when_enabled(self):
        calls = [{"id": "c", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]
        message = {"role": "assistant", "content": " Found it; now edit. ", "tool_calls": calls}
        assert BM.render_transcript([message], assistant_text=True) == (
            "\nAssistant: Found it; now edit." + BM.render_transcript([message])
        )

    def test_assistant_text_flag_skips_turns_without_text(self):
        calls = [{"id": "c", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]
        for content in (None, "", "  \n", [{"type": "output_text", "text": ""}]):
            message = {"role": "assistant", "content": content, "tool_calls": calls}
            assert BM.render_transcript([message], assistant_text=True) == BM.render_transcript([message])

    def test_assistant_text_flag_leaves_the_primer_on_the_tool_call_line(self):
        calls = [{"id": "c", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]
        messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "look", "tool_calls": calls}]
        prompt = self._server(render_assistant_text=True).build_prompt(messages)
        assert "\nAssistant: look\nAssistant (tool call): [" in prompt
        assert prompt.endswith(BM.BASH_TOOL_STEER + "\nAssistant (tool call): " + '[{"')
        assert "look" not in self._server().build_prompt(messages)

    def test_tool_calls_render_in_litellm_key_order(self):
        # The reference bridge rendered calls as mini re-sent them, i.e. after
        # litellm's re-serialization -- not in the order the trace stores.
        calls = [{"id": "c", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]
        assert BM.render_transcript([{"role": "assistant", "tool_calls": calls}]) == (
            '\nAssistant (tool call): [{"function": {"arguments": "{\\"command\\": \\"ls\\"}", "name": "bash"}, '
            '"id": "c", "type": "function"}]'
        )

    def test_tool_names_select_the_generic_parser(self):
        raw = '[{"name": "api_search", "arguments": {"query": "q"}}, {"name": "bash", "arguments": {"command": "ls"}}]'
        generic = self._server(tool_names=["api_search"], max_tool_calls_per_turn=8)
        assert generic._parse_calls(raw) == [{"name": "api_search", "arguments": {"query": "q"}}]
        # Unset, the wire stays mini-swe-agent's: bash only.
        bash_only = self._server(tool_names=None, max_tool_calls_per_turn=3)
        assert bash_only._parse_calls(raw) == [{"name": "bash", "arguments": {"command": "ls"}}]

    def test_truncation_reaches_the_generic_parser(self):
        raw = '[{"name": "api_search", "arguments": {"query": "a"}}, {"name": "api_search", "arguments": {"query": "b"'
        server = self._server(tool_names=["api_search"], max_tool_calls_per_turn=8)
        assert len(server._parse_calls(raw)) == 2
        assert server._parse_calls(raw, truncated=True) == [{"name": "api_search", "arguments": {"query": "a"}}]


@pytest.fixture
def configured_server(monkeypatch):
    """Construct a configured model with a mocked completion transport."""
    backend = SimpleNamespace(create_completion=AsyncMock())
    create_client = MagicMock(return_value=backend)
    monkeypatch.setattr(BM, "NeMoGymAsyncOpenAI", create_client)

    def create(**overrides):
        """Initialize the real server and capture its outgoing backend requests."""
        config = BM.BaseModelServerConfig(
            host="127.0.0.1",
            port=8000,
            entrypoint="app.py",
            name="model",
            openai_base_url="http://127.0.0.1:9000/v1",
            openai_api_key="test-key",
            openai_model="base",
            max_tokens=64,
            temperature=0.6,
            top_p=0.8,
            max_concurrent_requests=2,
            extra_body={"seed": 42},
            **overrides,
        )
        server = BM.BaseModelServer(config=config, server_client=MagicMock(spec=ServerClient))
        create_client.assert_called_once_with(
            base_url=config.openai_base_url,
            api_key=config.openai_api_key,
            request_timeout_seconds=config.request_timeout_seconds,
            max_connection_retries=config.max_connection_retries,
            connection_retry_timeout_s=config.connection_retry_timeout_s,
        )
        assert server._semaphore._value == 2
        return server, backend

    return create


@pytest.mark.parametrize("api", ["responses", "chat_completions"])
@pytest.mark.parametrize("wire", ["backticks", "function_calling"])
@pytest.mark.parametrize("finish", ["stop", "length"])
def test_configured_model_adapters(configured_server, api, wire, finish):
    """Exercise initialization, sampling, typed output, tool calls, usage and truncation."""
    server, backend = configured_server(wire=wire)
    generated = "ls\n```" if wire == "backticks" else 'name": "bash", "arguments": {"command": "ls"}}]'
    backend.create_completion.return_value = {
        "choices": [{"text": generated, "finish_reason": finish}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }
    messages = [{"role": "user", "content": "task"}]
    if api == "responses":
        body = BM.NeMoGymResponseCreateParamsNonStreaming.model_validate(
            {
                "input": messages,
                "temperature": 0.0,
                "top_p": 0.4,
                "max_output_tokens": 23,
            }
        )
    else:
        body = BM.NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
            {
                "model": "requested-model",
                "messages": messages,
                "temperature": 0.0,
                "top_p": 0.4,
                "max_tokens": 23,
            }
        )
    result = asyncio.run(getattr(server, api)(body))
    expected = {"model": "base", "max_tokens": 23, "temperature": 0.0, "top_p": 0.4, "seed": 42}
    defaults = BM.WIRE_DEFAULTS[wire]
    expected["prompt"] = "\nUser: task" + defaults["steer"] + defaults["primer"] + defaults["prefill"]
    if wire == "backticks":
        expected["stop"] = list(BM.DEFAULT_STOP)
    backend.create_completion.assert_awaited_once_with(**expected)
    assert result.model == "base"
    if api == "responses":
        assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.total_tokens) == (11, 7, 18)
        assert result.status == ("incomplete" if finish == "length" else "completed")
        if finish == "length":
            assert result.incomplete_details.reason == "max_output_tokens"
        else:
            assert result.incomplete_details is None
        if wire == "function_calling":
            assert (result.output[0].type, result.output[0].name) == ("function_call", "bash")
            assert json.loads(result.output[0].arguments) == {"command": "ls"}
            assert result.output[0].call_id
        else:
            assert result.output[0].content[0].text == BM.DEFAULT_PREFILL + generated
    else:
        assert (result.usage.prompt_tokens, result.usage.completion_tokens, result.usage.total_tokens) == (11, 7, 18)
        choice = result.choices[0]
        assert choice.finish_reason == ("tool_calls" if wire == "function_calling" else finish)
        if wire == "function_calling":
            call = choice.message.tool_calls[0]
            assert call.function.name == "bash"
            assert json.loads(call.function.arguments) == {"command": "ls"}
            assert call.id and choice.message.content is None
        else:
            assert choice.message.content == BM.DEFAULT_PREFILL + generated


def test_configured_wire_overrides_and_sampling_defaults(configured_server):
    """Explicit stops and custom prompt fields override function-calling defaults."""
    server, backend = configured_server(
        wire="function_calling",
        steer="STEER",
        primer="PRIMER",
        prefill="PREFILL",
        stop=["HALT"],
        tool_definitions_json="TOOLS",
    )
    backend.create_completion.return_value = {"choices": [{"text": "plain reply", "finish_reason": "stop"}]}
    result = asyncio.run(
        server.responses(
            BM.NeMoGymResponseCreateParamsNonStreaming.model_validate(
                {
                    "input": [{"role": "user", "content": "task"}],
                }
            )
        )
    )
    backend.create_completion.assert_awaited_once_with(
        model="base",
        prompt="\nTool definitions:\nTOOLS\n\n\nUser: taskSTEERPRIMERPREFILL",
        max_tokens=64,
        temperature=0.6,
        top_p=0.8,
        seed=42,
        stop=["HALT"],
    )
    assert result.output[0].content[0].text == "PREFILLplain reply"
    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.total_tokens) == (0, 0, 0)


@pytest.mark.parametrize(
    "module_name,worker", [("base_model_worker", True), ("__mp_main__", True), ("base_model_regular", False)]
)
def test_multiworker_import_exports_app(monkeypatch, module_name, worker):
    """Import the entrypoint as a worker and expose its FastAPI application."""
    from fastapi import FastAPI

    from nemo_gym.models import SimpleResponsesAPIModel
    from nemo_gym.utils import server_process

    app = FastAPI()
    start = MagicMock(return_value=app)
    monkeypatch.setenv(server_process.IS_NEMO_GYM_FASTAPI_WORKER_KEY_NAME, "1" if worker else "0")
    monkeypatch.setenv(
        server_process.IS_NEMO_GYM_FASTAPI_ENTRYPOINT_KEY_NAME, "responses_api_models/base_model/app.py"
    )
    monkeypatch.setattr(SimpleResponsesAPIModel, "run_webserver", start)
    worker_module = _load(module_name, Path(__file__).parent.parent / "app.py")
    if worker and module_name != "__mp_main__":
        assert worker_module.app is app
        start.assert_called_once_with()
    else:
        assert not hasattr(worker_module, "app")
        start.assert_not_called()


def test_the_endpoint_call_is_unbounded_unless_bounds_are_configured(configured_server) -> None:
    configured_server()  # the fixture asserts the client got exactly the configured values

    config_defaults = BM.BaseModelServerConfig.model_fields
    assert config_defaults["request_timeout_seconds"].default is None
    assert config_defaults["max_connection_retries"].default is None
    assert config_defaults["connection_retry_timeout_s"].default is None


def test_configured_bounds_reach_the_client(configured_server) -> None:
    server, _ = configured_server(
        request_timeout_seconds=30.0, max_connection_retries=3, connection_retry_timeout_s=15.0
    )

    assert server.config.request_timeout_seconds == 30.0
    assert server.config.max_connection_retries == 3
    assert server.config.connection_retry_timeout_s == 15.0


@pytest.mark.parametrize("field", ["request_timeout_seconds", "max_connection_retries", "connection_retry_timeout_s"])
def test_a_bound_of_zero_is_rejected(configured_server, field: str) -> None:
    with pytest.raises(ValueError):
        configured_server(**{field: 0})


def test_forwarding_the_effort_of_a_messages_request_is_refused(configured_server) -> None:
    # /v1/completions has no reasoning_effort, so the forwarded effort would be dropped silently.
    with pytest.raises(ValueError, match="forward_anthropic_reasoning_effort is not supported: .*/v1/completions"):
        configured_server(forward_anthropic_reasoning_effort=True)


class TestFenceWire:
    """Terminal-Bench: function-calling traces read tool-free, each call shown as a ```bash fence."""

    def _server(self, **overrides):
        cfg = (
            dict(
                wire="fence",
                tool_definitions_json=None,
                max_tool_calls_per_turn=3,
                tool_names=None,
                render_assistant_text=False,
                stream=False,
                openai_model="m",
            )
            | overrides
        )
        defaults = BM.WIRE_DEFAULTS[cfg["wire"]]
        server = BM.BaseModelServer.__new__(BM.BaseModelServer)
        object.__setattr__(server, "config", type("C", (), cfg)())
        server._steer, server._primer, server._prefill = defaults["steer"], defaults["primer"], defaults["prefill"]
        server._stop = list(defaults["stop"])
        return server

    @staticmethod
    def _call(arguments):
        return {"id": "c", "type": "function", "function": {"name": "bash", "arguments": arguments}}

    def test_tool_calls_render_as_fences_after_the_prose(self):
        message = {
            "role": "assistant",
            "content": "Checking first.\n",
            "tool_calls": [self._call('{"command": "ls -la"}'), self._call('{"command": "pwd"}')],
        }
        assert BM.render_transcript([message], fence=True) == (
            "\nAssistant: Checking first.\n\n```bash\nls -la\n```\n\n```bash\npwd\n```"
        )

    def test_a_call_without_prose_is_the_fence_alone(self):
        rendered = BM.render_transcript(
            [{"role": "assistant", "content": "", "tool_calls": [self._call('{"command": "ls"}')]}], fence=True
        )
        assert rendered == "\nAssistant: ```bash\nls\n```"

    def test_twice_encoded_arguments_still_render_the_command(self):
        twice = '"{\\"command\\": \\"ls\\"}"'
        assert BM.bash_command_of(twice) == "ls"

    def test_arguments_the_harness_could_not_parse_render_an_empty_fence(self):
        # Strict JSON, as the harness parsed the call: a raw newline inside a string never ran.
        assert BM.bash_command_of('{"command": "a\nb"}') is None
        rendered = BM.render_transcript(
            [{"role": "assistant", "content": None, "tool_calls": [self._call('{"command": "a\nb"}')]}], fence=True
        )
        assert rendered == "\nAssistant: ```bash\n\n```"

    def test_prompt_is_transcript_steer_primer_prefill_with_no_tool_block(self):
        prompt = self._server().build_prompt([{"role": "user", "content": "task"}])
        assert prompt == "\nUser: task" + BM.FENCE_STEER + "\nAssistant: " + "```bash\n"

    def test_stop_list_is_the_reference_five(self):
        assert BM.WIRE_DEFAULTS["fence"]["stop"] == BM.DEFAULT_STOP + ["\nAssistant (tool call):"]

    def test_the_first_fence_is_the_action(self):
        calls = self._server()._parse_calls("```bash\necho one\n```\nand then\n```bash\necho two\n```")
        assert calls == [{"name": "bash", "arguments": {"command": "echo one"}}]

    def test_no_fence_or_an_empty_command_is_no_action(self):
        server = self._server()
        assert server._parse_calls("```bash\nls") == []
        assert server._parse_calls("```bash\n  \n```") == []

    def test_chat_reply_keeps_the_text_beside_the_call(self):
        server = self._server()

        async def complete(messages, body):
            return "```bash\nls\n```\nDone.", {}, "stop"

        object.__setattr__(server, "_complete", complete)
        reply = asyncio.run(
            server.chat_completions(
                BM.NeMoGymChatCompletionCreateParamsNonStreaming(
                    model="m", messages=[{"role": "user", "content": "t"}]
                )
            )
        )
        message = reply.choices[0].message
        assert message.content == "```bash\nls\n```\nDone."
        assert message.tool_calls[0].function.arguments == '{"command": "ls"}'


class TestStreamedCompletion:
    """`stream`: read the completion as it is generated and stop at the first stop string."""

    def _server(self, lines):
        server = TestFenceWire()._server(stream=True)
        closed, sent = [], {}

        async def content():
            for line in lines:
                yield line.encode()

        response = SimpleNamespace(ok=True, status=200, content=content(), close=lambda: closed.append(True))

        async def request(**kwargs):
            sent.update(kwargs["json"])
            return response

        async def raise_for_status(response, request_kwargs):
            return None

        server._client = SimpleNamespace(_request=request, _raise_for_status=raise_for_status, base_url="http://x/v1")
        return server, sent, closed

    @staticmethod
    def _chunk(text, finish=None):
        return "data: " + json.dumps({"choices": [{"text": text, "finish_reason": finish}]}) + "\n"

    def test_a_stop_string_split_across_chunks_ends_the_read(self):
        server, sent, closed = self._server(
            [self._chunk("ls\n```\nTool"), self._chunk(" Result: invented"), self._chunk("never read")]
        )
        text, usage, finish = asyncio.run(server._stream_completion({"prompt": "p"}))
        assert (text, finish, usage["completion_tokens"]) == ("ls\n```", "stop", 2)
        assert sent["stream"] is True and closed == [True]

    def test_done_ends_a_completion_with_no_stop_string(self):
        server, _, _ = self._server([self._chunk("ls\n```", "length"), "data: [DONE]\n"])
        text, _, finish = asyncio.run(server._stream_completion({"prompt": "p"}))
        assert (text, finish) == ("ls\n```", "length")

    def test_a_stream_that_just_ends_is_an_endpoint_failure(self):
        server, _, _ = self._server([self._chunk("ls")])
        with pytest.raises(ConnectionError):
            asyncio.run(server._stream_completion({"prompt": "p"}))
