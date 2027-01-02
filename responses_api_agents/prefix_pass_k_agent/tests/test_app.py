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

"""Wire-level tests for the prefix pass@K agent.

These cover the details that fail SILENTLY rather than loudly: an action that
does not parse, or an observation whose shape differs from the captured
harness, both leave a rollout that looks like a weak model instead of a broken
replay.
"""

import asyncio
import copy
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from nemo_gym.sandbox import DirectSandboxConnection, SandboxAccess
from nemo_gym.sandbox.providers.base import SandboxExecResult
from nemo_gym.server_utils import SESSION_ID_KEY


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AGENT = _load("prefix_pass_k_agent_app", Path(__file__).parent.parent / "app.py")


class TestParseAction:
    def test_single_fence_returns_command(self):
        content = "THOUGHT: look around\n\n```mswea_bash_command\nls -la\n```"
        assert AGENT.parse_action(content) == "ls -la"

    def test_multiline_command_preserved(self):
        content = "```mswea_bash_command\ncd /testbed && python -c 'x=1\nprint(x)'\n```"
        assert AGENT.parse_action(content) == "cd /testbed && python -c 'x=1\nprint(x)'"

    def test_zero_fences_is_none(self):
        assert AGENT.parse_action("THOUGHT: I will think some more.") is None

    def test_two_fences_is_none(self):
        # The harness requires EXACTLY one action; two is a format error, not a
        # licence to pick the first.
        content = "```mswea_bash_command\nls\n```\nthen\n```mswea_bash_command\npwd\n```"
        assert AGENT.parse_action(content) is None

    def test_malformed_fence_is_none(self):
        # Observed in real traces: the model wrote ```mswea_bash_command] and
        # mini-swe-agent replied "Expected exactly 1 action, found 0". The
        # parser must AGREE with the harness, not be more lenient.
        content = "THOUGHT: go\n\n```mswea_bash_command]\ncd /testbed && grep -rn qop requests\n```"
        assert AGENT.parse_action(content) is None

    def test_empty_command_is_none(self):
        assert AGENT.parse_action("```mswea_bash_command\n\n```") is None


class TestRenderObservation:
    def test_short_output_inline(self):
        assert AGENT.render_observation(0, "hello\n") == "<returncode>0</returncode>\n<output>\nhello\n</output>"

    def test_nonzero_returncode_preserved(self):
        assert "<returncode>2</returncode>" in AGENT.render_observation(2, "boom")

    def test_empty_output_still_well_formed(self):
        assert AGENT.render_observation(0, "") == "<returncode>0</returncode>\n<output>\n</output>"

    def test_long_output_elided_with_head_and_tail(self):
        output = "A" * 4000 + "B" * 8000 + "C" * 4000  # 16000 chars
        rendered = AGENT.render_observation(0, output)
        assert "<warning>" in rendered
        assert "<elided_chars>\n6000 characters elided\n</elided_chars>" in rendered
        assert rendered.count("A") >= 4000  # head retained
        assert rendered.count("C") >= 4000  # tail retained
        assert "<output>" not in rendered  # elided form replaces the plain block

    def test_boundary_just_under_limit_is_inline(self):
        rendered = AGENT.render_observation(0, "x" * (AGENT.OBSERVATION_LIMIT - 1))
        assert "<warning>" not in rendered


class TestFormatErrorObservation:
    def test_reports_action_count(self):
        assert "found 0." in AGENT.format_error_observation(0)
        assert "found 2." in AGENT.format_error_observation(2)

    def test_matches_captured_harness_opening(self):
        # The captured traces open with exactly this text.
        assert AGENT.format_error_observation(0).startswith("Format error:\n\n<error>\nExpected exactly 1 action,")


class TestFenceAgreesWithDatasetBuilder:
    def test_agent_and_prepare_use_the_same_pattern(self):
        # The builder decides what counts as a replayable action and the agent
        # replays it. If these drift, the prefix stops matching the trajectory.
        prepare_src = (
            Path(__file__).parent.parent.parent.parent / "benchmarks" / "prefix_pass_k" / "prepare.py"
        ).read_text()
        assert f'ACTION_FENCE = re.compile(r"{AGENT.ACTION_FENCE.pattern}", re.DOTALL)' in prepare_src


class TestSubmitSentinel:
    def test_sentinel_matches_prompt_contract(self):
        # The task prompt instructs the model to submit by echoing this string.
        assert AGENT.SUBMIT_SENTINEL == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


# --- function-calling wire -----------------------------------------------------
# Fixtures are synthetic on purpose: the DeepSWE traces are evaluation-only and
# must not be copied into the repo.


class TestRenderToolObservation:
    """Expected strings are mini.yaml's observation_template rendered by Jinja on
    the same inputs. Its `tojson` is HTML-safe: ASCII-only, with <, >, & and '
    escaped, which plain json.dumps does not do."""

    def test_short_output_is_html_safe_ascii_json(self):
        assert AGENT.render_tool_observation(0, "a <b> & 'c' é\n") == (
            '{\n  "returncode": 0,\n  "output": "a \\u003cb\\u003e \\u0026 \\u0027c\\u0027 \\u00e9\\n"\n}'
        )

    def test_timeout_info_rides_on_the_last_field_line(self):
        info = "An error occurred while executing the command: Command 'sleep 40' timed out after 30 seconds"
        assert AGENT.render_tool_observation(-1, "partial\n", info) == (
            '{\n  "returncode": -1,\n  "output": "partial\\n", "exception_info": "An error occurred while '
            'executing the command: Command \\u0027sleep 40\\u0027 timed out after 30 seconds"\n}'
        )

    def test_long_output_elided_to_head_and_tail(self):
        rendered = AGENT.render_tool_observation(1, "x" * 6000 + "y" * 6000)
        assert json.loads(rendered) == {
            "returncode": 1,
            "output_head": "x" * 5000,
            "output_tail": "y" * 5000,
            "elided_chars": 2000,
            "warning": "Output too long.",
        }
        assert rendered.endswith('"warning": "Output too long."\n}')


class TestIsSubmission:
    def test_sentinel_alone_on_first_line_of_clean_exit(self):
        assert AGENT.is_submission(0, "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n")

    def test_leading_whitespace_tolerated(self):
        assert AGENT.is_submission(0, "\n  COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nrest")

    def test_nonzero_exit_is_not_a_submission(self):
        assert not AGENT.is_submission(1, "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n")

    def test_sentinel_further_down_is_not_a_submission(self):
        # e.g. a grep over a file that mentions it
        assert not AGENT.is_submission(0, "notes.md:3:\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n")


def _call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class TestToolCallCommands:
    def test_every_bash_call_in_order_with_its_id(self):
        calls = [_call("a", "bash", '{"command": "ls"}'), _call("b", "bash", '{"command": "pwd"}')]
        assert AGENT.tool_call_commands(calls) == [("a", "ls"), ("b", "pwd")]

    def test_unusable_calls_are_skipped(self):
        calls = [
            _call("a", "python", '{"command": "x"}'),
            _call("b", "bash", "{not json"),
            _call("c", "bash", '{"command": "  "}'),
            _call("d", "", '{"command": "ls"}'),  # blank placeholder left by some gateways
        ]
        assert AGENT.tool_call_commands(calls) == []


def _bare_agent(**config):
    """The agent without its web server: enough for the methods under test."""
    defaults = dict(
        wire="function_calling",
        exec_env={},
        interpreter=None,
        step_timeout=30,
        max_forwards=3,
        replay_through_target=False,
        handover="target",
        handover_fraction=0.5,
        forward_budget=None,
        relay=False,
        tool_definitions_json=None,
        tool_executor="sandbox",
        on_unparsed_forward="resample",
        replay_assistant_text=False,
        remove_images=False,
        setup_command=None,
        tool_accesses=[],
        agent_context_root=None,
        debug=False,
        model_server=SimpleNamespace(name="policy_model"),
        outcome_policy=AGENT._default_commit_outcome_policy(),
    )
    agent = AGENT.PrefixPassKAgent.__new__(AGENT.PrefixPassKAgent)
    object.__setattr__(agent, "config", SimpleNamespace(**(defaults | config)))
    return agent


def _sandbox_turn(agent, request, body, sandbox):
    """One session turn through `sandbox`: replay the row's prefix (carried here on request state) and hand over.

    Returns (response, stats), as the session's `responses` gets them from `_run_turn`.
    """
    spec = (getattr(request.state, "_ng_prefix_pass_k_row", None) or {}).get("prefix_pass_k") or {}
    return asyncio.run(agent._run_turn(request, body, sandbox, spec, agent._max_forwards(spec)))


# What an Environment Server lends a sandbox session.
SANDBOX_ACCESS = SandboxAccess(
    connection=DirectSandboxConnection(provider_config_ref="sandbox", descriptor={"sandbox_id": "sb"}),
    workdir="/testbed",
)


def _result(stdout="", stderr=None, return_code=0, error_type=None):
    return SimpleNamespace(stdout=stdout, stderr=stderr, return_code=return_code, error_type=error_type)


class FakeSandbox:
    def __init__(self, *results):
        self.results = list(results)
        self.commands = []

    async def exec(self, command, timeout_s=None):
        self.commands.append(command)
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
class TestExecWrapper:
    """Run the wrapped command through a real bash, as the sandbox shell would."""

    def _run(self, agent, command):
        # PATH only. An inherited POSIXLY_CORRECT, or an exported SHELLOPTS with
        # `posix`, puts bash in POSIX mode, where a non-interactive shell never
        # reads BASH_ENV. CI passes its job's environment into the test container
        # (`srun --export=ALL`), and this test failed there exactly that way.
        return subprocess.run(
            ["bash", "-c", agent._wrap(command)], capture_output=True, text=True, env={"PATH": os.environ["PATH"]}
        )

    def test_interpreter_sources_bash_env_and_merges_stderr(self, tmp_path):
        bashrc = tmp_path / "bashrc"
        bashrc.write_text("export FROM_BASHRC=yes\n")
        agent = _bare_agent(exec_env={"BASH_ENV": str(bashrc), "PAGER": "cat"}, interpreter=["bash", "-c"])
        result = self._run(agent, "echo $FROM_BASHRC $PAGER; echo err >&2; echo done; exit 3")
        assert (result.stdout, result.stderr, result.returncode) == ("yes cat\nerr\ndone\n", "", 3)

    def test_quotes_heredocs_and_trailing_comments_survive(self):
        agent = _bare_agent(interpreter=["bash", "-c"])
        result = self._run(agent, "cat <<'EOF'\nit's \"quoted\" $HOME\nEOF\n# trailing comment")
        assert result.stdout == 'it\'s "quoted" $HOME\n'

    def test_without_interpreter_stderr_is_still_merged(self):
        agent = _bare_agent(exec_env={"LANG": "C.UTF-8"})
        result = self._run(agent, "echo $LANG; echo err >&2")
        assert (result.stdout, result.stderr) == ("C.UTF-8\nerr\n", "")


class TestRun:
    """What the sandbox returns is not what the harness showed; `_run` translates."""

    def test_sandbox_status_text_is_not_output(self):
        # OpenSandbox reports a nonzero exit as stderr="exit status 1"; the
        # harness never showed that under a grep that matched nothing.
        sandbox = FakeSandbox(_result(stdout="", stderr="exit status 1", return_code=1))
        assert asyncio.run(_bare_agent()._run(sandbox, "grep -r nope .")) == (1, "", None)

    def test_kill_at_the_timeout_reads_as_a_timeout(self):
        # OpenSandbox does not type timeouts: rc -1 and "signal: killed".
        sandbox = FakeSandbox(_result(stdout="partial\n", stderr="signal: killed", return_code=-1))
        assert asyncio.run(_bare_agent(step_timeout=0)._run(sandbox, "sleep 40")) == (
            -1,
            "partial\n",
            "An error occurred while executing the command: Command 'sleep 40' timed out after 0 seconds",
        )

    def test_early_kill_is_not_a_timeout(self):
        sandbox = FakeSandbox(_result(stderr="signal: killed", return_code=-1))
        assert asyncio.run(_bare_agent(step_timeout=3600)._run(sandbox, "kill -9 $$")) == (-1, "", None)

    @pytest.mark.parametrize("return_code", [-1, 124])
    def test_typed_timeout_quotes_the_raw_command(self, return_code: int) -> None:
        sandbox = FakeSandbox(_result(return_code=return_code, error_type="timeout"))
        _, _, info = asyncio.run(_bare_agent(exec_env={"PAGER": "cat"})._run(sandbox, "make test"))
        assert info.endswith("Command 'make test' timed out after 30 seconds")


class TestFunctionCallingReplay:
    def test_multi_call_turn_runs_every_call_and_gauges_fidelity(self):
        agent = _bare_agent()
        sandbox = FakeSandbox(_result(stdout="hi\n"))
        calls = [_call("a", "bash", '{"command": "echo hi"}'), _call("b", "bash", '{"command": "echo hi"}')]
        step = {
            "tool_calls": calls,
            "captured_observations": [AGENT.render_tool_observation(0, "hi\n"), "something else"],
        }
        messages, stats = [], {"prefix_observations_compared": 0, "prefix_observations_identical": 0}
        assert asyncio.run(agent._replay_step(sandbox, messages, step, stats)) is False
        assert len(sandbox.commands) == 2
        assert [m["role"] for m in messages] == ["assistant", "tool", "tool"]
        assert [m.get("tool_call_id") for m in messages[1:]] == ["a", "b"]
        assert stats == {"prefix_observations_compared": 2, "prefix_observations_identical": 1}

    def test_replay_override_runs_what_completed_and_shows_the_capture(self):
        # A captured timeout cut this command short; finishing it would change
        # the repository, so only the completed part runs.
        agent = _bare_agent()
        sandbox = FakeSandbox(_result(stdout="Saved working directory\n"))
        timeout_obs = '{\n  "returncode": -1,\n  "output": "Saved working directory\\n", "exception_info": "..."\n}'
        step = {
            "tool_calls": [_call("a", "bash", '{"command": "git stash && slow; git stash pop"}')],
            "captured_observations": [timeout_obs],
            "replay_commands": {"a": "git stash && slow"},
        }
        messages, stats = [], {"prefix_observations_compared": 0, "prefix_observations_identical": 0}
        asyncio.run(agent._replay_step(sandbox, messages, step, stats))
        assert len(sandbox.commands) == 1 and sandbox.commands[0].endswith("git stash && slow")
        assert messages[-1] == {"role": "tool", "tool_call_id": "a", "content": timeout_obs}
        assert stats["prefix_observations_compared"] == 0

    def test_unparseable_forward_is_resampled_from_the_same_transcript(self):
        # The reference bridge answers an unparseable generation with a 502 and
        # mini retries the identical request: the failed forward is spent, and
        # the next sample sees exactly the transcript the failed one saw.
        agent = _bare_agent()
        sandbox = FakeSandbox(_result(stdout="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"))
        submit = _call("c", "bash", '{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}')
        replies = iter([({"content": '[{"name": "bash", "argu'}, "length"), ({"tool_calls": [submit]}, "tool_calls")])
        seen = []

        async def fake_generate_chat(request, messages, body):
            seen.append(copy.deepcopy(messages))
            return next(replies)

        object.__setattr__(agent, "_generate_chat", fake_generate_chat)
        request = SimpleNamespace(
            session={SESSION_ID_KEY: "s"},
            state=SimpleNamespace(_ng_prefix_pass_k_row={"prefix_pass_k": {"target_turn": 1, "prefix": []}}),
        )
        body = SimpleNamespace(
            # As Responses input items arrive: chat completions rejects `type`/`phase`.
            input=[{"role": "user", "content": "task", "type": "message", "phase": None}],
            model=None,
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
        )
        _, stats = _sandbox_turn(agent, request, body, sandbox)

        assert seen[0] == seen[1] == [{"role": "user", "content": "task"}]
        assert (stats["forwards"], stats["unparsed_forwards"], stats["truncated_forwards"]) == (2, 1, 1)
        assert stats["submitted"] is True
        # Both forwards are kept, the unparseable one included, so the rollout replays without the model.
        assert stats["candidate_turns"] == [
            {"content": '[{"name": "bash", "argu', "tool_calls": None, "finish_reason": "length"},
            {"content": None, "tool_calls": [submit], "finish_reason": "tool_calls"},
        ]

    def test_relay_answers_a_reply_without_a_tool_call_as_mini_does(self):
        # A post-trained model is relayed mini's own request, and mini keeps a
        # reply with no tool call and answers it with its tool-call error.
        agent = _bare_agent(relay=True)
        sandbox = FakeSandbox(_result(stdout="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"))
        submit = _call("c", "bash", '{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}')
        replies = iter(
            [
                ({"content": "Let me look first."}, "stop"),
                ({"content": "Submitting.", "tool_calls": [submit]}, "tool_calls"),
            ]
        )
        seen = []

        async def fake_generate_chat(request, messages, body):
            seen.append(copy.deepcopy(messages))
            return next(replies)

        object.__setattr__(agent, "_generate_chat", fake_generate_chat)
        request = SimpleNamespace(
            session={SESSION_ID_KEY: "s"},
            state=SimpleNamespace(_ng_prefix_pass_k_row={"prefix_pass_k": {"target_turn": 1, "prefix": []}}),
        )
        body = SimpleNamespace(
            input=[{"role": "user", "content": "task"}],
            model=None,
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
        )
        _, stats = _sandbox_turn(agent, request, body, sandbox)

        assert seen[1] == [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "Let me look first."},
            {"role": "user", "content": AGENT.tool_call_error_observation()},
        ]
        assert (stats["forwards"], stats["unparsed_forwards"], stats["submitted"]) == (2, 1, True)

    def test_relay_drops_the_thinking_a_chat_server_folds_into_the_reply(self):
        agent = _bare_agent(relay=True)
        sandbox = FakeSandbox(_result(stdout="ok\n"))
        look = _call("c1", "bash", '{"command": "ls"}')
        replies = iter(
            [({"content": "<think>the bug is in x</think>Checking.", "tool_calls": [look]}, "tool_calls")]
            + [({"content": "<think>still thinking</think>", "tool_calls": None}, "stop")] * 2
        )
        seen = []

        async def fake_generate_chat(request, messages, body):
            seen.append(copy.deepcopy(messages))
            return next(replies)

        object.__setattr__(agent, "_generate_chat", fake_generate_chat)
        request = SimpleNamespace(
            session={SESSION_ID_KEY: "s"},
            state=SimpleNamespace(_ng_prefix_pass_k_row={"prefix_pass_k": {"target_turn": 1, "prefix": []}}),
        )
        body = SimpleNamespace(
            input=[{"role": "user", "content": "task"}],
            model=None,
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
        )
        _, stats = _sandbox_turn(agent, request, body, sandbox)

        # What the model sees next carries the replies, never the thinking.
        assert seen[1][1] == {"role": "assistant", "content": "Checking.", "tool_calls": [look]}
        assert seen[2][3] == {"role": "assistant", "content": ""}
        # The record keeps the raw reply, so nothing is lost for analysis.
        assert stats["candidate_turns"][0]["content"].startswith("<think>")

    def test_relay_sends_the_tool_schema(self):
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
        posted = []

        async def post(**kwargs):
            posted.append(kwargs["json"])
            return SimpleNamespace()

        async def no_error(response):
            return None

        async def reply(response):
            return {"choices": [{"message": {"content": "", "tool_calls": []}, "finish_reason": "stop"}]}

        body = SimpleNamespace(model=None, temperature=None, top_p=None, max_output_tokens=None)
        request = SimpleNamespace(cookies={})
        for relay in (False, True):
            agent = _bare_agent(relay=relay, tool_definitions_json=json.dumps(tools))
            object.__setattr__(agent, "server_client", SimpleNamespace(post=post))
            object.__setattr__(agent, "url_path_for_request", lambda path, request: path)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(AGENT, "raise_for_status", no_error)
                patch.setattr(AGENT, "get_response_json", reply)
                asyncio.run(agent._generate_chat(request, [{"role": "user", "content": "task"}], body))
        # The bridge renders its own tool block; a chat server needs the schema in the request.
        assert "tools" not in posted[0]
        assert posted[1]["tools"] == tools

    def test_reasoning_is_not_part_of_the_reply(self):
        response = {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "m",
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "content": [{"type": "reasoning_text", "text": "maybe ```mswea_bash_command\nrm -rf /\n```"}],
                },
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "```mswea_bash_command\nls\n```", "annotations": []}],
                },
            ],
        }

        async def post(**kwargs):
            return SimpleNamespace()

        async def no_error(response):
            return None

        async def reply(response):
            return response_json

        response_json = response
        agent = _bare_agent(wire="backticks")
        object.__setattr__(agent, "server_client", SimpleNamespace(post=post))
        object.__setattr__(agent, "url_path_for_request", lambda path, request: path)
        body = SimpleNamespace(model_copy=lambda update: update)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(AGENT, "raise_for_status", no_error)
            patch.setattr(AGENT, "get_response_json", reply)
            text, _ = asyncio.run(agent._generate(SimpleNamespace(cookies={}), [], body))
        assert text == "```mswea_bash_command\nls\n```"

    def test_backticks_forwards_are_recorded(self):
        agent = _bare_agent(wire="backticks")
        sandbox = FakeSandbox(_result(stdout="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"))
        texts = iter(["no fence here", "```mswea_bash_command\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```"])

        async def fake_generate(request, messages, body):
            return next(texts), False

        object.__setattr__(agent, "_generate", fake_generate)
        request = SimpleNamespace(
            session={SESSION_ID_KEY: "s"},
            state=SimpleNamespace(_ng_prefix_pass_k_row={"prefix_pass_k": {"target_turn": 1, "prefix": []}}),
        )
        body = SimpleNamespace(
            input=[{"role": "user", "content": "task"}],
            model=None,
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
        )
        _, stats = _sandbox_turn(agent, request, body, sandbox)

        assert stats["candidate_turns"] == [
            {"content": "no fence here"},
            {"content": "```mswea_bash_command\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```"},
        ]
        assert (stats["forwards"], stats["unparsed_forwards"], stats["submitted"]) == (2, 1, True)

    def test_context_overflow_ends_the_rollout_on_the_prefix(self, monkeypatch):
        # A transcript past the model's context fails identically on every
        # retry, so the rollout stops and is graded on the prefix's state.
        agent = _bare_agent()
        sandbox = FakeSandbox(_result())
        posts = []

        async def post(**kwargs):
            posts.append(kwargs)
            return SimpleNamespace()

        async def overflowing(response):
            error = AGENT.ClientResponseError(request_info=None, history=(), status=500)
            error.response_content = b"This model's maximum context length is 128000 tokens. However, ..."
            raise error

        object.__setattr__(agent, "server_client", SimpleNamespace(post=post))
        monkeypatch.setattr(AGENT, "raise_for_status", overflowing)
        request = SimpleNamespace(
            session={SESSION_ID_KEY: "s"},
            cookies={},
            state=SimpleNamespace(_ng_prefix_pass_k_row={"prefix_pass_k": {"target_turn": 1, "prefix": []}}),
        )
        body = SimpleNamespace(
            input=[{"role": "user", "content": "task"}],
            model=None,
            temperature=None,
            top_p=None,
            max_output_tokens=None,
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
        )
        _, stats = _sandbox_turn(agent, request, body, sandbox)

        assert len(posts) == 1 and sandbox.commands == []
        assert (stats["forwards"], stats["context_overflow"], stats["unparsed_forwards"]) == (1, True, 0)

    def test_other_model_errors_still_fail_the_rollout(self, monkeypatch):
        # An outage must surface, not be scored as a quiet prefix-only 0.
        agent = _bare_agent()
        sandbox = FakeSandbox(_result())

        async def post(**kwargs):
            return SimpleNamespace()

        async def failing(response):
            error = AGENT.ClientResponseError(request_info=None, history=(), status=500)
            error.response_content = b"503 no active backend is ready for new requests"
            raise error

        object.__setattr__(agent, "server_client", SimpleNamespace(post=post))
        monkeypatch.setattr(AGENT, "raise_for_status", failing)
        request = SimpleNamespace(
            session={SESSION_ID_KEY: "s"},
            cookies={},
            state=SimpleNamespace(_ng_prefix_pass_k_row={"prefix_pass_k": {"target_turn": 1, "prefix": []}}),
        )
        body = SimpleNamespace(
            input=[{"role": "user", "content": "task"}],
            model=None,
            temperature=None,
            top_p=None,
            max_output_tokens=None,
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
        )
        with pytest.raises(AGENT.ClientResponseError):
            _sandbox_turn(agent, request, body, sandbox)


class TestBacktickContextOverflow:
    """The backticks wire ends a rollout whose transcript outgrows the model as the function-calling wire does."""

    @staticmethod
    def _refusal(content):
        async def refuse(response):
            error = AGENT.ClientResponseError(request_info=None, history=(), status=400)
            error.response_content = content
            raise error

        return refuse

    @staticmethod
    def _request():
        return SimpleNamespace(
            session={SESSION_ID_KEY: "s"},
            cookies={},
            state=SimpleNamespace(_ng_prefix_pass_k_row={"prefix_pass_k": {"target_turn": 1, "prefix": []}}),
        )

    @staticmethod
    def _body():
        return AGENT.NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "task"}])

    def test_context_overflow_ends_the_rollout(self, monkeypatch):
        agent = _bare_agent(wire="backticks", relay=True)
        sandbox = FakeSandbox(_result())
        posts = []

        async def post(**kwargs):
            posts.append(kwargs)
            return SimpleNamespace()

        object.__setattr__(agent, "server_client", SimpleNamespace(post=post))
        monkeypatch.setattr(
            AGENT, "raise_for_status", self._refusal(b"This model's maximum context length is 128000 tokens.")
        )
        _, stats = _sandbox_turn(agent, self._request(), self._body(), sandbox)

        assert len(posts) == 1 and sandbox.commands == []
        assert (stats["forwards"], stats["context_overflow"], stats["unparsed_forwards"]) == (1, True, 0)
        assert stats["candidate_turns"] == [{"context_overflow": True}]

    def test_other_model_errors_still_fail_the_rollout(self, monkeypatch):
        # An outage must surface, not be scored as a quiet prefix-only 0.
        agent = _bare_agent(wire="backticks", relay=True)
        sandbox = FakeSandbox(_result())

        async def post(**kwargs):
            return SimpleNamespace()

        object.__setattr__(agent, "server_client", SimpleNamespace(post=post))
        monkeypatch.setattr(AGENT, "raise_for_status", self._refusal(b"503 no active backend is ready"))
        with pytest.raises(AGENT.ClientResponseError):
            _sandbox_turn(agent, self._request(), self._body(), sandbox)


PNG = "data:image/png;base64,iVBORw0KGgo="
IMAGE_TASK = [
    {"type": "input_text", "text": "The chart is wrong."},
    {"type": "input_image", "image_url": PNG, "detail": "high"},
    {"type": "input_text", "text": "Fix it."},
]


class TestChatContent:
    def test_text_only_content_stays_one_string(self):
        assert AGENT.chat_content("task") == "task"
        assert AGENT.chat_content(None) == ""
        parts = [{"type": "input_text", "text": "a"}, {"type": "input_text", "text": ""}, "b"]
        assert AGENT.chat_content(parts) == "a\nb"

    def test_images_become_chat_image_parts_after_the_joined_text(self):
        assert AGENT.chat_content(IMAGE_TASK) == [
            {"type": "text", "text": "The chart is wrong.\nFix it."},
            {"type": "image_url", "image_url": {"url": PNG, "detail": "high"}},
        ]

    def test_an_image_without_detail_or_text_is_still_sent(self):
        assert AGENT.chat_content([{"type": "input_image", "image_url": PNG}]) == [
            {"type": "image_url", "image_url": {"url": PNG}}
        ]

    def test_an_image_part_without_a_url_is_dropped(self):
        assert AGENT.chat_content([{"type": "input_text", "text": "a"}, {"type": "input_image"}]) == "a"

    def test_remove_images_returns_the_text_alone(self):
        assert AGENT.chat_content(IMAGE_TASK, remove_images=True) == "The chart is wrong.\nFix it."


class TestImagesReachTheCandidate:
    """A row whose task statement carries images, at a handover with nothing to replay."""

    @staticmethod
    def _request():
        return SimpleNamespace(
            session={SESSION_ID_KEY: "s"},
            cookies={},
            state=SimpleNamespace(_ng_prefix_pass_k_row={"prefix_pass_k": {"target_turn": 1, "prefix": []}}),
        )

    @staticmethod
    def _body():
        return AGENT.NeMoGymResponseCreateParamsNonStreaming(
            input=[{"role": "system", "content": "rules"}, {"role": "user", "content": IMAGE_TASK}]
        )

    def _first_request(self, monkeypatch, **config):
        agent = _bare_agent(max_forwards=1, **config)
        posts = []

        async def post(**kwargs):
            posts.append(copy.deepcopy(kwargs))
            return SimpleNamespace()

        async def reply(response):
            if config.get("wire") == "backticks":
                return _responses_reply("no action", truncated=False)
            usage = {"prompt_tokens": 900, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 800}}
            return {"choices": [{"message": {"content": "no call"}, "finish_reason": "stop"}], "usage": usage}

        async def ok(response):
            return None

        object.__setattr__(agent, "server_client", SimpleNamespace(post=post))
        object.__setattr__(agent, "url_path_for_request", lambda path, request: path)
        monkeypatch.setattr(AGENT, "raise_for_status", ok)
        monkeypatch.setattr(AGENT, "get_response_json", reply)
        _, stats = _sandbox_turn(agent, self._request(), self._body(), FakeSandbox(_result()))
        return posts[0], stats

    def test_function_calling_request_carries_the_image(self, monkeypatch):
        post, stats = self._first_request(monkeypatch, relay=True)
        system, user = post["json"]["messages"]
        assert system == {"role": "system", "content": "rules"}
        assert user["content"][1] == {"type": "image_url", "image_url": {"url": PNG, "detail": "high"}}
        assert stats["remove_images"] is False
        assert (stats["prompt_tokens"], stats["cached_prompt_tokens"], stats["completion_tokens"]) == (900, 800, 7)

    def test_image_removed_screen_sends_the_same_text_without_the_image(self, monkeypatch):
        post, stats = self._first_request(monkeypatch, relay=True, remove_images=True)
        assert post["json"]["messages"][1] == {"role": "user", "content": "The chart is wrong.\nFix it."}
        assert stats["remove_images"] is True

    def test_backticks_request_keeps_images_unless_the_screen_removes_them(self, monkeypatch):
        kept, _ = self._first_request(monkeypatch, wire="backticks")
        removed, _ = self._first_request(monkeypatch, wire="backticks", remove_images=True)
        types = lambda post: [part["type"] for part in post["json"].input[1]["content"]]  # noqa: E731
        assert types(kept) == ["input_text", "input_image", "input_text"]
        assert types(removed) == ["input_text", "input_text"]


class TestHandover:
    """Backticks rows whose prefix is turns 1..T-1 = 5 numbered actions and whose decisive turn T = 6."""

    PREFIX = [{"content": f"```mswea_bash_command\necho step{i}\n```", "action": f"echo step{i}"} for i in range(1, 6)]
    TARGET = {"content": "```mswea_bash_command\necho target\n```", "action": "echo target"}

    def _rollout(self, **config):
        agent = _bare_agent(wire="backticks", **config)
        sandbox = FakeSandbox(_result(stdout="ok\n"))
        seen = []

        async def fake_generate(request, messages, body):
            seen.append(len(messages))
            return "```mswea_bash_command\nls\n```", False

        object.__setattr__(agent, "_generate", fake_generate)
        row = {"prefix_pass_k": {"target_turn": 6, "prefix": self.PREFIX, "target": self.TARGET}}
        request = SimpleNamespace(session={SESSION_ID_KEY: "s"}, state=SimpleNamespace(_ng_prefix_pass_k_row=row))
        body = SimpleNamespace(
            input=[{"role": "user", "content": "task"}],
            model=None,
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
        )
        _, stats = _sandbox_turn(agent, request, body, sandbox)
        replayed = [c for c in sandbox.commands if "echo step" in c or "echo target" in c]
        return stats, replayed, seen

    def test_target_replays_the_whole_prefix_and_keeps_the_budget(self):
        stats, replayed, seen = self._rollout()
        assert len(replayed) == 5
        assert (stats["handover_turn"], stats["forward_budget"], stats["forwards"]) == (6, 3, 3)
        # The task, then one assistant/observation pair per replayed turn.
        assert seen[0] == 1 + 2 * 5

    def test_midpoint_replays_half_and_adds_the_skipped_turns_to_the_budget(self):
        stats, replayed, seen = self._rollout(handover="midpoint")
        # floor((T-1)/2) = 2 turns replayed: the candidate takes over at turn 3 and
        # may run the 3 skipped turns plus max_forwards.
        assert [c for c in replayed if "step3" in c] == []
        assert len(replayed) == 2
        assert (stats["handover"], stats["handover_turn"], stats["forward_budget"]) == ("midpoint", 3, 6)
        assert stats["forwards"] == 6
        assert seen[0] == 1 + 2 * 2

    def test_handover_fraction_moves_the_handover_toward_the_target(self):
        stats, replayed, seen = self._rollout(handover="midpoint", handover_fraction=0.8)
        # floor(0.8 * 5) = 4 turns replayed: the candidate takes over at turn 5.
        assert len(replayed) == 4 and "step4" in replayed[-1]
        assert (stats["handover_turn"], stats["forward_budget"], stats["forwards"]) == (5, 4, 4)
        assert seen[0] == 1 + 2 * 4

    def test_a_fixed_forward_budget_replaces_the_per_row_one(self):
        stats, replayed, _ = self._rollout(handover="midpoint", forward_budget=10)
        assert len(replayed) == 2
        assert (stats["handover_turn"], stats["forward_budget"], stats["forwards"]) == (3, 10, 10)

    def test_the_gold_check_replays_through_the_target_whatever_the_handover(self):
        stats, replayed, seen = self._rollout(handover="midpoint", replay_through_target=True)
        assert len(replayed) == 6 and "echo target" in replayed[-1]
        assert (stats["handover_turn"], stats["forwards"], seen) == (6, 0, [])


def _responses_reply(text, *, truncated):
    """A /v1/responses reply as responses_api_models/base_model builds one for the backticks wire."""
    return {
        "id": "resp_1",
        "created_at": 0,
        "model": "model",
        "object": "response",
        "status": "incomplete" if truncated else "completed",
        "incomplete_details": {"reason": "max_output_tokens"} if truncated else None,
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": False,
        "tool_choice": "none",
        "tools": [],
    }


class TestGenerate:
    """A Responses reply has no finish_reason: a cut-off generation arrives as an incomplete response."""

    def _generate(self, monkeypatch, reply):
        agent = _bare_agent(wire="backticks")

        async def post(**kwargs):
            return SimpleNamespace()

        async def no_error(response):
            return None

        async def as_json(response):
            return reply

        object.__setattr__(agent, "server_client", SimpleNamespace(post=post))
        monkeypatch.setattr(AGENT, "raise_for_status", no_error)
        monkeypatch.setattr(AGENT, "get_response_json", as_json)
        messages = [{"role": "user", "content": "task"}]
        body = AGENT.NeMoGymResponseCreateParamsNonStreaming(input=messages)
        return asyncio.run(agent._generate(SimpleNamespace(cookies={}), messages, body))

    def test_a_generation_cut_off_at_max_output_tokens_is_truncated(self, monkeypatch):
        text = "```mswea_bash_command\ncat <<'EOF' > fix.py\nwhile"
        assert self._generate(monkeypatch, _responses_reply(text, truncated=True)) == (text, True)

    def test_a_completed_generation_is_not(self, monkeypatch):
        assert self._generate(monkeypatch, _responses_reply("no fence here", truncated=False)) == (
            "no fence here",
            False,
        )


class TestGitState:
    def test_counts_staged_untracked_and_head_movement(self):
        output = "abc123\nM  staged.py\n M unstaged.py\nA  added.py\n?? new.py\n?? patch.txt\n"
        assert AGENT.git_state(output, "base000") == {"head_moved": True, "staged_files": 2, "untracked_files": 2}

    def test_clean_tree_at_base(self):
        assert AGENT.git_state("base000\n", "base000") == {
            "head_moved": False,
            "staged_files": 0,
            "untracked_files": 0,
        }

    def test_unknown_base_never_reports_movement(self):
        assert AGENT.git_state("abc123\n", None)["head_moved"] is False


class RepoSandbox:
    """Runs commands in a real git repository, as the sandbox shell would."""

    ENV = {
        "PATH": os.environ["PATH"],
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }

    def __init__(self, cwd):
        self.cwd = cwd

    def run(self, command):
        return subprocess.run(["bash", "-c", command], cwd=self.cwd, capture_output=True, text=True, env=self.ENV)

    async def exec(self, command, timeout_s=None):
        done = self.run(command)
        return SimpleNamespace(stdout=done.stdout, stderr=done.stderr, return_code=done.returncode, error_type=None)


@pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None, reason="needs git and bash")
class TestUncommitWorktree:
    """A `git diff` collector must see what `git add -A && git diff --cached <base>` sees."""

    def _repo(self, tmp_path):
        tmp_path.mkdir(parents=True, exist_ok=True)
        repo = RepoSandbox(tmp_path)
        repo.run(
            "git init -q && printf 'a\\n' > kept.py && printf 'b\\n' > deleted.py && printf 'c\\n' > staged.py "
            "&& printf 'ignored.log\\n' > .gitignore && git add -A && git commit -qm base"
        )
        base = repo.run("git rev-parse HEAD").stdout.strip()
        # What rollouts did: commit an edit, stage another, delete a file, add a
        # file, and leave an ignored artifact behind.
        repo.run(
            "printf 'a2\\n' > kept.py && git commit -qam fix && printf 'c2\\n' > staged.py && git add staged.py "
            "&& rm deleted.py && printf 'new\\n' > new.py && printf 'x\\n' > ignored.log"
        )
        return repo, base

    def test_commits_staged_edits_deletions_and_new_files_reach_git_diff(self, tmp_path):
        repo, base = self._repo(tmp_path)
        # The reference view, taken on a copy of the index so the repository is untouched.
        probe = "GIT_INDEX_FILE=.git/probe-index"
        expected = set(
            repo.run(
                f"cp .git/index .git/probe-index && {probe} git add -A && {probe} git diff --cached --name-only {base}"
            ).stdout.split()
        )
        assert repo.run("git --no-pager diff --name-only").stdout.split() == ["deleted.py"]  # the collector, before

        asyncio.run(_bare_agent()._uncommit_worktree(repo, base))

        assert expected == {"deleted.py", "kept.py", "new.py", "staged.py"}
        assert set(repo.run("git --no-pager diff --name-only").stdout.split()) == expected
        assert "new file mode" in repo.run("git --no-pager diff -- new.py").stdout

    def test_unknown_base_leaves_the_repository_alone(self):
        sandbox = FakeSandbox(_result())
        asyncio.run(_bare_agent()._uncommit_worktree(sandbox, None))
        assert sandbox.commands == []

    def test_a_failing_reset_is_logged_not_raised(self):
        asyncio.run(_bare_agent()._uncommit_worktree(FakeSandbox(_result(stdout="fatal", return_code=128)), "abc"))

    def test_worktree_patch_is_the_whole_change_set_and_touches_nothing(self, tmp_path):
        repo, base = self._repo(tmp_path / "repo")
        patch = asyncio.run(_bare_agent()._worktree_patch(repo, base))

        # The grader's view is unchanged: the staged edit is still staged, the new file untracked.
        assert repo.run("git diff --cached --name-only").stdout.split() == ["staged.py"]
        assert repo.run("git ls-files --others --exclude-standard").stdout.split() == ["new.py"]
        # Applied to a fresh checkout of the starting commit, it reproduces the rollout's files.
        (tmp_path / "rollout.patch").write_text(patch)
        fresh = RepoSandbox(tmp_path)
        assert (
            fresh.run(f"git -C repo worktree add -q ../fresh {base} && git -C fresh apply ../rollout.patch").returncode
            == 0
        )
        for name in ("kept.py", "staged.py", "new.py"):
            assert (tmp_path / "fresh" / name).read_text() == (tmp_path / "repo" / name).read_text()
        assert not (tmp_path / "fresh" / "deleted.py").exists()
        assert not (tmp_path / "fresh" / "ignored.log").exists()

    def test_worktree_patch_without_a_base_is_none(self):
        assert asyncio.run(_bare_agent()._worktree_patch(FakeSandbox(_result()), None)) is None

    def test_an_unchanged_tree_is_an_empty_patch_not_a_missing_one(self):
        # OpenSandbox reports empty stdout as None; that is "no changes", not a failure.
        assert asyncio.run(_bare_agent()._worktree_patch(FakeSandbox(_result(stdout=None)), "abc")) == ""
        assert asyncio.run(_bare_agent()._worktree_patch(FakeSandbox(_result(return_code=128)), "abc")) is None


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
class TestTakeOffline:
    def test_resolver_points_at_a_closed_local_port(self, tmp_path, monkeypatch):
        resolv = tmp_path / "resolv.conf"
        resolv.write_text("search cluster.local\nnameserver 10.100.0.10\noptions ndots:1\n")
        monkeypatch.setattr(AGENT, "RESOLV_CONF", str(resolv))
        asyncio.run(_bare_agent()._take_offline(RepoSandbox(tmp_path)))
        assert resolv.read_text() == "nameserver 127.0.0.1\n"

    def test_a_sandbox_that_stays_online_fails_the_rollout(self):
        sandbox = FakeSandbox(_result(stdout="bash: /etc/resolv.conf: Read-only file system", return_code=1))
        with pytest.raises(RuntimeError, match="Read-only file system"):
            asyncio.run(_bare_agent()._take_offline(sandbox))


@pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None, reason="needs git and bash")
def test_swebench_multimodal_setup_keeps_the_image_s_own_differences_out_of_the_graded_patch(tmp_path):
    """A task image whose files differ from the commit (modes, a regenerated lock file), as SWE-bench Multimodal's do."""
    import yaml

    config = yaml.safe_load(
        (Path(__file__).parents[3] / "benchmarks/prefix_pass_k/swebench_multimodal.yaml").read_text()
    )
    arm = config["prefix_pass_k_agent_swebench_multimodal"]["responses_api_agents"]["prefix_pass_k_agent"]
    repo = RepoSandbox(tmp_path)
    (tmp_path / "package-lock.json").write_text("committed\n")
    (tmp_path / "a.js").write_text("bug\n")
    assert repo.run("git init -q . && git add -A && git commit -q -m base").returncode == 0
    base = repo.run("git rev-parse HEAD").stdout.strip()
    (tmp_path / "package-lock.json").write_text("regenerated by the image build\n")
    assert repo.run("chmod 777 a.js package-lock.json && git status --porcelain").stdout.count("\n") == 2

    def graded_files():
        # What the SWE-bench server reads after the agent's uncommit step (resources_servers/swebench).
        asyncio.run(_bare_agent()._uncommit_worktree(repo, base))
        return repo.run(f"git add -u; git diff --cached --name-only {base}").stdout.split()

    agent = _bare_agent(setup_command=arm["setup_command"])
    asyncio.run(agent._set_up(repo))
    assert repo.run("git status --porcelain").stdout == ""
    # The image's lock file is still the one its node_modules was installed from.
    assert (tmp_path / "package-lock.json").read_text() == "regenerated by the image build\n"
    assert graded_files() == []

    (tmp_path / "a.js").write_text("fix\n")
    (tmp_path / "new.js").write_text("new\n")
    assert repo.run("git add -A && git commit -q -m work").returncode == 0
    assert graded_files() == ["a.js", "new.js"]


class TestContextOverflowWording:
    def test_both_vllm_wordings_match(self):
        assert AGENT.CONTEXT_OVERFLOW.search("This model's maximum context length is 128000 tokens. However, ...")
        assert AGENT.CONTEXT_OVERFLOW.search(
            "You passed 130049 input tokens and requested 1024 output tokens. However, the model's context "
            "length is only 131072 tokens, resulting in a maximum input length of 130048 tokens."
        )

    def test_oversized_max_tokens_is_not_an_overflow(self):
        # A misconfigured request, not a long transcript: it must fail loudly.
        assert not AGENT.CONTEXT_OVERFLOW.search(
            "max_tokens=140000 cannot be greater than max_model_len=max_total_tokens=131072."
        )


class Resetting:
    """A sandbox whose connection resets after `ok` successful commands."""

    def __init__(self, ok=0):
        self.ok = ok
        self.commands = []

    async def exec(self, command, timeout_s=None):
        self.commands.append(command)
        if len(self.commands) > self.ok:
            raise ConnectionResetError(104, "Connection reset by peer")
        return _result(stdout="fine\n")


class TestExecErrors:
    @pytest.mark.parametrize("return_code", [125, -1])
    def test_returned_sandbox_error_is_not_command_output_or_timeout(self, return_code: int) -> None:
        sandbox = FakeSandbox(SandboxExecResult(None, "execd failed to launch", return_code, "sandbox"))
        with pytest.raises(AGENT.SandboxExecError) as caught:
            asyncio.run(_bare_agent(step_timeout=0)._run(sandbox, "ls"))
        assert caught.value.failure_kind == "agent_run_error"
        assert "execd failed to launch" in str(caught.value)

    def test_a_reset_is_raised_not_answered_as_a_failed_command(self):
        with pytest.raises(AGENT.SandboxExecError) as caught:
            asyncio.run(_bare_agent()._run(Resetting(), "ls"))
        assert caught.value.failure_kind == "transport_peer_drop"
        assert "ConnectionResetError" in str(caught.value)

    def test_other_exec_failures_are_agent_run_errors(self):
        class Broken:
            async def exec(self, command, timeout_s=None):
                raise RuntimeError("provider returned garbage")

        with pytest.raises(AGENT.SandboxExecError) as caught:
            asyncio.run(_bare_agent()._run(Broken(), "ls"))
        assert caught.value.failure_kind == "agent_run_error"

    def test_the_first_failure_ends_the_attempt(self):
        # The prefix's second command fails to run: nothing after it may run, and
        # the candidate is never asked for a turn.
        agent = _bare_agent(wire="backticks")
        sandbox = Resetting(ok=1)

        async def must_not_generate(*args, **kwargs):
            raise AssertionError("the candidate ran after the sandbox failed")

        object.__setattr__(agent, "_generate", must_not_generate)
        prefix = [{"turn": i, "action": f"echo {i}", "content": f"cmd {i}"} for i in (1, 2, 3)]
        request = SimpleNamespace(
            session={SESSION_ID_KEY: "s"},
            state=SimpleNamespace(_ng_prefix_pass_k_row={"prefix_pass_k": {"target_turn": 4, "prefix": prefix}}),
        )
        body = SimpleNamespace(
            input=[{"role": "user", "content": "task"}],
            model=None,
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
        )
        _, stats = _sandbox_turn(agent, request, body, sandbox)

        assert len(sandbox.commands) == 2
        assert (stats["exec_errors"], stats["forwards"], stats["failure_kind"]) == (1, 0, "transport_peer_drop")


def _split_block(row, output):
    """The row's whole `prefix_pass_k` block, from the prefix file its agent_context names.

    The row itself keeps the block without its replayed steps.
    """
    from benchmarks.prefix_pass_k.prepare import PREFIX_BODY_KEYS, prefix_dir_for

    path = row["agent_context"]["agent"]["artifacts"]["prefix_pass_k"]["path"]
    assert path.startswith(f"{prefix_dir_for(output).name}/")
    block = json.loads((output.parent / path).read_text())
    assert row["prefix_pass_k"] == {key: value for key, value in block.items() if key not in PREFIX_BODY_KEYS}
    assert "prefix" in block and "prefix" not in row["prefix_pass_k"]
    return block


def test_two_pools_in_one_data_directory_each_load_their_own_prefixes(tmp_path):
    """Rows of two pools built side by side, materialized as the Environment Server does, read their own prefixes."""
    from collections import Counter

    from benchmarks.prefix_pass_k.prepare import write_rows
    from nemo_gym.server_runtime import SingleAgentTurnTaskInput

    def row(trial, command):
        return {
            "responses_create_params": {"input": [{"role": "user", "content": "task"}]},
            "prefix_pass_k": {
                "trial": trial,
                "target_turn": 2,
                "prefix": [{"turn": 1, "action": command, "content": f"```mswea_bash_command\n{command}\n```"}],
                "target": {"turn": 2, "action": "pwd", "content": "```mswea_bash_command\npwd\n```"},
            },
        }

    pools = {
        "prefix_pass_k_deepswe_benchmark.jsonl": [row("broad120-task__trial", "ls broad120")],
        "prefix_pass_k_deepswe_v2_benchmark.jsonl": [row("v2-task__trial", "ls v2")],
    }
    for name, rows in pools.items():
        write_rows(rows, Counter(), tmp_path / name)
    agent = _bare_agent(wire="backticks", agent_context_root=str(tmp_path))
    for name, rows in pools.items():
        (written,) = [json.loads(line) for line in (tmp_path / name).read_text().splitlines()]
        task = SingleAgentTurnTaskInput.model_validate(written)
        seed = AGENT.AgentSeedSessionRequest(
            agent_session_id="s",
            episode_id={"rollout_id": "r"},
            task_id={"taskset": "t", "task_id": "0"},
            agent_context=task.agent_seed_context.model_dump(mode="json"),
        )
        spec, _ = agent._seed_prefix(seed)
        assert spec["trial"] == rows[0]["prefix_pass_k"]["trial"]
        assert spec["prefix"] == rows[0]["prefix_pass_k"]["prefix"]


def _swebench_multimodal_capture(tmp_path, monkeypatch):
    """The capture module, reading two SWE-bench Multimodal task rows and writing under `tmp_path`."""
    from benchmarks.prefix_pass_k import capture_swebench_multimodal as capture

    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        "".join(
            json.dumps(
                {
                    "instance_id": instance_id,
                    "image": f"swebench/{instance_id}",
                    "responses_create_params": {"input": [{"role": "user", "content": IMAGE_TASK}]},
                }
            )
            + "\n"
            for instance_id in ("repo__one-1", "repo__two-2")
        )
    )
    monkeypatch.setattr(capture, "TASK_ROWS_FPATH", tasks)
    return capture


def _capture_rollout(instance_id, reward, turns=(), submitted=True, row=0):
    """A rollout as `gym eval run` writes it: the task's id, its input row's index and the agent's stats."""
    stats = {"submitted": submitted, "candidate_turns": list(turns)}
    return {
        "reward": reward,
        "instance_id": instance_id,
        "_ng_task_index": row,
        "response": {"metadata": {"prefix_pass_k": json.dumps(stats)}},
    }


def _write_rollouts(path, rollouts):
    path.write_text("".join(json.dumps(rollout) + "\n" for rollout in rollouts))
    return path


def test_swebench_multimodal_capture_rows_hand_the_first_turn_to_the_source_model(tmp_path, monkeypatch):
    capture = _swebench_multimodal_capture(tmp_path, monkeypatch)
    output = capture.write_capture_rows(tmp_path / "capture.jsonl", instances={"repo__two-2"})

    (row,) = [json.loads(line) for line in output.read_text().splitlines()]
    block = _split_block(row, output)
    assert (block["instance_id"], block["target_turn"], block["prefix"], block["target"]) == ("repo__two-2", 1, [], {})
    assert AGENT.function_calling_spec_problem(block) is None
    system, task = row["responses_create_params"]["input"]
    assert system["role"] == "system" and AGENT.SUBMIT_SENTINEL in system["content"]
    assert f"{capture.STEP_TIMEOUT} seconds" in system["content"]
    # The task statement is the SWE-bench Multimodal row's own, its image included, and the row still grades.
    assert task == {"role": "user", "content": IMAGE_TASK} and row["image"] == "swebench/repo__two-2"


def test_swebench_multimodal_decisive_turn_is_found_by_replay_and_becomes_the_row(tmp_path, monkeypatch):
    from benchmarks.prefix_pass_k import prepare_swebench_multimodal as prepare_multimodal

    capture = _swebench_multimodal_capture(tmp_path, monkeypatch)
    trajectories = tmp_path / "trajectories.jsonl"
    turns = [
        {"content": f"step {i}", "tool_calls": [_call(f"c{i}", "bash", json.dumps({"command": f"echo {i}"}))]}
        for i in range(1, 6)
    ]
    overflow = {"context_overflow": True}
    rollouts = _write_rollouts(
        tmp_path / "capture_rollouts.jsonl",
        [
            _capture_rollout("repo__one-1", 1.0, turns + [overflow]),
            _capture_rollout("repo__two-2", 0.0, turns),
            # Resolved by running out of turns: no turn the trajectory itself ends on.
            _capture_rollout("repo__two-2", 1.0, turns, submitted=False),
        ],
    )
    capture.collect(rollouts, "provider/source-model", trajectories)
    capture.collect(rollouts, "provider/source-model", trajectories)  # a second pass adds nothing
    (trajectory,) = capture.load_trajectories(trajectories)
    assert (trajectory["trial"], trajectory["low"], trajectory["high"]) == ("repo__one-1__source-model", 0, 5)
    assert trajectory["turns"] == turns

    # The task resolves from turn 4 on. Each round replays turns 1..probe and reads whether that resolved.
    probed = []
    while True:
        probe_rows = capture.write_probe_rows(tmp_path / "probe.jsonl", trajectories)
        rows = [json.loads(line) for line in probe_rows.read_text().splitlines()]
        if not rows:
            break
        (row,) = rows
        block = _split_block(row, probe_rows)
        turn = block["probe_turn"]
        probed.append(turn)
        # A gold check of this row replays exactly turns 1..probe.
        assert [step["turn"] for step in block["prefix"]] + [block["target"]["turn"]] == list(range(1, turn + 1))
        results = _write_rollouts(
            tmp_path / "probe_rollouts.jsonl", [_capture_rollout("repo__one-1", float(turn >= 4))]
        )
        capture.narrow(results, trajectories)
        capture.narrow(results, trajectories)  # reading a round twice changes nothing
    assert probed == [2, 3, 4]
    (trajectory,) = capture.load_trajectories(trajectories)
    assert (trajectory["low"], trajectory["high"]) == (3, 4)

    output = tmp_path / "benchmark.jsonl"
    prepare_multimodal.build(trajectories, output)
    (row,) = [json.loads(line) for line in output.read_text().splitlines()]
    block = _split_block(row, output)
    assert (block["target_turn"], block["n_prefix_turns"], block["n_turns"]) == (4, 3, 5)
    assert (block["trial"], block["source_model"]) == ("repo__one-1__source-model", "provider/source-model")
    assert [step["tool_calls"] for step in block["prefix"]] == [turn["tool_calls"] for turn in turns[:3]]
    assert block["target"]["tool_calls"] == turns[3]["tool_calls"] and block["target"]["content"] == "step 4"
    assert AGENT.function_calling_spec_problem(block) is None
    assert row["responses_create_params"]["input"][1]["content"] == IMAGE_TASK


def test_swebench_multimodal_rows_need_an_image_in_the_task_statement(tmp_path, monkeypatch, capsys):
    from benchmarks.prefix_pass_k import prepare_swebench_multimodal as prepare_multimodal

    capture = _swebench_multimodal_capture(tmp_path, monkeypatch)
    tasks = [json.loads(line) for line in capture.TASK_ROWS_FPATH.read_text().splitlines()]
    tasks[1]["responses_create_params"]["input"][0]["content"] = [{"type": "input_text", "text": "no picture"}]
    capture.TASK_ROWS_FPATH.write_text("".join(json.dumps(task) + "\n" for task in tasks))
    turns = [{"content": "", "tool_calls": [_call("c", "bash", '{"command": "true"}')]}] * 3
    trajectories = tmp_path / "trajectories.jsonl"
    trajectories.write_text(
        "".join(
            json.dumps(
                {
                    "trial": f"{task['instance_id']}__m",
                    "instance_id": task["instance_id"],
                    "source_model": "m",
                    "turns": turns,
                    "low": 1,
                    "high": 2,
                }
            )
            + "\n"
            for task in tasks
        )
    )
    output = tmp_path / "benchmark.jsonl"
    prepare_multimodal.build(trajectories, output)
    assert [json.loads(line)["instance_id"] for line in output.read_text().splitlines()] == ["repo__one-1"]
    assert "task_statement_has_no_image: 1" in capsys.readouterr().out


def test_swebench_multimodal_probe_that_was_not_graded_leaves_the_search_where_it_was(tmp_path, monkeypatch):
    capture = _swebench_multimodal_capture(tmp_path, monkeypatch)
    trajectories = tmp_path / "trajectories.jsonl"
    turns = [{"content": "", "tool_calls": [_call("c", "bash", '{"command": "true"}')]}] * 8
    state = {"trial": "repo__one-1__m", "instance_id": "repo__one-1", "source_model": "m", "turns": turns}
    trajectories.write_text(json.dumps(state | {"low": 0, "high": 8}) + "\n")
    capture.write_probe_rows(tmp_path / "probe.jsonl", trajectories)
    masked = _capture_rollout("repo__one-1", 0.0) | {"mask_sample": True}
    ungraded = _capture_rollout("repo__one-1", None)
    capture.narrow(_write_rollouts(tmp_path / "probe_rollouts.jsonl", [masked, ungraded]), trajectories)
    (trajectory,) = capture.load_trajectories(trajectories)
    assert (trajectory["low"], trajectory["high"], trajectory["probing"]) == (0, 8, {"turn": 4, "row": 0})
    # Results of some other round's rows are refused, not folded in.
    other = _write_rollouts(tmp_path / "other_rollouts.jsonl", [_capture_rollout("repo__two-2", 1.0)])
    with pytest.raises(SystemExit, match="not a run of the current probe rows"):
        capture.narrow(other, trajectories)


def test_swebench_multimodal_task_keeps_one_trial_per_source_model_and_each_is_searched_alone(tmp_path, monkeypatch):
    from benchmarks.prefix_pass_k import prepare_swebench_multimodal as prepare_multimodal

    capture = _swebench_multimodal_capture(tmp_path, monkeypatch)
    trajectories = tmp_path / "trajectories.jsonl"

    def turns(model, n):
        return [
            {"content": "", "tool_calls": [_call(f"{model}{i}", "bash", json.dumps({"command": f"echo {model} {i}"}))]}
            for i in range(1, n + 1)
        ]

    for model, n in (("alpha", 4), ("beta", 6)):
        rollouts = _write_rollouts(
            tmp_path / f"{model}.jsonl", [_capture_rollout("repo__one-1", 1.0, turns(model, n))]
        )
        capture.collect(rollouts, f"provider/{model}", trajectories)
    assert [t["trial"] for t in capture.load_trajectories(trajectories)] == ["repo__one-1__alpha", "repo__one-1__beta"]

    # alpha resolves from turn 2 on, beta only at its last turn; both rows of a round name the same task.
    decisive = {"repo__one-1__alpha": 2, "repo__one-1__beta": 6}
    while True:
        probe_rows = capture.write_probe_rows(tmp_path / "probe.jsonl", trajectories)
        rows = [json.loads(line) for line in probe_rows.read_text().splitlines()]
        if not rows:
            break
        results = [
            _capture_rollout(
                "repo__one-1",
                float(row["prefix_pass_k"]["probe_turn"] >= decisive[row["prefix_pass_k"]["trial"]]),
                row=index,
            )
            for index, row in enumerate(rows)
        ]
        capture.narrow(_write_rollouts(tmp_path / "probe_rollouts.jsonl", list(reversed(results))), trajectories)
    assert {t["trial"]: t["high"] for t in capture.load_trajectories(trajectories)} == decisive

    output = tmp_path / "benchmark.jsonl"
    prepare_multimodal.build(trajectories, output)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [(row["prefix_pass_k"]["trial"], row["prefix_pass_k"]["target_turn"]) for row in rows] == list(
        decisive.items()
    )
    assert _split_block(rows[1], output)["prefix"][0]["tool_calls"] == turns("beta", 1)[0]["tool_calls"]


def _write_decisive_capture(root, batch, bisect, traces):
    """Write a synthetic on-disk bisect and its captured requests and responses."""
    result_dir = root / "results" / f"{batch}.bisect"
    result_dir.mkdir(parents=True)
    (result_dir / "earliest_passing.json").write_text(json.dumps(bisect))
    for instance, turns in traces.items():
        trace_dir = root / "traces_decisive" / batch / instance
        trace_dir.mkdir(parents=True)
        for index, turn in reversed(list(enumerate(turns, start=1))):
            (trace_dir / f"turn_{index:02}.json").write_text(json.dumps(turn))


def _captured_turn(messages, content="", calls=None, status=200):
    """Construct one captured backend exchange without contacting a model."""
    return {
        "request": {"messages": messages},
        "response_status": status,
        "response": {"choices": [{"message": {"content": content, "tool_calls": calls}}]},
    }


@pytest.mark.parametrize("benchmark", ["verified", "pro"])
def test_backticks_builders_join_tasks_and_exclude_decisive_turn(tmp_path, monkeypatch, benchmark):
    """Build complete rows with transport retries and a captured format-error observation."""
    from benchmarks.prefix_pass_k import prepare, prepare_pro

    batch = "synthetic"
    tasks, bisect, traces = [], {}, {}
    for label in ("b", "a"):
        bare_id = f"repo__{label}"
        instance_id = f"instance_{bare_id}" if benchmark == "pro" else bare_id
        bisect[f"instance_{bare_id}"] = {"full_patch_resolved": True, "earliest_turn": 4}
        opening = [{"role": "system", "content": "sys"}, {"role": "user", "content": f"task {label}"}]
        retry_messages = opening + [{"role": "user", "content": f"command output {label}"}]
        traces[instance_id] = [
            _captured_turn(opening, "```mswea_bash_command\nls\n```"),
            _captured_turn(retry_messages, status=504),
            _captured_turn(retry_messages, "not an action"),
            _captured_turn(
                opening + [{"role": "user", "content": f"format error {label}"}],
                "```mswea_bash_command\nDECISIVE\n```",
            ),
        ]
        tasks.append({"instance_id": instance_id, "repo": f"repo/{label}", "base_commit": f"base-{label}"})
    _write_decisive_capture(tmp_path, batch, bisect, traces)
    output = tmp_path / "output.jsonl"
    if benchmark == "verified":
        monkeypatch.setattr(prepare, "load_dataset", lambda *args, **kwargs: tasks)
        monkeypatch.setattr(prepare, "get_hf_token", lambda: None)
        prepare.build(tmp_path, batch, None, output)
    else:
        task_file = tmp_path / "tasks.jsonl"
        task_file.write_text("".join(json.dumps(task) + "\n" for task in tasks))
        prepare_pro.build(tmp_path, batch, None, output, task_file)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 2
    for row, label in zip(rows, ("a", "b"), strict=True):
        assert (row["repo"], row["base_commit"]) == (f"repo/{label}", f"base-{label}")
        assert row["responses_create_params"]["input"][-1]["content"] == f"task {label}"
        block = _split_block(row, output)
        assert (block["target_turn"], block["n_prefix_turns"], block["n_prefix_actions"]) == (4, 2, 1)
        assert [step["turn"] for step in block["prefix"]] == [1, 3]
        assert block["prefix"][0]["action"] == "ls"
        assert block["prefix"][1]["observation"] == f"format error {label}"
        assert block["target"]["action"] == "DECISIVE"


def test_deepswe_builder_joins_full_task_names_and_preserves_multicall_observations(tmp_path):
    """Trials with the same truncated name retain their own tasks, calls and observations."""
    from benchmarks.prefix_pass_k import prepare_deepswe

    batch = "synthetic"
    common = "shared-task-name-" + "x" * 16
    tasks, bisect, traces, trials = [], {}, {}, []
    calls = [_call("first", "bash", '{"command": "ls"}'), _call("second", "bash", '{"command": "pwd"}')]
    for label in ("b", "a"):
        task_id, trial = f"{common}-{label}", f"{common}__{label}"
        trials.append(trial)
        tasks.append({"task_id": task_id, "image": f"image-{label}", "verifier_metadata": {"label": label}})
        bisect[trial] = {"task_name": task_id, "earliest_turn": 4}
        opening = [{"role": "user", "content": f"task {label}"}]
        observations = opening + [
            {"role": "tool", "tool_call_id": "second", "content": f"pwd {label}"},
            {"role": "tool", "tool_call_id": "first", "content": f"ls {label}"},
        ]
        traces[trial] = [
            _captured_turn(opening, calls=calls),
            _captured_turn(observations, status=504),
            _captured_turn(observations, "retry without calls"),
            _captured_turn(
                opening + [{"role": "user", "content": f"format error {label}"}],
                calls=[_call("target", "bash", '{"command": "DECISIVE"}')],
            ),
        ]
    _write_decisive_capture(tmp_path, batch, bisect, traces)
    task_file, pool, output = (tmp_path / name for name in ("tasks.jsonl", "pool.txt", "output.jsonl"))
    task_file.write_text("".join(json.dumps(task) + "\n" for task in reversed(tasks)))
    pool.write_text("\n".join(trials))
    prepare_deepswe.build(tmp_path, batch, pool, output, task_file)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 2
    for row, label in zip(rows, ("b", "a"), strict=True):
        assert (row["task_id"], row["image"], row["verifier_metadata"]) == (
            f"{common}-{label}",
            f"image-{label}",
            {"label": label},
        )
        assert row["responses_create_params"]["input"] == [{"role": "user", "content": f"task {label}"}]
        block = _split_block(row, output)
        assert (block["target_turn"], block["n_prefix_turns"], block["n_prefix_actions"]) == (4, 2, 2)
        assert [step["turn"] for step in block["prefix"]] == [1, 3]
        assert block["prefix"][0]["tool_calls"] == calls
        assert block["prefix"][0]["captured_observations"] == [f"ls {label}", f"pwd {label}"]
        assert block["prefix"][1]["observation"] == f"format error {label}"
        assert block["target"]["action"] == "DECISIVE"


@pytest.mark.parametrize("return_code", [1, 128])
def test_plain_git_exit_is_not_evidence_of_infrastructure_failure(return_code):
    """Ambiguous nonzero process exits follow the unmasked task-failure policy."""
    with pytest.raises(AGENT.NgFailureEvent, match=f"exit={return_code}") as caught:
        asyncio.run(_bare_agent()._commit_worktree(FakeSandbox(_result(return_code=return_code))))
    assert caught.value.failure_kind == "git_worktree_commit_rejected"
    assert caught.value.stage == "verification"


def test_typed_commit_failure_is_not_replaced_or_mutated():
    """The provider's typed exception remains the exact explicit cause the boundary receives."""
    from nemo_gym.core import NgFailureEvent

    failure = NgFailureEvent(
        boundary="sandbox",
        failure_kind="provider_request_failed",
        failure_reason="provider failed",
        stage="seed",
    )
    cause = RuntimeError("SDK failure")
    failure.__cause__ = cause

    class BrokenSandbox:
        """Raise an already classified provider event from exec."""

        async def exec(self, command, timeout_s=None):
            """Preserve a provider failure with an explicit SDK cause."""
            raise failure

    with pytest.raises(NgFailureEvent) as caught:
        asyncio.run(_bare_agent()._commit_worktree(BrokenSandbox()))
    assert caught.value is failure
    assert failure.__cause__ is cause and failure.stage == "seed"


def test_commit_rejection_diagnostics_are_bounded():
    """Persist bounded rejection diagnostics even when Git returns a large error body."""
    from nemo_gym.core import NgFailureEvent

    with pytest.raises(NgFailureEvent) as caught:
        asyncio.run(_bare_agent()._commit_worktree(FakeSandbox(_result(return_code=1, stderr="x" * 10000))))
    assert len(caught.value.failure_reason) <= 500


# --- tool_executor: resources_server ---------------------------------------------
# An environment whose state lives in the resources server (AutomationBench): every
# call goes to the server's `POST /<tool name>` on the seeded session.


class TestSandboxReplayKeepsCapturedTextWhenAsked:
    STEP = {"content": "Look first.", "tool_calls": [_call("a", "bash", '{"command": "ls"}')]}

    @pytest.mark.parametrize("asked, content", [(True, "Look first."), (False, None)])
    def test_the_assistant_turn_of_a_replayed_call(self, asked, content):
        messages = []
        agent = _bare_agent(replay_assistant_text=asked)
        asyncio.run(agent._replay_step(FakeSandbox(_result(stdout="ok\n")), messages, self.STEP))
        assert messages[0] == {"role": "assistant", "content": content, "tool_calls": self.STEP["tool_calls"]}


class TestPortableToolCalls:
    def test_drops_fields_outside_the_chat_schema(self) -> None:
        calls = [
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "provider_specific_fields": {"thought_signature": "abc"},
                "function": {"name": "bash", "arguments": '{"command": "ls"}', "provider_specific_fields": {"x": 1}},
            }
        ]
        assert AGENT.portable_tool_calls(calls) == [
            {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
        ]

    def test_leaves_what_it_cannot_read_for_the_parser(self) -> None:
        assert AGENT.portable_tool_calls(None) is None
        assert AGENT.portable_tool_calls(["bash ls", {"id": "call_2"}]) == ["bash ls", {"id": "call_2"}]


class TestToolCallRequests:
    def test_every_named_call_in_order_with_decoded_arguments(self):
        calls = [
            _call("a", "api_search", '{"query": "gmail", "top_k": 5}'),
            _call("b", "api_fetch", {"method": "GET", "url": "u", "params": {}, "body": {}}),
        ]
        assert AGENT.tool_call_requests(calls) == [
            ("a", "api_search", {"query": "gmail", "top_k": 5}),
            ("b", "api_fetch", {"method": "GET", "url": "u", "params": {}, "body": {}}),
        ]

    def test_unknown_tools_and_malformed_arguments_still_reach_the_server(self):
        # The server answers both with error text, as the captured harness did, and that text is the transcript.
        calls = [_call("a", "no_such_tool", "{}"), _call("b", "api_fetch", "{not json"), _call("c", "", "{}")]
        assert AGENT.tool_call_requests(calls) == [("a", "no_such_tool", {}), ("b", "api_fetch", "{not json")]


class FakeToolServer:
    """The resources server's tool endpoints behind a grant: records each call, answers with `answer(name, arguments)`."""

    def __init__(self, answer=lambda name, arguments: f"{name} ok", status=200, cookies=None):
        self.answer, self.status, self.cookies, self.calls, self.resends = answer, status, cookies or {}, [], []

    async def send(self, method, url, json, cookies, headers, _internal, _resend_after_disconnect=True):
        self.resends.append(_resend_after_disconnect)
        self.calls.append((method, url, json, dict(cookies), dict(headers)))
        body = self.answer(url.rsplit("/", 1)[-1], json).encode()

        class Content:
            async def read(self):
                return body

        return SimpleNamespace(status=self.status, content=Content(), cookies=self.cookies)


GRANT_URL = "http://127.0.0.1:9001/ng-rollout/r-7"


def _grant(base_url=GRANT_URL, required=True, name="rs.direct_http"):
    return AGENT.DirectHTTPToolAccess(
        name=name,
        required=required,
        base_url=base_url,
        cookies={"session": "seeded"},
        headers={"x-grant": "g"},
    )


def _tools(server=None):
    return AGENT.ResourcesServerTools(_grant(), send=(server or FakeToolServer()).send)


def _tool_agent(**config):
    return _bare_agent(
        **(dict(tool_executor="resources_server", max_forwards=None, on_unparsed_forward="stop") | config)
    )


def _tool_body():
    return SimpleNamespace(
        input=[{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}],
        model=None,
        temperature=None,
        top_p=None,
        max_output_tokens=None,
        tool_choice="auto",
        tools=[],
        parallel_tool_calls=True,
    )


def _turn(agent, spec, tools, replies=()):
    """One `_run_turn` through `tools`, the model answering `replies` in order; returns (response, stats)."""
    replies = iter(replies)

    async def fake_generate_chat(request, messages, body):
        return next(replies)

    object.__setattr__(agent, "_generate_chat", fake_generate_chat)
    return asyncio.run(agent._run_turn(SimpleNamespace(), _tool_body(), tools, spec, agent._max_forwards(spec)))


class TestResourcesServerReplay:
    def test_every_call_goes_to_the_grant_and_the_text_comes_back(self):
        server = FakeToolServer(lambda name, arguments: f"{name}:{arguments['query']}")
        agent = _tool_agent(replay_assistant_text=True)
        step = {
            "content": "Look it up first.",
            "tool_calls": [_call("a", "api_search", '{"query": "x"}'), _call("b", "api_search", '{"query": "y"}')],
            "captured_observations": ["api_search:x", "something else"],
        }
        messages, stats = [], {"prefix_observations_compared": 0, "prefix_observations_identical": 0}
        assert asyncio.run(agent._replay_step(_tools(server), messages, step, stats)) is False
        grant = {"session": "seeded"}
        assert [(c[0], c[1], c[2], c[3]) for c in server.calls] == [
            ("POST", f"{GRANT_URL}/api_search", {"query": "x"}, grant),
            ("POST", f"{GRANT_URL}/api_search", {"query": "y"}, grant),
        ]
        # The grant's headers ride on every call, with the call's id so the server can join it to the trajectory.
        assert [c[4] for c in server.calls] == [
            {"x-grant": "g", AGENT.TOOL_CALL_ID_HEADER: "a"},
            {"x-grant": "g", AGENT.TOOL_CALL_ID_HEADER: "b"},
        ]
        assert messages[0] == {"role": "assistant", "content": "Look it up first.", "tool_calls": step["tool_calls"]}
        assert messages[1:] == [
            {"role": "tool", "tool_call_id": "a", "content": "api_search:x"},
            {"role": "tool", "tool_call_id": "b", "content": "api_search:y"},
        ]
        assert stats == {"prefix_observations_compared": 2, "prefix_observations_identical": 1}

    def test_captured_text_is_dropped_unless_asked_for(self):
        messages = []
        step = {"content": "narration", "tool_calls": [_call("a", "api_search", '{"query": "x"}')]}
        asyncio.run(_tool_agent()._replay_step(_tools(), messages, step))
        assert messages[0]["content"] is None

    @pytest.mark.parametrize(
        "name",
        [
            "seed_session",
            "verify",
            "close_session",
            "aggregate_metrics",
            "mcp",
            "run",
            "seed%5Fsession",
            "verify/",
            "../verify",
            "a/../seed_session",
            "verify?x=1",
            "verify#",
            "..",
            "api search",
        ],
    )
    def test_a_name_that_is_not_a_tools_is_answered_without_reaching_the_server(self, name):
        server, messages = FakeToolServer(), []
        step = {"tool_calls": [_call("a", name, "{}"), _call("b", "api_search", '{"query": "x"}')]}
        asyncio.run(_tool_agent()._replay_step(_tools(server), messages, step))
        # Only the tool is sent; the refused call still gets its tool turn, so the transcript stays well formed.
        assert [c[1] for c in server.calls] == [f"{GRANT_URL}/api_search"]
        assert messages[1:] == [
            {"role": "tool", "tool_call_id": "a", "content": f"Tool {name!r} does not exist."},
            {"role": "tool", "tool_call_id": "b", "content": "api_search ok"},
        ]

    @pytest.mark.parametrize(
        "status, body",
        [
            (404, '{"detail": {"failure_kind": "session_lost", "message": "gone"}}'),
            (404, '{"detail": "Not Found"}'),
            (422, '{"detail": [{"msg": "Input should be a valid integer"}]}'),
            (500, "Internal Server Error"),
        ],
    )
    def test_every_reply_is_the_tool_turn_whatever_its_status(self, status, body):
        """An unknown tool or bad arguments are the model's to read; a lost session is masked by /verify."""
        server = FakeToolServer(lambda name, arguments: body, status=status)
        messages = []
        asyncio.run(_tool_agent()._replay_step(_tools(server), messages, {"tool_calls": [_call("a", "x_tool", "{}")]}))
        assert messages[1] == {"role": "tool", "tool_call_id": "a", "content": body}

    def test_cookies_the_server_sets_travel_on(self):
        tools = _tools(FakeToolServer(cookies={"session": "renewed", "extra": "1"}))
        asyncio.run(tools.call("api_search", {}, "a"))
        assert tools.cookies == {"session": "renewed", "extra": "1"}

    def test_a_tool_call_is_never_resent_after_a_disconnect(self):
        server = FakeToolServer()
        asyncio.run(_tools(server).call("api_search", {"query": "x"}, "a"))
        assert server.resends == [False]

    @pytest.mark.parametrize("drop_first", [True, False])
    def test_a_call_dropped_after_it_ran_runs_once_and_fails_the_attempt(self, drop_first):
        """Through the real client: the server changes state, then drops the connection without answering."""
        from aiohttp import web

        count = 0

        async def increment(request):
            nonlocal count
            count += 1
            if drop_first and count == 1:
                request.transport.close()
            return web.Response(text=f"count={count}")

        async def scenario():
            app = web.Application()
            app.router.add_post("/ng-rollout/r-7/increment", increment)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]
            tools = AGENT.ResourcesServerTools(_grant(f"http://127.0.0.1:{port}/ng-rollout/r-7"))
            try:
                return await tools.call("increment", {}, "a")
            finally:
                await runner.cleanup()

        if drop_first:
            with pytest.raises(AGENT.SandboxExecError) as error:
                asyncio.run(scenario())
            assert error.value.failure_kind == AGENT.TRANSPORT_PEER_DROP
        else:
            assert asyncio.run(scenario()) == "count=1"
        assert count == 1


class TestResourcesServerCandidate:
    def test_the_rows_own_budget_bounds_the_candidate(self):
        call = {"tool_calls": [_call("c", "api_search", '{"query": "z"}')]}
        server = FakeToolServer()
        _, stats = _turn(
            _tool_agent(),
            {"target_turn": 2, "prefix": [], "max_forwards": 2},
            _tools(server),
            [(call, "tool_calls")] * 5,
        )
        assert (stats["max_forwards"], stats["forwards"]) == (2, 2)
        assert [c[1] for c in server.calls] == [f"{GRANT_URL}/api_search"] * 2
        assert [c[4][AGENT.TOOL_CALL_ID_HEADER] for c in server.calls] == ["c", "c"]

    def test_a_configured_budget_overrides_the_row(self):
        # max_forwards: 0 is the contamination screen: the prefix alone is graded.
        server = FakeToolServer()
        _, stats = _turn(
            _tool_agent(max_forwards=0), {"target_turn": 2, "prefix": [], "max_forwards": 4}, _tools(server)
        )
        assert (stats["max_forwards"], stats["forwards"], server.calls) == (0, 0, [])

    def test_a_forward_without_calls_ends_the_turn_when_asked_to(self):
        server = FakeToolServer()
        _, stats = _turn(
            _tool_agent(),
            {"target_turn": 1, "prefix": [], "max_forwards": 3},
            _tools(server),
            [({"content": "no"}, "stop")],
        )
        assert (stats["forwards"], stats["unparsed_forwards"], server.calls) == (1, 1, [])

    def test_a_row_without_a_budget_is_refused_when_the_config_defers_to_it(self):
        with pytest.raises(ValueError, match="prefix_pass_k.max_forwards"):
            _tool_agent()._max_forwards({"target_turn": 1, "prefix": []})

    @pytest.mark.parametrize("budget", [1.9, "many", [2]])
    def test_a_row_budget_that_is_not_an_integer_is_refused_not_truncated(self, budget):
        with pytest.raises(ValueError, match="prefix_pass_k.max_forwards must be an integer"):
            _tool_agent()._max_forwards({"target_turn": 1, "max_forwards": budget, "prefix": []})

    def test_a_whole_number_row_budget_is_taken_as_the_config_field_would_take_it(self):
        assert _tool_agent()._max_forwards({"max_forwards": 2.0}) == 2

    def test_a_dropped_call_ends_the_turn_and_is_reported(self):
        class Dropping(FakeToolServer):
            async def send(self, *args, **kwargs):
                raise ConnectionResetError("peer gone")

        call = {"tool_calls": [_call("c", "api_search", "{}")]}
        _, stats = _turn(
            _tool_agent(),
            {"target_turn": 1, "prefix": [], "max_forwards": 3},
            _tools(Dropping()),
            [(call, "tool_calls")],
        )
        assert (stats["forwards"], stats["exec_errors"], stats["failure_kind"]) == (1, 1, AGENT.TRANSPORT_PEER_DROP)


class TestGoldCheckReplaysTheSuffix:
    def test_target_then_suffix_run_and_the_model_is_never_called(self):
        server = FakeToolServer()
        agent = _tool_agent(replay_through_target=True)

        async def must_not_generate(*args, **kwargs):
            raise AssertionError("the gold check called the model")

        object.__setattr__(agent, "_generate_chat", must_not_generate)
        spec = {
            "target_turn": 2,
            "max_forwards": 3,
            "prefix": [{"tool_calls": [_call("p", "api_search", '{"query": "1"}')]}],
            "target": {"tool_calls": [_call("t", "api_fetch", '{"url": "2"}')]},
            "suffix": [{"tool_calls": [_call("s", "api_fetch", '{"url": "3"}')]}],
        }
        _, stats = asyncio.run(agent._run_turn(SimpleNamespace(), _tool_body(), _tools(server), spec, 3))
        assert [(c[1], c[2]) for c in server.calls] == [
            (f"{GRANT_URL}/api_search", {"query": "1"}),
            (f"{GRANT_URL}/api_fetch", {"url": "2"}),
            (f"{GRANT_URL}/api_fetch", {"url": "3"}),
        ]
        assert stats["forwards"] == 0


SPEC = {"target_turn": 2, "max_forwards": 4, "prefix": [{"tool_calls": [_call("p", "api_search", '{"query": "1"}')]}]}


def _seed(path="row-7.json", tool_accesses=None, sandbox_access=None, context=True):
    return AGENT.AgentSeedSessionRequest(
        agent_session_id="agent-session-7",
        episode_id={"rollout_id": "r-7"},
        task_id={"taskset": "prefix_pass_k_automationbench", "task_id": "7"},
        tool_accesses=[_grant()] if tool_accesses is None else tool_accesses,
        sandbox_access=sandbox_access,
        agent_context={"artifacts": {"prefix_pass_k": {"path": path}}} if context else None,
    )


@pytest.fixture
def prefix_root(tmp_path):
    (tmp_path / "row-7.json").write_text(json.dumps(SPEC))
    (tmp_path / "not-json.json").write_text("{")
    (tmp_path / "no-budget.json").write_text(json.dumps({"prefix": []}))
    (tmp_path / "bad-step.json").write_text(json.dumps(SPEC | {"prefix": [{"tool_calls": "api_search"}]}))
    unpaired = {"tool_calls": [_call("p", "api_search", "{}")], "captured_observations": ["a", "b"]}
    (tmp_path / "unpaired.json").write_text(json.dumps(SPEC | {"suffix": [unpaired]}))
    (tmp_path / "not-a-block.json").write_text(json.dumps([SPEC]))
    (tmp_path.parent / "outside.json").write_text(json.dumps(SPEC))
    return tmp_path


def _session_agent(root, **config):
    return _tool_agent(**({"agent_context_root": str(root)} | config))


class TestAgentSession:
    def test_the_seed_takes_the_grant_and_reads_the_rows_prefix(self, prefix_root):
        state = asyncio.run(_session_agent(prefix_root)._seed_agent_session_state(_seed()))
        assert (state.spec, state.max_forwards, state.tools.base_url) == (SPEC, 4, GRANT_URL)
        assert (state.tools.cookies, state.tools.headers) == ({"session": "seeded"}, {"x-grant": "g"})

    @pytest.mark.parametrize(
        "seed_kwargs, config, match",
        [
            ({}, {"tool_executor": "sandbox"}, "needs the task's sandbox"),
            ({"sandbox_access": SANDBOX_ACCESS}, {}, "does not support sandbox access"),
            ({"tool_accesses": []}, {}, "exactly one direct_http tool grant"),
            (
                {"tool_accesses": [_grant(), _grant(name="other.direct_http")]},
                {},
                "exactly one direct_http tool grant",
            ),
            ({"context": False}, {}, "prefix_pass_k"),
            ({}, {"agent_context_root": None}, "no agent_context_root"),
            ({"path": "missing.json"}, {}, "is not a file"),
            ({"path": "../outside.json"}, {}, "must be relative|resolves outside|\\.\\."),
            ({"path": "not-json.json"}, {}, "is not JSON"),
            ({"path": "no-budget.json"}, {}, "prefix_pass_k.max_forwards"),
            ({"path": "bad-step.json"}, {}, "no list of named tool calls"),
            ({"path": "unpaired.json"}, {}, "do not pair"),
            ({"path": "not-a-block.json"}, {}, "not an object"),
        ],
    )
    def test_a_seed_this_agent_cannot_run_is_refused(self, prefix_root, seed_kwargs, config, match):
        agent = _session_agent(prefix_root, **config)
        with pytest.raises((AGENT.AgentSeedRejectedError, ValueError), match=match):
            asyncio.run(agent._seed_agent_session_state(_seed(**seed_kwargs)))

    def test_a_lent_sandbox_is_refused_in_the_words_the_compliance_probe_reads(self, prefix_root):
        # The resources server executor runs no sandbox; the sandbox executor borrows one (TestSandboxSession).
        seed = _seed()
        # Any lent sandbox: the refusal comes before the agent looks at it.
        object.__setattr__(seed, "sandbox_access", object())
        agent = _session_agent(prefix_root, tool_executor="resources_server")
        with pytest.raises(AGENT.AgentSeedRejectedError, match="does not support sandbox access"):
            asyncio.run(agent._seed_agent_session_state(seed))

    def _activate(self, agent, state, replies=()):
        replies = iter(replies)

        async def fake_generate_chat(request, messages, body):
            return next(replies)

        object.__setattr__(agent, "_generate_chat", fake_generate_chat)
        object.__setattr__(agent, "_agent_session_id_from_request", lambda request: "agent-session-7")
        object.__setattr__(agent, "_require_agent_session", lambda session_id: state)
        return asyncio.run(agent.responses(SimpleNamespace(), _tool_body()))

    def test_one_activation_replays_samples_and_reports_its_stats(self, prefix_root):
        agent = _session_agent(prefix_root)
        state = asyncio.run(agent._seed_agent_session_state(_seed()))
        server = FakeToolServer()
        state.tools._send = server.send
        call = {"tool_calls": [_call("c", "api_fetch", '{"url": "u"}')]}
        response = self._activate(agent, state, [(call, "tool_calls"), ({"content": "done"}, "stop")])
        assert [c[1].rsplit("/", 1)[-1] for c in server.calls] == ["api_search", "api_fetch"]
        stats = json.loads(response.metadata["prefix_pass_k"])
        assert (stats["target_turn"], stats["max_forwards"], stats["forwards"], stats["unparsed_forwards"]) == (
            2,
            4,
            2,
            1,
        )
        with pytest.raises(AGENT.AgentSessionConflictError, match="one activation"):
            self._activate(agent, state)

    def test_a_dropped_call_fails_the_activation_instead_of_being_scored(self, prefix_root):
        agent = _session_agent(prefix_root)
        state = asyncio.run(agent._seed_agent_session_state(_seed()))

        async def drop(*args, **kwargs):
            raise ConnectionResetError("peer gone")

        state.tools._send = drop
        with pytest.raises(AGENT.SandboxExecError) as error:
            self._activate(agent, state)
        assert error.value.failure_kind == AGENT.TRANSPORT_PEER_DROP

    def test_close_hands_the_cookies_back_and_leaves_the_session_to_the_environment_server(self, prefix_root):
        agent = _session_agent(prefix_root)
        state = asyncio.run(agent._seed_agent_session_state(_seed()))
        state.tools.cookies["session"] = "renewed"
        close = asyncio.run(agent._close_agent_session_state(state))
        assert (close.agent_session_id, close.cleanup_confirmed, close.resources_cookies) == (
            "agent-session-7",
            True,
            {"session": "renewed"},
        )

    def test_the_agent_declares_session_support(self):
        assert AGENT.PrefixPassKAgent.supports_agent_sessions()


def _executor_config(**overrides):
    """A real configuration, as `_commit_policy_config` builds it, with any field replaceable."""
    fields = dict(
        name="agent",
        host="127.0.0.1",
        port=0,
        entrypoint="app.py",
        resources_server={"type": "resources_servers", "name": "resources"},
        model_server={"type": "responses_api_models", "name": "model"},
    )
    return AGENT.PrefixPassKAgentConfig(**(fields | overrides))


class TestToolExecutorConfig:
    def test_the_resources_server_executor_needs_function_calling(self):
        with pytest.raises(ValueError, match="function_calling"):
            _executor_config(tool_executor="resources_server")

    @pytest.mark.parametrize("option", ["commit_worktree", "uncommit_worktree", "record_git_state", "offline"])
    def test_sandbox_options_are_refused_without_a_sandbox(self, option):
        with pytest.raises(ValueError, match=option):
            _executor_config(tool_executor="resources_server", wire="function_calling", **{option: True})

    def test_a_setup_command_is_refused_without_a_sandbox(self):
        with pytest.raises(ValueError, match="setup_command need tool_executor: sandbox"):
            _executor_config(tool_executor="resources_server", wire="function_calling", setup_command="true")

    def test_a_resources_server_config_validates(self):
        config = _executor_config(tool_executor="resources_server", wire="function_calling", max_forwards=None)
        assert (config.tool_executor, config.max_forwards, config.on_unparsed_forward) == (
            "resources_server",
            None,
            "resample",
        )


# --- tool_executor: sandbox, in agent sessions ------------------------------------
# The SWE arms: the resources server starts the task sandbox, the Environment Server
# lends it with the seed, and the agent borrows it for the turn and releases it at close.

SUBMIT = "```mswea_bash_command\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```"
BACKTICKS_SPEC = {
    "target_turn": 2,
    "n_prefix_turns": 1,
    "prefix": [{"turn": 1, "action": "ls", "content": "```mswea_bash_command\nls\n```"}],
    "target": {"turn": 2, "action": "pwd", "content": "```mswea_bash_command\npwd\n```"},
}


class LentSandbox(FakeSandbox):
    """A sandbox an Environment Server lends: commands run, and the agent only disconnects."""

    def __init__(self, *results):
        super().__init__(*results)
        self.disconnects = 0

    async def disconnect(self):
        self.disconnects += 1


class LentRepo(RepoSandbox):
    """A real git repository, lent."""

    async def disconnect(self):
        pass


def _sandbox_seed(path="row-0.json", sandbox_access=SANDBOX_ACCESS, tool_accesses=()):
    return AGENT.AgentSeedSessionRequest(
        agent_session_id="agent-session-0",
        episode_id={"rollout_id": "r-0"},
        task_id={"taskset": "prefix_pass_k_verified", "task_id": "0"},
        tool_accesses=list(tool_accesses),
        sandbox_access=sandbox_access,
        agent_context={"artifacts": {"prefix_pass_k": {"path": path}}},
    )


@pytest.fixture
def sandbox_prefix_root(tmp_path):
    (tmp_path / "row-0.json").write_text(json.dumps(BACKTICKS_SPEC))
    (tmp_path / "no-content.json").write_text(json.dumps(BACKTICKS_SPEC | {"prefix": [{"action": "ls"}]}))
    (tmp_path / "bad-action.json").write_text(
        json.dumps(BACKTICKS_SPEC | {"prefix": [{"action": ["ls"], "content": ""}]})
    )
    return tmp_path


def _sandbox_agent(monkeypatch, root, sandbox, **config):
    """A backticks agent whose sessions borrow `sandbox`; returns it and the accesses it borrowed with."""
    agent = _bare_agent(
        **(
            dict(
                wire="backticks",
                agent_context_root=str(root),
                record_git_state=False,
                commit_worktree=False,
                uncommit_worktree=False,
                offline=False,
            )
            | config
        )
    )
    borrowed = []

    async def fake_borrow(access):
        borrowed.append(access)
        return sandbox

    monkeypatch.setattr(AGENT, "borrow", fake_borrow)
    monkeypatch.setattr(AGENT, "BorrowedSandbox", (LentSandbox, LentRepo))
    return agent, borrowed


def _seed_sandbox_session(agent, seed=None):
    return asyncio.run(agent._seed_agent_session_state(seed or _sandbox_seed()))


def _activate_sandbox(agent, state, texts=(SUBMIT,), before_generate=None):
    """The session's one activation, with the model replaced by `texts`; returns the response."""
    texts = iter(texts)

    async def fake_generate(request, messages, body):
        if before_generate is not None:
            before_generate()
        return next(texts), False

    object.__setattr__(agent, "_generate", fake_generate)
    object.__setattr__(agent, "_agent_session_id_from_request", lambda request: "agent-session-0")
    object.__setattr__(agent, "_require_agent_session", lambda session_id: state)
    body = AGENT.NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "task"}])
    return asyncio.run(agent.responses(SimpleNamespace(cookies={}), body))


def _stats(response):
    return json.loads(response.metadata["prefix_pass_k"])


class TestSandboxSession:
    def test_the_seed_borrows_the_lent_sandbox_and_reads_the_rows_prefix(self, monkeypatch, sandbox_prefix_root):
        sandbox = LentSandbox(_result("abc\n"))
        agent, borrowed = _sandbox_agent(monkeypatch, sandbox_prefix_root, sandbox)
        state = _seed_sandbox_session(agent)
        assert borrowed == [SANDBOX_ACCESS] and state.tools is sandbox
        assert (state.spec, state.max_forwards, state.initial_head) == (BACKTICKS_SPEC, 3, "abc")
        assert sandbox.commands == ["git rev-parse HEAD"]

    @pytest.mark.parametrize(
        "seed_kwargs, config, match",
        [
            ({"sandbox_access": None}, {}, "needs the task's sandbox"),
            ({"tool_accesses": [_grant()]}, {}, "takes no required tool grant"),
            ({"path": "no-content.json"}, {}, "has no content"),
            ({"path": "bad-action.json"}, {}, "not a command"),
            ({}, {"agent_context_root": None}, "no agent_context_root"),
        ],
    )
    def test_a_seed_this_agent_cannot_run_is_refused_before_borrowing(
        self, monkeypatch, sandbox_prefix_root, seed_kwargs, config, match
    ):
        agent, borrowed = _sandbox_agent(monkeypatch, sandbox_prefix_root, LentSandbox(_result()), **config)
        with pytest.raises(AGENT.AgentSeedRejectedError, match=match):
            _seed_sandbox_session(agent, _sandbox_seed(**seed_kwargs))
        assert borrowed == []

    def test_offline_cuts_name_resolution_before_reading_the_head(self, monkeypatch, sandbox_prefix_root):
        sandbox = LentSandbox(_result(), _result("abc\n"))
        agent, _ = _sandbox_agent(monkeypatch, sandbox_prefix_root, sandbox, offline=True)
        state = _seed_sandbox_session(agent)
        assert AGENT.RESOLV_CONF in sandbox.commands[0] and sandbox.commands[1] == "git rev-parse HEAD"
        assert state.initial_head == "abc"

    def test_setup_command_runs_before_the_head_is_read(self, monkeypatch, sandbox_prefix_root):
        sandbox = LentSandbox(_result(), _result("abc\n"))
        agent, _ = _sandbox_agent(
            monkeypatch, sandbox_prefix_root, sandbox, setup_command="git config core.fileMode false"
        )
        state = _seed_sandbox_session(agent)
        assert sandbox.commands == ["git config core.fileMode false", "git rev-parse HEAD"]
        assert state.initial_head == "abc"

    @pytest.mark.parametrize(
        "result", [_result(stdout="fatal: not a git repository", return_code=128), _result(error_type="timeout")]
    )
    def test_a_failed_setup_command_fails_the_seed_and_releases_the_sandbox(
        self, monkeypatch, sandbox_prefix_root, result
    ):
        sandbox = LentSandbox(result)
        agent, _ = _sandbox_agent(monkeypatch, sandbox_prefix_root, sandbox, setup_command="git config x y")
        with pytest.raises(RuntimeError, match="setup_command failed"):
            _seed_sandbox_session(agent)
        assert sandbox.commands == ["git config x y"] and sandbox.disconnects == 1

    def test_a_seed_that_fails_after_borrowing_releases_the_sandbox(self, monkeypatch, sandbox_prefix_root):
        sandbox = LentSandbox(_result(stderr="read-only file system", return_code=1))
        agent, _ = _sandbox_agent(monkeypatch, sandbox_prefix_root, sandbox, offline=True)
        with pytest.raises(RuntimeError, match="could not take the sandbox offline"):
            _seed_sandbox_session(agent)
        assert sandbox.disconnects == 1

    def test_one_activation_replays_samples_then_prepares_the_worktree(self, monkeypatch, sandbox_prefix_root):
        sandbox = LentSandbox(
            _result("abc\n"),
            _result("file\n"),
            _result("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"),
            _result("abc\n M f\n"),
            _result("diff --git a/f b/f\n"),
        )
        agent, _ = _sandbox_agent(
            monkeypatch,
            sandbox_prefix_root,
            sandbox,
            record_git_state=True,
            commit_worktree=True,
            uncommit_worktree=True,
        )
        state = _seed_sandbox_session(agent)
        uncommitted = []

        async def uncommit(sb, base):
            uncommitted.append(base)

        object.__setattr__(agent, "_uncommit_worktree", uncommit)
        response = _activate_sandbox(agent, state)
        stats = _stats(response)
        assert response.status != "failed"
        assert (stats["forwards"], stats["submitted"], stats["worktree_patch"]) == (1, True, "diff --git a/f b/f\n")
        head, replay, submit, git_state, patch, commit = sandbox.commands
        assert (head, "ls" in replay, "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in submit) == (
            "git rev-parse HEAD",
            True,
            True,
        )
        assert git_state.startswith("git rev-parse HEAD && git status") and "git diff --cached" in patch
        assert "commit -q --no-verify" in commit and uncommitted == ["abc"]
        with pytest.raises(AGENT.AgentSessionConflictError, match="one activation"):
            _activate_sandbox(agent, state)

    @pytest.mark.parametrize(
        "failure, kind",
        [
            (ConnectionResetError("Connection reset by peer"), "transport_peer_drop"),
            (SandboxExecResult(None, "execd failed to launch", 125, "sandbox"), "agent_run_error"),
        ],
    )
    def test_a_sandbox_failure_fails_the_turn_before_any_git_step(
        self, monkeypatch, sandbox_prefix_root, failure, kind
    ):
        """A command the sandbox could not run leaves a state no grade measures: the turn fails, unscored."""

        class Failing(LentSandbox):
            async def exec(self, command, timeout_s=None):
                self.commands.append(command)
                if command == "git rev-parse HEAD":
                    return _result("abc\n")
                if isinstance(failure, Exception):
                    raise failure
                return failure

        sandbox = Failing()
        agent, _ = _sandbox_agent(monkeypatch, sandbox_prefix_root, sandbox, record_git_state=True)
        state = _seed_sandbox_session(agent)

        async def must_not_touch_git(*args, **kwargs):
            raise AssertionError("git step ran on the failed sandbox")

        object.__setattr__(agent, "_git_state", must_not_touch_git)
        object.__setattr__(agent, "_worktree_patch", must_not_touch_git)
        with pytest.raises(AGENT.SandboxExecError) as error:
            _activate_sandbox(agent, state, texts=())
        assert error.value.failure_kind == kind

    def test_close_releases_the_lent_sandbox_and_leaves_it_running(self, monkeypatch, sandbox_prefix_root):
        sandbox = LentSandbox(_result("abc\n"))
        agent, _ = _sandbox_agent(monkeypatch, sandbox_prefix_root, sandbox)
        close = asyncio.run(agent._close_agent_session_state(_seed_sandbox_session(agent)))
        assert (close.agent_session_id, close.cleanup_confirmed, close.resources_cookies) == (
            "agent-session-0",
            True,
            None,
        )
        assert sandbox.disconnects == 1

    def test_close_during_a_turn_stops_it_before_confirming_cleanup(self, monkeypatch, sandbox_prefix_root):
        """A pending model call is cancelled and joined: no model call or git step runs after the close."""
        sandbox = LentSandbox(_result("abc\n"), _result("file\n"))
        agent, _ = _sandbox_agent(monkeypatch, sandbox_prefix_root, sandbox)
        state = _seed_sandbox_session(agent)
        calls = []

        async def scenario():
            entered, release = asyncio.Event(), asyncio.Event()

            async def pending_generate(request, messages, body):
                calls.append("model")
                entered.set()
                await release.wait()
                return SUBMIT, False

            object.__setattr__(agent, "_generate", pending_generate)
            object.__setattr__(agent, "_agent_session_id_from_request", lambda request: "agent-session-0")
            object.__setattr__(agent, "_require_agent_session", lambda session_id: state)
            body = AGENT.NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "task"}])
            turn = asyncio.ensure_future(agent.responses(SimpleNamespace(cookies={}), body))
            await entered.wait()
            commands_at_close = list(sandbox.commands)
            close = await agent._close_agent_session_state(state)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await turn
            await asyncio.sleep(0)
            return close, commands_at_close

        close, commands_at_close = asyncio.run(scenario())
        assert close.cleanup_confirmed is True and sandbox.disconnects == 1
        assert calls == ["model"] and sandbox.commands == commands_at_close
        again = asyncio.run(agent._close_agent_session_state(state))
        assert again.cleanup_confirmed is True and sandbox.disconnects == 1
        with pytest.raises(AGENT.AgentSessionConflictError, match="closing"):
            _activate_sandbox(agent, state)

    def test_a_turn_that_will_not_stop_leaves_cleanup_unconfirmed(self, monkeypatch, sandbox_prefix_root):
        sandbox = LentSandbox(_result("abc\n"))
        agent, _ = _sandbox_agent(monkeypatch, sandbox_prefix_root, sandbox)
        state = _seed_sandbox_session(agent)
        monkeypatch.setattr(AGENT, "TURN_STOP_TIMEOUT_S", 0.05)

        async def scenario():
            async def stubborn():
                while True:
                    try:
                        await asyncio.sleep(1)
                    except asyncio.CancelledError:
                        continue

            state.turn = asyncio.ensure_future(stubborn())
            await asyncio.sleep(0)
            close = await agent._close_agent_session_state(state)
            return close

        loop = asyncio.new_event_loop()
        try:
            close = loop.run_until_complete(scenario())
        finally:
            for task in asyncio.all_tasks(loop):
                task.cancel()
            loop.close()
        assert close.cleanup_confirmed is False and sandbox.disconnects == 1

    def test_outside_a_session_the_agent_refuses(self):
        agent = _bare_agent()
        object.__setattr__(agent, "_agent_session_id_from_request", lambda request: None)
        with pytest.raises(AGENT.HTTPException) as error:
            asyncio.run(agent.responses(SimpleNamespace(), SimpleNamespace()))
        assert error.value.status_code == 400 and "only in agent sessions" in error.value.detail

    def test_a_context_overflow_is_still_verified(self, monkeypatch, sandbox_prefix_root):
        """The overflow ends the turn on the rollout's state, which the Environment Server then grades."""
        sandbox = LentSandbox(_result("abc\n"), _result("file\n"), _result("diff --git a/f b/f\n"))
        agent, _ = _sandbox_agent(monkeypatch, sandbox_prefix_root, sandbox)
        state = _seed_sandbox_session(agent)

        async def post(**kwargs):
            return SimpleNamespace()

        async def refuse(response):
            error = AGENT.ClientResponseError(request_info=None, history=(), status=400)
            error.response_content = b"the model's context length is only 8192 tokens"
            raise error

        object.__setattr__(agent, "server_client", SimpleNamespace(post=post))
        object.__setattr__(agent, "url_path_for_request", lambda path, request: path)
        monkeypatch.setattr(AGENT, "raise_for_status", refuse)
        object.__setattr__(agent, "_agent_session_id_from_request", lambda request: "agent-session-0")
        object.__setattr__(agent, "_require_agent_session", lambda session_id: state)
        body = AGENT.NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "task"}])
        response = asyncio.run(agent.responses(SimpleNamespace(cookies={}), body))
        stats = _stats(response)
        assert response.status != "failed"
        assert (stats["context_overflow"], stats["forwards"], stats["worktree_patch"]) == (
            True,
            1,
            "diff --git a/f b/f\n",
        )


@pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None, reason="needs git and bash")
@pytest.mark.parametrize("prior_commit", [False, True])
@pytest.mark.parametrize("reject_commit", [False, True])
def test_required_commit_with_real_git(tmp_path, monkeypatch, reject_commit, prior_commit):
    """A successful commit leaves the candidate's work committed; a rejected one fails the turn, ungraded.

    `prior_commit`: the candidate committed a fix itself before the required commit was rejected. A
    committed-only verifier would pass it, so a rejection must never reach the verifier.
    """
    repo = LentRepo(tmp_path / "repo")
    repo.cwd.mkdir()
    initialized = repo.run("git init -q && printf base > tracked && git add tracked && git commit -qm base")
    assert initialized.returncode == 0, initialized.stderr
    assert repo.run("git config user.name seed && git config user.email seed@example.com").returncode == 0
    repo.ENV = {"PATH": os.environ["PATH"]}
    prefixes = tmp_path / "prefixes"
    prefixes.mkdir()
    (prefixes / "row-0.json").write_text(json.dumps(BACKTICKS_SPEC))
    agent, _ = _sandbox_agent(monkeypatch, prefixes, repo, commit_worktree=True, uncommit_worktree=True)
    state = _seed_sandbox_session(agent)

    def edit():
        """The candidate's work: a staged edit and a new file, maybe its own commit, maybe a broken identity."""
        (repo.cwd / "tracked").write_text("candidate change")
        if prior_commit:
            assert repo.run("git commit -qam fix").returncode == 0
        (repo.cwd / "new-file").write_text("untracked change")
        if reject_commit:
            assert repo.run("git config --local user.name ''").returncode == 0

    async def uncommit(sandbox, base):
        """Only a successful commit permits later Git mutations."""
        assert not reject_commit

    object.__setattr__(agent, "_uncommit_worktree", uncommit)
    response = _activate_sandbox(agent, state, before_generate=edit)
    stats = _stats(response)
    if reject_commit:
        assert response.status == "failed"
        assert "failure_outcome_action" not in response.model_extra
        assert stats["failure_outcome_action"] == "count_as_zero"
        assert json.loads(response.metadata[AGENT.AGENT_OUTCOME_METADATA_KEY])["failure_kind"] == (
            "git_worktree_commit_rejected"
        )
        assert "worktree commit rejected" in stats["failure_reason"]
    else:
        assert response.status != "failed" and "failure_kind" not in stats
        assert repo.run("git show HEAD:tracked").stdout == "candidate change"
        assert repo.run("git show HEAD:new-file").stdout == "untracked change"


@pytest.mark.parametrize(
    "failure,kind",
    [
        (_result(stderr="provider error", error_type="sandbox"), "provider_request_failed"),
        (_result(stderr="empty provider error marker", error_type=""), "provider_request_failed"),
        (_result(stderr="timed out", error_type="timeout"), "provider_io_timeout"),
        (ConnectionResetError("peer reset"), "transport_peer_drop"),
        (RuntimeError("provider error"), "provider_request_failed"),
        (TimeoutError("commit timed out"), "provider_io_timeout"),
    ],
)
def test_failed_required_commit_reports_a_classified_failure(monkeypatch, tmp_path, failure, kind):
    """A failed commit never produces an ordinary score: the turn fails with its cause, for the outcome policy."""
    response, stats, _ = _run_commit_attempt(monkeypatch, tmp_path, failure)
    assert response.status == "failed"
    assert json.loads(response.metadata[AGENT.AGENT_OUTCOME_METADATA_KEY])["failure_kind"] == kind
    assert (stats["exec_errors"], stats["failure_kind"], stats["failure_outcome_action"]) == (1, kind, "fail")
    assert "worktree commit failed" in stats["failure_reason"]
    report = response.model_extra["failure_report"]
    selected = report["events"][report["failure_id"]]
    # The event an Environment Server checks against the outcome: same kind, the agent's commit operation.
    assert (selected["boundary"], selected["operation"], selected["failure_kind"]) == (
        "agent",
        "agent.git_worktree_commit",
        kind,
    )
    assert "failure_outcome_action" not in response.model_extra


def test_successful_required_commit_completes():
    """A successful commit remains available to committed-only collectors."""
    sandbox = FakeSandbox(_result())
    asyncio.run(_bare_agent()._commit_worktree(sandbox))
    assert len(sandbox.commands) == 1
    assert "git add -A" in sandbox.commands[0]


def _commit_policy_config(**overrides):
    """Validate a real prefix-agent configuration with optional policy overrides."""
    return AGENT.PrefixPassKAgentConfig(
        name="agent",
        host="127.0.0.1",
        port=0,
        entrypoint="app.py",
        resources_server={"type": "resources_servers", "name": "resources"},
        model_server={"type": "responses_api_models", "name": "model"},
        **overrides,
    )


def _run_commit_attempt(monkeypatch, root, failure, *, policy=None):
    """A session turn whose required commit fails with `failure`; returns (response, stats, observed report)."""
    from nemo_gym.core import RequestFailureLog

    (root / "row-0.json").write_text(json.dumps(BACKTICKS_SPEC))
    commits = []

    class Committing(LentSandbox):
        async def exec(self, command, timeout_s=None):
            self.commands.append(command)
            if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in command:
                return _result("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n")
            if "commit -q --no-verify" not in command:
                return _result("abc\n" if command == "git rev-parse HEAD" else "")
            commits.append(command)
            if isinstance(failure, Exception):
                raise failure
            return failure

    agent, _ = _sandbox_agent(
        monkeypatch,
        root,
        Committing(),
        commit_worktree=True,
        uncommit_worktree=True,
        outcome_policy=policy or _commit_policy_config().outcome_policy,
    )
    state = _seed_sandbox_session(agent)

    async def uncommit(*args):
        """Reject mutations following any failed commit, independent of the selected outcome."""
        raise AssertionError("uncommit after a failed required commit")

    object.__setattr__(agent, "_uncommit_worktree", uncommit)
    with RequestFailureLog.capture() as log:
        response = _activate_sandbox(agent, state)
    assert len(commits) == 1
    return response, _stats(response), log.report


@pytest.mark.parametrize("action", ["count_as_zero", "fail"])
def test_commit_rejection_policy_is_saved_with_failure_report(monkeypatch, tmp_path, action):
    """A configured rejection decision survives JSON persistence, and only count_as_zero is declared."""
    from nemo_gym.core import FailureReportRow

    policy = _commit_policy_config(
        outcome_policy={
            "by_stage": {"verification": {"by_failure_kind": {"git_worktree_commit_rejected": action}}},
        }
    ).outcome_policy
    response, stats, observed = _run_commit_attempt(
        monkeypatch, tmp_path, _result(return_code=128, stderr="identity rejected"), policy=policy
    )
    assert (response.status, stats["failure_outcome_action"]) == ("failed", action)
    # Both decisions fail the turn: the Environment Server takes no counted zero from an agent yet.
    assert "failure_outcome_action" not in response.model_extra
    assert stats["failure_outcome_attribution"] == "model"
    report = FailureReportRow.report(stats)
    event = report.events[report.failure_id]
    assert (event.boundary, event.failure_kind, event.stage, event.operation) == (
        "agent",
        "git_worktree_commit_rejected",
        "verification",
        "agent.git_worktree_commit",
    )
    assert event.failure_reason.endswith("identity rejected")
    assert observed.events[event.event_id] == event


def test_rejection_attribution_is_independent_of_action(monkeypatch, tmp_path):
    """A benchmark may keep the counted zero while explicitly declining responsibility attribution."""
    policy = _commit_policy_config(
        outcome_policy={
            "classification": {
                "by_stage": {"verification": {"by_failure_kind": {"git_worktree_commit_rejected": "unknown"}}}
            },
        }
    ).outcome_policy
    response, stats, _ = _run_commit_attempt(monkeypatch, tmp_path, _result(return_code=1), policy=policy)
    assert response.status == "failed" and "failure_outcome_action" not in response.model_extra
    assert (stats["failure_outcome_action"], stats["failure_outcome_attribution"]) == ("count_as_zero", "unknown")
    assert (stats["failure_outcome_action"], stats["failure_outcome_attribution"]) == ("count_as_zero", "unknown")


@pytest.mark.parametrize("stage", [None, "agent", "seed", "verification"])
def test_provider_commit_failure_preserves_identity_stage_and_explicit_causes(monkeypatch, tmp_path, stage):
    """Forwarded provider events keep their identity and causes in the failed turn's report."""
    from nemo_gym.core import FailureBoundary, FailureReport, NgFailureEvent, SandboxFailureDetails, failure_report_for

    cause = NgFailureEvent(
        boundary=FailureBoundary.SANDBOX,
        failure_kind="provider_io_timeout",
        failure_reason="status read timed out",
        operation="status",
        stage=stage,
    )
    provider = NgFailureEvent(
        boundary=FailureBoundary.SANDBOX,
        failure_kind="provider_unavailable",
        http_status=503,
        failure_reason="backend unavailable",
        operation="exec",
        stage=stage,
        details=SandboxFailureDetails(provider="docker", sandbox_id="sandbox-id", provider_status_reason="missing"),
    )
    provider.__cause__ = cause
    original = failure_report_for(provider)
    response, stats, observed = _run_commit_attempt(monkeypatch, tmp_path, provider)
    assert (response.status, stats["failure_outcome_action"], stats["failure_kind"]) == (
        "failed",
        "fail",
        "provider_unavailable",
    )
    assert stats["failure_outcome_attribution"] == "evaluation"
    report = FailureReport.model_validate(response.model_extra["failure_report"])
    root = report.events[report.failure_id]
    assert (root.boundary, root.operation, root.stage, root.cause_id) == (
        "agent",
        "agent.git_worktree_commit",
        stage or "verification",
        provider.event_id,
    )
    for event_id, event in original.events.items():
        assert report.events[event_id] == observed.events[event_id] == event
    assert provider.__cause__ is cause and provider.stage == stage


def test_known_origin_selects_agent_policy_instead_of_verification_policy(monkeypatch, tmp_path):
    """An agent-stage event caught during commit preparation still uses its originating policy."""
    from nemo_gym.core import NgFailureEvent

    policy = _commit_policy_config(
        outcome_policy={
            "by_stage": {"agent": {"by_failure_kind": {"provider_unavailable": "count_as_zero"}}},
        }
    ).outcome_policy
    failure = NgFailureEvent(
        boundary="sandbox",
        failure_kind="provider_unavailable",
        failure_reason="agent operation failed",
        stage="agent",
    )
    response, stats, _ = _run_commit_attempt(monkeypatch, tmp_path, failure, policy=policy)
    assert (response.status, stats["failure_outcome_action"]) == ("failed", "count_as_zero")
    assert stats["failure_outcome_attribution"] == "evaluation"


@pytest.mark.parametrize("stage", ["agent", "seed", "verification", "cleanup"])
@pytest.mark.parametrize("action", ["retry", "verify"])
def test_commit_policy_rejects_unsupported_actions(stage, action):
    """The commit boundary cannot retry uncertain commands or select an unimplemented action."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="supports only fail and count_as_zero"):
        _commit_policy_config(outcome_policy={"by_stage": {stage: {"default_action": action}}})


def test_default_commit_policy_does_not_inherit_verifier_or_oom_retry_rules(monkeypatch, tmp_path):
    """An empty or partial override retains commit defaults instead of shared verifier retries."""
    from nemo_gym.core import NgFailureEvent

    policy = _commit_policy_config(
        outcome_policy={"classification": {"by_status_code": {429: "unknown"}}}
    ).outcome_policy
    failure = NgFailureEvent(
        boundary="sandbox",
        failure_kind="provider_oom_killed",
        failure_reason="OOM during preparation",
        stage="verification",
    )
    response, stats, _ = _run_commit_attempt(monkeypatch, tmp_path, failure, policy=policy)
    assert (response.status, stats["failure_outcome_action"]) == ("failed", "fail")
    rejection, rejected, _ = _run_commit_attempt(monkeypatch, tmp_path, _result(return_code=128), policy=policy)
    assert (rejected["failure_outcome_action"], rejected["failure_outcome_attribution"]) == ("count_as_zero", "model")
