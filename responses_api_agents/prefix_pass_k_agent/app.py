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

"""Prefix pass@K agent: replay a captured trajectory, then hand over at turn T.

The rollout replays the captured turns 1..T-1 into a fresh task container — the
assistant text verbatim, each action re-executed so the repo reaches the state
the trajectory was in — and from turn T the candidate model drives the agent to
finish. With `handover: midpoint` the candidate takes over part way to T instead (halfway
by default; see `handover_fraction`).
The resources server scores whatever patch results, so K rollouts of one
row give mean reward (n_pass/K) and true pass@K (n_pass >= 1) from Gym's own
`num_repeats` aggregation.

This reimplements mini-swe-agent's loop rather than driving the real CLI
through a replay proxy, in either of its two wires: backticks (one bash command
per turn inside a ```mswea_bash_command fence, an `<returncode>/<output>`
observation back) or function calling (`bash` tool calls, a JSON observation
per call), with a sentinel echo to submit. The loop is small; the part that
must not drift is the *wire* — see `ACTION_FENCE`, `render_observation` and
`render_tool_observation`, which mirror the captured harness exactly.

Every arm runs in an agent session, behind an Environment Server such as
`single_agent_turn_legacy`: the Environment Server seeds the resources session,
lends this agent what the episode acts on and the row's prefix
(`agent_context`), and verifies and closes the session after the turn. With
`tool_executor: sandbox` (the SWE arms) the resources server starts the task
container and the Environment Server lends it (`sandbox_access`); commands run
in it as bash. With `tool_executor: resources_server` the same loop drives an
environment whose state lives in the resources server rather than in a
container (AutomationBench): every call, replayed or generated, goes to the
`direct_http` grant's `POST /<tool name>`, and its text comes back as the tool
turn.

Terminal-Bench (benchmarks/prefix_pass_k/terminal_bench_2_1.yaml) turns on a set
of switches that reproduce its reference harness: the captured transcript shown
verbatim, commands in their own session, the sandbox's status text in the
observations, and a wait for background work before grading. Every one is off
by default.
"""

import asyncio
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from shlex import quote
from time import monotonic, time
from traceback import format_exc
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

from aiohttp import ClientConnectionError, ClientResponseError
from fastapi import HTTPException, Request
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator, model_validator

from nemo_gym.agents import (
    AGENT_OUTCOME_METADATA_KEY,
    AgentCloseSessionResponse,
    AgentOutcome,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionState,
    resolve_agent_context_artifact,
)
from nemo_gym.base_responses_api_agent import (
    BaseResponsesAPIAgentConfig,
    Body,
    SimpleResponsesAPIAgent,
)
from nemo_gym.client import request as http_request
from nemo_gym.config_types import ModelServerRef, ResourcesServerRef
from nemo_gym.core import (
    GIT_WORKTREE_COMMIT_REJECTED,
    PROVIDER_IO_TIMEOUT,
    PROVIDER_OOM_KILLED,
    PROVIDER_REQUEST_FAILED,
    FailureBoundary,
    FailureClass,
    FailureClassificationConfig,
    FailureReportRow,
    NgFailureEvent,
    OutcomeAction,
    OutcomeDecision,
    StageOutcomePolicyConfig,
    StagePolicyConfig,
    choose_stage_outcome,
    failure_report_for,
    observe_failure,
)
from nemo_gym.failure_kinds import AGENT_RUN_ERROR, TRANSPORT_PEER_DROP
from nemo_gym.openai_utils import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.sandbox import AsyncSandbox, BorrowedSandbox, borrow, sandbox_failure
from nemo_gym.server_runtime import TOOL_CALL_ID_HEADER, AgentContextArtifact, DirectHTTPToolAccess
from nemo_gym.server_utils import (
    get_response_json,
    is_nemo_gym_fastapi_entrypoint,
    raise_for_status,
)


# The action envelope of mini-swe-agent's backticks mode. The dataset builder
# uses the identical pattern; if these two ever diverge the replay silently
# stops matching the trajectory it is replaying.
ACTION_FENCE = re.compile(r"```mswea_bash_command\s*\n(.*?)\n?```", re.DOTALL)

# Echoing this is how the harness's prompt tells the model to submit.
SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

# A transcript too long for the model's context. vLLM has worded this as "This
# model's maximum context length is N tokens" and as "the model's context length
# is only N tokens"; the model server passes the body through. A request whose
# max_tokens alone exceeds the window is a config error and must still raise --
# vLLM words that one without "context length".
CONTEXT_OVERFLOW = re.compile(r"context length", re.IGNORECASE)

# How long a session's close waits for its cancelled turn to stop before reporting cleanup unconfirmed.
TURN_STOP_TIMEOUT_S = 30.0

# A chat model server folds a reasoning model's thinking into the reply as a
# leading <think> block. The harness keeps only the reply -- mini stores
# `content` and never `reasoning_content` -- so relay mode drops the block.
THINK_BLOCK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)

# `grade_wait_bg_s`: CPU ticks (1/100 s) that processes started after the
# sandbox came up may use per poll and still count as quiet, and how many quiet
# polls in a row end the wait. A finished build or download leaves at most a
# shell or two ticking; a compile, a model download or a server warming up
# spends hundreds.
GRADE_WAIT_POLL_S = 5.0
GRADE_WAIT_QUIET_TICKS = 25
GRADE_WAIT_QUIET_POLLS = 2
# `grade_wait_io`: bytes those processes may read and write per poll (sockets
# included) and still count as quiet. A download or a package install moves
# megabytes while spending little CPU; an idle shell or server moves none.
GRADE_WAIT_QUIET_IO_BYTES = 64 * 1024

# `offline` points the sandbox's resolver at a port nothing listens on, so every
# lookup fails at once, as it does in a container with no network.
RESOLV_CONF = "/etc/resolv.conf"
OFFLINE_RESOLVER = "nameserver 127.0.0.1\n"

# The captured harness elides observations longer than this, keeping a head and
# a tail. Reproduced exactly: an observation that differs in length from the
# captured one changes what the model reads.
OBSERVATION_LIMIT = 10000
OBSERVATION_HEAD = 5000
OBSERVATION_TAIL = 5000


def parse_action(content: str) -> Optional[str]:
    """The single bash command in an assistant turn, or None."""
    matches = ACTION_FENCE.findall(content or "")
    if len(matches) != 1:
        return None
    return matches[0].strip() or None


def is_submission(returncode: Any, output: str) -> bool:
    """mini-swe-agent's own test: the sentinel alone on the first line of a clean
    exit. A substring match would also end the rollout on, say, a `cat` of a file
    that happens to mention the sentinel."""
    lines = (output or "").lstrip().splitlines()
    return bool(lines) and lines[0].strip() == SUBMIT_SENTINEL and returncode == 0


def render_observation(returncode: Any, output: str, exception_info: Optional[str] = None) -> str:
    """Render a command result the way the captured harness did."""
    output = output or ""
    exception = f"<exception>{exception_info}</exception>\n" if exception_info else ""
    if len(output) < OBSERVATION_LIMIT:
        return f"{exception}<returncode>{returncode}</returncode>\n<output>\n{output}</output>"
    elided = len(output) - OBSERVATION_LIMIT
    return (
        f"{exception}<returncode>{returncode}</returncode>\n"
        "<warning>\n"
        "The output of your last command was too long.\n"
        "Please try a different command that produces less output.\n"
        "If you're looking at a file you can try use head, tail or sed to view a smaller number of lines selectively.\n"
        "If you're using grep or find and it produced too much output, you can use a more selective search pattern.\n"
        "If you really need to see something from the full command's output, "
        "you can redirect output to a file and then search in that file.\n"
        "</warning>\n"
        f"<output_head>\n{output[:OBSERVATION_HEAD]}\n</output_head>\n"
        f"<elided_chars>\n{elided} characters elided\n</elided_chars>\n"
        f"<output_tail>\n{output[-OBSERVATION_TAIL:]}\n</output_tail>"
    )


def format_error_observation(n_actions: int) -> str:
    """The harness's reply to a turn that did not carry exactly one action."""
    return (
        "Format error:\n\n"
        "<error>\n"
        f"Expected exactly 1 action, found {n_actions}.\n"
        "</error>\n\n"
        "Here is general guidance on how to format your response:\n\n"
        f"Please always provide EXACTLY ONE action in triple backticks, found {n_actions} actions.\n\n"
        "Please format your action in triple backticks as shown in <response_example>.\n\n"
        "<response_example>\n"
        "Here are some thoughts about why you want to perform the action.\n\n"
        "```mswea_bash_command\n"
        "<action>\n"
        "```\n"
        "</response_example>\n\n"
        "If you have completed your assignment, please consult the first message about how to\n"
        "submit your solution (you will not be able to continue working on this task after that)."
    )


def html_safe_json(value: Any) -> str:
    """Jinja's built-in `tojson`, which the function-calling harness's
    observation template goes through: ASCII-only json.dumps with <, >, & and '
    escaped to \\uXXXX. Measured on the captured DeepSWE traces: 617,715 escaped
    apostrophes against 4 literal ones, and those 4 are harness-authored text,
    not program output. Plain json.dumps would put characters into a replayed
    prefix that the trajectory never contained.
    """
    return (
        json.dumps(value, sort_keys=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("'", "\\u0027")
    )


def render_tool_observation(returncode: Any, output: str, exception_info: Optional[str] = None) -> str:
    """A command result as the function-calling harness renders it: JSON, not XML.

    `exception_info` (a timeout) is appended to the last field's line, not given
    its own -- the template's whitespace control puts it there.
    """
    output = output or ""
    exception = f', "exception_info": {html_safe_json(exception_info)}' if exception_info else ""
    if len(output) < OBSERVATION_LIMIT:
        return f'{{\n  "returncode": {returncode},\n  "output": {html_safe_json(output)}{exception}\n}}'
    return (
        "{\n"
        f'  "returncode": {returncode},\n'
        f'  "output_head": {html_safe_json(output[:OBSERVATION_HEAD])},\n'
        f'  "output_tail": {html_safe_json(output[-OBSERVATION_TAIL:])},\n'
        f'  "elided_chars": {len(output) - OBSERVATION_LIMIT},\n'
        f'  "warning": "Output too long."{exception}\n'
        "}"
    )


def tool_call_error_observation() -> str:
    """The function-calling harness's reply to a turn with no tool call.

    Replay uses it for captured turns, and relay mode for live ones. Through the
    base-model bridge a live generation with no usable call is never answered:
    the bridge returns a 502 and mini retries the identical request, so the
    failure costs its forward and leaves the transcript untouched.
    """
    return (
        "Tool call error:\n\n"
        "<error>\n"
        "No tool calls found in the response. Every response MUST include at least one tool call.\n"
        "</error>\n\n"
        "Here is general guidance on how to submit correct toolcalls:\n\n"
        "Every response needs to use the 'bash' tool at least once to execute commands.\n\n"
        "Call the bash tool with your command as the argument:\n"
        "- Tool: bash\n"
        '- Arguments: {"command": "your_command_here"}\n\n'
        "If you want to end the task, please issue the following command: "
        "`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`\n"
        "without any other command."
    )


def git_state(output: str, base_commit: Optional[str]) -> Dict[str, Any]:
    """Parse `git rev-parse HEAD && git status --porcelain`."""
    lines = output.splitlines()
    head = lines[0].strip() if lines else ""
    entries = [line for line in lines[1:] if len(line) >= 3]
    return {
        "head_moved": bool(base_commit) and bool(head) and head != base_commit,
        "staged_files": sum(1 for line in entries if line[0] not in " ?"),
        "untracked_files": sum(1 for line in entries if line.startswith("??")),
    }


def chat_content(content: Any) -> str:
    """Message content as the plain string chat completions takes. Content-part
    lists are joined with newlines, as the reference bridge normalised them."""
    if isinstance(content, list):
        parts = [part.get("text") or "" if isinstance(part, dict) else str(part) for part in content]
        return "\n".join(part for part in parts if part)
    return content or ""


def tool_call_commands(tool_calls: Optional[List[Dict[str, Any]]]) -> List[tuple]:
    """(call_id, command) for every `bash` call, in order.

    The harness executes EVERY call in a turn and answers each with its own tool
    message; replaying only the first silently skips commands (39 of the 120
    broad120 trials have a multi-call prefix turn). Blank placeholder entries
    some gateways leave in the array are skipped.
    """
    pairs = []
    for call in tool_calls or []:
        function = call.get("function") or {}
        if (function.get("name") or "").strip() != "bash":
            continue
        try:
            arguments = json.loads(function.get("arguments") or "")
        except (json.JSONDecodeError, TypeError):
            continue
        command = arguments.get("command") if isinstance(arguments, dict) else None
        if isinstance(command, str) and command.strip():
            pairs.append((call.get("id") or "", command))
    return pairs


def tool_call_requests(tool_calls: Optional[List[Dict[str, Any]]]) -> List[tuple]:
    """(call_id, tool name, arguments) for every named call, in order, for `tool_executor: resources_server`.

    Unlike `tool_call_commands`, no call is filtered by tool or argument shape: the resources server answers an
    unknown tool or malformed arguments with error text, as the captured harness did, and that answer is part of
    the transcript. Arguments that are a JSON string are decoded; anything else is sent as it is. Blank placeholder
    entries some gateways leave in the array are skipped.
    """
    requests = []
    for call in tool_calls or []:
        function = call.get("function") or {}
        name = (function.get("name") or "").strip()
        if not name:
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                pass
        requests.append((call.get("id") or "", name, arguments))
    return requests


def function_calling_spec_problem(spec: Any) -> Optional[str]:
    """What is wrong with a function-calling `prefix_pass_k` block an agent session would replay, or None.

    Each step of `prefix`, `target` and `suffix` needs a list of tool calls, each with a function name, and as many
    captured observations, if it carries them, as it has calls.
    """
    if not isinstance(spec, dict):
        return "the prefix_pass_k block is not an object"
    prefix, suffix, target = spec.get("prefix", []), spec.get("suffix", []), spec.get("target", {})
    if not isinstance(prefix, list) or not isinstance(suffix, list) or not isinstance(target, dict):
        return "prefix and suffix must be lists of steps, target a step"
    for where, step in [*(("prefix", s) for s in prefix), ("target", target), *(("suffix", s) for s in suffix)]:
        if where == "target" and not step:
            continue
        calls = step.get("tool_calls") if isinstance(step, dict) else None
        if not isinstance(calls, list) or not all(
            isinstance(call, dict) and isinstance((call.get("function") or {}).get("name"), str) for call in calls
        ):
            return f"a {where} step has no list of named tool calls"
        observations = step.get("captured_observations")
        if observations is not None and (not isinstance(observations, list) or len(observations) != len(calls)):
            return f"a {where} step's captured_observations do not pair with its tool calls"
    return None


def backticks_spec_problem(spec: Any) -> Optional[str]:
    """What is wrong with a backticks `prefix_pass_k` block an agent session would replay, or None.

    Each step of `prefix` needs its text (`content`) and its parsed command (`action`, null when the turn had none).
    """
    if not isinstance(spec, dict):
        return "the prefix_pass_k block is not an object"
    prefix, target = spec.get("prefix", []), spec.get("target", {})
    if not isinstance(prefix, list) or not isinstance(target, dict):
        return "prefix must be a list of steps, target a step"
    for step in prefix:
        if not isinstance(step, dict) or not isinstance(step.get("content"), str):
            return "a prefix step has no content"
        if step.get("action") is not None and not isinstance(step["action"], str):
            return "a prefix step's action is not a command"
    return None


def _default_commit_outcome_policy() -> StageOutcomePolicyConfig:
    """Count Git rejection as zero; leave execution failures ungraded without retrying commits."""
    shared = StageOutcomePolicyConfig()
    return StageOutcomePolicyConfig(
        classification={
            "by_stage": {"verification": {"by_failure_kind": {GIT_WORKTREE_COMMIT_REJECTED: FailureClass.MODEL}}}
        },
        by_stage={
            stage: StagePolicyConfig(
                default_action=OutcomeAction.FAIL,
                by_failure_kind=dict.fromkeys(rules.by_failure_kind, OutcomeAction.FAIL)
                | {GIT_WORKTREE_COMMIT_REJECTED: OutcomeAction.COUNT_AS_ZERO},
                by_status_code=dict.fromkeys(rules.by_status_code, OutcomeAction.FAIL),
                by_failure_class=dict.fromkeys(rules.by_failure_class, OutcomeAction.FAIL),
            )
            for stage, rules in shared.by_stage.items()
        },
    )


class PrefixPassKAgentConfig(BaseResponsesAPIAgentConfig):
    resources_server: ResourcesServerRef
    model_server: ModelServerRef
    outcome_policy: StageOutcomePolicyConfig = Field(default_factory=_default_commit_outcome_policy)

    @field_validator("outcome_policy", mode="before")
    @classmethod
    def retain_commit_policy_defaults(cls, value: object) -> object:
        """Merge partial overrides over commit-specific action and classification defaults."""
        defaults = _default_commit_outcome_policy()
        merged = StageOutcomePolicyConfig.overlay(defaults, value)
        if isinstance(merged, dict):
            classification = merged.get("classification", {})
            if isinstance(classification, FailureClassificationConfig):
                classification = classification.model_dump(mode="json", exclude_unset=True)
            if isinstance(classification, dict):
                merged["classification"] = OmegaConf.to_container(
                    OmegaConf.merge(defaults.classification.model_dump(mode="json"), classification)
                )
        return merged

    @field_validator("outcome_policy")
    @classmethod
    def require_supported_commit_actions(cls, policy: StageOutcomePolicyConfig) -> StageOutcomePolicyConfig:
        """Reject actions the commit boundary cannot execute, including retry."""
        for rules in [policy.default_policy, *policy.by_stage.values()]:
            actions = {
                rules.default_action,
                *rules.by_failure_kind.values(),
                *rules.by_status_code.values(),
                *rules.by_failure_class.values(),
            }
            if actions - {OutcomeAction.FAIL, OutcomeAction.COUNT_AS_ZERO}:
                raise ValueError("Prefix pass@K commit policy supports only fail and count_as_zero")
        return policy

    # Must match the wire the captured traces were shaped on (see the base-model
    # server). backticks: a fenced command in the assistant text, XML-ish
    # observations back as user turns. function_calling: a `bash` tool call, JSON
    # observations back as tool turns, spoken over chat completions because that
    # is the traces' native message shape.
    wire: Literal["backticks", "function_calling"] = "backticks"

    # Where actions run; both run in agent sessions. sandbox: bash in the task
    # container the resources server starts and the Environment Server lends
    # this agent's session (`sandbox_access`), for the SWE pools.
    # resources_server: each tool call is sent to `POST /<tool name>` of the
    # tool grant an Environment Server seeds this agent's session with, for
    # environments that hold their state in the resources server
    # (AutomationBench). It needs the function_calling wire, and none of the
    # sandbox or git options apply.
    tool_executor: Literal["sandbox", "resources_server"] = "sandbox"

    # The directory the `prefix_pass_k` artifact of a session's agent_context is
    # named under: one JSON file per row, holding the row's `prefix_pass_k`
    # block. A relative path is taken from the Gym root. Required by agent
    # sessions; prefixes run to hundreds of KB, past agent_context's inline limit.
    agent_context_root: Optional[str] = None

    # Exported before every replayed command. SWE-bench images run Python under
    # conda, and `Path.read_text()` uses the locale's preferred encoding: with no
    # UTF-8 locale it falls back to ASCII and dies on the first non-ASCII byte
    # ("UnicodeDecodeError: 'ascii' codec can't decode byte 0xe2"). The captured
    # trajectories ran under Docker where the image's own LANG applied, but the
    # resources server sets an explicit env on the sandbox spec, which drops it.
    # Without this, an edit command fails and the rollout scores a silent 0.
    exec_env: Dict[str, str] = Field(default_factory=lambda: {"LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"})

    # How each command is run. None: directly in the sandbox's shell. A list such
    # as ["bash", "-c"]: exec'd as `<interpreter> <command>`, the way
    # mini-swe-agent's DockerEnvironment runs it. That matters for BASH_ENV: a
    # fresh interpreter sources it at startup, which an in-shell export cannot.
    interpreter: Optional[List[str]] = None

    # Turns the candidate may take after the handover. The reference arms use 3:
    # the decisive turn plus a little room to recover from a format error. None
    # takes each row's own `prefix_pass_k.max_forwards`, for pools whose budget
    # depends on how much of the trajectory remains; 0 is the contamination
    # screen (the prefix alone must not resolve the task).
    max_forwards: Optional[int] = 3
    step_timeout: int = 60

    # Where the candidate takes over. "target": at the decisive turn T, after
    # replaying turns 1..T-1 (the base arms). "midpoint": part way from the first
    # turn to T, after replaying only turns 1..floor(handover_fraction * (T-1)),
    # so the candidate must find the decisive edit itself. A model that follows instructions needs
    # no hand-off at the very turn that resolves the task. The turns the
    # candidate now covers are added to its budget, so `max_forwards` keeps its
    # meaning: the room left once it reaches turn T.
    handover: Literal["target", "midpoint"] = "target"
    # How far toward T the "midpoint" handover sits: 0.5 is halfway.
    handover_fraction: float = Field(default=0.5, gt=0, lt=1)
    # A fixed number of turns after the handover for every row, in place of the
    # budget above. The post-trained arms use one per benchmark: the 90th
    # percentile of the midpoint budget over that benchmark's rows.
    forward_budget: Optional[int] = None

    # What a forward with no usable call costs. resample: the forward is spent
    # and the next one sees the same transcript (the SWE reference bridge).
    # stop: the candidate's turn ends, as a verifiers-style harness ends a
    # rollout on a turn without tool calls.
    on_unparsed_forward: Literal["resample", "stop"] = "resample"

    # Replay the captured assistant text of function-calling prefix turns next
    # to their calls. Off keeps `content: None`, as the SWE traces were
    # replayed; the model server decides whether the text reaches the prompt.
    replay_assistant_text: bool = False

    # Gold check: replay 1..T INCLUSIVE and take no model turns, which must
    # reproduce the trajectory's resolving patch. Run this before trusting any
    # score — a pass@K of 0 is more often a broken replay than a weak model.
    # Rows whose decisive turn is not the resolving one carry the rest of the
    # trajectory as `prefix_pass_k.suffix`, which is replayed after it.
    replay_through_target: bool = False

    # Commit the working tree before verification. DeepSWE v1.1 grading reads
    # only COMMITTED work (`git diff <base> HEAD`), but the decisive turns were
    # located by scoring the working tree (`git add -A && git diff --cached
    # <base>`), and only 4 of the 120 broad120 trials had committed before T.
    # Without this the gold check fails on nearly every row and an arm scores ~0.
    commit_worktree: bool = False

    # The opposite collector: the SWE-bench server grades `git diff` -- unstaged
    # edits to tracked files -- so a rollout that commits, stages or creates its
    # fix is graded as if it never made it. Before grading, fold everything since
    # the starting commit back into unstaged edits (new files as intent-to-add),
    # the same set `git add -A && git diff --cached <base>` located the decisive
    # turns with. Without it, arms that commit or stage often score low.
    uncommit_worktree: bool = False

    # Record the repository's git state before grading: whether HEAD moved off
    # where the sandbox started, and how many files are staged or untracked. The
    # SWE-bench server grades `git diff` -- unstaged edits to tracked files --
    # while the decisive turns were located with `git add -A && git diff
    # --cached <base>`, which also counts commits, staged and new files. These
    # counts show whether that difference costs a rollout its patch.
    record_git_state: bool = False

    # Take the sandbox offline before the replay, for traces captured with no
    # network (SWE-bench Pro's ran under `docker run --network none`). Their
    # prefixes try to fetch the upstream fix -- `pip download`, `git clone` --
    # which must fail as it did, not leave the solution in the sandbox. The
    # resources server owns this sandbox and grades in a fresh one that needs
    # the network, so no sandbox-wide policy fits; instead hostnames stop
    # resolving ("Could not resolve host", the capture's own error), while
    # localhost and the exec channel keep working.
    offline: bool = False

    # Post-trained candidates. The reference sent base checkpoints through its
    # base-model bridge (rendered transcript, steer, prefill), but relayed mini's
    # own request to a post-trained model unchanged. Relay mode does the same:
    # the tool schema rides in each function-calling request, and a reply with
    # no usable tool call is answered with mini's tool-call error and kept in
    # the transcript, as mini keeps it, instead of being resampled -- the
    # bridge's 502-and-retry has no counterpart on the relay path. Pair it with
    # a chat model server (see benchmarks/prefix_pass_k/post_trained_model.yaml).
    relay: bool = False
    # The tool schema relay mode sends on the function-calling wire: a JSON array
    # of OpenAI tool definitions, as base_model's `tool_definitions_json`.
    tool_definitions_json: Optional[str] = None

    # Terminal-Bench (benchmarks/prefix_pass_k/terminal_bench_2_1.yaml turns all
    # of these on; every one is off by default, so the other arms are
    # unchanged). They reproduce the harness the Terminal-Bench traces were
    # captured and the reference arms were measured with: Gym's
    # mini_swe_agent_sandboxed_agent on the function-calling wire, read by a
    # base checkpoint through a ```bash fence (base_model `wire: fence`).
    #
    # What the candidate reads of the prefix. "live": the replay's own output.
    # "captured": each step's `captured_messages` -- the trajectory's assistant
    # text, tool calls and observations, verbatim -- while the step's
    # `commands` still run to bring the sandbox to the trajectory's state. The
    # reference candidates read the source model's recorded transcript, so the
    # first prompt is fixed per row; a live replay differs in timings, temp
    # paths and the output of work left running in the background.
    prefix_transcript: Literal["live", "captured"] = "live"
    # Run every command in a session of its own (`setsid -w`). The sandbox's
    # exec daemon kills a finished command's process group, so `server &` would
    # die with the command that started it; Terminal-Bench tasks expect it to
    # keep running, as it does under `docker exec`.
    new_session: bool = False
    # Report a command the way mini_swe_agent_sandboxed_agent did: the sandbox's
    # own status text ("exit status 1", "signal: killed") is appended to the
    # output, and a command killed at the timeout is reported by that text, not
    # as a TimeoutExpired. The captured observations carry that text, so the
    # candidate's own observations must as well.
    sandboxed_harness_output: bool = False
    # Keep the candidate's generated text on its own turns, as relay mode does.
    # On the fence wire the next prompt then shows the generation as written
    # followed by the command parsed from it, as the reference arms' did.
    keep_candidate_text: bool = False
    # A candidate command that mentions the submit sentinel submits without
    # running, as the reference takeover did; otherwise it runs and submits only
    # if it prints the sentinel (mini's own test).
    submit_without_running: bool = False
    # Before grading, wait until no process started after the sandbox came up
    # still uses CPU, for at most this many seconds. Prefixes leave builds,
    # downloads and servers running in the background; without the wait,
    # whether they finish before the tests run depends on how long the model
    # took to answer, i.e. on the serving stack rather than the checkpoint.
    grade_wait_bg_s: Optional[float] = Field(default=None, gt=0)
    # With `grade_wait_bg_s`, a process that still reads or writes (files or
    # sockets) also counts as busy. A CPU-only wait ends while a download or an
    # `apt-get install` is still running, and the tests then find dpkg locked.
    grade_wait_io: bool = False
    # Read the repository's commit when the session is seeded, the base of
    # `worktree_patch` and the git state. Off for Terminal-Bench, whose sandboxes
    # are not a repository under test: where the task's own directory is one,
    # the scratch-index `git add -A` would write objects into it and refresh its
    # index, which the reference never did.
    track_git: bool = True

    debug: bool = False

    @model_validator(mode="after")
    def check_tool_executor(self) -> "PrefixPassKAgentConfig":
        if self.tool_executor == "resources_server":
            if self.wire != "function_calling":
                raise ValueError("tool_executor: resources_server needs wire: function_calling")
            sandbox_only = [
                name
                for name in (
                    "commit_worktree",
                    "uncommit_worktree",
                    "record_git_state",
                    "offline",
                    "prefix_transcript",
                    "new_session",
                    "sandboxed_harness_output",
                    "grade_wait_bg_s",
                    "report_agent_sandbox_oom",
                )
                if getattr(self, name) not in (None, False, "live")
            ]
            if sandbox_only:
                raise ValueError(f"{', '.join(sandbox_only)} need tool_executor: sandbox")
        return self


class SandboxExecError(Exception):
    """The sandbox failed to run a command at all (e.g. a connection reset).

    Not program output, and not retryable -- the command may already have run --
    so the attempt can no longer replay the trajectory faithfully: it is aborted
    and its sample masked rather than scored.
    """

    def __init__(self, failure_kind: str, reason: str) -> None:
        super().__init__(reason)
        self.failure_kind = failure_kind


# The resources server's own POST routes share the path space of its tools. A tool call must never reach them:
# `/seed_session` with the session's cookies would replace the task's state, and `/verify` would end the session.
RESERVED_TOOL_NAMES = frozenset({"seed_session", "verify", "close_session", "aggregate_metrics", "mcp", "run"})
# The alphabet of function names. Anything else (a slash, a dot segment, percent-encoding, a query) could address
# another path than `/<tool name>`.
TOOL_NAME = re.compile(r"[A-Za-z0-9_-]+")
# The Gym checkout this agent runs from; a relative `agent_context_root` is taken from here.
GYM_ROOT = Path(__file__).resolve().parents[2]


class ResourcesServerTools:
    """The episode's tools on the resources server, through the session's `direct_http` grant.

    `tool_executor: resources_server` passes one of these wherever the sandbox
    executor passes its container. Every reply the server gives, whatever its
    status, is the tool turn the model reads, as `simple_agent` hands it over:
    an unknown tool or bad arguments are the model's mistake to see. A lost
    session answers 404 too, and the Environment Server's `/verify` masks its
    sample. A call the server never answers (a broken connection) raises
    SandboxExecError: the call may already have changed the state, so it is
    never sent twice, and the attempt fails rather than being scored.

    A name that is not a tool's (one of the server's own routes, or not a
    function name at all) is not sent: the model reads an error as the tool
    turn, as it does for an unknown tool.

    The Environment Server owns the session: it seeded it before this agent's
    turn, and it verifies and closes it after, whatever ended the turn.
    """

    def __init__(self, access: DirectHTTPToolAccess, *, send: Any = None) -> None:
        self.base_url = str(access.base_url).rstrip("/")
        self.headers = dict(access.headers)
        self.cookies = dict(access.cookies)
        # Tests replace the HTTP client.
        self._send = send or http_request

    async def call(self, name: str, arguments: Any, call_id: str = "") -> str:
        if name in RESERVED_TOOL_NAMES or not TOOL_NAME.fullmatch(name):
            return f"Tool {name!r} does not exist."
        headers = self.headers | ({TOOL_CALL_ID_HEADER: call_id} if call_id else {})
        try:
            # A tool call can change the session's state, so a connection dropped after the request was sent is
            # not resent: the first copy may have run. A connection that was never made is still retried.
            response = await self._send(
                method="POST",
                url=f"{self.base_url}/{name}",
                json=arguments,
                cookies=self.cookies,
                headers=headers,
                _internal=True,
                _resend_after_disconnect=False,
            )
            body = (await response.content.read()).decode()
        except Exception as exc:
            print("prefix_pass_k: tool call failed", format_exc(), file=sys.stderr)
            kind = (
                TRANSPORT_PEER_DROP if isinstance(exc, (ConnectionError, ClientConnectionError)) else AGENT_RUN_ERROR
            )
            raise SandboxExecError(kind, f"tool call {name} failed: {type(exc).__name__}: {exc}"[:500]) from exc
        # The session's cookies travel on, as simple_agent keeps them, and go back to the Environment Server at close.
        self.cookies.update(
            {str(key): str(getattr(value, "value", value)) for key, value in (response.cookies or {}).items()}
        )
        return body

    async def stop(self) -> None:
        """There is no container to stop, and the session is the Environment Server's to close."""


class PrefixPassKContext(BaseModel):
    """The agent_context a session is seeded with: the row's prefix, as a file under `agent_context_root`."""

    model_config = ConfigDict(extra="forbid")

    # Optional so that a seed without it reaches the agent's own refusals, a lent sandbox's first.
    prefix_pass_k: Optional[AgentContextArtifact] = None


@dataclass
class PrefixPassKSession(AgentSessionState):
    # Where the turn's actions run: the lent sandbox, or the resources server's tools.
    tools: BorrowedSandbox | ResourcesServerTools
    # The row's `prefix_pass_k` block, read from the seed's artifact.
    spec: Dict[str, Any]
    # The budget, checked at seed so a malformed row is refused before any model call.
    max_forwards: int
    # The sandbox's commit when the session was seeded: the base of the rollout's patch and git state. The task
    # image need not sit at the row's `base_commit`, and the question is what the rollout changed.
    initial_head: Optional[str] = None
    # `grade_wait_bg_s`: the processes that existed when the session was seeded (the sandbox's own daemons,
    # services the image starts), which never hold up the grading wait; or why they could not be read.
    process_baseline: Optional[set] = None
    process_baseline_error: Optional[str] = None
    activated: bool = False
    # The activation's work, cancelled and joined at close so nothing runs after cleanup is confirmed.
    turn: Optional[asyncio.Task] = None
    closing: bool = False
    released: bool = False


class PrefixPassKAgent(SimpleResponsesAPIAgent):
    config: PrefixPassKAgentConfig

    agent_context_model = PrefixPassKContext

    def multiple_workers_unsupported_reason(self) -> Optional[str]:
        return "the agent keeps each session's sandbox or tools in process"

    def _max_forwards(self, spec: Dict[str, Any]) -> int:
        """The candidate's budget: the configured one, or with `max_forwards: null` the row's own."""
        if self.config.max_forwards is not None:
            return self.config.max_forwards
        if spec.get("max_forwards") is None:
            raise ValueError("max_forwards is None, so every row needs prefix_pass_k.max_forwards")
        try:
            # The config field's own validation: 3 and 3.0 are budgets, 1.9 is not.
            return TypeAdapter(int).validate_python(spec["max_forwards"])
        except ValidationError as error:
            raise ValueError(f"prefix_pass_k.max_forwards must be an integer, got {spec['max_forwards']!r}") from error

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> PrefixPassKSession:
        """Take what the episode acts on and the row's prefix; refuse (422) a seed this agent cannot run."""
        accesses = self.effective_tool_accesses(body)
        direct = [access for access in accesses if isinstance(access, DirectHTTPToolAccess)]
        if self.config.tool_executor == "resources_server":
            if body.sandbox_access is not None:
                raise AgentSeedRejectedError(
                    "prefix_pass_k_agent with tool_executor: resources_server does not support sandbox access: its "
                    "agent sessions run tools through the resources server's grant"
                )
            if len(direct) != 1 or any(access.required for access in accesses if access not in direct):
                raise AgentSeedRejectedError(
                    "prefix_pass_k_agent needs exactly one direct_http tool grant and no other required grant; "
                    "set resources_tool_transports: [direct_http] on the Environment Server"
                )
        else:
            if body.sandbox_access is None:
                raise AgentSeedRejectedError(
                    "prefix_pass_k_agent with tool_executor: sandbox needs the task's sandbox: put it behind an "
                    "Environment Server whose resources server lends one (single_agent_turn_legacy)"
                )
            if any(access.required for access in accesses):
                raise AgentSeedRejectedError(
                    "prefix_pass_k_agent with tool_executor: sandbox runs every command in the lent sandbox and "
                    "takes no required tool grant; set resources_tool_transports: [] on the Environment Server"
                )
        spec, max_forwards = self._seed_prefix(body)
        if self.config.tool_executor == "resources_server":
            return PrefixPassKSession(
                request=body, tools=ResourcesServerTools(direct[0]), spec=spec, max_forwards=max_forwards
            )

        sandbox = await borrow(body.sandbox_access)
        try:
            if self.config.offline:
                await self._take_offline(sandbox)
            baseline, baseline_error = None, None
            if self.config.grade_wait_bg_s:
                try:
                    baseline = set(await self._process_cpu(sandbox))
                except Exception as exc:
                    # The wait is skipped and the rollout says why; the replay itself is unaffected.
                    baseline_error = f"baseline_error: {type(exc).__name__}"
            initial_head = await self._head(sandbox) if self.config.track_git else None
        except BaseException:
            # The seed failed: release the client, then let the Environment Server see why.
            await sandbox.disconnect()
            raise
        return PrefixPassKSession(
            request=body,
            tools=sandbox,
            spec=spec,
            max_forwards=max_forwards,
            initial_head=initial_head,
            process_baseline=baseline,
            process_baseline_error=baseline_error,
        )

    def _seed_prefix(self, body: AgentSeedSessionRequest) -> tuple[Dict[str, Any], int]:
        """The row's `prefix_pass_k` block from the seed's agent_context file, and the candidate's budget."""
        context = self.parse_agent_context(body)
        if context is None or context.prefix_pass_k is None:
            raise AgentSeedRejectedError("prefix_pass_k_agent needs the row's prefix in agent_context.prefix_pass_k")
        if self.config.agent_context_root is None:
            raise AgentSeedRejectedError("prefix_pass_k_agent has no agent_context_root to read prefixes under")
        root = Path(self.config.agent_context_root)
        path = resolve_agent_context_artifact(context.prefix_pass_k, GYM_ROOT / root, kind="file")
        try:
            spec = json.loads(path.read_text())
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise AgentSeedRejectedError(f"prefix file {context.prefix_pass_k.path!r} is not JSON: {error}") from None
        check = function_calling_spec_problem if self.config.wire == "function_calling" else backticks_spec_problem
        problem = check(spec)
        if problem is not None:
            raise AgentSeedRejectedError(f"prefix file {context.prefix_pass_k.path!r}: {problem}")
        try:
            return spec, self._max_forwards(spec)
        except ValueError as error:
            raise AgentSeedRejectedError(str(error)) from None

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        assert isinstance(state, PrefixPassKSession)
        # No new turn starts, and one still running (an episode deadline, a lost activation request) is cancelled
        # and joined, so nothing this session started runs after it confirms cleanup.
        state.closing = True
        stopped = True
        if state.turn is not None and not state.turn.done():
            state.turn.cancel()
            done, _ = await asyncio.wait({state.turn}, timeout=TURN_STOP_TIMEOUT_S)
            stopped = bool(done)
        # The resources session is the Environment Server's to close.
        if isinstance(state.tools, BorrowedSandbox):
            # The resources server started the sandbox and stops it; this agent only releases its client, once.
            if not state.released:
                await state.tools.disconnect()
                state.released = True
            return AgentCloseSessionResponse(
                agent_session_id=state.request.agent_session_id, cleanup_confirmed=stopped
            )
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            cleanup_confirmed=stopped,
            resources_cookies=state.tools.cookies,
        )

    def _wrap(self, command: str) -> str:
        """The command as the sandbox shell must run it to behave like the harness.

        Env vars are exported rather than passed as the sandbox's `env`, which
        would replace the container's own environment (PATH, conda) rather than
        add to it. stderr is merged into stdout in order, as the harness's
        subprocess did (stderr=STDOUT), so the observation never depends on how
        a provider splits the two streams.
        """
        exports = "".join(f"export {name}={quote(value)}; " for name, value in (self.config.exec_env or {}).items())
        if self.config.interpreter:
            interpreter = " ".join(quote(part) for part in self.config.interpreter)
            run = f"exec {interpreter} {quote(command)} 2>&1"
        else:
            run = f"exec 2>&1; {command}"
        if self.config.new_session:
            return f"{exports}exec setsid -w /bin/sh -c {quote(run)}"
        return f"{exports}{run}"

    def _render(self, returncode: Any, output: str, exception_info: Optional[str] = None) -> str:
        if self.config.wire == "function_calling":
            return render_tool_observation(returncode, output, exception_info)
        return render_observation(returncode, output, exception_info)

    async def _run(self, sandbox: AsyncSandbox, command: str) -> tuple[Any, str, Optional[str]]:
        """Run one action; return (returncode, output, exception_info) the way the
        harness's environment reports them."""
        # The harness reports a timeout as Python's subprocess.TimeoutExpired,
        # quoting the RAW command -- not the wrapped one actually executed.
        timeout_info = (
            "An error occurred while executing the command: "
            f"Command '{command}' timed out after {self.config.step_timeout} seconds"
        )
        started = monotonic()
        try:
            result = await sandbox.exec(self._wrap(command), timeout_s=self.config.step_timeout)
        except TimeoutError:
            return -1, "", timeout_info
        except Exception as exc:
            # An infrastructure failure, not program output: answering it as a
            # failed command would let the attempt go on and be scored.
            print("prefix_pass_k: exec failed", format_exc(), file=sys.stderr)
            kind = (
                TRANSPORT_PEER_DROP if isinstance(exc, (ConnectionError, ClientConnectionError)) else AGENT_RUN_ERROR
            )
            if self.config.report_agent_sandbox_oom and getattr(exc, "failure_kind", None) == PROVIDER_OOM_KILLED:
                # The provider's own evidence that the sandbox ran out of memory: kept, so the turn reports it.
                kind = PROVIDER_OOM_KILLED
            raise SandboxExecError(kind, f"sandbox exec failed: {type(exc).__name__}: {exc}"[:500]) from exc
        # Providers may return an infrastructure failure instead of raising it.
        if result.error_type and result.error_type != "timeout":
            raise SandboxExecError(
                AGENT_RUN_ERROR,
                f"sandbox exec failed ({result.error_type}): {result.stderr or 'no details'}"[:500],
            )
        # stdout is the command's merged output. stderr is the SANDBOX's status
        # text -- "exit status 1", "signal: killed" -- never program output: the
        # harness would not show it, and appending it put "exit status 1" under
        # every grep that matched nothing.
        output = result.stdout or ""
        if self.config.sandboxed_harness_output:
            # Except in the harness the Terminal-Bench traces were captured with,
            # which did show it (see the field).
            if result.error_type == "timeout":
                return -1, output, timeout_info
            if result.stderr:
                output += ("" if not output or output.endswith("\n") else "\n") + result.stderr
            return result.return_code, output, None
        if self.config.debug and result.stderr:
            print(f"prefix_pass_k: sandbox status {result.stderr!r}", file=sys.stderr)
        # Not every provider types a timeout: OpenSandbox kills the command and
        # reports rc -1 with "signal: killed", like any other killed command.
        # Elapsed time is what tells the two apart.
        if result.error_type == "timeout" or (
            result.return_code == -1 and monotonic() - started >= self.config.step_timeout
        ):
            return -1, output, timeout_info
        return result.return_code, output, None

    async def _exec(self, sandbox: AsyncSandbox, command: str) -> tuple[str, bool]:
        """Run one action; return (its observation for this wire, whether it submitted)."""
        returncode, output, exception_info = await self._run(sandbox, command)
        return self._render(returncode, output, exception_info), is_submission(returncode, output)

    async def _replay_step(
        self,
        sandbox: AsyncSandbox,
        messages: List[Dict[str, Any]],
        step: Dict[str, Any],
        stats: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Replay one captured turn; return whether it submitted.

        Used for the prefix and, in the gold check, for the decisive turn, so the
        two can never be replayed differently.
        """
        action = step.get("action")
        if isinstance(sandbox, ResourcesServerTools):
            return await self._replay_tool_step(sandbox, messages, step, stats)
        if self.config.prefix_transcript == "captured":
            return await self._replay_captured_step(sandbox, messages, step, stats)
        if self.config.wire == "function_calling":
            tool_calls = step.get("tool_calls") or []
            commands = tool_call_commands(tool_calls)
            if not commands:
                # No call ran; the harness answered with a format error as a
                # user turn, taken from the trace when it was captured.
                messages.append({"role": "assistant", "content": step.get("content") or ""})
                messages.append({"role": "user", "content": step.get("observation") or tool_call_error_observation()})
                return False
            # The captured calls verbatim, ids and argument strings included:
            # they are rendered back into every later prompt.
            content = (step.get("content") or None) if self.config.replay_assistant_text else None
            messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
            captured = dict(zip([call.get("id") for call in tool_calls], step.get("captured_observations") or []))
            overrides = step.get("replay_commands") or {}
            for call_id, command in commands:
                if call_id in overrides:
                    # The capture timed out partway through this command, and
                    # finishing it would change the repository: run only what
                    # completed, and show what the harness showed.
                    await self._run(sandbox, overrides[call_id])
                    messages.append({"role": "tool", "tool_call_id": call_id, "content": captured[call_id]})
                    continue
                observation, submitted = await self._exec(sandbox, command)
                messages.append({"role": "tool", "tool_call_id": call_id, "content": observation})
                if stats is not None and call_id in captured:
                    # Fidelity gauge: the replayed environment answering exactly
                    # as the captured one did. Timings and temp paths legitimately
                    # differ; a low rate means the replay is off.
                    stats["prefix_observations_compared"] += 1
                    stats["prefix_observations_identical"] += observation == captured[call_id]
                if submitted:
                    return True
            return False

        messages.append({"role": "assistant", "content": step.get("content") or ""})
        submitted = False
        if action:
            observation, submitted = await self._exec(sandbox, action)
        else:
            # A format-error turn ran nothing, so its observation is harness
            # text captured from the trace rather than program output.
            observation = step.get("observation") or format_error_observation(0)
        messages.append({"role": "user", "content": observation})
        return submitted

    async def _replay_captured_step(
        self,
        sandbox: AsyncSandbox,
        messages: List[Dict[str, Any]],
        step: Dict[str, Any],
        stats: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """`prefix_transcript: captured`: run the step's commands for their effect
        on the sandbox, and show the step exactly as it was captured.

        `commands` lists what the capture actually executed, as
        {"call_id", "command"}: a call the harness never answered, or the
        submission, is shown but not run.
        """
        captured = [dict(message) for message in step.get("captured_messages") or []]
        observations = {
            message.get("tool_call_id"): message.get("content")
            for message in captured
            if message.get("role") == "tool"
        }
        for item in step.get("commands") or []:
            observation, _ = await self._exec(sandbox, item["command"])
            call_id = item.get("call_id")
            if stats is not None and call_id in observations:
                # The same fidelity gauge as the live replay: the transcript does
                # not show this output, but a low rate still means the replay is off.
                stats["prefix_observations_compared"] += 1
                stats["prefix_observations_identical"] += observation == observations[call_id]
        messages.extend(captured)
        return False

    async def _replay_tool_step(
        self,
        tools: ResourcesServerTools,
        messages: List[Dict[str, Any]],
        step: Dict[str, Any],
        stats: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Replay one captured function-calling turn through the resources server's tools.

        Every call runs, in order, and is answered with the server's text. There
        is no submission: the episode ends when the calls run out.
        """
        tool_calls = step.get("tool_calls") or []
        content = (step.get("content") or None) if self.config.replay_assistant_text else None
        messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
        captured = dict(zip([call.get("id") for call in tool_calls], step.get("captured_observations") or []))
        for call_id, name, arguments in tool_call_requests(tool_calls):
            observation = await tools.call(name, arguments, call_id)
            messages.append({"role": "tool", "tool_call_id": call_id, "content": observation})
            if stats is not None and call_id in captured:
                stats["prefix_observations_compared"] += 1
                stats["prefix_observations_identical"] += observation == captured[call_id]
        return False

    async def _replay_prefix(
        self,
        sandbox: AsyncSandbox,
        messages: List[Dict[str, Any]],
        prefix: List[Dict[str, Any]],
        stats: Dict[str, Any],
    ) -> None:
        """Re-run turns 1..T-1 so the container reaches the trajectory's state."""
        for step in prefix:
            await self._replay_step(sandbox, messages, step, stats)

    async def _head(self, sandbox: AsyncSandbox) -> Optional[str]:
        try:
            result = await sandbox.exec("git rev-parse HEAD", timeout_s=60)
        except Exception:
            return None
        return (result.stdout or "").strip() or None

    async def _git_state(self, sandbox: AsyncSandbox, base_commit: Optional[str]) -> Dict[str, Any]:
        """HEAD movement and staged/untracked file counts, for `record_git_state`."""
        try:
            result = await sandbox.exec("git rev-parse HEAD && git status --porcelain", timeout_s=120)
        except Exception:
            print("prefix_pass_k: git state failed", format_exc(), file=sys.stderr)
            return {}
        return git_state(result.stdout or "", base_commit)

    async def _commit_worktree(self, sandbox: AsyncSandbox) -> None:
        """Commit staged and untracked changes, preserving typed provider failures as causes."""
        try:
            result = await sandbox.exec(
                "git add -A && git -c commit.gpgsign=false commit -q --no-verify --allow-empty "
                "-m 'prefix pass@K: working tree'",
                timeout_s=300,
            )
        except NgFailureEvent:
            raise
        except Exception as exc:
            kind = PROVIDER_IO_TIMEOUT if isinstance(exc, TimeoutError) else PROVIDER_REQUEST_FAILED
            if isinstance(exc, (ConnectionError, ClientConnectionError)):
                kind = TRANSPORT_PEER_DROP
            raise sandbox_failure(
                operation="exec",
                failure_kind=kind,
                reason=f"worktree commit failed: {type(exc).__name__}: {exc}"[:500],
                cause=exc,
            ) from exc
        if result.error_type is not None:
            raise sandbox_failure(
                operation="exec",
                failure_kind=PROVIDER_IO_TIMEOUT if result.error_type == "timeout" else PROVIDER_REQUEST_FAILED,
                reason=f"worktree commit failed (error={result.error_type}): {result.stderr or result.stdout or 'no details'}"[
                    :500
                ],
                provider_status_reason=result.error_type,
            )
        if result.return_code != 0:
            raise NgFailureEvent(
                boundary=FailureBoundary.AGENT,
                failure_kind=GIT_WORKTREE_COMMIT_REJECTED,
                failure_reason=f"worktree commit rejected (exit={result.return_code}): "
                f"{result.stderr or result.stdout or 'no details'}"[:500],
                operation="agent.git_worktree_commit",
                stage="verification",
            )

    def _commit_failure_outcome(self, failure: NgFailureEvent, stats: Dict[str, Any]) -> OutcomeDecision:
        """Select and persist the commit decision without replacing the originating failure evidence."""
        stage = failure.stage or "verification"
        decision = choose_stage_outcome(
            failure_kind=failure.failure_kind,
            http_status=failure.http_status,
            stage=stage,
            config=self.config.outcome_policy,
        )
        observed = failure
        if failure.operation != "agent.git_worktree_commit" or failure.boundary != FailureBoundary.AGENT:
            # The agent's commit operation is the selected event, under the cause's kind, so the outcome it reports
            # names the same failure an Environment Server reads from the report; the cause stays beneath it.
            observed = NgFailureEvent(
                boundary=FailureBoundary.AGENT,
                failure_kind=failure.failure_kind,
                failure_reason=f"Agent operation agent.git_worktree_commit failed: {type(failure).__name__}",
                operation="agent.git_worktree_commit",
                stage=stage,
            )
            observed.__cause__ = failure
        observe_failure(observed)
        stats.update(
            failure_outcome_action=decision.action,
            failure_outcome_attribution=decision.attribution,
            failure_kind=failure.failure_kind,
            failure_reason=failure.failure_reason,
            **FailureReportRow.fields(failure_report_for(observed)),
        )
        if failure.failure_kind != GIT_WORKTREE_COMMIT_REJECTED:
            stats["exec_errors"] = 1
        return decision

    async def _prepare_worktree(
        self, sandbox: AsyncSandbox, initial_head: Optional[str], stats: Dict[str, Any]
    ) -> OutcomeDecision | None:
        """Capture the candidate patch and stop grading-side Git mutations after a failed commit."""
        if self.config.record_git_state:
            stats.update(await self._git_state(sandbox, initial_head))
        stats["worktree_patch"] = await self._worktree_patch(sandbox, initial_head)
        if self.config.commit_worktree:
            try:
                await self._commit_worktree(sandbox)
            except NgFailureEvent as exc:
                return self._commit_failure_outcome(exc, stats)
        if self.config.uncommit_worktree:
            await self._uncommit_worktree(sandbox, initial_head)
        return None

    async def _worktree_patch(self, sandbox: AsyncSandbox, base: Optional[str]) -> Optional[str]:
        """Everything the rollout changed since `base` -- commits, staged and
        unstaged edits, new files (.gitignore honoured) -- as one binary patch:
        `git add -A && git diff --cached <base>`, taken on a scratch copy of the
        index so the repository the grader reads is untouched."""
        if not base:
            return None
        try:
            result = await sandbox.exec(
                'idx=$(mktemp) && cp "$(git rev-parse --git-dir)/index" "$idx" && '
                f'GIT_INDEX_FILE="$idx" git add -A && GIT_INDEX_FILE="$idx" git diff --cached --binary {quote(base)}; '
                'status=$?; rm -f "$idx"; exit $status',
                timeout_s=300,
            )
        except Exception:
            print("prefix_pass_k: worktree patch failed", format_exc(), file=sys.stderr)
            return None
        if result.return_code != 0:
            print(f"prefix_pass_k: worktree patch exited {result.return_code}: {result.stderr!r}", file=sys.stderr)
            return None
        # Providers report empty output as None; an unchanged tree is an empty patch.
        return result.stdout or ""

    async def _uncommit_worktree(self, sandbox: AsyncSandbox, base: Optional[str]) -> None:
        """Make every change since `base` an unstaged edit a `git diff` collector
        sees: commits folded back into the working tree, the index cleared, and
        untracked files (.gitignore honoured, as `git add -A` does) added as
        intent-to-add so they diff as new files."""
        if not base:
            return
        try:
            result = await sandbox.exec(
                f"git reset -q --soft {quote(base)} && git reset -q && "
                "git ls-files -z --others --exclude-standard | xargs -0 -r git add -N --",
                timeout_s=300,
            )
        except Exception:
            print("prefix_pass_k: worktree uncommit failed", format_exc(), file=sys.stderr)
            return
        if result.return_code != 0:
            print(
                f"prefix_pass_k: worktree uncommit exited {result.return_code}: {(result.stdout or '')[-500:]}",
                file=sys.stderr,
            )

    async def _process_cpu(self, sandbox: AsyncSandbox) -> Dict[tuple, int]:
        """{(pid, start time): user+system CPU ticks} for every live process."""
        result = await sandbox.exec("cat /proc/[0-9]*/stat 2>/dev/null", timeout_s=30)
        if result.error_type is not None:
            raise RuntimeError(f"process probe failed: {result.error_type}")
        ticks: Dict[tuple, int] = {}
        for line in (result.stdout or "").splitlines():
            # The command name is parenthesised and may contain spaces.
            pid, _, rest = line.partition(" (")
            fields = rest.rpartition(") ")[2].split()
            if len(fields) < 20 or fields[0] == "Z" or not pid.isdigit():
                continue
            # After the name: state=0, utime=11, stime=12, starttime=19.
            ticks[(int(pid), fields[19])] = int(fields[11]) + int(fields[12])
        return ticks

    async def _process_io(self, sandbox: AsyncSandbox) -> Dict[int, int]:
        """{pid: bytes read + written through read/write calls (rchar + wchar)}
        for every process whose /proc/<pid>/io is readable."""
        result = await sandbox.exec("grep -H -E '^(rchar|wchar):' /proc/[0-9]*/io 2>/dev/null", timeout_s=30)
        if result.error_type is not None:
            raise RuntimeError(f"process probe failed: {result.error_type}")
        moved: Dict[int, int] = {}
        for line in (result.stdout or "").splitlines():
            # /proc/<pid>/io:rchar: <bytes>
            path, _, field = line.partition(":")
            pid, value = path.split("/")[2:3], field.partition(":")[2].strip()
            if pid and pid[0].isdigit() and value.isdigit():
                moved[int(pid[0])] = moved.get(int(pid[0]), 0) + int(value)
        return moved

    async def _wait_for_background(self, sandbox: AsyncSandbox, baseline: set) -> Dict[str, Any]:
        """`grade_wait_bg_s`: poll until processes outside `baseline` are quiet
        for GRADE_WAIT_QUIET_POLLS polls in a row, or the cap is reached."""
        cap, with_io = self.config.grade_wait_bg_s, self.config.grade_wait_io
        started, previous, previous_io, quiet, polls, busy, busy_io = monotonic(), None, {}, 0, 0, None, None

        def result(status: str) -> Dict[str, Any]:
            out = {
                "waited_s": round(monotonic() - started, 1),
                "status": status,
                "polls": polls,
                "last_busy_ticks": busy,
            }
            return out | {"last_busy_io_bytes": busy_io} if with_io else out

        while True:
            try:
                snapshot = await self._process_cpu(sandbox)
                io = await self._process_io(sandbox) if with_io else {}
            except Exception as exc:
                return result(f"probe_error: {type(exc).__name__}")
            polls += 1
            if previous is not None:
                busy = sum(v - previous.get(k, 0) for k, v in snapshot.items() if k not in baseline)
                quiet_now = busy < GRADE_WAIT_QUIET_TICKS
                if with_io:
                    started_since = {pid for pid, start in snapshot if (pid, start) not in baseline}
                    busy_io = sum(max(0, io[pid] - previous_io.get(pid, 0)) for pid in started_since if pid in io)
                    quiet_now = quiet_now and busy_io < GRADE_WAIT_QUIET_IO_BYTES
                quiet = quiet + 1 if quiet_now else 0
                if quiet >= GRADE_WAIT_QUIET_POLLS:
                    return result("quiet")
            if monotonic() - started >= cap:
                return result("cap")
            previous, previous_io = snapshot, io
            await asyncio.sleep(min(GRADE_WAIT_POLL_S, max(0.0, cap - (monotonic() - started))))

    async def _take_offline(self, sandbox: AsyncSandbox) -> None:
        """Make hostnames unresolvable in the sandbox, for `offline`."""
        result = await sandbox.exec(f"printf %s {quote(OFFLINE_RESOLVER)} > {quote(RESOLV_CONF)}", timeout_s=60)
        if result.return_code != 0:
            # An online replay can hand the candidate the upstream fix; fail the rollout instead.
            raise RuntimeError(
                f"prefix_pass_k: could not take the sandbox offline: {(result.stdout or result.stderr or '')[-500:]}"
            )

    async def _generate_chat(
        self,
        request: Request,
        messages: List[Dict[str, Any]],
        body: NeMoGymResponseCreateParamsNonStreaming,
    ) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
        """One model turn over chat completions. Returns (assistant message, finish_reason),
        or (None, "context_overflow") when the transcript no longer fits the model."""
        params: Dict[str, Any] = {"model": body.model or self.config.model_server.name, "messages": messages}
        if self.config.relay and self.config.tool_definitions_json:
            params["tools"] = json.loads(self.config.tool_definitions_json)
        if body.temperature is not None:
            params["temperature"] = body.temperature
        if body.top_p is not None:
            params["top_p"] = body.top_p
        if body.max_output_tokens:
            params["max_tokens"] = body.max_output_tokens
        model_response = await self.server_client.post(
            server_name=self.config.model_server.name,
            url_path=self.url_path_for_request("/v1/chat/completions", request),
            json=params,
            cookies=request.cookies,
        )
        try:
            await raise_for_status(model_response)
        except ClientResponseError as error:
            content = getattr(error, "response_content", None) or b""
            if CONTEXT_OVERFLOW.search(content.decode(errors="replace")):
                return None, "context_overflow"
            raise
        data = await get_response_json(model_response)
        choice = (data.get("choices") or [{}])[0]
        return choice.get("message") or {}, choice.get("finish_reason")

    async def _generate(
        self,
        request: Request,
        messages: List[Dict[str, Any]],
        body: NeMoGymResponseCreateParamsNonStreaming,
    ) -> tuple[Optional[str], bool]:
        """One model turn. Returns (assistant text, whether the generation was cut off at max_output_tokens),
        or (None, False) when the transcript no longer fits the model."""
        params = body.model_copy(update={"input": messages})
        model_response = await self.server_client.post(
            server_name=self.config.model_server.name,
            url_path=self.url_path_for_request("/v1/responses", request),
            json=params,
            cookies=request.cookies,
        )
        try:
            await raise_for_status(model_response)
        except ClientResponseError as error:
            content = getattr(error, "response_content", None) or b""
            if CONTEXT_OVERFLOW.search(content.decode(errors="replace")):
                return None, False
            raise
        parsed = NeMoGymResponse.model_validate(await get_response_json(model_response))
        text = ""
        for item in parsed.output or []:
            dumped = item.model_dump() if hasattr(item, "model_dump") else dict(item)
            if dumped.get("type", "message") != "message":
                # A reasoning model's thinking arrives as its own item; the
                # harness reads only the reply.
                continue
            for part in dumped.get("content") or []:
                if isinstance(part, dict) and part.get("text"):
                    text += part["text"]
        # A Responses reply carries no finish_reason; the model server reports a cut-off
        # generation as an incomplete response instead.
        details = parsed.incomplete_details
        return text, details is not None and details.reason == "max_output_tokens"

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        agent_session_id = self._agent_session_id_from_request(request)
        if agent_session_id is None:
            # The prefix, and the sandbox or tools it replays through, arrive only with a session's seed.
            raise HTTPException(
                400,
                "prefix_pass_k_agent runs only in agent sessions: put it behind an Environment Server "
                "(single_agent_turn_legacy; see benchmarks/prefix_pass_k/*.yaml)",
            )

        state = self._require_agent_session(agent_session_id)
        assert isinstance(state, PrefixPassKSession)
        if state.closing:
            raise AgentSessionConflictError("prefix_pass_k_agent session is closing")
        if state.activated:
            # One turn per episode: a second would replay the prefix onto a world that already holds it.
            raise AgentSessionConflictError("prefix_pass_k_agent runs one activation per agent session")
        state.activated = True
        state.turn = asyncio.ensure_future(self._activate(request, body, state))
        return await state.turn

    async def _activate(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming, state: PrefixPassKSession
    ) -> NeMoGymResponse:
        """The session's one turn: replay, hand over, and on a lent sandbox take the grading-side git steps."""
        response, stats = await self._run_turn(request, body, state.tools, state.spec, state.max_forwards)
        if self.config.report_agent_sandbox_oom and stats.get("failure_kind") == PROVIDER_OOM_KILLED:
            # The sandbox ran out of memory: the task's limit, so the candidate's failure rather than a lost attempt.
            # No git step or grading wait runs on the dead sandbox; the Environment Server's agent outcome policy
            # decides what is graded.
            stats["oom"] = True
            return response.model_copy(
                update={
                    "status": "failed",
                    "metadata": {
                        **(response.metadata or {}),
                        "prefix_pass_k": json.dumps(stats),
                        AGENT_OUTCOME_METADATA_KEY: AgentOutcome(failure_kind=PROVIDER_OOM_KILLED).model_dump_json(),
                    },
                }
            )
        if stats.get("exec_errors"):
            # A tool call the server never answered may have changed the world: the state /verify would score
            # is not this candidate's. Fail the turn so the Environment Server dispatches the episode again.
            raise SandboxExecError(stats["failure_kind"], stats["failure_reason"])
        decision = None
        if isinstance(state.tools, BorrowedSandbox):
            # The Environment Server verifies after this session closes, so the grading-side git steps run now,
            # while the sandbox is still lent.
            decision = await self._prepare_worktree(state.tools, state.initial_head, stats)
            if state.process_baseline_error is not None:
                stats["bg_wait"] = {"status": state.process_baseline_error}
            elif state.process_baseline is not None and decision is None:
                # Last before the Environment Server verifies, so background work the replay left running gets the
                # same time to finish whatever the serving stack.
                stats["bg_wait"] = await self._wait_for_background(state.tools, state.process_baseline)
        # The rollout keeps the agent's account of the turn (forwards, replay fidelity, raw candidate turns) in
        # the response it verifies, as one JSON string: response metadata values are strings.
        metadata = {**(response.metadata or {}), "prefix_pass_k": json.dumps(stats)}
        if decision is None:
            return response.model_copy(update={"metadata": metadata})
        # A failed required commit: the turn fails with its classified cause and failure report, so no verifier
        # scores the work a failed commit left behind, and the Environment Server's agent outcome policy decides:
        # it retries a transient provider failure and fails the rest. A rejected commit is therefore ungraded,
        # not counted as zero: an agent turn cannot set the reward, and the Environment Server has no way yet to
        # take a counted zero from an agent. `outcome_policy`'s decision is kept in the turn's stats.
        return response.model_copy(
            update={
                "status": "failed",
                "metadata": metadata
                | {AGENT_OUTCOME_METADATA_KEY: AgentOutcome(failure_kind=stats["failure_kind"]).model_dump_json()},
                "failure_report": FailureReportRow.report(stats).model_dump(mode="json"),
            }
        )

    async def _run_turn(
        self,
        request: Request,
        body: NeMoGymResponseCreateParamsNonStreaming,
        sandbox: Any,
        spec: Dict[str, Any],
        max_forwards: int,
    ) -> tuple[NeMoGymResponse, Dict[str, Any]]:
        """Replay the prefix through `sandbox` (a container or the resources server's tools), then hand over."""
        messages: List[Dict[str, Any]] = [dict(item) for item in (body.input or [])]
        if self.config.wire == "function_calling":
            # Spoken over chat completions, whose schema rejects the extra
            # fields Responses input items carry (`type`, `phase`).
            messages = [{"role": item.get("role"), "content": chat_content(item.get("content"))} for item in messages]
        stats: Dict[str, Any] = {
            # Which row this rollout belongs to, read from the row's prefix file: the rollout keeps it even where the
            # resources server does not echo the row's own `prefix_pass_k` block.
            "prefix_pass_k_id": {key: spec[key] for key in ("task_id", "trial", "point") if key in spec},
            "target_turn": spec.get("target_turn"),
            "n_prefix_turns": len(spec.get("prefix") or []),
            "max_forwards": max_forwards,
            "forwards": 0,
            # Forwards whose output carried no usable action. The reference
            # measured ~20% on this wire at 1024 tokens, almost all truncations;
            # a rate far above that points at the wire, not the model.
            "unparsed_forwards": 0,
            # Unparsed forwards cut off at max_tokens: the reference found 97% of
            # parse failures were truncations, so this should track the above.
            "truncated_forwards": 0,
            "context_overflow": False,
            "prefix_observations_compared": 0,
            "prefix_observations_identical": 0,
            "submitted": False,
            "replay_through_target": self.config.replay_through_target,
            # Every forward's raw output, unparseable ones included. With the
            # row's prefix, the rollout replays without the model -- e.g. to
            # re-grade it under a different verifier.
            "candidate_turns": [],
            # Commands the sandbox failed to run at all; the first one aborts the attempt.
            "exec_errors": 0,
        }
        prefix = spec.get("prefix") or []
        # The gold check replays the whole prefix whatever the handover: it vouches
        # for the row, not the arm.
        midpoint = self.config.handover == "midpoint" and not self.config.replay_through_target
        # The epsilon keeps float error from flooring an exact product one turn short.
        n_replayed = math.floor(len(prefix) * self.config.handover_fraction + 1e-9) if midpoint else len(prefix)
        budget = max_forwards + len(prefix) - n_replayed
        if self.config.forward_budget is not None and not self.config.replay_through_target:
            budget = self.config.forward_budget
        stats.update({"handover": self.config.handover, "handover_turn": n_replayed + 1, "forward_budget": budget})

        try:
            await self._replay_prefix(sandbox, messages, prefix[:n_replayed], stats)

            if self.config.replay_through_target:
                # Gold check: play the captured decisive turn instead of generating,
                # then the rest of the trajectory where the row carries it.
                stats["submitted"] = await self._replay_step(sandbox, messages, spec.get("target") or {})
                for step in spec.get("suffix") or []:
                    if stats["submitted"]:
                        break
                    stats["submitted"] = await self._replay_step(sandbox, messages, step)
            elif self.config.wire == "function_calling":
                for _ in range(budget):
                    message, finish_reason = await self._generate_chat(request, messages, body)
                    stats["forwards"] += 1
                    stats["candidate_turns"].append(
                        {"context_overflow": True}
                        if message is None
                        else {
                            "content": message.get("content"),
                            "tool_calls": message.get("tool_calls"),
                            "finish_reason": finish_reason,
                        }
                    )
                    if message is None:
                        # The transcript no longer fits the model's context, and a
                        # retry cannot shrink it: the rollout ends on the prefix's
                        # state. The reference got there by failing every forward
                        # until the budget ran out -- five broad120 trials overflow
                        # at handover, and all five scored 0/32 there.
                        stats["context_overflow"] = True
                        break
                    tool_calls = message.get("tool_calls")
                    if isinstance(sandbox, ResourcesServerTools):
                        commands = tool_call_requests(tool_calls)
                    else:
                        commands = tool_call_commands(tool_calls)
                    if not commands:
                        # Bridge: resample from the SAME transcript -- the reference
                        # bridge answers an unparseable generation with a 502 and
                        # mini retries the identical request, so the failure costs
                        # its forward and the model never sees it. Relay: mini keeps
                        # the reply and answers it with its tool-call error.
                        stats["unparsed_forwards"] += 1
                        stats["truncated_forwards"] += finish_reason == "length"
                        if self.config.on_unparsed_forward == "stop":
                            break
                        if self.config.relay:
                            reply = THINK_BLOCK.sub("", message.get("content") or "", count=1)
                            messages.append({"role": "assistant", "content": reply})
                            messages.append({"role": "user", "content": tool_call_error_observation()})
                        continue
                    content = (
                        THINK_BLOCK.sub("", message.get("content") or "", count=1)
                        if self.config.relay or self.config.keep_candidate_text
                        else None
                    )
                    messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
                    if isinstance(sandbox, ResourcesServerTools):
                        for call_id, name, arguments in commands:
                            observation = await sandbox.call(name, arguments, call_id)
                            messages.append({"role": "tool", "tool_call_id": call_id, "content": observation})
                        continue
                    for call_id, command in commands:
                        if self.config.submit_without_running and SUBMIT_SENTINEL in command:
                            messages.append({"role": "tool", "tool_call_id": call_id, "content": "submitted"})
                            stats["submitted"] = True
                            break
                        observation, submitted = await self._exec(sandbox, command)
                        messages.append({"role": "tool", "tool_call_id": call_id, "content": observation})
                        if submitted:
                            # The harness stops the turn at the submission; later
                            # calls in it never run.
                            stats["submitted"] = True
                            break
                    if stats["submitted"]:
                        break
            else:
                for _ in range(budget):
                    text, truncated = await self._generate(request, messages, body)
                    stats["forwards"] += 1
                    if text is None:
                        # As on the function-calling wire: the rollout ends on its current
                        # state, which is still graded.
                        stats["candidate_turns"].append({"context_overflow": True})
                        stats["context_overflow"] = True
                        break
                    stats["candidate_turns"].append({"content": text})
                    messages.append({"role": "assistant", "content": text})
                    action = parse_action(text)
                    if action is None:
                        stats["unparsed_forwards"] += 1
                        stats["truncated_forwards"] += truncated
                        n_actions = len(ACTION_FENCE.findall(text or ""))
                        messages.append({"role": "user", "content": format_error_observation(n_actions)})
                        if self.config.on_unparsed_forward == "stop":
                            break
                        continue
                    observation, submitted = await self._exec(sandbox, action)
                    messages.append({"role": "user", "content": observation})
                    if submitted:
                        stats["submitted"] = True
                        break
        except SandboxExecError as exc:
            # Stop at the first command the sandbox could not run: nothing after it
            # replays the trajectory faithfully, so `run` masks the sample.
            stats["exec_errors"] = 1
            stats["failure_kind"] = exc.failure_kind
            stats["failure_reason"] = str(exc)

        if self.config.debug:
            print(f"prefix_pass_k: {stats}", file=sys.stderr)

        # The transcript is the rollout; the patch itself is read out of the
        # container by the resources server.
        response = NeMoGymResponse(
            id=f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=body.model or self.config.model_server.name,
            object="response",
            output=[
                {
                    "id": f"msg_{uuid4().hex}",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": (messages[-1].get("content") or "") if messages else "",
                            "annotations": [],
                        }
                    ],
                }
            ],
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=body.parallel_tool_calls,
        )
        return response, stats


if __name__ == "__main__":
    PrefixPassKAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = PrefixPassKAgent.run_webserver()  # noqa: F401
