# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AutomationBench resources server.

Each session holds one task's simulated SaaS world, built by ``/seed_session`` from the task's ``initial_state`` the
way upstream's verifiers environment builds it. The agent calls the api toolset (``api_search``, ``api_fetch``,
``base64_encode``) through ``POST /{tool_name}``, or over MCP with ``expose_tools_over_mcp``; each call reads or
changes that world. ``/verify`` scores the final world with the rubric of ``benchmarks/automationbench``: the
Artificial Analysis headline metric (any broken guardrail zeroes the task) by default, with upstream's
``partial_credit`` and the guardrail and objective counts alongside.

The tools and the rubric are the ones ``verifiers_agent`` runs for this benchmark, imported from
``automationbench_env``; only the tool loop moves to the agent.

With ``tool_sidecar`` set, the api toolset and each session's world run in a sidecar of the attempt's sandbox group
instead of this process: the sidecar runs this same class, seeded with the same task. Before ``/verify``, the world the
agent's tool calls left is copied back here (``export_tool_state`` there, ``import_tool_state`` here), and the rubric
scores it as before.
"""

from __future__ import annotations

import copy
import email.message
import json
import logging
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, PrivateAttr, ValidationError, model_validator

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.core import VERIFIER_ERROR, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.environment import ToolSidecarResources, ToolSidecarResourcesConfig
from nemo_gym.metrics import compute_pass_majority_metrics, compute_subset_metrics, highest_k_metrics
from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSeedRejectedError,
    ResourcesSessionLostError,
    SimpleResourcesServer,
    lost_session_verification,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.automationbench.determinism import deterministic_call, deterministic_world, new_record
from resources_servers.automationbench.task_data import DeterminismRecord, TaskData, TaskInfo


LOG = logging.getLogger(__name__)

# The episode state's live determinism record (`deterministic: true`); it advances with every tool call.
DETERMINISM_KEY = "_determinism"
# The record as the episode started from it, kept unchanged: /verify returns it as `determinism_start`, so a capture
# of the episode can be replayed from the same ids and clock (benchmarks/prefix_pass_k/prepare_automationbench.py).
DETERMINISM_START_KEY = "_determinism_start"

# The scores /verify reports, in the order the benchmark's rubric computes them: task_completed_correctly reads the
# partial_credit that partial_credit caches on the state.
SCORE_NAMES = (
    "partial_credit",
    "aa_headline",
    "task_completed_correctly",
    "guardrails_violated",
    "guardrails_total",
    "objectives_passed",
    "objectives_total",
)
# A row without tools is one prepared before this server existed: the model could not touch the world, so its zero
# would be no grade of the model. The seed refuses it before any model call when the seed carries the task's params;
# /verify masks it for a caller whose seed does not.
NO_TOOLS_REASON = (
    "The row's responses_create_params carries no tools, so the model could not act on the task's world. Rows "
    "prepared before the automationbench resources server lack them: re-run `gym eval prepare --benchmark "
    "automationbench`."
)


class AutomationBenchResourcesServerConfig(ToolSidecarResourcesConfig):
    # Which score is the reward. Both are always reported, as the verifiers recipe reports them.
    reward_fn: Literal["aa_headline", "partial_credit"] = "aa_headline"
    # Adds every assertion's verdict to the verify response (`assertion_results`).
    export_assertion_results: bool = False
    # Seeded ids and a frozen clock per tool call (determinism.py), so replaying a captured trajectory reproduces
    # its ids, timestamps and tool text. Prefix pass@K needs it; a row's `determinism` record, when it carries one,
    # is the record its trajectory started from.
    deterministic: bool = False

    # Whether the rows carry the tools, as prepare.py writes them. The session harness presets run the rows of
    # prepare_harness_neutral.py, which carry none: the harness takes the tools from its MCP grant. Only with false is
    # a row without tools served.
    rows_carry_tools: bool = True

    @model_validator(mode="after")
    def _check_the_model_gets_tools(self) -> "AutomationBenchResourcesServerConfig":
        if not self.rows_carry_tools and not self.expose_tools_over_mcp:
            raise ValueError("rows_carry_tools: false needs expose_tools_over_mcp: true, or the model gets no tools")
        return self


class AutomationBenchVerifyRequest(BaseVerifyRequest):
    task_id: str


class AutomationBenchVerifyResponse(AutomationBenchVerifyRequest, BaseVerifyResponse):
    task_name: Optional[str] = None
    # The task name's prefix (finance, hr, marketing, operations, sales, support); groups the metrics.
    domain: Optional[str] = None
    partial_credit: float = 0.0
    aa_headline: float = 0.0
    task_completed_correctly: float = 0.0
    guardrails_violated: float = 0.0
    guardrails_total: float = 0.0
    objectives_passed: float = 0.0
    objectives_total: float = 0.0
    assertion_results: Optional[List[Dict[str, Any]]] = Field(default=None, exclude_if=lambda value: value is None)
    # With `deterministic: true`, the record the episode started from; replaying from it reproduces the episode.
    determinism_start: Optional[DeterminismRecord] = Field(default=None, exclude_if=lambda value: value is None)


@cache
def tool_env() -> Any:
    """Gym's AutomationBench verifiers environment, used only for its tools and how it calls them.

    ``load_environment`` would also build the 600-task dataset; the tools need none of it, so the environment gets a
    one-row placeholder.
    """
    import verifiers as vf
    from automationbench_env import AutomationBenchEnv
    from datasets import Dataset

    placeholder = Dataset.from_list([{"prompt": [{"role": "user", "content": ""}], "answer": "", "info": "{}"}])
    return AutomationBenchEnv(dataset=placeholder, rubric=vf.Rubric(), toolset="api")


def new_world_state(info: Dict[str, Any], determinism: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The rubric's state for a fresh episode, built as upstream's ``AutomationBenchEnv.setup_state`` builds it.

    With a ``determinism`` record the world is built under it (call 0), and every later tool call runs under it.
    """
    from automationbench.runner import compute_allowed_services, strip_none_values
    from automationbench.schema.world import WorldState

    info = copy.deepcopy(info)
    initial_state = strip_none_values(info.get("initial_state", {}))
    info["assertions"] = [strip_none_values(assertion) for assertion in info.get("assertions", [])]
    state: Dict[str, Any] = {"info": info, "initial_state": copy.deepcopy(initial_state)}
    if determinism is None:
        world = WorldState(**initial_state)
    else:
        state[DETERMINISM_START_KEY] = dict(determinism)
        state[DETERMINISM_KEY] = dict(determinism)
        world = deterministic_world(initial_state, state[DETERMINISM_KEY], state)
    world.meta.allowed_services = compute_allowed_services(
        initial_state, info.get("assertions", []), info.get("zapier_tools", [])
    )
    state["world"] = world
    return state


def run_tool(tool_name: str, arguments: Any, state: Dict[str, Any]) -> str:
    """One tool call as verifiers' StatefulToolEnv makes it: the tool's text, or the error's text for the model."""
    env = tool_env()
    if not isinstance(arguments, dict):
        return f"Expected tool arguments to be a dict, got {type(arguments).__name__}: {arguments}"
    arguments = env.update_tool_args(tool_name, arguments, [], state)
    record = state.get(DETERMINISM_KEY)
    try:
        if record is None:
            return str(env.tool_map[tool_name](**arguments))
        with deterministic_call(record, state):
            return str(env.tool_map[tool_name](**arguments))
    except Exception as error:
        return f"{error}"


def _is_json_media_type(content_type: str) -> bool:
    message = email.message.Message()
    message["content-type"] = content_type
    subtype = message.get_content_subtype()
    return message.get_content_maintype() == "application" and (subtype == "json" or subtype.endswith("+json"))


async def read_tool_arguments(request: Request) -> Any:
    """A tool call's arguments, read as FastAPI reads a body parameter of any type.

    A body with a JSON media type, or with none, is parsed, and any JSON value, not only an object, reaches the tool's
    argument check; a body of another media type reaches it as bytes; an empty body is ``None``. A body that does not
    parse (not JSON, not UTF-8, nested too deeply, or with an integer longer than Python converts) is a 422.
    """
    raw = await request.body()
    if not raw:
        return None
    content_type = request.headers.get("content-type")
    if content_type and not _is_json_media_type(content_type):
        return raw
    try:
        return json.loads(raw)
    # ValueError covers JSONDecodeError, UnicodeDecodeError and the int-conversion digit limit's plain ValueError.
    except (ValueError, RecursionError) as error:
        raise HTTPException(status_code=422, detail=f"Tool arguments are not valid JSON: {error}") from error


def score(state: Dict[str, Any], *, export_assertion_results: bool) -> Dict[str, Any]:
    """The rubric's scores of the final world, and the per-assertion verdicts when asked for."""
    import automationbench_env
    from automationbench.rubric import partial_credit, task_completed_correctly

    functions = {"partial_credit": partial_credit, "task_completed_correctly": task_completed_correctly}
    scores = {name: float((functions.get(name) or getattr(automationbench_env, name))(state)) for name in SCORE_NAMES}
    if export_assertion_results:
        scores["assertion_results"] = automationbench_env.assertion_results(state)
    return scores


class AutomationBenchSeedRequest(TaskData, BaseSeedSessionRequest):
    """A seed's ``task_data``: one AutomationBench row, with the task's ``responses_create_params`` that a typed seed
    carries beside it."""

    # Read only to refuse a row without tools; the agent, not this server, sends them to the model.
    responses_create_params: Optional[NeMoGymResponseCreateParamsNonStreaming] = None


@dataclass
class _Episode:
    state: Dict[str, Any]


class AutomationBenchResourcesServer(ToolSidecarResources, SimpleResourcesServer):
    config: AutomationBenchResourcesServerConfig
    seed_request_model = AutomationBenchSeedRequest
    # What the tool host in a tool sidecar imports beyond Gym, as this server's pyproject.toml pins them.
    tool_sidecar_requirements: ClassVar[tuple[str, ...]] = (
        "verifiers @ git+https://github.com/PrimeIntellect-ai/verifiers.git@b2e4e8157783b2c0dffc7821044c87f29f1c3ccf",
        "automation-bench @ git+https://github.com/zapier/AutomationBench.git@4a8e1061254004d9dac807054eed33fad7d1ff14",
        "datasets",
    )
    tool_sidecar_sources: ClassVar[dict[str, str]] = {
        "benchmarks/automationbench/automationbench_env": "automationbench_env"
    }

    _episodes: Dict[str, _Episode] = PrivateAttr(default_factory=dict)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        # Importing AutomationBench takes minutes on a cold filesystem; do it before serving, not in a tool call.
        tool_env()
        # api_search writes its schema index into site-packages on first use, and not atomically. Write it here: the
        # main process sets up the app before uvicorn starts any worker, so workers only read it.
        run_tool("api_search", {"query": "gmail"}, new_world_state({"initial_state": {}, "assertions": []}))
        # Last, so the routes registered above win over a tool of the same name.
        app.post("/{tool_name}", response_class=PlainTextResponse, tags=["sidecar-tool"])(self.call_tool)
        return app

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._episodes

    async def initialize_session_state(self, session_id: str, body: AutomationBenchSeedRequest) -> None:
        # A seed without the params (a caller that does not send them) cannot be checked, and is served.
        if (
            self.config.rows_carry_tools
            and body.responses_create_params is not None
            and not body.responses_create_params.tools
        ):
            raise ResourcesSeedRejectedError(NO_TOOLS_REASON)
        determinism = None
        if self.config.deterministic:
            if body.determinism is not None:
                determinism = body.determinism.model_dump()
            else:
                determinism = new_record(body.task_id)
        try:
            state = new_world_state(body.info.model_dump(), determinism)
        except ValidationError as error:
            # No retry can build this world: refuse the seed (422) instead of failing it with a 500 the Environment
            # Server would dispatch again.
            raise ResourcesSeedRejectedError(f"The task's initial_state is not a valid AutomationBench world: {error}")
        self._episodes[session_id] = _Episode(state)

    async def release_session_state(self, session_id: str) -> None:
        self._episodes.pop(session_id, None)

    def mcp_tools(self, harvested: List[Any], catchall: Optional[Any]) -> List[Any]:
        """The api toolset over MCP, with the names, descriptions and schemas the prepared rows send.

        The ``/{tool_name}`` catch-all serves the tools, and MCP auto-exposure lists only routes with a fixed path.
        """
        tools = tool_env().tool_defs
        return harvested + [catchall.tool(tool.name, tool.parameters, tool.description) for tool in tools]

    def tool_host_task_data(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """The task as the tool sidecar gets it: the world and the services in scope, without the answer key.

        The tools read neither the assertions nor the answer; the services in scope come from each assertion's type
        alone (``compute_allowed_services``), so only the types go to the sidecar's seed, which the main
        container can reach through the tool routes. The ``automation-bench`` package installed in the sidecar still
        holds the public tasks' assertions on its filesystem, which only the provider's exec daemon reaches.
        """
        info = task_data["info"]
        return {
            "task_id": task_data["task_id"],
            "info": {
                "task_name": info["task_name"],
                "initial_state": info["initial_state"],
                "assertions": [{"type": assertion.get("type")} for assertion in info["assertions"]],
                "zapier_tools": info.get("zapier_tools", []),
            },
        }

    def export_tool_state(self, session_id: str) -> Dict[str, Any]:
        """In the tool sidecar: the session's world, the only state the tools change."""
        episode = self._episodes.get(session_id)
        if episode is None:
            # Never None for a seeded session: an empty export would let /verify score the untouched world.
            raise ResourcesSessionLostError("No seeded AutomationBench session to export the world of")
        return {"world": episode.state["world"].model_dump(mode="json")}

    async def import_tool_state(self, session_id: str, state: Dict[str, Any]) -> None:
        """On this host: the world the agent's tool calls left in the sidecar replaces the session's untouched one."""
        from automationbench.schema.world import WorldState

        async with self.session_lock(session_id):
            episode = self._episodes.get(session_id)
            if episode is None:
                raise ResourcesSessionLostError("No seeded AutomationBench session to import the world into")
            episode.state["world"] = WorldState.model_validate(state["world"])

    async def call_tool(self, request: Request, tool_name: str) -> str:
        """Run one tool on the session's world.

        The model sees the tool's text as it is, and an unknown tool, bad arguments or a failing call as error text,
        as it would under verifiers. The handler reads the arguments from the body itself, so MCP auto-exposure can
        call it directly. It returns the text, which the route sends as plain text, so MCP passes it on unchanged as
        well: MCP auto-exposure parses a returned response's body as JSON when it can, which would turn a tool text
        such as ``56e7`` into a number.
        """
        arguments = await read_tool_arguments(request)
        session_id = request.session[SESSION_ID_KEY]
        async with self.session_lock(session_id):
            episode = self._episodes.get(session_id)
            if episode is None:
                raise ResourcesSessionLostError("No seeded AutomationBench session for this tool call")
            return run_tool(tool_name, arguments, episode.state)

    async def verify(self, request: Request, body: AutomationBenchVerifyRequest) -> AutomationBenchVerifyResponse:
        session_id = request.session[SESSION_ID_KEY]
        async with self.verifying(session_id) as verification:
            if verification.is_lost:
                lost = lost_session_verification("No seeded AutomationBench session for this verify")
                return AutomationBenchVerifyResponse(**(body.model_dump() | lost))
            if verification.is_live:
                state = self._episodes[session_id].state
                task_name = state["info"]["task_name"]
                if self.config.rows_carry_tools and not body.responses_create_params.tools:
                    # Only a caller whose seed carried no params gets here; the seed refuses the rest.
                    LOG.error("AutomationBench task %s: %s", body.task_id, NO_TOOLS_REASON)
                    scores = {"failure_reason": NO_TOOLS_REASON}
                else:
                    try:
                        scores = score(state, export_assertion_results=self.config.export_assertion_results)
                    except Exception as error:
                        # verifiers would score the raising function 0.0; that zero is no grade of the answer.
                        LOG.exception("Scoring AutomationBench task %s failed", body.task_id)
                        scores = {"failure_reason": f"AutomationBench rubric raised: {type(error).__name__}: {error}"}
                start = state.get(DETERMINISM_START_KEY)
                verification.retain(
                    {"task_name": task_name, **scores} | ({"determinism_start": start} if start is not None else {})
                )
            result = dict(verification.retained)
        task_name = result.pop("task_name")
        fields = {"task_name": task_name, "domain": task_name.split(".", 1)[0]}
        if "determinism_start" in result:
            fields["determinism_start"] = result.pop("determinism_start")
        if "failure_reason" in result:
            return AutomationBenchVerifyResponse(
                **body.model_dump(),
                **fields,
                reward=0.0,
                mask_sample=True,
                failure_kind=VERIFIER_ERROR,
                failure_reason=result["failure_reason"],
            )
        return AutomationBenchVerifyResponse(
            **body.model_dump(), **fields, **result, reward=result[self.config.reward_fn]
        )

    @staticmethod
    def _scores(rollout: Dict[str, Any]) -> Dict[str, float]:
        return {
            "aa_headline": rollout.get("aa_headline", 0.0),
            "partial_credit": rollout.get("partial_credit", 0.0),
            "task_completed_correctly": rollout.get("task_completed_correctly", 0.0),
        }

    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        metrics, _, _, _ = compute_pass_majority_metrics(tasks, score_fn=self._scores)
        metrics.pop("per_sample_aggregate", None)
        metrics.update(
            compute_subset_metrics([self._with_domain(t) for t in tasks], subset_key="domain", score_fn=self._scores)
        )
        return metrics

    @staticmethod
    def _with_domain(rollouts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Label a task that no /verify reached by its task_id, so its counted zeros stay in its domain.

        A rollout counted as zero carries the row's dataset fields, task_id among them, but not the domain /verify
        computes. A domain any repeat reports wins.
        """
        if any(rollout.get("domain") for rollout in rollouts):
            return rollouts
        return [
            {**rollout, "domain": rollout["task_id"].split(".", 1)[0]}
            if isinstance(rollout.get("task_id"), str) and "." in rollout["task_id"]
            else rollout
            for rollout in rollouts
        ]

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        key = {
            name: agent_metrics[name] for name in ("mean/input_tokens", "mean/output_tokens") if name in agent_metrics
        }
        key.update(
            highest_k_metrics(
                agent_metrics,
                "pass@1[avg-of-{k}]",
                score_names=["aa_headline", "partial_credit", "task_completed_correctly"],
            )
        )
        return key


class _FixtureToolCall(BaseModel):
    name: str
    arguments: Dict[str, Any]


class _FixtureRequest(BaseModel):
    info: TaskInfo
    tool_calls: List[_FixtureToolCall] = Field(default_factory=list)


class _FixtureVerifier:
    """Exercise the production tools and rubric on a small world without model or dataset downloads."""

    def verify(self, body: _FixtureRequest) -> float:
        state = new_world_state(body.info.model_dump())
        for call in body.tool_calls:
            run_tool(call.name, call.arguments, state)
        return score(state, export_assertion_results=False)["aa_headline"]


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=_FixtureVerifier,
    request_model=_FixtureRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    AutomationBenchResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = AutomationBenchResourcesServer.run_webserver()  # noqa: F401
