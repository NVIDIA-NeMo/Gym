# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Auto Ontology Agent Server: Auto Ontology's ReAct text-to-SQL agent, one sandbox per episode.

Auto Ontology (https://github.com/NVIDIA/auto-ontology) answers a question with one ReAct episode: its model searches
Auto Ontology's catalog (``retrieve``), runs SQL (``run_sql``) and submits a query (``submit``). This server runs that
episode as Auto Ontology's own ``ReactSQLAgent`` does, with Auto Ontology's prompts, tools and loop, on the policy.

An Environment Server seeds one agent session per task, with the question, its evidence and its database in the seed's
agent context, and activates it once. The episode runs in a sandbox from the catalog image (Auto Ontology, the
databases and their catalog; ``benchmarks/birdbench/auto_ontology``). When the seed lends one, this server borrows it;
otherwise it starts one with its own provider. At the seed it delivers the episode runner (``episode_runner.py``) and
starts the catalog's Postgres. At the activation it runs the episode there and answers with the submitted query in a
fenced ``sql`` block, which the benchmark's Resources Server grades. At the close it releases a lent sandbox, which
its owner stops, or stops its own. The episode's model calls go from the sandbox to the policy's Model Server, on the
rollout's route, so Gym serves and captures each of them.

BIRD-Interact's c-Interact (``c_interact.py``) is a multi-turn session instead: the seed carries no task but grants the
Environment Server's ``ask_user`` and ``submit_sql``, and each turn's request holds the ADK's texts. Each turn runs one
episode in the same sandbox, with ``ask_user`` added to Auto Ontology's tools, and sends the query Auto Ontology
accepts to ``submit_sql``. The agent keeps the user's answers and its submissions across the turns.

BIRD-Interact's a-Interact (``a_interact.py``) runs with Auto Ontology's interactive pipeline only: one activation,
whose request names the database, the request and the BIRD-COIN budget. The agent buys the schema, the column meanings
and the knowledge base through the granted tools, as auto-ontology-eval does, then runs the whole task in the sandbox.

This process imports only NeMo Gym: Auto Ontology runs in the sandbox.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter, time
from typing import Any, ClassVar, Literal, Optional, cast
from urllib.parse import urlparse
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from nemo_gym import PARENT_DIR
from nemo_gym.agents import (
    AgentCloseSessionResponse,
    AgentContinuationCapabilities,
    AgentOutcome,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionSetupError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    Body,
    NothingCapturedError,
    SandboxCommand,
    SandboxNetworkAccess,
    SandboxSession,
    SimpleResponsesAPIAgent,
    assert_model_url_reachable_from_sandbox,
    restrict_sandbox_network,
)
from nemo_gym.client import raise_for_status, request
from nemo_gym.config import ModelServerRef, get_global_config_dict
from nemo_gym.core import (
    MODEL_REQUEST_ERROR,
    MODEL_TRANSPORT_ERROR,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
)
from nemo_gym.sandbox import (
    AsyncSandbox,
    SandboxSpec,
    create_provider,
    read_text,
    resolve_provider_config,
    resolve_provider_metadata,
    upload_text,
)
from nemo_gym.server_runtime import DirectHTTPToolAccess, borrow
from nemo_gym.trajectory import AgentInvocation, AgentObservationBundle, ObservationGap, TrajectoryRecord
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.auto_ontology_agent import a_interact, c_interact


LOG = logging.getLogger(__name__)

RUNNER_SOURCE = Path(__file__).with_name("episode_runner.py")
# Where the sandbox gets the episode runner, through SandboxSpec.files or an upload to a lent sandbox, and the
# episode's files.
SANDBOX_DIR = "/tmp/nemo-gym-auto-ontology"
SANDBOX_RUNNER = f"{SANDBOX_DIR}/episode_runner.py"
# A c-Interact turn of the interactive pipeline takes at most the question budget plus this many steps.
INTERACTIVE_STEP_MARGIN = 5


class AutoOntologyEpisodeError(RuntimeError):
    """Auto Ontology's episode raised in the sandbox; the message is the runner's error."""


class AutoOntologyTask(BaseModel):
    """The task, from the seed's agent context."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    # The source database's name, as the catalog knows it (BIRD's db_id).
    database: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    evidence: str = ""


class AutoOntologyAgentConfig(BaseResponsesAPIAgentConfig):
    """Settings of the Auto Ontology agent. See README.md."""

    # The Gym Model Server the episode runs on: the policy.
    model_server: ModelServerRef
    # The name Auto Ontology sends. Its openai/ prefix selects Auto Ontology's
    # OpenAI-compatible client; the Model Server sends its own model name.
    model: str = Field(default="openai/policy", pattern=r"^(openai|azure|aws)/")
    # The Gym Model Server of Auto Ontology's non-reasoning role, which its
    # interactive pipeline calls for extraction and merging; None runs that
    # role on the policy too. auto-ontology-eval runs it on a second model.
    non_reasoning_model_server: Optional[ModelServerRef] = None
    non_reasoning_model: str = Field(default="openai/non-reasoning", pattern=r"^(openai|azure|aws)/")
    # The sandbox this server starts when the seed lends none: a sandbox provider
    # block of the global config, and the sandbox to start with it, at least the
    # catalog image. A lent sandbox uses none of these.
    sandbox_provider: str | None = None
    sandbox_config: dict[str, Any] = Field(default_factory=dict)
    network_access: SandboxNetworkAccess = "inherit"
    # In the image: the Python that has Auto Ontology, the folder whose .env
    # names the source databases and the embedding endpoint, and the command
    # that starts the catalog's Postgres on $POSTGRES_PORT.
    catalog_python: str = "/opt/auto-ontology/.venv/bin/python"
    catalog_workdir: str = "/opt/bird-catalog"
    catalog_start_command: str = "/opt/bird-catalog/start-catalog"
    # Environment variables for Auto Ontology in the sandbox, which it reads at
    # import: the key of its embedding and reranking endpoints
    # (DEFAULT_MODELS_API_KEY), and the ReAct agent's limits
    # (TEXT_TO_SQL_REACT_MAX_TOOL_CALLS, ...). Its model is set apart: the policy.
    environment: dict[str, str] = Field(default_factory=dict)
    setup_timeout_seconds: float = Field(default=300, gt=0)
    episode_timeout_seconds: float = Field(default=1800, gt=0)
    close_timeout_seconds: float = Field(default=60, gt=0)
    # Episodes this server runs at once. It bounds the episodes, not the sandboxes: each session holds its sandbox
    # and Postgres from seed to close, so the run's concurrency bounds those.
    max_concurrent_episodes: int = Field(default=8, gt=0)
    # The loopback ports a sandbox's catalog may take. Sandboxes on the host
    # network share loopback, so each takes its own, at random from this range.
    catalog_ports: tuple[int, int] = (20000, 60000)
    catalog_port_attempts: int = Field(default=3, gt=0)
    # What runs a c-Interact turn: Auto Ontology's ReAct agent, with ask_user added, or its interactive pipeline
    # (auto_ontology.retrieval.interactive), the one auto-ontology-eval runs on BIRD-Interact. The pipeline runs
    # BIRD-Interact only, in c-Interact or a-Interact.
    pipeline: Literal["react", "interactive"] = "react"
    # The interactive pipeline only: a folder with each database's knowledge base, <db>/<db>_kb.jsonl, whose
    # children_knowledge links the pipeline gets for the entries the task shows, as auto-ontology-eval gives them.
    # The BIRD-Interact ADK does not show agents that field. Relative to the repository root. None gives no links.
    knowledge_dir: Optional[str] = None


@dataclass(kw_only=True)
class AutoOntologySessionState(AgentSessionState):
    """One task's session: its task, its sandbox and its one activation, or its turns in c-Interact."""

    # None in c-Interact, whose turns carry the task.
    task: Optional[AutoOntologyTask]
    session: SandboxSession[dict[str, Any]]
    catalog_port: int
    activation: Optional[asyncio.Task[NeMoGymResponse]] = None
    activation_request: Optional[NeMoGymResponseCreateParamsNonStreaming] = None
    episode: Optional[dict[str, Any]] = None
    # BIRD-Interact: the grant of the Environment Server's tools. c-Interact: the ask_user tool as Auto Ontology offers
    # it, what the agent knows across turns, and a record of each turn, as of a-Interact's one activation.
    tool_access: Optional[DirectHTTPToolAccess] = None
    ask_tool: Optional[dict[str, Any]] = None
    dialogue: Optional[c_interact.Dialogue] = None
    invocations: list[AgentInvocation] = field(default_factory=list)


class AutoOntologyAgent(SimpleResponsesAPIAgent):
    config: AutoOntologyAgentConfig
    agent_context_model = AutoOntologyTask
    # The episode calls the Model Server from its sandbox. The seed of a session in a sandbox this server started
    # names that sandbox (AGENT_OWNED_SANDBOX_ID_HEADER).
    calls_model_from_sandbox: ClassVar[bool] = True

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        self._episodes = asyncio.Semaphore(self.config.max_concurrent_episodes)
        self._children_by_database: dict[str, dict[int, list[int]]] = {}

    def classify_outcome(self, native_result: Mapping[str, Any]) -> AgentOutcome:
        """The model call that ended the episode, from the runner's ``model_failure``."""
        status = native_result.get("status_code")
        if isinstance(status, int) and 400 <= status <= 599:
            return AgentOutcome(failure_kind=MODEL_REQUEST_ERROR, status_code=status)
        if native_result.get("no_reply"):
            return AgentOutcome(failure_kind=MODEL_TRANSPORT_ERROR)
        return AgentOutcome(failure_kind="unknown")

    # ----- agent session ----- #

    def parse_agent_context(self, request: AgentSeedSessionRequest) -> BaseModel | None:
        # BIRD-Interact reads its task from the requests: each turn's in c-Interact, the one activation's in a-Interact.
        if request.continuation is not None or self.config.pipeline == "interactive":
            if request.agent_context is not None and request.agent_context.fields():
                raise AgentSeedRejectedError("A BIRD-Interact Auto Ontology session reads its task from its requests")
            return None
        return super().parse_agent_context(request)

    def _agent_continuation_capabilities(self) -> AgentContinuationCapabilities | None:
        return AgentContinuationCapabilities(observations=["trajectory", "timing"])

    def _continuation_close_timeout(self) -> float:
        return self.config.close_timeout_seconds

    def _bird_interact_tool_access(self, body: AgentSeedSessionRequest) -> DirectHTTPToolAccess:
        """The grant of the Environment Server's BIRD-Interact tools, which the agent and the sandbox call over HTTP."""
        accesses = self.effective_tool_accesses(body)
        if unusable := [a.name for a in accesses if a.required and not isinstance(a, DirectHTTPToolAccess)]:
            raise AgentSeedRejectedError(
                f"Auto Ontology calls an episode's tools over direct HTTP only, not {unusable}"
            )
        direct = [access for access in accesses if isinstance(access, DirectHTTPToolAccess)]
        if len(direct) != 1:
            raise AgentSeedRejectedError(
                f"A BIRD-Interact Auto Ontology session needs one direct HTTP grant of the server's tools; it was "
                f"granted {len(direct)}"
            )
        return direct[0]

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> AutoOntologySessionState:
        tool_access = None
        if body.continuation is not None or self.config.pipeline == "interactive":
            # c-Interact's turns, or a-Interact's one activation, which only the interactive pipeline runs.
            tool_access = self._bird_interact_tool_access(body)
        elif required := [grant.name for grant in self.effective_tool_accesses(body) if grant.required]:
            raise AgentSeedRejectedError(f"Auto Ontology uses its own tools and cannot use the grants {required}")
        # The base class refuses a context that does not satisfy AutoOntologyTask, a missing one included.
        task = cast(Optional[AutoOntologyTask], self.parse_agent_context(body))
        access = body.sandbox_access
        if access is not None and self.config.network_access != "inherit":
            raise AgentSeedRejectedError("network_access applies only to a sandbox this server starts, not a lent one")
        provider_ref = access.connection.provider_config_ref if access is not None else self.config.sandbox_provider
        if provider_ref is None:
            raise AgentSeedRejectedError("Auto Ontology needs a lent sandbox or a configured sandbox_provider")

        global_config = get_global_config_dict()
        provider_config = resolve_provider_config(provider_ref, global_config)
        provider_name = next(iter(provider_config), None)
        model_base_url = self.resolve_model_base_url(self.config.model_server.name, body.episode_id.capture_key)
        model_urls = [model_base_url]
        if self.config.non_reasoning_model_server is not None:
            model_urls.append(
                # Not a trained role: it keeps its own sampling, not the rollout's policy sampling.
                self.resolve_model_base_url(
                    self.config.non_reasoning_model_server.name, body.episode_id.capture_key, trained=False
                )
            )
            # A restricted network opens the policy's host, on every port: the other Model Server must share it.
            hosts = {urlparse(url).hostname for url in model_urls}
            if self.config.network_access != "inherit" and len(hosts) > 1:
                raise AgentSeedRejectedError(
                    f"The non-reasoning Model Server must share the policy's host under network_access "
                    f"{self.config.network_access}; they are on {sorted(map(str, hosts))}"
                )
        # The sandbox calls the Model Servers, and in BIRD-Interact the Environment Server's tools.
        tool_urls = [str(tool_access.base_url)] if tool_access is not None else []
        try:
            for url in [*model_urls, *tool_urls]:
                assert_model_url_reachable_from_sandbox(url, provider_name=provider_name)
        except ValueError as error:
            raise AgentSeedRejectedError(str(error)) from error
        if access is not None:
            return await self._seed_in_lent_sandbox(body, task, tool_access=tool_access)

        provider = create_provider(provider_config)
        sandbox = AsyncSandbox(provider)
        session = SandboxSession[dict[str, Any]](
            sandbox=sandbox,
            workdir=None,
            session_dir=f"{SANDBOX_DIR}/sessions/{uuid4().hex}",
            owns_sandbox=True,
            harness="Auto Ontology",
        )
        try:
            sandbox_config = dict(self.config.sandbox_config)
            # The provider's default labels, then the agent's own.
            sandbox_config["metadata"] = {
                **resolve_provider_metadata(provider_ref, global_config),
                **(sandbox_config.get("metadata") or {}),
            }
            turns = c_interact.MAX_TURNS if body.continuation is not None else 1
            sandbox_config.setdefault(
                "ttl_s",
                self.config.setup_timeout_seconds
                + turns * self.config.episode_timeout_seconds
                + 2 * self.config.close_timeout_seconds,
            )
            files = {SANDBOX_RUNNER: RUNNER_SOURCE.read_text()}
            spec = restrict_sandbox_network(
                SandboxSpec(**sandbox_config, files=files),
                network_access=self.config.network_access,
                provider=provider,
                model_base_url=model_base_url,
                tool_urls=tool_urls,
                required_tool_urls=tool_urls,
            )
            await sandbox.start(spec)
            catalog_port = await self._start_catalog(sandbox)
        except BaseException as error:
            # A sandbox that start() created stays started when start() could not deliver its files and then could
            # not stop it either. Like one whose catalog did not start, it is stopped through the session.
            if not sandbox.started:
                await provider.aclose()
                raise
            try:
                await session.close(timeout=self.config.close_timeout_seconds)
            except BaseException:
                # The sandbox may still run: keep it in the session, so that close tries to stop it again.
                state = AutoOntologySessionState(request=body, task=task, session=session, catalog_port=0)
                raise AgentSessionSetupError(state, error=error) from error
            raise
        return AutoOntologySessionState(
            request=body, task=task, session=session, catalog_port=catalog_port, tool_access=tool_access
        )

    async def _seed_in_lent_sandbox(
        self,
        body: AgentSeedSessionRequest,
        task: AutoOntologyTask | None,
        *,
        tool_access: DirectHTTPToolAccess | None,
    ) -> AutoOntologySessionState:
        """Borrow the sandbox the seed lends, deliver the runner and start the catalog in it. Its owner stops it."""
        assert body.sandbox_access is not None  # only a seed that lends a sandbox borrows one
        sandbox = await borrow(body.sandbox_access)
        session = SandboxSession[dict[str, Any]](
            sandbox=sandbox,
            workdir=None,
            session_dir=f"{SANDBOX_DIR}/sessions/{uuid4().hex}",
            owns_sandbox=False,
            harness="Auto Ontology",
        )
        try:
            await upload_text(sandbox, path=SANDBOX_RUNNER, text=RUNNER_SOURCE.read_text())
            catalog_port = await self._start_catalog(sandbox)
        except BaseException as error:
            try:
                await session.close(timeout=self.config.close_timeout_seconds)
            except BaseException:
                # The client may still be connected: keep it in the session, so that close releases it again.
                state = AutoOntologySessionState(request=body, task=task, session=session, catalog_port=0)
                raise AgentSessionSetupError(state, error=error) from error
            raise
        return AutoOntologySessionState(
            request=body, task=task, session=session, catalog_port=catalog_port, tool_access=tool_access
        )

    async def _start_catalog(self, sandbox: AsyncSandbox) -> int:
        """Start the sandbox's catalog on a free loopback port, and return the port."""
        low, high = self.config.catalog_ports
        failures = []
        for _ in range(self.config.catalog_port_attempts):
            port = random.randrange(low, high)
            started = await sandbox.exec(
                self.config.catalog_start_command,
                env={"POSTGRES_PORT": str(port)},
                timeout_s=self.config.setup_timeout_seconds,
            )
            if started.error_type is None and started.return_code == 0:
                return port
            failures.append(
                f"port {port}: {started.error_type or f'exit {started.return_code}'}: "
                f"{(started.stderr or started.stdout or '')[-1000:]}"
            )
        raise RuntimeError("The catalog did not start; " + "; ".join(failures))

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        if not isinstance(state, AutoOntologySessionState):
            raise TypeError("Expected Auto Ontology session state")
        if state.activation is not None and not state.activation.done():
            state.activation.cancel()
        await state.session.close(timeout=self.config.close_timeout_seconds)
        gaps = [
            # The episode's model calls are captured per rollout by the Model
            # Server; this server does not see them, so it reports no usage.
            ObservationGap(
                code="model_call_usage_unavailable",
                detail="Usage is in the Model Server's capture",
            ),
        ]
        if state.episode is None:
            gaps.append(ObservationGap(code="observation_capture_failed"))
        trajectory = None
        if state.tool_access is not None:
            # Each turn's input and answer. This server does not see the model calls, so it cannot report the turns:
            # it says so, rather than report a trajectory with no turns, which rollout health reads as none taken.
            trajectory = TrajectoryRecord(
                task_id=state.request.task_id.task_id,
                rollout_id=state.request.episode_id.capture_key,
                invocations=state.invocations,
                gaps=[
                    ObservationGap(
                        code="turns_unavailable", detail="The model calls are in the Model Server's capture"
                    )
                ],
            )
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=AgentObservationBundle(source="auto_ontology", records=state.invocations, gaps=gaps),
            cleanup_confirmed=state.session.cleanup_confirmed,
            trajectory=trajectory,
        )

    # ----- the episode ----- #

    async def _run_episode(
        self,
        state: AutoOntologySessionState,
        body: NeMoGymResponseCreateParamsNonStreaming,
    ) -> NeMoGymResponse:
        if state.task is None:
            return await self._run_a_interact(state, body)
        state.episode = await self._run_in_sandbox(state, state.task.model_dump())
        return self._answer(state.episode, body)

    async def _call_granted_tool(self, access: DirectHTTPToolAccess, name: str) -> dict[str, Any]:
        """Call the granted tool ``name`` once, with no arguments: a retry could be charged twice."""
        response = await request(
            "POST",
            f"{str(access.base_url).rstrip('/')}/{name}",
            json={},
            headers=dict(access.headers),
            cookies=dict(access.cookies),
            _max_num_tries=1,
        )
        await raise_for_status(response)
        reply = json.loads((await response.content.read()).decode(errors="replace"))
        if not isinstance(reply, dict) or "observation" not in reply:
            raise a_interact.AInteractTextError(f"The tool {name} replied without an observation: {str(reply)[:500]}")
        return reply

    async def _run_a_interact(
        self, state: AutoOntologySessionState, body: NeMoGymResponseCreateParamsNonStreaming
    ) -> NeMoGymResponse:
        """Run a whole a-Interact task: buy the task's context, then run the interactive pipeline in the sandbox."""
        if state.tool_access is None:
            raise TypeError("Expected an a-Interact Auto Ontology session")
        try:
            task = a_interact.read_request(*request_texts(body))
        except a_interact.AInteractTextError as error:
            raise HTTPException(422, str(error)) from error
        _, message = request_texts(body)
        invocation = AgentInvocation(
            invocation_id="root",
            activation_id=1,
            in_session=True,
            conversation=[NeMoGymEasyInputMessage(role="user", content=message)],
        )
        # The invocation covers buying the task's context too: a purchase that fails fails it.
        started = perf_counter()
        try:
            bought = {name: await self._call_granted_tool(state.tool_access, name) for name in a_interact.PURCHASES}
            knowledge, children = c_interact.interactive_knowledge(
                a_interact.knowledge_entries(bought[a_interact.KNOWLEDGE_TOOL]["observation"]),
                self._knowledge_children(task.database),
            )
            payload = {
                "pipeline": "interactive",
                "mode": "a_interact",
                "database": task.database,
                "question": task.question,
                "schema": bought[a_interact.SCHEMA_TOOL]["observation"],
                "knowledge": knowledge,
                "knowledge_children": children,
                "budget": {"initial": task.budget, "remaining": bought[a_interact.PURCHASES[-1]]["coins_left"]},
                "tools": {name: tool_endpoint(state.tool_access, name) for name in a_interact.EPISODE_TOOLS},
            }
            state.episode = episode = await self._run_in_sandbox(state, payload)
        except BaseException as error:
            state.invocations.append(
                invocation.model_copy(
                    update={
                        "status": "failed" if isinstance(error, Exception) else "incomplete",
                        "error_type": type(error).__name__,
                        "duration_ms": (perf_counter() - started) * 1000,
                    }
                )
            )
            raise
        response = self._answer(episode, body)
        state.invocations.append(
            invocation.model_copy(
                update={
                    "status": "completed",
                    "stop_reason": str(episode.get("reason")),
                    "duration_ms": (perf_counter() - started) * 1000,
                    "conversation": [*invocation.conversation, *response.output],
                }
            )
        )
        return response

    async def _run_in_sandbox(
        self, state: AutoOntologySessionState, task: dict[str, Any], *, turn: Optional[int] = None
    ) -> dict[str, Any]:
        """Run one episode of ``task`` in the session's sandbox, with ``turn``'s own directory in c-Interact."""
        session = state.session
        if turn is not None:
            await session.begin_activation(
                session_dir=f"{session.root_dir}/turn-{turn}", timeout=self.config.close_timeout_seconds
            )
        task_path = f"{session.session_dir}/task.json"
        result_path = f"{session.session_dir}/result.json"
        payload = {
            **task,
            "model": self.config.model,
            "env_file": f"{self.config.catalog_workdir}/.env",
            # The sandbox calls the Model Servers itself, on the rollout's route.
            "model_base_url": self.resolve_model_base_url(
                self.config.model_server.name, state.request.episode_id.capture_key
            ),
            **(
                {
                    "non_reasoning_model": self.config.non_reasoning_model,
                    "non_reasoning_model_base_url": self.resolve_model_base_url(
                        self.config.non_reasoning_model_server.name,
                        state.request.episode_id.capture_key,
                        trained=False,
                    ),
                }
                if self.config.non_reasoning_model_server is not None
                else {}
            ),
            # The sandbox's own catalog port wins over the configured settings.
            "environment": {
                **self.config.environment,
                "POSTGRES_PORT": str(state.catalog_port),
            },
        }

        async def stage() -> SandboxCommand:
            await upload_text(session.sandbox, path=task_path, text=json.dumps(payload))
            return SandboxCommand(argv=[self.config.catalog_python, SANDBOX_RUNNER, task_path, result_path])

        async def collect() -> dict[str, Any]:
            # The runner writes its result only when the episode ends; with none, say so rather than fail the read.
            found = await session.sandbox.exec(f"test -f {shlex.quote(result_path)}", timeout_s=60)
            if found.error_type is None and found.return_code == 1:
                raise NothingCapturedError("The episode wrote no result")
            result = json.loads(await read_text(session.sandbox, path=result_path))
            if error := result.get("error"):
                raise AutoOntologyEpisodeError(f"Auto Ontology's episode failed: {error}")
            return result

        async with self._episodes:
            try:
                return await session.execute(
                    stage_activation=stage,
                    collect=collect,
                    timeout=self.config.episode_timeout_seconds,
                    close_timeout=self.config.close_timeout_seconds,
                )
            except NothingCapturedError:
                # An episode stopped at its time limit has no result, but it is an answer the task did not get: grade
                # it. Only when the supervisor confirms it stopped the episode there; any other missing result fails.
                cleanup = session.cleanup
                if not (cleanup and cleanup["timed_out"] and cleanup["cleanup_confirmed"]):
                    raise
                return {"reason": "episode_timeout", "sql": None}
            except Exception:
                log = await session.read_output_log()
                LOG.error(
                    "Auto Ontology episode failed for %s:\n%s",
                    state.request.task_id.task_id,
                    log[-4000:],
                )
                raise

    def _answer(self, episode: dict[str, Any], body: NeMoGymResponseCreateParamsNonStreaming) -> NeMoGymResponse:
        # A model call that Auto Ontology's loop gave up on ended the episode with no answer. The Environment Server's
        # outcome policy decides whether to grade it, run it again or fail it, by the call's HTTP status: it is not a
        # task the agent did not answer.
        failure = episode.get("model_failure")
        timed_out = episode.get("reason") == "episode_timeout"
        response = NeMoGymResponse(
            id=f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=self.config.model,
            object="response",
            output=[answer_message(episode)],
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=False,
            metadata={
                **(body.metadata or {}),
                "auto_ontology_end_reason": str(episode.get("reason")),
                "auto_ontology_tool_calls": str(episode.get("tool_calls")),
            },
            **(
                {"status": "failed", "error": {"code": "server_error", "message": failure["error"]}}
                if failure
                else {"status": "incomplete"}
                if timed_out
                else {}
            ),
        )
        return self.report_outcome(response, failure) if failure else response

    # ----- c-Interact's turns ----- #

    def _validate_agent_activation(
        self, state: AgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming
    ) -> None:
        if not isinstance(state, AutoOntologySessionState):
            raise TypeError("Expected Auto Ontology session state")
        refuse_unsupported_request_fields(body, model=self.config.model, honored={"input", "tools"})
        system, message = request_texts(body)
        try:
            if state.dialogue is None:
                c_interact.read_task(system)
                ask_tool_definition(body)
            c_interact.read_turn(message)
        except c_interact.CInteractTextError as error:
            raise HTTPException(422, str(error)) from error

    async def _activate_agent_session_state(
        self, state: AgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming, *, activation_id: int
    ) -> NeMoGymResponse:
        """Run one c-Interact turn: one Auto Ontology episode, which may ask the user and submits through the server."""
        if not isinstance(state, AutoOntologySessionState) or state.tool_access is None:
            raise TypeError("Expected a c-Interact Auto Ontology session")
        system, message = request_texts(body)
        if state.dialogue is None:
            state.dialogue = c_interact.Dialogue(task=c_interact.read_task(system))
            state.ask_tool = ask_tool_definition(body)
        dialogue = state.dialogue
        turn = c_interact.read_turn(message)
        question = c_interact.advance(dialogue, turn)
        tools = {
            "tools": [{"definition": state.ask_tool, **tool_endpoint(state.tool_access, c_interact.ASK_TOOL)}],
            "submit": tool_endpoint(state.tool_access, c_interact.SUBMIT_TOOL),
        }
        if self.config.pipeline == "interactive":
            knowledge, children = c_interact.interactive_knowledge(
                dialogue.task.knowledge, self._knowledge_children(dialogue.task.database)
            )
            task = {
                "pipeline": "interactive",
                "database": dialogue.task.database,
                "schema": dialogue.task.schema,
                "knowledge": knowledge,
                "knowledge_children": children,
                "max_questions": dialogue.task.max_questions,
                # As auto-ontology-eval bounds a turn: the question budget, and a margin for a pipeline that asks on.
                "max_steps": dialogue.task.max_questions + INTERACTIVE_STEP_MARGIN,
                "turn": {"kind": turn.kind, "text": question, "execution_error": c_interact.execution_error(turn)},
                "state_path": f"{state.session.root_dir}/interactive_state.pickle",
                **tools,
            }
        else:
            task = {
                "question": question,
                "evidence": c_interact.evidence(dialogue, turn),
                "database": dialogue.task.database,
                "custom_prompts": c_interact.asking_prompt(dialogue),
                **tools,
            }
        invocation = AgentInvocation(
            invocation_id="root" if activation_id == 1 else f"activation-{activation_id}",
            activation_id=activation_id,
            in_session=True,
            conversation=[NeMoGymEasyInputMessage(role="user", content=message)],
        )
        started = perf_counter()
        try:
            state.episode = episode = await self._run_in_sandbox(state, task, turn=activation_id)
        except BaseException as error:
            state.invocations.append(
                invocation.model_copy(
                    update={
                        "status": "failed" if isinstance(error, Exception) else "incomplete",
                        "error_type": type(error).__name__,
                        "duration_ms": (perf_counter() - started) * 1000,
                    }
                )
            )
            raise
        for call in episode.get("environment_tool_calls") or []:
            # A question the server refused was not asked: it neither answers nor counts against the allowance.
            if call.get("name") == c_interact.ASK_TOOL and "reply" in call:
                dialogue.exchanges.append(
                    c_interact.Exchange.from_reply(str(call["arguments"].get("question", "")), call["reply"])
                )
        if episode.get("sql") and episode.get("submit_reply") is not None:
            dialogue.submissions.append(
                c_interact.Submission(phase=dialogue.phase, sql=episode["sql"], reply=episode["submit_reply"])
            )
        response = self._answer(episode, body)
        state.invocations.append(
            invocation.model_copy(
                update={
                    # A turn whose model call the loop gave up on failed; its reply says so.
                    "status": "failed" if response.status == "failed" else "completed",
                    "stop_reason": str(episode.get("reason")),
                    "duration_ms": (perf_counter() - started) * 1000,
                    "conversation": [*invocation.conversation, *response.output],
                }
            )
        )
        return response

    def _knowledge_children(self, database: str) -> dict[int, list[int]]:
        """Each knowledge entry's children_knowledge, from ``knowledge_dir``; none without it."""
        if self.config.knowledge_dir is None:
            return {}
        if database not in self._children_by_database:
            # A relative folder is relative to the repository root, as the bird_interact server's database_dir is.
            root = Path(self.config.knowledge_dir)
            path = (root if root.is_absolute() else PARENT_DIR / root) / database / f"{database}_kb.jsonl"
            children: dict[int, list[int]] = {}
            for line in path.read_text().splitlines():
                if line.strip():
                    entry = json.loads(line)
                    if entry.get("id") is not None and isinstance(entry.get("children_knowledge"), list):
                        children[entry["id"]] = entry["children_knowledge"]
            self._children_by_database[database] = children
        return self._children_by_database[database]

    # ----- routes ----- #

    async def responses(
        self,
        request: Request,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        agent_session_id = self._agent_session_id_from_request(request)
        if agent_session_id is None:
            raise AgentSessionConflictError("Auto Ontology runs only in agent sessions; use an Environment Server")
        state = self._require_agent_session(agent_session_id)
        if not isinstance(state, AutoOntologySessionState):
            raise TypeError("Expected Auto Ontology session state")
        if state.request.continuation is not None:
            return await self.activate_agent_session(request, body)
        rollout_id = request.path_params.get("rollout_id")
        if rollout_id != state.request.episode_id.capture_key:
            raise AgentSessionConflictError("The activation's rollout does not match the seeded session")
        # a-Interact's one activation carries the server's tools, which the interactive pipeline calls.
        honored = {"input", "tools"} if state.tool_access is not None else {"input"}
        refuse_unsupported_request_fields(body, model=self.config.model, honored=honored)
        if state.activation is None:
            # No await before the activation is installed: a retry joins it.
            state.activation_request = body.model_copy(deep=True)
            state.activation = asyncio.create_task(self._run_episode(state, body))
        elif body != state.activation_request:
            raise AgentSessionConflictError("An Auto Ontology session has one activation; retry the same request")
        # A waiter that disconnects must not cancel the episode; close does.
        return (await asyncio.shield(state.activation)).model_copy(deep=True)


def refuse_unsupported_request_fields(
    body: NeMoGymResponseCreateParamsNonStreaming, *, model: str, honored: set[str]
) -> None:
    """Refuse an activation that sets a field the episode does not honor, rather than drop it.

    Auto Ontology's loop sets its own sampling, limits and instructions. ``honored`` names the fields the episode reads;
    ``model`` may also name the configured model, and ``metadata`` is echoed in the response.
    """
    unsupported = []
    for name, field in type(body).model_fields.items():
        value = getattr(body, name)
        if name in honored or name == "metadata" or (name == "model" and value in (None, model)):
            continue
        if name in ("stream", "background") and value is False:
            continue
        if value != field.get_default(call_default_factory=True):
            unsupported.append(name)
    if unsupported:
        raise HTTPException(
            422,
            f"Auto Ontology does not support the request fields {unsupported}: its loop sets its own sampling, "
            "limits and instructions",
        )


def answer_message(episode: dict[str, Any]) -> NeMoGymResponseOutputMessage:
    """The agent's answer: the submitted query in a fenced ``sql`` block, or why the episode has none.

    In c-Interact the Environment Server's reply to the submission follows.
    """
    sql = episode.get("sql")
    if sql:
        text = f"```sql\n{str(sql).strip()}\n```"
    else:
        text = f"Auto Ontology submitted no query ({episode.get('reason')})."
    if episode.get("submit_reply"):
        text += f"\n\n{episode['submit_reply']}"
    return NeMoGymResponseOutputMessage(
        id=f"msg_{uuid4().hex}",
        role="assistant",
        status="completed",
        type="message",
        content=[NeMoGymResponseOutputText(type="output_text", text=text, annotations=[])],
    )


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content or [] if isinstance(part, dict))


def request_texts(body: NeMoGymResponseCreateParamsNonStreaming) -> tuple[str, str]:
    """A c-Interact request's instructions (its system message) and the turn's message (its last user message)."""
    if isinstance(body.input, str):
        return body.instructions or "", body.input
    items = [item if isinstance(item, dict) else item.model_dump() for item in body.input]
    system = [_content_text(item.get("content")) for item in items if item.get("role") in ("system", "developer")]
    users = [_content_text(item.get("content")) for item in items if item.get("role") == "user"]
    if not users:
        raise HTTPException(422, "A c-Interact turn needs a user message")
    return "\n\n".join([*([body.instructions] if body.instructions else []), *system]), users[-1]


def ask_tool_definition(body: NeMoGymResponseCreateParamsNonStreaming) -> dict[str, Any]:
    """The first request's ask_user, as Auto Ontology's tools are written."""
    for tool in body.tools or []:
        tool = tool if isinstance(tool, dict) else tool.model_dump()
        if tool.get("type") == "function" and tool.get("name") == c_interact.ASK_TOOL:
            function = {key: tool[key] for key in ("name", "description", "parameters") if tool.get(key) is not None}
            return {"type": "function", "function": function}
    raise c_interact.CInteractTextError(f"The first c-Interact request declares no {c_interact.ASK_TOOL} tool")


def tool_endpoint(access: DirectHTTPToolAccess, name: str) -> dict[str, Any]:
    """Where the sandbox calls the granted tool ``name``."""
    return {
        "url": f"{str(access.base_url).rstrip('/')}/{name}",
        "headers": dict(access.headers),
        "cookies": dict(access.cookies),
    }


if __name__ == "__main__":
    AutoOntologyAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = AutoOntologyAgent.run_webserver()  # noqa: F401
