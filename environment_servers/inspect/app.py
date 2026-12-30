# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Environment Server that runs unmodified Inspect AI tasks, one sample per episode.

Gym owns the episode: which sample runs, when, with which model, and what its result means. Inspect runs that one
sample in an Inspect worker, a separate process that loads the task from its package, runs its dataset code,
solver and scorer, and reports back. There is no per-eval code here.

Every model request of a worker, the model under test and judges alike, comes to this server's relay first. The
relay finds the request's episode in its ``x-session-id`` header, which the worker sets, and forwards the request
to the configured Model Server under that episode. A request that names an episode which is not running, or a
model no Model Server is configured for, stops the run. A request with no header is its worker's one running
sample; with none or several running it is forwarded under no episode, with a notice. A sample whose episode timed
out counts as running until the worker reports its result or ends.
"""

import asyncio
import copy
import hashlib
import json
import logging
import math
import shutil
import tempfile
import time
import uuid
from collections import Counter, OrderedDict
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import Body, FastAPI, HTTPException, Request, Response
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PositiveFloat,
    PositiveInt,
    SerializerFunctionWrapHandler,
    model_serializer,
)

from environment_servers.inspect.inspect_worker import precheck
from environment_servers.inspect.inspect_worker.hooks import DIRECT_CALL_HEADER
from environment_servers.inspect.inspect_worker.precheck import Finding
from environment_servers.inspect.workers import (
    MAX_SAMPLES_PER_WORKER,
    HostWorkerLauncher,
    RunCancelled,
    Worker,
    WorkerFailed,
    WorkerLauncher,
    WorkerPool,
)
from nemo_gym.client import rollout_path_prefix
from nemo_gym.config import AggregateMetrics, AggregateMetricsRequest, ModelServerRef, get_first_server_config_dict
from nemo_gym.core import (
    CLIENT_SESSION_HEADER,
    ENVIRONMENT_SERVER_FAILED,
    EPISODE_FAILED,
    MODEL_REQUEST_ERROR,
    BaseEpisodeRequest,
    BaseEpisodeResponse,
    EpisodeFailure,
)
from nemo_gym.data.tasks.inspect import (
    InspectTargetError,
    WorkerEnvError,
    ensure_worker_python,
    resolve_row_reference,
    row_taskset,
    run_worker_command,
)
from nemo_gym.metrics import compute_aggregate_metrics
from nemo_gym.server_runtime import BaseEnvironmentServer, BaseEnvironmentServerConfig, CleanupContext
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


LOGGER = logging.getLogger(__name__)

# A model call that failed marks its sample as not measured, whatever score the eval gave it.
MODEL_CALL_FAILED_KIND = MODEL_REQUEST_ERROR
# The relay saw a request under one episode that Inspect recorded on another sample.
ATTRIBUTION_MISMATCH_KIND = "inspect:model_call_attribution_mismatch"
# A model request reached the relay while several samples ran in its worker, and it named none of them.
UNATTRIBUTED_CALL_KIND = "inspect:model_call_unattributed"
# The eval's own code failed on the sample; no model call did.
SAMPLE_ERROR_KIND = "inspect:sample_error"
# The scorer the reward is read from returned no value for the sample (Inspect's NaN), as when a judge's reply holds
# no grade. Inspect leaves such a sample out of the task's metrics and counts it as unscored.
UNSCORED_KIND = "inspect:unscored"
# Statuses of a Model Server reply that will not clear on a retry: the endpoint refused the credentials.
PERMANENT_STATUSES = frozenset({401, 403})
# Relay paths a worker may call, after ``/v1/``.
MODEL_PATHS = frozenset({"chat/completions", "responses"})
# The reply of ``/run`` for an episode that met the run stop. The collector ends the run at a failed ``/run``; when
# it is set to record failures and go on instead, a 5xx marks the row as one to try again. A row that arrives after
# the stop is not admitted at all: its reply is a failure at the admission stage, which the collector records
# without charging the row an attempt, so a rerun after the cause is fixed runs it however often the run stopped.
# No model call is made for such a row either way.
RUN_STOPPED_STATUS = 503
# A task load failure that may clear fails its episode alone, so the episode can be tried again. After this many
# in a row for one task, with no sample of it run in between, the failure is taken to repeat and stops the run.
MAX_LOAD_FAILURES_IN_A_ROW = 3
# How many ended episodes the relay still accepts requests for: a sample's background task can call a model after
# the sample ended.
ENDED_EPISODES_KEPT = 4096


class InspectTaskInput(BaseModel):
    """One sample of an Inspect task: the task, its arguments, the sample's id and the hash prepare gave it."""

    model_config = ConfigDict(extra="forbid")

    task: str
    task_args: dict[str, JsonValue] = Field(default_factory=dict)
    sample_id: int | str
    sample_hash: str
    # The seed the random number generators had when prepare loaded the task; the worker loads it with the same.
    load_seed: int | None = None


class InspectEpisodeResult(BaseModel):
    """What one sample produced. ``reward`` is one scorer's value; every scorer's value is in ``inspect_scores``."""

    model_config = ConfigDict(extra="forbid")

    # Left out of the row for a sample its reward scorer returned no value for: a row without a reward is what
    # Gym counts as unscored, and a reward that is present has to be a number.
    reward: float | None = None
    mask_sample: bool = False
    failure_kind: str | None = None
    failure_reason: str | None = None
    # The scorer, and for a scorer that returns several values the key, that ``reward`` is.
    reward_scorer: str | None = None
    # Each scorer's value over the sample's epochs, reduced by the task's own rule: a number, or a number per key.
    inspect_scores: dict[str, Any] = Field(default_factory=dict)
    # One entry per epoch: Inspect's record of the sample (messages, output, scores, usage, error, limit).
    inspect_samples: list[dict[str, Any]] = Field(default_factory=list)
    # One entry per model call: epoch, model, HTTP statuses, error and stop reason.
    inspect_model_calls: list[dict[str, Any]] = Field(default_factory=list)
    # One entry per scorer value Inspect holds as unscored (NaN): epoch, scorer, key, and the scorer's reason and
    # explanation. JSON has no NaN, so the values themselves are null in ``inspect_scores`` and ``inspect_samples``.
    inspect_unscored: list[dict[str, Any]] = Field(default_factory=list)
    # What produced the result, so it can be reproduced.
    task: str
    task_args: dict[str, JsonValue] = Field(default_factory=dict)
    sample_id: int | str
    sample_hash: str
    # The inspect_ai, eval package and Python versions of the worker, and how many samples it ran at once.
    inspect_run: dict[str, Any] = Field(default_factory=dict)
    # Names the Inspect log header the task's metrics are recomputed with (under the server's artifacts folder).
    inspect_header: str | None = None
    notices: list[str] = Field(default_factory=list)
    # Why the result cannot be compared with published scores of the eval; empty when nothing was overridden.
    not_comparable_reasons: list[str] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _without_an_absent_reward(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if data.get("reward") is None:
            data.pop("reward", None)
        return data


class InspectEpisodeRequest(BaseEpisodeRequest[InspectTaskInput]):
    """Request for one Inspect sample."""


class InspectEpisodeResponse(BaseEpisodeResponse[InspectEpisodeResult]):
    """Response for one Inspect sample: a result, or a failure when the sample produced nothing to score."""


class InspectEnvironmentServerConfig(BaseEnvironmentServerConfig):
    """Settings of the ``inspect`` Environment Server. None of them names an eval."""

    model_config = ConfigDict(extra="forbid")

    # The Model Server of the model under test.
    model_server: ModelServerRef
    # The model name Inspect sends for the model under test; the Model Server decides which model answers.
    model_name: str = "policy"
    model_api: Literal["chat_completions", "responses"] = "chat_completions"
    # The Model Server for judges the eval names itself: a model it looks up by name, or a model role it sets.
    # Unset, such a call stops the run.
    judge_model_server: ModelServerRef | None = None
    # Model Servers for the eval's model roles (for example ``grader``), by role name.
    model_roles: dict[str, ModelServerRef] = Field(default_factory=dict)
    # Where the worker runs. Only "host" is available: the eval's code runs on this machine, as a debug setting.
    worker_location: Literal["sandbox", "host"] = "sandbox"
    # On the host, a package or file outside the curated suite runs only with this set.
    trust_unreviewed_packages: bool = False
    # The Python of an environment that holds inspect_ai and the eval's package. Unset, Gym builds one on first
    # use from worker-requirements.txt plus ``worker_packages``.
    worker_python: Path | None = None
    worker_packages: list[str] = Field(default_factory=list)
    # How many samples a worker runs at once. 1: one after another, each in its own eval call. Above 1 (batched
    # mode): up to this many together in one eval call. On the host a worker stays up between samples, so the task
    # loads once per worker; a fresh worker and sandbox per sample is the rule for workers in a sandbox.
    samples_per_worker: int = Field(default=1, ge=1, le=MAX_SAMPLES_PER_WORKER)
    max_workers: PositiveInt = 8
    # The seed of the random number generators before a task is loaded, for rows that name none. Prepare and
    # every worker use the same, so an eval that shuffles without a seed at load builds the same samples each time.
    load_seed: int = 0
    # A worker is stopped, once idle, after this many samples. It is also stopped after any sample that ended in
    # an error or had a failed model call.
    worker_max_samples: PositiveInt = 500
    # Set when the judge differs from the eval's default (through a task argument, or a judge Model Server that
    # serves another model than the eval names). Results are then labeled as not comparable with published scores.
    judge_override: bool = False
    worker_start_timeout_seconds: PositiveFloat = 900
    # Bounds one HTTP request of any model the eval builds. The Model Server enforces its own per-call timeout.
    model_call_timeout_seconds: PositiveInt = 3600
    # The scorer whose value is the reward: "<scorer>", or "<scorer>/<key>" for a scorer that returns several
    # values. Unset: the task's first scorer, and that scorer's first key.
    reward_scorer: str | None = None
    # The reward of a sample whose reward scorer returned no value. Unset: the sample is masked, as Inspect leaves it
    # out of the task's metrics, and its row has no reward. Set: the sample counts with this reward. Inspect's metrics are the same either way.
    reward_if_unscored: float | None = None
    # Whether tools are marked ``strict`` for models that use Inspect's OpenAI-compatible provider over Chat
    # Completions: the model under test, role models, and a judge named ``openai-api/gymjudge/<model id>``. Off, as
    # with Inspect's own OpenAI provider: an endpoint that follows OpenAI's strict mode refuses a tool with an
    # optional parameter. Some backends need it on. It does not reach a judge named ``openai/<name>`` or
    # ``model_api: responses``; Inspect never marks tools strict on those paths.
    strict_tools: bool = False
    # Modules the eval's code imports that the worker environment may lack without stopping the run.
    allow_missing_modules: list[str] = Field(default_factory=list)
    # Keep Inspect's own sample log (``.eval`` files, for its viewer) under ``artifacts_dir``.
    keep_inspect_log: bool = False
    # Run the worker's start-up check of the send-once setting and the session header.
    worker_self_test: bool = True
    # Worker folders, log headers and kept Inspect logs. Unset: a temporary folder.
    artifacts_dir: Path | None = None
    # The run's task files. A row names its task file by file name and content digest (`quiz@1a2b3c4d`), not by
    # where it is, so the same rows run from wherever the file is now. `gym eval run` writes this.
    source_file_path: list[str] = Field(default_factory=list)
    default_episode_timeout_seconds: PositiveFloat = 21600
    # How long Inspect may take to compute one task definition's metrics. A metric that never returns would
    # otherwise hold the end of the run forever.
    metrics_timeout_seconds: PositiveFloat = 1800
    cleanup_timeout_seconds: PositiveFloat = 60


@dataclass
class _Episode:
    """An episode the relay accepts model requests for."""

    key: str
    # Names the task and settings the episode's worker loads; episodes of one group share workers and a header.
    group: str = ""
    worker_id: str | None = None
    request_ids: set[str] = field(default_factory=set)
    notices: list[str] = field(default_factory=list)
    # Judge models the eval named itself and the model the judge Model Server answered them with, when they differ.
    served_instead: dict[str, str] = field(default_factory=dict)
    # Requests the sample made without an Inspect model (the OpenAI SDK called by the eval's code, or a request
    # Inspect's client adds). Inspect records no model call for them, so the relay does.
    direct_calls: list[dict[str, Any]] = field(default_factory=list)
    # Requests that named no episode while this one shared its worker with others; any may be this sample's.
    unattributed_calls: int = 0


class _NoRewardScore(ValueError):
    """The sample's scores hold nothing that can be the reward: a setting to fix, not an unscored sample."""


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _unscored_values(epochs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every scorer value of the sample's epochs that is Inspect's unscored marker (NaN), with the scorer's reason."""
    found = []
    for epoch in epochs:
        for scorer, score in ((epoch.get("sample") or {}).get("scores") or {}).items():
            value = (score or {}).get("value")
            if isinstance(value, dict):
                keys: list[str | None] = [str(key) for key, item in value.items() if _is_nan(item)]
            elif isinstance(value, list):
                keys = [str(position) for position, item in enumerate(value) if _is_nan(item)]
            else:
                keys = [None] if _is_nan(value) else []
            found += [
                {
                    "epoch": epoch["epoch"],
                    "scorer": scorer,
                    "key": key,
                    "reason": score.get("reason"),
                    "explanation": score.get("explanation"),
                }
                for key in keys
            ]
    return found


def _with_unscored_values(row: dict[str, Any]) -> list[dict[str, Any]]:
    """The row's Inspect samples with NaN put back where the row lists a value as unscored, for Inspect to read."""
    if not row.get("inspect_unscored"):
        return row["inspect_samples"]
    samples = copy.deepcopy(row["inspect_samples"])
    by_epoch = {sample.get("epoch"): sample for sample in samples}
    for entry in row.get("inspect_unscored") or []:
        score = ((by_epoch.get(entry["epoch"]) or {}).get("scores") or {}).get(entry["scorer"])
        if score is None:
            continue
        if entry["key"] is None:
            score["value"] = math.nan
        elif isinstance(score.get("value"), dict):
            score["value"][entry["key"]] = math.nan
        elif isinstance(score.get("value"), list):
            score["value"][int(entry["key"])] = math.nan
    return samples


def _metrics_problem(message: dict[str, Any]) -> str:
    """Why a worker's metrics command produced no metrics, with what to change when a module is missing."""
    if message.get("type") == "stopped":
        return "; ".join(
            f"{finding.get('message', '')} {finding.get('fix', '')}".strip()
            for finding in message.get("findings") or []
        )
    text = f"{message.get('error') or message.get('code') or 'no reply'}: {message.get('message', '')}"
    module = message.get("module")
    if module:
        text += f". Add the package that provides {module!r} to worker_packages."
    return text


def _task_labels(groups: Mapping[tuple[str, str, str], list[dict[str, Any]]]) -> dict[tuple[str, str, str], str]:
    """A name per task definition (reference, arguments, load seed) for the metric keys of rows that hold several.

    It is the taskset the rows carry, which tells two sets of arguments and the tasks of two packages apart,
    followed by the digest of a header its rows recorded where two definitions still share a taskset (two load
    seeds). For rows that carry none it is worked out from the task reference and arguments, as preparation does.
    """
    labels = {}
    for (task, arguments, load_seed), rows in groups.items():
        taskset = (rows[0].get("_ng_task_id") or {}).get("taskset")
        if not taskset:
            taskset = row_taskset(task, json.loads(arguments))
        labels[(task, arguments, load_seed)] = str(taskset).removeprefix("inspect:")
    shared = Counter(labels.values())
    return {
        key: f"{label}@{min(row['inspect_header'] for row in groups[key])[:8]}" if shared[label] > 1 else label
        for key, label in labels.items()
    }


def _counts_toward_metrics(row: Mapping[str, Any]) -> bool:
    """Whether Inspect is handed the row's samples for the task's metrics: it holds an Inspect result and is not
    masked, or is masked only because its reward scorer returned no value (Inspect counts that itself)."""
    masked = row.get("mask_sample") and row.get("failure_kind") != UNSCORED_KIND
    return bool(not masked and row.get("inspect_samples") and row.get("inspect_header"))


def _sample_went_wrong(message: dict[str, Any]) -> bool:
    """Whether a worker's result reports anything but a clean sample; such a worker is not reused."""
    if message.get("error"):
        return True
    for epoch in message.get("epochs") or []:
        if epoch.get("error") or any(call.get("error") for call in epoch.get("model_calls", [])):
            return True
    return False


def _is_capability_probe(body: Any) -> bool:
    """Whether a request is the one Inspect's OpenAI client sends once to learn if a model returns reasoning
    summaries. Inspect expects it to be refused by endpoints that do not, so its failure says nothing of the sample.
    """
    return (
        isinstance(body, dict)
        and body.get("input") == "Please say 'hello, world'"
        and isinstance(body.get("reasoning"), dict)
        and body["reasoning"].get("summary") == "auto"
    )


class RunStopped(Exception):
    """The run cannot continue; every ``/run`` is refused with ``finding`` from now on."""

    def __init__(self, finding: Finding) -> None:
        super().__init__(finding.text())
        self.finding = finding


class InspectEnvironmentServer(BaseEnvironmentServer[InspectEpisodeRequest, InspectEpisodeResponse]):
    """Run one Inspect sample per episode in an Inspect worker, with every model call sent through Gym."""

    config: InspectEnvironmentServerConfig
    request_model = InspectEpisodeRequest
    response_model = InspectEpisodeResponse

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        artifacts = self.config.artifacts_dir
        self._temporary_artifacts = None
        if artifacts is None:
            self._temporary_artifacts = tempfile.TemporaryDirectory(prefix="nemo-gym-inspect-")
            artifacts = Path(self._temporary_artifacts.name)
        self._artifacts_dir = Path(artifacts).resolve()
        self._stop: Finding | None = None
        self._stopped_episodes: set[str] = set()
        # Whether some ``/run`` has returned the stop, which is what ends the collector's run.
        self._stop_returned = False
        self._cancelled_by_stop: set[str] = set()
        self._last_load_failure: dict[str, float] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._episodes: dict[str, _Episode] = {}
        self._ended: OrderedDict[str, _Episode] = OrderedDict()
        self._headers: dict[str, dict[str, Any]] = {}
        self._worker_groups: dict[str, str] = {}
        self._worker_info: dict[str, dict[str, Any]] = {}
        self._logged_notices: set[str] = set()
        self._load_failures: dict[str, int] = {}
        self._pool: WorkerPool | None = None
        self._pool_lock = asyncio.Lock()
        self._launcher: WorkerLauncher | None = None

    # -- web server ----------------------------------------------------------------------------------------------

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        @app.post("/model/{worker_id}/{slot}/v1/{path:path}")
        async def relay(worker_id: str, slot: str, path: str, request: Request) -> Response:
            return await self.relay_model_call(worker_id, slot, path, request)

        parent_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            try:
                async with parent_lifespan(app) as state:
                    yield state
            finally:
                await self.shutdown()

        app.router.lifespan_context = lifespan
        return app

    async def shutdown(self) -> None:
        if self._pool is not None:
            await self._pool.close()
        if self._temporary_artifacts is not None:
            await asyncio.to_thread(self._temporary_artifacts.cleanup)

    async def run_request(self, request: InspectEpisodeRequest) -> InspectEpisodeResponse:
        """Run the episode, unless the run has stopped: then it is not admitted.

        An episode that met the stop itself is refused with ``RUN_STOPPED_STATUS``, so the collector ends the
        run. When no open episode met it, the first ``/run`` that arrives after the stop is refused that way. One that was admitted earlier and was still waiting for a worker, or whose next model call came after
        the stop, makes no further model call and is answered as not run. One that finishes without needing the
        model again keeps its result.
        """
        if self._stop is not None:
            if not self._stop_returned and not (self._stopped_episodes & set(self._episodes)):
                # No open episode met the stop (the request that met it came from an episode that had already
                # ended), so no ``/run`` would return it: this one does.
                self._stop_returned = True
                self._refuse_if_stopped()
            return self._not_run(request)
        response = await super().run_request(request)
        key = request.episode_id.capture_key
        if self._stop is not None:
            if key in self._stopped_episodes:
                self._stop_returned = True
                self._refuse_if_stopped()
            if key in self._cancelled_by_stop:
                return self._not_run(request)
        return response

    def _not_run(self, request: InspectEpisodeRequest) -> InspectEpisodeResponse:
        """The reply for an episode the stop kept from running, or cut short: a failure at the admission stage,
        which the collector records without charging the row an attempt."""
        return self.failure_response(
            request,
            EpisodeFailure(
                failure_reason=f"Not run: the run stopped ({self._stop.code}): {self._stop.text()}"[:2000],
                terminal=False,
                stage="admission",
            ),
        )

    def multiple_workers_unsupported_reason(self) -> str | None:
        return (
            "it keeps each episode's worker and model-request routing in the memory of one process, so a model "
            "request could reach a process that does not hold its episode"
        )

    def _refuse_if_stopped(self) -> None:
        if self._stop is not None:
            raise HTTPException(RUN_STOPPED_STATUS, f"The run stopped ({self._stop.code}): {self._stop.text()}")

    def stop_run(self, finding: Finding) -> None:
        """Stop the run: the first reason is kept, logged once, and every later ``/run`` is refused with it."""
        if self._stop is None:
            self._stop = finding
            LOGGER.error(f"Inspect run stopped ({finding.code}): {finding.text()}")
            if self._pool is not None:
                # Episodes that wait for a worker give up now instead of starting a sample.
                task = asyncio.get_running_loop().create_task(self._pool.wake())
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

    # -- workers -------------------------------------------------------------------------------------------------

    def _relay_url(self, worker_id: str, slot: str) -> str:
        host = "127.0.0.1" if self.config.host in ("0.0.0.0", "::", "") else self.config.host
        return f"http://{host}:{self.config.port}/model/{worker_id}/{slot}/v1"

    def _role_providers(self) -> dict[str, str]:
        """An Inspect provider name per mapped model role; each has its own relay address."""
        return {role: f"gymrole{position}" for position, role in enumerate(sorted(self.config.model_roles))}

    def worker_model_environment(self, worker_id: str) -> dict[str, str]:
        """The addresses a worker's models call: every one is this server's relay, never a provider's own."""
        environment = {
            "GYM_BASE_URL": self._relay_url(worker_id, "policy"),
            "GYM_API_KEY": "nemo-gym",
            # A model the eval looks up as ``openai/<name>`` uses these.
            "OPENAI_BASE_URL": self._relay_url(worker_id, "judge"),
            "OPENAI_API_KEY": "nemo-gym",
            # A judge named ``openai-api/gymjudge/<model id>`` goes to the judge Model Server as Chat Completions
            # requests, which is what an OpenAI-compatible endpoint serves for any model.
            "GYMJUDGE_BASE_URL": self._relay_url(worker_id, "judge"),
            "GYMJUDGE_API_KEY": "nemo-gym",
        }
        for role, provider in self._role_providers().items():
            environment[f"{provider.upper()}_BASE_URL"] = self._relay_url(worker_id, f"role-{role}")
            environment[f"{provider.upper()}_API_KEY"] = "nemo-gym"
        return environment

    def worker_settings(self, task_input: InspectTaskInput) -> dict[str, Any]:
        """What a worker needs to load the task and build its models; raises ``InspectTargetError``."""
        config = self.config
        spec = resolve_row_reference(task_input.task, self.config.source_file_path).spec(dict(task_input.task_args))
        return {
            "task": spec,
            "load_seed": config.load_seed if task_input.load_seed is None else task_input.load_seed,
            "worker_location": config.worker_location,
            "trusted": config.trust_unreviewed_packages,
            "mapped_roles": sorted(config.model_roles),
            "has_judge_model_server": config.judge_model_server is not None,
            "model": f"openai-api/gym/{config.model_name}",
            "model_args": {"responses_api": True} if config.model_api == "responses" else {},
            "model_roles": {
                role: f"openai-api/{provider}/{role}" for role, provider in self._role_providers().items()
            },
            "strict_tools": config.strict_tools,
            "allow_missing_modules": list(config.allow_missing_modules),
            "model_call_timeout_s": config.model_call_timeout_seconds,
            "keep_inspect_log": config.keep_inspect_log,
            "self_test": config.worker_self_test,
            # Kept logs sit beside the run's other artifacts; otherwise they go with the worker's own folder.
            "log_dir": str(self._artifacts_dir / "inspect_logs") if config.keep_inspect_log else None,
        }

    async def _worker_pool(self) -> WorkerPool:
        async with self._pool_lock:
            if self._pool is None:
                if self._launcher is None:
                    python = self.config.worker_python
                    if python is None:
                        # Built on the first episode, not at start: only a run that reaches a worker needs it.
                        python = await asyncio.to_thread(ensure_worker_python, self.config.worker_packages)
                    self._launcher = HostWorkerLauncher(
                        Path(python), self._artifacts_dir, keep_homes=self.config.keep_inspect_log
                    )
                self._pool = WorkerPool(
                    self._launcher,
                    samples_per_worker=self.config.samples_per_worker,
                    max_workers=self.config.max_workers,
                    max_samples=self.config.worker_max_samples,
                    retire_after=_sample_went_wrong,
                    cancelled=lambda: self._stop is not None,
                    start_timeout_s=self.config.worker_start_timeout_seconds,
                    environment=self.worker_model_environment,
                    on_message=self._worker_message,
                    on_assigned=self._episode_assigned,
                )
            return self._pool

    def _worker_message(self, worker: Worker, message: dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "header":
            # Workers that load the same task the same way write the same header, apart from ids and times, so
            # the first one serves every sample of that task.
            group = self._worker_groups.get(worker.worker_id)
            if group and group not in self._headers:
                self._headers[group] = message["header"]
                path = self._artifacts_dir / "headers" / f"{group}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(message["header"]), encoding="utf-8")
        elif kind == "notice":
            self._notice(Finding(message.get("code", "notice"), message.get("message", ""), message.get("fix", "")))
        elif kind == "fatal":
            if message.get("code") in ("model_not_routed", "sample_hash_mismatch", "send_once_check_failed"):
                # The episodes open in this worker are the ones that met the stop: their ``/run`` returns it, so
                # a ``/run`` that arrives before they do is answered as not run, not with a second refusal.
                self._stopped_episodes.update(
                    item.key for item in self._episodes.values() if item.worker_id == worker.worker_id
                )
                self.stop_run(Finding(message["code"], message.get("message", ""), message.get("fix", "")))

    def _notice(self, finding: Finding) -> None:
        if finding.text() not in self._logged_notices:
            self._logged_notices.add(finding.text())
            LOGGER.warning(f"Inspect notice ({finding.code}): {finding.text()}")

    def _episode_assigned(self, episode_key: str, worker: Worker) -> None:
        self._worker_info[worker.worker_id] = worker.info.get("versions") or {}
        episode = self._episodes.get(episode_key)
        if episode is not None:
            episode.worker_id = worker.worker_id
            self._worker_groups[worker.worker_id] = episode.group

    # -- the model relay -----------------------------------------------------------------------------------------

    def _slot_server(self, slot: str) -> ModelServerRef | None:
        if slot == "policy":
            return self.config.model_server
        if slot == "judge":
            return self.config.judge_model_server
        if slot.startswith("role-"):
            return self.config.model_roles.get(slot.removeprefix("role-"))
        return None

    def _served_model(self, server_name: str) -> str | None:
        """The model a Model Server is configured to answer with, when its config names one."""
        try:
            config = get_first_server_config_dict(self.server_client.global_config_dict, server_name)
        except Exception:
            return None
        for key in ("openai_model", "model", "model_name"):
            value = config.get(key) if config is not None else None
            if isinstance(value, str) and value:
                return value
        return None

    def _serving(self, server_name: str) -> str:
        """`` (model '<id>')`` for a Model Server whose config names its model, else nothing."""
        served = self._served_model(server_name)
        return f" (model {served!r})" if served else ""

    def not_comparable_reasons(self, episode: _Episode) -> list[str]:
        """Every way this episode's judge or model roles differ from the eval's defaults."""
        reasons = []
        if self.config.judge_override:
            reasons.append("the judge was overridden (judge_override)")
        for role in sorted(self.config.model_roles):
            reasons.append(f"model role {role!r} is served by Model Server {self.config.model_roles[role].name!r}")
        for named, served in sorted(episode.served_instead.items()):
            reasons.append(f"the eval's judge {named!r} was answered by {served!r}")
        return reasons

    @staticmethod
    def _refusal(status: int, message: str) -> Response:
        body = {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": None}}
        # The header tells the OpenAI SDK not to send the request again.
        return Response(
            json.dumps(body), status_code=status, media_type="application/json", headers={"x-should-retry": "false"}
        )

    async def relay_model_call(self, worker_id: str, slot: str, path: str, request: Request) -> Response:
        """Forward one model request of a worker to its Model Server, under the episode its header names."""
        session = request.headers.get(CLIENT_SESSION_HEADER)
        episode = self._episodes.get(session or "") or self._ended.get(session or "")
        direct = session is None or DIRECT_CALL_HEADER in request.headers
        if self._stop is not None:
            # No model call starts after a stop. The samples it cuts short are answered as not run.
            cut_short = (
                [episode] if episode is not None else [e for e in self._episodes.values() if e.worker_id == worker_id]
            )
            self._cancelled_by_stop.update(item.key for item in cut_short)
            return self._refusal(403, f"NeMo Gym: the run stopped ({self._stop.code}); no model call is made")
        open_keys: set[str] = set()
        if session is None:
            # No header: the request passed neither the worker's hook nor its SDK patch (another HTTP client, or a
            # task outside the sample's own). With one sample running in the worker it is that sample's. A sample
            # whose episode has ended (it timed out, say) still counts while the worker runs it: the request may
            # be that sample's, not the one of the episode still open.
            open_keys = {item.key for item in self._episodes.values() if item.worker_id == worker_id}
            running = open_keys | (self._pool.running(worker_id) if self._pool is not None else set())
            sharing = [self._episodes.get(key) or self._ended.get(key) for key in sorted(running)]
            if len(running) == 1 and sharing[0] is not None:
                episode = sharing[0]
            else:
                # Forwarded under no episode. Every sample that shares the worker is marked: the request may be
                # its own, so its score is not known to rest on recorded calls only.
                episode = _Episode(key="")
                for item in sharing:
                    if item is not None:
                        item.unattributed_calls += 1
                self._notice(
                    Finding(
                        "request_outside_samples",
                        f"A model request from worker {worker_id} named no episode while {len(running)} samples "
                        "ran in it, so Gym cannot tell which sample made it.",
                        "Run the eval with samples_per_worker=1, where a worker's requests are its one sample's.",
                    )
                )
        elif episode is None or (episode.worker_id is not None and episode.worker_id != worker_id):
            self.stop_run(
                Finding(
                    "model_not_routed",
                    f"A model request from worker {worker_id} names no running episode "
                    f"({CLIENT_SESSION_HEADER}={session!r}), so Gym cannot tell which sample made it.",
                    "The eval makes model calls outside its samples, or shares one model-calling task between "
                    "samples; it is not supported.",
                )
            )
            return self._refusal(400, "NeMo Gym: this model request names no running episode")
        # The episodes whose ``/run`` returns the stop if this request stops the run: its own, or, for a request
        # under no episode, those open in its worker, as no other ``/run`` would return it.
        met_by = [episode.key] if episode.key else sorted(open_keys)
        if path not in MODEL_PATHS:
            return self._refusal(404, f"NeMo Gym: no model route /v1/{path}")
        try:
            body = await request.json()
        except ValueError:
            return self._refusal(400, "NeMo Gym: the request body is not JSON")
        model = str(body.get("model", "")) if isinstance(body, dict) else ""
        server = self._slot_server(slot)
        if server is None:
            self._stopped_episodes.update(met_by)
            self.stop_run(precheck.unrouted_call(f"openai/{model}" if slot == "judge" else model))
            return self._refusal(400, f"NeMo Gym: no Model Server is configured for {model!r}")
        if slot == "judge":
            notice = precheck.judge_notice(model)
            self._notice(notice)
            if notice.text() not in episode.notices:
                episode.notices.append(notice.text())
            served = self._served_model(server.name)
            if served and served != model and not served.endswith(f"/{model}"):
                episode.served_instead[model] = served
        request_id = f"{episode.key or 'inspect'}-{uuid.uuid4().hex[:8]}"
        episode.request_ids.add(request_id)
        headers = {"x-request-id": request_id}
        try:
            reply = await self.server_client.post(
                server_name=server.name,
                # The prefix files the call under the episode at the Model Server, which records the header too.
                url_path=f"{rollout_path_prefix(episode.key)}/v1/{path}",
                json=body,
                headers={CLIENT_SESSION_HEADER: episode.key} if episode.key else {},
            )
            content = await reply.read()
            status = reply.status
        except Exception as error:
            LOGGER.warning(f"Model Server {server.name!r} did not answer a relayed request: {error}")
            status = getattr(error, "status", None) or 502
            content = getattr(error, "response_content", None) or json.dumps(
                {"error": {"message": f"NeMo Gym Model Server request failed: {error}", "type": "server_error"}}
            ).encode("utf-8")
        if status in PERMANENT_STATUSES:
            self._stopped_episodes.update(met_by)
            self.stop_run(
                Finding(
                    "model_endpoint_refused",
                    f"Model Server {server.name!r}{self._serving(server.name)} answered HTTP {status}"
                    + (
                        f": {excerpt}" if (excerpt := content[:300].decode("utf-8", errors="replace").strip()) else "."
                    ),
                    "This will not clear on a retry. Check the endpoint's API key, the model id and access to "
                    "that model, then rerun.",
                )
            )
        if direct:
            episode.direct_calls.append(
                {
                    "model": model,
                    "path": path,
                    "statuses": [status],
                    "request_ids": [request_id],
                    "error": f"HTTP {status}" if status >= 400 else None,
                    "source": "inspect_probe" if _is_capability_probe(body) else "direct",
                }
            )
        if status >= 400:
            headers["x-should-retry"] = "false"
        return Response(content, status_code=status, media_type="application/json", headers=headers)

    # -- one episode ---------------------------------------------------------------------------------------------

    async def run(self, request: InspectEpisodeRequest, cleanup: CleanupContext) -> InspectEpisodeResponse:
        task_input = request.task.task_input
        key = request.episode_id.capture_key
        try:
            settings = self.worker_settings(task_input)
        except InspectTargetError as error:
            return self._failure(request, str(error), terminal=True, stage="seed")
        # Workers are shared only by episodes that load the same task the same way.
        group = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
        episode = _Episode(key=key, group=group)
        self._episodes[key] = episode

        async def release() -> None:
            ended = self._episodes.pop(key, None)
            if ended is not None:
                # Late requests of this episode are still accepted, and filed under it.
                self._ended[key] = ended
                while len(self._ended) > ENDED_EPISODES_KEPT:
                    self._ended.popitem(last=False)

        cleanup.register_cleanup("inspect episode", release)
        # Before a worker environment is built: nothing of an untrusted package is installed or imported.
        stops = precheck.check_settings(
            settings["task"],
            worker_location=self.config.worker_location,
            trusted=self.config.trust_unreviewed_packages,
            # Only packages Gym would install itself; an environment the user built is the user's to vouch for.
            worker_packages=() if self.config.worker_python else self.config.worker_packages,
        )
        if stops:
            self.stop_run(stops[0])
            raise RunStopped(self._stop)
        started = time.monotonic()
        try:
            pool = await self._worker_pool()
            message = await pool.run(
                group, settings, episode=key, sample_id=task_input.sample_id, sample_hash=task_input.sample_hash
            )
        except RunCancelled as error:
            self._cancelled_by_stop.add(key)
            return self._failure(request, str(error), terminal=False, kind=ENVIRONMENT_SERVER_FAILED)
        except WorkerEnvError as error:
            self.stop_run(Finding("worker_environment_failed", str(error)))
            raise RunStopped(self._stop) from error
        except WorkerFailed as error:
            stopped = self._stop_for(error)
            # Attempts that were already under way when the last failure was counted met the same failure, not a
            # new one: several workers loading at once count as one attempt.
            repeated = started >= self._last_load_failure.get(group, float("-inf"))
            if stopped is None and (error.message or {}).get("code") == "task_load_transient" and repeated:
                self._last_load_failure[group] = time.monotonic()
                self._load_failures[group] = self._load_failures.get(group, 0) + 1
                if self._load_failures[group] >= MAX_LOAD_FAILURES_IN_A_ROW:
                    stopped = Finding(
                        "task_load_failed",
                        f"The task failed to load {self._load_failures[group]} times in a row, so it is not "
                        f"expected to clear. Last: {error}",
                        "Check the network and the dataset's availability, then rerun.",
                    )
            if stopped is not None:
                self.stop_run(stopped)
                raise RunStopped(self._stop) from error
            return self._failure(
                request, f"The Inspect worker failed: {error}", terminal=False, kind=ENVIRONMENT_SERVER_FAILED
            )
        self._load_failures.pop(group, None)
        self._last_load_failure.pop(group, None)
        return self._outcome(request, episode, message)

    @staticmethod
    def _stop_for(error: WorkerFailed) -> Finding | None:
        """The run-stop reason in a worker's message, or ``None`` when only this episode failed."""
        message = error.message or {}
        if message.get("type") == "stopped":
            findings = message.get("findings") or [{}]
            return Finding(
                findings[0].get("code", "pre_run_check"),
                " ".join(finding.get("message", "") for finding in findings),
                " ".join(finding.get("fix", "") for finding in findings).strip(),
            )
        if message.get("code") in (
            "model_not_routed",
            "sample_hash_mismatch",
            "send_once_check_failed",
            "strict_tools_setup_failed",
            "metrics_setup_failed",
            "inspect_ai_missing",
            # A load failure that repeats for every sample, such as a package that cannot be imported. One that
            # may clear (``task_load_transient``) fails its episode alone, up to MAX_LOAD_FAILURES_IN_A_ROW.
            "task_load_failed",
            "task_not_found",
            "duplicate_sample_id",
        ):
            return Finding(message["code"], message.get("message", ""), message.get("fix", ""))
        return None

    def _failure(
        self,
        request: InspectEpisodeRequest,
        reason: str,
        *,
        terminal: bool,
        kind: str = EPISODE_FAILED,
        stage: Literal["seed", "agent", "verification"] = "agent",
    ) -> InspectEpisodeResponse:
        return self.failure_response(
            request, EpisodeFailure(failure_reason=reason[:2000], terminal=terminal, failure_kind=kind, stage=stage)
        )

    def _first_scorer(self, group: str | None) -> str:
        """The name of the task's first scorer, from the log header of the episode's group; empty when unknown."""
        scorers = ((self._headers.get(group or "") or {}).get("eval") or {}).get("scorers") or []
        first = scorers[0] if scorers else None
        return str(first.get("name") or "") if isinstance(first, dict) else ""

    def select_reward(self, scores: dict[str, Any], *, first_scorer: str = "") -> tuple[float | None, str]:
        """The reward among a sample's scores and the name it was read from.

        The reward is ``None`` when Inspect holds that value as unscored (NaN). Raises ``_NoRewardScore`` when the
        scores hold nothing that can be the reward: the scorer or key is not there, or its value is not a number.
        """
        wanted = self.config.reward_scorer
        scorer, _, key = (wanted or "").partition("/")
        if not scorer:
            # The task's first scorer for every sample. A sample that scorer gave no score does not take its
            # reward from the next one: one run's rewards would then come from two scorers.
            scorer = first_scorer or next(iter(scores), "")
        if scorer not in scores:
            if wanted:
                raise _NoRewardScore(
                    f"reward_scorer={wanted!r} names no scorer of the sample; its scorers are {sorted(scores)}"
                )
            raise _NoRewardScore(
                f"The task's first scorer, {scorer!r}, gave the sample no score; its scorers are {sorted(scores)}"
                if scores
                else "The sample has no scores"
            )
        value = scores[scorer]
        if _is_nan(value):
            # Unscored as a whole, whichever key the reward would have been.
            return None, scorer
        if isinstance(value, dict):
            key = key or next(iter(value), "")
            if key not in value:
                raise _NoRewardScore(
                    f"reward_scorer={wanted!r}: scorer {scorer!r} has no value {key!r}; its values are {sorted(value)}"
                )
            value = value[key]
            scorer = f"{scorer}/{key}"
        elif key:
            raise _NoRewardScore(
                f"reward_scorer={wanted!r} names a key, and scorer {scorer!r} returns one value, not several"
            )
        if _is_nan(value):
            return None, scorer
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _NoRewardScore(
                f"The value of scorer {scorer!r} is not a number ({type(value).__name__}), so it cannot be a reward"
            )
        return float(value), scorer

    def _outcome(
        self, request: InspectEpisodeRequest, episode: _Episode, message: dict[str, Any]
    ) -> InspectEpisodeResponse:
        """Apply Gym's rules to what the worker reported for the sample."""
        task_input = request.task.task_input
        if message.get("error"):
            return self._failure(
                request,
                f"Inspect did not run the sample ({message['error']}): {message.get('message', '')}",
                terminal=False,
                kind=ENVIRONMENT_SERVER_FAILED,
            )
        epochs = message.get("epochs") or []
        calls = [{"epoch": epoch["epoch"], **call} for epoch in epochs for call in epoch.get("model_calls", [])]
        # Requests Inspect recorded no model call for; a failed one masks the sample as any failed model call does.
        calls += [{"epoch": None, **call} for call in episode.direct_calls]
        worker_id = episode.worker_id or ""
        result: dict[str, Any] = {
            "reward": 0.0,
            "inspect_scores": message.get("scores") or {},
            "inspect_samples": [epoch["sample"] for epoch in epochs],
            "inspect_model_calls": calls,
            "inspect_unscored": _unscored_values(epochs),
            "task": task_input.task,
            "task_args": task_input.task_args,
            "sample_id": task_input.sample_id,
            "sample_hash": task_input.sample_hash,
            "inspect_run": {
                **self._worker_info.get(worker_id, {}),
                "samples_per_worker": self.config.samples_per_worker,
                "load_seed": self.config.load_seed if task_input.load_seed is None else task_input.load_seed,
            },
            "inspect_header": episode.group,
            "notices": list(episode.notices),
            "not_comparable_reasons": self.not_comparable_reasons(episode),
        }

        def masked(kind: str, reason: str) -> InspectEpisodeResponse:
            result.update(mask_sample=True, failure_kind=kind, failure_reason=reason[:2000])
            return self._result(request, result)

        # A context-length overflow is the model's answer to an over-long prompt: Inspect scores it, and so does Gym.
        failed = [
            call
            for call in calls
            if call.get("error")
            and call.get("stop_reason") != "model_length"
            and call.get("source") != "inspect_probe"
        ]
        if failed:
            first = failed[0]
            return masked(
                MODEL_CALL_FAILED_KIND,
                f"{len(failed)} of the sample's {len(calls)} model calls failed, so its score is not a measurement. "
                f"First: {first.get('model')} (HTTP {first.get('statuses') or 'no reply'}): {first.get('error')}",
            )
        if episode.unattributed_calls:
            return masked(
                UNATTRIBUTED_CALL_KIND,
                f"{episode.unattributed_calls} model request(s) named no episode while this sample shared its worker "
                "with others, so its score may rest on a model call Gym did not record under it. Run the eval with "
                "samples_per_worker=1.",
            )
        # Every answered request Inspect recorded on this sample must be one the relay filed under this episode.
        recorded = {request_id for call in calls for request_id in call.get("request_ids") or []}
        foreign = sorted(recorded - episode.request_ids)
        if foreign:
            return masked(
                ATTRIBUTION_MISMATCH_KIND,
                f"Inspect recorded model requests on this sample that Gym filed under another episode: {foreign[:5]}",
            )
        errors = [epoch["error"] for epoch in epochs if epoch.get("error")]
        if errors:
            return self._failure(
                request, f"The sample ended in an error: {errors[0]}", terminal=True, kind=SAMPLE_ERROR_KIND
            )
        try:
            reward, name = self.select_reward(result["inspect_scores"], first_scorer=self._first_scorer(episode.group))
        except _NoRewardScore as error:
            # A setting to fix (the reward scorer), not something the sample did: it repeats for every sample.
            return self._failure(
                request,
                f"The sample's scores hold no reward: {error}",
                terminal=True,
                kind=SAMPLE_ERROR_KIND,
                stage="verification",
            )
        result["reward_scorer"] = name
        if reward is None:
            scorer = name.partition("/")[0]
            entry = next((entry for entry in result["inspect_unscored"] if entry["scorer"] == scorer), {})
            reason = (
                f"Scorer {name!r} returned no value for the sample (reason: {entry.get('reason') or 'none given'})"
                + (f": {entry['explanation']}" if entry.get("explanation") else "")
            )
            if self.config.reward_if_unscored is None:
                # As Inspect does: the sample is kept, and left out of every mean. It carries no reward, so
                # Gym's coverage counts it as unscored, apart from samples masked for a failed model call.
                result["reward"] = None
                return masked(UNSCORED_KIND, reason)
            reward = self.config.reward_if_unscored
            result["notices"].append(f"reward_if_unscored={reward} is the reward. {reason}"[:2000])
        result["reward"] = reward
        return self._result(request, result)

    def _result(self, request: InspectEpisodeRequest, result: dict[str, Any]) -> InspectEpisodeResponse:
        return InspectEpisodeResponse(
            episode_id=request.episode_id,
            task_id=request.task.task_id,
            result=InspectEpisodeResult.model_validate(result),
        )

    def _unhandled_failure_response(self, request: InspectEpisodeRequest, error: Exception) -> InspectEpisodeResponse:
        if isinstance(error, RunStopped):
            # run_request turns the stop into the refused /run; this reply is never returned.
            self._stopped_episodes.add(request.episode_id.capture_key)
            return self._failure(request, str(error), terminal=True)
        return super()._unhandled_failure_response(request, error)

    # -- metrics -------------------------------------------------------------------------------------------------

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        """Gym's reward statistics, plus the task's own metrics recomputed by Inspect from the scored samples.

        A repeat is one pass over the dataset, as one `inspect eval` run is. The task's metrics are computed once per
        repeat and then reported across repeats as Gym reports any repeated metric, so a metric such as a standard
        error is never computed over pooled repeats as if they were independent samples.
        """
        rows = body.verify_responses
        problems: list[str] = []
        try:
            per_repeat = await self.task_metrics(rows, problems)
        except Exception as error:
            LOGGER.exception("Could not compute the Inspect task's metrics; reporting Gym's metrics alone")
            per_repeat = {}
            problems.append(f"{type(error).__name__}: {error}")
        names = sorted({name for values in per_repeat.values() for name in values})
        # A metric some repeat lacks (a group with no scored sample in it, say) has no value across repeats: a
        # mean over the repeats that have it would read as one over all of them. Gym's repeat aggregation leaves
        # such a metric out of its per-repeat rows as well, so it is not reported, and the log and the metrics say
        # so. A repeat whose samples were all masked has no metrics at all, and so holds back every one of them.
        partial = [name for name in names if any(name not in values for values in per_repeat.values())]
        incomplete = None
        if partial:
            lacking = sorted(
                repeat for repeat, values in per_repeat.items() if any(name not in values for name in partial)
            )
            incomplete = (
                f"Not reported across repeats: {', '.join(partial)}. Not every repeat has a value for them (missing "
                f"in repeat {', '.join(str(repeat) for repeat in lacking)}), as when every sample that counts toward "
                "a metric was masked there, and the repeats that have one do not stand for the run."
            )[:2000]
            LOGGER.warning(incomplete)
        elif rows and not names and not problems and not any(_counts_toward_metrics(row) for row in rows):
            # Not one sample counted in any repeat: without a note the run would show Gym's metrics alone, as a
            # task that defines no metric does.
            incomplete = (
                "No Inspect task metric is reported: no repeat has a sample that counts toward one (every sample "
                "was masked or has no Inspect result)."
            )
            LOGGER.warning(incomplete)
        across = {
            name: sum(values[name] for values in per_repeat.values()) / len(per_repeat)
            for name in names
            if name not in partial
        }

        def repeat_metrics(tasks: list[list[dict[str, Any]]]) -> dict[str, float]:
            repeat = next((row.get("_ng_rollout_index", 0) for task in tasks for row in task), 0)
            return per_repeat.get(repeat, {})

        metrics = compute_aggregate_metrics(
            rows,
            compute_metrics_fn=lambda tasks: dict(across),
            compute_repeat_metrics_fn=repeat_metrics,
        )
        metrics.key_metrics.update(across)
        if problems:
            # Without this the run would report Gym's metrics alone and look complete.
            label = f"Inspect did not compute the task's metrics: {'; '.join(problems)}"[:2000]
            metrics.agent_metrics["inspect/metrics_error"] = label
            metrics.key_metrics["inspect/metrics_error"] = label
        if incomplete:
            metrics.agent_metrics["inspect/metrics_incomplete"] = incomplete
            metrics.key_metrics["inspect/metrics_incomplete"] = incomplete
        if self._stop is not None:
            # Also for a stop that no ``/run`` returned, because none arrived after it: the aggregate says so.
            label = f"The run stopped ({self._stop.code}): {self._stop.text()}"[:2000]
            metrics.agent_metrics["inspect/run_stopped"] = label
            metrics.key_metrics["inspect/run_stopped"] = label
        reasons = sorted({reason for row in rows for reason in row.get("not_comparable_reasons") or []})
        if reasons:
            label = f"not comparable with published scores: {'; '.join(reasons)}"
            metrics.agent_metrics["inspect/comparability"] = label
            metrics.key_metrics["inspect/comparability"] = label
        return metrics

    def _header(self, digest: str | None) -> dict[str, Any] | None:
        if not digest:
            return None
        if digest not in self._headers:
            path = self._artifacts_dir / "headers" / f"{digest}.json"
            if not path.is_file():
                return None
            self._headers[digest] = json.loads(path.read_text(encoding="utf-8"))
        return self._headers[digest]

    async def task_metrics(
        self, rows: list[dict[str, Any]], problems: list[str] | None = None
    ) -> dict[int, dict[str, float]]:
        """``inspect/<task>/<scorer>/<metric>`` for every metric the task defines, per repeat, over the unmasked rows.

        Inspect computes them, in a worker, from the samples the rows hold, the log header the run recorded and the
        task's own metric objects. Every repeat the rows name is in the result, with no metrics when none of its
        rows counted. Why a task's metrics could not be computed is appended to ``problems``. A
        row masked because its reward scorer returned no value is passed too: Inspect leaves an unscored value out
        of that scorer's metrics itself and counts it, reported as ``inspect/<task>/<scorer>/unscored_samples``.

        Rows of one task, one set of arguments and one load seed are one definition, whichever other worker
        settings they ran with.
        ``<task>`` is the task's short name while the rows hold one task definition. Rows of several (two sets of
        arguments, or tasks of two packages) name each by its taskset without the ``inspect:`` prefix, so no
        definition's metrics replace another's. A task with several epoch reducers has one set of metrics per
        reducer, as ``inspect/<task>/<scorer>/<reducer>/<metric>``.
        """
        # One group per task, arguments and load seed, whichever other worker settings its rows ran with: a run
        # continued with another timeout, or from another folder, records another header and still has one set
        # of metrics.
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for row in rows:
            if not _counts_toward_metrics(row):
                continue
            arguments = json.dumps(row.get("task_args") or {}, sort_keys=True)
            load_seed = json.dumps((row.get("inspect_run") or {}).get("load_seed"))
            groups.setdefault((row["task"], arguments, load_seed), []).append(row)
        labels = _task_labels(groups) if len(groups) > 1 else {}
        # Every repeat of the rows has an entry, also one whose rows were all left out above: it has no metrics.
        found: dict[int, dict[str, float]] = {int(row.get("_ng_rollout_index") or 0): {} for row in rows}
        for key, group in groups.items():
            try:
                await self._definition_metrics(key, group, labels, found, problems)
            except Exception as error:
                # One definition that cannot be computed (its task file is gone, its worker failed) leaves the
                # others their metrics.
                LOGGER.exception(f"Could not compute the metrics of {key[0]}")
                if problems is not None:
                    problems.append(f"{key[0]}: {type(error).__name__}: {error}")
        return found

    async def _definition_metrics(
        self,
        key: tuple[str, str, str],
        group: list[dict[str, Any]],
        labels: dict[tuple[str, str, str], str],
        found: dict[int, dict[str, float]],
        problems: list[str] | None,
    ) -> None:
        """Have Inspect compute one task definition's metrics from ``group`` and add them to ``found``."""
        task, arguments, _ = key
        recorded = dict.fromkeys(row["inspect_header"] for row in group)
        header = next((kept for kept in map(self._header, sorted(recorded)) if kept is not None), None)
        if header is None:
            digest = ", ".join(sorted(recorded))
            LOGGER.warning(f"No Inspect log header {digest} under {self._artifacts_dir}; skipping {task} metrics")
            if problems is not None:
                problems.append(f"{task}: the run recorded no Inspect log header {digest}")
            return
        runs: dict[str, list[dict[str, Any]]] = {}
        # In dataset order, as an `inspect eval` run computes, whatever order the rows were written in: a metric
        # that sums floating-point numbers (a standard error, say) can differ in its last digit with the order of
        # its samples, and rows are written as episodes finish. Sorted, a rerun or a resume gives the same number.
        for row in sorted(group, key=lambda row: (row.get("_ng_task_index", 0), str(row.get("sample_id")))):
            runs.setdefault(str(row.get("_ng_rollout_index") or 0), []).extend(_with_unscored_values(row))
        # Before anything is written: a task that cannot be found leaves no request file behind.
        spec = resolve_row_reference(task, self.config.source_file_path).spec(json.loads(arguments))
        python = self.config.worker_python or await asyncio.to_thread(
            ensure_worker_python, self.config.worker_packages
        )
        home = self._artifacts_dir / "workers" / f"metrics-{uuid.uuid4().hex[:8]}"
        # Beside the worker's home, which starts empty.
        request_path = home.with_suffix(".json")
        request_path.parent.mkdir(parents=True, exist_ok=True)
        request_path.write_text(json.dumps({"header": header, "runs": runs}), encoding="utf-8")
        settings = {
            "task": spec,
            "worker_location": self.config.worker_location,
            "trusted": self.config.trust_unreviewed_packages,
            "mapped_roles": sorted(self.config.model_roles),
            "has_judge_model_server": self.config.judge_model_server is not None,
            "allow_missing_modules": list(self.config.allow_missing_modules),
            # The seed the rows' task was loaded with: a group's rows share it.
            "load_seed": (group[0].get("inspect_run") or {}).get("load_seed", self.config.load_seed),
            "request_path": str(request_path),
        }
        try:
            messages = await asyncio.to_thread(
                run_worker_command,
                python,
                "metrics",
                settings,
                home=home,
                timeout_s=self.config.metrics_timeout_seconds,
            )
        finally:
            await asyncio.to_thread(shutil.rmtree, home, True)
            request_path.unlink(missing_ok=True)
        reply = next((message for message in messages if message.get("type") == "metrics"), None)
        if reply is None:
            last = messages[-1] if messages else {}
            LOGGER.warning(f"Inspect did not compute {task} metrics: {last}")
            if problems is not None:
                problems.append(f"{task}: {_metrics_problem(last)}")
            return
        label = labels.get(key, reply["task"])
        for repeat, scores in reply["runs"].items():
            several_reducers = len({score.get("reducer") for score in scores}) > 1
            for score in scores:
                prefix = f"inspect/{label}/{score['scorer']}"
                if several_reducers:
                    prefix += f"/{score.get('reducer')}"
                found.setdefault(int(repeat), {})[f"{prefix}/unscored_samples"] = float(
                    score.get("unscored_samples") or 0
                )
                for name, value in score["metrics"].items():
                    if isinstance(value, (int, float)) and value == value:
                        found.setdefault(int(repeat), {})[f"{prefix}/{name}"] = float(value)


if __name__ == "__main__":
    InspectEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = InspectEnvironmentServer.run_webserver()  # noqa: F401
