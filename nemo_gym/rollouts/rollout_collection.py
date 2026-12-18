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
import asyncio
import copy
import fcntl
import functools
import glob as glob_module
import hashlib
import inspect
import json
import logging
import math
import os
import re
import secrets
import shutil
import signal
import tempfile
import time
import warnings
from asyncio import Future, Semaphore
from collections import Counter, defaultdict, deque
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextlib import AsyncExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from difflib import get_close_matches
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, Iterator, List, Literal, Optional, Set, Tuple, Union
from urllib.parse import quote
from uuid import uuid4

import aiohttp
import orjson
from aiohttp import ClientConnectorError, ClientError, ConnectionTimeoutError
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from pydantic import BaseModel, Field, PrivateAttr, ValidationError, field_validator, model_validator

from nemo_gym import _resolve_under_cwd_or_install
from nemo_gym.artifacts.exporters import export_metrics, export_rollouts, get_exporters
from nemo_gym.artifacts.exporters.metrics import flatten_aggregate_metrics
from nemo_gym.artifacts.rollout_rows import (
    NG_DISPATCH_DRAINED_KEY,
    NG_FAILURE_CLASS_KEY,
    NG_FAILURE_COUNTS_AS_ZERO_KEY,
    NG_FAILURE_MAX_ATTEMPTS_KEY,
    NG_NO_PERSIST_KEY,
    NG_TERMINAL_KEY,
    _rollout_for_export,
    _without_inline_media,
)
from nemo_gym.artifacts.run_files import AGGREGATION_ERROR_KEY
from nemo_gym.config.config_types import (
    BaseNeMoGymCLIConfig,
    BaseServerConfig,
    ConfigError,
    ConfigPathNotFoundError,
    RemovedRolloutOptionsMixin,
    UploadRolloutsConfigMixin,
)
from nemo_gym.config.global_config import (
    AGENT_REF_KEY_NAME,
    AGENT_SERVER_TYPE_KEY_NAME,
    ALLOW_UNSUPPORTED_PAIRING_ENV_VAR_NAME,
    ALLOWED_AGENTS_KEY_NAME,
    ATTEMPT_INDEX_KEY_NAME,
    ENVIRONMENT_SERVER_ROUTES_KEY_NAME,
    ENVIRONMENT_SERVER_STAMP_KEY_NAME,
    ENVIRONMENT_SERVER_TYPE_KEY_NAME,
    GROUP_ID_KEY_NAME,
    GROUP_SIZE_KEY_NAME,
    MODEL_SAMPLING_KEY_NAME,
    RESPONSES_CREATE_PARAMS_KEY_NAME,
    ROLLOUT_ID_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    SKILLS_REF_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    TASK_SOURCE_KEY_NAME,
    TASKSET_STAMP_KEY_NAME,
    TOKEN_IDS_IN_ALL_TRAJECTORY_FIELDS_KEY_NAME,
    EnvironmentRoutingMode,
    allowed_agents_for,
    dataset_agent_pins,
    environment_server_agent_names,
    environment_server_attributed_agent,
    environment_server_for_agent,
    environment_server_for_row,
    environment_servers_by_agent,
    get_first_server_config_dict,
    get_global_config_dict,
    label_runs,
    pairing_override_enabled,
    resolve_dataset_agent,
)
from nemo_gym.core.episode_context import (
    check_rollout_id_length,
    maybe_rollout_id_from_run_body,
    skips_token_capture,
)
from nemo_gym.core.episode_types import EpisodeId, TaskId, is_materialized_task_row
from nemo_gym.core.evaluation_exclusion import accepted_evaluation_exclusion
from nemo_gym.core.failure_kinds import (
    AGENT_ROUTE_FAILED,
    CANCELLED,
    COLLECTION_DISPATCH_FAILED,
    ENVIRONMENT_PROTOCOL_VIOLATION,
    ENVIRONMENT_SERVER_FAILED,
    JUDGE_FAILED,
    JUDGE_FAILURE_KINDS,
    PROVIDER_CREATE_UNRECORDED,
    PROVIDER_CREDENTIALS_REJECTED,
    PROVIDER_QUOTA_EXHAUSTED,
    TRANSPORT_PEER_DROP,
    is_namespaced,
    is_registered,
    quota_reset_text,
)
from nemo_gym.core.failure_records import EpisodeFailure, FailureBoundary, FailureReport
from nemo_gym.core.failure_transport import SCORED_DESPITE_FAILURE_OPERATION, FailureHeader, FailureReportRow
from nemo_gym.core.typed_exceptions import NgFailureEvent, failure_report_for
from nemo_gym.data.prompt import apply_prompt_to_row, load_prompt_config, validate_prompt_compatibility
from nemo_gym.metrics.looping import LOOPING_EXCLUDED_KEY, looping_metrics
from nemo_gym.models.model_call_capture import ModelCallCaptureConfig
from nemo_gym.rollouts.batch_status import (
    BatchStatusTracker,
    RunStatusTracker,
    _aggregate_entry_for_member,
    _atomic_write_json,
    _environment_status_members,
    _read_aggregate_entries,
    disable_run_status,
)
from nemo_gym.rollouts.health.types import RunHealthConfig
from nemo_gym.rollouts.looping import LoopingAssessmentConfig, LoopingAssessor
from nemo_gym.rollouts.model_calls import (
    CaptureSnapshot,
    await_model_call_capture_quiescence,
    clear_model_call_capture_after_snapshot,
    clear_model_call_captures_for_rollouts,
    merge_model_call_capture_into_record,
    model_call_capture_dirs_from_config,
    model_call_payloads_from_config,
    observability_enabled_from_config,
    reference_rollout_row_media,
    snapshot_model_call_capture,
)
from nemo_gym.rollouts.omitted_rollouts import omitted_rollout_record
from nemo_gym.rollouts.rollout_outcomes import InvalidRolloutResult, RolloutFailureRecord, StaleRolloutResult
from nemo_gym.rollouts.rollout_perf import NG_PERF_KEY, DispatchLatencyTracker, _attach_ng_perf
from nemo_gym.rollouts.rollout_records import (
    RUN_ID_KEY,
    RolloutRecord,
    coverage_path_for,
    iter_record_rows,
    journal_path_for,
    logical_rollout_id,
    read_records,
    resolve_rollout_path,
)
from nemo_gym.rollouts.rollout_recovery import (
    _DEFAULT_MAX_ROLLOUT_ATTEMPTS as _DEFAULT_MAX_ROLLOUT_ATTEMPTS,
)
from nemo_gym.rollouts.rollout_recovery import (
    IncompleteEvaluationError,
    RunManifest,
    _digest,
    atomic_write_json,
    config_identity_path_for,
    has_only_intentional_gaps,
    is_answered_agent_deadline,
    is_terminal_failure,
    load_resubmit_offset,
    manifest_path_for,
    matches_failure_class,
    observed_elapsed,
    resume_drift_path_for,
    run_lock,
    unsettled_masked_note,
)
from nemo_gym.rollouts.rollout_recovery import (
    _get_max_rollout_attempts as _get_max_rollout_attempts,
)
from nemo_gym.rollouts.rollout_recovery import (
    record_resubmit_offset as record_resubmit_offset,
)
from nemo_gym.rollouts.rollout_store import RolloutStore, incomplete_run_export_error
from nemo_gym.rollouts.token_metadata import strip_duplicate_token_metadata
from nemo_gym.rollouts.tool_telemetry import record_tool_telemetry
from nemo_gym.rollouts.trajectory_builder import _attach_trajectory_record, _has_observation_gap, _turn_content
from nemo_gym.server_runtime.base_resources_server import AggregateMetrics, AggregateMetricsRequest
from nemo_gym.telemetry._fallbacks import is_span_group_enabled, managed_span
from nemo_gym.telemetry.concurrency import MeteredSemaphore
from nemo_gym.telemetry.endpoints import ROLLOUT_ID_ATTRIBUTE
from nemo_gym.telemetry.gym_metrics import (
    DISPATCH_NAME_ATTRIBUTE,
    HEALTH_CHECKS_ATTRIBUTE,
    HEALTH_VERDICT_ATTRIBUTE,
    HTTP_DESTINATION_SERVER_NAME_ATTRIBUTE,
    UNREGISTERED_FAILURE_KIND,
    record_rollout_completed,
    record_rollout_health,
    record_rollout_reward,
    record_run_summary,
)
from nemo_gym.telemetry.observer import MeteredAdmission, count_resident, driver_metrics, observe_event_loop
from nemo_gym.telemetry.setup import is_metrics_exporter_active, is_trace_exporter_active
from nemo_gym.telemetry.span_groups import GymSpanGroup
from nemo_gym.trajectory.trajectory_format import project_result_v1
from nemo_gym.trajectory.trajectory_record import (
    NG_AGENT_OBSERVATIONS_KEY,
    NG_TRAJECTORY_KEY,
    NG_VERIFIER_INVOCATIONS_KEY,
    failure_observations,
)
from nemo_gym.utils.path_utils import (
    agent_complete_dir_for,
    aggregate_metrics_path_for,
    aggregation_sources_path_for,
    batch_status_path_for,
    failures_path_for,
    materialized_path_for,
    resubmit_offset_path_for,
    task_selection_path_for,
)
from nemo_gym.utils.task_ids import (
    TaskSelection,
    task_ids_as_strings,
    task_ids_digest,
    task_selection,
    task_selection_record,
)
from nemo_gym.utils.tqdm import tqdm


if TYPE_CHECKING:
    from opentelemetry.trace import SpanContext


_failures_path_for = failures_path_for  # Backwards-compatible alias
from nemo_gym.agents.skills import SkillsConfig, load_skill_directory
from nemo_gym.client.http_client import (
    get_response_json,
    is_global_aiohttp_client_request_debug_enabled,
    is_unsent_connection_failure,
    raise_for_status,
    request,
)
from nemo_gym.client.server_client import ServerClient
from nemo_gym.client.server_client import (
    setup_server_client as setup_server_client_utils,
)
from nemo_gym.data.task_materialization import TASK_ID_FIELDS
from nemo_gym.data.task_selection import select_task_rows, select_tasks
from nemo_gym.models.model_call_capture import ModelCallPayloads
from nemo_gym.models.token_capture.config import TokenCaptureConfig, token_capture_enabled_for_agent
from nemo_gym.models.token_capture.consumer import (
    clear_token_captures_for_rollouts,
    mask_incomplete_when_attributed_from_config,
    token_capture_dirs_from_config,
)
from nemo_gym.models.token_capture.delivery import (
    MASK_SAMPLE_KEY,
    capture_build_can_retire,
    finalize_rollout_token_capture,
    retire_rollout_token_capture,
)
from nemo_gym.models.token_capture.protocols import installed_token_source
from nemo_gym.models.token_capture.store import TokenCaptureStore
from nemo_gym.rollouts.health.timeouts import ELAPSED_S_KEY, classify_timeout, export_run_health_timeouts
from nemo_gym.trajectory.row_media import NG_ROW_MEDIA_KEY, link_row_media, row_media_from_config


logger = logging.getLogger(__name__)


def _masking_step_metrics(agent_name: str, scored: Counter, dropped: Counter) -> Dict[str, float]:
    """In-progress view of what a run is losing to its environment rather than its policy.

    ``scored`` covers persisted rollouts only, split into the unmasked ones (``count``,
    ``reward``) and the masked ones; ``dropped`` counts what never reached the main output
    at all. ``reward_unmasked`` averages over the unmasked rollouts alone, so the gap
    against the existing ``reward`` series is the score lost to infrastructure. Failed and
    omitted attempts are reported as counts, never folded into a quality average.

    Empty until something is actually masked or dropped, so a healthy run exports exactly
    what it exported before. The final numbers come from ``/aggregate_metrics``; this is
    the progress view while the run is still going.
    """
    masked, unmasked = int(scored["masked"]), int(scored["count"])
    failed, omitted = int(dropped["failed"]), int(dropped["omitted"])
    if not (masked or failed or omitted):
        return {}

    metrics: Dict[str, float] = {}
    persisted = masked + unmasked
    if masked and persisted:
        metrics[f"progress/{agent_name}/masked_pct"] = round(100 * masked / persisted, 2)
    if unmasked:
        metrics[f"progress/{agent_name}/reward_unmasked"] = round(100 * scored["reward"] / unmasked, 2)
    if failed:
        metrics[f"progress/{agent_name}/failed"] = failed
    if omitted:
        metrics[f"progress/{agent_name}/omitted"] = omitted
    return metrics


# ---------------------------------------------------------------------------
# Failure-routing sentinels (set by environment servers, read by the dispatcher).
#
# Background:
#   The historical contract was "every dispatched task produces one row in
#   the main rollouts jsonl, succeeded or failed." That contract broke
#   resume-after-walltime: synthetic ``-failed`` rows written during a
#   SIGTERM grace window look identical to real successes to the dedup in
#   ``_load_from_cache`` (which keys only on (task_index, rollout_index)),
#   so chain-hop 2 thinks failed tasks are done and never retries them.
#
# New contract:
#   - Successes go to the main jsonl (``output_jsonl_fpath``).
#   - Failures go to a sidecar (``<output_stem>_failures.jsonl``), one row
#     per attempt, with ``_ng_failure_class`` set. An ``agent_run_error`` or
#     ``agent_request_failed`` row holds no reward and no response: there was
#     no rollout. The two differ in whether the agent answered at all.
#   - Reported failures and intentional omissions are saved in the sidecar.
#   - The run manifest reserves execution identities before dispatch. Its newest
#     reservation selects the outcome, including an interruption with no payload.
#   - Only nonterminal delivered/possibly-delivered failures consume the retry cap.
#     Interrupted and budget-drained work can resume without spending a retry.
#   - The controller holds a run lock across preparation, collection and reporting.
#   - ``record_omitted_rollouts`` adds a sidecar row, marked ``_ng_omitted_rollout``, for a row
#     the dispatch budget never started. It is evidence only: the run history skips it, and resume
#     still runs the row. An interrupted attempt needs no such row: it is saved as a ``kill_shaped`` failure.
# ---------------------------------------------------------------------------

NG_FAILURE_LEGACY_CLASS_KEY = "_ng_failure_legacy_class"
# The failure report judge_failsafe attaches to its result (#5072): an event map, the judge failure's event id, and
# whether events were left out. Kept on the row as diagnostics, outside the versioned failure record.
NG_FAILURE_REPORT_KEYS = ("_ng_failure_events", "_ng_failure_id", "_ng_failure_events_omitted")
# Set only on the failures-sidecar row ``record_omitted_rollouts`` writes for a rollout that produced no result.
# Readers key on it, not on ``_ng_no_persist``, which other sidecar rows (ATIF reverification) carry and count.
NG_OMITTED_ROLLOUT_KEY = "_ng_omitted_rollout"


def is_omitted_rollout_row(row: Mapping[str, Any]) -> bool:
    """Whether a failures-sidecar row is a ``record_omitted_rollouts`` record of a rollout that produced no result."""
    return bool(row.get(NG_OMITTED_ROLLOUT_KEY))


def is_unstarted_rollout_row(row: Mapping[str, Any]) -> bool:
    """Whether a sidecar row records a rollout the dispatch budget never started: no execution, so no history."""
    return is_omitted_rollout_row(row) and bool(row.get(NG_DISPATCH_DRAINED_KEY))


# Set only on the omitted-rollout row that keeps the evidence of a failed /run with route_failures_to_sidecar off.
NG_UNROUTED_RUN_ERROR_KEY = "_ng_unrouted_run_error"


def is_non_superseding_rollout_row(row: Mapping[str, Any]) -> bool:
    """Whether readers skip a sidecar row before they pick a rollout's latest attempt.

    A row never started is no execution. A failed /run kept as evidence with routing off is no new outcome: the
    attempt it records stands no more than before it was kept, so an older failure still stands and a later attempt
    still replaces it. An interrupted ``record_omitted_rollouts`` row is neither and still hides older failures.
    """
    return is_unstarted_rollout_row(row) or (
        is_omitted_rollout_row(row) and row.get(NG_UNROUTED_RUN_ERROR_KEY) is True
    )


NG_FAILURE_JUDGE_ERROR_KEY = "_ng_failure_judge_error"
AGENT_REQUEST_FAILED_FAILURE_CLASS = "agent_request_failed"
AGENT_RUN_ERROR_FAILURE_CLASS = "agent_run_error"
ENVIRONMENT_SERVER_FAILURE_CLASS = ENVIRONMENT_SERVER_FAILED
NG_ENVIRONMENT_SERVER_KEY = ENVIRONMENT_SERVER_STAMP_KEY_NAME
# Implementation name under `environment_servers:`, so readers know which result type a record holds.
NG_RESULT_TYPE_KEY = "_ng_result_type"
NG_TASK_ID_KEY = "_ng_task_id"
# Provenance stamps preparation writes into a materialized row's task_data (the same strings as
# nemo_gym.data.tasks.harbor.digest's DIGEST_KEY and DATASET_DIGEST_KEY, which this module does not import).
# The collector copies only these from a row onto its record: task_data is dataset-controlled, and any
# other `_ng_*` key there (`_ng_no_persist`, `_ng_failure_class`, ...) would steer the collector.
NG_DIGEST_KEY = "_ng_digest"
NG_DATASET_DIGEST_KEY = "_ng_dataset_digest"
PROVENANCE_KEYS = (NG_DIGEST_KEY, NG_DATASET_DIGEST_KEY)
_NO_RESULT_FAILURE_CLASSES = frozenset(
    {
        AGENT_REQUEST_FAILED_FAILURE_CLASS,
        AGENT_RUN_ERROR_FAILURE_CLASS,
        ENVIRONMENT_SERVER_FAILURE_CLASS,
    }
)


def _materialized_taskset(row: Mapping[str, Any]) -> str | None:
    if not is_materialized_task_row(row):
        return None
    task_id = row.get("task_id")
    assert isinstance(task_id, Mapping)
    taskset = task_id.get("taskset")
    return taskset if isinstance(taskset, str) and taskset else None


def _declared_datasets(agent_config: DictConfig) -> list[DictConfig]:
    """The ``datasets`` entries one agent block declares; a list that is missing, a placeholder or not a list
    declares nothing."""
    datasets = OmegaConf.select(agent_config, "datasets", throw_on_resolution_failure=False)
    if not isinstance(datasets, ListConfig):
        return []
    return [entry for entry in datasets if isinstance(entry, DictConfig)]


def _datasets_declaring_taskset(global_config_dict: DictConfig, taskset: str) -> list[DictConfig]:
    """The entries that declare the rows of ``taskset``, on whichever agent block declares them: an entry whose
    ``taskset`` is that name, or whose ``name`` is when it sets none (a Harbor dataset's generated entry, named after
    its taskset and routed by it)."""
    declaring: list[DictConfig] = []
    for _, block in global_config_dict.items_ex(resolve=False):
        if not isinstance(block, DictConfig):
            continue
        agents = OmegaConf.select(block, AGENT_SERVER_TYPE_KEY_NAME, throw_on_resolution_failure=False)
        if not isinstance(agents, DictConfig):
            continue
        for agent_config in agents.values():
            if not isinstance(agent_config, DictConfig):
                continue
            for entry in _declared_datasets(agent_config):
                declared = entry.get("taskset")
                if declared == taskset or (declared is None and entry.get("name") == taskset):
                    declaring.append(entry)
    return declaring


def _dataset_admitted_agents(
    global_config_dict: DictConfig, agent_config: DictConfig, taskset: str | None
) -> list[tuple[str, list[str]]]:
    """``(dataset name, allowed_agents)`` for each dataset entry that declares the dispatched rows with a non-empty
    ``allowed_agents``.

    A materialized row names its dataset through its taskset, so only the entry that declares that taskset counts
    (:func:`_datasets_declaring_taskset`), not every dataset the executing agent happens to declare: a second,
    unrelated entry on the agent cannot refuse the rows. The lookup covers every agent block, not the executing
    agent's alone: a Harbor dataset's entry sits on the agent block ``gym eval run`` generated for it, and a run
    config edited to route the taskset's environment server to another agent block afterwards still has to meet
    the dataset's list. A flat row routed to an agent directly names no dataset, so every dataset that agent
    declares counts. So do the executing agent's entries that set no ``taskset`` when no entry anywhere declares
    the rows' taskset: a hand-written entry may list pre-materialized rows under a name of its own
    (``collate_samples`` accepts such rows in any entry), and those rows are still that agent's dataset, so they are
    checked rather than none; an entry that sets a ``taskset`` materializes and routes its rows as that taskset, so
    one naming another taskset does not hold these rows.

    A bare string is one entry, as ``allowed_agents_for`` reads a resources server's.
    """
    entries = _declared_datasets(agent_config)
    if taskset is not None:
        entries = _datasets_declaring_taskset(global_config_dict, taskset) or [
            entry for entry in entries if entry.get("taskset") is None
        ]
    admitted: list[tuple[str, list[str]]] = []
    for entry in entries:
        declared = entry.get(ALLOWED_AGENTS_KEY_NAME)
        if not declared:
            continue
        names = [declared] if isinstance(declared, str) else [str(name) for name in declared]
        admitted.append((str(entry.get("name")), names))
    return admitted


def _environment_server_routes_of(global_config_dict: Optional[DictConfig]) -> dict[str, str]:
    routes = None if global_config_dict is None else global_config_dict.get(ENVIRONMENT_SERVER_ROUTES_KEY_NAME)
    return {} if routes is None else dict(OmegaConf.to_container(routes, resolve=True))


def _environment_server_for_config_row(row: Mapping[str, Any], config: Any) -> str | None:
    """Pick the environment server a row is dispatched to, or None for today's agent path.

    The rule lives in ``environment_server_for_row``.
    The chosen server is stamped on the row as ``_ng_environment_server``.
    It travels with the row through the materialized input file, retries, and results.
    """
    return environment_server_for_row(
        _materialized_taskset(row),
        routing_mode=config.environment_routing_mode,
        environment_server_name=config.environment_server_name,
        routes=config.environment_server_routes,
    )


def _episode_request_body(row: Mapping[str, Any]) -> dict[str, Any]:
    attempt = row.get(ATTEMPT_INDEX_KEY_NAME, 0)
    if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 0:
        raise ValueError(f"Invalid episode attempt: {attempt!r}")
    # Decode the identity the way the agent does.
    # An explicit id may carry the attempt suffix itself, as a restored attempt does.
    capture_key = maybe_rollout_id_from_run_body(row) or f"{row[TASK_INDEX_KEY_NAME]}-{row[ROLLOUT_INDEX_KEY_NAME]}"
    body = {
        "episode_id": EpisodeId.from_capture_key(capture_key).model_dump(mode="json"),
        "task": {
            "task_id": row["task_id"],
            "task_input": row["task_input"],
        },
    }
    # A training framework's sampling values ride beside the task, which they leave unchanged.
    if row.get(MODEL_SAMPLING_KEY_NAME) is not None:
        body["model_sampling"] = row[MODEL_SAMPLING_KEY_NAME]
    # A rollout that skips token capture says so beside the task, which it leaves unchanged.
    if skips_token_capture(row):
        body["skip_token_capture"] = True
    return body


def _rows_of_first_tasks(numbered_rows: Iterable[tuple[int, str]], limit: int) -> Iterator[tuple[int, str]]:
    """Yield the rows of the first ``limit`` tasks. Identical rows are one task, as in the task index."""
    tasks: set[str] = set()
    for line_no, row_str in numbered_rows:
        if row_str in tasks or len(tasks) < limit:
            tasks.add(row_str)
            yield line_no, row_str


def _task_selection(config: "RolloutCollectionConfig") -> Optional[TaskSelection]:
    """The task ids the run selects and their source; None when it selects none. Reads the id file, writes nothing."""
    return task_selection(config.task_ids, config.task_ids_fpath)


def _select_task_rows(
    raw_rows: List[Tuple[int, str, Dict]], selection: Optional[TaskSelection]
) -> List[Tuple[int, str, Dict]]:
    """The rows of the selected tasks, every copy of each; all rows without a selection. Writes nothing."""
    if selection is None:
        return raw_rows
    selected = [raw_rows[index] for index in select_task_rows([row for _, _, row in raw_rows], selection.task_ids)]
    print(
        f"Selecting {len(set(selection.task_ids))} tasks ({len(selected)} rows) by task id from {selection.source} "
        f"(sha256 {task_ids_digest(selection.task_ids)[:12]}): a subset run, not the whole benchmark"
    )
    return selected


def _write_task_selection_record(output_fpath: Path, selection: TaskSelection, rows: int) -> None:
    """Record a fresh run's task selection beside its output (``rollouts_task_selection.json``)."""
    record_path = task_selection_path_for(output_fpath)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(task_selection_record(selection, rows), indent=2) + "\n", encoding="utf-8")


def _start_or_resume_store(
    output_fpath: Path,
    config: "RolloutCollectionConfig",
    prepare_inputs: Callable[[Optional[TaskSelection]], tuple[list[dict], RunManifest]],
) -> RolloutStore:
    """``RolloutStore.start_or_resume`` for a collection run, which records the run's task selection once its inputs
    are accepted on a fresh start (the store removes an earlier run's record then). An accepted resume keeps the record
    its run wrote, or writes it if a crash before the write left none (never when the identity was overridden: the
    run then holds its saved inputs, not these); a refused resume changes nothing. The ids are read once per
    preparation, so the rows and the record agree."""
    prepared: dict[str, Any] = {}

    def prepare() -> tuple[list[dict], RunManifest]:
        selection = _task_selection(config)
        rows, manifest = prepare_inputs(selection)
        prepared.update(selection=selection, rows=len(rows))
        return rows, manifest

    store = RolloutStore.start_or_resume(
        output_fpath,
        prepare,
        resume=config.resume_from_cache,
        allow_unsafe=config.allow_unsafe_resume,
        resubmit=config.resubmit,
    )
    if prepared.get("selection") is not None and (
        store.started_fresh
        or (not store.manifest.identity_overridden and not task_selection_path_for(output_fpath).exists())
    ):
        _write_task_selection_record(output_fpath, prepared["selection"], prepared["rows"])
    return store


def _reject_attempt_qualified_rollout_ids(rows: Iterable[Mapping[str, Any]], fpath: Path) -> None:
    """Refuse dataset rows whose explicit rollout ID names an attempt.

    The suffix ``-a<N>`` is reserved: ``"<id>-a<N>"`` always means attempt N of rollout ``<id>``,
    which is how a training controller names a restored attempt.
    A resume retry stamps the next attempt on a row, and an ID that already names one would then fail mid-run,
    so the row is refused when the input loads.
    """
    for line_no, row in enumerate(rows, 1):
        explicit = row.get(ROLLOUT_ID_KEY_NAME) if isinstance(row, Mapping) else None
        if not isinstance(explicit, str):
            continue
        episode_id = EpisodeId.from_capture_key(explicit)
        if episode_id.attempt:
            raise ConfigError(
                f"Row at line {line_no} of '{fpath}' has {ROLLOUT_ID_KEY_NAME} {explicit!r}, "
                f"which ends with the reserved suffix '-a<N>': it names attempt {episode_id.attempt} "
                f"of rollout {episode_id.rollout_id!r}. Give the row a rollout ID without that suffix."
            )


def _is_episode_response(result: Any) -> bool:
    """True for a ``BaseEpisodeResponse``-shaped reply: object identities plus a ``result`` or ``failure`` key.

    The collector only applies this to a row it dispatched as an episode request
    (``_materialized_taskset(row)``), so an agent's verify response that echoes identity fields is left alone.
    """
    return (
        isinstance(result, Mapping)
        and isinstance(result.get("episode_id"), Mapping)
        and isinstance(result.get("task_id"), Mapping)
        and ("result" in result or "failure" in result)
    )


def _is_collector_key(key: str) -> bool:
    """Keys rollout collection writes itself; an Environment Server result must not use them.

    ``ng_trajectory`` is not one of them: it is the producer's slot, where an Environment Server forwards
    the harness's own turns from its session close (as an agent's ``/run`` result does), and the collector
    replaces it with the canonical projection built from those turns.
    """
    return key.startswith("_ng_") or key in ("ng_model_call_capture", NG_PERF_KEY)


# Legacy harnesses intentionally return these failure and observation fields.
# Other collector keys (including identities and persisted records) may be stale
# echoes of an input and must not control the current execution.
_LEGACY_RESULT_FIELDS = frozenset(
    {
        NG_FAILURE_CLASS_KEY,
        NG_NO_PERSIST_KEY,
        NG_TERMINAL_KEY,
        "_ng_failure_type",
        "_ng_failure_kind",  # The legacy Environment Server adapter preserves an explicitly absent kind.
        "_ng_failure_message",
        "_ng_failure_http_status",
        "_ng_failure_response_body",
        "_ng_failure_response",
        "_ng_failure_partial_response",
        "_ng_failure_stage",
        "_ng_failure_judge_error",
        NG_FAILURE_COUNTS_AS_ZERO_KEY,
        *NG_FAILURE_REPORT_KEYS,
        "_ng_agent_observations",
        "_ng_terminal_model_call_id",
        "_ng_token_capture",
        "_ng_timeout_inflight",
        "_ng_timeout_concurrency_limit",
        "_ng_group_id",
        "_ng_group_attempt",
        NG_TRAJECTORY_KEY,
        NG_PERF_KEY,
        "ng_model_call_capture",
    }
)


def _sanitize_legacy_result(result: Dict) -> None:
    """Discard collector bookkeeping while preserving declared legacy evidence."""
    for key in list(result):
        if _is_collector_key(key) and key not in _LEGACY_RESULT_FIELDS:
            del result[key]


def _task_data_provenance(row: Mapping[str, Any]) -> Dict[str, Any]:
    """The :data:`PROVENANCE_KEYS` of a materialized row's ``task_data``: provenance stamps for the record.

    Preparation writes them (a Harbor row carries the task folder digest as ``_ng_digest`` and the
    dataset digest as ``_ng_dataset_digest``) so that every results row names the inputs it ran, without
    the materialized-inputs sidecar. An Environment Server never returns them (``_ng_*`` is the
    collector's namespace), so the collector copies them from the row onto the record. Only the
    allowlisted keys are copied: ``task_data`` comes from the dataset, and the collector reads other
    ``_ng_*`` keys (``_ng_no_persist``, ``_ng_failure_class``, ``_ng_result_type``, ...) that a success
    record does not carry, so a dataset could otherwise drop, reroute or relabel its own results.
    """
    task_input = row.get("task_input")
    task_data = task_input.get("task_data") if isinstance(task_input, Mapping) else None
    if not isinstance(task_data, Mapping):
        return {}
    return {key: task_data[key] for key in PROVENANCE_KEYS if key in task_data}


def _reply_failure_report(response: Mapping[str, Any]) -> tuple[FailureReport, ...]:
    """The ``FailureReport`` an environment reply carries beside its outcome; an invalid one is omitted."""
    report = response.get("failure_report")
    if report is None:
        return ()
    try:
        return (FailureReport.model_validate(report),)
    except ValidationError:
        logger.warning("Invalid failure report in an environment reply; its failure events are omitted")
        return (FailureReport(omitted=True),)


def _episode_record(response: Dict[str, Any]) -> Dict[str, Any]:
    """Turn a ``BaseEpisodeResponse`` into the rollout record the collector stores.

    A handled ``failure`` becomes a failures-sidecar row, so resume retries a non-terminal one and
    never a terminal one. A ``result`` is stored as the Environment Server returned it; the collector
    adds only its own ``_ng_*`` keys, so any Environment Server type can be collected without the
    collector knowing its result fields.

    Every Environment Server type is scored the same way: through the result's top-level ``reward``,
    with optional top-level ``reward_components``. A reward nested elsewhere in the result is stored as
    data, and a result without a top-level ``reward`` is unscored.

    A failure's ``failure_kind`` is kept under that name, next to the ``_ng_failure_*`` diagnostics: it is
    the key ``_record_rollout_outcome`` reads for the metric label and ``_counted_failure_row`` drops.
    """
    task_id = response.get("task_id")
    failure = response.get("failure")
    if failure is not None:
        if not isinstance(failure, Mapping):
            raise ValueError(
                f"environment server reply for task {task_id!r} carries a non-object failure: {failure!r}"
            )
        failure_kind = failure.get("failure_kind")
        record: Dict[str, Any] = {
            NG_TASK_ID_KEY: task_id,
            NG_FAILURE_CLASS_KEY: failure_kind or ENVIRONMENT_SERVER_FAILURE_CLASS,
            "_ng_failure_kind": failure_kind,
            NG_TERMINAL_KEY: bool(failure.get("terminal", False)),
            "_ng_failure_message": failure.get("failure_reason"),
        }
        if failure_kind:
            # Every Environment Server failure was routed as this class before its kind became the class.
            # Keep it as the legacy class, so existing selectors such as count_failure_classes_as_zero still match.
            record[NG_FAILURE_LEGACY_CLASS_KEY] = ENVIRONMENT_SERVER_FAILURE_CLASS
        if failure.get("stage") is not None:
            record["_ng_failure_stage"] = failure["stage"]
        # Keep the diagnostic kind separate from the routing class above.
        if failure.get("failure_kind") is not None:
            record["failure_kind"] = failure["failure_kind"]
            record["_ng_failure_kind"] = failure["failure_kind"]
        record = FailureReportRow.merged_into(record, *_reply_failure_report(response))
        if failure.get("partial_response") is not None:
            record["_ng_failure_partial_response"] = failure["partial_response"]
        if failure.get("agent_observations") is not None:
            record[NG_AGENT_OBSERVATIONS_KEY] = failure["agent_observations"]
        if failure.get("trajectory") is not None:
            # The harness's own turns before the failure, in the producer's slot the projection reads first.
            record[NG_TRAJECTORY_KEY] = failure["trajectory"]
        if failure.get("verifier_invocations") is not None:
            record[NG_VERIFIER_INVOCATIONS_KEY] = failure["verifier_invocations"]
        return record
    result = response.get("result")
    if not isinstance(result, Mapping):
        raise ValueError(f"environment server reply for task {task_id!r} carries a non-object result: {result!r}")
    # judge_failsafe is a built-in producer of these legacy markers and of a diagnostic failure report.
    # Accept them only on its declared failure form: the judge_failed class with a judge kind.
    # Other collector-owned keys remain forbidden.
    kind = result.get("failure_kind")
    judge_markers = (
        {NG_FAILURE_CLASS_KEY, NG_FAILURE_JUDGE_ERROR_KEY, *NG_FAILURE_REPORT_KEYS}
        if result.get(NG_FAILURE_CLASS_KEY) == JUDGE_FAILED and isinstance(kind, str) and kind.startswith("judge_")
        else set()
    )
    # A producer that settles its rollout as a final zero marks it explicitly: a registered failure class, final,
    # and the marker. Only that complete form may carry these collector keys; the marker alone reopens nothing.
    final_zero_markers = (
        {NG_FAILURE_CLASS_KEY, NG_TERMINAL_KEY, NG_FAILURE_COUNTS_AS_ZERO_KEY, *NG_FAILURE_REPORT_KEYS}
        if result.get(NG_FAILURE_COUNTS_AS_ZERO_KEY) is True
        and result.get(NG_TERMINAL_KEY) is True
        and isinstance(result.get(NG_FAILURE_CLASS_KEY), str)
        else set()
    )
    # A verifier with its own ``<server>:<kind>`` failure kind, such as GDPVal, also sets the routing class to the
    # ``<kind>`` part and marks the failure terminal. Accept only that complete masked form, so the failure reaches
    # the failures file instead of aborting the whole batch.
    verifier_markers = (
        {NG_FAILURE_CLASS_KEY, NG_TERMINAL_KEY}
        if isinstance(kind, str)
        and is_namespaced(kind)
        and result.get(NG_FAILURE_CLASS_KEY) == kind.partition(":")[2]
        and result.get("mask_sample") is True
        and result.get(NG_TERMINAL_KEY) is True
        else set()
    )
    reserved = sorted(
        key
        for key in result
        if _is_collector_key(key) and key not in judge_markers | final_zero_markers | verifier_markers
    )
    if reserved:
        raise ValueError(
            f"environment server result for task {task_id!r} uses keys reserved for rollout collection: {reserved}"
        )
    accepted_evaluation_exclusion(result)
    record = dict(result)
    record[NG_TASK_ID_KEY] = task_id
    reply_report = _reply_failure_report(response)
    if reply_report:
        record = FailureReportRow.merged_into(record, *reply_report)
    return record


def _episode_reply_violation(response: Any) -> NgFailureEvent:
    """The typed failure for a reply that is neither an episode result nor a failure.

    It names what the reply held (its type and top-level keys, never values), so a producer that answers an
    episode request with another shape is found from the failure record alone.
    """
    shape = (
        f"an object with keys {sorted(str(key) for key in response)[:20]}"
        if isinstance(response, Mapping)
        else f"a {type(response).__name__}"
    )
    return NgFailureEvent(
        boundary=FailureBoundary.COLLECTION,
        failure_kind=ENVIRONMENT_PROTOCOL_VIOLATION,
        failure_reason=f"Environment server replied to an episode request with {shape}, not an episode result or failure",
        operation="collection.run",
    )


def _native_episode_record(row: Dict, response: Any) -> Dict:
    """Validate the dispatched episode identity before translating its outcome."""
    try:
        if not _is_episode_response(response):
            raise InvalidRolloutResult(
                "Environment server must return an episode result or failure."
            ) from _episode_reply_violation(response)
        request = _episode_request_body(row)
        if EpisodeId.model_validate(response["episode_id"]) != EpisodeId.model_validate(request["episode_id"]):
            raise StaleRolloutResult("Episode response does not match the dispatched rollout attempt.")
        if TaskId.model_validate(response["task_id"]) != TaskId.model_validate(row["task_id"]):
            raise ValueError("Episode response does not match the dispatched task.")
        if (response.get("result") is None) == (response.get("failure") is None):
            raise ValueError("Episode response requires exactly one result or failure.")
        return _episode_record(response)
    except InvalidRolloutResult:
        raise
    except (ValueError, TypeError) as error:
        raise InvalidRolloutResult(str(error)) from error


@dataclass(frozen=True)
class _CompletedRollout:
    """A finished ``/run`` dispatch, with timing carried alongside (not inside) the raw result."""

    row: Dict[str, Any]
    result: Dict[str, Any] | RolloutFailureRecord
    rollout_latency_ms: Optional[float]
    # Actual generation retained for judge-only recovery, outside RolloutFailureRecord.
    verification_response: Optional[Dict[str, Any]] = None
    diagnostics: Optional[Dict[str, Any]] = None
    environment_server: Optional[str] = None
    environment_server_type: Optional[str] = None
    # The `/run` wall clock in seconds, success or failure; None for a row that never started.
    elapsed_s: Optional[float] = None
    dispatch_span_context: Optional["SpanContext"] = None
    # The failure report the `/run` reply forwarded, or Collection's own for a failed dispatch. Only the writer
    # saves it, so run_examples yields the same result as before.
    failure_report: Optional[FailureReport] = None
    # A failed `/run` with route_failures_to_sidecar off: the writer keeps evidence of it, then raises this error.
    run_error: Optional[BaseException] = None
    is_looping: bool | None = None
    # The failure a failed `/run` reply selected in the report it forwarded; Collection's own failure is the saved one.
    reply_failure_id: str | None = None


def _collection_failure_report(exc: BaseException, failure_class: str, headers: Any) -> FailureReport:
    """Collection's own failure for a failed `/run` dispatch, caused by the dispatch error, with the report the
    reply forwarded. Routing classes remain outcome metadata; this diagnostic has a registered collection kind."""
    failure = NgFailureEvent(
        boundary=FailureBoundary.COLLECTION,
        failure_kind=COLLECTION_DISPATCH_FAILED,
        failure_reason=f"Rollout dispatch failed: {type(exc).__name__}",
        operation="collection.run",
    )
    failure.__cause__ = exc
    report = failure_report_for(failure)
    received = FailureHeader.decode(headers)
    return report.merged(received) if received is not None else report


def _round_robin_by_agent(examples: List[Dict]) -> List[Dict]:
    """Interleave resolved rows by environment server or agent, preserving each input order.

    Agent order is the order in which each name first appears. Rows are returned unchanged, so
    task/rollout indexes, repeat seeds, and the identities used by resume remain intact.
    """
    queues: Dict[str, deque[Dict]] = {}
    for row in examples:
        dispatch_name = RolloutCollectionHelper._dispatch_name(row)
        queues.setdefault(dispatch_name, deque()).append(row)

    interleaved: List[Dict] = []
    while queues:
        for agent_name in list(queues):
            interleaved.append(queues[agent_name].popleft())
            if not queues[agent_name]:
                del queues[agent_name]
    return interleaved


# A status row names a failure's kind beside its class, and whether the row is the evaluated model's final result
# (an answered agent deadline, or a failure its producer settled as a scored zero), so run status reports both by kind.
STATUS_FAILURE_KIND_KEY = "failure_kind"
STATUS_MODEL_FINAL_KEY = "_ng_model_final"


def _status_failure_kind(row: Mapping[str, Any]) -> Optional[str]:
    """The failure kind a sidecar row carries: top-level, the legacy diagnostic key, or the typed record's."""
    kind = row.get("failure_kind") or row.get("_ng_failure_kind")
    if kind is None:
        record = row.get("_ng_failure_record")
        failure = record.get("failure") if isinstance(record, Mapping) else None
        kind = failure.get("failure_kind") if isinstance(failure, Mapping) else None
    return kind if isinstance(kind, str) and kind else None


def _batch_status_row(result: Dict, agent_refs_by_key: Dict[Tuple[int, int], Dict]) -> Dict:
    """Keep status identities, failure classes and kinds without retaining rollout payloads."""
    status_row = {
        key: result[key]
        for key in (
            AGENT_REF_KEY_NAME,
            NG_ENVIRONMENT_SERVER_KEY,
            TASK_INDEX_KEY_NAME,
            ROLLOUT_INDEX_KEY_NAME,
            NG_FAILURE_CLASS_KEY,
            NG_OMITTED_ROLLOUT_KEY,
            NG_DISPATCH_DRAINED_KEY,
        )
        if key in result
    }
    if AGENT_REF_KEY_NAME not in status_row:
        key = (result.get(TASK_INDEX_KEY_NAME), result.get(ROLLOUT_INDEX_KEY_NAME))
        if key in agent_refs_by_key:
            status_row[AGENT_REF_KEY_NAME] = agent_refs_by_key[key]
    if result.get(NG_FAILURE_CLASS_KEY) is not None:
        kind = _status_failure_kind(result)
        if kind is not None:
            status_row[STATUS_FAILURE_KIND_KEY] = kind
        if result.get(NG_FAILURE_COUNTS_AS_ZERO_KEY) is True or is_answered_agent_deadline(result):
            status_row[STATUS_MODEL_FINAL_KEY] = True
    return status_row


NG_POLICY_MODEL_SERVER_KEY = "ng_policy_model_server"


def _record_policy_model_server(result: dict[str, Any], global_config: Any, agent_name: str | None) -> None:
    """Name the agent's configured policy server on the record (landed or failed), so offline timing needs no
    live config and a capture joined later from the capture dir is still partitioned by role."""
    if not agent_name:
        return
    try:
        model_server = get_first_server_config_dict(global_config, agent_name).get("model_server")
    except (KeyError, IndexError, TypeError, AttributeError):
        return
    name = model_server.get("name") if hasattr(model_server, "get") else None
    if isinstance(name, str) and name:
        result[NG_POLICY_MODEL_SERVER_KEY] = name


get_max_rollout_attempts = _get_max_rollout_attempts  # Public compatibility alias


def _names_its_task(row: dict[str, Any]) -> bool:
    if isinstance(row.get("trajectory_identity"), dict):
        return True
    return TASK_INDEX_KEY_NAME in row or any(row.get(key) is not None for key in TASK_ID_FIELDS)


async def enrich_run_result(
    row: dict[str, Any],
    result: dict[str, Any],
    *,
    capture_dirs: list[Path],
    observability_enabled: bool,
    include_payloads: bool = True,
    model_call_payloads: ModelCallPayloads = "inline",
    rollout_latency_ms: Optional[float] = None,
    delete_capture: bool = False,
    trajectory_schema_version: Literal["1.0", "2.0"] = "1.0",
) -> dict[str, Any]:
    """Attach a finished rollout's collected evidence to its ``/run`` result, in place.

    These are the per-rollout steps ``ng_collect_rollouts`` runs, shared so a framework that dispatches through
    ``run_examples`` records the same thing: wait for the model server's in-flight capture writes for this rollout,
    merge its captured model calls (``ng_model_call_capture``) and join the agent's observations to them, project the
    standardized ``ng_trajectory``, and assemble ``ng_perf`` when observability is enabled.

    The row's rollout identity is copied onto the result where the result lacks it, because the capture key is read
    from the record. Harness output and reward are never modified. A row that names no task (no task id field,
    task index or trajectory identity) gets no ``ng_trajectory`` rather than a guessed task id.
    ``model_call_payloads`` says where the record keeps each call's request: ``inline`` copies it, ``reference``
    names its capture line (``payload_ref``), ``none`` keeps call metadata and that ``payload_ref`` but no request or
    response. ``include_payloads=False`` keeps call metadata only.
    ``delete_capture`` removes the rollout's capture file once it has been merged, so it requires inline payloads.
    A record an earlier ``reference`` enrichment left referencing its requests gets them copied in; while one stays
    only referenced, its capture is kept. The deletion starts in a worker thread as this returns and is not awaited,
    so a cancel cannot drop a result whose capture is already gone.
    """
    snapshot = await _enrich_run_result(
        row,
        result,
        capture_dirs=capture_dirs,
        observability_enabled=observability_enabled,
        include_payloads=include_payloads,
        model_call_payloads=model_call_payloads,
        rollout_latency_ms=rollout_latency_ms,
        delete_capture=delete_capture,
        trajectory_schema_version=trajectory_schema_version,
    )
    _start_capture_deletion(snapshot)
    return result


def _start_capture_deletion(snapshot: Optional[CaptureSnapshot]) -> None:
    """Delete a merged capture in a worker thread, without waiting for it."""
    if snapshot is not None:
        asyncio.get_running_loop().run_in_executor(None, clear_model_call_capture_after_snapshot, snapshot)


async def _enrich_run_result(
    row: dict[str, Any],
    result: dict[str, Any],
    *,
    capture_dirs: list[Path],
    observability_enabled: bool,
    include_payloads: bool = True,
    model_call_payloads: ModelCallPayloads = "inline",
    rollout_latency_ms: Optional[float] = None,
    delete_capture: bool = False,
    trajectory_schema_version: Literal["1.0", "2.0"] = "1.0",
) -> Optional[CaptureSnapshot]:
    """``enrich_run_result`` without the deletion: the snapshot of the capture to delete once the result is safe."""
    if not isinstance(result, dict):
        return None
    if delete_capture and (not include_payloads or model_call_payloads != "inline"):
        raise ValueError("delete_capture would drop the model-call bodies the record leaves in the capture store")
    for key in (ROLLOUT_ID_KEY_NAME, TASK_INDEX_KEY_NAME, ROLLOUT_INDEX_KEY_NAME, ATTEMPT_INDEX_KEY_NAME):
        if key in row and key not in result:
            result[key] = row[key]

    # A try that left no result (interrupted, or never started) joins captured calls only when it returned agent or
    # verifier evidence, a trajectory, or the failure events of a reported failure: those are saved for recovery, so
    # the calls behind them are kept as well.
    no_persist = bool(result.get(NG_NO_PERSIST_KEY))
    # The capture file may go only once its bodies are safely on the record: writes drained, readback complete,
    # nothing unreadable, and the bodies kept (not redacted).
    safe_to_delete = False
    snapshot = None
    redacted = _has_observation_gap(result, "multimodal_history_redacted")
    # What the record keeps of each call's payloads: none when they are redacted or not wanted.
    kept: ModelCallPayloads = model_call_payloads if include_payloads and not redacted else "none"
    # `none` asked for by name still names each call's capture line (`payload_ref`), so the health check can read a
    # conversation's opening from the capture; payloads left out for redaction or `include_payloads=False` do not.
    names_lines = kept == "none" and model_call_payloads == "none" and include_payloads and not redacted
    if capture_dirs and (
        not no_persist
        or NG_AGENT_OBSERVATIONS_KEY in result
        or NG_VERIFIER_INVOCATIONS_KEY in result
        or NG_TRAJECTORY_KEY in result
        or FailureReportRow.EVENTS in result
    ):
        # A cancelled call's capture write runs detached, so drain the claims this
        # rollout still holds before snapshotting; otherwise a late row is lost.
        rollout_id_for_capture = maybe_rollout_id_from_run_body(result)
        quiesced = False
        if rollout_id_for_capture is not None:
            quiesced = await await_model_call_capture_quiescence(rollout_id_for_capture, capture_dirs)
            if delete_capture:
                # Before the merge reads: every row the deletion could remove is then one the merge read.
                snapshot = await asyncio.to_thread(snapshot_model_call_capture, rollout_id_for_capture, capture_dirs)
        # Available unredacted responses verify exact tool requests before output omission, so a v2 record reads
        # them even when it keeps no payloads. Only `inline` reads request histories.
        read: ModelCallPayloads = (
            "reference" if kept == "none" and trajectory_schema_version == "2.0" and not redacted else kept
        )
        # Off the event loop: the merge reads the capture and waits on the claims file's lock.
        await asyncio.to_thread(merge_model_call_capture_into_record, result, capture_dirs, model_call_payloads=read)
        capture = result.get("ng_model_call_capture")
        safe_to_delete = quiesced and kept == "inline" and isinstance(capture, dict) and not capture.get("gaps")

    if _names_its_task(row) and (
        "ng_model_call_capture" in result
        or NG_AGENT_OBSERVATIONS_KEY in result
        or NG_TRAJECTORY_KEY in result
        or NG_VERIFIER_INVOCATIONS_KEY in result
    ):
        _attach_trajectory_record(
            row, result, schema_version=trajectory_schema_version, include_payloads=kept != "none"
        )
        trajectory = result.get(NG_TRAJECTORY_KEY)
        if isinstance(trajectory, dict):
            if kept == "none":
                for call in trajectory.get("model_calls", []):
                    call["request"] = None
                    call["response"] = None
                    if not names_lines:
                        call.pop("payload_ref", None)
                for turn in trajectory.get("turns", []):
                    turn.pop("payload_ref", None)
                if trajectory_schema_version == "2.0":
                    gaps = trajectory.setdefault("gaps", [])
                    for tool in trajectory.get("tool_calls", []):
                        gap = {
                            "code": "tool_request_payload_unavailable",
                            "invocation_id": tool["invocation_id"],
                            "agent_instance": tool.get("agent_instance"),
                            "span_id": tool["span_id"],
                            "detail": None,
                        }
                        if tool.get("model_call_id") is not None and gap not in gaps:
                            gaps.append(gap)

    trajectory = result.get(NG_TRAJECTORY_KEY)
    if kept == "inline" and isinstance(trajectory, dict) and _inline_referenced_payloads(trajectory):
        # A request an earlier enrichment only referenced is not on the record yet: its capture stays.
        safe_to_delete = False

    # Omission applies even when malformed capture prevents trajectory projection.
    if kept == "none":
        capture = result.get("ng_model_call_capture")
        calls = capture.get("calls") if isinstance(capture, dict) else None
        dropped = ("request", "response", "request_raw", "response_raw") + (() if names_lines else ("payload_ref",))
        for call in calls if isinstance(calls, list) else []:
            if isinstance(call, dict):
                for key in dropped:
                    call.pop(key, None)

    # Assembles ng_perf from ng_trajectory when observability is enabled.
    _attach_ng_perf(result, observability_enabled=observability_enabled, rollout_latency_ms=rollout_latency_ms)

    return snapshot if delete_capture and safe_to_delete else None


def _inline_referenced_payloads(trajectory: dict[str, Any]) -> bool:
    """Copy in what an earlier ``model_call_payloads: reference`` enrichment left only referenced; True if any remains.

    Re-enriching such a record inline copies each captured call's request, but keeps the record's turns and the
    calls' ``payload_ref``. A reference whose call now carries its request is dropped, and a turn naming the same
    capture line takes its question from that request.
    """

    def line(ref: dict[str, Any]) -> tuple[Any, ...]:
        return ref.get("capture_file"), ref.get("call_index"), ref.get("model_call_id")

    copied: dict[tuple[Any, ...], Any] = {}
    remaining = False
    for call in trajectory.get("model_calls") or []:
        ref = call.get("payload_ref") if isinstance(call, dict) else None
        if not isinstance(ref, dict):
            continue
        if call.get("request") is None:
            remaining = True
            continue
        copied[line(ref)] = call["request"]
        del call["payload_ref"]
    for turn in trajectory.get("turns") or []:
        ref = turn.get("payload_ref") if isinstance(turn, dict) else None
        if not isinstance(ref, dict):
            continue
        if line(ref) not in copied:
            remaining = True
            continue
        if turn.get("question") is None:
            turn["question"] = _turn_content(copied[line(ref)], None)[0]
        del turn["payload_ref"]
    return remaining


_ENRICHMENT_KEYS = ("ng_model_call_capture", NG_TRAJECTORY_KEY, NG_PERF_KEY)


def _returned_observation_envelopes(result: Any) -> list[tuple[dict[str, Any], str, str]]:
    """Known evidence locations, preserving a returned episode's outer shape."""
    if not isinstance(result, dict):
        return []
    envelopes = [(result, NG_TRAJECTORY_KEY, NG_AGENT_OBSERVATIONS_KEY)]
    if _is_episode_response(result):
        if isinstance(result.get("result"), dict):
            envelopes.append((result["result"], NG_TRAJECTORY_KEY, NG_AGENT_OBSERVATIONS_KEY))
        if isinstance(result.get("failure"), dict):
            envelopes.append((result["failure"], "trajectory", "agent_observations"))
    return envelopes


async def _reference_rollout_row_media(
    record: dict[str, Any], capture_dirs: Sequence[Path], rollouts_fpath: Path | None
) -> None:
    """Store a finished record's large data URLs once and reference them (``row_media: reference``), in place.

    Runs off the event loop: it hashes every image and writes the new ones durably. A failure is logged and leaves
    the record's media inline, so the row is still written whole.
    """
    try:
        await asyncio.to_thread(reference_rollout_row_media, record, capture_dirs, rollouts_fpath)
    except Exception:
        logger.warning(
            "Could not reference the media of rollout %s; its row keeps them inline.",
            record.get(ROLLOUT_ID_KEY_NAME),
            exc_info=True,
        )


async def _enrich_returned_result(
    row: dict[str, Any], result: dict[str, Any], rollout_latency_ms: Optional[float], **options: Any
) -> dict[str, Any]:
    """``enrich_run_result`` for a result ``run_examples`` returns, keeping its public shape.

    An Environment Server reply to a materialized task is a ``BaseEpisodeResponse`` whose evidence is nested; it is
    enriched through the record the collector stores, and the enrichment keys are added to the reply's top level.
    Returns the enriched record.
    """
    if _materialized_taskset(row) is not None and _is_episode_response(result):
        record = _episode_record(copy.deepcopy(result))
        await enrich_run_result(row, record, rollout_latency_ms=rollout_latency_ms, **options)
        _reflect_enrichment(result, record)
        return record
    await enrich_run_result(row, result, rollout_latency_ms=rollout_latency_ms, **options)
    return result


def _stamp_collector_fields(completed: "_CompletedRollout", result: dict[str, Any]) -> None:
    """Stamp the row's identity and routing fields onto the record collection stores, as every reader expects."""
    row = completed.row
    if completed.elapsed_s is not None:
        # Read by the timeouts section of the run health summary. Not `elapsed_seconds`,
        # which resume reads to order dispatch.
        result[ELAPSED_S_KEY] = completed.elapsed_s

    result[TASK_INDEX_KEY_NAME] = row[TASK_INDEX_KEY_NAME]
    result[ROLLOUT_INDEX_KEY_NAME] = row[ROLLOUT_INDEX_KEY_NAME]
    for key in (AGENT_REF_KEY_NAME, TASK_SOURCE_KEY_NAME, SKILLS_REF_KEY_NAME, ATTEMPT_INDEX_KEY_NAME):
        if key in row:
            result[key] = row[key]
    if ROLLOUT_ID_KEY_NAME in row:
        # Capture readback recomputes the id from the finished record.
        # Preserve an explicit id on the result just like the indices.
        result[ROLLOUT_ID_KEY_NAME] = row[ROLLOUT_ID_KEY_NAME]
    # Every record names the Environment Server that ran it and that server's type,
    # so readers group by server instead of agent_ref and know which result type they hold.
    if completed.environment_server is not None:
        result[NG_ENVIRONMENT_SERVER_KEY] = completed.environment_server
    elif NG_ENVIRONMENT_SERVER_KEY in row:
        result[NG_ENVIRONMENT_SERVER_KEY] = row[NG_ENVIRONMENT_SERVER_KEY]
    if completed.environment_server_type is not None:
        result[NG_RESULT_TYPE_KEY] = completed.environment_server_type
    # Every record of a dataset that declares a taskset names it: an episode request in task_id, a flat row in the
    # stamp collation wrote.
    taskset = _materialized_taskset(row) or row.get(TASKSET_STAMP_KEY_NAME)
    if taskset is not None:
        result[TASKSET_STAMP_KEY_NAME] = taskset


@dataclass
class _CollectedOutcome:
    """A finished dispatch as collection stores it, with the facts the collector's loop still reads."""

    record: Dict[str, Any]
    structured_failure: bool
    diagnostics: Dict[str, Any]
    metric_result: Dict[str, Any]
    verification_response: Optional[Dict[str, Any]]


def _collected_outcome(
    completed: "_CompletedRollout", result: Dict[str, Any] | RolloutFailureRecord
) -> _CollectedOutcome:
    """Build the record ``ng_collect_rollouts`` stores for a finished dispatch, success or failure.

    ``result`` is ``completed.result`` after the caller's episode translation and legacy sanitizing. A failure, typed
    or marked, becomes the failures-sidecar row: the typed record's compatibility fields beside the producer's
    diagnostics and the judge reply it kept, then the identity and routing stamps and the causal failure report.
    ``_RunRecordWriter`` builds its rows here as well, so an RL shard reads like an eval run.
    """
    row = completed.row
    verification_response = completed.verification_response
    diagnostics = completed.diagnostics or _failure_diagnostics(result)
    metric_result = diagnostics
    if isinstance(result, RolloutFailureRecord) and metric_result.get(NG_FAILURE_CLASS_KEY) is None:
        # Custom typed dispatchers may provide diagnostics without
        # legacy routing labels; use the typed failure for those.
        metric_result = {
            NG_FAILURE_CLASS_KEY: result.sidecar_failure_class,
            "_ng_failure_kind": result.failure.failure_kind,
            "_ng_failure_type": result.exception_type,
        }
    if verification_response is None:
        verification_response = _judge_failure_response(result)
    # HTTP results were validated at the request boundary. Custom
    # drivers returning _CompletedRollout own their completed schema.
    if isinstance(result, dict):
        if "failure" in result and "episode_id" in result:
            result = _normalize_rollout_outcome(row, result)
        elif result.get(NG_FAILURE_CLASS_KEY) is not None:
            result = _failure_outcome(row, result, "agent")
    structured_failure = isinstance(result, RolloutFailureRecord)
    if structured_failure:
        compatibility = _failure_compatibility_row(result, verification_response)
        # The canonical alias must agree with the typed record. Keep a distinct
        # producer class as collector-owned evidence for existing score selectors.
        legacy_class = diagnostics.get(NG_FAILURE_CLASS_KEY)
        if isinstance(legacy_class, str) and legacy_class != result.sidecar_failure_class:
            compatibility[NG_FAILURE_LEGACY_CLASS_KEY] = legacy_class
        if verification_response is not None and matches_failure_class(compatibility, JUDGE_FAILURE_KINDS):
            compatibility["response"] = verification_response
        # Keep producer evidence without making it the canonical failure reason.
        if diagnostics.get("error"):
            compatibility.pop("error")
        result = diagnostics | compatibility
    if _materialized_taskset(row) is not None and isinstance(result, dict):
        # Result or failure, the record names the inputs it ran (task and dataset digests).
        for key, value in _task_data_provenance(row).items():
            result.setdefault(key, value)
    _stamp_collector_fields(completed, result)
    if completed.failure_report is not None:
        result = FailureReportRow.merged_into(result, completed.failure_report)
    return _CollectedOutcome(result, structured_failure, diagnostics, metric_result, verification_response)


_SHARD_IDENTITY_KEYS = (
    ROLLOUT_ID_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    ATTEMPT_INDEX_KEY_NAME,
    AGENT_REF_KEY_NAME,
)


def _shard_record(
    completed: "_CompletedRollout", *, run_id: str, global_config: Any, agent_name: str | None
) -> Dict[str, Any]:
    """The record ``ng_collect_rollouts`` would store for ``completed``, for a ``run_examples`` call recording a shard.

    A try that left no result (interrupted, or never started) is a marker, not an outcome: it keeps its identity and
    the writer turns it into an omitted-rollout row. Anything else goes through ``_collected_outcome``, so a failed
    ``/run`` is saved as the typed failure row collection saves, never as the marker the dispatcher returned. Every
    record names the shard's run, as collection stamps its own, so the Store checks it against the shard's manifest.
    """
    row, result = completed.row, completed.result
    if isinstance(result, dict) and result.get(NG_NO_PERSIST_KEY):
        record = dict(result)
        for key in _SHARD_IDENTITY_KEYS:
            if key in row:
                record.setdefault(key, row[key])
        record[RUN_ID_KEY] = run_id
        return record
    if _materialized_taskset(row) is not None and _is_episode_response(result):
        result = _native_episode_record(row, result)
    elif isinstance(result, dict) and _materialized_taskset(row) is None:
        _sanitize_legacy_result(result)
    if RUN_ID_KEY not in row:
        completed = replace(completed, row={**row, RUN_ID_KEY: run_id})
    record = _collected_outcome(completed, result).record
    record[RUN_ID_KEY] = run_id
    _record_policy_model_server(record, global_config, agent_name)
    return record


def _reflect_enrichment(result: Any, record: Dict[str, Any]) -> None:
    """Add a stored record's enrichment and identity keys to the reply ``run_examples`` returns in its own shape."""
    if record is result or not isinstance(result, dict):
        return
    # Enrichment already made one projection decision over the collected evidence.
    # Reflect that decision into existing nested producer slots instead of running
    # ID restoration again without the collector's complete join/collision evidence.
    for container, trajectory_key, bundle_key in _returned_observation_envelopes(result):
        for target, source in ((trajectory_key, NG_TRAJECTORY_KEY), (bundle_key, NG_AGENT_OBSERVATIONS_KEY)):
            if container.get(target) is not None and source in record:
                container[target] = copy.deepcopy(record[source])
    for key in (*_ENRICHMENT_KEYS, *_SHARD_IDENTITY_KEYS):
        if key in record and key not in result:
            result[key] = record[key]


def _shard_rollout_id(row: Mapping[str, Any], run_id: str) -> str:
    """The rollout id a recorded shard dispatches ``row`` under: the row's own id, prefixed with the shard's run id.

    Model calls are captured under the capture key, which is this id with the attempt suffix, and capture files are
    kept by default. Without the prefix, two shards that dispatch the same task and rollout (a returned row fed back,
    or indices numbered again each step) share a key, and the later shard's records carry the earlier shard's calls.
    A row an earlier shard returned carries that shard's prefix, which is replaced rather than nested.
    """
    own = logical_rollout_id(dict(row))
    earlier = row.get(RUN_ID_KEY)
    if isinstance(earlier, str) and own.startswith(f"{earlier}."):
        own = own[len(earlier) + 1 :]
    return f"{run_id}.{own}"


_SHARD_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_RESERVED_SHARD_ENDINGS = ("_failures", "_materialized_inputs", "_attempts")


RecordSink = Callable[[Literal["rollout", "failure", "omitted"], Dict[str, Any]], None]
"""Receives each record a recorded shard writes, as ``(kind, record)``; see ``run_examples(record_sink=...)``."""


class _RunRecordWriter:
    """Writes finished rollouts into a run folder the way ``ng_collect_rollouts`` lays it out, one shard at a time.

    Private: ``run_examples(record_output_dir=..., record_shard=...)`` is the entry point, and it hands this writer
    the records the collector's own builder produced. A caller writing rows of its own would bypass that builder.

    A shard is ``<record_output_dir>/rollouts-<shard>.jsonl`` with its failures sidecar and, when the rows are
    given, its materialized inputs, a verified run manifest with every attempt reserved, and its saved progress
    (``rollouts-<shard>_batch_status.json``) beside it, so a folder of shards is what ``gym eval aggregate``, the run
    health check, the Store (including resume and recovery) and EvalRDL's reader already read. The manifest is the one
    ``gym eval run`` computes when it resumes the shard (``+input_jsonl_fpath=<dir>/rollouts-<shard>_materialized_inputs.jsonl
    +output_jsonl_fpath=<dir>/rollouts-<shard>.jsonl +resume_from_cache=true``), so that resume runs only what the shard
    still lacks. The caller picks the shard label (for example a training step
    and worker); Gym owns the file names. A result goes to the rollouts file, a failed one to the failures sidecar as
    the typed failure row collection writes, with its attempt cap, and an interrupted or never-started try to the
    sidecar as an omitted-rollout row only when ``record_omitted_rollouts`` is set. Opening a shard replaces what an
    earlier run wrote under the same label, so a replayed step does not duplicate rows. ``sink``, when given, receives
    each record after it is appended, as ``(kind, record)``: ``kind`` is ``"rollout"``, ``"failure"`` or ``"omitted"``,
    and ``record`` is the line just written, read back.

    With ``staging_dir`` (a node-local folder), the shard's files are written to a private folder under it instead
    and published into the run folder once, by :meth:`publish`: from :meth:`row_settled` once every expected row has
    settled, or from :meth:`close` when the caller stops early. Until then the run folder holds the label's earlier
    files, if any, ``gym eval status`` on the run folder does not see this shard's progress, and the sink receives
    nothing: it gets the shard's records when they are published, so a writer another writer replaced delivers none.
    A record that arrives after publishing (a row the caller awaits after an early close) is written in place, as
    without staging. Until publishing, each record costs no operation on the run folder's file system, which matters
    on a shared one (Lustre) with many writers. The one exception is ``row_media: reference`` without a capture dir:
    a row's new images are written beside the final rollouts file as it is staged, so its published rows name blobs
    that are already there, and the writes are spread over the run rather than all made at publishing.
    """

    def __init__(
        self,
        record_output_dir: Path | str,
        shard: str,
        *,
        record_omitted_rollouts: bool = False,
        rows: Optional[List[Dict[str, Any]]] = None,
        run_id: Optional[str] = None,
        status_rows: Optional[List[Dict[str, Any]]] = None,
        global_config: Any = None,
        sink: Optional[RecordSink] = None,
        staging_dir: Optional[Path | str] = None,
    ) -> None:
        if not _SHARD_LABEL.fullmatch(shard):
            raise ValueError(f"shard label {shard!r} must be letters, digits, '_', '.' or '-', starting alnum")
        if shard.endswith(_RESERVED_SHARD_ENDINGS):
            # `rollouts-x_failures.jsonl` is shard `x`'s failures sidecar, and readers skip all three endings.
            raise ValueError(f"shard label {shard!r} must not end with {' or '.join(_RESERVED_SHARD_ENDINGS)}")
        self.rollouts_fpath = Path(record_output_dir) / f"rollouts-{shard}.jsonl"
        self.failures_fpath = failures_path_for(self.rollouts_fpath)
        self.materialized_fpath = materialized_path_for(self.rollouts_fpath)
        self.manifest_fpath = manifest_path_for(self.rollouts_fpath)
        self.status_fpath = batch_status_path_for(self.rollouts_fpath)
        self.record_omitted_rollouts = record_omitted_rollouts
        self.sink = sink
        # The run this shard's typed failure records belong to, named by the shard's run manifest. The rows and
        # records stay untagged, as in an eval run written before run manifests, which the Store imports as well.
        self.run_id = run_id or uuid4().hex
        self.rollouts_fpath.parent.mkdir(parents=True, exist_ok=True)
        self._lock_fpath = self.rollouts_fpath.with_name(f".{self.rollouts_fpath.name}.lock")
        # The *_fpath attributes name the shard's files in the run folder, which its manifest records; _at() names
        # where this writer writes each of them, its own staging folder when it has one.
        self._staging: Optional[Path] = None
        if staging_dir is not None:
            Path(staging_dir).mkdir(parents=True, exist_ok=True)
            self._staging = Path(tempfile.mkdtemp(dir=staging_dir, prefix=f"rollouts-{shard}."))
        # The kinds of the staged records not yet handed to the sink, in write order, and the rows settled so far.
        self._undelivered: List[str] = []
        self._settled = 0
        # Merged captures of staged records, deleted once the shard is published.
        self._captures_to_delete: List[CaptureSnapshot] = []
        with self._locked() as lock:
            if self._staging is None:
                self.failures_fpath.unlink(missing_ok=True)
                self.materialized_fpath.unlink(missing_ok=True)
                self.manifest_fpath.unlink(missing_ok=True)
                config_identity_path_for(self.manifest_fpath).unlink(missing_ok=True)
                resume_drift_path_for(self.manifest_fpath).unlink(missing_ok=True)
                self.status_fpath.unlink(missing_ok=True)
            # The rollouts file exists from the start, even empty, so a shard whose every rollout failed is still
            # found by readers that discover shards by it. A new file (not a truncation) gives this writer its own
            # inode, which write() checks to notice a later writer of the same shard.
            rollouts = self._at(self.rollouts_fpath)
            fd, partial = tempfile.mkstemp(dir=rollouts.parent, prefix=f".{rollouts.name}.")
            os.close(fd)
            Path(partial).replace(rollouts)
            self._generation = rollouts.stat().st_ino
            # The lock file names the writer that opened the shard last. An inode number can come back to a later
            # reopening of the same label, so every append checks this token under the lock, not the inode alone.
            self._writer_token = secrets.token_hex(16)
            lock.seek(0)
            lock.truncate()
            lock.write(self._writer_token)
            lock.flush()
            # As in a collection run, the failures sidecar exists from the start, the rows this call dispatches are
            # the shard's materialized inputs, and the run manifest names the run the typed failure records belong
            # to: what the Store and the health check expect to find.
            self._at(self.failures_fpath).touch()
            if rows is not None:
                with self._at(self.materialized_fpath).open("wb") as file:
                    for row in rows:
                        file.write(orjson.dumps(row) + b"\n")
                # A verified run manifest with every row's attempt reserved before the first request, as collection
                # writes its own: resume and recovery accept the shard, and the Store checks each record's identity
                # against it. ``rows`` are the copies as dispatched (run id, rollout id and attempt index stamped).
                self.manifest = self._resumable_manifest(rows, global_config)
                self.manifest.write(self._at(self.manifest_fpath))
            # The shard's own saved progress, `rollouts-<shard>_batch_status.json`, read by `gym eval status` and
            # marked by aggregation like any run's. It counts the records this writer writes, which are what the
            # Store reads back, and is best-effort: an error disables it with its reason.
            self._status: Optional[RunStatusTracker] = None
            self._status_agent_refs: Dict[Tuple[int, int], Dict] = {}
            self._status_completed: List[Dict] = []
            self._status_failures: List[Dict] = []
            # Status writes are throttled as collection's are; the write after the last expected record, and
            # flush_status() when the caller stops early, are forced so the file ends current.
            self._status_expected = len(rows) if rows is not None else None
            self._status_written = 0
            if status_rows is not None:
                try:
                    self._status_agent_refs = {
                        (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]): row[AGENT_REF_KEY_NAME]
                        for row in status_rows
                    }
                    self._status = RunStatusTracker(self._at(self.status_fpath), status_rows)
                    self._status.write_status([], [], force=True)
                except Exception as error:
                    disable_run_status(self._at(self.status_fpath), error)
                    self._status = None
        if self._status_expected == 0:
            self.publish()

    def _at(self, fpath: Path) -> Path:
        """Where this writer writes the shard file ``fpath`` names in the run folder."""
        return fpath if self._staging is None else self._staging / fpath.name

    def _resumable_manifest(self, rows: List[Dict[str, Any]], global_config: Any) -> RunManifest:
        """The manifest ``gym eval run`` computes when it resumes this shard, with every row's attempt reserved.

        That resume names the shard's materialized inputs as its input and the shard as its output, and leaves the
        other collection settings at their defaults: the same source file, the same rows and, with the same servers,
        the same configuration. Collection numbers each task's rollouts 0, 1, ... in input order, so rows numbered
        otherwise are recorded too, and that resume refuses them as other materialized inputs. A configuration this call
        cannot take an identity from still records the shard, whose manifest then verifies its own inputs only, so a
        resume refuses it and says why.
        """
        reserved = {
            "run_id": self.run_id,
            "next_attempt": {logical_rollout_id(row): row.get(ATTEMPT_INDEX_KEY_NAME, 0) + 1 for row in rows},
        }
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self.materialized_fpath), output_jsonl_fpath=str(self.rollouts_fpath)
        ).model_dump()
        try:
            manifest = RunManifest.create(self._at(self.materialized_fpath), rows, config, global_config or {})
        except (ConfigError, OmegaConfBaseException) as error:
            warnings.warn(
                f"Shard {self.rollouts_fpath.name} is recorded, but gym eval run will not resume it: its configuration "
                f"has no identity to compare against. {error}",
                stacklevel=3,
            )
            manifest = RunManifest(
                max_rollout_attempts=get_max_rollout_attempts(),
                run_id=self.run_id,
                source_digest=_digest(rows),
                materialized_digest=_digest(rows),
                config_digest="unrecorded",
            )
        return manifest.model_copy(update=reserved)

    @contextmanager
    def _locked(self) -> Iterator[Any]:
        """Hold the shard's lock across processes, so opening and each write never interleave with another's.

        The lock file is never unlinked or replaced, so every writer of a label locks the same object; it also holds
        the token of the writer that opened the shard last.
        """
        with self._lock_fpath.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield lock
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def write(self, result: Mapping[str, Any]) -> Optional[Path]:
        """Append one finished rollout's record; returns the file written, or None for an omitted row not kept.

        Raises:
            RuntimeError: Another writer opened the same shard since this one did.
        """
        self._status_written += 1
        if result.get(NG_NO_PERSIST_KEY):
            if not self.record_omitted_rollouts:
                # Nothing is saved for it, but when it is the last expected row the status still ends current.
                if self._status_expected is not None and self._status_written >= self._status_expected:
                    self.flush_status()
                return None
            omitted = _without_inline_media(omitted_rollout_record(result))
            kind, fpath, line = "omitted", self.failures_fpath, orjson.dumps(omitted)
        elif result.get(NG_FAILURE_CLASS_KEY) is not None:
            # The cap this attempt ran under travels with it, as collection stamps it from the run manifest.
            kind, fpath = "failure", self.failures_fpath
            line = orjson.dumps(
                _without_inline_media(
                    result
                    if NG_FAILURE_MAX_ATTEMPTS_KEY in result
                    else {**result, NG_FAILURE_MAX_ATTEMPTS_KEY: get_max_rollout_attempts()}
                )
            )
        else:
            kind, fpath, line = "rollout", self.rollouts_fpath, orjson.dumps(result)
        staged = self._staging is not None
        # A staging folder is this writer's alone; a later writer of the same shard is noticed when it publishes.
        with nullcontext() if staged else self._locked() as lock:
            if lock is not None:
                lock.seek(0)
                if lock.read() != self._writer_token:
                    raise RuntimeError(f"{self.rollouts_fpath} was replaced by another writer for the same shard")
                try:
                    current = self.rollouts_fpath.stat().st_ino
                except FileNotFoundError:
                    current = None
                if current != self._generation:
                    raise RuntimeError(f"{self.rollouts_fpath} was replaced by another writer for the same shard")
            with self._at(fpath).open("ab") as f:
                f.write(line + b"\n")
            # The status follows under the same lock, so a writer superseded meanwhile cannot overwrite the newer
            # writer's counts. It reads the line back, as the sink does, so both see exactly what the shard holds.
            if self._status is not None and self._status.enabled:
                status_row = _batch_status_row(orjson.loads(line), self._status_agent_refs)
                (self._status_completed if fpath == self.rollouts_fpath else self._status_failures).append(status_row)
                last = self._status_expected is not None and self._status_written >= self._status_expected
                self._status.write_status(self._status_completed, self._status_failures, force=last)
        if staged:
            # A staged record reaches the sink when the shard is published, so a superseded writer delivers none.
            self._undelivered.append(kind)
        elif self.sink is not None:
            # A copy of its own: the status keeps its rows until a throttled write, and a sink that edits its record
            # (renaming a field for its table) must not change them.
            self.sink(kind, orjson.loads(line))
        return fpath

    @property
    def staged(self) -> bool:
        """Whether records still go to the staging folder, so they reach the run folder only when it is published."""
        return self._staging is not None

    def delete_capture_on_publish(self, snapshot: CaptureSnapshot) -> None:
        """Delete a staged record's merged capture once the shard is published; never if it is not."""
        self._captures_to_delete.append(snapshot)

    def row_settled(self) -> None:
        """Count one of the shard's rows as settled, whether it wrote a record or raised; end the shard after the last.

        A row whose `/run` raised writes nothing, so the shard ends on settled rows, not on written ones.

        Raises:
            What :meth:`close` raises, once, from the last expected row.
        """
        self._settled += 1
        if self._status_expected is not None and self._settled == self._status_expected:
            self.close()

    def close(self) -> None:
        """End the shard: write its status as it stands, then publish a staged shard.

        Raises what :meth:`publish` raises.
        """
        self.flush_status()
        self.publish()

    def publish(self) -> None:
        """Copy a staged shard into the run folder in place of what an earlier writer of the label left there.

        The label's earlier rollouts and status files go first. Each file is copied under a temporary name and renamed
        into place, the rollouts file and then the status file last, since readers find a shard by one or the other: a
        reader finds this shard whole or not at all. Then the sink receives the shard's records, in the order they
        were written, and the writer writes any later record in place. Without a staging folder, or once published,
        there is nothing to do.

        Raises:
            RuntimeError: Another writer opened the same shard since this one did. The run folder is left to it, and
                the sink receives nothing.
            OSError: A copy failed. What this call copied is removed again, so the label has no shard, and the sink
                receives nothing.
            Exception: The first error the sink raised, after every record was delivered.

        A copy error or a superseded writer keeps the staged files where they are, named in the error.
        """
        if self._staging is None:
            return
        staging = self._staging
        if self._status is not None and self._status.enabled:
            self._status.write_status(self._status_completed, self._status_failures, force=True)
        targets = [
            self.failures_fpath,
            self.materialized_fpath,
            self.manifest_fpath,
            config_identity_path_for(self.manifest_fpath),
            self.rollouts_fpath,
            self.status_fpath,
        ]
        with self._locked() as lock:
            lock.seek(0)
            if lock.read() != self._writer_token:
                raise RuntimeError(
                    f"{self.rollouts_fpath} was replaced by another writer for the same shard; this writer's files "
                    f"stay in {staging}"
                )
            placed: List[Path] = []
            try:
                self.status_fpath.unlink(missing_ok=True)
                self.rollouts_fpath.unlink(missing_ok=True)
                resume_drift_path_for(self.manifest_fpath).unlink(missing_ok=True)
                for target in targets:
                    source = staging / target.name
                    if not source.exists():
                        target.unlink(missing_ok=True)
                        continue
                    fd, partial = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
                    os.close(fd)
                    try:
                        shutil.copyfile(source, partial)
                        shutil.copymode(source, partial)
                        Path(partial).replace(target)
                    except BaseException:
                        Path(partial).unlink(missing_ok=True)
                        raise
                    placed.append(target)
            except OSError as error:
                for target in placed:
                    target.unlink(missing_ok=True)
                raise OSError(
                    f"publishing {self.rollouts_fpath.name} failed ({error}); its files stay in {staging}"
                ) from error
            self._generation = self.rollouts_fpath.stat().st_ino
        self._staging = None
        if self._status is not None:
            self._status.status_fpath = self.status_fpath
        captures, self._captures_to_delete = self._captures_to_delete, []
        for snapshot in captures:
            _start_capture_deletion(snapshot)
        try:
            self._deliver(staging)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def _deliver(self, staging: Path) -> None:
        """Hand the sink every staged record in write order; raise its first error once all are delivered."""
        undelivered, self._undelivered = self._undelivered, []
        if self.sink is None:
            return
        first_error: Optional[Exception] = None
        with (
            (staging / self.rollouts_fpath.name).open("rb") as rollouts,
            (staging / self.failures_fpath.name).open("rb") as failures,
        ):
            for kind in undelivered:
                line = (rollouts if kind == "rollout" else failures).readline()
                try:
                    self.sink(kind, orjson.loads(line))
                except Exception as error:
                    first_error = first_error or error
        if first_error is not None:
            raise first_error

    def flush_status(self) -> None:
        """Write the shard's status as it stands, for a caller that stops consuming before every row is in."""
        if self._status is None or not self._status.enabled:
            return
        if self._staging is not None:
            self._status.write_status(self._status_completed, self._status_failures, force=True)
            return
        with self._locked() as lock:
            lock.seek(0)
            if lock.read() != self._writer_token:
                return  # another writer owns the shard now; its status stands
            self._status.write_status(self._status_completed, self._status_failures, force=True)


def _normalize_health_check_ignored_checks(value) -> List[str]:
    from nemo_gym.rollouts.rollout_health import normalize_ignored_checks

    return list(normalize_ignored_checks(value))


class SharedRolloutCollectionConfig(
    RemovedRolloutOptionsMixin,
    UploadRolloutsConfigMixin,
    RunHealthConfig,
    LoopingAssessmentConfig,
    BaseNeMoGymCLIConfig,
):
    output_jsonl_fpath: str = Field(description="The output data jsonl file path.")
    batch_manifest_fpath: Optional[str] = Field(
        default=None,
        description=(
            "Optional Eval Factory batch_manifest.json. Gym validates it against materialized inputs and writes "
            "batch_status.json alongside it."
        ),
    )
    require_complete: bool = Field(
        default=False, description="Fail on missing rollouts; enabled by default by eval submit."
    )
    allow_incomplete_aggregate: bool = Field(
        default=False,
        description=(
            "With require_complete, still write the aggregate of a run that is not complete and has no rollout left "
            "to retry, computed over the scored rows: the settled rollouts and any failures counted as zero. The run "
            "still ends incomplete and its denominator can be smaller than the expected rollouts, so reading the "
            "score is the user's explicit choice. A provider stop for credentials or quota writes no aggregate."
        ),
    )
    num_samples_in_parallel: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "Limit concurrent requests. Must be positive when set. "
            "If max_resident_rollout_tasks is set, active requests cannot exceed either limit."
        ),
    )
    max_resident_rollout_tasks: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Maximum number of rollout tasks resident in the driver at once. "
            "When unset, no driver-side task admission limit is applied."
        ),
    )
    retain_results_in_memory: bool = Field(
        default=True,
        description=(
            "Retain completed rollout rows and results in driver memory and return the full ordered result list. "
            "When false, each completed row is written once and dropped, and run_from_config returns an empty list; "
            "aggregation reads saved rows back one at a time, keeping only what /aggregate_metrics receives, so "
            "memory follows the largest in-flight rows rather than the run. `gym eval run` and `ng_collect_rollouts` "
            "discard the returned list, so long runs should set this to false. Rollout upload to an exporter, the "
            "end-of-run health check's reads of failed rows, and the aggregation repeated after a re-judgment settles "
            "a judge failure still load every row they read."
        ),
    )
    responses_create_params: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Overrides for responses_create_params, e.g. temperature or max_output_tokens. "
            "Metadata mappings merge by key with overrides winning; metadata=null clears row metadata. "
            "Other fields and individual metadata values are replaced."
        ),
    )
    disable_aggregation: bool = Field(
        default=False,
        description=(
            "Skip the post-rollout aggregate-metrics computation and file write. "
            "Used when sharding rollouts across multiple jobs that will be aggregated together "
            "afterward by `gym eval aggregate`."
        ),
    )
    disable_health_check: bool = Field(
        default=False,
        description=(
            "Skip post-aggregation rollout quality verification. The quality summary then records only that the "
            "check was disabled."
        ),
    )
    health_check_workers: Optional[int] = Field(
        default=None,
        ge=1,
        description="Number of rollout-health worker processes (defaults to min(cpus, 8)).",
    )
    health_check_ignored_checks: List[str] = Field(
        default_factory=list,
        description="Health-check IDs to exclude from execution and verdict derivation.",
    )

    @field_validator("health_check_ignored_checks", mode="before")
    @classmethod
    def _validate_health_check_ignored_checks(cls, value):
        return _normalize_health_check_ignored_checks(value)

    count_failure_classes_as_zero: List[str] = Field(
        default_factory=list,
        description=(
            "Failure classes from the failures sidecar to count in aggregate metrics, e.g. "
            "['agent_run_error'], so a failed rollout lands in the denominator. A row that carries "
            "no reward is scored zero for the metrics only; no artifact is changed. "
            "Matches the canonical class or the saved original legacy producer class."
        ),
    )

    count_missing_rollouts_as_zero: bool = Field(
        default=False,
        description=(
            "Count a materialized rollout that produced no row at all as a zero in aggregate "
            "metrics. Covers what the failure classes cannot: a rollout killed mid-flight leaves "
            "nothing in either file, so without this it leaves the denominator too and the score "
            "reads higher than the run earned. A row dispatch_budget_s never started leaves nothing "
            "either and is counted the same way: resume_from_cache still dispatches it, and the "
            "resumed run scores it. Scores the metrics only; no artifact is changed. With "
            "disable_aggregation this run scores nothing, so a run with no row still fails. "
            "Off by default. Needs the run's materialized inputs; a shard without them is warned "
            "about and skipped. A rollout whose latest attempt has a known failure is not counted here, "
            "whatever its class, so this does not override count_failure_classes_as_zero. The "
            "count is reported separately as coverage/imputed. Known limitation, shared with "
            "count_failure_classes_as_zero: the added row carries its task's dataset fields, but no "
            "response and no field its verifier would have computed, so a benchmark metric hook "
            "that needs those cannot score it, and a few score it as a measurement instead of "
            "skipping it."
        ),
    )

    environment_protocol_violation_stop_after: int = Field(
        default=3,
        ge=0,
        description=(
            "Stop the run when this many results from one environment server (all of them, if it serves fewer) "
            "have all been replies the collector cannot use (environment_protocol_violation). Such a reply is a "
            "producer bug that every later task repeats. Takes effect with route_failures_to_sidecar; with it "
            "off, the first invalid reply ends the run. 0 turns the stop off."
        ),
    )

    route_failures_to_sidecar: bool = Field(
        default=False,
        description=(
            "Record a failed agent /run as a failures-sidecar row and keep going, instead of ending "
            "the run. The failed rollouts are then absent from the rollouts jsonl and from the "
            "score, which is reported over fewer rollouts than were dispatched. Off, the first failed "
            "/run ends the run, after an omitted-rollout row records it (not scored, not an attempt)."
        ),
    )
    rollout_collection_driver: Optional[str] = Field(
        default=None,
        description=(
            "Optional dotted ``module.path:function`` to run rollout collection instead of the "
            "built-in helper. Lets a benchmark plug in a custom procedure (e.g. an adaptive, "
            "multi-pass run) while still producing the standard rollout + aggregate-metrics "
            "artifacts. The function is awaited with (rollout_collection_config, global_config_dict). "
            "When unset, the standard single-pass collection runs. A driver must honour "
            "``resume_from_cache`` itself; one that ignores it restarts from zero on an auto-resumed job."
        ),
    )
    environment_routing_mode: EnvironmentRoutingMode = Field(
        default="agent",
        description=(
            "How flat (non-materialized) rows are routed. `agent`: today's routing, each row through its "
            "agent's environment server. `legacy`: every flat row to `environment_server_name`. `taskset`: "
            "flat rows are rejected, so the run takes only materialized rows. Materialized rows (`task_id.taskset` plus "
            "`task_input`) always route by `environment_server_routes`, in every mode, so one batch may mix "
            "materialized and compatibility-routed tasksets."
        ),
    )
    environment_server_name: str | None = Field(
        default=None,
        description="Compatibility environment server used for every flat row when environment_routing_mode=legacy.",
    )
    environment_server_routes: dict[str, str] = Field(
        default_factory=dict,
        description="Environment server deployments keyed by materialized TaskId.taskset.",
    )

    @model_validator(mode="after")
    def validate_environment_routing(self) -> "SharedRolloutCollectionConfig":
        if self.environment_routing_mode == "legacy" and self.environment_server_name is None:
            raise ValueError("environment_server_name is required when environment_routing_mode=legacy")
        if self.environment_routing_mode == "taskset" and not self.environment_server_routes:
            raise ValueError("environment_server_routes are required when environment_routing_mode=taskset")
        return self

    def check_completion(
        self,
        *,
        expected: int,
        results: List[Dict[str, Any]],
        completed: int | None = None,
        intentionally_omitted: int = 0,
        retryable: bool,
        made_progress: bool,
        final_zero_rows: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        """Raise the strict run's rejection, if any; see :meth:`completion_rejection` for the arguments."""
        rejection = self.completion_rejection(
            expected=expected,
            results=results,
            completed=completed,
            intentionally_omitted=intentionally_omitted,
            retryable=retryable,
            made_progress=made_progress,
            final_zero_rows=final_zero_rows,
        )
        if rejection is not None:
            raise rejection

    def completion_rejection(
        self,
        *,
        expected: int,
        results: List[Dict[str, Any]],
        completed: int | None = None,
        intentionally_omitted: int = 0,
        retryable: bool,
        made_progress: bool,
        final_zero_rows: Sequence[Mapping[str, Any]] = (),
        unsettled_note: str = "",
    ) -> IncompleteEvaluationError | None:
        """The error that rejects unfinished work, or None; omissions alongside completed tasks are allowed.

        Collection decides this before it computes the aggregate, so a rejected run publishes no score.
        Drivers must supply whether any tasks can still be retried and whether
        this invocation saved outcomes that made progress (not just interruptions). Assuming either can cause endless
        automatic restarts when a driver has no work left or makes no progress.

        ``final_zero_rows`` are failure rows that settle their rollout as a scored zero (see
        ``_final_zero_failure_rows``): resume does not run them again, so they are completed samples. A caller that
        passes ``completed`` has already counted them. ``unsettled_note`` names masked results that are not settled
        (``unsettled_masked_note``) and is added to the message.
        """
        if not self.require_complete and not intentionally_omitted:
            return None
        if completed is None:
            completed = len(
                {
                    (r.get("stage_index"), r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME])
                    for r in results
                    if r.get(NG_FAILURE_CLASS_KEY) is None and not r.get(NG_NO_PERSIST_KEY)
                }
                | {
                    (r.get("stage_index"), r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME])
                    for r in final_zero_rows
                    if r.get(NG_FAILURE_COUNTS_AS_ZERO_KEY) is True
                }
            )
        if has_only_intentional_gaps(
            expected=expected, completed=completed, intentionally_omitted=intentionally_omitted
        ):
            logger.warning(
                "Evaluation accepted with intentional omissions: %s/%s samples completed, %s intentionally omitted. "
                "Omitted tasks have no measured score.",
                completed,
                expected,
                intentionally_omitted,
            )
            return None
        if not self.require_complete:
            return None
        if completed < expected:
            return IncompleteEvaluationError(
                f"EVAL FAILED: {completed}/{expected} samples completed. "
                f"Partial artifacts retained at {self.output_jsonl_fpath}."
                + (" No tasks are eligible for retry." if not retryable else "")
                + (f" {unsettled_note}" if unsettled_note else ""),
                retryable=retryable,
                made_progress=made_progress,
            )
        return None


def _credentials_rejected_stop(failures: Iterable[Mapping[str, Any]]) -> IncompleteEvaluationError | None:
    """The end of a run whose provider (sandbox, or the grading API) refused its credentials: no attempt succeeds
    until they are fixed."""
    rejected = sum(row.get("failure_kind") == PROVIDER_CREDENTIALS_REJECTED for row in failures)
    if not rejected:
        return None
    return IncompleteEvaluationError(
        f"EVAL STOPPED: the provider refused the credentials ({PROVIDER_CREDENTIALS_REJECTED}) on {rejected} "
        "rollout(s); another attempt cannot succeed until they are fixed. Fix the credentials, then continue "
        "with gym eval resubmit --recover.",
        retryable=False,
        failure_kind=PROVIDER_CREDENTIALS_REJECTED,
    )


def _sandbox_creates_unrecorded(row: Mapping[str, Any], reply_failure_id: str | None = None) -> bool:
    """Whether this result failed because its sandbox deployment takes no create requests up: an event of that kind on
    the explicit cause chain of the row's failure, or of the failure a failed `/run` reply selected. Other saved events
    are observations a later attempt may have recovered from, so they never count."""
    report = FailureReportRow.report(row)
    for failure_id in (report.failure_id, reply_failure_id):
        event = report.events.get(failure_id) if failure_id is not None else None
        while event is not None:
            if event.boundary == FailureBoundary.SANDBOX and event.failure_kind == PROVIDER_CREATE_UNRECORDED:
                return True
            event = report.events.get(event.cause_id) if event.cause_id is not None else None
    return False


def _sandbox_creates_unrecorded_stop() -> IncompleteEvaluationError:
    """The end of a run whose sandbox deployment takes no create requests up: every later task would fail to start."""
    return IncompleteEvaluationError(
        f"EVAL STOPPED: the sandbox deployment recorded no sandbox for its recent create requests "
        f"({PROVIDER_CREATE_UNRECORDED}), so every later task would fail to start too. Fix the deployment, then "
        "continue with gym eval resubmit --recover, which runs those tasks again.",
        retryable=False,
        failure_kind=PROVIDER_CREATE_UNRECORDED,
    )


def _holds_outcome(future: Future) -> bool:
    """Whether a rollout drained at a stop has an outcome to record. One that raised is logged and left out, so the run
    still ends with its typed stop."""
    if future.cancelled():
        return False
    if (error := future.exception()) is not None:
        logger.warning("A rollout drained at the run's stop raised; it has no result", exc_info=error)
        return False
    return True


def _protocol_violation_stop(server: str, answered: int) -> IncompleteEvaluationError:
    """The end of a run whose environment server has answered every request so far with a reply the collector cannot
    use: the producer is wrong, and no attempt can change that."""
    return IncompleteEvaluationError(
        f"EVAL STOPPED: the environment server {server} answered {answered} of {answered} requests with a reply "
        f"the collector cannot use ({ENVIRONMENT_PROTOCOL_VIOLATION}); this is a producer bug, retrying cannot help. "
        "Fix the server or the benchmark pairing, then `gym eval submit` again.",
        retryable=False,
        failure_kind=ENVIRONMENT_PROTOCOL_VIOLATION,
    )


def _quota_exhausted_stop(failures: Iterable[Mapping[str, Any]]) -> IncompleteEvaluationError | None:
    """The end of a run whose grading provider's quota is exhausted: nothing can be graded until it resets."""
    exhausted = [row for row in failures if row.get("failure_kind") == PROVIDER_QUOTA_EXHAUSTED]
    if not exhausted:
        return None
    resets = sorted({text for row in exhausted if (text := quota_reset_text(row.get("failure_reason")))})
    when = f"resets at {resets[-1]}" if resets else "reset time unknown"
    return IncompleteEvaluationError(
        f"EVAL STOPPED: the grading provider's quota is exhausted ({PROVIDER_QUOTA_EXHAUSTED}) on {len(exhausted)} "
        f"rollout(s); {when}; nothing can be graded before then. After the reset continue with "
        "gym eval resubmit --recover (re-judges the saved answers, no model calls).",
        retryable=False,
        failure_kind=PROVIDER_QUOTA_EXHAUSTED,
    )


class E2ERolloutCollectionConfig(SharedRolloutCollectionConfig):
    """
    Spin up all necessary servers and perform a batch of rollout collection using each dataset inside the provided configs.

    Examples:

    ```bash
    gym eval run \
        +output_jsonl_fpath=weather_rollouts.jsonl \
        +num_samples_in_parallel=10
    ```
    """

    split: Union[Literal["train"], Literal["validation"], Literal["benchmark"]]
    reuse_existing_data_preparation: bool = False

    @model_validator(mode="before")
    @classmethod
    def _reject_input_jsonl_fpath(cls, data):
        # This config has no input_jsonl_fpath field, so pydantic would silently drop it and
        # e2e collection would overwrite it with the prepared split path — the user's file
        # would be ignored without any indication. Match on Mapping, not dict: the CLI passes
        # an OmegaConf DictConfig, which is a Mapping but not a dict.
        if isinstance(data, Mapping) and "input_jsonl_fpath" in data:
            raise ConfigError(
                "`input_jsonl_fpath` (-i/--input) is not supported when serving end-to-end: the input is "
                "always the prepared dataset for the requested split. Either add --no-serve to collect "
                "rollouts from your own input file against already-running servers, or drop -i/--input "
                "to use the prepared data."
            )
        return data

    @model_validator(mode="before")
    @classmethod
    def _reject_example_split(cls, data):
        # `example` is a real dataset type but deliberately not a runnable split: example
        # datasets are the committed smoke-test samples the PR data gate validates, and they
        # are excluded from prepared splits so they never leak into training or eval data.
        # Catch it before the Literal check so the user gets the documented recipe instead of
        # a bare "Input should be 'train'".
        if isinstance(data, Mapping) and data.get("split") == "example":
            raise ConfigError(
                "`--split example` is not runnable end-to-end: example datasets are committed "
                "smoke-test samples, not prepared train/validation/benchmark splits. To run one, "
                "start the servers and point at the example file directly:\n"
                "  gym env start --resources-server <server> ...\n"
                "  gym eval run --no-serve --agent <agent> --input <server_dir>/data/example.jsonl --output <out>.jsonl\n"
                "See the Quickstart: https://docs.nvidia.com/nemo/gym/latest/get-started/quickstart"
            )
        return data


NG_ELAPSED_KEY = "elapsed_seconds"


class RunTimingReport:
    """Health table for a collection whose rollouts have a per-rollout wall-clock limit.

    A per-rollout limit (e.g. BrowseComp's ``rollout_timeout_s``) makes the score depend on the
    deployment as well as the model: if the servers are too few or too slow, rollouts start late,
    queue for the GPU, or run into the limit, and are scored 0 for reasons unrelated to the model.
    This table shows whether a run stayed clear of that, so a score from a starved run is not
    mistaken for a model result. Each row compares this run with a healthy bound:

    - start coverage: rollouts started within ``start_within_s`` and all started by
      ``all_started_within_s`` (late starts eat into a fixed job allocation);
    - rollouts ended by the wall-clock limit (above the bound, the limit is shaping the score);
    - rollouts longer than ``long_rollout_s`` (an early sign that the limit is too tight);
    - summed waiting / running requests on the model servers, when their URLs are given
      (requests queue instead of being served).

    Diagnostic only: it prints a warning per unhealthy row and never stops the run.
    """

    def __init__(
        self,
        *,
        total: int,
        start_within_s: float,
        start_min_fraction: float,
        all_started_within_s: Optional[float],
        long_rollout_s: Optional[float],
        long_rollout_max_fraction: float,
        timed_out_max_fraction: float,
        max_waiting_ratio: Optional[float] = None,
    ) -> None:
        self._total = total
        self._max_waiting_ratio = max_waiting_ratio
        self._waiting_sum = 0.0
        self._running_sum = 0.0
        self._peak_ratio = 0.0
        self._queue_samples = 0
        self._start_within_s = start_within_s
        self._start_min_fraction = start_min_fraction
        self._all_started_within_s = all_started_within_s if all_started_within_s is not None else start_within_s
        self._long_rollout_s = long_rollout_s
        self._long_rollout_max_fraction = long_rollout_max_fraction
        self._timed_out_max_fraction = timed_out_max_fraction
        self._t0 = time.monotonic()
        self._start_offsets: List[float] = []
        self._durations: List[float] = []
        self._timed_out = 0

    def record_start(self, now: float) -> None:
        self._start_offsets.append(now - self._t0)

    def record_queue(self, waiting: float, running: float) -> None:
        """One sample of requests waiting and running, summed over every server."""
        self._queue_samples += 1
        self._waiting_sum += waiting
        self._running_sum += running
        if running > 0:
            self._peak_ratio = max(self._peak_ratio, waiting / running)

    def record_result(self, result: Mapping[str, Any], seconds: float) -> None:
        self._durations.append(seconds)
        if classify_timeout(result):
            self._timed_out += 1

    def table(self) -> str:
        elapsed = time.monotonic() - self._t0
        started = len(self._start_offsets)
        all_started = started >= self._total
        window_min, all_by_min = self._start_within_s / 60, self._all_started_within_s / 60
        rows: List[Tuple[str, str, str, bool]] = []
        if all_started:
            started_by = max(self._start_offsets) / 60
            rows.append(
                (
                    "all rollouts started by",
                    f"{started_by:.1f} min",
                    f"<= {all_by_min:.0f} min",
                    started_by <= all_by_min,
                )
            )
        else:
            # Judged only once the deadline has passed; until then the count is progress, not a failure.
            rows.append(
                (
                    "rollouts started so far",
                    f"{started}/{self._total}",
                    f"all by {all_by_min:.0f} min",
                    elapsed <= self._all_started_within_s,
                )
            )
        within = sum(1 for o in self._start_offsets if o <= self._start_within_s) / self._total if self._total else 0.0
        window_open = not all_started and elapsed <= self._start_within_s
        rows.append(
            (
                f"started within {window_min:.0f} min" + (" (window open)" if window_open else ""),
                f"{within:.1%}",
                f">= {self._start_min_fraction:.0%}",
                window_open or within >= self._start_min_fraction,
            )
        )
        n = len(self._durations)
        if n:
            timed_out = self._timed_out / n
            rows.append(
                (
                    "hit wall-clock limit",
                    f"{timed_out:.1%} ({self._timed_out})",
                    f"<= {self._timed_out_max_fraction:.0%}",
                    timed_out <= self._timed_out_max_fraction,
                )
            )
            if self._long_rollout_s is not None:
                long = sum(1 for d in self._durations if d > self._long_rollout_s) / n
                rows.append(
                    (
                        f"longer than {self._long_rollout_s / 60:.0f} min",
                        f"{long:.1%}",
                        f"<= {self._long_rollout_max_fraction:.0%}",
                        long <= self._long_rollout_max_fraction,
                    )
                )
        if self._queue_samples and self._max_waiting_ratio is not None:
            ratio = self._waiting_sum / self._running_sum if self._running_sum else 0.0
            rows.append(
                (
                    "waiting / running requests",
                    f"{ratio:.2f} (peak {self._peak_ratio:.2f})",
                    f"<= {self._max_waiting_ratio:.2f}",
                    ratio <= self._max_waiting_ratio,
                )
            )
        width = max(len(r[0]) for r in rows)
        lines = ["Run timing summary (this run | healthy):"]
        for label, value, healthy, ok in rows:
            lines.append(f"  {label:<{width}} : {value:>12} | {healthy}" + ("" if ok else "   <-- WARNING"))
        return "\n".join(lines)


_NO_SIGTERM_HOOK = object()


def _sum_vllm_queue(metrics_text: str) -> Tuple[float, float]:
    waiting = running = 0.0
    for line in metrics_text.splitlines():
        if line.startswith("vllm:num_requests_waiting"):
            waiting += float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:num_requests_running"):
            running += float(line.rsplit(" ", 1)[1])
    return waiting, running


async def _sample_server_queues(report: "RunTimingReport", base_urls: List[str], interval_s: float) -> None:
    """Poll every vLLM server's /metrics and record requests waiting and running, summed over servers."""
    metrics_urls = [re.sub(r"/v1/?$", "", u.rstrip("/")) + "/metrics" for u in base_urls]
    while True:
        waiting = running = 0.0
        reached = 0
        for url in metrics_urls:
            try:
                resp = await request("GET", url, _max_num_tries=1, timeout=aiohttp.ClientTimeout(total=5))
                w, r = _sum_vllm_queue(await resp.text())
                waiting, running, reached = waiting + w, running + r, reached + 1
            except Exception:
                continue
        if reached:
            report.record_queue(waiting, running)
        await asyncio.sleep(interval_s)


def _print_on_sigterm(render: Callable[[], str]) -> Any:
    """Print render() when Slurm's time limit sends SIGTERM, then terminate as before.

    Python's default SIGTERM action exits without unwinding, so nothing printed in a ``finally``
    survives a time-limit kill. Returns the previous handler for ``_restore_sigterm``, or
    ``_NO_SIGTERM_HOOK`` when no hook could be installed.
    """
    try:
        loop = asyncio.get_running_loop()
        previous = signal.getsignal(signal.SIGTERM)

        def _on_sigterm() -> None:
            try:
                print(render(), flush=True)
            finally:
                loop.remove_signal_handler(signal.SIGTERM)
                signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)
                os.kill(os.getpid(), signal.SIGTERM)

        loop.add_signal_handler(signal.SIGTERM, _on_sigterm)
        return previous
    except (NotImplementedError, RuntimeError, ValueError):
        return _NO_SIGTERM_HOOK


def _restore_sigterm(previous: Any) -> None:
    if previous is _NO_SIGTERM_HOOK:
        return
    try:
        asyncio.get_running_loop().remove_signal_handler(signal.SIGTERM)
        signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)
    except (NotImplementedError, RuntimeError, ValueError):
        pass


def _record_rollout_shape(row: Mapping[str, Any], result: Mapping[str, Any]) -> None:
    """Record the size of one completed rollout, while metrics are exporting.

    Turns and tool calls come from the rollout's ``ng_perf`` when rollout observability produced it.
    Without it, tool calls are counted from the final response's ``function_call`` items, and turns are not recorded.
    """
    observer = driver_metrics()
    if observer is None:
        return
    try:
        input_items = (row.get("responses_create_params") or {}).get("input")
        if isinstance(input_items, list):
            observer.input_items.record(len(input_items))
        output_items = ((result.get("response") or {}).get("output")) or []
        observer.output_items.record(len(output_items))
        ng_perf = result.get(NG_PERF_KEY) or {}
        if "num_turns" in ng_perf:
            observer.turns.record(ng_perf["num_turns"])
        tool_calls = ng_perf.get("num_tool_calls")
        if tool_calls is None:
            tool_calls = sum(
                1 for item in output_items if isinstance(item, dict) and item.get("type") == "function_call"
            )
        observer.tool_calls.record(tool_calls)
    except Exception:
        logger.debug("Could not record rollout shape metrics", exc_info=True)


def _dispatch_drained_result(remaining_s: float, margin_s: Optional[float]) -> Dict[str, Any]:
    """The result Gym builds for a row the dispatch budget never started.

    No row is written anywhere: absence is the resume signal, so the task is
    re-dispatched intact next allocation instead of being started and killed
    part-way through. ``_ng_dispatch_drained`` keeps it out of capture, token
    finalization, progress metrics and the rollouts upload, since nothing ran.
    """
    return {
        NG_FAILURE_CLASS_KEY: CANCELLED,
        NG_NO_PERSIST_KEY: True,
        NG_DISPATCH_DRAINED_KEY: True,
        "error_message": (
            f"not dispatched: {remaining_s:.0f}s left in dispatch budget, below the {margin_s:.0f}s drain margin"
            if margin_s is not None
            else "not dispatched: dispatch budget exhausted"
        ),
    }


class RolloutCollectionConfig(SharedRolloutCollectionConfig):
    """
    Perform a batch of rollout collection.

    Examples:

    ```bash
    gym eval run --no-serve \
        +agent_name=example_single_tool_call_simple_agent \
        +input_jsonl_fpath=weather_query.jsonl \
        +output_jsonl_fpath=weather_rollouts.jsonl \
        +limit=100 \
        +num_repeats=4 \
        +num_samples_in_parallel=10
    ```
    """

    agent_name: Optional[str] = Field(
        default=None,
        description=(
            "The agent to collect rollouts from. Routes every row to this agent, overriding any "
            "agent_ref already present in the data (a warning lists overridden values). "
            "Shorthand for agent_map={_default: <agent_name>}."
        ),
    )
    agent_map: Optional[Dict[str, str]] = Field(
        default=None,
        description=(
            "Explicit per-agent re-routing, keyed by the agent_ref.name or task_source found in "
            "the data (e.g. {old_agent: new_agent}). The special key '_default' applies to every "
            "row with no specific entry, including rows with no agent_ref at all. "
            "Precedence: agent_map[<row value>] > agent_map._default > row agent_ref > task_source resolution."
        ),
    )
    fan_out: Optional[Dict[str, List[str]]] = Field(
        default=None,
        description=(
            "Run each matching row once per listed agent (cross-product), keyed by the row's "
            "agent_ref.name or task_source (e.g. {genrm_compare_resources_server: [agent_a, agent_b]}). "
            "Each copy gets its own rollout index; outputs are tagged with the agent that produced them, "
            "so per-agent metrics separate naturally. Composes with num_repeats (repeats apply per agent)."
        ),
    )
    input_jsonl_fpath: str = Field(
        description="The input data source to use to collect rollouts, in the form of a file path to a jsonl file."
    )
    limit: Optional[int] = Field(
        default=None,
        description=(
            "Maximum number of tasks to take from the input dataset. Identical rows are one task (a prepared "
            "benchmark writes its num_repeats copies in a row), so every copy of each kept task is kept."
        ),
    )
    task_ids: Optional[List[str]] = Field(
        default=None,
        description=(
            "Run only these tasks of the input dataset: a subset, named and versioned by whoever keeps the list. "
            "Each task is selected by the id its rows store (task_id, problem_id or instance_id), never by "
            "position, and keeps every copy the input holds. The selection is written to "
            "rollouts_task_selection.json when the run starts, and the inspect, the MLflow run and `gym eval compare` "
            "label the run's score as a subset score. Hydra reads an unquoted 7 or true as a number or a boolean: "
            "they are taken as the ids '7' and 'true', but a leading zero or an exponent is lost, so quote such ids "
            "or use task_ids_fpath. Not with task_ids_fpath or limit."
        ),
    )
    task_ids_fpath: Optional[str] = Field(
        default=None,
        description=(
            "A file with the task ids to run, one per line; blank lines and lines starting with # are skipped. "
            "Otherwise as task_ids."
        ),
    )
    num_repeats: Union[int, Dict[str, int]] = Field(
        default=1,
        description=(
            "How many times to repeat each example. Either an int (applied to every row) or a "
            "dict keyed by the dispatched agent name or by the row's own routing key (its "
            "agent_ref.name or task_source as written in the data, before any agent_map/fan_out "
            "re-route); the dispatched agent wins when both have entries. In dict form, every row "
            "must match an entry, unless a special '_default' key is provided as a fallback. "
            "Useful for mean@k."
        ),
    )
    num_repeats_add_seed: Union[bool, Dict[str, bool]] = Field(
        default=False,
        description=(
            'Whether to pass a per-rollout "seed" via metadata.extra_body (honored by vLLM model servers). '
            "Either a bool applied to every row or a dict with the same dispatched-agent/original-routing-key "
            "lookup and _default fallback semantics as num_repeats."
        ),
    )
    interleave_repeats: bool = Field(
        default=False,
        description=(
            "Start the repeats round by round (abcabc) rather than each task's back to back (aabbcc), to spread "
            "a task's repeats over the run. Useful when a task is heavy on the machine running it, e.g. its "
            "sandbox loads large data. Best effort: repeats still overlap when the concurrency is high or "
            "rollouts are long."
        ),
    )
    resume_from_cache: bool = Field(
        default=False,
        description="If the same command is run multiple times, check the materialized inputs and current outputs and remove the inputs that have already been run",
    )
    resubmit: bool = Field(
        default=False,
        description=(
            "Set by a job queued with `gym eval resubmit`: resume from cache whatever resume_from_cache says, "
            "and give every failed rollout that is not final a fresh attempt budget."
        ),
    )
    allow_unsafe_resume: bool = Field(
        default=False,
        description=(
            "Explicitly reuse legacy or identity-mismatched saved rollouts. Warns and reuses the saved "
            "materialized inputs. Unsupported or corrupt manifests are still rejected."
        ),
    )
    prompt_config: Optional[str] = Field(
        default=None,
        description="Path to a prompt YAML file. Builds responses_create_params.input from the template at rollout time. Mutually exclusive with pre-populated responses_create_params.input in the JSONL data.",
    )
    skills: Optional[SkillsConfig] = Field(
        default=None,
        description="Run-level skills config (skills.path). Makes a directory of Agent Skills standard skills available to the agent at rollout time and stamps each result with a skills_ref. Applied to a skill-agnostic dataset; not a dataset-row field.",
    )

    @field_validator("num_repeats", mode="before")
    @classmethod
    def _coerce_null_num_repeats(cls, v):
        # default to 1 if num_repeats is None
        # for backwards compatibility
        return 1 if v is None else v

    @model_validator(mode="after")
    def _resubmit_resumes(self) -> "RolloutCollectionConfig":
        # A resubmit continues its run: a fresh start would delete the rollouts it was queued to finish.
        if self.resubmit:
            self.resume_from_cache = True
        return self

    @model_validator(mode="after")
    def _fold_agent_name_into_agent_map(self) -> "RolloutCollectionConfig":
        # agent_name is sugar for agent_map._default; fold it so downstream code has one knob.
        if self.agent_name is None:
            return self
        existing_default = (self.agent_map or {}).get("_default")
        if existing_default is not None and existing_default != self.agent_name:
            raise ValueError(
                f"agent_name={self.agent_name!r} conflicts with agent_map._default={existing_default!r}. "
                "Set only one of them."
            )
        self.agent_map = {**(self.agent_map or {}), "_default": self.agent_name}
        return self

    @field_validator("task_ids", mode="before")
    @classmethod
    def _task_ids_as_strings(cls, value: Any) -> Any:
        return task_ids_as_strings(value)

    @model_validator(mode="after")
    def _validate_task_selection(self) -> "RolloutCollectionConfig":
        if self.task_ids_fpath is not None and not self.task_ids_fpath.strip():
            raise ValueError("task_ids_fpath is empty: name a file of task ids, or leave it unset to run every task.")
        chosen = [name for name in ("task_ids", "task_ids_fpath", "limit") if getattr(self, name)]
        if len(chosen) > 1:
            raise ValueError(f"Set only one of task_ids, task_ids_fpath and limit; got {', '.join(chosen)}.")
        if self.task_ids is not None and not self.task_ids:
            raise ValueError("task_ids is empty: list at least one task id, or leave it unset to run every task.")
        return self

    @model_validator(mode="after")
    def _validate_num_repeats(self) -> "RolloutCollectionConfig":
        nr = self.num_repeats
        if isinstance(nr, int):
            if nr < 1:
                raise ValueError(f"num_repeats must be >= 1, got {nr}")
        else:
            bad = {name: n for name, n in nr.items() if n < 1}
            if bad:
                raise ValueError(f"num_repeats dict values must be >= 1, got {bad}")
        return self

    @model_validator(mode="after")
    def _validate_dispatch_concurrency(self) -> "RolloutCollectionConfig":
        if (
            self.dispatch_budget_s is not None
            and self.num_samples_in_parallel is None
            and self.max_resident_rollout_tasks is None
        ):
            raise ValueError(
                "dispatch_budget_s requires num_samples_in_parallel or max_resident_rollout_tasks; "
                "unbounded dispatch can POST the entire queue before the budget is re-checked"
            )
        return self

    @model_validator(mode="after")
    def _validate_looping_workers(self) -> "RolloutCollectionConfig":
        if not self.assess_looping:
            return self
        # Resident tasks include assessment; request concurrency alone is only a sizing heuristic.
        limit_name = (
            "max_resident_rollout_tasks" if self.max_resident_rollout_tasks is not None else "num_samples_in_parallel"
        )
        responses = getattr(self, limit_name)
        if responses is None:
            logger.warning(
                "Looping assessment is enabled without max_resident_rollout_tasks or num_samples_in_parallel; "
                "cannot check nominal assessment load. Set max_resident_rollout_tasks for an end-to-end admission "
                "cap, or num_samples_in_parallel for a request concurrency sizing heuristic."
            )
        elif responses > 256 * self.looping_workers:
            raise ValueError(
                f"{limit_name}={responses} exceeds 256 nominal responses per looping worker "
                f"with looping_workers={self.looping_workers}. "
                f"Set looping_workers to at least {(responses + 255) // 256}, "
                f"or lower {limit_name} to at most {256 * self.looping_workers}."
            )
        return self

    @model_validator(mode="after")
    def _validate_fan_out(self) -> "RolloutCollectionConfig":
        for key, agents in (self.fan_out or {}).items():
            if not agents:
                raise ValueError(
                    f"fan_out[{key!r}] is an empty list, which would silently drop every matching row "
                    "(zero rollouts collected). Remove the key, or list at least one agent."
                )
            duplicates = sorted({a for a in agents if list(agents).count(a) > 1})
            if duplicates:
                raise ValueError(
                    f"fan_out[{key!r}] lists the same agent more than once: {duplicates}. Each listed "
                    "agent already runs every matching row; use num_repeats for repetition."
                )
        return self

    @property
    def materialized_jsonl_fpath(self) -> Path:
        return materialized_path_for(Path(self.output_jsonl_fpath))

    dispatch_connect_grace_s: float = Field(
        default=60.0,
        ge=0,
        description=(
            "Seconds during which collection keeps resending a /run whose every connection attempt was "
            "refused. Such a request was never delivered, so resending it cannot start a second episode; "
            "it covers an Environment Server that is restarting or not yet listening. A connection that "
            "was made and then dropped may have delivered the request and keeps the strict two-attempt "
            "limit. 0 disables the grace period."
        ),
    )
    dispatch_budget_s: Optional[float] = Field(
        default=None,
        ge=0,
        description=(
            "Seconds from collection start during which new rollouts may be dispatched. Set it to "
            "the usable walltime of the allocation (Slurm walltime minus startup and teardown). "
            "Once the budget is spent, queued tasks are left undispatched rather than started and "
            "killed mid-flight: they are not attempts, so a `resume_from_cache` run re-dispatches them "
            "with a full allocation ahead of them. Unset (default) preserves the old behaviour of "
            "dispatching everything regardless of how little time is left."
        ),
    )

    record_omitted_rollouts: bool = Field(
        default=False,
        description=(
            "Write a failures-sidecar row for each row dispatch_budget_s never started. An attempt the agent "
            "reports as kill_shaped needs no such row: the run history always saves it as an interruption. The "
            "row carries _ng_no_persist, _ng_omitted_rollout, _ng_dispatch_drained, the class cancelled and a "
            "reason in _ng_failure_message. It is evidence only: the run history skips it, it is not scored or "
            "counted as an attempt or a failure, and resume_from_cache still runs the rollout. Off by default, "
            "which writes nothing for these rows, until readers of the sidecar outside Gym treat such rows as "
            "not run rather than as failed."
        ),
    )

    drain_margin_s: Optional[float] = Field(
        default=None,
        ge=0,
        description=(
            "Refuse to dispatch a new rollout when fewer than this many seconds remain in "
            "``dispatch_budget_s`` — a task that cannot finish is pure waste. When unset, the "
            "margin adapts to the run's own observed p75 task duration (after 5 completions), "
            "which needs no per-benchmark tuning. Ignored unless dispatch_budget_s is set."
        ),
    )

    dispatch_reservation_interval_s: float = Field(
        default=1.0,
        ge=0,
        description=(
            "Least number of seconds between the run manifest writes that reserve dispatched attempts. Attempts "
            "admitted within the interval share one write, so each rollout may wait up to the interval inside its "
            "concurrency slot before its request is sent. 0 writes once per event-loop turn."
        ),
    )

    dispatch_longest_first: bool = Field(
        default=False,
        description=(
            "Dispatch tasks with the longest previously-observed runtime first, so long tasks start "
            "early in an allocation instead of straddling its boundary. Only affects runs resuming "
            "from a cache that recorded timings; tasks never seen before keep their input order and "
            "are dispatched after the known-long ones. No runtime estimate is made for unseen tasks."
        ),
    )

    dispatch_start_report_within_s: Optional[float] = Field(
        default=None,
        ge=0,
        description=(
            "Enable the run timing summary: the share of rollouts started within this many seconds of "
            "collection start, the last start, the share stopped by a per-rollout wall-clock limit and "
            "the share of long rollouts, printed every timing_summary_interval_s, at the end and on "
            "SIGTERM. Diagnostic only, nothing is aborted."
        ),
    )
    dispatch_start_report_min_fraction: float = Field(
        default=0.99,
        ge=0,
        le=1,
        description="Share of rollouts expected to have started within dispatch_start_report_within_s; below it the report is a WARNING.",
    )
    dispatch_all_started_within_s: Optional[float] = Field(
        default=None,
        ge=0,
        description=(
            "Seconds into collection by which every rollout is expected to have started; the timing "
            "summary warns when the last start is later. Defaults to dispatch_start_report_within_s."
        ),
    )
    server_queue_metrics_urls: Optional[List[str]] = Field(
        default=None,
        description=(
            "Only used when dispatch_start_report_within_s is set. "
            "vLLM base URLs (the policy model's base_url list) whose /metrics the run timing summary polls "
            "for requests waiting and running, summed over servers."
        ),
    )
    server_queue_max_waiting_ratio: float = Field(
        default=0.1,
        description="Healthy ceiling for summed waiting / summed running requests over the run.",
    )
    server_queue_sample_interval_s: float = Field(default=30.0, gt=0, description="Seconds between /metrics polls.")
    long_rollout_s: Optional[float] = Field(
        default=None,
        ge=0,
        description="Rollouts running longer than this many seconds are counted in the end-of-run timing summary.",
    )
    long_rollout_max_fraction: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description="Share of rollouts longer than long_rollout_s above which the timing summary warns.",
    )
    timing_summary_interval_s: Optional[float] = Field(
        default=600,
        ge=0,
        description=(
            "Print the run timing summary every this many seconds while rollouts are collected. "
            "Run timing requires dispatch_start_report_within_s. Looping assessment uses the same interval "
            "when enabled. 0 or null disables periodic summaries."
        ),
    )
    timed_out_max_fraction: float = Field(
        default=0.01,
        ge=0,
        le=1,
        description=(
            "Share of rollouts ended by a per-rollout wall-clock limit (result field `timed_out`, or "
            "failure class `timeout_exceeded` or `agent_timeout`) above which the timing summary warns."
        ),
    )
    retry_terminal_timeouts: bool = Field(
        default=False,
        description=(
            "On resume, retry failures-sidecar rows of class `timeout_exceeded` even when they are stamped "
            "`_ng_failure_terminal`, up to NEMO_GYM_MAX_ROLLOUT_ATTEMPTS. For sidecars "
            "whose per-attempt timeouts were stamped terminal but should be retried. Off (default): a sidecar row "
            "is terminal iff it is stamped `_ng_failure_terminal`, so an agent that marks its timeouts terminal "
            "on purpose keeps them gated. Managed runs save this policy; omitting the option on resume "
            "retains the saved value."
        ),
    )


def _rollout_request_debug_summary(row: Dict[str, Any]) -> Dict[str, Any]:
    agent_ref = row.get(AGENT_REF_KEY_NAME) or {}
    summary = {
        TASK_INDEX_KEY_NAME: row.get(TASK_INDEX_KEY_NAME),
        ROLLOUT_INDEX_KEY_NAME: row.get(ROLLOUT_INDEX_KEY_NAME),
        ROLLOUT_ID_KEY_NAME: row.get(ROLLOUT_ID_KEY_NAME),
        "agent_name": agent_ref.get("name") if isinstance(agent_ref, dict) else None,
        "environment_server": row.get(NG_ENVIRONMENT_SERVER_KEY),
        "taskset": _materialized_taskset(row),
    }
    return {k: v for k, v in summary.items() if v is not None}


# Request failures that are data, not bugs. Anything else still propagates.
_RUN_FAILURE_ERRORS = (ClientError, orjson.JSONDecodeError, TimeoutError)
# Statuses something in front of the environment server answers with; it returns 500 itself.
_SERVER_DID_NOT_RUN_STATUSES = frozenset({429, 502, 503, 504})
_MAX_FAILURE_BODY_CHARS = 2000


#: ``SpanContext`` of the ``gym.job`` span the driver opened as a standalone trace root, for the
#: duration of that run. None under an embedder's trace or when the ``job`` group is off. With
#: traces off it holds the *invalid* context of a non-recording span rather than None;
#: ``linked_root_span`` checks validity, so that case nests like the others.
_OWNED_JOB_SPAN_CONTEXT: ContextVar[Optional["SpanContext"]] = ContextVar(
    "nemo_gym_owned_job_span_context", default=None
)


def _current_span_is_valid() -> bool:
    try:
        from opentelemetry import trace as otel_trace
    except ImportError:
        return False
    return otel_trace.get_current_span().get_span_context().is_valid


TASK_ID_ATTRIBUTE = "nemo.gym.task.id"
ROLLOUT_REPEAT_ATTRIBUTE = "nemo.gym.rollout.repeat"


def _span_task_id(row: Mapping[str, Any]) -> Optional[str]:
    identity = row.get("task_id")
    if isinstance(identity, Mapping):
        return identity.get("task_id")
    return next((str(row[key]) for key in (*TASK_ID_FIELDS, "task_name") if row.get(key) is not None), None)


@contextmanager
def _dispatch_span(row: Mapping[str, Any], dispatch_name: str, *, server_name: str) -> Iterator["SpanContext"]:
    """One rollout's dispatch as the root of its own trace, linked to the run's `job` span.

    The `/run` call made inside carries this span as `traceparent`, so the agent's
    `gym.rollout` span and everything below it join the new trace instead of nesting under
    `gym.job`. The link, not a parent edge, ties the trace back to the job; both carry the
    run id as a resource attribute. The identity comes from the collector *row*, not from
    the posted body: a materialized episode body carries it only as `episode_id`.
    `dispatch_name` is the value the rollout counters record under the same key, so spans
    and metrics join on it; `server_name` is the server the call goes to, which differs for
    a row routed by agent. Only a job the driver opened as its own root is split; under an
    embedder's trace the dispatch keeps nesting (see `linked_root_span`). Gate on the
    `rollout` group and the trace exporter before calling.

    Yields the span's context, which the driver keeps to attach `gym.rollout.health` later.
    """
    from nemo_gym.telemetry.spans import linked_root_span

    attributes: Dict[str, Any] = {
        DISPATCH_NAME_ATTRIBUTE: dispatch_name,
        HTTP_DESTINATION_SERVER_NAME_ATTRIBUTE: server_name,
    }
    try:
        rollout_id = maybe_rollout_id_from_run_body(row)
    except (TypeError, ValueError):
        # Telemetry never decides whether a rollout runs; a malformed row just gets no id.
        rollout_id = None
    if rollout_id:
        attributes[ROLLOUT_ID_ATTRIBUTE] = rollout_id
    task_id = _span_task_id(row)
    if task_id is not None:
        attributes[TASK_ID_ATTRIBUTE] = task_id
    repeat = row.get(ROLLOUT_INDEX_KEY_NAME)
    if isinstance(repeat, int) and not isinstance(repeat, bool):
        attributes[ROLLOUT_REPEAT_ATTRIBUTE] = repeat
    with linked_root_span("gym.rollout.dispatch", split_from=_OWNED_JOB_SPAN_CONTEXT.get(), **attributes) as span:
        yield span.get_span_context()


def _record_rollout_outcome(result: Dict[str, Any], outcome: str, dispatch_name: str) -> None:
    """Count a persisted attempt, including its numeric reward when scored."""
    if not is_metrics_exporter_active():
        return
    # These are the dispatch's original routing fields, captured before the
    # canonical persisted record maps kinds to sidecar classes. Keep main's
    # dashboard contract: a routing class is not an inferred failure kind.
    failure_class = result.get(NG_FAILURE_CLASS_KEY) if outcome != "scored" else None
    failure_kind = failure_type = None
    if failure_class is not None:
        if "_ng_failure_kind" in result:
            failure_kind = result["_ng_failure_kind"]
            # Native failures and their legacy adapter route by the shared kind.
            # A separate legacy routing class must survive an echoed kind marker.
            if failure_class == failure_kind:
                failure_class = _metric_failure_kind(failure_class)
        else:
            failure_kind = result.get("failure_kind")
        failure_type = result.get("_ng_failure_type")
    record_rollout_completed(
        outcome,
        dispatch_name=dispatch_name,
        failure_class=failure_class,
        failure_kind=_metric_failure_kind(failure_kind),
        failure_type=failure_type if isinstance(failure_type, str) else None,
    )
    reward = result.get("reward")
    # A result without a numeric reward is unscored, not a zero.
    if (
        outcome == "scored"
        and isinstance(reward, (int, float))
        and not isinstance(reward, bool)
        and math.isfinite(reward)
    ):
        record_rollout_reward(float(reward), dispatch_name=dispatch_name, masked=bool(result.get(MASK_SAMPLE_KEY)))


def _metric_failure_kind(failure_kind: Any) -> Optional[str]:
    """The kind as a bounded label: registered or namespaced names pass, anything else is one bucket."""
    if not isinstance(failure_kind, str):
        return None
    if is_registered(failure_kind) or is_namespaced(failure_kind):
        return failure_kind
    return UNREGISTERED_FAILURE_KIND


def _record_rollout_health(
    result: Dict[str, Any],
    outcome: str,
    ignored_checks: frozenset[str],
    dispatch_span_context: Optional["SpanContext"] = None,
    capture_dirs: Sequence[Path] = (),
) -> None:
    """Evaluate the trajectory health checks on a finished rollout and count the verdict and flagged checks.

    With a `dispatch_span_context`, the verdict and the flagged checks also go on a `gym.rollout.health` span
    under that dispatch span. Gated on telemetry only, not on the post-run report switch. Never raises:
    telemetry must not fail a rollout.
    """
    from nemo_gym.rollouts.rollout_health import evaluate_record

    try:
        digest = evaluate_record(result, ignored_checks, capture_dirs=capture_dirs)
        checks = sorted({finding.check for finding in digest.findings})
        record_rollout_health(digest.verdict, outcome=outcome, flagged_checks=checks)
        if dispatch_span_context is not None:
            from nemo_gym.telemetry.spans import record_child_span

            attributes = {HEALTH_VERDICT_ATTRIBUTE: digest.verdict}
            if checks:
                attributes[HEALTH_CHECKS_ATTRIBUTE] = checks
            rollout_id = maybe_rollout_id_from_run_body(result)
            if rollout_id:
                attributes[ROLLOUT_ID_ATTRIBUTE] = rollout_id
            record_child_span("gym.rollout.health", dispatch_span_context, **attributes)
    except Exception:
        logger.debug("Could not record rollout health telemetry.", exc_info=True)


# Kinds that only say where a failure passed. The kind a row carries is the first cause that says more.
_ROUTING_FAILURE_KINDS = frozenset({AGENT_ROUTE_FAILED, COLLECTION_DISPATCH_FAILED, AGENT_RUN_ERROR_FAILURE_CLASS})


def _reply_failure_kind(headers: Any) -> Optional[str]:
    """The kind of the outermost failure in the chain an agent's failed reply selected that is not a routing kind.

    ``None`` without a report, with an omitted or broken chain, or when every failure on it only routes.
    """
    report = FailureHeader.decode(headers) if headers is not None else None
    if report is None or report.omitted:
        return None
    seen: set[str] = set()
    current = report.failure_id
    while current is not None and current not in seen:
        seen.add(current)
        event = report.events.get(current)
        if event is None:
            return None
        if event.failure_kind not in _ROUTING_FAILURE_KINDS:
            return event.failure_kind
        current = event.cause_id
    return None


def _agent_request_failure_row(exc: BaseException, status: Optional[int], headers: Any = None) -> Dict[str, Any]:
    """One sidecar row for a `/run` call that came back without a result.

    No reward and no response: an infrastructure failure is not a verifier score of zero, and a
    placeholder would read as real generation data to token capture, aggregation and trainers.
    The class says whether the rollout ran. A NeMo Gym server answers 500 when its own handler
    raises, so any status it answered with means the rollout ran and broke, which is also how a
    model server rejecting the model's own output arrives here. A gateway status, or no reply to
    take a status from, says nothing about the rollout. Neither class carries a reward; an evaluation that wants the
    first counted names it in ``count_failure_classes_as_zero``.
    """
    rollout_ran = status is not None and status not in _SERVER_DID_NOT_RUN_STATUSES
    body = getattr(exc, "response_content", None)
    try:
        observations = failure_observations(orjson.loads(body)) if body else {}
    except (TypeError, ValueError):
        observations = {}
    # A reply that ran and broke names its cause's kind, so the row is typed instead of a bare agent_run_error.
    kind = _reply_failure_kind(headers) if rollout_ran else None
    return {
        **observations,
        **({"_ng_failure_kind": kind} if kind is not None else {}),
        NG_FAILURE_CLASS_KEY: (AGENT_RUN_ERROR_FAILURE_CLASS if rollout_ran else AGENT_REQUEST_FAILED_FAILURE_CLASS),
        "_ng_failure_type": type(exc).__name__,
        "_ng_failure_message": str(exc) or repr(exc),
        "_ng_failure_http_status": status,
        "_ng_failure_response_body": _truncated_body(body),
    }


def _truncated_body(body: Optional[bytes]) -> Optional[str]:
    """Decode at most the kept prefix, so a huge error page is never decoded in full."""
    if not body:
        return None
    text = body[: _MAX_FAILURE_BODY_CHARS * 4].decode("utf-8", "replace")
    return text[:_MAX_FAILURE_BODY_CHARS] + ("…" if len(body) > _MAX_FAILURE_BODY_CHARS else "")


def _failure_outcome(row: Dict, failure: Dict, stage: str) -> RolloutFailureRecord:
    observed_response = stage in {"agent", "verifier"}
    # Transport phases are not episode execution stages. A timeout does not
    # establish whether an earlier transport attempt reached the server.
    episode_stage = failure.get("_ng_failure_stage")
    if episode_stage is None and failure.get(NG_FAILURE_CLASS_KEY) in JUDGE_FAILURE_KINDS:
        episode_stage = "verification"
    message = str(
        failure.get("failure_reason") or failure.get("_ng_failure_message") or "Agent reported a no-result failure"
    )
    return RolloutFailureRecord(
        episode_id=EpisodeId(rollout_id=logical_rollout_id(row), attempt=row.get(ATTEMPT_INDEX_KEY_NAME, 0)),
        run_id=row[RUN_ID_KEY],
        source="environment" if observed_response else "collector",
        delivery=(
            "delivered"
            if observed_response
            or (
                failure.get("_ng_failure_http_status")
                and failure["_ng_failure_http_status"] not in _SERVER_DID_NOT_RUN_STATUSES
            )
            else "possibly_delivered"
        ),
        failure=EpisodeFailure(
            failure_reason=message[:2000],
            terminal=bool(failure.get(NG_TERMINAL_KEY)),
            # A native reply may deliberately leave its kind unspecified. Legacy
            # response models also emit a null shared field beside a routing class.
            failure_kind=(
                failure["_ng_failure_kind"]
                if "_ng_failure_kind" in failure
                else failure.get("failure_kind") or failure[NG_FAILURE_CLASS_KEY]
            ),
            stage=episode_stage,
        ),
        exception_type=(str(failure["_ng_failure_type"])[:2000] if failure.get("_ng_failure_type") else None),
        http_status=failure.get("_ng_failure_http_status"),
    )


def _cancelled_member_record(
    row: Dict, *, delivery: Literal["not_sent", "possibly_delivered"]
) -> RolloutFailureRecord:
    """The outcome of a group member that ``cancel_groups`` stopped: a terminal failure, never a reward of zero."""
    return RolloutFailureRecord(
        episode_id=EpisodeId(rollout_id=logical_rollout_id(row), attempt=row.get(ATTEMPT_INDEX_KEY_NAME, 0)),
        run_id=row[RUN_ID_KEY],
        source="collector",
        delivery=delivery,
        failure=EpisodeFailure(
            failure_reason=f"Cancelled with group {row[GROUP_ID_KEY_NAME]!r}"[:2000],
            terminal=True,
            failure_kind=CANCELLED,
        ),
    )


def _check_groups(examples: List[Dict]) -> None:
    """Refuse group keys that would let ``cancel_groups`` stop rows outside the group the caller means.

    A group's size bounds its distinct rollout IDs, so a group ID reused by another group's rows is caught here.
    """
    sizes: Dict[str, Optional[int]] = {}
    members: Dict[str, Set[str]] = defaultdict(set)
    for row in examples:
        group_id = row.get(GROUP_ID_KEY_NAME)
        size = row.get(GROUP_SIZE_KEY_NAME)
        if group_id is None:
            if size is not None:
                raise ValueError(f"A row with {GROUP_SIZE_KEY_NAME} also needs {GROUP_ID_KEY_NAME}.")
            continue
        if not isinstance(group_id, str) or not group_id:
            raise ValueError(f"{GROUP_ID_KEY_NAME} must be a non-empty string, not {group_id!r}.")
        if size is not None and (not isinstance(size, int) or isinstance(size, bool) or size < 1):
            raise ValueError(f"{GROUP_SIZE_KEY_NAME} must be an integer of at least 1, not {size!r}.")
        if sizes.setdefault(group_id, size) != size:
            raise ValueError(
                f"The members of group {group_id!r} disagree on {GROUP_SIZE_KEY_NAME}: "
                f"{sizes[group_id]!r} and {size!r}."
            )
        members[group_id].add(logical_rollout_id(row))
    for group_id, size in sizes.items():
        if size is not None and len(members[group_id]) > size:
            raise ValueError(
                f"Group {group_id!r} has {len(members[group_id])} distinct rollout IDs but {GROUP_SIZE_KEY_NAME} "
                f"{size}; give each group its own {GROUP_ID_KEY_NAME}."
            )


def _normalize_rollout_outcome(row: Dict, result: Any) -> Dict | RolloutFailureRecord:
    if not isinstance(result, dict):
        raise InvalidRolloutResult("Agent /run must return a JSON object.")
    native = _materialized_taskset(row) is not None
    if not native:
        _sanitize_legacy_result(result)
    try:
        if "failure" in result and "episode_id" in result and not native:
            raise InvalidRolloutResult(
                "Agents cannot return a collector-owned RolloutFailureRecord; use the shared failure markers."
            )
        if result.get(NG_FAILURE_CLASS_KEY) is not None:
            return _failure_outcome(row, result, "agent")
        if result.get(NG_NO_PERSIST_KEY):
            return result
        if native:
            # Native result schemas belong to the Environment Server. A completed
            # episode may have no score or Responses API generation at all.
            if "reward" in result and (type(result["reward"]) not in (int, float) or not isfinite(result["reward"])):
                raise InvalidRolloutResult("An episode reward, when present, must be finite.")
            return result
        # Older producers' execute_only completion intentionally skips verification.
        # Missing scores are allowed only for this explicit legacy contract;
        # a present score still has to be valid, and empty/malformed bodies fail.
        unscored = result.get("execute_only") is True and "reward" not in result
        if not isinstance(result.get("response"), dict) or (
            not unscored and (type(result.get("reward")) not in (int, float) or not isfinite(result["reward"]))
        ):
            raise InvalidRolloutResult(
                "Completed results require a response object and a finite reward, unless execute_only is true."
            )
    except (ValidationError, OverflowError) as error:
        raise InvalidRolloutResult(str(error)) from error
    return result


def _judge_failure_response(result: Any) -> Optional[Dict]:
    """Legacy judge_failsafe carries real generation that can be judged again."""
    if isinstance(result, dict) and result.get(NG_FAILURE_CLASS_KEY) in JUDGE_FAILURE_KINDS:
        response = result.get("response")
        if isinstance(response, dict):
            return response
    return None


def _failure_diagnostics(result: Any) -> Dict:
    """Preserve producer diagnostics outside the bounded canonical failure record."""
    if not isinstance(result, dict) or (result.get(NG_FAILURE_CLASS_KEY) is None and result.get("type") != "failure"):
        return {}
    # Legacy producers use different names for errors, trace paths, and other
    # evidence. Preserve their fields, but never turn placeholder scores or
    # generation into a completed result. Actual judge input is restored separately.
    excluded = {"reward", "response", NG_NO_PERSIST_KEY}
    if result.get("type") == "failure":
        # The envelope is a sidecar row; only _ng_failure_record is the typed model.
        excluded.add("type")
    diagnostics = {key: value for key, value in result.items() if key not in excluded}
    response = result.get("response")
    if (
        isinstance(response, dict)
        and response
        and result.get(NG_FAILURE_CLASS_KEY) not in JUDGE_FAILURE_KINDS
        and (response.get("output") or response.get("status") is not None)
    ):
        # This is producer evidence, possibly including synthetic failure text.
        # It is never a scored response or a judge-only recovery candidate. A response object with no output and no
        # status is a placeholder from an agent that never ran: only the failure record is kept for it.
        diagnostics.setdefault("_ng_failure_response", response)
    return diagnostics


def _failure_compatibility_row(failure: RolloutFailureRecord, verification_response: Optional[Dict] = None) -> Dict:
    """Keep existing sidecar routing keys and diagnostics alongside the canonical failure.

    Remove these aliases when row-oriented consumers and #3180 producers migrate.
    The canonical record never carries generation. The sidecar envelope retains
    actual judge input for existing --judge-failed-only readers, without a reward.
    Other legacy response placeholders are discarded.
    """
    row = {
        "_ng_failure_record": failure.model_dump(mode="json"),
        NG_FAILURE_CLASS_KEY: failure.sidecar_failure_class,
        "_ng_failure_type": failure.exception_type,
        "_ng_failure_message": failure.failure.failure_reason,
        "error": failure.failure.failure_reason,
        "_ng_failure_http_status": failure.http_status,
    }
    if failure.failure.terminal:
        row[NG_TERMINAL_KEY] = True
    if failure.failure.failure_kind in JUDGE_FAILURE_KINDS and verification_response is not None:
        row["response"] = verification_response
    return row


def _aggregation_error_entry(
    agent_name: str, exc: BaseException, response_status: Optional[int] = None
) -> Dict[str, Any]:
    """Build the metrics-file placeholder for one agent whose aggregation failed."""
    message = str(exc) or repr(exc)
    if len(message) > _MAX_FAILURE_BODY_CHARS:
        message = message[:_MAX_FAILURE_BODY_CHARS] + "…"
    return {
        AGENT_REF_KEY_NAME: {"name": agent_name},
        "agent_metrics": {},
        "key_metrics": {},
        "group_level_metrics": [],
        "repeat_level_metrics": [],
        AGGREGATION_ERROR_KEY: {
            "type": type(exc).__name__,
            "message": message,
            "http_status": getattr(exc, "status", None) or response_status,
        },
    }


def _raise_for_aggregation_errors(metrics_fpath: Optional[Path]) -> None:
    """Signal failure after partial metrics and any batch status have been saved."""
    if metrics_fpath is None:
        return
    failed_agents = sorted(
        entry[AGENT_REF_KEY_NAME]["name"]
        for entry in orjson.loads(metrics_fpath.read_bytes())
        if AGGREGATION_ERROR_KEY in entry
    )
    if failed_agents:
        raise RuntimeError(
            f"Aggregation failed for agents: {', '.join(failed_agents)}. "
            f"Metrics and error details were saved to {metrics_fpath}. "
            "Retry with `gym eval aggregate` after resolving the aggregation errors."
        )


def _refresh_shard_status_aggregation(
    input_paths: list[str],
    aggregate_metrics_fpath: Path | None,
    *,
    scored_rows: Iterable[Mapping[str, Any]] = (),
    incomplete: bool = False,
) -> None:
    """Refresh each shard's run status from its saved rows and the outcome of aggregation.

    EvalRDL sums the shards' status files, so the merged output gets no status file of its own.
    """
    entries, artifact_error = _read_aggregate_entries(aggregate_metrics_fpath)
    environment_members = _environment_status_members(scored_rows)
    for path in input_paths:
        status_fpath = batch_status_path_for(Path(path))
        # Run status is best-effort: a shard whose status cannot be read or written is logged and skipped, never a
        # reason to fail the aggregation or hide its own error.
        try:
            status = orjson.loads(status_fpath.read_bytes())
            members = status.get("members")
            if status.get("tracking") != "enabled" or not isinstance(members, dict):
                continue
            store = RolloutStore.read(Path(path), import_legacy=False)
            if store is not None:
                status_rows = [_batch_status_row(row, {}) for row in read_records(materialized_path_for(Path(path)))]
                for row in status_rows:
                    row.setdefault(AGENT_REF_KEY_NAME, {"name": RolloutCollectionHelper._dispatch_name(row)})
                agent_refs = {
                    (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]): row[AGENT_REF_KEY_NAME]
                    for row in status_rows
                }
                tracker = RunStatusTracker(status_fpath, status_rows)
                progress = tracker.build_status(
                    [_batch_status_row(row, agent_refs) for row in store.selected("success")],
                    [_batch_status_row(row, agent_refs) for row in store.failures()],
                )
                status.update(progress)
                members = status["members"]
            for agent, member in members.items():
                if incomplete:
                    member["aggregation_status"] = "pending"
                    continue
                entry, _ = _aggregate_entry_for_member(entries, agent, environment_member=agent in environment_members)
                failed = (
                    aggregate_metrics_fpath is None
                    or artifact_error
                    or entry is None
                    or AGGREGATION_ERROR_KEY in entry
                )
                member["aggregation_status"] = "error" if failed else "complete"
            _atomic_write_json(status_fpath, status)
        except FileNotFoundError:
            continue
        except Exception:
            logger.warning(f"Could not update the run status at {status_fpath}.", exc_info=True)


def _latest_failure_rows(failures_fpaths: List[Path]) -> Dict[Tuple[Any, Any], Dict[str, Any]]:
    """The last failed attempt recorded for each rollout across the failures sidecars.

    An interrupted attempt that ``record_omitted_rollouts`` recorded is the rollout's latest execution but no
    failure: it hides any older failure, so the rollout is left out here and is missing. A row the dispatch budget
    never started, and the evidence of a failed /run with routing off, are skipped (``is_non_superseding_rollout_row``).
    """
    latest_by_key: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    for fpath in failures_fpaths:
        if not fpath.exists():
            continue
        with fpath.open("rb") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                row = loads_jsonl_line(line, fpath, line_no)
                if is_non_superseding_rollout_row(row):
                    continue
                key = row.get(TASK_INDEX_KEY_NAME), row.get(ROLLOUT_INDEX_KEY_NAME)
                previous = latest_by_key.get(key)
                if previous is None or row.get(ATTEMPT_INDEX_KEY_NAME, 0) >= previous.get(ATTEMPT_INDEX_KEY_NAME, 0):
                    latest_by_key[key] = row
    return {key: row for key, row in latest_by_key.items() if not is_omitted_rollout_row(row)}


def _matches_failure_class(row: Mapping[str, Any], failure_classes: Collection[str]) -> bool:
    """Match the canonical class or the original legacy producer's routing class."""
    return matches_failure_class(row, failure_classes)


def _counted_failure_rows(rows: Iterable[dict], failure_classes: list[str]) -> list[dict]:
    wanted = set(failure_classes)
    return [_counted_failure_row(row) for row in rows if _counts_as_zero(row, wanted)]


def _failure_rows_counted_as_zero(
    failures_fpaths: List[Path], failure_classes: List[str], scored_keys: set
) -> List[Dict[str, Any]]:
    """Sidecar rows the caller opted to count in the metrics denominator.

    The last attempt of a rollout is the one that stands, so it is selected across every failure
    class before the wanted classes are picked out. Selecting the other way round would let a
    stale attempt be counted after a later one landed in a class the caller did not ask for.

    A row that already carries a ``reward`` is counted as it stands. A row that carries none
    records that no rollout happened, so it is counted as a zero here and only here: the score
    enters the metric input, never the sidecar or the rollouts jsonl, which keeps the artifacts
    free of a verdict no verifier gave. A rollout that also succeeded is never counted. A row its
    producer marked with ``_ng_failure_counts_as_zero`` is counted whatever its class.
    """
    latest_by_key = _latest_failure_rows(failures_fpaths)
    wanted = set(failure_classes)
    return [
        _counted_failure_row(row)
        for key, row in latest_by_key.items()
        if key not in scored_keys and _counts_as_zero(row, wanted)
    ]


def _final_zero_failure_rows(
    failures_fpaths: List[Path], scored_keys: set, *, retry_terminal_timeouts: bool
) -> List[Dict[str, Any]]:
    """The latest failure rows that settle their rollout as a scored zero: final, and marked by their producer.

    Resume does not run such a rollout again and the metrics count it as 0, so its work is done. A row counted only
    because ``count_failure_classes_as_zero`` names its class is not settled: that option scores the metrics, and
    resume may still run the rollout.
    """
    return [
        row
        for key, row in _latest_failure_rows(failures_fpaths).items()
        if key not in scored_keys
        and row.get(NG_FAILURE_COUNTS_AS_ZERO_KEY) is True
        and is_terminal_failure(row, retry_terminal_timeouts=retry_terminal_timeouts)
    ]


def _counts_as_zero(row: Mapping[str, Any], wanted: set) -> bool:
    """Whether a rollout's latest sidecar row enters the metrics as a zero: its class is wanted, or it is marked."""
    return _matches_failure_class(row, wanted) or row.get(NG_FAILURE_COUNTS_AS_ZERO_KEY) is True


def _counted_failure_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """The metric-input copy of a sidecar row counted as zero."""
    # Diagnostics stay in the sidecar: an HTTP status is a number, and the aggregator
    # averages every number it is handed.
    scored = {
        k: v
        for k, v in row.items()
        if not k.startswith("_ng_failure_") and k not in ("failure_kind", "failure_reason")
    }
    # This metrics-only copy honors the explicit denominator policy. The original
    # answer, failure diagnostics, and training mask remain untouched in the sidecar.
    scored["mask_sample"] = False
    if _matches_failure_class(row, {JUDGE_FAILED}):
        scored["reward"] = 0.0
    scored[LOOPING_EXCLUDED_KEY] = True
    scored.setdefault("reward", 0.0)
    return scored


# Generated content /aggregate_metrics is never sent. The response's provider metrics are kept: see `_metric_input_row`.
_AGGREGATION_DROPPED_KEYS = frozenset(
    {
        "response",
        "responses_create_params",
        NG_AGENT_OBSERVATIONS_KEY,
        "ng_model_call_capture",
        NG_TRAJECTORY_KEY,
        # Lists places inside the evidence keys above.
        NG_ROW_MEDIA_KEY,
    }
)


def _metric_input_row(result: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a result `/aggregate_metrics` receives (its metric input): the result without generated content.

    The response keeps the provider metrics a request-level aggregation reads (e.g. SPEED-Bench), with its usage and
    truncation status. Applying this to a row it returned gives an equal row, in the same key order.
    """
    entry = {k: v for k, v in result.items() if k not in _AGGREGATION_DROPPED_KEYS}
    response = result.get("response") or {}
    response_metadata = {}
    for key in ("usage", "incomplete_details", "metrics"):
        value = response.get(key)
        if value is not None:
            response_metadata[key] = value
    if response_metadata:
        entry["response"] = response_metadata
    return entry


def _rollout_order_key(row: Dict[str, Any]) -> tuple:
    """Task then repeat: metrics that read a task's repeats positionally need that order."""
    return (row.get(TASK_INDEX_KEY_NAME) or 0, row.get(ROLLOUT_INDEX_KEY_NAME) or 0)


def _routing_identity(row: Mapping[str, Any]) -> Optional[str]:
    """The agent a rollout ran on, or for a materialized taskset row, which names none, its environment server.

    A materialized row, its result and its sidecar row all name the same one.
    """
    return (row.get(AGENT_REF_KEY_NAME) or {}).get("name") or row.get(NG_ENVIRONMENT_SERVER_KEY)


def _metrics_group(row: Mapping[str, Any], servers_by_agent: Callable[[], Mapping[str, list[str]]]) -> Optional[str]:
    """The environment server a rollout is scored under, as `_call_aggregate_metrics` groups it.

    The row's stamp, else the one server that fronts its agent, looked up only for an unstamped
    row: a materialized row routed by its agent has no stamp while its result has one, and both
    must land in the same group. Runs of one agent behind two servers stay apart this way. An agent
    behind no server or several stays its own group; `_call_aggregate_metrics` rejects such a row.
    """
    stamp = row.get(NG_ENVIRONMENT_SERVER_KEY)
    if isinstance(stamp, str):
        return stamp
    agent_name = (row.get(AGENT_REF_KEY_NAME) or {}).get("name")
    servers = servers_by_agent().get(agent_name, []) if agent_name else []
    return servers[0] if len(servers) == 1 else agent_name


def _identity_key(row: Mapping[str, Any], group: Callable[[Mapping[str, Any]], Optional[str]]) -> tuple:
    """A rollout's key across runs, which each number their tasks from 0."""
    return (group(row), row.get(TASK_INDEX_KEY_NAME), row.get(ROLLOUT_INDEX_KEY_NAME))


def _fill_task_fields(
    added_rows: List[Dict[str, Any]],
    real_rows: List[Dict[str, Any]],
    materialized_fpaths: List[Path],
    group: Callable[[Mapping[str, Any]], Optional[str]],
) -> None:
    """Give the rows the metric input adds, counted failures and imputed zeros, their task's dataset fields.

    Rows are ordered by repeat, so an added row can come first in its task, and metric hooks read
    task-level fields such as a subset label or a weight from a task's first rollout. The fields come
    from the task's materialized row, and only those that real rows of the same group carry: the
    aggregator averages every number it is handed, so a field no real row reports would become a
    metric of its own. A field the verifier computes is not in the materialized row, so the added row
    lacks it.
    """
    wanted = {_identity_key(row, group): row for row in added_rows}
    if not wanted:
        return
    carried: Dict[Optional[str], set] = defaultdict(set)
    for row in real_rows:
        carried[group(row)].update(row)
    for materialized_fpath in materialized_fpaths:
        if not materialized_fpath.exists():
            continue
        with open(materialized_fpath, "rb") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                source = loads_jsonl_line(line, materialized_fpath, line_no)
                target = wanted.get(_identity_key(source, group))
                if target is None:
                    continue
                for key in carried[group(source)] & source.keys():
                    if not key.startswith("_") and key not in (RESPONSES_CREATE_PARAMS_KEY_NAME, "response"):
                        target.setdefault(key, source[key])


def _missing_rollout_rows_counted_as_zero(
    materialized_fpaths: List[Path],
    failures_fpaths: List[Path],
    scored_keys: set,
    *,
    history: Optional[RolloutStore] = None,
) -> List[Dict[str, Any]]:
    """Materialized rollouts that produced no row anywhere, counted as zeros.

    The failure classes reach a rollout that failed and said so. This reaches the one that never
    got that far -- killed mid-flight, or dispatched and lost -- which leaves nothing in the
    rollouts jsonl and nothing in the sidecar. Without it such a rollout leaves the denominator as
    well as the numerator, so the score reads higher the more of the run went missing.

    The sidecar is read here rather than trusted from the caller. A failure whose class the caller
    left out of ``count_failure_classes_as_zero`` is absent from the scored keys, and counting it
    here would score the very rollouts that selection excluded -- silently turning the selection
    into a no-op.

    The zero carries the rollout's identity: its agent, and its environment server stamp when the
    row has one, which a materialized taskset row needs because it names no agent. `_fill_task_fields`
    adds the task's dataset fields. A row that names neither cannot reach any server's metrics, so
    it is warned about rather than counted. The score enters the metric input and nothing else, the
    same way a counted failure row does.
    """
    recorded_failures = set(_latest_failure_rows(failures_fpaths)) if history is None else set()
    counted = []
    unroutable = 0
    for materialized_fpath in materialized_fpaths:
        if not materialized_fpath.exists():
            # Without the inventory there is nothing to compare the rollouts against, so the
            # option silently does nothing for this shard -- which is the very shape of run it
            # exists to expose.
            print(f"[WARNING] {materialized_fpath} is missing; rollouts owed by that shard cannot be counted")
            continue
        with open(materialized_fpath, "rb") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                row = loads_jsonl_line(line, materialized_fpath, line_no)
                key = (row.get(TASK_INDEX_KEY_NAME), row.get(ROLLOUT_INDEX_KEY_NAME))
                if history is not None:
                    # A newer dispatch supersedes old payloads. Only the selected
                    # attempt's unknown outcome is missing; known failures keep
                    # their separate, explicitly requested scoring policy.
                    if history.disposition(row) != "unknown":
                        continue
                elif key in scored_keys or key in recorded_failures:
                    continue
                if _routing_identity(row) is None:
                    unroutable += 1
                    continue
                scored_keys.add(key)
                zero = {
                    TASK_INDEX_KEY_NAME: row.get(TASK_INDEX_KEY_NAME),
                    ROLLOUT_INDEX_KEY_NAME: row.get(ROLLOUT_INDEX_KEY_NAME),
                    AGENT_REF_KEY_NAME: row.get(AGENT_REF_KEY_NAME),
                    "reward": 0.0,
                    LOOPING_EXCLUDED_KEY: True,
                }
                if NG_ENVIRONMENT_SERVER_KEY in row:
                    zero[NG_ENVIRONMENT_SERVER_KEY] = row[NG_ENVIRONMENT_SERVER_KEY]
                counted.append(zero)
    if unroutable:
        print(
            f"[WARNING] {unroutable} materialized rollout(s) name no agent or environment server and are not counted"
        )
    return counted


_READ_JSONL_YIELD_INTERVAL_S = 0.01


async def _read_jsonl(path: Path) -> List[Dict]:
    """Parse a whole JSONL artifact, letting other tasks on the event loop run between rows.

    Parsing stays on the event loop thread instead of a worker thread.
    The loop thread then reuses the memory it freed during collection for these rows.
    A worker thread allocates from its own malloc arena, so the process would hold both.
    """
    rows = []
    yielded_at = time.monotonic()
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                rows.append(orjson.loads(line))
            if time.monotonic() - yielded_at >= _READ_JSONL_YIELD_INTERVAL_S:
                await asyncio.sleep(0)
                yielded_at = time.monotonic()
    return rows


def _iter_jsonl(path: Path) -> Iterator[Dict]:
    """Parse a JSONL artifact one row at a time."""
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                yield orjson.loads(line)


AGENT_COMPLETE_SCHEMA_VERSION = "1"
# An early /aggregate_metrics call, or the optional one of an incomplete run, past this is recorded as an aggregation
# error: the run waits for it.
AGENT_COMPLETE_AGGREGATION_TIMEOUT_S = 1800.0


async def _report_looping_progress(assessor: LoopingAssessor, interval_s: float) -> None:
    while True:
        await asyncio.sleep(interval_s)
        print(assessor.stats.summary(), flush=True)


async def _cancel_and_join(tasks: List[asyncio.Task]) -> None:
    """Cancel the tasks still running and wait for all of them, so none outlives the caller that started them."""
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def _agent_complete_fpath(output_fpath: Path, label: str) -> Path:
    """Where the completion file of the agent with this label goes (see ``agent_complete_dir_for``)."""
    return agent_complete_dir_for(output_fpath) / (quote(label, safe="._-") + ".json")


def refresh_agent_complete_files(output_fpath: Path, global_config_dict: DictConfig) -> None:
    """Bring each completion file in line with the run-wide aggregate metrics after they were recomputed in place.

    The saved-answer re-judge pass at the end of ``gym eval run`` grades judge failures again and recomputes
    ``<stem>_aggregate_metrics.json``. A completion file written during collection still holds the scores from before
    that pass, so each file takes its environment server's recomputed entry, without the run-level health summary,
    and its rollout counts from the Store. A file whose entry and counts did not change keeps its ``completed_at``.
    A file whose environment server has no recomputed entry is removed.
    """
    complete_dir = agent_complete_dir_for(output_fpath)
    if not complete_dir.is_dir():
        return
    entries = {
        entry[NG_ENVIRONMENT_SERVER_KEY]: {
            key: value for key, value in entry.items() if key != "_ng_run_health_metrics"
        }
        for entry in orjson.loads(aggregate_metrics_path_for(output_fpath).read_bytes())
    }
    store = RolloutStore.read(output_fpath, import_legacy=False)
    if store is None:
        raise RuntimeError(f"{output_fpath} has no Store to count its agents' rollouts from.")
    servers_by_agent = environment_servers_by_agent(global_config_dict)
    # Scored and failed rollouts per environment server, grouped and counted as ``_write_agent_complete`` does.
    counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for disposition, column in (("success", 0), ("failure", 1), ("omitted", 1)):
        selected = store.selected_records(disposition)
        for row in store.inputs_for([{ROLLOUT_ID_KEY_NAME: identity} for identity, _ in selected]):
            group_name = _metrics_group(row, lambda: servers_by_agent) or RolloutCollectionHelper._dispatch_name(row)
            counts[group_name][column] += 1
    for fpath in complete_dir.glob("*.json"):
        current = orjson.loads(fpath.read_bytes())
        entry = entries.get(current.get(NG_ENVIRONMENT_SERVER_KEY))
        if entry is None:
            fpath.unlink()
            continue
        completed, failed = counts[entry[NG_ENVIRONMENT_SERVER_KEY]]
        refreshed = current | {
            "completed_rollouts": completed,
            "failed_rollouts": failed,
            "aggregation_status": "error" if AGGREGATION_ERROR_KEY in entry else "complete",
            "aggregate": entry,
        }
        if refreshed != current:
            _atomic_write_json(fpath, refreshed | {"completed_at": datetime.now(timezone.utc).isoformat()})


def _failure_export_metrics(
    failures_fpaths: List[Path],
    identity: Callable[[Mapping[str, Any]], Any],
    landed: set,
    *,
    histories: Sequence[RolloutStore] = (),
) -> Dict[str, int]:
    """Failure and retry counts for exporters, read from the failures sidecars.

    The sidecars hold every failed attempt of the run, across resumes, so these are run totals rather
    than one job's. ``identity`` keys a sidecar row the way ``landed`` keys the rollouts that have a row.
    ``coverage/failed/<class>`` counts the rollouts with no row, by the class of their last attempt.
    ``retries/attempts`` counts failed attempts, ``retries/rollouts_retried`` the rollouts dispatched
    more than once, and ``retries/at_cap`` the rollouts with no row that used all their attempts. Each rollout
    is held to the cap its collection recorded on its last attempt (``_ng_failure_max_attempts``), or the
    current cap for a row written before the cap was recorded. ``retries/max_attempts`` is that cap, and is
    left out when the rollouts were collected with different caps. A ``record_omitted_rollouts`` row is no failed
    attempt; an interrupted one is still the rollout's latest execution, so an older failure's class is not counted.
    """
    if histories:
        parts = [history.failure_export_metrics() for history in histories]
        if failures_fpaths:
            parts.append(_failure_export_metrics(failures_fpaths, identity, landed))
        merged: Counter[str] = Counter()
        for part in parts:
            merged.update({key: value for key, value in part.items() if key != "retries/max_attempts"})
        caps = {part.get("retries/max_attempts") for part in parts}
        if len(caps) == 1 and None not in caps:
            merged["retries/max_attempts"] = caps.pop()
        return dict(merged)

    attempts: Counter = Counter()
    latest: Dict[Any, Dict[str, Any]] = {}
    latest_failure: Dict[Any, Dict[str, Any]] = {}
    # Every class the sidecars name starts at 0: a reopened tracking run keeps a class's last value until it is sent.
    failed: Counter = Counter()
    for fpath in failures_fpaths:
        if not fpath.exists():
            continue
        with fpath.open("rb") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                row = loads_jsonl_line(line, fpath, line_no)
                if is_non_superseding_rollout_row(row):
                    continue
                latest[identity(row)] = row
                if is_omitted_rollout_row(row):
                    continue
                failed.setdefault(row.get(NG_FAILURE_CLASS_KEY) or "unknown", 0)
                attempts[identity(row)] += 1
                latest_failure[identity(row)] = row
    current_cap = get_max_rollout_attempts()
    caps = {key: row.get(NG_FAILURE_MAX_ATTEMPTS_KEY) or current_cap for key, row in latest_failure.items()}
    failed.update(
        row.get(NG_FAILURE_CLASS_KEY) or "unknown"
        for key, row in latest.items()
        if key not in landed and not is_omitted_rollout_row(row)
    )
    recorded_caps = set(caps.values()) or {current_cap}
    return {
        "retries/attempts": sum(attempts.values()),
        # A rollout that landed after n failed attempts was dispatched n + 1 times.
        "retries/rollouts_retried": sum(1 for key, n in attempts.items() if n + (key in landed) > 1),
        "retries/at_cap": sum(1 for key, n in attempts.items() if key not in landed and n >= caps[key]),
        **({"retries/max_attempts": recorded_caps.pop()} if len(recorded_caps) == 1 else {}),
        **{f"coverage/failed/{name}": count for name, count in sorted(failed.items())},
    }


def _count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


def _coverage_report(
    expected: int, scored: int, failure_counts: Counter, failures_hint: Any, *, imputed: int = 0
) -> str:
    """State how much of the input the score covers, for the runs where it is not all of it.

    Silence here is what makes a partial run look complete, so this reports against the
    materialized input rather than the rollouts one hop happened to dispatch, and names the
    rollouts that are in the score only as imputed zeros.
    """
    report = ""
    missing = expected - scored
    if missing > 0:
        routed = ", ".join(f"{count} {name}" for name, count in sorted(failure_counts.items()))
        routed = f"{routed} routed this run; " if routed else ""
        report = (
            f"\nRollouts missing from the score: {missing} of {expected} materialized ({routed}see {failures_hint})"
            f"\nMetrics cover: {scored} of {expected} rollouts"
        )
    if imputed:
        report += f"\nScored as zero because they left no row: {imputed} of {expected} rollouts"
    return report


class _EagerCompletionQueue:
    """Own undelivered outcomes independently of the iterator and its handed-out awaitables."""

    def __init__(self, progress):
        self.ready: asyncio.Queue[Future] = asyncio.Queue()
        self.drained = False
        self.progress = progress

    def put(self, task: Future) -> None:
        if not self.drained:
            self.ready.put_nowait(task)  # Wake one consumer for each available outcome.

    async def get(self):
        try:
            task = await self.ready.get()
        except asyncio.QueueShutDown:
            raise asyncio.CancelledError from None
        self.progress.update(1)
        if self.progress.n == self.progress.total:
            self.progress.close()
        return await task

    def drain(self) -> list[Future]:
        self.drained = True
        tasks = []
        while not self.ready.empty():
            tasks.append(self.ready.get_nowait())
        # Only drain wakes every consumer, including issued awaitables started later.
        self.ready.shutdown()
        return tasks


class _EagerCompletionIterator:
    """Start every rollout in input order on first use, yielding completion-order awaitables."""

    def __init__(self, awaitables: Iterator, *, total: int):
        self._awaitables = awaitables
        self._total = total
        self._remaining = total
        self._tasks: set[Future] = set()
        self._queue: Optional[_EagerCompletionQueue] = None
        self._closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed or self._remaining <= 0:
            raise StopIteration
        if self._queue is None:
            progress = tqdm(desc="Collecting rollouts", miniters=10, total=self._total, maxinterval=60)
            self._queue = _EagerCompletionQueue(progress)
            # Creating tasks explicitly preserves input order (as_completed uses a set).
            for awaitable in self._awaitables:
                task = asyncio.ensure_future(awaitable)
                self._tasks.add(task)
                task.add_done_callback(functools.partial(self._on_done, self._queue))
        self._remaining -= 1
        return self._queue.get()

    def _on_done(self, queue: _EagerCompletionQueue, task: Future) -> None:
        self._tasks.discard(task)
        if not task.cancelled():
            # Retrieve failures even if no caller consumes this completion. Awaiting it still raises.
            task.exception()
        queue.put(task)

    async def aclose(self) -> None:
        await self._close(drain=False)

    async def aclose_and_drain(self) -> list[Future]:
        return await self._close(drain=True)

    async def _close(self, *, drain: bool) -> list[Future]:
        if self._closed:
            return []
        self._closed = True
        queue, self._queue = self._queue, None
        tasks = list(self._tasks)
        self._tasks.clear()
        completed = []
        if queue is not None:
            if drain:
                completed = queue.drain()
                # Some tasks may have finished before their done callbacks ran.
                completed.extend(task for task in tasks if task.done())
            queue.progress.close()
        # Plain aclose leaves the detached queue available to existing awaitables.
        # With no such awaitables, the queue and its payloads are released after callbacks run.
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        return completed


class _GroupCancellation:
    """Cancel the unfinished members of the groups a ``run_outcomes`` caller names, one record per member.

    A member that has not started is never sent. One in flight is cancelled as ``aclose()`` cancels it: its
    connection closes and the server cleans up after it. Either way the member resolves to a ``cancelled`` failure
    record, with delivery ``not_sent`` unless ``mark_sent`` saw it pass the caller's semaphore to ``/run``. A row
    without a group ID is never cancelled here.
    """

    def __init__(self) -> None:
        self.cancelled: Set[str] = set()
        self._running: Dict[str, Set[asyncio.Task]] = defaultdict(set)
        self._sent: Set[int] = set()

    def mark_sent(self, row: Dict) -> None:
        """The ``on_dispatch`` hook: it runs once the caller's semaphore admits the row, just before ``/run``."""
        if row.get(GROUP_ID_KEY_NAME) is not None:
            self._sent.add(id(row))

    def cancel(self, group_ids: Iterable[str]) -> None:
        for group_id in group_ids:
            # A second task.cancel() on a member still unwinding would turn its record back into a cancellation.
            if group_id in self.cancelled:
                continue
            self.cancelled.add(group_id)
            for task in self._running.get(group_id, ()):
                task.cancel()

    async def run(self, row: Dict, dispatch: Callable[[Dict], Awaitable[_CompletedRollout]]) -> _CompletedRollout:
        group_id = row.get(GROUP_ID_KEY_NAME)
        if group_id is None:
            return await dispatch(row)
        if group_id in self.cancelled:
            return _CompletedRollout(
                row=row, result=_cancelled_member_record(row, delivery="not_sent"), rollout_latency_ms=None
            )
        task = asyncio.current_task()
        running = self._running[group_id]
        running.add(task)
        try:
            return await dispatch(row)
        except asyncio.CancelledError:
            # Only the group's own cancel becomes a record. A close or an outer cancel of this task leaves a cancel
            # request after this one is withdrawn, and then the cancellation wins.
            if group_id not in self.cancelled or task.uncancel() > 0:
                raise
            # A member cancelled while it waited for the caller's semaphore never reached /run.
            delivery = "possibly_delivered" if id(row) in self._sent else "not_sent"
            return _CompletedRollout(
                row=row, result=_cancelled_member_record(row, delivery=delivery), rollout_latency_ms=None
            )
        finally:
            self._sent.discard(id(row))
            running.discard(task)
            if not running:
                self._running.pop(group_id, None)


class _RowResultIterator:
    """Map completion metadata to ``(row, result)`` for the direct collection APIs.

    A thin map over the internal completion iterator that keeps its ``aclose()`` reachable, so a
    direct caller can stop collecting and cancel the rollouts still in flight.
    """

    def __init__(
        self,
        completions: Iterator[Future],
        enrich: Optional[Callable[["_CompletedRollout"], Awaitable[Any]]] = None,
        on_close: Optional[Callable[[], None]] = None,
        on_settled: Optional[Callable[[], None]] = None,
        groups: Optional[_GroupCancellation] = None,
    ):
        self._completions = completions
        self._enrich = enrich
        self._on_close = on_close
        self._on_settled = on_settled
        self._groups = groups
        self._closed = False

    def _finish(self) -> None:
        """Run the close hook after the outcomes a close still delivers have been enriched, until it succeeds.

        A hook that raises stays, so the next close runs it again: publishing a staged shard can fail and be retried.
        """
        if self._on_close is not None:
            self._on_close()
            self._on_close = None

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed:
            raise StopIteration
        return self._without_metadata(next(self._completions))

    async def _without_metadata(self, future: Future) -> Tuple[Dict, Dict | RolloutFailureRecord]:
        try:
            completed = await future
            if self._enrich is not None:
                await self._enrich(completed)
        finally:
            # Whether the row was enriched or raised; an error the hook raises carries the row's own as its context.
            if self._on_settled is not None:
                self._on_settled()
        return completed.row, completed.result

    def cancel_groups(self, group_ids: Iterable[str]) -> None:
        """Cancel the unfinished members of these groups, named by the rows' ``_ng_group_id``.

        A member that has not started is never sent. A member in flight is cancelled as ``aclose()`` cancels it, with
        the same limits: its `/run` connection closes, and server/agent cleanup is neither awaited nor guaranteed. The
        iterator still yields one outcome per row: each cancelled member yields a terminal ``RolloutFailureRecord``
        with failure kind ``cancelled``, and a member that had already finished keeps its outcome. Unknown group IDs,
        and calls after closure, do nothing. Only the iterator ``run_outcomes`` returns supports this.
        """
        if self._groups is None:
            raise ValueError("cancel_groups needs run_outcomes")
        if isinstance(group_ids, str):
            raise TypeError(f"cancel_groups takes a collection of group IDs, not the string {group_ids!r}")
        # A close already cancelled every member; a second cancel would cut short a member's cleanup as it unwinds.
        if not self._closed:
            self._groups.cancel(group_ids)

    async def aclose(self) -> None:
        """Cancel unfinished rollouts and await the end of their client tasks in this process.

        Cancelling an in-flight `/run` request closes its connection. A server using
        ``ClientDisconnectCancellationMiddleware`` subsequently cancels its handler. This method
        does not wait for or acknowledge server/agent cleanup, which depends on the agent and may
        continue after return; it does not guarantee sandbox release or retire an attempt.

        A handed-out awaitable may return an already completed result or raise its exception,
        including ``CancelledError`` for cancelled work. In bounded mode, an awaitable first
        awaited after closure raises ``CancelledError`` even if a result was ready. This error
        propagates in the awaiting caller's task without a call to that task's ``cancel()``;
        ``asyncio.gather`` and ``TaskGroup`` treat it as cancellation. Iteration stops after closure.
        Safe to call again after closure completes, or before first use (no rollouts start).
        """
        self._closed = True
        await self._completions.aclose()
        self._finish()

    async def aclose_and_drain(self) -> list[Future[Tuple[Dict, Dict | RolloutFailureRecord]]]:
        """Stop admission, cancel unfinished client tasks, and preserve completed outcomes.

        Before its first suspension, this operation stops admitting rollouts and snapshots
        completed outcomes not yet claimed by a completion awaitable. It then cancels and
        awaits unfinished client tasks, and returns settled futures yielding ``(row, result)``
        or raising the original exception. No new rollouts start while draining, including
        in bounded mode. Outcomes are transferred once; repeated calls return an empty list.

        A handed-out awaitable that already claimed an outcome retains it. Other issued
        awaitables raise ``CancelledError``. Callers with an outstanding waiter must also
        await that waiter and consume its outcome if it was not cancelled. The returned
        futures have their exceptions retrieved even if abandoned; awaiting them still raises.
        An outcome already cancelled at the snapshot is returned as a cancelled future and
        raises ``CancelledError`` when awaited. Tasks cancelled by this operation are excluded.

        Calling this before first use starts nothing. Calling it after ``aclose()`` returns
        nothing. Like ``aclose()``, it waits only for local client tasks, not server/agent
        cleanup, and does not guarantee sandbox release.
        """
        self._closed = True
        completed = await self._completions.aclose_and_drain()
        outcomes = []
        loop = asyncio.get_running_loop()
        for task in completed:
            outcome = loop.create_future()
            if task.cancelled():
                outcome.cancel()
            elif (error := task.exception()) is not None:
                outcome.set_exception(error)
                outcome.exception()
            else:
                result = task.result()
                if self._enrich is not None:
                    try:
                        await self._enrich(result)
                    except Exception as enrich_error:
                        outcome.set_exception(enrich_error)
                        outcome.exception()
                        outcomes.append(outcome)
                        continue
                outcome.set_result((result.row, result.result))
            outcomes.append(outcome)
        self._finish()
        return outcomes


class _DispatchReservations:
    """Persist attempt reservations in batches, each before any of its requests start.

    A reservation after a quiet interval is written on the next event-loop turn. Later ones wait for the interval
    to pass and share one write, so an admitted request waits at most ``interval_s`` for its reservation.
    ``drained`` is asked again when the batch is due: a batch the dispatch budget ran out on while it waited is
    neither reserved nor started.
    """

    def __init__(
        self,
        persist: Callable[[List[Dict]], None],
        *,
        interval_s: float,
        drained: Callable[[], Optional[Dict]] = lambda: None,
    ):
        self._persist = persist
        self._interval_s = interval_s
        self._drained = drained
        self._waiters: list[tuple[Dict, Future]] = []
        self._last_write: Optional[float] = None

    async def reserve(self, row: Dict) -> Optional[Dict]:
        """None once the row's reservation is durable, else the drained result to return instead of dispatching."""
        loop = asyncio.get_running_loop()
        waiter = loop.create_future()
        if not self._waiters:
            delay = 0.0 if self._last_write is None else self._last_write + self._interval_s - time.monotonic()
            if delay > 0:
                loop.call_later(delay, self._flush)
            else:
                loop.call_soon(self._flush)
        self._waiters.append((row, waiter))
        return await waiter

    def _flush(self) -> None:
        batch = [(row, waiter) for row, waiter in self._waiters if not waiter.cancelled()]
        self._waiters.clear()
        if not batch:
            return
        drained = self._drained()
        if drained is not None:
            for _, waiter in batch:
                waiter.set_result(dict(drained))
            return
        self._last_write = time.monotonic()
        try:
            self._persist([row for row, _ in batch])
        except Exception as error:
            for _, waiter in batch:
                waiter.set_exception(error)
        else:
            for _, waiter in batch:
                waiter.set_result(None)


class _BoundedCompletionIterator:
    """Completion-order iterator with a bounded set of resident asyncio tasks."""

    def __init__(self, awaitables: Iterator, *, max_resident_tasks: int, total: int):
        if max_resident_tasks < 1:
            raise ValueError("max_resident_tasks must be >= 1")

        self._awaitables = iter(awaitables)
        self._max_resident_tasks = max_resident_tasks
        self._remaining = total
        self._pending: set[asyncio.Task] = set()
        self._ready: list[asyncio.Task] = []
        self._lock = asyncio.Lock()
        self._started = False
        self._closed = False
        self._progress = tqdm(
            desc="Collecting rollouts",
            miniters=10,
            total=total,
            maxinterval=60,
        )

    @property
    def _resident_task_count(self) -> int:
        return len(self._pending) + len(self._ready)

    def __iter__(self):
        return self

    def __next__(self):
        if self._remaining <= 0:
            self._progress.close()
            raise StopIteration

        self._remaining -= 1
        return self._next_completed()

    def _admit(self) -> bool:
        try:
            awaitable = next(self._awaitables)
        except StopIteration:
            return False

        self._pending.add(asyncio.create_task(awaitable))
        return True

    def _fill(self) -> None:
        while not self._closed and len(self._pending) + len(self._ready) < self._max_resident_tasks and self._admit():
            pass

    async def _next_completed(self):
        async with self._lock:
            if self._closed:
                raise asyncio.CancelledError

            if not self._started:
                self._started = True
                self._fill()

            if not self._ready:
                if not self._pending:
                    raise RuntimeError("rollout completion iterator exhausted unexpectedly")

                done, pending = await asyncio.wait(
                    self._pending,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if self._closed:
                    # Close owns the snapshot; do not put drained outcomes back or refill.
                    # A cancelled waiter's traceback must not retain the transferred payloads.
                    done.clear()
                    pending.clear()
                    raise asyncio.CancelledError
                self._pending = pending
                self._ready.extend(done)

            task = self._ready.pop()
            self._fill()
            self._progress.update(1)

        # The collection owner closes the iterator and cancels resident work.
        # Direct callers retain asyncio.as_completed semantics: one failed
        # completion does not implicitly cancel unrelated completions.
        return await task

    async def aclose(self) -> None:
        await self._close(drain=False)

    async def aclose_and_drain(self) -> list[Future]:
        return await self._close(drain=True)

    async def _close(self, *, drain: bool) -> list[Future]:
        # A concurrent consumer may hold the lock while waiting for a task.
        # Freeze admission and snapshot outcomes before yielding, without taking that lock.
        if self._closed:
            return []
        self._closed = True
        resident = [*self._ready, *self._pending]
        completed = [task for task in resident if task.done()] if drain else []
        self._pending.clear()
        self._ready.clear()
        for task in resident:
            if not task.done():
                task.cancel()
        if resident:
            await asyncio.gather(*resident, return_exceptions=True)
        self._progress.close()
        return completed


class RolloutCollectionHelper(BaseModel):
    """Collect rollouts by sending tasks to a running Gym deployment.

    Each rollout batch fetches the deployment's configuration from the head server.
    A caller that runs many batches against one deployment can set ``reuse_server_client=True``.
    The helper then fetches the configuration once.
    Build a new helper after that deployment's configuration changes.
    """

    reuse_server_client: bool = Field(
        default=False,
        description="Reuse one resolved client and configuration per helper. "
        "Build a new helper after the deployment's configuration changes.",
    )
    _cached_server_client: Optional[ServerClient] = PrivateAttr(default=None)
    _cached_head_server_config: Optional[BaseServerConfig] = PrivateAttr(default=None)

    # (task index, rollout index) of every record persisted to the rollouts jsonl, kept current as rows land,
    # so a run stopped by SIGTERM can be accounted for without re-reading that file.
    _landed_keys: set = PrivateAttr(default_factory=set)
    # The CLI supplies its signal state; library callers need no CLI import or signal handler.
    _termination_requested: Callable[[], bool] | None = PrivateAttr(default=None)
    _on_deployment_config: Callable[[DictConfig], None] | None = PrivateAttr(default=None)
    _collection_started: bool = PrivateAttr(default=False)
    _store: RolloutStore | None = PrivateAttr(default=None)

    def _preprocess_rows_from_config(
        self, config: RolloutCollectionConfig, selection: Optional[TaskSelection] = None
    ) -> List[Dict]:
        """The run's input rows as the config expands them. Writes nothing, so it also serves read paths.

        ``selection``: the task ids and their source already read (``_task_selection``); read from the config when
        not given.
        """
        # Load prompt config if specified
        prompt_cfg = None
        if config.prompt_config:
            prompt_cfg = load_prompt_config(config.prompt_config)
            print(f"Using prompt config: {config.prompt_config}")

        # Search NEMO_GYM_EXTRA_ROOTS, cwd, then the install root.
        _input_path = _resolve_under_cwd_or_install(config.input_jsonl_fpath)
        if not _input_path.exists():
            raise ConfigPathNotFoundError(
                f"Input file not found: '{config.input_jsonl_fpath}' (--input). Check the path is spelled correctly."
            )
        with open(_input_path) as input_file:
            rows_iterator: Iterator[str] = tqdm(input_file, desc="Reading rows")
            numbered_rows: Iterator[tuple[int, str]] = enumerate(rows_iterator, 1)
            if config.limit:
                numbered_rows = _rows_of_first_tasks(numbered_rows, config.limit)
            raw_rows = [
                (row_idx, row_str, loads_jsonl_line(row_str, _input_path, line_no))
                for row_idx, (line_no, row_str) in enumerate(numbered_rows)
            ]
        _reject_attempt_qualified_rollout_ids([row for _, _, row in raw_rows], _input_path)
        raw_rows = _select_task_rows(raw_rows, selection if selection is not None else _task_selection(config))

        # Validate and apply prompt config before per-row processing
        if prompt_cfg is not None:
            validate_prompt_compatibility([row for _, _, row in raw_rows], prompt_cfg)
            raw_rows = [(idx, s, apply_prompt_to_row(row, prompt_cfg)) for idx, s, row in raw_rows]

        rows = RolloutCollectionHelper._preprocess_raw_rows(raw_rows, config)
        if config.limit:
            # Operators read --limit as rows; it counts tasks, each with every saved copy and num_repeats.
            tasks = len({row_str for _, row_str, _ in raw_rows})
            print(
                f"Limiting to {tasks} tasks ({len(rows)} rows with their repeats); --limit={config.limit} counts tasks"
            )
        return rows

    def preprocess_examples(
        self,
        examples: List[Dict],
        *,
        agent_map: Optional[Dict[str, str]] = None,
        fan_out: Optional[Dict[str, List[str]]] = None,
        num_repeats: Union[int, Dict[str, int]] = 1,
        num_repeats_add_seed: Union[bool, Dict[str, bool]] = False,
        global_config_dict: Optional[DictConfig] = None,
        task_ids: Optional[Sequence[str]] = None,
    ) -> List[Dict]:
        """Apply run-level routing and repetition to caller-held rows.

        Public entry point for direct ``run_examples`` callers (e.g. trainer integrations that
        drive dispatch themselves): ``run_examples`` resolves task_sources and validates agent
        names, but ``agent_map``, ``fan_out`` and ``num_repeats`` are applied only during
        preprocessing. Call this first, then pass the returned rows to ``run_examples``.

        Pass ``global_config_dict`` (the merged config) to also resolve task_source-only rows to
        their agents here; leave it None to defer that to ``run_examples``, which does it against
        the head server's config. Pass ``task_ids`` to keep only those tasks, selected by the id
        stored in each row (see ``nemo_gym.data.task_selection.select_tasks``), each task once before
        repetition. Materialized task rows are routed by the config's ``environment_server_routes``, so pass
        ``global_config_dict`` when the rows include any. Input rows are not mutated; the expanded, stamped copies
        are returned.
        """
        config = RolloutCollectionConfig(
            input_jsonl_fpath="<in-memory>",
            output_jsonl_fpath="<in-memory>",
            agent_map=agent_map,
            fan_out=fan_out,
            num_repeats=num_repeats,
            num_repeats_add_seed=num_repeats_add_seed,
            environment_server_routes=_environment_server_routes_of(global_config_dict),
        )
        selected = range(len(examples)) if task_ids is None else select_tasks(examples, task_ids)
        raw_rows = [
            (idx, orjson.dumps(examples[idx], option=orjson.OPT_SORT_KEYS).decode(), examples[idx].copy())
            for idx in selected
        ]
        rows = self._preprocess_raw_rows(raw_rows, config)
        if global_config_dict is not None:
            self.resolve_task_sources(
                [row for row in rows if NG_ENVIRONMENT_SERVER_KEY not in row], global_config_dict
            )
        return rows

    @staticmethod
    def _preprocess_raw_rows(raw_rows: List[Tuple[int, str, Dict]], config: RolloutCollectionConfig) -> List[Dict]:
        if isinstance(config.num_repeats_add_seed, bool):
            fixed_add_seed: Optional[bool] = config.num_repeats_add_seed
            per_agent_add_seed: Dict[str, bool] = {}
            default_add_seed: Optional[bool] = None
        else:
            fixed_add_seed = None
            per_agent_add_seed = {k: v for k, v in config.num_repeats_add_seed.items() if k != "_default"}
            default_add_seed = config.num_repeats_add_seed.get("_default")
            print(f"Per-agent num_repeats_add_seed: {dict(config.num_repeats_add_seed)}")

        if fixed_add_seed:
            print(
                "Adding unique `seed` values to each input via metadata.extra_body (only honored by vLLM model servers)"
            )

        if config.agent_map:
            print(f"Routing rows via agent_map {config.agent_map}")

        if config.responses_create_params:
            print(f"Overriding responses_create_params fields with {config.responses_create_params}")
            responses_create_params_overrides = OmegaConf.to_container(
                OmegaConf.create(config.responses_create_params), resolve=True
            )
        else:
            responses_create_params_overrides = dict()

        if isinstance(config.num_repeats, int):
            fixed_num_repeats: Optional[int] = config.num_repeats
            per_agent_repeats: Dict[str, int] = {}
            default_repeats: Optional[int] = None
            print(f"Repeating rows {fixed_num_repeats} times (in a pattern of abc to aabbcc)!")
        else:
            fixed_num_repeats = None
            per_agent_repeats = {k: v for k, v in config.num_repeats.items() if k != "_default"}
            default_repeats = config.num_repeats.get("_default")
            print(f"Per-agent num_repeats: {dict(config.num_repeats)}")
        agents_seen: set[str] = set()

        # Resolve skills once for the whole run (hash is content-derived, computed at startup).
        skills_ref_dict = None
        if config.skills:
            skills_ref = load_skill_directory(config.skills.path)
            skills_ref_dict = skills_ref.model_dump()
            print(
                f"Using skills from {config.skills.path} "
                f"(hash={skills_ref.hash}, {len(skills_ref.skills)} skill(s): "
                f"{', '.join(s.name for s in skills_ref.skills)})"
            )

        # For gym eval profile to match rollouts to tasks
        row_to_task_idx: Dict[str, int] = dict()
        task_idx_to_rollout_idx: Dict[int, int] = Counter()
        row_idxs_missing_agent_ref: List[int] = []
        agents_missing_from_num_repeats: set[str] = set()
        agents_missing_from_seed_policy: set[str] = set()
        rows: List[Dict] = []
        overridden_agents: set[Tuple[str, str]] = set()
        for row_idx, row_str, row in tqdm(raw_rows, desc="Preprocessing and repeating rows"):
            task_source = row.get(TASK_SOURCE_KEY_NAME)
            taskset = _materialized_taskset(row)
            environment_server = _environment_server_for_config_row(row, config)
            # Routing basis: the name this row routes by — its agent_ref.name when present, else
            # its task_source (resolved to an agent by resolve_task_sources once the merged config
            # is in hand). agent_map[<basis>] > agent_map._default > row agent_ref > task_source.
            agent_name = (row.get(AGENT_REF_KEY_NAME) or {}).get("name")
            basis = agent_name if agent_name is not None else task_source
            if environment_server is not None:
                basis = taskset or task_source or environment_server
            elif config.agent_map:
                # A row may carry both an agent_ref and a task_source (derived artifacts do);
                # a map entry for either re-routes it, the agent name taking precedence.
                mapped = next(
                    (
                        config.agent_map[key]
                        for key in (agent_name, task_source)
                        if key is not None and key in config.agent_map
                    ),
                    None,
                )
                if mapped is None:
                    mapped = config.agent_map.get("_default")
                if mapped is not None and mapped != agent_name:
                    # Restamp only on a real re-route; a row already on `mapped` keeps its
                    # agent_ref dict byte-for-byte (it may carry extra fields like type).
                    if agent_name is not None:
                        overridden_agents.add((agent_name, mapped))
                    agent_name = mapped
                    row[AGENT_REF_KEY_NAME] = {"name": agent_name}

            # Fan-out: run this row once per listed agent (cross-product). Otherwise a single
            # target — the row's agent when known, else deferred to task_source resolution.
            targets: List[Optional[str]]
            if environment_server is not None:
                targets = [None]
            elif config.fan_out and basis is not None and basis in config.fan_out:
                targets = list(config.fan_out[basis])
            elif agent_name is not None:
                targets = [agent_name]
            elif task_source is not None:
                targets = [None]
            else:
                row_idxs_missing_agent_ref.append(row_idx)
                continue

            if taskset is not None:
                if responses_create_params_overrides:
                    raise ValueError("responses_create_params overrides are not supported for materialized task rows")
                if skills_ref_dict is not None:
                    raise ValueError("run-level skills are not supported for materialized task rows")
            else:
                # Preserve row-specific media references and template controls when run-level
                # sampling settings supply metadata. Values (including JSON strings) still replace
                # by key, and an explicit metadata=null still clears the row's metadata.
                row_params = row[RESPONSES_CREATE_PARAMS_KEY_NAME]
                merged_params = row_params | responses_create_params_overrides
                row_metadata = row_params.get("metadata")
                override_metadata = responses_create_params_overrides.get("metadata")
                if isinstance(row_metadata, Mapping) and isinstance(override_metadata, Mapping):
                    merged_params["metadata"] = {**row_metadata, **override_metadata}
                row[RESPONSES_CREATE_PARAMS_KEY_NAME] = merged_params

            # Stamp the run-level skills_ref onto the row so it is sent to the agent in the
            # /run request body and propagated to results. The source dataset stays untouched.
            if skills_ref_dict is not None and taskset is None:
                row[SKILLS_REF_KEY_NAME] = skills_ref_dict

            # Resolve task index. Honor a caller-provided value when present (e.g. when an
            # upstream slicer has stamped a globally-stable index across chunks so that
            # subsequent /aggregate_metrics groupby unions chunks correctly); otherwise dedupe
            # identical input rows to the same task index as before.
            if TASK_INDEX_KEY_NAME not in row:
                row[TASK_INDEX_KEY_NAME] = row_to_task_idx.setdefault(row_str, len(row_to_task_idx))
            if environment_server is not None:
                row[NG_ENVIRONMENT_SERVER_KEY] = environment_server

            base_row = row
            for target in targets:
                # num_repeats keys match either side of a re-route: the dispatched agent (the
                # fan-out/agent_map target) or the row's original routing key (its agent_ref.name
                # or task_source as written in the data). The dispatched agent wins when both have
                # entries, so `agent_map={source: agent}` composes with `num_repeats={source: k}`.
                # Dict-form misses batch into one consolidated raise after the loop.
                repeat_keys = [k for k in dict.fromkeys((target, basis)) if k is not None]
                agents_seen.update(repeat_keys)
                if fixed_num_repeats is not None:
                    row_num_repeats = fixed_num_repeats
                elif (matched := next((k for k in repeat_keys if k in per_agent_repeats), None)) is not None:
                    row_num_repeats = per_agent_repeats[matched]
                elif default_repeats is not None:
                    row_num_repeats = default_repeats
                else:
                    agents_missing_from_num_repeats.add(" / ".join(repeat_keys))
                    continue

                if fixed_add_seed is not None:
                    row_add_seed = fixed_add_seed
                elif (seed_matched := next((k for k in repeat_keys if k in per_agent_add_seed), None)) is not None:
                    row_add_seed = per_agent_add_seed[seed_matched]
                elif default_add_seed is not None:
                    row_add_seed = default_add_seed
                else:
                    agents_missing_from_seed_policy.add(" / ".join(repeat_keys))
                    continue

                if taskset is not None and row_add_seed:
                    # The seed is written into the top-level responses_create_params, which a
                    # materialized row keeps under task_input; the planner does not modify task_input.
                    raise ValueError("num_repeats_add_seed is not supported for materialized task rows")

                for _ in range(row_num_repeats):
                    row = base_row.copy()
                    # Restamp only when fan-out routes this copy somewhere else; otherwise keep
                    # the row's agent_ref dict byte-for-byte (it may carry extra fields like type).
                    if target is not None and (row.get(AGENT_REF_KEY_NAME) or {}).get("name") != target:
                        row[AGENT_REF_KEY_NAME] = {"name": target}

                    # Resolve rollout index
                    row[ROLLOUT_INDEX_KEY_NAME] = task_idx_to_rollout_idx[row[TASK_INDEX_KEY_NAME]]
                    task_idx_to_rollout_idx[row[TASK_INDEX_KEY_NAME]] += 1
                    if row.get(ROLLOUT_ID_KEY_NAME) is not None and (row_num_repeats > 1 or len(targets) > 1):
                        row[ROLLOUT_ID_KEY_NAME] = f"{logical_rollout_id(row)}-r{row[ROLLOUT_INDEX_KEY_NAME]}"

                    if row_add_seed:
                        row[RESPONSES_CREATE_PARAMS_KEY_NAME] = row[RESPONSES_CREATE_PARAMS_KEY_NAME].copy()
                        metadata = (row[RESPONSES_CREATE_PARAMS_KEY_NAME].get("metadata") or {}).copy()
                        row[RESPONSES_CREATE_PARAMS_KEY_NAME]["metadata"] = metadata
                        extra_body = json.loads(metadata.get("extra_body", "{}"))
                        extra_body["seed"] = row[ROLLOUT_INDEX_KEY_NAME]
                        metadata["extra_body"] = json.dumps(extra_body)

                    rows.append(row)

        if overridden_agents:
            warnings.warn(
                "agent_map overrode agent_ref values already present in the data: "
                f"{sorted(overridden_agents)}. Prior to this release, +agent_name only filled rows "
                "missing an agent_ref; it now re-routes every row.",
                stacklevel=2,
            )

        if row_idxs_missing_agent_ref:
            raise ValueError(
                f"No agent specified for rows {row_idxs_missing_agent_ref}. Provide +agent_name (or "
                "+agent_map with a _default entry), or include agent_ref or task_source in the data."
            )

        if agents_missing_from_num_repeats:
            raise ValueError(
                f"num_repeats dict has no entry for routing keys {sorted(agents_missing_from_num_repeats)} "
                f"and no '_default' fallback. Listed keys: {sorted(per_agent_repeats)}"
            )

        if agents_missing_from_seed_policy:
            raise ValueError(
                "num_repeats_add_seed dict has no entry for routing keys "
                f"{sorted(agents_missing_from_seed_policy)} and no '_default' fallback. "
                f"Listed keys: {sorted(per_agent_add_seed)}"
            )

        unknown_agents = set(per_agent_repeats) - agents_seen
        if unknown_agents:
            warnings.warn(
                f"num_repeats dict contains agent names that never appeared in input rows "
                f"(possible typo?): {sorted(unknown_agents)}",
                stacklevel=2,
            )

        unknown_seed_agents = set(per_agent_add_seed) - agents_seen
        if unknown_seed_agents:
            warnings.warn(
                "num_repeats_add_seed dict contains agent names that never appeared in input rows "
                f"(possible typo?): {sorted(unknown_seed_agents)}",
                stacklevel=2,
            )

        if config.interleave_repeats:
            print("Interleaving repeats (in a pattern of aabbcc to abcabc)")
            # Stable, so each round keeps the input order.
            rows.sort(key=lambda row: row[ROLLOUT_INDEX_KEY_NAME])

        return rows

    def _load_from_cache(
        self,
        config: RolloutCollectionConfig,
        *,
        retain_results_in_memory: bool | None = None,
        success_keys: Optional[set] = None,
    ) -> Tuple[List[Dict], List[Dict], List[Dict], List[List[bytes]]]:
        """The rows a resume would still run, then the saved successes with their inputs and serialized lines.

        The saved successes are loaded only when ``retain_results_in_memory`` is true, which defaults to the
        config's setting: a caller that keeps no results (one counting what is left, say) reads none back.
        """
        if retain_results_in_memory is None:
            retain_results_in_memory = config.retain_results_in_memory
        output = Path(config.output_jsonl_fpath)
        if manifest_path_for(output).exists():
            store = RolloutStore.read(output)
            results = store.selected("success") if retain_results_in_memory else []
            if success_keys is not None:
                for record in store.selected_records("success").values():
                    result = record.read()
                    success_keys.add((result[TASK_INDEX_KEY_NAME], result[ROLLOUT_INDEX_KEY_NAME]))
            rows = store.inputs_for(results)
            return (
                store.pending(
                    _get_max_rollout_attempts(),
                    retry_terminal_timeouts=(
                        config.retry_terminal_timeouts
                        if "retry_terminal_timeouts" in config.model_fields_set
                        else None
                    ),
                    dispatch_longest_first=config.dispatch_longest_first,
                ),
                rows,
                results,
                [[orjson.dumps(r)] for r in results],
            )
        with config.materialized_jsonl_fpath.open() as f:
            original_input_rows = list(map(orjson.loads, tqdm(f, desc="Reading materialized input rows")))
        _reject_attempt_qualified_rollout_ids(original_input_rows, config.materialized_jsonl_fpath)

        get_key = lambda r: (r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME])

        results: List[Dict] = []
        result_strs: List[List[bytes]] = []
        successes_seen: set = success_keys if success_keys is not None else set()

        with Path(config.output_jsonl_fpath).open("rb") as f:
            for line in tqdm(f, desc="Reading existing output rows"):
                stripped = line.strip()
                if not stripped:
                    continue

                result = orjson.loads(stripped)
                successes_seen.add(get_key(result))

                if retain_results_in_memory:
                    results.append(result)
                    result_strs.append([stripped])

        # Sidecar: one row per non-kill_shaped failure attempt. Count attempts
        # per key + flag terminal rows so chain-hop 2 retries the right ones.
        failures_fpath = failures_path_for(Path(config.output_jsonl_fpath))
        attempts_by_key: Counter = Counter()
        # Attempts since the last `gym eval resubmit`: a resubmit gives every non-terminal failure a fresh budget.
        # If the sidecar is later rewritten shorter (a GDPval stage restart), the offset only gives extra attempts.
        resubmit_offset = load_resubmit_offset(config.output_jsonl_fpath)
        budget_used: Counter = Counter()
        # A rollout is sidecar-terminal when its latest row is a terminal failure, picked by the rule scoring uses
        # (`_latest_failure_rows`): a later interrupted attempt supersedes an older terminal failure, the evidence of
        # an unrouted /run and a never-started row do not.
        latest_by_key: Dict[Tuple, Dict[str, Any]] = {}
        elapsed_by_key: Dict[Tuple, float] = {}
        if failures_fpath.exists():
            with failures_fpath.open("rb") as f:
                for line_index, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    fr = orjson.loads(line)
                    if TASK_INDEX_KEY_NAME not in fr or ROLLOUT_INDEX_KEY_NAME not in fr:
                        continue
                    k = (fr[TASK_INDEX_KEY_NAME], fr[ROLLOUT_INDEX_KEY_NAME])
                    if not is_non_superseding_rollout_row(fr):
                        latest_by_key[k] = fr
                    # A rollout that produced no result used no attempt; resume runs it again.
                    if is_omitted_rollout_row(fr):
                        continue
                    attempts_by_key[k] += 1
                    if line_index >= resubmit_offset:
                        budget_used[k] += 1
                    # A failed attempt still tells us how long this task runs -
                    # the only duration signal available for a task that has not
                    # succeeded yet. Keep the longest attempt seen.
                    observed = observed_elapsed(fr)
                    if observed is not None:
                        elapsed_by_key[k] = max(elapsed_by_key.get(k, 0.0), observed)

        terminal_keys = {
            k
            for k, fr in latest_by_key.items()
            if not is_omitted_rollout_row(fr)
            and is_terminal_failure(fr, retry_terminal_timeouts=config.retry_terminal_timeouts)
        }
        max_attempts = _get_max_rollout_attempts()
        maxed_out = {k for k, n in budget_used.items() if n >= max_attempts}
        from nemo_gym.rollouts.rollout_recovery import (
            has_recorded_grade,
            has_saved_generation,
            has_unclassified_execution_failure,
            is_infrastructure_agent_timeout,
            keeps_partial_response,
        )

        # An agent timeout whose window held a server-side fault kept no answer or grade of the model's: it runs again.
        unclassified = {
            k
            for k, row in latest_by_key.items()
            if has_unclassified_execution_failure(row)
            or (
                (has_saved_generation(row) or has_recorded_grade(row) or keeps_partial_response(row))
                and not is_infrastructure_agent_timeout(row)
            )
        }
        gated = successes_seen | terminal_keys | maxed_out | unclassified

        input_rows = [row for row in original_input_rows if get_key(row) not in gated]

        # Stamp the resume attempt (count of prior failures for this key) on actual retries so their
        # captured model calls are keyed separately from the prior attempt's (see
        # maybe_rollout_id_from_run_body). The first attempt (0) is left unstamped -> bare rollout id.
        for row in input_rows:
            key = get_key(row)
            attempt = attempts_by_key.get(key, 0)
            if attempt > 0:
                row[ATTEMPT_INDEX_KEY_NAME] = attempt

        # Longest-first: known-long tasks go to the front so they get a whole
        # allocation to finish in rather than being cut off at its boundary.
        # Tasks with no recorded timing keep their relative input order behind
        # them - guessing from row content is worse than not guessing.
        if config.dispatch_longest_first and elapsed_by_key:
            known = [r for r in input_rows if get_key(r) in elapsed_by_key]
            unknown = [r for r in input_rows if get_key(r) not in elapsed_by_key]
            known.sort(key=lambda r: elapsed_by_key[get_key(r)], reverse=True)
            input_rows = known + unknown
            if known:
                print(
                    f"Dispatching longest-first: {len(known)} row(s) with known timings "
                    f"(longest {elapsed_by_key[get_key(known[0])] / 60:.0f} min) ahead of "
                    f"{len(unknown)} unseen row(s)"
                )

        if retain_results_in_memory:
            key_to_row = dict(zip(map(get_key, original_input_rows), original_input_rows))
            rows = [key_to_row[get_key(result)] for result in results]
        else:
            rows = []

        print(
            f"""Resumed from cache. Found:
- {len(original_input_rows)} original input rows
- {len(successes_seen)} rows already done (in main jsonl)
- {sum(attempts_by_key.values())} prior failure attempts ({len(attempts_by_key)} unique tasks) in sidecar
- {len(terminal_keys)} sidecar-terminal → not retried
- {len(maxed_out)} hit max_attempts={max_attempts} → not retried
- {len(unclassified - successes_seen - terminal_keys - maxed_out)} kept answers, judge failures or unclassified \
executions → not run again (left to recovery)
- {len(input_rows)} rows that still need to be run"""
        )

        return input_rows, rows, results, result_strs

    async def run_from_config(self, config: RolloutCollectionConfig) -> Tuple[List[Dict]]:
        """Collect rollouts for a whole config. Wrapped in the run-scoped `job` span.

        This is the driver side of an evaluation run and the outermost span Gym produces.
        Rollouts are not its descendants: each dispatch opens its own trace, linked to this
        span (see `_dispatch_span`), so a run's traces stay bounded by one rollout each while
        `job` keeps the run's own lifecycle. `job` is in the `default` preset and not in
        `per_rollout`.
        """
        async with observe_event_loop("driver"):
            if not is_span_group_enabled(GymSpanGroup.JOB):
                return await self._run_from_config(config)
            # Decide ownership before the job span exists: a valid span here means a caller
            # owns the trace, and rollouts keep nesting under it.
            embedded = _current_span_is_valid()
            with managed_span(GymSpanGroup.JOB, "gym.job") as job:
                owned = job.get_span_context() if job is not None and not embedded else None
                token = _OWNED_JOB_SPAN_CONTEXT.set(owned)
                try:
                    return await self._run_from_config(config)
                finally:
                    _OWNED_JOB_SPAN_CONTEXT.reset(token)

    async def _run_from_config(self, config: RolloutCollectionConfig) -> Tuple[List[Dict]]:
        # Choose the target before locking, including fresh runs. Replacing an
        # output alias would otherwise change the lock identity during collection.
        config = config.model_copy(
            update={"output_jsonl_fpath": str(resolve_rollout_path(Path(config.output_jsonl_fpath)))}
        )
        # Hold ownership from identity validation through final aggregation/reporting.
        self._collection_started = False
        self._store = None
        self._health_capture_dirs: List[Path] = []
        with run_lock(Path(config.output_jsonl_fpath)):
            try:
                return await self._run_locked_from_config(config)
            finally:
                if self._collection_started and not config.disable_aggregation:
                    from nemo_gym.rollouts.rollout_health import _health_check_collected_rollouts

                    terminated = self._termination_requested() if self._termination_requested is not None else False

                    report = functools.partial(
                        _health_check_collected_rollouts,
                        Path(config.output_jsonl_fpath),
                        config,
                        self._landed_keys,
                        coverage=self._store.coverage() if self._store is not None else None,
                        model_call_capture_dirs=self._health_capture_dirs,
                        terminated=terminated,
                        disabled=config.disable_health_check,
                    )
                    if terminated:
                        report()  # The small provisional summary must finish within Slurm's KillWait.
                    else:
                        await asyncio.to_thread(report)

    async def _run_locked_from_config(self, config: RolloutCollectionConfig) -> Tuple[List[Dict]]:
        output_fpath = Path(config.output_jsonl_fpath)
        failures_fpath = failures_path_for(output_fpath)
        environment_server_client = (
            self.setup_server_client()
            if config.environment_routing_mode != "agent" or config.environment_server_routes
            else None
        )
        # With --no-serve, local config may contain only collector options.
        # Fingerprint the running servers, as dispatch does, in every route mode.
        identity_client = environment_server_client or self.setup_server_client()
        if self._on_deployment_config is not None:
            self._on_deployment_config(identity_client.global_config_dict)
        global_config = (
            environment_server_client.global_config_dict
            if environment_server_client is not None
            else get_global_config_dict()
        )

        batch_tracker = None
        batch_agent_refs: Dict[Tuple[int, int], Dict] = {}

        def validate_batch(rows: list[dict]) -> None:
            nonlocal batch_tracker, batch_agent_refs
            if config.batch_manifest_fpath:
                batch_tracker = BatchStatusTracker(Path(config.batch_manifest_fpath), rows)
                batch_agent_refs = {
                    (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]): row[AGENT_REF_KEY_NAME] for row in rows
                }
                return
            # Every other run reports its saved progress too, best-effort: a tracker that cannot be built records
            # why it is disabled and collection goes on. A row routed by Environment Server names its dispatch
            # target as the member. Rows are compacted as they are read, so no task payload is retained.
            status_fpath = batch_status_path_for(output_fpath)
            agent_refs: Dict[Tuple[int, int], Dict] = {}

            def status_rows():
                for row in rows:
                    status_row = _batch_status_row(row, {})
                    if AGENT_REF_KEY_NAME not in status_row:
                        status_row[AGENT_REF_KEY_NAME] = {"name": self._dispatch_name(row)}
                    agent_refs[(row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME])] = status_row[
                        AGENT_REF_KEY_NAME
                    ]
                    yield status_row

            try:
                if not config.resume_from_cache:
                    # Do not present a previous run's counts if tracker setup fails.
                    status_fpath.unlink(missing_ok=True)
                batch_tracker = RunStatusTracker(status_fpath, status_rows())
                batch_agent_refs = agent_refs
            except Exception as error:
                disable_run_status(status_fpath, error)
                batch_tracker = None

        if config.resume_from_cache and config.batch_manifest_fpath:
            if config.materialized_jsonl_fpath.exists() and output_fpath.exists():
                # Legacy imports can skip preparation. Validate their full saved
                # inventory before the store repairs or migrates any artifacts.
                with config.materialized_jsonl_fpath.open("rb") as materialized_file:
                    validate_batch([orjson.loads(line) for line in materialized_file if line.strip()])

        def prepare_inputs(selection: Optional[TaskSelection]) -> tuple[list[dict], RunManifest]:
            input_rows = self._preprocess_rows_from_config(config, selection)
            # Materialized inputs must contain resolved agent routing for custom
            # drivers and for reproducible identity checks on resume.
            direct_source_rows = [row for row in input_rows if NG_ENVIRONMENT_SERVER_KEY not in row]
            if any(
                (row.get(AGENT_REF_KEY_NAME) or {}).get("name") is None and row.get(TASK_SOURCE_KEY_NAME) is not None
                for row in direct_source_rows
            ):
                self.resolve_task_sources(direct_source_rows, identity_client.global_config_dict)
            if environment_server_client is not None:
                self._stamp_environment_server_agent_refs(input_rows, environment_server_client.global_config_dict)
            validate_batch(input_rows)
            manifest = RunManifest.create(
                _resolve_under_cwd_or_install(config.input_jsonl_fpath),
                input_rows,
                config.model_dump(),
                identity_client.global_config_dict,
            )
            return input_rows, manifest

        store = _start_or_resume_store(output_fpath, config, prepare_inputs)
        if store.started_fresh and agent_complete_dir_for(output_fpath).exists():
            # A fresh run must not inherit completion files from an older run that used the same output path.
            shutil.rmtree(agent_complete_dir_for(output_fpath))
        if config.resume_from_cache and store.started_fresh:
            # The exporters reopened the run recorded next to this output, which starts anew: so does that run.
            for exporter in get_exporters():
                exporter.start_over()
        from nemo_gym.rollouts.rollout_health import _remove_health_reports

        _remove_health_reports(output_fpath)
        self._store = store
        self._collection_started = True
        persisted_success_keys = self._landed_keys
        persisted_success_keys.clear()
        persisted_success_keys.update(
            (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME])
            for row in store.inputs_for(
                [{ROLLOUT_ID_KEY_NAME: identity} for identity, _ in store.selected_records("success")]
            )
        )
        input_rows = store.pending(
            retry_terminal_timeouts=(
                config.retry_terminal_timeouts if "retry_terminal_timeouts" in config.model_fields_set else None
            ),
            dispatch_longest_first=config.dispatch_longest_first,
        )
        results = store.selected("success") if config.retain_results_in_memory else []
        rows = store.inputs_for(results)

        batch_completed_rows: List[Dict] = []
        batch_failure_rows: List[Dict] = []
        if batch_tracker is not None:
            # The Store selects the current attempt of every rollout. Reading raw JSONL here could turn an older
            # success into completed work after a newer retry, so status starts from what the Store selected.
            try:
                batch_completed_rows = [
                    _batch_status_row(record.read(), batch_agent_refs)
                    for record in store.selected_records("success").values()
                ]
                batch_failure_rows = [_batch_status_row(row, batch_agent_refs) for row in store.iter_failures()]
                written = batch_tracker.write_status(batch_completed_rows, batch_failure_rows, force=True)
            except Exception as error:
                if config.batch_manifest_fpath:
                    raise
                # Run status without a manifest is best-effort: record why it is disabled and go on.
                disable_run_status(batch_tracker.status_fpath, error)
                batch_tracker = None
            else:
                if config.batch_manifest_fpath:
                    print(f"Validated batch manifest and initialized status at {batch_tracker.status_fpath}")
                elif written:
                    print(f"Initialized run status at {batch_tracker.status_fpath}")
        semaphore = nullcontext()
        if config.num_samples_in_parallel:
            print(f"Querying with {config.num_samples_in_parallel} concurrent requests")
            semaphore = MeteredSemaphore(
                config.num_samples_in_parallel, component="rollout_driver", limit_name="rollouts"
            )

        from nemo_gym.rollouts.provenance import write_run_provenance

        # Recorded before dispatch from the config resolved above.

        await asyncio.to_thread(
            write_run_provenance,
            output_fpath,
            global_config,
            prompt_config=config.prompt_config,
            input_jsonl_fpath=config.input_jsonl_fpath,
            model_server_config=lambda: identity_client.global_config_dict,
        )
        capture_dirs = model_call_capture_dirs_from_config(global_config)
        # The post-run health check times failed rollouts from the same captures.
        self._health_capture_dirs = capture_dirs
        observability_enabled = observability_enabled_from_config(global_config)
        model_call_payloads = model_call_payloads_from_config(global_config)
        row_media = row_media_from_config(global_config)
        strip_token_metadata = not bool(global_config.get(TOKEN_IDS_IN_ALL_TRAJECTORY_FIELDS_KEY_NAME, False))
        # Live health metrics follow the metrics exporter alone: `disable_health_check` only gates the post-run
        # report. A traced dispatch also gets a `gym.rollout.health` span, whatever the metrics exporter does.
        health_metrics_enabled = is_metrics_exporter_active()
        health_ignored_checks = frozenset(config.health_check_ignored_checks)
        # Read the incomplete-capture policy once, then apply it to each rebuild.
        mask_incomplete_when_attributed = mask_incomplete_when_attributed_from_config(global_config)
        # Resolve the training-token store directory once.
        # Training capture is independent of evaluation capture.
        # An empty result disables training-token capture.
        token_capture_dirs = token_capture_dirs_from_config(global_config)
        # The finalizer reads and freezes records through this source.
        # The source is absent when capture or response rebuilding is disabled.
        # A framework-owned transport may rebuild through its own source.
        # The sink still records captures when Gym does not rebuild.
        # Reruns still clear deterministic rollout ids before dispatch.
        token_source = None
        owned_token_source = None
        token_capture_config = TokenCaptureConfig.model_validate(global_config)
        if token_capture_config.enabled and token_capture_config.token_id_capture.rebuild_response:
            token_source = installed_token_source()

        # Clear only the attempts about to be dispatched. Recovery allocates a new
        # attempt index even when an earlier attempt died without a result.
        if capture_dirs:
            print("Clearing existing model-call captures for rollouts being dispatched")
            clear_model_call_captures_for_rollouts(input_rows, capture_dirs)
        # An agent's participation depends only on its name and the static global config, though a row can skip
        # capture for itself.
        # Decide it once per agent, so the per-row and per-rollout checks below do not revalidate the global config.
        token_capture_enabled_by_agent: dict[str | None, bool] = {}

        def token_capture_enabled_for_row(row: dict[str, Any]) -> bool:
            # A row that skips capture (a validation rollout) has no captured calls to rebuild.
            if skips_token_capture(row):
                return False
            agent_name = self._agent_name_for_row(row, global_config)
            if agent_name not in token_capture_enabled_by_agent:
                token_capture_enabled_by_agent[agent_name] = token_capture_enabled_for_agent(
                    global_config, agent_name, config=token_capture_config
                )
            return token_capture_enabled_by_agent[agent_name]

        token_capture_rows = [row for row in input_rows if token_capture_enabled_for_row(row)]
        if (
            token_capture_config.token_id_capture.rebuild_response
            and token_capture_rows
            and token_source is None
            and not token_capture_dirs
        ):
            raise ValueError(
                "Token capture response rebuilding requires a TokenSource in the rollout-collector process. "
                "Call install_token_source before starting collection or configure token_id_capture.dir."
            )
        if token_capture_dirs and token_capture_rows:
            # Token stores append under deterministic rollout ids.
            # Clear stale records to avoid merging different attempts.
            print("Clearing existing token captures for rollouts being dispatched")
            clear_token_captures_for_rollouts(token_capture_rows, token_capture_dirs)

        # Stop a run that produces mostly masked captures.
        finalized_count = 0
        masked_count = 0
        mask_reasons: Counter = Counter()
        warned_malformed_rollout_id = False

        # Intermediate status printing
        pcts_to_print = list(range(1, 100)) + [99.5, 100]
        agent_name_to_metrics = defaultdict(Counter)
        agent_name_to_counts = defaultdict(int)
        # How many results reported each metric, so a result without a metric (such as an unscored
        # result without a reward) does not dilute that metric's average.
        agent_name_to_metric_counts = defaultdict(Counter)
        # Quality accounting restricted to persisted rollouts: `count`/`reward` over the
        # unmasked ones, `masked` over the rest. Token capture already reports its own
        # masking; this is the same accounting for what an environment declares on its
        # verify response.
        agent_name_to_scored = defaultdict(Counter)
        # Rollouts that never reach the main output at all, kept apart from quality.
        agent_name_to_dropped = defaultdict(Counter)
        counts_left = Counter(self._dispatch_name(row) for row in input_rows)
        server_requests = Counter(counts_left)
        server_answers: Counter = Counter()
        server_violations: Counter = Counter()
        dispatched_per_agent = Counter(counts_left)

        # A run of several agents scores each agent as soon as its last expected rollout is scored,
        # without waiting for the others, and writes a completion file for it. The run-wide aggregate
        # metrics are still written once, after every agent is done. Resume counts the rollouts an
        # earlier job finished, so the expected rollouts come from all the materialized rows. An agent
        # is the environment server that scores its rollouts, as the run-wide aggregate groups them: a
        # task routed to the server and a row naming the agent behind it are one agent, whatever
        # spelling their dispatch uses.
        agent_expected_keys: Dict[str, Set[Tuple[int, int]]] = {}
        agent_pending_keys: Dict[str, Set[Tuple[int, int]]] = {}
        agent_samples: Dict[str, Dict[str, Any]] = {}
        agent_complete_tasks: List[asyncio.Task] = []
        completion_servers_by_agent: Mapping[str, list[str]] = {}
        if not config.disable_aggregation:
            completion_servers_by_agent = environment_servers_by_agent(identity_client.global_config_dict)
            agent_expected_keys, agent_samples = self._agent_completion_plan(
                input_rows if store.started_fresh else _iter_jsonl(config.materialized_jsonl_fpath),
                completion_servers_by_agent,
            )
            if len(agent_expected_keys) > 1:
                # Only a settled outcome counts: a masked success or a retryable failure is run again by a resume.
                settled_identities = [
                    identity
                    for disposition in ("success", "failure", "omitted")
                    for identity, _ in store.selected_records(disposition)
                    if store.settled({ROLLOUT_ID_KEY_NAME: identity})
                ]
                settled_keys = {
                    (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME])
                    for row in store.inputs_for([{ROLLOUT_ID_KEY_NAME: identity} for identity in settled_identities])
                }
                agent_pending_keys = {name: keys - settled_keys for name, keys in agent_expected_keys.items()}
                # A resume can reopen an agent an earlier job completed (e.g. a failure it now retries): its file goes.
                pending_labels = self._agent_complete_labels(agent_samples)
                for name in (name for name, keys in agent_pending_keys.items() if keys):
                    _agent_complete_fpath(output_fpath, pending_labels[name]).unlink(missing_ok=True)

        def completion_group(row: Mapping[str, Any]) -> str:
            return _metrics_group(row, lambda: completion_servers_by_agent) or self._dispatch_name(row)

        def start_agent_complete(group_name: str) -> None:
            agent_complete_tasks.append(
                asyncio.create_task(
                    self._write_agent_complete(
                        group_name=group_name,
                        keys=agent_expected_keys[group_name],
                        output_fpath=output_fpath,
                        samples=agent_samples,
                        store=store,
                        config=config,
                    )
                )
            )

        def settle_rollout(row: Mapping[str, Any], outcome: Mapping[str, Any]) -> None:
            """Take a just-recorded rollout off its agent's pending set if its outcome is final; complete the agent."""
            completion_name = completion_group(row)
            pending_keys = agent_pending_keys.get(completion_name)
            if pending_keys is None or not store.settled(outcome):
                return
            pending_keys.discard((row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]))
            if not pending_keys:
                del agent_pending_keys[completion_name]
                start_agent_complete(completion_name)

        start_time = time.time()
        environment_routes = Counter(
            row[NG_ENVIRONMENT_SERVER_KEY] for row in input_rows if NG_ENVIRONMENT_SERVER_KEY in row
        )
        if environment_routes:
            print(f"Environment server routes: {dict(environment_routes)}")

        if config.route_failures_to_sidecar:
            print(
                "route_failures_to_sidecar is on: a failed agent /run becomes a sidecar row instead of "
                "ending the run, and its rollout leaves the score.",
                flush=True,
            )

        exporters_enabled = bool(get_exporters())
        upload_spool_fpath = output_fpath.with_suffix(output_fpath.suffix + ".upload.tmp")
        upload_spool = None
        if len(dispatched_per_agent) > 1:
            print(f"Dispatching rollouts round-robin across {len(dispatched_per_agent)} agents")
        completed_count = 0
        sources_dropped = False
        collection_succeeded = False
        final_status_written = False
        latency_tracker = DispatchLatencyTracker()
        run_timing: Optional[RunTimingReport] = None
        if config.dispatch_start_report_within_s is not None:
            run_timing = RunTimingReport(
                total=len(input_rows),
                start_within_s=config.dispatch_start_report_within_s,
                start_min_fraction=config.dispatch_start_report_min_fraction,
                all_started_within_s=config.dispatch_all_started_within_s,
                long_rollout_s=config.long_rollout_s,
                long_rollout_max_fraction=config.long_rollout_max_fraction,
                timed_out_max_fraction=config.timed_out_max_fraction,
                max_waiting_ratio=config.server_queue_max_waiting_ratio if config.server_queue_metrics_urls else None,
            )
        timing_heartbeat: Optional[asyncio.Task] = None
        queue_sampler: Optional[asyncio.Task] = None
        sigterm_previous: Any = _NO_SIGTERM_HOOK
        if config.dispatch_budget_s is not None:
            print(
                f"Dispatch budget: {config.dispatch_budget_s / 60:.0f} min. New rollouts stop being "
                + (
                    f"dispatched with under {config.drain_margin_s / 60:.0f} min left."
                    if config.drain_margin_s is not None
                    else "dispatched once less time remains than this run's observed p75 task duration."
                )
            )

        async with AsyncExitStack() as output_files:
            if (
                token_source is None
                and token_capture_dirs
                and token_capture_config.enabled
                and token_capture_config.token_id_capture.rebuild_response
            ):
                token_source = TokenCaptureStore(token_capture_dirs[0])
                owned_token_source = token_source
            if owned_token_source is not None:
                output_files.push_async_callback(owned_token_source.close)
            output_files.enter_context(store)
            looping_assessor = LoopingAssessor(max_workers=config.looping_workers) if config.assess_looping else None
            if looping_assessor is not None:
                output_files.callback(looping_assessor.close)
                if config.timing_summary_interval_s:
                    heartbeat = asyncio.create_task(
                        _report_looping_progress(looping_assessor, config.timing_summary_interval_s)
                    )
                    output_files.push_async_callback(_cancel_and_join, [heartbeat])
            output_files.push_async_callback(_cancel_and_join, agent_complete_tasks)

            def write_final_status() -> None:
                # A run that stops before its final status write, during collection or in a step after it, would
                # otherwise leave the results persisted inside the write throttle out of the status file.
                if final_status_written or batch_tracker is None:
                    return
                try:
                    batch_tracker.write_status(batch_completed_rows, batch_failure_rows, force=True)
                except Exception:
                    logger.warning("Could not write the final run status.", exc_info=True)

            output_files.callback(write_final_status)
            if not config.retain_results_in_memory and config.upload_rollouts and exporters_enabled:
                output_files.callback(
                    lambda: None if collection_succeeded else upload_spool_fpath.unlink(missing_ok=True)
                )
                upload_spool = output_files.enter_context(upload_spool_fpath.open("w+b"))
                for record in store.selected_records("success").values():
                    upload_spool.write(orjson.dumps(_rollout_for_export(record.read())) + b"\n")
            if run_timing is not None:

                async def _timing_heartbeat() -> None:
                    while True:
                        await asyncio.sleep(config.timing_summary_interval_s)
                        # stdout is block-buffered when written to a log file; flush so the table shows up live.
                        print(run_timing.table(), flush=True)

                async def stop_timing() -> None:
                    for task in (timing_heartbeat, queue_sampler):
                        if task is not None:
                            task.cancel()
                    await asyncio.gather(
                        *(task for task in (timing_heartbeat, queue_sampler) if task is not None),
                        return_exceptions=True,
                    )
                    _restore_sigterm(sigterm_previous)
                    print(run_timing.table(), flush=True)

                output_files.push_async_callback(stop_timing)
                if config.timing_summary_interval_s:
                    timing_heartbeat = asyncio.create_task(_timing_heartbeat())
                if config.server_queue_metrics_urls:
                    queue_sampler = asyncio.create_task(
                        _sample_server_queues(
                            run_timing, config.server_queue_metrics_urls, config.server_queue_sample_interval_s
                        )
                    )
                sigterm_previous = _print_on_sigterm(run_timing.table)

            # An agent a resumed job already finished is complete before any rollout is dispatched.
            for finished_name in [name for name, pending in agent_pending_keys.items() if not pending]:
                del agent_pending_keys[finished_name]
                start_agent_complete(finished_name)

            failure_counts: Counter = Counter()
            dispatches = self._run_examples_with_metadata(
                input_rows,
                semaphore=semaphore,
                route_failures_to_sidecar=config.route_failures_to_sidecar,
                record_unrouted_failures=True,
                # A /run whose connection dropped before any reply may have been delivered: it gets one bounded
                # resend. One whose every connection was refused was never delivered, and is resent within the
                # connect grace period. Other failures belong to the persisted attempt and the recovery selector.
                _max_num_tries=2,
                _connect_grace_s=config.dispatch_connect_grace_s,
                typed_outcomes=config.route_failures_to_sidecar,
                validate_results=True,
                on_dispatch_batch=store.record_dispatches,
                max_resident_tasks=config.max_resident_rollout_tasks,
                interleave_by_agent=True,
                dispatch_budget_s=config.dispatch_budget_s,
                drain_margin_s=config.drain_margin_s,
                dispatch_reservation_interval_s=config.dispatch_reservation_interval_s,
                latency_tracker=latency_tracker,
                **({"looping_assessor": looping_assessor} if looping_assessor is not None else {}),
                **({"run_timing": run_timing} if run_timing is not None else {}),
            )
            if hasattr(dispatches, "aclose"):
                output_files.push_async_callback(dispatches.aclose)
            elif hasattr(dispatches, "close"):
                output_files.callback(dispatches.close)
            pending_results = iter(dispatches)
            unrecorded_stop: IncompleteEvaluationError | None = None
            while (future := next(pending_results, None)) is not None:
                completed = await future
                row, result, rollout_latency_ms = completed.row, completed.result, completed.rollout_latency_ms
                if _materialized_taskset(row) is not None and _is_episode_response(result):
                    result = _native_episode_record(row, result)
                if isinstance(result, dict) and result.get(NG_DISPATCH_DRAINED_KEY):
                    # This is a scheduling decision, not a dispatched attempt.
                    completed_count += 1
                    counts_left[self._dispatch_name(row)] -= 1
                    identity = {
                        key: row[key]
                        for key in (
                            TASK_INDEX_KEY_NAME,
                            ROLLOUT_INDEX_KEY_NAME,
                            ROLLOUT_ID_KEY_NAME,
                            ATTEMPT_INDEX_KEY_NAME,
                            AGENT_REF_KEY_NAME,
                        )
                        if key in row
                    }
                    if config.record_omitted_rollouts:
                        store.record_unstarted(omitted_rollout_record(result | identity))
                    if config.retain_results_in_memory:
                        result.update(identity)
                        rows.append(row)
                        results.append(result)
                    continue
                if isinstance(result, dict) and _materialized_taskset(row) is None:
                    _sanitize_legacy_result(result)
                # Custom dispatch implementations may return an already-completed
                # future. Associate those outcomes too; normal HTTP dispatch records
                # its event before the request through on_dispatch above.
                store.record_dispatch(row)
                collected = _collected_outcome(completed, result)
                result = collected.record
                structured_failure = collected.structured_failure
                metric_result = collected.metric_result
                result[RUN_ID_KEY] = store.manifest.run_id

                # Set below for a rollout whose trajectory is health-evaluated once the bookkeeping is done.
                health_outcome: Optional[str] = None
                no_persist = bool(result.get(NG_NO_PERSIST_KEY))
                failure_class = result.get(NG_FAILURE_CLASS_KEY)
                # No score exists. Judge failures may still carry real generation evidence.
                no_result = no_persist or structured_failure or failure_class in _NO_RESULT_FAILURE_CLASSES

                _record_policy_model_server(result, global_config, self._agent_name_for_row(row, global_config))

                if looping_assessor is not None:
                    result["is_looping"] = completed.is_looping

                # Fold this rollout's captured model calls into its record (uniform across agents; no-op
                # when capture is off), project ng_trajectory and assemble ng_perf. Never alters the
                # harness output/reward already in `result`.
                await enrich_run_result(
                    row,
                    result,
                    capture_dirs=capture_dirs,
                    observability_enabled=observability_enabled,
                    model_call_payloads=model_call_payloads,
                    rollout_latency_ms=rollout_latency_ms,
                    trajectory_schema_version=ModelCallCaptureConfig.model_validate(
                        global_config.get("model_call_capture") or {}
                    ).trajectory_schema_version,
                )
                if row_media == "reference":
                    # Before anything reads or keeps the record, so the row, the retained result and the upload
                    # spool all hold the same references.
                    await _reference_rollout_row_media(result, capture_dirs, output_fpath)

                # Freeze and rebuild tokens only for participating agents.
                # This step does not retire the frozen snapshot.
                # It leaves harness output and reward unchanged.
                # Direct callers of run_examples finalize each record themselves.
                token_capture_build = None
                recoverable_generation = matches_failure_class(result, JUDGE_FAILURE_KINDS) and isinstance(
                    result.get("response"), dict
                )
                if (not no_result or recoverable_generation) and token_capture_enabled_for_row(row):
                    token_capture_build = await finalize_rollout_token_capture(
                        result, token_source, mask_incomplete_when_attributed=mask_incomplete_when_attributed
                    )
                    if token_capture_build is not None and not no_result:
                        finalized_count += 1
                        if token_capture_build.get(MASK_SAMPLE_KEY):
                            masked_count += 1
                            # Aggregate available reasons for the abort message.
                            build_metrics = token_capture_build.get("metrics") or {}
                            if build_metrics.get("capture_incomplete"):
                                mask_reasons["capture_incomplete"] += 1
                            if build_metrics.get("unresolved_parent_calls"):
                                mask_reasons["unresolved_parent_calls"] += 1
                            build_error = token_capture_build.get("error") or build_metrics.get("error")
                            if build_error:
                                mask_reasons[str(build_error)] += 1
                        settings = token_capture_config.token_id_capture
                        if (
                            settings.max_mask_fraction is not None
                            and finalized_count >= settings.mask_fraction_min_samples
                            and masked_count / finalized_count > settings.max_mask_fraction
                        ):
                            raise RuntimeError(
                                f"{masked_count}/{finalized_count} finalized rollouts "
                                f"({masked_count / finalized_count:.1%}) are masked, exceeding "
                                f"token_id_capture.max_mask_fraction={settings.max_mask_fraction}. "
                                f"Mask reasons: {dict(mask_reasons)}. Aborting instead of collecting "
                                "mostly token-less data."
                            )

                # Last change to the record: everything that copies token metadata has been built by now.
                if strip_token_metadata and not no_result:
                    strip_duplicate_token_metadata(result)

                if failure_class is not None:
                    result[NG_FAILURE_MAX_ATTEMPTS_KEY] = store.attempt_cap
                completed_count += 1
                if config.retain_results_in_memory:
                    rows.append(row)
                    results.append(result)
                if upload_spool is not None:
                    upload_spool.write(orjson.dumps(_rollout_for_export(result)) + b"\n")

                dispatch_name = self._dispatch_name(row)
                if completed.run_error is not None:
                    # route_failures_to_sidecar is off, so this failed /run ends the run. Its identity, cause and
                    # report are kept as non-superseding evidence: they do not replace a score or earlier failure.
                    # Admission still stops an unresolved possibly-delivered request from running the agent again.
                    store.record_unstarted(omitted_rollout_record(result) | {NG_UNROUTED_RUN_ERROR_KEY: True})
                    _record_rollout_outcome(result, "omitted", dispatch_name)
                    print(
                        "[rollout_collection] the run stops at a failed /run (route_failures_to_sidecar is off); "
                        f"it is recorded in {failures_path_for(store.output)}. {len(input_rows) - completed_count + 1} "
                        f"of {len(input_rows)} dispatched rollouts have no result; saved evidence governs resume admission.",
                        flush=True,
                    )
                    if unrecorded_stop is not None:
                        continue
                    if _sandbox_creates_unrecorded(result, completed.reply_failure_id):
                        raise _sandbox_creates_unrecorded_stop() from completed.run_error
                    raise completed.run_error
                if not sources_dropped:
                    # The rows this run adds are not the merged ones an aggregation's shard list names. Every outcome
                    # below writes a row, so the list goes with the first; a run that writes none leaves it as it was.
                    aggregation_sources_path_for(output_fpath).unlink(missing_ok=True)
                    sources_dropped = True
                if no_persist:
                    # A returned suppression without a failure is an intentional
                    # omission. Known kill-shaped failures were converted above.
                    store.record_omission(row, str(result.get("error") or "Producer requested no result persistence"))
                    settle_rollout(row, row)
                    _record_rollout_outcome(metric_result, "omitted", dispatch_name)
                    if batch_tracker is not None:
                        # This attempt supersedes any failure reported before resume.
                        batch_failure_rows = [
                            failure
                            for failure in batch_failure_rows
                            if (failure[TASK_INDEX_KEY_NAME], failure[ROLLOUT_INDEX_KEY_NAME])
                            != (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME])
                        ]
                elif failure_class is not None:
                    # Failures remain separate from completed generation data.
                    failure_counts[failure_class] += 1
                    # Every dropped rollout says so as it happens, whichever layer classified it.
                    # tqdm.write keeps the line off the progress bar it would otherwise collide with.
                    detail = str(result.get("error") or result.get("_ng_failure_message") or "")[:200]
                    tqdm.write(
                        "🚨 [rollout_collection] rollout dropped from the score: "
                        f"row={json.dumps(_rollout_request_debug_summary(row), sort_keys=True)} "
                        f"class={failure_class} execution {row.get(ATTEMPT_INDEX_KEY_NAME, 0)} error={detail}"
                    )
                    store.record_outcome(result)
                    settle_rollout(row, result)
                    outcome = "omitted" if store.disposition(row) == "omitted" else "failed"
                    _record_rollout_outcome(metric_result, outcome, dispatch_name)
                    # Health eligibility is separate from scoring: typed failures have no score,
                    # but a reported environment failure may retain an executed trajectory.
                    if outcome == "failed" and (
                        failure_class not in _NO_RESULT_FAILURE_CLASSES
                        or (
                            structured_failure
                            and result["_ng_failure_record"]["source"] == "environment"
                            and (NG_AGENT_OBSERVATIONS_KEY in result or NG_TRAJECTORY_KEY in result)
                        )
                    ):
                        health_outcome = "failed"
                    if batch_tracker is not None:
                        batch_failure_rows.append(_batch_status_row(result, batch_agent_refs))
                else:
                    # Success → main jsonl.
                    store.record_outcome(result, sync=capture_build_can_retire(token_capture_build))
                    persisted_success_keys.add((row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]))
                    settle_rollout(row, result)
                    _record_rollout_outcome(result, "scored", dispatch_name)
                    health_outcome = "scored"
                    _record_rollout_shape(row, result)
                    if batch_tracker is not None:
                        batch_completed_rows.append(_batch_status_row(result, batch_agent_refs))
                    try:
                        rollout_id = maybe_rollout_id_from_run_body(result)
                    except (TypeError, ValueError) as error:
                        # Preserve capture evidence when the rollout id is invalid.
                        rollout_id = None
                        if not warned_malformed_rollout_id:
                            warned_malformed_rollout_id = True
                            warnings.warn(
                                f"a result carries a malformed rollout id ({error}); "
                                "its token capture will not be retired.",
                                stacklevel=2,
                            )
                    if rollout_id is not None and capture_build_can_retire(token_capture_build):
                        await retire_rollout_token_capture(rollout_id, token_source, token_capture_build)

                counts_left[dispatch_name] -= 1
                if counts_left[dispatch_name] <= 0:
                    counts_left.pop(dispatch_name)

                server_answers[dispatch_name] += 1
                server_violations[dispatch_name] += failure_class == ENVIRONMENT_PROTOCOL_VIOLATION
                stop_after = min(config.environment_protocol_violation_stop_after, server_requests[dispatch_name])
                if (
                    unrecorded_stop is None
                    and stop_after
                    and server_answers[dispatch_name] >= stop_after
                    and server_violations[dispatch_name] == server_answers[dispatch_name]
                ):
                    raise _protocol_violation_stop(dispatch_name, server_answers[dispatch_name])
                if unrecorded_stop is None and _sandbox_creates_unrecorded(result, completed.reply_failure_id):
                    unrecorded_stop = _sandbox_creates_unrecorded_stop()
                    # Stop admission and keep the outcomes already completed, through the same bookkeeping as the rest.
                    drained = await dispatches.aclose_and_drain() if hasattr(dispatches, "aclose_and_drain") else ()
                    pending_results = (task for task in drained if _holds_outcome(task))

                if batch_tracker is not None and getattr(batch_tracker, "enabled", True):
                    batch_tracker.write_status(batch_completed_rows, batch_failure_rows)

                agent_name = dispatch_name
                if not no_result:
                    # An infrastructure failure is not a score of zero, and not a sample either.
                    metrics = agent_name_to_metrics[agent_name]
                    numeric = {
                        k: v for k, v in result.items() if isinstance(v, (int, float)) and not k.startswith("_")
                    }
                    metrics.update(numeric)
                    agent_name_to_metric_counts[agent_name].update(numeric.keys())
                    agent_name_to_counts[agent_name] += 1

                # Use the persisted classification so terminal skips count as omissions
                # and kill-shaped failures count as failures, just as in final coverage.
                disposition = store.disposition(row)
                if disposition in {"failure", "omitted"}:
                    agent_name_to_dropped[agent_name].update({"failed" if disposition == "failure" else "omitted": 1})
                elif result.get(MASK_SAMPLE_KEY):
                    agent_name_to_scored[agent_name].update({"masked": 1})
                elif "reward" in result:
                    agent_name_to_scored[agent_name].update({"reward": float(result.get("reward") or 0.0), "count": 1})

                current_pct = 100 * completed_count / len(input_rows)
                if pcts_to_print and current_pct >= pcts_to_print[0]:
                    while pcts_to_print and current_pct >= pcts_to_print[0]:
                        pcts_to_print.pop(0)

                    time_taken_s = time.time() - start_time
                    time_taken = timedelta(seconds=int(time_taken_s))
                    rollouts_per_min = completed_count / (time_taken_s / 60)
                    print_str = f"Finished {completed_count} / {len(input_rows)} rollouts ({int(current_pct)}%) in {time_taken} ({rollouts_per_min:.2f} rollouts/min). "

                    top_left = counts_left.most_common()
                    top_left_str = "\n".join(f"{i + 1}. {k}: {v}" for i, (k, v) in enumerate(top_left))
                    print_str += f"""Examples left:
{top_left_str}
"""
                    for agent_name in sorted(agent_name_to_metrics):
                        metrics = agent_name_to_metrics[agent_name]
                        agent_total_samples = dispatched_per_agent[agent_name]
                        agent_sample_pct = 100 * agent_name_to_counts[agent_name] / agent_total_samples
                        metric_counts = agent_name_to_metric_counts[agent_name]
                        avg_metrics = {k: v / metric_counts[k] for k, v in metrics.items()}
                        print_str += f"""Found {agent_name_to_counts[agent_name]} / {agent_total_samples} ({agent_sample_pct:.2f}%) rollouts for `{agent_name}`.
{json.dumps(avg_metrics, indent=4)}
"""
                    # Use tqdm.write here so we can print properly with tqdm being used.
                    tqdm.write(print_str)

                    if get_exporters():
                        step_metrics = {"progress/total/rollouts_per_min": rollouts_per_min}
                        for agent_name, metrics in agent_name_to_metrics.items():
                            scored = agent_name_to_metric_counts[agent_name]["reward"]
                            if not scored:
                                continue
                            step_metrics[f"progress/{agent_name}/reward"] = round(100 * metrics["reward"] / scored, 2)
                            step_metrics[f"progress/{agent_name}/reward_lower_bound"] = round(
                                100 * metrics["reward"] / (counts_left[agent_name] + scored),
                                2,
                            )

                        # Include agents with no successful outcomes so total failures
                        # remain visible even when they have no reward series.
                        for agent_name in sorted(agent_name_to_scored.keys() | agent_name_to_dropped.keys()):
                            step_metrics.update(
                                _masking_step_metrics(
                                    agent_name,
                                    agent_name_to_scored.get(agent_name, Counter()),
                                    agent_name_to_dropped.get(agent_name, Counter()),
                                )
                            )

                        export_metrics(step_metrics, step=int(current_pct))

                # Last, so a cancellation here costs a health sample and never the bookkeeping above.
                health_span_context = completed.dispatch_span_context
                if health_outcome is not None and (health_metrics_enabled or health_span_context is not None):
                    await asyncio.to_thread(
                        _record_rollout_health,
                        result,
                        health_outcome,
                        health_ignored_checks,
                        health_span_context,
                        capture_dirs,
                    )
                if health_metrics_enabled or health_span_context is not None:
                    await asyncio.to_thread(record_tool_telemetry, result, health_span_context)

            if unrecorded_stop is not None:
                raise unrecorded_stop

            # Completion files are written before the run-wide aggregate, which they must not race.
            if agent_complete_tasks:
                await asyncio.gather(*agent_complete_tasks)

            collection_succeeded = True

        if looping_assessor is not None:
            print(looping_assessor.stats.summary(), flush=True)
            assessment_metrics = looping_assessor.stats.metrics()
            assessment_path = output_fpath.with_name(f"{output_fpath.stem}_looping_assessment.json")
            try:
                _atomic_write_json(assessment_path, assessment_metrics)
            except OSError:
                logger.exception("Could not write looping assessment summary %s.", assessment_path)

        # The collection API already retains returned results. Reuse those
        # objects instead of rereading another copy of every saved trajectory.
        selected_attempts = store.selected_records("success")
        persisted_results = [
            result
            for result in results
            if (logical_rollout_id(result), result.get(ATTEMPT_INDEX_KEY_NAME, 0)) in selected_attempts
        ]
        persisted_rows = store.inputs_for(persisted_results)
        completion = store.coverage()
        print(
            f"Rollout coverage: {completion['successful']}/{completion['expected']} completed, "
            f"of which {completion['measured']} measured, {completion['masked']} masked, "
            f"and {completion['unscored']} unscored; "
            f"{completion['failed']} failed ({completion['failed_masked']} masked, not scored as zero), "
            f"{completion['intentionally_omitted']} intentionally omitted, "
            f"{completion['not_started']} not started, {completion['missing']} missing outcomes; "
            f"{completion['open']} open (no final result). "
            f"Details: {coverage_path_for(output_fpath)}"
        )
        # Explicitly counted failures can provide a score even when no rollout
        # succeeded. Select attempts before applying that scoring policy.
        # Without retained results, the aggregation is handed only the part of each row it reads, so the saved
        # failures are read one at a time and only that part of a counted one is kept.
        counted = await asyncio.to_thread(
            lambda: _counted_failure_rows(
                store.iter_failures()
                if config.retain_results_in_memory
                else map(_metric_input_row, store.iter_failures()),
                config.count_failure_classes_as_zero,
            )
        )
        missing = (
            await asyncio.to_thread(
                _missing_rollout_rows_counted_as_zero, [config.materialized_jsonl_fpath], [], set(), history=store
            )
            if config.count_missing_rollouts_as_zero and not config.disable_aggregation
            else []
        )
        if input_rows and not selected_attempts and not counted and not missing:
            if batch_tracker is not None:
                batch_tracker.write_status(batch_completed_rows, batch_failure_rows, force=True)
            if upload_spool is not None:
                upload_spool_fpath.unlink(missing_ok=True)
            drained_note = (
                f" {latency_tracker.drained} of them were never started because dispatch_budget_s ran out; "
                "resume_from_cache dispatches them in the next run."
                if latency_tracker.drained
                else ""
            )
            stop = await asyncio.to_thread(
                lambda: (
                    _credentials_rejected_stop(store.iter_failures()) or _quota_exhausted_stop(store.iter_failures())
                )
            )
            if stop is not None:
                raise stop
            raise IncompleteEvaluationError(
                f"None of the {len(input_rows)} dispatched rollouts produced a result "
                f"{dict(failure_counts)}.{drained_note} Inspect {failures_fpath}; the run has no score to report.",
                retryable=store.coverage()["retryable"] > 0,
                made_progress=store.progress_outcomes_recorded > 0,
            )
        print(latency_tracker.summary())

        if config.upload_rollouts and exporters_enabled:  # pragma: no cover
            print("Uploading rollouts. This may take a few minutes if your data is large.")
            if config.retain_results_in_memory:
                upload_results = [
                    _rollout_for_export(result) for result in results if not result.get(NG_DISPATCH_DRAINED_KEY)
                ]
                export_rollouts(upload_results)
            else:
                assert upload_spool is not None
                try:
                    upload_results = await _read_jsonl(upload_spool_fpath)
                    export_rollouts(upload_results)
                    del upload_results
                finally:
                    upload_spool_fpath.unlink(missing_ok=True)

        if not config.retain_results_in_memory and not config.disable_aggregation:
            # Aggregation consumes only successful rows from the main artifact, and only part of each: read them
            # back one at a time and keep that part, so memory follows the largest row rather than the run.
            # `_fill_task_fields` reads these entries' keys; a key they drop is never sent to the aggregation.
            persisted_results = await asyncio.to_thread(
                lambda: [_metric_input_row(row) for row in store.iter_selected("success")]
            )

        print("Sorting results to ensure consistent ordering")
        rows.sort(key=lambda r: (r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]))
        results.sort(key=lambda r: (r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]))
        persisted_rows.sort(key=lambda r: (r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]))
        persisted_results.sort(key=lambda r: (r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]))

        # Aggregate persisted results plus explicitly counted metrics-only failures and missing
        # rollouts, matching `gym eval aggregate` without changing either rollout artifact.
        imputed: List[Dict[str, Any]] = []
        # A strict run publishes no score until it is complete: decide before the aggregate is computed or
        # exported, and raise once the per-row artifacts, coverage and status are saved.
        # A producer-marked final zero settles its rollout: resume does not run it again, so it is complete and in
        # the denominator, while health still reports it as a failure and no verifier execution is recorded for it.
        rejection: Optional[BaseException] = None
        if config.require_complete:
            rejection = await asyncio.to_thread(
                lambda: (
                    _credentials_rejected_stop(store.iter_failures()) or _quota_exhausted_stop(store.iter_failures())
                )
            )
        provider_stop = rejection is not None
        if rejection is None:
            rejection = config.completion_rejection(
                expected=completion["expected"],
                results=persisted_results,
                completed=completion["settled"],
                intentionally_omitted=completion["intentionally_omitted"],
                retryable=completion["retryable"] > 0,
                made_progress=store.progress_outcomes_recorded > 0,
                unsettled_note=unsettled_masked_note(completion),
            )
        if config.disable_aggregation:
            print(
                "Skipping aggregate-metrics computation because disable_aggregation=True. "
                "Run `gym eval aggregate` after all shards finish to compute the global metrics."
            )
            aggregate_metrics_fpath = None
        elif rejection is not None and not (
            config.allow_incomplete_aggregate and not provider_stop and completion["retryable"] == 0
        ):
            # An aggregate an earlier segment left describes a different set of rows: remove it with the score.
            await asyncio.to_thread(aggregate_metrics_path_for(output_fpath).unlink, missing_ok=True)
            print(
                "Not computing aggregate metrics: the run is incomplete and require_complete is set. "
                "Resume it; the aggregate is written when the run completes."
            )
            aggregate_metrics_fpath = None
        else:
            if rejection is not None:
                # Recomputed below from this segment's rows. With none scored no aggregate is written, so an
                # earlier segment's must not stay behind.
                await asyncio.to_thread(aggregate_metrics_path_for(output_fpath).unlink, missing_ok=True)
                print(
                    "The run is incomplete and allow_incomplete_aggregate is set: the aggregate covers the scored "
                    "rows (the settled rollouts and any failures counted as zero) and is not exported. Its "
                    "denominator can be smaller than the expected rollouts, and the run stays incomplete."
                )
            print("Computing aggregate metrics")
            if config.count_failure_classes_as_zero:
                print(
                    f"Counting {len(counted)} failure row(s) as scored zeros: {config.count_failure_classes_as_zero}"
                )
            if config.count_missing_rollouts_as_zero:
                imputed = missing
                print(f"Counting {len(imputed)} materialized rollout(s) with no row as scored zeros")
                counted.extend(imputed)
            # One run never reuses a (task, rollout), so its rows need no server to tell them apart.
            await asyncio.to_thread(
                _fill_task_fields, counted, persisted_results, [config.materialized_jsonl_fpath], _routing_identity
            )
            # Appending leaves a missing early repeat behind the repeats that did land. The two
            # lists are zipped positionally downstream, so they are reordered together.
            scored_rows = persisted_results + counted
            metadata_rows = persisted_rows + counted if config.retain_results_in_memory else scored_rows
            order = sorted(range(len(scored_rows)), key=lambda i: _rollout_order_key(scored_rows[i]))
            aggregate_metrics_fpath = await self._call_aggregate_metrics(
                [scored_rows[i] for i in order],
                [metadata_rows[i] for i in order],
                output_fpath,
                raise_on_error=False,  # Write batch status before reporting aggregation failures below.
                # An incomplete run's aggregate is not exported, so no tracker shows it as the run's score. It is
                # optional, so a server that never answers cannot hold back the run's rejection.
                export=rejection is None,
                timeout_s=None if rejection is None else AGENT_COMPLETE_AGGREGATION_TIMEOUT_S,
            )

        if batch_tracker is not None and getattr(batch_tracker, "enabled", True):
            batch_tracker.write_status(
                batch_completed_rows,
                batch_failure_rows,
                # An incomplete run's optional aggregate is not the run's score: its aggregation stays pending.
                aggregate_metrics_fpath=aggregate_metrics_fpath if rejection is None else None,
                aggregation_deferred=config.disable_aggregation,
                force=True,
            )
            final_status_written = True

        if rejection is None:
            _raise_for_aggregation_errors(aggregate_metrics_fpath)
        # An incomplete run's failed aggregation stays recorded in its entries, and the rejection below is raised, so
        # the CLI still re-judges the saved answers of the incomplete run.

        expected_rollouts = completion["expected"]
        scored_rollouts = completion["successful"] - completion["unscored"] + len(counted)
        store.write_coverage(
            scored=scored_rollouts,
            failures_counted_as_zero=len(counted) - len(imputed) + completion.get("counted_zeros_in_successful", 0),
            imputed=len(imputed),
        )
        coverage = _coverage_report(
            expected_rollouts, scored_rollouts, failure_counts, failures_fpath, imputed=len(imputed)
        )
        if get_exporters() or is_metrics_exporter_active():
            failure_metrics = await asyncio.to_thread(
                _failure_export_metrics,
                [],
                lambda row: (row.get(TASK_INDEX_KEY_NAME), row.get(ROLLOUT_INDEX_KEY_NAME)),
                persisted_success_keys,
                histories=[store],
            )
            run_summary = {
                "coverage/expected": expected_rollouts,
                "coverage/scored": scored_rollouts,
                "coverage/missing": completion["missing"],
                "coverage/not_scored": expected_rollouts - scored_rollouts,
                "coverage/measured": completion["measured"],
                "coverage/masked": completion["masked"],
                "coverage/unscored": completion["unscored"],
                "coverage/failed": completion["failed"],
                "coverage/failed_masked": completion["failed_masked"],
                "coverage/omitted": completion["intentionally_omitted"],
                "coverage/not_started": completion["not_started"],
                "coverage/missing_outcomes": completion["missing"],
                "coverage/open": completion["open"],
                "coverage/failure_budget_exhausted": completion["failure_budget_exhausted"],
                **({"coverage/imputed": len(imputed)} if config.count_missing_rollouts_as_zero else {}),
                **failure_metrics,
            }
            if get_exporters():
                export_metrics(run_summary)
            # The same numbers for OTel dashboards, which read no experiment tracker.
            record_run_summary(run_summary, run_id=store.manifest.run_id)

        print(f"""Finished rollout collection! View results at:
Fully materialized inputs: {config.materialized_jsonl_fpath}
Rollouts: {output_fpath}
Aggregate metrics: {aggregate_metrics_fpath}{coverage}""")

        if rejection is not None:
            raise rejection
        return results

    async def _aggregate_entries(
        self,
        results: List[Dict],
        rows: List[Dict],
        *,
        labels: Optional[Mapping[str, str]] = None,
        timeout_s: Optional[float] = None,
    ) -> Tuple[List[Dict], Optional[Exception]]:
        """Call /aggregate_metrics on the environment server each rollout ran through.

        Rows are grouped by the environment server stamped on them at preprocessing
        (``_ng_environment_server``); a row without the stamp is grouped by the environment server
        that fronts its agent, as before, so the identity decided at dispatch is the one aggregation
        uses, across shards and resumed runs alike. Returns one entry per environment server, sorted
        by label, and the first exception raised while aggregating (failed requests keep an entry with
        empty metric collections and ``aggregation_error``). Writes nothing.

        ``labels`` maps each environment server to its entry's label. Without it the labels come from
        the servers present in ``results``, so a caller aggregating a subset of a run passes the run's
        labels to keep an entry named as the full aggregation names it. ``timeout_s`` bounds each server's
        call; one past it gets an error entry like a failed request.
        """
        if not results:
            return [], None

        server_client = self.setup_server_client()
        global_config_dict = server_client.global_config_dict
        available_servers = sorted(
            str(name)
            for name, block in global_config_dict.items()
            if isinstance(block, DictConfig) and ENVIRONMENT_SERVER_TYPE_KEY_NAME in block
        )

        # Group results by the environment server they ran through.
        servers_by_agent = environment_servers_by_agent(global_config_dict)
        server_results: Dict[str, List[Dict]] = {}
        server_rows: List[Tuple[str, Optional[str]]] = []
        for row, result in zip(rows, results):
            agent_name = (row.get(AGENT_REF_KEY_NAME) or result.get(AGENT_REF_KEY_NAME) or {}).get("name")
            server_name = row.get(NG_ENVIRONMENT_SERVER_KEY) or result.get(NG_ENVIRONMENT_SERVER_KEY)
            if not isinstance(server_name, str):
                if not agent_name:
                    continue
                server_name = environment_server_for_agent(agent_name, servers_by_agent)
            elif server_name not in available_servers:
                # Shards aggregated under a config that no longer declares the server that produced them.
                raise ValueError(
                    f"Result rows are stamped with environment server {server_name!r}, which is not in the "
                    f"running config (available: {available_servers}); aggregate with the config that produced them"
                )
            server_results.setdefault(server_name, []).append(result)
            server_rows.append((server_name, agent_name))

        # One entry per environment server, labelled by the agent it binds so metric names and
        # `agent_ref` keep today's shape. Servers that front the same agent (a session-based server and its
        # legacy_agent twin) are each labelled by their own name, whatever order their rows arrive in.
        if labels is None:
            labels = label_runs(self._server_agents(server_rows, global_config_dict))
        first_error: Optional[Exception] = None

        async def _fetch_agent_metrics(server_name: str, agent_name: str, agent_result_list: List[Dict]) -> Dict:
            nonlocal first_error
            stripped = [_metric_input_row(r) for r in agent_result_list]

            agg_response = None
            try:
                agg_request = AggregateMetricsRequest(verify_responses=stripped)
                async with asyncio.timeout(timeout_s):
                    agg_response = await server_client.post(
                        server_name=server_name,
                        url_path="/aggregate_metrics",
                        json=agg_request,
                    )
                    await raise_for_status(agg_response)
                    agg_result = AggregateMetrics.model_validate(await get_response_json(agg_response))
                    looping = looping_metrics(agent_result_list)
                    agg_result.agent_metrics.update(looping)
                    agg_result.key_metrics.update(looping)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
                logger.exception(
                    "Aggregate-metrics request failed for agent '%s'; writing a repairable error entry.",
                    agent_name,
                )
                return {
                    **_aggregation_error_entry(agent_name, exc, getattr(agg_response, "status", None)),
                    NG_ENVIRONMENT_SERVER_KEY: server_name,
                }

            agent_entry = {
                AGENT_REF_KEY_NAME: {"name": agent_name},
                NG_ENVIRONMENT_SERVER_KEY: server_name,
                "agent_metrics": agg_result.agent_metrics,
                "key_metrics": agg_result.key_metrics,
                "group_level_metrics": agg_result.group_level_metrics,
                "repeat_level_metrics": agg_result.repeat_level_metrics,
            }
            if agg_result.perf_summary is not None:
                agent_entry["perf_summary"] = agg_result.perf_summary
            return agent_entry

        all_agent_metrics: List[Dict] = []
        tasks = [
            asyncio.create_task(_fetch_agent_metrics(server_name, labels[server_name], results_list))
            for server_name, results_list in server_results.items()
        ]
        try:
            for coro in asyncio.as_completed(tasks):
                agent_entry = await coro
                all_agent_metrics.append(agent_entry)

                agent_name = agent_entry[AGENT_REF_KEY_NAME]["name"]
                if AGGREGATION_ERROR_KEY in agent_entry:
                    print(
                        f"\nAggregate metrics failed for {agent_name}:\n"
                        + json.dumps(agent_entry[AGGREGATION_ERROR_KEY], indent=4)
                    )
                    continue
                key_metrics = agent_entry.get("key_metrics", {})
                print(f"\nKey metrics for {agent_name}:\n" + json.dumps(key_metrics, indent=4))
        finally:
            # A cancelled caller takes its in-flight requests down with it.
            await _cancel_and_join(tasks)

        all_agent_metrics.sort(key=lambda entry: entry[AGENT_REF_KEY_NAME]["name"])
        return all_agent_metrics, first_error

    async def _call_aggregate_metrics(
        self,
        results: List[Dict],
        rows: List[Dict],
        output_fpath: Path,
        *,
        raise_on_error: bool = True,
        export: bool = True,
        timeout_s: Optional[float] = None,
    ) -> Optional[Path]:
        """Aggregate ``results`` per environment server and write the run's _aggregate_metrics.json.

        ``export=False`` writes the file without exporting the metrics, for an aggregate that is not the score of a
        complete run. ``timeout_s`` bounds each server's call, as in ``_aggregate_entries``.

        See ``_aggregate_entries`` for how rows are grouped. Writes a single _aggregate_metrics.json with
        one entry per environment server (same shape as the old _agent_metrics.json, plus the server
        name). Returns the file path.
        Failed requests retain an entry with empty metric collections and ``aggregation_error``.
        By default, re-raise the first original exception after saving partial metrics, preserving
        its type and traceback for direct callers such as custom evaluation drivers. Collection and
        aggregation entrypoints pass ``raise_on_error=False`` to write batch status first, then call
        ``_raise_for_aggregation_errors`` for a summary error.
        """
        if not results:
            return None

        all_agent_metrics, first_error = await self._aggregate_entries(results, rows, timeout_s=timeout_s)

        if export:
            export_metrics(flatten_aggregate_metrics(all_agent_metrics))

        # Write single file with all agents
        metrics_fpath = aggregate_metrics_path_for(output_fpath)
        metrics_fpath.write_bytes(orjson.dumps(all_agent_metrics, option=orjson.OPT_INDENT_2))

        if raise_on_error and first_error is not None:
            raise first_error

        return metrics_fpath

    def _agent_completion_plan(
        self, rows: Iterable[Mapping[str, Any]], servers_by_agent: Mapping[str, list[str]]
    ) -> Tuple[Dict[str, Set[Tuple[int, int]]], Dict[str, Dict[str, Any]]]:
        """The rollouts each agent of a run must score, and one routing sample of each agent's rows.

        ``rows`` are all of the run's materialized rows, including those a resumed run finished
        earlier. Both results are keyed by the environment server that scores the rows, as the run-wide
        aggregate groups them (``_metrics_group``), not by how a row is dispatched: a task routed to a
        server and a row naming an agent behind it are scored together, so they are one agent here.
        A sample keeps only the fields that route a row to its environment server, for
        ``_agent_complete_labels``.
        """
        keys_by_group: Dict[str, Set[Tuple[int, int]]] = {}
        samples: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            group_name = _metrics_group(row, lambda: servers_by_agent) or self._dispatch_name(row)
            keys_by_group.setdefault(group_name, set()).add((row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]))
            if group_name not in samples:
                samples[group_name] = {
                    key: row[key] for key in (AGENT_REF_KEY_NAME, NG_ENVIRONMENT_SERVER_KEY) if key in row
                }
        return keys_by_group, samples

    def _agent_complete_labels(self, samples: Mapping[str, Mapping[str, Any]]) -> Dict[str, str]:
        """The label a full aggregation of the run gives each environment server's entry (``label_runs``).

        Servers are grouped as ``_aggregate_entries`` groups them, from the config the server client
        reads, so a subset aggregation labels an entry the way the whole run does.
        """
        global_config_dict = self.setup_server_client().global_config_dict
        servers_by_agent = environment_servers_by_agent(global_config_dict)
        server_rows = [
            (server_name, (sample.get(AGENT_REF_KEY_NAME) or {}).get("name"))
            for sample in samples.values()
            if (server_name := _metrics_group(sample, lambda: servers_by_agent)) is not None
        ]
        return label_runs(self._server_agents(server_rows, global_config_dict))

    def _server_agents(
        self, server_rows: Iterable[Tuple[str, Optional[str]]], global_config_dict: DictConfig
    ) -> Dict[str, Optional[str]]:
        """The agent each environment server's entry is labelled by (``label_runs``): its first row's agent.

        A materialized row names no agent, so the environment server's own binding does. Both the run-wide
        aggregate and the completion files label their entries from this mapping.
        """
        server_agents: Dict[str, Optional[str]] = {}
        for server_name, agent_name in server_rows:
            if server_name not in server_agents:
                server_agents[server_name] = (
                    agent_name
                    if agent_name is not None
                    else self._agent_name_for_row({NG_ENVIRONMENT_SERVER_KEY: server_name}, global_config_dict)
                )
        return server_agents

    async def _write_agent_complete(
        self,
        *,
        group_name: str,
        keys: Set[Tuple[int, int]],
        output_fpath: Path,
        samples: Mapping[str, Mapping[str, Any]],
        store: RolloutStore,
        config: RolloutCollectionConfig,
    ) -> Optional[Path]:
        """Aggregate one agent whose every expected rollout is settled, and write its completion file.

        The file is written atomically beside the run's rollouts (``agent_complete_dir_for``), so a
        reader sees it whole or not at all. It holds the entry ``_call_aggregate_metrics`` gives this
        agent at the end of the run: its scored rows plus the failures the run's policy counts as zero.
        Every rollout is settled (``RolloutStore.settled``), so no resume changes the entry and no
        missing rollout is left to count. The saved-answer re-judge pass after collection can still
        grade a judge failure again; ``refresh_agent_complete_files`` then brings the file up to date.
        An aggregation failure is recorded in the file as in the run-wide aggregate, and the end of the
        run reports it.

        The agent's rows are the rows the store selects for its rollouts (the same selection the end of
        the run aggregates), whether or not the run keeps results in memory. Only the agent's own lines
        are read, in a worker thread, from the offsets the store indexed.

        The file is a side channel: any other failure here (a write error, a rollout count that does not
        add up) is logged and returns None. Raised, it would surface only when the run's tasks are
        gathered, which is before the run-wide aggregate is computed, and a run whose rollouts all
        succeeded would end without one.
        """
        # The group is an environment server; messages name its agent when the rows say which one it is.
        agent_name = (samples.get(group_name, {}).get(AGENT_REF_KEY_NAME) or {}).get("name") or group_name
        try:
            # The store's index is updated on the event loop, so it is read here and not in the worker thread.
            def agent_records(disposition: str) -> List[RolloutRecord]:
                selected = store.selected_records(disposition)
                inputs = store.inputs_for([{ROLLOUT_ID_KEY_NAME: identity} for identity, _ in selected])
                return [
                    record
                    for record, row in zip(selected.values(), inputs)
                    if (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) in keys
                ]

            # Rows are read one at a time, and only what the aggregation and the counts below read is kept: of a
            # scored row, what `/aggregate_metrics` receives; of a failed or omitted one, its identity, and the
            # metric input of a failure the run counts as zero (as at the end of the run; ``store.failures`` leaves
            # intentional omissions out). An agent's rows can be most of a run's, and a failure can carry the
            # agent's whole response.
            def aggregation_entries(records: list[RolloutRecord]) -> list[dict]:
                return [_metric_input_row(row) for row in iter_record_rows(records)]

            def failed_keys_and_counted(records: list[RolloutRecord]) -> tuple[set[tuple[int, int]], list[dict]]:
                failed, counted = set(), []
                count_as_zero = set(config.count_failure_classes_as_zero)
                for row in iter_record_rows(records):
                    failed.add((row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]))
                    if not row.get("_ng_omitted") and _counts_as_zero(row, count_as_zero):
                        counted.append(_counted_failure_row(_metric_input_row(row)))
                return failed, counted

            success_records = agent_records("success")
            other_records = agent_records("failure") + agent_records("omitted")
            results = await asyncio.to_thread(aggregation_entries, success_records)
            failed_keys, counted = await asyncio.to_thread(failed_keys_and_counted, other_records)
            scored_keys = {(r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]) for r in results}
            if scored_keys | failed_keys != keys:
                raise RuntimeError(
                    f"Agent '{agent_name}' has every expected rollout settled, but the store holds "
                    f"{len(scored_keys)} scored and {len(failed_keys)} failed of its {len(keys)} rollouts."
                )
            # A persisted result may carry no reward (an execute-only or reward-less result): it is valid and
            # stays in the output and the run-wide aggregate, but it is not a scored rollout, so the agent is
            # not announced as scored. A reward of zero is a score.
            if any(type(result.get("reward")) not in (int, float) for result in results):
                logger.info("Agent '%s' has a rollout without a reward, so it gets no completion file.", agent_name)
                return None
            # The failures the run's policy counts as zero enter the score as they do at the end of the run, with
            # their task's dataset fields.
            if counted:
                await asyncio.to_thread(
                    _fill_task_fields, counted, results, [config.materialized_jsonl_fpath], _routing_identity
                )
            rows = results + counted
            if not rows:
                logger.info(
                    "Agent '%s' has no scored rollout to aggregate, so it gets no completion file.", agent_name
                )
                return None
            # The run-wide aggregate sorts its rows by (task, rollout), and metrics over a task's first repeats
            # depend on that order. Sort the same way here, so this entry never rests on the order of the store.
            rows.sort(key=_rollout_order_key)

            entries, _ = await self._aggregate_entries(
                rows, rows, labels=self._agent_complete_labels(samples), timeout_s=AGENT_COMPLETE_AGGREGATION_TIMEOUT_S
            )
            if len(entries) != 1:
                raise RuntimeError(
                    f"Agent '{agent_name}' aggregated into {len(entries)} environment servers, expected one."
                )
            entry = entries[0]
            label = entry[AGENT_REF_KEY_NAME]["name"]
            fpath = _agent_complete_fpath(output_fpath, label)
            _atomic_write_json(
                fpath,
                {
                    "schema_version": AGENT_COMPLETE_SCHEMA_VERSION,
                    AGENT_REF_KEY_NAME: entry[AGENT_REF_KEY_NAME],
                    NG_ENVIRONMENT_SERVER_KEY: entry[NG_ENVIRONMENT_SERVER_KEY],
                    "expected_rollouts": len(keys),
                    "completed_rollouts": len(scored_keys),
                    "failed_rollouts": len(failed_keys),
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "aggregation_status": "error" if AGGREGATION_ERROR_KEY in entry else "complete",
                    "aggregate": entry,
                },
            )
        except Exception:
            logger.exception(
                "Could not write the completion file of agent '%s'; the run-wide aggregate is unaffected.",
                agent_name,
            )
            return None
        print(
            f"Agent '{label}' complete: {len(scored_keys)} of {len(keys)} rollouts scored, {len(failed_keys)} failed. "
            f"Completion file: {fpath}",
            flush=True,
        )
        return fpath

    @staticmethod
    def resolve_task_sources(examples: List[Dict], global_config_dict: DictConfig) -> None:
        """Stamp an agent_ref onto every row that carries only a task_source.

        task_source names the config instance that declared the row's dataset. Resolution is
        :func:`~nemo_gym.config.global_config.resolve_dataset_agent` — the same rules benchmark
        discovery uses, so dispatch can never disagree with the listing. Conflicting `agent:`
        pins across one instance's datasets are a hard error (rows carry only the instance
        name), as are unknown/non-routable instances; +agent_map is the disambiguator.

        Rows that already have an agent_ref are left untouched, so this is a no-op on legacy
        datasets and on already-resolved (materialized) rows. Runs before any dispatch.
        """
        legacy_routed = sum(
            1
            for row in examples
            if (row.get(AGENT_REF_KEY_NAME) or {}).get("name") is not None and row.get(TASK_SOURCE_KEY_NAME) is None
        )
        if legacy_routed:
            warnings.warn(
                f"{legacy_routed} rows routed via their baked-in agent_ref (no task_source). This "
                "legacy path is deprecated: re-collate the dataset with current Gym to produce "
                "task_source-routed rows, or re-route explicitly with +agent_map.",
                DeprecationWarning,
                stacklevel=2,
            )

        unresolved = {
            ts
            for row in examples
            if (row.get(AGENT_REF_KEY_NAME) or {}).get("name") is None
            and (ts := row.get(TASK_SOURCE_KEY_NAME)) is not None
        }
        if not unresolved:
            return

        resolution: Dict[str, str] = {}
        errors: List[str] = []
        for ts in sorted(unresolved):
            block = global_config_dict.get(ts)
            if block is None:
                close = get_close_matches(ts, list(global_config_dict.keys()), n=1)
                errors.append(
                    f"{ts!r}: not in the running config" + (f" (did you mean {close[0]!r}?)" if close else "")
                )
            elif not isinstance(block, DictConfig):
                errors.append(f"{ts!r}: not a server instance")
            elif "responses_api_agents" in block or "resources_servers" in block:
                pins = dataset_agent_pins(global_config_dict, ts)
                if len(pins) > 1:
                    errors.append(
                        f"{ts!r}: its datasets pin conflicting agents ({sorted(pins)}), which task_source "
                        f"alone cannot tell apart; pass +agent_map={{{ts}: <agent>}} to pick one"
                    )
                    continue
                try:
                    resolution[ts] = resolve_dataset_agent(global_config_dict, ts, pin=pins[0] if pins else None)
                except ConfigError as e:
                    errors.append(f"{ts!r}: {e}")
            else:
                errors.append(f"{ts!r}: instance is not an agent or resources server (datasets cannot route here)")

        if errors:
            raise ValueError("Cannot resolve task_source to an agent: " + "; ".join(errors))

        for row in examples:
            if (row.get(AGENT_REF_KEY_NAME) or {}).get("name") is None:
                ts = row.get(TASK_SOURCE_KEY_NAME)
                if ts is not None:
                    row[AGENT_REF_KEY_NAME] = {"name": resolution[ts]}

    @staticmethod
    def _validate_agent_names(examples: List[Dict], global_config_dict: DictConfig) -> None:
        """Fail before any dispatch when a row names an agent absent from the running config.

        Without this, the first bad row dies mid-collection with a raw omegaconf ConfigKeyError
        after valid rows have already been dispatched.
        """
        requested = {name for row in examples if (name := (row.get(AGENT_REF_KEY_NAME) or {}).get("name")) is not None}
        available = {
            str(name)
            for name, block in global_config_dict.items()
            if isinstance(block, DictConfig) and "responses_api_agents" in block
        }
        unknown = sorted(requested - available)
        if not unknown:
            return
        from nemo_gym.utils.text import listed_names

        instances_by_agent_type: Dict[str, List[str]] = defaultdict(list)
        for name in sorted(available):
            for agent_type in global_config_dict[name]["responses_api_agents"]:
                instances_by_agent_type[str(agent_type)].append(name)
        hints = []
        for name in unknown:
            # Naming a non-agent instance (e.g. a resources server via agent_map) is as fatal as a
            # typo: rows route by agent, and only an agent has an environment server in front of it.
            if name in global_config_dict:
                hints.append(f"{name!r} (exists but is not an agent instance)")
                continue
            if name in instances_by_agent_type:
                instances = listed_names(instances_by_agent_type[name])
                hints.append(f"{name!r} (an agent type, not an instance; use {instances})")
                continue
            close = get_close_matches(name, available, n=1)
            hints.append(f"{name!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
        raise ValueError(
            f"Rows reference agents not present in the running config: {', '.join(hints)}. "
            "Agent names (`--agent`, `agent_ref.name`) are agent instance names, the top-level keys in the config. "
            f"Agent instances in this run: {listed_names(sorted(available)) or 'none'}. "
            "Include the agent's config in the run, or re-route with +agent_map/+agent_name."
        )

    @staticmethod
    def _dispatch_name(row: dict[str, Any]) -> str:
        environment_server_name = row.get(NG_ENVIRONMENT_SERVER_KEY)
        if isinstance(environment_server_name, str):
            return environment_server_name
        return row[AGENT_REF_KEY_NAME]["name"]

    @staticmethod
    def _agent_name_for_row(
        row: dict[str, Any],
        global_config_dict: DictConfig,
    ) -> str | None:
        environment_server_name = row.get(NG_ENVIRONMENT_SERVER_KEY)
        if not isinstance(environment_server_name, str):
            return (row.get(AGENT_REF_KEY_NAME) or {}).get("name")
        environment_group = global_config_dict[environment_server_name]["environment_servers"]
        return environment_server_attributed_agent(next(iter(environment_group.values())))

    @classmethod
    def _stamp_environment_server_agent_refs(
        cls,
        examples: list[dict[str, Any]],
        global_config_dict: DictConfig,
    ) -> None:
        """Stamp compatibility-routed rows with the bound agent.

        These rows never reach ``resolve_task_sources``, so without this they carry no
        ``agent_ref`` and results, aggregate metrics and reward profiling lose the agent
        they ran on. A row that already names an agent is left alone; the name is validated
        against the environment server by ``_validate_environment_servers``. Materialized tasks are
        skipped: they carry no agent by design, and their result projection is not the
        legacy shape this key belongs to.
        """
        for row in examples:
            if NG_ENVIRONMENT_SERVER_KEY not in row or _materialized_taskset(row) is not None:
                continue
            if (row.get(AGENT_REF_KEY_NAME) or {}).get("name") is not None:
                continue
            agent_name = cls._agent_name_for_row(row, global_config_dict)
            if agent_name is not None:
                row[AGENT_REF_KEY_NAME] = {"name": agent_name}

    @classmethod
    def _validate_environment_servers(
        cls,
        examples: list[dict],
        global_config_dict: DictConfig,
    ) -> None:
        requested = {
            environment_server
            for row in examples
            if isinstance((environment_server := row.get(NG_ENVIRONMENT_SERVER_KEY)), str)
        }
        if not requested:
            return
        available = {
            str(name)
            for name, block in global_config_dict.items()
            if isinstance(block, DictConfig) and "environment_servers" in block
        }
        unknown = requested - available
        if unknown:
            raise ValueError(f"Environment servers are not present in the running config: {sorted(unknown)}")

        environment_pairings: list[dict[str, Any]] = []
        for row in examples:
            environment_server_name = row.get(NG_ENVIRONMENT_SERVER_KEY)
            if not isinstance(environment_server_name, str):
                continue
            environment_group = global_config_dict[environment_server_name]["environment_servers"]
            environment_config = next(iter(environment_group.values()))
            resources_ref = environment_config.get("resources_server")
            configured_agent = environment_server_attributed_agent(environment_config)
            server_agents = environment_server_agent_names(environment_config)
            configured_resources = resources_ref.get("name") if isinstance(resources_ref, DictConfig) else None

            row_agent = (row.get(AGENT_REF_KEY_NAME) or {}).get("name")
            task_source = row.get(TASK_SOURCE_KEY_NAME)
            if row_agent is not None and server_agents and row_agent not in server_agents:
                raise ValueError(
                    f"Row agent_ref {row_agent!r} is not an agent of environment server "
                    f"{environment_server_name!r}: {', '.join(repr(agent) for agent in server_agents)}"
                )
            if task_source is not None and configured_resources is not None and task_source != configured_resources:
                raise ValueError(
                    f"Row task_source {task_source!r} does not match environment server "
                    f"{environment_server_name!r} resources server {configured_resources!r}"
                )

            if configured_agent is not None:
                environment_pairings.append(
                    {
                        AGENT_REF_KEY_NAME: {"name": configured_agent},
                        TASK_SOURCE_KEY_NAME: configured_resources,
                        # A materialized row's taskset names the dataset entry that declares it, which the
                        # pairing guard checks the agent against (see ``_dataset_admitted_agents``).
                        **{key: row[key] for key in ("task_id", "task_input") if key in row},
                    }
                )

        cls._validate_agent_names(environment_pairings, global_config_dict)
        cls._validate_agent_pairings(environment_pairings, global_config_dict)

    @staticmethod
    def _validate_agent_pairings(examples: List[Dict], global_config_dict: DictConfig) -> None:
        """Fail before dispatch when a row points to agent incompatible with the resources server it runs on.

        The verifier's ``allowed_agents`` is read from the row's ``task_source`` and from the resources server the
        agent binds; the dataset entry that declares the rows may also name the harnesses it admits (a Harbor
        dataset's ``[gym] allowed_agents``, carried into its generated ``datasets:`` entry, whose rows route by
        taskset to an environment server that binds no resources server). That list is checked against the agent's
        own type, so a run config edited to another harness after ``gym eval run`` admitted one is refused here as
        well. A materialized row is matched to its entry by taskset, wherever the entry is declared; a flat row
        meets every entry the agent declares (see ``_dataset_admitted_agents``).
        """
        if pairing_override_enabled(global_config_dict):
            return
        routes = {
            (name, row.get(TASK_SOURCE_KEY_NAME), _materialized_taskset(row))
            for row in examples
            if (name := (row.get(AGENT_REF_KEY_NAME) or {}).get("name")) is not None
        }
        rejected: Dict[Tuple[str, str], str] = {}
        for agent, task_source, taskset in routes:
            # indexing by name is safe because we already validated the agent names
            agents = global_config_dict[agent][AGENT_SERVER_TYPE_KEY_NAME]
            if not agents:
                continue
            # this is only one agent type per agent instance and the check it elsewhere
            agent_type = str(next(iter(agents)))
            reference = OmegaConf.select(agents[agent_type], "resources_server")
            bound = reference.get("name") if isinstance(reference, DictConfig) else None
            for verifier, relation in (
                (task_source, "their task_source"),
                (bound, "the resources server it runs against"),
            ):
                allowed = allowed_agents_for(global_config_dict, verifier)
                if allowed is None or agent_type in allowed:
                    continue
                rejected[(agent, str(verifier))] = (
                    f"  - rows routed to '{agent}' run '{agent_type}', but {relation} "
                    f"'{verifier}' accepts only: {', '.join(allowed)}"
                )
            for dataset, admitted in _dataset_admitted_agents(global_config_dict, agents[agent_type], taskset):
                if agent_type in admitted:
                    continue
                rejected[(agent, f"dataset {dataset}")] = (
                    f"  - rows routed to '{agent}' run '{agent_type}', but its dataset "
                    f"'{dataset}' admits only: {', '.join(admitted)}"
                )
        if not rejected:
            return
        raise ValueError(
            "Rows would be scored by a verifier that does not accept the agent running them:\n"
            + "\n".join(line for _, line in sorted(rejected.items()))
            + "\n\nRoute these rows to an agent running one of the accepted types, or pass "
            f"--allow-unsupported-pairing (or set {ALLOW_UNSUPPORTED_PAIRING_ENV_VAR_NAME}=1) to bypass the check."
        )

    def _run_examples_with_metadata(
        self,
        examples: List[Dict],
        head_server_config: Optional[BaseServerConfig] = None,
        semaphore: Optional[Semaphore] = None,
        route_failures_to_sidecar: bool = False,
        environment_server_name: str | None = None,
        *,
        max_resident_tasks: Optional[int] = None,
        typed_outcomes: bool = False,
        validate_results: bool = False,
        on_dispatch: Optional[Callable[[Dict], None]] = None,
        on_dispatch_batch: Optional[Callable[[List[Dict]], None]] = None,
        interleave_by_agent: bool = False,
        dispatch_budget_s: Optional[float] = None,
        drain_margin_s: Optional[float] = None,
        dispatch_reservation_interval_s: float = 0.0,
        latency_tracker: Optional["DispatchLatencyTracker"] = None,
        retry_requests: bool = True,
        _max_num_tries: Optional[int] = None,
        run_timing: Optional[RunTimingReport] = None,
        record_unrouted_failures: bool = False,
        _connect_grace_s: Optional[float] = None,
        looping_assessor: LoopingAssessor | None = None,
        _groups: Optional[_GroupCancellation] = None,
    ) -> Iterator[Future]:  # pragma: no cover
        """
        Internal dispatch shared by ``run_examples`` and Gym's own collection paths.

        ``record_unrouted_failures`` returns a failed `/run` that ``route_failures_to_sidecar`` would route as a
        failure row whose ``run_error`` holds the error, so the collection writer can keep evidence of it before it
        raises the error. Other callers keep receiving the exception.

        When ``max_resident_tasks`` is set, at most that many rollout tasks are admitted
        at once. When unset, all examples are scheduled as before. The collection
        owner closes either iterator on completion, cancellation or error.

        ``dispatch_budget_s`` stops starting rows that many seconds after this call, and
        ``drain_margin_s`` stops sooner for rows that would not have time to finish. A row
        drained this way resolves to a Gym-built ``_dispatch_drained_result``.

        ``dispatch_reservation_interval_s`` spaces the ``on_dispatch_batch`` writes. The default, 0, writes once per
        event-loop turn; collection passes its configured interval.

        Identical contract to ``run_examples``, but each future resolves to a ``_CompletedRollout``
        that carries ``rollout_latency_ms`` alongside the raw ``/run`` result instead of inside it,
        so internal-only timing never has to be smuggled through (and stripped back out of) a dict
        that a direct caller of ``run_examples`` could also observe.

        ``interleave_by_agent`` is enabled by the full evaluation path. Lower-level callers retain
        the order they supplied.
        """
        server_client = self.setup_server_client(head_server_config)
        if environment_server_name is not None:
            for row in examples:
                row[NG_ENVIRONMENT_SERVER_KEY] = environment_server_name
        self._validate_environment_servers(examples, server_client.global_config_dict)
        self._stamp_environment_server_agent_refs(examples, server_client.global_config_dict)
        direct_agent_examples = [row for row in examples if NG_ENVIRONMENT_SERVER_KEY not in row]
        self.resolve_task_sources(direct_agent_examples, server_client.global_config_dict)
        self._validate_agent_names(direct_agent_examples, server_client.global_config_dict)
        self._validate_agent_pairings(direct_agent_examples, server_client.global_config_dict)
        # Resolve every agent-routed row before dispatch, so an unroutable agent fails the run instead of one future.
        if interleave_by_agent:
            examples = _round_robin_by_agent(examples)
        servers_by_agent = environment_servers_by_agent(server_client.global_config_dict)
        server_for_agent = {
            agent_name: environment_server_for_agent(agent_name, servers_by_agent)
            for agent_name in {row[AGENT_REF_KEY_NAME]["name"] for row in direct_agent_examples}
        }
        server_types = {
            str(name): str(next(iter(block[ENVIRONMENT_SERVER_TYPE_KEY_NAME])))
            for name, block in server_client.global_config_dict.items()
            if isinstance(block, DictConfig) and isinstance(block.get(ENVIRONMENT_SERVER_TYPE_KEY_NAME), DictConfig)
        }
        semaphore = semaphore or nullcontext()
        observer = driver_metrics()
        if observer is not None:
            semaphore = MeteredAdmission(semaphore, observer)
            observer.driver.offered += len(examples)
        tracker = latency_tracker if latency_tracker is not None else DispatchLatencyTracker()
        # `is not None`, not truthiness: 0.0 is a real budget that is already
        # spent, and must drain rather than disable the check.
        deadline = (time.monotonic() + dispatch_budget_s) if dispatch_budget_s is not None else None

        def drained_result() -> Optional[Dict[str, Any]]:
            # Checked after a row acquires its slot, and again when its delayed reservation is due.
            if deadline is None:
                return None
            remaining = deadline - time.monotonic()
            margin = tracker.drain_margin(drain_margin_s)
            if remaining <= 0 or (margin is not None and remaining < margin):
                return _dispatch_drained_result(remaining, margin)
            return None

        # Only rows that acquired a slot and are still within the dispatch budget are reserved. Persist the
        # reservations before releasing any request to the server.
        reservations = (
            _DispatchReservations(
                on_dispatch_batch, interval_s=dispatch_reservation_interval_s, drained=drained_result
            )
            if on_dispatch_batch is not None
            else None
        )

        async def reserve_dispatch(row: Dict) -> Optional[Dict[str, Any]]:
            if reservations is not None:
                return await reservations.reserve(row)
            if on_dispatch is not None:
                on_dispatch(row)
            return None

        async def _post_subroutine(row: Dict) -> _CompletedRollout:
            server_name = (
                self._dispatch_name(row)
                if NG_ENVIRONMENT_SERVER_KEY in row
                else server_for_agent[row[AGENT_REF_KEY_NAME]["name"]]
            )
            server_type = server_types.get(server_name)
            async with semaphore:
                # Drain check happens *after* acquiring a slot, so it sees the
                # real remaining time at the moment this task would start rather
                # than at queueing time.
                drained = drained_result()
                if drained is None:
                    drained = await reserve_dispatch(row)
                if drained is not None:
                    tracker.record_drained()
                    return _CompletedRollout(
                        row=row,
                        result=drained,
                        rollout_latency_ms=None,
                        environment_server=server_name,
                        environment_server_type=server_type,
                    )

                if is_global_aiohttp_client_request_debug_enabled():
                    print(
                        "[rollout_collection] /run dispatch "
                        f"row={json.dumps(_rollout_request_debug_summary(row), sort_keys=True)}",
                        flush=True,
                    )
                started = time.monotonic()
                started_at = time.time()
                if run_timing is not None:
                    run_timing.record_start(started)
                res = None
                stage = "request"
                attempt_errors: list[Exception] = []
                succeeded = False
                dispatch_span_context = None
                try:
                    request_body = _episode_request_body(row) if _materialized_taskset(row) else row
                    dispatch_span = (
                        _dispatch_span(row, self._dispatch_name(row), server_name=server_name)
                        if is_span_group_enabled(GymSpanGroup.ROLLOUT) and is_trace_exporter_active()
                        else nullcontext()
                    )
                    with dispatch_span as dispatch_span_context:
                        connect_deadline = time.monotonic() + (_connect_grace_s or 0.0)
                        while True:
                            try:
                                res = await server_client.post(
                                    server_name=server_name,
                                    url_path="/run",
                                    json=request_body,
                                    **({"_resend_after_disconnect": False} if not retry_requests else {}),
                                    # Observed whether or not the attempts are bounded, so a resent /run is recorded.
                                    _on_transport_failure=lambda error, _: attempt_errors.append(error),
                                    **(
                                        {"_max_num_tries": _max_num_tries, "_retry_other_errors": False}
                                        if _max_num_tries is not None
                                        else {}
                                    ),
                                )
                                break
                            except (ClientConnectorError, ConnectionTimeoutError):
                                # Every attempt so far was refused or timed out connecting, so /run was never
                                # delivered and resending it cannot start a second episode. A connection that was
                                # made keeps the strict limit.
                                if _max_num_tries is None or time.monotonic() >= connect_deadline:
                                    raise
                                if not attempt_errors or not all(
                                    is_unsent_connection_failure(error) for error in attempt_errors
                                ):
                                    raise
                                await asyncio.sleep(0.5)
                    await raise_for_status(res)
                    stage = "response"
                    result = await get_response_json(res)
                    if (typed_outcomes or validate_results) and _materialized_taskset(row) is not None:
                        stage = "result"
                        result = _native_episode_record(row, result)
                    if run_timing is not None and isinstance(result, Mapping):
                        # Classify the record collection saves, as the run health summary does.
                        episode = _materialized_taskset(row) is not None and _is_episode_response(result)
                        run_timing.record_result(
                            _episode_record(result) if episode else result, time.monotonic() - started
                        )
                    outcome = result
                    if typed_outcomes or validate_results:
                        stage = "result"
                        outcome = _normalize_rollout_outcome(row, result)
                    # Normalization sanitizes legacy fields before diagnostics
                    # can copy them back into the persisted failure envelope.
                    verification_response = _judge_failure_response(result)
                    diagnostics = _failure_diagnostics(result)
                    # Independently-measured task wall-clock (ng_perf.total_latency_ms), not derived
                    # from summed model-call/tool latencies to account for additional overhead.
                    rollout_latency_ms = (time.time() - started_at) * 1000
                    succeeded = True
                    reply_report = FailureHeader.decode(getattr(res, "headers", None))
                    resent = [error for error in attempt_errors if not is_unsent_connection_failure(error)]
                    if resent:
                        # A connection that dropped after the request may have been delivered, then /run was resent and
                        # answered. The episode may have run twice, so the row says so; the result is used as before.
                        reply_report = (reply_report or FailureReport()).merged(
                            failure_report_for(
                                NgFailureEvent(
                                    boundary=FailureBoundary.COLLECTION,
                                    failure_kind=TRANSPORT_PEER_DROP,
                                    failure_reason=(
                                        f"{len(resent)} /run attempt(s) dropped after the request may have been "
                                        f"delivered ({type(resent[0]).__name__}); it was resent and answered, so the "
                                        "episode may have run more than once"
                                    ),
                                    operation=SCORED_DESPITE_FAILURE_OPERATION,
                                )
                            )
                        )
                    return _CompletedRollout(
                        row=row,
                        result=outcome,
                        rollout_latency_ms=rollout_latency_ms,
                        verification_response=verification_response,
                        diagnostics=diagnostics,
                        environment_server=server_name,
                        environment_server_type=server_type,
                        elapsed_s=time.monotonic() - started,
                        dispatch_span_context=dispatch_span_context,
                        failure_report=reply_report,
                    )
                except Exception as e:
                    print(
                        "[rollout_collection] /run failed "
                        f"status={getattr(res, 'status', None)} "
                        f"row={json.dumps(_rollout_request_debug_summary(row), sort_keys=True)}",
                        flush=True,
                    )
                    unrouted = record_unrouted_failures and isinstance(e, _RUN_FAILURE_ERRORS)
                    if not isinstance(e, (*_RUN_FAILURE_ERRORS, InvalidRolloutResult)) or not (
                        route_failures_to_sidecar or typed_outcomes or unrouted
                    ):
                        if isinstance(e, StaleRolloutResult):
                            e.add_note(
                                "Set +route_failures_to_sidecar=true to save this stale reply as a failure "
                                "and continue independent tasks; resume to retry the unfinished task."
                            )
                        elif isinstance(e, InvalidRolloutResult):
                            e.add_note(
                                "Set +route_failures_to_sidecar=true to save this invalid reply as a failure "
                                "and continue independent tasks; fix the producer before retrying the failed task."
                            )
                        raise
                    if res is not None:
                        res.release()
                    # The status comes from the error when it carries one, and from the response
                    # when the body was the part that failed.
                    status = getattr(e, "status", None) or getattr(res, "status", None)
                    failure = _agent_request_failure_row(
                        e, status, getattr(e, "headers", None) or getattr(res, "headers", None)
                    )
                    if (
                        (typed_outcomes or validate_results)
                        and isinstance(e, (InvalidRolloutResult, orjson.JSONDecodeError))
                        and not isinstance(e, StaleRolloutResult)
                    ):
                        failure[NG_FAILURE_CLASS_KEY] = ENVIRONMENT_PROTOCOL_VIOLATION
                        failure[NG_TERMINAL_KEY] = True
                    failure_row = failure
                    failed_outcome = _failure_outcome(row, failure, stage) if typed_outcomes or unrouted else failure
                    if (
                        isinstance(failed_outcome, RolloutFailureRecord)
                        and is_unsent_connection_failure(e)
                        and all(is_unsent_connection_failure(error) for error in attempt_errors)
                    ):
                        # A connection that was never made cannot have delivered /run: every attempt failed to
                        # connect, or timed out connecting. One that connected first may have delivered it.
                        failed_outcome = failed_outcome.model_copy(update={"delivery": "not_sent"})
                    return _CompletedRollout(
                        row=row,
                        result=failed_outcome,
                        rollout_latency_ms=None,
                        diagnostics=_failure_diagnostics(failure),
                        environment_server=server_name,
                        environment_server_type=server_type,
                        elapsed_s=time.monotonic() - started,
                        dispatch_span_context=dispatch_span_context,
                        failure_report=_collection_failure_report(
                            e,
                            failure_row[NG_FAILURE_CLASS_KEY],
                            getattr(e, "headers", None) or getattr(res, "headers", None),
                        ),
                        run_error=None if route_failures_to_sidecar else e,
                        reply_failure_id=(
                            FailureHeader.decode(getattr(e, "headers", None) or getattr(res, "headers", None))
                            or FailureReport()
                        ).failure_id,
                    )
                finally:
                    # Failed and timed-out tasks inform the adaptive margin too, but only by
                    # raising it: see ``DispatchLatencyTracker.record_failure``.
                    elapsed = time.monotonic() - started
                    if succeeded:
                        tracker.record(elapsed)
                    else:
                        tracker.record_failure(elapsed)

        async def assessed_post(row: Dict) -> _CompletedRollout:
            completed = await _post_subroutine(row)
            result = completed.result
            if isinstance(result, dict) and result.get(NG_DISPATCH_DRAINED_KEY):
                return completed
            response = None
            if isinstance(result, dict):
                response = result.get("response")
            else:
                response = completed.verification_response
            if looping_assessor is not None:
                completed = replace(completed, is_looping=await looping_assessor.assess(response))
            return completed

        post = assessed_post if looping_assessor is not None else _post_subroutine

        async def observed_post(row: Dict) -> _CompletedRollout:
            # Create the inner coroutine only after the task starts: cancellation
            # before admission must not leave an unawaited request coroutine.
            return await count_resident(post(row), observer)

        # Not named post: observed_post reads that name when it runs.
        member_post = observed_post if observer is not None else post
        if _groups is not None:
            # Outermost, so a member of a cancelled group returns before its request coroutine is created.
            member_post = functools.partial(_groups.run, dispatch=member_post)
        awaitables = map(member_post, examples)
        if max_resident_tasks is not None:
            return _BoundedCompletionIterator(awaitables, max_resident_tasks=max_resident_tasks, total=len(examples))

        return _EagerCompletionIterator(awaitables, total=len(examples))

    def run_outcomes(
        self,
        examples: List[Dict],
        head_server_config: Optional[BaseServerConfig] = None,
        semaphore: Optional[Semaphore] = None,
        *,
        run_id: str | None = None,
        max_num_tries: Optional[int] = None,
        connect_grace_s: Optional[float] = None,
    ) -> _RowResultIterator:
        """Yield ``(row, completed_dict | RolloutFailureRecord)`` in completion order.

        Expected HTTP, JSON and result-shape failures become bounded records. Programming
        errors and cancellation still propagate. Call ``preprocess_examples`` first, or
        provide stable explicit rollout ids. This does not persist or retry work; a direct
        caller owns those decisions. Supply ``run_id`` to associate direct calls with
        a run, overriding any row stamp. Without it, existing row stamps are preserved;
        unstamped rows share a new invocation ID. Returned rows are invocation-owned copies;
        input rows are not modified. ``run_examples`` retains its behavior.

        A refused or dropped connection is resent without limit unless the caller bounds it. ``max_num_tries`` limits
        how often a ``/run`` whose connection was made and then dropped is sent, and ``connect_grace_s`` is how long a
        ``/run`` whose every connection was refused (so it was never delivered) keeps being resent; ``gym eval run``
        uses 2 and ``dispatch_connect_grace_s``. With a bound, the failure record's ``delivery`` can say ``not_sent``.

        On early stopping, await the iterator's ``aclose()`` to cancel and join unfinished
        client tasks, or ``aclose_and_drain()`` to also retrieve settled, unconsumed outcomes.
        Both have the same server/agent cleanup limitations documented by ``run_examples``.

        To stop one group of rollouts, such as the rollouts of one task that a GRPO trainer compares, stamp the same
        ``_ng_group_id`` (a non-empty string) on every member, and optionally the group's ``_ng_group_size``, which
        bounds its distinct rollout IDs. Gym never stamps them, and refuses inconsistent ones before any row is sent.
        The iterator's ``cancel_groups(group_ids)`` then cancels those groups' unfinished members; each still yields a
        ``RolloutFailureRecord`` with failure kind ``cancelled``, and the server/agent cleanup limits of ``aclose()``
        apply. Gym never cancels a group by itself: which groups are unusable is the caller's decision.
        """
        owner = run_id or str(uuid4())
        examples = [dict(row, **{RUN_ID_KEY: run_id or row.get(RUN_ID_KEY) or owner}) for row in examples]
        for row in examples:
            if maybe_rollout_id_from_run_body(row) is None:
                raise ValueError("run_outcomes requires rollout ids; call preprocess_examples first.")
            logical_rollout_id(row)  # Enforce the shared EpisodeId rules before any HTTP dispatch.
        _check_groups(examples)

        groups = _GroupCancellation()
        return _RowResultIterator(
            self._run_examples_with_metadata(
                examples,
                head_server_config=head_server_config,
                semaphore=semaphore,
                typed_outcomes=True,
                on_dispatch=groups.mark_sent,
                _max_num_tries=max_num_tries,
                _connect_grace_s=connect_grace_s,
                _groups=groups,
            ),
            groups=groups,
        )

    def run_examples(
        self,
        examples: List[Dict],
        head_server_config: Optional[BaseServerConfig] = None,
        semaphore: Optional[Semaphore] = None,
        route_failures_to_sidecar: bool = False,
        environment_server_name: str | None = None,
        *,
        max_resident_tasks: Optional[int] = None,
        dispatch_budget_s: Optional[float] = None,
        drain_margin_s: Optional[float] = None,
        latency_tracker: Optional["DispatchLatencyTracker"] = None,
        retry_requests: bool = True,
        enrich_results: bool = False,
        include_model_call_payloads: bool = True,
        trajectory_schema_version: Literal["1.0", "2.0"] | None = None,
        delete_model_call_capture: bool = False,
        record_output_dir: Optional[Path | str] = None,
        record_shard: Optional[str] = None,
        record_omitted_rollouts: bool = False,
        scope_rollout_ids: bool = True,
        record_sink: Optional[RecordSink] = None,
        record_staging_dir: Optional[Path | str] = None,
    ) -> _RowResultIterator:  # pragma: no cover
        """
        We provide this function as a lower level interface for running rollout collection.

        Rows are dispatched as given: task_sources are resolved and agent names validated here,
        but run-level knobs (``agent_map``, ``fan_out``, ``num_repeats``) are NOT applied — call
        ``preprocess_examples`` first if you need them.

        ``route_failures_to_sidecar`` makes a failed `/run` a failure row instead of an exception
        that ends every rollout still in flight. It defaults off because those rollouts then leave
        the score.

        ``max_resident_tasks`` limits admitted tasks and therefore concurrent requests,
        even when ``semaphore`` allows more. Admission starts when the first returned
        awaitable is awaited. None schedules all examples up front, as with
        ``asyncio.as_completed``.

        To stop early, ``await`` the returned iterator's ``aclose()``: it cancels unfinished
        rollouts and waits for their client tasks in this process to end. Cancelling an in-flight
        `/run` closes its connection; a server with ``ClientDisconnectCancellationMiddleware``
        subsequently cancels its handler. Server/agent cleanup is not awaited or acknowledged,
        depends on the agent, and may continue after return. Sandbox release is not guaranteed.
        Handed-out awaitables may return completed results or raise their exceptions, including
        ``CancelledError``; bounded awaitables first awaited after closure raise ``CancelledError``.
        The error propagates in the awaiting caller's task even without cancelling that task,
        and ``asyncio.gather`` and ``TaskGroup`` treat it as cancellation.
        Without it, abandoned rollouts keep running to completion in the background.

        To preserve completed but unconsumed work when stopping, use
        ``await completions.aclose_and_drain()`` instead. It stops admission before suspending,
        cancels and awaits unfinished client tasks, and returns settled ``(row, result)``
        futures, including failures. Consume those futures and any outcome already claimed
        by an outstanding completion waiter; an unclaimed waiter raises ``CancelledError``.
        Repeated drains return an empty list. This also works with bounded admission without
        starting more rows, and has the same server/agent cleanup limits as ``aclose()``.

        Use ``finally`` to close the iterator if collection stops early::

            completions = helper.run_examples(examples)
            try:
                for future in completions:
                    row, result = await future
                    if should_stop(row, result):
                        break
            finally:
                await completions.aclose()

        ``dispatch_budget_s`` stops starting rows that many seconds after this call, and
        ``drain_margin_s`` stops sooner for rows that would not have time to finish.

        Rows start in the order given, once the returned iterator is first consumed.

        A row that ran resolves to exactly the ``(row, result)`` pair Gym's own `/run` endpoint
        returned — no Gym-private fields are added to ``result``. A row that produced no `/run`
        result resolves to a Gym-built ``result`` carrying Gym-private fields instead: a row drained
        by the dispatch budget gets ``_ng_failure_class="cancelled"`` with the ``_ng_dispatch_drained``
        and ``_ng_no_persist`` markers, and a failed `/run` under ``route_failures_to_sidecar`` gets a
        failure row with ``_ng_failure_*`` fields.

        ``retry_requests=False`` disables automatic HTTP replay of a mutating `/run`.
        Connections that were never established can still be retried safely.
        It does not convert failures to successful result rows.

        ``trajectory_schema_version`` also applies when ``enrich_results=False``: v1 projects returned producer
        observations without reading captures or adding records; v2 retains their original qualified evidence.
        The explicit choice overrides ``model_call_capture.trajectory_schema_version`` (default v1).

        ``enrich_results`` runs :func:`enrich_run_result` on each result before it is returned, so the caller receives
        what ``ng_collect_rollouts`` records: the row's rollout identity, the captured model calls
        (``ng_model_call_capture``, with request and response bodies as the global ``model_call_payloads`` places them,
        or none when ``include_model_call_payloads`` is false),
        the standardized ``ng_trajectory`` and ``ng_perf``. Model calls are captured only when the global config
        enables ``observability_enabled``. ``delete_model_call_capture`` removes each rollout's capture file once it
        is merged and its row is saved (with ``record_staging_dir``, once the shard is published; never for a row the
        shard does not keep), or as its result is returned, and needs the payloads kept. With ``enrich_results`` the
        rows are dispatched as collection dispatches them, on copies that name this call's run: results are
        validated, and under
        ``route_failures_to_sidecar`` a failed `/run` comes back as the typed ``RolloutFailureRecord``, as
        ``run_outcomes`` returns it; rows without a rollout identity keep the plain dispatch. With ``enrich_results``
        off, results are exactly what `/run` returned.

        ``record_output_dir`` with ``record_shard`` also writes each rollout to that run folder through
        :class:`_RunRecordWriter`, as ``ng_collect_rollouts`` would: ``rollouts-<shard>.jsonl``, its failures sidecar
        with the typed failure rows collection writes, the rows as the shard's materialized inputs, its run manifest
        and its saved progress for ``gym eval status`` (omitted-rollout rows with ``record_omitted_rollouts``). It
        implies ``enrich_results``, dispatches as collection does (typed
        failure records under ``route_failures_to_sidecar``, validated results) on copies of the rows that name the
        shard's run, and the Store, the run health check and ``gym eval aggregate`` read the shard like an eval run.
        Each copy's rollout id is the row's own id (its ``_ng_rollout_id``, or ``<task>-<rollout>``) prefixed with the
        shard's run id, so the shard's model calls are captured under keys of its own; a caller that looks a capture up
        reads its key from the returned row (``maybe_rollout_id_from_run_body``).

        ``scope_rollout_ids=False`` keeps each row's own id instead, for a caller whose ids are already unique across
        calls (a trainer that tracks rollouts and token capture by the id it dispatched). Rows that would share an id
        in one call are still refused, but nothing checks across calls: a row dispatched again under an id an earlier
        call used (a step replayed under the same shard label, or a returned row fed back with its id) shares that
        call's capture file, and the later shard's records silently carry the earlier shard's model calls. It only
        applies with ``record_output_dir``: a call that records no shard already dispatches each row under its own id.

        ``record_staging_dir`` (a node-local folder, with ``record_output_dir``) writes the shard there and copies it
        into ``record_output_dir`` once: when every row has settled (written or raised), or from ``aclose()`` or
        ``aclose_and_drain()`` when the caller stops early. A row awaited after an early close is then written into the
        published shard, as without staging. Until publishing, ``record_output_dir`` keeps whatever an earlier call
        left under the same label, ``gym eval status`` there shows no progress for this shard, and ``record_sink``
        receives nothing: it gets the shard's records, in write order, once they are published, so a call another call
        of the same label replaced delivers none. A failed copy, or a sink error at publishing, raises from the
        awaitable of the last row to settle, or from ``aclose()``/``aclose_and_drain()`` (whose drained outcomes are
        then not returned); a failed copy leaves the label without a shard and names the staging folder that still
        holds it. A caller that neither awaits every row nor closes the iterator leaves the shard in staging.

        ``gym eval run`` with
        ``+input_jsonl_fpath=<dir>/rollouts-<shard>_materialized_inputs.jsonl +output_jsonl_fpath=<dir>/rollouts-<shard>.jsonl
        +resume_from_cache=true`` resumes a shard and runs only what it still lacks.

        ``record_sink`` receives each record the shard writer appends, right after it is written, as ``(kind,
        record)``: ``kind`` is ``"rollout"`` for the rollouts file, ``"failure"`` for a typed failure row (with the
        model calls and agent observations captured before the failure, which the returned ``RolloutFailureRecord``
        leaves out) and ``"omitted"`` for an omitted-rollout row; ``record`` is the line as written, read back. A caller
        that keeps its own copy of the records (a database, a table store) gets the same lines as the shard. It runs
        on the event loop before the row's result is returned, so it should hand slow work off; an exception it raises
        is raised from that row's awaitable, after the record is already in the shard. It is called, not awaited, so a
        coroutine function is refused. ``kind`` names the file the record is in, not its score: a failure row marked
        ``_ng_failure_counts_as_zero`` still counts as the model's 0, so a copy that leaves failures out of its scores
        must keep those. Reopening a shard replaces its files but not what the sink already received: a caller that
        replays a step under the same label replaces its own copy of that label's records, and each record's
        ``_ng_run_id`` names the call that wrote it. It needs ``record_output_dir``.
        """
        if record_output_dir is not None and not record_shard:
            raise ValueError("record_output_dir needs a record_shard label naming this call's shard")
        if record_sink is not None and record_output_dir is None:
            raise ValueError("record_sink receives the records a shard writes, so it needs record_output_dir")
        if inspect.iscoroutinefunction(record_sink) or inspect.iscoroutinefunction(
            getattr(record_sink, "__call__", None)
        ):
            raise TypeError("record_sink is called, not awaited: pass a plain function that hands slow work off")
        if record_staging_dir is not None and record_output_dir is None:
            raise ValueError("record_staging_dir stages a recorded shard and needs record_output_dir")
        enrich_results = enrich_results or record_output_dir is not None
        if delete_model_call_capture and not include_model_call_payloads:
            raise ValueError("delete_model_call_capture would drop the bodies include_model_call_payloads=False keeps")
        enrich = None
        if enrich_results:
            global_config = self.setup_server_client(head_server_config).global_config_dict
            capture_dirs = model_call_capture_dirs_from_config(global_config)
            observability_enabled = observability_enabled_from_config(global_config)
            model_call_payloads = model_call_payloads_from_config(global_config)
            if delete_model_call_capture and model_call_payloads != "inline":
                raise ValueError("delete_model_call_capture needs model_call_payloads: inline")
            row_media = row_media_from_config(global_config)
            # Only a recorded shard's rows reference media, possibly in the capture's blob directory; the results
            # returned to the caller keep theirs inline.
            if delete_model_call_capture and row_media != "inline" and record_output_dir is not None:
                raise ValueError("delete_model_call_capture with record_output_dir needs row_media: inline")

            async def enrich(completed: _CompletedRollout) -> None:
                options = dict(
                    capture_dirs=capture_dirs,
                    observability_enabled=observability_enabled,
                    include_payloads=include_model_call_payloads,
                    model_call_payloads=model_call_payloads,
                    delete_capture=delete_model_call_capture,
                    trajectory_schema_version=trajectory_schema_version
                    or ModelCallCaptureConfig.model_validate(
                        global_config.get("model_call_capture") or {}
                    ).trajectory_schema_version,
                )
                if writer is None:
                    await _enrich_returned_result(
                        completed.row, completed.result, completed.rollout_latency_ms, **options
                    )
                    return
                # The shard holds what collection would store: the stamped record, or the typed failure row for a
                # failed /run, with the same enrichment, so the Store and the health check read it like an eval run.
                record = _shard_record(
                    completed,
                    run_id=writer.run_id,
                    global_config=global_config,
                    agent_name=self._agent_name_for_row(completed.row, global_config),
                )
                snapshot = await _enrich_run_result(
                    completed.row, record, rollout_latency_ms=completed.rollout_latency_ms, **options
                )
                if not bool(global_config.get(TOKEN_IDS_IN_ALL_TRAJECTORY_FIELDS_KEY_NAME, False)):
                    strip_duplicate_token_metadata(record)
                _reflect_enrichment(completed.result, record)
                if row_media == "reference":
                    # Only the shard's row references its media; the returned result keeps it inline. A staged
                    # shard's blobs still go to their final place (the capture dir, or beside the run folder's
                    # rollouts file) as each row is written, so its published rows name blobs that are there.
                    record = dict(record)
                    await _reference_rollout_row_media(record, capture_dirs, writer.rollouts_fpath)
                # Deleted only once the row is saved: never for a row the shard does not keep, and for a staged row
                # only when its shard is published.
                if writer.write(record) is not None and snapshot is not None:
                    if writer.staged:
                        writer.delete_capture_on_publish(snapshot)
                    else:
                        await asyncio.to_thread(clear_model_call_capture_after_snapshot, snapshot)

        else:
            returned_schema = trajectory_schema_version

            async def enrich(completed: _CompletedRollout) -> None:
                # Raw producer evidence stays qualified until the caller-facing boundary.
                # Choosing a wire version does not opt into capture reads or enrichment.
                nonlocal returned_schema
                envelopes = _returned_observation_envelopes(completed.result)
                if not any(
                    isinstance(container.get(key), dict) and container[key].get("schema_version") == "2.0"
                    for container, trajectory_key, bundle_key in envelopes
                    for key in (trajectory_key, bundle_key)
                ):
                    return
                if returned_schema is None:
                    global_config = self.setup_server_client(head_server_config).global_config_dict
                    returned_schema = ModelCallCaptureConfig.model_validate(
                        global_config.get("model_call_capture") or {}
                    ).trajectory_schema_version
                if returned_schema == "2.0":
                    return
                for container, trajectory_key, bundle_key in envelopes:
                    trajectory, bundle = container.get(trajectory_key), container.get(bundle_key)
                    if trajectory is not None and not isinstance(trajectory, dict):
                        continue
                    if bundle is not None and not isinstance(bundle, dict):
                        continue
                    try:
                        projected, projected_bundle = project_result_v1(trajectory or {}, bundle)
                    except (AttributeError, KeyError, TypeError, ValueError):
                        # Keep malformed producer evidence intact, as raw dispatch did.
                        continue
                    if trajectory_key in container and trajectory is not None:
                        container[trajectory_key] = projected
                    if bundle_key in container and projected_bundle is not None:
                        container[bundle_key] = projected_bundle

        dispatched = examples
        run_id = None
        if record_output_dir is not None:
            # Recording needs the indices every reader keys on. Refuse before any existing shard is replaced.
            for index, row in enumerate(examples):
                missing = [key for key in (TASK_INDEX_KEY_NAME, ROLLOUT_INDEX_KEY_NAME) if key not in row]
                if missing:
                    raise ValueError(f"Recording row {index} is missing required fields: {', '.join(missing)}")
        if enrich_results and all(maybe_rollout_id_from_run_body(row) is not None for row in examples):
            # Enriched or recorded, the rows are dispatched as collection dispatches: typed failure records under
            # route_failures_to_sidecar and validated results, on copies that all name this call's run (a row reused
            # from an earlier run included), so a recorded shard's records check against its manifest. The caller's
            # rows are not modified. Rows without a rollout identity keep the plain dispatch and its legacy rows.
            run_id = uuid4().hex
            dispatched = [
                dict(row, **{RUN_ID_KEY: run_id, ATTEMPT_INDEX_KEY_NAME: row.get(ATTEMPT_INDEX_KEY_NAME, 0)})
                for row in examples
            ]
            if record_output_dir is not None:
                # A scoped shard names its rollouts within its run, so its capture keys are its own; unscoped, the
                # caller's ids are used as they are. Either way, two rows in this call that come to the same id (a row
                # fed back as `<earlier run>.0` beside a new `0`) would share capture files and one manifest identity:
                # refused before dispatch and before the shard is replaced.
                sources: Dict[str, Tuple[int, str]] = {}
                for index, (row, copy) in enumerate(zip(examples, dispatched)):
                    scoped = copy[ROLLOUT_ID_KEY_NAME] = (
                        _shard_rollout_id(row, run_id) if scope_rollout_ids else logical_rollout_id(dict(row))
                    )
                    check_rollout_id_length(scoped)  # the run-id prefix makes a long id longer
                    if scoped in sources:
                        first, source = sources[scoped]
                        raise ValueError(
                            f"Recording rows {first} and {index} (rollout ids {source!r} and "
                            f"{logical_rollout_id(dict(row))!r}) would share one rollout in this shard; give each row "
                            "its own _ng_rollout_id, or its own task and rollout indices"
                        )
                    sources[scoped] = (index, logical_rollout_id(dict(row)))
        completions = self._run_examples_with_metadata(
            dispatched,
            head_server_config=head_server_config,
            semaphore=semaphore,
            route_failures_to_sidecar=route_failures_to_sidecar,
            environment_server_name=environment_server_name,
            max_resident_tasks=max_resident_tasks,
            dispatch_budget_s=dispatch_budget_s,
            drain_margin_s=drain_margin_s,
            latency_tracker=latency_tracker,
            **({"retry_requests": False} if not retry_requests else {}),
            **({"typed_outcomes": route_failures_to_sidecar, "validate_results": True} if run_id is not None else {}),
        )
        # Opened last, once the options, the config and the rows are known good, because opening replaces the shard.
        writer = None
        if record_output_dir is not None:
            # The shard's status members, as collection names them: the agent, or the Environment Server a row
            # is routed to.
            status_rows = []
            for row in dispatched:
                status_row = _batch_status_row(row, {})
                if AGENT_REF_KEY_NAME not in status_row:
                    status_row[AGENT_REF_KEY_NAME] = {"name": self._dispatch_name(row)}
                status_rows.append(status_row)
            writer = _RunRecordWriter(
                record_output_dir,
                record_shard,
                record_omitted_rollouts=record_omitted_rollouts,
                rows=dispatched,
                run_id=run_id,
                status_rows=status_rows,
                global_config=global_config,
                sink=record_sink,
                staging_dir=record_staging_dir,
            )
        return _RowResultIterator(
            completions,
            enrich=enrich,
            on_close=writer.close if writer else None,
            on_settled=writer.row_settled if writer else None,
        )

    def setup_server_client(self, head_server_config: Optional[BaseServerConfig] = None) -> ServerClient:
        """Return a client for the head server, reusing the cached one when the helper opted in.

        Without opt-in, every call fetches the configuration from the head server again.
        An opted-in helper keeps one client and fetches again only when the head config differs from the cached one.
        Build a new helper after the configuration behind the same head changes.
        """
        if not self.reuse_server_client:
            return setup_server_client_utils(head_server_config)
        if self._cached_server_client is None or head_server_config != self._cached_head_server_config:
            client = setup_server_client_utils(head_server_config)
            head_snapshot = head_server_config.model_copy(deep=True) if head_server_config is not None else None
            self._cached_server_client = client
            self._cached_head_server_config = head_snapshot
        return self._cached_server_client


class RolloutAggregationConfig(RunHealthConfig, BaseNeMoGymCLIConfig):
    """
    Aggregate metrics across rollout shards produced by `gym eval run --no-serve +disable_aggregation=true`.

    Reads every JSONL file matching `input_glob`, computes aggregate metrics by POSTing to each
    agent server's `/aggregate_metrics` endpoint over the global union of records, and writes a
    single `<output_jsonl_fpath stem>_aggregate_metrics.json` next to the rollouts. By default
    also concatenates all shards into `output_jsonl_fpath`.

    Examples:

    ```bash
    gym eval aggregate \
        "+config_paths=[benchmarks/aime24/config.yaml,responses_api_models/vllm_model/configs/vllm_model.yaml]" \
        +input_glob='results/rollouts-rs*-chunk*.jsonl' \
        +output_jsonl_fpath=results/rollouts.jsonl
    ```
    """

    retry_terminal_timeouts: bool = Field(
        default=False,
        description="Accepted for compatibility. Managed runs use their saved policy; legacy coverage is unknown.",
    )
    input_glob: str = Field(
        description=(
            "Glob pattern or comma-separated list of glob patterns matching the rollout shards "
            "to aggregate (e.g. 'results/rollouts-rs*-chunk*.jsonl' or "
            "'results/run1/rollouts.jsonl,results/run2/rollouts.jsonl'). Whitespace around "
            "commas is stripped. Duplicate matches across patterns are deduplicated."
        )
    )
    output_jsonl_fpath: str = Field(
        description=(
            "Path used to derive the aggregate-metrics output location "
            "('<stem>_aggregate_metrics.json' beside the resolved output, preserving unambiguous legacy "
            "alias companions) and, when merge_shards=True, the merged-rollouts file. Metrics-only output "
            "through a file symlink cannot replace an existing target's reports unless it is the only input."
        ),
    )
    batch_manifest_fpath: Optional[str] = Field(
        default=None,
        description=(
            "Optional Eval Factory batch_manifest.json. Gym validates it and refreshes the sibling "
            "batch_status.json after aggregation."
        ),
    )
    materialized_inputs_jsonl_fpath: Optional[str] = Field(
        default=None,
        description=(
            "Full materialized-inputs JSONL used to validate a batch manifest. Defaults to the standard "
            "sibling derived from output_jsonl_fpath."
        ),
    )
    merge_shards: bool = Field(
        default=True,
        description=(
            "Concatenate the matched shard JSONLs into output_jsonl_fpath alongside the metrics file, and list "
            "them in '<stem>_sources.json', which `gym eval health-check` reads for a merged 'rollouts.jsonl'. "
            "output_jsonl_fpath may be a shard only when it is the only one, reached through its own directory (not a "
            "file link from elsewhere), and then nothing is listed."
        ),
    )
    count_failure_classes_as_zero: List[str] = Field(
        default_factory=list,
        description=(
            "Failure classes from the failures sidecar to count in aggregate metrics, e.g. "
            "['agent_run_error'], so a failed rollout lands in the denominator. A row that carries "
            "no reward is scored zero for the metrics only; no artifact is changed. Each shard's "
            "sidecar matches the canonical class or saved original legacy producer class and "
            "is read against that shard's own rows, so runs on different environment "
            "servers that reuse task indices do not hide each other's failures."
        ),
    )
    count_missing_rollouts_as_zero: bool = Field(
        default=False,
        description=(
            "Count a materialized rollout that produced no row at all as a zero, checking each "
            "shard against its own rows, materialized inputs and failures sidecar, so runs on "
            "different environment servers that reuse task indices do not hide each other's lost "
            "rollouts. A rollout another shard landed or recorded for the same environment server "
            "is not counted. Same contract as the "
            "collection-time flag, including that a recorded failure is never counted here and "
            "the same metric-hook limitation."
        ),
    )
    disable_health_check: bool = Field(
        default=False,
        description="Skip post-aggregation rollout quality verification and report writing.",
    )
    health_check_workers: Optional[int] = Field(
        default=None,
        ge=1,
        description="Number of rollout-health worker processes (defaults to min(cpus, 8)).",
    )
    health_check_ignored_checks: List[str] = Field(
        default_factory=list,
        description="Health-check IDs to exclude from execution and verdict derivation.",
    )

    @field_validator("health_check_ignored_checks", mode="before")
    @classmethod
    def _validate_health_check_ignored_checks(cls, value):
        return _normalize_health_check_ignored_checks(value)


def loads_jsonl_line(raw, fpath, line_no: int):
    """Parse one JSONL line, raising a clean `ConfigError` (naming file + line) on malformed JSON."""
    try:
        return orjson.loads(raw)
    except orjson.JSONDecodeError as e:
        raise ConfigError(f"Malformed JSON in '{fpath}' at line {line_no}: {e}") from e


def _expand_input_glob(input_glob: str) -> List[str]:
    """Expand a glob-or-comma-separated-globs string into a sorted, deduplicated list of paths.

    Examples:
      'results/rollouts.jsonl' -> ['results/rollouts.jsonl'] (if it exists)
      'a/*.jsonl, b/*.jsonl'   -> matches of both patterns, deduplicated
    """
    patterns = [p.strip() for p in input_glob.split(",") if p.strip()]
    seen: Dict[Path, str] = {}  # source identity includes its companion recovery files
    for pattern in patterns:
        for path in sorted(glob_module.glob(pattern)):
            resolved = resolve_rollout_path(Path(path), read_only=True)
            if (
                resolved.stem.endswith(("_attempts", "_failures", "_materialized_inputs"))
                and not manifest_path_for(resolved).exists()
            ):
                # Broad shard globs must not score recovery artifacts as results.
                continue
            identity = resolved.resolve()
            if (
                identity in seen
                and Path(seen[identity]) != identity
                and resolved != identity
                and str(resolved) != seen[identity]
            ):
                raise ConfigError(
                    f"Multiple legacy companion layouts refer to the same output: {seen[identity]}, {resolved}"
                )
            if identity not in seen or resolved != identity:
                # A permitted legacy alias owns the only companion files; keep
                # that spelling when the glob also includes its bare target.
                seen[identity] = str(resolved)
    return list(seen.values())


class RolloutAggregationHelper(BaseModel):
    async def run_from_config(self, config: RolloutAggregationConfig) -> Optional[Path]:
        input_paths = _expand_input_glob(config.input_glob)
        if not input_paths:
            raise ConfigPathNotFoundError(f"No shards matched input_glob={config.input_glob!r}")
        # Readers and writers must agree before creating any companions. Keep
        # unambiguous legacy alias layouts, but reject competing companion sets.
        given_fpath = Path(config.output_jsonl_fpath)
        output_fpath = resolve_rollout_path(given_fpath, read_only=True)
        if (
            not config.merge_shards
            and output_fpath != given_fpath.parent.resolve() / given_fpath.name
            and output_fpath.exists()
            and {Path(path).resolve() for path in input_paths} != {output_fpath}
        ):
            raise ConfigError(
                f"Metrics-only aggregation through {given_fpath} would replace metrics of {output_fpath}; "
                "pass that path itself or a new output path. Saved artifacts were not changed."
            )
        # Metrics-only aggregation may target the source basename. Its report
        # must not replace the collector's run-specific completion snapshot.
        report_path = coverage_path_for(
            output_fpath if config.merge_shards else output_fpath.with_stem(output_fpath.stem + "_aggregate")
        )
        if config.merge_shards:
            sources = {
                artifact
                for path in input_paths
                for artifact in (
                    Path(path),
                    manifest_path_for(Path(path)),
                    journal_path_for(Path(path)),
                    materialized_path_for(Path(path)),
                    failures_path_for(Path(path)),
                    coverage_path_for(Path(path)),
                    resubmit_offset_path_for(Path(path)),
                )
            }
            if any(
                output_fpath.resolve() == source.resolve()
                or (output_fpath.exists() and source.exists() and output_fpath.samefile(source))
                for source in sources
            ):
                raise ConfigError(
                    f"Merged output {given_fpath} is one of the shards input_glob matched, or another source "
                    "rollout artifact or its recovery files, and merging would replace it. Merge into another path, "
                    "or set merge_shards=false to recompute metrics in place."
                )
            # A merged projection cannot inherit another run's recovery history.
            # Inspect both names when the destination is a symlink to a saved run.
            for target in {output_fpath, output_fpath.resolve()}:
                for companion in (
                    manifest_path_for(target),
                    journal_path_for(target),
                    materialized_path_for(target),
                    failures_path_for(target),
                ):
                    if companion.exists() or companion.is_symlink():
                        raise ConfigError(
                            f"Merged output has existing recovery artifacts ({companion}); "
                            "choose a new output path to preserve the saved run."
                        )
        for source in input_paths:
            for artifact in (
                Path(source),
                manifest_path_for(Path(source)),
                journal_path_for(Path(source)),
                materialized_path_for(Path(source)),
                failures_path_for(Path(source)),
                coverage_path_for(Path(source)),
                resubmit_offset_path_for(Path(source)),
            ):
                if report_path.resolve() == artifact.resolve() or (
                    report_path.exists() and artifact.exists() and report_path.samefile(artifact)
                ):
                    raise ConfigError(
                        "Aggregate coverage must not overwrite source rollout artifacts; choose a new output path."
                    )
        print(f"Aggregating {len(input_paths)} shard(s):")
        for p in input_paths:
            print(f"  - {p}")

        results: List[Dict] = []
        histories: List[RolloutStore] = []
        health_histories: Dict[Path, Optional[RolloutStore]] = {}
        legacy_paths: List[Path] = []
        legacy_results: List[Dict] = []
        history_results: Dict[str, List[Dict]] = {}
        shard_keys: Dict[str, set] = {}
        run_ids: set[str] = set()
        # Each shard's size and SHA-256 as read, for the merged file's shard list to name.
        shard_digests: Dict[str, Tuple[int, str]] = {}
        # Rows that reference row media, with the directory of the file they were read from.
        media_rows: list[tuple[dict[str, Any], Path]] = []
        for shard_path in input_paths:
            shard = Path(shard_path)
            history = RolloutStore.read(
                shard, import_legacy=False, retry_terminal_timeouts=config.retry_terminal_timeouts
            )
            health_histories[shard] = history
            if history is not None:
                if history.manifest.run_id in run_ids:
                    raise ConfigError("The same run was supplied through multiple shard paths.")
                run_ids.add(history.manifest.run_id)
                histories.append(history)
                # Imported legacy rows can lack a run tag. The merged projection
                # must still retain the source run's identity for health checks.
                selected = history_results[history.manifest.run_id] = [
                    row | {RUN_ID_KEY: history.manifest.run_id} for row in history.selected("success")
                ]
                results.extend(selected)
                media_rows.extend((row, history.output.parent) for row in selected if NG_ROW_MEDIA_KEY in row)
                with open(shard_path, "rb") as f:
                    sha256 = hashlib.file_digest(f, "sha256").hexdigest()
                    shard_digests[shard_path] = (f.tell(), sha256)
                continue
            legacy_paths.append(shard)
            keys = shard_keys[str(shard)] = set()
            digest = hashlib.sha256()
            with open(shard_path, "rb") as f:
                for line_no, line in enumerate(f, 1):
                    digest.update(line)
                    line = line.strip()
                    if not line:
                        continue
                    result = loads_jsonl_line(line, shard_path, line_no)
                    keys.add((result.get(TASK_INDEX_KEY_NAME), result.get(ROLLOUT_INDEX_KEY_NAME)))
                    results.append(result)
                    legacy_results.append(result)
                    if NG_ROW_MEDIA_KEY in result:
                        media_rows.append((result, shard.parent))
                shard_digests[shard_path] = (f.tell(), digest.hexdigest())
        print(f"Loaded {len(results)} rollout record(s) from {len(input_paths)} shard(s)")

        # Sort for deterministic aggregation ordering (matches run_from_config's post-collection sort)
        results.sort(key=lambda r: (r.get(TASK_INDEX_KEY_NAME), r.get(ROLLOUT_INDEX_KEY_NAME)))

        output_fpath.parent.mkdir(parents=True, exist_ok=True)

        failures_fpaths = [failures_path_for(path) for path in legacy_paths]
        latest_failure_rows = _latest_failure_rows(failures_fpaths)
        batch_tracker = None
        if config.batch_manifest_fpath:
            materialized_fpath = (
                Path(config.materialized_inputs_jsonl_fpath)
                if config.materialized_inputs_jsonl_fpath
                else output_fpath.with_stem(output_fpath.stem + "_materialized_inputs").with_suffix(".jsonl")
            )
            if not materialized_fpath.exists():
                raise ConfigPathNotFoundError(
                    f"Materialized inputs not found at '{materialized_fpath}'. Pass "
                    "+materialized_inputs_jsonl_fpath=<path> when aggregating a batch from shards."
                )
            with materialized_fpath.open("rb") as materialized_file:
                materialized_rows = [orjson.loads(line) for line in materialized_file if line.strip()]
            batch_tracker = BatchStatusTracker(Path(config.batch_manifest_fpath), materialized_rows)
            batch_agent_refs = {
                (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]): row[AGENT_REF_KEY_NAME]
                for row in materialized_rows
            }
            batch_completed_rows = [_batch_status_row(row, batch_agent_refs) for row in results]
            batch_failure_rows = [_batch_status_row(row, batch_agent_refs) for row in latest_failure_rows.values()]
            for history in histories:
                batch_failure_rows.extend(_batch_status_row(row, batch_agent_refs) for row in history.failures())
            batch_tracker.write_status(batch_completed_rows, batch_failure_rows, force=True)

        if config.merge_shards:
            from nemo_gym.rollouts.rollout_health import write_aggregation_sources

            print(f"Merging shards into {output_fpath}")
            # The merged rows have none of the shards' failures or inventories, so a recheck of this directory reads
            # the shards. Their list names what was read from them and the merged contents, and is written before
            # those take their place. A symlinked output keeps its link, and the merged rows replace its target.
            merged_fpath = output_fpath.resolve()
            # A row that keeps its media beside its shard (row_media: reference without a capture dir) names it
            # relative to the shard's directory, so its blobs are linked beside the merged file before it names them.
            for row, shard_dir in media_rows:
                link_row_media(row, shard_dir, merged_fpath.parent)
            # Replacing a merged file keeps its mode, as writing through it did.
            prior_mode = merged_fpath.stat().st_mode & 0o7777 if merged_fpath.exists() else None
            # Created anew under a name no one can guess, and owner-only while it takes an existing output's rows,
            # so it never grants more than that output does. A new output keeps the default creation mode.
            merging_fpath = merged_fpath.with_name(f".{merged_fpath.name}.{secrets.token_hex(8)}.merging")
            fd = os.open(
                merging_fpath, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600 if prior_mode is not None else 0o666
            )
            try:
                with os.fdopen(fd, "wb") as out:
                    for r in results:
                        out.write(orjson.dumps(r) + b"\n")
                    out.flush()
                    os.fsync(out.fileno())
                if prior_mode is not None:
                    os.chmod(merging_fpath, prior_mode)
                # A merge never replaces one of its shards (checked above), so it always lists them.
                write_aggregation_sources(
                    output_fpath, [(Path(path), *shard_digests[path]) for path in input_paths], merging_fpath
                )
                # Readers indexed against the old file must detect replacement rather than read rewritten bytes
                # at stale offsets, so the merged rows replace it instead of rewriting it. If they never land, the
                # list names contents that are not there, and a recheck refuses until the aggregation is rerun.
                merging_fpath.replace(merged_fpath)
            finally:
                merging_fpath.unlink(missing_ok=True)

        # `_call_aggregate_metrics` groups by the `_ng_environment_server` stamp, falling back to
        # AGENT_REF_KEY_NAME; result rows carry both from the run that produced them.
        helper = RolloutCollectionHelper()

        @functools.cache
        def servers_by_agent() -> Mapping[str, list[str]]:
            # With nothing to score and nothing to count, only the coverage report keys rollouts, and an
            # agent's name does for that: the head server is reached for scoring alone.
            if not (results or config.count_failure_classes_as_zero or config.count_missing_rollouts_as_zero):
                return {}
            return environment_servers_by_agent(helper.setup_server_client().global_config_dict)

        def group(row: Mapping[str, Any]) -> Optional[str]:
            return _metrics_group(row, servers_by_agent)

        # Each shard is checked against its own rows and its own sidecar, and rollouts are keyed by
        # the server that scores them: separate runs number their tasks from 0, so one run's row must
        # not hide another run's failed or lost rollout. A rollout another shard landed for the same
        # server is still not counted, and of the attempts recorded for one rollout the last stands.
        latest_failures: Dict[tuple, Dict[str, Any]] = {}
        for path, failures_fpath in zip(legacy_paths, failures_fpaths):
            for key, row in _latest_failure_rows([failures_fpath]).items():
                if key not in shard_keys[str(path)]:
                    latest_failures[_identity_key(row, group)] = row
        result_ids = (
            {_identity_key(r, group) for r in legacy_results}
            if latest_failures or config.count_missing_rollouts_as_zero
            else set()
        )
        wanted = set(config.count_failure_classes_as_zero)
        # A row that names no agent and no server cannot reach any server's metrics; it stays a dropped one.
        counted = [
            _counted_failure_row(row)
            for identity, row in latest_failures.items()
            if identity not in result_ids and _counts_as_zero(row, wanted) and _routing_identity(row) is not None
        ]
        if config.count_failure_classes_as_zero or counted:
            print(f"Counting {len(counted)} failure row(s) as scored zeros: {config.count_failure_classes_as_zero}")
        materialized_fpaths = [materialized_path_for(path) for path in legacy_paths]
        missing: List[Dict[str, Any]] = []
        if config.count_missing_rollouts_as_zero:
            accounted = result_ids | set(latest_failures)
            for path, materialized_fpath, failures_fpath in zip(legacy_paths, materialized_fpaths, failures_fpaths):
                for zero in _missing_rollout_rows_counted_as_zero(
                    [materialized_fpath], [failures_fpath], set(shard_keys[str(path)])
                ):
                    if _identity_key(zero, group) not in accounted:
                        accounted.add(_identity_key(zero, group))
                        missing.append(zero)
            counted.extend(missing)
        if counted:
            _fill_task_fields(counted, legacy_results, materialized_fpaths, group)

        legacy_counted_ids = {_identity_key(row, group) for row in counted}
        for history in histories:
            added = _counted_failure_rows(history.failures(), config.count_failure_classes_as_zero)
            if config.count_missing_rollouts_as_zero:
                imputed = _missing_rollout_rows_counted_as_zero(
                    [materialized_path_for(history.output)], [], set(), history=history
                )
                missing.extend(imputed)
                added.extend(imputed)
            _fill_task_fields(
                added,
                history_results[history.manifest.run_id],
                [materialized_path_for(history.output)],
                _routing_identity,
            )
            counted.extend(added)

        if config.count_failure_classes_as_zero:
            print(
                f"Counting {len(counted) - len(missing)} failure row(s) as scored zeros: "
                f"{config.count_failure_classes_as_zero}"
            )
        if config.count_missing_rollouts_as_zero:
            print(f"Counting {len(missing)} materialized rollout(s) with no row as scored zeros")
        scored = sorted(results + counted, key=_rollout_order_key)
        incomplete = incomplete_run_export_error(output_fpath) is not None
        aggregate_metrics_fpath = await helper._call_aggregate_metrics(
            scored,
            scored,
            output_fpath,
            raise_on_error=False,
            # A strict run that is still incomplete, re-aggregated after its saved answers were graded again, is not
            # exported and its optional aggregate cannot hang the caller, as at collection.
            export=not incomplete,
            timeout_s=AGENT_COMPLETE_AGGREGATION_TIMEOUT_S if incomplete else None,
        )
        if batch_tracker is not None:
            batch_tracker.write_status(
                batch_completed_rows,
                batch_failure_rows,
                aggregate_metrics_fpath=aggregate_metrics_fpath if not incomplete else None,
                force=True,
            )
        else:
            _refresh_shard_status_aggregation(
                input_paths, aggregate_metrics_fpath, scored_rows=scored, incomplete=incomplete
            )

        _raise_for_aggregation_errors(aggregate_metrics_fpath)

        # The shards' own sidecars say which rollouts never made it into the files just scored.
        dropped = Counter(
            row.get(NG_FAILURE_CLASS_KEY) or "unknown"
            for identity, row in latest_failures.items()
            if identity not in result_ids and identity not in legacy_counted_ids
        )
        dropped.update(
            row[NG_FAILURE_CLASS_KEY]
            for history in histories
            for row in history.failures()
            if not _counts_as_zero(row, wanted)
        )
        components = [history.coverage() for history in histories]
        inventory_known = not legacy_paths
        masked_rollouts = sum(
            bool(row.get(MASK_SAMPLE_KEY)) and type(row.get("reward")) in (int, float) for row in results
        )
        unscored_rollouts = sum(type(row.get("reward")) not in (int, float) for row in results)
        scored_rollouts = len(results) - unscored_rollouts + len(counted)
        completion = {
            "schema_version": 1,
            "expected": sum(c["expected"] for c in components) if inventory_known else None,
            "successful": len(results),
            "measured": len(results) - masked_rollouts - unscored_rollouts,
            "masked": masked_rollouts,
            "unscored": unscored_rollouts,
            "failed": sum(c["failed"] for c in components) if inventory_known else None,
            "failed_final": sum(c["failed_final"] for c in components) if inventory_known else None,
            "failed_masked": sum(c["failed_masked"] for c in components) if inventory_known else None,
            "failed_not_final": sum(c["failed_not_final"] for c in components) if inventory_known else None,
            "failed_by_class": dict(sum((Counter(c["failed_by_class"]) for c in components), Counter()))
            if inventory_known
            else None,
            "intentionally_omitted": sum(c["intentionally_omitted"] for c in components) if inventory_known else None,
            "not_started": sum(c["not_started"] for c in components) if inventory_known else None,
            "missing": sum(c["missing"] for c in components) if inventory_known else None,
            "open": sum(c["open"] for c in components) if inventory_known else None,
            "failure_budget_exhausted": sum(c["failure_budget_exhausted"] for c in components)
            if inventory_known
            else None,
            "masked_exhausted": sum(c.get("masked_exhausted", 0) for c in components) if inventory_known else None,
            "max_rollout_attempts": components[0]["max_rollout_attempts"]
            if components and len({c["max_rollout_attempts"] for c in components}) == 1
            else None,
            "retry_terminal_timeouts": components[0]["retry_terminal_timeouts"]
            if inventory_known and components and len({c["retry_terminal_timeouts"] for c in components}) == 1
            else None,
            "complete": inventory_known and all(c["complete"] for c in components),
            "coverage_known": inventory_known,
            "scored": scored_rollouts,
            "failures_counted_as_zero": len(counted)
            - len(missing)
            + sum(c.get("counted_zeros_in_successful", 0) for c in components),
            "counted_zero_kinds": dict(sum((Counter(c.get("counted_zero_kinds", {})) for c in components), Counter())),
            "imputed": len(missing),
            "shards": components,
            "shards_without_inventory": [str(path) for path in legacy_paths],
        }
        atomic_write_json(report_path, completion)
        if not inventory_known:
            print(
                "Completion coverage is unknown for legacy shards without validated attempt history; "
                "scores may be partial."
            )
        coverage = _coverage_report(
            completion["expected"] if inventory_known else scored_rollouts + sum(dropped.values()),
            scored_rollouts,
            dropped,
            "the shards' _failures.jsonl sidecars",
            imputed=len(missing),
        )
        if inventory_known:
            coverage += (
                f"\nCoverage: {completion['successful']} completed "
                f"({completion['measured']} measured, {completion['masked']} masked, {completion['unscored']} unscored), "
                f"{completion['failed']} failed ({completion['failed_masked']} masked, not scored as zero), "
                f"{completion['intentionally_omitted']} intentionally omitted, "
                f"{completion['not_started']} not started, {completion['missing']} missing outcomes; "
                f"{completion['open']} open (no final result). "
                f"Details: {report_path}"
            )
        if get_exporters() or is_metrics_exporter_active():
            failure_metrics = await asyncio.to_thread(
                _failure_export_metrics,
                failures_fpaths,
                lambda row: _identity_key(row, group),
                {_identity_key(r, group) for r in results} if failures_fpaths else set(),
                histories=histories,
            )
            metrics = {
                **failure_metrics,
                "coverage/scored": scored_rollouts,
                "coverage/known": int(inventory_known),
                **({"coverage/imputed": len(missing)} if config.count_missing_rollouts_as_zero else {}),
                "coverage/measured": completion["measured"],
                "coverage/masked": completion["masked"],
                "coverage/unscored": completion["unscored"],
            }
            if inventory_known:
                metrics["coverage/expected"] = completion["expected"]
                metrics["coverage/missing"] = completion["missing"]
                metrics["coverage/not_scored"] = completion["expected"] - scored_rollouts
                metrics["coverage/failed"] = completion["failed"]
                metrics["coverage/failed_masked"] = completion["failed_masked"]
                metrics["coverage/omitted"] = completion["intentionally_omitted"]
                metrics["coverage/not_started"] = completion["not_started"]
                metrics["coverage/missing_outcomes"] = completion["missing"]
                metrics["coverage/open"] = completion["open"]
                metrics["coverage/failure_budget_exhausted"] = completion["failure_budget_exhausted"]
            if get_exporters():
                export_metrics(metrics)
            # Only a single shard with attempt history has a run id of its own; a legacy shard has none.
            single = len(input_paths) == 1 and len(histories) == 1
            record_run_summary(metrics, run_id=histories[0].manifest.run_id if single else None)

        print(f"""Finished rollout aggregation! View results at:
Merged rollouts: {output_fpath if config.merge_shards else "<not merged>"}
Aggregate metrics: {aggregate_metrics_fpath}{coverage}""")

        if not config.disable_health_check:
            from nemo_gym.rollouts.rollout_health import (
                format_health_report,
                run_health_checks,
            )

            try:
                health_result = await asyncio.to_thread(
                    run_health_checks,
                    # Keep each shard's identity, failure history and saved retry policy.
                    [Path(path) for path in input_paths],
                    run_coverage=components if inventory_known else None,
                    source_histories=health_histories,
                    output_dir=output_fpath.parent,
                    workers=config.health_check_workers,
                    ignored_checks=config.health_check_ignored_checks,
                    limits=config.run_health_limits,
                )
            except Exception:
                logger.exception(
                    "Rollout health checks failed after aggregation; aggregate artifacts are still available."
                )
            else:
                print(format_health_report(health_result))
                export_run_health_timeouts(health_result)

        return aggregate_metrics_fpath


# Backward-compatibility shims (CLI refactor): these CLI entry points moved to `nemo_gym.cli.eval`.
# Re-exported lazily to avoid a circular import; accessing them emits a DeprecationWarning.
from nemo_gym._moved_paths import moved_names_getattr  # noqa: E402
from nemo_gym.utils.compat import moved_attr_getter  # noqa: E402


_moved_cli_entry_points = moved_attr_getter(
    __name__,
    {
        "collect_rollouts": "nemo_gym.cli.eval",
        "aggregate_rollouts": "nemo_gym.cli.eval",
    },
)
# Names that moved to other modules stay importable from here until their removal release; see nemo_gym/_moved_paths.py.
_moved_names = moved_names_getattr(__name__)


def __getattr__(name: str) -> Any:
    try:
        return _moved_names(name)
    except AttributeError:
        return _moved_cli_entry_points(name)
