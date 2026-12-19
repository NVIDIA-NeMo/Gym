# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import gc
import json
import os
import pickle
import shutil
import signal
import sys
import time
import warnings
import weakref
from asyncio import Future
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest
import uvicorn
import yaml
from aiohttp import (
    ClientConnectorError,
    ClientPayloadError,
    ClientResponseError,
    ClientSession,
    ClientTimeout,
    ConnectionTimeoutError,
    ServerDisconnectedError,
)
from anyio import CancelScope
from omegaconf import DictConfig, OmegaConf
from pydantic import ValidationError

import nemo_gym.cli.eval
import nemo_gym.client.http_client
import nemo_gym.models.token_capture.delivery
import nemo_gym.rollouts.batch_status
import nemo_gym.rollouts.rollout_collection
import nemo_gym.rollouts.rollout_perf
import nemo_gym.rollouts.rollout_store
import nemo_gym.rollouts.trajectory_builder
import nemo_gym.server_runtime.base_server
from nemo_gym.artifacts.rollout_rows import (
    NG_DISPATCH_DRAINED_KEY,
    NG_FAILURE_CLASS_KEY,
    NG_NO_PERSIST_KEY,
    _rollout_for_export,
)
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import (
    AmbiguousEnvironmentServerError,
    BaseServerConfig,
    ConfigError,
    ConfigPathNotFoundError,
)
from nemo_gym.config.global_config import (
    AGENT_REF_KEY_NAME,
    ATTEMPT_INDEX_KEY_NAME,
    ROLLOUT_ID_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    SKIP_TOKEN_CAPTURE_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    TASK_SOURCE_KEY_NAME,
    TASKSET_STAMP_KEY_NAME,
)
from nemo_gym.core.episode_context import maybe_rollout_id_from_run_body
from nemo_gym.core.episode_types import BaseEpisodeRequest, EpisodeId
from nemo_gym.core.failure_kinds import CANCELLED, KILL_SHAPED, PROVIDER_OOM_KILLED
from nemo_gym.core.failure_records import FailureBoundary, FailureReport, SandboxFailureDetails
from nemo_gym.core.failure_transport import FailureReportRow
from nemo_gym.core.responses_api_types import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.core.typed_exceptions import NgFailureEvent, failure_report_for
from nemo_gym.eval.rollout_reverification import RolloutReverificationConfig, _is_judge_failure
from nemo_gym.metrics.reward_profile import compute_aggregate_metrics, compute_subset_metrics
from nemo_gym.models.token_capture.config import TokenCaptureConfig
from nemo_gym.models.token_capture.consumer import clear_token_captures_for_rollouts
from nemo_gym.models.token_capture.delivery import (
    MASK_SAMPLE_KEY,
    TOKEN_CAPTURE_KEY,
    capture_build_can_retire,
    finalize_rollout_token_capture,
    retire_rollout_token_capture,
    rollout_carries_token_ids,
)
from nemo_gym.models.token_capture.protocols import LineageResolution, TokenCaptureSnapshot
from nemo_gym.models.token_capture.records import ParentResolutionStatus, TokenEntry, stamp_lineage
from nemo_gym.models.token_capture.store import TokenCaptureStore
from nemo_gym.rollouts.batch_status import observe_materialized_rows
from nemo_gym.rollouts.health.types import RunHealthLimits
from nemo_gym.rollouts.rollout_collection import (
    _DEFAULT_MAX_ROLLOUT_ATTEMPTS,
    AGENT_REQUEST_FAILED_FAILURE_CLASS,
    AGENT_RUN_ERROR_FAILURE_CLASS,
    AGGREGATION_ERROR_KEY,
    ENVIRONMENT_SERVER_FAILURE_CLASS,
    NG_AGENT_OBSERVATIONS_KEY,
    NG_DATASET_DIGEST_KEY,
    NG_DIGEST_KEY,
    NG_ENVIRONMENT_SERVER_KEY,
    NG_FAILURE_COUNTS_AS_ZERO_KEY,
    NG_FAILURE_JUDGE_ERROR_KEY,
    NG_FAILURE_MAX_ATTEMPTS_KEY,
    NG_OMITTED_ROLLOUT_KEY,
    NG_RESULT_TYPE_KEY,
    NG_TERMINAL_KEY,
    NG_TRAJECTORY_KEY,
    NG_UNROUTED_RUN_ERROR_KEY,
    PROVENANCE_KEYS,
    E2ERolloutCollectionConfig,
    RolloutAggregationConfig,
    RolloutAggregationHelper,
    RolloutCollectionConfig,
    RolloutCollectionHelper,
    _CompletedRollout,
    _counted_failure_row,
    _episode_request_body,
    _expand_input_glob,
    _failure_export_metrics,
    _failure_rows_counted_as_zero,
    _failures_path_for,
    _final_zero_failure_rows,
    _get_max_rollout_attempts,
    _masking_step_metrics,
    _missing_rollout_rows_counted_as_zero,
    _rollout_order_key,
    _rollout_request_debug_summary,
    _round_robin_by_agent,
    get_max_rollout_attempts,
    is_omitted_rollout_row,
    is_terminal_failure,
    loads_jsonl_line,
    refresh_agent_complete_files,
)
from nemo_gym.rollouts.rollout_health import health_check_run_dir
from nemo_gym.rollouts.rollout_perf import NG_PERF_KEY, DispatchLatencyTracker, _attach_ng_perf, _build_ng_perf
from nemo_gym.rollouts.rollout_records import prepare_append as _drop_truncated_tail
from nemo_gym.rollouts.rollout_recovery import manifest_path_for, matches_failure_class
from nemo_gym.rollouts.trajectory_builder import (
    _attach_trajectory_record,
    _build_trajectory_record,
    _trajectory_identity,
)
from nemo_gym.server_runtime.base_resources_server import AggregateMetrics, AggregateMetricsRequest
from nemo_gym.server_runtime.request_handling.disconnect import ClientDisconnectCancellationMiddleware
from nemo_gym.telemetry.gym_metrics import ROLLOUT_COMPLETED_INSTRUMENT
from nemo_gym.trajectory.trajectory_record import NG_AGENT_SANDBOX_OBSERVATION_KEY, SandboxObservation
from nemo_gym.utils.path_utils import aggregation_sources_path_for, failures_path_for, materialized_path_for

# Not from a telemetry test module: its module-level importorskip would skip this whole module without the OTel SDK.
from tests.unit_tests.telemetry.in_memory_meter import collected_metrics  # noqa: F401 - fixture


def _environment_server_config() -> DictConfig:
    return OmegaConf.create(
        {
            "swe": {
                "resources_servers": {
                    "swebench_pro": {
                        "allowed_agents": ["hermes_agent"],
                    }
                }
            },
            "hermes": {
                "responses_api_agents": {
                    "hermes_agent": {
                        "resources_server": {"type": "resources_servers", "name": "swe"},
                    }
                }
            },
            "environment": {
                "environment_servers": {
                    "single_agent": {
                        "agent_server": {"type": "responses_api_agents", "name": "hermes"},
                        "resources_server": {"type": "resources_servers", "name": "swe"},
                    }
                }
            },
        }
    )


class _StubLineageStore:
    """Satisfy the normal custom-sink contract in collector-only tests."""

    async def resolve(self, rollout_id: str, request_items: list[dict], *, identity=None) -> LineageResolution:
        return LineageResolution(ParentResolutionStatus.ROOT)

    def is_process_shared(self) -> bool:
        return True

    async def close(self) -> None:
        pass


@pytest.fixture
def empty_global_config(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    get_global_config_dict = MagicMock(return_value={})
    monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_global_config_dict", get_global_config_dict)
    # Collector-only tests replace dispatch, but still supply the running
    # configuration used by the manifest. No head-server HTTP is needed here.
    client = SimpleNamespace(
        global_config_dict=OmegaConf.create(
            {
                name: {"responses_api_agents": {"impl": {}}}
                for name in ("agent", "my_agent", "my agent name", "agent_a", "agent_b", "a")
            }
        )
    )
    monkeypatch.setattr(
        nemo_gym.rollouts.rollout_collection, "setup_server_client_utils", lambda *args, **kwargs: client
    )
    return get_global_config_dict


class FakeResponse:
    """The parts of aiohttp's ClientResponse that the rollout dispatcher touches."""

    def __init__(self, status: int, payload: dict | None = None) -> None:
        self.status = status
        self.ok = 200 <= status < 300
        self.payload = payload
        self.released = False

    def release(self) -> None:
        self.released = True

    async def read(self) -> bytes:
        return orjson.dumps(self.payload)


def _guarded_replies(replies: list) -> Callable[..., Awaitable]:
    """A transport side effect that returns `replies` in order and fails the test on any request past them.

    `AsyncMock(side_effect=list)` raises StopAsyncIteration when the list runs out, which the request retry loop
    treats as a failed attempt and retries, so an unexpected extra request would hang instead of failing.
    """
    remaining = list(replies)

    async def send(*_args, **_kwargs):
        if not remaining:
            pytest.fail(f"unexpected extra request after {len(replies)} expected")
        reply = remaining.pop(0)
        if isinstance(reply, BaseException):
            raise reply  # As AsyncMock does for an exception in its side_effect list.
        return reply

    return send


def http_error(status: int, message: str = "boom", body: bytes | None = None) -> ClientResponseError:
    request_info = SimpleNamespace(method="POST", url="http://agent/run", real_url="http://agent/run")
    error = ClientResponseError(request_info=request_info, history=(), status=status, message=message)
    if body is not None:
        error.response_content = body
    return error


def install_fake_server_client(
    monkeypatch: pytest.MonkeyPatch, post: AsyncMock, *, agent_names: tuple[str, ...] = ()
) -> MagicMock:
    """Route every dispatcher HTTP call through `post` and unwrap FakeResponse."""
    server_client = MagicMock()
    server_client.post = post
    server_client.global_config_dict = OmegaConf.create(
        {
            "my_agent": {"responses_api_agents": {"impl": {}}},
            "my_environment_server": {"environment_servers": {"legacy_agent": {"agent_server": {"name": "my_agent"}}}},
        }
    )
    if agent_names:
        server_client.global_config_dict = OmegaConf.create(
            {
                key: value
                for agent in agent_names
                for key, value in (
                    (agent, {"responses_api_agents": {"impl": {}}}),
                    (
                        f"{agent}_environment_server",
                        {"environment_servers": {"legacy_agent": {"agent_server": {"name": agent}}}},
                    ),
                )
            }
        )
    monkeypatch.setattr(
        nemo_gym.rollouts.rollout_collection, "setup_server_client_utils", lambda *args, **kwargs: server_client
    )

    async def raise_for_status(response: FakeResponse) -> None:
        if not response.ok:
            raise http_error(response.status)

    async def get_response_json(response: FakeResponse) -> dict | None:
        return response.payload

    monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", raise_for_status)
    monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_response_json", get_response_json)
    return server_client


def replace_limit_file(fpath: Path, text: str) -> None:
    """Replace ``num_samples_in_parallel_file`` in one step, so that no read of it sees a half-written file."""
    staged = fpath.with_name(f"{fpath.name}.staged")
    staged.write_text(text, encoding="utf-8")
    staged.replace(fpath)


def failing_row(task_index: int = 7) -> dict:
    return {
        AGENT_REF_KEY_NAME: {"name": "my_agent"},
        TASK_INDEX_KEY_NAME: task_index,
        ROLLOUT_INDEX_KEY_NAME: 0,
        "responses_create_params": {"input": []},
    }


_JUDGE_429_ERROR = "ClientResponseError: 429, message='Too Many Requests', url='http://judge/v1/responses'"
_JUDGE_EVENT_ID = "8e1e8ee1162d4c0e8da0375ac330609d"  # pragma: allowlist secret
_JUDGE_429_EVENT_ID = "6d9285465af04e71acdd4dc75811275c"  # pragma: allowlist secret
# The failure report #5072's judge_failsafe attaches for a judge HTTP 429, as its code at 5d964f492 produces it:
# the judge-owned failure, and the 429 it was caused by.
_JUDGE_429_REPORT = {
    "_ng_failure_events": {
        _JUDGE_EVENT_ID: {
            "event_id": _JUDGE_EVENT_ID,
            "boundary": "resources_server",
            "exception_type": "nemo_gym.verification.judge.JudgeCallFailed",
            "failure_reason": _JUDGE_429_ERROR,
            "failure_kind": "judge_failed",
            "operation": "judge.request",
            "stage": "verification",
            "foreign_error": {
                "exception_type": "aiohttp.client_exceptions.ClientResponseError",
                "message": "Too Many Requests",
                "http_status": 429,
            },
            "cause_id": _JUDGE_429_EVENT_ID,
        },
        _JUDGE_429_EVENT_ID: {
            "event_id": _JUDGE_429_EVENT_ID,
            "exception_type": "aiohttp.client_exceptions.ClientResponseError",
            "failure_reason": "",
            "http_status": 429,
        },
    },
    "_ng_failure_id": _JUDGE_EVENT_ID,
}


def typed_judge_failure_result() -> dict:
    """judge_failsafe's verify result for a judge 429 with #5072's failure report.

    The kind stays judge_failed; the 429 is on the report's cause, not in the kind.
    """
    return {
        "reward": 0.0,
        "mask_sample": True,
        "failure_kind": "judge_failed",
        "failure_reason": _JUDGE_429_ERROR,
        "instance_config": {"mask_sample": True},
        "response": {"id": "resp-1", "output": [{"type": "message", "content": "the policy's answer"}]},
        NG_FAILURE_CLASS_KEY: "judge_failed",
        NG_FAILURE_JUDGE_ERROR_KEY: _JUDGE_429_ERROR,
        **_JUDGE_429_REPORT,
    }


@pytest.fixture
def driver_metric_reader(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("opentelemetry.sdk.metrics")
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    from nemo_gym.telemetry import setup

    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    monkeypatch.setattr(
        setup, "_TELEMETRY_HANDLE", SimpleNamespace(is_exporting=True, meter=provider.get_meter("recovery"))
    )
    monkeypatch.setattr(setup, "_METRICS_EXPORTING", True)
    monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "_record_rollout_health", lambda *args: None)

    def collected():
        data = reader.get_metrics_data()
        return {
            metric.name: list(metric.data.data_points)
            for resource in (data.resource_metrics if data is not None else ())
            for scope in resource.scope_metrics
            for metric in scope.metrics
        }

    yield collected
    provider.shutdown()


class TestResentRunIsRecorded:
    """A /run that dropped after it may have been delivered, was resent, and answered is recorded on the saved row."""

    async def _collect(self, tmp_path, monkeypatch, empty_global_config, errors: list) -> list[dict]:
        source = tmp_path / "input.jsonl"
        source.write_text(json.dumps(failing_row(0)) + "\n")
        output = tmp_path / "output.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(source),
            output_jsonl_fpath=str(output),
            route_failures_to_sidecar=True,
            upload_rollouts=False,
            disable_aggregation=True,
            disable_health_check=True,
            num_samples_in_parallel=1,
        )

        async def post(*, _on_transport_failure=None, **kwargs):
            for error in errors:
                _on_transport_failure(error, True)  # the client reports each dropped attempt, then resends
            return FakeResponse(200, {"response": {"output": []}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "_record_rollout_health", lambda *args: None)
        await RolloutCollectionHelper().run_from_config(config)
        return [json.loads(line) for line in output.read_text().splitlines()]

    @staticmethod
    def _recorded(row: dict) -> list[dict]:
        return [
            event
            for event in (row.get("_ng_failure_events") or {}).values()
            if event.get("operation") == "scored_despite_failure"
        ]

    async def test_a_dropped_connection_that_was_resent_leaves_an_event_on_the_row(
        self, tmp_path, monkeypatch, empty_global_config
    ):
        from aiohttp import ServerDisconnectedError

        [row] = await self._collect(tmp_path, monkeypatch, empty_global_config, [ServerDisconnectedError()])

        # The result is as before, and the row says it may have run twice.
        assert row["reward"] == 1.0 and row.get("_ng_failure_id") is None
        (event,) = self._recorded(row)
        assert (event["boundary"], event["failure_kind"]) == ("collection", "transport_peer_drop")
        assert (
            "may have run more than once" in event["failure_reason"]
            and "ServerDisconnectedError" in event["failure_reason"]
        )

    async def test_a_refused_connection_that_was_retried_is_routine_and_not_recorded(
        self, tmp_path, monkeypatch, empty_global_config
    ):
        from tests.unit_tests.rollouts.test_rollout_recovery import _refused_connection

        [row] = await self._collect(tmp_path, monkeypatch, empty_global_config, [_refused_connection()])

        assert row["reward"] == 1.0
        assert self._recorded(row) == []

    async def test_a_run_that_was_not_resent_is_not_recorded(self, tmp_path, monkeypatch, empty_global_config):
        [row] = await self._collect(tmp_path, monkeypatch, empty_global_config, [])

        assert self._recorded(row) == []

    @pytest.mark.parametrize("dropped", [True, False])
    async def test_a_shard_recorded_without_an_attempt_bound_still_records_a_resend(
        self, tmp_path, monkeypatch, empty_global_config, dropped
    ):
        from aiohttp import ServerDisconnectedError

        from tests.unit_tests.rollouts.test_rollout_recovery import _refused_connection

        async def post(*, _on_transport_failure=None, **kwargs):
            # run_examples sets no attempt bound, so the client's own retries do the resending.
            assert "_max_num_tries" not in kwargs
            _on_transport_failure(ServerDisconnectedError() if dropped else _refused_connection(), True)
            return FakeResponse(200, {"response": {"output": []}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "_record_rollout_health", lambda *args: None)
        [future] = list(
            RolloutCollectionHelper().run_examples(
                [failing_row(0)], record_output_dir=tmp_path, record_shard="shard", route_failures_to_sidecar=True
            )
        )
        _, result = await future

        saved = [json.loads(line) for line in (tmp_path / "rollouts-shard.jsonl").read_text().splitlines()]
        assert [r["reward"] for r in saved] == [result["reward"]] == [1.0]
        events = [
            e
            for e in (saved[0].get("_ng_failure_events") or {}).values()
            if e.get("operation") == "scored_despite_failure"
        ]
        assert [e["failure_kind"] for e in events] == (["transport_peer_drop"] if dropped else [])
        assert saved[0].get("_ng_failure_id") is None

    async def test_an_unbounded_dispatch_that_dropped_after_connecting_is_not_reported_as_not_sent(
        self, tmp_path, monkeypatch, empty_global_config
    ):
        """A connection that dropped before the final refusal may have delivered /run, so the row says so."""
        from aiohttp import ServerDisconnectedError

        from tests.unit_tests.rollouts.test_rollout_recovery import _refused_connection

        async def post(*, _on_transport_failure=None, **kwargs):
            assert "_max_num_tries" not in kwargs  # run_examples sets no attempt bound
            _on_transport_failure(ServerDisconnectedError(), True)  # connected, then dropped
            refused = _refused_connection()
            _on_transport_failure(refused, True)  # every later attempt was refused
            raise refused

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "_record_rollout_health", lambda *args: None)
        [future] = list(
            RolloutCollectionHelper().run_examples(
                [failing_row(0)], record_output_dir=tmp_path, record_shard="shard", route_failures_to_sidecar=True
            )
        )
        await future

        failures = [json.loads(line) for line in (tmp_path / "rollouts-shard_failures.jsonl").read_text().splitlines()]
        # Before the callback was always installed, nothing was recorded here and this read "not_sent".
        assert [f["_ng_failure_record"]["delivery"] for f in failures] == ["possibly_delivered"]


class TestRecoveryDriverMetrics:
    @pytest.mark.parametrize("max_resident_tasks", [None, 2])
    async def test_only_new_persisted_outcomes_are_measured_on_resume(
        self, tmp_path, monkeypatch, empty_global_config, driver_metric_reader, max_resident_tasks
    ):
        from nemo_gym.telemetry import observer

        source = tmp_path / "input.jsonl"
        source.write_text("".join(json.dumps(failing_row(i)) + "\n" for i in range(4)))
        output = tmp_path / "output.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(source),
            output_jsonl_fpath=str(output),
            route_failures_to_sidecar=True,
            upload_rollouts=False,
            disable_aggregation=True,
            disable_health_check=True,
            num_samples_in_parallel=1,
            max_resident_rollout_tasks=max_resident_tasks,
            dispatch_reservation_interval_s=0.0,
        )
        calls = Counter()

        async def post(
            server_name,
            url_path,
            json,
            *,
            _resend_after_disconnect=True,
            _max_num_tries,
            _retry_other_errors,
            _on_transport_failure,
        ):
            # One bounded resend of a connection lost before any reply; every other failure is raised at once.
            assert (_resend_after_disconnect, _max_num_tries, _retry_other_errors) == (True, 2, False)
            index = json[TASK_INDEX_KEY_NAME]
            calls[index] += 1
            if index == 1 and calls[index] == 1:
                return FakeResponse(
                    200,
                    {
                        "_ng_failure_class": "provider_unavailable",
                        "failure_kind": "provider_unavailable",
                        "failure_reason": "provider unavailable",
                        "response": {"output": []},
                    },
                )
            if index == 2:
                return FakeResponse(200, {"_ng_no_persist": True, "_ng_no_result": True})
            return FakeResponse(200, {"response": {"output": []}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        async with observer.observe_event_loop("driver"):
            helper = RolloutCollectionHelper()
            await helper.run_from_config(config)
            first = driver_metric_reader()
            assert first[observer.DRIVER_WRITE_BYTES_INSTRUMENT][0].count == 4
            assert first[observer.ROLLOUT_OUTPUT_ITEMS_INSTRUMENT][0].count == 2
            saved = output.read_bytes()
            await helper.run_from_config(config.model_copy(update={"resume_from_cache": True}))
            exported = driver_metric_reader()
            assert output.read_bytes().startswith(saved)
            assert calls == {0: 1, 1: 2, 2: 1, 3: 1}
            sizes = exported[observer.DRIVER_WRITE_BYTES_INSTRUMENT][0]
            assert sizes.count == 5
            assert sizes.sum == output.stat().st_size + failures_path_for(output).stat().st_size
            assert exported[observer.DRIVER_WRITE_DURATION_INSTRUMENT][0].count == 5
            assert exported[observer.DRIVER_MATERIALIZE_INSTRUMENT][0].count == 1
            assert exported[observer.ROLLOUT_OUTPUT_ITEMS_INSTRUMENT][0].count == 3
            assert exported[observer.DRIVER_OFFERED_INSTRUMENT][0].value == 5
            assert exported[observer.DRIVER_ACTIVE_INSTRUMENT][0].value == 0
            assert exported[observer.DRIVER_RESIDENT_INSTRUMENT][0].value == 0

    @pytest.mark.parametrize("max_resident_tasks", [None, 2])
    async def test_closing_dispatch_clears_live_counts(self, monkeypatch, driver_metric_reader, max_resident_tasks):
        from nemo_gym.telemetry import observer

        started = asyncio.Event()

        async def post(**kwargs):
            started.set()
            await asyncio.Event().wait()

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        async with observer.observe_event_loop("driver"):
            iterator = RolloutCollectionHelper()._run_examples_with_metadata(
                [failing_row(i) for i in range(3)],
                semaphore=asyncio.Semaphore(1),
                max_resident_tasks=max_resident_tasks,
            )
            consumer = asyncio.create_task(next(iterator))
            await asyncio.wait_for(started.wait(), timeout=2)
            during = driver_metric_reader()
            assert during[observer.DRIVER_ACTIVE_INSTRUMENT][0].value == 1
            assert during[observer.DRIVER_RESIDENT_INSTRUMENT][0].value == (max_resident_tasks or 3)
            await iterator.aclose()
            with pytest.raises(asyncio.CancelledError):
                await consumer
            after = driver_metric_reader()
            assert after[observer.DRIVER_ACTIVE_INSTRUMENT][0].value == 0
            assert after[observer.DRIVER_RESIDENT_INSTRUMENT][0].value == 0


class TestLoadsJsonlLine:
    def test_parses_valid_line(self) -> None:
        assert loads_jsonl_line('{"a": 1}', "f.jsonl", 1) == {"a": 1}

    def test_capture_rollout_id_does_not_replace_semantic_trajectory_identity(self) -> None:
        row = {
            ROLLOUT_ID_KEY_NAME: "capture-physical-1",
            TASK_INDEX_KEY_NAME: 7,
            ROLLOUT_INDEX_KEY_NAME: 0,
            "trajectory_identity": {
                "task_id": "task-logical",
                "rollout_id": "rollout-logical",
            },
        }

        assert _trajectory_identity(row) == ("task-logical", "rollout-logical")

    def test_malformed_line_raises_config_error_with_location(self) -> None:
        with pytest.raises(ConfigError, match=r"Malformed JSON in 'f.jsonl' at line 3"):
            loads_jsonl_line("{not json", "f.jsonl", 3)


class TestUploadRolloutsDeprecation:
    BASE = {"input_jsonl_fpath": "in.jsonl", "output_jsonl_fpath": "out.jsonl"}

    def test_defaults_to_true(self) -> None:
        assert RolloutCollectionConfig.model_validate(self.BASE).upload_rollouts

    def test_deprecated_key_maps_and_warns(self) -> None:
        with pytest.warns(DeprecationWarning, match="upload_rollouts_to_wandb"):
            config = RolloutCollectionConfig.model_validate({**self.BASE, "upload_rollouts_to_wandb": False})

        assert not config.upload_rollouts

    def test_new_key_wins_over_the_deprecated_one(self) -> None:
        with pytest.warns(DeprecationWarning):
            config = RolloutCollectionConfig.model_validate(
                {**self.BASE, "upload_rollouts_to_wandb": False, "upload_rollouts": True}
            )

        assert config.upload_rollouts

    def test_new_key_alone_does_not_warn(self, recwarn) -> None:
        config = RolloutCollectionConfig.model_validate({**self.BASE, "upload_rollouts": False})

        assert not config.upload_rollouts
        assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


class TestRemovedRetryInvalidJudgeResponses:
    @pytest.mark.parametrize(
        ("config_cls", "required"),
        [
            (RolloutCollectionConfig, {"input_jsonl_fpath": "in.jsonl"}),
            (E2ERolloutCollectionConfig, {"split": "benchmark"}),
            (RolloutReverificationConfig, {"materialized_inputs_jsonl_fpath": "materialized.jsonl"}),
        ],
    )
    def test_it_is_rejected(self, config_cls, required):
        with pytest.raises(ConfigError, match="`retry_invalid_judge_responses` was removed"):
            config_cls(output_jsonl_fpath="out.jsonl", retry_invalid_judge_responses=True, **required)

    def test_reverification_without_it_is_unaffected(self):
        config = RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath="m.jsonl", rollouts_jsonl_fpath="r.jsonl", output_jsonl_fpath="o.jsonl"
        )

        assert config.output_jsonl_fpath == "o.jsonl"


class TestGetMaxRolloutAttempts:
    def test_default_when_unset(self, monkeypatch) -> None:
        monkeypatch.delenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", raising=False)
        assert _get_max_rollout_attempts() == _DEFAULT_MAX_ROLLOUT_ATTEMPTS

    def test_default_when_empty(self, monkeypatch) -> None:
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "")
        assert _get_max_rollout_attempts() == _DEFAULT_MAX_ROLLOUT_ATTEMPTS

    def test_valid_value(self, monkeypatch) -> None:
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "5")
        assert _get_max_rollout_attempts() == 5

    def test_non_integer_falls_back_to_default(self, monkeypatch) -> None:
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "not-an-int")
        assert _get_max_rollout_attempts() == _DEFAULT_MAX_ROLLOUT_ATTEMPTS

    def test_non_positive_falls_back_to_default(self, monkeypatch) -> None:
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "0")
        assert _get_max_rollout_attempts() == _DEFAULT_MAX_ROLLOUT_ATTEMPTS

    def test_private_name_aliases_the_public_one(self) -> None:
        assert _get_max_rollout_attempts is get_max_rollout_attempts


class TestRolloutConcurrencyConfig:
    BASE = {"input_jsonl_fpath": "in.jsonl", "output_jsonl_fpath": "out.jsonl"}

    @pytest.mark.parametrize(
        "config_type, config",
        [
            (RolloutCollectionConfig, BASE),
            (E2ERolloutCollectionConfig, {"output_jsonl_fpath": "out.jsonl", "split": "train"}),
        ],
    )
    @pytest.mark.parametrize("limit", [None, 1, 512])
    def test_global_limit_is_available_in_both_collection_modes(
        self,
        config_type: type[RolloutCollectionConfig | E2ERolloutCollectionConfig],
        config: dict[str, str],
        limit: int | None,
    ) -> None:
        """Both collection entrypoints accept the same optional run-wide limit."""
        validated = config_type.model_validate({**config, "num_samples_in_parallel": limit})

        assert validated.num_samples_in_parallel == limit
        assert validated.model_dump()["num_samples_in_parallel"] == limit

    @pytest.mark.parametrize("limit", [0, -1])
    def test_global_limit_must_be_positive(self, limit: int) -> None:
        """Reject unusable global limits before dispatching any work."""
        with pytest.raises(ValidationError):
            RolloutCollectionConfig.model_validate({**self.BASE, "num_samples_in_parallel": limit})


class TestRolloutCollection:
    @pytest.mark.parametrize("environment_routed", [False, True])
    def test_round_robin_by_agent_preserves_agent_order_and_rollout_identity(self, environment_routed: bool) -> None:
        def row(agent: str, task_index: int, rollout_index: int, seed: int) -> dict:
            return {
                **(
                    {NG_ENVIRONMENT_SERVER_KEY: agent} if environment_routed else {AGENT_REF_KEY_NAME: {"name": agent}}
                ),
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: rollout_index,
                "responses_create_params": {"seed": seed},
            }

        examples = [
            row("alpha", 0, 0, 10),
            row("alpha", 0, 1, 11),
            row("alpha", 1, 0, 12),
            row("beta", 2, 0, 20),
            row("beta", 3, 0, 21),
            row("gamma", 4, 0, 30),
        ]
        original = deepcopy(examples)

        scheduled = _round_robin_by_agent(examples)

        expected = [examples[index] for index in (0, 3, 5, 1, 4, 2)]
        assert [id(row) for row in scheduled] == [id(row) for row in expected]
        assert examples == original

    @pytest.mark.parametrize("max_resident_tasks", [None, 1, 2])
    async def test_run_from_config_round_robins_agents_without_rewriting_repeat_identity(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        max_resident_tasks: int | None,
    ) -> None:
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            "\n".join(
                json.dumps(
                    {
                        AGENT_REF_KEY_NAME: {"name": agent},
                        TASK_SOURCE_KEY_NAME: agent,
                        "responses_create_params": {"input": []},
                        "source_index": source_index,
                    }
                )
                for source_index, agent in enumerate(("alpha", "alpha", "beta", "gamma"))
            )
            + "\n"
        )
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            num_repeats=2,
            num_repeats_add_seed=True,
            num_samples_in_parallel=1,
            max_resident_rollout_tasks=max_resident_tasks,
            disable_aggregation=True,
            disable_health_check=True,
            assess_looping=True,
            looping_workers=2,
            dispatch_reservation_interval_s=0.0,
        )
        dispatched = []
        active_assessments = peak_assessments = 0
        overlap = asyncio.Event()
        original_assess = nemo_gym.rollouts.rollout_collection.LoopingAssessor.assess

        async def assess(self, response):
            nonlocal active_assessments, peak_assessments
            active_assessments += 1
            peak_assessments = max(peak_assessments, active_assessments)
            if active_assessments >= 2:
                overlap.set()
            try:
                if max_resident_tasks != 1:
                    await asyncio.wait_for(overlap.wait(), 10)
                return await original_assess(self, response)
            finally:
                active_assessments -= 1

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection.LoopingAssessor, "assess", assess)

        async def post(
            server_name: str,
            url_path: str,
            json: dict,
            *,
            _resend_after_disconnect: bool = True,
            _max_num_tries: int | None = None,
            _retry_other_errors: bool = True,
            _on_transport_failure=None,
        ) -> FakeResponse:
            assert url_path == "/run"
            assert server_name == f"{json[AGENT_REF_KEY_NAME]['name']}_environment_server"
            dispatched.append(json)
            return FakeResponse(200, {"response": {"output": [{"content": "loop " * 600}]}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta", "gamma"))

        async def rewrite_response(row, result, **kwargs):
            assert result["is_looping"] is True
            result["response"] = {"output": []}

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "enrich_run_result", rewrite_response)
        metric_exporter = MagicMock()
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "export_metrics", metric_exporter)
        assessor_factory = MagicMock(wraps=nemo_gym.rollouts.rollout_collection.LoopingAssessor)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "LoopingAssessor", assessor_factory)
        await RolloutCollectionHelper().run_from_config(config)
        assessor_factory.assert_called_once_with(max_workers=2)
        if max_resident_tasks == 1:
            assert peak_assessments == 1
        else:
            assert peak_assessments >= 2
        saved = [orjson.loads(line) for line in Path(config.output_jsonl_fpath).read_bytes().splitlines()]
        assert len(saved) == 8
        assert all(row["is_looping"] is True for row in saved)
        assert all(row["reward"] == 1.0 and row["response"] == {"output": []} for row in saved)
        stats = orjson.loads((tmp_path / "output_looping_assessment.json").read_bytes())
        assert stats["looping/attempted_total"] == stats["looping/assessed_total"] == 8
        assert stats["looping/coverage"] == 1
        assert stats["looping/timeout_budget_exceeded"] == 0
        assert all("looping/attempted_total" not in call.args[0] for call in metric_exporter.call_args_list)

        def identity(row: dict) -> tuple[str, int, int, int]:
            extra_body = json.loads(row["responses_create_params"]["metadata"]["extra_body"])
            return (
                row[AGENT_REF_KEY_NAME]["name"],
                row[TASK_INDEX_KEY_NAME],
                row[ROLLOUT_INDEX_KEY_NAME],
                extra_body["seed"],
            )

        assert [identity(row) for row in dispatched] == [
            ("alpha", 0, 0, 0),
            ("beta", 2, 0, 0),
            ("gamma", 3, 0, 0),
            ("alpha", 0, 1, 1),
            ("beta", 2, 1, 1),
            ("gamma", 3, 1, 1),
            ("alpha", 1, 0, 0),
            ("alpha", 1, 1, 1),
        ]
        materialized = [orjson.loads(line) for line in config.materialized_jsonl_fpath.read_bytes().splitlines()]
        assert [row[AGENT_REF_KEY_NAME]["name"] for row in materialized] == [
            "alpha",
            "alpha",
            "alpha",
            "alpha",
            "beta",
            "beta",
            "gamma",
            "gamma",
        ]
        empty_global_config.assert_called_once_with()

    @pytest.mark.parametrize("judge_failed", [False, True])
    async def test_parallel_assessment_uses_only_retained_judge_generation(
        self, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, judge_failed: bool
    ) -> None:
        module = nemo_gym.rollouts.rollout_collection
        generation = {"output": [{"content": "loop " * 600}]}
        response = {
            NG_FAILURE_CLASS_KEY: "judge_failed" if judge_failed else ENVIRONMENT_SERVER_FAILURE_CLASS,
            "_ng_failure_kind": None,
            "response": generation,
        }
        install_fake_server_client(
            monkeypatch, AsyncMock(return_value=FakeResponse(200, response)), agent_names=("agent",)
        )
        assessor = SimpleNamespace(assess=AsyncMock(side_effect=lambda value: True if value else None))
        row = {
            AGENT_REF_KEY_NAME: {"name": "agent"},
            ROLLOUT_ID_KEY_NAME: "looping-test",
            "_ng_run_id": "looping-test-run",
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
            "responses_create_params": {"input": []},
        }
        completions = RolloutCollectionHelper()._run_examples_with_metadata(
            [row], validate_results=True, route_failures_to_sidecar=True, looping_assessor=assessor
        )
        [completed] = [await future for future in completions]
        retained = generation if judge_failed else None
        assessor.assess.assert_awaited_once_with(retained)
        assert completed.is_looping is (True if judge_failed else None)
        assert module._collected_outcome(completed, completed.result).record.get("response") == retained

    @pytest.mark.parametrize(
        ("num_samples_in_parallel", "expected_limit"),
        [pytest.param(None, None, id="no limit reports no limit"), pytest.param(2, 2, id="limit of two")],
    )
    async def test_run_from_config_dispatches_inside_a_metered_driver_limit(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        num_samples_in_parallel: int | None,
        expected_limit: int | None,
    ) -> None:
        from nemo_gym.telemetry import concurrency

        concurrency._reset_for_testing()
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            "\n".join(
                json.dumps({AGENT_REF_KEY_NAME: {"name": "alpha"}, "responses_create_params": {"input": []}})
                for _ in range(3)
            )
            + "\n"
        )
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            num_samples_in_parallel=num_samples_in_parallel,
            disable_aggregation=True,
            disable_health_check=True,
            dispatch_reservation_interval_s=0.0,
        )
        states_during_dispatch = []

        async def post(server_name: str, url_path: str, json: dict, **kwargs) -> FakeResponse:
            states_during_dispatch.append(dict(concurrency._limit_states()))
            await asyncio.sleep(0)
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha",))

        await RolloutCollectionHelper().run_from_config(config)

        driver_key = concurrency._LimitKey("rollout_driver", "rollouts", None)
        if expected_limit is None:
            assert states_during_dispatch == [{}] * 3
        else:
            assert {state[driver_key].limit for state in states_during_dispatch} == {expected_limit}
            assert all(1 <= state[driver_key].active <= expected_limit for state in states_during_dispatch)
        concurrency._reset_for_testing()

    async def test_run_from_config_follows_the_limit_in_a_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from nemo_gym.rollouts import rollout_collection
        from nemo_gym.telemetry import concurrency

        concurrency._reset_for_testing()
        monkeypatch.setattr(rollout_collection, "PARALLEL_LIMIT_FILE_POLL_S", 0.01)
        limit_fpath = tmp_path / "parallel-limit"
        replace_limit_file(limit_fpath, "1\n")
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            "\n".join(
                json.dumps({AGENT_REF_KEY_NAME: {"name": "alpha"}, "responses_create_params": {"input": []}})
                for _ in range(6)
            )
            + "\n"
        )
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            num_samples_in_parallel_file=str(limit_fpath),
            disable_aggregation=True,
            disable_health_check=True,
            dispatch_reservation_interval_s=0.0,
        )
        driver_key = concurrency._LimitKey("rollout_driver", "rollouts", None)
        states = []

        async def post(server_name: str, url_path: str, json: dict, **kwargs) -> FakeResponse:
            states.append(concurrency._limit_states()[driver_key])
            if len(states) == 1:
                # The first rollout runs alone, under the limit the file starts with, and the file then raises it.
                replace_limit_file(limit_fpath, "3\n")
                async with asyncio.timeout(5):
                    while concurrency._limit_states()[driver_key].limit != 3:
                        await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            states.append(concurrency._limit_states()[driver_key])
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha",))

        await RolloutCollectionHelper().run_from_config(config)

        assert (states[0].limit, states[0].active, states[0].queued) == (1, 1, 5)
        assert {state.limit for state in states} == {1, 3}
        assert max(state.active for state in states) == 3
        out = capsys.readouterr().out
        assert f"Querying with 1 concurrent requests; the limit follows {limit_fpath}" in out
        assert "Concurrent requests: 1 -> 3 (1 running, 5 waiting)" in out
        assert not [task for task in asyncio.all_tasks() if "_follow_parallel_limit_file" in repr(task)]
        concurrency._reset_for_testing()

    @pytest.mark.parametrize("text", [None, "", "many"], ids=["no file", "empty", "not a count"])
    async def test_a_limit_file_without_a_number_starts_no_rollout_and_warns(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
        text: str | None,
    ) -> None:
        from nemo_gym.rollouts import rollout_collection
        from nemo_gym.telemetry import concurrency

        concurrency._reset_for_testing()
        monkeypatch.setattr(rollout_collection, "PARALLEL_LIMIT_FILE_POLL_S", 0.01)
        limit_fpath = tmp_path / "parallel-limit"
        if text is not None:
            replace_limit_file(limit_fpath, text)
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            "\n".join(
                json.dumps({AGENT_REF_KEY_NAME: {"name": "alpha"}, "responses_create_params": {"input": []}})
                for _ in range(4)
            )
            + "\n"
        )
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            num_samples_in_parallel_file=str(limit_fpath),
            disable_aggregation=True,
            disable_health_check=True,
            dispatch_reservation_interval_s=0.0,
        )
        driver_key = concurrency._LimitKey("rollout_driver", "rollouts", None)
        held_back = []
        states = []

        async def post(server_name: str, url_path: str, json: dict, **kwargs) -> FakeResponse:
            await asyncio.sleep(0.01)
            states.append(concurrency._limit_states()[driver_key])
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha",))

        async def write_a_number_once_every_rollout_waits() -> None:
            async with asyncio.timeout(5):
                while (state := concurrency._limit_states().get(driver_key)) is None or state.queued < 4:
                    await asyncio.sleep(0.01)
            # Several reads of the file later, still nothing has started.
            await asyncio.sleep(0.1)
            held_back.append((concurrency._limit_states()[driver_key], len(states)))
            replace_limit_file(limit_fpath, "2\n")

        with caplog.at_level("WARNING", logger=rollout_collection.__name__):
            writer = asyncio.create_task(write_a_number_once_every_rollout_waits())
            await RolloutCollectionHelper().run_from_config(config)
            await writer

        state, started = held_back[0]
        assert (state.limit, state.active, state.queued, started) == (0, 0, 4, 0)
        assert {state.limit for state in states} == {2}
        assert max(state.active for state in states) == 2
        warned = [record.getMessage() for record in caplog.records if "holds no number" in record.getMessage()]
        assert warned == [
            f"{limit_fpath} is missing or holds no number: the limit on concurrent requests is 0, "
            "and no rollout starts until the file holds a number."
        ]
        out = capsys.readouterr().out
        assert f"Querying with 0 concurrent requests; the limit follows {limit_fpath}" in out
        assert "Concurrent requests: 0 -> 2 (0 running, 4 waiting)" in out
        concurrency._reset_for_testing()

    async def test_a_limit_file_that_loses_its_number_holds_new_rollouts_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from nemo_gym.rollouts import rollout_collection
        from nemo_gym.telemetry import concurrency

        concurrency._reset_for_testing()
        monkeypatch.setattr(rollout_collection, "PARALLEL_LIMIT_FILE_POLL_S", 0.01)
        limit_fpath = tmp_path / "parallel-limit"
        replace_limit_file(limit_fpath, "3")
        limit_file = rollout_collection._ParallelLimitFile(limit_fpath)
        semaphore = concurrency.AdjustableSemaphore(
            limit_file.read(), component="rollout_driver", limit_name="rollouts"
        )
        await semaphore.acquire()
        follower = asyncio.create_task(rollout_collection._follow_parallel_limit_file(semaphore, limit_file))
        try:
            with caplog.at_level("WARNING", logger=rollout_collection.__name__):
                limit_fpath.unlink()
                async with asyncio.timeout(5):
                    while semaphore.limit != 0:
                        await asyncio.sleep(0.01)
                # Several reads of the missing file later, there is still one warning.
                await asyncio.sleep(0.1)
        finally:
            follower.cancel()
            await asyncio.gather(follower, return_exceptions=True)

        # The rollout that runs keeps its slot; a new one would wait.
        assert (semaphore.active, semaphore.locked()) == (1, True)
        assert len([record for record in caplog.records if "holds no number" in record.getMessage()]) == 1
        concurrency._reset_for_testing()

    def test_the_warning_about_a_limit_file_without_a_number_repeats_only_after_a_while(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from nemo_gym.rollouts import rollout_collection

        limit_fpath = tmp_path / "parallel-limit"
        limit_file = rollout_collection._ParallelLimitFile(limit_fpath)

        def warnings_so_far() -> int:
            return len([record for record in caplog.records if "holds no number" in record.getMessage()])

        with caplog.at_level("WARNING", logger=rollout_collection.__name__):
            assert [limit_file.read() for _ in range(3)] == [0, 0, 0]
            assert warnings_so_far() == 1

            replace_limit_file(limit_fpath, "4")
            assert limit_file.read() == 4
            assert warnings_so_far() == 1

            # A file that had a number and lost it is reported anew.
            replace_limit_file(limit_fpath, "four")
            assert [limit_file.read() for _ in range(3)] == [0, 0, 0]
            assert warnings_so_far() == 2

            # And while it lasts, again once the time between two warnings has passed.
            monkeypatch.setattr(rollout_collection, "PARALLEL_LIMIT_FILE_WARNING_S", 0.0)
            assert limit_file.read() == 0
            assert warnings_so_far() == 3

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("100\n", 100, id="a count"),
            pytest.param("0", 0, id="zero holds new rollouts back"),
            pytest.param(None, None, id="no file"),
            pytest.param("", None, id="empty, as while it is being written"),
            pytest.param("1e3", None, id="not a count"),
            pytest.param("-1", None, id="negative"),
            pytest.param("5 6", None, id="two numbers"),
            pytest.param("\u00b2", None, id="a digit that is no number"),
            pytest.param("1" * 10, None, id="too long for a count of rollouts"),
        ],
    )
    def test_only_a_count_in_the_limit_file_is_a_limit(
        self, tmp_path: Path, text: str | None, expected: int | None
    ) -> None:
        from nemo_gym.rollouts.rollout_collection import _read_parallel_limit

        limit_fpath = tmp_path / "parallel-limit"
        if text is not None:
            limit_fpath.write_text(text, encoding="utf-8")

        assert _read_parallel_limit(limit_fpath) == expected

    @pytest.mark.parametrize(
        "config_type, config",
        [
            (RolloutCollectionConfig, {"input_jsonl_fpath": "in.jsonl", "output_jsonl_fpath": "out.jsonl"}),
            (E2ERolloutCollectionConfig, {"output_jsonl_fpath": "out.jsonl", "split": "train"}),
        ],
    )
    def test_a_fixed_limit_and_a_limit_file_exclude_each_other(
        self, config_type: type[RolloutCollectionConfig | E2ERolloutCollectionConfig], config: dict[str, str]
    ) -> None:
        with pytest.raises(ValidationError, match="set one of them"):
            config_type.model_validate(
                {**config, "num_samples_in_parallel": 4, "num_samples_in_parallel_file": "parallel-limit"}
            )

        validated = config_type.model_validate({**config, "num_samples_in_parallel_file": "parallel-limit"})
        assert (validated.num_samples_in_parallel, validated.num_samples_in_parallel_file) == (None, "parallel-limit")

    def test_a_limit_file_needs_a_path(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="num_samples_in_parallel_file"):
            RolloutCollectionConfig(
                input_jsonl_fpath=str(tmp_path / "input.jsonl"),
                output_jsonl_fpath=str(tmp_path / "output.jsonl"),
                num_samples_in_parallel_file="",
            )

    @pytest.mark.parametrize("resume_from_cache", [False, True])
    @pytest.mark.parametrize("route_failures_to_sidecar", [False, True])
    @pytest.mark.parametrize("retain_results_in_memory", [False, True])
    async def test_batch_status_tracks_collection_and_standalone_aggregation_repair(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        resume_from_cache: bool,
        route_failures_to_sidecar: bool,
        retain_results_in_memory: bool,
    ) -> None:
        """Validate the full batch on fresh and resumed runs, then refresh repaired scores."""
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            "\n".join(
                json.dumps(
                    {
                        AGENT_REF_KEY_NAME: {"name": agent},
                        TASK_SOURCE_KEY_NAME: f"{agent}_source",
                        "responses_create_params": {"input": []},
                    }
                )
                for agent in ("alpha", "beta")
            )
            + "\n"
        )
        output_fpath = tmp_path / "rollouts.jsonl"
        manifest_fpath = tmp_path / "batch_manifest.json"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            batch_manifest_fpath=str(manifest_fpath),
            disable_health_check=True,
            resume_from_cache=resume_from_cache,
            allow_unsafe_resume=resume_from_cache,  # This fixture imports a pre-journal cache.
            route_failures_to_sidecar=route_failures_to_sidecar,
            retain_results_in_memory=retain_results_in_memory,
            max_resident_rollout_tasks=1,
            dispatch_reservation_interval_s=0.0,
        )
        materialized_rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        if resume_from_cache:
            config.materialized_jsonl_fpath.write_bytes(
                b"".join(orjson.dumps(row) + b"\n" for row in materialized_rows)
            )
            output_fpath.write_bytes(orjson.dumps({**materialized_rows[0], "reward": 1.0}) + b"\n")
        observations = observe_materialized_rows(materialized_rows)
        manifest_fpath.write_bytes(
            orjson.dumps(
                {
                    "schema_version": "1",
                    "members": {
                        f"{agent}-benchmark": {
                            "agent_name": agent,
                            "task_sources": observed.task_sources,
                            "dataset_sha256": observed.dataset_sha256,
                            "expected_task_count": observed.task_count,
                            "expected_rollout_count": observed.rollout_count,
                            "repeat_policy": observed.repeat_policy.model_dump(),
                            "resolved_recipe_sha256": "a" * 64,
                            "metric_keys": ["mean/reward"],
                        }
                        for agent, observed in observations.items()
                    },
                }
            )
        )

        fail_beta_aggregation = True

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/run":
                assert not (resume_from_cache and server_name == "alpha_environment_server")
                return FakeResponse(
                    200, {"response": {}, "reward": 1.0 if server_name == "alpha_environment_server" else 0.0}
                )
            assert url_path == "/aggregate_metrics"
            if server_name == "beta_environment_server" and fail_beta_aggregation:
                return FakeResponse(500)
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))
        monkeypatch.setattr(nemo_gym.rollouts.batch_status, "BATCH_STATUS_WRITE_INTERVAL_SECONDS", 0)
        status_snapshots = []
        atomic_write = nemo_gym.rollouts.batch_status._atomic_write_json

        def capture_status_write(path: Path, payload: dict) -> None:
            status_snapshots.append(deepcopy(payload))
            atomic_write(path, payload)

        monkeypatch.setattr(nemo_gym.rollouts.batch_status, "_atomic_write_json", capture_status_write)

        with pytest.raises(RuntimeError, match="Aggregation failed for agents: beta"):
            await RolloutCollectionHelper().run_from_config(config)

        assert [orjson.loads(line) for line in config.materialized_jsonl_fpath.read_bytes().splitlines()] == (
            materialized_rows
        )
        assert len(output_fpath.read_bytes().splitlines()) == 2
        metrics = orjson.loads((tmp_path / "rollouts_aggregate_metrics.json").read_bytes())
        assert metrics[0]["key_metrics"]["mean/reward"] == 1.0
        assert AGGREGATION_ERROR_KEY not in metrics[0]
        status_fpath = tmp_path / "batch_status.json"
        status = orjson.loads(status_fpath.read_bytes())
        assert status["members"]["alpha"]["completed_rollout_count"] == 1
        assert status["members"]["alpha"]["aggregation_status"] == "complete"
        assert status["members"]["beta"]["completed_rollout_count"] == 1
        assert status["members"]["beta"]["aggregation_status"] == "error"
        assert status["members"]["beta"][AGGREGATION_ERROR_KEY] == {
            "type": "ClientResponseError",
            "http_status": 500,
        }
        observed_progress = {
            sum(member["completed_rollout_count"] for member in snapshot["members"].values())
            for snapshot in status_snapshots
        }
        assert observed_progress == ({1, 2} if resume_from_cache else {0, 1, 2})

        aggregate_config = RolloutAggregationConfig(
            merge_shards=False,  # Repair metrics without replacing the source history.
            input_glob=str(output_fpath),
            output_jsonl_fpath=str(output_fpath),
            batch_manifest_fpath=str(manifest_fpath),
            disable_health_check=True,
        )
        with pytest.raises(RuntimeError, match="Aggregation failed for agents: beta"):
            await RolloutAggregationHelper().run_from_config(aggregate_config)
        failed_status = orjson.loads(status_fpath.read_bytes())
        assert failed_status["members"]["alpha"]["aggregation_status"] == "complete"
        assert failed_status["members"]["beta"]["aggregation_status"] == "error"

        fail_beta_aggregation = False
        await RolloutAggregationHelper().run_from_config(aggregate_config)

        repaired_status = orjson.loads(status_fpath.read_bytes())
        assert repaired_status["members"]["alpha"]["aggregation_status"] == "complete"
        assert repaired_status["members"]["beta"]["aggregation_status"] == "complete"
        assert repaired_status["members"]["alpha"]["observed_metric_keys"] == ["mean/reward"]
        assert repaired_status["members"]["beta"]["observed_metric_keys"] == ["mean/reward"]
        assert not any(AGGREGATION_ERROR_KEY in member for member in repaired_status["members"].values())

    @staticmethod
    def _write_agent_inputs(tmp_path: Path, agents: tuple[str, ...]) -> Path:
        """One input row per name in ``agents``, so a repeated name is an agent with several rollouts."""
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            "\n".join(
                json.dumps(
                    {
                        AGENT_REF_KEY_NAME: {"name": agent},
                        TASK_SOURCE_KEY_NAME: f"{agent}_source",
                        "responses_create_params": {"input": []},
                    }
                )
                for agent in agents
            )
            + "\n"
        )
        return input_fpath

    @pytest.mark.parametrize("retain_results_in_memory", [False, True])
    async def test_agent_completion_file_is_written_while_other_agents_run(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        retain_results_in_memory: bool,
    ) -> None:
        """A finished agent is scored and recorded before the run-wide aggregate exists."""
        input_fpath = self._write_agent_inputs(tmp_path, ("alpha", "alpha", "beta"))
        complete_dir = tmp_path / "rollouts_agent_complete"
        complete_dir.mkdir()
        (complete_dir / "stale.json").write_text("{}")
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            disable_health_check=True,
            retain_results_in_memory=retain_results_in_memory,
        )
        seen: dict[str, bool] = {}

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            if server_name == "beta_environment_server":
                waited = 0
                while not (complete_dir / "alpha.json").exists() and waited < 500:
                    await asyncio.sleep(0.01)
                    waited += 1
                seen["alpha_complete"] = (complete_dir / "alpha.json").exists()
                seen["beta_complete"] = (complete_dir / "beta.json").exists()
                seen["run_aggregate"] = (tmp_path / "rollouts_aggregate_metrics.json").exists()
            return FakeResponse(
                200, {"response": {}, "reward": 1.0 if server_name == "alpha_environment_server" else 0.0}
            )

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        await RolloutCollectionHelper().run_from_config(config)

        assert seen == {"alpha_complete": True, "beta_complete": False, "run_aggregate": False}
        assert sorted(path.name for path in complete_dir.iterdir()) == ["alpha.json", "beta.json"]
        alpha = orjson.loads((complete_dir / "alpha.json").read_bytes())
        assert alpha["schema_version"] == "1"
        assert alpha[AGENT_REF_KEY_NAME] == {"name": "alpha"}
        assert alpha[NG_ENVIRONMENT_SERVER_KEY] == "alpha_environment_server"
        assert (alpha["expected_rollouts"], alpha["completed_rollouts"]) == (2, 2)
        assert alpha["aggregation_status"] == "complete"
        assert alpha["aggregate"]["key_metrics"]["mean/reward"] == 1.0
        run_aggregate = {
            entry[AGENT_REF_KEY_NAME]["name"]: entry
            for entry in orjson.loads((tmp_path / "rollouts_aggregate_metrics.json").read_bytes())
        }
        for agent in ("alpha", "beta"):
            assert orjson.loads((complete_dir / f"{agent}.json").read_bytes())["aggregate"] == run_aggregate[agent]

    async def test_agent_finished_by_an_earlier_job_is_complete_when_the_run_resumes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        input_fpath = self._write_agent_inputs(tmp_path, ("alpha", "alpha", "beta"))
        output_fpath = tmp_path / "rollouts.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            disable_health_check=True,
            resume_from_cache=True,
            allow_unsafe_resume=True,
        )
        materialized_rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        config.materialized_jsonl_fpath.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in materialized_rows))
        output_fpath.write_bytes(
            b"".join(
                orjson.dumps({**row, "reward": 1.0}) + b"\n"
                for row in materialized_rows
                if row[AGENT_REF_KEY_NAME]["name"] == "alpha"
            )
        )
        dispatched: list[str] = []

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            dispatched.append(server_name)
            return FakeResponse(200, {"response": {}, "reward": 0.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        await RolloutCollectionHelper().run_from_config(config)

        assert dispatched == ["beta_environment_server"]
        alpha = orjson.loads((tmp_path / "rollouts_agent_complete" / "alpha.json").read_bytes())
        assert (alpha["expected_rollouts"], alpha["completed_rollouts"]) == (2, 2)
        assert alpha["aggregate"]["key_metrics"]["mean/reward"] == 1.0

    @pytest.mark.parametrize(
        "agents, disable_aggregation",
        [(("alpha", "alpha"), False), (("alpha", "beta"), True)],
        ids=["one-agent", "aggregation-disabled"],
    )
    async def test_no_agent_completion_file_for_one_agent_or_without_aggregation(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        agents: tuple[str, ...],
        disable_aggregation: bool,
    ) -> None:
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_agent_inputs(tmp_path, agents)),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            disable_health_check=True,
            disable_aggregation=disable_aggregation,
        )

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        await RolloutCollectionHelper().run_from_config(config)

        assert not (tmp_path / "rollouts_agent_complete").exists()

    async def test_agent_completion_file_records_an_aggregation_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_agent_inputs(tmp_path, ("alpha", "beta"))),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            disable_health_check=True,
        )

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                if server_name == "alpha_environment_server":
                    return FakeResponse(500)
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        with pytest.raises(RuntimeError, match="Aggregation failed for agents: alpha"):
            await RolloutCollectionHelper().run_from_config(config)

        complete_dir = tmp_path / "rollouts_agent_complete"
        alpha = orjson.loads((complete_dir / "alpha.json").read_bytes())
        assert alpha["aggregation_status"] == "error"
        assert alpha["aggregate"][AGGREGATION_ERROR_KEY]["http_status"] == 500
        assert orjson.loads((complete_dir / "beta.json").read_bytes())["aggregation_status"] == "complete"

    @pytest.mark.parametrize("retain_results_in_memory", [False, True])
    async def test_agent_completion_file_reads_repeats_in_rollout_order(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        retain_results_in_memory: bool,
    ) -> None:
        """A metric over a task's first repeat is the same whichever repeat finishes first."""
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_agent_inputs(tmp_path, ("alpha", "beta"))),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            disable_health_check=True,
            num_repeats=3,
            retain_results_in_memory=retain_results_in_memory,
        )

        def first_repeat_reward(tasks: list[list[dict]]) -> dict:
            return {"first_repeat_reward": tasks[0][0]["reward"]}

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                aggregate = compute_aggregate_metrics(
                    [dict(r) for r in json.verify_responses], compute_metrics_fn=first_repeat_reward
                )
                return FakeResponse(200, aggregate.model_dump())
            rollout_index = json[ROLLOUT_INDEX_KEY_NAME]
            if server_name == "alpha_environment_server" and rollout_index == 0:
                await asyncio.sleep(0.2)  # the first repeat is the last of the agent to finish
            return FakeResponse(200, {"response": {}, "reward": 1.0 if rollout_index == 0 else 0.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))
        from nemo_gym.rollouts.rollout_store import RolloutStore

        # The store selects rollouts in materialized order; reversed here, only the completion file's sort restores it.
        selected_records = RolloutStore.selected_records
        monkeypatch.setattr(
            RolloutStore,
            "selected_records",
            lambda self, disposition: dict(reversed(list(selected_records(self, disposition).items()))),
        )

        await RolloutCollectionHelper().run_from_config(config)

        alpha = orjson.loads((tmp_path / "rollouts_agent_complete" / "alpha.json").read_bytes())
        assert alpha["completed_rollouts"] == 3
        assert alpha["aggregate"]["agent_metrics"]["first_repeat_reward"] == 1.0
        run_aggregate = {
            entry[AGENT_REF_KEY_NAME]["name"]: entry
            for entry in orjson.loads((tmp_path / "rollouts_aggregate_metrics.json").read_bytes())
        }
        assert alpha["aggregate"] == run_aggregate["alpha"]

    async def test_a_failed_completion_file_write_does_not_stop_the_run_aggregate(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_agent_inputs(tmp_path, ("alpha", "beta"))),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            disable_health_check=True,
        )

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))
        write_json = nemo_gym.rollouts.rollout_collection._atomic_write_json

        def write_json_unless_alpha(path: Path, payload: dict) -> None:
            if path.name == "alpha.json":
                raise OSError(122, "Disk quota exceeded")
            write_json(path, payload)

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "_atomic_write_json", write_json_unless_alpha)

        await RolloutCollectionHelper().run_from_config(config)

        assert "Could not write the completion file of agent 'alpha'" in caplog.text
        assert sorted(path.name for path in (tmp_path / "rollouts_agent_complete").iterdir()) == ["beta.json"]
        run_aggregate = orjson.loads((tmp_path / "rollouts_aggregate_metrics.json").read_bytes())
        assert sorted(entry[AGENT_REF_KEY_NAME]["name"] for entry in run_aggregate) == ["alpha", "beta"]

    @staticmethod
    def _episode_reply(body: dict, result: dict) -> FakeResponse:
        """The reply of an environment server to the episode request of a materialized task."""
        return FakeResponse(
            200, {"episode_id": body["episode_id"], "task_id": body["task"]["task_id"], "result": result}
        )

    @staticmethod
    def _write_mixed_alpha_inputs(tmp_path: Path, *, with_beta: bool, native: int = 1, flat: int = 1) -> Path:
        """Alpha in both forms its environment server accepts: materialized tasks routed to the server, and rows naming the agent."""
        rows = [
            {
                "task_id": {"taskset": "alpha_tasks", "task_id": f"native{index}"},
                "task_input": {"responses_create_params": {"input": f"native{index}"}, "task_data": {"id": index}},
            }
            for index in range(native)
        ] + [
            {
                AGENT_REF_KEY_NAME: {"name": "alpha"},
                TASK_SOURCE_KEY_NAME: "alpha_source",
                "responses_create_params": {"input": [], "metadata": {"flat": str(index)}},
            }
            for index in range(flat)
        ]
        if with_beta:
            rows.append(
                {
                    AGENT_REF_KEY_NAME: {"name": "beta"},
                    TASK_SOURCE_KEY_NAME: "beta_source",
                    "responses_create_params": {"input": []},
                }
            )
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        return input_fpath

    @pytest.mark.parametrize("retain_results_in_memory", [False, True])
    async def test_agent_completion_waits_for_rows_routed_by_environment_and_by_agent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        retain_results_in_memory: bool,
    ) -> None:
        """An environment server scores a task routed to it and a row naming its agent: the agent is complete only when both are."""
        complete_dir = tmp_path / "rollouts_agent_complete"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_mixed_alpha_inputs(tmp_path, with_beta=True)),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            environment_server_routes={"alpha_tasks": "alpha_environment_server"},
            disable_health_check=True,
            retain_results_in_memory=retain_results_in_memory,
        )
        alpha_file_while_the_agent_row_runs: list[bool] = []

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            body = json if isinstance(json, dict) else json.model_dump()
            if server_name == "alpha_environment_server" and "task" not in body:
                # The routed task has scored by now. Give a completion file that appears too early time to show.
                for _ in range(50):
                    if (complete_dir / "alpha.json").exists():
                        break
                    await asyncio.sleep(0.01)
                alpha_file_while_the_agent_row_runs.append((complete_dir / "alpha.json").exists())
                return FakeResponse(200, {"response": {}, "reward": 0.0})
            if "task" in body:
                return self._episode_reply(body, {"reward": 1.0})
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        await RolloutCollectionHelper().run_from_config(config)

        assert alpha_file_while_the_agent_row_runs == [False]
        assert sorted(path.name for path in complete_dir.iterdir()) == ["alpha.json", "beta.json"]
        alpha = orjson.loads((complete_dir / "alpha.json").read_bytes())
        assert (alpha["expected_rollouts"], alpha["completed_rollouts"]) == (2, 2)
        assert alpha["aggregate"]["key_metrics"]["mean/reward"] == 0.5
        run_aggregate = {
            entry[NG_ENVIRONMENT_SERVER_KEY]: entry
            for entry in orjson.loads((tmp_path / "rollouts_aggregate_metrics.json").read_bytes())
        }
        assert alpha["aggregate"] == run_aggregate["alpha_environment_server"]

    async def test_no_agent_completion_file_when_one_environment_scores_every_row(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """Rows in both forms aggregate into one environment server, so a single benchmark has nothing to hand over early."""
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_mixed_alpha_inputs(tmp_path, with_beta=False)),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            environment_server_routes={"alpha_tasks": "alpha_environment_server"},
            disable_health_check=True,
        )

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            body = json if isinstance(json, dict) else json.model_dump()
            if "task" in body:
                return self._episode_reply(body, {"reward": 1.0})
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        await RolloutCollectionHelper().run_from_config(config)

        assert (tmp_path / "rollouts_aggregate_metrics.json").exists()
        assert not (tmp_path / "rollouts_agent_complete").exists()

    @pytest.mark.parametrize(
        "alpha_replies, expect_alpha_file",
        [
            pytest.param(
                [{"reward": 1.0, "response": {}}, {"execute_only": True, "response": {}}], False, id="execute-only"
            ),
            pytest.param([{"reward": 0.0, "response": {}}, {"reward": 0.5, "response": {}}], True, id="zero-reward"),
        ],
    )
    async def test_agent_completion_file_needs_every_result_to_carry_a_reward(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        alpha_replies: list[dict],
        expect_alpha_file: bool,
    ) -> None:
        """A persisted result with no reward is valid but unscored, so its agent is not announced as scored; a reward of zero is scored."""
        complete_dir = tmp_path / "rollouts_agent_complete"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_agent_inputs(tmp_path, ("alpha", "alpha", "beta"))),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            disable_health_check=True,
        )
        replies = iter(alpha_replies)
        alpha_file_while_beta_runs: list[bool] = []

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            if server_name == "beta_environment_server":
                for _ in range(50):
                    if (complete_dir / "alpha.json").exists():
                        break
                    await asyncio.sleep(0.01)
                alpha_file_while_beta_runs.append((complete_dir / "alpha.json").exists())
                return FakeResponse(200, {"response": {}, "reward": 0.0})
            return FakeResponse(200, next(replies))

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        await RolloutCollectionHelper().run_from_config(config)

        assert alpha_file_while_beta_runs == [expect_alpha_file]
        assert sorted(path.name for path in complete_dir.iterdir()) == (
            ["alpha.json", "beta.json"] if expect_alpha_file else ["beta.json"]
        )
        # Both of alpha's results stay in the output whether or not they carry a reward.
        assert len((tmp_path / "rollouts.jsonl").read_bytes().splitlines()) == 3

    async def test_agent_completion_file_waits_out_a_routed_result_without_a_reward(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """A routed task whose result holds no top-level reward is stored but unscored, so its agent has no completion file."""
        complete_dir = tmp_path / "rollouts_agent_complete"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_mixed_alpha_inputs(tmp_path, with_beta=True, native=2, flat=0)),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            environment_server_routes={"alpha_tasks": "alpha_environment_server"},
            disable_health_check=True,
        )
        results = iter([{"reward": 1.0}, {"verification": {"reward": 1.0}}])
        alpha_file_while_beta_runs: list[bool] = []

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            body = json if isinstance(json, dict) else json.model_dump()
            if "task" in body:
                return self._episode_reply(body, next(results))
            for _ in range(50):
                if (complete_dir / "alpha.json").exists():
                    break
                await asyncio.sleep(0.01)
            alpha_file_while_beta_runs.append((complete_dir / "alpha.json").exists())
            return FakeResponse(200, {"response": {}, "reward": 0.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        await RolloutCollectionHelper().run_from_config(config)

        assert alpha_file_while_beta_runs == [False]
        assert sorted(path.name for path in complete_dir.iterdir()) == ["beta.json"]
        assert len((tmp_path / "rollouts.jsonl").read_bytes().splitlines()) == 3

    def test_completion_filenames_differ_for_agent_names_that_differ(self, tmp_path: Path) -> None:
        """No two agent names share a completion file, and none reaches outside the completion directory."""
        names = ["alpha", "alpha beta", "alpha_beta", "a/b", "a_b", "a%2Fb", "a..b", "../b"]

        fpaths = [
            nemo_gym.rollouts.rollout_collection._agent_complete_fpath(tmp_path / "rollouts.jsonl", name)
            for name in names
        ]

        assert len({fpath.name for fpath in fpaths}) == len(names)
        assert {fpath.parent for fpath in fpaths} == {tmp_path / "rollouts_agent_complete"}
        assert fpaths[0].name == "alpha.json"

    async def test_agents_whose_names_differ_only_in_punctuation_each_get_a_completion_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_agent_inputs(tmp_path, ("alpha beta", "alpha_beta"))),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            disable_health_check=True,
        )

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha beta", "alpha_beta"))

        await RolloutCollectionHelper().run_from_config(config)

        complete_dir = tmp_path / "rollouts_agent_complete"
        written = {orjson.loads(path.read_bytes())[AGENT_REF_KEY_NAME]["name"] for path in complete_dir.iterdir()}
        assert written == {"alpha beta", "alpha_beta"}

    # A result the Environment Server masked because its provider failed: saved, but a resume runs it again.
    _PROVIDER_MASKED = {"response": {}, "reward": 0.0, "mask_sample": True, "failure_kind": "provider_unavailable"}

    @pytest.mark.parametrize("attempt_cap", ["3", "1"], ids=["rerun-pending", "attempts-exhausted"])
    async def test_no_agent_completion_file_while_a_masked_rollout_awaits_its_rerun(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, attempt_cap: str
    ) -> None:
        """A rollout masked by infrastructure is saved but not settled, so its agent is not complete in this job.

        At its attempt cap it is never measured either: only a recovery that extends the cap can settle it.
        """
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", attempt_cap)
        complete_dir = tmp_path / "rollouts_agent_complete"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_agent_inputs(tmp_path, ("alpha", "alpha", "beta"))),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            disable_health_check=True,
        )
        alpha_replies = iter([{"response": {}, "reward": 1.0}, self._PROVIDER_MASKED])
        alpha_file_while_beta_runs: list[bool] = []

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            if server_name == "beta_environment_server":
                for _ in range(50):
                    if (complete_dir / "alpha.json").exists():
                        break
                    await asyncio.sleep(0.01)
                alpha_file_while_beta_runs.append((complete_dir / "alpha.json").exists())
                return FakeResponse(200, {"response": {}, "reward": 0.0})
            return FakeResponse(200, next(alpha_replies))

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        await RolloutCollectionHelper().run_from_config(config)

        assert alpha_file_while_beta_runs == [False]
        assert sorted(path.name for path in complete_dir.iterdir()) == ["beta.json"]
        # The masked result itself is kept in the output.
        assert len((tmp_path / "rollouts.jsonl").read_bytes().splitlines()) == 3

    async def test_masked_rollout_rerun_by_a_resume_completes_its_agent_with_the_final_score(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """A resume re-runs a masked rollout before its agent is complete, so the file equals the run-wide entry."""
        complete_dir = tmp_path / "rollouts_agent_complete"
        input_fpath = self._write_agent_inputs(tmp_path, ("alpha", "alpha", "beta"))
        first_job_replies = iter([{"response": {}, "reward": 1.0}, self._PROVIDER_MASKED])
        resumed = {"now": False}
        alpha_file_during_rerun: list[bool] = []

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            if server_name == "beta_environment_server":
                return FakeResponse(200, {"response": {}, "reward": 0.0})
            if not resumed["now"]:
                return FakeResponse(200, next(first_job_replies))
            alpha_file_during_rerun.append((complete_dir / "alpha.json").exists())
            return FakeResponse(200, {"response": {}, "reward": 0.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        for resume in (False, True):
            resumed["now"] = resume
            await RolloutCollectionHelper().run_from_config(
                RolloutCollectionConfig(
                    input_jsonl_fpath=str(input_fpath),
                    output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
                    disable_health_check=True,
                    resume_from_cache=resume,
                    allow_unsafe_resume=resume,
                )
            )

        assert alpha_file_during_rerun == [False]
        alpha = orjson.loads((complete_dir / "alpha.json").read_bytes())
        assert (alpha["expected_rollouts"], alpha["completed_rollouts"]) == (2, 2)
        assert alpha["aggregate"]["key_metrics"]["mean/reward"] == 0.5
        run_aggregate = {
            entry[AGENT_REF_KEY_NAME]["name"]: entry
            for entry in orjson.loads((tmp_path / "rollouts_aggregate_metrics.json").read_bytes())
        }
        assert alpha["aggregate"] == run_aggregate["alpha"]

    async def test_a_resume_removes_the_completion_file_of_an_agent_it_reruns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """A completion file an earlier job left for an agent the resume still runs is gone during that rerun."""
        complete_dir = tmp_path / "rollouts_agent_complete"
        output_fpath = tmp_path / "rollouts.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_agent_inputs(tmp_path, ("alpha", "beta"))),
            output_jsonl_fpath=str(output_fpath),
            disable_health_check=True,
            resume_from_cache=True,
            allow_unsafe_resume=True,
        )
        materialized_rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        config.materialized_jsonl_fpath.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in materialized_rows))
        output_fpath.write_bytes(
            b"".join(
                orjson.dumps({**row, "reward": 0.0}) + b"\n"
                for row in materialized_rows
                if row[AGENT_REF_KEY_NAME]["name"] == "beta"
            )
        )
        complete_dir.mkdir()
        (complete_dir / "alpha.json").write_text('{"aggregation_status": "complete"}')
        alpha_file_during_rerun: list[bool] = []

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            alpha_file_during_rerun.append((complete_dir / "alpha.json").exists())
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        await RolloutCollectionHelper().run_from_config(config)

        assert alpha_file_during_rerun == [False]
        alpha = orjson.loads((complete_dir / "alpha.json").read_bytes())
        assert (alpha["expected_rollouts"], alpha["completed_rollouts"]) == (1, 1)

    async def test_an_early_aggregation_that_never_answers_is_recorded_as_an_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """A hung /aggregate_metrics cannot hold the run: the completion file records the timeout."""
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "AGENT_COMPLETE_AGGREGATION_TIMEOUT_S", 0.05)
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_agent_inputs(tmp_path, ("alpha", "beta"))),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            disable_health_check=True,
        )
        alpha_aggregations: list[str] = []

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                if server_name == "alpha_environment_server":
                    alpha_aggregations.append(server_name)
                    if len(alpha_aggregations) == 1:
                        await asyncio.Event().wait()
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        await asyncio.wait_for(RolloutCollectionHelper().run_from_config(config), timeout=30)

        alpha = orjson.loads((tmp_path / "rollouts_agent_complete" / "alpha.json").read_bytes())
        assert alpha["aggregation_status"] == "error"
        assert alpha["aggregate"][AGGREGATION_ERROR_KEY]["type"] == "TimeoutError"
        # The run-wide aggregate is not bounded, and its own call answers.
        run_aggregate = {
            entry[AGENT_REF_KEY_NAME]["name"]: entry
            for entry in orjson.loads((tmp_path / "rollouts_aggregate_metrics.json").read_bytes())
        }
        assert run_aggregate["alpha"]["key_metrics"]["mean/reward"] == 1.0

    async def test_a_cancelled_run_stops_its_completion_tasks_before_it_returns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """No completion task outlives a cancelled run, so none writes a file after the run has stopped."""
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_agent_inputs(tmp_path, ("alpha", "beta"))),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            disable_health_check=True,
        )
        aggregation_started = asyncio.Event()
        aggregation_stopped: list[bool] = []

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                aggregation_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    aggregation_stopped.append(True)
                    raise
            if server_name == "beta_environment_server":
                await asyncio.Event().wait()
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        run = asyncio.create_task(RolloutCollectionHelper().run_from_config(config))
        await asyncio.wait_for(aggregation_started.wait(), timeout=30)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run, timeout=30)

        assert aggregation_stopped == [True]

    @pytest.mark.parametrize("count_failures_as_zero", [False, True], ids=["failure-left-out", "failure-counted"])
    async def test_a_final_failure_settles_its_rollout_so_the_agent_completes_during_the_job(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        count_failures_as_zero: bool,
    ) -> None:
        """A failure no resume will retry is settled: its agent is scored under the run's failure policy at once."""
        # One attempt per rollout, so the failed /run below is final.
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "1")
        complete_dir = tmp_path / "rollouts_agent_complete"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_agent_inputs(tmp_path, ("alpha", "alpha", "beta"))),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            disable_health_check=True,
            route_failures_to_sidecar=True,
            count_failure_classes_as_zero=[AGENT_RUN_ERROR_FAILURE_CLASS] if count_failures_as_zero else [],
        )
        alpha_calls = {"n": 0}
        alpha_file_while_beta_runs: list[bool] = []

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            if server_name == "beta_environment_server":
                for _ in range(50):
                    if (complete_dir / "alpha.json").exists():
                        break
                    await asyncio.sleep(0.01)
                alpha_file_while_beta_runs.append((complete_dir / "alpha.json").exists())
                return FakeResponse(200, {"response": {}, "reward": 0.0})
            alpha_calls["n"] += 1
            return FakeResponse(200, {"response": {}, "reward": 1.0}) if alpha_calls["n"] == 1 else FakeResponse(500)

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        await RolloutCollectionHelper().run_from_config(config)

        assert alpha_file_while_beta_runs == [True]
        alpha = orjson.loads((complete_dir / "alpha.json").read_bytes())
        assert (alpha["expected_rollouts"], alpha["completed_rollouts"], alpha["failed_rollouts"]) == (2, 1, 1)
        assert alpha["aggregate"]["key_metrics"]["mean/reward"] == (0.5 if count_failures_as_zero else 1.0)
        run_aggregate = {
            entry[AGENT_REF_KEY_NAME]["name"]: entry
            for entry in orjson.loads((tmp_path / "rollouts_aggregate_metrics.json").read_bytes())
        }
        assert alpha["aggregate"] == run_aggregate["alpha"]

    async def test_a_retryable_failure_keeps_its_agent_pending_until_a_resume_settles_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """A failure a resume will retry is not settled, so the agent's file waits for the retry and equals the final."""
        monkeypatch.delenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", raising=False)
        complete_dir = tmp_path / "rollouts_agent_complete"
        input_fpath = self._write_agent_inputs(tmp_path, ("alpha", "alpha", "beta"))
        alpha_calls = {"n": 0}
        resumed = {"now": False}

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            if server_name == "beta_environment_server":
                return FakeResponse(200, {"response": {}, "reward": 0.0})
            if resumed["now"]:
                return FakeResponse(200, {"response": {}, "reward": 0.5})
            alpha_calls["n"] += 1
            return FakeResponse(200, {"response": {}, "reward": 1.0}) if alpha_calls["n"] == 1 else FakeResponse(500)

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        alpha_file_after_job: list[bool] = []
        for resume in (False, True):
            resumed["now"] = resume
            await RolloutCollectionHelper().run_from_config(
                RolloutCollectionConfig(
                    input_jsonl_fpath=str(input_fpath),
                    output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
                    disable_health_check=True,
                    route_failures_to_sidecar=True,
                    resume_from_cache=resume,
                    allow_unsafe_resume=resume,
                )
            )
            alpha_file_after_job.append((complete_dir / "alpha.json").exists())

        assert alpha_file_after_job == [False, True]
        alpha = orjson.loads((complete_dir / "alpha.json").read_bytes())
        assert (alpha["expected_rollouts"], alpha["completed_rollouts"], alpha["failed_rollouts"]) == (2, 2, 0)
        assert alpha["aggregate"]["key_metrics"]["mean/reward"] == 0.75
        run_aggregate = {
            entry[AGENT_REF_KEY_NAME]["name"]: entry
            for entry in orjson.loads((tmp_path / "rollouts_aggregate_metrics.json").read_bytes())
        }
        assert alpha["aggregate"] == run_aggregate["alpha"]

    async def test_two_environment_servers_fronting_one_agent_each_get_the_run_wide_label(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """Each server's file is named and labelled as its run-wide entry, and equals it."""
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            "\n".join(
                json.dumps(
                    {
                        "task_id": {"taskset": taskset, "task_id": "t"},
                        "task_input": {"responses_create_params": {"input": taskset}, "task_data": {"id": taskset}},
                    }
                )
                for taskset in ("set_a", "set_b")
            )
            + "\n"
        )
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            environment_server_routes={"set_a": "env_a", "set_b": "env_b"},
            disable_health_check=True,
        )

        async def post(server_name: str, url_path: str, json, **kwargs) -> FakeResponse:
            if url_path == "/aggregate_metrics":
                return FakeResponse(
                    200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump()
                )
            return self._episode_reply(json, {"reward": 1.0 if server_name == "env_a" else 0.0})

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = OmegaConf.create(
            {
                "alpha": {"responses_api_agents": {"impl": {}}},
                **{
                    server: {"environment_servers": {"legacy_agent": {"agent_server": {"name": "alpha"}}}}
                    for server in ("env_a", "env_b")
                },
            }
        )

        await RolloutCollectionHelper().run_from_config(config)

        run_aggregate = {
            entry[NG_ENVIRONMENT_SERVER_KEY]: entry
            for entry in orjson.loads((tmp_path / "rollouts_aggregate_metrics.json").read_bytes())
        }
        complete_dir = tmp_path / "rollouts_agent_complete"
        files = {path.name: orjson.loads(path.read_bytes()) for path in complete_dir.iterdir()}
        assert sorted(files) == ["env_a.json", "env_b.json"]
        for server in ("env_a", "env_b"):
            completion = files[f"{server}.json"]
            assert (
                completion[AGENT_REF_KEY_NAME]["name"] == run_aggregate[server][AGENT_REF_KEY_NAME]["name"] == server
            )
            assert completion["aggregate"] == run_aggregate[server]

    def test_a_rejudged_judge_failure_refreshes_its_agent_completion_file(self, tmp_path: Path) -> None:
        """After the re-judge pass recomputes the run-wide metrics, a file holds its agent's new entry and counts."""
        from nemo_gym.rollouts.rollout_recovery import RunManifest
        from nemo_gym.rollouts.rollout_store import RolloutStore
        from tests.unit_tests.eval.test_rejudge_saved_judge_failures import ANSWER, _settle

        # alpha scored task 0 and failed to judge task 1; beta scored task 2. No config fronts the agents with
        # environment servers, so each agent is its own group.
        rows = [
            {TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: 0, AGENT_REF_KEY_NAME: {"name": agent}}
            for task, agent in enumerate(("alpha", "alpha", "beta"))
        ]
        source = tmp_path / "source.jsonl"
        source.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
        agents = {name: {"responses_api_agents": {}} for name in ("alpha", "beta")}
        output = tmp_path / "rollouts.jsonl"
        with RolloutStore.start_or_resume(
            output, lambda: (rows, RunManifest.create(source, rows, {}, agents)), resume=False
        ) as store:
            for row in store.pending():
                store.record_dispatch(row)
                if row[TASK_INDEX_KEY_NAME] == 1:
                    judge_failure = row | {
                        "_ng_failure_class": "judge_failed",
                        "_ng_failure_id": "judge-1",
                        "failure_kind": "judge_failed",
                        "mask_sample": True,
                        "reward": 0.0,
                        "response": ANSWER,
                    }
                    store.record_outcome(judge_failure)
                else:
                    store.record_outcome(row | {"reward": 1.0, "response": ANSWER})

        # The files collection wrote: alpha scored over its one judged rollout, beta as the run-wide entry has it.
        def entry(agent: str, mean_reward: float) -> dict:
            return {
                AGENT_REF_KEY_NAME: {"name": agent},
                NG_ENVIRONMENT_SERVER_KEY: agent,
                "key_metrics": {"mean/reward": mean_reward},
            }

        complete_dir = tmp_path / "rollouts_agent_complete"
        complete_dir.mkdir()
        before = {
            "alpha": (1, 1, entry("alpha", 1.0)),
            "beta": (1, 0, entry("beta", 1.0)),
            "gamma": (1, 0, entry("gamma", 1.0)),
        }
        for agent, (completed, failed, aggregate) in before.items():
            (complete_dir / f"{agent}.json").write_bytes(
                orjson.dumps(
                    {
                        "schema_version": "1",
                        AGENT_REF_KEY_NAME: {"name": agent},
                        NG_ENVIRONMENT_SERVER_KEY: agent,
                        "expected_rollouts": completed + failed,
                        "completed_rollouts": completed,
                        "failed_rollouts": failed,
                        "completed_at": "2026-01-01T00:00:00+00:00",
                        "aggregation_status": "complete",
                        "aggregate": aggregate,
                    }
                )
            )
        beta_before = (complete_dir / "beta.json").read_bytes()

        # The re-judge pass grades the saved answer correct, then the run-wide metrics are recomputed: alpha is 2/2,
        # beta is unchanged, and gamma has no entry. The first entry carries the run-level health summary.
        _settle(output, judge_failure, 0.5)
        recomputed = [entry("alpha", 0.75) | {"_ng_run_health_metrics": {"metrics": {}}}, entry("beta", 1.0)]
        (tmp_path / "rollouts_aggregate_metrics.json").write_bytes(orjson.dumps(recomputed))

        refresh_agent_complete_files(output, OmegaConf.create({}))

        alpha = orjson.loads((complete_dir / "alpha.json").read_bytes())
        assert (alpha["expected_rollouts"], alpha["completed_rollouts"], alpha["failed_rollouts"]) == (2, 2, 0)
        assert alpha["aggregate"] == entry("alpha", 0.75)
        assert alpha["aggregation_status"] == "complete"
        assert alpha["completed_at"] != "2026-01-01T00:00:00+00:00"
        assert (complete_dir / "beta.json").read_bytes() == beta_before
        assert not (complete_dir / "gamma.json").exists()

    @pytest.mark.parametrize(
        "resume_from_cache, existing_rollouts",
        [(False, True), (True, True), (True, False)],
        ids=["fresh-run", "resume", "resume-missing-output"],
    )
    async def test_batch_manifest_failure_preserves_existing_artifacts(
        self,
        tmp_path: Path,
        resume_from_cache: bool,
        existing_rollouts: bool,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
    ) -> None:
        """Reject an invalid manifest without replacing inputs or clearing saved progress."""
        install_fake_server_client(monkeypatch, AsyncMock(), agent_names=("alpha",))
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            json.dumps(
                {
                    AGENT_REF_KEY_NAME: {"name": "alpha"},
                    TASK_SOURCE_KEY_NAME: "alpha_source",
                    "responses_create_params": {"input": []},
                }
            )
            + "\n"
        )
        output_fpath = tmp_path / "rollouts.jsonl"
        failures_fpath = _failures_path_for(output_fpath)
        manifest_fpath = tmp_path / "batch_manifest.json"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            batch_manifest_fpath=str(manifest_fpath),
            disable_health_check=True,
            resume_from_cache=resume_from_cache,
        )
        materialized_rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        cached_row = deepcopy(materialized_rows[0])
        cached_row["responses_create_params"]["input"] = [{"role": "user", "content": "original prompt"}]
        saved_artifacts = {
            config.materialized_jsonl_fpath: orjson.dumps(cached_row) + b"\n",
            failures_fpath: orjson.dumps({**cached_row, "_ng_failure_class": "agent_error"}) + b"\n",
            tmp_path / "batch_status.json": b'{"members": {}}\n',
        }
        if existing_rollouts:
            saved_artifacts[output_fpath] = orjson.dumps({**cached_row, "reward": 1.0}) + b"\n"
        for path, content in saved_artifacts.items():
            path.write_bytes(content)

        observations = observe_materialized_rows(materialized_rows)
        observed = observations["alpha"]
        manifest_fpath.write_bytes(
            orjson.dumps(
                {
                    "schema_version": "1",
                    "members": {
                        "alpha-benchmark": {
                            "agent_name": "alpha",
                            "task_sources": observed.task_sources,
                            "dataset_sha256": "0" * 64,
                            "expected_task_count": observed.task_count,
                            "expected_rollout_count": observed.rollout_count,
                            "repeat_policy": observed.repeat_policy.model_dump(),
                            "resolved_recipe_sha256": "a" * 64,
                            "metric_keys": ["mean/reward"],
                        }
                    },
                }
            )
        )

        message = (
            "legacy cache is incomplete" if resume_from_cache and not existing_rollouts else "dataset_sha256 mismatch"
        )
        with pytest.raises(ConfigError, match=message):
            await RolloutCollectionHelper().run_from_config(config)

        for path, content in saved_artifacts.items():
            assert path.read_bytes() == content, f"Manifest validation changed {path.name}"
        assert output_fpath.exists() == existing_rollouts

    async def test_run_examples_queues_preordered_rows_deterministically(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        examples = [
            {
                AGENT_REF_KEY_NAME: {"name": agent},
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for task_index, agent in enumerate(("alpha", "beta", "alpha", "beta"))
        ]
        started = []
        first_wave_started = asyncio.Event()
        release = asyncio.Event()

        async def post(
            server_name: str,
            url_path: str,
            json: dict,
            *,
            _resend_after_disconnect: bool = True,
            _max_num_tries: int | None = None,
            _on_transport_failure=None,
        ) -> FakeResponse:
            assert url_path == "/run"
            started.append((json[AGENT_REF_KEY_NAME]["name"], json[TASK_INDEX_KEY_NAME]))
            if len(started) == 2:
                first_wave_started.set()
            await release.wait()
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta"))

        with pytest.warns(DeprecationWarning, match="legacy path"):
            completions = RolloutCollectionHelper()._run_examples_with_metadata(
                examples, semaphore=asyncio.Semaphore(2)
            )
        await asyncio.sleep(0)
        assert started == []
        completion_waiters = list(completions)
        collection = asyncio.gather(*completion_waiters)
        try:
            await asyncio.wait_for(first_wave_started.wait(), timeout=1)
            assert started == [("alpha", 0), ("beta", 1)]
        finally:
            release.set()
            await collection

        assert started == [("alpha", 0), ("beta", 1), ("alpha", 2), ("beta", 3)]

    @pytest.mark.parametrize("limit", [1, 2, 3])
    async def test_global_limit_is_shared_across_agents(self, monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
        """Mixed-agent work fills but never exceeds the single shared limit."""
        examples = [
            {
                AGENT_REF_KEY_NAME: {"name": agent},
                TASK_SOURCE_KEY_NAME: agent,
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for task_index, agent in enumerate(("alpha", "beta", "alpha", "beta", "alpha", "beta"))
        ]
        active_by_agent = Counter()
        active_total = 0
        max_active_total = 0
        first_wave_started = asyncio.Event()
        release = asyncio.Event()

        async def post(
            server_name: str,
            url_path: str,
            json: dict,
            *,
            _resend_after_disconnect: bool = True,
            _max_num_tries: int | None = None,
            _on_transport_failure=None,
        ) -> FakeResponse:
            nonlocal active_total, max_active_total
            assert url_path == "/run"
            active_total += 1
            active_by_agent[json[AGENT_REF_KEY_NAME]["name"]] += 1
            max_active_total = max(max_active_total, active_total)
            if active_total == limit:
                first_wave_started.set()
            try:
                await release.wait()
                return FakeResponse(200, {"response": {}, "reward": 1.0})
            finally:
                active_total -= 1
                active_by_agent[json[AGENT_REF_KEY_NAME]["name"]] -= 1

        server_client = install_fake_server_client(
            monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "beta")
        )
        completions = RolloutCollectionHelper()._run_examples_with_metadata(
            examples,
            semaphore=asyncio.Semaphore(limit),
        )
        collection = asyncio.gather(*list(completions))

        try:
            await asyncio.wait_for(first_wave_started.wait(), timeout=1)
            assert active_total == limit
            assert active_by_agent == Counter(row[AGENT_REF_KEY_NAME]["name"] for row in examples[:limit])
        finally:
            release.set()
            await collection

        assert max_active_total == limit
        assert active_total == 0
        assert server_client.post.await_count == len(examples)

    async def test_single_agent_can_use_all_global_slots(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The global limit does not reserve slots for other configured agents."""
        examples = [
            {
                AGENT_REF_KEY_NAME: {"name": "gamma"},
                TASK_SOURCE_KEY_NAME: "gamma",
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for task_index in range(3)
        ]
        active = 0
        all_started = asyncio.Event()
        release = asyncio.Event()

        async def post(
            server_name: str,
            url_path: str,
            json: dict,
            *,
            _resend_after_disconnect: bool = True,
            _max_num_tries: int | None = None,
            _on_transport_failure=None,
        ) -> FakeResponse:
            nonlocal active
            assert server_name == "gamma_environment_server"
            assert url_path == "/run"
            active += 1
            if active == 3:
                all_started.set()
            try:
                await release.wait()
                return FakeResponse(200, {"response": {}, "reward": 1.0})
            finally:
                active -= 1

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("alpha", "gamma"))
        completions = RolloutCollectionHelper().run_examples(
            examples,
            semaphore=asyncio.Semaphore(3),
        )
        collection = asyncio.gather(*list(completions))

        try:
            await asyncio.wait_for(all_started.wait(), timeout=1)
            assert active == 3
        finally:
            release.set()
            await collection

    async def test_run_from_config_preserves_audio_metadata_with_sampling_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """Sampling overrides must retain archive references through materialization and dispatch."""
        audio_ref = json.dumps({"archive": "alpaca.tar", "member": "alpacaeval_full/test_0.wav"})
        chat_template_kwargs = json.dumps({"enable_thinking": True})
        source_row = {
            "agent_ref": {"name": "my_agent"},
            "responses_create_params": {
                "input": [{"role": "user", "content": "Please provide a response to the audio prompt."}],
                "temperature": 0.1,
                "metadata": {
                    "audio_ref": audio_ref,
                    "chat_template_kwargs": chat_template_kwargs,
                    "extra_body": json.dumps({"top_k": 10, "min_p": 0.1}),
                },
            },
        }
        original_row = deepcopy(source_row)
        source_bytes = orjson.dumps(source_row) + b"\n"
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(source_bytes)
        sampling_extra_body = json.dumps({"top_k": 20})
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            responses_create_params={"temperature": 0.6, "metadata": {"extra_body": sampling_extra_body}},
            disable_aggregation=True,
        )
        post = AsyncMock(return_value=FakeResponse(200, {"reward": 1.0, "response": {}}))
        install_fake_server_client(monkeypatch, post)

        await RolloutCollectionHelper().run_from_config(config)

        [materialized] = [orjson.loads(line) for line in config.materialized_jsonl_fpath.read_bytes().splitlines()]
        expected_params = {
            "input": original_row["responses_create_params"]["input"],
            "temperature": 0.6,
            "metadata": {
                "audio_ref": audio_ref,
                "chat_template_kwargs": chat_template_kwargs,
                "extra_body": sampling_extra_body,
            },
        }
        assert materialized["responses_create_params"] == expected_params
        post.assert_awaited_once()
        assert post.call_args.kwargs["url_path"] == "/run"
        assert post.call_args.kwargs["json"]["responses_create_params"] == expected_params
        assert input_fpath.read_bytes() == source_bytes
        assert source_row == original_row

    @pytest.mark.parametrize(
        "row_metadata, override_metadata, expected_metadata",
        [
            ({"audio_ref": "audio", "shared": "row"}, {"shared": "run"}, {"audio_ref": "audio", "shared": "run"}),
            ({"audio_ref": "audio"}, None, None),
            (None, {"extra_body": '{"top_k":20}'}, {"extra_body": '{"top_k":20}'}),
            ({"audio_ref": "audio"}, {}, {"audio_ref": "audio"}),
        ],
    )
    def test_responses_overrides_merge_metadata_without_merging_other_fields(
        self, tmp_path: Path, row_metadata: dict | None, override_metadata: dict | None, expected_metadata: dict | None
    ) -> None:
        source_row = {
            "agent_ref": {"name": "my_agent"},
            "responses_create_params": {
                "input": [{"role": "user", "content": "row input"}],
                "metadata": row_metadata,
                "temperature": 0.1,
            },
        }
        original_row = deepcopy(source_row)
        config = RolloutCollectionConfig(
            input_jsonl_fpath="<in-memory>",
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            responses_create_params={
                "input": [{"role": "user", "content": "run input"}],
                "metadata": override_metadata,
                "temperature": 0.6,
            },
        )

        [row] = RolloutCollectionHelper._preprocess_raw_rows([(0, json.dumps(source_row), source_row.copy())], config)

        assert row["responses_create_params"] == {
            "input": [{"role": "user", "content": "run input"}],
            "metadata": expected_metadata,
            "temperature": 0.6,
        }
        assert source_row == original_row

    def test_rollout_request_debug_summary_compact(self) -> None:
        row = {
            AGENT_REF_KEY_NAME: {"name": "my_agent"},
            TASK_INDEX_KEY_NAME: 12,
            ROLLOUT_INDEX_KEY_NAME: 3,
            ROLLOUT_ID_KEY_NAME: "caller-capture-id",
            "env_specific_metadata": "do not include",
            "responses_create_params": {
                "input": "large prompt",
                "tools": ["large schema"],
                "metadata": {"nemo_rl_rollout_purpose": "evaluation"},
            },
            "trajectory_identity": {"task_id": "task-logical", "rollout_id": "rollout-logical"},
        }

        assert _rollout_request_debug_summary(row) == {
            "agent_name": "my_agent",
            TASK_INDEX_KEY_NAME: 12,
            ROLLOUT_INDEX_KEY_NAME: 3,
            ROLLOUT_ID_KEY_NAME: "caller-capture-id",
        }

    @pytest.mark.parametrize("output_type", ["function_call_output", "custom_tool_call_output"])
    def test_build_trajectory_record_merges_all_evidence_sources(self, output_type: str) -> None:
        row = {TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 3}
        result = {
            "ng_trajectory": {
                "task_id": "2",
                "rollout_id": "2-3",
                "invocations": [
                    {
                        "invocation_id": "root",
                        "status": "completed",
                        "conversation": [
                            {"type": output_type, "call_id": "tool-1", "output": "result"},
                            {"type": output_type, "call_id": "observed-only", "output": "new"},
                        ],
                    }
                ],
                "tool_calls": [
                    {"invocation_id": "root", "tool_call_id": "producer-only", "output": "kept"},
                    {
                        "invocation_id": "root",
                        "tool_call_id": "tool-1",
                        "output": "stale",
                        "status": "failed",
                        "started_at": 10.2,
                        "completed_at": 10.4,
                        "duration_ms": 200.0,
                    },
                ],
            },
            "ng_agent_observations": {
                "source": "test",
                "records": [
                    {
                        "kind": "agent_invocation",
                        "invocation_id": "root",
                    },
                    {
                        "kind": "agent_invocation",
                        "invocation_id": "observed",
                    },
                    {
                        "kind": "tool_call",
                        "invocation_id": "root",
                        "tool_call_id": "tool-1",
                    },
                    {
                        "kind": "tool_call",
                        "invocation_id": "root",
                        "tool_call_id": "observed-only",
                        "status": "completed",
                        "started_at": 10.2,
                        "completed_at": 10.4,
                        "duration_ms": 200.0,
                    },
                ],
            },
            "ng_model_call_capture": {"calls": [{"model_call_id": "capture-only"}]},
        }

        trajectory = _build_trajectory_record(row, result)
        producer_only, merged, observed_only = trajectory.tool_calls

        assert [invocation.invocation_id for invocation in trajectory.invocations] == ["root", "observed"]
        assert trajectory.invocations[0].status == "completed"
        assert len(trajectory.invocations[0].conversation) == 2
        assert [call.model_call_id for call in trajectory.model_calls] == ["capture-only"]
        assert producer_only.tool_call_id == "producer-only" and producer_only.output == "kept"
        assert (merged.output, merged.status, merged.started_at, merged.completed_at, merged.duration_ms) == (
            "result",
            "failed",
            10.2,
            10.4,
            200.0,
        )
        assert observed_only.tool_call_id == "observed-only" and observed_only.output == "new"

    def test_build_trajectory_record_normalizes_identity_and_merges_model_calls(self) -> None:
        row = {TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 3, "task_id": "collector-task"}
        result = {
            "ng_trajectory": {
                "task_id": "producer-task",
                "rollout_id": "producer-rollout",
                "turns": [
                    {
                        "invocation_id": "root",
                        "task_id": "producer-task",
                        "rollout_id": "producer-rollout",
                        "turn_no": 1,
                        "timestamp": 1.0,
                        "step_count": 0,
                    }
                ],
                "model_calls": [
                    {"model_call_id": "producer-only", "request": "kept"},
                    {
                        "model_call_id": "shared",
                        "request": "stale",
                        "response_metadata": {"model": "producer-model"},
                    },
                ],
            },
            "ng_model_call_capture": {
                "calls": [
                    {
                        "model_call_id": "shared",
                        "request": "captured",
                        "response": {"status": "incomplete"},
                        "response_status": "completed",
                    },
                    {"model_call_id": "capture-only", "request": "new"},
                ]
            },
        }

        trajectory = _build_trajectory_record(row, result)

        assert (trajectory.task_id, trajectory.rollout_id) == ("collector-task", "2-3")
        assert (trajectory.turns[0].task_id, trajectory.turns[0].rollout_id) == ("collector-task", "2-3")
        assert {gap.code for gap in trajectory.gaps} >= {"producer_trajectory_identity_mismatch"}
        assert [call.model_call_id for call in trajectory.model_calls] == ["producer-only", "shared", "capture-only"]
        assert [call.request for call in trajectory.model_calls] == ["kept", "captured", "new"]
        assert trajectory.model_calls[1].response_metadata.model_dump(exclude_none=True) == {
            "model": "producer-model",
            "response_status": "completed",
        }

    def test_trajectory_model_call_carries_the_captured_agent_instance_and_kind(self) -> None:
        row = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        result = {
            "ng_model_call_capture": {
                "calls": [
                    {"model_call_id": "named", "agent_instance": "judge.1", "agent_kind": "judge"},
                    {"model_call_id": "unnamed"},
                ]
            }
        }

        trajectory = _build_trajectory_record(row, result)

        assert [(call.model_call_id, call.agent_instance, call.agent_kind) for call in trajectory.model_calls] == [
            ("named", "judge.1", "judge"),
            ("unnamed", None, None),
        ]

    def test_trajectory_keeps_each_captured_calls_total_duration(self) -> None:
        # A saved row keeps every captured call's start, end and total duration, a failed call's too, so a reader can
        # tell how long the model server took inside the agent's window.
        row = {TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 3}
        result = {
            "ng_model_call_capture": {
                "calls": [
                    {
                        "model_call_id": "ok",
                        "started_at": 100.0,
                        "completed_at": 101.5,
                        "status_code": 200,
                        "latency_ttft_ms": 40.0,
                        "latency_total_ms": 1500.0,
                    },
                    {
                        "model_call_id": "failed",
                        "started_at": 102.0,
                        "completed_at": 132.0,
                        "status_code": 503,
                        "error_category": "upstream_error",
                        "latency_total_ms": 30000.0,
                    },
                ]
            }
        }

        calls = _build_trajectory_record(row, result).model_calls

        assert [(call.started_at, call.completed_at, call.duration_ms) for call in calls] == [
            (100.0, 101.5, 1500.0),
            (102.0, 132.0, 30000.0),
        ]
        assert calls[0].response_metadata.latency_ttft_ms == 40.0

    def test_trajectory_projection_failure_preserves_rollout(self) -> None:
        row = {TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 3}
        result = {
            "ng_model_call_capture": {
                "calls": [
                    {
                        "model_call_id": "model-1",
                        "latency_total_ms": -1,
                        "request": {"input": "question"},
                        "response": {"output": "answer"},
                    }
                ]
            }
        }

        _attach_trajectory_record(row, result)

        assert "ng_trajectory" not in result
        assert result["ng_model_call_capture"]["gaps"][-1]["code"] == "trajectory_projection_failed"
        assert result["ng_model_call_capture"]["calls"][0]["request"] == {"input": "question"}
        assert result["ng_model_call_capture"]["calls"][0]["response"] == {"output": "answer"}

    def test_trajectory_projection_failure_without_attachment_keeps_gap(self, monkeypatch) -> None:
        row = {TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 3}
        result = {"ng_trajectory": {}}
        monkeypatch.setattr(
            nemo_gym.rollouts.trajectory_builder, "_build_trajectory_record", MagicMock(side_effect=ValueError)
        )

        _attach_trajectory_record(row, result)

        assert result["ng_trajectory"]["gaps"] == [
            {"code": "trajectory_projection_failed", "invocation_id": None, "detail": "ValueError"}
        ]

    def test_rollout_for_export_keeps_canonical_facts_without_trajectory_or_capture_payloads(self) -> None:
        result = {
            "response": {"output": "existing rollout content"},
            "ng_trajectory": {
                "task_id": "task",
                "rollout_id": "task-0",
                "invocations": [
                    {
                        "invocation_id": "root",
                        "status": "completed",
                        "conversation": [{"role": "user", "content": "trajectory secret"}],
                    }
                ],
                "verifier_invocations": [{"invocation_id": "verify-1", "status": "completed"}],
                "model_calls": [
                    {
                        "model_call_id": "model-1",
                        "request": {"input": "request secret"},
                        "response": {"output": "response secret"},
                        "response_metadata": {"status_code": 200},
                    }
                ],
                "turns": [
                    {
                        "invocation_id": "root",
                        "task_id": "task",
                        "rollout_id": "task-0",
                        "turn_no": 1,
                        "timestamp": 1.0,
                        "step_count": 1,
                        "question": "question secret",
                        "answer": "answer secret",
                        "reasoning_content": "reasoning secret",
                    }
                ],
                "tool_calls": [
                    {
                        "invocation_id": "root",
                        "tool_call_id": "tool-1",
                        "status": "failed",
                        "error_type": "TimeoutError",
                        "duration_ms": 12.0,
                        "output": "tool secret",
                    }
                ],
                "gaps": [{"code": "resolution_unavailable"}],
            },
            "ng_model_call_capture": {
                "calls": [
                    {
                        "model_call_id": "model-1",
                        "request": {"input": "request secret"},
                        "response": {"output": "response secret"},
                        "request_raw": "raw request secret",
                        "response_raw": "raw response secret",
                    }
                ],
            },
        }

        sanitized = _rollout_for_export(result)

        trajectory = sanitized["ng_trajectory"]
        assert trajectory["verifier_invocations"] == result["ng_trajectory"]["verifier_invocations"]
        assert trajectory["invocations"] == [{"invocation_id": "root", "status": "completed"}]
        assert trajectory["model_calls"] == [{"model_call_id": "model-1", "response_metadata": {"status_code": 200}}]
        assert trajectory["tool_calls"] == [
            {
                "invocation_id": "root",
                "tool_call_id": "tool-1",
                "status": "failed",
                "error_type": "TimeoutError",
                "duration_ms": 12.0,
            }
        ]
        assert trajectory["gaps"] == result["ng_trajectory"]["gaps"]
        assert trajectory["turns"] == [
            {
                "invocation_id": "root",
                "task_id": "task",
                "rollout_id": "task-0",
                "turn_no": 1,
                "timestamp": 1.0,
                "step_count": 1,
            }
        ]
        assert b"secret" not in orjson.dumps(sanitized)
        assert sanitized["ng_model_call_capture"]["calls"] == [{"model_call_id": "model-1"}]
        assert sanitized["response"] == result["response"]
        assert result["ng_model_call_capture"]["calls"][0]["request"] == {"input": "request secret"}
        assert "ng_trajectory" in result
        malformed = (
            {"ng_model_call_capture": "secret"},
            {"ng_model_call_capture": {"calls": {"request": "secret"}}},
            {"ng_model_call_capture": {"calls": ["secret", {"request": "secret"}]}},
        )
        for malformed_result in malformed:
            sanitized = _rollout_for_export(malformed_result)
            assert b"secret" not in orjson.dumps(sanitized)

    def test_build_ng_perf_absent_without_trajectory(self) -> None:
        assert _build_ng_perf({}, rollout_latency_ms=12.0) is None
        assert _build_ng_perf({NG_TRAJECTORY_KEY: "not-a-dict"}, rollout_latency_ms=12.0) is None

    def test_build_ng_perf_absent_when_trajectory_invalid(self) -> None:
        result = {NG_TRAJECTORY_KEY: {"invocations": [{"invocation_id": "root"}, {"invocation_id": "root"}]}}
        assert _build_ng_perf(result, rollout_latency_ms=12.0) is None

    def test_build_ng_perf_absent_without_invocations(self) -> None:
        result = {NG_TRAJECTORY_KEY: {"task_id": "t", "rollout_id": "t-0", "invocations": []}}
        assert _build_ng_perf(result, rollout_latency_ms=12.0) is None

    def test_build_ng_perf_sums_owned_calls_and_matched_tool_calls(self) -> None:
        result = {
            NG_TRAJECTORY_KEY: {
                "task_id": "t",
                "rollout_id": "t-0",
                "invocations": [
                    {
                        "invocation_id": "root",
                        "model_calls": [{"model_call_id": "call-1"}],
                    },
                    {
                        "invocation_id": "sub",
                        "model_calls": [{"model_call_id": "call-2"}, {"model_call_id": "unresolved-response"}],
                    },
                ],
                "tool_calls": [
                    {"invocation_id": "root", "tool_call_id": "t1"},
                    {"invocation_id": "sub", "tool_call_id": "t2"},
                    {"invocation_id": "sub", "tool_call_id": "t3"},
                    # Orphaned: no invocation in this trajectory owns "ghost".
                    {"invocation_id": "ghost", "tool_call_id": "t4"},
                ],
                "model_calls": [
                    {
                        "model_call_id": "call-1",
                        "token_stats": {
                            "prompt_tokens": 100,
                            "completion_tokens": 20,
                            "cached_tokens": 10,
                        },
                    },
                    {
                        "model_call_id": "call-2",
                        "token_stats": {
                            "prompt_tokens": 50,
                            "completion_tokens": 5,
                            "reasoning_tokens": 3,
                        },
                    },
                    # Present in raw capture but never referenced by any invocation's
                    # model_calls (e.g. compaction-owned, or unjoined) -- must not be summed.
                    {
                        "model_call_id": "unowned",
                        "token_stats": {"prompt_tokens": 999, "completion_tokens": 999},
                    },
                ],
            }
        }

        ng_perf = _build_ng_perf(result, rollout_latency_ms=1234.5)

        assert ng_perf == {
            "num_turns": 2,
            "num_tool_calls": 3,
            "token_observability_coverage": 1.0,
            "prompt_tokens": 150,
            "cached_prompt_tokens": 10,
            "completion_tokens": 25,
            "reasoning_tokens": 3,
            "total_latency_ms": 1234.5,
        }

    def test_build_ng_perf_omits_absent_token_fields_and_latency(self) -> None:
        # No model_calls/tool_calls at all on the trajectory, and no independent latency
        # measurement, so every optional ng_perf field must be *absent*, not present-as-None.
        result = {
            NG_TRAJECTORY_KEY: {
                "task_id": "t",
                "rollout_id": "t-0",
                "invocations": [{"invocation_id": "root"}],
            }
        }

        ng_perf = _build_ng_perf(result, rollout_latency_ms=None)

        for absent_key in (
            "prompt_tokens",
            "cached_prompt_tokens",
            "completion_tokens",
            "reasoning_tokens",
            "total_latency_ms",
        ):
            assert absent_key not in ng_perf
        assert ng_perf == {"num_turns": 1, "num_tool_calls": 0, "token_observability_coverage": 0.0}

    def test_build_ng_perf_dedupes_model_call_claimed_by_two_invocations(self) -> None:
        # Simulates a join_agent_model_calls conflict: the losing invocation keeps an
        # unresolved ref pointing at a model_call_id another invocation already claimed. Tokens
        # for that call must be counted once, not twice.
        result = {
            NG_TRAJECTORY_KEY: {
                "task_id": "t",
                "rollout_id": "t-0",
                "invocations": [
                    {"invocation_id": "root", "model_calls": [{"model_call_id": "shared"}]},
                    {"invocation_id": "sub", "model_calls": [{"model_call_id": "shared"}]},
                ],
                "model_calls": [
                    {"model_call_id": "shared", "token_stats": {"prompt_tokens": 100, "completion_tokens": 10}},
                ],
            }
        }

        ng_perf = _build_ng_perf(result, rollout_latency_ms=None)

        # Token dedup must not erase the losing invocation from the turn count: the shared
        # call contributes one owned-call turn to "root", and "sub" -- a real conversation
        # left with no owned calls -- still counts as at least one turn.
        assert ng_perf["num_turns"] == 2
        assert ng_perf["prompt_tokens"] == 100
        assert ng_perf["completion_tokens"] == 10
        assert ng_perf["token_observability_coverage"] == 0.5

    def test_ng_perf_matches_model_calls_by_response_id_pair_like_simple_agent(self) -> None:
        # Integration test: simple_agent sets result["ng_trajectory"] directly (see
        # responses_api_agents/simple_agent/app.py), bypassing join_agent_model_calls
        # entirely -- so its ModelCallRef is never canonicalized with a model_call_id and only
        # ever carries (model_ref, response_id). Token fields must still populate.
        row = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        result = {
            NG_TRAJECTORY_KEY: {
                "task_id": "0",
                "rollout_id": "0-0",
                "invocations": [
                    {
                        "invocation_id": "root",
                        "model_calls": [
                            {
                                "model_ref": {"type": "responses_api_models", "name": "policy_model"},
                                "response_id": "resp_123",
                            }
                        ],
                    }
                ],
            },
            "ng_model_call_capture": {
                "calls": [
                    {
                        "model_call_id": "captured-1",
                        "response_id": "resp_123",
                        "model_ref": {"type": "responses_api_models", "name": "policy_model"},
                        "tokens_in": 100,
                        "tokens_out": 20,
                    }
                ]
            },
        }

        _attach_trajectory_record(row, result)
        ng_perf = _build_ng_perf(result, rollout_latency_ms=None)

        assert ng_perf["prompt_tokens"] == 100
        assert ng_perf["completion_tokens"] == 20

    def test_ng_perf_does_not_guess_an_ambiguous_response_id_match(self) -> None:
        # Two captured calls share the same (model_ref, response_id) pair -- the ref must
        # resolve to no match rather than guessing either one, so its tokens stay uncounted.
        row = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        result = {
            NG_TRAJECTORY_KEY: {
                "task_id": "0",
                "rollout_id": "0-0",
                "invocations": [
                    {
                        "invocation_id": "root",
                        "model_calls": [
                            {
                                "model_ref": {"type": "responses_api_models", "name": "policy_model"},
                                "response_id": "resp_dup",
                            }
                        ],
                    }
                ],
            },
            "ng_model_call_capture": {
                "calls": [
                    {
                        "model_call_id": "captured-1",
                        "response_id": "resp_dup",
                        "model_ref": {"type": "responses_api_models", "name": "policy_model"},
                        "tokens_in": 100,
                        "tokens_out": 20,
                    },
                    {
                        "model_call_id": "captured-2",
                        "response_id": "resp_dup",
                        "model_ref": {"type": "responses_api_models", "name": "policy_model"},
                        "tokens_in": 999,
                        "tokens_out": 999,
                    },
                ]
            },
        }

        _attach_trajectory_record(row, result)
        ng_perf = _build_ng_perf(result, rollout_latency_ms=None)

        assert "prompt_tokens" not in ng_perf
        assert "completion_tokens" not in ng_perf

    def test_build_ng_perf_counts_explicit_turns_over_invocations(self) -> None:
        # simple_agent-style trajectory: the whole multi-turn loop runs under a single "root"
        # invocation with one TrajectoryTurn per step. num_turns must count the turns (3), not
        # the invocations (1) -- otherwise tokens-per-turn degenerates into total tokens.
        result = {
            NG_TRAJECTORY_KEY: {
                "task_id": "t",
                "rollout_id": "t-0",
                "invocations": [{"invocation_id": "root", "model_calls": [{"model_call_id": "call-1"}]}],
                "turns": [
                    {
                        "invocation_id": "root",
                        "task_id": "t",
                        "rollout_id": "t-0",
                        "turn_no": turn_no,
                        "timestamp": 1.0,
                        "step_count": 0,
                    }
                    for turn_no in (1, 2, 3)
                ],
                "model_calls": [
                    {"model_call_id": "call-1", "token_stats": {"prompt_tokens": 100, "completion_tokens": 30}},
                ],
            }
        }

        ng_perf = _build_ng_perf(result, rollout_latency_ms=None)

        assert ng_perf["num_turns"] == 3
        assert ng_perf["completion_tokens"] == 30
        assert ng_perf["token_observability_coverage"] == pytest.approx(1 / 3)

    def test_build_ng_perf_sums_turns_across_invocations_with_per_invocation_fallback(self) -> None:
        # Hybrid trajectory: "root" emits explicit TrajectoryTurn records (2 turns), "sub-a"
        # emits none but owns 4 resolved model calls, "sub-b" emits nothing at all. Each
        # invocation contributes its own best turn count: 2 + 4 + 1 = 7.
        result = {
            NG_TRAJECTORY_KEY: {
                "task_id": "t",
                "rollout_id": "t-0",
                "invocations": [
                    {"invocation_id": "root"},
                    {"invocation_id": "sub-a", "model_calls": [{"model_call_id": f"call-{i}"} for i in range(4)]},
                    {"invocation_id": "sub-b"},
                ],
                "turns": [
                    {
                        "invocation_id": "root",
                        "task_id": "t",
                        "rollout_id": "t-0",
                        "turn_no": turn_no,
                        "timestamp": 1.0,
                        "step_count": 0,
                    }
                    for turn_no in (1, 2)
                ],
                "model_calls": [
                    {"model_call_id": f"call-{i}", "token_stats": {"completion_tokens": 10}} for i in range(4)
                ],
            }
        }

        ng_perf = _build_ng_perf(result, rollout_latency_ms=None)

        assert ng_perf["num_turns"] == 7
        assert ng_perf["completion_tokens"] == 40
        assert ng_perf["token_observability_coverage"] == pytest.approx(4 / 7)

    def test_attach_ng_perf_absent_when_observability_disabled(self) -> None:
        result = {
            NG_TRAJECTORY_KEY: {
                "task_id": "t",
                "rollout_id": "t-0",
                "invocations": [{"invocation_id": "root"}],
            },
        }

        _attach_ng_perf(result, observability_enabled=False, rollout_latency_ms=42.0)

        assert NG_PERF_KEY not in result

    def test_attach_ng_perf_sets_ng_perf_when_enabled(self) -> None:
        result = {
            NG_TRAJECTORY_KEY: {
                "task_id": "t",
                "rollout_id": "t-0",
                "invocations": [{"invocation_id": "root"}],
            },
        }

        _attach_ng_perf(result, observability_enabled=True, rollout_latency_ms=42.0)

        assert result[NG_PERF_KEY] == {
            "num_turns": 1,
            "num_tool_calls": 0,
            "token_observability_coverage": 0.0,
            "total_latency_ms": 42.0,
        }

    def test_attach_ng_perf_swallows_build_errors(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # An unexpected assembly failure must never take down rollout collection over an observability side-channel.
        # A trajectory that does produce ng_perf, so the test fails if the patch misses the function that is called.
        result = {NG_TRAJECTORY_KEY: {"task_id": "t", "rollout_id": "t-0", "invocations": [{"invocation_id": "root"}]}}
        build_ng_perf = MagicMock(side_effect=ValueError)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_perf, "_build_ng_perf", build_ng_perf)

        _attach_ng_perf(result, observability_enabled=True, rollout_latency_ms=42.0)

        build_ng_perf.assert_called_once()
        assert NG_PERF_KEY not in result

    async def test_run_examples_always_logs_payload_free_failed_run_summary(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        row = {
            AGENT_REF_KEY_NAME: {"name": "my_agent"},
            TASK_INDEX_KEY_NAME: 7,
            ROLLOUT_INDEX_KEY_NAME: 0,
            "env_specific_metadata": "do not log this either",
            "responses_create_params": {"input": "do not log this"},
        }
        response = MagicMock()
        response.status = 500

        mock_server_client = MagicMock()
        mock_server_client.post = AsyncMock(return_value=response)
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                "my_agent": {"responses_api_agents": {"impl": {}}},
                "my_environment_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "my_agent"}}}
                },
            }
        )

        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "setup_server_client_utils",
            lambda *args, **kwargs: mock_server_client,
        )

        async def fail_raise_for_status(_response):
            raise RuntimeError("boom")

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", fail_raise_for_status)
        with pytest.raises(RuntimeError, match="boom"):
            await next(RolloutCollectionHelper().run_examples([row]))

        assert mock_server_client.post.await_args.kwargs["json"] is row
        assert ROLLOUT_ID_KEY_NAME not in row
        assert "retry_transport_errors" not in mock_server_client.post.await_args.kwargs

        captured = capsys.readouterr()
        assert "[rollout_collection] /run failed status=500" in captured.out
        assert '"_ng_task_index": 7' in captured.out
        assert '"_ng_rollout_index": 0' in captured.out
        assert '"agent_name": "my_agent"' in captured.out
        assert "env_specific_metadata" not in captured.out
        assert "do not log this either" not in captured.out
        assert "responses_create_params" not in captured.out
        assert "do not log this" not in captured.out

    @pytest.mark.parametrize("debug_enabled", [False, True])
    async def test_run_examples_logs_dispatch_only_when_request_debug_is_enabled(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        debug_enabled: bool,
    ) -> None:
        row = {
            AGENT_REF_KEY_NAME: {"name": "my_agent"},
            TASK_INDEX_KEY_NAME: 7,
            ROLLOUT_INDEX_KEY_NAME: 0,
            "responses_create_params": {"input": "do not log this"},
        }
        install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, {"reward": 1.0})))
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "is_global_aiohttp_client_request_debug_enabled",
            lambda: debug_enabled,
        )

        await next(RolloutCollectionHelper().run_examples([row]))

        captured = capsys.readouterr().out
        if not debug_enabled:
            assert "[rollout_collection] /run dispatch" not in captured
            return
        assert "[rollout_collection] /run dispatch" in captured
        assert '"_ng_task_index": 7' in captured
        assert "do not log this" not in captured

    async def test_run_examples_keeps_index_derived_capture_ids_for_legacy_rows(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        source_row = {
            AGENT_REF_KEY_NAME: {"name": "my_agent"},
            TASK_INDEX_KEY_NAME: 7,
            ROLLOUT_INDEX_KEY_NAME: 0,
            "responses_create_params": {"input": "solve"},
        }
        source_snapshot = json.loads(json.dumps(source_row))
        mock_server_client = install_fake_server_client(
            monkeypatch, AsyncMock(return_value=FakeResponse(200, {"reward": 1.0}))
        )
        helper = RolloutCollectionHelper()

        first_row, first_result = await next(helper.run_examples([source_row]))
        second_row, second_result = await next(helper.run_examples([source_row]))

        # No capture id is invented, so the capture key stays "{task}-{rollout}" and a
        # resumed attempt decodes to the same rollout as the first one.
        assert first_row is source_row
        assert second_row is source_row
        assert source_row == source_snapshot
        assert all(call.kwargs["json"] is source_row for call in mock_server_client.post.await_args_list)
        assert maybe_rollout_id_from_run_body(source_row) == "7-0"
        resumed_key = maybe_rollout_id_from_run_body({**source_row, ATTEMPT_INDEX_KEY_NAME: 1})
        assert resumed_key == "7-0-a1"
        assert EpisodeId.from_capture_key(resumed_key).rollout_id == "7-0"
        assert first_result == {"reward": 1.0}
        assert second_result == {"reward": 1.0}
        assert all("retry_transport_errors" not in call.kwargs for call in mock_server_client.post.await_args_list)
        assert mock_server_client.post.await_count == 2

    async def test_run_examples_preserves_explicit_rollout_id(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        source_row = {
            AGENT_REF_KEY_NAME: {"name": "my_agent"},
            TASK_INDEX_KEY_NAME: 7,
            ROLLOUT_INDEX_KEY_NAME: 0,
            ROLLOUT_ID_KEY_NAME: "caller-owned-capture-id",
            "responses_create_params": {"input": "solve"},
        }
        install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, {"reward": 1.0})))

        returned_row, result = await next(RolloutCollectionHelper().run_examples([source_row]))

        assert returned_row is source_row
        assert returned_row[ROLLOUT_ID_KEY_NAME] == "caller-owned-capture-id"
        assert maybe_rollout_id_from_run_body(returned_row) == "caller-owned-capture-id"
        assert result == {"reward": 1.0}

    @pytest.mark.parametrize("include_payloads", [False, True])
    async def test_run_examples_enrichment_matches_shared_projection(self, monkeypatch, include_payloads):
        from copy import deepcopy

        from nemo_gym.rollouts.rollout_collection import enrich_run_result

        source_row = {
            AGENT_REF_KEY_NAME: {"name": "my_agent"},
            TASK_INDEX_KEY_NAME: 7,
            ROLLOUT_INDEX_KEY_NAME: 0,
            ROLLOUT_ID_KEY_NAME: "capture",
            "task_id": "task",
            "responses_create_params": {"input": "solve"},
        }
        raw = {
            "response": {},
            "reward": 1.0,
            "ng_agent_observations": {
                "schema_version": "2.0",
                "source": "test",
                "records": [
                    {"kind": "agent_invocation", "invocation_id": "root"},
                    *[
                        {
                            "kind": "tool_call",
                            "invocation_id": "root",
                            "tool_call_id": "request",
                            "native_tool_call_id": "request",
                            "span_id": span,
                            "source_message_id": "message",
                            "status": status,
                            "timings": [
                                {
                                    "boundary": "lifecycle",
                                    "timing_source": "test.tool",
                                    "duration_ms": 2,
                                    "duration_source": "reported",
                                }
                            ],
                        }
                        for span, status in (("first", "failed"), ("retry", "completed"))
                    ],
                ],
            },
        }
        raw["ng_model_call_capture"] = {
            "calls": [
                {
                    "model_call_id": "failed",
                    "client_session_id": "root",
                    "client_assistant_message_id": "message",
                    "status_code": 503,
                    "response_raw": "unavailable",
                },
                {
                    "model_call_id": "requesting",
                    "client_session_id": "root",
                    "client_assistant_message_id": "message",
                    "status_code": 200,
                    "response": {
                        "output": [{"type": "function_call", "call_id": "request", "name": "bash", "arguments": "{}"}]
                    },
                },
            ]
        }
        install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, deepcopy(raw))))
        _, result = await next(
            RolloutCollectionHelper().run_examples(
                [source_row],
                enrich_results=True,
                include_model_call_payloads=include_payloads,
                trajectory_schema_version="2.0",
            )
        )
        expected = deepcopy(raw)
        await enrich_run_result(
            source_row,
            expected,
            capture_dirs=[],
            observability_enabled=False,
            trajectory_schema_version="2.0",
            include_payloads=include_payloads,
        )
        assert result["ng_trajectory"] == expected["ng_trajectory"]
        assert result["reward"] == 1.0
        assert [tool["model_call_id"] for tool in result["ng_trajectory"]["tool_calls"]] == [
            "requesting",
            "requesting",
        ]
        assert len({tool["span_id"] for tool in result["ng_trajectory"]["tool_calls"]}) == 2
        assert (result["ng_trajectory"]["model_calls"][1]["response"] is not None) == include_payloads

    async def test_run_examples_records_agent_http_failure_as_a_failure_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A 5xx from /run becomes a row-associated failure, not a reward-zero rollout."""
        row = failing_row()
        post = AsyncMock(return_value=FakeResponse(500))
        install_fake_server_client(monkeypatch, post)

        async def raise_for_status(_response):
            raise http_error(500, body=b'{"detail": "unhandled tool-call json"}')

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", raise_for_status)

        returned_row, result = await next(
            RolloutCollectionHelper().run_examples([row], route_failures_to_sidecar=True)
        )

        assert returned_row is row
        assert result[NG_FAILURE_CLASS_KEY] == AGENT_RUN_ERROR_FAILURE_CLASS
        assert result["_ng_failure_type"] == "ClientResponseError"
        assert result["_ng_failure_http_status"] == 500
        assert result["_ng_failure_response_body"] == '{"detail": "unhandled tool-call json"}'
        # No invented verifier output: no reward, no placeholder response, no token payload.
        assert "reward" not in result
        assert "response" not in result
        assert NG_TERMINAL_KEY not in result

    @pytest.mark.parametrize("status", [401, 429, 503, 504])
    async def test_run_examples_records_any_status_without_resending(
        self, monkeypatch: pytest.MonkeyPatch, status: int
    ) -> None:
        """No status is retried in place; the agent may already have run."""
        post = AsyncMock(return_value=FakeResponse(status))
        install_fake_server_client(monkeypatch, post)

        _, result = await next(RolloutCollectionHelper().run_examples([failing_row()], route_failures_to_sidecar=True))

        assert result["_ng_failure_http_status"] == status
        assert post.await_count == 1

    @pytest.mark.parametrize(
        ("error", "status", "expected_class"),
        [
            (
                ClientConnectorError(MagicMock(), OSError("connection refused")),
                None,
                AGENT_REQUEST_FAILED_FAILURE_CLASS,
            ),
            (ServerDisconnectedError(), None, AGENT_REQUEST_FAILED_FAILURE_CLASS),
            (http_error(503), 503, AGENT_REQUEST_FAILED_FAILURE_CLASS),
            (http_error(500), 500, AGENT_RUN_ERROR_FAILURE_CLASS),
            (http_error(400), 400, AGENT_RUN_ERROR_FAILURE_CLASS),
            (orjson.JSONDecodeError("unexpected end of data", "", 0), 200, AGENT_RUN_ERROR_FAILURE_CLASS),
        ],
        ids=["connection refused", "dropped mid-flight", "gateway 503", "agent 500", "agent 400", "unreadable body"],
    )
    async def test_run_examples_classifies_by_who_answered(
        self, monkeypatch: pytest.MonkeyPatch, error: BaseException, status: int | None, expected_class: str
    ) -> None:
        """A NeMo Gym agent answers 500 when its handler raises, so its own statuses mean it ran.

        A gateway status or no reply at all does not, and neither is ever resent from here.
        """
        post = AsyncMock(side_effect=error) if status is None else AsyncMock(return_value=FakeResponse(status))
        install_fake_server_client(monkeypatch, post)
        if status == 200:

            async def get_response_json(_response):
                raise error

            monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_response_json", get_response_json)

        _, result = await next(RolloutCollectionHelper().run_examples([failing_row()], route_failures_to_sidecar=True))

        assert result[NG_FAILURE_CLASS_KEY] == expected_class
        assert result["_ng_failure_type"] == type(error).__name__
        assert result["_ng_failure_http_status"] == status
        assert "reward" not in result
        assert post.await_count == 1

    async def test_run_examples_raises_for_direct_callers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Library callers (NeMo-RL) keep the exception contract they have today."""
        post = AsyncMock(return_value=FakeResponse(500))
        install_fake_server_client(monkeypatch, post)

        with pytest.raises(ClientResponseError):
            await next(RolloutCollectionHelper().run_examples([failing_row()]))

    @pytest.mark.parametrize("retry_requests", [True, False])
    @pytest.mark.parametrize("connection_refused", [False, True])
    async def test_run_examples_controls_transport_replay(
        self, monkeypatch: pytest.MonkeyPatch, retry_requests: bool, connection_refused: bool
    ) -> None:
        """Framework callers can prevent replaying a /run after uncertain delivery."""
        config = install_fake_server_client(monkeypatch, AsyncMock()).global_config_dict
        config.my_environment_server.environment_servers.legacy_agent.update({"host": "agent", "port": 1234})
        client = ServerClient(head_server_config=BaseServerConfig(host="head", port=11000), global_config_dict=config)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "setup_server_client_utils", lambda *_args, **_kwargs: client
        )
        transport = MagicMock(timeout=ClientTimeout())
        failure = (
            ClientConnectorError(MagicMock(), ConnectionRefusedError("not sent"))
            if connection_refused
            else ServerDisconnectedError()
        )
        transport.request = AsyncMock(side_effect=[failure, FakeResponse(200, {"reward": 1})])
        monkeypatch.setattr("nemo_gym.client.http_client.get_global_aiohttp_client", lambda: transport)
        monkeypatch.setattr(nemo_gym.client.http_client.asyncio, "sleep", AsyncMock())
        run = RolloutCollectionHelper().run_examples([failing_row()], retry_requests=retry_requests)
        if retry_requests or connection_refused:
            _, result = await next(run)
            assert result["reward"] == 1
        else:
            with pytest.raises(ServerDisconnectedError):
                await next(run)
        assert transport.request.await_count == (2 if retry_requests or connection_refused else 1)
        for call in transport.request.call_args_list:
            assert call.kwargs["url"] == "http://agent:1234/run"
            assert "_resend_after_disconnect" not in call.kwargs

    @pytest.mark.parametrize("retry_requests", [True, False])
    async def test_run_examples_resends_a_handshake_timeout_even_without_replay(
        self, monkeypatch: pytest.MonkeyPatch, retry_requests: bool
    ) -> None:
        """A /run whose connection timed out connecting was never sent, so the replay switch does not apply."""
        config = install_fake_server_client(monkeypatch, AsyncMock()).global_config_dict
        config.my_environment_server.environment_servers.legacy_agent.update({"host": "agent", "port": 1234})
        client = ServerClient(head_server_config=BaseServerConfig(host="head", port=11000), global_config_dict=config)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "setup_server_client_utils", lambda *_args, **_kwargs: client
        )
        transport = MagicMock(timeout=ClientTimeout())
        transport.request = AsyncMock(
            side_effect=[ConnectionTimeoutError("handshake timed out"), FakeResponse(200, {"reward": 1})]
        )
        monkeypatch.setattr("nemo_gym.client.http_client.get_global_aiohttp_client", lambda: transport)
        monkeypatch.setattr(nemo_gym.client.http_client.asyncio, "sleep", AsyncMock())

        _, result = await next(RolloutCollectionHelper().run_examples([failing_row()], retry_requests=retry_requests))

        assert result["reward"] == 1
        assert transport.request.await_count == 2

    @pytest.mark.parametrize("route_failures_to_sidecar", [False, True])
    @pytest.mark.parametrize("retry_requests", [True, False])
    async def test_run_reply_cut_off_mid_body_is_one_failed_attempt(
        self, monkeypatch: pytest.MonkeyPatch, retry_requests: bool, route_failures_to_sidecar: bool
    ) -> None:
        """Each /run sent starts an episode, so a cut-off reply is not resent; collection's failure handling owns it.

        It ends the run, or with ``route_failures_to_sidecar`` it is a failure row that resume retries within
        ``NEMO_GYM_MAX_ROLLOUT_ATTEMPTS``. The server answered 200, so the rollout ran.
        """
        config = install_fake_server_client(monkeypatch, AsyncMock()).global_config_dict
        config.my_environment_server.environment_servers.legacy_agent.update({"host": "agent", "port": 1234})
        client = ServerClient(head_server_config=BaseServerConfig(host="head", port=11000), global_config_dict=config)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "setup_server_client_utils", lambda *_args, **_kwargs: client
        )
        # The real read: collection's own read of the reply is the step under test.
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", nemo_gym.client.http_client.get_response_json
        )
        replies = []
        for _ in range(3):
            cut_off = FakeResponse(200, {"reward": 0})
            cut_off.read = AsyncMock(side_effect=ClientPayloadError("Response payload is not completed"))
            replies.append(cut_off)
        transport = MagicMock(request=AsyncMock(side_effect=_guarded_replies(replies)))
        monkeypatch.setattr(nemo_gym.client.http_client, "get_global_aiohttp_client", lambda: transport)
        monkeypatch.setattr(nemo_gym.client.http_client.asyncio, "sleep", AsyncMock())
        run = RolloutCollectionHelper().run_examples(
            [failing_row()], retry_requests=retry_requests, route_failures_to_sidecar=route_failures_to_sidecar
        )
        if route_failures_to_sidecar:
            _, result = await next(run)
            assert result[NG_FAILURE_CLASS_KEY] == AGENT_RUN_ERROR_FAILURE_CLASS
            assert result["_ng_failure_type"] == "ClientPayloadError"
            assert result["_ng_failure_http_status"] == 200
            assert NG_TERMINAL_KEY not in result
            assert replies[0].released
        else:
            with pytest.raises(ClientPayloadError):
                await next(run)
        assert transport.request.await_count == 1

    @pytest.mark.parametrize(
        ("reply", "reward", "failure_body"),
        [
            pytest.param(
                b"HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: 39\r\n\r\n"
                b'{"detail": "verifier failed: KeyError"}',
                None,
                '{"detail": "verifier failed: KeyError"}',
                id="complete-500",
            ),
            pytest.param(
                b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\n\r\n{"reward": 1.0}',
                1.0,
                None,
                id="complete-200",
            ),
        ],
    )
    async def test_a_complete_run_reply_over_http_reaches_collection_unchanged(
        self, monkeypatch: pytest.MonkeyPatch, reply: bytes, reward: float | None, failure_body: str | None
    ) -> None:
        """A complete error reply keeps its body in the failure row; a complete success reply keeps its result."""
        requests = []

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await reader.readuntil(b"\r\n\r\n")
            requests.append(1)
            if len(requests) > 1:
                writer.write(b"HTTP/1.1 599 Unexpected Extra Request\r\nContent-Length: 0\r\n\r\n")
            else:
                writer.write(reply)
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        config = install_fake_server_client(monkeypatch, AsyncMock()).global_config_dict
        config.my_environment_server.environment_servers.legacy_agent.update(
            {"host": "127.0.0.1", "port": server.sockets[0].getsockname()[1]}
        )
        client = ServerClient(head_server_config=BaseServerConfig(host="head", port=11000), global_config_dict=config)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "setup_server_client_utils", lambda *_args, **_kwargs: client
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", nemo_gym.client.http_client.get_response_json
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "raise_for_status", nemo_gym.client.http_client.raise_for_status
        )
        async with server, ClientSession() as session:
            monkeypatch.setattr(nemo_gym.client.http_client, "get_global_aiohttp_client", lambda: session)
            run = RolloutCollectionHelper().run_examples([failing_row()], route_failures_to_sidecar=True)
            _, result = await next(run)
        if failure_body is None:
            assert result["reward"] == reward and NG_FAILURE_CLASS_KEY not in result
        else:
            assert result[NG_FAILURE_CLASS_KEY] == AGENT_RUN_ERROR_FAILURE_CLASS
            assert result["_ng_failure_http_status"] == 500
            assert result["_ng_failure_response_body"] == failure_body
        assert len(requests) == 1

    @pytest.mark.parametrize("error", [RuntimeError("dispatcher bug"), asyncio.CancelledError()])
    async def test_run_examples_propagates_non_request_failures(
        self, monkeypatch: pytest.MonkeyPatch, error: BaseException
    ) -> None:
        """Routing covers request failures only; a bug or a cancellation still ends the run."""
        post = AsyncMock(side_effect=error)
        install_fake_server_client(monkeypatch, post)

        with pytest.raises(type(error)):
            await next(RolloutCollectionHelper().run_examples([failing_row()], route_failures_to_sidecar=True))

    async def test_run_examples_rejects_non_positive_resident_task_bound(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = [
            {
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
        ]

        install_fake_server_client(monkeypatch, AsyncMock())

        with pytest.raises(ValueError, match="max_resident_tasks must be >= 1"):
            RolloutCollectionHelper().run_examples(rows, max_resident_tasks=0)

    async def test_run_examples_bounds_resident_rollout_tasks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        num_rows = 32
        max_resident_tasks = 4
        started = 0
        peak_started = 0
        release = asyncio.Event()
        resident_window_started = asyncio.Event()

        rows = [
            {
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                TASK_INDEX_KEY_NAME: i,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for i in range(num_rows)
        ]

        async def post(*args, **kwargs):
            nonlocal started, peak_started
            started += 1
            peak_started = max(peak_started, started)
            if started == max_resident_tasks:
                resident_window_started.set()
            await release.wait()
            started -= 1
            return FakeResponse(200)

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_response_json",
            AsyncMock(return_value={"reward": 1}),
        )

        futures = RolloutCollectionHelper().run_examples(
            rows,
            max_resident_tasks=max_resident_tasks,
        )

        first = asyncio.create_task(next(futures))

        await asyncio.wait_for(resident_window_started.wait(), timeout=1)
        assert peak_started == max_resident_tasks
        assert started == max_resident_tasks

        release.set()
        await first

        for future in futures:
            await future

        assert started == 0

    async def test_bounded_admission_is_independent_of_request_concurrency(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = [
            {
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                TASK_INDEX_KEY_NAME: i,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for i in range(16)
        ]
        release = asyncio.Event()
        request_started = asyncio.Event()
        active_requests = 0
        peak_active_requests = 0

        async def post(*args, **kwargs):
            nonlocal active_requests, peak_active_requests
            active_requests += 1
            peak_active_requests = max(peak_active_requests, active_requests)
            request_started.set()
            await release.wait()
            active_requests -= 1
            return FakeResponse(200)

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_response_json",
            AsyncMock(return_value={"reward": 1}),
        )

        completions = RolloutCollectionHelper()._run_examples_with_metadata(
            rows,
            semaphore=asyncio.Semaphore(1),
            max_resident_tasks=4,
        )

        first = asyncio.create_task(next(completions))

        await asyncio.wait_for(request_started.wait(), timeout=1)
        assert completions._resident_task_count == 4
        assert active_requests == 1
        assert peak_active_requests == 1

        release.set()
        await first

        for future in completions:
            await future

        assert peak_active_requests == 1

    async def test_bounded_admission_preserves_simultaneous_completions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        num_rows = 24
        rows = [
            {
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                TASK_INDEX_KEY_NAME: i,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for i in range(num_rows)
        ]
        release = asyncio.Event()
        resident_window_started = asyncio.Event()
        started = 0
        seen: list[int] = []

        async def post(*args, **kwargs):
            nonlocal started
            row = kwargs["json"]
            started += 1
            if started == 8:
                resident_window_started.set()
            await release.wait()
            seen.append(row[TASK_INDEX_KEY_NAME])
            return FakeResponse(200)

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_response_json",
            AsyncMock(return_value={"reward": 1}),
        )

        completions = RolloutCollectionHelper()._run_examples_with_metadata(
            rows,
            max_resident_tasks=8,
        )

        first = asyncio.create_task(next(completions))

        await asyncio.wait_for(resident_window_started.wait(), timeout=1)
        assert completions._resident_task_count == 8

        release.set()

        completed = [(await first).row[TASK_INDEX_KEY_NAME]]
        for future in completions:
            completed.append((await future).row[TASK_INDEX_KEY_NAME])

        assert len(completed) == num_rows
        assert len(set(completed)) == num_rows
        assert sorted(completed) == list(range(num_rows))
        assert sorted(seen) == list(range(num_rows))
        assert completions._resident_task_count == 0

    async def test_default_dispatch_starts_rollouts_in_input_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Repeats in the round-by-round order that interleave_repeats prepares.
        rows = [
            {
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: rollout_index,
            }
            for rollout_index in range(3)
            for task_index in range(3)
        ]
        started: list[tuple[int, int]] = []

        async def post(*args, **kwargs):
            row = kwargs["json"]
            started.append((row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]))
            return FakeResponse(200, {"response": {}, "reward": 1})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        for future in RolloutCollectionHelper()._run_examples_with_metadata(rows, semaphore=asyncio.Semaphore(1)):
            await future

        assert started == [(row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) for row in rows]

    @pytest.mark.parametrize("entry_point", ["run_examples", "_run_examples_with_metadata"])
    @pytest.mark.parametrize("max_resident_tasks", [None, 2])
    async def test_dispatch_releases_a_taken_result_while_rollouts_are_pending(
        self, monkeypatch: pytest.MonkeyPatch, entry_point: str, max_resident_tasks: int | None
    ) -> None:
        # NeMo RL calls run_examples, and gym eval run consumes _run_examples_with_metadata.
        # With retain_results_in_memory=false, a result the consumer has taken and dropped must be freed.
        # Nothing in the dispatcher may keep it alive until the last rollout finishes.
        class Result(dict):
            """A /run result that supports weak references."""

        rows = [
            {
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                TASK_INDEX_KEY_NAME: i,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for i in range(8)
        ]
        release = asyncio.Event()

        async def post(*args, **kwargs):
            # The first row finishes at once and every later row waits, so the run is still in progress.
            if kwargs["json"][TASK_INDEX_KEY_NAME] != 0:
                await release.wait()
            return FakeResponse(200)

        async def get_response_json(response: FakeResponse) -> Result:
            return Result(reward=1)

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_response_json", get_response_json)

        futures = getattr(RolloutCollectionHelper(), entry_point)(rows, max_resident_tasks=max_resident_tasks)
        completed = await next(futures)
        first_row, first_result = completed if entry_point == "run_examples" else (completed.row, completed.result)
        assert first_row[TASK_INDEX_KEY_NAME] == 0
        first_result_ref = weakref.ref(first_result)
        del completed, first_row, first_result
        gc.collect()

        assert not release.is_set()
        assert first_result_ref() is None

        release.set()
        for future in futures:
            await future

    async def test_bounded_failure_propagates_with_concurrent_consumers(self) -> None:
        fail = asyncio.Event()
        block = asyncio.Event()

        async def failing_rollout():
            await fail.wait()
            raise RuntimeError("rollout failed")

        async def blocked_rollout():
            await block.wait()

        completions = nemo_gym.rollouts.rollout_collection._BoundedCompletionIterator(
            iter([failing_rollout(), blocked_rollout()]),
            max_resident_tasks=2,
            total=2,
        )
        first = asyncio.create_task(next(completions))
        await asyncio.sleep(0)
        second = asyncio.create_task(next(completions))
        await asyncio.sleep(0)

        fail.set()
        with pytest.raises(RuntimeError, match="rollout failed"):
            await asyncio.wait_for(first, timeout=1)

        assert not second.done()
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        await asyncio.wait_for(completions.aclose(), timeout=1)

    async def test_bounded_aclose_with_concurrent_consumer_blocked_does_not_deadlock(self) -> None:
        fail = asyncio.Event()

        async def failing_rollout():
            await fail.wait()
            raise RuntimeError("rollout failed")

        async def blocked_rollout():
            await asyncio.Event().wait()

        completions = nemo_gym.rollouts.rollout_collection._BoundedCompletionIterator(
            iter([failing_rollout(), blocked_rollout()]),
            max_resident_tasks=2,
            total=2,
        )
        first = asyncio.create_task(next(completions))
        await asyncio.sleep(0)
        second = asyncio.create_task(next(completions))
        await asyncio.sleep(0)

        fail.set()
        with pytest.raises(RuntimeError, match="rollout failed"):
            await asyncio.wait_for(first, timeout=1)

        await asyncio.wait_for(completions.aclose(), timeout=1)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(second, timeout=1)

    async def test_bounded_admission_aclose_cancels_only_resident_tasks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        num_rows = 32
        max_resident_tasks = 4
        rows = [
            {
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                TASK_INDEX_KEY_NAME: i,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for i in range(num_rows)
        ]
        started: set[int] = set()
        cancelled: set[int] = set()
        blocker = asyncio.Event()
        resident_window_started = asyncio.Event()

        async def post(*args, **kwargs):
            row = kwargs["json"]
            task_index = row[TASK_INDEX_KEY_NAME]
            started.add(task_index)
            if len(started) == max_resident_tasks:
                resident_window_started.set()
            try:
                await blocker.wait()
            except asyncio.CancelledError:
                cancelled.add(task_index)
                raise
            return FakeResponse(200)

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        completions = RolloutCollectionHelper()._run_examples_with_metadata(
            rows,
            max_resident_tasks=max_resident_tasks,
        )

        first = asyncio.create_task(next(completions))

        await asyncio.wait_for(resident_window_started.wait(), timeout=1)
        assert len(started) == max_resident_tasks
        assert completions._resident_task_count == max_resident_tasks

        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        await asyncio.wait_for(completions.aclose(), timeout=1)

        assert len(started) == max_resident_tasks
        assert cancelled == started
        assert completions._resident_task_count == 0

    async def test_run_examples_bounded_admission_processes_each_row_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = [
            {
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                TASK_INDEX_KEY_NAME: i,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for i in range(17)
        ]
        seen: list[int] = []

        async def post(*args, **kwargs):
            row = kwargs["json"]
            seen.append(row[TASK_INDEX_KEY_NAME])
            await asyncio.sleep(0)
            return FakeResponse(200)

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_response_json",
            AsyncMock(return_value={"reward": 1}),
        )

        completed = []
        for future in RolloutCollectionHelper().run_examples(
            rows,
            max_resident_tasks=3,
        ):
            row, _ = await future
            completed.append(row[TASK_INDEX_KEY_NAME])

        assert sorted(seen) == list(range(17))
        assert sorted(completed) == list(range(17))

    async def test_failure_row_survives_serialization(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The record has to cross the jsonl, pickle and Ray boundaries as plain data."""
        post = AsyncMock(return_value=FakeResponse(500))
        install_fake_server_client(monkeypatch, post)

        _, result = await next(RolloutCollectionHelper().run_examples([failing_row()], route_failures_to_sidecar=True))

        assert pickle.loads(pickle.dumps(result)) == result
        assert orjson.loads(orjson.dumps(result)) == result

    @pytest.mark.parametrize("require_complete", [False, True])
    async def test_run_from_config_routes_agent_failure_to_sidecar_and_out_of_metrics(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        empty_global_config: MagicMock,
        require_complete: bool,
    ) -> None:
        """End to end: one 500 and one success, through the real dispatch and aggregation path."""
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "\n".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                for i in range(2)
            )
            + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        aggregated: dict[str, list[dict]] = {}

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            if url_path == "/run":
                if json["x"] == 0:
                    raise http_error(500, "unhandled tool-call json")
                return FakeResponse(200, {"reward": 1.0, "response": {"usage": {"total_tokens": 3}}})
            assert url_path == "/aggregate_metrics"
            aggregated["verify_responses"] = [dict(r) for r in json.verify_responses]
            return FakeResponse(200, compute_aggregate_metrics(aggregated["verify_responses"]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            route_failures_to_sidecar=True,
            disable_health_check=True,
            require_complete=require_complete,
        )
        outcomes: list[dict] = []
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_metrics_exporter_active", lambda: True)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "record_rollout_completed",
            lambda outcome, **kw: outcomes.append({"outcome": outcome, **kw}),
        )
        with (
            pytest.raises(RuntimeError, match="EVAL FAILED: 1/2 samples completed")
            if require_complete
            else nullcontext()
        ):
            results = await RolloutCollectionHelper().run_from_config(config)
            assert len(results) == 2

        persisted = [orjson.loads(line) for line in output_jsonl_fpath.read_bytes().splitlines()]
        assert [r[TASK_INDEX_KEY_NAME] for r in persisted] == [1]
        assert [r["reward"] for r in persisted] == [1.0]

        failures = [orjson.loads(line) for line in _failures_path_for(output_jsonl_fpath).read_bytes().splitlines()]
        assert len(failures) == 1
        assert failures[0][NG_FAILURE_CLASS_KEY] == AGENT_RUN_ERROR_FAILURE_CLASS
        assert failures[0][TASK_INDEX_KEY_NAME] == 0
        assert failures[0][ROLLOUT_INDEX_KEY_NAME] == 0
        assert failures[0][AGENT_REF_KEY_NAME] == {"name": "my_agent"}
        assert "reward" not in failures[0]
        assert sorted(outcomes, key=lambda o: o["outcome"]) == [
            {
                "outcome": "failed",
                "dispatch_name": "my_agent",
                "failure_class": AGENT_RUN_ERROR_FAILURE_CLASS,
                "failure_kind": None,
                "failure_type": failures[0]["_ng_failure_type"],
            },
            {
                "outcome": "scored",
                "dispatch_name": "my_agent",
                "failure_class": None,
                "failure_kind": None,
                "failure_type": None,
            },
        ]
        assert failures[0]["_ng_failure_type"]

        metrics_fpath = output_jsonl_fpath.with_stem(output_jsonl_fpath.stem + "_aggregate_metrics").with_suffix(
            ".json"
        )
        if require_complete:
            # An incomplete strict run publishes no score: nothing was aggregated or written, only the rows stay.
            assert "verify_responses" not in aggregated
            assert not metrics_fpath.exists()
            assert "Not computing aggregate metrics: the run is incomplete" in capsys.readouterr().out
            return
        # The failed rollout reaches neither the aggregator's input nor its denominator.
        assert [r[TASK_INDEX_KEY_NAME] for r in aggregated["verify_responses"]] == [1]
        agent_metrics = orjson.loads(metrics_fpath.read_bytes())[0]["key_metrics"]
        assert agent_metrics["mean/reward"] == 1.0

        # The run says the setting is on, names each dropped rollout once, and closes with the count.
        printed = capsys.readouterr().out
        assert "route_failures_to_sidecar is on" in printed
        assert printed.count("rollout dropped from the score") == 1
        assert "Rollouts missing from the score: 1 of 2 materialized" in printed
        assert "Metrics cover: 1 of 2 rollouts" in printed
        assert str(_failures_path_for(output_jsonl_fpath)) in printed

    async def test_a_strict_run_withholds_its_aggregate_until_a_resume_completes_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """Incomplete: no aggregate file and no exported score, rows kept. Resumed to complete: the aggregate appears."""
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "\n".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                for i in range(2)
            )
            + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        metrics_fpath = output_jsonl_fpath.with_stem("output_aggregate_metrics").with_suffix(".json")
        exported: list[dict] = []
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "export_metrics", exported.append)
        first_run = {"failing": True}

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            if url_path == "/run":
                if json["x"] == 0 and first_run["failing"]:
                    raise http_error(500, "unhandled tool-call json")
                return FakeResponse(200, {"reward": 1.0, "response": {"usage": {"total_tokens": 3}}})
            assert url_path == "/aggregate_metrics"
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        def config(**extra: object) -> RolloutCollectionConfig:
            return RolloutCollectionConfig(
                input_jsonl_fpath=str(input_jsonl_fpath),
                output_jsonl_fpath=str(output_jsonl_fpath),
                route_failures_to_sidecar=True,
                disable_health_check=True,
                require_complete=True,
                **extra,
            )

        # A stale aggregate from an earlier segment describes other rows: the rejected run removes it with the score.
        metrics_fpath.write_text("[]")
        with pytest.raises(RuntimeError, match="EVAL FAILED: 1/2 samples completed"):
            await RolloutCollectionHelper().run_from_config(config())

        assert not metrics_fpath.exists()
        assert not any("mean/reward" in str(metrics) for metrics in exported)
        assert [orjson.loads(line)[TASK_INDEX_KEY_NAME] for line in output_jsonl_fpath.read_bytes().splitlines()] == [
            1
        ]
        assert len(_failures_path_for(output_jsonl_fpath).read_bytes().splitlines()) == 1

        # The recovery that completes the run publishes the score as a complete run always has.
        first_run["failing"] = False
        await RolloutCollectionHelper().run_from_config(config(resume_from_cache=True))

        agent_metrics = orjson.loads(metrics_fpath.read_bytes())[0]["key_metrics"]
        assert agent_metrics["mean/reward"] == 1.0
        assert any("mean/reward" in str(metrics) for metrics in exported)
        persisted = [orjson.loads(line) for line in output_jsonl_fpath.read_bytes().splitlines()]
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in persisted) == [0, 1]

    async def test_allow_incomplete_aggregate_waits_until_nothing_is_left_to_retry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "\n".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                for i in range(2)
            )
            + "\n"
        )

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            if json["x"] == 0:
                raise http_error(500, "unhandled tool-call json")
            return FakeResponse(200, {"reward": 1.0, "response": {"usage": {"total_tokens": 3}}})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        # The failed rollout can still be retried, so the run is not yet at the point where its score is accepted.
        with pytest.raises(RuntimeError, match="EVAL FAILED: 1/2 samples completed"):
            await RolloutCollectionHelper().run_from_config(
                RolloutCollectionConfig(
                    input_jsonl_fpath=str(input_jsonl_fpath),
                    output_jsonl_fpath=str(tmp_path / "output.jsonl"),
                    route_failures_to_sidecar=True,
                    disable_health_check=True,
                    require_complete=True,
                    allow_incomplete_aggregate=True,
                )
            )
        assert not (tmp_path / "output_aggregate_metrics.json").exists()

    @pytest.mark.parametrize(
        ("allow", "aggregation"),
        [(True, "answers"), (False, "answers"), (True, "fails"), (True, "stalls"), (True, "nothing-scored")],
        ids=["allowed", "not-allowed", "aggregation-fails", "aggregation-stalls", "nothing-scored"],
    )
    async def test_allow_incomplete_aggregate_writes_the_settled_score_of_a_run_with_nothing_left_to_retry(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        empty_global_config: MagicMock,
        allow: bool,
        aggregation: str,
    ) -> None:
        output_jsonl_fpath = tmp_path / "output.jsonl"
        rows = [
            {
                "responses_create_params": {"input": []},
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for task_index in range(3)
        ]
        (tmp_path / "output_materialized_inputs.jsonl").write_bytes(b"\n".join(orjson.dumps(r) for r in rows) + b"\n")
        # Two rollouts are scored (or none), and the rest are out of attempts: nothing is left to retry.
        scored = 0 if aggregation == "nothing-scored" else 2
        output_jsonl_fpath.write_bytes(b"".join(orjson.dumps({**r, "reward": 1.0}) + b"\n" for r in rows[:scored]))
        _failures_path_for(output_jsonl_fpath).write_bytes(
            b"".join(
                orjson.dumps({**r, NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS, NG_TERMINAL_KEY: True}) + b"\n"
                for r in rows[scored:]
            )
        )
        metrics_fpath = tmp_path / "output_aggregate_metrics.json"
        # An earlier segment's aggregate describes other rows, so it never survives as this run's.
        metrics_fpath.write_text("[]")

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            assert url_path == "/aggregate_metrics"
            if aggregation == "stalls":
                await asyncio.Event().wait()
            if aggregation == "fails":
                return FakeResponse(500, {"detail": "boom"})
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        # The optional aggregate of an incomplete run is bounded, so a server that never answers cannot hold it.
        monkeypatch.setattr("nemo_gym.rollouts.rollout_collection.AGENT_COMPLETE_AGGREGATION_TIMEOUT_S", 0.01)
        exported: dict = {}
        monkeypatch.setattr(
            "nemo_gym.rollouts.rollout_collection.export_metrics", lambda metrics, **kw: exported.update(metrics)
        )

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                return []

        with pytest.raises(
            RuntimeError, match=f"EVAL FAILED: {scored}/3 samples completed. .*No tasks are eligible for retry"
        ):
            await Helper().run_from_config(
                RolloutCollectionConfig(
                    input_jsonl_fpath=str(tmp_path / "input.jsonl"),
                    output_jsonl_fpath=str(output_jsonl_fpath),
                    resume_from_cache=True,
                    allow_unsafe_resume=True,
                    disable_health_check=True,
                    require_complete=True,
                    allow_incomplete_aggregate=allow,
                )
            )

        # The run stays rejected as incomplete either way, also when its optional aggregation fails or stalls. Only
        # the opt-in publishes the score of the settled rollouts, and only when there are any.
        assert metrics_fpath.exists() == (allow and scored > 0)
        assert ("allow_incomplete_aggregate is set" in capsys.readouterr().out) == allow
        if allow and aggregation == "answers":
            assert orjson.loads(metrics_fpath.read_bytes())[0]["key_metrics"]["mean/reward"] == 1.0
        if aggregation in ("fails", "stalls"):
            assert "aggregation_error" in orjson.loads(metrics_fpath.read_bytes())[0]
        # No exporter receives the incomplete aggregate as the run's score, live or after the run.
        assert not any(key.endswith("mean/reward") for key in exported)
        (tmp_path / "output_resolved_config.yaml").write_text("require_complete: true\n")  # as the CLI saves it
        assert f"{scored}/3 rollouts settled" in nemo_gym.rollouts.rollout_store.incomplete_run_export_error(
            output_jsonl_fpath
        )
        # The coverage file beside the score is what marks the run as incomplete.
        coverage = orjson.loads((tmp_path / "output_coverage.json").read_bytes())
        assert (coverage["complete"], coverage["successful"], coverage["expected"]) == (False, scored, 3)

    async def test_a_complete_strict_run_writes_its_aggregate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": 0}) + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            if url_path == "/run":
                return FakeResponse(200, {"reward": 1.0, "response": {"usage": {"total_tokens": 3}}})
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        await RolloutCollectionHelper().run_from_config(
            RolloutCollectionConfig(
                input_jsonl_fpath=str(input_jsonl_fpath),
                output_jsonl_fpath=str(output_jsonl_fpath),
                disable_health_check=True,
                require_complete=True,
            )
        )

        metrics_fpath = output_jsonl_fpath.with_stem("output_aggregate_metrics").with_suffix(".json")
        assert orjson.loads(metrics_fpath.read_bytes())[0]["key_metrics"]["mean/reward"] == 1.0

    @pytest.mark.parametrize("count_as_zero", [False, True])
    async def test_agent_sandbox_oom_policy_controls_denominator_and_terminal_resume(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, count_as_zero: bool
    ) -> None:
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "\n".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                for i in range(2)
            )
            + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        aggregated: dict[str, list[dict]] = {}
        failure = NgFailureEvent(
            boundary=FailureBoundary.SANDBOX,
            failure_kind=PROVIDER_OOM_KILLED,
            failure_reason="OpenSandbox terminal lifecycle OOMKilled",
            operation="pty",
            details=SandboxFailureDetails(provider="opensandbox", sandbox_id="agent-sandbox"),
        )
        report = failure_report_for(failure).model_dump(mode="json")
        report["failure_id"] = None if count_as_zero else failure.event_id
        observation = SandboxObservation(
            role="agent",
            stage="agent",
            outcome="oom",
            failure_id=failure.event_id,
        )

        dispatched = []

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            if url_path == "/run":
                dispatched.append(json["x"])
                if json["x"] == 0:
                    return FakeResponse(
                        200,
                        {
                            "reward": 0.0,
                            "mask_sample": not count_as_zero,
                            "evaluation_completed": False,
                            "sandbox_handle": "agent-sandbox",
                            "failure_outcome_action": "count_as_zero" if count_as_zero else "fail",
                            "failure_report": report,
                            "failure_kind": PROVIDER_OOM_KILLED,
                            "failure_reason": "OpenSandbox confirmed OOMKilled after agent dispatch",
                            "response": {
                                "output": [],
                                "metadata": {NG_AGENT_SANDBOX_OBSERVATION_KEY: observation.model_dump_json()},
                            },
                            **(
                                FailureReportRow.fields(FailureReport.model_validate(report))
                                if count_as_zero
                                else {
                                    **FailureReportRow.fields(FailureReport.model_validate(report)),
                                    "_ng_failure_class": PROVIDER_OOM_KILLED,
                                    "_ng_failure_terminal": True,
                                    "_ng_failure_counts_as_zero": False,
                                }
                            ),
                            "ng_agent_observations": {
                                "source": "opencode",
                                "records": [observation.model_dump(mode="json")],
                            },
                        },
                    )
                return FakeResponse(200, {"reward": 1.0, "response": {"output": []}})
            assert url_path == "/aggregate_metrics"
            aggregated["verify_responses"] = [dict(row) for row in json.verify_responses]
            return FakeResponse(200, compute_aggregate_metrics(aggregated["verify_responses"]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            route_failures_to_sidecar=True,
            disable_health_check=True,
            require_complete=count_as_zero,
        )
        await RolloutCollectionHelper().run_from_config(config)

        persisted = [orjson.loads(line) for line in output_jsonl_fpath.read_bytes().splitlines()]
        assert sorted(dispatched) == [0, 1]
        failures = [orjson.loads(line) for line in _failures_path_for(output_jsonl_fpath).read_bytes().splitlines()]
        if count_as_zero:
            assert len(persisted) == 2 and not failures
            assert sorted(row["reward"] for row in persisted) == [0.0, 1.0]
            oom_row = next(row for row in persisted if row["reward"] == 0.0)
            assert oom_row["mask_sample"] is False
            assert oom_row["failure_report"]["failure_id"] is None
            assert len(aggregated["verify_responses"]) == 2
        else:
            assert len(persisted) == 1 and persisted[0]["reward"] == 1.0
            assert len(failures) == 1
            oom_row = failures[0]
            assert oom_row["_ng_failure_class"] == PROVIDER_OOM_KILLED
            assert oom_row["_ng_failure_terminal"] is True
            assert oom_row["_ng_failure_counts_as_zero"] is False
            selected_report = FailureReportRow.report(oom_row)
            assert selected_report.failure_id == failure.event_id
            assert selected_report.events[failure.event_id] == failure.event
            assert "reward" not in oom_row
            assert len(aggregated["verify_responses"]) == 1
        assert oom_row["failure_kind"] == PROVIDER_OOM_KILLED
        assert oom_row["failure_outcome_action"] == ("count_as_zero" if count_as_zero else "fail")
        assert oom_row["ng_agent_observations"]["records"][0]["failure_id"] == failure.event_id
        metrics_fpath = output_jsonl_fpath.with_stem(output_jsonl_fpath.stem + "_aggregate_metrics").with_suffix(
            ".json"
        )
        assert orjson.loads(metrics_fpath.read_bytes())[0]["key_metrics"]["mean/reward"] == (
            0.5 if count_as_zero else 1.0
        )

        # Read the actual persisted rows as the recovery/health gate does. A policy zero remains measured and
        # settled despite evaluation_completed=False; a policy FAIL remains terminal and outside the score.
        from nemo_gym.eval.recovery.gate import metric_coverage
        from nemo_gym.eval.recovery.planner import decide_from_collected
        from nemo_gym.eval.recovery.trials import trial_faults
        from tests.helpers.recovery_health import _run

        collected = _run(2).model_copy(update={"results": persisted, "failures": failures})
        decision = decide_from_collected(collected, max_infra_retries=1, max_walltime_s=None, live_job=False)
        assert decision.counts == ({"scored": 2} if count_as_zero else {"terminal": 1, "scored": 1})
        assert metric_coverage(decision, collected)["trials"] == (2 if count_as_zero else 1)
        assert trial_faults(decision, collected) == (Counter({PROVIDER_OOM_KILLED: 1}) if count_as_zero else {})

        # A handled FAIL is terminal, not a failed attempt to resample on resume.
        dispatched.clear()
        await RolloutCollectionHelper().run_from_config(config.model_copy(update={"resume_from_cache": True}))
        assert dispatched == []

    async def test_run_from_config_resume_retries_an_agent_failure_row(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """A failure row is one attempt, so resume re-dispatches it with a fresh attempt index."""
        output_jsonl_fpath = tmp_path / "output.jsonl"
        output_jsonl_fpath.write_bytes(b"")
        materialized_fpath = tmp_path / "output_materialized_inputs.jsonl"
        materialized_fpath.write_bytes(
            orjson.dumps(
                {
                    "responses_create_params": {"input": []},
                    AGENT_REF_KEY_NAME: {"name": "my_agent"},
                    TASK_INDEX_KEY_NAME: 0,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                }
            )
            + b"\n"
        )
        _failures_path_for(output_jsonl_fpath).write_bytes(
            orjson.dumps(
                {
                    TASK_INDEX_KEY_NAME: 0,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    AGENT_REF_KEY_NAME: {"name": "my_agent"},
                    NG_FAILURE_CLASS_KEY: AGENT_REQUEST_FAILED_FAILURE_CLASS,
                }
            )
            + b"\n"
        )

        dispatched: list[dict] = []

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            if url_path == "/run":
                dispatched.append(json)
                return FakeResponse(200, {"reward": 0.0, "response": {}})
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(output_jsonl_fpath),
            resume_from_cache=True,
            allow_unsafe_resume=True,
            disable_health_check=True,
            require_complete=True,
        )
        await RolloutCollectionHelper().run_from_config(config)

        assert len(dispatched) == 1
        assert dispatched[0][ATTEMPT_INDEX_KEY_NAME] == 1
        persisted = [orjson.loads(line) for line in output_jsonl_fpath.read_bytes().splitlines()]
        assert [r["reward"] for r in persisted] == [0.0]

    async def test_run_from_config_resume_drops_a_truncated_final_line(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """A hard kill mid-write leaves half a line; resume drops it and re-runs that rollout."""
        output_jsonl_fpath = tmp_path / "output.jsonl"
        materialized_fpath = tmp_path / "output_materialized_inputs.jsonl"
        materialized_fpath.write_bytes(
            b"".join(
                orjson.dumps(
                    {
                        "responses_create_params": {"input": []},
                        AGENT_REF_KEY_NAME: {"name": "my_agent"},
                        TASK_INDEX_KEY_NAME: task_index,
                        ROLLOUT_INDEX_KEY_NAME: 0,
                    }
                )
                + b"\n"
                for task_index in (0, 1)
            )
        )
        done = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, AGENT_REF_KEY_NAME: {"name": "my_agent"}}
        output_jsonl_fpath.write_bytes(orjson.dumps({**done, "reward": 1.0}) + b"\n" + b'{"_ng_task_index": 1, "rew')

        dispatched: list[dict] = []

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            if url_path == "/run":
                dispatched.append(json)
                return FakeResponse(200, {"reward": 0.0, "response": {}})
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(output_jsonl_fpath),
            resume_from_cache=True,
            allow_unsafe_resume=True,
            disable_health_check=True,
            require_complete=True,
        )
        await RolloutCollectionHelper().run_from_config(config)

        assert [row[TASK_INDEX_KEY_NAME] for row in dispatched] == [1]
        persisted = [orjson.loads(line) for line in output_jsonl_fpath.read_bytes().splitlines()]
        assert sorted((r[TASK_INDEX_KEY_NAME], r["reward"]) for r in persisted) == [(0, 1.0), (1, 0.0)]

    @pytest.mark.parametrize(
        ("content", "expected"),
        [
            (b'{"a": 1}\n{"b": 2', b'{"a": 1}\n'),
            (b'{"a": 1}\n{"b": 2}', b'{"a": 1}\n{"b": 2}\n'),
            (b'{"a": 1}\n', b'{"a": 1}\n'),
            (b'{"a"', b""),
            (b"", b""),
        ],
    )
    def test_drop_truncated_tail(self, tmp_path: Path, content: bytes, expected: bytes) -> None:
        fpath = tmp_path / "rollouts.jsonl"
        fpath.write_bytes(content)
        _drop_truncated_tail(fpath)
        assert fpath.read_bytes() == expected

    def test_failure_rows_counted_as_zero_selects_the_last_attempt_of_each_rollout(self, tmp_path: Path) -> None:
        """The last attempt stands, so it is chosen before the wanted classes are picked out."""
        failures_fpath = tmp_path / "output_failures.jsonl"

        def attempt(task_index: int, failure_class: str, reward: float | None = 0.0) -> dict:
            row = {
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: 0,
                NG_FAILURE_CLASS_KEY: failure_class,
                "_ng_failure_http_status": 500,
            }
            return row if reward is None else {**row, "reward": reward}

        failures_fpath.write_bytes(
            b"\n".join(
                orjson.dumps(row)
                for row in [
                    attempt(0, AGENT_RUN_ERROR_FAILURE_CLASS),
                    attempt(1, AGENT_RUN_ERROR_FAILURE_CLASS),
                    attempt(1, AGENT_RUN_ERROR_FAILURE_CLASS),
                    attempt(2, AGENT_RUN_ERROR_FAILURE_CLASS, reward=None),
                    attempt(3, AGENT_RUN_ERROR_FAILURE_CLASS),
                    attempt(3, AGENT_REQUEST_FAILED_FAILURE_CLASS),
                    attempt(4, AGENT_REQUEST_FAILED_FAILURE_CLASS),
                    attempt(4, AGENT_RUN_ERROR_FAILURE_CLASS),
                ]
            )
            + b"\n"
        )

        # Task 0 succeeded on a later attempt. Task 1 failed twice and counts once. Task 3 ended in
        # a class the caller did not ask for, so its earlier attempt must not stand in for it.
        rows = _failure_rows_counted_as_zero([failures_fpath], [AGENT_RUN_ERROR_FAILURE_CLASS], {(0, 0)})
        assert sorted(row[TASK_INDEX_KEY_NAME] for row in rows) == [1, 2, 4]

        assert _failure_rows_counted_as_zero([failures_fpath], [], set()) == []

        # A row with no reward is scored zero here and only here, and diagnostics never reach the
        # aggregator, which averages every number it is handed.
        scoreless = next(row for row in rows if row[TASK_INDEX_KEY_NAME] == 2)
        assert scoreless["reward"] == 0.0
        assert not any(key.startswith("_ng_failure_") for key in scoreless)
        sidecar = [orjson.loads(line) for line in failures_fpath.read_bytes().splitlines()]
        assert "reward" not in sidecar[3]
        assert sidecar[3]["_ng_failure_http_status"] == 500

    def test_missing_rollout_rows_counted_as_zero_covers_only_what_produced_nothing(self, tmp_path: Path) -> None:
        """A materialized rollout with no row anywhere is the one case no failure class reaches."""
        first = tmp_path / "shard0_materialized_inputs.jsonl"
        second = tmp_path / "shard1_materialized_inputs.jsonl"

        def materialized(task_index: int) -> dict:
            return {
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "agent_ref": {"name": "my_agent"},
                "task_name": f"task-{task_index}",
                "responses_create_params": {"input": []},
            }

        first.write_bytes(b"\n".join(orjson.dumps(materialized(i)) for i in range(3)) + b"\n")
        second.write_bytes(orjson.dumps(materialized(2)) + b"\n")

        # Task 0 was scored and task 2 appears in both shards, so neither may be counted twice.
        rows = _missing_rollout_rows_counted_as_zero([first, second], [], {(0, 0)})
        assert [row[TASK_INDEX_KEY_NAME] for row in rows] == [1, 2]
        assert all(row["reward"] == 0.0 for row in rows)

        # Dataset fields are added later; synthetic rows stay excluded from looping counts.
        assert rows[0] == {
            TASK_INDEX_KEY_NAME: 1,
            ROLLOUT_INDEX_KEY_NAME: 0,
            "agent_ref": {"name": "my_agent"},
            "reward": 0.0,
            "_ng_looping_excluded": True,
        }

        assert _missing_rollout_rows_counted_as_zero([tmp_path / "absent.jsonl"], [], set()) == []

    def test_a_failure_the_caller_did_not_select_is_not_counted_as_missing(self, tmp_path: Path) -> None:
        """Otherwise the selection becomes a no-op: what it excludes comes back as a zero."""
        materialized = tmp_path / "shard0_materialized_inputs.jsonl"
        failures = tmp_path / "shard0_failures.jsonl"

        def row(task_index: int) -> dict:
            return {
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "agent_ref": {"name": "my_agent"},
                "task_name": f"task-{task_index}",
            }

        materialized.write_bytes(b"\n".join(orjson.dumps(row(i)) for i in range(3)) + b"\n")
        failures.write_bytes(orjson.dumps(row(1) | {NG_FAILURE_CLASS_KEY: "agent_request_failed"}) + b"\n")

        # Task 0 scored, task 1 failed in a class the caller left out, task 2 produced nothing.
        counted = _missing_rollout_rows_counted_as_zero([materialized], [failures], {(0, 0)})

        assert [r[TASK_INDEX_KEY_NAME] for r in counted] == [2]

    async def test_a_missing_taskset_rollout_is_scored_by_its_environment_server(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A materialized taskset row names no agent, so its zero reaches metrics only through the server stamp."""
        planned = [
            {TASK_INDEX_KEY_NAME: task_index, ROLLOUT_INDEX_KEY_NAME: 0, NG_ENVIRONMENT_SERVER_KEY: "environment"}
            for task_index in range(2)
        ]
        materialized = tmp_path / "output_materialized_inputs.jsonl"
        materialized.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in planned))

        # Task 0 scored 1.0, task 1 produced nothing.
        missing = _missing_rollout_rows_counted_as_zero([materialized], [], {(0, 0)})
        assert [row[NG_ENVIRONMENT_SERVER_KEY] for row in missing] == ["environment"]

        async def post(server_name: str, url_path: str, json, **kwargs):
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = _environment_server_config()
        scored = [dict(planned[0], reward=1.0)] + missing

        metrics_fpath = await RolloutCollectionHelper()._call_aggregate_metrics(
            scored, scored, tmp_path / "output.jsonl"
        )

        [entry] = json.loads(metrics_fpath.read_text())
        assert entry[NG_ENVIRONMENT_SERVER_KEY] == "environment"
        assert entry["key_metrics"] == {"mean/reward": 0.5}

    def test_a_row_without_indices_does_not_break_the_ordering(self) -> None:
        """A sort key of None against an int raises, and every row is ordered before aggregation."""
        assert _rollout_order_key({TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 3}) == (2, 3)
        assert _rollout_order_key({}) == (0, 0)
        assert _rollout_order_key({TASK_INDEX_KEY_NAME: None, ROLLOUT_INDEX_KEY_NAME: None}) == (0, 0)

    @staticmethod
    def _simulate_lost_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
        # Drop only the test-marked payload after dispatch. `_ng_no_persist`
        # now records an intentional omission, which is not a lost attempt.
        from nemo_gym.rollouts.rollout_store import RolloutStore

        original = RolloutStore.record_outcome

        def record(store, row, **kwargs):
            if not row.get("_simulate_lost_outcome"):
                return original(store, row, **kwargs)

        monkeypatch.setattr(RolloutStore, "record_outcome", record)

    @pytest.mark.parametrize(
        ("count_missing", "expected_scored", "expected_mean"),
        [(False, 1, 1.0), (True, 2, 0.5)],
        ids=["off by default", "opted in"],
    )
    @pytest.mark.parametrize("retain_results", [True, False], ids=["retaining", "non-retaining"])
    @pytest.mark.parametrize("record_omitted", [False, True], ids=["omitted unrecorded", "omitted recorded"])
    async def test_run_from_config_counts_a_rollout_that_produced_no_row_as_zero(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        count_missing: bool,
        retain_results: bool,
        record_omitted: bool,
        expected_scored: int,
        expected_mean: float,
    ) -> None:
        """One success and one rollout with no result: the second counts only when asked for.

        The dispatched attempt never saves its result. Failure classes cannot see it,
        but the materialized inputs and journal still record that it is owed. record_omitted_rollouts
        adds no row for it either: the attempt was reserved, and only its outcome was lost.
        """
        self._simulate_lost_outcomes(monkeypatch)
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "\n".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                for i in range(2)
            )
            + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        aggregated: dict[str, list[dict]] = {}

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                if json["x"] == 0:
                    return FakeResponse(200, {"reward": 1.0, "response": {}, "_simulate_lost_outcome": True})
                return FakeResponse(200, {"response": {}, "reward": 1.0})
            aggregated["verify_responses"] = [dict(r) for r in json.verify_responses]
            return FakeResponse(200, compute_aggregate_metrics(aggregated["verify_responses"]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            count_missing_rollouts_as_zero=count_missing,
            # The class the omitted row carries, which must still not bring it into the score.
            count_failure_classes_as_zero=[KILL_SHAPED],
            record_omitted_rollouts=record_omitted,
            retain_results_in_memory=retain_results,
            disable_health_check=True,
        )
        await RolloutCollectionHelper().run_from_config(config)

        persisted = [orjson.loads(line) for line in output_jsonl_fpath.read_bytes().splitlines()]
        assert [row["reward"] for row in persisted] == [1.0]

        failures_fpath = _failures_path_for(output_jsonl_fpath)
        sidecar = [orjson.loads(line) for line in failures_fpath.read_bytes().splitlines()]
        assert sidecar == []

        assert len(aggregated["verify_responses"]) == expected_scored
        assert [row[TASK_INDEX_KEY_NAME] for row in aggregated["verify_responses"]] == (
            [0, 1] if count_missing else [1]
        )
        metrics_fpath = output_jsonl_fpath.with_stem(output_jsonl_fpath.stem + "_aggregate_metrics").with_suffix(
            ".json"
        )
        assert orjson.loads(metrics_fpath.read_bytes())[0]["key_metrics"] == {"mean/reward": expected_mean}

    @pytest.mark.parametrize("count_missing", [False, True], ids=["off by default", "opted in"])
    async def test_a_run_whose_every_rollout_went_missing_is_scored_only_when_opted_in(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        count_missing: bool,
    ) -> None:
        """The no-result guard counts the opted-in zeros, as it already counts opted-in failure rows."""
        self._simulate_lost_outcomes(monkeypatch)
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}}) + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                return FakeResponse(200, {"reward": 1.0, "response": {}, "_simulate_lost_outcome": True})
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            count_missing_rollouts_as_zero=count_missing,
            disable_health_check=True,
        )
        if count_missing:
            await RolloutCollectionHelper().run_from_config(config)
            metrics_fpath = output_jsonl_fpath.with_stem(output_jsonl_fpath.stem + "_aggregate_metrics").with_suffix(
                ".json"
            )
            assert orjson.loads(metrics_fpath.read_bytes())[0]["key_metrics"] == {"mean/reward": 0.0}
        else:
            with pytest.raises(RuntimeError, match="produced a result"):
                await RolloutCollectionHelper().run_from_config(config)

    async def test_run_from_config_counts_each_outcome_on_the_attempt_counter(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        collected_metrics,  # noqa: F811
    ) -> None:
        """An omitted, a failed and a scored attempt through the real loop, read back from the meter.

        The failure is the shape an environment server returns: HTTP 200 carrying its own class and
        exception type, which the driver must keep as labels without building the row itself.
        """
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "\n".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                for i in range(3)
            )
            + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        replies = {
            0: {NG_NO_PERSIST_KEY: True},
            1: {
                "reward": 0.0,
                NG_FAILURE_CLASS_KEY: "infrastructure_error",
                "_ng_failure_type": "SandboxTimeoutException",
                "failure_reason": "SandboxTimeoutException",
            },
            2: {"reward": 1.0, "response": {}},
        }

        async def post(server_name: str, url_path: str, json, **kwargs):
            return FakeResponse(200, replies[json["x"]])

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_metrics_exporter_active", lambda: True)

        await RolloutCollectionHelper().run_from_config(
            RolloutCollectionConfig(
                input_jsonl_fpath=str(input_jsonl_fpath),
                output_jsonl_fpath=str(output_jsonl_fpath),
                disable_aggregation=True,
                disable_health_check=True,
            )
        )

        points = {
            tuple(sorted(p.attributes.items())): p.value
            for p in collected_metrics().get(ROLLOUT_COMPLETED_INSTRUMENT, [])
        }
        assert points == {
            (("nemo.gym.rollout.dispatch.name", "my_agent"), ("nemo.gym.rollout.outcome", "omitted")): 1,
            (
                ("nemo.gym.failure_class", "infrastructure_error"),
                ("nemo.gym.failure_type", "SandboxTimeoutException"),
                ("nemo.gym.rollout.dispatch.name", "my_agent"),
                ("nemo.gym.rollout.outcome", "failed"),
            ): 1,
            (("nemo.gym.rollout.dispatch.name", "my_agent"), ("nemo.gym.rollout.outcome", "scored")): 1,
        }

    @pytest.mark.parametrize("label_from", ["dataset", "verifier"])
    @pytest.mark.parametrize("counted_as", ["failure", "missing"])
    async def test_a_counted_first_repeat_keeps_its_task_in_the_task_level_metrics(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        counted_as: str,
        label_from: str,
    ) -> None:
        """The zero for repeat 0 comes first in its task, where hooks read task-level fields.

        It carries the dataset fields real rows carry, and no other: the aggregator averages
        every number it is handed, so a field no real row reports would become a metric. A
        label the verifier computes is not in the dataset, so the hook reads it from a real row.
        """
        self._simulate_lost_outcomes(monkeypatch)
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "\n".join(
                json.dumps(
                    {
                        "responses_create_params": {"input": []},
                        "agent_ref": {"name": "my_agent"},
                        "verifier_metadata": {"level": difficulty},
                        "source_id": 7,
                    }
                    | ({"difficulty": difficulty} if label_from == "dataset" else {})
                )
                for difficulty in ("easy", "hard")
            )
            + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        aggregated: dict[str, list[dict]] = {}

        def subset_metrics(tasks: list[list[dict]]) -> dict:
            return compute_subset_metrics(tasks, "difficulty")

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                level = json["verifier_metadata"]["level"]
                if level == "easy" and json[ROLLOUT_INDEX_KEY_NAME] == 0:
                    if counted_as == "failure":
                        raise ServerDisconnectedError()
                    return FakeResponse(200, {"reward": 1.0, "response": {}, "_simulate_lost_outcome": True})
                # The verifier reports the label and drops source_id, which it does not declare.
                return FakeResponse(200, {"reward": 1.0, "response": {}, "difficulty": level})
            aggregated["verify_responses"] = [dict(r) for r in json.verify_responses]
            metrics = compute_aggregate_metrics(aggregated["verify_responses"], compute_metrics_fn=subset_metrics)
            return FakeResponse(200, metrics.model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            num_repeats=2,
            route_failures_to_sidecar=True,
            count_failure_classes_as_zero=[AGENT_REQUEST_FAILED_FAILURE_CLASS] if counted_as == "failure" else [],
            count_missing_rollouts_as_zero=counted_as == "missing",
            disable_health_check=True,
        )
        await RolloutCollectionHelper().run_from_config(config)

        first = aggregated["verify_responses"][0]
        assert (first[TASK_INDEX_KEY_NAME], first[ROLLOUT_INDEX_KEY_NAME], first["reward"]) == (0, 0, 0.0)
        assert first.get("difficulty") == ("easy" if label_from == "dataset" else None)
        assert "source_id" not in first
        metrics_fpath = output_jsonl_fpath.with_stem(output_jsonl_fpath.stem + "_aggregate_metrics").with_suffix(
            ".json"
        )
        agent_metrics = orjson.loads(metrics_fpath.read_bytes())[0]["agent_metrics"]
        assert agent_metrics["easy/pass@1[avg-of-2]/accuracy"] == 50.0

    async def test_rows_and_results_stay_aligned_across_two_servers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """Rows and results are zipped positionally, so a zero must not take its neighbour's server."""
        self._simulate_lost_outcomes(monkeypatch)
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "\n".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": agent}, "x": i})
                for i, agent in enumerate(("agent_a", "agent_b"))
            )
            + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        by_server: dict[str, list[float]] = {}

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                if json["x"] == 0:
                    return FakeResponse(200, {"reward": 1.0, "response": {}, "_simulate_lost_outcome": True})
                return FakeResponse(200, {"response": {}, "reward": 1.0})
            by_server[server_name] = [r["reward"] for r in json.verify_responses]
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = OmegaConf.create(
            {
                "agent_a": {"responses_api_agents": {"impl": {}}},
                "agent_b": {"responses_api_agents": {"impl": {}}},
                "env_a": {"environment_servers": {"legacy_agent": {"agent_server": {"name": "agent_a"}}}},
                "env_b": {"environment_servers": {"legacy_agent": {"agent_server": {"name": "agent_b"}}}},
            }
        )

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            count_missing_rollouts_as_zero=True,
            disable_health_check=True,
        )
        await RolloutCollectionHelper().run_from_config(config)

        assert by_server == {"env_a": [0.0], "env_b": [1.0]}

    async def test_imputed_rows_are_reported_in_the_coverage(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """An imputed zero is in the score, so the report names it rather than going silent."""
        self._simulate_lost_outcomes(monkeypatch)
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "\n".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                for i in range(2)
            )
            + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        exported: dict[str, float] = {}

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                if json["x"] == 0:
                    return FakeResponse(200, {"reward": 1.0, "response": {}, "_simulate_lost_outcome": True})
                return FakeResponse(200, {"response": {}, "reward": 1.0})
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        monkeypatch.setattr("nemo_gym.rollouts.rollout_collection.get_exporters", lambda: ["any"])
        monkeypatch.setattr(
            "nemo_gym.rollouts.rollout_collection.export_metrics", lambda metrics, **kw: exported.update(metrics)
        )

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            count_missing_rollouts_as_zero=True,
            disable_health_check=True,
        )
        await RolloutCollectionHelper().run_from_config(config)

        coverage = {k: v for k, v in exported.items() if k.startswith("coverage/")}
        assert coverage == {
            "coverage/expected": 2,
            "coverage/scored": 2,
            "coverage/missing": 1,
            "coverage/not_scored": 0,
            "coverage/imputed": 1,
            "coverage/measured": 1,
            "coverage/masked": 0,
            "coverage/unscored": 0,
            "coverage/failed": 0,
            "coverage/failed_masked": 0,
            "coverage/omitted": 0,
            "coverage/not_started": 0,
            "coverage/missing_outcomes": 1,
            "coverage/open": 1,
            "coverage/failure_budget_exhausted": 0,
        }
        assert "Scored as zero because they left no row: 1 of 2 rollouts" in capsys.readouterr().out

    async def test_a_resumed_run_exports_its_failures_and_retries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """The sidecar of an earlier job counts, so the numbers cover the whole run.

        With a cap of 3: task 0 failed twice before and lands on its third attempt; task 1 failed twice
        before and fails a third time, so it stops at the cap with no row; task 2 lands first time.
        """
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        output_jsonl_fpath = tmp_path / "output.jsonl"
        output_jsonl_fpath.write_bytes(b"")
        rows = [
            {
                "responses_create_params": {"input": []},
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for task_index in range(3)
        ]
        (tmp_path / "output_materialized_inputs.jsonl").write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
        earlier = [(0, AGENT_REQUEST_FAILED_FAILURE_CLASS)] * 2 + [(1, AGENT_REQUEST_FAILED_FAILURE_CLASS)] * 2
        _failures_path_for(output_jsonl_fpath).write_bytes(
            b"".join(
                orjson.dumps(
                    {
                        TASK_INDEX_KEY_NAME: task_index,
                        ROLLOUT_INDEX_KEY_NAME: 0,
                        AGENT_REF_KEY_NAME: {"name": "my_agent"},
                        NG_FAILURE_CLASS_KEY: failure_class,
                    }
                )
                + b"\n"
                for task_index, failure_class in earlier
            )
        )

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                if json[TASK_INDEX_KEY_NAME] == 1:
                    raise http_error(500, "unhandled tool-call json")
                return FakeResponse(200, {"reward": 1.0, "response": {}})
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        exported: dict[str, float] = {}
        monkeypatch.setattr("nemo_gym.rollouts.rollout_collection.get_exporters", lambda: ["any"])
        monkeypatch.setattr(
            "nemo_gym.rollouts.rollout_collection.export_metrics", lambda metrics, **kw: exported.update(metrics)
        )

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(output_jsonl_fpath),
            resume_from_cache=True,
            allow_unsafe_resume=True,
            route_failures_to_sidecar=True,
            disable_health_check=True,
        )
        await RolloutCollectionHelper().run_from_config(config)

        assert {k: v for k, v in exported.items() if k.startswith(("coverage/", "retries/"))} == {
            "coverage/expected": 3,
            "coverage/scored": 2,
            "coverage/missing": 0,
            "coverage/not_scored": 1,
            "coverage/measured": 2,
            "coverage/masked": 0,
            "coverage/unscored": 0,
            "coverage/failed": 1,
            "coverage/failed_masked": 0,
            "coverage/omitted": 0,
            "coverage/not_started": 0,
            "coverage/missing_outcomes": 0,
            "coverage/open": 0,
            "coverage/failure_budget_exhausted": 1,
            # Task 0 failed with this class before it landed: the reopened tracking run is told it is 0 now.
            f"coverage/failed/{AGENT_REQUEST_FAILED_FAILURE_CLASS}": 0,
            f"coverage/failed/{AGENT_RUN_ERROR_FAILURE_CLASS}": 1,
            "retries/attempts": 5,
            "retries/rollouts_retried": 2,
            "retries/at_cap": 1,
            "retries/max_attempts": 3,
        }

    async def test_coverage_is_exported_when_aggregation_is_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """disable_aggregation skips the branch that counts imputed rows; the export still runs."""
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}}) + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        exported: dict[str, float] = {}

        async def post(server_name: str, url_path: str, json, **kwargs):
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        monkeypatch.setattr("nemo_gym.rollouts.rollout_collection.get_exporters", lambda: ["any"])
        monkeypatch.setattr(
            "nemo_gym.rollouts.rollout_collection.export_metrics", lambda metrics, **kw: exported.update(metrics)
        )

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            count_missing_rollouts_as_zero=True,
            disable_aggregation=True,
            disable_health_check=True,
        )
        await RolloutCollectionHelper().run_from_config(config)

        assert exported["coverage/imputed"] == 0

    @pytest.mark.parametrize(
        ("counted_classes", "expected_scored", "expected_mean"),
        [([], 1, 1.0), ([AGENT_RUN_ERROR_FAILURE_CLASS], 2, 0.5)],
        ids=["off by default", "opted in"],
    )
    async def test_run_from_config_counts_an_opted_in_failure_class_as_zero(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        counted_classes: list[str],
        expected_scored: int,
        expected_mean: float,
    ) -> None:
        """One 500 and one success, end to end: the failed rollout counts only when asked for.

        `key_metrics` is asserted whole, because the row's diagnostic fields are numbers and the
        aggregator averages every number it is handed.
        """
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "\n".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                for i in range(2)
            )
            + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        aggregated: dict[str, list[dict]] = {}

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                if json["x"] == 0:
                    raise http_error(500, "unhandled tool-call json")
                return FakeResponse(200, {"reward": 1.0, "response": {}})
            aggregated["verify_responses"] = [dict(r) for r in json.verify_responses]
            return FakeResponse(200, compute_aggregate_metrics(aggregated["verify_responses"]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            route_failures_to_sidecar=True,
            count_failure_classes_as_zero=counted_classes,
            disable_health_check=True,
        )
        await RolloutCollectionHelper().run_from_config(config)

        persisted = [orjson.loads(line) for line in output_jsonl_fpath.read_bytes().splitlines()]
        assert [row["reward"] for row in persisted] == [1.0]

        failures = [orjson.loads(line) for line in _failures_path_for(output_jsonl_fpath).read_bytes().splitlines()]
        assert failures[0][NG_FAILURE_CLASS_KEY] == AGENT_RUN_ERROR_FAILURE_CLASS
        assert "reward" not in failures[0]

        assert len(aggregated["verify_responses"]) == expected_scored
        metrics_fpath = output_jsonl_fpath.with_stem(output_jsonl_fpath.stem + "_aggregate_metrics").with_suffix(
            ".json"
        )
        assert orjson.loads(metrics_fpath.read_bytes())[0]["key_metrics"] == {"mean/reward": expected_mean}

    @pytest.mark.parametrize(
        "counted_classes",
        [[], ["reference_missing"], ["gdpval:reference_missing"], ["reference_missing", "gdpval:reference_missing"]],
    )
    async def test_legacy_class_and_kind_keep_score_selection_through_resume_and_aggregation(
        self, tmp_path, monkeypatch, empty_global_config, counted_classes
    ) -> None:
        input_path = tmp_path / "input.jsonl"
        input_path.write_text(
            "".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                + "\n"
                for i in range(2)
            )
        )
        output_path = tmp_path / "output.jsonl"
        dispatches, metrics = [], []

        async def post(server_name, url_path, json, **kwargs):
            if url_path == "/run":
                dispatches.append(json["x"])
                if json["x"] == 0:
                    return FakeResponse(200, {"reward": 1.0, "response": {}})
                # GDPVal uses distinct routing and shared kind names. A stale echo
                # must not be allowed to replace the collector's original-class evidence.
                return FakeResponse(
                    200,
                    {
                        NG_FAILURE_CLASS_KEY: "reference_missing",
                        "failure_kind": "gdpval:reference_missing",
                        "failure_reason": "Reference not found",
                        "mask_sample": True,
                        "_ng_failure_legacy_class": "stale_input_class",
                    },
                )
            result = compute_aggregate_metrics(json.verify_responses)
            metrics.append(result.key_metrics)
            assert all("_ng_failure_legacy_class" not in row for row in json.verify_responses)
            return FakeResponse(200, result.model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_path),
            output_jsonl_fpath=str(output_path),
            route_failures_to_sidecar=True,
            count_failure_classes_as_zero=counted_classes,
            disable_health_check=True,
        )
        helper = RolloutCollectionHelper()
        await helper.run_from_config(config)
        saved_results = output_path.read_bytes()
        first_count = len(dispatches)
        config.resume_from_cache = True
        await helper.run_from_config(config)
        assert dispatches[first_count:] == [1]
        assert output_path.read_bytes() == saved_results
        failures_path = _failures_path_for(output_path)
        saved_failures = failures_path.read_bytes()
        for failure in map(orjson.loads, saved_failures.splitlines()):
            assert failure[NG_FAILURE_CLASS_KEY] == "gdpval:reference_missing"
            assert failure["_ng_failure_legacy_class"] == "reference_missing"
            assert failure["_ng_failure_record"]["failure"]["failure_kind"] == "gdpval:reference_missing"
            assert "reward" not in failure

        await RolloutAggregationHelper().run_from_config(
            RolloutAggregationConfig(
                input_glob=str(output_path),
                output_jsonl_fpath=str(tmp_path / "aggregate.jsonl"),
                count_failure_classes_as_zero=counted_classes,
                disable_health_check=True,
            )
        )
        assert metrics == [{"mean/reward": 0.5 if counted_classes else 1.0}] * 3
        assert failures_path.read_bytes() == saved_failures

    async def test_an_agents_typed_judge_failure_keeps_its_report_and_answer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """A judge 429 with a failure report stays a retryable judge failure, with its answer and report."""
        input_path = tmp_path / "input.jsonl"
        input_path.write_text(
            "".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                + "\n"
                for i in range(2)
            )
        )
        output_path = tmp_path / "output.jsonl"
        judged = typed_judge_failure_result()

        async def post(server_name, url_path, json, **kwargs):
            if url_path == "/run":
                return FakeResponse(200, {"reward": 1.0, "response": {}} if json["x"] == 0 else judged)
            return FakeResponse(200, compute_aggregate_metrics(json.verify_responses).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        await RolloutCollectionHelper().run_from_config(
            RolloutCollectionConfig(
                input_jsonl_fpath=str(input_path),
                output_jsonl_fpath=str(output_path),
                route_failures_to_sidecar=True,
                disable_health_check=True,
            )
        )

        [failure] = [orjson.loads(line) for line in _failures_path_for(output_path).read_bytes().splitlines()]
        assert failure[NG_FAILURE_CLASS_KEY] == "judge_failed"
        assert "_ng_failure_legacy_class" not in failure
        assert failure["_ng_failure_record"]["failure"]["failure_kind"] == "judge_failed"
        assert failure["_ng_failure_record"]["failure"]["terminal"] is False
        # The report is a row diagnostic: the versioned record keeps its version-1 fields.
        assert {key: failure[key] for key in _JUDGE_429_REPORT} == _JUDGE_429_REPORT
        assert set(failure["_ng_failure_record"]["failure"]) <= {"failure_reason", "terminal", "failure_kind", "stage"}
        # `--judge-failed-only` selects it and re-judges the saved answer.
        assert _is_judge_failure(failure)
        assert failure["response"] == judged["response"]
        assert "reward" not in failure

    @pytest.mark.parametrize("count_judge_failure", [False, True])
    async def test_masked_judge_failure_counts_as_zero_only_when_opted_in(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        count_judge_failure: bool,
    ) -> None:
        """Online and offline aggregation honor the opt-in without rewriting failure evidence."""
        input_path = tmp_path / "input.jsonl"
        input_path.write_text(
            "".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                + "\n"
                for i in range(4)
            )
        )
        output_path = tmp_path / "output.jsonl"
        failure = {
            "reward": 0.0,
            "mask_sample": True,
            "failure_kind": "judge_failed",
            "failure_reason": "judge unavailable",
            "instance_config": {"mask_sample": True},
            NG_FAILURE_CLASS_KEY: "judge_failed",
            "_ng_failure_judge_error": "judge unavailable",
        }
        metrics = []
        metric_inputs = []

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                return FakeResponse(200, failure if json["x"] == 0 else {"reward": 1.0, "response": {}})
            metric_inputs.append(json.verify_responses)
            result = compute_aggregate_metrics(json.verify_responses)
            metrics.append(result)
            return FakeResponse(200, result.model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        counted = ["judge_failed"] if count_judge_failure else []
        await RolloutCollectionHelper().run_from_config(
            RolloutCollectionConfig(
                input_jsonl_fpath=str(input_path),
                output_jsonl_fpath=str(output_path),
                route_failures_to_sidecar=True,
                count_failure_classes_as_zero=counted,
                disable_health_check=True,
            )
        )
        sidecar_path = _failures_path_for(output_path)
        original_sidecar = sidecar_path.read_bytes()
        await RolloutAggregationHelper().run_from_config(
            RolloutAggregationConfig(
                input_glob=str(output_path),
                output_jsonl_fpath=str(tmp_path / "merged.jsonl"),
                count_failure_classes_as_zero=counted,
                disable_health_check=True,
            )
        )
        assert len(metrics) == 2
        for result, inputs in zip(metrics, metric_inputs):
            assert result.key_metrics == {"mean/reward": 0.75 if count_judge_failure else 1.0}
            assert result.agent_metrics.get("coverage/masked_rollouts", 0) == 0
            assert len(inputs) == (4 if count_judge_failure else 3)
            assert all("failure_kind" not in row and "failure_reason" not in row for row in inputs)
        assert sidecar_path.read_bytes() == original_sidecar
        saved_failure = orjson.loads(original_sidecar)
        assert all(saved_failure[key] == value for key, value in failure.items() if key != "reward")
        assert "reward" not in saved_failure
        assert saved_failure["_ng_failure_record"]["failure"]["failure_kind"] == "judge_failed"
        assert len(output_path.read_text().splitlines()) == 3

    @pytest.mark.parametrize("num_failures", [1, 4])
    @pytest.mark.parametrize("counted_classes", [[], [AGENT_RUN_ERROR_FAILURE_CLASS], ["judge_failed"]])
    @pytest.mark.parametrize("disable_aggregation", [False, True])
    async def test_all_judge_failures_only_produce_metrics_when_explicitly_counted(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        num_failures: int,
        counted_classes: list[str],
        disable_aggregation: bool,
    ) -> None:
        """An opted-in all-failure run has a score, but never synthetic successful rollouts."""
        input_path = tmp_path / "input.jsonl"
        input_path.write_text(
            "".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}}) + "\n"
                for _ in range(num_failures)
            )
        )
        output_path = tmp_path / "output.jsonl"
        failure = {
            "reward": 0.0,
            "mask_sample": True,
            "failure_kind": "judge_failed",
            "failure_reason": "judge unavailable",
            "instance_config": {"mask_sample": True},
            NG_FAILURE_CLASS_KEY: "judge_failed",
            "_ng_failure_judge_error": "judge unavailable",
        }
        metric_inputs = []

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                return FakeResponse(200, deepcopy(failure))
            metric_inputs.append(json.verify_responses)
            return FakeResponse(200, compute_aggregate_metrics(json.verify_responses).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_path),
            output_jsonl_fpath=str(output_path),
            route_failures_to_sidecar=True,
            count_failure_classes_as_zero=counted_classes,
            disable_aggregation=disable_aggregation,
            disable_health_check=True,
        )
        counted = "judge_failed" in counted_classes
        if counted:
            results = await RolloutCollectionHelper().run_from_config(config)
            assert len(results) == num_failures and all(row["mask_sample"] for row in results)
        else:
            # A nonempty opt-in for another class must not bypass the no-results guard.
            with pytest.raises(RuntimeError, match="produced a result"):
                await RolloutCollectionHelper().run_from_config(config)

        sidecar_path = _failures_path_for(output_path)
        original_sidecar = sidecar_path.read_bytes()
        saved = [orjson.loads(line) for line in original_sidecar.splitlines()]
        assert len(saved) == num_failures
        assert all(all(row[key] == value for key, value in failure.items() if key != "reward") for row in saved)
        assert all(
            "reward" not in row and row["_ng_failure_record"]["failure"]["failure_kind"] == "judge_failed"
            for row in saved
        )
        assert output_path.read_bytes() == b""
        online_path = output_path.with_stem("output_aggregate_metrics").with_suffix(".json")
        if counted and not disable_aggregation:
            assert orjson.loads(online_path.read_bytes())[0]["key_metrics"] == {"mean/reward": 0.0}
        else:
            assert not online_path.exists() and not metric_inputs

        offline_path = await RolloutAggregationHelper().run_from_config(
            RolloutAggregationConfig(
                input_glob=str(output_path),
                output_jsonl_fpath=str(tmp_path / "merged.jsonl"),
                count_failure_classes_as_zero=counted_classes,
                disable_health_check=True,
            )
        )
        if counted:
            assert orjson.loads(offline_path.read_bytes())[0]["key_metrics"] == {"mean/reward": 0.0}
            assert len(metric_inputs) == (1 if disable_aggregation else 2)
            for inputs in metric_inputs:
                assert len(inputs) == num_failures
                assert all(row["reward"] == 0.0 and row["mask_sample"] is False for row in inputs)
        else:
            assert offline_path is None and not metric_inputs
        assert sidecar_path.read_bytes() == original_sidecar
        assert output_path.read_bytes() == (tmp_path / "merged.jsonl").read_bytes() == b""

    async def test_run_from_config_fails_when_no_rollout_produced_a_result(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """Routing failures out of the score must not turn a dead run into a quiet success."""
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}}) + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(500)))

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            route_failures_to_sidecar=True,
            disable_health_check=True,
        )

        with pytest.raises(RuntimeError, match="produced a result"):
            await RolloutCollectionHelper().run_from_config(config)

        # The attempt is still on disk, so resume can pick it up.
        failures = [orjson.loads(line) for line in _failures_path_for(output_jsonl_fpath).read_bytes().splitlines()]
        assert [row[NG_FAILURE_CLASS_KEY] for row in failures] == [AGENT_RUN_ERROR_FAILURE_CLASS]

    async def test_aggregate_counts_a_shard_rollout_that_produced_no_row_as_zero(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """`gym eval aggregate` reads each shard's own materialized inputs for what is owed."""
        shard_fpath = tmp_path / "rollouts-chunk0.jsonl"
        shard_fpath.write_bytes(
            orjson.dumps(
                {
                    TASK_INDEX_KEY_NAME: 0,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    AGENT_REF_KEY_NAME: {"name": "my_agent"},
                    "reward": 1.0,
                }
            )
            + b"\n"
        )
        materialized_path_for(shard_fpath).write_bytes(
            b"\n".join(
                orjson.dumps(
                    {
                        TASK_INDEX_KEY_NAME: task_index,
                        ROLLOUT_INDEX_KEY_NAME: 0,
                        AGENT_REF_KEY_NAME: {"name": "my_agent"},
                    }
                )
                for task_index in range(2)
            )
            + b"\n"
        )
        merged_fpath = tmp_path / "rollouts.jsonl"
        aggregated: dict[str, list[dict]] = {}

        async def post(server_name: str, url_path: str, json, **kwargs):
            aggregated["verify_responses"] = [dict(r) for r in json.verify_responses]
            return FakeResponse(200, compute_aggregate_metrics(aggregated["verify_responses"]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        config = RolloutAggregationConfig(
            input_glob=str(shard_fpath),
            output_jsonl_fpath=str(merged_fpath),
            count_missing_rollouts_as_zero=True,
            disable_health_check=True,
        )
        await RolloutAggregationHelper().run_from_config(config)

        assert sorted(row["reward"] for row in aggregated["verify_responses"]) == [0.0, 1.0]

    async def test_aggregate_hands_a_missing_early_repeat_to_metrics_in_its_own_place(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """pass@k reads a task's repeats positionally, so a zero appended at the end shifts them."""
        shard_fpath = tmp_path / "rollouts-chunk0.jsonl"
        shard_fpath.write_bytes(
            orjson.dumps(
                {
                    TASK_INDEX_KEY_NAME: 0,
                    ROLLOUT_INDEX_KEY_NAME: 1,
                    AGENT_REF_KEY_NAME: {"name": "my_agent"},
                    "reward": 1.0,
                }
            )
            + b"\n"
        )
        materialized_path_for(shard_fpath).write_bytes(
            b"\n".join(
                orjson.dumps(
                    {
                        TASK_INDEX_KEY_NAME: 0,
                        ROLLOUT_INDEX_KEY_NAME: rollout_index,
                        AGENT_REF_KEY_NAME: {"name": "my_agent"},
                    }
                )
                for rollout_index in range(2)
            )
            + b"\n"
        )
        aggregated: dict[str, list[dict]] = {}

        async def post(server_name: str, url_path: str, json, **kwargs):
            aggregated["verify_responses"] = [dict(r) for r in json.verify_responses]
            return FakeResponse(200, compute_aggregate_metrics(aggregated["verify_responses"]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        config = RolloutAggregationConfig(
            input_glob=str(shard_fpath),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            count_missing_rollouts_as_zero=True,
            disable_health_check=True,
        )
        await RolloutAggregationHelper().run_from_config(config)

        # The repeat that went missing is repeat 0, so it must arrive before the one that landed.
        assert [row[ROLLOUT_INDEX_KEY_NAME] for row in aggregated["verify_responses"]] == [0, 1]
        assert [row["reward"] for row in aggregated["verify_responses"]] == [0.0, 1.0]

    async def test_run_from_config_all_failure_non_retaining_upload_removes_spool(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}}) + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(500)))
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_exporters", lambda: [object()])
        export_rollouts = MagicMock()
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "export_rollouts", export_rollouts)

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            route_failures_to_sidecar=True,
            retain_results_in_memory=False,
            upload_rollouts=True,
            disable_health_check=True,
        )

        with pytest.raises(RuntimeError, match="produced a result"):
            await RolloutCollectionHelper().run_from_config(config)

        export_rollouts.assert_not_called()
        assert not output_jsonl_fpath.with_suffix(".jsonl.upload.tmp").exists()

    def test_a_marked_failure_row_counts_as_zero_without_its_class(self, tmp_path: Path) -> None:
        """A producer-marked row is counted as its rollout's zero; naming no class zeroes nothing else."""
        failures_fpath = tmp_path / "output_failures.jsonl"

        def attempt(task_index: int, *, marked: bool) -> dict:
            row = {
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: 0,
                NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS,
            }
            return {**row, NG_TERMINAL_KEY: True, NG_FAILURE_COUNTS_AS_ZERO_KEY: True} if marked else row

        rows = [
            attempt(0, marked=True),
            attempt(1, marked=False),
            # The later attempt stands: its rollout is not marked any more.
            attempt(2, marked=True),
            attempt(2, marked=False),
            attempt(3, marked=True),
        ]
        failures_fpath.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))

        counted = _failure_rows_counted_as_zero([failures_fpath], [], {(3, 0)})

        assert [(row[TASK_INDEX_KEY_NAME], row["reward"]) for row in counted] == [(0, 0.0)]
        assert not any(key.startswith("_ng_failure_") for key in counted[0])
        # Naming the class still counts every rollout of it, marked or not.
        named = _failure_rows_counted_as_zero([failures_fpath], [AGENT_RUN_ERROR_FAILURE_CLASS], set())
        assert sorted(row[TASK_INDEX_KEY_NAME] for row in named) == [0, 1, 2, 3]

    async def test_aggregate_counts_a_marked_failure_row_without_its_class(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """`gym eval aggregate` counts a producer-marked row offline too, and no other row of its class."""
        shard_fpath = tmp_path / "rollouts-chunk0.jsonl"
        agent = {AGENT_REF_KEY_NAME: {"name": "my_agent"}}
        shard_fpath.write_bytes(
            orjson.dumps({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, **agent, "reward": 1.0}) + b"\n"
        )
        failure = {NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS, **agent}
        _failures_path_for(shard_fpath).write_bytes(
            orjson.dumps(
                {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, **failure, NG_FAILURE_COUNTS_AS_ZERO_KEY: True}
            )
            + b"\n"
            + orjson.dumps({TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0, **failure})
            + b"\n"
        )
        aggregated: dict[str, list[dict]] = {}

        async def post(server_name: str, url_path: str, json, **kwargs):
            aggregated["verify_responses"] = [dict(r) for r in json.verify_responses]
            return FakeResponse(200, compute_aggregate_metrics(aggregated["verify_responses"]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        config = RolloutAggregationConfig(
            input_glob=str(shard_fpath), output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"), disable_health_check=True
        )

        await RolloutAggregationHelper().run_from_config(config)

        assert sorted((row[TASK_INDEX_KEY_NAME], row["reward"]) for row in aggregated["verify_responses"]) == [
            (0, 1.0),
            (1, 0.0),
        ]

    async def test_aggregate_counts_an_opted_in_failure_class_from_each_shard_sidecar(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """`gym eval aggregate` applies the same option offline, over the shards' own sidecars."""
        shard_fpath = tmp_path / "rollouts-chunk0.jsonl"
        shard_fpath.write_bytes(
            orjson.dumps(
                {
                    TASK_INDEX_KEY_NAME: 0,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    AGENT_REF_KEY_NAME: {"name": "my_agent"},
                    "reward": 1.0,
                }
            )
            + b"\n"
        )
        _failures_path_for(shard_fpath).write_bytes(
            orjson.dumps(
                {
                    TASK_INDEX_KEY_NAME: 1,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    AGENT_REF_KEY_NAME: {"name": "my_agent"},
                    "reward": 0.0,
                    NG_FAILURE_CLASS_KEY: "verify_failed",
                }
            )
            + b"\n"
        )
        merged_fpath = tmp_path / "rollouts.jsonl"
        aggregated: dict[str, list[dict]] = {}

        async def post(server_name: str, url_path: str, json, **kwargs):
            aggregated["verify_responses"] = [dict(r) for r in json.verify_responses]
            return FakeResponse(200, compute_aggregate_metrics(aggregated["verify_responses"]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

        config = RolloutAggregationConfig(
            input_glob=str(shard_fpath),
            output_jsonl_fpath=str(merged_fpath),
            count_failure_classes_as_zero=["verify_failed"],
            disable_health_check=True,
        )
        await RolloutAggregationHelper().run_from_config(config)

        assert sorted(row["reward"] for row in aggregated["verify_responses"]) == [0.0, 1.0]
        # The merged rollouts file keeps only the rollouts that produced a result.
        merged = [orjson.loads(line) for line in merged_fpath.read_bytes().splitlines()]
        assert [row["reward"] for row in merged] == [1.0]

    async def test_run_examples_never_leaks_rollout_latency_into_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Direct callers (e.g. NeMo-RL) get exactly the raw /run result, with no Gym-private fields."""
        row = {AGENT_REF_KEY_NAME: {"name": "my_agent"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        response = MagicMock()
        response.status = 200

        mock_server_client = MagicMock()
        mock_server_client.post = AsyncMock(return_value=response)
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                "my_agent": {"responses_api_agents": {"impl": {}}},
                "my_environment_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "my_agent"}}}
                },
            }
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "setup_server_client_utils",
            lambda *args, **kwargs: mock_server_client,
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"response": {}})
        )

        returned_row, result = await next(RolloutCollectionHelper().run_examples([row]))

        assert returned_row is row
        assert result == {"response": {}}
        assert "_ng_rollout_latency_ms" not in result

    async def test_run_examples_rejects_agent_fronted_by_several_environment_servers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A row routed by its agent fails before any dispatch when two environment servers name that agent."""
        row = {AGENT_REF_KEY_NAME: {"name": "my_agent"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        mock_server_client = MagicMock()
        mock_server_client.post = AsyncMock()
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                "my_agent": {"responses_api_agents": {"impl": {}}},
                "my_legacy_server": {"environment_servers": {"legacy_agent": {"agent_server": {"name": "my_agent"}}}},
                "my_session_server": {
                    "environment_servers": {"single_agent_turn": {"agent_server": {"name": "my_agent"}}}
                },
            }
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "setup_server_client_utils",
            lambda *args, **kwargs: mock_server_client,
        )

        with pytest.raises(AmbiguousEnvironmentServerError, match="my_legacy_server.*my_session_server"):
            next(RolloutCollectionHelper().run_examples([row]))
        mock_server_client.post.assert_not_awaited()

    async def test_run_examples_allows_several_servers_for_an_agent_no_row_routes_by(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Twin servers for one agent are valid; only rows that route by that agent need a single server."""
        row = {AGENT_REF_KEY_NAME: {"name": "my_agent"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        response = MagicMock()
        response.status = 200
        mock_server_client = MagicMock()
        mock_server_client.post = AsyncMock(return_value=response)
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                "my_agent": {"responses_api_agents": {"impl": {}}},
                "other_agent": {"responses_api_agents": {"impl": {}}},
                "my_environment_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "my_agent"}}}
                },
                "other_legacy_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "other_agent"}}}
                },
                "other_session_server": {
                    "environment_servers": {"single_agent_turn": {"agent_server": {"name": "other_agent"}}}
                },
            }
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "setup_server_client_utils",
            lambda *args, **kwargs: mock_server_client,
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"response": {}})
        )

        await next(RolloutCollectionHelper().run_examples([row]))

        assert mock_server_client.post.await_args.kwargs["server_name"] == "my_environment_server"

    @pytest.mark.parametrize("tracing", [False, True])
    async def test_run_examples_with_metadata_carries_rollout_latency_alongside_result(
        self, monkeypatch: pytest.MonkeyPatch, tracing: bool
    ) -> None:
        """Internal callers get the timing via _CompletedRollout, never through the result dict."""
        row = {AGENT_REF_KEY_NAME: {"name": "my_agent"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        response = MagicMock()
        response.status = 200

        mock_server_client = MagicMock()
        mock_server_client.post = AsyncMock(return_value=response)
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                "my_agent": {"responses_api_agents": {"impl": {}}},
                "my_environment_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "my_agent"}}}
                },
            }
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "setup_server_client_utils",
            lambda *args, **kwargs: mock_server_client,
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"response": {}})
        )

        span_context = object()
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_span_group_enabled", lambda _: tracing)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_trace_exporter_active", lambda: tracing)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "_dispatch_span", lambda *args, **kwargs: nullcontext(span_context)
        )
        completed = await next(RolloutCollectionHelper()._run_examples_with_metadata([row], retry_requests=False))

        assert completed.row is row
        assert completed.result == {"response": {}}
        assert isinstance(completed.rollout_latency_ms, float)
        assert completed.rollout_latency_ms >= 0
        assert completed.dispatch_span_context is (span_context if tracing else None)
        assert mock_server_client.post.call_args.kwargs["_resend_after_disconnect"] is False

    async def test_run_from_config_does_not_route_failures_unless_asked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """Dropping failed rollouts shrinks the denominator, so it never happens unasked."""
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}}) + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(500)))

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            disable_health_check=True,
        )

        with pytest.raises(ClientResponseError):
            await RolloutCollectionHelper().run_from_config(config)

        rows = [orjson.loads(line) for line in _failures_path_for(output_jsonl_fpath).read_bytes().splitlines()]
        assert rows and all(is_omitted_rollout_row(row) for row in rows)

    async def test_run_from_config_reports_rollouts_dropped_by_the_agent_with_routing_off(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        empty_global_config: MagicMock,
    ) -> None:
        """Agents route their own failures whatever this flag says, so those are announced too."""
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "\n".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my agent name"}, "x": i})
                for i in range(2)
            )
            + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                assert kwargs["route_failures_to_sidecar"] is False
                futures = []
                for example in examples:
                    future = Future()
                    scored = {"reward": 1.0}
                    judge_failed = {"reward": 0.0, NG_FAILURE_CLASS_KEY: "judge_failed", "failure_reason": "judge 503"}
                    future.set_result(
                        _CompletedRollout(
                            row=example,
                            result=scored if example["x"] == 0 else judge_failed,
                            rollout_latency_ms=None,
                        )
                    )
                    futures.append(future)
                return futures

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                return None

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            disable_health_check=True,
        )
        await Helper().run_from_config(config)

        printed = capsys.readouterr().out
        assert "route_failures_to_sidecar is on" not in printed
        assert printed.count("rollout dropped from the score") == 1
        assert "class=judge_failed" in printed
        assert "judge 503" in printed
        assert "Rollouts missing from the score: 1 of 2 materialized" in printed

    @pytest.mark.parametrize("count_failures_as_zero", [False, True])
    async def test_run_from_config_reports_coverage_against_the_materialized_input_on_resume(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        empty_global_config: MagicMock,
        count_failures_as_zero: bool,
    ) -> None:
        """A resumed hop dispatches little and can still be missing rollouts from earlier hops."""
        output_jsonl_fpath = tmp_path / "output.jsonl"
        materialized_fpath = tmp_path / "output_materialized_inputs.jsonl"
        rows = [
            {
                "responses_create_params": {"input": []},
                AGENT_REF_KEY_NAME: {"name": "my agent name"},
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for task_index in range(3)
        ]
        materialized_fpath.write_bytes(b"\n".join(orjson.dumps(row) for row in rows) + b"\n")
        # Two rollouts are already scored, and the third is out of attempts, so this hop runs nothing.
        output_jsonl_fpath.write_bytes(b"\n".join(orjson.dumps({**row, "reward": 1.0}) for row in rows[:2]) + b"\n")
        _failures_path_for(output_jsonl_fpath).write_bytes(
            orjson.dumps({**rows[2], NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS, NG_TERMINAL_KEY: True})
            + b"\n"
        )

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                assert examples == []
                return []

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                return None

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(output_jsonl_fpath),
            resume_from_cache=True,
            allow_unsafe_resume=True,
            disable_health_check=True,
            require_complete=True,
            count_failure_classes_as_zero=[AGENT_RUN_ERROR_FAILURE_CLASS] if count_failures_as_zero else [],
        )
        with pytest.raises(RuntimeError, match="EVAL FAILED: 2/3 samples completed"):
            await Helper().run_from_config(config)

        printed = capsys.readouterr().out
        # The run is rejected before it counts anything: no score, whatever would have been counted as zero.
        assert "Not computing aggregate metrics: the run is incomplete" in printed
        assert "Counting 1 failure row(s) as scored zeros" not in printed
        if not count_failures_as_zero:
            assert "Rollouts missing from the score: 1 of 3 materialized" in printed
            assert "Metrics cover: 2 of 3 rollouts" in printed

    async def test_run_from_config_resume_progress_counts_only_dispatched_rollouts(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        empty_global_config: MagicMock,
    ) -> None:
        output_fpath = tmp_path / "output.jsonl"
        materialized_fpath = tmp_path / "output_materialized_inputs.jsonl"
        rows = [
            {
                "responses_create_params": {"input": []},
                AGENT_REF_KEY_NAME: {"name": "my agent name"},
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for task_index in range(2)
        ]
        materialized_fpath.write_bytes(b"\n".join(orjson.dumps(row) for row in rows) + b"\n")
        output_fpath.write_bytes(orjson.dumps({**rows[0], "reward": 1.0}) + b"\n")

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                assert len(examples) == 1
                assert examples[0][TASK_INDEX_KEY_NAME] == 1
                future = Future()
                future.set_result(
                    _CompletedRollout(
                        row=examples[0],
                        result={"reward": 1.0},
                        rollout_latency_ms=None,
                    )
                )
                return [future]

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                return None

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(output_fpath),
            resume_from_cache=True,
            allow_unsafe_resume=True,
            disable_health_check=True,
        )

        await Helper().run_from_config(config)

        printed = capsys.readouterr().out
        assert "Finished 1 / 1 rollouts (100%)" in printed
        assert "200%" not in printed

    def test_preprocess_rows_with_prompt_config(self, tmp_path: Path) -> None:
        """prompt_config builds responses_create_params.input from template."""
        prompt_path = tmp_path / "prompt.yaml"
        prompt_path.write_text(yaml.dump({"system": "You are a math tutor.", "user": "Solve: {question}"}))

        fpath = tmp_path / "input.jsonl"
        rows = [
            {"question": "What is 2+2?", "expected_answer": "4"},
            {"question": "What is 3*5?", "expected_answer": "15"},
        ]
        fpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            prompt_config=str(prompt_path),
            num_repeats=1,
        )

        result = RolloutCollectionHelper._preprocess_rows_from_config(None, config)

        assert len(result) == 2
        assert result[0]["responses_create_params"]["input"] == [
            {"role": "system", "content": "You are a math tutor."},
            {"role": "user", "content": "Solve: What is 2+2?"},
        ]
        assert result[0]["expected_answer"] == "4"
        assert result[1]["responses_create_params"]["input"][1]["content"] == "Solve: What is 3*5?"

    def test_preprocess_rows_prompt_config_rejects_prebaked(self, tmp_path: Path) -> None:
        """prompt_config raises when rows already have responses_create_params.input."""
        prompt_path = tmp_path / "prompt.yaml"
        prompt_path.write_text(yaml.dump({"user": "{question}"}))

        fpath = tmp_path / "input.jsonl"
        rows = [{"question": "test", "responses_create_params": {"input": [{"role": "user", "content": "baked"}]}}]
        fpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            prompt_config=str(prompt_path),
        )

        with pytest.raises(ValueError, match="mutually exclusive"):
            RolloutCollectionHelper._preprocess_rows_from_config(None, config)

    def test_preprocess_rows_missing_input_raises_config_error(self, tmp_path: Path) -> None:
        """A non-existent input file fails with a clean ConfigPathNotFoundError, not a raw FileNotFoundError."""
        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(tmp_path / "does_not_exist.jsonl"),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        )

        with pytest.raises(ConfigPathNotFoundError, match="does_not_exist.jsonl.*--input"):
            RolloutCollectionHelper._preprocess_rows_from_config(None, config)

    @pytest.mark.parametrize("layout", ["aabbcc", "abcabc"])
    def test_preprocess_rows_limit_counts_tasks_not_baked_repeats(self, tmp_path: Path, layout: str) -> None:
        """A prepared benchmark writes each task num_repeats times; limit keeps the first N tasks with every copy."""
        questions = {name: {"responses_create_params": {"input": f"question {name}"}} for name in "abc"}
        fpath = tmp_path / "input.jsonl"
        fpath.write_text("".join(json.dumps(questions[name]) + "\n" for name in layout))

        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            limit=2,
        )

        result = RolloutCollectionHelper._preprocess_rows_from_config(None, config)

        assert sorted((row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) for row in result) == [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
        ]
        assert {row["responses_create_params"]["input"] for row in result} == {"question a", "question b"}

    def test_preprocess_rows_limit_logs_tasks_and_resulting_rows(self, tmp_path: Path, capsys) -> None:
        """The --limit line names the tasks kept and the rows they become, since operators read --limit as rows."""
        fpath = tmp_path / "input.jsonl"
        fpath.write_text(
            "".join(json.dumps({"responses_create_params": {"input": f"question {name}"}}) + "\n" for name in "aabbcc")
        )
        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            limit=2,
            num_repeats=3,
        )

        result = RolloutCollectionHelper._preprocess_rows_from_config(None, config)

        # Two tasks, each saved twice and repeated three times.
        assert len(result) == 12
        assert "Limiting to 2 tasks (12 rows with their repeats); --limit=2 counts tasks" in capsys.readouterr().out

    def test_preprocess_rows_prompt_config_preserves_rcp_fields(self, tmp_path: Path) -> None:
        """prompt_config preserves other responses_create_params fields like tools."""
        prompt_path = tmp_path / "prompt.yaml"
        prompt_path.write_text(yaml.dump({"user": "{question}"}))

        fpath = tmp_path / "input.jsonl"
        rows = [{"question": "test", "responses_create_params": {"tools": [{"type": "function", "name": "calc"}]}}]
        fpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            prompt_config=str(prompt_path),
            num_repeats=1,
        )

        result = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert result[0]["responses_create_params"]["tools"] == [{"type": "function", "name": "calc"}]
        assert result[0]["responses_create_params"]["input"] == [{"role": "user", "content": "test"}]

    def test_preprocess_rows_from_config(self, tmp_path: Path) -> None:
        fpath = tmp_path / "input.jsonl"
        samples = [json.dumps({"responses_create_params": {"input": []}, "x": i}) for i in range(10)]
        fpath.write_text("\n".join(samples) + "\n")

        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath="abcd",
            limit=3,
            num_repeats=2,
            num_repeats_add_seed=True,
            num_samples_in_parallel=None,
            responses_create_params=dict(temperature=0.1),
        )

        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert rows == [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 0}'},
                    "temperature": 0.1,
                },
                "x": 0,
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 1,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 1}'},
                    "temperature": 0.1,
                },
                "x": 0,
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 0,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 0}'},
                    "temperature": 0.1,
                },
                "x": 1,
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 1,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 1}'},
                    "temperature": 0.1,
                },
                "x": 1,
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 2,
                "_ng_rollout_index": 0,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 0}'},
                    "temperature": 0.1,
                },
                "x": 2,
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 2,
                "_ng_rollout_index": 1,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 1}'},
                    "temperature": 0.1,
                },
                "x": 2,
                "agent_ref": {"name": "my_agent"},
            },
        ]

    def test_preprocess_rows_stamps_skills_ref(self, tmp_path: Path) -> None:
        """skills.path is a run-level knob: each row is stamped with skills_ref (path + hash +
        metadata) without the source dataset carrying any skills field."""
        skills_dir = tmp_path / "variant_a"
        skill = skills_dir / "cot_enhanced"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: cot_enhanced\ndescription: Think step by step.\n---\n# Body\n")

        fpath = tmp_path / "input.jsonl"
        samples = [json.dumps({"responses_create_params": {"input": []}, "x": i}) for i in range(2)]
        fpath.write_text("\n".join(samples) + "\n")

        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            skills={"path": str(skills_dir)},
        )

        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)

        assert len(rows) == 2
        for row in rows:
            skills_ref = row["skills_ref"]
            assert skills_ref["path"] == str(skills_dir)
            assert len(skills_ref["hash"]) == 12
            assert [s["name"] for s in skills_ref["skills"]] == ["cot_enhanced"]
            assert skills_ref["skills"][0]["description"] == "Think step by step."

    def test_preprocess_rows_no_skills_leaves_rows_clean(self, tmp_path: Path) -> None:
        fpath = tmp_path / "input.jsonl"
        fpath.write_text(json.dumps({"responses_create_params": {"input": []}}) + "\n")
        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        )
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert "skills_ref" not in rows[0]

    def test_skills_ref_survives_resume_from_cache(self, tmp_path: Path) -> None:
        """skills_ref is stamped once at preprocess, persisted to materialized inputs, and
        re-read onto already-done rows on resume -- even after the source skill dir is gone.
        Identity is byte-for-byte from the materialized cache, not recomputed at resume."""
        import shutil

        skills_dir = tmp_path / "variant_a"
        skill = skills_dir / "cot_enhanced"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: cot_enhanced\ndescription: Think step by step.\n---\n# Body\n")

        fpath = tmp_path / "input.jsonl"
        samples = [json.dumps({"responses_create_params": {"input": []}, "x": i}) for i in range(2)]
        fpath.write_text("\n".join(samples) + "\n")

        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            skills={"path": str(skills_dir)},
            resume_from_cache=True,
        )

        # Preprocess stamps skills_ref, then we persist exactly what a prior run would have written.
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        stamped_skills_ref = rows[0]["skills_ref"]
        config.materialized_jsonl_fpath.write_bytes(b"\n".join(orjson.dumps(r) for r in rows) + b"\n")

        # Only the first task's rollout is "done" in the main output jsonl.
        done = {k: rows[0][k] for k in (TASK_INDEX_KEY_NAME, ROLLOUT_INDEX_KEY_NAME)} | {"reward": 1.0}
        Path(config.output_jsonl_fpath).write_bytes(orjson.dumps(done) + b"\n")

        # The source skill dir disappears before resume (e.g. an optimizer overwrote /tmp).
        shutil.rmtree(skills_dir)

        input_rows, resumed_rows, _results, _result_strs = RolloutCollectionHelper()._load_from_cache(config)

        # The already-done row carries the original skills_ref read back from the cache.
        assert resumed_rows[0]["skills_ref"] == stamped_skills_ref
        # And the still-to-run rows do too, so the second pass stamps results identically.
        assert all(r["skills_ref"] == stamped_skills_ref for r in input_rows)

    def test_a_dataset_row_whose_rollout_id_names_an_attempt_is_rejected_when_the_input_loads(
        self, tmp_path: Path
    ) -> None:
        fpath = tmp_path / "input.jsonl"
        rows = [
            {"responses_create_params": {"input": []}, "_ng_rollout_id": rollout_id}
            for rollout_id in ("job", "job-a2")
        ]
        fpath.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
        config = RolloutCollectionConfig(
            agent_name="my_agent", input_jsonl_fpath=str(fpath), output_jsonl_fpath=str(tmp_path / "out.jsonl")
        )

        with pytest.raises(
            ConfigError, match=r"line 2 .*'job-a2'.*reserved suffix '-a<N>'.*attempt 2 of rollout 'job'"
        ):
            RolloutCollectionHelper._preprocess_rows_from_config(None, config)

    def _resume_retry(self, tmp_path: Path, rollout_id: str) -> RolloutCollectionConfig:
        """Leave a run whose one row failed once, so a resume retries it as its next attempt."""
        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            resume_from_cache=True,
        )
        identity = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, AGENT_REF_KEY_NAME: {"name": "my_agent"}}
        # The run that wrote these inputs predates the check at input load.
        row = {"responses_create_params": {"input": []}, "_ng_rollout_id": rollout_id, **identity}
        config.materialized_jsonl_fpath.write_bytes(orjson.dumps(row) + b"\n")
        Path(config.output_jsonl_fpath).write_bytes(b"")
        _failures_path_for(Path(config.output_jsonl_fpath)).write_bytes(orjson.dumps(identity) + b"\n")
        return config

    def test_a_resume_retry_of_a_row_whose_rollout_id_names_an_attempt_fails_when_the_input_loads(
        self, tmp_path: Path
    ) -> None:
        config = self._resume_retry(tmp_path, "job-a2")

        # Without the check, the retry stamps attempt 1 on it, and its /run fails mid-run.
        with pytest.raises(ConfigError, match=r"line 1 .*'job-a2'.*reserved suffix '-a<N>'"):
            RolloutCollectionHelper()._load_from_cache(config)

    def test_a_resume_retry_of_a_plain_explicit_rollout_id_runs_as_its_next_attempt(self, tmp_path: Path) -> None:
        config = self._resume_retry(tmp_path, "job")

        (retried,), _rows, _results, _result_strs = RolloutCollectionHelper()._load_from_cache(config)

        assert retried[ATTEMPT_INDEX_KEY_NAME] == 1
        assert maybe_rollout_id_from_run_body(retried) == "job-a1"

    def test_preprocess_rows_num_repeats_add_seed_passes_pydantic_validation(self, tmp_path: Path) -> None:
        """Rows emitted with num_repeats_add_seed=True must round-trip through the strict
        NeMoGymResponseCreateParamsNonStreaming schema (extra='forbid'). Seed is passed via
        metadata.extra_body so it doesn't violate the OpenAI Responses schema."""
        fpath = tmp_path / "input.jsonl"
        samples = [json.dumps({"responses_create_params": {"input": []}, "x": i}) for i in range(2)]
        fpath.write_text("\n".join(samples) + "\n")

        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            num_repeats=3,
            num_repeats_add_seed=True,
        )

        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)

        assert len(rows) == 6
        seeds_seen = []
        for row in rows:
            rcp = row["responses_create_params"]
            # seed lives in metadata.extra_body, not at the top level
            assert "seed" not in rcp
            extra_body = json.loads(rcp["metadata"]["extra_body"])
            seeds_seen.append(extra_body["seed"])
            # Must still pass the strict schema validation
            NeMoGymResponseCreateParamsNonStreaming.model_validate(rcp)
        # Seeds should track rollout index within each task (0, 1, 2 per task).
        assert seeds_seen == [0, 1, 2, 0, 1, 2]

    def test_preprocess_rows_num_repeats_add_seed_dict_seeds_only_selected_agents(self, tmp_path: Path) -> None:
        fpath = tmp_path / "input.jsonl"
        samples = [
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "apex"}}),
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "other"}}),
        ]
        fpath.write_text("\n".join(samples) + "\n")
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            num_repeats={"apex": 3, "_default": 1},
            num_repeats_add_seed={"apex": True, "_default": False},
        )

        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)

        apex_rows = [row for row in rows if row[AGENT_REF_KEY_NAME]["name"] == "apex"]
        other_rows = [row for row in rows if row[AGENT_REF_KEY_NAME]["name"] == "other"]
        assert [json.loads(row["responses_create_params"]["metadata"]["extra_body"])["seed"] for row in apex_rows] == [
            0,
            1,
            2,
        ]
        assert len(other_rows) == 1
        assert "metadata" not in other_rows[0]["responses_create_params"]

    def test_preprocess_rows_num_repeats_add_seed_prefers_dispatched_agent(self, tmp_path: Path) -> None:
        fpath = tmp_path / "input.jsonl"
        fpath.write_text(json.dumps({"responses_create_params": {"input": []}, "task_source": "source_agent"}) + "\n")
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            agent_map={"source_agent": "target_agent"},
            num_repeats=2,
            num_repeats_add_seed={"target_agent": True, "source_agent": False},
        )

        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)

        assert [row[AGENT_REF_KEY_NAME]["name"] for row in rows] == ["target_agent", "target_agent"]
        assert [json.loads(row["responses_create_params"]["metadata"]["extra_body"])["seed"] for row in rows] == [0, 1]

    def test_preprocess_rows_num_repeats_add_seed_does_not_leak_across_fan_out(self, tmp_path: Path) -> None:
        fpath = tmp_path / "input.jsonl"
        fpath.write_text(
            json.dumps(
                {
                    "responses_create_params": {"input": [], "metadata": {"trace": "original"}},
                    "task_source": "source_agent",
                }
            )
            + "\n"
        )
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            fan_out={"source_agent": ["seeded_agent", "unseeded_agent"]},
            num_repeats_add_seed={"seeded_agent": True, "unseeded_agent": False},
        )

        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)

        seeded_row, unseeded_row = rows
        assert json.loads(seeded_row["responses_create_params"]["metadata"]["extra_body"])["seed"] == 0
        assert unseeded_row["responses_create_params"]["metadata"] == {"trace": "original"}

    def test_preprocess_rows_num_repeats_add_seed_dict_requires_complete_policy(self, tmp_path: Path) -> None:
        fpath = tmp_path / "input.jsonl"
        samples = [
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "alpha"}}),
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "beta"}}),
        ]
        fpath.write_text("\n".join(samples) + "\n")
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            num_repeats_add_seed={"alpha": True},
        )

        with pytest.raises(ValueError, match="num_repeats_add_seed dict") as exc_info:
            RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert "beta" in str(exc_info.value)

    def test_preprocess_rows_num_repeats_add_seed_dict_unknown_agent_warns(self, tmp_path: Path) -> None:
        fpath = tmp_path / "input.jsonl"
        fpath.write_text(json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "alpha"}}) + "\n")
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            num_repeats_add_seed={"alpha": True, "alpah_typo": False},
        )

        with pytest.warns(UserWarning, match="alpah_typo"):
            rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert len(rows) == 1

    def test_preprocess_examples_seeds_preserve_existing_metadata(self) -> None:
        examples = [
            {
                "agent_ref": {"name": "my_agent"},
                "responses_create_params": {
                    "input": [{"role": "user", "content": "Say hello."}],
                    "metadata": {"source": "example", "extra_body": '{"top_k": 10, "seed": 99}'},
                },
            }
        ]
        original = deepcopy(examples)

        rows = RolloutCollectionHelper().preprocess_examples(examples, num_repeats=3, num_repeats_add_seed=True)

        params = [
            NeMoGymResponseCreateParamsNonStreaming.model_validate(row["responses_create_params"]) for row in rows
        ]
        assert [json.loads(param.metadata["extra_body"]) for param in params] == [
            {"top_k": 10, "seed": seed} for seed in range(3)
        ]
        assert [param.metadata["source"] for param in params] == ["example"] * 3
        assert examples == original

    def test_preprocess_rows_num_repeats_dict_form(self, tmp_path: Path) -> None:
        """Dict-form num_repeats applies the per-agent value to each row."""
        fpath = tmp_path / "input.jsonl"
        samples = [
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "alpha"}, "x": 0}),
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "beta"}, "x": 1}),
        ]
        fpath.write_text("\n".join(samples) + "\n")

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            num_repeats={"alpha": 2, "beta": 4},
        )

        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)

        per_agent_counts = Counter(row[AGENT_REF_KEY_NAME]["name"] for row in rows)
        assert per_agent_counts == Counter({"alpha": 2, "beta": 4})
        assert [r[ROLLOUT_INDEX_KEY_NAME] for r in rows if r[AGENT_REF_KEY_NAME]["name"] == "alpha"] == [0, 1]
        assert [r[ROLLOUT_INDEX_KEY_NAME] for r in rows if r[AGENT_REF_KEY_NAME]["name"] == "beta"] == [0, 1, 2, 3]

    def test_preprocess_rows_interleave_repeats(self, tmp_path: Path) -> None:
        """interleave_repeats dispatches round by round: every task's first repeat, then every second one."""
        fpath = tmp_path / "input.jsonl"
        samples = [
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "alpha"}, "x": i})
            for i in range(3)
        ]
        fpath.write_text("\n".join(samples) + "\n")

        def order(interleave: bool) -> list:
            config = RolloutCollectionConfig(
                input_jsonl_fpath=str(fpath),
                output_jsonl_fpath=str(tmp_path / "out.jsonl"),
                num_repeats=2,
                interleave_repeats=interleave,
            )
            rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
            return [(r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]) for r in rows]

        assert order(False) == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
        assert order(True) == [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]

    def test_preprocess_rows_num_repeats_dict_with_default(self, tmp_path: Path) -> None:
        """`_default` key acts as the fallback for agents not explicitly listed."""
        fpath = tmp_path / "input.jsonl"
        samples = [
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "alpha"}, "x": 0}),
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "beta"}, "x": 1}),
        ]
        fpath.write_text("\n".join(samples) + "\n")

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            num_repeats={"alpha": 3, "_default": 1},
        )

        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)

        per_agent_counts = Counter(row[AGENT_REF_KEY_NAME]["name"] for row in rows)
        assert per_agent_counts == Counter({"alpha": 3, "beta": 1})

    def test_preprocess_rows_num_repeats_dict_raises_on_missing_agent_no_default(self, tmp_path: Path) -> None:
        """Dict form without `_default` raises if a row's agent is unlisted, and reports ALL
        missing agents in one error so the user can fix them in one pass."""
        fpath = tmp_path / "input.jsonl"
        samples = [
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "alpha"}, "x": 0}),
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "beta"}, "x": 1}),
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "gamma"}, "x": 2}),
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "beta"}, "x": 3}),
        ]
        fpath.write_text("\n".join(samples) + "\n")

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            num_repeats={"alpha": 2},
        )

        with pytest.raises(ValueError) as exc_info:
            RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        msg = str(exc_info.value)
        # All missing agents reported in one shot, deduped:
        assert "'beta'" in msg
        assert "'gamma'" in msg

    @pytest.mark.parametrize("bad_value", [0, -1])
    def test_preprocess_rows_num_repeats_rejects_zero_or_negative(self, tmp_path: Path, bad_value: int) -> None:
        # int form
        with pytest.raises(ValueError, match="num_repeats"):
            RolloutCollectionConfig(
                agent_name="my_agent",
                input_jsonl_fpath=str(tmp_path / "in.jsonl"),
                output_jsonl_fpath=str(tmp_path / "out.jsonl"),
                num_repeats=bad_value,
            )
        # dict form
        with pytest.raises(ValueError, match="num_repeats dict"):
            RolloutCollectionConfig(
                agent_name="my_agent",
                input_jsonl_fpath=str(tmp_path / "in.jsonl"),
                output_jsonl_fpath=str(tmp_path / "out.jsonl"),
                num_repeats={"alpha": bad_value},
            )

    def test_num_repeats_null_coerces_to_one(self, tmp_path: Path) -> None:
        # `--num-repeats null` (None) restores the pre-#1356 default of 1.
        config = RolloutCollectionConfig(
            agent_name="my_agent",
            input_jsonl_fpath=str(tmp_path / "in.jsonl"),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            num_repeats=None,
        )
        assert config.num_repeats == 1

    def test_preprocess_rows_num_repeats_dict_unknown_agent_warns(self, tmp_path: Path) -> None:
        """An agent listed in the dict that never appears in input rows warns (likely typo)."""
        fpath = tmp_path / "input.jsonl"
        samples = [json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "alpha"}, "x": 0})]
        fpath.write_text("\n".join(samples) + "\n")

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            num_repeats={"alpha": 2, "alpah_typo": 3},
        )

        with pytest.warns(UserWarning, match="alpah_typo"):
            rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert len(rows) == 2

    async def test_run_from_config_dispatch_setup_failure_closes_artifacts(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
    ) -> None:
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "agent"}}) + "\n"
        )
        output_fpath = tmp_path / "output.jsonl"
        failures_fpath = _failures_path_for(output_fpath)
        upload_spool_fpath = output_fpath.with_suffix(".jsonl.upload.tmp")
        tracked_paths = {output_fpath, failures_fpath, upload_spool_fpath}
        opened_files = []
        original_open = Path.open

        def tracked_open(path: Path, *args, **kwargs):
            file = original_open(path, *args, **kwargs)
            if path in tracked_paths:
                opened_files.append(file)
            return file

        monkeypatch.setattr(Path, "open", tracked_open)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_exporters", lambda: [object()])

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, *args, **kwargs):
                raise ValueError("dispatch validation failed")

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            retain_results_in_memory=False,
            upload_rollouts=True,
            disable_aggregation=True,
            disable_health_check=True,
        )

        with pytest.raises(ValueError, match="dispatch validation failed"):
            await Helper().run_from_config(config)

        assert len(opened_files) == 3
        assert all(file.closed for file in opened_files)
        assert not upload_spool_fpath.exists()

    @pytest.mark.parametrize("window", [None, 3])
    @pytest.mark.parametrize("timing_report", [False, True])
    async def test_run_from_config_processing_failure_cancels_resident_tasks(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        window: int | None,
        timing_report: bool,
        capsys: pytest.CaptureFixture,
    ) -> None:
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        offered = 12
        started: set[int] = set()
        cancelled: set[int] = set()
        release_first = asyncio.Event()

        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            "\n".join(
                json.dumps(
                    {
                        "responses_create_params": {"input": []},
                        AGENT_REF_KEY_NAME: {"name": "agent"},
                        "case": i,
                    }
                )
                for i in range(offered)
            )
            + "\n"
        )

        class Helper(RolloutCollectionHelper):
            async def _post(self, row, semaphore=None, *, route_failures_to_sidecar=False):
                del semaphore, route_failures_to_sidecar
                case = row["case"]
                started.add(case)
                try:
                    if case == 0:
                        await release_first.wait()
                        return _CompletedRollout(
                            row=row,
                            result={"reward": 1.0, "not_serializable": object()},
                            rollout_latency_ms=None,
                        )

                    await asyncio.Event().wait()
                    raise AssertionError("unreachable")
                except asyncio.CancelledError:
                    cancelled.add(case)
                    raise

            def _run_examples_with_metadata(
                self,
                examples,
                semaphore=None,
                *,
                route_failures_to_sidecar=False,
                max_resident_tasks=None,
                **kwargs,
            ):
                awaitables = map(
                    lambda row: self._post(
                        row,
                        semaphore,
                        route_failures_to_sidecar=route_failures_to_sidecar,
                    ),
                    examples,
                )
                if max_resident_tasks is None:
                    return nemo_gym.rollouts.rollout_collection._EagerCompletionIterator(
                        awaitables, total=len(examples)
                    )
                return nemo_gym.rollouts.rollout_collection._BoundedCompletionIterator(
                    awaitables,
                    max_resident_tasks=max_resident_tasks,
                    total=len(examples),
                )

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            max_resident_rollout_tasks=window,
            dispatch_start_report_within_s=60 if timing_report else None,
            disable_aggregation=True,
            disable_health_check=True,
            upload_rollouts=True,
        )

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_exporters", lambda: [object()])
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "export_rollouts",
            lambda rows: pytest.fail("collection failure must prevent upload"),
        )

        async def release_after_window_is_resident():
            while len(started) < (window or offered):
                await asyncio.sleep(0)
            release_first.set()

        releaser = asyncio.create_task(release_after_window_is_resident())
        try:
            with pytest.raises(TypeError):
                await asyncio.wait_for(Helper().run_from_config(config), timeout=5)
        finally:
            releaser.cancel()

        assert 0 in started
        assert len(started) <= (window + 1 if window else offered)
        assert cancelled == started - {0}
        assert len(started) < offered if window else len(started) == offered
        assert not (tmp_path / "output.jsonl.upload.tmp").exists()
        assert signal.getsignal(signal.SIGTERM) == previous_sigterm
        assert ("Run timing summary" in capsys.readouterr().out) == timing_report

    async def test_run_from_config_non_retaining_resume_counts_cached_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        output_path = tmp_path / "output.jsonl"
        rows = [
            {
                "responses_create_params": {"input": []},
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                TASK_INDEX_KEY_NAME: i,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "x": i,
            }
            for i in range(3)
        ]
        materialized_path = tmp_path / "output_materialized_inputs.jsonl"
        materialized_path.write_bytes(b"\n".join(orjson.dumps(row) for row in rows) + b"\n")
        output_path.write_bytes(orjson.dumps({**rows[0], "reward": 1.0}) + b"\n")
        failure_path = _failures_path_for(output_path)
        failure_path.write_bytes(
            orjson.dumps(
                {
                    **rows[1],
                    NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS,
                    NG_TERMINAL_KEY: True,
                }
            )
            + b"\n"
        )

        dispatched = []
        aggregated = []

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                dispatched.append(json["x"])
                return FakeResponse(200, {"reward": 1.0, "response": {}})
            aggregated.extend(dict(row) for row in json.verify_responses)
            return FakeResponse(200, compute_aggregate_metrics(aggregated).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(output_path),
            resume_from_cache=True,
            allow_unsafe_resume=True,
            retain_results_in_memory=False,
            route_failures_to_sidecar=True,
            count_failure_classes_as_zero=[AGENT_RUN_ERROR_FAILURE_CLASS],
            disable_health_check=True,
        )

        assert await RolloutCollectionHelper().run_from_config(config) == []
        assert dispatched == [2]
        assert sorted(row[TASK_INDEX_KEY_NAME] for row in aggregated) == [0, 1, 2]
        assert sorted(row["reward"] for row in aggregated) == [0.0, 1.0, 1.0]
        assert [orjson.loads(line)[TASK_INDEX_KEY_NAME] for line in output_path.read_bytes().splitlines()] == [0, 2]
        assert failure_path.read_bytes().splitlines() == [
            orjson.dumps(
                {
                    **rows[1],
                    NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS,
                    NG_TERMINAL_KEY: True,
                }
            )
        ]

    async def test_run_from_config_never_exceeds_resident_rollout_task_bound(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        offered, window = 64, 4
        baseline = len(asyncio.all_tasks())
        peak_resident = 0

        class Response:
            status = 200
            ok = True

            def release(self) -> None:
                pass

        async def post(*, json, **kwargs):
            nonlocal peak_resident
            peak_resident = max(peak_resident, len(asyncio.all_tasks()) - baseline)
            for _ in range(json["i"] % 3):
                await asyncio.sleep(0)
            return Response()

        client = MagicMock()
        client.post = post
        client.global_config_dict = OmegaConf.create(
            {
                "agent": {"responses_api_agents": {"impl": {}}},
                "environment": {"environment_servers": {"legacy_agent": {"agent_server": {"name": "agent"}}}},
            }
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "setup_server_client_utils", lambda *a, **k: client)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_response_json",
            AsyncMock(side_effect=lambda response: {"reward": 1.0, "response": {}}),
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_global_config_dict", lambda: {})

        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            "\n".join(
                json.dumps(
                    {
                        "responses_create_params": {"input": []},
                        AGENT_REF_KEY_NAME: {"name": "agent"},
                        "i": i,
                    }
                )
                for i in range(offered)
            )
            + "\n"
        )
        output_fpath = tmp_path / "output.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            max_resident_rollout_tasks=window,
            disable_aggregation=True,
            disable_health_check=True,
            dispatch_reservation_interval_s=0.0,
        )

        results = await asyncio.wait_for(RolloutCollectionHelper().run_from_config(config), timeout=10)
        assert len(results) == offered
        assert len(output_fpath.read_bytes().splitlines()) == offered
        assert peak_resident == window

    @pytest.mark.parametrize("retain", [True, False])
    @pytest.mark.parametrize("with_batch_manifest", [True, False])
    async def test_run_from_config_releases_completed_results(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        retain: bool,
        with_batch_manifest: bool,
    ) -> None:
        offered = 16
        produced = []
        peak_live_completed = 0

        class TrackedResult(dict):
            pass

        class Response:
            status = 200
            ok = True

            def release(self) -> None:
                pass

        async def post(*, json, **kwargs):
            nonlocal peak_live_completed
            gc.collect()
            peak_live_completed = max(
                peak_live_completed,
                sum(ref() is not None for ref in produced),
            )
            return Response()

        async def get_json(response):
            result = TrackedResult(reward=1.0, response={})
            produced.append(weakref.ref(result))
            return result

        client = MagicMock()
        client.post = post
        client.global_config_dict = OmegaConf.create(
            {
                "agent": {"responses_api_agents": {"impl": {}}},
                "environment": {"environment_servers": {"legacy_agent": {"agent_server": {"name": "agent"}}}},
            }
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "setup_server_client_utils",
            lambda *a, **k: client,
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_response_json", get_json)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_global_config_dict", lambda: {})

        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            "\n".join(
                json.dumps(
                    {
                        "responses_create_params": {"input": []},
                        AGENT_REF_KEY_NAME: {"name": "agent"},
                        TASK_SOURCE_KEY_NAME: "benchmark",
                        "i": i,
                    }
                )
                for i in range(offered)
            )
            + "\n"
        )
        output_fpath = tmp_path / "output.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            max_resident_rollout_tasks=1,
            retain_results_in_memory=retain,
            disable_aggregation=True,
            disable_health_check=True,
            dispatch_reservation_interval_s=0.0,
        )

        if with_batch_manifest:
            materialized_rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
            observed = observe_materialized_rows(materialized_rows)["agent"]
            manifest_fpath = tmp_path / "batch_manifest.json"
            manifest_fpath.write_bytes(
                orjson.dumps(
                    {
                        "schema_version": "1",
                        "members": {
                            "benchmark": {
                                "agent_name": "agent",
                                "task_sources": observed.task_sources,
                                "dataset_sha256": observed.dataset_sha256,
                                "expected_task_count": observed.task_count,
                                "expected_rollout_count": observed.rollout_count,
                                "repeat_policy": observed.repeat_policy.model_dump(),
                                "resolved_recipe_sha256": "a" * 64,
                                "metric_keys": ["mean/reward"],
                            }
                        },
                    }
                )
            )
            config.batch_manifest_fpath = str(manifest_fpath)

        results = await RolloutCollectionHelper().run_from_config(config)
        assert len(output_fpath.read_bytes().splitlines()) == offered
        if with_batch_manifest:
            status = orjson.loads((tmp_path / "batch_status.json").read_bytes())["members"]["agent"]
            assert status["completed_rollout_count"] == offered
            assert status["remaining_rollout_count"] == 0
            assert status["aggregation_status"] == "deferred"
        if retain:
            assert len(results) == offered
            assert peak_live_completed == offered - 1
        else:
            assert results == []
            assert peak_live_completed <= 1

    @pytest.mark.parametrize("record_omitted", [False, True], ids=["omitted unrecorded", "omitted recorded"])
    async def test_run_from_config_non_retaining_preserves_upload_semantics(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        record_omitted: bool,
    ) -> None:
        """The upload holds each result once, whether held in memory or spooled, and a sidecar row recorded for a
        rollout with no result adds nothing to it."""
        input_fpath = tmp_path / "input-upload.jsonl"
        input_fpath.write_text(
            "\n".join(
                json.dumps(
                    {
                        "responses_create_params": {"input": []},
                        AGENT_REF_KEY_NAME: {"name": "agent"},
                        "case": case,
                    }
                )
                for case in ("success", "failure", "no-persist")
            )
            + "\n"
        )

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                results_by_case = {
                    "success": {"reward": 1.0, "case": "success"},
                    "failure": {
                        "reward": 0.0,
                        "case": "failure",
                        NG_FAILURE_CLASS_KEY: "verify_failed",
                    },
                    "no-persist": {
                        "reward": 0.0,
                        "case": "no-persist",
                        NG_NO_PERSIST_KEY: True,
                    },
                }
                futures = []
                for row in examples:
                    future = Future()
                    future.set_result(
                        _CompletedRollout(
                            row=row,
                            result=results_by_case[row["case"]].copy(),
                            rollout_latency_ms=None,
                        )
                    )
                    futures.append(future)
                return futures

        exported: list[list[dict]] = []

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_exporters", lambda: [object()])
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "export_rollouts",
            lambda rows: exported.append(rows),
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "export_metrics", lambda *args, **kwargs: None)

        async def run(*, retain: bool, output_fpath: Path, resume: bool = False) -> list[dict]:
            config = RolloutCollectionConfig(
                input_jsonl_fpath=str(input_fpath),
                output_jsonl_fpath=str(output_fpath),
                retain_results_in_memory=retain,
                route_failures_to_sidecar=True,
                record_omitted_rollouts=record_omitted,
                disable_aggregation=True,
                disable_health_check=True,
                upload_rollouts=True,
                resume_from_cache=resume,
                allow_unsafe_resume=resume,
            )
            if resume:
                materialized_rows = [
                    {
                        "responses_create_params": {"input": []},
                        AGENT_REF_KEY_NAME: {"name": "agent"},
                        "case": case,
                        TASK_INDEX_KEY_NAME: task_index,
                        ROLLOUT_INDEX_KEY_NAME: 0,
                    }
                    for task_index, case in enumerate(("success", "failure", "no-persist"))
                ]
                config.materialized_jsonl_fpath.write_bytes(
                    b"\n".join(orjson.dumps(row) for row in materialized_rows) + b"\n"
                )
                output_fpath.write_bytes(
                    orjson.dumps(
                        {
                            **materialized_rows[0],
                            "reward": 1.0,
                        }
                    )
                    + b"\n"
                )
                if record_omitted:
                    # The row an earlier run recorded for the rollout that produced no result.
                    _failures_path_for(output_fpath).write_bytes(
                        orjson.dumps(
                            {**materialized_rows[2], NG_NO_PERSIST_KEY: True, NG_FAILURE_CLASS_KEY: KILL_SHAPED}
                        )
                        + b"\n"
                    )
            await Helper().run_from_config(config)
            assert len(exported) == 1
            records = exported.pop()
            for record in records:
                record.pop("_ng_run_id", None)
                if "_ng_failure_record" in record:
                    record["_ng_failure_record"].pop("run_id", None)
            return records

        retaining = await run(retain=True, output_fpath=tmp_path / "retaining-upload.jsonl")
        non_retaining = await run(retain=False, output_fpath=tmp_path / "non-retaining-upload.jsonl")

        assert non_retaining == retaining
        assert sorted(result[TASK_INDEX_KEY_NAME] for result in non_retaining) == [0, 1, 2]
        assert not (tmp_path / "non-retaining-upload.jsonl.upload.tmp").exists()
        assert [
            orjson.loads(line)["case"] for line in (tmp_path / "non-retaining-upload.jsonl").read_bytes().splitlines()
        ] == ["success"]

        retaining_resume = await run(
            retain=True,
            output_fpath=tmp_path / "retaining-resume-upload.jsonl",
            resume=True,
        )
        non_retaining_resume = await run(
            retain=False,
            output_fpath=tmp_path / "non-retaining-resume-upload.jsonl",
            resume=True,
        )

        assert non_retaining_resume == retaining_resume
        # A recorded interruption has no eligible retry cause. It stays out of the upload and is not run again.
        # Without that evidence, the missing rollout still runs; both upload implementations select the same rows.
        expected_cases = ["success", "failure"] if record_omitted else ["success", "failure", "no-persist"]
        assert [result["case"] for result in non_retaining_resume] == expected_cases

    async def test_run_from_config_non_retaining_preserves_artifacts_without_reloading_results(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
    ) -> None:
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            "\n".join(
                json.dumps(
                    {
                        "responses_create_params": {"input": []},
                        AGENT_REF_KEY_NAME: {"name": "my agent name"},
                        "case": case,
                    }
                )
                for case in ("success", "failure", "no-persist")
            )
            + "\n"
        )

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                results_by_case = {
                    "success": {"reward": 1.0, "case": "success"},
                    "failure": {
                        "reward": 0.0,
                        "case": "failure",
                        NG_FAILURE_CLASS_KEY: "verify_failed",
                    },
                    "no-persist": {
                        "reward": 0.0,
                        "case": "no-persist",
                        NG_NO_PERSIST_KEY: True,
                    },
                }
                futures = []
                for row in examples:
                    future = Future()
                    future.set_result(
                        _CompletedRollout(
                            row=row,
                            result=results_by_case[row["case"]].copy(),
                            rollout_latency_ms=None,
                        )
                    )
                    futures.append(future)
                return futures

        async def run(*, retain: bool, output_fpath: Path):
            config = RolloutCollectionConfig(
                input_jsonl_fpath=str(input_fpath),
                output_jsonl_fpath=str(output_fpath),
                retain_results_in_memory=retain,
                route_failures_to_sidecar=True,
                disable_aggregation=True,
                disable_health_check=True,
                upload_rollouts=False,
            )
            return await Helper().run_from_config(config)

        retaining_output = tmp_path / "retaining.jsonl"
        retaining_results = await run(retain=True, output_fpath=retaining_output)
        retaining_main = retaining_output.read_bytes()
        retaining_failures = _failures_path_for(retaining_output).read_bytes()

        def fail_if_reloaded(path: Path):
            raise AssertionError(f"artifact-only non-retaining run reloaded {path}")

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "_read_jsonl", fail_if_reloaded)

        non_retaining_output = tmp_path / "non-retaining.jsonl"
        non_retaining_results = await run(retain=False, output_fpath=non_retaining_output)

        assert sorted(result[TASK_INDEX_KEY_NAME] for result in retaining_results) == [0, 1, 2]
        assert non_retaining_results == []

        def without_run_id(data):
            records = [orjson.loads(line) for line in data.splitlines()]
            for record in records:
                record.pop("_ng_run_id")
                if "_ng_failure_record" in record:
                    record["_ng_failure_record"].pop("run_id")
            return records

        assert without_run_id(non_retaining_output.read_bytes()) == without_run_id(retaining_main)
        assert without_run_id(_failures_path_for(non_retaining_output).read_bytes()) == without_run_id(
            retaining_failures
        )

        main_rows = [orjson.loads(line) for line in retaining_main.splitlines()]
        failure_rows = [orjson.loads(line) for line in retaining_failures.splitlines()]
        assert [row["case"] for row in main_rows] == ["success"]
        assert [row[TASK_INDEX_KEY_NAME] for row in failure_rows] == [1, 2]
        assert failure_rows[1]["_ng_omitted"] is True
        assert failure_rows[0][NG_FAILURE_CLASS_KEY] == "verify_failed"
        assert b"no-persist" not in retaining_main
        assert failure_rows[1]["case"] == "no-persist"
        assert "reward" not in failure_rows[1] and "response" not in failure_rows[1]

    async def test_run_from_config_non_retaining_runs_aggregation_and_health(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
    ) -> None:
        import nemo_gym.rollouts.rollout_health

        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "agent"}}) + "\n"
        )
        output_fpath = tmp_path / "output.jsonl"
        aggregated = {}

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                future = Future()
                future.set_result(
                    _CompletedRollout(
                        row=examples[0],
                        result={"reward": 1.0, "case": "success"},
                        rollout_latency_ms=None,
                    )
                )
                return [future]

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                aggregated["results"] = results
                aggregated["rows"] = rows
                return None

        health_result = object()
        run_health_checks = MagicMock(return_value=health_result)
        format_health_report = MagicMock(return_value="health checks passed")
        monkeypatch.setattr(nemo_gym.rollouts.rollout_health, "run_health_checks", run_health_checks)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_health, "format_health_report", format_health_report)

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            retain_results_in_memory=False,
        )

        returned = await Helper().run_from_config(config)

        assert returned == []
        assert [result["case"] for result in aggregated["results"]] == ["success"]
        assert aggregated["rows"] == aggregated["results"]
        run_health_checks.assert_called_once_with(
            output_fpath,
            output_dir=output_fpath.parent,
            workers=None,
            ignored_checks=[],
            limits=RunHealthLimits(),
            run_coverage=[nemo_gym.rollouts.rollout_collection.RolloutStore.read(output_fpath).coverage()],
            model_call_capture_dirs=[],
        )
        format_health_report.assert_called_once_with(health_result)

    async def test_run_from_config_non_retaining_reads_artifacts_off_the_event_loop(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
    ) -> None:
        """The whole-artifact scans after collection leave the event loop free to run other tasks.

        The reloads that keep every row parse on the loop thread, which the `_read_jsonl` test covers.
        """
        ticks = 0

        async def tick() -> None:
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0)

        loop_advanced: dict[str, list[bool]] = defaultdict(list)

        def require_loop_progress(name: str, read):
            # The read waits for the ticker before it starts.
            # On the event loop thread the wait blocks the ticker, so it times out and records False.
            def wrapper(*args, **kwargs):
                start = ticks
                deadline = time.monotonic() + 2
                while ticks == start and time.monotonic() < deadline:
                    time.sleep(0.001)
                loop_advanced[name].append(ticks != start)
                return read(*args, **kwargs)

            return wrapper

        reads = (
            "_counted_failure_rows",
            "_missing_rollout_rows_counted_as_zero",
            "_fill_task_fields",
        )
        for name in reads:
            read = getattr(nemo_gym.rollouts.rollout_collection, name, None)
            if read is not None:
                monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, name, require_loop_progress(name, read))

        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_text(
            "".join(
                json.dumps(
                    {"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "agent"}, "subset": s}
                )
                + "\n"
                for s in ("a", "b", "c")
            )
        )
        output_fpath = tmp_path / "output.jsonl"
        aggregated = {}

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                # Task 0 succeeds and reports its subset, task 1 fails into the sidecar, and task 2 never produces a row.
                outcomes = [{"reward": 1.0, "subset": "a"}, {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS}]
                futures = []
                for example, outcome in zip(examples, outcomes):
                    future = Future()
                    future.set_result(_CompletedRollout(row=example, result=outcome, rollout_latency_ms=None))
                    futures.append(future)
                return futures

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                aggregated["results"] = results
                return None

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_exporters", lambda: [object()])
        export_rollouts = MagicMock()
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "export_rollouts", export_rollouts)

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            retain_results_in_memory=False,
            route_failures_to_sidecar=True,
            count_failure_classes_as_zero=[ENVIRONMENT_SERVER_FAILURE_CLASS],
            count_missing_rollouts_as_zero=True,
            upload_rollouts=True,
            disable_health_check=True,
        )

        ticker = asyncio.create_task(tick())
        try:
            returned = await Helper().run_from_config(config)
        finally:
            ticker.cancel()

        assert returned == []
        assert loop_advanced == {
            "_counted_failure_rows": [True],
            "_missing_rollout_rows_counted_as_zero": [True],
            "_fill_task_fields": [True],
        }
        assert [(r[TASK_INDEX_KEY_NAME], r["reward"], r["subset"]) for r in aggregated["results"]] == [
            (0, 1.0, "a"),
            (1, 0.0, "b"),
            (2, 0.0, "c"),
        ]
        (uploaded,) = export_rollouts.call_args.args
        assert [(r[TASK_INDEX_KEY_NAME], r.get("reward"), r.get(NG_FAILURE_CLASS_KEY)) for r in uploaded] == [
            (0, 1.0, None),
            (1, None, ENVIRONMENT_SERVER_FAILURE_CLASS),
        ]

    async def test_read_jsonl_yields_to_other_tasks_between_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = [{"i": i, "text": "x" * i} for i in range(20)]
        path = tmp_path / "rows.jsonl"
        path.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows) + b"\n")
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "_READ_JSONL_YIELD_INTERVAL_S", 0)
        parsed_when_ticked: list[int] = []
        parsed: list[dict] = []
        loads = orjson.loads

        def recording_loads(line: bytes) -> dict:
            parsed.append(loads(line))
            return parsed[-1]

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection.orjson, "loads", recording_loads)

        async def tick() -> None:
            while True:
                parsed_when_ticked.append(len(parsed))
                await asyncio.sleep(0)

        ticker = asyncio.create_task(tick())
        await asyncio.sleep(0)
        try:
            result = await nemo_gym.rollouts.rollout_collection._read_jsonl(path)
        finally:
            ticker.cancel()

        assert result == rows
        # The ticker ran after every row, not only before the first or after the last.
        assert set(range(1, len(rows))) <= set(parsed_when_ticked)

    @pytest.mark.parametrize("no_persist", [False, True])
    async def test_a_failed_episode_with_agent_evidence_joins_its_model_calls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, no_persist: bool
    ) -> None:
        merged: list[int] = []
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "clear_model_call_captures_for_rollouts", MagicMock()
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "merge_model_call_capture_into_record",
            lambda record, *args, **kwargs: merged.append(record[TASK_INDEX_KEY_NAME]),
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "model_call_capture_dirs_from_config",
            lambda _: [tmp_path / "capture"],
        )
        input_jsonl_fpath = tmp_path / "input.jsonl"
        samples = [
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my agent name"}, "x": i})
            for i in range(3)
        ]
        input_jsonl_fpath.write_text("\n".join(samples) + "\n")
        failure = {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS, NG_TERMINAL_KEY: False}
        results = [
            {"response": {}, "reward": 1.0},
            failure | {"ng_agent_observations": {"source": "stirrup", "records": []}, NG_NO_PERSIST_KEY: no_persist},
            failure,
        ]

        class TestRolloutCollectionHelper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                futures = []
                for example in examples:
                    future = Future()
                    result = dict(results[example[TASK_INDEX_KEY_NAME]])
                    future.set_result(_CompletedRollout(row=example, result=result, rollout_latency_ms=None))
                    futures.append(future)
                return futures

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            route_failures_to_sidecar=True,
            disable_aggregation=True,
        )

        await TestRolloutCollectionHelper().run_from_config(config)

        # Recovery also joins bare failures: captures can outlive a lost agent reply.
        # Explicit observations survive a legacy no-persist marker on a saved failure.
        assert sorted(merged) == [0, 1, 2]
        failures = [
            orjson.loads(line)
            for line in _failures_path_for(Path(config.output_jsonl_fpath)).read_bytes().splitlines()
        ]
        assert len(failures) == 2
        observed = next(record for record in failures if record[TASK_INDEX_KEY_NAME] == 1)
        assert observed["ng_agent_observations"] == {"source": "stirrup", "records": []}
        assert "ng_trajectory" in observed
        assert all("reward" not in record for record in failures)

    @pytest.mark.parametrize("configured", [None, "inline", "reference", "none"])
    async def test_the_configured_payload_placement_reaches_the_capture_merge(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        configured: str | None,
    ) -> None:
        """``gym eval run ++model_call_payloads=<mode>`` decides what each rollout row copies from the capture."""
        placements: list[str] = []
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "clear_model_call_captures_for_rollouts", MagicMock()
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "merge_model_call_capture_into_record",
            lambda record, *args, **kwargs: placements.append(kwargs["model_call_payloads"]),
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "model_call_capture_dirs_from_config",
            lambda _: [tmp_path / "capture"],
        )
        if configured is not None:
            empty_global_config.return_value = {"model_call_payloads": configured}
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my agent name"}}) + "\n"
        )

        class TestRolloutCollectionHelper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                future = Future()
                future.set_result(
                    _CompletedRollout(row=examples[0], result={"response": {}, "reward": 1.0}, rollout_latency_ms=None)
                )
                return [future]

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            disable_aggregation=True,
        )

        await TestRolloutCollectionHelper().run_from_config(config)

        assert placements == [configured or "inline"]

    @pytest.mark.parametrize("row_media", [None, "inline", "reference"])
    async def test_rows_store_their_images_once_when_row_media_is_reference(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, row_media: str | None
    ) -> None:
        """``gym eval run ++row_media=reference`` writes each image of a row once, beside the rows."""
        from nemo_gym.trajectory.row_media import NG_ROW_MEDIA_KEY, restore_row_media

        image = "data:image/png;base64," + "iVBORw0KGgo" * 400
        output = [{"type": "input_image", "image_url": image, "detail": "auto"}]
        result = {
            "response": {"output": []},
            "reward": 1.0,
            "ng_agent_observations": {"source": "codex", "records": [{"output": output}, {"output": output}]},
        }
        if row_media is not None:
            empty_global_config.return_value = {"row_media": row_media}
        retained: list[dict] = []
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "_record_rollout_shape",
            lambda row, record: retained.append(deepcopy(record)),
        )
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my agent name"}}) + "\n"
        )

        class TestRolloutCollectionHelper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                future = Future()
                future.set_result(_CompletedRollout(row=examples[0], result=deepcopy(result), rollout_latency_ms=None))
                return [future]

        output_fpath = tmp_path / "output.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath), output_jsonl_fpath=str(output_fpath), disable_aggregation=True
        )

        await TestRolloutCollectionHelper().run_from_config(config)

        [line] = output_fpath.read_bytes().splitlines()
        [record] = retained
        written = orjson.loads(line)
        # What collection keeps in memory is what it wrote.
        assert written == record
        if row_media != "reference":
            assert NG_ROW_MEDIA_KEY not in written and line.count(image.encode()) == 2
            assert not (tmp_path / "output_blobs").exists()
            return
        assert image.encode() not in line
        assert written[NG_ROW_MEDIA_KEY]["root"] == "rollouts_dir"
        [blob_dir] = (tmp_path / "output_blobs").iterdir()
        assert [blob.read_text() for blob in blob_dir.iterdir()] == [image]
        restored = restore_row_media(written, rollouts_dir=tmp_path)
        assert restored["ng_agent_observations"] == result["ng_agent_observations"]

    async def test_with_a_capture_dir_row_media_shares_the_capture_blobs(
        self, tmp_path: Path, empty_global_config: MagicMock
    ) -> None:
        """The images a row holds are the ones the model was sent, which the delta capture already stored."""
        from nemo_gym.core.episode_context import maybe_rollout_id_from_run_body
        from nemo_gym.models.model_call_capture import CaptureStore
        from nemo_gym.trajectory.row_media import NG_ROW_MEDIA_KEY, restore_row_media
        from tests.unit_tests.rollouts.harness_capabilities.synthetic import evidence_record

        image = "data:image/png;base64," + "iVBORw0KGgo" * 400
        image_output = [{"type": "input_image", "image_url": image, "detail": "auto"}]
        capture_dir = tmp_path / "capture"
        empty_global_config.return_value = {
            "observability_enabled": True,
            "model_call_capture_dir": str(capture_dir),
            "row_media": "reference",
        }
        observations = {"source": "codex", **evidence_record()["ng_agent_observations"]}
        observations["records"][0]["conversation"][2]["output"] = image_output
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my agent name"}}) + "\n"
        )
        rollout_ids: list[str] = []

        class TestRolloutCollectionHelper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                rollout_id = maybe_rollout_id_from_run_body(examples[0])
                rollout_ids.append(rollout_id)
                request = {"input": [{"type": "function_call_output", "call_id": "v", "output": image_output}]}
                CaptureStore(capture_dir, capture_format="delta").record(
                    rollout_id, {"model_call_id": "c1", "dialect": "responses", "request": request, "response": {}}
                )
                result = {"response": {"output": []}, "reward": 1.0, "ng_agent_observations": deepcopy(observations)}
                future = Future()
                future.set_result(_CompletedRollout(row=examples[0], result=result, rollout_latency_ms=None))
                return [future]

        output_fpath = tmp_path / "output.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath), output_jsonl_fpath=str(output_fpath), disable_aggregation=True
        )

        await TestRolloutCollectionHelper().run_from_config(config)

        [line] = output_fpath.read_bytes().splitlines()
        written = orjson.loads(line)
        [rollout_id] = rollout_ids
        assert image.encode() not in line
        assert (written[NG_ROW_MEDIA_KEY]["root"], written[NG_ROW_MEDIA_KEY]["dir"]) == (
            "model_call_capture_dir",
            f"blobs/{rollout_id}",
        )
        assert not (tmp_path / "output_blobs").exists()
        # The capture already held the image, so the row wrote no blob of its own.
        assert len([blob for blob in (capture_dir / "blobs" / rollout_id).iterdir()]) == 1
        places = [path for path, _ in written[NG_ROW_MEDIA_KEY]["blobs"]]
        assert len(places) >= 2  # the observation record and the trajectory built from it
        restored = restore_row_media(written, capture_dirs=[capture_dir])
        assert orjson.dumps(restored).count(image.encode()) == len(places)

    async def test_run_from_config_sanity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        clear_captures = MagicMock()
        merge_capture = MagicMock()
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "clear_model_call_captures_for_rollouts", clear_captures
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "merge_model_call_capture_into_record", merge_capture
        )
        input_jsonl_fpath = tmp_path / "input.jsonl"
        samples = [
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my agent name"}, "x": i})
            for i in range(10)
        ]
        input_jsonl_fpath.write_text("\n".join(samples) + "\n")
        output_jsonl_fpath = tmp_path / "output.jsonl"

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            limit=3,
            num_repeats=2,
        )

        class TestRolloutCollectionHelper(RolloutCollectionHelper):
            def _run_examples_with_metadata(
                self,
                examples: list[dict],
                *args,
                **kwargs,
            ):
                from hashlib import sha256

                from nemo_gym.utils.path_utils import provenance_path_for

                provenance = orjson.loads(provenance_path_for(output_jsonl_fpath).read_bytes())
                assert (
                    provenance["materialized_inputs_sha256"]
                    == sha256(config.materialized_jsonl_fpath.read_bytes()).hexdigest()
                )
                assert str(input_jsonl_fpath) in provenance["datasets"]
                futures = []
                for example in examples:
                    future = Future()
                    # (row, result)
                    future.set_result(
                        _CompletedRollout(
                            row=example, result={"response": {"usage": {"abc usage": 1}}}, rollout_latency_ms=None
                        )
                    )
                    futures.append(future)

                return futures

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                """Compute aggregate metrics locally (no server needed)."""
                stripped = [{k: v for k, v in r.items() if k not in ("responses_create_params",)} for r in results]
                agg = compute_aggregate_metrics(stripped)
                metrics_fpath = output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")
                metrics_fpath.write_bytes(
                    orjson.dumps(
                        [{"agent_ref": {"name": "my agent name"}, **agg.model_dump()}], option=orjson.OPT_INDENT_2
                    )
                )
                return metrics_fpath

        actual_returned_results = await TestRolloutCollectionHelper().run_from_config(config)
        empty_global_config.assert_called_once_with()
        clear_captures.assert_not_called()
        merge_capture.assert_not_called()

        expected_results = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "response": {"usage": {"abc usage": 1}},
                "agent_ref": {"name": "my agent name"},
            },
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 1,
                "response": {"usage": {"abc usage": 1}},
                "agent_ref": {"name": "my agent name"},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 0,
                "response": {"usage": {"abc usage": 1}},
                "agent_ref": {"name": "my agent name"},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 1,
                "response": {"usage": {"abc usage": 1}},
                "agent_ref": {"name": "my agent name"},
            },
            {
                "_ng_task_index": 2,
                "_ng_rollout_index": 0,
                "response": {"usage": {"abc usage": 1}},
                "agent_ref": {"name": "my agent name"},
            },
            {
                "_ng_task_index": 2,
                "_ng_rollout_index": 1,
                "response": {"usage": {"abc usage": 1}},
                "agent_ref": {"name": "my agent name"},
            },
        ]

        manifest = json.loads((tmp_path / "output_manifest.json").read_text())
        for expected in expected_results:
            expected["_ng_run_id"] = manifest["run_id"]
            expected[ATTEMPT_INDEX_KEY_NAME] = 0
        assert expected_results == actual_returned_results

        expected_materialized_inputs_len = 6
        with (tmp_path / "output_materialized_inputs.jsonl").open() as f:
            actual_materialized_inputs_len = len(list(f))
        assert expected_materialized_inputs_len == actual_materialized_inputs_len

        with output_jsonl_fpath.open() as f:
            actual_written_results = [json.loads(line) for line in f]
        assert expected_results == actual_written_results

        aggregate_metrics_fpath = tmp_path / "output_aggregate_metrics.json"
        actual_aggregate_metrics = json.loads(aggregate_metrics_fpath.read_text())
        assert len(actual_aggregate_metrics) == 1
        assert actual_aggregate_metrics[0]["agent_ref"] == {"name": "my agent name"}

        # Base per-rollout stats are unaffected by the repeat-level aggregation merged in below.
        agent_metrics = actual_aggregate_metrics[0]["agent_metrics"]
        assert agent_metrics["mean/abc usage"] == pytest.approx(1.0)
        assert agent_metrics["max/abc usage"] == 1
        assert agent_metrics["min/abc usage"] == 1
        assert agent_metrics["median/abc usage"] == pytest.approx(1.0)
        assert agent_metrics["std/abc usage"] == pytest.approx(0.0)
        assert actual_aggregate_metrics[0]["key_metrics"]["mean/abc usage"] == pytest.approx(1.0)

        # num_repeats=2 -> repeat_level_metrics has one entry per rollout_index (0 and 1),
        # each aggregating the "abc usage" metric across all 3 tasks at that repeat.
        repeat_level_metrics = actual_aggregate_metrics[0]["repeat_level_metrics"]
        assert len(repeat_level_metrics) == 2
        rollout_indices = {entry[ROLLOUT_INDEX_KEY_NAME] for entry in repeat_level_metrics}
        assert rollout_indices == {0, 1}
        for entry in repeat_level_metrics:
            assert entry["sample_count"] == 3
            assert entry["missing_count"] == 0
            assert entry["mean/abc usage"] == pytest.approx(1.0)
            assert entry["std/abc usage"] == pytest.approx(0.0)

        # Cross-repeat aggregates (mean/median/se of the per-repeat "mean/abc usage" estimate)
        # are merged into agent_metrics -- both repeats agree exactly (constant "abc usage"=1),
        # so the cross-repeat mean/median equal 1.0 and the SE across repeats is 0.
        assert agent_metrics["mean_across_repeats/mean/abc usage"] == pytest.approx(1.0)
        assert agent_metrics["median_across_repeats/mean/abc usage"] == pytest.approx(1.0)
        assert agent_metrics["se_across_repeats/mean/abc usage"] == pytest.approx(0.0)

    async def test_run_from_config_repeat_level_metrics_e2e(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """End-to-end: full run_from_config pipeline -> aggregate metrics JSON on disk carries
        variability statistics (mean/std/sem/CI) per rollout_index when num_repeats >= 2, computed
        from a per-task reward that varies by both task and rollout so the stats aren't degenerate.
        """
        clear_captures = MagicMock()
        merge_capture = MagicMock()
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "clear_model_call_captures_for_rollouts", clear_captures
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "merge_model_call_capture_into_record", merge_capture
        )

        input_jsonl_fpath = tmp_path / "input.jsonl"
        samples = [
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my agent name"}, "x": i})
            for i in range(4)
        ]
        input_jsonl_fpath.write_text("\n".join(samples) + "\n")
        output_jsonl_fpath = tmp_path / "output.jsonl"

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            num_repeats=3,
        )

        # Deterministic per-(task, rollout) reward so we can hand-verify mean/std below:
        # rollout 0 rewards across the 4 tasks: 0, 1, 2, 3 (mean=1.5)
        # rollout 1 rewards across the 4 tasks: 1, 2, 3, 4 (mean=2.5)
        # rollout 2 rewards across the 4 tasks: 2, 3, 4, 5 (mean=3.5)
        def reward_for(task_idx: int, rollout_idx: int) -> float:
            return float(task_idx + rollout_idx)

        class TestRolloutCollectionHelper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                futures = []
                for example in examples:
                    future = Future()
                    task_idx = example[TASK_INDEX_KEY_NAME]
                    rollout_idx = example[ROLLOUT_INDEX_KEY_NAME]
                    future.set_result(
                        _CompletedRollout(
                            row=example,
                            result={"response": {}, "reward": reward_for(task_idx, rollout_idx)},
                            rollout_latency_ms=None,
                        )
                    )
                    futures.append(future)
                return futures

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                stripped = [{k: v for k, v in r.items() if k not in ("responses_create_params",)} for r in results]
                agg = compute_aggregate_metrics(stripped)
                metrics_fpath = output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")
                metrics_fpath.write_bytes(
                    orjson.dumps(
                        [{"agent_ref": {"name": "my agent name"}, **agg.model_dump()}], option=orjson.OPT_INDENT_2
                    )
                )
                return metrics_fpath

        await TestRolloutCollectionHelper().run_from_config(config)

        aggregate_metrics_fpath = tmp_path / "output_aggregate_metrics.json"
        actual_aggregate_metrics = json.loads(aggregate_metrics_fpath.read_text())
        assert len(actual_aggregate_metrics) == 1

        repeat_level_metrics = actual_aggregate_metrics[0]["repeat_level_metrics"]
        assert len(repeat_level_metrics) == 3
        by_rollout_idx = {entry[ROLLOUT_INDEX_KEY_NAME]: entry for entry in repeat_level_metrics}
        assert set(by_rollout_idx) == {0, 1, 2}

        for rollout_idx, expected_mean in ((0, 1.5), (1, 2.5), (2, 3.5)):
            entry = by_rollout_idx[rollout_idx]
            assert entry["sample_count"] == 4
            assert entry["missing_count"] == 0
            assert entry["mean/reward"] == pytest.approx(expected_mean)
            # rewards at each repeat are 4 consecutive integers -> population-style sample std
            # (ddof=1) of [n, n+1, n+2, n+3] is sqrt(20/12*... ) == std of [0,1,2,3] == ~1.29099
            assert entry["std/reward"] == pytest.approx(1.2909944, rel=1e-4)
            assert entry["min/reward"] == pytest.approx(expected_mean - 1.5)
            assert entry["max/reward"] == pytest.approx(expected_mean + 1.5)
            # 4 samples -> sem and 95% CI are emitted
            assert entry["sem/reward"] == pytest.approx(entry["std/reward"] / (4**0.5))
            assert entry["ci_low_95/reward"] < entry["mean/reward"] < entry["ci_high_95/reward"]

        # Repeats differ (task+rollout reward), so the cross-repeat means themselves vary --
        # a real regression in the grouping (e.g. averaging over rollout_index instead of by it)
        # would collapse these to a single repeated value.
        means = [by_rollout_idx[i]["mean/reward"] for i in range(3)]
        assert means == sorted(means)
        assert len(set(means)) == 3

    async def test_run_from_config_repeat_level_metrics_absent_for_single_repeat(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """With num_repeats=1 there is nothing to compare across repeats, so the aggregate metrics
        JSON on disk should carry an empty repeat_level_metrics list rather than a single-entry one.
        """
        clear_captures = MagicMock()
        merge_capture = MagicMock()
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "clear_model_call_captures_for_rollouts", clear_captures
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "merge_model_call_capture_into_record", merge_capture
        )

        input_jsonl_fpath = tmp_path / "input.jsonl"
        samples = [
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my agent name"}, "x": i})
            for i in range(4)
        ]
        input_jsonl_fpath.write_text("\n".join(samples) + "\n")
        output_jsonl_fpath = tmp_path / "output.jsonl"

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            num_repeats=1,
        )

        class TestRolloutCollectionHelper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                futures = []
                for example in examples:
                    future = Future()
                    future.set_result(
                        _CompletedRollout(row=example, result={"response": {}, "reward": 1.0}, rollout_latency_ms=None)
                    )
                    futures.append(future)
                return futures

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                stripped = [{k: v for k, v in r.items() if k not in ("responses_create_params",)} for r in results]
                agg = compute_aggregate_metrics(stripped)
                metrics_fpath = output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")
                metrics_fpath.write_bytes(
                    orjson.dumps(
                        [{"agent_ref": {"name": "my agent name"}, **agg.model_dump()}], option=orjson.OPT_INDENT_2
                    )
                )
                return metrics_fpath

        await TestRolloutCollectionHelper().run_from_config(config)

        aggregate_metrics_fpath = tmp_path / "output_aggregate_metrics.json"
        actual_aggregate_metrics = json.loads(aggregate_metrics_fpath.read_text())
        assert actual_aggregate_metrics[0]["repeat_level_metrics"] == []
        expected_aggregate_metrics = [
            {
                "agent_ref": {"name": "my agent name"},
                "agent_metrics": {
                    "mean/reward": 1.0,
                    "max/reward": 1.0,
                    "min/reward": 1.0,
                    "median/reward": 1.0,
                    "std/reward": 0.0,
                    "num_repeats": 1,
                },
                "key_metrics": {"mean/reward": 1.0},
                "group_level_metrics": actual_aggregate_metrics[0]["group_level_metrics"],
                "perf_summary": None,
                "repeat_level_metrics": [],
            }
        ]
        assert expected_aggregate_metrics == actual_aggregate_metrics

    async def test_fresh_run_clears_stale_failure_and_metrics_artifacts(
        self, tmp_path: Path, empty_global_config: MagicMock
    ) -> None:
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(
            orjson.dumps(
                {
                    "responses_create_params": {"input": []},
                    AGENT_REF_KEY_NAME: {"name": "agent"},
                }
            )
            + b"\n"
        )
        output_fpath = tmp_path / "output.jsonl"
        output_fpath.write_text('{"stale":true}\n')
        failures_fpath = _failures_path_for(output_fpath)
        failures_fpath.write_text(
            orjson.dumps(
                {
                    TASK_INDEX_KEY_NAME: 0,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    ATTEMPT_INDEX_KEY_NAME: 0,
                    NG_FAILURE_CLASS_KEY: "skipped",
                    NG_TERMINAL_KEY: True,
                }
            ).decode()
            + "\n"
        )
        metrics_fpath = tmp_path / "output_aggregate_metrics.json"
        metrics_fpath.write_text('{"stale":true}\n')

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            resume_from_cache=False,
            disable_aggregation=True,
        )

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                future = Future()
                future.set_result(_CompletedRollout(row=examples[0], result={"reward": 1.0}, rollout_latency_ms=None))
                return [future]

        await Helper().run_from_config(config)

        assert [
            {k: v for k, v in orjson.loads(line).items() if k != "_ng_run_id"}
            for line in output_fpath.read_bytes().splitlines()
        ] == [
            {
                "reward": 1.0,
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                ATTEMPT_INDEX_KEY_NAME: 0,
                AGENT_REF_KEY_NAME: {"name": "agent"},
            }
        ]
        assert failures_fpath.read_bytes() == b""
        assert not metrics_fpath.exists()

    async def test_fresh_run_clears_a_stale_resubmit_offset(
        self, tmp_path: Path, empty_global_config: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "2")
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(
            orjson.dumps({"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "agent"}}) + b"\n"
        )
        output_fpath = tmp_path / "output.jsonl"
        # An offset left by a resubmit of an older run on this output path.
        offset_fpath = tmp_path / "output_resubmit_offset"
        offset_fpath.write_text("5\n")

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                future = Future()
                future.set_result(
                    _CompletedRollout(
                        row=examples[0],
                        result={NG_FAILURE_CLASS_KEY: "agent_run_error", "_ng_failure_message": "Outage"},
                        rollout_latency_ms=None,
                    )
                )
                return [future]

        base = dict(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            disable_aggregation=True,
            route_failures_to_sidecar=True,
        )
        with pytest.raises(nemo_gym.rollouts.rollout_collection.IncompleteEvaluationError) as error:
            await Helper().run_from_config(RolloutCollectionConfig(**base, resume_from_cache=False))
        assert error.value.exit_code == 75
        assert not offset_fpath.exists()

        # Failure accounting still reaches the cap on this new run.
        with pytest.raises(nemo_gym.rollouts.rollout_collection.IncompleteEvaluationError) as error:
            await Helper().run_from_config(RolloutCollectionConfig(**base, resume_from_cache=True))
        assert error.value.exit_code == 76
        input_rows, *_ = RolloutCollectionHelper()._load_from_cache(
            RolloutCollectionConfig(**base, resume_from_cache=True)
        )
        assert input_rows == []

    async def test_a_resubmit_resumes_and_gives_capped_rows_a_fresh_budget(
        self, tmp_path: Path, empty_global_config: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from nemo_gym.rollouts.rollout_store import RolloutStore

        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "2")
        row = lambda i: {"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "agent"}, "i": i}
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(b"".join(orjson.dumps(row(i)) + b"\n" for i in range(2)))
        output_fpath = tmp_path / "output.jsonl"
        dispatched: list[list[int]] = []
        recovered = False

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                dispatched.append([e[TASK_INDEX_KEY_NAME] for e in examples])
                futures = []
                for example in examples:
                    result = {"reward": 1.0}
                    if example[TASK_INDEX_KEY_NAME] == 1 and not recovered:
                        result = {NG_FAILURE_CLASS_KEY: "agent_run_error", "_ng_failure_message": "Temporary outage"}
                    future = Future()
                    future.set_result(_CompletedRollout(row=example, result=result, rollout_latency_ms=None))
                    futures.append(future)
                return futures

        base = dict(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            disable_aggregation=True,
            route_failures_to_sidecar=True,
        )
        helper = Helper()
        await helper.run_from_config(RolloutCollectionConfig(**base, resume_from_cache=False))
        await helper.run_from_config(RolloutCollectionConfig(**base, resume_from_cache=True))
        assert RolloutStore.read(output_fpath).pending(2) == []
        landed = output_fpath.read_bytes()
        failures = _failures_path_for(output_fpath).read_bytes()
        dispatched.clear()
        recovered = True

        config = RolloutCollectionConfig(**base, resume_from_cache=False, resubmit=True)
        assert config.resume_from_cache
        await helper.run_from_config(config)

        assert dispatched == [[1]]
        final = RolloutStore.read(output_fpath)
        assert sorted(row[TASK_INDEX_KEY_NAME] for row in final.selected("success")) == [0, 1]
        assert output_fpath.read_bytes().startswith(landed)
        assert _failures_path_for(output_fpath).read_bytes() == failures
        retried = next(row for row in final.selected("success") if row[TASK_INDEX_KEY_NAME] == 1)
        assert retried[ATTEMPT_INDEX_KEY_NAME] == 2
        assert (tmp_path / "output_resubmit_offset").read_text() == "2\n"
        assert final.coverage()["identity_verified"] is True

    @pytest.mark.parametrize("missing", ["output", "materialized inputs"])
    async def test_a_resume_with_nothing_to_resume_starts_the_tracking_run_over(
        self, tmp_path: Path, empty_global_config: MagicMock, monkeypatch: pytest.MonkeyPatch, missing: str
    ) -> None:
        """The exporters reopened the run recorded next to the output, but collection starts the output anew."""
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(
            orjson.dumps({"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "agent"}}) + b"\n"
        )
        output_fpath = tmp_path / "output.jsonl"

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                futures = []
                for example in examples:
                    future = Future()
                    future.set_result(_CompletedRollout(row=example, result={"reward": 1.0}, rollout_latency_ms=None))
                    futures.append(future)
                return futures

        base = dict(input_jsonl_fpath=str(input_fpath), output_jsonl_fpath=str(output_fpath), disable_aggregation=True)
        await Helper().run_from_config(RolloutCollectionConfig(**base, resume_from_cache=False))
        exporter = MagicMock()
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_exporters", lambda: [exporter])
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "export_rollouts", MagicMock())
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "export_metrics", MagicMock())

        config = RolloutCollectionConfig(**base, resume_from_cache=True)
        await Helper().run_from_config(config)
        exporter.start_over.assert_not_called()

        # A run with history refuses to resume without its files rather than start over, and keeps its tracking run.
        (output_fpath if missing == "output" else config.materialized_jsonl_fpath).unlink()
        with pytest.raises(ConfigError, match="Cannot resume"):
            await Helper().run_from_config(config)
        exporter.start_over.assert_not_called()

        # With nothing saved to resume, the output starts anew, and so does its tracking run.
        for path in (output_fpath, failures_path_for(output_fpath), config.materialized_jsonl_fpath):
            path.unlink(missing_ok=True)
        manifest_path_for(output_fpath).unlink()
        await Helper().run_from_config(config)
        exporter.start_over.assert_called_once_with()

    @pytest.mark.parametrize("resume_from_cache", [False, True])
    async def test_run_from_config_creates_missing_output_dir(
        self, tmp_path: Path, empty_global_config: MagicMock, resume_from_cache: bool
    ) -> None:
        """--output under a directory that doesn't exist yet must not raise.

        The first artifact written is the materialized inputs, so a mkdir placed after it (or only
        alongside the rollouts write) leaves this failing. resume_from_cache=True takes the same
        path here because neither cached file exists, and must not be tripped up by the new dir.
        """
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my agent name"}}) + "\n"
        )
        # Two levels deep so `parents=True` is exercised, not just a single missing dir.
        output_jsonl_fpath = tmp_path / "results" / "nested" / "rollouts.jsonl"

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            resume_from_cache=resume_from_cache,
        )

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                futures = []
                for example in examples:
                    future = Future()
                    future.set_result(
                        _CompletedRollout(
                            row=example, result={"response": {"usage": {"abc usage": 1}}}, rollout_latency_ms=None
                        )
                    )
                    futures.append(future)
                return futures

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                metrics_fpath = output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")
                metrics_fpath.write_bytes(orjson.dumps([]))
                return metrics_fpath

        await Helper().run_from_config(config)

        # All four artifacts share output_fpath's parent, so one mkdir has to cover all of them.
        assert config.materialized_jsonl_fpath.exists()
        assert output_jsonl_fpath.exists()
        assert _failures_path_for(output_jsonl_fpath).exists()
        assert output_jsonl_fpath.with_name("rollouts_aggregate_metrics.json").exists()

    @pytest.mark.parametrize("resume_from_cache", [False, True])
    @pytest.mark.parametrize("redact_payloads", [False, True])
    async def test_run_from_config_replaces_stale_capture_before_dispatch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        resume_from_cache: bool,
        redact_payloads: bool,
    ) -> None:
        from nemo_gym.models.model_call_capture import CaptureStore

        capture_dir = tmp_path / "captures"
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_global_config_dict",
            lambda: {"observability_enabled": True, "model_call_capture_dir": str(capture_dir)},
        )

        source_row = {"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "agent"}}
        row = {**source_row, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        input_fpath = tmp_path / "input.jsonl"
        output_fpath = tmp_path / "output.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            resume_from_cache=resume_from_cache,
            allow_unsafe_resume=True,  # This fixture represents artifacts from before manifests existed.
            disable_aggregation=True,
        )
        if resume_from_cache:
            output_fpath.touch()
            config.materialized_jsonl_fpath.write_bytes(orjson.dumps(row) + b"\n")
        else:
            input_fpath.write_bytes(orjson.dumps(source_row) + b"\n")

        store = CaptureStore(capture_dir)
        store.record("0-0", {"model_call_id": "stale", "dialect": "responses", "request": {}, "response": {}})

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                [example] = examples
                assert example[TASK_INDEX_KEY_NAME] == 0 and example[ROLLOUT_INDEX_KEY_NAME] == 0
                assert store.read("0-0") == []
                request = {"input": [{"type": "input_image", "image_url": "data:image/png;base64,secret"}]}
                store.record(
                    "0-0",
                    {"model_call_id": "fresh", "dialect": "responses", "request": request, "response": {}},
                )
                future = Future()
                result = {"response": {"usage": {}}}
                if redact_payloads:
                    result["ng_trajectory"] = {
                        "schema_version": "1.0",
                        "task_id": "0",
                        "rollout_id": "0-0",
                        "gaps": [{"code": "multimodal_history_redacted"}],
                    }
                future.set_result(_CompletedRollout(row=example, result=result, rollout_latency_ms=None))
                return [future]

        results = await Helper().run_from_config(config)

        assert [exchange["model_call_id"] for exchange in store.read("0-0")] == ["fresh"]
        assert [call["model_call_id"] for call in results[0]["ng_model_call_capture"]["calls"]] == ["fresh"]
        trajectory_request = results[0]["ng_trajectory"]["model_calls"][0]["request"]
        trajectory_response = results[0]["ng_trajectory"]["model_calls"][0]["response"]
        if redact_payloads:
            assert trajectory_request is None and trajectory_response is None
        else:
            assert trajectory_request["input"][0]["type"] == "input_image" and trajectory_response == {}
        assert "request" not in results[0]["ng_model_call_capture"]["calls"][0]
        assert store.read("0-0")[0]["request"]["input"][0]["type"] == "input_image"
        if redact_payloads:
            assert "data:image/png;base64,secret" not in orjson.dumps(results[0]).decode()

    @pytest.mark.parametrize("keep_copies", [False, True])
    @pytest.mark.usefixtures("empty_global_config")
    async def test_run_from_config_keeps_token_metadata_once_unless_all_copies_are_requested(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_copies: bool
    ) -> None:
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_global_config_dict",
            lambda: {"token_ids_in_all_trajectory_fields": True} if keep_copies else {},
        )
        source_row = {"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "agent"}}
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(orjson.dumps(source_row) + b"\n")
        output_fpath = tmp_path / "output.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath), output_jsonl_fpath=str(output_fpath), disable_aggregation=True
        )
        from nemo_gym.trajectory.trajectory_record import TrajectoryRecord, TrajectoryTurn

        item = {
            "id": "msg-1",
            "type": "message",
            "prompt_token_ids": [101, 102],
            "generation_token_ids": [201, 202, 203],
            "generation_log_probs": [-0.5, -0.25, -0.125],
        }

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                [example] = examples
                trajectory = TrajectoryRecord(
                    task_id="0",
                    rollout_id="0-0",
                    turns=[
                        TrajectoryTurn(
                            invocation_id="root",
                            task_id="0",
                            rollout_id="0-0",
                            turn_no=1,
                            timestamp=1.0,
                            step_count=0,
                            answer=[dict(item)],
                        )
                    ],
                )
                result = {
                    "response": {"output": [dict(item)]},
                    "ng_model_call_capture": {
                        "calls": [{"model_call_id": "call-1", "response": {"output": [dict(item)]}}]
                    },
                    "ng_trajectory": trajectory.model_dump(mode="json"),
                }
                future = Future()
                future.set_result(_CompletedRollout(row=example, result=result, rollout_latency_ms=None))
                return [future]

        await Helper().run_from_config(config)

        written = orjson.loads(output_fpath.read_bytes().splitlines()[0])
        assert written["response"]["output"][0]["generation_token_ids"] == [201, 202, 203]
        # The canonical output is the only copy by default; the compatibility option keeps all three.
        assert output_fpath.read_bytes().count(b"[201,202,203]") == (3 if keep_copies else 1)

    async def test_run_from_config_keys_capture_by_an_explicit_rollout_id(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        from nemo_gym.config.global_config import ROLLOUT_ID_KEY_NAME
        from nemo_gym.models.model_call_capture import CaptureStore

        capture_dir = tmp_path / "captures"
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_global_config_dict",
            lambda: {"observability_enabled": True, "model_call_capture_dir": str(capture_dir)},
        )

        # These indices would derive ``0-0``.
        # The explicit id must win for both writer and consumer.
        # Otherwise readback finds no matching capture.
        source_row = {
            "responses_create_params": {"input": []},
            AGENT_REF_KEY_NAME: {"name": "agent"},
            ROLLOUT_ID_KEY_NAME: "step7.0-0",
        }
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(orjson.dumps(source_row) + b"\n")
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            resume_from_cache=False,
            disable_aggregation=True,
        )

        store = CaptureStore(capture_dir)

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                [example] = examples
                store.record(
                    "step7.0-0",
                    {"model_call_id": "call", "dialect": "responses", "request": {}, "response": {}},
                )
                future = Future()
                future.set_result(
                    _CompletedRollout(row=example, result={"response": {"usage": {}}}, rollout_latency_ms=None)
                )
                return [future]

        results = await Helper().run_from_config(config)

        assert results[0][ROLLOUT_ID_KEY_NAME] == "step7.0-0"
        assert [call["model_call_id"] for call in results[0]["ng_model_call_capture"]["calls"]] == ["call"]
        # No capture uses the derived id.
        # The explicit id replaces it.
        assert store.read("0-0") == []

    async def test_run_from_config_does_not_finalize_a_nonparticipating_agent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        capture_dir = tmp_path / "tokens"
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_global_config_dict",
            lambda: {
                "token_id_capture": {"enabled": True, "dir": str(capture_dir)},
                "agent": {"responses_api_agents": {"implementation": {"token_id_capture": False}}},
            },
        )
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(
            orjson.dumps(
                {
                    "responses_create_params": {"input": []},
                    AGENT_REF_KEY_NAME: {"name": "agent"},
                }
            )
            + b"\n"
        )
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            resume_from_cache=False,
            disable_aggregation=True,
        )

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                [example] = examples
                future = Future()
                future.set_result(
                    _CompletedRollout(
                        row=example, result={"response": {"output": [], "usage": {}}}, rollout_latency_ms=None
                    )
                )
                return [future]

        [result] = await Helper().run_from_config(config)

        assert MASK_SAMPLE_KEY not in result
        assert TOKEN_CAPTURE_KEY not in result

    async def test_run_from_config_validates_the_token_capture_config_a_constant_number_of_times(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The participation check reuses one validated token-capture config for every row and rollout.

        The global config is static during a run.
        Validating it again for each row or finished rollout repeats the same work on the collector's event loop.
        The test runs a small and a large input and requires the same number of validations for both.
        It also requires the finalizer to see exactly the participating agent's rollouts.
        """
        capture_dir = tmp_path / "tokens"
        global_config = {
            "token_id_capture": {"enabled": True, "dir": str(capture_dir)},
            "captured": {"responses_api_agents": {"implementation": {"token_id_capture": True}}},
            "ordinary": {"responses_api_agents": {"implementation": {"token_id_capture": False}}},
        }
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_global_config_dict", lambda: global_config)
        server_client = MagicMock()
        server_client.global_config_dict = OmegaConf.create(global_config)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "setup_server_client_utils", lambda *args, **kwargs: server_client
        )
        original_model_validate = TokenCaptureConfig.model_validate
        validations = 0

        def counting_model_validate(cls, *args, **kwargs):
            nonlocal validations
            validations += 1
            return original_model_validate(*args, **kwargs)

        monkeypatch.setattr(TokenCaptureConfig, "model_validate", classmethod(counting_model_validate))
        finalized_agents: list[str] = []

        async def finalize(result, token_source, **kwargs):
            finalized_agents.append(result["agent"])
            return None

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "finalize_rollout_token_capture", finalize)

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                futures = []
                for example in examples:
                    future = Future()
                    future.set_result(
                        _CompletedRollout(
                            row=example,
                            result={
                                "response": {"output": [], "usage": {}},
                                "agent": example[AGENT_REF_KEY_NAME]["name"],
                            },
                            rollout_latency_ms=None,
                        )
                    )
                    futures.append(future)
                return futures

        async def run(rows_per_agent: int) -> int:
            nonlocal validations
            validations = 0
            finalized_agents.clear()
            input_fpath = tmp_path / f"input_{rows_per_agent}.jsonl"
            input_fpath.write_bytes(
                b"".join(
                    orjson.dumps({"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": agent}})
                    + b"\n"
                    for _ in range(rows_per_agent)
                    for agent in ("captured", "ordinary")
                )
            )
            config = RolloutCollectionConfig(
                input_jsonl_fpath=str(input_fpath),
                output_jsonl_fpath=str(tmp_path / f"output_{rows_per_agent}.jsonl"),
                resume_from_cache=False,
                disable_aggregation=True,
            )
            await Helper().run_from_config(config)
            assert finalized_agents == ["captured"] * rows_per_agent
            return validations

        assert await run(rows_per_agent=1) == await run(rows_per_agent=20)

    async def test_run_from_config_does_not_finalize_a_row_that_skips_token_capture(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A validation row that skips capture made no captured calls, so it is neither rebuilt nor masked."""
        global_config = {
            "token_id_capture": {"enabled": True, "all_agents": True, "dir": str(tmp_path / "tokens")},
            "agent": {"responses_api_agents": {"implementation": {}}},
        }
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_global_config_dict", lambda: global_config)
        server_client = MagicMock()
        server_client.global_config_dict = OmegaConf.create(global_config)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "setup_server_client_utils", lambda *args, **kwargs: server_client
        )
        finalized_splits: list[str] = []

        async def finalize(result, token_source, **kwargs):
            finalized_splits.append(result["split"])
            return None

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "finalize_rollout_token_capture", finalize)

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                futures = []
                for example in examples:
                    future = Future()
                    future.set_result(
                        _CompletedRollout(
                            row=example,
                            result={"response": {"output": [], "usage": {}}, "split": example["split"]},
                            rollout_latency_ms=None,
                        )
                    )
                    futures.append(future)
                return futures

        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(
            b"".join(
                orjson.dumps(
                    {
                        "responses_create_params": {"input": []},
                        AGENT_REF_KEY_NAME: {"name": "agent"},
                        "split": split,
                        **row_setting,
                    }
                )
                + b"\n"
                for split, row_setting in (
                    ("train", {}),
                    ("validation", {SKIP_TOKEN_CAPTURE_KEY_NAME: True}),
                    # null, as a table writes for a row that does not set the column, counts as unset.
                    ("unset", {SKIP_TOKEN_CAPTURE_KEY_NAME: None}),
                )
            )
        )
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            resume_from_cache=False,
            disable_aggregation=True,
        )

        await Helper().run_from_config(config)

        assert finalized_splits == ["train", "unset"]

    async def test_run_from_config_requires_source_before_dispatch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_global_config_dict",
            lambda: {
                "token_id_capture": {
                    "enabled": True,
                    "all_agents": True,
                    "sink": "framework.capture:Sink",
                    "rebuild_response": True,
                    "lineage_store": f"{__name__}:_StubLineageStore",
                }
            },
        )
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(
            orjson.dumps(
                {
                    "responses_create_params": {"input": []},
                    AGENT_REF_KEY_NAME: {"name": "agent"},
                }
            )
            + b"\n"
        )
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            resume_from_cache=False,
            disable_aggregation=True,
        )

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                raise AssertionError("Dispatch must not start without a TokenSource.")

        with pytest.raises(ValueError, match="rollout-collector process"):
            await Helper().run_from_config(config)

    async def test_run_from_config_closes_owned_token_source_on_processing_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
    ) -> None:
        closed = False
        original_close = TokenCaptureStore.close

        async def tracked_close(store):
            nonlocal closed
            closed = True
            await original_close(store)

        monkeypatch.setattr(TokenCaptureStore, "close", tracked_close)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "installed_token_source", lambda: None)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_global_config_dict",
            lambda: {
                "token_id_capture": {
                    "enabled": True,
                    "all_agents": True,
                    "dir": str(tmp_path / "captures"),
                    "rebuild_response": True,
                    "lineage_store": f"{__name__}:_StubLineageStore",
                }
            },
        )

        input_fpath = tmp_path / "input-owned-source.jsonl"
        input_fpath.write_bytes(
            orjson.dumps(
                {
                    "responses_create_params": {"input": []},
                    AGENT_REF_KEY_NAME: {"name": "agent"},
                }
            )
            + b"\n"
        )

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output-owned-source.jsonl"),
            resume_from_cache=False,
            disable_aggregation=True,
        )

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                [example] = examples
                future = Future()
                future.set_result(
                    _CompletedRollout(
                        row=example,
                        result={"not_serializable": object()},
                        rollout_latency_ms=None,
                    )
                )
                return [future]

        with pytest.raises(TypeError):
            await Helper().run_from_config(config)

        assert closed is True

    async def test_run_from_config_does_not_close_an_installed_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        class Source:
            closed = False

            async def freeze(self, rollout_id):
                return TokenCaptureSnapshot(
                    capture_key=rollout_id,
                    entries=(),
                    incomplete=False,
                    snapshot_id="snapshot",
                    version=1,
                )

            async def drop(self, rollout_id, *, snapshot_id, version):
                return True

            async def close(self):
                self.closed = True

        source = Source()
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "installed_token_source", lambda: source)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_global_config_dict",
            lambda: {
                "token_id_capture": {
                    "enabled": True,
                    "all_agents": True,
                    "sink": "framework.capture:Sink",
                    "rebuild_response": True,
                    "lineage_store": f"{__name__}:_StubLineageStore",
                }
            },
        )
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(
            orjson.dumps(
                {
                    "responses_create_params": {"input": []},
                    AGENT_REF_KEY_NAME: {"name": "agent"},
                }
            )
            + b"\n"
        )
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            resume_from_cache=False,
            disable_aggregation=True,
        )

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                [example] = examples
                future = Future()
                future.set_result(
                    _CompletedRollout(
                        row=example, result={"response": {"output": [], "usage": {}}}, rollout_latency_ms=None
                    )
                )
                return [future]

        with pytest.warns(UserWarning, match="capture contains no token records"):
            await Helper().run_from_config(config)

        assert source.closed is False

    @pytest.mark.parametrize(
        ("setting", "expected"),
        [({"mask_incomplete_when_attributed": False}, False), ({}, True)],
        ids=["configured false", "absent"],
    )
    async def test_run_from_config_forwards_mask_incomplete_when_attributed_to_the_finalizer(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        setting: dict,
        expected: bool,
        empty_global_config: MagicMock,
    ) -> None:
        """``run_from_config`` hands ``token_id_capture.mask_incomplete_when_attributed`` to the finalizer.

        The collection loop reads the setting once from the global config and passes it to
        ``finalize_rollout_token_capture`` as a keyword argument for every finalized rollout. The
        finalizer defaults that argument to ``True``, so only its call arguments show whether the
        configured value arrived.
        """
        # The owned file store stands in for a source another test may have installed process-wide.
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "installed_token_source", lambda: None)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_global_config_dict",
            lambda: {
                "token_id_capture": {
                    "enabled": True,
                    "all_agents": True,
                    "dir": str(tmp_path / "captures"),
                    "rebuild_response": True,
                    **setting,
                }
            },
        )
        # Wrapping the real finalizer records its call arguments while the rollout still takes the real path.
        finalize = AsyncMock(wraps=finalize_rollout_token_capture)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "finalize_rollout_token_capture", finalize)
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(
            orjson.dumps(
                {
                    "responses_create_params": {"input": []},
                    AGENT_REF_KEY_NAME: {"name": "agent"},
                }
            )
            + b"\n"
        )
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            resume_from_cache=False,
            disable_aggregation=True,
        )

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                [example] = examples
                future = Future()
                future.set_result(
                    _CompletedRollout(
                        row=example, result={"response": {"output": [], "usage": {}}}, rollout_latency_ms=None
                    )
                )
                return [future]

        # The store holds no records for the rollout, so the wrapped finalizer masks it and warns.
        with pytest.warns(UserWarning, match="capture contains no token records"):
            await Helper().run_from_config(config)

        finalize.assert_awaited_once()
        assert finalize.await_args.kwargs["mask_incomplete_when_attributed"] is expected

    async def test_run_from_config_sorted(self, tmp_path: Path, empty_global_config: MagicMock) -> None:
        input_jsonl_fpath = tmp_path / "input.jsonl"
        samples = [
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my agent name"}, "x": i})
            for i in range(10)
        ]
        input_jsonl_fpath.write_text("\n".join(samples) + "\n")
        output_jsonl_fpath = tmp_path / "output.jsonl"

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            limit=3,
            num_repeats=2,
        )

        class TestRolloutCollectionHelper(RolloutCollectionHelper):
            def _run_examples_with_metadata(
                self,
                examples: list[dict],
                *args,
                **kwargs,
            ):
                futures = []
                for example in examples:
                    future = Future()
                    # (row, result)
                    future.set_result(
                        _CompletedRollout(
                            row=example, result={"response": {"usage": {"abc usage": 1}}}, rollout_latency_ms=None
                        )
                    )
                    futures.append(future)

                # Reverse!
                futures = reversed(futures)

                return futures

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                return None

        actual_returned_results = await TestRolloutCollectionHelper().run_from_config(config)

        expected_results = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "response": {"usage": {"abc usage": 1}},
                "agent_ref": {"name": "my agent name"},
            },
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 1,
                "response": {"usage": {"abc usage": 1}},
                "agent_ref": {"name": "my agent name"},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 0,
                "response": {"usage": {"abc usage": 1}},
                "agent_ref": {"name": "my agent name"},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 1,
                "response": {"usage": {"abc usage": 1}},
                "agent_ref": {"name": "my agent name"},
            },
            {
                "_ng_task_index": 2,
                "_ng_rollout_index": 0,
                "response": {"usage": {"abc usage": 1}},
                "agent_ref": {"name": "my agent name"},
            },
            {
                "_ng_task_index": 2,
                "_ng_rollout_index": 1,
                "response": {"usage": {"abc usage": 1}},
                "agent_ref": {"name": "my agent name"},
            },
        ]

        manifest = json.loads((tmp_path / "output_manifest.json").read_text())
        for expected in expected_results:
            expected["_ng_run_id"] = manifest["run_id"]
            expected[ATTEMPT_INDEX_KEY_NAME] = 0
        assert expected_results == actual_returned_results

    async def test_run_from_config_routes_only_explicit_failures_out_of_scored_rows(
        self, tmp_path: Path, empty_global_config: MagicMock
    ) -> None:
        input_jsonl_fpath = tmp_path / "input.jsonl"
        samples = [
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my agent name"}, "x": i})
            for i in range(4)
        ]
        input_jsonl_fpath.write_text("\n".join(samples) + "\n")
        output_jsonl_fpath = tmp_path / "output.jsonl"

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            limit=4,
            num_repeats=1,
        )

        captured: dict[str, list[dict]] = {}

        class TestRolloutCollectionHelper(RolloutCollectionHelper):
            def _run_examples_with_metadata(
                self,
                examples: list[dict],
                *args,
                **kwargs,
            ):
                futures = []
                for example in examples:
                    future = Future()
                    result = {
                        "response": {"usage": {"abc usage": example["x"] + 1}},
                        "case": f"case-{example['x']}",
                    }
                    if example["x"] == 1:
                        result[NG_FAILURE_CLASS_KEY] = "verify_failed"
                    elif example["x"] == 2:
                        result[NG_NO_PERSIST_KEY] = True
                    elif example["x"] == 3:
                        result["mask_sample"] = True
                    future.set_result(_CompletedRollout(row=example, result=result, rollout_latency_ms=None))
                    futures.append(future)
                return futures

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                captured["results"] = results
                captured["rows"] = rows
                metrics_fpath = output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")
                metrics_fpath.write_text("[]")
                return metrics_fpath

        actual_returned_results = await TestRolloutCollectionHelper().run_from_config(config)

        assert [result["case"] for result in actual_returned_results] == [
            "case-0",
            "case-1",
            "case-2",
            "case-3",
        ]
        assert [result["case"] for result in captured["results"]] == ["case-0", "case-3"]
        assert [row["x"] for row in captured["rows"]] == [0, 3]
        assert captured["results"][1]["mask_sample"] is True
        assert NG_FAILURE_CLASS_KEY not in captured["results"][1]

        with output_jsonl_fpath.open() as f:
            actual_written_results = [json.loads(line) for line in f]
        assert [result["case"] for result in actual_written_results] == ["case-0", "case-3"]

        failures_fpath = _failures_path_for(output_jsonl_fpath)
        with failures_fpath.open() as f:
            actual_failure_results = [json.loads(line) for line in f]
        assert len(actual_failure_results) == 2
        assert actual_failure_results[1]["_ng_omitted"] is True
        assert actual_failure_results[0][TASK_INDEX_KEY_NAME] == 1
        assert "response" not in actual_failure_results[0]
        assert actual_failure_results[0]["_ng_failure_record"]["source"] == "environment"
        assert actual_failure_results[0][NG_FAILURE_CLASS_KEY] == "verify_failed"

    async def test_run_from_config_aggregate_metrics_includes_cached_persisted_rows(
        self, tmp_path: Path, empty_global_config: MagicMock
    ) -> None:
        input_jsonl_fpath = tmp_path / "input.jsonl"
        output_jsonl_fpath = tmp_path / "output.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            resume_from_cache=True,
            allow_unsafe_resume=True,
        )

        materialized_rows = [
            {
                TASK_INDEX_KEY_NAME: task_index,
                ROLLOUT_INDEX_KEY_NAME: 0,
                AGENT_REF_KEY_NAME: {"name": "my agent name"},
                "x": task_index,
            }
            for task_index in (0, 1)
        ]
        config.materialized_jsonl_fpath.write_bytes(b"\n".join(orjson.dumps(row) for row in materialized_rows) + b"\n")
        cached_result = {
            TASK_INDEX_KEY_NAME: 1,
            ROLLOUT_INDEX_KEY_NAME: 0,
            AGENT_REF_KEY_NAME: {"name": "my agent name"},
            "case": "cached",
        }
        output_jsonl_fpath.write_bytes(orjson.dumps(cached_result) + b"\n")

        captured: dict[str, list[dict]] = {}

        class TestRolloutCollectionHelper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples: list[dict], *args, **kwargs):
                [example] = examples
                future = Future()
                future.set_result(_CompletedRollout(row=example, result={"case": "new"}, rollout_latency_ms=None))
                return [future]

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                captured["results"] = results
                captured["rows"] = rows
                return None

        actual_returned_results = await TestRolloutCollectionHelper().run_from_config(config)

        assert [result["case"] for result in actual_returned_results] == ["new", "cached"]
        assert [result["case"] for result in captured["results"]] == ["new", "cached"]
        assert [row["x"] for row in captured["rows"]] == [0, 1]

    def test_load_from_cache(self, tmp_path: Path) -> None:
        input_jsonl_fpath = tmp_path / "input.jsonl"
        materialized_inputs_jsonl_fpath = tmp_path / "output_materialized_inputs.jsonl"

        materialized_inputs = [
            {"_ng_task_index": 0, "_ng_rollout_index": 0, "input": True},
            {"_ng_task_index": 0, "_ng_rollout_index": 1, "input": True},
            {"_ng_task_index": 1, "_ng_rollout_index": 0, "input": True},
            {"_ng_task_index": 1, "_ng_rollout_index": 1, "input": True},
            {"_ng_task_index": 2, "_ng_rollout_index": 0, "input": True},
            {"_ng_task_index": 2, "_ng_rollout_index": 1, "input": True},
        ]
        materialized_inputs_jsonl_fpath.write_bytes(b"\n".join(map(orjson.dumps, materialized_inputs)) + b"\n")

        outputs = [
            {"_ng_task_index": 0, "_ng_rollout_index": 0, "output": True},
            {"_ng_task_index": 0, "_ng_rollout_index": 1, "output": True},
            {"_ng_task_index": 1, "_ng_rollout_index": 1, "output": True},
        ]
        output_jsonl_fpath = tmp_path / "output.jsonl"
        output_jsonl_fpath.write_bytes(b"\n".join(map(orjson.dumps, outputs)) + b"\n")

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            limit=3,
            num_repeats=2,
        )

        actual_returned_results = RolloutCollectionHelper()._load_from_cache(config)

        expected_results = (
            [
                {"_ng_task_index": 1, "_ng_rollout_index": 0, "input": True},
                {"_ng_task_index": 2, "_ng_rollout_index": 0, "input": True},
                {"_ng_task_index": 2, "_ng_rollout_index": 1, "input": True},
            ],
            [
                {"_ng_task_index": 0, "_ng_rollout_index": 0, "input": True},
                {"_ng_task_index": 0, "_ng_rollout_index": 1, "input": True},
                {"_ng_task_index": 1, "_ng_rollout_index": 1, "input": True},
            ],
            [
                {"_ng_task_index": 0, "_ng_rollout_index": 0, "output": True},
                {"_ng_task_index": 0, "_ng_rollout_index": 1, "output": True},
                {"_ng_task_index": 1, "_ng_rollout_index": 1, "output": True},
            ],
            [
                [orjson.dumps({"_ng_task_index": 0, "_ng_rollout_index": 0, "output": True})],
                [orjson.dumps({"_ng_task_index": 0, "_ng_rollout_index": 1, "output": True})],
                [orjson.dumps({"_ng_task_index": 1, "_ng_rollout_index": 1, "output": True})],
            ],
        )

        assert expected_results == actual_returned_results

    async def test_opted_in_helper_reuses_its_client_across_run_examples_and_aggregation(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Every head-server lookup on an opted-in helper goes through the one cached client."""
        rows = [
            {TASK_INDEX_KEY_NAME: task_index, ROLLOUT_INDEX_KEY_NAME: 0, NG_ENVIRONMENT_SERVER_KEY: "environment"}
            for task_index in range(2)
        ]

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/aggregate_metrics":
                metrics = compute_aggregate_metrics([dict(r) for r in json.verify_responses])
                return FakeResponse(200, metrics.model_dump())
            return FakeResponse(200, {"reward": 1.0})

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = _environment_server_config()
        loader = MagicMock(return_value=client)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "setup_server_client_utils", loader)

        helper = RolloutCollectionHelper(reuse_server_client=True)
        scored = []
        for row in rows:
            _, result = await next(helper.run_examples([row]))
            scored.append(dict(row, **result))
        await helper._call_aggregate_metrics(scored, scored, tmp_path / "output.jsonl")

        loader.assert_called_once_with(None)

    async def test_call_aggregate_metrics(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Test _call_aggregate_metrics with a mocked server client."""

        provider_metrics = {
            "requests": [
                {
                    "speculative_decoding": {
                        "num_spec_steps": 2,
                        "num_draft_tokens": 6,
                        "num_accepted_draft_tokens": 3,
                        "num_spec_tokens": 3,
                        "acceptance_histogram": [1, 0, 0, 1],
                    }
                },
                None,
            ]
        }
        agg = AggregateMetrics(
            agent_metrics={"mean/reward": 0.5, "looping/rate": 99},
            key_metrics={"mean/reward": 0.5, "looping/rate": 99},
            group_level_metrics=[{"mean/reward": 1.0}, {"mean/reward": 0.0}],
        )

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.read = AsyncMock(return_value=orjson.dumps(agg.model_dump()))
        mock_response.status = 200

        mock_server_client = MagicMock()
        mock_server_client.post = AsyncMock(return_value=mock_response)
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                name: block
                for agent in ("agent_a", "agent_b", "my_agent")
                for name, block in (
                    (agent, {"responses_api_agents": {"impl": {}}}),
                    (
                        f"{agent}_environment_server",
                        {"environment_servers": {"legacy_agent": {"agent_server": {"name": agent}}}},
                    ),
                )
            }
        )

        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "setup_server_client_utils",
            lambda *args, **kwargs: mock_server_client,
        )
        helper = RolloutCollectionHelper()

        rows = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0},
            {AGENT_REF_KEY_NAME: {"name": "my_agent"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1},
            {AGENT_REF_KEY_NAME: {"name": "my_agent"}, TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0},
            {AGENT_REF_KEY_NAME: {"name": "my_agent"}, TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 1},
        ]
        results = [
            {
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                "reward": 1.0,
                "is_looping": True,
                "mask_sample": True,
                "response": {
                    "usage": {"tokens": 10},
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "metrics": provider_metrics,
                    "output": [{"content": "large generated text"}],
                },
                "ng_agent_observations": {"invocations": [{"conversation": ["large"]}]},
                "ng_model_call_capture": {"calls": [{"request": "large"}]},
                "ng_trajectory": {"model_calls": [{"request": "large"}]},
                "ng_row_media": {"version": 1, "root": "rollouts_dir", "dir": "x_blobs/0-0", "blobs": []},
            },
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 0.0, "response": {"usage": {"tokens": 12}}},
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0, "response": {"usage": {"tokens": 8}}},
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 0.0, "response": {"usage": {"tokens": 15}}},
        ]

        results[1]["is_looping"] = False
        results[2]["is_looping"] = None
        results[3]["_ng_failure_counts_as_zero"] = True

        output_fpath = tmp_path / "output.jsonl"
        metrics_fpath = await helper._call_aggregate_metrics(results, rows, output_fpath)

        # Verify file was written
        assert metrics_fpath is not None
        assert metrics_fpath.exists()
        written = json.loads(metrics_fpath.read_text())
        assert len(written) == 1
        assert written[0][AGENT_REF_KEY_NAME] == {"name": "my_agent"}
        assert len(written[0]["group_level_metrics"]) == 2
        for name in ("agent_metrics", "key_metrics"):
            assert written[0][name] == {
                "mean/reward": 0.5,
                "looping/completed_total": 3,
                "looping/assessed_total": 2,
                "looping/flagged_total": 1,
                "looping/rate": 0.5,
                "looping/coverage": pytest.approx(2 / 3),
            }

        # Provider metrics (including missing turns) must survive payload stripping.
        call_kwargs = mock_server_client.post.call_args
        sent_request = call_kwargs.kwargs["json"]
        sent_data = (
            sent_request.verify_responses
            if isinstance(sent_request, AggregateMetricsRequest)
            else sent_request["verify_responses"]
        )
        for item in sent_data:
            assert "responses_create_params" not in item
            assert "ng_agent_observations" not in item
            assert "ng_model_call_capture" not in item
            assert "ng_trajectory" not in item
            assert "ng_row_media" not in item
            assert "usage" in item["response"]
            assert "output" not in item["response"]
        assert sent_data[0]["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
        assert sent_data[0]["response"]["metrics"] == provider_metrics
        assert "metrics" not in sent_data[1]["response"]

    async def test_call_aggregate_metrics_includes_perf_summary_when_present(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """perf_summary must survive _call_aggregate_metrics' hand-picked agent_entry dict --
        it's easy to add a field to AggregateMetrics and forget this call site only forwards an
        explicit allowlist rather than the whole model."""
        agg = AggregateMetrics(
            agent_metrics={"mean/reward": 0.5},
            key_metrics={"mean/reward": 0.5},
            group_level_metrics=[{"mean/reward": 1.0}],
            perf_summary={"mean_num_turns": 3.0, "total_latency_mean_ms": 1000.0},
        )

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.read = AsyncMock(return_value=orjson.dumps(agg.model_dump()))
        mock_response.status = 200

        mock_server_client = MagicMock()
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                name: block
                for agent in ("agent_a", "agent_b", "my_agent")
                for name, block in (
                    (agent, {"responses_api_agents": {"impl": {}}}),
                    (
                        f"{agent}_environment_server",
                        {"environment_servers": {"legacy_agent": {"agent_server": {"name": agent}}}},
                    ),
                )
            }
        )
        mock_server_client.post = AsyncMock(return_value=mock_response)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "setup_server_client_utils",
            lambda *args, **kwargs: mock_server_client,
        )
        helper = RolloutCollectionHelper()

        rows = [{AGENT_REF_KEY_NAME: {"name": "my_agent"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}]
        results = [{TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0}]

        metrics_fpath = await helper._call_aggregate_metrics(results, rows, tmp_path / "output.jsonl")

        written = json.loads(metrics_fpath.read_text())
        assert written[0]["perf_summary"] == {"mean_num_turns": 3.0, "total_latency_mean_ms": 1000.0}

    async def test_call_aggregate_metrics_omits_perf_summary_when_absent(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        agg = AggregateMetrics(agent_metrics={"mean/reward": 0.5}, key_metrics={"mean/reward": 0.5})

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.read = AsyncMock(return_value=orjson.dumps(agg.model_dump()))
        mock_response.status = 200

        mock_server_client = MagicMock()
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                name: block
                for agent in ("agent_a", "agent_b", "my_agent")
                for name, block in (
                    (agent, {"responses_api_agents": {"impl": {}}}),
                    (
                        f"{agent}_environment_server",
                        {"environment_servers": {"legacy_agent": {"agent_server": {"name": agent}}}},
                    ),
                )
            }
        )
        mock_server_client.post = AsyncMock(return_value=mock_response)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "setup_server_client_utils",
            lambda *args, **kwargs: mock_server_client,
        )
        helper = RolloutCollectionHelper()

        rows = [{AGENT_REF_KEY_NAME: {"name": "my_agent"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}]
        results = [{TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0}]

        metrics_fpath = await helper._call_aggregate_metrics(results, rows, tmp_path / "output.jsonl")

        written = json.loads(metrics_fpath.read_text())
        assert "perf_summary" not in written[0]

    async def test_call_aggregate_metrics_multiple_agents(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Test _call_aggregate_metrics with multiple agents runs concurrently via as_completed."""

        agg_a = AggregateMetrics(
            agent_metrics={"mean/reward": 1.0},
            key_metrics={"mean/reward": 1.0},
            group_level_metrics=[{"mean/reward": 1.0}],
        )
        agg_b = AggregateMetrics(
            agent_metrics={"mean/reward": 0.0},
            key_metrics={"mean/reward": 0.0},
            group_level_metrics=[{"mean/reward": 0.0}],
        )

        # Return different responses per agent based on server_name
        async def mock_post(server_name, **kwargs):
            agg = agg_a if server_name == "agent_a_environment_server" else agg_b
            resp = AsyncMock()
            resp.raise_for_status = MagicMock()
            resp.read = AsyncMock(return_value=orjson.dumps(agg.model_dump()))
            resp.status = 200
            return resp

        mock_server_client = MagicMock()
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                name: block
                for agent in ("agent_a", "agent_b", "my_agent")
                for name, block in (
                    (agent, {"responses_api_agents": {"impl": {}}}),
                    (
                        f"{agent}_environment_server",
                        {"environment_servers": {"legacy_agent": {"agent_server": {"name": agent}}}},
                    ),
                )
            }
        )
        mock_server_client.post = AsyncMock(side_effect=mock_post)

        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "setup_server_client_utils",
            lambda *args, **kwargs: mock_server_client,
        )
        helper = RolloutCollectionHelper()

        rows = [
            {AGENT_REF_KEY_NAME: {"name": "agent_a"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0},
            {AGENT_REF_KEY_NAME: {"name": "agent_a"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1},
            {AGENT_REF_KEY_NAME: {"name": "agent_b"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0},
            {AGENT_REF_KEY_NAME: {"name": "agent_b"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1},
        ]
        results = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0, "response": {"usage": {"tokens": 10}}},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 1.0, "response": {"usage": {"tokens": 12}}},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0, "response": {"usage": {"tokens": 8}}},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 0.0, "response": {"usage": {"tokens": 15}}},
        ]

        output_fpath = tmp_path / "output.jsonl"
        metrics_fpath = await helper._call_aggregate_metrics(results, rows, output_fpath)

        written = json.loads(metrics_fpath.read_text())
        assert len(written) == 2

        # Both agents should be present (order may vary due to as_completed)
        agent_names = {entry[AGENT_REF_KEY_NAME]["name"] for entry in written}
        assert agent_names == {"agent_a", "agent_b"}

        for entry in written:
            if entry[AGENT_REF_KEY_NAME]["name"] == "agent_a":
                assert entry["agent_metrics"]["mean/reward"] == 1.0
            else:
                assert entry["agent_metrics"]["mean/reward"] == 0.0

        # Verify both agents were called
        assert mock_server_client.post.call_count == 2

    @pytest.mark.parametrize("raise_on_error", [None, True, False], ids=["default", "raise", "defer"])
    @pytest.mark.parametrize("include_successful_agent", [False, True], ids=["single-agent", "mixed-agents"])
    async def test_call_aggregate_metrics_isolates_one_agent_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        raise_on_error: bool | None,
        include_successful_agent: bool,
    ) -> None:
        """Direct callers receive the original exception after all metrics are saved; deferral returns normally."""
        original_error = http_error(500)
        failed_agent_called = asyncio.Event()

        async def post(server_name: str, url_path: str, json: AggregateMetricsRequest) -> FakeResponse:
            assert url_path == "/aggregate_metrics"
            if server_name == "agent_b_environment_server":
                failed_agent_called.set()
                raise original_error
            await failed_agent_called.wait()
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("agent_a", "agent_b"))
        rows = [
            {AGENT_REF_KEY_NAME: {"name": "agent_a"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0},
            {AGENT_REF_KEY_NAME: {"name": "agent_b"}, TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0},
        ]
        results = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0},
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0},
        ]

        if not include_successful_agent:
            rows, results = rows[1:], results[1:]

        metrics_fpath = tmp_path / "output_aggregate_metrics.json"
        kwargs = {} if raise_on_error is None else {"raise_on_error": raise_on_error}
        expected_error = pytest.raises(ClientResponseError) if raise_on_error is not False else nullcontext()
        with expected_error as exc_info:
            returned = await RolloutCollectionHelper()._call_aggregate_metrics(
                results, rows, tmp_path / "output.jsonl", **kwargs
            )
            assert returned == metrics_fpath
        if raise_on_error is not False:
            assert exc_info.value is original_error
            assert exc_info.traceback[-1].name == "post"

        written = orjson.loads(metrics_fpath.read_bytes())
        expected_agents = ["agent_a", "agent_b"] if include_successful_agent else ["agent_b"]
        assert [entry[AGENT_REF_KEY_NAME]["name"] for entry in written] == expected_agents
        if include_successful_agent:
            assert written[0]["key_metrics"]["mean/reward"] == 1.0
            assert AGGREGATION_ERROR_KEY not in written[0]
        assert written[-1] == {
            AGENT_REF_KEY_NAME: {"name": "agent_b"},
            NG_ENVIRONMENT_SERVER_KEY: "agent_b_environment_server",
            "agent_metrics": {},
            "key_metrics": {},
            "group_level_metrics": [],
            "repeat_level_metrics": [],
            AGGREGATION_ERROR_KEY: {
                "type": "ClientResponseError",
                "message": "500, message='boom', url='http://agent/run'",
                "http_status": 500,
            },
        }
        assert "Aggregate-metrics request failed for agent 'agent_b'" in caplog.text

    @pytest.mark.parametrize("error_type", [RuntimeError, ValueError])
    async def test_call_aggregate_metrics_records_unexpected_agent_errors(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error_type: type[Exception]
    ) -> None:
        """Non-HTTP failures retain their exception identity and saved diagnostics too."""
        original_error = error_type("aggregator bug")
        install_fake_server_client(monkeypatch, AsyncMock(side_effect=original_error), agent_names=("agent_a",))
        rows = [{AGENT_REF_KEY_NAME: {"name": "agent_a"}}]

        with pytest.raises(error_type, match="aggregator bug") as exc_info:
            await RolloutCollectionHelper()._call_aggregate_metrics([{"reward": 1.0}], rows, tmp_path / "output.jsonl")
        assert exc_info.value is original_error

        metrics_fpath = tmp_path / "output_aggregate_metrics.json"
        written = orjson.loads(metrics_fpath.read_bytes())
        assert written[0][AGGREGATION_ERROR_KEY]["type"] == error_type.__name__
        assert written[0][AGGREGATION_ERROR_KEY]["message"] == "aggregator bug"

    async def test_call_aggregate_metrics_raises_first_error_after_recording_all_failures(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Later failures do not replace the original exception or disappear from saved metrics."""
        first_error = http_error(500)
        second_error = ValueError("invalid metrics")
        first_agent_called = asyncio.Event()

        async def post(server_name: str, **kwargs) -> FakeResponse:
            if server_name == "agent_a_environment_server":
                first_agent_called.set()
                raise first_error
            await first_agent_called.wait()
            raise second_error

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("agent_a", "agent_b"))
        rows = [{AGENT_REF_KEY_NAME: {"name": agent}} for agent in ("agent_a", "agent_b")]

        with pytest.raises(ClientResponseError) as exc_info:
            await RolloutCollectionHelper()._call_aggregate_metrics(
                [{"reward": 1.0}, {"reward": 0.0}], rows, tmp_path / "output.jsonl"
            )
        assert exc_info.value is first_error

        written = orjson.loads((tmp_path / "output_aggregate_metrics.json").read_bytes())
        assert [entry[AGENT_REF_KEY_NAME]["name"] for entry in written] == ["agent_a", "agent_b"]
        assert [entry[AGGREGATION_ERROR_KEY]["type"] for entry in written] == ["ClientResponseError", "ValueError"]
        assert written[0][AGGREGATION_ERROR_KEY]["http_status"] == 500
        assert written[1][AGGREGATION_ERROR_KEY]["message"] == "invalid metrics"

    async def test_call_aggregate_metrics_builds_the_agent_server_map_once(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Unstamped flat rows resolve their server from one map instead of scanning the config per row."""
        agg = AggregateMetrics(agent_metrics={"mean/reward": 1.0}, key_metrics={}, group_level_metrics=[])
        mock_response = AsyncMock()
        mock_response.read = AsyncMock(return_value=orjson.dumps(agg.model_dump()))
        mock_response.status = 200
        mock_server_client = MagicMock()
        mock_server_client.post = AsyncMock(return_value=mock_response)
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                "my_agent": {"responses_api_agents": {"impl": {}}},
                "my_environment_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "my_agent"}}}
                },
            }
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "setup_server_client_utils",
            lambda *args, **kwargs: mock_server_client,
        )
        build_calls: list[int] = []
        build_map = nemo_gym.rollouts.rollout_collection.environment_servers_by_agent
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "environment_servers_by_agent",
            lambda config: build_calls.append(1) or build_map(config),
        )
        rows = [
            {AGENT_REF_KEY_NAME: {"name": "my_agent"}, TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0}
            for i in range(100)
        ]
        results = [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0} for i in range(100)]

        await RolloutCollectionHelper()._call_aggregate_metrics(results, rows, tmp_path / "output.jsonl")

        assert build_calls == [1]
        assert mock_server_client.post.await_args.kwargs["server_name"] == "my_environment_server"

    async def test_call_aggregate_metrics_empty(self, tmp_path: Path) -> None:
        """_call_aggregate_metrics returns None for empty results."""
        helper = RolloutCollectionHelper()
        output_fpath = tmp_path / "output.jsonl"
        result = await helper._call_aggregate_metrics([], [], output_fpath)
        assert result is None


class TestRunExamplesAclose:
    """``run_examples``' iterator can be closed, cancelling the rollouts still in flight."""

    @staticmethod
    def _row(task_index: int) -> dict:
        return {
            AGENT_REF_KEY_NAME: {"name": "my_agent"},
            TASK_INDEX_KEY_NAME: task_index,
            ROLLOUT_INDEX_KEY_NAME: 0,
        }

    @pytest.mark.parametrize("count", [32, 128, 1024])
    async def test_concurrent_consumption_has_linear_wakeups(self, monkeypatch, count: int) -> None:
        gates = [asyncio.Event() for _ in range(count)]
        consumed = asyncio.Queue()
        consumer_calls = 0

        async def post(server_name, url_path, json, **_):  # noqa: A002
            index = json[TASK_INDEX_KEY_NAME]
            await gates[index].wait()
            return FakeResponse(200, {"task": index})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        completions = RolloutCollectionHelper().run_examples([self._row(i) for i in range(count)])

        async def consume(awaitable):
            result = await awaitable
            consumed.put_nowait(result)
            return result

        def profile(frame, event, arg):
            nonlocal consumer_calls
            # Python profiles each coroutine entry/resumption as a call. Count our own
            # consumer, without depending on Gym's queue implementation or wall time.
            if event == "call" and frame.f_code is consume.__code__:
                consumer_calls += 1

        previous_profile = sys.getprofile()
        tasks = []
        try:
            sys.setprofile(profile)
            tasks = [asyncio.create_task(consume(awaitable)) for awaitable in completions]
            await asyncio.sleep(0)  # Every consumer parks before any rollout is released.
            assert consumer_calls == count
            async with asyncio.timeout(30):  # Deadlock watchdog, not a performance threshold.
                for index in reversed(range(count)):
                    gates[index].set()
                    row, result = await consumed.get()
                    assert row[TASK_INDEX_KEY_NAME] == index
                    assert result == {"task": index}
                results = await asyncio.gather(*tasks)
            resumptions = consumer_calls - count
            print(f"{count} individually arriving outcomes: {resumptions} consumer resumptions")
            assert count <= resumptions <= 2 * count
            assert sorted(row[TASK_INDEX_KEY_NAME] for row, _ in results) == list(range(count))
        finally:
            sys.setprofile(previous_profile)
            await asyncio.wait_for(completions.aclose(), timeout=5)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def test_cancelled_notified_consumer_does_not_lose_completion(self, monkeypatch) -> None:
        gate = asyncio.Event()
        finished = asyncio.Event()

        async def post(server_name, url_path, json, **_):  # noqa: A002
            index = json[TASK_INDEX_KEY_NAME]
            if index != 0:
                await asyncio.Event().wait()
            await gate.wait()
            finished.set()
            return FakeResponse(200, {"task": index})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        completions = RolloutCollectionHelper().run_examples([self._row(i) for i in range(3)])
        consumers = [asyncio.create_task(awaitable) for awaitable in completions]
        try:
            async with asyncio.timeout(5):
                await asyncio.sleep(0)
                gate.set()
                await finished.wait()
                # The done callback notifies the first consumer on this turn; cancel it
                # before it resumes so another parked consumer must claim the outcome.
                await asyncio.sleep(0)
                assert all(not consumer.done() for consumer in consumers)
                consumers[0].cancel()
                with pytest.raises(asyncio.CancelledError):
                    await consumers[0]
                row, result = await consumers[1]
                assert row[TASK_INDEX_KEY_NAME] == 0
                assert result == {"task": 0}
                await completions.aclose()
                with pytest.raises(asyncio.CancelledError):
                    await consumers[2]
        finally:
            await asyncio.wait_for(completions.aclose(), timeout=5)
            for consumer in consumers:
                consumer.cancel()
            await asyncio.gather(*consumers, return_exceptions=True)

    @pytest.mark.parametrize("max_resident_tasks", [None, 4])
    @pytest.mark.parametrize("finish_before_drain", [False, True])
    async def test_drain_wakes_multiple_parked_consumers(
        self, monkeypatch, max_resident_tasks: int | None, finish_before_drain: bool
    ) -> None:
        gates = [asyncio.Event() for _ in range(8)]
        finished = asyncio.Event()
        started, cancelled = [], []

        async def post(server_name, url_path, json, **_):  # noqa: A002
            index = json[TASK_INDEX_KEY_NAME]
            started.append(index)
            try:
                await gates[index].wait()
            except asyncio.CancelledError:
                cancelled.append(index)
                raise
            if index == 1:
                finished.set()
            return FakeResponse(200, {"task": index})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        completions = RolloutCollectionHelper().run_examples(
            [self._row(i) for i in range(8)], max_resident_tasks=max_resident_tasks
        )
        consumers = [asyncio.create_task(awaitable) for awaitable in completions]
        try:
            async with asyncio.timeout(5):
                while len(started) < (max_resident_tasks or 8):
                    await asyncio.sleep(0)
                assert all(not consumer.done() for consumer in consumers)
                admitted = list(started)
                if finish_before_drain:
                    gates[0].set()
                    gates[1].set()
                    await finished.wait()  # Drain before a parked consumer can claim either result.
                drained = await completions.aclose_and_drain()
                outcomes = await asyncio.gather(*consumers, return_exceptions=True)
                assert all(isinstance(outcome, asyncio.CancelledError) for outcome in outcomes)
                results = [await future for future in drained]
                expected = [0, 1] if finish_before_drain else []
                assert sorted(row[TASK_INDEX_KEY_NAME] for row, _ in results) == expected
                assert all(result == {"task": row[TASK_INDEX_KEY_NAME]} for row, result in results)
                assert started == admitted
                assert sorted(cancelled) == sorted(set(admitted) - set(expected))
                assert await completions.aclose_and_drain() == []
                with pytest.raises(StopIteration):
                    next(completions)
        finally:
            await asyncio.wait_for(completions.aclose(), timeout=5)
            for consumer in consumers:
                consumer.cancel()
            await asyncio.gather(*consumers, return_exceptions=True)

    @pytest.mark.parametrize("max_resident_tasks", [None, 4])
    async def test_drain_preserves_backlog_and_stops_admission(self, monkeypatch, max_resident_tasks) -> None:
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1})
        )
        started, cancelled = [], []
        completions = self._helper({3, 4, 5, 6}, started, cancelled).run_examples(
            [self._row(i) for i in range(7)], max_resident_tasks=max_resident_tasks
        )
        first = await next(completions)
        await asyncio.sleep(0)
        admitted = list(started)
        try:
            drained = await completions.aclose_and_drain()
            results = [first, *[await future for future in drained]]
            assert sorted(row[TASK_INDEX_KEY_NAME] for row, _ in results) == [0, 1, 2]
            assert started == admitted
            assert set(cancelled) == set(admitted) - {0, 1, 2}
            if max_resident_tasks is not None:
                assert admitted == [0, 1, 2, 3, 4]
            assert await completions.aclose_and_drain() == []
            with pytest.raises(StopIteration):
                next(completions)
        finally:
            await completions.aclose()

    @pytest.mark.parametrize("bounded", [False, True])
    @pytest.mark.parametrize("fails", [False, True])
    async def test_drain_claims_finished_tasks_before_waiter_resumes(self, bounded: bool, fails: bool) -> None:
        gate = asyncio.Event()
        started, finished = [], []

        async def rollout(index):
            started.append(index)
            await gate.wait()
            finished.append(index)
            if fails and index == 3:
                raise ValueError("queued failure")
            return _CompletedRollout(row={"id": index}, result={"reward": 1}, rollout_latency_ms=None)

        awaitables = (rollout(i) for i in range(4))
        internal = (
            nemo_gym.rollouts.rollout_collection._BoundedCompletionIterator(awaitables, total=4, max_resident_tasks=4)
            if bounded
            else nemo_gym.rollouts.rollout_collection._EagerCompletionIterator(awaitables, total=4)
        )
        completions = nemo_gym.rollouts.rollout_collection._RowResultIterator(internal)
        waiter = asyncio.ensure_future(next(completions))
        try:
            while len(started) < 4:
                await asyncio.sleep(0)
            gate.set()
            await asyncio.sleep(0)  # Work has finished, but completion callbacks/waiters have not run.
            assert finished == [0, 1, 2, 3]
            assert not waiter.done()
            drained = await completions.aclose_and_drain()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            results, errors = [], []
            for future in drained:
                assert future.done()
                try:
                    results.append((await future)[0]["id"])
                except ValueError as error:
                    errors.append(str(error))
            assert sorted(results) == list(range(3 if fails else 4))
            assert errors == (["queued failure"] if fails else [])
        finally:
            await completions.aclose()
            await asyncio.gather(waiter, return_exceptions=True)

    @pytest.mark.parametrize("max_resident_tasks", [None, 2])
    async def test_drain_before_start_and_after_exhaustion(self, monkeypatch, max_resident_tasks) -> None:
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1})
        )
        started = []
        helper = self._helper(set(), started, [])
        completions = helper.run_examples([self._row(0)], max_resident_tasks=max_resident_tasks)
        assert await completions.aclose_and_drain() == []
        assert started == []
        for rows in ([], [self._row(0), self._row(1)]):
            completions = helper.run_examples(rows, max_resident_tasks=max_resident_tasks)
            results = [await future for future in completions]
            assert len(results) == len(rows)
            assert await completions.aclose_and_drain() == []

    @pytest.mark.parametrize("bounded", [False, True])
    async def test_drain_preserves_preexisting_cancellation(self, bounded: bool) -> None:
        finished = asyncio.Event()

        async def cancelled_rollout():
            finished.set()
            raise asyncio.CancelledError

        internal = (
            nemo_gym.rollouts.rollout_collection._BoundedCompletionIterator(
                iter([cancelled_rollout()]), total=1, max_resident_tasks=1
            )
            if bounded
            else nemo_gym.rollouts.rollout_collection._EagerCompletionIterator(iter([cancelled_rollout()]), total=1)
        )
        completions = nemo_gym.rollouts.rollout_collection._RowResultIterator(internal)
        waiter = asyncio.ensure_future(next(completions))
        await finished.wait()
        drained = await completions.aclose_and_drain()
        assert len(drained) == 1
        assert drained[0].cancelled()
        with pytest.raises(asyncio.CancelledError):
            await drained[0]
        with pytest.raises(asyncio.CancelledError):
            await waiter

    @pytest.mark.parametrize("bounded", [False, True])
    async def test_abandoned_drain_retrieves_errors_and_releases_payloads(self, bounded: bool) -> None:
        class Payload(dict):
            pass

        refs, unhandled = [], []
        loop = asyncio.get_running_loop()
        previous_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

        async def rollout(index):
            if index == 1:
                raise ValueError("unconsumed drain failure")
            payload = Payload(reward=1)
            refs.append(weakref.ref(payload))
            return _CompletedRollout(row={"id": index}, result=payload, rollout_latency_ms=None)

        try:
            awaitables = (rollout(i) for i in range(3))
            internal = (
                nemo_gym.rollouts.rollout_collection._BoundedCompletionIterator(
                    awaitables, total=3, max_resident_tasks=3
                )
                if bounded
                else nemo_gym.rollouts.rollout_collection._EagerCompletionIterator(awaitables, total=3)
            )
            completions = nemo_gym.rollouts.rollout_collection._RowResultIterator(internal)
            waiter = asyncio.ensure_future(next(completions))
            # Pause after the underlying tasks finish, before the waiter claims one.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            drained = await completions.aclose_and_drain()
            assert len(drained) == 3
            await asyncio.gather(waiter, return_exceptions=True)
            del drained, waiter
            gc.collect()
            assert len(refs) == 2 and all(ref() is None for ref in refs)
            assert unhandled == []
        finally:
            loop.set_exception_handler(previous_handler)

    @staticmethod
    def _helper(slow_task_indices: set, started: list, cancelled: list) -> RolloutCollectionHelper:
        async def post(server_name, url_path, json, **_):  # noqa: A002
            task_index = json[TASK_INDEX_KEY_NAME]
            started.append(task_index)
            if task_index in slow_task_indices:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.append(task_index)
                    raise
            return MagicMock(status=200)

        mock_server_client = MagicMock()
        mock_server_client.post = AsyncMock(side_effect=post)
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                "my_agent": {"responses_api_agents": {"impl": {}}},
                "my_environment_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "my_agent"}}}
                },
            }
        )

        class MockHelper(RolloutCollectionHelper):
            def setup_server_client(self, *args, **kwargs):
                return mock_server_client

        return MockHelper()

    @pytest.mark.parametrize("max_resident_tasks", [None, 4])
    async def test_aclose_cancels_rollouts_still_running(
        self, monkeypatch: pytest.MonkeyPatch, max_resident_tasks: int | None
    ) -> None:
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1.0})
        )
        started: list = []
        cancelled: list = []
        rows = [self._row(i) for i in range(4)]
        completions = self._helper({2, 3}, started, cancelled).run_examples(
            rows, max_resident_tasks=max_resident_tasks
        )

        finished = [await asyncio.wait_for(next(completions), timeout=1) for _ in range(2)]
        assert sorted(row[TASK_INDEX_KEY_NAME] for row, _result in finished) == [0, 1]

        straggler = asyncio.ensure_future(next(completions))
        await asyncio.sleep(0)
        assert not straggler.done()

        await asyncio.wait_for(completions.aclose(), timeout=1)

        assert sorted(cancelled) == [2, 3]
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(straggler, timeout=1)
        with pytest.raises(StopIteration):
            next(completions)
        # Idempotent.
        await asyncio.wait_for(completions.aclose(), timeout=1)

    async def test_aclose_before_first_use_starts_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        started: list = []
        cancelled: list = []
        completions = self._helper(set(), started, cancelled).run_examples([self._row(0), self._row(1)])

        await asyncio.wait_for(completions.aclose(), timeout=1)

        assert started == []
        with pytest.raises(StopIteration):
            next(completions)

    async def test_full_iteration_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1.0})
        )
        started: list = []
        cancelled: list = []
        rows = [self._row(i) for i in range(3)]
        completions = self._helper(set(), started, cancelled).run_examples(rows)

        results = [await future for future in completions]

        assert started == [0, 1, 2], "rows still start in input order"
        assert sorted(row[TASK_INDEX_KEY_NAME] for row, _result in results) == [0, 1, 2]
        assert all(result == {"reward": 1.0} for _row, result in results)
        await completions.aclose()
        assert cancelled == []

    async def test_eager_aclose_retrieves_unconsumed_failure(self) -> None:
        loop = asyncio.get_running_loop()
        previous_handler = loop.get_exception_handler()
        unhandled = []
        loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

        async def rollout(index):
            if index == 1:
                raise RuntimeError("unconsumed rollout failure")
            return index

        try:
            completions = nemo_gym.rollouts.rollout_collection._EagerCompletionIterator(
                (rollout(i) for i in range(3)), total=3
            )
            assert await next(completions) == 0
            await asyncio.wait_for(completions.aclose(), timeout=1)
            del completions
            gc.collect()
            assert unhandled == []
        finally:
            loop.set_exception_handler(previous_handler)

    @pytest.mark.parametrize("close_early", [False, True])
    async def test_eager_releases_completed_payloads(self, monkeypatch: pytest.MonkeyPatch, close_early: bool) -> None:
        class Payload(dict):
            pass

        payload_refs = []

        async def response_json(response):
            result = Payload(reward=1.0)
            payload_refs.append(weakref.ref(result))
            return result

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_response_json", response_json)
        completions = self._helper(set(), [], []).run_examples([self._row(i) for i in range(3)])
        if close_early:
            await next(completions)
            await asyncio.wait_for(completions.aclose(), timeout=1)
        else:
            for future in completions:
                await future
        gc.collect()
        assert len(payload_refs) == 3
        assert all(ref() is None for ref in payload_refs)

    async def test_eager_exhausting_awaitables_preserves_cancellation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        started, cancelled = [], []
        completions = self._helper({0, 1, 2}, started, cancelled).run_examples([self._row(i) for i in range(3)])
        awaitables = list(completions)
        await asyncio.sleep(0)
        assert started == [0, 1, 2]
        await asyncio.wait_for(completions.aclose(), timeout=1)
        outcomes = await asyncio.wait_for(asyncio.gather(*awaitables, return_exceptions=True), timeout=1)
        assert all(isinstance(outcome, asyncio.CancelledError) for outcome in outcomes)
        assert sorted(cancelled) == [0, 1, 2]

    @pytest.mark.parametrize("fails", [False, True])
    async def test_eager_handed_out_awaitable_preserves_finished_outcome(self, fails: bool) -> None:
        finished = asyncio.Event()

        async def rollout():
            finished.set()
            if fails:
                raise ValueError("already failed")
            return _CompletedRollout(row={"id": 1}, result={"reward": 1}, rollout_latency_ms=None)

        completions = nemo_gym.rollouts.rollout_collection._RowResultIterator(
            nemo_gym.rollouts.rollout_collection._EagerCompletionIterator(iter([rollout()]), total=1)
        )
        future = next(completions)
        await asyncio.wait_for(finished.wait(), timeout=1)
        await asyncio.wait_for(completions.aclose(), timeout=1)
        if fails:
            with pytest.raises(ValueError, match="already failed"):
                await future
        else:
            assert await future == ({"id": 1}, {"reward": 1})

    @pytest.mark.parametrize("max_resident_tasks", [None, 1])
    async def test_aclose_disconnects_http_without_waiting_for_server_cleanup(
        self, monkeypatch: pytest.MonkeyPatch, max_resident_tasks: int | None
    ) -> None:
        handler_started = asyncio.Event()
        handler_cancelled = asyncio.Event()
        release_cleanup = asyncio.Event()
        cleanup_finished = asyncio.Event()
        requests = []

        async def app(scope, receive, send):
            assert scope["path"] == "/run"
            requests.append(scope["path"])
            while (await receive()).get("more_body", False):
                pass
            handler_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                handler_cancelled.set()
                # Model an agent that needs time to clean up after handler cancellation.
                with CancelScope(shield=True):
                    await release_cleanup.wait()
                    cleanup_finished.set()
                raise

        middleware = ClientDisconnectCancellationMiddleware(app)
        server = uvicorn.Server(
            uvicorn.Config(middleware, host="127.0.0.1", port=0, lifespan="off", log_level="warning")
        )
        serve_task = asyncio.create_task(server.serve())
        completions = consumer = None
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            server_client = ServerClient(
                head_server_config=BaseServerConfig(host="127.0.0.1", port=port),
                global_config_dict=OmegaConf.create(
                    {
                        "my_agent": {"responses_api_agents": {"impl": {}}},
                        "environment": {
                            "environment_servers": {
                                "legacy_agent": {
                                    "agent_server": {"name": "my_agent"},
                                    "host": "127.0.0.1",
                                    "port": port,
                                }
                            }
                        },
                    }
                ),
            )
            monkeypatch.setattr(RolloutCollectionHelper, "setup_server_client", lambda *args: server_client)
            async with ClientSession() as session:
                monkeypatch.setattr("nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT", session)
                completions = RolloutCollectionHelper().run_examples(
                    [self._row(0)], max_resident_tasks=max_resident_tasks
                )
                consumer = asyncio.create_task(next(completions))
                await asyncio.wait_for(handler_started.wait(), timeout=5)
                await asyncio.wait_for(completions.aclose(), timeout=5)
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(consumer, timeout=5)
                await asyncio.wait_for(handler_cancelled.wait(), timeout=5)
                assert not cleanup_finished.is_set()
                release_cleanup.set()
                await asyncio.wait_for(cleanup_finished.wait(), timeout=5)
                assert middleware.num_cancelled == 1
                assert requests == ["/run"]
        finally:
            release_cleanup.set()
            if completions is not None:
                await asyncio.wait_for(completions.aclose(), timeout=5)
            if consumer is not None:
                await asyncio.wait_for(asyncio.gather(consumer, return_exceptions=True), timeout=5)
            server.should_exit = True
            await asyncio.wait_for(serve_task, timeout=5)


class TestDispatchBudget:
    """A task that cannot finish before the deadline must not be started."""

    @staticmethod
    def _row(task_index: int) -> dict:
        return {
            AGENT_REF_KEY_NAME: {"name": "my_agent"},
            TASK_INDEX_KEY_NAME: task_index,
            ROLLOUT_INDEX_KEY_NAME: 0,
        }

    def _helper(self, posted: list) -> RolloutCollectionHelper:
        async def post(server_name, url_path, json, *, _resend_after_disconnect=True, _on_transport_failure=None):  # noqa: A002
            posted.append(json[TASK_INDEX_KEY_NAME])
            return MagicMock(status=200)

        mock_server_client = MagicMock()
        mock_server_client.post = AsyncMock(side_effect=post)
        # Pre-dispatch validation reads the running config; the fake agent must
        # exist there as an agent instance or run_examples refuses the rows.
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                "my_agent": {"responses_api_agents": {"impl": {}}},
                "my_environment_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "my_agent"}}}
                },
            }
        )

        class MockHelper(RolloutCollectionHelper):
            def setup_server_client(self, *args, **kwargs):
                return mock_server_client

        return MockHelper()

    async def test_no_budget_dispatches_everything(self, monkeypatch: pytest.MonkeyPatch) -> None:
        posted: list = []
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1.0})
        )

        rows = [self._row(i) for i in range(3)]
        results = [await future for future in self._helper(posted).run_examples(rows)]

        assert sorted(posted) == [0, 1, 2]
        assert all(NG_NO_PERSIST_KEY not in result for _row, result in results)

    async def test_exhausted_budget_drains_without_dispatching(self, monkeypatch: pytest.MonkeyPatch) -> None:
        posted: list = []
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1.0})
        )

        tracker = DispatchLatencyTracker()
        rows = [self._row(i) for i in range(3)]
        results = [
            await future
            for future in self._helper(posted).run_examples(rows, dispatch_budget_s=-1.0, latency_tracker=tracker)
        ]

        assert posted == [], "no /run request may be sent once the budget is spent"
        assert tracker.drained == 3
        for _row, result in results:
            # no_persist means no row is written anywhere, so the task is
            # re-dispatched intact on the next resume.
            assert result[NG_NO_PERSIST_KEY] is True
            assert result[NG_DISPATCH_DRAINED_KEY] is True
            assert result[NG_FAILURE_CLASS_KEY] == CANCELLED
            assert NG_TERMINAL_KEY not in result
            assert "not dispatched" in result["error_message"]

    async def test_bounded_admission_still_honors_the_budget_and_input_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`max_resident_tasks` admits rows in order, and a spent budget still drains every one."""
        posted: list = []
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1.0})
        )

        rows = [self._row(i) for i in (4, 2, 7, 1)]
        semaphore = asyncio.Semaphore(1)
        results = [
            await future
            for future in self._helper(posted).run_examples(rows, semaphore=semaphore, max_resident_tasks=2)
        ]
        assert posted == [4, 2, 7, 1], "a single slot must start rows in the order given"
        assert len(results) == 4

        posted.clear()
        tracker = DispatchLatencyTracker()
        drained = [
            await future
            for future in self._helper(posted).run_examples(
                rows, semaphore=semaphore, max_resident_tasks=2, dispatch_budget_s=-1.0, latency_tracker=tracker
            )
        ]
        assert posted == []
        assert tracker.drained == 4
        assert all(result[NG_DISPATCH_DRAINED_KEY] for _row, result in drained)

    @pytest.mark.parametrize(
        "budget_s, margin_s, history",
        [(0.5, 0.0, []), (1.5, 1.0, []), (1.5, None, [1.0] * 5)],
        ids=["deadline", "margin", "adaptive-margin"],
    )
    async def test_a_row_the_budget_runs_out_on_while_its_reservation_waits_is_drained_unreserved(
        self, monkeypatch: pytest.MonkeyPatch, budget_s: float, margin_s: float | None, history: list
    ) -> None:
        # Row 0 is reserved at once. Row 1 passes the drain check, then waits 1 s for the next manifest write.
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1.0})
        )
        posted: list = []
        reserved: list = []
        tracker = DispatchLatencyTracker()
        for seconds in history:
            tracker.record(seconds)

        started = time.monotonic()
        completions = self._helper(posted)._run_examples_with_metadata(
            [self._row(0), self._row(1)],
            semaphore=asyncio.Semaphore(1),
            on_dispatch_batch=lambda rows: reserved.append([row[TASK_INDEX_KEY_NAME] for row in rows]),
            dispatch_budget_s=budget_s,
            drain_margin_s=margin_s,
            dispatch_reservation_interval_s=1.0,
            latency_tracker=tracker,
        )
        results = [(await future).result for future in completions]

        assert posted == [0]
        assert reserved == [[0]], "a row drained while waiting must not be reserved"
        assert tracker.drained == 1
        drained = [result for result in results if result.get(NG_DISPATCH_DRAINED_KEY)]
        assert len(drained) == 1 and drained[0][NG_NO_PERSIST_KEY] is True
        assert time.monotonic() - started >= 0.9, "row 1 must have passed the first check and waited"

    async def test_the_rollout_timer_starts_after_the_reservation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Row 1 waits about 1 s for the next manifest write. That wait is not rollout time.
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1.0})
        )
        posted: list = []
        reserved: list = []
        tracker = DispatchLatencyTracker()

        started = time.monotonic()
        completions = self._helper(posted)._run_examples_with_metadata(
            [self._row(0), self._row(1)],
            semaphore=asyncio.Semaphore(1),
            on_dispatch_batch=lambda rows: reserved.append([row[TASK_INDEX_KEY_NAME] for row in rows]),
            dispatch_reservation_interval_s=1.0,
            latency_tracker=tracker,
        )
        completed = {done.row[TASK_INDEX_KEY_NAME]: done for done in [await future for future in completions]}

        assert reserved == [[0], [1]]
        assert time.monotonic() - started >= 0.9, "row 1 must have waited for its reservation"
        assert completed[1].rollout_latency_ms < 500
        assert completed[1].elapsed_s < 0.5
        assert tracker.quantile(1.0) < 0.5, "the drain margin history must not include the wait"

    async def test_drain_margin_blocks_a_task_that_cannot_finish(self, monkeypatch: pytest.MonkeyPatch) -> None:
        posted: list = []
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1.0})
        )

        tracker = DispatchLatencyTracker()
        results = [
            await future
            for future in self._helper(posted).run_examples(
                [self._row(0)],
                dispatch_budget_s=60.0,
                drain_margin_s=3600.0,
                latency_tracker=tracker,
            )
        ]

        assert posted == []
        assert tracker.drained == 1
        assert "below the 3600s drain margin" in results[0][1]["error_message"]

    @pytest.mark.parametrize(
        "drain_margin_s, expected",
        [
            (None, "observed p75 task duration"),
            (600.0, "under 10 min left"),
            (0.0, "under 0 min left"),
        ],
    )
    async def test_run_from_config_announces_the_budget(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        empty_global_config: MagicMock,
        drain_margin_s: float | None,
        expected: str,
    ) -> None:
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "a"}}) + "\n"
        )
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            disable_aggregation=True,
            num_samples_in_parallel=1,
            dispatch_budget_s=1800.0,
            drain_margin_s=drain_margin_s,
        )

        class MockHelper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                futures = []
                for example in examples:
                    future = Future()
                    future.set_result(_CompletedRollout(row=example, result={"reward": 1.0}, rollout_latency_ms=None))
                    futures.append(future)
                return futures

        await MockHelper().run_from_config(config)

        out = capsys.readouterr().out
        assert "Dispatch budget: 30 min" in out
        assert expected in out
        # run_examples is stubbed here, so nothing was timed; the summary still
        # prints rather than being skipped.
        assert "No completed rollouts to report latency for." in out

    def test_dispatch_budget_requires_finite_concurrency(self, tmp_path: Path) -> None:
        with pytest.raises(
            ValueError,
            match="num_samples_in_parallel, num_samples_in_parallel_file or max_resident_rollout_tasks",
        ):
            RolloutCollectionConfig(
                input_jsonl_fpath=str(tmp_path / "input.jsonl"),
                output_jsonl_fpath=str(tmp_path / "output.jsonl"),
                dispatch_budget_s=1800.0,
            )

    def test_dispatch_budget_accepts_a_limit_that_follows_a_file(self, tmp_path: Path) -> None:
        RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            dispatch_budget_s=1800.0,
            num_samples_in_parallel_file=str(tmp_path / "parallel-limit"),
        )

    def test_dispatch_budget_accepts_max_resident_rollout_tasks_without_num_samples_in_parallel(
        self, tmp_path: Path
    ) -> None:
        RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            dispatch_budget_s=1800.0,
            max_resident_rollout_tasks=4,
        )

    @pytest.mark.parametrize("concurrency", [0, -1])
    def test_concurrency_must_always_be_positive(self, tmp_path: Path, concurrency: int) -> None:
        with pytest.raises(ValueError, match="greater than 0"):
            RolloutCollectionConfig(
                input_jsonl_fpath=str(tmp_path / "input.jsonl"),
                output_jsonl_fpath=str(tmp_path / "output.jsonl"),
                num_samples_in_parallel=concurrency,
            )

    async def test_zero_budget_drains_rather_than_disabling_the_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """0.0 is a spent budget, not an absent one -- truthiness gets this wrong."""
        posted: list = []
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1.0})
        )

        tracker = DispatchLatencyTracker()
        results = [
            await future
            for future in self._helper(posted).run_examples(
                [self._row(0)], dispatch_budget_s=0.0, latency_tracker=tracker
            )
        ]

        assert posted == []
        assert tracker.drained == 1
        assert results[0][1][NG_NO_PERSIST_KEY] is True

    async def test_generous_budget_still_dispatches(self, monkeypatch: pytest.MonkeyPatch) -> None:
        posted: list = []
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1.0})
        )

        tracker = DispatchLatencyTracker()
        results = [
            await future
            for future in self._helper(posted).run_examples(
                [self._row(0)], dispatch_budget_s=3600.0, drain_margin_s=1.0, latency_tracker=tracker
            )
        ]

        assert posted == [0]
        assert tracker.drained == 0
        # run_examples returns the raw /run result; latency lives on _CompletedRollout.
        assert results[0][1] == {"reward": 1.0}
        # The completed rollout is timed, so the adaptive margin has a basis.
        assert tracker.quantile(0.5) is not None

    @pytest.mark.parametrize(("preloaded_s", "recorded"), [(3600.0, False), (1e-9, True)])
    async def test_a_failed_run_feeds_the_margin_only_when_it_ran_long(
        self, monkeypatch: pytest.MonkeyPatch, preloaded_s: float, recorded: bool
    ) -> None:
        """A failure counts toward the adaptive margin only when it is at least as long as the median."""
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock(side_effect=http_error(502))
        )
        tracker = DispatchLatencyTracker()
        for _ in range(5):
            tracker.record(preloaded_s)

        results = [
            await future
            for future in self._helper([])._run_examples_with_metadata(
                [self._row(0)],
                dispatch_budget_s=3600.0,
                drain_margin_s=1.0,
                latency_tracker=tracker,
                route_failures_to_sidecar=True,
            )
        ]

        assert results[0].result[NG_FAILURE_CLASS_KEY] is not None
        assert (len(tracker._durations) == 6) is recorded

    @pytest.mark.parametrize("field", ["dispatch_budget_s", "drain_margin_s"])
    def test_budget_and_margin_cannot_be_negative(self, tmp_path: Path, field: str) -> None:
        with pytest.raises(ValidationError, match="greater than or equal to 0"):
            RolloutCollectionConfig(
                input_jsonl_fpath=str(tmp_path / "input.jsonl"),
                output_jsonl_fpath=str(tmp_path / "output.jsonl"),
                num_samples_in_parallel=1,
                **{field: -1.0},
            )

    @staticmethod
    def _write_inputs(tmp_path: Path, count: int) -> Path:
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(
            b"".join(
                orjson.dumps(
                    {"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "my_agent"}, "x": i}
                )
                + b"\n"
                for i in range(count)
            )
        )
        return input_fpath

    async def test_drained_rows_skip_token_capture_and_progress_metrics(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A row the budget never started is not a rollout.

        When the budget runs out the whole queue drains at once. Treated as rollouts, those rows
        reached token finalization as masked "nothing recorded" captures and could trip
        max_mask_fraction, aborting the in-flight rollouts the budget exists to protect.
        """
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "get_global_config_dict",
            lambda: {
                "token_id_capture": {
                    "enabled": True,
                    "all_agents": True,
                    "sink": "framework.capture:Sink",
                    "rebuild_response": True,
                    "lineage_store": f"{__name__}:_StubLineageStore",
                    "max_mask_fraction": 0.5,
                    "mask_fraction_min_samples": 1,
                }
            },
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "installed_token_source", lambda: object())
        finalized: list[dict] = []

        async def finalize(result: dict, source: object, **kwargs: object) -> dict:
            finalized.append(result)
            # The real finalizer masks a rollout that recorded nothing, as a drained row would.
            return {MASK_SAMPLE_KEY: NG_DISPATCH_DRAINED_KEY in result, "metrics": {}}

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "finalize_rollout_token_capture", finalize)
        outcomes: list[str] = []
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_metrics_exporter_active", lambda: True)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "record_rollout_completed",
            lambda outcome, **kw: outcomes.append(outcome),
        )

        # Each /run takes 25 s of a 60 s budget: three rows start and the other four drain.
        clock = SimpleNamespace(now=0.0)
        real_time = nemo_gym.rollouts.rollout_collection.time
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "time",
            SimpleNamespace(monotonic=lambda: clock.now, time=real_time.time),
        )

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            clock.now += 25.0
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        output_fpath = tmp_path / "output.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_inputs(tmp_path, 7)),
            output_jsonl_fpath=str(output_fpath),
            disable_aggregation=True,
            num_samples_in_parallel=1,
            dispatch_budget_s=60.0,
        )

        results = await RolloutCollectionHelper().run_from_config(config)

        assert len(finalized) == 3
        assert not any(NG_DISPATCH_DRAINED_KEY in result for result in finalized)
        assert sum(bool(result.get(NG_DISPATCH_DRAINED_KEY)) for result in results) == 4
        persisted = [orjson.loads(line) for line in output_fpath.read_bytes().splitlines()]
        assert [row[TASK_INDEX_KEY_NAME] for row in persisted] == [0, 1, 2]
        assert _failures_path_for(output_fpath).read_bytes() == b""
        out = capsys.readouterr().out
        assert "Found 3 / 7 " in out and "Found 4 / 7 " not in out
        assert "Drained (not dispatched, no time left in the budget): 4." in out
        # Drained rows never ran, so the attempt counter sees only the three that did.
        assert outcomes == ["scored"] * 3

    @pytest.mark.parametrize("count_missing", [False, True], ids=["default", "missing counted as zero"])
    async def test_a_run_that_drained_everything_says_so(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, count_missing: bool
    ) -> None:
        """With aggregation disabled this run scores nothing, so counting missing rows cannot rescue it."""
        posted: list = []

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            posted.append(json)
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(self._write_inputs(tmp_path, 2)),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            disable_aggregation=True,
            num_samples_in_parallel=1,
            dispatch_budget_s=0.0,
            count_missing_rollouts_as_zero=count_missing,
        )

        with pytest.raises(RuntimeError, match="2 of them were never started because dispatch_budget_s ran out"):
            await RolloutCollectionHelper().run_from_config(config)
        assert posted == []

    @pytest.mark.parametrize("record_omitted", [False, True], ids=["omitted unrecorded", "omitted recorded"])
    async def test_rows_the_budget_never_started_count_as_zero_until_resume_runs_them(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, record_omitted: bool
    ) -> None:
        """A drained row leaves no attempt, so count_missing_rollouts_as_zero scores it like a lost one.

        A row recorded for it under record_omitted_rollouts changes neither the score nor what resume runs.
        """
        posted: list = []

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                posted.append(json)
                return FakeResponse(200, {"response": {}, "reward": 1.0})
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        output_fpath = tmp_path / "output.jsonl"
        metrics_fpath = output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")

        def config(**overrides) -> RolloutCollectionConfig:
            return RolloutCollectionConfig(
                input_jsonl_fpath=str(self._write_inputs(tmp_path, 2)),
                output_jsonl_fpath=str(output_fpath),
                num_samples_in_parallel=1,
                count_missing_rollouts_as_zero=True,
                record_omitted_rollouts=record_omitted,
                disable_health_check=True,
                dispatch_reservation_interval_s=0.0,
                **overrides,
            )

        await RolloutCollectionHelper().run_from_config(config(dispatch_budget_s=0.0))
        assert posted == []
        assert orjson.loads(metrics_fpath.read_bytes())[0]["key_metrics"] == {"mean/reward": 0.0}
        sidecar = _failures_path_for(output_fpath).read_bytes().splitlines()
        assert len(sidecar) == (2 if record_omitted else 0)

        # The zeros lived in the metrics only, so the resumed run dispatches both rows and scores them.
        await RolloutCollectionHelper().run_from_config(config(resume_from_cache=True))
        assert len(posted) == 2
        assert orjson.loads(metrics_fpath.read_bytes())[0]["key_metrics"] == {"mean/reward": 1.0}


class TestDispatchOrderReachesTheServer:
    """List order is not dispatch order unless the tasks are scheduled in order.

    `asyncio.as_completed` builds its task set from `set(fs)`, so handing it bare
    coroutines scrambles them before any of them reaches the semaphore -- which
    made `dispatch_longest_first` a no-op while its unit test still passed.
    """

    async def test_rows_hit_the_server_in_list_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1.0})
        )

        posted: list = []

        async def post(server_name, url_path, json, *, _resend_after_disconnect=True, _on_transport_failure=None):  # noqa: A002
            posted.append(json[TASK_INDEX_KEY_NAME])
            await asyncio.sleep(0)
            return MagicMock(status=200)

        mock_server_client = MagicMock()
        mock_server_client.post = AsyncMock(side_effect=post)
        mock_server_client.global_config_dict = OmegaConf.create(
            {
                "my_agent": {"responses_api_agents": {"impl": {}}},
                "my_environment_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "my_agent"}}}
                },
            }
        )

        class MockHelper(RolloutCollectionHelper):
            def setup_server_client(self, *args, **kwargs):
                return mock_server_client

        rows = [
            {
                AGENT_REF_KEY_NAME: {"name": "my_agent"},
                TASK_INDEX_KEY_NAME: i,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
            for i in range(12)
        ]
        # Concurrency 1 so acquisition order is unambiguous.
        semaphore = asyncio.Semaphore(1)
        for future in MockHelper().run_examples(rows, semaphore=semaphore):
            await future

        assert posted == list(range(12))

    def test_rows_are_scheduled_when_iteration_starts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Calling run_examples schedules nothing, so it may be built outside the loop that consumes it."""
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "raise_for_status", AsyncMock())
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_response_json", AsyncMock(return_value={"reward": 1.0})
        )
        posted: list = []
        rows = [TestDispatchBudget._row(i) for i in range(3)]

        futures = TestDispatchBudget()._helper(posted).run_examples(rows)

        async def consume() -> list:
            return [await future for future in futures]

        results = asyncio.run(consume())

        assert posted == [0, 1, 2]
        assert [result for _row, result in results] == [{"reward": 1.0}] * 3


class TestLongestFirstDispatch:
    """On resume, known-long tasks go first so they don't straddle the boundary."""

    @staticmethod
    def _write_resume_state(tmp_path: Path, failures: list, **config_overrides: bool) -> RolloutCollectionConfig:
        materialized = [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "input": True} for i in range(4)]
        (tmp_path / "output_materialized_inputs.jsonl").write_bytes(
            b"\n".join(map(orjson.dumps, materialized)) + b"\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        output_jsonl_fpath.write_bytes(b"")

        failures_fpath = _failures_path_for(output_jsonl_fpath)
        if failures:
            failures_fpath.write_bytes(b"\n".join(map(orjson.dumps, failures)) + b"\n")

        return RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(output_jsonl_fpath),
            # Off by default upstream: opt in explicitly for these tests.
            dispatch_longest_first=True,
            **config_overrides,
        )

    def test_known_timings_lead_unseen_rows_keep_order(self, tmp_path: Path) -> None:
        # Task 2 ran longest, task 0 next; tasks 1 and 3 have never been timed.
        failures = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "elapsed_seconds": 600},
            {TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0, "elapsed_seconds": 9000},
        ]
        config = self._write_resume_state(tmp_path, failures)

        input_rows, *_ = RolloutCollectionHelper()._load_from_cache(config)

        assert [r[TASK_INDEX_KEY_NAME] for r in input_rows] == [2, 0, 1, 3]

    def test_longest_attempt_wins_when_a_task_failed_twice(self, tmp_path: Path) -> None:
        failures = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "elapsed_seconds": 30},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "elapsed_seconds": 9000},
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "elapsed_seconds": 60},
        ]
        config = self._write_resume_state(tmp_path, failures)

        input_rows, *_ = RolloutCollectionHelper()._load_from_cache(config)

        assert [r[TASK_INDEX_KEY_NAME] for r in input_rows][:2] == [0, 1]

    def test_disabled_preserves_input_order(self, tmp_path: Path) -> None:
        failures = [{TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0, "elapsed_seconds": 9000}]
        config = self._write_resume_state(tmp_path, failures)
        config.dispatch_longest_first = False

        input_rows, *_ = RolloutCollectionHelper()._load_from_cache(config)

        assert [r[TASK_INDEX_KEY_NAME] for r in input_rows] == [0, 1, 2, 3]

    def test_fresh_run_without_timings_is_untouched(self, tmp_path: Path) -> None:
        config = self._write_resume_state(tmp_path, [])

        input_rows, *_ = RolloutCollectionHelper()._load_from_cache(config)

        assert [r[TASK_INDEX_KEY_NAME] for r in input_rows] == [0, 1, 2, 3]

    def test_timeout_failures_are_retried_not_gated(self, tmp_path: Path) -> None:
        """A legacy terminal timeout is a statement about load, not the task."""
        failures = [
            {
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "elapsed_seconds": 12600,
                NG_FAILURE_CLASS_KEY: "timeout_exceeded",
                NG_TERMINAL_KEY: True,
            }
        ]
        config = self._write_resume_state(tmp_path, failures, retry_terminal_timeouts=True)

        input_rows, *_ = RolloutCollectionHelper()._load_from_cache(config)

        assert 1 in [r[TASK_INDEX_KEY_NAME] for r in input_rows]

    def test_terminal_timeout_stays_gated_by_default(self, tmp_path: Path) -> None:
        """Without the opt-in, an agent that stamps its timeouts terminal keeps them gated."""
        failures = [
            {
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "elapsed_seconds": 12600,
                NG_FAILURE_CLASS_KEY: "timeout_exceeded",
                NG_TERMINAL_KEY: True,
            },
            # Not stamped terminal: retried in both modes.
            {TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "timeout_exceeded"},
        ]
        config = self._write_resume_state(tmp_path, failures)

        input_rows, *_ = RolloutCollectionHelper()._load_from_cache(config)

        assert [r[TASK_INDEX_KEY_NAME] for r in input_rows] == [0, 2, 3]

    def test_explicitly_terminal_rows_stay_gated(self, tmp_path: Path) -> None:
        failures = [{TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, NG_TERMINAL_KEY: True}]
        for retry_terminal_timeouts in (False, True):
            config = self._write_resume_state(tmp_path, failures, retry_terminal_timeouts=retry_terminal_timeouts)

            input_rows, *_ = RolloutCollectionHelper()._load_from_cache(config)

            assert 1 not in [r[TASK_INDEX_KEY_NAME] for r in input_rows]


class TestResubmitAttemptBudget:
    def test_a_resubmit_offset_gives_capped_rows_a_fresh_budget(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", raising=False)
        key = lambda i: {TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0}
        (tmp_path / "output_materialized_inputs.jsonl").write_bytes(
            b"".join(orjson.dumps(key(i)) + b"\n" for i in range(3))
        )
        output = tmp_path / "output.jsonl"
        output.write_bytes(b"")
        # Task 0 hit the cap, task 1 is terminal, then a resubmit; task 2 failed once after it.
        rows = [key(0)] * _DEFAULT_MAX_ROLLOUT_ATTEMPTS + [{**key(1), "_ng_failure_terminal": True}]
        (tmp_path / "output_resubmit_offset").write_text(f"{len(rows)}\n")
        rows.append(key(2))
        _failures_path_for(output).write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"), output_jsonl_fpath=str(output), resume_from_cache=True
        )

        input_rows, *_ = RolloutCollectionHelper()._load_from_cache(config)

        attempts = {r[TASK_INDEX_KEY_NAME]: r.get(ATTEMPT_INDEX_KEY_NAME) for r in input_rows}
        assert attempts == {0: _DEFAULT_MAX_ROLLOUT_ATTEMPTS, 2: 1}


class TestIsTerminalFailure:
    """The failure contract is opt-in; off, a row is terminal iff it is stamped terminal."""

    @pytest.mark.parametrize(
        ("failure_class", "stamped", "off", "on"),
        [
            ("timeout_exceeded", True, True, False),
            ("timeout_exceeded", False, False, False),
            ("agent_run_error", True, True, True),
            ("agent_run_error", False, False, False),
            (None, True, True, True),
            (None, False, False, False),
        ],
    )
    def test_off_matches_the_terminal_flag_and_on_applies_the_contract(
        self, failure_class: str | None, stamped: bool, off: bool, on: bool
    ) -> None:
        row: dict = {}
        if failure_class is not None:
            row[NG_FAILURE_CLASS_KEY] = failure_class
        if stamped:
            row[NG_TERMINAL_KEY] = True

        assert is_terminal_failure(row) is off
        assert is_terminal_failure(row, retry_terminal_timeouts=True) is on

    def test_config_defaults_are_off(self, tmp_path: Path) -> None:
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"), output_jsonl_fpath=str(tmp_path / "output.jsonl")
        )

        assert config.retry_terminal_timeouts is False


class TestExpandInputGlob:
    """`_expand_input_glob` accepts a single glob, a comma-separated list of globs, or a mix.

    Mirrors the multi-pattern conventions used elsewhere in NeMo Skills
    (e.g. comma-separated `config_paths` on `ns nemo_gym_rollouts`).
    """

    def test_single_path(self, tmp_path: Path) -> None:
        a = tmp_path / "a.jsonl"
        a.write_text("{}\n")
        assert _expand_input_glob(str(a)) == [str(a)]

    def test_single_glob(self, tmp_path: Path) -> None:
        for i in range(3):
            (tmp_path / f"rollouts-chunk{i}.jsonl").write_text("{}\n")
        result = _expand_input_glob(str(tmp_path / "rollouts-chunk*.jsonl"))
        assert result == sorted(str(tmp_path / f"rollouts-chunk{i}.jsonl") for i in range(3))

    def test_rollout_glob_excludes_failure_sidecars_and_materialized_inputs(self, tmp_path: Path) -> None:
        rollout = tmp_path / "rollouts-rs0-chunk0.jsonl"
        failure = tmp_path / "rollouts-rs0-chunk0_failures.jsonl"
        rollout.write_text("{}\n")
        failure.write_text("{}\n")
        materialized_path_for(rollout).write_text("{}\n")

        assert _expand_input_glob(str(tmp_path / "rollouts-rs*-chunk*.jsonl")) == [str(rollout)]

    def test_comma_separated_paths(self, tmp_path: Path) -> None:
        a = tmp_path / "a.jsonl"
        b = tmp_path / "b.jsonl"
        a.write_text("{}\n")
        b.write_text("{}\n")
        result = _expand_input_glob(f"{a},{b}")
        assert set(result) == {str(a), str(b)}

    def test_comma_separated_globs(self, tmp_path: Path) -> None:
        for sub in ("run1", "run2"):
            (tmp_path / sub).mkdir()
            (tmp_path / sub / "rollouts.jsonl").write_text("{}\n")
            (tmp_path / sub / "extra.txt").write_text("ignore me")
        result = _expand_input_glob(f"{tmp_path / 'run1' / 'rollouts*.jsonl'},{tmp_path / 'run2' / 'rollouts*.jsonl'}")
        assert set(result) == {
            str(tmp_path / "run1" / "rollouts.jsonl"),
            str(tmp_path / "run2" / "rollouts.jsonl"),
        }

    def test_whitespace_around_commas_is_stripped(self, tmp_path: Path) -> None:
        a = tmp_path / "a.jsonl"
        b = tmp_path / "b.jsonl"
        a.write_text("{}\n")
        b.write_text("{}\n")
        result = _expand_input_glob(f"  {a}  ,  {b}  ")
        assert set(result) == {str(a), str(b)}

    def test_overlapping_patterns_dedup(self, tmp_path: Path) -> None:
        """A file matched by two patterns appears once in the output."""
        a = tmp_path / "a.jsonl"
        a.write_text("{}\n")
        result = _expand_input_glob(f"{tmp_path / '*.jsonl'},{a}")
        assert result == [str(a)]

    def test_no_matches_returns_empty(self, tmp_path: Path) -> None:
        assert _expand_input_glob(str(tmp_path / "nonexistent-*.jsonl")) == []

    def test_empty_strings_in_csv_are_dropped(self, tmp_path: Path) -> None:
        """Trailing/leading commas don't produce an empty-pattern glob that matches everything."""
        a = tmp_path / "a.jsonl"
        a.write_text("{}\n")
        result = _expand_input_glob(f",{a},,")
        assert result == [str(a)]


class TestDisableAggregationAndCallerTaskIndex:
    """Branches added for sharded rollouts: `disable_aggregation` flag and
    caller-provided `_ng_task_index`. Both must be backward-compatible with
    the existing default-on aggregation + auto-numbering behaviour.
    """

    async def test_run_from_config_disable_aggregation_skips_call(
        self, tmp_path: Path, empty_global_config: MagicMock
    ) -> None:
        """When disable_aggregation=True, _call_aggregate_metrics MUST NOT run.

        Shows up in chunked-rollouts flows where the aggregation pass is deferred
        to a single ng_aggregate_rollouts run over the union of shards.
        """
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "a"}, "x": 0}) + "\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"

        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(output_jsonl_fpath),
            disable_aggregation=True,
            num_repeats=1,
        )

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                futures = []
                for ex in examples:
                    fut = Future()
                    fut.set_result(
                        _CompletedRollout(row=ex, result={"response": {"usage": {}}}, rollout_latency_ms=None)
                    )
                    futures.append(fut)
                return futures

            async def _call_aggregate_metrics(
                self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
            ):
                raise AssertionError("aggregator must not run when disable_aggregation=True")

        await Helper().run_from_config(config)

        # Rollouts file written (proves the rollout phase ran); aggregator file absent.
        assert output_jsonl_fpath.exists()
        assert not (tmp_path / "output_aggregate_metrics.json").exists()
        assert not (tmp_path / "quality_summary.json").exists()
        assert not (tmp_path / "rollout_verdicts.jsonl").exists()

    def test_preprocess_honors_caller_task_index(self, tmp_path: Path) -> None:
        """A row arriving with `_ng_task_index` pre-set is used verbatim â€” the
        original `row_to_task_idx` auto-numbering is bypassed. This is the seam
        an upstream slicer relies on to keep task identifiers globally-stable
        across shards.
        """
        fpath = tmp_path / "input.jsonl"
        rows = [
            # Same prompt twice with *different* caller-stamped indices â€” must
            # NOT be collapsed to one task by the row_str dedup path.
            {"responses_create_params": {"input": []}, "agent_ref": {"name": "a"}, TASK_INDEX_KEY_NAME: 42},
            {"responses_create_params": {"input": []}, "agent_ref": {"name": "a"}, TASK_INDEX_KEY_NAME: 99},
            # And a third row with no caller index â€” auto-numbering still applies.
            {"responses_create_params": {"input": []}, "agent_ref": {"name": "a"}, "diff": "row"},
        ]
        fpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

        config = RolloutCollectionConfig(
            agent_name="a",
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            num_repeats=1,
        )

        result = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        indices = [r[TASK_INDEX_KEY_NAME] for r in result]

        # Caller-provided indices preserved; the no-index row gets an auto-generated
        # one starting at 0 (the row_to_task_idx counter is independent of caller stamps).
        assert indices[:2] == [42, 99]
        assert indices[2] == 0  # auto-assigned; not 100 or 43


class TestRolloutAggregationHelper:
    """End-to-end shape of `ng_aggregate_rollouts`: glob â†’ load â†’ sort â†’ aggregate."""

    async def test_run_from_config_full_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # Two shards. Records have globally-stamped task indices (out of order)
        # â€” the helper should sort by (task_index, rollout_index) before calling
        # _call_aggregate_metrics so downstream groupby is deterministic.
        shard0 = tmp_path / "rollouts-chunk0.jsonl"
        shard1 = tmp_path / "rollouts-chunk1.jsonl"
        records_shard0 = [
            {
                AGENT_REF_KEY_NAME: {"name": "a"},
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "response": {"usage": {"x": 2}},
                "reward": 1.0,
            },
            {
                AGENT_REF_KEY_NAME: {"name": "a"},
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "response": {"usage": {"x": 1}},
                "reward": 0.0,
            },
        ]
        records_shard1 = [
            {
                AGENT_REF_KEY_NAME: {"name": "a"},
                TASK_INDEX_KEY_NAME: 2,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "response": {"usage": {"x": 3}},
                "reward": 1.0,
            },
        ]
        shard0.write_text("\n".join(json.dumps(r) for r in records_shard0) + "\n")
        shard1.write_text("\n".join(json.dumps(r) for r in records_shard1) + "\n")

        output_fpath = tmp_path / "rollouts.jsonl"

        captured: dict[str, list] = {}

        async def fake_call(
            self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
        ):
            captured["results"] = results
            captured["rows"] = rows
            captured["output_fpath"] = output_fpath
            # Touch a sentinel file so the helper's return value is meaningful.
            metrics_fpath = output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")
            metrics_fpath.write_text("[]")
            return metrics_fpath

        monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", fake_call)

        cfg = RolloutAggregationConfig(
            input_glob=f"{shard0},{shard1}",
            output_jsonl_fpath=str(output_fpath),
            merge_shards=True,
        )
        metrics_fpath = await RolloutAggregationHelper().run_from_config(cfg)

        # 3 records total, sorted by (task_index, rollout_index): tasks 0, 1, 2.
        assert [r[TASK_INDEX_KEY_NAME] for r in captured["results"]] == [0, 1, 2]
        # rows passed twice == results (helper uses results both ways since each
        # row already carries AGENT_REF_KEY_NAME).
        assert captured["rows"] is captured["results"]
        # Merged shard concatenation honoured (merge_shards=True).
        assert output_fpath.exists()
        assert sum(1 for _ in output_fpath.open()) == 3
        # Metrics file path returned and points next to the merged JSONL.
        assert metrics_fpath == tmp_path / "rollouts_aggregate_metrics.json"
        assert metrics_fpath.exists()

    async def test_merged_rows_keep_the_media_they_reference_beside_their_shards(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A row that keeps its media beside its shard (``row_media: reference`` without a capture dir) names it
        relative to the shard's directory. Merged into a file in another directory, it still restores and exports to
        ATIF; the shards are unchanged."""
        from nemo_gym.trajectory.atif_export import ExportAtifConfig, export_rollouts_to_atif
        from nemo_gym.trajectory.row_media import (
            reference_row_media,
            restore_row_media,
            rollouts_media_location,
            row_media_dirs,
        )
        from tests.unit_tests.trajectory.test_atif_export import _canonical_rollout

        def inline_row(task: int) -> dict:
            row = _canonical_rollout(task_index=task, rollout_index=0)
            row["_ng_rollout_id"] = f"{task}-0"
            screenshot = {"type": "input_image", "image_url": "data:image/png;base64," + "QUJDRA"[task] * 4000}
            row["ng_agent_observations"] = {"source": "test", "records": [{"conversation": [screenshot]}]}
            return row

        # Shards in two other directories, one of them with two stems, and one beside the merged file.
        out = tmp_path / "out"
        shards = [
            tmp_path / "a" / "rollouts-chunk0.jsonl",
            tmp_path / "b" / "run-1.jsonl",
            tmp_path / "b" / "run-2.jsonl",
        ]
        shards.append(out / "shard-3.jsonl")
        inline = [inline_row(task) for task in range(len(shards))]
        for task, shard in enumerate(shards):
            shard.parent.mkdir(exist_ok=True)
            row = deepcopy(inline[task])
            assert reference_row_media(row, rollouts_media_location(shard, f"{task}-0")).references == 1
            shard.write_bytes(orjson.dumps(row) + b"\n")
        # And a managed run's shard, read through its store.
        from nemo_gym.rollouts.rollout_recovery import RunManifest
        from nemo_gym.rollouts.rollout_store import RolloutStore

        managed, task = tmp_path / "c" / "rollouts.jsonl", len(shards)
        managed.parent.mkdir()
        rows = [{TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: 0, AGENT_REF_KEY_NAME: inline[0]["agent_ref"]}]
        (managed.parent / "source.jsonl").write_bytes(orjson.dumps(rows[0]) + b"\n")
        agents = {"simple_agent": {"responses_api_agents": {}}}
        with RolloutStore.start_or_resume(
            managed,
            lambda: (rows, RunManifest.create(managed.parent / "source.jsonl", rows, {}, agents)),
            resume=False,
        ) as store:
            (pending,) = store.pending()
            store.record_dispatch(pending)
            row = pending | inline_row(task)
            inline.append(deepcopy(row))
            assert reference_row_media(row, rollouts_media_location(managed, f"{task}-0")).references == 1
            store.record_outcome(row)
        shards.append(managed)
        saved = {shard: shard.read_bytes() for shard in shards}

        async def no_metrics(self, results, rows, output_fpath, **kwargs):
            metrics_fpath = output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")
            metrics_fpath.write_text("[]")
            return metrics_fpath

        monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", no_metrics)
        merged = out / "merged.jsonl"
        await RolloutAggregationHelper().run_from_config(
            RolloutAggregationConfig(
                input_glob=",".join(str(shard) for shard in shards), output_jsonl_fpath=str(merged), merge_shards=True
            )
        )

        assert {shard: shard.read_bytes() for shard in shards} == saved
        capture_dirs, rollouts_dir = row_media_dirs(merged)
        rows = [orjson.loads(line) for line in merged.read_bytes().splitlines()]
        assert [restore_row_media(row, capture_dirs=capture_dirs, rollouts_dir=rollouts_dir) for row in rows] == inline
        reference = tmp_path / "inline" / "rollouts.jsonl"
        reference.parent.mkdir()
        reference.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in inline))
        for source, atif in ((merged, tmp_path / "merged-atif"), (reference, tmp_path / "inline-atif")):
            export_rollouts_to_atif(
                ExportAtifConfig(rollouts_jsonl_fpath=source, output_dirpath=atif, session_id="s", agent_version="1")
            )
        # One trajectory per rollout, beside a manifest that names each file's source.
        exported = sorted(path.name for path in (tmp_path / "inline-atif").glob("*-0.json"))
        assert len(exported) == len(shards)
        for name in exported:
            assert (tmp_path / "merged-atif" / name).read_bytes() == (tmp_path / "inline-atif" / name).read_bytes()

    async def test_run_from_config_no_matches_raises(self, tmp_path: Path) -> None:
        cfg = RolloutAggregationConfig(
            input_glob=str(tmp_path / "nothing-matches-*.jsonl"),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        )
        with pytest.raises(FileNotFoundError, match="No shards matched"):
            await RolloutAggregationHelper().run_from_config(cfg)

    async def test_run_from_config_exports_failures_and_retries_of_every_shard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both shards number their tasks from 0, so a rollout one shard lost is not hidden by the other."""
        shards = [tmp_path / "shard0.jsonl", tmp_path / "shard1.jsonl"]
        landed = {AGENT_REF_KEY_NAME: {"name": "a"}, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0}
        shards[0].write_text(json.dumps({**landed, TASK_INDEX_KEY_NAME: 0, "_ng_environment_server": "env_0"}) + "\n")
        shards[1].write_text(json.dumps({**landed, TASK_INDEX_KEY_NAME: 1, "_ng_environment_server": "env_1"}) + "\n")
        failure = {AGENT_REF_KEY_NAME: {"name": "a"}, ROLLOUT_INDEX_KEY_NAME: 0, "_ng_environment_server": "env_1"}
        # Shard 1 lost task 0 at the default cap of 3 and landed task 1 on its second attempt.
        _failures_path_for(shards[1]).write_text(
            "".join(
                json.dumps({**failure, TASK_INDEX_KEY_NAME: task, NG_FAILURE_CLASS_KEY: failure_class}) + "\n"
                for task, failure_class in [
                    (0, "transient"),
                    (0, "transient"),
                    (0, "timeout_exceeded"),
                    (1, "transient"),
                ]
            )
        )

        async def _noop(
            self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
        ):
            m = output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")
            m.write_text("[]")
            return m

        monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", _noop)
        monkeypatch.delenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", raising=False)
        exported: dict[str, float] = {}
        monkeypatch.setattr("nemo_gym.rollouts.rollout_collection.get_exporters", lambda: ["any"])
        monkeypatch.setattr(
            "nemo_gym.rollouts.rollout_collection.export_metrics", lambda metrics, **kw: exported.update(metrics)
        )
        cfg = RolloutAggregationConfig(
            input_glob=f"{shards[0]},{shards[1]}",
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            merge_shards=False,
            disable_health_check=True,
        )
        await RolloutAggregationHelper().run_from_config(cfg)

        assert {k: v for k, v in exported.items() if k.startswith(("coverage/", "retries/"))} == {
            "coverage/known": 0,
            "coverage/measured": 2,
            "coverage/masked": 0,
            "coverage/unscored": 0,
            "coverage/scored": 2,
            "coverage/failed/timeout_exceeded": 1,
            "coverage/failed/transient": 0,
            "retries/attempts": 4,
            "retries/rollouts_retried": 2,
            "retries/at_cap": 1,
            "retries/max_attempts": 3,
        }

    async def test_run_from_config_merge_shards_false_skips_concat(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shard = tmp_path / "shard.jsonl"
        record = {
            AGENT_REF_KEY_NAME: {"name": "a"},
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
            "response": {"usage": {}},
            "reward": 0.5,
        }
        shard.write_text(json.dumps(record) + "\n")
        output_fpath = tmp_path / "rollouts.jsonl"

        async def _noop(
            self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
        ):
            m = output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")
            m.write_text("[]")
            return m

        monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", _noop)
        cfg = RolloutAggregationConfig(
            input_glob=str(shard),
            output_jsonl_fpath=str(output_fpath),
            merge_shards=False,
        )
        await RolloutAggregationHelper().run_from_config(cfg)

        # merge_shards=False â‡’ no concatenated rollouts file is written, even
        # though output_jsonl_fpath is used to derive the metrics path.
        assert not output_fpath.exists()
        assert (tmp_path / "rollouts_aggregate_metrics.json").exists()

    @pytest.mark.parametrize("include_successful_agent", [False, True])
    async def test_standalone_aggregation_repairs_a_failed_agent_entry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, include_successful_agent: bool
    ) -> None:
        """Failed single- and multi-agent aggregation keeps repairable metrics but raises."""
        shard = tmp_path / "shard.jsonl"
        records = [
            {
                AGENT_REF_KEY_NAME: {"name": "agent_a"},
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "reward": 1.0,
            },
            {
                AGENT_REF_KEY_NAME: {"name": "agent_b"},
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "reward": 0.0,
            },
        ]
        if not include_successful_agent:
            records = records[1:]
        shard.write_bytes(b"\n".join(orjson.dumps(record) for record in records) + b"\n")
        fail_agent_b = True

        async def post(server_name: str, url_path: str, json: AggregateMetricsRequest) -> FakeResponse:
            assert url_path == "/aggregate_metrics"
            if server_name == "agent_b_environment_server" and fail_agent_b:
                return FakeResponse(500)
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post), agent_names=("agent_a", "agent_b"))
        config = RolloutAggregationConfig(
            input_glob=str(shard),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            disable_health_check=True,
        )

        with pytest.raises(RuntimeError, match="Aggregation failed for agents: agent_b"):
            await RolloutAggregationHelper().run_from_config(config)
        metrics_fpath = tmp_path / "rollouts_aggregate_metrics.json"
        first_attempt = orjson.loads(metrics_fpath.read_bytes())
        assert first_attempt[-1][AGGREGATION_ERROR_KEY]["http_status"] == 500
        if include_successful_agent:
            assert AGGREGATION_ERROR_KEY not in first_attempt[0]
            assert first_attempt[0]["key_metrics"]["mean/reward"] == 1.0

        fail_agent_b = False
        repaired_fpath = await RolloutAggregationHelper().run_from_config(config)

        assert repaired_fpath == metrics_fpath
        repaired = orjson.loads(repaired_fpath.read_bytes())
        assert not any(AGGREGATION_ERROR_KEY in entry for entry in repaired)
        assert repaired[-1]["key_metrics"]["mean/reward"] == 0.0
        if include_successful_agent:
            assert repaired[0]["key_metrics"]["mean/reward"] == 1.0

    async def test_health_failure_does_not_fail_aggregation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        shard = tmp_path / "shard.jsonl"
        shard.write_text(
            json.dumps(
                {
                    AGENT_REF_KEY_NAME: {"name": "a"},
                    TASK_INDEX_KEY_NAME: 0,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    "response": {"usage": {}},
                    "reward": 0.5,
                }
            )
            + "\n"
        )
        output_fpath = tmp_path / "rollouts.jsonl"

        async def fake_call(
            self, results, rows, output_fpath, *, raise_on_error: bool = True, export: bool = True, timeout_s=None
        ):
            metrics_path = output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")
            metrics_path.write_text("[]")
            return metrics_path

        caller_thread = get_ident()
        health_thread = None

        def broken_health_check(*args, **kwargs):
            nonlocal health_thread
            health_thread = get_ident()
            raise RuntimeError("health failed")

        monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", fake_call)
        monkeypatch.setattr("nemo_gym.rollouts.rollout_health.run_health_checks", broken_health_check)
        config = RolloutAggregationConfig(
            input_glob=str(shard),
            output_jsonl_fpath=str(output_fpath),
            merge_shards=True,
        )

        metrics_path = await RolloutAggregationHelper().run_from_config(config)

        assert metrics_path.exists()
        assert output_fpath.exists()
        assert health_thread is not None
        assert health_thread != caller_thread
        assert "Rollout health checks failed after aggregation" in caplog.text

    @staticmethod
    def _serve(monkeypatch: pytest.MonkeyPatch, by_server: dict, servers: dict[str, str]) -> None:
        """Front each agent with its environment servers and record what each server is asked to score."""

        async def post(server_name: str, url_path: str, json, **kwargs):
            rows = [dict(r) for r in json.verify_responses]
            by_server[server_name] = sorted(rows, key=lambda r: (r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]))
            return FakeResponse(200, compute_aggregate_metrics(rows).model_dump())

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = OmegaConf.create(
            {
                **{agent: {"responses_api_agents": {"impl": {}}} for agent in set(servers.values())},
                **{
                    server: {"environment_servers": {"legacy_agent": {"agent_server": {"name": agent}}}}
                    for server, agent in servers.items()
                },
            }
        )

    @staticmethod
    def _scores(rows: list[dict]) -> list[tuple]:
        return [(r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME], r["reward"]) for r in rows]

    @staticmethod
    def _write_rows(fpath: Path, *rows: dict) -> None:
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))

    @staticmethod
    def _rollout(task_index: int, agent: str, **fields) -> dict:
        return {
            TASK_INDEX_KEY_NAME: task_index,
            ROLLOUT_INDEX_KEY_NAME: 0,
            AGENT_REF_KEY_NAME: {"name": agent},
            **fields,
        }

    async def _aggregate(self, tmp_path: Path, *shards: Path) -> None:
        config = RolloutAggregationConfig(
            input_glob=",".join(str(shard) for shard in shards),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            count_missing_rollouts_as_zero=True,
            disable_health_check=True,
        )
        await RolloutAggregationHelper().run_from_config(config)

    async def test_the_health_summary_counts_the_failures_the_shards_recorded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """The merged file has no sidecar or inventory of its own; the shards' are next to the shards."""
        shard = tmp_path / "shards" / "rollouts.jsonl"
        self._write_rows(materialized_path_for(shard), self._rollout(0, "agent_a"), self._rollout(1, "agent_a"))
        self._write_rows(shard, self._rollout(1, "agent_a", reward=1.0))
        self._write_rows(
            _failures_path_for(shard), self._rollout(0, "agent_a", **{NG_FAILURE_CLASS_KEY: "agent_run_error"})
        )
        self._serve(monkeypatch, {}, {"env_a": "agent_a"})
        config = RolloutAggregationConfig(
            input_glob=str(shard), output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"), merge_shards=True
        )

        await RolloutAggregationHelper().run_from_config(config)

        artifacts = orjson.loads((tmp_path / "quality_summary.json").read_bytes())["run"]["artifacts"]
        assert (artifacts["expected"], artifacts["failed"]["total"], artifacts["healthy"]) == (2, 1, True)

    @pytest.mark.parametrize(("superseded", "legacy_import"), [(False, False), (True, False), (True, True)])
    @pytest.mark.parametrize("retry_timeouts", [False, True])
    async def test_managed_merged_health_keeps_run_identity_and_selected_timeouts(
        self, tmp_path, monkeypatch, empty_global_config, superseded, legacy_import, retry_timeouts
    ):
        from nemo_gym.rollouts.rollout_recovery import RunManifest, manifest_path_for
        from nemo_gym.rollouts.rollout_store import RolloutStore

        shards = []
        for name, agent, tasks in (("run_a", "agent_a", [0]), ("run_b", "agent_b", [0, 1])):
            output = tmp_path / name / "rollouts.jsonl"
            source = output.parent / "source.jsonl"
            inputs = [self._rollout(task, agent) for task in tasks]
            self._write_rows(source, *inputs)
            manifest = RunManifest.create(source, inputs, {}, {agent: {"responses_api_agents": {"impl": {}}}})
            with RolloutStore.start_or_resume(output, lambda: (inputs, manifest), resume=False) as store:
                for row in store.pending(retry_terminal_timeouts=retry_timeouts):
                    store.record_dispatch(row)
                    if row[TASK_INDEX_KEY_NAME] == 1:
                        store.record_outcome(
                            row | {NG_FAILURE_CLASS_KEY: "timeout_exceeded", "_ng_failure_terminal": True}
                        )
                    else:
                        store.record_outcome(row | {"reward": 1.0, "response": {}})
                        if superseded and name == "run_a":
                            latest = row | {"_ng_attempt_index": 1}
                            store.record_dispatch(latest)
                            store.record_outcome(latest | {"reward": 0.0, "response": {}})
            if legacy_import:
                # Imported results can predate run tags; the manifest owns their identity.
                rows = [orjson.loads(line) for line in output.read_bytes().splitlines()]
                for row in rows:
                    row.pop("_ng_run_id")
                self._write_rows(output, *rows)
                store.manifest.model_copy(update={"legacy_import": True}).write(manifest_path_for(output))
            shards.append(output)
        before = {p: p.read_bytes() for shard in shards for p in shard.parent.iterdir() if p.is_file()}
        merged_dir = tmp_path / "merged"
        aggregated = orjson.loads((await self._merge(monkeypatch, merged_dir, *shards)).read_bytes())["run"]
        rechecked = health_check_run_dir(merged_dir, workers=1).summary["run"]
        assert self._accounting(aggregated) == self._accounting(rechecked)
        for run in (aggregated, rechecked):
            assert run["issues"]["rollout_duplicate_identity"] == 0
            assert run["artifacts"]["healthy"] is True
            assert run["artifacts"]["expected"] == 3
            assert run["artifacts"]["failed"]["final"] == int(not retry_timeouts)
            assert run["artifacts"]["failed"]["total"] == 1
            assert run["artifacts"]["failed"]["by_class"] == {"timeout_exceeded": 1}
            assert run["stats"]["timeouts"]["timed_out"] == 1
            assert sum(run["verdicts"].values()) == 2
        coverage = orjson.loads((merged_dir / "rollouts_coverage.json").read_bytes())
        assert coverage["retry_terminal_timeouts"] is retry_timeouts
        assert coverage["failed_final"] == int(not retry_timeouts)
        # A timeout the policy retries has no final result yet; a terminal one is final, so not open.
        assert (coverage["open"], coverage["failed_masked"]) == (int(retry_timeouts), 0)
        assert all(p.read_bytes() == data for p, data in before.items())

    def _landed_and_failed_runs(self, root: Path, *, same_indices: bool) -> tuple[Path, Path]:
        """run_a landed its rollout after a failed attempt; run_b landed nothing after two failed attempts."""
        run_a = root / "run_a" / "rollouts.jsonl"
        run_b = root / "run_b" / "rollouts.jsonl"
        b_task = 0 if same_indices else 1
        self._write_rows(materialized_path_for(run_a), self._rollout(0, "agent_a"))
        self._write_rows(run_a, self._rollout(0, "agent_a", reward=1.0))
        self._write_rows(
            _failures_path_for(run_a),
            self._rollout(0, "agent_a", **{NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS}),
        )
        self._write_rows(materialized_path_for(run_b), self._rollout(b_task, "agent_b"))
        self._write_rows(run_b)
        self._write_rows(
            _failures_path_for(run_b),
            self._rollout(b_task, "agent_b", **{NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS}),
            self._rollout(b_task, "agent_b", **{NG_FAILURE_CLASS_KEY: "timeout_exceeded"}),
        )
        return run_a, run_b

    async def _merge(self, monkeypatch: pytest.MonkeyPatch, merged_dir: Path, *shards: Path, **config) -> Path:
        self._serve(monkeypatch, {}, {"env_a": "agent_a", "env_b": "agent_b"})
        await RolloutAggregationHelper().run_from_config(
            RolloutAggregationConfig(
                input_glob=",".join(str(shard) for shard in shards),
                output_jsonl_fpath=str(merged_dir / "rollouts.jsonl"),
                **config,
            )
        )
        return merged_dir / "quality_summary.json"

    @staticmethod
    def _accounting(run: dict) -> dict:
        """The run section without the limits' source, which a recheck records as persisted."""
        artifacts = {
            **run["artifacts"],
            "limits": {k: v for k, v in run["artifacts"]["limits"].items() if k != "source"},
        }
        return {**run, "artifacts": artifacts}

    @pytest.mark.parametrize("same_indices", [False, True], ids=["own indices", "both at 0/0"])
    async def test_a_recheck_of_a_merged_directory_counts_what_the_aggregation_counted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, same_indices: bool
    ) -> None:
        """The merged rows have none of the shards' failures or inventories; the recheck reads the shards."""
        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=same_indices)
        merged_dir = tmp_path / "merged"

        aggregated = orjson.loads((await self._merge(monkeypatch, merged_dir, run_a, run_b)).read_bytes())["run"]
        rechecked = health_check_run_dir(merged_dir).summary["run"]

        assert self._accounting(rechecked) == self._accounting(aggregated)
        artifacts = rechecked["artifacts"]
        # run_a's landed (0, 0) neither hides run_b's failure nor counts its own earlier attempt; run_b's last
        # attempt stands.
        assert (artifacts["expected"], artifacts["missing"], artifacts["failed"]["total"]) == (2, 0, 1)
        assert artifacts["failed"]["by_class"] == {"timeout_exceeded": 1}
        assert rechecked["verdicts"] == aggregated["verdicts"]

    async def test_a_recheck_reads_the_shards_after_the_tree_moved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        run_a, run_b = self._landed_and_failed_runs(tmp_path / "tree", same_indices=True)
        aggregated = orjson.loads(
            (await self._merge(monkeypatch, tmp_path / "tree" / "merged", run_a, run_b)).read_bytes()
        )
        shutil.move(tmp_path / "tree", tmp_path / "moved")

        rechecked = health_check_run_dir(tmp_path / "moved" / "merged").summary["run"]

        assert self._accounting(rechecked) == self._accounting(aggregated["run"])
        sources = orjson.loads(
            aggregation_sources_path_for(tmp_path / "moved" / "merged" / "rollouts.jsonl").read_bytes()
        )
        assert [shard for shard, _, _ in sources["shards"]] == ["../run_a/rollouts.jsonl", "../run_b/rollouts.jsonl"]

    async def test_an_explicit_rollouts_file_is_checked_alone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=True)
        merged_dir = tmp_path / "merged"
        await self._merge(monkeypatch, merged_dir, run_a, run_b, disable_health_check=True)

        artifacts = health_check_run_dir(merged_dir, rollout_file="rollouts.jsonl").summary["run"]["artifacts"]

        # The merged file has no sidecar or inventory of its own.
        assert (artifacts["expected"], artifacts["failed"]) == (None, None)

    async def test_a_recheck_of_merged_shards_keeps_their_timeouts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """Run A landed task 0/0; run B's 0/0 timed out and left only a failure row. Aggregation and a default
        recheck of the merged directory count the same timeout; the merged file checked alone has none."""
        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=True)
        merged_dir = tmp_path / "merged"
        aggregated = orjson.loads((await self._merge(monkeypatch, merged_dir, run_a, run_b)).read_bytes())["run"]
        rechecked = health_check_run_dir(merged_dir).summary["run"]

        for run in (aggregated, rechecked):
            timeouts = run["stats"]["timeouts"]
            assert (timeouts["rollouts"], timeouts["timed_out"]) == (2, 1)
            assert timeouts["by_evidence"]["legacy"] == 1
            assert run["artifacts"]["failed"]["total"] == 1
        assert rechecked["stats"]["timeouts"] == aggregated["stats"]["timeouts"]

        alone = health_check_run_dir(merged_dir, rollout_file="rollouts.jsonl").summary["run"]["stats"]["timeouts"]
        assert (alone["rollouts"], alone["timed_out"]) == (1, 0)

    @pytest.mark.parametrize(
        "change", ["appended", "edited, same size", "removed", "never moved into place", "shard list cut short"]
    )
    async def test_a_recheck_refuses_a_merged_file_the_aggregation_did_not_leave(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, change: str
    ) -> None:
        """The shards are no longer what the merged file holds, or the aggregation stopped part way: checking
        either would report a run that is not there."""
        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=True)
        merged_dir = tmp_path / "merged"
        merged = merged_dir / "rollouts.jsonl"
        if change == "never moved into place":

            def interrupted(source, target):
                raise OSError("interrupted")

            with monkeypatch.context() as patched:
                patched.setattr(os, "replace", interrupted)
                with pytest.raises(OSError, match="interrupted"):
                    await self._merge(monkeypatch, merged_dir, run_a, run_b)
            # The shard list is in place, the merged file is not, and its partial copy is cleaned up.
            assert sorted(path.name for path in merged_dir.iterdir()) == ["rollouts_sources.json"]
        else:
            await self._merge(monkeypatch, merged_dir, run_a, run_b, disable_health_check=True)
            if change == "appended":
                with merged.open("ab") as out:
                    out.write(orjson.dumps(self._rollout(5, "agent_a", reward=1.0)) + b"\n")
            elif change == "edited, same size":
                size = merged.stat().st_size
                merged.write_bytes(merged.read_bytes().replace(b'"reward":1.0', b'"reward":0.0'))
                assert merged.stat().st_size == size
            elif change == "removed":
                merged.unlink()
            else:
                sources = aggregation_sources_path_for(merged)
                sources.write_bytes(sources.read_bytes()[:20])

        error = "Unreadable shard list" if change == "shard list cut short" else "is not the file `gym eval aggregate`"
        with pytest.raises(ValueError, match=error):
            health_check_run_dir(merged_dir)
        assert not (merged_dir / "quality_summary.json").exists()

    async def test_a_recheck_refuses_when_a_shard_is_gone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=True)
        merged_dir = tmp_path / "merged"
        summary_fpath = await self._merge(monkeypatch, merged_dir, run_a, run_b)
        aggregated = summary_fpath.read_bytes()
        run_b.unlink()

        with pytest.raises(FileNotFoundError, match="run_b/rollouts.jsonl"):
            health_check_run_dir(merged_dir)
        assert summary_fpath.read_bytes() == aggregated

    async def test_a_reaggregation_stopped_before_its_merged_file_took_its_place_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """The list names the merged contents, not only their size, so it lends its shards to no other rows."""
        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=True)
        merged_dir = tmp_path / "merged"
        await self._merge(monkeypatch, merged_dir, run_a, run_b)
        reports = {
            name: (merged_dir / name).read_bytes() for name in ("quality_summary.json", "rollout_verdicts.jsonl")
        }
        # run_c is run_a with another reward: its merged rows differ and keep their size.
        run_c = tmp_path / "run_c" / "rollouts.jsonl"
        shutil.copytree(run_a.parent, run_c.parent)
        run_c.write_bytes(run_a.read_bytes().replace(b'"reward":1.0', b'"reward":0.0'))

        def interrupted(source, target):
            raise OSError("interrupted")

        with monkeypatch.context() as patched:
            patched.setattr(os, "replace", interrupted)
            with pytest.raises(OSError, match="interrupted"):
                await self._merge(monkeypatch, merged_dir, run_c, run_b)
        sources = orjson.loads(aggregation_sources_path_for(merged_dir / "rollouts.jsonl").read_bytes())
        assert sources["merged_bytes"] == (merged_dir / "rollouts.jsonl").stat().st_size

        with pytest.raises(ValueError, match="is not the file `gym eval aggregate`"):
            health_check_run_dir(merged_dir)
        assert {name: (merged_dir / name).read_bytes() for name in reports} == reports

        aggregated = orjson.loads((await self._merge(monkeypatch, merged_dir, run_c, run_b)).read_bytes())["run"]
        assert self._accounting(health_check_run_dir(merged_dir).summary["run"]) == self._accounting(aggregated)

    @pytest.mark.parametrize(
        "link", ["file link, artifacts beside it", "file link, artifacts beside its target", "directory link"]
    )
    async def test_a_recheck_reads_the_artifacts_beside_the_path_the_aggregation_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, link: str
    ) -> None:
        """A shard's sidecars and inventory are read where the aggregation read them: beside a file link when they sit
        there, otherwise beside the file the link resolves to, which then owns them."""
        shard = tmp_path / "alias" / "rollouts.jsonl"
        target = tmp_path / "pool" / ("rollouts.jsonl" if link == "directory link" else "data.jsonl")
        self._write_rows(target, self._rollout(0, "agent_a", reward=1.0))
        if link == "directory link":
            shard.parent.symlink_to(target.parent, target_is_directory=True)
        else:
            shard.parent.mkdir()
            shard.symlink_to(target)
        beside = target if link == "file link, artifacts beside its target" else shard
        self._write_rows(materialized_path_for(beside), self._rollout(0, "agent_a"), self._rollout(1, "agent_a"))
        self._write_rows(
            _failures_path_for(beside), self._rollout(1, "agent_a", **{NG_FAILURE_CLASS_KEY: "timeout_exceeded"})
        )
        merged_dir = tmp_path / "merged"

        aggregated = orjson.loads((await self._merge(monkeypatch, merged_dir, shard)).read_bytes())["run"]
        rechecked = health_check_run_dir(merged_dir).summary["run"]

        assert self._accounting(rechecked) == self._accounting(aggregated)
        artifacts = rechecked["artifacts"]
        assert (artifacts["expected"], artifacts["missing"], artifacts["failed"]["total"]) == (2, 0, 1)

    async def test_shards_left_unmerged_are_not_listed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=True)
        merged_dir = tmp_path / "merged"

        await self._merge(monkeypatch, merged_dir, run_a, run_b, merge_shards=False, disable_health_check=True)

        assert not aggregation_sources_path_for(merged_dir / "rollouts.jsonl").exists()

    @pytest.mark.parametrize("case", ["fresh run", "resumed run"])
    async def test_a_run_that_writes_to_a_merged_output_drops_its_shard_list(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, case: str
    ) -> None:
        """A fresh run's rows, sidecar and inventory replace the merged rows, so the shard list goes with them. A
        merged output has no run history to resume, so a resume stops before writing and leaves the list."""

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                futures = [Future() for _ in examples]
                for future, example in zip(futures, examples):
                    future.set_result(_CompletedRollout(row=example, result={"reward": 1.0}, rollout_latency_ms=None))
                return futures

        output = tmp_path / "results" / "rollouts.jsonl"
        self._write_rows(
            tmp_path / "input.jsonl",
            *(
                {"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "agent_a"}, "i": i}
                for i in range(2)
            ),
        )
        config = dict(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"), output_jsonl_fpath=str(output), disable_aggregation=True
        )
        # An aggregation into the results directory leaves its merged rows there, and its shard list.
        shard = tmp_path / "shard" / "rollouts.jsonl"
        self._write_rows(shard, self._rollout(0, "agent_a", reward=1.0))
        await self._merge(monkeypatch, output.parent, shard, disable_health_check=True)
        listed = aggregation_sources_path_for(output).read_bytes()
        merged = output.read_bytes()

        if case == "fresh run":
            await Helper().run_from_config(RolloutCollectionConfig(**config, resume_from_cache=False))
            assert not aggregation_sources_path_for(output).exists()
            artifacts = health_check_run_dir(output.parent).summary["run"]["artifacts"]
            assert (artifacts["expected"], artifacts["missing"]) == (2, 0)
        else:
            with pytest.raises(ConfigError, match="Saved artifacts were not changed"):
                await Helper().run_from_config(RolloutCollectionConfig(**config, resume_from_cache=True))
            assert aggregation_sources_path_for(output).read_bytes() == listed
            assert output.read_bytes() == merged

    async def test_an_aggregation_into_a_run_with_history_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """Merged rows would replace the rows the run's history indexes, so the aggregation refuses before writing."""

        class Helper(RolloutCollectionHelper):
            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                futures = [Future() for _ in examples]
                for future, example in zip(futures, examples):
                    future.set_result(_CompletedRollout(row=example, result={"reward": 1.0}, rollout_latency_ms=None))
                return futures

        output = tmp_path / "results" / "rollouts.jsonl"
        self._write_rows(
            tmp_path / "input.jsonl",
            *(
                {"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "agent_a"}, "i": i}
                for i in range(2)
            ),
        )
        await Helper().run_from_config(
            RolloutCollectionConfig(
                input_jsonl_fpath=str(tmp_path / "input.jsonl"),
                output_jsonl_fpath=str(output),
                disable_aggregation=True,
            )
        )
        before = {path.name: path.read_bytes() for path in output.parent.iterdir()}
        shard = tmp_path / "shard" / "rollouts.jsonl"
        self._write_rows(shard, self._rollout(0, "agent_a", reward=1.0))

        with pytest.raises(ConfigError, match="existing recovery artifacts"):
            await self._merge(monkeypatch, output.parent, shard, disable_health_check=True)

        assert {path.name: path.read_bytes() for path in output.parent.iterdir()} == before
        assert not aggregation_sources_path_for(output).exists()

    @pytest.mark.parametrize("mode", [0o600, 0o660], ids=["0600", "0660"])
    async def test_merging_onto_an_existing_output_keeps_its_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, mode: int
    ) -> None:
        """The merged rows replace the output's contents, not who may read and write it. While they are written,
        the staging file is owner-only, so it never grants more than the output does."""
        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=False)
        merged = tmp_path / "merged" / "rollouts.jsonl"
        merged.parent.mkdir()
        merged.write_bytes(b"")
        os.chmod(merged, mode)
        new = tmp_path / "new" / "rollouts.jsonl"
        staging_modes = []
        open_fd = os.open

        def recording_open(path, flags, *args, **kwargs):
            fd = open_fd(path, flags, *args, **kwargs)
            if str(path).endswith(".merging"):
                staging_modes.append(os.fstat(fd).st_mode & 0o7777)
            return fd

        monkeypatch.setattr(os, "open", recording_open)
        previous = os.umask(0o022)
        try:
            await self._merge(monkeypatch, merged.parent, run_a, run_b, disable_health_check=True)
            await self._merge(monkeypatch, new.parent, run_a, run_b, disable_health_check=True)
        finally:
            os.umask(previous)

        assert staging_modes == [0o600, 0o644]
        assert (merged.stat().st_mode & 0o7777, new.stat().st_mode & 0o7777) == (mode, 0o644)

    @pytest.mark.parametrize("change", ["appended", "edited, same size"])
    async def test_a_recheck_refuses_a_shard_changed_since_the_aggregation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, change: str
    ) -> None:
        """The merged rows and metrics hold what the shard held then: its rows now would be checked in their place."""
        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=False)
        merged_dir = tmp_path / "merged"
        summary_fpath = await self._merge(monkeypatch, merged_dir, run_a, run_b)
        aggregated = summary_fpath.read_bytes()
        if change == "appended":
            with run_a.open("ab") as out:
                out.write(orjson.dumps(self._rollout(1, "agent_a", reward=1.0)) + b"\n")
        else:
            run_a.write_bytes(run_a.read_bytes().replace(b'"reward":1.0', b'"reward":0.0'))

        with pytest.raises(ValueError, match="run_a/rollouts.jsonl") as error:
            health_check_run_dir(merged_dir)
        assert "Rerun `gym eval aggregate`" in str(error.value)
        assert summary_fpath.read_bytes() == aggregated

    @pytest.mark.parametrize("output", ["the shard", "a link to it"])
    async def test_merging_into_one_of_the_shards_is_refused_before_anything_is_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, output: str
    ) -> None:
        """The merge would replace a shard it read, and its list would name the merged rows as that shard's."""
        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=False)
        merged_dir = run_a.parent
        if output == "a link to it":
            merged_dir = tmp_path / "merged"
            merged_dir.mkdir()
            (merged_dir / "rollouts.jsonl").symlink_to(run_a)
        files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

        with pytest.raises(ConfigError, match="one of the shards"):
            await self._merge(monkeypatch, merged_dir, run_a, run_b)

        assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == files

    @pytest.mark.parametrize("link", ["the output links to the shard", "the shard links to the output"])
    async def test_a_sole_shard_reached_through_a_file_link_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, link: str
    ) -> None:
        """The shard's sidecars sit beside its own name: merging through the link would check the rows without them."""
        run_a, _ = self._landed_and_failed_runs(tmp_path, same_indices=False)
        merged_dir = tmp_path / "merged"
        merged_dir.mkdir()
        if link == "the output links to the shard":
            (merged_dir / "rollouts.jsonl").symlink_to(run_a)
            shard = run_a
        else:
            (merged_dir / "rollouts.jsonl").write_bytes(run_a.read_bytes())
            shard = tmp_path / "linked" / "rollouts.jsonl"
            shard.parent.mkdir()
            shard.symlink_to(merged_dir / "rollouts.jsonl")
            for sidecar in (_failures_path_for(run_a), materialized_path_for(run_a)):
                (shard.parent / sidecar.name).write_bytes(sidecar.read_bytes())
        files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

        with pytest.raises(ConfigError, match="one of the shards"):
            await self._merge(monkeypatch, merged_dir, shard)

        assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == files

    @pytest.mark.parametrize("through", ["its own path", "a directory link"])
    async def test_a_run_is_not_merged_onto_itself(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, through: str
    ) -> None:
        """Merging would rewrite the run's own rows under the offsets its history indexes, so it is refused before
        anything is written, however the shard is reached. Recomputing its metrics in place needs merge_shards=false."""
        run_a, _ = self._landed_and_failed_runs(tmp_path, same_indices=True)
        self._write_rows(run_a, self._rollout(1, "agent_a", reward=1.0), self._rollout(0, "agent_a", reward=1.0))
        shard = run_a
        if through == "a directory link":
            linked_dir = tmp_path / "linked"
            linked_dir.symlink_to(run_a.parent, target_is_directory=True)
            shard = linked_dir / run_a.name
        before = {path.name: path.read_bytes() for path in run_a.parent.iterdir()}

        with pytest.raises(ConfigError, match="one of the shards"):
            await self._merge(monkeypatch, run_a.parent, shard)
        assert {path.name: path.read_bytes() for path in run_a.parent.iterdir()} == before

        await self._merge(monkeypatch, run_a.parent, shard, merge_shards=False, disable_health_check=True)
        assert run_a.read_bytes() == before[run_a.name]
        assert not aggregation_sources_path_for(run_a).exists()

    async def test_the_cli_check_after_a_resume_checks_the_listed_shards(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """`gym eval run` checks its output after collection: an aggregated output keeps its shards' accounting."""
        from types import SimpleNamespace

        from nemo_gym.cli.eval import _health_check_collected_rollouts
        from nemo_gym.rollouts.rollout_health import RunHealthLimits

        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=False)
        merged_dir = tmp_path / "merged"
        aggregated = orjson.loads((await self._merge(monkeypatch, merged_dir, run_a, run_b)).read_bytes())["run"]
        config = SimpleNamespace(
            health_check_workers=1, health_check_ignored_checks=[], run_health_limits=RunHealthLimits()
        )

        _health_check_collected_rollouts(merged_dir / "rollouts.jsonl", config)

        checked = orjson.loads((merged_dir / "quality_summary.json").read_bytes())["run"]
        assert checked["artifacts"]["expected"] == aggregated["artifacts"]["expected"] == 2
        assert checked["artifacts"]["failed"] == aggregated["artifacts"]["failed"]

    async def test_a_stopped_run_keeps_the_aggregation_summary_of_an_output_it_wrote_nothing_into(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """The stop fast path accounts the output alone; with the shard list still there, the run added no row."""
        from types import SimpleNamespace

        import nemo_gym.cli.eval as cli_eval
        from nemo_gym.rollouts.rollout_health import RunHealthLimits

        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=False)
        merged_dir = tmp_path / "merged"
        summary = (await self._merge(monkeypatch, merged_dir, run_a, run_b)).read_bytes()
        config = SimpleNamespace(
            health_check_workers=1, health_check_ignored_checks=[], run_health_limits=RunHealthLimits()
        )
        monkeypatch.setattr(cli_eval, "_terminated", True)

        cli_eval._health_check_collected_rollouts(merged_dir / "rollouts.jsonl", config, {(0, 0)})

        assert (merged_dir / "quality_summary.json").read_bytes() == summary

    async def test_a_linked_output_is_written_through(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """The link stays and its target holds the merged rows. The output's companions, the shard list and the
        reports among them, sit beside the file the link resolves to, as every companion of an output does."""
        run_a, run_b = self._landed_and_failed_runs(tmp_path, same_indices=False)
        target = tmp_path / "store" / "rollouts.jsonl"
        self._write_rows(target)
        link = tmp_path / "merged" / "rollouts.jsonl"
        link.parent.mkdir()
        link.symlink_to(target)

        await self._merge(monkeypatch, link.parent, run_a, run_b)
        aggregated = orjson.loads((target.parent / "quality_summary.json").read_bytes())["run"]

        assert link.is_symlink() and target.read_bytes() == run_a.read_bytes()
        assert aggregation_sources_path_for(target).is_file()
        assert [path.name for path in link.parent.iterdir()] == ["rollouts.jsonl"]
        assert self._accounting(health_check_run_dir(target.parent).summary["run"]) == self._accounting(aggregated)

    @pytest.mark.parametrize("run1_has", ["a row", "a failure"])
    async def test_runs_that_reuse_task_indices_do_not_hide_each_others_lost_rollouts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, run1_has: str
    ) -> None:
        """Every run numbers its tasks from 0, so run1's (0, 0) is not run2's."""
        run1 = tmp_path / "run1" / "rollouts.jsonl"
        run2 = tmp_path / "run2" / "rollouts.jsonl"
        self._write_rows(materialized_path_for(run1), self._rollout(0, "agent_a"), self._rollout(1, "agent_a"))
        if run1_has == "a row":
            self._write_rows(run1, self._rollout(0, "agent_a", reward=1.0), self._rollout(1, "agent_a", reward=1.0))
        else:
            self._write_rows(run1, self._rollout(1, "agent_a", reward=1.0))
            self._write_rows(
                _failures_path_for(run1), self._rollout(0, "agent_a", **{NG_FAILURE_CLASS_KEY: "agent_run_error"})
            )
        # run2 lost (0, 0): no row and no sidecar entry.
        self._write_rows(materialized_path_for(run2), self._rollout(0, "agent_b"), self._rollout(1, "agent_b"))
        self._write_rows(run2, self._rollout(1, "agent_b", reward=1.0))
        by_server: dict[str, list] = {}
        self._serve(monkeypatch, by_server, {"env_a": "agent_a", "env_b": "agent_b"})

        await self._aggregate(tmp_path, run1, run2)

        assert self._scores(by_server["env_b"]) == [(0, 0, 0.0), (1, 0, 1.0)]

    @pytest.mark.parametrize("run1_failed_too", [False, True], ids=["run1 landed it", "both failed"])
    async def test_a_counted_failure_is_not_hidden_by_another_runs_rollout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, run1_failed_too: bool
    ) -> None:
        """Failure rows are read per shard too, so run1's (0, 0) neither hides nor replaces run2's."""
        run1 = tmp_path / "run1" / "rollouts.jsonl"
        run2 = tmp_path / "run2" / "rollouts.jsonl"
        failure = {NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS}
        for run, agent in ((run1, "agent_a"), (run2, "agent_b")):
            self._write_rows(materialized_path_for(run), self._rollout(0, agent), self._rollout(1, agent))
        if run1_failed_too:
            self._write_rows(run1, self._rollout(1, "agent_a", reward=1.0))
            self._write_rows(_failures_path_for(run1), self._rollout(0, "agent_a", **failure))
        else:
            self._write_rows(run1, self._rollout(0, "agent_a", reward=1.0), self._rollout(1, "agent_a", reward=1.0))
        self._write_rows(run2, self._rollout(1, "agent_b", reward=1.0))
        self._write_rows(_failures_path_for(run2), self._rollout(0, "agent_b", **failure))
        by_server: dict[str, list] = {}
        self._serve(monkeypatch, by_server, {"env_a": "agent_a", "env_b": "agent_b"})

        config = RolloutAggregationConfig(
            input_glob=f"{run1},{run2}",
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            count_failure_classes_as_zero=[AGENT_RUN_ERROR_FAILURE_CLASS],
            disable_health_check=True,
        )
        await RolloutAggregationHelper().run_from_config(config)

        assert self._scores(by_server["env_b"]) == [(0, 0, 0.0), (1, 0, 1.0)]
        assert self._scores(by_server["env_a"]) == [(0, 0, 0.0 if run1_failed_too else 1.0), (1, 0, 1.0)]

    @pytest.mark.parametrize("bench1_lost_it_too", [False, True], ids=["one lost", "both lost"])
    async def test_one_agent_behind_two_servers_scores_each_servers_lost_rollouts(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        bench1_lost_it_too: bool,
    ) -> None:
        """Rows that name their server can share an agent; rollouts are told apart by the server."""

        def rollout(task_index: int, server: str, **fields) -> dict:
            return self._rollout(task_index, "agent_x", **{NG_ENVIRONMENT_SERVER_KEY: server}, **fields)

        bench1 = tmp_path / "bench1" / "rollouts.jsonl"
        bench2 = tmp_path / "bench2" / "rollouts.jsonl"
        self._write_rows(materialized_path_for(bench1), rollout(0, "env1"), rollout(1, "env1"))
        self._write_rows(bench1, *[rollout(t, "env1", reward=1.0) for t in ((1,) if bench1_lost_it_too else (0, 1))])
        self._write_rows(materialized_path_for(bench2), rollout(0, "env2"), rollout(1, "env2"))
        self._write_rows(bench2, rollout(1, "env2", reward=1.0))
        by_server: dict[str, list] = {}
        self._serve(monkeypatch, by_server, {"env1": "agent_x", "env2": "agent_x"})

        await self._aggregate(tmp_path, bench1, bench2)

        assert self._scores(by_server["env2"]) == [(0, 0, 0.0), (1, 0, 1.0)]
        assert self._scores(by_server["env1"]) == [(0, 0, 0.0 if bench1_lost_it_too else 1.0), (1, 0, 1.0)]

    async def test_a_lost_rollout_takes_its_task_fields_from_its_own_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """The zero carries the fields its own run's real rows carry, and no other run's values."""
        run1 = tmp_path / "run1" / "rollouts.jsonl"
        run2 = tmp_path / "run2" / "rollouts.jsonl"
        self._write_rows(materialized_path_for(run1), self._rollout(0, "agent_a", difficulty="hard", source_id=1))
        self._write_rows(run1, self._rollout(0, "agent_a", difficulty="hard", reward=1.0))
        self._write_rows(
            materialized_path_for(run2),
            self._rollout(0, "agent_b", difficulty="easy", source_id=2),
            self._rollout(1, "agent_b", difficulty="easy", source_id=3),
        )
        self._write_rows(run2, self._rollout(1, "agent_b", difficulty="easy", reward=1.0))
        by_server: dict[str, list] = {}
        self._serve(monkeypatch, by_server, {"env_a": "agent_a", "env_b": "agent_b"})

        await self._aggregate(tmp_path, run1, run2)

        zero = by_server["env_b"][0]
        assert (zero[TASK_INDEX_KEY_NAME], zero["reward"], zero["difficulty"]) == (0, 0.0, "easy")
        # No real row reports source_id, so it would only add a metric of its own.
        assert "source_id" not in zero

    async def test_a_failure_another_run_landed_the_key_of_still_counts_as_dropped(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The coverage report reads each shard's sidecar against its own rows too."""
        run1 = tmp_path / "run1" / "rollouts.jsonl"
        run2 = tmp_path / "run2" / "rollouts.jsonl"
        self._write_rows(run1, self._rollout(0, "agent_a", reward=1.0), self._rollout(1, "agent_a", reward=1.0))
        self._write_rows(run2, self._rollout(1, "agent_b", reward=1.0))
        self._write_rows(
            _failures_path_for(run2),
            self._rollout(0, "agent_b", **{NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS}),
        )
        self._serve(monkeypatch, {}, {"env_a": "agent_a", "env_b": "agent_b"})

        config = RolloutAggregationConfig(
            input_glob=f"{run1},{run2}", output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"), disable_health_check=True
        )
        await RolloutAggregationHelper().run_from_config(config)

        out = capsys.readouterr().out
        assert "Rollouts missing from the score: 1 of 4 materialized (1 agent_run_error routed this run" in out
        assert "Metrics cover: 3 of 4 rollouts" in out

    async def test_an_unstamped_inventory_is_keyed_by_the_server_its_results_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """An agent-routed run stamps its results with their server but not its inventory."""
        original = tmp_path / "original" / "rollouts.jsonl"
        retry = tmp_path / "retry" / "rollouts.jsonl"
        stamped = {NG_ENVIRONMENT_SERVER_KEY: "env_a"}
        self._write_rows(materialized_path_for(original), self._rollout(0, "agent_a"), self._rollout(1, "agent_a"))
        self._write_rows(original, self._rollout(1, "agent_a", reward=1.0, **stamped))
        self._write_rows(materialized_path_for(retry), self._rollout(0, "agent_a"))
        self._write_rows(retry, self._rollout(0, "agent_a", reward=1.0, **stamped))
        by_server: dict[str, list] = {}
        self._serve(monkeypatch, by_server, {"env_a": "agent_a", "env_b": "agent_b"})

        await self._aggregate(tmp_path, original, retry)

        assert {server: self._scores(rows) for server, rows in by_server.items()} == {
            "env_a": [(0, 0, 1.0), (1, 0, 1.0)]
        }

    async def test_a_run_with_nothing_to_score_does_not_need_the_head_server(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Only scoring reaches the head server, so a shard whose every rollout failed still reports coverage."""
        shard = tmp_path / "rollouts.jsonl"
        shard.write_bytes(b"")
        # A sidecar written before rows were stamped with their server.
        self._write_rows(
            _failures_path_for(shard),
            self._rollout(0, "agent_a", **{NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS}),
        )

        def no_head_server(*args, **kwargs):
            raise RuntimeError("Could not connect to the head server")

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "setup_server_client_utils", no_head_server)
        config = RolloutAggregationConfig(
            input_glob=str(shard), output_jsonl_fpath=str(tmp_path / "merged.jsonl"), disable_health_check=True
        )

        assert await RolloutAggregationHelper().run_from_config(config) is None
        assert "1 agent_run_error routed this run" in capsys.readouterr().out

    async def test_a_rollout_another_shard_landed_for_the_same_server_is_not_counted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """A retry shard that landed the lost rollout scores it once, with no zero beside it."""
        original = tmp_path / "original" / "rollouts.jsonl"
        retry = tmp_path / "retry" / "rollouts.jsonl"
        self._write_rows(materialized_path_for(original), self._rollout(0, "agent_a"), self._rollout(1, "agent_a"))
        self._write_rows(original, self._rollout(1, "agent_a", reward=1.0))
        self._write_rows(materialized_path_for(retry), self._rollout(0, "agent_a"))
        self._write_rows(retry, self._rollout(0, "agent_a", reward=1.0))
        by_server: dict[str, list] = {}
        self._serve(monkeypatch, by_server, {"env_a": "agent_a", "env_b": "agent_b"})

        await self._aggregate(tmp_path, original, retry)

        assert {server: self._scores(rows) for server, rows in by_server.items()} == {
            "env_a": [(0, 0, 1.0), (1, 0, 1.0)]
        }


class TestTokenCaptureRetention:
    """Test retirement after handoff and stale-record clearing.

    ``TokenCaptureStore.append`` uses append mode.
    Rollout ids are deterministic.
    Clearing prevents a rerun from merging different attempts.
    Retirement prevents unbounded growth after durable handoff.
    """

    @staticmethod
    def _entry(rollout_id: str, mcid: str) -> TokenEntry:
        return TokenEntry(
            capture_key=rollout_id,
            model_call_id=mcid,
            prompt_token_ids=[1, 2, 3],
            generation_token_ids=[4, 5],
            generation_log_probs=[-0.1, -0.2],
        )

    async def test_clear_removes_stale_records_before_dispatch(self, tmp_path: Path) -> None:
        store = TokenCaptureStore(tmp_path)
        store.append(self._entry("0-0", "old"))
        await store.mark_incomplete("0-0", "old")
        rows = [{TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}]

        clear_token_captures_for_rollouts(rows, [tmp_path])

        assert store.read_entries("0-0") == []
        assert not store.is_incomplete("0-0")

    def test_clear_is_a_noop_without_capture_dirs(self, tmp_path: Path) -> None:
        store = TokenCaptureStore(tmp_path)
        store.append(self._entry("0-0", "keep"))
        clear_token_captures_for_rollouts([{TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}], [])
        assert len(store.read_entries("0-0")) == 1

    def test_clear_skips_rows_without_a_derivable_rollout_id(self, tmp_path: Path) -> None:
        store = TokenCaptureStore(tmp_path)
        store.append(self._entry("0-0", "keep"))
        clear_token_captures_for_rollouts([{"unrelated": True}], [tmp_path])
        assert len(store.read_entries("0-0")) == 1


class TestFinalizeRolloutTokenCapture:
    """Test the per-record token-capture finalizer.

    The finalizer accepts a record and a ``TokenSource``.
    A framework can provide a source without using Gym configuration.
    """

    @staticmethod
    def _record(output: list | None = None) -> dict:
        return {
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
            "reward": 1.0,
            "response": {"model": "m", "output": output if output is not None else []},
        }

    @staticmethod
    def _capture(store: TokenCaptureStore) -> None:
        entry = TokenEntry(
            capture_key="0-0",
            model_call_id="c1",
            prompt_token_ids=[1, 2, 3],
            generation_token_ids=[4, 5],
            generation_log_probs=[-0.1, -0.2],
            output_items=[{"type": "message", "role": "assistant", "content": []}],
            token_item_index=0,
        )
        stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
        store.append(entry)

    async def test_rebuilds_a_rollout_that_has_no_token_ids(self, tmp_path: Path) -> None:
        store = TokenCaptureStore(tmp_path)
        self._capture(store)
        result = self._record()

        built = await finalize_rollout_token_capture(result, store)

        [item] = result["response"]["output"]
        assert item["generation_token_ids"] == [4, 5]
        assert result["reward"] == 1.0  # Preserve harness and verifier output.
        assert result[TOKEN_CAPTURE_KEY]["delivered_fraction"] == 1.0
        assert built is not None and built["rebuilt_response"] is not None
        assert len(store.read_entries("0-0")) == 1  # Retain evidence until durable handoff.
        assert await retire_rollout_token_capture("0-0", store, built) is True
        assert store.read_entries("0-0") == []

    async def test_retirement_cannot_delete_a_newer_rollout_attempt(self, tmp_path: Path) -> None:
        store = TokenCaptureStore(tmp_path)
        self._capture(store)
        built = await finalize_rollout_token_capture(self._record(), store)

        store.delete_now(["0-0"])
        replacement = TokenEntry(
            capture_key="0-0",
            model_call_id="new",
            prompt_token_ids=[1],
            generation_token_ids=[2],
            generation_log_probs=[-0.1],
        )
        store.append(replacement)

        assert await retire_rollout_token_capture("0-0", store, built) is False
        assert [entry.model_call_id for entry in store.read_entries("0-0")] == ["new"]

    async def test_a_rollout_that_already_has_token_ids_is_left_alone(self, tmp_path: Path) -> None:
        """Keep the token ids sampled by a native agent.

        A reconstruction may differ from the sampled ids.
        Overwriting them would silently train on that difference.
        """
        store = TokenCaptureStore(tmp_path)
        self._capture(store)
        native = [{"type": "message", "role": "assistant", "generation_token_ids": [9, 9], "content": []}]
        result = self._record(output=native)

        with warnings.catch_warnings():
            warnings.simplefilter("error")  # Existing ids are not an error.
            built = await finalize_rollout_token_capture(result, store)

        assert result["response"]["output"] == native
        assert TOKEN_CAPTURE_KEY not in result
        assert capture_build_can_retire(built)
        assert len(store.read_entries("0-0")) == 1
        assert await retire_rollout_token_capture("0-0", store, built) is True
        assert store.read_entries("0-0") == []

    async def test_native_and_external_rollouts_are_handled_in_one_batch(self, tmp_path: Path) -> None:
        """Finalize native and external rollouts through the same call."""
        store = TokenCaptureStore(tmp_path)
        self._capture(store)
        native = self._record(
            output=[{"type": "message", "role": "assistant", "generation_token_ids": [7], "content": []}]
        )
        external = self._record()

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            native_build = await finalize_rollout_token_capture(native, store)
        built = await finalize_rollout_token_capture(external, store)

        assert native["response"]["output"][0]["generation_token_ids"] == [7]
        assert external["response"]["output"][0]["generation_token_ids"] == [4, 5]
        assert capture_build_can_retire(native_build)
        assert built is not None

    async def test_a_second_call_is_a_no_op(self, tmp_path: Path) -> None:
        """Leave a finalized rollout unchanged on a second call."""
        store = TokenCaptureStore(tmp_path)
        self._capture(store)
        result = self._record()

        await finalize_rollout_token_capture(result, store)
        rebuilt = deepcopy(result["response"]["output"])
        second = await finalize_rollout_token_capture(result, store)
        assert second is not None
        assert second.get("rebuilt_response") is None
        assert second.get("_capture_snapshot", {}).get("snapshot_id")
        assert result["response"]["output"] == rebuilt

    async def test_no_source_means_this_caller_is_not_capturing(self, tmp_path: Path) -> None:
        result = self._record()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert await finalize_rollout_token_capture(result, None) is None
        assert result["response"]["output"] == []

    async def test_a_masked_rollout_is_flagged_at_the_top_of_the_record(self, tmp_path: Path) -> None:
        store = TokenCaptureStore(tmp_path)
        self._capture(store)
        # A call that failed to capture leaves a chain that looks contiguous but is missing a turn.
        await store.mark_incomplete("0-0", "c2")
        result = self._record()

        with pytest.warns(UserWarning, match="marked for masking"):
            await finalize_rollout_token_capture(result, store)

        # Keep the masking decision in one top-level field.
        assert result[MASK_SAMPLE_KEY] is True
        assert MASK_SAMPLE_KEY not in result[TOKEN_CAPTURE_KEY]
        assert result[TOKEN_CAPTURE_KEY]["capture_incomplete"] is True

    async def test_a_healthy_rollout_is_not_flagged(self, tmp_path: Path) -> None:
        store = TokenCaptureStore(tmp_path)
        self._capture(store)
        result = self._record()

        await finalize_rollout_token_capture(result, store)

        # Omit the field so presence-based consumers keep healthy samples.
        assert MASK_SAMPLE_KEY not in result

    async def test_a_failed_build_keeps_its_records_and_reports_why(self, tmp_path: Path) -> None:
        store = TokenCaptureStore(tmp_path)
        malformed = TokenEntry(
            capture_key="0-0",
            model_call_id="c1",
            prompt_token_ids=[1, 2],
            generation_token_ids=[4, 5],
            generation_log_probs=[-0.1, -0.2],
            output_items=[{"type": "message", "role": "assistant", "content": []}],
            token_item_index=0,
        )
        malformed.generation_log_probs = [-0.1]
        store.append(malformed)
        result = self._record()

        with pytest.warns(UserWarning, match="marked for masking"):
            await finalize_rollout_token_capture(result, store)

        assert result[MASK_SAMPLE_KEY] is True
        assert "ValidationError" in result[TOKEN_CAPTURE_KEY]["error"]
        # Retain failed-build records as diagnostic evidence.
        assert store.path_for("0-0").stat().st_size > 0

    async def test_a_rollout_with_no_capture_key_is_masked(self, tmp_path: Path) -> None:
        result = self._record()
        del result[TASK_INDEX_KEY_NAME]
        del result[ROLLOUT_INDEX_KEY_NAME]

        with pytest.warns(UserWarning, match="carries no id"):
            built = await finalize_rollout_token_capture(result, TokenCaptureStore(tmp_path))

        # Mask the rollout before it reaches the trainer without ids.
        assert result[MASK_SAMPLE_KEY] is True
        assert result[TOKEN_CAPTURE_KEY]["error"] == "no capture key"
        assert built is not None and built["rebuilt_response"] is None

    async def test_nothing_recorded_for_a_rollout_that_needs_ids_is_masked(self, tmp_path: Path) -> None:
        result = self._record()

        with pytest.warns(UserWarning, match="marked for masking"):
            built = await finalize_rollout_token_capture(result, TokenCaptureStore(tmp_path))

        assert result[MASK_SAMPLE_KEY] is True
        assert result[TOKEN_CAPTURE_KEY]["error"] == "capture contains no token records"
        # Report the rollout as both masked and unbuilt.
        assert built is not None and built[MASK_SAMPLE_KEY] is True and built["rebuilt_response"] is None

    async def test_a_source_that_raises_loses_one_rollout_not_the_batch(self, tmp_path: Path) -> None:
        """Keep transport failures scoped to their rollout."""

        class _Failing:
            async def freeze(self, rollout_id: str):
                raise ConnectionError("data plane unreachable")

            async def drop(self, rollout_id: str, *, snapshot_id: str, version: int) -> bool:
                return False

            async def close(self) -> None: ...

        result = self._record()

        with pytest.warns(UserWarning, match="marked for masking"):
            built = await finalize_rollout_token_capture(result, _Failing())

        assert result[MASK_SAMPLE_KEY] is True
        assert "ConnectionError" in result[TOKEN_CAPTURE_KEY]["error"]
        assert built is not None and built["rebuilt_response"] is None


class TestRolloutCarriesTokenIds:
    def test_true_when_any_item_carries_generated_ids(self) -> None:
        result = {"response": {"output": [{"type": "message"}, {"generation_token_ids": [1]}]}}
        assert rollout_carries_token_ids(result) is True

    @pytest.mark.parametrize(
        "response",
        [
            {"output": []},
            {"output": [{"type": "message", "content": []}]},
            {"output": [{"generation_token_ids": []}]},  # An empty list contains no sampled ids.
            {},
            None,
        ],
    )
    def test_false_without_them(self, response) -> None:
        assert rollout_carries_token_ids({"response": response}) is False


class TestE2EInputJsonlFpathRejected:
    def test_e2e_config_rejects_input_jsonl_fpath(self) -> None:
        with pytest.raises(ConfigError, match=r"not supported when serving end-to-end"):
            E2ERolloutCollectionConfig.model_validate(
                {
                    "output_jsonl_fpath": "out.jsonl",
                    "split": "train",
                    "input_jsonl_fpath": "my_data.jsonl",
                }
            )

    def test_e2e_config_rejects_input_jsonl_fpath_from_dictconfig(self) -> None:
        # The CLI passes an OmegaConf DictConfig (a Mapping, not a dict). An isinstance(dict)
        # check silently let input_jsonl_fpath through on the real path â€” pin the Mapping match.
        with pytest.raises(ConfigError, match=r"not supported when serving end-to-end"):
            E2ERolloutCollectionConfig.model_validate(
                DictConfig(
                    {
                        "output_jsonl_fpath": "out.jsonl",
                        "split": "train",
                        "input_jsonl_fpath": "my_data.jsonl",
                    }
                )
            )

    def test_e2e_config_accepts_without_input_jsonl_fpath(self) -> None:
        config = E2ERolloutCollectionConfig.model_validate({"output_jsonl_fpath": "out.jsonl", "split": "train"})
        assert config.split == "train"

    def test_e2e_config_preserves_batch_manifest_path(self) -> None:
        config = E2ERolloutCollectionConfig.model_validate(
            {"output_jsonl_fpath": "out.jsonl", "split": "benchmark", "batch_manifest_fpath": "batch_manifest.json"}
        )
        assert config.batch_manifest_fpath == "batch_manifest.json"

    def test_no_serve_config_still_accepts_input_jsonl_fpath(self) -> None:
        config = RolloutCollectionConfig.model_validate(
            {"output_jsonl_fpath": "out.jsonl", "input_jsonl_fpath": "my_data.jsonl"}
        )
        assert config.input_jsonl_fpath == "my_data.jsonl"


class TestE2EExampleSplitRejected:
    @pytest.mark.parametrize("wrap", [dict, DictConfig])
    def test_example_split_gets_actionable_error_not_literal_error(self, wrap) -> None:
        with pytest.raises(ConfigError, match=r"--no-serve --agent <agent> --input"):
            E2ERolloutCollectionConfig.model_validate(wrap({"output_jsonl_fpath": "out.jsonl", "split": "example"}))

    def test_other_invalid_splits_still_fail_literal_validation(self) -> None:
        with pytest.raises(ValidationError, match=r"split"):
            E2ERolloutCollectionConfig.model_validate({"output_jsonl_fpath": "out.jsonl", "split": "test"})


class TestAgentMapRouting:
    """Pins the agent_map / agent_name routing contract (see dataset-decoupling RFC).

    These exist to fail loudly if the precedence semantics are ever changed silently
    (the #761 failure mode, where override quietly became backfill).
    """

    def _write_rows(self, tmp_path, rows):
        fpath = tmp_path / "input.jsonl"
        fpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return fpath

    def _config(self, tmp_path, fpath, **kwargs):
        return RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath), output_jsonl_fpath=str(tmp_path / "out.jsonl"), **kwargs
        )

    def _rcp_row(self, agent=None, content="q"):
        row = {"responses_create_params": {"input": [{"role": "user", "content": content}]}}
        if agent is not None:
            row["agent_ref"] = {"name": agent}
        return row

    def test_agent_name_overrides_existing_agent_ref(self, tmp_path) -> None:
        """agent_name re-routes ALL rows (restored #568 semantics), warning about the override."""
        fpath = self._write_rows(tmp_path, [self._rcp_row("old_agent"), self._rcp_row()])
        config = self._config(tmp_path, fpath, agent_name="new_agent")
        with pytest.warns(UserWarning, match="overrode agent_ref"):
            rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert [r["agent_ref"]["name"] for r in rows] == ["new_agent", "new_agent"]

    def test_agent_name_is_sugar_for_agent_map_default(self, tmp_path) -> None:
        config = self._config(tmp_path, self._write_rows(tmp_path, [self._rcp_row()]), agent_name="a")
        assert config.agent_map == {"_default": "a"}

    def test_agent_name_conflicting_with_agent_map_default_raises(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row()])
        with pytest.raises(ValueError, match="conflicts with agent_map._default"):
            self._config(tmp_path, fpath, agent_name="a", agent_map={"_default": "b"})

    def test_agent_map_specific_beats_default(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row("x"), self._rcp_row("y"), self._rcp_row()])
        config = self._config(tmp_path, fpath, agent_map={"x": "mapped_x", "_default": "fallback"})
        with pytest.warns(UserWarning, match="overrode agent_ref"):
            rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert [r["agent_ref"]["name"] for r in rows] == ["mapped_x", "fallback", "fallback"]

    def test_agent_map_without_default_leaves_unmapped_rows_alone(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row("x"), self._rcp_row("y")])
        config = self._config(tmp_path, fpath, agent_map={"x": "mapped_x"})
        with pytest.warns(UserWarning, match="overrode agent_ref"):
            rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert [r["agent_ref"]["name"] for r in rows] == ["mapped_x", "y"]

    def test_row_agent_ref_wins_when_no_map(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row("x")])
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, self._config(tmp_path, fpath))
        assert rows[0]["agent_ref"]["name"] == "x"

    def test_agent_name_matching_row_keeps_agent_ref_dict(self, tmp_path) -> None:
        """`gym eval run --agent X` on rows already routed to X must not strip extra agent_ref fields."""
        row = self._rcp_row()
        row["agent_ref"] = {"type": "responses_api_agents", "name": "x"}
        config = self._config(tmp_path, self._write_rows(tmp_path, [row]), agent_name="x")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert rows[0]["agent_ref"] == {"type": "responses_api_agents", "name": "x"}

    def test_agent_name_reroute_restamps_clean_agent_ref(self, tmp_path) -> None:
        """A real re-route replaces agent_ref outright; the old agent's extra fields don't carry over."""
        row = self._rcp_row()
        row["agent_ref"] = {"type": "responses_api_agents", "name": "old_agent"}
        config = self._config(tmp_path, self._write_rows(tmp_path, [row]), agent_name="new_agent")
        with pytest.warns(UserWarning, match="overrode agent_ref"):
            rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert rows[0]["agent_ref"] == {"name": "new_agent"}

    def test_missing_agent_still_hard_errors(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row()])
        config = self._config(tmp_path, fpath, agent_map={"x": "y"})
        with pytest.raises(ValueError, match="No agent specified"):
            RolloutCollectionHelper._preprocess_rows_from_config(None, config)

    def test_identity_mapping_does_not_warn(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row("a")])
        config = self._config(tmp_path, fpath, agent_name="a")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert rows[0]["agent_ref"]["name"] == "a"


class TestValidateAgentNames:
    def _rows(self, *names):
        return [{"agent_ref": {"name": n}} for n in names]

    def _cfg(self, **entries):
        return OmegaConf.create(
            {name: {"responses_api_agents": {"impl": {}}} for name in entries.get("agents", [])}
            | entries.get("extra", {})
        )

    def test_all_known_passes(self) -> None:
        cfg = self._cfg(agents=["agent_a", "agent_b"])
        RolloutCollectionHelper._validate_agent_names(self._rows("agent_a", "agent_b"), cfg)

    def test_unknown_agent_raises_with_suggestion(self) -> None:
        cfg = self._cfg(agents=["math_with_judge_simple_agent"])
        with pytest.raises(ValueError, match="did you mean 'math_with_judge_simple_agent'"):
            RolloutCollectionHelper._validate_agent_names(self._rows("math_with_judge_simple_agnet"), cfg)

    def test_unknown_agent_without_close_match_raises(self) -> None:
        cfg = self._cfg(agents=["a"])
        with pytest.raises(ValueError, match="not present in the running config"):
            RolloutCollectionHelper._validate_agent_names(self._rows("zzz_completely_unrelated"), cfg)

    def test_non_agent_instance_raises(self) -> None:
        """Routing to an existing but non-agent instance (e.g. agent_map to an RS name) must fail
        pre-dispatch: /run only exists on agent servers."""
        cfg = self._cfg(agents=["math_agent"], extra={"math_rs": {"resources_servers": {"impl": {}}}})
        with pytest.raises(ValueError, match="exists but is not an agent instance"):
            RolloutCollectionHelper._validate_agent_names(self._rows("math_rs"), cfg)

    def test_agent_type_points_at_its_instances(self) -> None:
        """NVIDIA-NeMo/Gym#4725: `--agent simple_agent` names the agent type, not the instance."""
        cfg = OmegaConf.create(
            {
                "ontology_simple_agent": {"responses_api_agents": {"simple_agent": {}}},
                "other_simple_agent": {"responses_api_agents": {"simple_agent": {}}},
            }
        )
        with pytest.raises(ValueError) as error:
            RolloutCollectionHelper._validate_agent_names(self._rows("simple_agent"), cfg)
        message = str(error.value)
        assert "an agent type, not an instance; use 'ontology_simple_agent', 'other_simple_agent'" in message
        assert "Agent instances in this run: 'ontology_simple_agent', 'other_simple_agent'" in message

    def test_a_run_without_agent_instances_says_so(self) -> None:
        cfg = self._cfg(extra={"math_rs": {"resources_servers": {"impl": {}}}})
        with pytest.raises(ValueError, match="Agent instances in this run: none. "):
            RolloutCollectionHelper._validate_agent_names(self._rows("simple_agent"), cfg)

    def test_listed_agent_instances_are_capped_at_ten(self) -> None:
        cfg = OmegaConf.create(
            {f"env_{index:02d}_agent": {"responses_api_agents": {"simple_agent": {}}} for index in range(12)}
        )
        with pytest.raises(ValueError) as error:
            RolloutCollectionHelper._validate_agent_names(self._rows("simple_agent"), cfg)
        message = str(error.value)
        assert "use 'env_00_agent', " in message and "'env_09_agent' and 2 more)" in message
        assert "'env_10_agent'" not in message
        assert "Agent instances in this run: 'env_00_agent', " in message and "'env_09_agent' and 2 more." in message


# A merged config shaped like real ones: one RS instance, agents pointing at RSes via the
# resources_server.name edge, plus a self-contained agent that declares no RS.
_RESOLVER_CONFIG = {
    "math_rs": {"resources_servers": {"math_rs_impl": {"entrypoint": "app.py"}}},
    "math_agent": {
        "responses_api_agents": {
            "simple_agent": {"resources_server": {"type": "resources_servers", "name": "math_rs"}}
        }
    },
    "tau2_agent": {"responses_api_agents": {"tau2": {"entrypoint": "app.py"}}},
    "shared_rs": {"resources_servers": {"impl": {}}},
    "shared_agent_a": {"responses_api_agents": {"a": {"resources_server": {"name": "shared_rs"}}}},
    "shared_agent_b": {"responses_api_agents": {"b": {"resources_server": {"name": "shared_rs"}}}},
    "orphan_rs": {"resources_servers": {"impl": {}}},
    # Dataset-level `agent:` pins (the escape hatch for ambiguous configs).
    "pinned_rs": {"resources_servers": {"impl": {"datasets": [{"agent": "pinned_agent_b"}]}}},
    "pinned_agent_a": {"responses_api_agents": {"a": {"resources_server": {"name": "pinned_rs"}}}},
    "pinned_agent_b": {"responses_api_agents": {"b": {"resources_server": {"name": "pinned_rs"}}}},
    "mispinned_rs": {"resources_servers": {"impl": {"datasets": [{"agent": "math_agent"}]}}},
    "conflict_rs": {
        "resources_servers": {"impl": {"datasets": [{"agent": "shared_agent_a"}, {"agent": "shared_agent_b"}]}}
    },
    "mispinned_agent": {"responses_api_agents": {"a": {"datasets": [{"agent": "math_agent"}]}}},
}


class TestResolveTaskSources:
    """Pins the task_source -> agent resolution contract (dataset-decoupling RFC)."""

    def _resolve(self, rows):
        RolloutCollectionHelper.resolve_task_sources(rows, OmegaConf.create(_RESOLVER_CONFIG))
        return rows

    def test_rs_task_source_inverts_to_unique_agent(self) -> None:
        rows = [{"task_source": "math_rs"}]
        assert self._resolve(rows)[0]["agent_ref"] == {"name": "math_agent"}

    def test_agent_task_source_routes_directly(self) -> None:
        """Self-contained environments: the declaring instance IS the agent."""
        rows = [{"task_source": "tau2_agent"}]
        assert self._resolve(rows)[0]["agent_ref"] == {"name": "tau2_agent"}

    def test_existing_agent_ref_wins_over_task_source(self) -> None:
        rows = [{"task_source": "math_rs", "agent_ref": {"name": "tau2_agent"}}]
        assert self._resolve(rows)[0]["agent_ref"] == {"name": "tau2_agent"}

    def test_no_task_source_rows_is_noop(self) -> None:
        rows = [{"agent_ref": {"name": "math_agent"}}]
        assert self._resolve(rows) == [{"agent_ref": {"name": "math_agent"}}]

    def test_unknown_task_source_raises_with_suggestion(self) -> None:
        with pytest.raises(ValueError, match="did you mean 'math_rs'"):
            self._resolve([{"task_source": "math_rss"}])

    def test_ambiguous_rs_raises_naming_agent_map(self) -> None:
        with pytest.raises(ValueError, match=r"2 agents reference this resources server.*agent_map"):
            self._resolve([{"task_source": "shared_rs"}])

    def test_rs_with_no_agent_raises(self) -> None:
        with pytest.raises(ValueError, match="no agent in the running config references"):
            self._resolve([{"task_source": "orphan_rs"}])

    def test_agent_pin_disambiguates_shared_rs(self) -> None:
        """The dataset-level `agent:` pin reaches dispatch: an RS referenced by two agents routes
        to the pinned one instead of erroring as ambiguous."""
        rows = [{"task_source": "pinned_rs"}]
        assert self._resolve(rows)[0]["agent_ref"] == {"name": "pinned_agent_b"}

    def test_agent_pin_not_referencing_the_rs_raises(self) -> None:
        """A pin naming an agent wired to a different RS must not silently re-route."""
        with pytest.raises(ValueError, match="no agent of that name references resources server 'mispinned_rs'"):
            self._resolve([{"task_source": "mispinned_rs"}])

    def test_conflicting_agent_pins_raise_naming_agent_map(self) -> None:
        with pytest.raises(ValueError, match=r"conflicting agents.*agent_map"):
            self._resolve([{"task_source": "conflict_rs"}])

    def test_agent_pin_on_agent_declared_dataset_must_name_the_declarer(self) -> None:
        with pytest.raises(ValueError, match="the pin would silently not apply"):
            self._resolve([{"task_source": "mispinned_agent"}])

    def test_task_source_survives_resolution(self) -> None:
        """The stamp stays on the row (provenance); only agent_ref is added."""
        rows = self._resolve([{"task_source": "math_rs"}])
        assert rows[0]["task_source"] == "math_rs"

    def test_legacy_agent_ref_rows_warn_deprecation(self) -> None:
        """Rows routed purely by their baked-in agent_ref (no task_source) are the legacy
        path, slated for removal after the deprecation cycle; each run warns once with a count."""
        rows = [{"agent_ref": {"name": "math_agent"}}, {"agent_ref": {"name": "math_agent"}}]
        with pytest.warns(DeprecationWarning, match="2 rows routed via their baked-in agent_ref"):
            self._resolve(rows)
        assert all(r["agent_ref"] == {"name": "math_agent"} for r in rows)

    def test_task_source_rows_do_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            self._resolve([{"task_source": "math_rs"}])


class TestFanOut:
    def _write_rows(self, tmp_path, rows):
        fpath = tmp_path / "input.jsonl"
        fpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return fpath

    def _rcp_row(self, **extra):
        return {"responses_create_params": {"input": [{"role": "user", "content": "q"}]}, **extra}

    def test_fan_out_by_task_source_emits_one_copy_per_agent(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row(task_source="shared_rs")])
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            fan_out={"shared_rs": ["shared_agent_a", "shared_agent_b"]},
        )
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert [r["agent_ref"]["name"] for r in rows] == ["shared_agent_a", "shared_agent_b"]
        assert [r[ROLLOUT_INDEX_KEY_NAME] for r in rows] == [0, 1]
        assert len({r[TASK_INDEX_KEY_NAME] for r in rows}) == 1

    def test_fan_out_by_agent_ref_name(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row(agent_ref={"name": "agent_a"})])
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            fan_out={"agent_a": ["agent_x", "agent_y"]},
        )
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert [r["agent_ref"]["name"] for r in rows] == ["agent_x", "agent_y"]

    def test_fan_out_composes_with_per_agent_num_repeats(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row(task_source="shared_rs")])
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            fan_out={"shared_rs": ["shared_agent_a", "shared_agent_b"]},
            num_repeats={"shared_agent_a": 2, "shared_agent_b": 1},
        )
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert [r["agent_ref"]["name"] for r in rows] == ["shared_agent_a", "shared_agent_a", "shared_agent_b"]
        assert [r[ROLLOUT_INDEX_KEY_NAME] for r in rows] == [0, 1, 2]

    async def test_fanned_copies_dispatch_to_distinct_agents(self, tmp_path, monkeypatch) -> None:
        """End-to-end through run_examples: each fan-out copy is POSTed to its own agent server."""
        fpath = self._write_rows(tmp_path, [self._rcp_row(task_source="shared_rs")])
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            fan_out={"shared_rs": ["shared_agent_a", "shared_agent_b"]},
        )
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)

        posted = []

        async def fake_post(server_name, url_path, **kwargs):
            posted.append(server_name)
            response = MagicMock()
            response.ok = True
            response.read = AsyncMock(return_value=b"{}")
            return response

        mock_client = MagicMock()
        mock_client.post = fake_post
        mock_client.global_config_dict = OmegaConf.create(
            {
                name: block
                for agent in ("shared_agent_a", "shared_agent_b")
                for name, block in (
                    (agent, {"responses_api_agents": {"impl": {}}}),
                    (
                        f"{agent}_environment_server",
                        {"environment_servers": {"legacy_agent": {"agent_server": {"name": agent}}}},
                    ),
                )
            }
        )
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "setup_server_client_utils", lambda *a, **k: mock_client
        )
        for fut in RolloutCollectionHelper().run_examples(rows):
            await fut
        assert sorted(posted) == ["shared_agent_a_environment_server", "shared_agent_b_environment_server"]

    def test_fan_out_keys_match_data_side_name_and_win_over_agent_map(self, tmp_path) -> None:
        """fan_out keys match the name the DATA carries (pre-override); its targets are final,
        so a competing agent_map rewrite does not leak into fanned copies."""
        fpath = self._write_rows(tmp_path, [self._rcp_row(agent_ref={"name": "agent_a"})])
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            agent_map={"agent_a": "agent_z"},
            fan_out={"agent_a": ["agent_x", "agent_y"]},
        )
        with pytest.warns(UserWarning, match="overrode agent_ref"):
            rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert [r["agent_ref"]["name"] for r in rows] == ["agent_x", "agent_y"]

    def test_unmatched_rows_pass_through_fan_out(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row(agent_ref={"name": "other"})])
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            fan_out={"shared_rs": ["shared_agent_a"]},
        )
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert [r["agent_ref"]["name"] for r in rows] == ["other"]


class TestTaskSourcePreprocess:
    def _write_rows(self, tmp_path, rows):
        fpath = tmp_path / "input.jsonl"
        fpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return fpath

    def _rcp_row(self, **extra):
        return {"responses_create_params": {"input": [{"role": "user", "content": "q"}]}, **extra}

    def test_task_source_row_defers_resolution(self, tmp_path) -> None:
        """Preprocess leaves task_source rows without agent_ref; resolution happens at dispatch prep."""
        fpath = self._write_rows(tmp_path, [self._rcp_row(task_source="math_rs")])
        config = RolloutCollectionConfig(input_jsonl_fpath=str(fpath), output_jsonl_fpath=str(tmp_path / "o.jsonl"))
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert "agent_ref" not in rows[0]
        assert rows[0]["task_source"] == "math_rs"

    def test_agent_map_keyed_by_task_source(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row(task_source="math_rs")])
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "o.jsonl"),
            agent_map={"math_rs": "some_agent"},
        )
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert rows[0]["agent_ref"] == {"name": "some_agent"}

    def test_agent_default_covers_task_source_rows(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row(task_source="math_rs")])
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath), output_jsonl_fpath=str(tmp_path / "o.jsonl"), agent_name="z"
        )
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert rows[0]["agent_ref"] == {"name": "z"}

    def test_agent_map_task_source_key_matches_dual_stamped_row(self, tmp_path) -> None:
        """Derived artifacts carry BOTH task_source and a resolved agent_ref; a map entry
        keyed by either must re-route them (agent-name entry wins over task_source entry)."""
        fpath = self._write_rows(tmp_path, [self._rcp_row(task_source="math_rs", agent_ref={"name": "math_agent"})])
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "o.jsonl"),
            agent_map={"math_rs": "swe_agent"},
        )
        with pytest.warns(UserWarning, match="overrode agent_ref"):
            rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert rows[0]["agent_ref"] == {"name": "swe_agent"}

    def test_agent_map_agent_key_beats_task_source_key(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row(task_source="math_rs", agent_ref={"name": "math_agent"})])
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "o.jsonl"),
            agent_map={"math_agent": "by_agent", "math_rs": "by_source"},
        )
        with pytest.warns(UserWarning, match="overrode agent_ref"):
            rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert rows[0]["agent_ref"] == {"name": "by_agent"}

    def test_num_repeats_keyed_by_task_source(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._rcp_row(task_source="math_rs")])
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath),
            output_jsonl_fpath=str(tmp_path / "o.jsonl"),
            num_repeats={"math_rs": 3},
        )
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert len(rows) == 3

    async def test_run_from_config_resolves_task_source_before_materialized_write(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """task_source-only rows must be resolved to an agent BEFORE the materialized-inputs
        file is written: custom drivers (e.g. gdpval's orchestrator) read agent_ref from it."""
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_global_config_dict", lambda: {})

        source_row = {"responses_create_params": {"input": []}, "task_source": "math_rs"}
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(orjson.dumps(source_row) + b"\n")
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            disable_aggregation=True,
        )

        mock_client = MagicMock()
        mock_client.global_config_dict = OmegaConf.create(
            {
                "math_rs": {"resources_servers": {"impl": {}}},
                "math_agent": {"responses_api_agents": {"impl": {"resources_server": {"name": "math_rs"}}}},
                "math_environment_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "math_agent"}}}
                },
            }
        )

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return mock_client

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                future = Future()
                future.set_result(_CompletedRollout(row=examples[0], result={"response": {}}, rollout_latency_ms=None))
                return [future]

        await Helper().run_from_config(config)

        [materialized] = [orjson.loads(line) for line in config.materialized_jsonl_fpath.read_bytes().splitlines()]
        assert materialized["agent_ref"] == {"name": "math_agent"}
        assert materialized["task_source"] == "math_rs"


class TestFanOutValidation:
    """fan_out misconfiguration must fail loudly at config time, not drop rows silently."""

    def _config(self, tmp_path, **kwargs):
        return RolloutCollectionConfig(
            input_jsonl_fpath=str(tmp_path / "in.jsonl"), output_jsonl_fpath=str(tmp_path / "out.jsonl"), **kwargs
        )

    def test_empty_target_list_rejected(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="empty list"):
            self._config(tmp_path, fan_out={"math": []})

    def test_duplicate_targets_rejected(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="more than once.*agent_a"):
            self._config(tmp_path, fan_out={"math": ["agent_a", "agent_a", "agent_b"]})


class TestNumRepeatsKeyPrecedence:
    """num_repeats keys match the dispatched agent OR the row's original routing key; the
    dispatched agent wins on conflict. Pins the documented agent_map+num_repeats combination."""

    def _write_rows(self, tmp_path, rows):
        fpath = tmp_path / "input.jsonl"
        fpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return fpath

    def _config(self, tmp_path, fpath, **kwargs):
        return RolloutCollectionConfig(
            input_jsonl_fpath=str(fpath), output_jsonl_fpath=str(tmp_path / "out.jsonl"), **kwargs
        )

    def _ts_row(self, task_source="math"):
        return {"responses_create_params": {"input": [{"role": "user", "content": "q"}]}, "task_source": task_source}

    def test_agent_map_composes_with_source_keyed_num_repeats(self, tmp_path) -> None:
        """agent_map={math: math_agent} + num_repeats={math: 3}: rows route to math_agent AND
        repeat 3 times via their original routing key."""
        fpath = self._write_rows(tmp_path, [self._ts_row("math")])
        config = self._config(tmp_path, fpath, agent_map={"math": "math_agent"}, num_repeats={"math": 3})
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert len(rows) == 3
        assert all(r["agent_ref"]["name"] == "math_agent" for r in rows)

    def test_target_keyed_num_repeats_still_matches(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._ts_row("math")])
        config = self._config(tmp_path, fpath, agent_map={"math": "math_agent"}, num_repeats={"math_agent": 2})
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert len(rows) == 2

    def test_dispatched_agent_wins_over_routing_key(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._ts_row("math")])
        config = self._config(
            tmp_path, fpath, agent_map={"math": "math_agent"}, num_repeats={"math": 5, "math_agent": 2}
        )
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert len(rows) == 2

    def test_fan_out_composes_with_source_keyed_num_repeats(self, tmp_path) -> None:
        """fan_out={math: [a, b]} + num_repeats={math: 2}: each fanned copy repeats 2 times."""
        fpath = self._write_rows(tmp_path, [self._ts_row("math")])
        config = self._config(tmp_path, fpath, fan_out={"math": ["agent_a", "agent_b"]}, num_repeats={"math": 2})
        rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
        assert len(rows) == 4
        by_agent = Counter(r["agent_ref"]["name"] for r in rows)
        assert by_agent == {"agent_a": 2, "agent_b": 2}

    def test_source_keyed_entry_does_not_trigger_typo_warning(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._ts_row("math")])
        config = self._config(tmp_path, fpath, agent_map={"math": "math_agent"}, num_repeats={"math": 3})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            RolloutCollectionHelper._preprocess_rows_from_config(None, config)

    def test_missing_key_error_names_both_candidates(self, tmp_path) -> None:
        fpath = self._write_rows(tmp_path, [self._ts_row("math")])
        config = self._config(tmp_path, fpath, agent_map={"math": "math_agent"}, num_repeats={"other": 1})
        with pytest.raises(ValueError, match="math_agent / math"):
            RolloutCollectionHelper._preprocess_rows_from_config(None, config)


class TestPreprocessExamples:
    """Public preprocessing entry point for direct run_examples callers (e.g. NeMo RL): applies
    agent_map/fan_out/num_repeats to caller-held rows without touching the filesystem."""

    def _ts_row(self, task_source="math"):
        return {"responses_create_params": {"input": [{"role": "user", "content": "q"}]}, "task_source": task_source}

    def test_applies_all_knobs(self) -> None:
        examples = [self._ts_row("math"), self._ts_row("other")]
        rows = RolloutCollectionHelper().preprocess_examples(
            examples,
            agent_map={"other": "other_agent"},
            fan_out={"math": ["agent_a", "agent_b"]},
            num_repeats={"math": 2, "_default": 1},
        )
        by_agent = Counter(r["agent_ref"]["name"] for r in rows)
        assert by_agent == {"agent_a": 2, "agent_b": 2, "other_agent": 1}
        # Rollout indexes enumerate copies within each task.
        assert sorted(r["_ng_rollout_index"] for r in rows if r["_ng_task_index"] == 0) == [0, 1, 2, 3]

    def test_does_not_mutate_inputs(self) -> None:
        examples = [self._ts_row("math")]
        snapshot = json.dumps(examples, sort_keys=True)
        RolloutCollectionHelper().preprocess_examples(examples, num_repeats=3)
        assert json.dumps(examples, sort_keys=True) == snapshot

    def test_resolves_task_sources_when_config_given(self) -> None:
        cfg = OmegaConf.create(_RESOLVER_CONFIG)
        rows = RolloutCollectionHelper().preprocess_examples(
            [self._ts_row("math_rs")], global_config_dict=cfg, num_repeats=2
        )
        assert len(rows) == 2
        assert all(r["agent_ref"]["name"] == "math_agent" for r in rows)

    def test_validates_knobs_like_the_cli(self) -> None:
        with pytest.raises(ValueError, match="empty list"):
            RolloutCollectionHelper().preprocess_examples([self._ts_row()], fan_out={"math": []})

    def test_selects_task_ids_once_each_then_repeats(self) -> None:
        examples = [{**self._ts_row(), "task_id": task_id} for task_id in ("a", "a", "b", "c")]
        rows = RolloutCollectionHelper().preprocess_examples(examples, task_ids=["c", "a"], num_repeats=2)
        assert [r["task_id"] for r in rows] == ["a", "a", "c", "c"]

    def test_unknown_task_id_fails(self) -> None:
        with pytest.raises(ConfigError, match="No input rows for task ids"):
            RolloutCollectionHelper().preprocess_examples([{**self._ts_row(), "task_id": "a"}], task_ids=["b"])


@pytest.mark.parametrize("alias_kind", ["dotdot", "symlink"])
def test_aggregate_expansion_deduplicates_legacy_path_aliases(tmp_path, alias_kind):
    directory = tmp_path / "shard"
    directory.mkdir()
    output = directory / "rollouts.jsonl"
    output.write_text("{}\n")
    if alias_kind == "dotdot":
        alias = directory / ".." / "shard" / "rollouts.jsonl"
    else:
        alias = tmp_path / "alias.jsonl"
        alias.symlink_to(output)
    assert _expand_input_glob(f"{output},{alias}") == [str(output)]
    # Independent runs may have identical input inventories and results.
    independent = tmp_path / "independent.jsonl"
    independent.write_bytes(output.read_bytes())
    assert _expand_input_glob(f"{output},{independent}") == [str(output), str(independent)]


class TestTurnsFromModelCalls:
    """Turns come from captured model calls when the agent reports no turns of its own."""

    @staticmethod
    def _call(call_id: str, response: dict, *, started_at: float, response_id: str | None = None):
        from nemo_gym.trajectory.trajectory_record import TrajectoryModelCall

        return TrajectoryModelCall.model_validate(
            {
                "model_call_id": call_id,
                "started_at": started_at,
                "request": {"input": [{"role": "user", "content": call_id}]},
                "response": response,
                "response_metadata": {
                    "response_id": response_id,
                    "model_ref": {"type": "responses_api_models", "name": "policy_model"},
                },
            }
        )

    @staticmethod
    def _invocation(invocation_id: str, call_ids: list[str]):
        from nemo_gym.trajectory.trajectory_record import AgentInvocation

        return AgentInvocation.model_validate(
            {"invocation_id": invocation_id, "model_calls": [{"model_call_id": call_id} for call_id in call_ids]}
        )

    def test_responses_calls_become_turns_of_the_referencing_invocation(self) -> None:
        tool_call = {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{}"}
        reasoning = {"type": "reasoning", "id": "r1", "summary": []}
        message = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "cold"}]}
        calls = [
            self._call("first", {"output": [reasoning, tool_call]}, started_at=1.0),
            self._call("second", {"output": [message]}, started_at=2.0),
        ]

        turns = nemo_gym.rollouts.trajectory_builder._turns_from_model_calls(
            "task", "rollout", [self._invocation("root", ["first", "second"])], calls, resolved=True
        )

        assert [(turn.invocation_id, turn.turn_no) for turn in turns] == [("root", 1), ("root", 2)]
        assert turns[0].answer == [tool_call]
        assert turns[0].reasoning_content == [reasoning]
        assert turns[0].question == [{"type": "message", "role": "user", "content": "first"}]
        # step_count counts tool calls made before the turn, as agents that build their own turns do.
        assert [turn.step_count for turn in turns] == [0, 1]
        assert turns[0].model_calls[0].model_call_id == "first"
        assert [turn.resolved for turn in turns] == [None, True]

    @pytest.mark.parametrize("reference_key", ["model_call_id", "response_id", "both"])
    def test_compaction_helpers_are_retained_and_billed_without_policy_turns(self, reference_key: str) -> None:
        model_ref = {"type": "responses_api_models", "name": "policy_model"}
        helper_ref = {"model_ref": model_ref}
        if reference_key in ("model_call_id", "both"):
            helper_ref["model_call_id"] = "summary"
        if reference_key in ("response_id", "both"):
            helper_ref["response_id"] = "resp-summary"
        result = {
            "resolved": True,
            "ng_agent_observations": {
                "source": "opencode",
                "records": [
                    {
                        "kind": "agent_invocation",
                        "invocation_id": "root",
                        "model_calls": [{"model_call_id": call_id} for call_id in ("first", "summary", "last")],
                    },
                    {
                        "kind": "context_compaction",
                        "invocation_id": "root",
                        "model_calls": [helper_ref],
                        "outcome": "completed",
                        "summary": "Continue the task.",
                    },
                ],
            },
            "ng_model_call_capture": {
                "calls": [
                    {
                        "model_call_id": call_id,
                        "response_id": f"resp-{call_id}",
                        "model_ref": model_ref,
                        "response": {"output": []},
                        "tokens_in": tokens_in,
                        "tokens_out": 2,
                        "started_at": index + 1.0,
                        "status_code": 200,
                    }
                    for index, (call_id, tokens_in) in enumerate((("first", 10), ("summary", 20), ("last", 30)))
                ]
            },
        }

        _attach_trajectory_record({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}, result)

        trajectory = result[NG_TRAJECTORY_KEY]
        assert [turn["model_calls"][0]["model_call_id"] for turn in trajectory["turns"]] == ["first", "last"]
        assert [turn["turn_no"] for turn in trajectory["turns"]] == [1, 2]
        assert [turn["resolved"] for turn in trajectory["turns"]] == [None, True]
        assert [call["model_call_id"] for call in trajectory["model_calls"]] == ["first", "summary", "last"]
        assert [ref["model_call_id"] for ref in trajectory["invocations"][0]["model_calls"]] == [
            "first",
            "summary",
            "last",
        ]
        perf = _build_ng_perf(result, rollout_latency_ms=None)
        assert perf["num_turns"] == 2
        assert perf["prompt_tokens"] == 60
        assert perf["completion_tokens"] == 6
        assert perf["token_observability_coverage"] == 1.0

    @pytest.mark.parametrize("reference_key", ["model_call_id", "response_id", "both"])
    @pytest.mark.parametrize("ownership", ["different_owner", "root_first", "root_last"])
    def test_compaction_exclusion_preserves_conflicting_ownership(self, reference_key: str, ownership: str) -> None:
        from nemo_gym.rollouts.harness_capabilities.checker import inspect_record

        model_ref = {"type": "responses_api_models", "name": "policy_model"}
        helper_ref = {"model_ref": model_ref}
        if reference_key in ("model_call_id", "both"):
            helper_ref["model_call_id"] = "summary"
        if reference_key in ("response_id", "both"):
            helper_ref["response_id"] = "resp-summary"
        root_refs = [{"model_call_id": "policy"}]
        if ownership != "different_owner":
            root_refs.append({"model_call_id": "summary"})
        invocations = [
            {"kind": "agent_invocation", "invocation_id": "root", "model_calls": root_refs},
            {"kind": "agent_invocation", "invocation_id": "other", "model_calls": [{"model_call_id": "summary"}]},
        ]
        if ownership == "root_last":
            invocations.reverse()
        compaction = {"kind": "context_compaction", "invocation_id": "root", "model_calls": [helper_ref]}
        result = {
            "ng_agent_observations": {"source": "harness", "records": [*invocations, compaction]},
            "ng_model_call_capture": {
                "calls": [
                    {
                        "model_call_id": call_id,
                        "response_id": f"resp-{call_id}",
                        "model_ref": model_ref,
                        "response": {"output": []},
                        "status_code": 200,
                    }
                    for call_id in ("policy", "summary")
                ]
            },
        }

        _attach_trajectory_record({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}, result)

        trajectory = result[NG_TRAJECTORY_KEY]
        assert [ref["model_call_id"] for turn in trajectory["turns"] for ref in turn["model_calls"]] == ["policy"]
        assert [call["model_call_id"] for call in trajectory["model_calls"]] == ["policy", "summary"]
        # Keep both ownership claims: excluding a helper must not repair the evidence.
        assert {
            invocation["invocation_id"]: [ref["model_call_id"] for ref in invocation["model_calls"]]
            for invocation in trajectory["invocations"]
        } == {
            invocation["invocation_id"]: [ref["model_call_id"] for ref in invocation["model_calls"]]
            for invocation in invocations
        }
        assert result[NG_AGENT_OBSERVATIONS_KEY]["records"][-1] == compaction
        if ownership != "different_owner":
            checks = {check["id"]: check for check in inspect_record(result)["checks"]}
            assert checks["ownership.call_owner"]["status"] == "fail"
            assert checks["steps.attempt_accounting"]["status"] == "pass"

    @pytest.mark.parametrize("conflict", ["response", "model", "ambiguous"])
    def test_invalid_compaction_reference_does_not_hide_policy_calls(self, conflict: str) -> None:
        from nemo_gym.trajectory.trajectory_record import ContextCompactionObservation

        calls = [self._call("policy", {"output": []}, started_at=1.0, response_id="resp-policy")]
        reference = {
            "model_call_id": "policy",
            "response_id": "wrong" if conflict == "response" else "resp-policy",
            "model_ref": {"type": "responses_api_models", "name": "wrong" if conflict == "model" else "policy_model"},
        }
        if conflict == "ambiguous":
            calls.append(calls[0].model_copy(deep=True))
        compaction = ContextCompactionObservation.model_validate({"invocation_id": "root", "model_calls": [reference]})
        turns = nemo_gym.rollouts.trajectory_builder._turns_from_model_calls(
            "task", "rollout", [self._invocation("root", ["policy"])], calls, None, compactions=[compaction]
        )
        assert len(turns) == len(calls)

    def test_chat_completion_calls_split_the_message_and_its_reasoning(self) -> None:
        message = {"role": "assistant", "content": "", "reasoning_content": "think", "tool_calls": [{"id": "t1"}]}
        calls = [self._call("only", {"choices": [{"message": message}]}, started_at=1.0)]

        [turn] = nemo_gym.rollouts.trajectory_builder._turns_from_model_calls(
            "task", "rollout", [self._invocation("root", ["only"])], calls, resolved=None
        )

        assert turn.invocation_id == "root"
        assert turn.reasoning_content == "think"
        assert turn.answer == {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]}

    def test_messages_calls_split_the_content_blocks_and_their_thinking(self) -> None:
        # Claude Code calls the Model Server's Anthropic Messages API.
        thinking = {"type": "thinking", "thinking": "inspect first"}
        tool_use = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}
        text = {"type": "text", "text": "Answer: 18"}
        calls = [
            self._call(
                "first", {"type": "message", "role": "assistant", "content": [thinking, tool_use]}, started_at=1.0
            ),
            self._call("second", {"type": "message", "role": "assistant", "content": [text]}, started_at=2.0),
        ]

        turns = nemo_gym.rollouts.trajectory_builder._turns_from_model_calls(
            "task", "rollout", [self._invocation("root", ["first", "second"])], calls, resolved=True
        )

        assert turns[0].reasoning_content == [thinking]
        assert turns[0].answer == [tool_use]
        assert turns[1].reasoning_content is None
        assert turns[1].answer == [text]
        assert [turn.step_count for turn in turns] == [0, 1]

    def test_a_call_that_returned_nothing_is_not_a_turn(self) -> None:
        from nemo_gym.trajectory.trajectory_record import TrajectoryModelCall

        failed = TrajectoryModelCall.model_validate({"model_call_id": "failed", "started_at": 1.0})
        answered = self._call("answered", {"output": []}, started_at=2.0)

        turns = nemo_gym.rollouts.trajectory_builder._turns_from_model_calls(
            "task", "rollout", [self._invocation("root", ["failed", "answered"])], [failed, answered], None
        )

        assert [(turn.model_calls[0].model_call_id, turn.turn_no) for turn in turns] == [("answered", 1)]

    @pytest.mark.parametrize("status", [400, 429, 500])
    def test_http_error_payload_is_retained_without_becoming_a_turn(self, status: int) -> None:
        failed = self._call("failed", {"error": {"message": "try again"}}, started_at=1.0)
        failed.response_metadata.status_code = status
        answered = self._call("answered", {"output": []}, started_at=2.0)
        invocation = self._invocation("root", ["failed", "answered"])
        turns = nemo_gym.rollouts.trajectory_builder._turns_from_model_calls(
            "task", "rollout", [invocation], [failed, answered], None
        )
        assert [(turn.model_calls[0].model_call_id, turn.turn_no) for turn in turns] == [("answered", 1)]
        assert [ref.model_call_id for ref in invocation.model_calls] == ["failed", "answered"]
        assert failed.response == {"error": {"message": "try again"}}

    @pytest.mark.parametrize("invocation_count", [1, 2])
    def test_a_call_no_invocation_references_is_skipped(self, invocation_count: int) -> None:
        calls = [
            self._call("owned", {"output": []}, started_at=1.0),
            self._call("orphan", {"output": []}, started_at=2.0),
        ]
        invocations = [self._invocation("assistant", ["owned"]), self._invocation("user", [])][:invocation_count]

        turns = nemo_gym.rollouts.trajectory_builder._turns_from_model_calls(
            "task", "rollout", invocations, calls, None
        )

        assert [turn.model_calls[0].model_call_id for turn in turns] == ["owned"]

    @pytest.mark.parametrize("has_invocation", [False, True])
    def test_unowned_capture_is_preserved_without_inventing_turns(self, has_invocation: bool) -> None:
        result = {
            "ng_model_call_capture": {
                "calls": [{"model_call_id": "unowned", "response": {"output": []}, "status_code": 200}]
            },
        }
        if has_invocation:
            result["ng_agent_observations"] = {
                "source": "external_harness",
                "records": [{"kind": "agent_invocation", "invocation_id": "root"}],
            }

        _attach_trajectory_record({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}, result)

        trajectory = result[NG_TRAJECTORY_KEY]
        assert trajectory["turns"] == []
        assert [call["model_call_id"] for call in trajectory["model_calls"]] == ["unowned"]
        assert "turns_unavailable" in {gap["code"] for gap in trajectory["gaps"]}

    @pytest.mark.parametrize("reference_key", ["model_call_id", "response_id"])
    @pytest.mark.parametrize("declared_verifier", [False, True])
    def test_judge_capture_does_not_become_a_policy_turn(self, reference_key: str, declared_verifier: bool) -> None:
        from nemo_gym.rollouts.health.checks import (
            _bind_policy_call_views,
            _normalized_trajectory_calls,
            _rollout_token_count_mismatch,
        )

        row = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        result = {
            "response": {"usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}},
            "ng_agent_observations": {
                "source": "hermes",
                "records": [
                    {
                        "kind": "agent_invocation",
                        "invocation_id": "root",
                        "model_calls": [
                            {
                                reference_key: "policy" if reference_key == "model_call_id" else "resp-policy",
                                "model_ref": {"type": "responses_api_models", "name": "policy_model"},
                            }
                        ],
                    }
                ],
            },
            "ng_model_call_capture": {
                "calls": [
                    {
                        "model_call_id": call_id,
                        "response_id": f"resp-{call_id}",
                        "model_ref": {"type": "responses_api_models", "name": model_name},
                        "request": {"input": [{"role": "user", "content": call_id}]},
                        "response": {
                            "id": f"resp-{call_id}",
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [{"type": "output_text", "text": "answer"}],
                                }
                            ],
                        },
                        "tokens_in": tokens_in,
                        "tokens_out": tokens_out,
                        "started_at": started_at,
                        "status_code": 200,
                    }
                    for call_id, model_name, tokens_in, tokens_out, started_at in [
                        ("policy", "policy_model", 10, 2, 1.0),
                        ("judge", "judge_model", 20, 3, 2.0),
                    ]
                ]
            },
        }

        if declared_verifier:
            result["ng_model_call_capture"]["verifier_invocations"] = [
                {"invocation_id": "judge-invocation", "model_calls": [{"model_call_id": "judge"}]}
            ]
        _attach_trajectory_record(row, result)

        trajectory = result[NG_TRAJECTORY_KEY]
        assert [call["model_call_id"] for call in trajectory["model_calls"]] == ["policy", "judge"]
        assert [turn["model_calls"][0]["model_call_id"] for turn in trajectory["turns"]] == ["policy"]
        if declared_verifier:
            assert len(trajectory["invocations"]) == 1
            assert trajectory["verifier_invocations"][0]["kind"] == "verifier_invocation"
            assert trajectory["verifier_invocations"][0]["model_calls"][0]["model_call_id"] == "judge"
        turns, owned = _bind_policy_call_views(trajectory, _normalized_trajectory_calls(trajectory))
        assert _rollout_token_count_mismatch(result, turns, {"task_index": 0}) == []
        assert _rollout_token_count_mismatch(result, owned, {"task_index": 0}) == []
        perf = _build_ng_perf(result, rollout_latency_ms=None)
        assert perf["num_turns"] == 1
        assert perf["prompt_tokens"] == 10
        assert perf["completion_tokens"] == 2
        assert perf["token_observability_coverage"] == 1.0


@pytest.mark.parametrize("status", [200, 400])
def test_collector_owns_explicit_judge_attempt_without_provider_response_id(status):
    row = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
    result = {
        "ng_model_call_capture": {
            "calls": [
                {
                    "model_call_id": "judge-call",
                    "status_code": status,
                }
            ],
            "verifier_invocations": [
                {"invocation_id": "judge-invocation", "model_calls": [{"model_call_id": "judge-call"}]}
            ],
        }
    }
    trajectory = _build_trajectory_record(row, result)
    assert trajectory.turns == []
    assert trajectory.invocations == []
    invocation = trajectory.verifier_invocations[0]
    assert invocation.invocation_id == "judge-invocation"
    assert invocation.model_calls[0].model_call_id == "judge-call"
    assert invocation.model_calls[0].response_id is None
    result[NG_TRAJECTORY_KEY] = trajectory.model_dump(mode="json")
    assert _build_trajectory_record(row, result).verifier_invocations == trajectory.verifier_invocations


class TestMaskingStepMetrics:
    """Progress accounting covers persisted rollouts; dropped attempts are counted apart."""

    def test_a_healthy_run_adds_no_keys(self) -> None:
        assert _masking_step_metrics("my_agent", Counter({"reward": 2.0, "count": 4}), Counter()) == {}

    def test_masked_rollouts_report_their_share_and_the_score_without_them(self) -> None:
        # 10 persisted, 2 masked; the 8 unmasked ones scored 4.0 in total.
        metrics = _masking_step_metrics("my_agent", Counter({"reward": 4.0, "count": 8, "masked": 2}), Counter())

        assert metrics == {
            "progress/my_agent/masked_pct": 20.0,
            "progress/my_agent/reward_unmasked": 50.0,
        }

    def test_every_persisted_rollout_masked_publishes_no_score(self) -> None:
        """No unmasked rollout means no honest average to publish."""
        assert _masking_step_metrics("my_agent", Counter({"masked": 6}), Counter()) == {
            "progress/my_agent/masked_pct": 100.0
        }

    def test_failed_and_omitted_attempts_do_not_enter_the_quality_average(self) -> None:
        """A sidecar row and a kill-shaped one are counted, never averaged as a zero."""
        metrics = _masking_step_metrics(
            "my_agent",
            Counter({"reward": 4.0, "count": 4}),
            Counter({"failed": 3, "omitted": 2}),
        )

        assert metrics == {
            "progress/my_agent/reward_unmasked": 100.0,
            "progress/my_agent/failed": 3,
            "progress/my_agent/omitted": 2,
        }


class TestAnAgentThatOnlyEverFails:
    """The wiring case: a total failure must not fall out of the export.

    `_masking_step_metrics` is correct on its own Counters; what this covers is the loop
    that feeds it. An agent whose every request returns no result never lands in
    `agent_name_to_counts`, so iterating that dict would drop exactly the agent whose
    failure the series exists to surface.
    """

    def _exported_agents(self, scored: dict, dropped: dict) -> set:
        """Reproduce the export loop's selection over the two counter dicts."""
        agent_name_to_scored = defaultdict(Counter, {k: Counter(v) for k, v in scored.items()})
        agent_name_to_dropped = defaultdict(Counter, {k: Counter(v) for k, v in dropped.items()})

        step_metrics: dict = {}
        for agent_name in sorted(agent_name_to_scored.keys() | agent_name_to_dropped.keys()):
            step_metrics.update(
                _masking_step_metrics(
                    agent_name,
                    agent_name_to_scored.get(agent_name, Counter()),
                    agent_name_to_dropped.get(agent_name, Counter()),
                )
            )
        return {key.split("/")[1] for key in step_metrics}

    def test_an_agent_with_no_successful_result_still_reports_its_failures(self) -> None:
        exported = self._exported_agents(
            scored={"healthy_agent": {"reward": 3.0, "count": 4}},
            dropped={"broken_agent": {"failed": 4}},
        )

        assert "broken_agent" in exported

    def test_the_healthy_agent_is_not_lost_in_the_process(self) -> None:
        exported = self._exported_agents(
            scored={"healthy_agent": {"reward": 3.0, "count": 4, "masked": 1}},
            dropped={"broken_agent": {"failed": 4}},
        )

        assert exported == {"healthy_agent", "broken_agent"}

    def test_a_run_with_nothing_wrong_still_exports_nothing(self) -> None:
        """The series stays empty on a healthy run, as before."""
        assert self._exported_agents(scored={"healthy_agent": {"reward": 3.0, "count": 4}}, dropped={}) == set()

    def test_the_counters_are_not_grown_by_being_read(self) -> None:
        agent_name_to_scored: dict = defaultdict(Counter, {"healthy_agent": Counter({"count": 1})})
        agent_name_to_dropped: dict = defaultdict(Counter, {"broken_agent": Counter({"failed": 1})})

        for agent_name in sorted(agent_name_to_scored.keys() | agent_name_to_dropped.keys()):
            _masking_step_metrics(
                agent_name,
                agent_name_to_scored.get(agent_name, Counter()),
                agent_name_to_dropped.get(agent_name, Counter()),
            )

        assert set(agent_name_to_scored) == {"healthy_agent"}
        assert set(agent_name_to_dropped) == {"broken_agent"}


class TestEnvironmentServerRouting:
    def _row(self) -> dict:
        return {
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
            ATTEMPT_INDEX_KEY_NAME: 1,
            "task_source": "swe",
            "instance_id": "instance",
            "base_commit": "abc",
            "responses_create_params": {"input": "fix it"},
        }

    def test_default_environment_preprocesses_rows_without_legacy_routing_fields(self) -> None:
        row = {"responses_create_params": {"input": "fix it"}}
        config = RolloutCollectionConfig(
            input_jsonl_fpath="input.jsonl",
            output_jsonl_fpath="output.jsonl",
            environment_routing_mode="legacy",
            environment_server_name="environment",
            num_repeats=1,
        )

        rows = RolloutCollectionHelper._preprocess_raw_rows(
            [(0, orjson.dumps(row).decode(), row)],
            config,
        )

        assert len(rows) == 1
        assert AGENT_REF_KEY_NAME not in rows[0]
        assert rows[0][TASK_INDEX_KEY_NAME] == 0
        assert rows[0][ROLLOUT_INDEX_KEY_NAME] == 0
        assert rows[0][NG_ENVIRONMENT_SERVER_KEY] == "environment"

    async def test_taskset_route_builds_episode_request(self, monkeypatch: pytest.MonkeyPatch) -> None:
        payload = {"reward": 1.0, "agent_ref": {"name": "hermes"}}
        post = AsyncMock(return_value=FakeResponse(200, payload))
        client = install_fake_server_client(monkeypatch, post)
        client.global_config_dict = _environment_server_config()
        materialized = {
            "task_id": {
                "taskset": "swe_pro",
                "task_id": "instance",
            },
            "task_input": {
                "responses_create_params": {"input": "fix it"},
                "task_data": {"instance_id": "instance"},
            },
        }
        config = RolloutCollectionConfig(
            input_jsonl_fpath="input.jsonl",
            output_jsonl_fpath="output.jsonl",
            environment_routing_mode="taskset",
            environment_server_routes={"swe_pro": "environment"},
            num_repeats=1,
        )
        rows = RolloutCollectionHelper._preprocess_raw_rows(
            [(0, orjson.dumps(materialized).decode(), materialized)],
            config,
        )

        _, result = await next(
            RolloutCollectionHelper().run_examples(
                rows,
            )
        )

        assert result == payload
        assert post.await_args.kwargs["server_name"] == "environment"
        assert AGENT_REF_KEY_NAME not in rows[0]
        assert post.await_args.kwargs["json"] == {
            "episode_id": {"rollout_id": "0-0", "attempt": 0},
            "task": {
                "task_id": {
                    "taskset": "swe_pro",
                    "task_id": "instance",
                },
                "task_input": {
                    "responses_create_params": {"input": "fix it"},
                    "task_data": {"instance_id": "instance"},
                },
            },
        }

    @pytest.mark.parametrize(
        "reply, timed_out",
        [
            ({"failure": {"failure_reason": "Episode timed out", "terminal": False}}, True),
            ({"result": {"reward": 0.0, "agent_timed_out": True}}, True),
            ({"result": {"reward": 1.0}}, False),
        ],
        ids=["episode deadline", "timeout inside the result", "completed"],
    )
    async def test_the_timing_table_reads_an_episode_reply_as_saved_health_does(
        self, monkeypatch: pytest.MonkeyPatch, reply: dict, timed_out: bool
    ) -> None:
        from nemo_gym.rollouts.rollout_collection import RunTimingReport, _episode_record

        envelope = {
            "episode_id": {"rollout_id": "0-0", "attempt": 0},
            "task_id": {"taskset": "swe_pro", "task_id": "instance"},
        } | reply
        client = install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, envelope)))
        client.global_config_dict = _environment_server_config()
        materialized = {
            "task_id": {"taskset": "swe_pro", "task_id": "instance"},
            "task_input": {"responses_create_params": {"input": "fix it"}, "task_data": {"instance_id": "instance"}},
        }
        config = RolloutCollectionConfig(
            input_jsonl_fpath="input.jsonl",
            output_jsonl_fpath="output.jsonl",
            environment_routing_mode="taskset",
            environment_server_routes={"swe_pro": "environment"},
            num_repeats=1,
        )
        rows = RolloutCollectionHelper._preprocess_raw_rows(
            [(0, orjson.dumps(materialized).decode(), materialized)], config
        )
        report = RunTimingReport(
            total=1,
            start_within_s=1800,
            start_min_fraction=0.95,
            all_started_within_s=2700,
            long_rollout_s=9000,
            long_rollout_max_fraction=0.10,
            timed_out_max_fraction=0.05,
        )
        (future,) = RolloutCollectionHelper()._run_examples_with_metadata(rows, run_timing=report)
        completed = await future

        # The raw reply stays as the server sent it; only the table reads the saved record's projection.
        assert completed.result == envelope
        saved = _episode_record(completed.result)
        assert (
            bool(saved.get("_ng_failure_message") == "Episode timed out" or saved.get("agent_timed_out")) is timed_out
        )
        line = next(line for line in report.table().splitlines() if "hit wall-clock limit" in line)
        assert ("100.0% (1)" if timed_out else "0.0% (0)") in line

    async def test_a_legacy_reply_echoing_episode_identities_is_timed_as_sent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A row that went out without a materialized task is not projected, even if its reply looks like one."""
        from nemo_gym.rollouts.rollout_collection import RunTimingReport

        reply = {"episode_id": {"rollout_id": "0-0"}, "task_id": {"task_id": "x"}, "agent_timed_out": True}
        install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, reply)))
        report = RunTimingReport(
            total=1,
            start_within_s=1800,
            start_min_fraction=0.95,
            all_started_within_s=2700,
            long_rollout_s=9000,
            long_rollout_max_fraction=0.10,
            timed_out_max_fraction=0.05,
        )
        row = {"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "my_agent"}}
        (future,) = RolloutCollectionHelper()._run_examples_with_metadata([row], run_timing=report)
        assert (await future).result == reply
        line = next(line for line in report.table().splitlines() if "hit wall-clock limit" in line)
        assert "100.0% (1)" in line

    def test_taskset_route_requires_a_configured_environment_server(self) -> None:
        row = {
            "task_id": {"taskset": "swe_pro", "task_id": "instance"},
            "task_input": {"responses_create_params": {"input": "fix it"}, "task_data": {}},
        }
        config = RolloutCollectionConfig(
            input_jsonl_fpath="input.jsonl",
            output_jsonl_fpath="output.jsonl",
            environment_routing_mode="taskset",
            environment_server_routes={"other": "environment"},
            num_repeats=1,
        )

        with pytest.raises(ValueError, match="No environment server route.*swe_pro"):
            RolloutCollectionHelper._preprocess_raw_rows(
                [(0, orjson.dumps(row).decode(), row)],
                config,
            )

    def test_malformed_materialized_input_still_routes_by_taskset(self) -> None:
        row = {
            "task_id": {"taskset": "swe_pro", "task_id": "instance"},
            "task_input": None,
        }
        config = RolloutCollectionConfig(
            input_jsonl_fpath="input.jsonl",
            output_jsonl_fpath="output.jsonl",
            environment_routing_mode="taskset",
            environment_server_routes={"swe_pro": "environment"},
            num_repeats=1,
        )

        assert nemo_gym.rollouts.rollout_collection._environment_server_for_config_row(row, config) == "environment"

    async def test_routes_legacy_row_to_selected_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        payload = {
            "reward": 1.0,
            "model_patch": "patch",
            "ng_agent_observations": {"source": "hermes", "records": [], "gaps": []},
        }
        post = AsyncMock(return_value=FakeResponse(200, payload))
        client = install_fake_server_client(monkeypatch, post)
        client.global_config_dict = _environment_server_config()
        row = self._row()

        returned_row, result = await next(
            RolloutCollectionHelper().run_examples(
                [row],
                environment_server_name="environment",
            )
        )

        assert returned_row is row
        assert result["reward"] == 1.0
        assert result["model_patch"] == "patch"
        assert result["ng_agent_observations"]["source"] == "hermes"
        assert post.await_args.kwargs["server_name"] == "environment"
        assert post.await_args.kwargs["url_path"] == "/run"
        assert post.await_args.kwargs["json"] is row
        assert row[AGENT_REF_KEY_NAME] == {"name": "hermes"}

    async def test_environment_route_rejects_mismatched_resources_server(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        post = AsyncMock()
        client = install_fake_server_client(monkeypatch, post)
        client.global_config_dict = _environment_server_config()
        row = self._row() | {"task_source": "other"}

        with pytest.raises(ValueError, match="does not match.*resources server"):
            next(
                RolloutCollectionHelper().run_examples(
                    [row],
                    environment_server_name="environment",
                )
            )
        post.assert_not_awaited()

    async def test_environment_route_rejects_mismatched_agent_ref(self, monkeypatch: pytest.MonkeyPatch) -> None:
        post = AsyncMock()
        client = install_fake_server_client(monkeypatch, post)
        client.global_config_dict = _environment_server_config()
        row = self._row() | {AGENT_REF_KEY_NAME: {"name": "other"}}

        with pytest.raises(ValueError, match="is not an agent of environment server"):
            next(
                RolloutCollectionHelper().run_examples(
                    [row],
                    environment_server_name="environment",
                )
            )
        post.assert_not_awaited()

    async def test_accepts_projected_http_200_failure_for_the_sidecar(self, monkeypatch: pytest.MonkeyPatch) -> None:
        payload = {
            NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS,
            NG_TERMINAL_KEY: False,
            "_ng_failure_message": "agent unavailable",
            "_ng_failure_stage": "agent",
            "_ng_failure_partial_response": {"id": "partial"},
        }
        post = AsyncMock(return_value=FakeResponse(200, payload))
        client = install_fake_server_client(monkeypatch, post)
        client.global_config_dict = _environment_server_config()

        _, result = await next(
            RolloutCollectionHelper().run_examples(
                [self._row()],
                environment_server_name="environment",
            )
        )

        assert result[NG_FAILURE_CLASS_KEY] == ENVIRONMENT_SERVER_FAILURE_CLASS
        assert result[NG_TERMINAL_KEY] is False
        assert result["_ng_failure_terminal"] is False
        assert result["_ng_failure_stage"] == "agent"
        assert result["_ng_failure_partial_response"]["id"] == "partial"

    @staticmethod
    def _mixed_batch_config() -> DictConfig:
        """The materialized SWE Pro pairing plus a second, compatibility-routed pairing on the same server."""
        config = _environment_server_config()
        config["hermes_legacy"] = {
            "responses_api_agents": {
                "hermes_agent": {
                    "resources_server": {"type": "resources_servers", "name": "swe"},
                }
            }
        }
        config["legacy_environment"] = {
            "environment_servers": {
                "legacy_agent": {
                    "agent_server": {"type": "responses_api_agents", "name": "hermes_legacy"},
                }
            }
        }
        return config

    @staticmethod
    def _materialized_row() -> dict:
        return {
            "task_id": {"taskset": "swe_pro", "task_id": "instance"},
            "task_input": {
                "responses_create_params": {"input": "fix it"},
                "task_data": {"instance_id": "instance"},
            },
        }

    async def test_one_batch_mixes_materialized_and_compatibility_routed_rows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A materialized taskset and a legacy flat row travel in one batch, each to its own environment server."""
        post = AsyncMock(return_value=FakeResponse(200, {"response": {}, "reward": 1.0}))
        client = install_fake_server_client(monkeypatch, post)
        client.global_config_dict = self._mixed_batch_config()
        materialized = self._materialized_row()
        flat = self._row() | {AGENT_REF_KEY_NAME: {"name": "hermes_legacy"}}
        del flat[ATTEMPT_INDEX_KEY_NAME]
        config = RolloutCollectionConfig(
            input_jsonl_fpath="input.jsonl",
            output_jsonl_fpath="output.jsonl",
            environment_server_routes={"swe_pro": "environment"},
            num_repeats=1,
        )
        assert config.environment_routing_mode == "agent"

        rows = RolloutCollectionHelper._preprocess_raw_rows(
            [(0, orjson.dumps(materialized).decode(), materialized), (1, orjson.dumps(flat).decode(), flat)],
            config,
        )

        # Identity is decided once, at preprocessing, and stamped only on the materialized row.
        materialized_row = next(row for row in rows if "task_input" in row)
        flat_row = next(row for row in rows if "task_input" not in row)
        assert materialized_row[NG_ENVIRONMENT_SERVER_KEY] == "environment"
        assert NG_ENVIRONMENT_SERVER_KEY not in flat_row

        futures = list(RolloutCollectionHelper().run_examples(rows))
        dispatched = [await future for future in futures]

        assert len(dispatched) == 2
        calls = {call.kwargs["server_name"]: call.kwargs["json"] for call in post.await_args_list}
        assert set(calls) == {"environment", "legacy_environment"}
        # The materialized row goes to its taskset's route as an episode request.
        assert calls["environment"]["task"]["task_id"]["taskset"] == "swe_pro"
        assert calls["environment"]["episode_id"] == {"rollout_id": "0-0", "attempt": 0}
        # The flat row goes to the environment server fronting its agent, as today's flat body.
        assert calls["legacy_environment"] is flat_row
        assert calls["legacy_environment"][AGENT_REF_KEY_NAME] == {"name": "hermes_legacy"}

    def test_materialized_row_requires_a_route_in_agent_mode(self) -> None:
        materialized = self._materialized_row()
        config = RolloutCollectionConfig(
            input_jsonl_fpath="input.jsonl",
            output_jsonl_fpath="output.jsonl",
            num_repeats=1,
        )

        with pytest.raises(ValueError, match="No environment server route is configured for taskset 'swe_pro'"):
            RolloutCollectionHelper._preprocess_raw_rows(
                [(0, orjson.dumps(materialized).decode(), materialized)],
                config,
            )

    async def test_legacy_mode_routes_flat_rows_to_one_server_and_materialized_rows_by_taskset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Legacy mode: every flat row to the named server, materialized rows still by taskset, through dispatch."""
        post = AsyncMock(return_value=FakeResponse(200, {"response": {}, "reward": 1.0}))
        client = install_fake_server_client(monkeypatch, post)
        client.global_config_dict = self._mixed_batch_config()
        materialized = self._materialized_row()
        flat = self._row()
        del flat[ATTEMPT_INDEX_KEY_NAME]
        config = RolloutCollectionConfig(
            input_jsonl_fpath="input.jsonl",
            output_jsonl_fpath="output.jsonl",
            environment_routing_mode="legacy",
            environment_server_name="legacy_environment",
            environment_server_routes={"swe_pro": "environment"},
            num_repeats=1,
        )

        rows = RolloutCollectionHelper._preprocess_raw_rows(
            [(0, orjson.dumps(materialized).decode(), materialized), (1, orjson.dumps(flat).decode(), flat)],
            config,
        )

        materialized_row = next(row for row in rows if "task_input" in row)
        flat_row = next(row for row in rows if "task_input" not in row)
        assert materialized_row[NG_ENVIRONMENT_SERVER_KEY] == "environment"
        assert flat_row[NG_ENVIRONMENT_SERVER_KEY] == "legacy_environment"

        # Dispatch validates the flat row against a legacy_agent server that binds no resources server,
        # stamps the agent that server fronts, and sends today's flat body; the materialized row is unaffected.
        for future in list(RolloutCollectionHelper().run_examples(rows)):
            await future

        calls = {call.kwargs["server_name"]: call.kwargs["json"] for call in post.await_args_list}
        assert set(calls) == {"environment", "legacy_environment"}
        assert calls["environment"]["task"]["task_id"]["taskset"] == "swe_pro"
        assert calls["legacy_environment"] is flat_row
        assert flat_row[AGENT_REF_KEY_NAME] == {"name": "hermes_legacy"}

    @pytest.mark.parametrize(
        "seed_policy",
        [False, {"_default": False}, {"swe_pro": False}, {"swe_pro": False, "_default": True}],
    )
    def test_materialized_row_accepts_disabled_seed_policy(self, seed_policy: bool | dict[str, bool]) -> None:
        """Materialized repeats preserve task input when their effective seed setting is disabled."""
        materialized = self._materialized_row()
        original = deepcopy(materialized)
        config = RolloutCollectionConfig(
            input_jsonl_fpath="input.jsonl",
            output_jsonl_fpath="output.jsonl",
            environment_server_routes={"swe_pro": "environment"},
            num_repeats=2,
            num_repeats_add_seed=seed_policy,
        )

        rows = RolloutCollectionHelper._preprocess_raw_rows(
            [(0, orjson.dumps(materialized).decode(), materialized)], config
        )

        assert len(rows) == 2
        assert [row[ROLLOUT_INDEX_KEY_NAME] for row in rows] == [0, 1]
        for row in rows:
            assert row["task_id"] == original["task_id"]
            assert row["task_input"] == original["task_input"]
            assert row[NG_ENVIRONMENT_SERVER_KEY] == "environment"
            assert "responses_create_params" not in row
            assert AGENT_REF_KEY_NAME not in row

    @pytest.mark.parametrize(
        "seed_policy",
        [{"hermes_legacy": True, "_default": False}, {"hermes_legacy": True, "swe_pro": False}],
    )
    def test_mixed_rows_seed_only_the_legacy_agent(self, seed_policy: dict[str, bool]) -> None:
        """One policy can seed legacy repeats without rejecting unseeded materialized repeats."""
        materialized = self._materialized_row()
        original_task_input = deepcopy(materialized["task_input"])
        flat = {
            AGENT_REF_KEY_NAME: {"name": "hermes_legacy"},
            "responses_create_params": {"input": "fix it"},
        }
        config = RolloutCollectionConfig(
            input_jsonl_fpath="input.jsonl",
            output_jsonl_fpath="output.jsonl",
            environment_server_routes={"swe_pro": "environment"},
            num_repeats=2,
            num_repeats_add_seed=seed_policy,
        )

        rows = RolloutCollectionHelper._preprocess_raw_rows(
            [(0, orjson.dumps(materialized).decode(), materialized), (1, orjson.dumps(flat).decode(), flat)],
            config,
        )

        materialized_rows = [row for row in rows if "task_input" in row]
        legacy_rows = [row for row in rows if "task_input" not in row]
        assert len(materialized_rows) == len(legacy_rows) == 2
        for row in materialized_rows:
            assert row["task_input"] == original_task_input
            assert "responses_create_params" not in row
            assert row[NG_ENVIRONMENT_SERVER_KEY] == "environment"
        assert [row[ROLLOUT_INDEX_KEY_NAME] for row in materialized_rows] == [0, 1]
        assert [row[ROLLOUT_INDEX_KEY_NAME] for row in legacy_rows] == [0, 1]
        assert [
            json.loads(row["responses_create_params"]["metadata"]["extra_body"])["seed"] for row in legacy_rows
        ] == [0, 1]
        assert all(row[AGENT_REF_KEY_NAME] == {"name": "hermes_legacy"} for row in legacy_rows)
        assert "metadata" not in flat["responses_create_params"]

    @pytest.mark.parametrize("seed_policy", [True, {"_default": True}, {"swe_pro": True, "_default": False}])
    def test_materialized_row_rejects_num_repeats_add_seed(self, seed_policy: bool | dict[str, bool]) -> None:
        """The seed lives in the top-level prompt, which a materialized row keeps under task_input."""
        materialized = self._materialized_row()
        config = RolloutCollectionConfig(
            input_jsonl_fpath="input.jsonl",
            output_jsonl_fpath="output.jsonl",
            environment_server_routes={"swe_pro": "environment"},
            num_repeats=2,
            num_repeats_add_seed=seed_policy,
        )

        with pytest.raises(ValueError, match="num_repeats_add_seed is not supported for materialized task rows"):
            RolloutCollectionHelper._preprocess_raw_rows(
                [(0, orjson.dumps(materialized).decode(), materialized)],
                config,
            )

    def test_taskset_mode_stays_materialized_only(self) -> None:
        flat = self._row()
        config = RolloutCollectionConfig(
            input_jsonl_fpath="input.jsonl",
            output_jsonl_fpath="output.jsonl",
            environment_routing_mode="taskset",
            environment_server_routes={"swe_pro": "environment"},
            num_repeats=1,
        )

        with pytest.raises(ValueError, match="environment_routing_mode=agent to mix"):
            RolloutCollectionHelper._preprocess_raw_rows([(0, orjson.dumps(flat).decode(), flat)], config)

    # -- Identity through episode failures, retries and aggregation -------------------------------

    @staticmethod
    def _episode_identity(task: str) -> dict:
        return {
            "episode_id": {"rollout_id": f"0-{task}", "attempt": 0},
            "task_id": {"taskset": "swe_pro", "task_id": task},
        }

    def test_episode_failure_reply_becomes_a_sidecar_row(self) -> None:
        reply = self._episode_identity("a") | {
            "result": None,
            "failure": {
                "failure_reason": "agent unavailable",
                "terminal": False,
                "stage": "agent",
                "partial_response": {"id": "partial"},
                "agent_observations": {"source": "stirrup", "records": []},
                "trajectory": {"task_id": "a", "rollout_id": "0-a", "turns": []},
            },
        }
        assert nemo_gym.rollouts.rollout_collection._is_episode_response(reply)

        record = nemo_gym.rollouts.rollout_collection._episode_record(reply)

        assert record[NG_FAILURE_CLASS_KEY] == ENVIRONMENT_SERVER_FAILURE_CLASS
        assert record[NG_TERMINAL_KEY] is False
        assert record["_ng_failure_message"] == "agent unavailable"
        assert record["_ng_failure_stage"] == "agent"
        assert record["_ng_failure_partial_response"] == {"id": "partial"}
        assert record["ng_agent_observations"] == {"source": "stirrup", "records": []}
        # The harness's own turns before the failure land in the producer's slot, as they do on a result.
        assert record["ng_trajectory"] == {"task_id": "a", "rollout_id": "0-a", "turns": []}
        assert record[nemo_gym.rollouts.rollout_collection.NG_TASK_ID_KEY]["task_id"] == "a"
        assert "reward" not in record

        terminal = nemo_gym.rollouts.rollout_collection._episode_record(
            self._episode_identity("a") | {"failure": {"failure_reason": "bad task", "terminal": True}}
        )
        assert terminal[NG_TERMINAL_KEY] is True

    def test_episode_result_is_stored_as_returned_with_only_collector_keys_added(self) -> None:
        """The collector stores any Environment Server result without knowing its fields."""
        observations = {"source": "hermes", "records": [], "gaps": []}
        result = {
            "reward": 1.0,
            "response": {"usage": {"tokens": 3}},
            "mask_sample": False,
            # A verify response may echo dataset columns, including a string task_id.
            "task_id": "dataset-task-7",
            "ng_agent_observations": observations,
        }
        reply = self._episode_identity("a") | {"failure": None, "result": result}

        record = nemo_gym.rollouts.rollout_collection._episode_record(reply)

        assert record == result | {
            nemo_gym.rollouts.rollout_collection.NG_TASK_ID_KEY: {"taskset": "swe_pro", "task_id": "a"}
        }
        # The envelope is not stored twice: no nested result, no episode_id, no second reward.
        assert "result" not in record and "episode_id" not in record and "failure" not in record

    def test_episode_result_is_scored_only_through_its_top_level_reward(self) -> None:
        """Any Environment Server type is scored through top-level reward and reward_components."""
        scored = nemo_gym.rollouts.rollout_collection._episode_record(
            self._episode_identity("a") | {"result": {"reward": 0.5, "reward_components": {"quality": 0.5}}}
        )
        nested = nemo_gym.rollouts.rollout_collection._episode_record(
            self._episode_identity("b") | {"result": {"verification": {"reward": 1.0}}}
        )

        assert (scored["reward"], scored["reward_components"]) == (0.5, {"quality": 0.5})
        # A reward inside another field is stored as data and leaves the record unscored.
        assert "reward" not in nested
        assert nested["verification"] == {"reward": 1.0}

    def test_episode_result_may_not_use_collector_keys(self) -> None:
        reply = self._episode_identity("a") | {"result": {"reward": 1.0, "ng_perf": {}}}

        with pytest.raises(ValueError, match=r"reserved for rollout collection: \['ng_perf'\]"):
            nemo_gym.rollouts.rollout_collection._episode_record(reply)

    async def test_task_data_provenance_copies_only_the_digest_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A dataset's task_data may not steer the collector: only the two digests reach the record.

        task_data is dataset-controlled (a hub dataset is untrusted) and the collector reads ``_ng_*``
        keys a success record does not carry, so copying every ``_ng_*`` key would let a row send a
        reward=1.0 result to the failures file (``_ng_failure_class``), write it nowhere
        (``_ng_no_persist``) or relabel its type (``_ng_result_type``).
        """
        from nemo_gym.data.tasks.harbor.digest import DATASET_DIGEST_KEY, DIGEST_KEY

        assert PROVENANCE_KEYS == (DIGEST_KEY, DATASET_DIGEST_KEY)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_global_config_dict", lambda: {})
        task_data = {
            NG_DIGEST_KEY: "a" * 64,
            NG_DATASET_DIGEST_KEY: "b" * 64,
            NG_NO_PERSIST_KEY: True,
            NG_FAILURE_CLASS_KEY: "x",
            NG_RESULT_TYPE_KEY: "spoof",
            "_ng_other": "ignored",
        }
        row = {
            "task_id": {"taskset": "swe_pro", "task_id": "a"},
            "task_input": {"responses_create_params": {"input": [{"role": "user", "content": "go"}]}},
        }
        row["task_input"]["task_data"] = task_data
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(orjson.dumps(row) + b"\n")
        output_fpath = tmp_path / "rollouts.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            environment_routing_mode="taskset",
            environment_server_routes={"swe_pro": "environment"},
            disable_aggregation=True,
            disable_health_check=True,
        )
        mock_client = MagicMock()
        mock_client.global_config_dict = _environment_server_config()

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return mock_client

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                futures = []
                for example in examples:
                    reply = {
                        # The identity the collector dispatched; a reply for any other episode is stale.
                        "episode_id": nemo_gym.rollouts.rollout_collection._episode_request_body(example)[
                            "episode_id"
                        ],
                        "task_id": example["task_id"],
                        "result": {"reward": 1.0},
                    }
                    future = Future()
                    # No environment_server_type: the conditional stamp does not fire, so a copied
                    # `_ng_result_type` would survive on the record.
                    future.set_result(
                        _CompletedRollout(
                            row=example, result=reply, rollout_latency_ms=None, environment_server="environment"
                        )
                    )
                    futures.append(future)
                return futures

        await Helper().run_from_config(config)

        [record] = [orjson.loads(line) for line in output_fpath.read_bytes().splitlines()]
        assert record["reward"] == 1.0
        assert (record[NG_DIGEST_KEY], record[NG_DATASET_DIGEST_KEY]) == ("a" * 64, "b" * 64)
        assert not {NG_NO_PERSIST_KEY, NG_FAILURE_CLASS_KEY, NG_RESULT_TYPE_KEY, "_ng_other"} & record.keys()
        failures_fpath = _failures_path_for(output_fpath)
        assert not failures_fpath.exists() or failures_fpath.read_bytes() == b""
        # The materialized row keeps its task_data as written; only the record is filtered.
        [materialized] = [orjson.loads(line) for line in config.materialized_jsonl_fpath.read_bytes().splitlines()]
        assert materialized["task_input"]["task_data"] == task_data

    def test_episode_result_from_a_failed_judge_keeps_its_failure_class(self) -> None:
        """judge_failsafe's verify result stays a result and keeps the class that routes it to the failures file."""
        result = {
            "reward": 0.0,
            "mask_sample": True,
            "failure_kind": "judge_failed",
            NG_FAILURE_CLASS_KEY: "judge_failed",
            NG_FAILURE_JUDGE_ERROR_KEY: "judge timed out",
        }

        record = nemo_gym.rollouts.rollout_collection._episode_record(self._episode_identity("a") | {"result": result})

        assert record[NG_FAILURE_CLASS_KEY] == "judge_failed"
        assert record[NG_FAILURE_JUDGE_ERROR_KEY] == "judge timed out"
        assert record["mask_sample"] is True

    @pytest.mark.parametrize("omitted", [False, True], ids=["whole report", "events omitted"])
    def test_episode_result_from_a_typed_judge_failure_keeps_its_markers_and_report(self, omitted: bool) -> None:
        """judge_failsafe's failure report is kept on the record as it came; the result stays a judge failure."""
        result = typed_judge_failure_result() | ({"_ng_failure_events_omitted": True} if omitted else {})

        record = nemo_gym.rollouts.rollout_collection._episode_record(self._episode_identity("a") | {"result": result})

        assert record == result | {
            nemo_gym.rollouts.rollout_collection.NG_TASK_ID_KEY: {"taskset": "swe_pro", "task_id": "a"}
        }

    def test_judge_markers_and_report_need_a_judge_failure(self) -> None:
        not_a_judge_kind = typed_judge_failure_result() | {"failure_kind": "provider_unavailable"}
        with pytest.raises(
            ValueError,
            match=(
                r"reserved for rollout collection: \['_ng_failure_class', '_ng_failure_events', '_ng_failure_id', "
                r"'_ng_failure_judge_error'\]"
            ),
        ):
            nemo_gym.rollouts.rollout_collection._episode_record(
                self._episode_identity("a") | {"result": not_a_judge_kind}
            )

        scored = {"reward": 1.0, **_JUDGE_429_REPORT}
        with pytest.raises(
            ValueError, match=r"reserved for rollout collection: \['_ng_failure_events', '_ng_failure_id'\]"
        ):
            nemo_gym.rollouts.rollout_collection._episode_record(self._episode_identity("a") | {"result": scored})

        # Other collector-owned keys stay forbidden on a judge failure.
        rerouted = typed_judge_failure_result() | {"_ng_failure_terminal": True}
        with pytest.raises(ValueError, match=r"reserved for rollout collection: \['_ng_failure_terminal'\]"):
            nemo_gym.rollouts.rollout_collection._episode_record(self._episode_identity("a") | {"result": rerouted})

    def test_episode_failure_with_a_kind_keeps_its_legacy_class(self) -> None:
        """The kind is the class; environment_server_failed stays as the legacy class selectors already match."""
        failure = {"failure_reason": "Seed failed", "terminal": False, "failure_kind": "provider_unavailable"}

        record = nemo_gym.rollouts.rollout_collection._episode_record(
            self._episode_identity("a") | {"failure": failure}
        )

        assert record[NG_FAILURE_CLASS_KEY] == "provider_unavailable"
        assert record["_ng_failure_legacy_class"] == ENVIRONMENT_SERVER_FAILURE_CLASS
        # Without a kind the class is environment_server_failed already, so there is no legacy class.
        unclassified = nemo_gym.rollouts.rollout_collection._episode_record(
            self._episode_identity("a") | {"failure": {"failure_reason": "Seed failed", "terminal": False}}
        )
        assert unclassified[NG_FAILURE_CLASS_KEY] == ENVIRONMENT_SERVER_FAILURE_CLASS
        assert "_ng_failure_legacy_class" not in unclassified

    def test_episode_result_may_not_pair_a_failure_class_with_another_value(self) -> None:
        reply = self._episode_identity("a") | {"result": {"reward": 0.0, NG_FAILURE_CLASS_KEY: "agent_run_error"}}
        with pytest.raises(ValueError, match=rf"reserved for rollout collection: \['{NG_FAILURE_CLASS_KEY}'\]"):
            nemo_gym.rollouts.rollout_collection._episode_record(reply)

    def test_failed_judge_result_may_not_use_other_collector_keys(self) -> None:
        result = {
            "reward": 0.0,
            "failure_kind": "judge_failed",
            NG_FAILURE_CLASS_KEY: "judge_failed",
            "ng_perf": {},
        }
        with pytest.raises(ValueError, match=r"reserved for rollout collection: \['ng_perf'\]"):
            nemo_gym.rollouts.rollout_collection._episode_record(self._episode_identity("a") | {"result": result})

    def test_episode_result_keeps_the_harness_trajectory_for_the_collector(self) -> None:
        """``ng_trajectory`` is the producer slot: an Environment Server forwards the harness's own turns there."""
        trajectory = {"task_id": "a", "rollout_id": "0-a", "turns": []}
        reply = self._episode_identity("a") | {"result": {"reward": 1.0, NG_TRAJECTORY_KEY: trajectory}}

        record = nemo_gym.rollouts.rollout_collection._episode_record(reply)

        assert record[NG_TRAJECTORY_KEY] == trajectory and record["reward"] == 1.0

    def test_episode_detection_needs_object_identities_and_an_object_failure(self) -> None:
        """An agent reply echoing identity fields as strings is not an episode reply; a bad failure is an error."""
        is_episode = nemo_gym.rollouts.rollout_collection._is_episode_response
        assert is_episode(self._episode_identity("a") | {"failure": {"failure_reason": "x", "terminal": True}})
        assert not is_episode({"episode_id": "0-a", "task_id": "a", "reward": 1.0, "failure": {"reason": "echoed"}})
        assert not is_episode(self._episode_identity("a") | {"reward": 1.0})

        with pytest.raises(ValueError, match="non-object failure: 'timeout'"):
            nemo_gym.rollouts.rollout_collection._episode_record(
                self._episode_identity("a") | {"result": None, "failure": "timeout"}
            )

    async def test_legacy_reply_echoing_identity_fields_is_not_projected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Projection is decided by the request the collector sent, not by sniffing the reply."""
        echoed = {"episode_id": {"rollout_id": "0-0", "attempt": 0}, "task_id": {"taskset": "t", "task_id": "x"}}
        post = AsyncMock(return_value=FakeResponse(200, echoed | {"reward": 1.0, "failure": {"reason": "echoed"}}))
        client = install_fake_server_client(monkeypatch, post)
        client.global_config_dict = self._mixed_batch_config()
        flat = self._row() | {AGENT_REF_KEY_NAME: {"name": "hermes_legacy"}}
        del flat[ATTEMPT_INDEX_KEY_NAME]
        flat[TASK_INDEX_KEY_NAME] = 0
        flat[ROLLOUT_INDEX_KEY_NAME] = 0

        _, result = await next(RolloutCollectionHelper().run_examples([flat]))

        assert result["reward"] == 1.0
        assert NG_FAILURE_CLASS_KEY not in result
        assert nemo_gym.rollouts.rollout_collection._materialized_taskset(flat) is None

    @pytest.mark.parametrize("mode", ["collection", "collection_in_memory", "recorded_shard"])
    async def test_taskset_status_joins_aggregate_route_without_renaming_agent_metrics(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        """Episode completion and its candidate-labelled aggregate must agree in live and offline status."""
        aggregate_requests = []

        async def post(server_name, url_path, json, **kwargs):
            assert server_name == "environment"
            if url_path == "/aggregate_metrics":
                aggregate_requests.append(json)
                return FakeResponse(200, compute_aggregate_metrics(json.verify_responses).model_dump())
            assert url_path == "/run"
            task_id = json["task"]["task_id"]
            return FakeResponse(
                200,
                {
                    "episode_id": json["episode_id"],
                    "task_id": task_id,
                    "result": {"reward": float(task_id["task_id"] == "second")},
                },
            )

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = _environment_server_config()
        inputs = [
            {"task_id": {"taskset": "swe_pro", "task_id": name}, "task_input": {"task_data": {"id": name}}}
            for name in ("first", "second")
        ]
        source = tmp_path / "input.jsonl"
        source.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in inputs))
        output = tmp_path / ("rollouts-shard.jsonl" if mode == "recorded_shard" else "rollouts.jsonl")
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(source),
            output_jsonl_fpath=str(output),
            environment_server_routes={"swe_pro": "environment"},
            upload_rollouts=False,
            disable_health_check=True,
            require_complete=True,
            retain_results_in_memory=mode == "collection_in_memory",
        )
        helper = RolloutCollectionHelper()
        if mode == "recorded_shard":
            rows = helper._preprocess_rows_from_config(config)
            for future in helper.run_examples(rows, record_output_dir=tmp_path, record_shard="shard"):
                await future
            original_artifacts = {
                path: path.read_bytes()
                for path in (
                    output,
                    materialized_path_for(output),
                    failures_path_for(output),
                    nemo_gym.rollouts.rollout_collection.manifest_path_for(output),
                )
            }
            await RolloutAggregationHelper().run_from_config(
                RolloutAggregationConfig(
                    input_glob=str(output),
                    output_jsonl_fpath=str(output),
                    merge_shards=False,
                    disable_health_check=True,
                )
            )
            assert {path: path.read_bytes() for path in original_artifacts} == original_artifacts
        else:
            await helper.run_from_config(config)

        [entry] = orjson.loads(output.with_name(output.stem + "_aggregate_metrics.json").read_bytes())
        assert entry[AGENT_REF_KEY_NAME] == {"name": "hermes"}
        assert entry[NG_ENVIRONMENT_SERVER_KEY] == "environment"
        assert entry["key_metrics"]["mean/reward"] == 0.5
        status = orjson.loads(output.with_name(output.stem + "_batch_status.json").read_bytes())
        assert set(status["members"]) == {"environment"}
        member = status["members"]["environment"]
        assert member["expected_rollout_count"] == member["completed_rollout_count"] == 2
        assert member["remaining_rollout_count"] == 0
        assert member["aggregation_status"] == "complete"
        assert len(aggregate_requests) == 1
        for path in (output, materialized_path_for(output)):
            rows = [orjson.loads(line) for line in path.read_bytes().splitlines()]
            assert len(rows) == 2
            assert all(AGENT_REF_KEY_NAME not in row for row in rows)
            assert all(row[NG_ENVIRONMENT_SERVER_KEY] == "environment" for row in rows)

    @pytest.mark.parametrize("trailing_input_fragment", [False, True])
    async def test_recorded_environment_rows_keep_dispatched_status_identity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trailing_input_fragment: bool
    ) -> None:
        async def post(server_name, url_path, json, **kwargs):
            assert server_name == "environment"
            if url_path == "/aggregate_metrics":
                return FakeResponse(200, compute_aggregate_metrics(json.verify_responses).model_dump())
            assert url_path == "/run"
            return FakeResponse(200, {"response": {}, "reward": 1.0})

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = _environment_server_config()
        rows = [
            {
                NG_ENVIRONMENT_SERVER_KEY: "environment",
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "responses_create_params": {"input": []},
            }
        ]
        original = deepcopy(rows)
        for future in RolloutCollectionHelper().run_examples(rows, record_output_dir=tmp_path, record_shard="flat"):
            await future
        assert rows == original
        output = tmp_path / "rollouts-flat.jsonl"
        status_path = output.with_name(output.stem + "_batch_status.json")
        live = orjson.loads(status_path.read_bytes())
        assert live["tracking"] == "enabled"
        assert set(live["members"]) == {"hermes"}
        member = live["members"]["hermes"]
        assert member["expected_rollout_count"] == member["completed_rollout_count"] == 1
        assert member["remaining_rollout_count"] == 0
        materialized = materialized_path_for(output)
        [saved_row] = [orjson.loads(line) for line in materialized.read_bytes().splitlines()]
        assert saved_row[AGENT_REF_KEY_NAME] == {"name": "hermes"}
        if trailing_input_fragment:
            with materialized.open("ab") as f:
                f.write(b'{"incomplete":')
        before = {path: path.read_bytes() for path in (output, materialized)}

        await RolloutAggregationHelper().run_from_config(
            RolloutAggregationConfig(
                input_glob=str(output),
                output_jsonl_fpath=str(output),
                merge_shards=False,
                disable_health_check=True,
            )
        )

        offline = orjson.loads(status_path.read_bytes())
        assert offline["tracking"] == "enabled"
        assert set(offline["members"]) == {"hermes"}
        assert offline["members"]["hermes"] == {**member, "aggregation_status": "complete"}
        [entry] = orjson.loads(output.with_name(output.stem + "_aggregate_metrics.json").read_bytes())
        assert entry[AGENT_REF_KEY_NAME] == {"name": "hermes"}
        assert entry[NG_ENVIRONMENT_SERVER_KEY] == "environment"
        assert entry["key_metrics"]["mean/reward"] == 1.0
        assert {path: path.read_bytes() for path in before} == before

    async def test_call_aggregate_metrics_groups_by_environment_server(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Materialized rows aggregate on the server stamped at dispatch; legacy rows keep their agent's server."""
        agg = AggregateMetrics(agent_metrics={"mean/reward": 1.0}, key_metrics={"mean/reward": 1.0})
        posts: dict[str, list[dict]] = {}

        async def post(server_name: str, url_path: str, json, **kwargs):
            assert url_path == "/aggregate_metrics"
            posts[server_name] = [dict(r) for r in json.verify_responses]
            return FakeResponse(200, agg.model_dump())

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = self._mixed_batch_config()

        episode_result = {
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
            NG_ENVIRONMENT_SERVER_KEY: "environment",
            nemo_gym.rollouts.rollout_collection.NG_TASK_ID_KEY: {"taskset": "swe_pro", "task_id": "a"},
            "reward": 1.0,
            "response": {"usage": {"tokens": 3}},
        }
        legacy_result = {
            TASK_INDEX_KEY_NAME: 1,
            ROLLOUT_INDEX_KEY_NAME: 0,
            AGENT_REF_KEY_NAME: {"name": "hermes_legacy"},
            "reward": 0.0,
        }
        rows = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, NG_ENVIRONMENT_SERVER_KEY: "environment"},
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, AGENT_REF_KEY_NAME: {"name": "hermes_legacy"}},
        ]

        metrics_fpath = await RolloutCollectionHelper()._call_aggregate_metrics(
            [episode_result, legacy_result], rows, tmp_path / "output.jsonl"
        )

        assert set(posts) == {"environment", "legacy_environment"}
        # An episode record is sent as stored; it already has the verify-response shape.
        assert posts["environment"] == [episode_result]
        assert posts["legacy_environment"][0][TASK_INDEX_KEY_NAME] == 1
        written = {entry[NG_ENVIRONMENT_SERVER_KEY]: entry for entry in json.loads(metrics_fpath.read_text())}
        assert set(written) == {"environment", "legacy_environment"}
        # The materialized group is labelled by the agent its environment server binds.
        assert written["environment"][AGENT_REF_KEY_NAME] == {"name": "hermes"}
        assert written["legacy_environment"][AGENT_REF_KEY_NAME] == {"name": "hermes_legacy"}

    async def test_call_aggregate_metrics_labels_two_servers_of_one_agent_distinctly(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A single_agent_turn server and its legacy_agent twin bind the same agent; `gym eval compare` needs distinct labels."""
        agg = AggregateMetrics(agent_metrics={"mean/reward": 1.0}, key_metrics={"mean/reward": 1.0})
        client = install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, agg.model_dump())))
        config = _environment_server_config()
        config["hermes_environment_server"] = {
            "environment_servers": {
                "legacy_agent": {"agent_server": {"type": "responses_api_agents", "name": "hermes"}}
            }
        }
        client.global_config_dict = config
        rows = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, NG_ENVIRONMENT_SERVER_KEY: "environment"},
            {
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                AGENT_REF_KEY_NAME: {"name": "hermes"},
                NG_ENVIRONMENT_SERVER_KEY: "hermes_environment_server",
            },
        ]
        results = [dict(row, reward=1.0) for row in rows]

        metrics_fpath = await RolloutCollectionHelper()._call_aggregate_metrics(
            results, rows, tmp_path / "output.jsonl"
        )

        written = {entry[NG_ENVIRONMENT_SERVER_KEY]: entry for entry in json.loads(metrics_fpath.read_text())}
        # Both servers front hermes, so each is labelled by its own name, whatever order rows arrive in.
        assert written["environment"][AGENT_REF_KEY_NAME] == {"name": "environment"}
        assert written["hermes_environment_server"][AGENT_REF_KEY_NAME] == {"name": "hermes_environment_server"}

    async def test_call_aggregate_metrics_names_a_stamped_server_missing_from_the_config(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        client = install_fake_server_client(monkeypatch, AsyncMock())
        client.global_config_dict = _environment_server_config()
        rows = [{TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, NG_ENVIRONMENT_SERVER_KEY: "renamed_environment"}]

        with pytest.raises(
            ValueError, match="'renamed_environment', which is not in the running config .*'environment'"
        ):
            await RolloutCollectionHelper()._call_aggregate_metrics(
                [dict(rows[0], reward=1.0)], rows, tmp_path / "output.jsonl"
            )

    async def test_run_from_config_stamps_server_and_result_type_on_agent_routed_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A flat row routed by its agent is stamped with the relay that ran it, so readers need not use agent_ref."""
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_bytes(
            orjson.dumps({"responses_create_params": {"input": []}, AGENT_REF_KEY_NAME: {"name": "hermes_legacy"}})
            + b"\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                assert server_name == "legacy_environment"
                return FakeResponse(200, {"reward": 1.0, "response": {"usage": {"total_tokens": 3}}})
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = self._mixed_batch_config()
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_global_config_dict", lambda: client.global_config_dict
        )

        await RolloutCollectionHelper().run_from_config(
            RolloutCollectionConfig(
                input_jsonl_fpath=str(input_jsonl_fpath),
                output_jsonl_fpath=str(output_jsonl_fpath),
                disable_health_check=True,
            )
        )

        [record] = [orjson.loads(line) for line in output_jsonl_fpath.read_bytes().splitlines()]
        assert record[NG_ENVIRONMENT_SERVER_KEY] == "legacy_environment"
        assert record[nemo_gym.rollouts.rollout_collection.NG_RESULT_TYPE_KEY] == "legacy_agent"
        assert record[AGENT_REF_KEY_NAME] == {"name": "hermes_legacy"}

    async def test_run_from_config_names_a_flat_rows_taskset_on_its_record(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A flat row whose dataset declares a taskset without a route runs as today, and its record names the taskset.

        The agent's reply cannot set or replace the name: the collector writes it from the row.
        """
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_bytes(
            orjson.dumps(
                {
                    "responses_create_params": {"input": []},
                    AGENT_REF_KEY_NAME: {"name": "hermes_legacy"},
                    TASKSET_STAMP_KEY_NAME: "aime24",
                }
            )
            + b"\n"
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                assert server_name == "legacy_environment"
                assert json[TASKSET_STAMP_KEY_NAME] == "aime24"
                return FakeResponse(200, {"reward": 1.0, "response": {}, TASKSET_STAMP_KEY_NAME: "echoed"})
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = self._mixed_batch_config()
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_global_config_dict", lambda: client.global_config_dict
        )

        await RolloutCollectionHelper().run_from_config(
            RolloutCollectionConfig(
                input_jsonl_fpath=str(input_jsonl_fpath),
                output_jsonl_fpath=str(output_jsonl_fpath),
                disable_health_check=True,
            )
        )

        [record] = [orjson.loads(line) for line in output_jsonl_fpath.read_bytes().splitlines()]
        assert record[TASKSET_STAMP_KEY_NAME] == "aime24"
        assert record[NG_ENVIRONMENT_SERVER_KEY] == "legacy_environment"

    def test_every_record_names_its_taskset_under_one_key(self) -> None:
        """An episode request's record copies `task_id.taskset`; a row with no taskset gets no name."""
        completed = nemo_gym.rollouts.rollout_collection._CompletedRollout
        stamp = nemo_gym.rollouts.rollout_collection._stamp_collector_fields
        identity = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        rows = {
            "episode": self._materialized_row() | identity,
            "flat": {TASKSET_STAMP_KEY_NAME: "aime24"} | identity,
            "unnamed": dict(identity),
        }
        records = {name: {} for name in rows}
        for name, row in rows.items():
            stamp(completed(row=row, result=records[name], rollout_latency_ms=None), records[name])

        assert {name: record.get(TASKSET_STAMP_KEY_NAME) for name, record in records.items()} == {
            "episode": "swe_pro",
            "flat": "aime24",
            "unnamed": None,
        }

    async def test_progress_reward_averages_only_results_that_report_a_reward(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unscored result, one without a reward, does not dilute the reward progress metrics."""
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_bytes(
            b"".join(
                orjson.dumps(
                    {
                        "responses_create_params": {"input": [{"role": "user", "content": str(i)}]},
                        AGENT_REF_KEY_NAME: {"name": "hermes_legacy"},
                    }
                )
                + b"\n"
                for i in range(2)
            )
        )
        replies = iter(
            [{"reward": 1.0, "response": {}}, {"execute_only": True, "response": {}, "response_note": "unscored"}]
        )

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                return FakeResponse(200, next(replies))
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = self._mixed_batch_config()
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "get_global_config_dict", lambda: client.global_config_dict
        )
        exported: list[dict] = []
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_exporters", lambda: [object()])
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "export_metrics", lambda metrics, **_: exported.append(metrics)
        )

        await RolloutCollectionHelper().run_from_config(
            RolloutCollectionConfig(
                input_jsonl_fpath=str(input_jsonl_fpath),
                output_jsonl_fpath=str(tmp_path / "output.jsonl"),
                disable_health_check=True,
            )
        )

        final = [m for m in exported if "progress/hermes_legacy/reward" in m][-1]
        assert final["progress/hermes_legacy/reward"] == 100.0
        assert final["progress/hermes_legacy/reward_lower_bound"] == 100.0

    @pytest.mark.parametrize("route_failures", [False, True])
    @pytest.mark.parametrize("retain_results", [False, True])
    async def test_run_from_config_sidecars_an_episode_failure_and_retries_it_on_resume(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_failures, retain_results
    ) -> None:
        """Identity persists: the stamped server is on the result, the sidecar row, and the retry.

        No global-config fallback is installed: a run with routes must read the merged config from the
        environment-server client it sets up, so this test fails if that client is not created.
        """
        global_config = self._mixed_batch_config()
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_bytes(
            b"".join(
                orjson.dumps(self._materialized_row() | {"task_id": {"taskset": "swe_pro", "task_id": task}}) + b"\n"
                for task in ("a", "b")
            )
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        dispatched: list[tuple[str, dict]] = []
        failed_once: set[str] = set()

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                dispatched.append((server_name, json))
                task = json["task"]["task_id"]["task_id"]
                identity = {"episode_id": json["episode_id"], "task_id": json["task"]["task_id"]}
                if task == "a" and task not in failed_once:
                    failed_once.add(task)
                    return FakeResponse(
                        200,
                        identity
                        | {"result": None, "failure": {"failure_reason": "agent unavailable", "terminal": False}},
                    )
                return FakeResponse(
                    200,
                    identity
                    | {
                        "failure": None,
                        "result": {"reward": 1.0, "response": {"usage": {"total_tokens": 3}}},
                    },
                )
            assert url_path == "/aggregate_metrics"
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = global_config

        def config(resume: bool) -> RolloutCollectionConfig:
            return RolloutCollectionConfig(
                input_jsonl_fpath=str(input_jsonl_fpath),
                output_jsonl_fpath=str(output_jsonl_fpath),
                environment_server_routes={"swe_pro": "environment"},
                resume_from_cache=resume,
                disable_health_check=True,
                route_failures_to_sidecar=route_failures,
                retain_results_in_memory=retain_results,
                max_resident_rollout_tasks=1,
                dispatch_reservation_interval_s=0.0,
            )

        await RolloutCollectionHelper().run_from_config(config(resume=False))

        assert [server for server, _ in dispatched] == ["environment", "environment"]
        persisted = [orjson.loads(line) for line in output_jsonl_fpath.read_bytes().splitlines()]
        assert [r[nemo_gym.rollouts.rollout_collection.NG_TASK_ID_KEY]["task_id"] for r in persisted] == ["b"]
        assert persisted[0]["reward"] == 1.0
        assert persisted[0][NG_ENVIRONMENT_SERVER_KEY] == "environment"
        assert persisted[0][nemo_gym.rollouts.rollout_collection.NG_RESULT_TYPE_KEY] == "single_agent"
        assert "result" not in persisted[0] and "episode_id" not in persisted[0]
        failures = [orjson.loads(line) for line in _failures_path_for(output_jsonl_fpath).read_bytes().splitlines()]
        assert len(failures) == 1
        assert failures[0][NG_FAILURE_CLASS_KEY] == ENVIRONMENT_SERVER_FAILURE_CLASS
        assert failures[0][NG_TERMINAL_KEY] is False
        assert failures[0][NG_ENVIRONMENT_SERVER_KEY] == "environment"
        assert failures[0][nemo_gym.rollouts.rollout_collection.NG_TASK_ID_KEY]["task_id"] == "a"
        metrics_fpath = output_jsonl_fpath.with_stem(output_jsonl_fpath.stem + "_aggregate_metrics").with_suffix(
            ".json"
        )
        entries = orjson.loads(metrics_fpath.read_bytes())
        assert [entry[NG_ENVIRONMENT_SERVER_KEY] for entry in entries] == ["environment"]
        assert entries[0]["key_metrics"]["mean/reward"] == 1.0

        # Resume: only the failed episode is re-dispatched, to the same server, as attempt 1.
        dispatched.clear()
        await RolloutCollectionHelper().run_from_config(config(resume=True))

        assert len(dispatched) == 1
        server_name, body = dispatched[0]
        assert server_name == "environment"
        assert body["task"]["task_id"]["task_id"] == "a"
        assert body["episode_id"]["attempt"] == 1
        persisted = [orjson.loads(line) for line in output_jsonl_fpath.read_bytes().splitlines()]
        assert sorted(r[nemo_gym.rollouts.rollout_collection.NG_TASK_ID_KEY]["task_id"] for r in persisted) == [
            "a",
            "b",
        ]
        assert all(r[NG_ENVIRONMENT_SERVER_KEY] == "environment" for r in persisted)

    @pytest.mark.parametrize("route_failures", [False, True])
    async def test_typed_environment_server_failures_keep_their_selector_class_and_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_failures: bool
    ) -> None:
        """A judge 429 with its failure report and a sandbox failure with a kind both stay retryable failures.

        Each keeps the class existing selectors match: judge_failed for ``--judge-failed-only`` and
        environment_server_failed for ``count_failure_classes_as_zero``. The judge failure keeps its report.
        """
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_bytes(
            b"".join(
                orjson.dumps(self._materialized_row() | {"task_id": {"taskset": "swe_pro", "task_id": task}}) + b"\n"
                for task in ("judge", "seed", "ok")
            )
        )
        output_jsonl_fpath = tmp_path / "output.jsonl"
        dispatched: list[tuple[str, int]] = []
        scored_means: list[float] = []

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                task, attempt = json["task"]["task_id"]["task_id"], json["episode_id"]["attempt"]
                dispatched.append((task, attempt))
                identity = {"episode_id": json["episode_id"], "task_id": json["task"]["task_id"]}
                if (task, attempt) == ("judge", 0):
                    return FakeResponse(200, identity | {"failure": None, "result": typed_judge_failure_result()})
                if (task, attempt) == ("seed", 0):
                    failure = {
                        "failure_reason": "Seed failed",
                        "terminal": False,
                        "stage": "seed",
                        "failure_kind": "provider_unavailable",
                    }
                    return FakeResponse(200, identity | {"result": None, "failure": failure})
                return FakeResponse(200, identity | {"failure": None, "result": {"reward": 1.0, "response": {}}})
            assert url_path == "/aggregate_metrics"
            metrics = compute_aggregate_metrics([dict(r) for r in json.verify_responses])
            scored_means.append(metrics.key_metrics["mean/reward"])
            return FakeResponse(200, metrics.model_dump())

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = self._mixed_batch_config()

        def config(resume: bool) -> RolloutCollectionConfig:
            return RolloutCollectionConfig(
                input_jsonl_fpath=str(input_jsonl_fpath),
                output_jsonl_fpath=str(output_jsonl_fpath),
                environment_server_routes={"swe_pro": "environment"},
                resume_from_cache=resume,
                disable_health_check=True,
                route_failures_to_sidecar=route_failures,
                count_failure_classes_as_zero=[ENVIRONMENT_SERVER_FAILURE_CLASS],
            )

        await RolloutCollectionHelper().run_from_config(config(resume=False))

        failures = {
            row[nemo_gym.rollouts.rollout_collection.NG_TASK_ID_KEY]["task_id"]: row
            for row in map(orjson.loads, _failures_path_for(output_jsonl_fpath).read_bytes().splitlines())
        }
        judge, seed = failures["judge"], failures["seed"]
        assert judge[NG_FAILURE_CLASS_KEY] == "judge_failed" and "_ng_failure_legacy_class" not in judge
        assert judge["_ng_failure_record"]["failure"]["stage"] == "verification"
        assert _is_judge_failure(judge) and judge["response"] == typed_judge_failure_result()["response"]
        assert {key: judge[key] for key in _JUDGE_429_REPORT} == _JUDGE_429_REPORT
        assert (seed[NG_FAILURE_CLASS_KEY], seed["_ng_failure_legacy_class"]) == (
            "provider_unavailable",
            ENVIRONMENT_SERVER_FAILURE_CLASS,
        )
        assert matches_failure_class(seed, [ENVIRONMENT_SERVER_FAILURE_CLASS])
        assert all(row["_ng_failure_record"]["failure"]["terminal"] is False for row in failures.values())
        # The sandbox failure is counted as a scored zero by its legacy class; the judge failure is not.
        assert scored_means == [0.5]

        # Resume retries both failures, and only them.
        dispatched.clear()
        await RolloutCollectionHelper().run_from_config(config(resume=True))
        # A judge failure has no agent regeneration path, even when its answer is absent.
        assert sorted(dispatched) == [("seed", 1)]


class TestMultiAgentEnvironmentServers:
    """An environment server can front several agents through fields other than `agent_server`."""

    @staticmethod
    def _config() -> DictConfig:
        def agent() -> dict:
            return {"responses_api_agents": {"simple_agent": {"entrypoint": "app.py"}}}

        def reference(name: str) -> dict:
            return {"type": "responses_api_agents", "name": name}

        def server(**references: dict) -> dict:
            return {"environment_servers": {"conversation": {"entrypoint": "app.py", **references}}}

        return OmegaConf.create(
            {
                "user": agent(),
                "assistant": agent(),
                "outsider": agent(),
                "conversation": server(user_agent=reference("user"), assistant_agent=reference("assistant")),
                "assistant_only": server(assistant_agent=reference("assistant")),
                "relay": server(agent_server=reference("assistant")),
            }
        )

    @pytest.mark.parametrize(
        ("server", "agent"),
        [("relay", "assistant"), ("assistant_only", "assistant"), ("conversation", None)],
        ids=["agent-server", "only-agent", "several-agents"],
    )
    def test_results_are_attributed_to_one_agent_only_when_the_server_has_one(
        self, server: str, agent: str | None
    ) -> None:
        row = {nemo_gym.rollouts.rollout_collection.NG_ENVIRONMENT_SERVER_KEY: server}

        assert RolloutCollectionHelper._agent_name_for_row(row, self._config()) == agent

    def test_a_row_may_name_any_agent_of_its_environment_server(self) -> None:
        row = {
            nemo_gym.rollouts.rollout_collection.NG_ENVIRONMENT_SERVER_KEY: "conversation",
            "agent_ref": {"name": "user"},
        }

        RolloutCollectionHelper._validate_environment_servers([row], self._config())

    def test_a_row_naming_another_agent_is_rejected(self) -> None:
        row = {
            nemo_gym.rollouts.rollout_collection.NG_ENVIRONMENT_SERVER_KEY: "conversation",
            "agent_ref": {"name": "outsider"},
        }

        with pytest.raises(
            ValueError, match="'outsider' is not an agent of environment server 'conversation': 'user', 'assistant'"
        ):
            RolloutCollectionHelper._validate_environment_servers([row], self._config())


class TestDatasetAdmittedAgentsAtDispatch:
    """A dataset an agent declares may name the harnesses it admits (`allowed_agents` on the entry, as a Harbor
    dataset's `[gym]` table writes it); the pairing guard checks the agent's own type against it, for rows an
    environment server runs (which binds no resources server) and for rows routed to the agent directly."""

    @staticmethod
    def _config(agent_type: str, admitted: object, **top: object) -> DictConfig:
        entry = {"name": "tb21", "type": "benchmark", "verified": False, "jsonl_fpath": "tb21.jsonl"}
        if admitted is not None:
            entry["allowed_agents"] = admitted
        return OmegaConf.create(
            {
                "harbor_tb21_agent": {"responses_api_agents": {agent_type: {"datasets": [entry]}}},
                "harbor_tb21_environment": {
                    "environment_servers": {
                        "harbor": {"agent_server": {"type": "responses_api_agents", "name": "harbor_tb21_agent"}}
                    }
                },
                **top,
            }
        )

    ROW = {NG_ENVIRONMENT_SERVER_KEY: "harbor_tb21_environment"}

    def test_an_agent_the_dataset_does_not_admit_is_refused_naming_both(self) -> None:
        config = self._config("codex_agent", ["terminus_2_sandboxed_agent", "hermes_agent"])
        with pytest.raises(ValueError) as exc:
            RolloutCollectionHelper._validate_environment_servers([self.ROW], config)
        message = str(exc.value)
        assert "Rows would be scored by a verifier that does not accept the agent running them" in message
        assert (
            "rows routed to 'harbor_tb21_agent' run 'codex_agent', but its dataset 'tb21' admits only: "
            "terminus_2_sandboxed_agent, hermes_agent"
        ) in message
        assert "--allow-unsupported-pairing" in message

    @pytest.mark.parametrize("admitted", [None, ["hermes_agent"], "hermes_agent"], ids=["unset", "list", "bare"])
    def test_an_admitted_agent_passes(self, admitted: object) -> None:
        RolloutCollectionHelper._validate_environment_servers([self.ROW], self._config("hermes_agent", admitted))

    def test_the_pairing_override_waives_it(self) -> None:
        config = self._config("codex_agent", ["hermes_agent"], allow_unsupported_pairing=True)
        RolloutCollectionHelper._validate_environment_servers([self.ROW], config)

    def test_directly_routed_rows_meet_the_same_guard(self) -> None:
        config = self._config("codex_agent", ["hermes_agent"])
        rows = [{AGENT_REF_KEY_NAME: {"name": "harbor_tb21_agent"}}]
        with pytest.raises(ValueError, match="its dataset 'tb21' admits only: hermes_agent"):
            RolloutCollectionHelper._validate_agent_pairings(rows, config)

    @staticmethod
    def _materialized(taskset: str) -> dict:
        return {
            NG_ENVIRONMENT_SERVER_KEY: "harbor_tb21_environment",
            "task_id": {"taskset": taskset, "task_id": "hello"},
            "task_input": {"responses_create_params": {"input": []}},
        }

    def test_only_the_dataset_declaring_the_dispatched_rows_is_checked(self) -> None:
        """Review (Yu He, M37): the guard read every dataset the agent declares, so an unrelated entry on the agent
        refused rows of another dataset. A materialized row is matched to its entry by taskset: the unrestricted
        dataset's rows pass, the restricted dataset's rows are refused naming it."""
        config = self._config("codex_agent", ["hermes_agent"])
        datasets = config["harbor_tb21_agent"]["responses_api_agents"]["codex_agent"]["datasets"]
        datasets.append({"name": "other", "type": "benchmark", "verified": False, "jsonl_fpath": "other.jsonl"})
        RolloutCollectionHelper._validate_environment_servers([self._materialized("other")], config)
        with pytest.raises(ValueError, match="its dataset 'tb21' admits only: hermes_agent"):
            RolloutCollectionHelper._validate_environment_servers([self._materialized("tb21")], config)
        # The entry may route by an explicit taskset under another name; the match follows that key.
        datasets[0]["taskset"] = "routed"
        RolloutCollectionHelper._validate_environment_servers([self._materialized("tb21")], config)
        with pytest.raises(ValueError, match="its dataset 'tb21' admits only: hermes_agent"):
            RolloutCollectionHelper._validate_environment_servers([self._materialized("routed")], config)

    def test_an_environment_server_rebound_to_another_agent_still_meets_the_datasets_list(self) -> None:
        """Review (Yu He, M37): the entry sits on the agent block `gym eval run` generated; a run config edited to
        route the taskset's environment server to another agent block, one that declares no datasets, must still
        meet the dataset's list, so the lookup is by taskset over every agent block and not the executing agent's."""
        config = self._config(
            "hermes_agent", ["hermes_agent"], codex_runner={"responses_api_agents": {"codex_agent": {}}}
        )
        environment = config["harbor_tb21_environment"]["environment_servers"]["harbor"]
        environment["agent_server"] = {"type": "responses_api_agents", "name": "codex_runner"}
        with pytest.raises(ValueError) as exc:
            RolloutCollectionHelper._validate_environment_servers([self._materialized("tb21")], config)
        assert "rows routed to 'codex_runner' run 'codex_agent', but its dataset 'tb21' admits only: hermes_agent" in (
            str(exc.value)
        )
        # Rebound to a block running an admitted harness, the rows pass.
        config["codex_runner"] = {"responses_api_agents": {"hermes_agent": {}}}
        RolloutCollectionHelper._validate_environment_servers([self._materialized("tb21")], config)

    def test_an_entry_listing_the_rows_under_another_name_is_still_the_executing_agents_dataset(self) -> None:
        """Review (Yu He, M37), follow-up: a hand-written entry may list pre-materialized rows under a name of its
        own without a `taskset` key, so no entry declares the rows' taskset. The guard then checks the executing
        agent's entries that set no taskset, as it did before the match by taskset, instead of checking nothing;
        an entry that sets another taskset materializes its rows as that taskset and is not these rows' dataset."""
        config = self._config("codex_agent", ["hermes_agent"])
        entry = config["harbor_tb21_agent"]["responses_api_agents"]["codex_agent"]["datasets"][0]
        entry["name"] = "tb21_eval"
        rows = [self._materialized("terminal_bench_2_1")]
        with pytest.raises(ValueError, match="its dataset 'tb21_eval' admits only: hermes_agent"):
            RolloutCollectionHelper._validate_environment_servers(rows, config)
        entry["taskset"] = "routed"
        RolloutCollectionHelper._validate_environment_servers(rows, config)
        del entry["taskset"]
        # The same rows routed to the agent directly, without the environment server key.
        routed = [{AGENT_REF_KEY_NAME: {"name": "harbor_tb21_agent"}, **rows[0]}]
        del routed[0][NG_ENVIRONMENT_SERVER_KEY]
        with pytest.raises(ValueError, match="its dataset 'tb21_eval' admits only: hermes_agent"):
            RolloutCollectionHelper._validate_agent_pairings(routed, config)
        # An admitted harness passes the renamed entry.
        config = self._config("hermes_agent", ["hermes_agent"])
        config["harbor_tb21_agent"]["responses_api_agents"]["hermes_agent"]["datasets"][0]["name"] = "tb21_eval"
        RolloutCollectionHelper._validate_environment_servers(rows, config)


class TestLiveHealthEvaluation:
    """The driver evaluates trajectory health as each rollout finishes, gated on telemetry and last in the loop."""

    @staticmethod
    def _config(tmp_path: Path, rows: int = 2) -> RolloutCollectionConfig:
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "\n".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                for i in range(rows)
            )
            + "\n"
        )
        return RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            route_failures_to_sidecar=True,
            disable_health_check=True,
        )

    @staticmethod
    def _install(
        monkeypatch: pytest.MonkeyPatch, *, bodies: dict[int, dict], stub_health: bool = True
    ) -> list[tuple[str, dict]]:
        """Fake the servers (``bodies`` maps the row's ``x`` to its ``/run`` payload) and record health calls."""
        evaluated: list[tuple[str, dict]] = []

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            if url_path == "/run":
                return FakeResponse(200, bodies[json["x"]])
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        if stub_health:
            monkeypatch.setattr(
                nemo_gym.rollouts.rollout_collection,
                "_record_rollout_health",
                lambda result, outcome, ignored, span_context=None, capture_dirs=(): evaluated.append(
                    (outcome, result)
                ),
            )
        return evaluated

    async def test_every_finished_rollout_is_evaluated_with_its_outcome(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        evaluated = self._install(
            monkeypatch,
            bodies={
                0: {"reward": 1.0, "response": {}},
                # A result that ran but failed in the environment goes to the sidecar and keeps its record.
                1: {"reward": 0.0, NG_FAILURE_CLASS_KEY: "judge_invalid"},
            },
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_metrics_exporter_active", lambda: True)

        await RolloutCollectionHelper().run_from_config(self._config(tmp_path))

        assert sorted(outcome for outcome, _ in evaluated) == ["failed", "scored"]

    async def test_live_health_is_given_the_run_capture_dirs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        # A referenced row's overflow is judged from the capture, so the live check needs the run's capture dirs.
        given: list[list[Path]] = []
        self._install(monkeypatch, bodies={0: {"reward": 1.0, "response": {}}})
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "_record_rollout_health",
            lambda result, outcome, ignored, span_context=None, capture_dirs=(): given.append(list(capture_dirs)),
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_metrics_exporter_active", lambda: True)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection, "model_call_capture_dirs_from_config", lambda _: [tmp_path / "cap"]
        )

        await RolloutCollectionHelper().run_from_config(self._config(tmp_path, rows=1))

        assert given == [[tmp_path / "cap"]]

    async def test_resuming_completed_rows_does_not_repeat_health_metrics(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        evaluated = self._install(
            monkeypatch, bodies={0: {"reward": 1.0, "response": {}}, 1: {"reward": 1.0, "response": {}}}
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_metrics_exporter_active", lambda: True)
        config = self._config(tmp_path)

        await RolloutCollectionHelper().run_from_config(config)
        assert len(evaluated) == 2
        evaluated.clear()
        await RolloutCollectionHelper().run_from_config(config.model_copy(update={"resume_from_cache": True}))

        assert evaluated == []
        assert len(Path(config.output_jsonl_fpath).read_bytes().splitlines()) == 2

    @pytest.mark.parametrize("failure_kind", [None, "judge_failed", "agent_request_failed"])
    async def test_native_failure_health_uses_saved_evidence_without_inventing_a_score(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_kind: str | None
    ) -> None:
        rows = [
            TestEnvironmentServerRouting._materialized_row() | {"task_id": {"taskset": "swe_pro", "task_id": task}}
            for task in ("a", "b")
        ]
        input_path = tmp_path / "native.jsonl"
        input_path.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
        evaluated: list[tuple[str, dict]] = []

        async def post(server_name: str, url_path: str, json, **kwargs):
            if url_path == "/run":
                identity = {"episode_id": json["episode_id"], "task_id": json["task"]["task_id"]}
                if json["task"]["task_id"]["task_id"] == "a":
                    return FakeResponse(
                        200,
                        identity
                        | {
                            "failure": {
                                "failure_reason": "agent completed before verification failed",
                                "failure_kind": failure_kind,
                                "terminal": False,
                                "stage": "verification",
                                "agent_observations": {
                                    "source": "fake",
                                    "records": [
                                        {"kind": "agent_invocation", "invocation_id": "root", "status": "failed"}
                                    ],
                                },
                            }
                        },
                    )
                return FakeResponse(200, identity | {"result": {"reward": 1.0, "response": {}}})
            return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = TestEnvironmentServerRouting._mixed_batch_config()
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_metrics_exporter_active", lambda: True)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "_record_rollout_health",
            lambda result, outcome, ignored, span_context=None, capture_dirs=(): evaluated.append((outcome, result)),
        )
        output_path = tmp_path / "native-output.jsonl"
        await RolloutCollectionHelper().run_from_config(
            RolloutCollectionConfig(
                input_jsonl_fpath=str(input_path),
                output_jsonl_fpath=str(output_path),
                environment_server_routes={"swe_pro": "environment"},
                route_failures_to_sidecar=True,
                disable_health_check=True,
            )
        )

        assert sorted(outcome for outcome, _ in evaluated) == ["failed", "scored"]
        [failed] = [result for outcome, result in evaluated if outcome == "failed"]
        assert "reward" not in failed and NG_AGENT_OBSERVATIONS_KEY in failed
        [saved_failure] = [orjson.loads(line) for line in _failures_path_for(output_path).read_bytes().splitlines()]
        assert saved_failure["_ng_failure_record"]["failure"].get("failure_kind") == failure_kind
        assert "reward" not in saved_failure
        assert [orjson.loads(line)["reward"] for line in output_path.read_bytes().splitlines()] == [1.0]

    @pytest.mark.parametrize(
        ("span_group", "exporter", "expected"),
        [(True, True, 2), (False, True, 2), (True, False, 0), (False, False, 0)],
        ids=["tracing and export on", "tracing off, export on", "tracing on, export off", "both off"],
    )
    async def test_evaluation_follows_the_metrics_exporter_and_not_the_span_groups(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        span_group: bool,
        exporter: bool,
        expected: int,
    ) -> None:
        evaluated = self._install(
            monkeypatch, bodies={0: {"reward": 1.0, "response": {}}, 1: {"reward": 1.0, "response": {}}}
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_span_group_enabled", lambda group: span_group)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_metrics_exporter_active", lambda: exporter)

        await RolloutCollectionHelper().run_from_config(self._config(tmp_path))

        assert len(evaluated) == expected

    @pytest.mark.parametrize(
        ("failed_body", "expected"),
        [
            pytest.param(
                {
                    NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS,
                    NG_AGENT_OBSERVATIONS_KEY: {
                        "source": "fake",
                        "records": [{"kind": "agent_invocation", "invocation_id": "root", "status": "failed"}],
                    },
                },
                ["failed", "scored"],
                id="environment failure with agent evidence",
            ),
            pytest.param(
                {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS},
                ["scored"],
                id="environment failure without evidence",
            ),
            pytest.param(
                {NG_NO_PERSIST_KEY: True},
                ["scored"],
                id="intentional omission",
            ),
            pytest.param(
                {NG_FAILURE_CLASS_KEY: "skipped", "failure_kind": "skipped", NG_TERMINAL_KEY: True},
                ["scored"],
                id="terminal skip",
            ),
            pytest.param(
                {NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS},
                ["scored"],
                id="agent run error",
            ),
            pytest.param(
                {NG_FAILURE_CLASS_KEY: AGENT_REQUEST_FAILED_FAILURE_CLASS},
                ["scored"],
                id="agent request failed",
            ),
        ],
    )
    async def test_only_failures_that_kept_agent_evidence_are_evaluated(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        failed_body: dict,
        expected: list[str],
    ) -> None:
        evaluated = self._install(monkeypatch, bodies={0: {"reward": 1.0, "response": {}}, 1: failed_body})
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_metrics_exporter_active", lambda: True)

        await RolloutCollectionHelper().run_from_config(self._config(tmp_path))

        assert sorted(outcome for outcome, _ in evaluated) == expected
        # The failure stays in the sidecar either way; evaluating it does not score it.
        persisted = Path(tmp_path / "output.jsonl").read_bytes().splitlines()
        assert [orjson.loads(line)["reward"] for line in persisted] == [1.0]

    async def test_a_failed_episode_with_agent_evidence_gets_a_health_verdict(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """Through the real evaluation: the failed outcome and a verdict reach the recorder."""
        recorded: list[tuple[str, str]] = []
        self._install(
            monkeypatch,
            stub_health=False,
            bodies={
                0: {"reward": 1.0, "response": {}},
                1: {
                    NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS,
                    NG_AGENT_OBSERVATIONS_KEY: {
                        "source": "fake",
                        "records": [{"kind": "agent_invocation", "invocation_id": "root", "status": "failed"}],
                    },
                },
            },
        )
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_metrics_exporter_active", lambda: True)
        monkeypatch.setattr(
            nemo_gym.rollouts.rollout_collection,
            "record_rollout_health",
            lambda verdict, *, outcome, flagged_checks: recorded.append((outcome, verdict)),
        )

        await RolloutCollectionHelper().run_from_config(self._config(tmp_path))

        assert sorted(recorded) == [("failed", "unobserved"), ("scored", "unobserved")]

    async def test_a_cancellation_at_the_health_await_finds_the_bookkeeping_done(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        self._install(monkeypatch, bodies={0: {"reward": 1.0, "response": {}}, 1: {"reward": 1.0, "response": {}}})
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_span_group_enabled", lambda group: True)
        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "is_metrics_exporter_active", lambda: True)
        seen_at_await: list[str] = []

        original_to_thread = asyncio.to_thread

        async def cancelled_thread(function, *args, **kwargs):
            if function is not nemo_gym.rollouts.rollout_collection._record_rollout_health:
                return await original_to_thread(function, *args, **kwargs)
            seen_at_await.append(capsys.readouterr().out)
            raise asyncio.CancelledError

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection.asyncio, "to_thread", cancelled_thread)

        with pytest.raises(asyncio.CancelledError):
            await RolloutCollectionHelper().run_from_config(self._config(tmp_path))

        # The row was saved and the progress accounting for it had already run when the await was reached.
        assert len(Path(tmp_path / "output.jsonl").read_bytes().splitlines()) >= 1
        assert "rollouts for `my_agent`" in seen_at_await[0]


class TestFailureExportMetrics:
    @staticmethod
    def _counts(tmp_path: Path, classes: list[tuple[int, str]], landed: set) -> dict:
        sidecar = tmp_path / "rollouts_failures.jsonl"
        sidecar.write_bytes(
            b"".join(
                orjson.dumps({TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: name})
                + b"\n"
                for task, name in classes
            )
        )
        identity = lambda row: (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME])
        metrics = _failure_export_metrics([sidecar], identity, landed)
        return {k: v for k, v in metrics.items() if k.startswith("coverage/failed/")}

    def test_a_class_cleared_by_a_resume_is_exported_as_zero(self, tmp_path: Path) -> None:
        """A reopened tracking run keeps the last value it got, so a cleared class must be sent as 0."""
        assert self._counts(tmp_path, [(0, "timeout_exceeded")], set()) == {"coverage/failed/timeout_exceeded": 1}
        assert self._counts(tmp_path, [(0, "timeout_exceeded")], {(0, 0)}) == {"coverage/failed/timeout_exceeded": 0}

    def test_a_class_replaced_by_a_later_attempt_is_exported_as_zero(self, tmp_path: Path) -> None:
        counts = self._counts(tmp_path, [(0, "timeout_exceeded"), (0, AGENT_RUN_ERROR_FAILURE_CLASS)], set())
        assert counts == {"coverage/failed/timeout_exceeded": 0, f"coverage/failed/{AGENT_RUN_ERROR_FAILURE_CLASS}": 1}

    def test_no_sidecar_rows_export_no_class(self, tmp_path: Path) -> None:
        assert self._counts(tmp_path, [], set()) == {}


class TestRecordedAttemptCap:
    """Review finding 4338960587 (follow-up to #4852): at_cap uses the cap the run collected with."""

    @staticmethod
    def _retries(tmp_path: Path, rows: list[dict]) -> dict:
        sidecar = tmp_path / "rollouts_failures.jsonl"
        sidecar.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
        identity = lambda row: (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME])
        metrics = _failure_export_metrics([sidecar], identity, set())
        return {k: v for k, v in metrics.items() if k.startswith("retries/")}

    @staticmethod
    def _failure(task: int, cap: int | None) -> dict:
        row = {TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "agent_run_error"}
        return row if cap is None else {**row, NG_FAILURE_MAX_ATTEMPTS_KEY: cap}

    def test_a_recorded_cap_of_one_is_reached_whatever_the_aggregating_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", raising=False)
        retries = self._retries(tmp_path, [self._failure(0, 1)])
        assert (retries["retries/max_attempts"], retries["retries/at_cap"]) == (1, 1)

    def test_three_attempts_under_a_recorded_cap_of_five_are_not_at_cap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        retries = self._retries(tmp_path, [self._failure(0, 5)] * 3)
        assert (retries["retries/max_attempts"], retries["retries/at_cap"]) == (5, 0)

    def test_shards_with_different_caps_report_no_single_cap(self, tmp_path: Path) -> None:
        retries = self._retries(tmp_path, [self._failure(0, 1), self._failure(1, 5)])
        assert "retries/max_attempts" not in retries
        assert retries["retries/at_cap"] == 1

    def test_a_row_without_a_recorded_cap_uses_the_current_cap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "2")
        retries = self._retries(tmp_path, [self._failure(0, None)] * 2)
        assert (retries["retries/max_attempts"], retries["retries/at_cap"]) == (2, 1)

    def test_the_recorded_cap_is_not_a_metric_of_a_counted_failure(self) -> None:
        assert NG_FAILURE_MAX_ATTEMPTS_KEY not in _counted_failure_row(self._failure(0, 3))


class TestRecordPolicyModelServer:
    def _config(self, model_server: dict | None):
        from omegaconf import OmegaConf

        agent = (
            {"entrypoint": "app.py"}
            if model_server is None
            else {"entrypoint": "app.py", "model_server": model_server}
        )
        return OmegaConf.create({"my_agent": {"responses_api_agents": {"simple_agent": agent}}})

    def test_names_the_agents_policy_server_in_the_capture(self) -> None:
        from nemo_gym.rollouts.rollout_collection import _record_policy_model_server

        result = {"ng_model_call_capture": {"calls": []}}
        config = self._config({"type": "responses_api_models", "name": "policy_model_reasoning_off"})
        _record_policy_model_server(result, config, "my_agent")
        assert result["ng_policy_model_server"] == "policy_model_reasoning_off"

    def test_leaves_the_capture_unchanged_without_a_policy_server(self) -> None:
        from nemo_gym.rollouts.rollout_collection import _record_policy_model_server

        for config, agent in ((self._config(None), "my_agent"), (self._config(None), "unknown_agent")):
            result = {"ng_model_call_capture": {"calls": []}}
            _record_policy_model_server(result, config, agent)
            assert result == {"ng_model_call_capture": {"calls": []}}
        failed_without_capture: dict = {"_ng_failure_class": "timeout_exceeded"}
        _record_policy_model_server(failed_without_capture, self._config({"name": "p"}), "my_agent")
        assert failed_without_capture["ng_policy_model_server"] == "p"


async def test_collection_persists_policy_alias_for_offline_failed_rollout_timing(tmp_path, monkeypatch):
    import time

    from nemo_gym.rollouts.model_calls import CaptureStore
    from nemo_gym.rollouts.rollout_health import health_check_run_dir
    from tests.unit_tests.rollouts.test_health_timeouts import exchange

    elapsed = [0.0]

    class Clock:
        def monotonic(self):
            return elapsed[0]

        def __getattr__(self, name):
            return getattr(time, name)

    monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "time", Clock())
    config_dict = {
        "my_agent": {
            "responses_api_agents": {
                "pinchbench_agent": {"model_server": {"type": "responses_api_models", "name": "policy"}}
            }
        }
    }
    monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_global_config_dict", lambda *a, **k: config_dict)
    (tmp_path / "input.jsonl").write_text(
        json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}}) + "\n"
    )
    output = tmp_path / "rollouts.jsonl"

    async def post(server_name: str, url_path: str, json: dict, **kwargs):
        assert url_path == "/run"
        elapsed[0] += 100.0
        # The environment's episode deadline cut the rollout: a failure row with no embedded capture.
        return FakeResponse(
            200,
            {"_ng_failure_class": "environment_server_failed", "_ng_failure_message": "Episode timed out"},
        )

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    with pytest.raises(RuntimeError, match="None of the 1 dispatched rollouts produced a result"):
        await RolloutCollectionHelper().run_from_config(
            RolloutCollectionConfig(
                input_jsonl_fpath=str(tmp_path / "input.jsonl"),
                output_jsonl_fpath=str(output),
                route_failures_to_sidecar=True,
                disable_health_check=True,
                require_complete=False,
            )
        )
    failures = [orjson.loads(line) for line in _failures_path_for(output).read_bytes().splitlines()]
    assert [r.get("ng_policy_model_server") for r in failures] == ["policy"]
    assert "ng_model_call_capture" not in failures[0]
    assert failures[0]["_ng_elapsed_s"] == 100.0

    capture_dir = tmp_path / "model-calls"
    store = CaptureStore(capture_dir)
    for recorded in (exchange(0, 40, model="policy"), exchange(50, 60, model="judge_model")):
        if recorded["model_ref"]["name"] == "policy":
            recorded["response"] = {"usage": {"completion_tokens": 400}}
        store.record("0-0", recorded)
    timeouts = health_check_run_dir(tmp_path, model_call_capture_dir=capture_dir).summary["run"]["stats"]["timeouts"]
    split = timeouts["time_split"]
    assert split["rollouts_with_captures"] == 1
    assert split["policy_calls_per_rollout"]["p50"] == 1
    assert (split["policy_model"], split["other_model"]) == (0.4, 0.1)
    assert split["policy_output_tokens_per_s"] == {"p50": 10.0, "p5": 10.0}


class TestOmittedRolloutRecords:
    """record_omitted_rollouts with the run history: each rollout with no result is saved once.

    The history already saves an interrupted attempt as a kill_shaped failure, so the option adds no second row for
    it. It adds one marked row for a row the dispatch budget never started, which the history skips.
    """

    @staticmethod
    def _config(input_fpath: Path, output_fpath: Path, **overrides) -> RolloutCollectionConfig:
        return RolloutCollectionConfig(
            input_jsonl_fpath=str(input_fpath),
            output_jsonl_fpath=str(output_fpath),
            num_samples_in_parallel=1,
            disable_aggregation=True,
            disable_health_check=True,
            **overrides,
        )

    @pytest.mark.parametrize(
        ("budget", "expected_message"),
        [
            pytest.param(
                {"dispatch_budget_s": 0.0}, "not dispatched: dispatch budget exhausted", id="budget exhausted"
            ),
            pytest.param(
                {"dispatch_budget_s": 3600.0, "drain_margin_s": 7200.0},
                "not dispatched: 3600s left in dispatch budget, below the 7200s drain margin",
                id="below the drain margin",
            ),
        ],
    )
    async def test_a_row_never_started_leaves_one_marked_row_and_resume_runs_it(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        budget: dict,
        expected_message: str,
    ) -> None:
        from nemo_gym.rollouts.rollout_store import RolloutStore

        posted: list[dict] = []

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            posted.append(json)
            return FakeResponse(200, {"reward": 1.0, "response": {}})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(orjson.dumps(failing_row(0)) + b"\n")
        output_fpath = tmp_path / "output.jsonl"

        with pytest.raises(RuntimeError, match="produced a result"):
            await RolloutCollectionHelper().run_from_config(
                self._config(input_fpath, output_fpath, record_omitted_rollouts=True, **budget)
            )

        assert posted == []
        assert output_fpath.read_bytes() == b""
        (row,) = [orjson.loads(line) for line in _failures_path_for(output_fpath).read_bytes().splitlines()]
        assert row[NG_NO_PERSIST_KEY] is True
        assert row[NG_OMITTED_ROLLOUT_KEY] is True
        assert row[NG_DISPATCH_DRAINED_KEY] is True
        assert row[NG_FAILURE_CLASS_KEY] == CANCELLED
        assert row["_ng_failure_message"] == expected_message
        assert (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME], row[AGENT_REF_KEY_NAME]) == (
            0,
            0,
            {"name": "my_agent"},
        )
        assert "reward" not in row
        # The history skips the row: the rollout was never started, so it has no attempt.
        coverage = RolloutStore.read(output_fpath).coverage()
        assert (coverage["attempts"], coverage["not_started"], coverage["failed_by_class"]) == (0, 1, {})

        # Resume runs the rollout as its first attempt, and it lands.
        await RolloutCollectionHelper().run_from_config(
            self._config(input_fpath, output_fpath, record_omitted_rollouts=True, resume_from_cache=True)
        )
        assert posted[-1].get(ATTEMPT_INDEX_KEY_NAME, 0) == 0
        assert [orjson.loads(line)["reward"] for line in output_fpath.read_bytes().splitlines()] == [1.0]
        assert RolloutStore.read(output_fpath).coverage()["complete"]

    @pytest.mark.parametrize("record_omitted", [False, True], ids=["omitted unrecorded", "omitted recorded"])
    async def test_an_interrupted_attempt_is_saved_once_and_resume_selects_the_next_one(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        record_omitted: bool,
    ) -> None:
        from nemo_gym.rollouts.rollout_store import RolloutStore

        posted: list[dict] = []
        replies = [
            {NG_NO_PERSIST_KEY: True, NG_FAILURE_CLASS_KEY: KILL_SHAPED, "error": "Ray actor died"},
            {"reward": 1.0, "response": {}},
        ]

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            posted.append(json)
            return FakeResponse(200, replies[len(posted) - 1])

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        input_fpath = tmp_path / "input.jsonl"
        input_fpath.write_bytes(orjson.dumps(failing_row(0)) + b"\n")
        output_fpath = tmp_path / "output.jsonl"

        with pytest.raises(RuntimeError, match="produced a result"):
            await RolloutCollectionHelper().run_from_config(
                self._config(input_fpath, output_fpath, record_omitted_rollouts=record_omitted)
            )

        # One row, the history's own: the option adds no second record of the same interruption.
        (row,) = [orjson.loads(line) for line in _failures_path_for(output_fpath).read_bytes().splitlines()]
        assert row[NG_FAILURE_CLASS_KEY] == KILL_SHAPED
        assert NG_OMITTED_ROLLOUT_KEY not in row and NG_NO_PERSIST_KEY not in row
        coverage = RolloutStore.read(output_fpath).coverage()
        assert (coverage["attempts"], coverage["counted_failures"]) == (1, 0)

        # The interruption spent no retry, but it names no eligible cause, so resume stops instead of running it again.
        dispatched = len(posted)
        await RolloutCollectionHelper().run_from_config(
            self._config(input_fpath, output_fpath, record_omitted_rollouts=record_omitted, resume_from_cache=True)
        )
        assert len(posted) == dispatched
        coverage = RolloutStore.read(output_fpath).coverage()
        assert not coverage["complete"] and coverage["counted_failures"] == 0 and coverage["retryable"] == 0
        assert len(_failures_path_for(output_fpath).read_bytes().splitlines()) == 1


class TestSidecarReadersSkipOmittedRows:
    """Every reader of the sidecar treats a record_omitted_rollouts row as no result, never as a failed attempt.

    The sidecar holds one real failure (task 0) and rows for two rollouts that produced no result: a killed
    one (task 1) and one the budget never started (task 2), the latter repeated and stamped terminal so that a
    reader counting it as an attempt would retire it.
    """

    @staticmethod
    def _output(tmp_path: Path) -> Path:
        output_fpath = tmp_path / "rollouts.jsonl"
        output_fpath.write_bytes(b"")
        materialized_path_for(output_fpath).write_bytes(
            b"".join(orjson.dumps(failing_row(task)) + b"\n" for task in range(3))
        )
        failure = {**failing_row(0), NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS}
        killed = {
            **failing_row(1),
            NG_NO_PERSIST_KEY: True,
            NG_OMITTED_ROLLOUT_KEY: True,
            NG_FAILURE_CLASS_KEY: KILL_SHAPED,
        }
        never_started = {
            **failing_row(2),
            NG_NO_PERSIST_KEY: True,
            NG_OMITTED_ROLLOUT_KEY: True,
            NG_DISPATCH_DRAINED_KEY: True,
            NG_FAILURE_CLASS_KEY: CANCELLED,
            NG_TERMINAL_KEY: True,
        }
        _failures_path_for(output_fpath).write_bytes(
            b"".join(orjson.dumps(row) + b"\n" for row in [failure, killed, *[never_started] * 5])
        )
        return output_fpath

    def test_scoring_counts_them_missing_not_failed(self, tmp_path: Path) -> None:
        output_fpath = self._output(tmp_path)
        sidecar = [_failures_path_for(output_fpath)]
        every_class = [AGENT_RUN_ERROR_FAILURE_CLASS, KILL_SHAPED, CANCELLED]

        counted = _failure_rows_counted_as_zero(sidecar, every_class, set())
        missing = _missing_rollout_rows_counted_as_zero([materialized_path_for(output_fpath)], sidecar, set())

        assert [row[TASK_INDEX_KEY_NAME] for row in counted] == [0]
        assert [row[TASK_INDEX_KEY_NAME] for row in missing] == [1, 2]

    def test_exporter_metrics_count_no_attempt_for_them(self, tmp_path: Path) -> None:
        output_fpath = self._output(tmp_path)
        identity = lambda row: (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME])

        metrics = _failure_export_metrics([_failures_path_for(output_fpath)], identity, set())

        assert metrics["retries/attempts"] == 1
        assert {k: v for k, v in metrics.items() if k.startswith("coverage/failed/")} == {
            f"coverage/failed/{AGENT_RUN_ERROR_FAILURE_CLASS}": 1
        }

    def test_run_health_counts_them_missing(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_health import _rollout_accounting

        accounting = _rollout_accounting(
            set(), [self._output(tmp_path)], limits=RunHealthLimits(), limits_source="config", duplicated=0
        )

        assert accounting["failed"]["by_class"] == {AGENT_RUN_ERROR_FAILURE_CLASS: 1}
        assert (accounting["expected"], accounting["missing"]) == (3, 2)

    def test_rollout_compare_leaves_them_out(self, tmp_path: Path) -> None:
        from nemo_gym.eval.rollout_compare.rows import load_rollouts

        assert [row[TASK_INDEX_KEY_NAME] for row in load_rollouts(self._output(tmp_path))] == [0]

    def test_resume_runs_them_again_without_an_attempt(self, tmp_path: Path) -> None:
        output_fpath = self._output(tmp_path)
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(materialized_path_for(output_fpath)), output_jsonl_fpath=str(output_fpath)
        )

        pending, *_ = RolloutCollectionHelper()._load_from_cache(config)

        assert [(row[TASK_INDEX_KEY_NAME], row.get(ATTEMPT_INDEX_KEY_NAME)) for row in pending] == [
            (0, 1),
            (1, None),
            (2, None),
        ]


class TestOmittedRowsAndTheLatestAttempt:
    """Review of #5081: readers pick a rollout's latest execution before setting record_omitted_rollouts rows aside.

    Task 0 failed in the judge and was then interrupted on retry: the interrupted attempt is its latest execution,
    so the old judge failure must not count again and the rollout is missing. Task 1 failed in the judge and its
    retry was never started: that row is no execution, so the judge failure still stands. Task 2 is a row ATIF
    reverification writes today (`_ng_no_persist`, `kill_shaped`, no omission marker), which keeps being counted.
    """

    @staticmethod
    def _output(tmp_path: Path) -> Path:
        output_fpath = tmp_path / "rollouts.jsonl"
        output_fpath.write_bytes(b"")
        materialized_path_for(output_fpath).write_bytes(
            b"".join(orjson.dumps(failing_row(task)) + b"\n" for task in range(3))
        )
        judge_failed = lambda task: {**failing_row(task), NG_FAILURE_CLASS_KEY: "judge_failed"}
        omitted = {NG_NO_PERSIST_KEY: True, NG_OMITTED_ROLLOUT_KEY: True}
        rows = [
            judge_failed(0),
            {**failing_row(0), **omitted, NG_FAILURE_CLASS_KEY: KILL_SHAPED},
            judge_failed(1),
            {**failing_row(1), **omitted, NG_DISPATCH_DRAINED_KEY: True, NG_FAILURE_CLASS_KEY: CANCELLED},
            {**failing_row(2), NG_NO_PERSIST_KEY: True, NG_FAILURE_CLASS_KEY: KILL_SHAPED},
        ]
        _failures_path_for(output_fpath).write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
        return output_fpath

    def test_scoring(self, tmp_path: Path) -> None:
        output_fpath = self._output(tmp_path)
        sidecar = [_failures_path_for(output_fpath)]

        counted = _failure_rows_counted_as_zero(sidecar, ["judge_failed", KILL_SHAPED], set())
        missing = _missing_rollout_rows_counted_as_zero([materialized_path_for(output_fpath)], sidecar, set())

        assert [row[TASK_INDEX_KEY_NAME] for row in counted] == [1, 2]
        assert [row[TASK_INDEX_KEY_NAME] for row in missing] == [0]

    def test_exporter_metrics(self, tmp_path: Path) -> None:
        identity = lambda row: (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME])

        metrics = _failure_export_metrics([_failures_path_for(self._output(tmp_path))], identity, set())

        assert metrics["retries/attempts"] == 3
        assert {k: v for k, v in metrics.items() if k.startswith("coverage/failed/")} == {
            "coverage/failed/judge_failed": 1,
            f"coverage/failed/{KILL_SHAPED}": 1,
        }

    def test_run_health(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_health import _rollout_accounting

        accounting = _rollout_accounting(
            set(), [self._output(tmp_path)], limits=RunHealthLimits(), limits_source="config", duplicated=0
        )

        assert accounting["failed"]["by_class"] == {"judge_failed": 1, KILL_SHAPED: 1}
        assert (accounting["expected"], accounting["missing"]) == (3, 1)

    def test_rollout_compare(self, tmp_path: Path) -> None:
        from nemo_gym.eval.rollout_compare.rows import load_rollouts

        assert [row[TASK_INDEX_KEY_NAME] for row in load_rollouts(self._output(tmp_path))] == [1, 2]


def test_episode_record_carries_the_failure_kind_into_the_sidecar_row() -> None:
    """An Environment Server's failure kind (Harbor's ``harbor:task_deadline``) reaches the sidecar row as it left
    the wire, under the key the metrics label reads; a failure that names no kind adds no key."""
    import nemo_gym.rollouts.rollout_collection as rollout_collection
    from nemo_gym.core.failure_records import EpisodeFailure

    failure = EpisodeFailure(
        failure_reason="Episode exceeded the time budget",
        terminal=False,
        failure_kind="harbor:task_deadline",
        stage="agent",
    )
    reply = {
        "episode_id": {"rollout_id": "r", "attempt": 0},
        "task_id": {"taskset": "ds", "task_id": "a"},
        "failure": failure.model_dump(mode="json"),
    }
    record = rollout_collection._episode_record(reply)
    assert record["failure_kind"] == "harbor:task_deadline" and record["_ng_failure_stage"] == "agent"
    assert record[NG_TERMINAL_KEY] is False
    assert rollout_collection._metric_failure_kind(record["failure_kind"]) == "harbor:task_deadline"
    # Not a scored field: the metric-input copy of the row drops it with the other diagnostics.
    assert "failure_kind" not in rollout_collection._counted_failure_row(record)
    plain = rollout_collection._episode_record(reply | {"failure": {"failure_reason": "bad task", "terminal": True}})
    assert "failure_kind" not in plain and not any(key.endswith("_step") for key in plain)


_FINAL_ZERO = {
    NG_FAILURE_CLASS_KEY: "agent_run_error",
    NG_TERMINAL_KEY: True,
    NG_FAILURE_COUNTS_AS_ZERO_KEY: True,
    "failure_kind": "model_transport_error",
}


class TestCompletionCountsFinalZeros:
    """A rollout the producer settled as a final zero is done; failures resume may still run are not."""

    @staticmethod
    def _sidecar(tmp_path: Path, rows: list[dict]) -> Path:
        path = tmp_path / "output_failures.jsonl"
        path.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
        return path

    def test_only_final_marked_latest_rows_of_unscored_rollouts_are_selected(self, tmp_path: Path) -> None:
        key = lambda task: {TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: 0}
        sidecar = self._sidecar(
            tmp_path,
            [
                {**key(0), **_FINAL_ZERO},  # settled
                {
                    **key(1),
                    NG_FAILURE_CLASS_KEY: "judge_failed",
                    "reward": 0.0,
                },  # judge failure: resume or reverify runs it
                {**key(2), NG_FAILURE_CLASS_KEY: "agent_run_error"},  # retryable infrastructure failure
                {**key(3), **_FINAL_ZERO, NG_TERMINAL_KEY: False},  # marked but not final
                {**key(4), **_FINAL_ZERO},
                {**key(4), NG_FAILURE_CLASS_KEY: "kill_shaped", NG_OMITTED_ROLLOUT_KEY: True},  # a later interruption
                {**key(5), **_FINAL_ZERO},  # landed later in the main file
                {**key(6), **_FINAL_ZERO},
                {**key(6), **_FINAL_ZERO},  # recorded twice, one rollout
                {**key(7), **_FINAL_ZERO, NG_FAILURE_CLASS_KEY: "timeout_exceeded"},
            ],
        )

        def selected(*, retry_terminal_timeouts: bool) -> list[int]:
            rows = _final_zero_failure_rows([sidecar], {(5, 0)}, retry_terminal_timeouts=retry_terminal_timeouts)
            return sorted(row[TASK_INDEX_KEY_NAME] for row in rows)

        assert selected(retry_terminal_timeouts=False) == [0, 6, 7]
        # Under the timeout retry contract a terminal timeout runs again, so it is not settled.
        assert selected(retry_terminal_timeouts=True) == [0, 6]

    @pytest.mark.parametrize(
        ("final_zero_rows", "completed"),
        [
            pytest.param([], 2, id="none"),
            pytest.param([{TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0, **_FINAL_ZERO}], 3, id="final-zero"),
            pytest.param(
                [{TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "judge_failed"}],
                2,
                id="unmarked",
            ),
        ],
    )
    def test_the_gate_counts_final_zero_rows_once(self, final_zero_rows: list[dict], completed: int) -> None:
        config = RolloutCollectionConfig(
            input_jsonl_fpath="in.jsonl", output_jsonl_fpath="out.jsonl", require_complete=True
        )
        results = [{TASK_INDEX_KEY_NAME: t, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0} for t in (0, 1)]

        if completed == 3:
            config.check_completion(
                expected=3, results=results, final_zero_rows=final_zero_rows * 2, retryable=False, made_progress=True
            )
            # Each distinct identity completes once: a repeated final zero, a final zero for a rollout that also
            # scored, and a repeated scored row add no sample.
            also_scored = [{TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, **_FINAL_ZERO}]
            for rows, zeros in (
                (results, final_zero_rows * 2),
                (results, final_zero_rows + also_scored),
                (results + results[:1], final_zero_rows),
            ):
                with pytest.raises(RuntimeError, match="EVAL FAILED: 3/4 samples completed"):
                    config.check_completion(
                        expected=4, results=rows, final_zero_rows=zeros, retryable=False, made_progress=True
                    )
        else:
            with pytest.raises(RuntimeError, match=f"EVAL FAILED: {completed}/3 samples completed"):
                config.check_completion(
                    expected=3, results=results, final_zero_rows=final_zero_rows, retryable=False, made_progress=True
                )

    @pytest.mark.parametrize(
        ("third", "count_classes", "outcome"),
        [
            pytest.param(_FINAL_ZERO, [], None, id="final-zero-completes"),
            pytest.param(
                {NG_FAILURE_CLASS_KEY: "judge_failed", "reward": 0.0}, [], "2/3", id="judge-failure-stays-missing"
            ),
            pytest.param(
                {NG_FAILURE_CLASS_KEY: "agent_run_error"},
                ["agent_run_error"],
                "2/3",
                id="metrics-only-count-stays-missing",
            ),
            pytest.param({**_FINAL_ZERO, NG_TERMINAL_KEY: False}, [], "2/3", id="marked-not-final-stays-missing"),
        ],
    )
    @pytest.mark.parametrize("retain_results_in_memory", [False, True])
    @pytest.mark.parametrize("disable_aggregation", [False, True])
    async def test_require_complete_with_a_third_rollout_that_failed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        empty_global_config: MagicMock,
        third,
        count_classes,
        outcome,
        retain_results_in_memory: bool,
        disable_aggregation: bool,
    ) -> None:
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                + "\n"
                for i in range(3)
            )
        )
        aggregated: dict = {}
        dispatched = []

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            if url_path == "/run":
                dispatched.append(json["x"])
                return FakeResponse(200, dict(third) if json["x"] == 2 else {"reward": 1.0, "response": {"usage": {}}})
            aggregated["rows"] = [dict(r) for r in json.verify_responses]
            return FakeResponse(200, compute_aggregate_metrics(aggregated["rows"]).model_dump())

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(input_jsonl_fpath),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            disable_health_check=True,
            require_complete=True,
            count_failure_classes_as_zero=count_classes,
            retain_results_in_memory=retain_results_in_memory,
            disable_aggregation=disable_aggregation,
        )

        if outcome is None:
            await RolloutCollectionHelper().run_from_config(config)
        else:
            with pytest.raises(RuntimeError, match=f"EVAL FAILED: {outcome} samples completed"):
                await RolloutCollectionHelper().run_from_config(config)

        if outcome is None and not disable_aggregation:
            # The final zero and the metrics-only count enter the score, a judge failure does not.
            counted_zero = (
                third.get(NG_FAILURE_COUNTS_AS_ZERO_KEY) is True or third[NG_FAILURE_CLASS_KEY] in count_classes
            )
            assert len(aggregated["rows"]) == (3 if counted_zero else 2)
        else:
            # A rejected strict run or disabled aggregation publishes no score.
            assert "rows" not in aggregated
            assert not (tmp_path / "output_aggregate_metrics.json").exists()

        [failure] = [
            orjson.loads(line)
            for line in _failures_path_for(Path(config.output_jsonl_fpath)).read_bytes().splitlines()
        ]
        # The store saves the canonical class and keeps the producer's routing class as its alias, so class selectors
        # still match; the producer's marker and finality are saved as given.
        from nemo_gym.rollouts.rollout_recovery import matches_failure_class

        assert matches_failure_class(failure, {third[NG_FAILURE_CLASS_KEY]}) and failure[TASK_INDEX_KEY_NAME] == 2
        assert failure.get(NG_FAILURE_COUNTS_AS_ZERO_KEY) is third.get(NG_FAILURE_COUNTS_AS_ZERO_KEY)
        assert bool(failure.get(NG_TERMINAL_KEY)) is bool(third.get(NG_TERMINAL_KEY))

        if outcome is None:
            # Final zeros complete fresh and resumed collection without spending another attempt.
            persisted_path = Path(config.output_jsonl_fpath)
            failures_path = _failures_path_for(persisted_path)
            before = (persisted_path.read_bytes(), failures_path.read_bytes())
            await RolloutCollectionHelper().run_from_config(config.model_copy(update={"resume_from_cache": True}))
            assert sorted(dispatched) == [0, 1, 2]
            assert (persisted_path.read_bytes(), failures_path.read_bytes()) == before


class TestUnroutedRunFailure:
    """route_failures_to_sidecar off: the failed /run still ends the run, after a row no reader counts records it."""

    @staticmethod
    def _input(tmp_path: Path, n: int) -> Path:
        input_jsonl_fpath = tmp_path / "input.jsonl"
        input_jsonl_fpath.write_text(
            "".join(
                json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i})
                + "\n"
                for i in range(n)
            )
        )
        return input_jsonl_fpath

    @staticmethod
    def _install(monkeypatch: pytest.MonkeyPatch, failure: BaseException) -> Counter:
        """Row x=1 fails with ``failure``: raised by the body read for a cut-off body, else by the call."""
        runs: Counter = Counter()
        cut_off = isinstance(failure, ClientPayloadError)

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            assert url_path == "/run", url_path
            runs[json["x"]] += 1
            if json["x"] == 1 and not cut_off:
                raise failure
            return FakeResponse(200, None if json["x"] == 1 else {"reward": 1.0, "response": {"usage": {}}})

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        read_body = nemo_gym.rollouts.rollout_collection.get_response_json

        async def get_response_json(response: FakeResponse):
            if cut_off and response.payload is None:
                raise failure
            return await read_body(response)

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_response_json", get_response_json)
        return runs

    def _config(self, tmp_path: Path, n: int, **kwargs) -> RolloutCollectionConfig:
        kwargs.setdefault("dispatch_reservation_interval_s", 0.0)
        return RolloutCollectionConfig(
            input_jsonl_fpath=str(self._input(tmp_path, n)),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            num_samples_in_parallel=1,
            disable_health_check=True,
            **kwargs,
        )

    @pytest.mark.parametrize(
        ("failure", "status"),
        [
            pytest.param(ClientPayloadError("Response payload is not completed"), 200, id="body-cut-off-after-200"),
            pytest.param(http_error(500, "agent handler raised"), 500, id="agent-500"),
        ],
    )
    async def test_the_failed_run_is_recorded_before_the_same_error_ends_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, failure, status
    ) -> None:
        runs = self._install(monkeypatch, failure)
        config = self._config(tmp_path, 3, require_complete=True)

        with pytest.raises(type(failure)) as raised:
            await RolloutCollectionHelper().run_from_config(config)

        # Still fail-fast with the original error; the failed row was sent once and nothing was resent.
        assert raised.value is failure
        assert runs[1] == 1 and runs[2] <= 1
        output = Path(config.output_jsonl_fpath)
        assert [orjson.loads(line)[TASK_INDEX_KEY_NAME] for line in output.read_bytes().splitlines()] == [0]
        [row] = [orjson.loads(line) for line in _failures_path_for(output).read_bytes().splitlines()]
        assert (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME], row[AGENT_REF_KEY_NAME]) == (
            1,
            0,
            {"name": "my_agent"},
        )
        assert is_omitted_rollout_row(row) and row[NG_FAILURE_CLASS_KEY] == AGENT_RUN_ERROR_FAILURE_CLASS
        assert row[NG_UNROUTED_RUN_ERROR_KEY] is True and NG_DISPATCH_DRAINED_KEY not in row
        assert row["_ng_failure_http_status"] == status and row["_ng_failure_type"] == type(failure).__name__
        # The run store stamps every dispatched outcome with the run's saved cap; the evidence still spends none of it.
        from nemo_gym.rollouts.rollout_store import RolloutStore

        assert row[NG_FAILURE_MAX_ATTEMPTS_KEY] == RolloutStore.read(output).manifest.max_rollout_attempts
        assert RolloutStore.read(output).coverage()["counted_failures"] == 0
        assert "reward" not in row and "response" not in row
        # The canonical report names the collection's own failure, caused by the dispatch error.
        failure_event = row["_ng_failure_events"][row["_ng_failure_id"]]
        assert (failure_event["boundary"], failure_event["operation"]) == ("collection", "collection.run")
        assert failure_event["foreign_error"]["exception_type"].endswith(type(failure).__name__)

    async def test_resume_and_scoring_do_not_count_the_record(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        self._install(monkeypatch, ClientPayloadError("Response payload is not completed"))
        # Interval 0 reserves x=2 before the x=1 failure ends the run. At a nonzero interval x=2 may still be waiting
        # for its reservation then and is never reserved, which is correct: its request was never sent.
        config = self._config(tmp_path, 3, dispatch_reservation_interval_s=0.0)
        with pytest.raises(ClientPayloadError):
            await RolloutCollectionHelper().run_from_config(config)

        dispatched, *_ = RolloutCollectionHelper()._load_from_cache(
            config.model_copy(update={"resume_from_cache": True})
        )

        # The scored row stays done. The possibly delivered request cannot run again; the untouched input can.
        # Both reservations remain recorded, and the diagnostic debits no failure budget.
        assert {row["x"]: row.get(ATTEMPT_INDEX_KEY_NAME) for row in dispatched} == {2: 1}
        output = Path(config.output_jsonl_fpath)
        from nemo_gym.rollouts.rollout_store import RolloutStore

        assert RolloutStore.read(output).coverage()["counted_failures"] == 0
        assert (
            _failure_rows_counted_as_zero([_failures_path_for(output)], [AGENT_RUN_ERROR_FAILURE_CLASS], {(0, 0)})
            == []
        )

    async def test_the_record_leaves_an_older_provider_failure_standing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock
    ) -> None:
        """Task 1 failed in the provider, then its resumed /run is cut off with routing off. The kept
        evidence must not replace the provider failure: with provider_unavailable counted the rewards stay [1, 0], not [1]."""
        from nemo_gym.eval.rollout_compare.rows import load_rollouts
        from nemo_gym.rollouts.rollout_health import _rollout_accounting

        failure = ClientPayloadError("Response payload is not completed")
        cut_off = asyncio.Event()

        async def post(server_name: str, url_path: str, json: dict, **kwargs):
            assert url_path == "/run", url_path
            if json["x"] == 0:
                return FakeResponse(200, {"reward": 1.0, "response": {"usage": {}}})
            if cut_off.is_set():
                return FakeResponse(200, None)
            return FakeResponse(
                200, {"reward": 0.0, "response": {"usage": {}}, NG_FAILURE_CLASS_KEY: "provider_unavailable"}
            )

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        read_body = nemo_gym.rollouts.rollout_collection.get_response_json

        async def get_response_json(response: FakeResponse):
            if response.payload is None:
                raise failure
            return await read_body(response)

        monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "get_response_json", get_response_json)
        config = self._config(tmp_path, 2, disable_aggregation=True)
        await RolloutCollectionHelper().run_from_config(config.model_copy(update={"route_failures_to_sidecar": True}))
        cut_off.set()
        resumed = config.model_copy(update={"resume_from_cache": True})
        with pytest.raises(ClientPayloadError) as raised:
            await RolloutCollectionHelper().run_from_config(resumed)
        assert raised.value is failure

        output = Path(config.output_jsonl_fpath)
        sidecar = _failures_path_for(output)
        prior_failure, evidence = [orjson.loads(line) for line in sidecar.read_bytes().splitlines()]
        assert (
            prior_failure[TASK_INDEX_KEY_NAME],
            prior_failure[NG_FAILURE_CLASS_KEY],
            is_omitted_rollout_row(prior_failure),
        ) == (
            1,
            "provider_unavailable",
            False,
        )
        assert evidence[TASK_INDEX_KEY_NAME] == 1 and evidence[NG_UNROUTED_RUN_ERROR_KEY] is True
        # Scoring: the rewards the aggregation receives, and no missing zero for a rollout that has a failure.
        [scored] = [orjson.loads(line) for line in output.read_bytes().splitlines()]
        counted = _failure_rows_counted_as_zero([sidecar], ["provider_unavailable"], {(0, 0)})
        assert [scored["reward"]] + [row["reward"] for row in counted] == [1.0, 0.0]
        assert _missing_rollout_rows_counted_as_zero([materialized_path_for(output)], [sidecar], {(0, 0)}) == []
        # Health, comparison and the exporter keep the provider failure; resume still sees one used attempt.
        accounting = _rollout_accounting(
            {(0, 0, 0)},
            [output],
            limits=RunHealthLimits(),
            limits_source="config",
            duplicated=0,
        )
        # The reserved attempt the unrouted error ended has no outcome, so the rollout is currently missing; the
        # earlier provider failure stays history and keeps its debit, but is not selected as the current outcome.
        assert accounting["failed"]["by_class"] == {}
        assert (accounting["expected"], accounting["missing"]) == (2, 1)
        assert [(row[TASK_INDEX_KEY_NAME], bool(row.get("mask_sample"))) for row in load_rollouts(output)] == [
            (0, False),
            (1, True),
        ]
        identity = lambda row: (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME])
        metrics = _failure_export_metrics([sidecar], identity, {(0, 0)})
        assert (metrics["retries/attempts"], metrics["coverage/failed/provider_unavailable"]) == (1, 1)
        dispatched, *_ = RolloutCollectionHelper()._load_from_cache(resumed)
        # Attempt 1 may have executed. Keep the older failure's score and debit, but do not dispatch attempt 2.
        assert dispatched == []
        from nemo_gym.rollouts.rollout_store import RolloutStore

        store = RolloutStore.read(output)
        assert store.manifest.next_attempt["1-0"] == 2
        assert store.coverage()["counted_failures"] == 1

    @pytest.mark.parametrize("failure", [asyncio.CancelledError(), ValueError("not a dispatch failure")])
    async def test_cancellation_and_other_errors_are_neither_recorded_nor_resent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_global_config: MagicMock, failure
    ) -> None:
        runs = self._install(monkeypatch, failure)
        config = self._config(tmp_path, 3)

        with pytest.raises(type(failure)):
            await RolloutCollectionHelper().run_from_config(config)

        assert runs[1] == 1
        failures = _failures_path_for(Path(config.output_jsonl_fpath))
        assert not failures.exists() or failures.read_bytes() == b""

    async def test_run_examples_callers_still_get_the_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._install(monkeypatch, ClientPayloadError("Response payload is not completed"))

        with pytest.raises(ClientPayloadError):
            await next(RolloutCollectionHelper().run_examples([{**failing_row(1), "x": 1}]))


class TestUnroutedRunErrorRowsAndTheLatestAttempt:
    """Review of #5243: every reader skips the evidence of an unrouted failed /run before it picks the latest attempt.

    Task 0 failed in the judge, then its /run failed with routing off: the judge failure stands. Task 1 has only that
    evidence: it is missing and used no attempt. Task 2's evidence is followed by a real interruption, which still
    hides its judge failure. Task 3's evidence is followed by a newer judge failure, which stands as its one attempt.
    """

    @staticmethod
    def _output(tmp_path: Path) -> Path:
        from nemo_gym.rollouts.omitted_rollouts import omitted_rollout_record

        output_fpath = tmp_path / "rollouts.jsonl"
        output_fpath.write_bytes(b"")
        materialized_path_for(output_fpath).write_bytes(
            b"".join(orjson.dumps(failing_row(task)) + b"\n" for task in range(4))
        )
        judge_failed = lambda task: {**failing_row(task), NG_FAILURE_CLASS_KEY: "judge_failed"}
        evidence = lambda task: (
            omitted_rollout_record({**failing_row(task), NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS})
            | {NG_UNROUTED_RUN_ERROR_KEY: True}
        )
        interrupted = {NG_NO_PERSIST_KEY: True, NG_OMITTED_ROLLOUT_KEY: True, NG_FAILURE_CLASS_KEY: KILL_SHAPED}
        rows = [
            judge_failed(0),
            evidence(0),
            evidence(1),
            judge_failed(2),
            evidence(2),
            {**failing_row(2), **interrupted},
            evidence(3),
            judge_failed(3),
        ]
        _failures_path_for(output_fpath).write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
        return output_fpath

    def test_scoring(self, tmp_path: Path) -> None:
        output_fpath = self._output(tmp_path)
        sidecar = [_failures_path_for(output_fpath)]

        # Naming the evidence's own class still counts no evidence row.
        wanted = ["judge_failed", KILL_SHAPED, AGENT_RUN_ERROR_FAILURE_CLASS]
        counted = _failure_rows_counted_as_zero(sidecar, wanted, set())
        missing = _missing_rollout_rows_counted_as_zero([materialized_path_for(output_fpath)], sidecar, set())

        assert [(row[TASK_INDEX_KEY_NAME], row["reward"]) for row in counted] == [(0, 0.0), (3, 0.0)]
        assert [row[TASK_INDEX_KEY_NAME] for row in missing] == [1, 2]

    def test_exporter_metrics(self, tmp_path: Path) -> None:
        identity = lambda row: (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME])

        metrics = _failure_export_metrics([_failures_path_for(self._output(tmp_path))], identity, set())

        assert metrics["retries/attempts"] == 3
        assert {k: v for k, v in metrics.items() if k.startswith("coverage/failed/")} == {
            "coverage/failed/judge_failed": 2
        }

    def test_run_health(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_health import _rollout_accounting

        accounting = _rollout_accounting(
            set(),
            [self._output(tmp_path)],
            limits=RunHealthLimits(),
            limits_source="config",
            duplicated=0,
        )

        assert accounting["failed"]["by_class"] == {"judge_failed": 2}
        assert (accounting["expected"], accounting["missing"]) == (4, 2)

    def test_rollout_compare(self, tmp_path: Path) -> None:
        from nemo_gym.eval.rollout_compare.rows import load_rollouts

        assert [row[TASK_INDEX_KEY_NAME] for row in load_rollouts(self._output(tmp_path))] == [0, 3]


def test_unrouted_run_error_evidence_neither_hides_nor_settles_a_final_zero(tmp_path: Path) -> None:
    """Merge of #5243 into #5245: the kept evidence of a failed /run is skipped before the latest row is picked."""
    from nemo_gym.rollouts.omitted_rollouts import omitted_rollout_record

    key = lambda task: {TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: 0}
    # Even evidence that carries the final-zero marks is no outcome.
    evidence = lambda task: omitted_rollout_record({**key(task), **_FINAL_ZERO}) | {NG_UNROUTED_RUN_ERROR_KEY: True}
    sidecar = tmp_path / "output_failures.jsonl"
    rows = [
        {**key(0), **_FINAL_ZERO},
        evidence(0),  # a final zero, then evidence: still settled
        evidence(1),  # evidence alone: missing
        {**key(2), NG_FAILURE_CLASS_KEY: "judge_failed", "reward": 0.0},
        evidence(2),  # a judge failure, then evidence: the judge failure stands and is not settled
    ]
    sidecar.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))

    final_zero_rows = _final_zero_failure_rows([sidecar], set(), retry_terminal_timeouts=False)
    assert [row[TASK_INDEX_KEY_NAME] for row in final_zero_rows] == [0]
    counted = _failure_rows_counted_as_zero([sidecar], ["judge_failed"], set())
    assert [(row[TASK_INDEX_KEY_NAME], row["reward"]) for row in counted] == [(0, 0.0), (2, 0.0)]
    config = RolloutCollectionConfig(
        input_jsonl_fpath="in.jsonl", output_jsonl_fpath="out.jsonl", require_complete=True
    )
    with pytest.raises(RuntimeError, match="EVAL FAILED: 1/3 samples completed"):
        config.check_completion(
            expected=3, results=[], final_zero_rows=final_zero_rows, retryable=False, made_progress=True
        )


@pytest.mark.parametrize("with_policy", [False, True])
def test_fallback_excludes_verifier_calls_with_conflicting_agent_ownership(with_policy):
    call_ids = ["policy", "judge"] if with_policy else ["judge"]
    agent_refs = [{"model_call_id": call_id} for call_id in call_ids]
    judge_ref = {"model_call_id": "judge"}
    result = {
        "ng_agent_observations": {
            "source": "harness",
            "records": [{"kind": "agent_invocation", "invocation_id": "agent", "model_calls": agent_refs}],
        },
        "ng_verifier_invocations": [{"invocation_id": "verify", "model_calls": [judge_ref]}],
        "ng_model_call_capture": {
            "calls": [
                {
                    "model_call_id": call_id,
                    "model_ref": {"type": "responses_api_models", "name": call_id},
                    # Response IDs are scoped to their model server.
                    "response_id": "shared-id",
                    "status_code": 200,
                    "request": {"input": call_id},
                    "response": {"id": "shared-id", "output": []},
                }
                for call_id in call_ids
            ]
        },
    }
    trajectory = _build_trajectory_record({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}, result)
    assert [ref.model_call_id for turn in trajectory.turns for ref in turn.model_calls] == (
        ["policy"] if with_policy else []
    )
    assert [call.model_call_id for call in trajectory.model_calls] == call_ids
    # Do not repair conflicting ownership silently: the checker must still see both claims.
    assert [ref.model_call_id for ref in trajectory.invocations[0].model_calls] == call_ids
    assert trajectory.verifier_invocations[0].model_calls[0].model_dump(exclude_none=True) == judge_ref


async def test_review_provenance_skipped_metadata_does_not_prevent_dispatch(
    tmp_path: Path, empty_global_config, caplog
) -> None:
    from nemo_gym.utils.path_utils import provenance_path_for

    source = tmp_path / "input.jsonl"
    source.write_bytes(b'{"agent_ref":{"name":"a"},"responses_create_params":{"input":[],"metadata":"secret"}}\n')
    output = tmp_path / "rollouts.jsonl"
    dispatched = []

    class Helper(RolloutCollectionHelper):
        def _run_examples_with_metadata(self, examples, *args, **kwargs):
            provenance = orjson.loads(provenance_path_for(output).read_bytes())
            assert provenance["status"] == "available"
            assert provenance["input_sampling_rows_skipped"] == 1
            assert provenance["materialized_inputs_sha256"]
            dispatched.extend(examples)
            future = Future()
            future.set_result(_CompletedRollout(row=examples[0], result={"reward": 1.0}, rollout_latency_ms=None))
            return [future]

    await Helper().run_from_config(
        RolloutCollectionConfig(
            input_jsonl_fpath=str(source),
            output_jsonl_fpath=str(output),
            disable_aggregation=True,
            upload_rollouts=False,
        )
    )
    assert len(dispatched) == 1
    assert orjson.loads(output.read_bytes())["reward"] == 1.0
    assert "secret" not in caplog.text


class TestResumeTerminalGateUsesTheLatestAttempt:
    """Resume gates a rollout as sidecar-terminal by its latest row, picked by the rule scoring uses.

    A terminal judge failure followed by a real interrupted attempt (an omitted row without
    the unrouted-/run marker). Scoring left the rollout missing, but resume gated it from the older judge row, so it
    never ran again and require_complete stayed short forever.
    """

    @staticmethod
    def _resume(
        tmp_path: Path, sidecar: list[dict], *, scored: tuple[int, ...] = (0,)
    ) -> tuple[RolloutCollectionConfig, dict]:
        output = tmp_path / "output.jsonl"
        materialized_path_for(output).write_bytes(b"".join(orjson.dumps(failing_row(t)) + b"\n" for t in range(3)))
        output.write_bytes(b"".join(orjson.dumps({**failing_row(t), "reward": 1.0}) + b"\n" for t in scored))
        _failures_path_for(output).write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in sidecar))
        config = RolloutCollectionConfig(
            input_jsonl_fpath="in.jsonl", output_jsonl_fpath=str(output), resume_from_cache=True, require_complete=True
        )
        dispatched, *_ = RolloutCollectionHelper()._load_from_cache(config)
        return config, {row[TASK_INDEX_KEY_NAME]: row.get(ATTEMPT_INDEX_KEY_NAME) for row in dispatched}

    _JUDGE = {NG_FAILURE_CLASS_KEY: "judge_failed", NG_TERMINAL_KEY: True, "reward": 0.0}
    _INTERRUPTED = {NG_OMITTED_ROLLOUT_KEY: True, NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS}

    @pytest.mark.parametrize(
        ("later", "dispatched"),
        [
            # A real interruption supersedes the terminal judge failure: the rollout runs again as its second
            # attempt (the judge failure stays one used attempt; the interruption used none).
            pytest.param(_INTERRUPTED, {1: 1, 2: None}, id="interrupted-supersedes"),
            # The evidence of an unrouted /run is no new outcome: the judge failure stands and stays terminal.
            pytest.param(
                {**_INTERRUPTED, NG_UNROUTED_RUN_ERROR_KEY: True}, {2: None}, id="unrouted-evidence-does-not"
            ),
            # A row the dispatch budget never started is no execution either.
            pytest.param({**_INTERRUPTED, NG_DISPATCH_DRAINED_KEY: True}, {2: None}, id="unstarted-does-not"),
            pytest.param(None, {2: None}, id="judge-failure-alone-stays-terminal"),
        ],
    )
    def test_only_a_real_later_attempt_lifts_the_terminal_gate(self, tmp_path: Path, later, dispatched) -> None:
        judge = {**failing_row(1), **self._JUDGE}
        sidecar = [judge] + ([{**failing_row(1), **later}] if later else [])
        _, got = self._resume(tmp_path, sidecar)
        # Task 0 scored stays done, task 2 (never run) runs as a first attempt.
        assert got == dispatched
        # Scoring agrees: the judge failure is counted exactly when resume still treats it as standing.
        counted = _failure_rows_counted_as_zero(
            [_failures_path_for(tmp_path / "output.jsonl")], ["judge_failed"], {(0, 0)}
        )
        assert [row[TASK_INDEX_KEY_NAME] for row in counted] == ([] if 1 in got else [1])

    def test_the_summary_names_a_judge_failure_left_to_recovery(self, tmp_path: Path, capsys) -> None:
        # A non-terminal judge failure is not run again (verification recovery judges its answer): resume says so.
        judge = {**failing_row(1), NG_FAILURE_CLASS_KEY: "judge_failed", "reward": 0.0}
        _, got = self._resume(tmp_path, [judge])
        assert got == {2: None}
        out = capsys.readouterr().out
        assert "- 1 kept answers, judge failures or unclassified executions → not run again (left to recovery)" in out
        assert "- 0 sidecar-terminal → not retried" in out

    def test_a_final_failure_after_the_interruption_is_terminal_again(self, tmp_path: Path) -> None:
        judge = {**failing_row(1), **self._JUDGE}
        sidecar = [
            judge,
            {**failing_row(1), **self._INTERRUPTED},
            judge,
            {**failing_row(1), **self._INTERRUPTED, NG_UNROUTED_RUN_ERROR_KEY: True},
        ]
        assert self._resume(tmp_path, sidecar)[1] == {2: None}

    def test_the_lifted_rollout_keeps_its_used_attempts_and_cap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "1")
        sidecar = [{**failing_row(1), **self._JUDGE}, {**failing_row(1), **self._INTERRUPTED}]
        # The judge failure used the only attempt: the interruption lifts the terminal gate, not the attempt cap.
        assert self._resume(tmp_path, sidecar)[1] == {2: None}

    def test_the_rerun_completes_the_run_once(self, tmp_path: Path) -> None:
        sidecar = [{**failing_row(1), **self._JUDGE}, {**failing_row(1), **self._INTERRUPTED}]
        config, got = self._resume(tmp_path, sidecar, scored=(0, 2))
        assert got == {1: 1}
        scored = [{**failing_row(t), "reward": 1.0} for t in (0, 2)]
        with pytest.raises(RuntimeError, match="EVAL FAILED: 2/3 samples completed"):
            config.check_completion(expected=3, results=scored, retryable=False, made_progress=True)
        # The rerun scores; a duplicate scored row and the older sidecar rows add no sample and need no new dispatch.
        rerun = scored + [{**failing_row(1), "reward": 0.0}] * 2
        config.check_completion(expected=3, results=rerun, retryable=False, made_progress=True)
        output = Path(config.output_jsonl_fpath)
        output.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rerun))
        assert RolloutCollectionHelper()._load_from_cache(config)[0] == []


@pytest.mark.parametrize(
    ("markers", "accepted"),
    [
        (
            {
                NG_FAILURE_CLASS_KEY: "model_policy_response_timeout",
                NG_TERMINAL_KEY: True,
                "_ng_failure_counts_as_zero": True,
            },
            True,
        ),
        (
            {
                NG_FAILURE_CLASS_KEY: "model_policy_response_timeout",
                NG_TERMINAL_KEY: False,
                "_ng_failure_counts_as_zero": True,
            },
            False,
        ),
        ({"_ng_failure_counts_as_zero": True}, False),
    ],
)
def test_an_episode_result_keeps_only_a_complete_final_zero_marker(markers, accepted) -> None:
    reply = TestEnvironmentServerRouting._episode_identity("a") | {"result": {"response": {"id": "r"}} | markers}
    if not accepted:
        with pytest.raises(ValueError, match="reserved for rollout collection"):
            nemo_gym.rollouts.rollout_collection._episode_record(reply)
        return
    record = nemo_gym.rollouts.rollout_collection._episode_record(reply)
    assert record["_ng_failure_counts_as_zero"] is True and record[NG_TERMINAL_KEY] is True
    assert "reward" not in record


def test_historical_unrouted_diagnostic_does_not_erase_judge_zero(tmp_path):
    """The historical judge-then-unrouted sequence keeps its score denominator without replaying an agent."""
    from nemo_gym.rollouts.omitted_rollouts import omitted_rollout_record
    from nemo_gym.rollouts.rollout_recovery import RunManifest
    from nemo_gym.rollouts.rollout_store import RolloutStore

    rows = [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0} for i in range(2)]
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "rollouts.jsonl"
    manifest = RunManifest.create(source, rows, {}, {}).model_copy(update={"max_rollout_attempts": 3})
    with RolloutStore.start_or_resume(output, lambda: (rows, manifest), resume=False) as store:
        first, second = store.pending()
        store.record_dispatches([first, second])
        store.record_outcome(first | {"reward": 1.0, "response": {}})
        store.record_outcome(second | {NG_FAILURE_CLASS_KEY: "judge_failed"})
        # Import the already-occurring later attempt explicitly, never through automatic pending().
        later = dict(second)
        store.allocate_attempt(later)
        store.record_dispatch(later)
        diagnostic = omitted_rollout_record(later | {NG_FAILURE_CLASS_KEY: "agent_request_failed"})
        store.record_unstarted(diagnostic | {NG_UNROUTED_RUN_ERROR_KEY: True})
    sidecar = _failures_path_for(output)
    failure, evidence = [orjson.loads(line) for line in sidecar.read_bytes().splitlines()]
    assert failure[NG_FAILURE_CLASS_KEY] == "judge_failed"
    assert evidence[NG_UNROUTED_RUN_ERROR_KEY] is True
    counted = _failure_rows_counted_as_zero([sidecar], ["judge_failed"], {(0, 0)})
    assert [1.0] + [row["reward"] for row in counted] == [1.0, 0.0]
    assert _missing_rollout_rows_counted_as_zero([materialized_path_for(output)], [sidecar], {(0, 0)}) == []
    assert RolloutStore.read(output).pending() == []
    assert RolloutStore.read(output).coverage()["counted_failures"] == 1


class TestCollectorTransportDeadline:
    """Collection sets no deadline of its own on /run (the shared client is unbounded), so no transport failure it
    sees is attributed to one: a timeout from a connect sub-limit or elsewhere on the dispatch path, a status and a
    refused connection carry no deadline evidence."""

    @pytest.mark.parametrize(
        "post",
        [
            AsyncMock(return_value=FakeResponse(504)),
            AsyncMock(side_effect=ClientConnectorError(MagicMock(), OSError("connection refused"))),
            AsyncMock(side_effect=asyncio.TimeoutError()),
            AsyncMock(side_effect=ConnectionTimeoutError()),
        ],
        ids=["gateway-timeout-status", "refused", "timeout", "connect-timeout"],
    )
    async def test_a_transport_failure_is_not_a_collector_deadline(
        self, monkeypatch: pytest.MonkeyPatch, post
    ) -> None:
        from nemo_gym.rollouts.health.timeouts import classify_timeout

        install_fake_server_client(monkeypatch, post)
        _, result = await next(RolloutCollectionHelper().run_examples([failing_row()], route_failures_to_sidecar=True))
        assert "timeouts" not in result and classify_timeout(result) is None


class TestEnrichRunResult:
    """``enrich_run_result`` records what ``ng_collect_rollouts`` records, for ``run_examples`` callers."""

    @staticmethod
    def _row(rollout_id: str = "g1_g0_a0") -> dict:
        return {
            "responses_create_params": {"input": []},
            AGENT_REF_KEY_NAME: {"name": "agent"},
            TASK_INDEX_KEY_NAME: 3,
            ROLLOUT_INDEX_KEY_NAME: 1,
            ROLLOUT_ID_KEY_NAME: rollout_id,
        }

    @staticmethod
    def _store_call(capture_dir: Path, rollout_id: str, call_id: str, text: str) -> None:
        from nemo_gym.models.model_call_capture import CaptureStore

        message = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
        CaptureStore(capture_dir).record(
            rollout_id,
            {
                "model_call_id": call_id,
                "dialect": "responses",
                "model_ref": {"type": "responses_api_models", "name": "policy_model"},
                "request": {"input": [{"role": "user", "content": "hi"}]},
                "response": {"id": f"resp-{call_id}", "output": [message], "usage": {"input_tokens": 5}},
                "status_code": 200,
            },
        )

    async def test_merges_every_captured_call_without_touching_reward_or_response(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import enrich_run_result

        self._store_call(tmp_path, "g1_g0_a0", "c1", "first")
        self._store_call(tmp_path, "g1_g0_a0", "c2", "second")
        result = {"response": {"output": [{"type": "message"}]}, "reward": 1.0}

        await enrich_run_result(self._row(), result, capture_dirs=[tmp_path], observability_enabled=True)

        assert result["reward"] == 1.0 and result["response"] == {"output": [{"type": "message"}]}
        assert result[ROLLOUT_ID_KEY_NAME] == "g1_g0_a0"
        assert [call["model_call_id"] for call in result["ng_model_call_capture"]["calls"]] == ["c1", "c2"]
        texts = [
            call["response"]["output"][0]["content"][0]["text"] for call in result["ng_trajectory"]["model_calls"]
        ]
        assert texts == ["first", "second"]

    @staticmethod
    def _run_examples_helper(global_config: dict) -> RolloutCollectionHelper:
        """A helper whose one dispatched row returns an empty response at once."""

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict=global_config)

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                [example] = examples
                future = asyncio.get_running_loop().create_future()
                future.set_result(
                    _CompletedRollout(row=example, result={"response": {"output": []}}, rollout_latency_ms=7.0)
                )
                return iter([future])

        return Helper()

    async def test_run_examples_places_payloads_as_the_global_config_says(self, tmp_path: Path) -> None:
        self._store_call(tmp_path, "g1_g0_a0", "c1", "first")
        config = {
            "observability_enabled": True,
            "model_call_capture_dir": str(tmp_path),
            "model_call_payloads": "reference",
        }

        [enriched] = list(self._run_examples_helper(config).run_examples([self._row()], enrich_results=True))
        _, result = await enriched

        [call] = result["ng_model_call_capture"]["calls"]
        assert "request" not in call and call["payload_ref"]["call_index"] == 0

    async def test_run_examples_refuses_to_delete_captures_its_rows_reference(self, tmp_path: Path) -> None:
        config = {
            "observability_enabled": True,
            "model_call_capture_dir": str(tmp_path),
            "model_call_payloads": "reference",
        }

        with pytest.raises(ValueError, match="model_call_payloads"):
            self._run_examples_helper(config).run_examples(
                [self._row()], enrich_results=True, delete_model_call_capture=True
            )

    async def test_metadata_only_keeps_the_capture_file(self, tmp_path: Path) -> None:
        from nemo_gym.models.model_call_capture import CaptureStore
        from nemo_gym.rollouts.rollout_collection import enrich_run_result

        self._store_call(tmp_path, "g1_g0_a0", "c1", "first")
        result = {"response": {"output": []}, "reward": 0.0}

        await enrich_run_result(
            self._row(), result, capture_dirs=[tmp_path], observability_enabled=True, include_payloads=False
        )

        [call] = result["ng_trajectory"]["model_calls"]
        assert call["model_call_id"] == "c1" and call["request"] is None and call["response"] is None
        assert CaptureStore(tmp_path).path_for("g1_g0_a0").exists(), "the bodies stay in the store"

    async def test_deleting_the_capture_keeps_the_payloads_on_the_record(self, tmp_path: Path, monkeypatch) -> None:
        import threading

        from nemo_gym.models.model_call_capture import CaptureStore
        from nemo_gym.rollouts import rollout_collection

        self._store_call(tmp_path, "g1_g0_a0", "c1", "first")
        path = CaptureStore(tmp_path).path_for("g1_g0_a0")
        result = {"response": {"output": []}, "reward": 0.0}
        gate, deleted = threading.Event(), threading.Event()
        clear = rollout_collection.clear_model_call_capture_after_snapshot

        def held_clear(snapshot) -> None:
            gate.wait(5)
            clear(snapshot)
            deleted.set()

        monkeypatch.setattr(rollout_collection, "clear_model_call_capture_after_snapshot", held_clear)
        await rollout_collection.enrich_run_result(
            self._row(), result, capture_dirs=[tmp_path], observability_enabled=True, delete_capture=True
        )

        # Returned while the deletion is held: it starts as the result is handed back and is not awaited.
        assert path.exists() and not deleted.is_set()
        [call] = result["ng_trajectory"]["model_calls"]
        assert call["response"]["output"][0]["content"][0]["text"] == "first"
        gate.set()
        assert await asyncio.to_thread(deleted.wait, 5)
        assert not path.exists()

    async def test_a_capture_that_cannot_be_opened_is_reported_and_kept(self, tmp_path: Path, monkeypatch) -> None:
        from nemo_gym.models.model_call_capture import CaptureStore
        from nemo_gym.rollouts.rollout_collection import enrich_run_result

        self._store_call(tmp_path, "g1_g0_a0", "c1", "first")

        def unreadable(*_args, **_kwargs):
            raise PermissionError("capture not readable")

        monkeypatch.setattr(CaptureStore, "capture_identity", unreadable)
        monkeypatch.setattr(CaptureStore, "iter_available", unreadable)
        result = {"response": {"output": []}, "reward": 0.0}

        await enrich_run_result(
            self._row(), result, capture_dirs=[tmp_path], observability_enabled=True, delete_capture=True
        )

        assert [gap["code"] for gap in result["ng_model_call_capture"]["gaps"]] == ["model_call_capture_unreadable"]
        assert CaptureStore(tmp_path).path_for("g1_g0_a0").exists()

    async def test_deleting_the_capture_without_payloads_is_refused(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import enrich_run_result

        with pytest.raises(ValueError, match="delete_capture"):
            await enrich_run_result(
                self._row(),
                {"reward": 0.0},
                capture_dirs=[tmp_path],
                observability_enabled=True,
                include_payloads=False,
                delete_capture=True,
            )

    async def test_without_capture_only_identity_is_added(self) -> None:
        from nemo_gym.rollouts.rollout_collection import enrich_run_result

        result = {"response": {"output": []}, "reward": 0.5}

        await enrich_run_result(self._row(), result, capture_dirs=[], observability_enabled=False)

        assert result == {
            "response": {"output": []},
            "reward": 0.5,
            ROLLOUT_ID_KEY_NAME: "g1_g0_a0",
            TASK_INDEX_KEY_NAME: 3,
            ROLLOUT_INDEX_KEY_NAME: 1,
        }

    async def test_a_row_that_names_no_task_gets_its_calls_but_no_guessed_trajectory(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import enrich_run_result

        self._store_call(tmp_path, "g1_g0_a0", "c1", "first")
        row = {AGENT_REF_KEY_NAME: {"name": "agent"}, ROLLOUT_ID_KEY_NAME: "g1_g0_a0"}
        result = {"response": {"output": []}, "reward": 1.0}

        await enrich_run_result(row, result, capture_dirs=[tmp_path], observability_enabled=True)

        assert [call["model_call_id"] for call in result["ng_model_call_capture"]["calls"]] == ["c1"]
        assert "ng_trajectory" not in result

    @pytest.mark.parametrize(
        ("evidence", "joined"),
        [
            pytest.param({}, False, id="no evidence: nothing to join"),
            pytest.param({"ng_agent_observations": {"source": "harness", "records": []}}, True, id="agent evidence"),
        ],
    )
    async def test_an_interrupted_try_joins_its_calls_only_with_agent_evidence(
        self, tmp_path: Path, evidence: dict, joined: bool
    ) -> None:
        from nemo_gym.rollouts.rollout_collection import enrich_run_result

        self._store_call(tmp_path, "g1_g0_a0", "c1", "before the kill")
        result = {NG_FAILURE_CLASS_KEY: "kill_shaped", NG_NO_PERSIST_KEY: True, **evidence}

        await enrich_run_result(self._row(), result, capture_dirs=[tmp_path], observability_enabled=True)

        calls = [call["model_call_id"] for call in (result.get("ng_model_call_capture") or {}).get("calls", [])]
        assert calls == (["c1"] if joined else [])
        assert result[NG_FAILURE_CLASS_KEY] == "kill_shaped" and result[NG_NO_PERSIST_KEY] is True

    async def test_a_row_that_never_started_is_not_joined_to_calls(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import enrich_run_result

        self._store_call(tmp_path, "g1_g0_a0", "c1", "an earlier attempt")
        result = {NG_FAILURE_CLASS_KEY: "cancelled", NG_DISPATCH_DRAINED_KEY: True, NG_NO_PERSIST_KEY: True}

        await enrich_run_result(self._row(), result, capture_dirs=[tmp_path], observability_enabled=True)

        assert "ng_model_call_capture" not in result and "ng_trajectory" not in result

    async def test_run_examples_enriches_only_when_asked(self, tmp_path: Path) -> None:
        self._store_call(tmp_path, "g1_g0_a0", "c1", "first")
        global_config = {"observability_enabled": True, "model_call_capture_dir": str(tmp_path)}

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict=global_config)

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                [example] = examples
                future = Future()
                future.set_result(
                    _CompletedRollout(row=example, result={"response": {"output": []}}, rollout_latency_ms=7.0)
                )
                return iter([future])

        [plain] = list(Helper().run_examples([self._row()]))
        _, plain_result = await plain
        assert plain_result == {"response": {"output": []}}

        [enriched] = list(Helper().run_examples([self._row()], enrich_results=True))
        _, enriched_result = await enriched
        assert [call["model_call_id"] for call in enriched_result["ng_model_call_capture"]["calls"]] == ["c1"]
        assert enriched_result[ROLLOUT_ID_KEY_NAME] == "g1_g0_a0"

        with pytest.raises(ValueError, match="delete_model_call_capture"):
            Helper().run_examples(
                [self._row()],
                enrich_results=True,
                include_model_call_payloads=False,
                delete_model_call_capture=True,
            )

    async def test_the_capture_is_kept_when_its_writes_did_not_drain(self, tmp_path: Path, monkeypatch) -> None:
        import nemo_gym.rollouts.rollout_collection as rollout_collection
        from nemo_gym.models.model_call_capture import CaptureStore

        self._store_call(tmp_path, "g1_g0_a0", "c1", "first")

        async def not_quiesced(*args, **kwargs) -> bool:
            return False

        monkeypatch.setattr(rollout_collection, "await_model_call_capture_quiescence", not_quiesced)
        result = {"response": {"output": []}, "reward": 0.0}

        await rollout_collection.enrich_run_result(
            self._row(), result, capture_dirs=[tmp_path], observability_enabled=True, delete_capture=True
        )

        assert CaptureStore(tmp_path).path_for("g1_g0_a0").exists(), "a pending write may still land"

    async def test_the_capture_is_kept_when_a_record_could_not_be_read(self, tmp_path: Path) -> None:
        from nemo_gym.models.model_call_capture import CaptureStore
        from nemo_gym.rollouts.rollout_collection import enrich_run_result

        self._store_call(tmp_path, "g1_g0_a0", "c1", "first")
        path = CaptureStore(tmp_path).path_for("g1_g0_a0")
        path.write_text(path.read_text() + "not json\n")
        result = {"response": {"output": []}, "reward": 0.0}

        await enrich_run_result(
            self._row(), result, capture_dirs=[tmp_path], observability_enabled=True, delete_capture=True
        )

        assert result["ng_model_call_capture"].get("gaps")
        assert path.exists(), "an unreadable record stays in the store"

    async def test_an_explicit_task_id_names_the_trajectory_without_a_task_index(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import enrich_run_result

        self._store_call(tmp_path, "g1_g0_a0", "c1", "first")
        row = {AGENT_REF_KEY_NAME: {"name": "agent"}, ROLLOUT_ID_KEY_NAME: "g1_g0_a0", "task_id": "swe-123"}
        result = {"response": {"output": []}, "reward": 1.0}

        await enrich_run_result(row, result, capture_dirs=[tmp_path], observability_enabled=True)

        assert result["ng_trajectory"]["task_id"] == "swe-123"

    async def test_an_episode_reply_is_enriched_through_its_record_and_keeps_its_shape(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _enrich_returned_result

        self._store_call(tmp_path, "g1_g0_a0", "c1", "first")
        row = {
            "task_id": {"taskset": "swe_pro", "task_id": "instance"},
            "task_input": {"responses_create_params": {"input": "fix it"}},
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
            ROLLOUT_ID_KEY_NAME: "g1_g0_a0",
        }
        reply = {
            "episode_id": {"rollout_id": "g1_g0_a0", "attempt": 0},
            "task_id": {"taskset": "swe_pro", "task_id": "instance"},
            "result": {"reward": 1.0},
        }

        await _enrich_returned_result(row, reply, None, capture_dirs=[tmp_path], observability_enabled=True)

        assert reply["result"] == {"reward": 1.0} and reply["episode_id"]["rollout_id"] == "g1_g0_a0"
        assert [call["model_call_id"] for call in reply["ng_model_call_capture"]["calls"]] == ["c1"]

    async def test_drained_results_are_enriched_too(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RowResultIterator

        self._store_call(tmp_path, "g1_g0_a0", "c1", "first")
        done = Future()
        done.set_result(
            _CompletedRollout(row=self._row(), result={"response": {"output": []}}, rollout_latency_ms=1.0)
        )

        class Completions:
            async def aclose_and_drain(self):
                return [done]

        seen = []

        async def enrich(completed) -> None:
            seen.append(completed.row[ROLLOUT_ID_KEY_NAME])
            completed.result["enriched"] = True

        [outcome] = await _RowResultIterator(Completions(), enrich=enrich).aclose_and_drain()
        _, result = await outcome
        assert seen == ["g1_g0_a0"] and result["enriched"] is True

    async def test_a_retried_episode_reply_keeps_its_attempt(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _enrich_returned_result

        row = {
            "task_id": {"taskset": "swe_pro", "task_id": "instance"},
            "task_input": {"responses_create_params": {"input": "fix it"}},
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
            ATTEMPT_INDEX_KEY_NAME: 2,
        }
        reply = {
            "episode_id": {"rollout_id": "0-0", "attempt": 2},
            "task_id": {"taskset": "swe_pro", "task_id": "instance"},
            "result": {"reward": 1.0},
        }

        await _enrich_returned_result(row, reply, None, capture_dirs=[], observability_enabled=False)

        assert reply[ATTEMPT_INDEX_KEY_NAME] == 2

    async def test_enrichment_returns_the_typed_failure_record_for_a_failed_run(self, monkeypatch) -> None:
        """Through the real dispatcher: with enrichment a judge failure is the typed record, not the legacy dict."""
        from nemo_gym.rollouts.rollout_outcomes import RolloutFailureRecord

        judge_failed = {
            NG_FAILURE_CLASS_KEY: "judge_failed",
            "failure_kind": "judge_failed",
            "failure_reason": "judge unavailable",
            "reward": 0.0,
            "response": {"output": []},
        }

        async def post(*args, **kwargs):
            return FakeResponse(200, dict(judge_failed))

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        _, typed = await next(
            RolloutCollectionHelper().run_examples(
                [failing_row()], route_failures_to_sidecar=True, enrich_results=True
            )
        )
        assert isinstance(typed, RolloutFailureRecord)
        assert typed.failure.failure_kind == "judge_failed"
        # Without enrichment the dispatcher's legacy row is returned, as before.
        _, legacy = await next(RolloutCollectionHelper().run_examples([failing_row()], route_failures_to_sidecar=True))
        assert isinstance(legacy, dict) and legacy[NG_FAILURE_CLASS_KEY] == "judge_failed"


class TestRunRecordWriter:
    """``_RunRecordWriter`` lays out a shard the way ``ng_collect_rollouts`` lays out a run."""

    @staticmethod
    def _lines(fpath: Path) -> list[dict]:
        return [orjson.loads(line) for line in fpath.read_bytes().splitlines()] if fpath.exists() else []

    @pytest.mark.parametrize("record_omitted", [False, True], ids=["omitted rows off", "omitted rows on"])
    def test_each_outcome_goes_where_collection_puts_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_omitted: bool
    ) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        writer = _RunRecordWriter(tmp_path, "step_000007-w0", record_omitted_rollouts=record_omitted)
        scored = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0}
        failed = {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "agent_run_error"}
        interrupted = {
            TASK_INDEX_KEY_NAME: 2,
            ROLLOUT_INDEX_KEY_NAME: 0,
            NG_FAILURE_CLASS_KEY: "kill_shaped",
            NG_NO_PERSIST_KEY: True,
        }

        for result in (scored, failed, interrupted):
            writer.write(result)

        assert writer.rollouts_fpath == tmp_path / "rollouts-step_000007-w0.jsonl"
        assert self._lines(writer.rollouts_fpath) == [scored]
        failures = self._lines(writer.failures_fpath)
        assert failures[0] == {**failed, NG_FAILURE_MAX_ATTEMPTS_KEY: 3}
        assert len(failures) == (2 if record_omitted else 1)
        if record_omitted:
            assert failures[1][TASK_INDEX_KEY_NAME] == 2 and failures[1][NG_OMITTED_ROLLOUT_KEY] is True

    def test_failure_and_omitted_rows_are_written_without_inline_media(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter
        from tests.unit_tests.artifacts.test_rollout_rows import DATA_URL, REFERENCE, request_with

        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        writer = _RunRecordWriter(tmp_path, "step_1", record_omitted_rollouts=True)
        evidence = {"ng_trajectory": {"model_calls": [{"request": request_with(DATA_URL)}]}}
        scored = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0, **evidence}
        failed = {
            TASK_INDEX_KEY_NAME: 1,
            ROLLOUT_INDEX_KEY_NAME: 0,
            NG_FAILURE_CLASS_KEY: "agent_run_error",
            **evidence,
        }
        interrupted = {TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0, NG_NO_PERSIST_KEY: True, **evidence}

        for result in (scored, failed, interrupted):
            writer.write(result)

        assert self._lines(writer.rollouts_fpath) == [scored]
        failures = self._lines(writer.failures_fpath)
        assert [row[TASK_INDEX_KEY_NAME] for row in failures] == [1, 2]
        for row in failures:
            assert row["ng_trajectory"] == {"model_calls": [{"request": request_with(REFERENCE)}]}

    def test_a_failure_row_with_referenced_media_restores_them_after_it_is_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``row_media: reference`` runs before the write, so a failure row's images are references the write keeps,
        not inline media it replaces with an ``<omitted ...>`` string."""
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter
        from nemo_gym.trajectory.row_media import capture_media_location, reference_row_media, restore_row_media
        from tests.unit_tests.artifacts.test_rollout_rows import DATA_URL, request_with

        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        writer = _RunRecordWriter(tmp_path, "step_1")
        trajectory = {"model_calls": [{"request": request_with(DATA_URL)}, {"request": request_with(DATA_URL)}]}
        failed = {
            TASK_INDEX_KEY_NAME: 1,
            ROLLOUT_INDEX_KEY_NAME: 0,
            NG_FAILURE_CLASS_KEY: "agent_run_error",
            "ng_trajectory": deepcopy(trajectory),
        }
        capture_dir = tmp_path / "model-calls"
        reference_row_media(failed, capture_media_location(capture_dir, "1-0"))

        writer.write(failed)

        [row] = self._lines(writer.failures_fpath)
        assert DATA_URL not in orjson.dumps(row).decode() and "<omitted" not in orjson.dumps(row).decode()
        assert restore_row_media(row, capture_dirs=[capture_dir])["ng_trajectory"] == trajectory

    def test_the_sink_receives_each_record_as_the_shard_holds_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        received: list[tuple[str, dict]] = []
        writer = _RunRecordWriter(
            tmp_path, "step_1", record_omitted_rollouts=True, sink=lambda kind, record: received.append((kind, record))
        )
        writer.write({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0})
        writer.write({TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "agent_run_error"})
        writer.write(
            {
                TASK_INDEX_KEY_NAME: 2,
                ROLLOUT_INDEX_KEY_NAME: 0,
                NG_FAILURE_CLASS_KEY: "kill_shaped",
                NG_NO_PERSIST_KEY: True,
            }
        )

        assert [kind for kind, _ in received] == ["rollout", "failure", "omitted"]
        assert [record for _, record in received] == self._lines(writer.rollouts_fpath) + self._lines(
            writer.failures_fpath
        )

    def test_the_sink_gets_nothing_the_shard_does_not_keep(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        received: list[str] = []
        writer = _RunRecordWriter(tmp_path, "step_1", sink=lambda kind, record: received.append(kind))
        writer.write({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, NG_NO_PERSIST_KEY: True})
        superseded = writer
        _RunRecordWriter(tmp_path, "step_1")
        with pytest.raises(RuntimeError, match="replaced by another writer"):
            superseded.write({TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0})

        assert received == []

    def test_a_sink_that_raises_leaves_the_record_and_later_records_in_place(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        received: list[dict] = []

        def sink(kind: str, record: dict) -> None:
            if record[TASK_INDEX_KEY_NAME] == 0:
                raise OSError("table store unavailable")
            received.append(record)

        rows = [
            {TASK_INDEX_KEY_NAME: index, ROLLOUT_INDEX_KEY_NAME: 0, AGENT_REF_KEY_NAME: {"name": "a"}}
            for index in range(2)
        ]
        writer = _RunRecordWriter(tmp_path, "step_1", sink=sink, status_rows=rows)
        with pytest.raises(OSError, match="table store unavailable"):
            writer.write({**rows[0], "reward": 1.0})
        writer.write({**rows[1], "reward": 0.0})
        writer.flush_status()

        assert [row[TASK_INDEX_KEY_NAME] for row in self._lines(writer.rollouts_fpath)] == [0, 1]
        assert [record[TASK_INDEX_KEY_NAME] for record in received] == [1]
        status = json.loads(writer.status_fpath.read_text())
        assert status["members"]["a"]["completed_rollout_count"] == 2

    def test_a_sink_that_edits_its_record_leaves_the_shard_and_its_status_alone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from nemo_gym.rollouts import batch_status
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        # Every write but the last is throttled, so the status still holds the earlier rows when the sink edits them.
        monkeypatch.setattr(batch_status, "BATCH_STATUS_WRITE_INTERVAL_SECONDS", 3600)

        def sink(kind: str, record: dict) -> None:
            record[AGENT_REF_KEY_NAME]["name"] = "table-a"

        rows = [
            {TASK_INDEX_KEY_NAME: index, ROLLOUT_INDEX_KEY_NAME: 0, AGENT_REF_KEY_NAME: {"name": "a"}}
            for index in range(3)
        ]
        writer = _RunRecordWriter(tmp_path, "step_1", sink=sink, rows=rows, status_rows=rows)
        for row in rows:
            writer.write({**row, "reward": 1.0})

        assert {row[AGENT_REF_KEY_NAME]["name"] for row in self._lines(writer.rollouts_fpath)} == {"a"}
        status = json.loads(writer.status_fpath.read_text())
        assert status["tracking"] == "enabled"
        member = status["members"]["a"]
        assert (member["completed_rollout_count"], member["remaining_rollout_count"]) == (3, 0)

    async def test_a_replayed_label_replaces_the_shard_but_not_what_the_sink_received(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import RUN_ID_KEY

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict={})

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                futures = []
                for row in examples:
                    future = Future()
                    future.set_result(
                        _CompletedRollout(row=row, result={"reward": 1.0, "response": {}}, rollout_latency_ms=1.0)
                    )
                    futures.append(future)
                return iter(futures)

        rows = [
            TestEnrichRunResult._row("g1_g0_a0"),
            {**TestEnrichRunResult._row("g2_g0_a0"), TASK_INDEX_KEY_NAME: 4, ROLLOUT_INDEX_KEY_NAME: 0},
        ]
        received: list[dict] = []
        run_dir = tmp_path / "run"
        for _ in range(2):
            for completion in Helper().run_examples(
                rows,
                record_output_dir=run_dir,
                record_shard="step_1",
                record_sink=lambda kind, record: received.append(record),
            ):
                await completion

        shard = self._lines(run_dir / "rollouts-step_1.jsonl")
        assert (len(shard), len(received)) == (2, 4)
        # Each record names the call that wrote it, so the caller keeps the last call's records for the label.
        replay = shard[0][RUN_ID_KEY]
        assert {record[RUN_ID_KEY] for record in shard} == {replay}
        assert len({record[RUN_ID_KEY] for record in received}) == 2
        assert [record for record in received if record[RUN_ID_KEY] == replay] == shard

    @pytest.mark.parametrize("keep_copies", [False, True])
    async def test_recorded_shards_keep_token_metadata_once_unless_all_copies_are_requested(
        self, tmp_path: Path, keep_copies: bool
    ) -> None:
        from nemo_gym.trajectory.trajectory_record import TrajectoryRecord, TrajectoryTurn

        item = {
            "id": "msg-1",
            "type": "message",
            "prompt_token_ids": [101, 102],
            "generation_token_ids": [201, 202, 203],
            "generation_log_probs": [-0.5, -0.25, -0.125],
        }

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                config = {"token_ids_in_all_trajectory_fields": True} if keep_copies else {}
                return SimpleNamespace(global_config_dict=config)

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                [row] = examples
                trajectory = TrajectoryRecord(
                    task_id=str(row[TASK_INDEX_KEY_NAME]),
                    rollout_id=row[ROLLOUT_ID_KEY_NAME],
                    turns=[
                        TrajectoryTurn(
                            invocation_id="root",
                            task_id=str(row[TASK_INDEX_KEY_NAME]),
                            rollout_id=row[ROLLOUT_ID_KEY_NAME],
                            turn_no=1,
                            timestamp=1.0,
                            step_count=0,
                            answer=[dict(item)],
                        )
                    ],
                )
                future = Future()
                future.set_result(
                    _CompletedRollout(
                        row=row,
                        result={
                            "response": {"output": [dict(item)]},
                            "ng_trajectory": trajectory.model_dump(mode="json"),
                        },
                        rollout_latency_ms=1.0,
                    )
                )
                return iter([future])

        run_dir = tmp_path / "run"
        [completion] = list(
            Helper().run_examples(
                [TestEnrichRunResult._row()], record_output_dir=run_dir, record_shard="token-metadata"
            )
        )
        await completion

        output = run_dir / "rollouts-token-metadata.jsonl"
        [written] = self._lines(output)
        assert written["response"]["output"][0]["generation_token_ids"] == [201, 202, 203]
        assert output.read_bytes().count(b"[201,202,203]") == (2 if keep_copies else 1)

    def test_an_async_sink_is_refused(self, tmp_path: Path) -> None:
        async def sink(kind: str, record: dict) -> None:
            pass

        class Sink:
            async def __call__(self, kind: str, record: dict) -> None:
                pass

        for refused in (sink, Sink()):
            with pytest.raises(TypeError, match="called, not awaited"):
                RolloutCollectionHelper().run_examples(
                    [], record_output_dir=tmp_path, record_shard="s", record_sink=refused
                )
        assert list(tmp_path.iterdir()) == []

    async def test_the_sink_gets_a_failure_row_with_the_model_calls_made_before_it_failed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Through the real dispatcher: the returned typed record leaves the calls out, the sink's failure row has them."""
        from nemo_gym.rollouts.rollout_outcomes import RolloutFailureRecord

        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        capture_dir = tmp_path / "capture"
        failure = {
            NG_FAILURE_CLASS_KEY: "agent_request_failed",
            "failure_kind": "agent_request_failed",
            "failure_reason": "tool crashed",
            "ng_agent_observations": {"source": "agent", "records": []},
        }

        async def post(*args, **kwargs):
            TestEnrichRunResult._store_call(
                capture_dir, maybe_rollout_id_from_run_body(kwargs["json"]), "c1", "before"
            )
            return FakeResponse(200, dict(failure))

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        setup = RolloutCollectionHelper.setup_server_client

        def with_capture(helper, head_server_config=None):
            client = setup(helper, head_server_config)
            client.global_config_dict = {
                **(client.global_config_dict or {}),
                "observability_enabled": True,
                "model_call_capture_dir": str(capture_dir),
            }
            return client

        monkeypatch.setattr(RolloutCollectionHelper, "setup_server_client", with_capture)
        received: list[tuple[str, dict]] = []
        run_dir = tmp_path / "run"
        [completion] = list(
            RolloutCollectionHelper().run_examples(
                [failing_row()],
                record_output_dir=run_dir,
                record_shard="s",
                route_failures_to_sidecar=True,
                record_sink=lambda kind, record: received.append((kind, record)),
            )
        )
        _, returned = await completion

        assert isinstance(returned, RolloutFailureRecord)
        [(kind, record)] = received
        assert kind == "failure" and [record] == self._lines(run_dir / "rollouts-s_failures.jsonl")
        assert [call["model_call_id"] for call in record["ng_trajectory"]["model_calls"]] == ["c1"]
        assert record["ng_agent_observations"]["source"] == "agent"
        assert record["_ng_failure_record"]["failure"]["failure_reason"] == "tool crashed"

    def test_a_sink_without_a_shard_is_refused(self) -> None:
        with pytest.raises(ValueError, match="record_sink .* needs record_output_dir"):
            RolloutCollectionHelper().run_examples([failing_row()], record_sink=lambda kind, record: None)

    def test_reopening_a_shard_replaces_it(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        _RunRecordWriter(tmp_path, "step_1").write({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0})
        replayed = _RunRecordWriter(tmp_path, "step_1")
        replayed.write({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0})

        assert [row["reward"] for row in self._lines(replayed.rollouts_fpath)] == [1.0]

    @pytest.mark.parametrize(
        "label", ["", "../escape", "step 1", "-step", "one_failures", "x_materialized_inputs", "step_1_attempts"]
    )
    def test_a_shard_label_that_is_not_a_plain_name_is_refused(self, tmp_path: Path, label: str) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        with pytest.raises(ValueError, match="shard label"):
            _RunRecordWriter(tmp_path, label)

    @staticmethod
    def _staged_rows(count: int) -> list[dict]:
        return [
            {TASK_INDEX_KEY_NAME: index, ROLLOUT_INDEX_KEY_NAME: 0, AGENT_REF_KEY_NAME: {"name": "a"}}
            for index in range(count)
        ]

    @staticmethod
    def _shard_files(run_dir: Path) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in sorted(run_dir.iterdir()) if not path.name.endswith(".lock")}

    def test_a_staged_shard_reaches_the_run_folder_whole_once_its_last_row_settles(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        status_rows = self._staged_rows(2)
        # Rows that name no server, so the manifest's configuration identity needs no servers configured.
        rows = [{key: row[key] for key in (TASK_INDEX_KEY_NAME, ROLLOUT_INDEX_KEY_NAME)} for row in status_rows]
        staged = _RunRecordWriter(
            tmp_path / "run", "step_1", rows=rows, status_rows=status_rows, run_id="r", staging_dir=tmp_path / "local"
        )
        staged.write({**rows[0], "reward": 1.0})
        staged.row_settled()
        # Nothing but the shard's lock touches the run folder before the shard is published.
        assert self._shard_files(tmp_path / "run") == {}
        staged.write({**rows[1], NG_FAILURE_CLASS_KEY: "agent_run_error"})
        assert self._shard_files(tmp_path / "run") == {}
        staged.row_settled()
        assert list((tmp_path / "local").iterdir()) == []
        published = self._shard_files(tmp_path / "run")
        status = json.loads(published.pop("rollouts-step_1_batch_status.json"))
        assert status["members"]["a"]["completed_rollout_count"] == 1

        # The files a writer in the run folder itself writes, the manifest included: it names the run folder's
        # files, not the staged ones, so resume computes the same one.
        direct = _RunRecordWriter(tmp_path / "run", "step_1", rows=rows, status_rows=status_rows, run_id="r")
        direct.write({**rows[0], "reward": 1.0})
        direct.write({**rows[1], NG_FAILURE_CLASS_KEY: "agent_run_error"})
        written = self._shard_files(tmp_path / "run")
        del written["rollouts-step_1_batch_status.json"]
        assert published == written
        assert direct.manifest.config_digest == staged.manifest.config_digest != "unrecorded"

    def test_a_row_that_raised_still_counts_toward_publishing(self, tmp_path: Path) -> None:
        """A failed /run without route_failures_to_sidecar writes nothing, and the shard is still published."""
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        rows = self._staged_rows(2)
        writer = _RunRecordWriter(tmp_path / "run", "s", rows=rows, status_rows=rows, staging_dir=tmp_path / "local")
        writer.write({**rows[0], "reward": 1.0})
        writer.row_settled()
        writer.row_settled()  # the second row raised before writing a record

        assert self._lines(writer.rollouts_fpath) == [{**rows[0], "reward": 1.0}]
        status = json.loads(writer.status_fpath.read_text())
        assert (
            status["members"]["a"]["completed_rollout_count"],
            status["members"]["a"]["remaining_rollout_count"],
        ) == (
            1,
            1,
        )
        assert list((tmp_path / "local").iterdir()) == []

    def test_rows_awaited_after_an_early_close_land_in_the_published_shard(self, tmp_path: Path) -> None:
        """Three rows, one awaited, close, two awaited: the shard holds all three, as without staging."""
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        rows = self._staged_rows(3)
        received: list[dict] = []
        writer = _RunRecordWriter(
            tmp_path / "run",
            "s",
            rows=rows,
            status_rows=rows,
            staging_dir=tmp_path / "local",
            sink=lambda kind, record: received.append(record),
        )
        writer.write({**rows[0], "reward": 1.0})
        writer.row_settled()
        writer.close()
        assert [row[TASK_INDEX_KEY_NAME] for row in self._lines(writer.rollouts_fpath)] == [0]
        for row in rows[1:]:
            writer.write({**row, "reward": 1.0})
            writer.row_settled()

        assert [row[TASK_INDEX_KEY_NAME] for row in self._lines(writer.rollouts_fpath)] == [0, 1, 2]
        assert received == self._lines(writer.rollouts_fpath)
        status = json.loads(writer.status_fpath.read_text())
        assert (
            status["members"]["a"]["completed_rollout_count"],
            status["members"]["a"]["remaining_rollout_count"],
        ) == (
            3,
            0,
        )
        assert list((tmp_path / "local").iterdir()) == []

    def test_the_sink_receives_a_staged_shard_when_it_is_published_in_write_order(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        received: list[tuple[str, dict]] = []
        rows = self._staged_rows(3)
        writer = _RunRecordWriter(
            tmp_path / "run",
            "s",
            rows=rows,
            record_omitted_rollouts=True,
            staging_dir=tmp_path / "local",
            sink=lambda kind, record: received.append((kind, record)),
        )
        writer.write({**rows[0], NG_FAILURE_CLASS_KEY: "agent_run_error", NG_FAILURE_MAX_ATTEMPTS_KEY: 3})
        writer.write({**rows[1], "reward": 1.0})
        writer.write({**rows[2], NG_FAILURE_CLASS_KEY: "kill_shaped", NG_NO_PERSIST_KEY: True})
        assert received == []
        writer.close()

        assert [kind for kind, _ in received] == ["failure", "rollout", "omitted"]
        failures = self._lines(writer.failures_fpath)
        assert [record for _, record in received] == [failures[0], *self._lines(writer.rollouts_fpath), failures[1]]

    def test_a_superseded_staged_writer_does_not_publish_or_reach_the_sink(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        received: list[float] = []

        def sink(kind: str, record: dict) -> None:
            received.append(record["reward"])

        first = _RunRecordWriter(tmp_path / "run", "s", staging_dir=tmp_path / "node0", sink=sink)
        second = _RunRecordWriter(tmp_path / "run", "s", staging_dir=tmp_path / "node1", sink=sink)
        first.write({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0})
        second.write({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0})

        with pytest.raises(RuntimeError, match="replaced by another writer.*stay in"):
            first.close()
        assert self._shard_files(tmp_path / "run") == {}
        assert received == []
        [kept] = (tmp_path / "node0").iterdir()
        assert self._lines(kept / "rollouts-s.jsonl") == [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0}
        ]
        second.close()
        assert [row["reward"] for row in self._lines(second.rollouts_fpath)] == [1.0]
        assert received == [1.0]

    def test_the_earlier_shard_under_the_label_stays_readable_until_the_staged_one_is_published(
        self, tmp_path: Path
    ) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter
        from nemo_gym.rollouts.rollout_recovery import resume_drift_path_for

        earlier = _RunRecordWriter(tmp_path, "step_1", rows=self._staged_rows(2), status_rows=self._staged_rows(2))
        earlier.write({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0})
        resume_drift_path_for(earlier.manifest_fpath).write_text("{}")
        replayed = _RunRecordWriter(tmp_path, "step_1", staging_dir=tmp_path / "local")
        assert [row["reward"] for row in self._lines(earlier.rollouts_fpath)] == [0.0]
        assert earlier.status_fpath.exists()
        # The staged writer owns the label from the moment it opens.
        with pytest.raises(RuntimeError, match="replaced by another writer"):
            earlier.write({TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0})

        replayed.write({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0})
        replayed.close()

        assert [row["reward"] for row in self._lines(replayed.rollouts_fpath)] == [1.0]
        # What the earlier writer left and this shard does not have is gone with it, its status included.
        assert not replayed.materialized_fpath.exists() and not replayed.manifest_fpath.exists()
        assert not replayed.status_fpath.exists()
        assert not resume_drift_path_for(replayed.manifest_fpath).exists()

    def test_publishing_places_the_rollouts_file_and_then_the_status_file_last(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Readers find a shard by its rollouts file (the Store, aggregation) or by its status (gym eval status)."""
        from nemo_gym.rollouts import rollout_collection
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        rows = self._staged_rows(1)
        writer = _RunRecordWriter(tmp_path / "run", "s", rows=rows, status_rows=rows, staging_dir=tmp_path / "local")
        copied: list[str] = []
        copyfile = shutil.copyfile

        def recording_copyfile(source, target):
            copied.append(Path(source).name)
            return copyfile(source, target)

        monkeypatch.setattr(rollout_collection.shutil, "copyfile", recording_copyfile)
        writer.write({**rows[0], "reward": 1.0})
        writer.row_settled()

        assert copied[-2:] == ["rollouts-s.jsonl", "rollouts-s_batch_status.json"]
        assert set(copied) == set(self._shard_files(tmp_path / "run"))

    @pytest.mark.parametrize("failing", ["rollouts-s.jsonl", "rollouts-s_batch_status.json"])
    def test_a_failed_copy_leaves_the_label_without_a_shard_and_keeps_the_staged_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
    ) -> None:
        from nemo_gym.rollouts import rollout_collection
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        rows = self._staged_rows(1)
        received: list[dict] = []
        writer = _RunRecordWriter(
            tmp_path / "run",
            "s",
            rows=rows,
            status_rows=rows,
            staging_dir=tmp_path / "local",
            sink=lambda kind, record: received.append(record),
        )
        copyfile = shutil.copyfile

        def failing_copyfile(source, target):
            if Path(source).name == failing:
                raise OSError(28, "No space left on device")
            return copyfile(source, target)

        monkeypatch.setattr(rollout_collection.shutil, "copyfile", failing_copyfile)
        writer.write({**rows[0], "reward": 1.0})
        with pytest.raises(OSError, match="publishing rollouts-s.jsonl failed.*No space left.*stay in"):
            writer.row_settled()

        # What this publish copied is removed again and no temporary copy is left: readers find no shard.
        assert [path.name for path in (tmp_path / "run").iterdir()] == [".rollouts-s.jsonl.lock"]
        assert received == []
        [kept] = (tmp_path / "local").iterdir()
        assert self._lines(kept / "rollouts-s.jsonl") == [{**rows[0], "reward": 1.0}]
        monkeypatch.setattr(rollout_collection.shutil, "copyfile", copyfile)
        writer.close()  # a retry publishes it
        assert self._lines(writer.rollouts_fpath) == [{**rows[0], "reward": 1.0}]
        assert received == [{**rows[0], "reward": 1.0}]

    def test_a_staged_shard_of_no_rows_is_published_when_opened(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        writer = _RunRecordWriter(tmp_path / "run", "s", rows=[], staging_dir=tmp_path / "local")
        assert writer.rollouts_fpath.read_bytes() == b""
        assert list((tmp_path / "local").iterdir()) == []

    async def test_the_iterator_reports_each_handed_out_row_as_settled_whether_it_returned_or_raised(self) -> None:
        from nemo_gym.rollouts.rollout_collection import _RowResultIterator

        settled: list[int] = []
        ok, failed = Future(), Future()
        ok.set_result(_CompletedRollout(row={}, result={"reward": 1.0}, rollout_latency_ms=1.0))
        failed.set_exception(RuntimeError("run failed"))
        completions = _RowResultIterator(iter([ok, failed]), on_settled=lambda: settled.append(1))

        first, second = list(completions)
        await first
        with pytest.raises(RuntimeError, match="run failed"):
            await second
        assert len(settled) == 2

    @pytest.mark.parametrize("close", ["aclose", "aclose_and_drain"])
    async def test_a_publish_that_fails_on_close_is_retried_by_the_next_close(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close: str
    ) -> None:
        from nemo_gym.rollouts import rollout_collection

        rows = self._staged_rows(2)

        class Completions:
            def __init__(self, futures):
                self._futures = iter(futures)

            def __iter__(self):
                return self

            def __next__(self):
                return next(self._futures)

            async def aclose(self):
                pass

            async def aclose_and_drain(self):
                return []

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict={})

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                futures = []
                for row in examples:
                    future = Future()
                    future.set_result(_CompletedRollout(row=row, result={"reward": 1.0}, rollout_latency_ms=1.0))
                    futures.append(future)
                return Completions(futures)

        run_dir = tmp_path / "run"
        completions = Helper().run_examples(
            rows, record_output_dir=run_dir, record_shard="s", record_staging_dir=tmp_path / "local"
        )
        await next(completions)
        copyfile = shutil.copyfile
        copies: list[str] = []

        def failing_copyfile(source, target):
            raise OSError(28, "No space left on device")

        def counting_copyfile(source, target):
            copies.append(Path(source).name)
            return copyfile(source, target)

        monkeypatch.setattr(rollout_collection.shutil, "copyfile", failing_copyfile)
        with pytest.raises(OSError, match="publishing .* failed.*No space left"):
            await getattr(completions, close)()
        assert [path.name for path in run_dir.iterdir()] == [".rollouts-s.jsonl.lock"]

        monkeypatch.setattr(rollout_collection.shutil, "copyfile", counting_copyfile)
        await getattr(completions, close)()
        assert [row[TASK_INDEX_KEY_NAME] for row in self._lines(run_dir / "rollouts-s.jsonl")] == [0]
        assert list((tmp_path / "local").iterdir()) == []
        published = len(copies)
        await getattr(completions, close)()
        assert len(copies) == published

    def test_run_examples_refuses_a_staging_dir_without_a_run_folder(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="record_staging_dir"):
            RolloutCollectionHelper().run_examples([], record_staging_dir=tmp_path)

    async def test_run_examples_writes_each_enriched_record_to_its_shard(self, tmp_path: Path) -> None:
        capture_dir = tmp_path / "capture"
        global_config = {"observability_enabled": True, "model_call_capture_dir": str(capture_dir)}
        row = TestEnrichRunResult._row()

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict=global_config)

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                # The model server captures each call under the key of the request that made it.
                TestEnrichRunResult._store_call(
                    capture_dir, maybe_rollout_id_from_run_body(examples[0]), "c1", "first"
                )
                future = Future()
                future.set_result(
                    _CompletedRollout(row=examples[0], result={"reward": 1.0, "response": {}}, rollout_latency_ms=1.0)
                )
                return iter([future])

        run_dir = tmp_path / "run"
        [completion] = list(Helper().run_examples([row], record_output_dir=run_dir, record_shard="step_3"))
        _, returned = await completion

        [written] = self._lines(run_dir / "rollouts-step_3.jsonl")
        assert written == returned
        assert [call["model_call_id"] for call in written["ng_model_call_capture"]["calls"]] == ["c1"]
        # The routing fields readers group by are stamped as collection stamps them.
        assert written[AGENT_REF_KEY_NAME] == {"name": "agent"}
        assert (written[TASK_INDEX_KEY_NAME], written[ROLLOUT_INDEX_KEY_NAME]) == (3, 1)

        with pytest.raises(ValueError, match="record_shard"):
            Helper().run_examples([row], record_output_dir=run_dir)
        # A call refused for its options leaves the existing shard as it was.
        with pytest.raises(ValueError, match="delete_model_call_capture"):
            Helper().run_examples(
                [row],
                record_output_dir=run_dir,
                record_shard="step_3",
                include_model_call_payloads=False,
                delete_model_call_capture=True,
            )
        assert self._lines(run_dir / "rollouts-step_3.jsonl") == [written]

    async def test_a_recorded_shard_deletes_a_capture_only_after_writing_its_row(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from nemo_gym.models.model_call_capture import CaptureStore
        from nemo_gym.rollouts import rollout_collection

        capture_dir = tmp_path / "capture"
        global_config = {"observability_enabled": True, "model_call_capture_dir": str(capture_dir)}
        keys = []

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict=global_config)

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                keys.append(maybe_rollout_id_from_run_body(examples[0]))
                TestEnrichRunResult._store_call(capture_dir, keys[0], "c1", "first")
                future = Future()
                future.set_result(
                    _CompletedRollout(row=examples[0], result={"reward": 1.0, "response": {}}, rollout_latency_ms=1.0)
                )
                return iter([future])

        at_write = []
        write = rollout_collection._RunRecordWriter.write

        def observed_write(self, record):
            at_write.append(CaptureStore(capture_dir).path_for(keys[0]).exists())
            return write(self, record)

        monkeypatch.setattr(rollout_collection._RunRecordWriter, "write", observed_write)
        [completion] = list(
            Helper().run_examples(
                [TestEnrichRunResult._row()],
                record_output_dir=tmp_path / "run",
                record_shard="s",
                delete_model_call_capture=True,
            )
        )
        await completion

        assert at_write == [True]
        assert not CaptureStore(capture_dir).path_for(keys[0]).exists()

    @pytest.mark.parametrize("record_omitted_rollouts", [False, True])
    async def test_a_recorded_shard_keeps_the_capture_of_a_row_it_does_not_save(
        self, tmp_path: Path, record_omitted_rollouts: bool
    ) -> None:
        from nemo_gym.models.model_call_capture import CaptureStore

        capture_dir = tmp_path / "capture"
        global_config = {"observability_enabled": True, "model_call_capture_dir": str(capture_dir)}
        keys = []
        interrupted = {
            NG_FAILURE_CLASS_KEY: "kill_shaped",
            NG_NO_PERSIST_KEY: True,
            "ng_agent_observations": {"source": "harness", "records": []},
        }

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict=global_config)

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                keys.append(maybe_rollout_id_from_run_body(examples[0]))
                TestEnrichRunResult._store_call(capture_dir, keys[0], "c1", "before the kill")
                future = Future()
                future.set_result(_CompletedRollout(row=examples[0], result=interrupted, rollout_latency_ms=1.0))
                return iter([future])

        [completion] = list(
            Helper().run_examples(
                [TestEnrichRunResult._row()],
                record_output_dir=tmp_path / "run",
                record_shard="s",
                record_omitted_rollouts=record_omitted_rollouts,
                delete_model_call_capture=True,
            )
        )
        await completion

        assert CaptureStore(capture_dir).path_for(keys[0]).exists() is not record_omitted_rollouts

    async def test_a_staged_shard_deletes_its_captures_only_once_it_is_published(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import threading

        from nemo_gym.models.model_call_capture import CaptureStore
        from nemo_gym.rollouts import rollout_collection

        capture_dir = tmp_path / "capture"
        global_config = {"observability_enabled": True, "model_call_capture_dir": str(capture_dir)}
        keys = []

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict=global_config)

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                futures = []
                for row in examples:
                    keys.append(maybe_rollout_id_from_run_body(row))
                    TestEnrichRunResult._store_call(capture_dir, keys[-1], "c1", "first")
                    future = Future()
                    future.set_result(
                        _CompletedRollout(row=row, result={"reward": 1.0, "response": {}}, rollout_latency_ms=1.0)
                    )
                    futures.append(future)
                return iter(futures)

        deleted, both_deleted = [], threading.Event()
        clear = rollout_collection.clear_model_call_capture_after_snapshot

        def counted_clear(snapshot) -> None:
            clear(snapshot)
            deleted.append(snapshot.rollout_id)
            if len(deleted) == 2:
                both_deleted.set()

        monkeypatch.setattr(rollout_collection, "clear_model_call_capture_after_snapshot", counted_clear)
        rows = [TestEnrichRunResult._row("a"), {**TestEnrichRunResult._row("b"), TASK_INDEX_KEY_NAME: 4}]
        first, second = list(
            Helper().run_examples(
                rows,
                record_output_dir=tmp_path / "run",
                record_shard="s",
                record_staging_dir=tmp_path / "local",
                delete_model_call_capture=True,
            )
        )
        await first

        # The first row is only staged: its capture stays until the shard reaches the run folder.
        assert deleted == [] and all(CaptureStore(capture_dir).path_for(key).exists() for key in keys)
        await second
        assert (tmp_path / "run" / "rollouts-s.jsonl").exists()
        assert await asyncio.to_thread(both_deleted.wait, 5)
        assert not any(CaptureStore(capture_dir).path_for(key).exists() for key in keys)

    @pytest.mark.parametrize("scope_rollout_ids", [True, False])
    async def test_a_caller_with_unique_ids_can_keep_them_in_a_recorded_shard(
        self, tmp_path: Path, scope_rollout_ids: bool
    ) -> None:
        capture_dir = tmp_path / "capture"
        global_config = {"observability_enabled": True, "model_call_capture_dir": str(capture_dir)}
        row = TestEnrichRunResult._row() | {ROLLOUT_ID_KEY_NAME: "gate-7"}
        dispatched_ids: list[str] = []

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict=global_config)

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                dispatched_ids.append(maybe_rollout_id_from_run_body(examples[0]))
                TestEnrichRunResult._store_call(capture_dir, dispatched_ids[0], "c1", "first")
                future = Future()
                future.set_result(
                    _CompletedRollout(row=examples[0], result={"reward": 1.0, "response": {}}, rollout_latency_ms=1.0)
                )
                return iter([future])

        run_dir = tmp_path / "run"
        [completion] = list(
            Helper().run_examples(
                [row], record_output_dir=run_dir, record_shard="step_1", scope_rollout_ids=scope_rollout_ids
            )
        )
        _, returned = await completion

        # By default the shard scopes the id; opted out, the id the caller dispatched comes back unchanged.
        [dispatched] = dispatched_ids
        assert (dispatched == "gate-7") is not scope_rollout_ids
        assert dispatched.endswith("gate-7")
        assert maybe_rollout_id_from_run_body(returned) == dispatched
        [written] = self._lines(run_dir / "rollouts-step_1.jsonl")
        assert [call["model_call_id"] for call in written["ng_model_call_capture"]["calls"]] == ["c1"]

    async def test_a_row_without_an_explicit_id_keeps_its_task_and_rollout_id_when_unscoped(
        self, tmp_path: Path
    ) -> None:
        row = {key: value for key, value in TestEnrichRunResult._row().items() if key != ROLLOUT_ID_KEY_NAME}
        dispatched_ids: list[str] = []

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict={})

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                dispatched_ids.append(maybe_rollout_id_from_run_body(examples[0]))
                future = Future()
                future.set_result(
                    _CompletedRollout(row=examples[0], result={"reward": 1.0, "response": {}}, rollout_latency_ms=1.0)
                )
                return iter([future])

        [completion] = list(
            Helper().run_examples([row], record_output_dir=tmp_path, record_shard="s", scope_rollout_ids=False)
        )
        _, returned = await completion
        expected = f"{row[TASK_INDEX_KEY_NAME]}-{row[ROLLOUT_INDEX_KEY_NAME]}"
        assert dispatched_ids == [expected] and maybe_rollout_id_from_run_body(returned) == expected

    @pytest.mark.parametrize("scope_rollout_ids", [True, False])
    async def test_an_id_dispatched_again_shares_its_capture_only_when_unscoped(
        self, tmp_path: Path, scope_rollout_ids: bool
    ) -> None:
        capture_dir = tmp_path / "capture"
        global_config = {"observability_enabled": True, "model_call_capture_dir": str(capture_dir)}
        row = TestEnrichRunResult._row() | {ROLLOUT_ID_KEY_NAME: "gate-7"}
        calls = iter(["call1", "call2"])

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict=global_config)

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                TestEnrichRunResult._store_call(
                    capture_dir, maybe_rollout_id_from_run_body(examples[0]), next(calls), "x"
                )
                future = Future()
                future.set_result(
                    _CompletedRollout(row=examples[0], result={"reward": 1.0, "response": {}}, rollout_latency_ms=1.0)
                )
                return iter([future])

        for shard in ("s1", "s2"):
            [completion] = list(
                Helper().run_examples(
                    [row], record_output_dir=tmp_path / "run", record_shard=shard, scope_rollout_ids=scope_rollout_ids
                )
            )
            await completion

        def captured(shard: str) -> list[str]:
            [written] = self._lines(tmp_path / "run" / f"rollouts-{shard}.jsonl")
            return [call["model_call_id"] for call in written["ng_model_call_capture"]["calls"]]

        # Unscoped, nothing checks across calls: the second shard reads the first one's capture file too.
        assert captured("s1") == ["call1"]
        assert captured("s2") == (["call2"] if scope_rollout_ids else ["call1", "call2"])

    def test_rows_that_share_an_id_are_refused_with_or_without_scoping(self, tmp_path: Path) -> None:
        row = TestEnrichRunResult._row() | {ROLLOUT_ID_KEY_NAME: "gate-7"}

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict={})

        for scope_rollout_ids in (True, False):
            with pytest.raises(ValueError, match="would share one rollout"):
                Helper().run_examples(
                    [row, dict(row)],
                    record_output_dir=tmp_path / str(scope_rollout_ids),
                    record_shard="s",
                    scope_rollout_ids=scope_rollout_ids,
                )

    async def test_a_recorded_shard_references_its_images_and_the_caller_keeps_them(self, tmp_path: Path) -> None:
        from nemo_gym.trajectory.row_media import NG_ROW_MEDIA_KEY, restore_row_media

        capture_dir = tmp_path / "capture"
        global_config = {
            "observability_enabled": True,
            "model_call_capture_dir": str(capture_dir),
            "row_media": "reference",
        }
        image = "data:image/png;base64," + "iVBORw0KGgo" * 400
        observations = {"source": "codex", "records": [{"output": [{"type": "input_image", "image_url": image}]}]}
        row = TestEnrichRunResult._row()

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict=global_config)

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                TestEnrichRunResult._store_call(
                    capture_dir, maybe_rollout_id_from_run_body(examples[0]), "c1", "first"
                )
                result = {"reward": 1.0, "response": {}, "ng_agent_observations": deepcopy(observations)}
                future = Future()
                future.set_result(_CompletedRollout(row=examples[0], result=result, rollout_latency_ms=1.0))
                return iter([future])

        run_dir = tmp_path / "run"
        [completion] = list(Helper().run_examples([row], record_output_dir=run_dir, record_shard="step_5"))
        _, returned = await completion

        [written] = self._lines(run_dir / "rollouts-step_5.jsonl")
        assert returned["ng_agent_observations"] == observations
        assert written["ng_agent_observations"]["records"][0]["output"][0]["image_url"] is None
        rollout_id = maybe_rollout_id_from_run_body(written)
        assert written[NG_ROW_MEDIA_KEY]["dir"] == f"blobs/{rollout_id}"
        assert restore_row_media(written, capture_dirs=[capture_dir]) == returned
        # The capture's blob directory now holds the row's images, so deleting the capture would lose them.
        with pytest.raises(ValueError, match="row_media: inline"):
            Helper().run_examples(
                [row], record_output_dir=run_dir, record_shard="step_5", delete_model_call_capture=True
            )

    async def test_a_staged_shard_without_captures_publishes_rows_whose_images_are_beside_them(
        self, tmp_path: Path
    ) -> None:
        from nemo_gym.trajectory.row_media import NG_ROW_MEDIA_KEY, restore_row_media

        image = "data:image/png;base64," + "iVBORw0KGgo" * 400
        observations = {"source": "codex", "records": [{"output": [{"type": "input_image", "image_url": image}]}]}

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict={"row_media": "reference"})

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                result = {"reward": 1.0, "response": {}, "ng_agent_observations": deepcopy(observations)}
                future = Future()
                future.set_result(_CompletedRollout(row=examples[0], result=result, rollout_latency_ms=1.0))
                return iter([future])

        run_dir = tmp_path / "run"
        [completion] = list(
            Helper().run_examples(
                [TestEnrichRunResult._row()],
                record_output_dir=run_dir,
                record_shard="step_6",
                record_staging_dir=tmp_path / "local",
            )
        )
        _, returned = await completion

        [written] = self._lines(run_dir / "rollouts-step_6.jsonl")
        assert written[NG_ROW_MEDIA_KEY]["root"] == "rollouts_dir"
        assert written[NG_ROW_MEDIA_KEY]["dir"].startswith("rollouts-step_6_blobs/")
        assert restore_row_media(written, rollouts_dir=run_dir) == returned

    def test_a_shard_whose_every_rollout_failed_still_has_its_rollouts_file(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        writer = _RunRecordWriter(tmp_path, "step_9")
        writer.write({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "agent_run_error"})

        assert writer.rollouts_fpath.exists() and writer.rollouts_fpath.read_bytes() == b""
        assert len(self._lines(writer.failures_fpath)) == 1

    def test_a_writer_whose_shard_was_reopened_by_another_refuses_to_write(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        first = _RunRecordWriter(tmp_path, "step_4")
        second = _RunRecordWriter(tmp_path, "step_4")
        second.write({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0})

        with pytest.raises(RuntimeError, match="replaced by another writer"):
            first.write({TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0})
        assert [row[TASK_INDEX_KEY_NAME] for row in self._lines(second.rollouts_fpath)] == [0]

    async def test_the_written_record_joins_the_capture_its_row_names(self, tmp_path: Path) -> None:
        capture_dir = tmp_path / "capture"
        TestEnrichRunResult._store_call(capture_dir, "g1_g0_a0", "earlier", "a capture under the row's own key")
        TestEnrichRunResult._store_call(capture_dir, "someone-else", "theirs", "other")
        global_config = {"observability_enabled": True, "model_call_capture_dir": str(capture_dir)}
        keys: list[str] = []

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict=global_config)

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                keys.append(maybe_rollout_id_from_run_body(examples[0]))
                TestEnrichRunResult._store_call(capture_dir, keys[0], "mine", "first")
                future = Future()
                reply = {"reward": 1.0, ROLLOUT_ID_KEY_NAME: "someone-else"}
                future.set_result(_CompletedRollout(row=examples[0], result=reply, rollout_latency_ms=1.0))
                return iter([future])

        run_dir = tmp_path / "run"
        [completion] = list(
            Helper().run_examples([TestEnrichRunResult._row()], record_output_dir=run_dir, record_shard="s")
        )
        await completion

        [written] = self._lines(run_dir / "rollouts-s.jsonl")
        # The shard's own key: the row's id within the shard's run, never the reply's or the bare id.
        assert written[ROLLOUT_ID_KEY_NAME] == keys[0] == f"{written['_ng_run_id']}.g1_g0_a0"
        assert [call["model_call_id"] for call in written["ng_model_call_capture"]["calls"]] == ["mine"]

    def test_a_call_refused_by_dispatch_validation_keeps_the_existing_shard(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        _RunRecordWriter(tmp_path, "s").write({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0})

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict={})

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                raise ValueError("unknown agent")

        with pytest.raises(ValueError, match="unknown agent"):
            Helper().run_examples([TestEnrichRunResult._row()], record_output_dir=tmp_path, record_shard="s")
        assert [row["reward"] for row in self._lines(tmp_path / "rollouts-s.jsonl")] == [1.0]

    @pytest.mark.parametrize("staged", [False, True], ids=["written in place", "staged node-locally"])
    async def test_the_store_reads_a_shard_like_an_eval_run(self, tmp_path: Path, monkeypatch, staged: bool) -> None:
        """A failed /run lands as the typed failure row collection writes, and the Store recovers from the shard."""
        from nemo_gym.rollouts.rollout_collection import RUN_ID_KEY, RolloutStore, _failure_diagnostics

        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        scored_row = TestEnrichRunResult._row("g1_g0_a0")
        failed_row = {**TestEnrichRunResult._row("g2_g0_a0"), TASK_INDEX_KEY_NAME: 4, ROLLOUT_INDEX_KEY_NAME: 0}
        failure = {
            NG_FAILURE_CLASS_KEY: "agent_request_failed",
            "_ng_failure_type": "ClientConnectorError",
            "_ng_failure_message": "connection refused",
            "_ng_failure_http_status": None,
        }
        dispatched: list[dict] = []

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict={})

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                dispatched.extend(examples)
                futures = []
                for row in examples:
                    future = Future()
                    if row[TASK_INDEX_KEY_NAME] == 3:
                        result = _CompletedRollout(
                            row=row, result={"reward": 1.0, "response": {}}, rollout_latency_ms=1.0
                        )
                    else:
                        result = _CompletedRollout(
                            row=row,
                            result=dict(failure),
                            rollout_latency_ms=None,
                            diagnostics=_failure_diagnostics(failure),
                        )
                    future.set_result(result)
                    futures.append(future)
                return iter(futures)

        run_dir = tmp_path / "run"
        completions = list(
            Helper().run_examples(
                [scored_row, failed_row],
                record_output_dir=run_dir,
                record_shard="step_1",
                route_failures_to_sidecar=True,
                record_staging_dir=tmp_path / "local" if staged else None,
            )
        )
        results = {
            row[TASK_INDEX_KEY_NAME]: result for row, result in [await completion for completion in completions]
        }
        if staged:
            # Published after the last record, and the staging folder is gone.
            assert list((tmp_path / "local").iterdir()) == []
        # Dispatch ran on copies that name the shard's run; the caller's rows are untouched.
        assert all(RUN_ID_KEY in row for row in dispatched) and RUN_ID_KEY not in scored_row
        assert results[3]["reward"] == 1.0
        assert results[4][NG_FAILURE_CLASS_KEY] == "agent_request_failed"

        [written_failure] = self._lines(run_dir / "rollouts-step_1_failures.jsonl")
        assert written_failure["_ng_failure_record"]["failure"]["failure_kind"] == "agent_request_failed"
        assert written_failure[NG_FAILURE_CLASS_KEY] == "agent_request_failed"
        assert written_failure[NG_FAILURE_MAX_ATTEMPTS_KEY] == 3
        assert (written_failure[TASK_INDEX_KEY_NAME], written_failure[ROLLOUT_INDEX_KEY_NAME]) == (4, 0)
        # Records and inputs name the shard's run, as collection stamps its own.
        run_id = written_failure["_ng_failure_record"]["run_id"]
        assert written_failure[RUN_ID_KEY] == run_id
        materialized = self._lines(run_dir / "rollouts-step_1_materialized_inputs.jsonl")
        assert [row[TASK_INDEX_KEY_NAME] for row in materialized] == [3, 4]
        assert {row[RUN_ID_KEY] for row in materialized} == {run_id}
        assert (run_dir / "rollouts-step_1_manifest.json").is_file()
        # The shard's saved progress, as gym eval status and aggregation read it for any run.
        status = orjson.loads((run_dir / "rollouts-step_1_batch_status.json").read_bytes())
        assert status["tracking"] == "enabled"
        member = status["members"]["agent"]
        assert (member["completed_rollout_count"], member["remaining_rollout_count"]) == (1, 1)
        assert member["failures_by_class"] == {"agent_request_failed": 1}
        assert member["failures_by_kind"] == {"agent_request_failed": 1}

        # The Store reads the shard as it reads an eval run: the expected rows, the selected successes, the failures,
        # and the rollouts it would run again.
        store = RolloutStore.read(run_dir / "rollouts-step_1.jsonl")
        assert store is not None
        assert store.manifest.run_id == run_id
        # A verified manifest with every attempt reserved, so resume and recovery accept the shard like a run.
        assert store.manifest.legacy_import is False
        assert store.manifest.next_attempt == {f"{run_id}.g1_g0_a0": 1, f"{run_id}.g2_g0_a0": 1}
        from nemo_gym.rollouts.rollout_recovery import RunManifest, manifest_path_for, validate_resume

        shard = run_dir / "rollouts-step_1.jsonl"
        saved = RunManifest.model_validate_json(manifest_path_for(shard).read_bytes())
        assert validate_resume(manifest_path_for(shard), saved, run_dir / "rollouts-step_1_materialized_inputs.jsonl")
        resumed = RolloutStore.start_or_resume(shard, lambda: (materialized, saved), resume=True)
        assert [row[TASK_INDEX_KEY_NAME] for row in resumed.pending()] == [4]
        assert [record.read()["reward"] for record in store.selected_records("success").values()] == [1.0]
        [failed] = store.failures()
        assert failed[NG_FAILURE_CLASS_KEY] == "agent_request_failed"
        assert [row[TASK_INDEX_KEY_NAME] for row in store.pending()] == [4]

    def test_a_shard_without_a_configuration_identity_is_recorded_and_says_it_will_not_resume(
        self, tmp_path: Path
    ) -> None:
        from nemo_gym.rollouts.rollout_collection import RolloutStore, _RunRecordWriter

        rows = [{AGENT_REF_KEY_NAME: {"name": "a"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}]
        # The running configuration does not name the rows' agent, so there is no identity a resume could match.
        with pytest.warns(UserWarning, match="will not resume"):
            writer = _RunRecordWriter(tmp_path, "step_1", rows=rows, global_config={})
        assert writer.manifest.config_digest == "unrecorded"
        assert writer.manifest.next_attempt == {"0-0": 1}
        writer.write({**rows[0], "_ng_run_id": writer.run_id, "reward": 1.0})
        store = RolloutStore.read(writer.rollouts_fpath)
        assert store is not None and len(store.selected_records("success")) == 1

    def test_every_reopening_invalidates_earlier_writers_even_when_inodes_recur(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        first = _RunRecordWriter(tmp_path, "step_1")
        second = _RunRecordWriter(tmp_path, "step_1")
        third = _RunRecordWriter(tmp_path, "step_1")
        # The filesystem may hand the third shard file the number the first writer remembers for its own.
        first._generation = third.rollouts_fpath.stat().st_ino
        scored = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0}
        failed = {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "agent_run_error"}
        for stale, result in ((first, scored), (first, failed), (second, scored)):
            with pytest.raises(RuntimeError, match="replaced by another writer"):
                stale.write(result)
        assert self._lines(third.rollouts_fpath) == [] and self._lines(third.failures_fpath) == []
        third.write(scored)
        assert self._lines(third.rollouts_fpath) == [scored]
        # Another label is another shard, written independently.
        _RunRecordWriter(tmp_path, "step_2").write(scored)
        assert self._lines(tmp_path / "rollouts-step_2.jsonl") == [scored]

    @pytest.mark.parametrize(
        "missing",
        [[TASK_INDEX_KEY_NAME], [ROLLOUT_INDEX_KEY_NAME], [TASK_INDEX_KEY_NAME, ROLLOUT_INDEX_KEY_NAME]],
        ids=["task index", "rollout index", "both"],
    )
    def test_recording_rows_without_indices_are_refused_before_the_shard_is_replaced(
        self, tmp_path: Path, missing: list[str]
    ) -> None:
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        main, sidecar = run_dir / "rollouts-step_1.jsonl", run_dir / "rollouts-step_1_failures.jsonl"
        main.write_bytes(b'{"reward": 1.0}\n')
        sidecar.write_bytes(b'{"_ng_failure_class": "agent_run_error"}\n')
        row = {key: value for key, value in TestEnrichRunResult._row().items() if key not in missing}

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict={})

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                raise AssertionError("a refused recording call must not dispatch")

        with pytest.raises(ValueError, match="missing required fields"):
            Helper().run_examples([row], record_output_dir=run_dir, record_shard="step_1")
        assert main.read_bytes() == b'{"reward": 1.0}\n'
        assert sidecar.read_bytes() == b'{"_ng_failure_class": "agent_run_error"}\n'

    def test_shard_status_writes_are_throttled_and_end_current(self, tmp_path: Path, monkeypatch) -> None:
        import nemo_gym.rollouts.batch_status as batch_status
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        monkeypatch.setattr(batch_status, "BATCH_STATUS_WRITE_INTERVAL_SECONDS", 3600.0)
        rows = [
            {AGENT_REF_KEY_NAME: {"name": "a"}, TASK_INDEX_KEY_NAME: index, ROLLOUT_INDEX_KEY_NAME: 0}
            for index in range(3)
        ]
        writer = _RunRecordWriter(tmp_path, "step_1", rows=rows, status_rows=[dict(row) for row in rows])

        def completed() -> int:
            status = orjson.loads(writer.status_fpath.read_bytes())
            return status["members"]["a"]["completed_rollout_count"]

        assert completed() == 0
        writer.write({**rows[0], "reward": 1.0})
        assert completed() == 1  # the first durable progress is written at once
        writer.write({**rows[1], "reward": 1.0})
        assert completed() == 1  # the next write waits for the interval
        writer.flush_status()
        assert completed() == 2  # a caller that stops early flushes through the iterator's close
        writer.write({**rows[2], "reward": 1.0})
        assert completed() == 3  # the last expected record is always written

        # The last expected row may be an omitted row the shard does not keep: the status still ends current.
        writer = _RunRecordWriter(tmp_path, "step_2", rows=rows, status_rows=[dict(row) for row in rows])
        writer.write({**rows[0], "reward": 1.0})
        writer.write({**rows[1], "reward": 1.0})
        assert completed() == 1
        assert writer.write({**rows[2], NG_FAILURE_CLASS_KEY: "cancelled", NG_NO_PERSIST_KEY: True}) is None
        member = orjson.loads(writer.status_fpath.read_bytes())["members"]["a"]
        assert (member["completed_rollout_count"], member["remaining_rollout_count"]) == (2, 1)

    async def test_a_reused_row_is_recorded_under_the_shard_run(self, tmp_path: Path, monkeypatch) -> None:
        """A row that carries an earlier run's id is dispatched and saved under the shard's run, so the Store reads it."""
        from nemo_gym.rollouts.rollout_collection import RUN_ID_KEY, RolloutStore, _failure_diagnostics

        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        row = {**TestEnrichRunResult._row("g7_g0_a0"), RUN_ID_KEY: "an-earlier-run"}
        failure = {NG_FAILURE_CLASS_KEY: "agent_request_failed", "_ng_failure_message": "connection refused"}

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict={})

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                future = Future()
                future.set_result(
                    _CompletedRollout(
                        row=examples[0],
                        result=dict(failure),
                        rollout_latency_ms=None,
                        diagnostics=_failure_diagnostics(failure),
                    )
                )
                return iter([future])

        run_dir = tmp_path / "run"
        [completion] = list(
            Helper().run_examples(
                [row], record_output_dir=run_dir, record_shard="step_2", route_failures_to_sidecar=True
            )
        )
        await completion
        [written] = self._lines(run_dir / "rollouts-step_2_failures.jsonl")
        store = RolloutStore.read(run_dir / "rollouts-step_2.jsonl")
        assert (
            written[RUN_ID_KEY] == written["_ng_failure_record"]["run_id"] == store.manifest.run_id != "an-earlier-run"
        )
        assert [failed[NG_FAILURE_CLASS_KEY] for failed in store.failures()] == ["agent_request_failed"]
        assert row[RUN_ID_KEY] == "an-earlier-run"  # the caller's row is untouched

    @pytest.mark.parametrize("other", ["0", "1"], ids=["same rollout", "distinct rollout"])
    def test_rows_that_would_share_a_rollout_in_the_shard_are_refused_before_dispatch(
        self, tmp_path: Path, other: str
    ) -> None:
        from nemo_gym.rollouts.rollout_collection import RUN_ID_KEY

        earlier = "a" * 32
        # A row an earlier shard returned, fed back beside a new row: `<earlier run>.0` and `0` both become
        # `<this run>.0`.
        fed_back = {**TestEnrichRunResult._row(f"{earlier}.0"), RUN_ID_KEY: earlier}
        new = {**TestEnrichRunResult._row(other), TASK_INDEX_KEY_NAME: 9}
        dispatched: list[dict] = []
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        existing = run_dir / "rollouts-step_2.jsonl"
        existing.write_bytes(b'{"reward": 1.0}\n')

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict={})

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                dispatched.extend(examples)
                return iter([])

        if other == "0":
            with pytest.raises(ValueError, match=rf"rows 0 and 1 \(rollout ids '{earlier}\.0' and '0'\)"):
                Helper().run_examples([fed_back, new], record_output_dir=run_dir, record_shard="step_2")
            assert dispatched == [] and existing.read_bytes() == b'{"reward": 1.0}\n'
        else:
            Helper().run_examples([fed_back, new], record_output_dir=run_dir, record_shard="step_2")
            run_id = dispatched[0][RUN_ID_KEY]
            assert [row[ROLLOUT_ID_KEY_NAME] for row in dispatched] == [f"{run_id}.0", f"{run_id}.1"]

    def test_a_rollout_id_too_long_for_its_capture_files_is_refused_before_dispatch(self, tmp_path: Path) -> None:
        from nemo_gym.core.episode_context import MAX_ROLLOUT_ID_LENGTH

        # With the 33-character run-id prefix, the longest id that fits and the next one up.
        fits = TestEnrichRunResult._row("x" * (MAX_ROLLOUT_ID_LENGTH - 33))
        too_long = TestEnrichRunResult._row("x" * (MAX_ROLLOUT_ID_LENGTH - 32))
        dispatched: list[dict] = []

        class Helper(RolloutCollectionHelper):
            def setup_server_client(self, head_server_config=None):
                return SimpleNamespace(global_config_dict={})

            def _run_examples_with_metadata(self, examples, *args, **kwargs):
                dispatched.extend(examples)
                return iter([])

        with pytest.raises(
            ValueError, match=rf"is {MAX_ROLLOUT_ID_LENGTH + 1} bytes, more than the {MAX_ROLLOUT_ID_LENGTH}"
        ):
            Helper().run_examples([too_long], record_output_dir=tmp_path, record_shard="s")
        assert dispatched == [] and not (tmp_path / "rollouts-s.jsonl").exists()
        Helper().run_examples([fits], record_output_dir=tmp_path, record_shard="s")
        [row] = dispatched
        # The capture files of its highest allowed attempt still fit a file name.
        assert len(f"{row[ROLLOUT_ID_KEY_NAME]}-a9999.capture.incomplete") == 255

    def test_a_superseded_writer_leaves_the_newer_shard_status_alone(self, tmp_path: Path) -> None:
        from nemo_gym.rollouts.rollout_collection import _RunRecordWriter

        rows = [
            {AGENT_REF_KEY_NAME: {"name": "a"}, TASK_INDEX_KEY_NAME: index, ROLLOUT_INDEX_KEY_NAME: 0}
            for index in range(2)
        ]
        first = _RunRecordWriter(tmp_path, "step_1", rows=rows, status_rows=[dict(row) for row in rows])
        first.write({**rows[0], "reward": 1.0})
        second = _RunRecordWriter(tmp_path, "step_1", rows=rows, status_rows=[dict(row) for row in rows])
        before = second.status_fpath.read_bytes()
        first.flush_status()
        with pytest.raises(RuntimeError, match="replaced by another writer"):
            first.write({**rows[1], "reward": 1.0})
        assert second.status_fpath.read_bytes() == before
        assert orjson.loads(before)["members"]["a"]["completed_rollout_count"] == 0


@pytest.mark.parametrize("retain_results", [False, True])
async def test_run_status_is_written_without_a_manifest_and_recovers_on_resume(
    tmp_path: Path, empty_global_config: MagicMock, retain_results: bool
) -> None:
    source = tmp_path / "input.jsonl"
    source.write_bytes(
        b"".join(
            orjson.dumps({"agent_ref": {"name": "a"}, "responses_create_params": {"input": []}, "x": index}) + b"\n"
            for index in range(2)
        )
    )
    output = tmp_path / "rollouts.jsonl"
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(output),
        disable_aggregation=True,
        upload_rollouts=False,
        retain_results_in_memory=retain_results,
    )

    class Helper(RolloutCollectionHelper):
        def _run_examples_with_metadata(self, examples, *args, **kwargs):
            status = orjson.loads((tmp_path / "rollouts_batch_status.json").read_bytes())
            assert status["members"]["a"]["expected_rollout_count"] == 2
            futures = []
            for row in examples:
                future = Future()
                result = {"response": {}, "reward": 1.0}
                if row["x"] == 1 and not config.resume_from_cache:
                    result[NG_FAILURE_CLASS_KEY] = AGENT_RUN_ERROR_FAILURE_CLASS
                future.set_result(_CompletedRollout(row=row, result=result, rollout_latency_ms=None))
                futures.append(future)
            return futures

    await Helper().run_from_config(config)
    member = orjson.loads((tmp_path / "rollouts_batch_status.json").read_bytes())["members"]["a"]
    assert member["completed_rollout_count"] == member["remaining_rollout_count"] == 1
    assert member["failures_by_class"] == {AGENT_RUN_ERROR_FAILURE_CLASS: 1}
    assert member["aggregation_status"] == "deferred"

    config.resume_from_cache = True
    await Helper().run_from_config(config)
    member = orjson.loads((tmp_path / "rollouts_batch_status.json").read_bytes())["members"]["a"]
    assert member["expected_rollout_count"] == member["completed_rollout_count"] == 2
    assert member["remaining_rollout_count"] == 0
    assert member["failures_by_class"] == {}


async def test_run_status_ends_current_when_a_step_after_collection_fails(tmp_path, empty_global_config, monkeypatch):
    """Results persisted inside the write throttle reach the status file even when aggregation fails afterwards."""
    import nemo_gym.rollouts.batch_status as batch_status

    monkeypatch.setattr(batch_status, "BATCH_STATUS_WRITE_INTERVAL_SECONDS", 3600.0)
    source = tmp_path / "input.jsonl"
    source.write_bytes(
        b"".join(b'{"agent_ref":{"name":"a"},"responses_create_params":{"input":[]}}\n' for _ in range(2))
    )
    output = tmp_path / "rollouts.jsonl"
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(output),
        upload_rollouts=False,
        retain_results_in_memory=False,
    )

    async def aggregation_fails(self, *args, **kwargs):
        raise RuntimeError("aggregation failed after collection")

    monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", aggregation_fails)

    class Helper(RolloutCollectionHelper):
        def _run_examples_with_metadata(self, examples, *args, **kwargs):
            futures = []
            for row in examples:
                future = Future()
                future.set_result(_CompletedRollout(row=row, result={"reward": 1.0}, rollout_latency_ms=None))
                futures.append(future)
            return futures

    with pytest.raises(RuntimeError, match="aggregation failed"):
        await Helper().run_from_config(config)
    member = orjson.loads((tmp_path / "rollouts_batch_status.json").read_bytes())["members"]["a"]
    assert (member["completed_rollout_count"], member["remaining_rollout_count"]) == (2, 0)


async def test_run_status_errors_do_not_abort_collection(tmp_path, empty_global_config, monkeypatch, caplog):
    """A status that cannot be built is disabled with its reason, while collection goes on and saves its results.

    Rows that do not belong to the run never reach the status: the Store refuses them when it opens the run.
    """
    from nemo_gym.config.config_types import ConfigError
    from nemo_gym.rollouts.batch_status import RunStatusTracker

    source = tmp_path / "input.jsonl"
    source.write_bytes(b'{"agent_ref":{"name":"a"},"responses_create_params":{"input":[]}}\n')
    output = tmp_path / "rollouts.jsonl"
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(output),
        disable_aggregation=True,
        upload_rollouts=False,
        retain_results_in_memory=False,
    )

    def refuse(self, *args, **kwargs):
        raise ConfigError("status rows do not match this run")

    monkeypatch.setattr(RunStatusTracker, "build_status", refuse)

    class Helper(RolloutCollectionHelper):
        def _run_examples_with_metadata(self, examples, *args, **kwargs):
            futures = []
            for row in examples:
                future = Future()
                future.set_result(_CompletedRollout(row=row, result={"reward": 1.0}, rollout_latency_ms=None))
                futures.append(future)
            return futures

    await Helper().run_from_config(config)
    assert orjson.loads(output.read_bytes())["reward"] == 1.0
    status = orjson.loads((tmp_path / "rollouts_batch_status.json").read_bytes())
    assert status["tracking"] == "disabled" and status["reason"] == "ConfigError"
    assert caplog.text.count("Run status disabled") == 1


async def test_review_run_status_keeps_payloads_out_and_uses_separate_output_names(
    tmp_path, empty_global_config, monkeypatch
):
    from nemo_gym.rollouts.batch_status import RunStatusTracker

    source = tmp_path / "input.jsonl"
    source.write_bytes(
        b"".join(
            orjson.dumps({"agent_ref": {"name": "a"}, "responses_create_params": {"input": "x" * 1000}, "x": index})
            + b"\n"
            for index in range(2)
        )
    )
    compact_rows = []

    class Tracker(RunStatusTracker):
        def __init__(self, path, rows):
            assert not isinstance(rows, list)

            def compact():
                for row in rows:
                    assert "responses_create_params" not in row
                    compact_rows.append(row)
                    yield row

            super().__init__(path, compact())

    monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "RunStatusTracker", Tracker)

    class Helper(RolloutCollectionHelper):
        def _run_examples_with_metadata(self, examples, *args, **kwargs):
            futures = []
            for row in examples:
                future = Future()
                future.set_result(_CompletedRollout(row=row, result={"reward": 1.0}, rollout_latency_ms=None))
                futures.append(future)
            return futures

    for stem, limit in (("math", 1), ("gsm8k", 2)):
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(source),
            output_jsonl_fpath=str(tmp_path / f"{stem}.jsonl"),
            limit=limit,
            disable_aggregation=True,
            upload_rollouts=False,
        )
        await Helper().run_from_config(config)
        config.resume_from_cache = True
        await Helper().run_from_config(config)
    assert len(compact_rows) == 6
    for stem, expected in (("math", 1), ("gsm8k", 2)):
        status = orjson.loads((tmp_path / f"{stem}_batch_status.json").read_bytes())
        assert status["members"]["a"]["expected_rollout_count"] == expected
        assert status["members"]["a"]["completed_rollout_count"] == expected


async def test_fresh_run_clears_old_status_before_tracker_construction(tmp_path, empty_global_config, monkeypatch):
    source = tmp_path / "input.jsonl"
    source.write_bytes(b'{"agent_ref":{"name":"a"},"responses_create_params":{"input":[]}}\n')
    output = tmp_path / "rollouts.jsonl"
    status_path = tmp_path / "rollouts_batch_status.json"
    status_path.write_bytes(b'{"updated_at":"old-run","members":{"old":{}}}')
    previous_status_exists = []

    def tracker(path, rows):
        previous_status_exists.append(path.exists())
        raise ValueError("private configuration")

    monkeypatch.setattr(nemo_gym.rollouts.rollout_collection, "RunStatusTracker", tracker)

    class Helper(RolloutCollectionHelper):
        def _run_examples_with_metadata(self, examples, *args, **kwargs):
            future = Future()
            future.set_result(_CompletedRollout(row=examples[0], result={"reward": 1.0}, rollout_latency_ms=None))
            return [future]

    await Helper().run_from_config(
        RolloutCollectionConfig(
            input_jsonl_fpath=str(source),
            output_jsonl_fpath=str(output),
            disable_aggregation=True,
            upload_rollouts=False,
        )
    )
    assert previous_status_exists == [False]
    status = orjson.loads(status_path.read_bytes())
    assert status["tracking"] == "disabled"
    assert status["reason"] == "ValueError"
    assert status["updated_at"] != "old-run"
    assert "private configuration" not in status_path.read_text()
    assert orjson.loads(output.read_bytes())["reward"] == 1.0


class TestRunStatusFiles:
    def test_status_rows_carry_the_failure_kind_and_the_model_final_mark(self) -> None:
        from nemo_gym.rollouts.rollout_collection import NG_FAILURE_COUNTS_AS_ZERO_KEY, _batch_status_row

        settled = {
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
            NG_FAILURE_CLASS_KEY: "agent_run_error",
            "_ng_failure_record": {"failure": {"failure_kind": "harness_failed"}},
            NG_FAILURE_COUNTS_AS_ZERO_KEY: True,
            "big": "x" * 100,
        }
        status = _batch_status_row(settled, {(0, 0): {"name": "a"}})
        assert status["failure_kind"] == "harness_failed" and status["_ng_model_final"] is True
        assert "big" not in status and status[AGENT_REF_KEY_NAME] == {"name": "a"}
        # A plain failure names its kind and is not final; a success carries neither mark.
        failed = _batch_status_row(
            {**settled, NG_FAILURE_COUNTS_AS_ZERO_KEY: False, "failure_kind": "judge_failed"}, {}
        )
        assert failed["failure_kind"] == "judge_failed" and "_ng_model_final" not in failed
        assert "failure_kind" not in _batch_status_row(
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1}, {}
        )

    @pytest.mark.parametrize(
        ("metrics", "expected"),
        [
            pytest.param([{"agent_ref": {"name": "a"}, "mean/reward": 1.0}], "complete", id="aggregated"),
            pytest.param(None, "error", id="aggregation failed"),
        ],
    )
    def test_aggregation_marks_each_shard_status_and_keeps_its_counts(
        self, tmp_path: Path, metrics: list | None, expected: str
    ) -> None:
        from nemo_gym.rollouts.rollout_collection import _refresh_shard_status_aggregation

        shard = tmp_path / "rollouts-rs0.jsonl"
        status_fpath = tmp_path / "rollouts-rs0_batch_status.json"
        member = {"expected_rollout_count": 2, "completed_rollout_count": 2, "aggregation_status": "deferred"}
        status_fpath.write_bytes(orjson.dumps({"tracking": "enabled", "members": {"a": member}}))
        metrics_fpath = None
        if metrics is not None:
            metrics_fpath = tmp_path / "rollouts_aggregate_metrics.json"
            metrics_fpath.write_bytes(orjson.dumps(metrics))

        _refresh_shard_status_aggregation([str(shard)], metrics_fpath)

        refreshed = orjson.loads(status_fpath.read_bytes())["members"]["a"]
        assert refreshed == {**member, "aggregation_status": expected}
        assert not (tmp_path / "rollouts_batch_status.json").exists(), "the merged output gets no status of its own"

    def test_an_unwritable_shard_status_never_fails_the_aggregation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        import nemo_gym.rollouts.rollout_collection as rollout_collection

        shards = [tmp_path / "rollouts-rs0.jsonl", tmp_path / "rollouts-rs1.jsonl"]
        for shard in shards:
            member = {"expected_rollout_count": 1, "aggregation_status": "deferred"}
            (tmp_path / f"{shard.stem}_batch_status.json").write_bytes(
                orjson.dumps({"tracking": "enabled", "members": {"a": member}})
            )
        real_write = rollout_collection._atomic_write_json

        def write(path, payload):
            if "rs0" in path.name:
                raise PermissionError("read-only")
            real_write(path, payload)

        monkeypatch.setattr(rollout_collection, "_atomic_write_json", write)

        rollout_collection._refresh_shard_status_aggregation([str(shard) for shard in shards], None)

        assert "Could not update the run status" in caplog.text
        second = orjson.loads((tmp_path / "rollouts-rs1_batch_status.json").read_bytes())
        assert second["members"]["a"]["aggregation_status"] == "error"


async def test_run_status_keeps_results_persisted_inside_the_throttle_when_the_run_fails(
    tmp_path: Path, empty_global_config: MagicMock
) -> None:
    source = tmp_path / "input.jsonl"
    source.write_bytes(
        b"".join(
            orjson.dumps({"agent_ref": {"name": "a"}, "responses_create_params": {"input": []}, "x": index}) + b"\n"
            for index in range(3)
        )
    )
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
        disable_aggregation=True,
        upload_rollouts=False,
    )

    class Helper(RolloutCollectionHelper):
        def _run_examples_with_metadata(self, examples, *args, **kwargs):
            futures = []
            for row in examples:
                future = Future()
                if row["x"] == 2:
                    future.set_exception(RuntimeError("the cluster went away"))
                else:
                    future.set_result(_CompletedRollout(row=row, result={"reward": 1.0}, rollout_latency_ms=None))
                futures.append(future)
            return futures

    with pytest.raises(RuntimeError, match="the cluster went away"):
        await Helper().run_from_config(config)

    member = orjson.loads((tmp_path / "rollouts_batch_status.json").read_bytes())["members"]["a"]
    assert (member["completed_rollout_count"], member["remaining_rollout_count"]) == (2, 1)


@pytest.mark.parametrize("fed_back", [True, False], ids=["returned row fed back", "indices numbered again"])
async def test_a_shard_records_only_the_model_calls_of_its_own_dispatch(tmp_path: Path, fed_back: bool) -> None:
    """Two shards that dispatch the same task and rollout keep their model calls apart."""
    capture_dir = tmp_path / "capture"
    global_config = {
        "observability_enabled": True,
        "model_call_capture_dir": str(capture_dir),
        "agent": {"responses_api_agents": {"impl": {}}},
    }
    row = {
        "responses_create_params": {"input": []},
        AGENT_REF_KEY_NAME: {"name": "agent"},
        TASK_INDEX_KEY_NAME: 0,
        ROLLOUT_INDEX_KEY_NAME: 0,
    }
    calls = iter(["step_1 call", "step_2 call"])

    class Helper(RolloutCollectionHelper):
        def setup_server_client(self, head_server_config=None):
            return SimpleNamespace(global_config_dict=global_config)

        def _run_examples_with_metadata(self, examples, *args, **kwargs):
            # The model server stages each call under the capture key of the request that made it.
            call = next(calls)
            TestEnrichRunResult._store_call(capture_dir, maybe_rollout_id_from_run_body(examples[0]), call, call)
            future = Future()
            future.set_result(
                _CompletedRollout(row=examples[0], result={"reward": 1.0, "response": {}}, rollout_latency_ms=1.0)
            )
            return iter([future])

    run_dir = tmp_path / "run"
    [first] = list(Helper().run_examples([row], record_output_dir=run_dir, record_shard="step_1"))
    returned_row, _ = await first
    [second] = list(
        Helper().run_examples(
            [returned_row if fed_back else dict(row)], record_output_dir=run_dir, record_shard="step_2"
        )
    )
    second_row, returned = await second
    # A row fed back is renamed into the new shard, not nested under both.
    assert second_row[ROLLOUT_ID_KEY_NAME] == f"{second_row['_ng_run_id']}.0-0"

    for shard, call in (("step_1", "step_1 call"), ("step_2", "step_2 call")):
        [written] = TestRunRecordWriter._lines(run_dir / f"rollouts-{shard}.jsonl")
        assert [c["model_call_id"] for c in written["ng_model_call_capture"]["calls"]] == [call]
    assert [c["model_call_id"] for c in returned["ng_model_call_capture"]["calls"]] == ["step_2 call"]


async def test_a_recorded_shard_resumes_through_the_eval_entry_point(
    tmp_path: Path, empty_global_config: MagicMock
) -> None:
    """``gym eval run`` with ``resume_from_cache`` on a recorded shard runs only what the shard still lacks."""
    from nemo_gym.rollouts.rollout_collection import RolloutStore, _failure_diagnostics
    from nemo_gym.rollouts.rollout_records import logical_rollout_id

    rows = [
        {
            AGENT_REF_KEY_NAME: {"name": "a"},
            "responses_create_params": {"input": [{"role": "user", "content": f"q{index}"}]},
            TASK_INDEX_KEY_NAME: index,
            ROLLOUT_INDEX_KEY_NAME: 0,
        }
        for index in range(2)
    ]
    failure = {NG_FAILURE_CLASS_KEY: "agent_request_failed", "_ng_failure_message": "connection refused"}
    dispatched: list[list[int]] = []

    class Helper(RolloutCollectionHelper):
        def _run_examples_with_metadata(self, examples, *args, **kwargs):
            dispatched.append([row[TASK_INDEX_KEY_NAME] for row in examples])
            futures = []
            for row in examples:
                future = Future()
                if row[TASK_INDEX_KEY_NAME] == 1 and len(dispatched) == 1:
                    outcome = _CompletedRollout(
                        row=row,
                        result=dict(failure),
                        rollout_latency_ms=None,
                        diagnostics=_failure_diagnostics(failure),
                    )
                else:
                    outcome = _CompletedRollout(
                        row=row, result={"response": {}, "reward": 1.0}, rollout_latency_ms=1.0
                    )
                future.set_result(outcome)
                futures.append(future)
            return iter(futures)

    run_dir = tmp_path / "run"
    for completion in Helper().run_examples(
        rows, record_output_dir=run_dir, record_shard="step_1", route_failures_to_sidecar=True
    ):
        await completion

    shard = run_dir / "rollouts-step_1.jsonl"
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(run_dir / "rollouts-step_1_materialized_inputs.jsonl"),
        output_jsonl_fpath=str(shard),
        resume_from_cache=True,
        disable_aggregation=True,
        upload_rollouts=False,
    )
    await Helper().run_from_config(config)

    assert dispatched == [[0, 1], [1]]
    store = RolloutStore.read(shard)
    assert sorted(identity for identity, _ in store.selected_records("success")) == sorted(
        logical_rollout_id(row)
        for row in TestRunRecordWriter._lines(run_dir / "rollouts-step_1_materialized_inputs.jsonl")
    )


@pytest.mark.parametrize("path", ["gym eval run", "run_examples with enrich_results"])
async def test_a_run_that_is_not_a_shard_keeps_its_rollout_ids_and_capture_keys(
    tmp_path: Path, empty_global_config: MagicMock, path: str
) -> None:
    """Only a recorded shard scopes its rollout ids: a plain run dispatches every row under its own id and key."""
    rows = [
        {AGENT_REF_KEY_NAME: {"name": "a"}, "responses_create_params": {"input": []}, "x": 0},
        {AGENT_REF_KEY_NAME: {"name": "a"}, "responses_create_params": {"input": []}, ROLLOUT_ID_KEY_NAME: "task-7"},
    ]
    dispatched: list[dict] = []

    class Helper(RolloutCollectionHelper):
        def _run_examples_with_metadata(self, examples, *args, **kwargs):
            dispatched.extend(examples)
            futures = []
            for row in examples:
                future = Future()
                future.set_result(
                    _CompletedRollout(row=row, result={"response": {}, "reward": 1.0}, rollout_latency_ms=1.0)
                )
                futures.append(future)
            return iter(futures)

    if path == "gym eval run":
        source = tmp_path / "input.jsonl"
        source.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
        output = tmp_path / "rollouts.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(source),
            output_jsonl_fpath=str(output),
            disable_aggregation=True,
            upload_rollouts=False,
        )
        await Helper().run_from_config(config)
        saved = [orjson.loads(line) for line in output.read_bytes().splitlines()]
    else:
        given = [{**row, TASK_INDEX_KEY_NAME: index, ROLLOUT_INDEX_KEY_NAME: 0} for index, row in enumerate(rows)]
        saved = [
            result
            for _, result in [await completion for completion in Helper().run_examples(given, enrich_results=True)]
        ]

    # The ids and capture keys are the ones Gym derived before shards existed: "<task>-<rollout>" or the row's own id.
    assert sorted(maybe_rollout_id_from_run_body(row) for row in dispatched) == ["0-0", "task-7"]
    assert sorted(row.get(ROLLOUT_ID_KEY_NAME) or "" for row in dispatched) == ["", "task-7"]
    assert sorted(maybe_rollout_id_from_run_body(result) for result in saved) == ["0-0", "task-7"]


@pytest.mark.parametrize(
    "configured,selected,expected",
    [(None, None, "1.0"), ("2.0", None, "2.0"), ("2.0", "1.0", "1.0"), ("1.0", "2.0", "2.0")],
)
@pytest.mark.parametrize("mode", ["raw", "enriched", "recorded"])
@pytest.mark.parametrize("envelope", ["direct", "success", "failure"])
@pytest.mark.parametrize("collision", [False, True])
async def test_returned_and_stored_projection_share_one_decision(
    tmp_path, configured, selected, expected, mode, envelope, collision
):
    config = {"model_call_capture": {"trajectory_schema_version": configured}} if configured else {}
    row = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, AGENT_REF_KEY_NAME: {"name": "agent"}, "task_id": "task"}
    if envelope != "direct":
        row.update(
            task_id={"taskset": "test", "task_id": "task"}, task_input={"responses_create_params": {"input": "solve"}}
        )
    primary = {
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}]
    }

    class Helper(RolloutCollectionHelper):
        def setup_server_client(self, head_server_config=None):
            return SimpleNamespace(global_config_dict=config)

        def _run_examples_with_metadata(self, examples, *args, **kwargs):
            dispatched = examples[0]
            conversation = [
                {"type": "function_call", "call_id": "stable", "name": "bash", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "stable", "output": "done"},
            ]
            bundle = {
                "schema_version": "2.0",
                "source": "test",
                "records": [
                    {"kind": "agent_invocation", "invocation_id": "root", "conversation": deepcopy(conversation)},
                    {
                        "kind": "tool_call",
                        "invocation_id": "root",
                        "tool_call_id": "stable",
                        "native_tool_call_id": "native",
                        "span_id": "attempt",
                        "status": "completed",
                    },
                ],
            }
            trajectory = {
                "schema_version": "1.0",
                "task_id": str(dispatched["task_id"]),
                "rollout_id": maybe_rollout_id_from_run_body(dispatched),
                "invocations": [{"invocation_id": "root", "conversation": conversation}],
            }
            if collision:
                # Only the trajectory has this independent ID. Reflecting a second
                # bundle-only projection would incorrectly restore the native ID.
                trajectory["turns"] = [
                    {
                        "invocation_id": "root",
                        "task_id": trajectory["task_id"],
                        "rollout_id": trajectory["rollout_id"],
                        "turn_no": 1,
                        "timestamp": 1.0,
                        "step_count": 1,
                        "question": [{"type": "message", "id": "native", "role": "user", "content": "unrelated"}],
                    }
                ]
            evidence = {
                "ng_agent_observations": bundle,
                "ng_trajectory": trajectory,
                "response": deepcopy(primary),
                "reward": 1.0,
            }
            if envelope == "direct":
                reply = evidence
            else:
                identity = nemo_gym.rollouts.rollout_collection._episode_request_body(dispatched)
                reply = {"episode_id": identity["episode_id"], "task_id": identity["task"]["task_id"]}
                if envelope == "success":
                    reply["result"] = evidence
                else:
                    reply["failure"] = {
                        "failure_kind": "agent_request_failed",
                        "failure_reason": "failed",
                        "stage": "agent",
                        "terminal": False,
                        "partial_response": deepcopy(primary),
                        "agent_observations": bundle,
                        "trajectory": trajectory,
                    }
            future = Future()
            future.set_result(_CompletedRollout(row=dispatched, result=reply, rollout_latency_ms=1.0))
            return iter([future])

    options = {"enrich_results": mode == "enriched", "trajectory_schema_version": selected}
    if mode == "recorded":
        options.update(record_output_dir=tmp_path, record_shard="test")
    _, result = await next(Helper().run_examples([row], **options))
    if envelope == "failure":
        container, bundle_key, trajectory_key = result["failure"], "agent_observations", "trajectory"
        assert container["partial_response"] == primary
    else:
        container = result if envelope == "direct" else result["result"]
        bundle_key, trajectory_key = "ng_agent_observations", "ng_trajectory"
        assert container["response"] == primary and container["reward"] == 1
    bundle = container[bundle_key]
    observed = next(record for record in bundle["records"] if record["kind"] == "tool_call")
    expected_call = "stable" if expected == "2.0" or collision else "native"
    assert bundle.get("schema_version", "1.0") == expected
    assert observed["tool_call_id"] == expected_call
    assert container[trajectory_key]["invocations"][0]["conversation"][0]["call_id"] == expected_call
    if mode != "raw":
        assert result["ng_trajectory"] == container[trajectory_key]
        assert result["ng_trajectory"]["schema_version"] == expected
        assert result["ng_trajectory"]["tool_calls"][0]["tool_call_id"] == expected_call
    if mode == "recorded":
        filename = "rollouts-test_failures.jsonl" if envelope == "failure" else "rollouts-test.jsonl"
        [saved] = [json.loads(line) for line in (tmp_path / filename).read_text().splitlines()]
        assert saved["ng_trajectory"] == result["ng_trajectory"]
        assert saved["ng_agent_observations"] == bundle


@pytest.mark.parametrize("companion", ["absent", "present", "counted_missing", "counted_failure"])
async def test_offline_environment_status_is_independent_of_input_companion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, companion: str
) -> None:
    async def post(server_name, url_path, json, **kwargs):
        assert server_name == "environment" and url_path == "/aggregate_metrics"
        return FakeResponse(200, compute_aggregate_metrics(json.verify_responses).model_dump())

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = _environment_server_config()
    output = tmp_path / "rollouts-taskset.jsonl"
    row = {
        NG_ENVIRONMENT_SERVER_KEY: "environment",
        TASK_INDEX_KEY_NAME: 0,
        ROLLOUT_INDEX_KEY_NAME: 0,
        "responses_create_params": {"input": []},
        "reward": 1.0,
    }
    counted_failure = companion == "counted_failure"
    output.write_bytes(b"" if counted_failure else orjson.dumps(row) + b"\n")
    if counted_failure:
        failure = {key: value for key, value in row.items() if key != "reward"}
        failure.update({AGENT_REF_KEY_NAME: None, NG_FAILURE_CLASS_KEY: AGENT_RUN_ERROR_FAILURE_CLASS})
        failures_path_for(output).write_bytes(orjson.dumps(failure) + b"\n")
    counted_missing = companion == "counted_missing"
    if companion not in ("absent", "counted_failure"):
        inputs = [row]
        if counted_missing:
            inputs.append(row | {TASK_INDEX_KEY_NAME: 1})
        materialized_path_for(output).write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in inputs))
    status_path = output.with_name(output.stem + "_batch_status.json")
    member = {
        "expected_rollout_count": 2 if counted_missing else 1,
        "completed_rollout_count": 0 if counted_failure else 1,
        "remaining_rollout_count": 1 if counted_missing or counted_failure else 0,
        "aggregation_status": "deferred",
        "failures_by_class": {AGENT_RUN_ERROR_FAILURE_CLASS: 1} if counted_failure else {},
    }
    status_path.write_bytes(orjson.dumps({"tracking": "enabled", "members": {"environment": member}}))
    before = {
        p: p.read_bytes() for p in (output, materialized_path_for(output), failures_path_for(output)) if p.exists()
    }

    await RolloutAggregationHelper().run_from_config(
        RolloutAggregationConfig(
            input_glob=str(output),
            output_jsonl_fpath=str(output),
            merge_shards=False,
            disable_health_check=True,
            count_missing_rollouts_as_zero=counted_missing,
            count_failure_classes_as_zero=[AGENT_RUN_ERROR_FAILURE_CLASS] if counted_failure else [],
        )
    )

    status = orjson.loads(status_path.read_bytes())
    assert status["members"]["environment"] == {**member, "aggregation_status": "complete"}
    [entry] = orjson.loads(output.with_name(output.stem + "_aggregate_metrics.json").read_bytes())
    assert entry[AGENT_REF_KEY_NAME] == {"name": "hermes"}
    assert entry[NG_ENVIRONMENT_SERVER_KEY] == "environment"
    assert entry["key_metrics"]["mean/reward"] == (0.0 if counted_failure else 0.5 if counted_missing else 1.0)
    assert {p: p.read_bytes() for p in before} == before


@pytest.mark.parametrize("unroutable_row", [False, True])
async def test_offline_mixed_agent_routes_do_not_poison_unrelated_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unroutable_row: bool
) -> None:
    async def post(server_name, url_path, json, **kwargs):
        assert url_path == "/aggregate_metrics"
        return FakeResponse(200, compute_aggregate_metrics(json.verify_responses).model_dump())

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = _environment_server_config()
    client.global_config_dict["other"] = client.global_config_dict["hermes"].copy()
    client.global_config_dict["other_environment"] = client.global_config_dict["environment"].copy()
    client.global_config_dict["other_environment"]["environment_servers"]["single_agent"]["agent_server"]["name"] = (
        "other"
    )
    sources = []
    for index, (agent, route) in enumerate(
        (("hermes", None), ("hermes", "environment"), ("other", "other_environment"))
    ):
        row = {
            AGENT_REF_KEY_NAME: {"name": agent},
            TASK_INDEX_KEY_NAME: index,
            ROLLOUT_INDEX_KEY_NAME: 0,
            "reward": 1.0,
        }
        if route is not None:
            row[NG_ENVIRONMENT_SERVER_KEY] = route
        output = tmp_path / f"rollouts-{index}.jsonl"
        output.write_bytes(orjson.dumps(row) + b"\n")
        member = {"expected_rollout_count": 1, "completed_rollout_count": 1, "aggregation_status": "deferred"}
        output.with_name(output.stem + "_batch_status.json").write_bytes(
            orjson.dumps({"tracking": "enabled", "members": {agent: member}})
        )
        sources.append((output, agent, member))
    if unroutable_row:
        (tmp_path / "rollouts-unroutable.jsonl").write_bytes(
            orjson.dumps({TASK_INDEX_KEY_NAME: 99, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0}) + b"\n"
        )
    before = {p: p.read_bytes() for p in tmp_path.glob("rollouts-*.jsonl")}
    merged = tmp_path / "merged.jsonl"

    await RolloutAggregationHelper().run_from_config(
        RolloutAggregationConfig(
            input_glob=str(tmp_path / "rollouts-*.jsonl"),
            output_jsonl_fpath=str(merged),
            disable_health_check=True,
        )
    )

    for output, agent, member in sources:
        status = orjson.loads(output.with_name(output.stem + "_batch_status.json").read_bytes())
        assert status["members"][agent] == {**member, "aggregation_status": "complete"}
    entries = orjson.loads(merged.with_name("merged_aggregate_metrics.json").read_bytes())
    assert {e[AGENT_REF_KEY_NAME]["name"]: e["key_metrics"]["mean/reward"] for e in entries} == {
        "hermes": 1.0,
        "other": 1.0,
    }
    assert {p: p.read_bytes() for p in before} == before


def test_an_episode_request_carries_a_rows_sampling_values_beside_the_unchanged_task() -> None:
    row = {
        "task_id": {"taskset": "math", "task_id": "7"},
        "task_input": {"prompt": "2+2"},
        "_ng_task_index": 7,
        "_ng_rollout_index": 1,
        "_ng_model_sampling": {"temperature": 0.6, "top_p": 0.95, "max_output_tokens": 64},
    }

    body = _episode_request_body(row)

    assert body["model_sampling"] == {"temperature": 0.6, "top_p": 0.95, "max_output_tokens": 64}
    assert body["task"] == {"task_id": row["task_id"], "task_input": row["task_input"]}
    # Gym-only evaluation sends exactly what it sent before.
    assert "model_sampling" not in _episode_request_body({k: v for k, v in row.items() if k != "_ng_model_sampling"})


@pytest.mark.parametrize(
    ("row_setting", "episode_setting"),
    [
        ({}, {}),
        ({SKIP_TOKEN_CAPTURE_KEY_NAME: False}, {}),
        ({SKIP_TOKEN_CAPTURE_KEY_NAME: None}, {}),
        ({SKIP_TOKEN_CAPTURE_KEY_NAME: True}, {"skip_token_capture": True}),
    ],
)
def test_an_episode_request_carries_a_rollout_that_skips_token_capture(
    row_setting: dict, episode_setting: dict
) -> None:
    row = {
        "task_id": {"taskset": "swe_pro", "task_id": "instance"},
        "task_input": {"responses_create_params": {"input": "fix it"}},
        TASK_INDEX_KEY_NAME: 3,
        ROLLOUT_INDEX_KEY_NAME: 1,
        **row_setting,
    }

    body = nemo_gym.rollouts.rollout_collection._episode_request_body(row)

    assert body == {
        "episode_id": {"rollout_id": "3-1", "attempt": 0},
        "task": {"task_id": row["task_id"], "task_input": row["task_input"]},
        **episode_setting,
    }
    # An Environment Server parses the body with its episode request model, which refuses unknown keys.
    request = BaseEpisodeRequest[dict].model_validate(body)
    assert request.skip_token_capture is bool(episode_setting)
    # The model leaves the setting out when it is false, so a request that does not skip is unchanged.
    assert ("skip_token_capture" in request.model_dump()) is bool(episode_setting)


def test_a_counted_judge_failure_counts_as_zero_whatever_placeholder_it_carries():
    import nemo_gym.rollouts.rollout_collection as rollout_collection

    row = {
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
        "_ng_failure_class": "judge_failed",
        "failure_kind": "judge_unparseable",
        "mask_sample": True,
        "reward": 3.0,
    }
    [counted] = rollout_collection._counted_failure_rows([row], ["judge_failed"])
    assert (counted["reward"], counted["mask_sample"]) == (0.0, False)
    [kept] = rollout_collection._counted_failure_rows(
        [row | {"_ng_failure_class": "agent_run_error"}], ["agent_run_error"]
    )
    assert kept["reward"] == 3.0
