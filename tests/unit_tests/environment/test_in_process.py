# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import dataclasses
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from omegaconf import OmegaConf

from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import BaseServerConfig, ConfigError
from nemo_gym.config.global_config import maybe_get_global_config_dict, scoped_global_config_dict
from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.core.failure_kinds import FailureClass
from nemo_gym.core.failure_records import EpisodeFailure
from nemo_gym.core.failure_transport import FailureHeader
from nemo_gym.core.typed_exceptions import NgFailureEvent, failure_report_for
from nemo_gym.environment.in_process import (
    PlannedBenchmark,
    RolloutOutcome,
    TaskFailure,
    TaskRunner,
    plan_benchmark,
    planning,
    serve_benchmark,
    serving,
    task_runner,
)
from nemo_gym.environment.in_process import overrides as override_checks
from nemo_gym.eval.eval_plan import PlanBenchmark, PlanGym, build_eval_plan
from nemo_gym.rollouts import rollout_collection
from nemo_gym.rollouts.rollout_collection import RolloutCollectionHelper
from nemo_gym.rollouts.rollout_outcomes import RolloutFailureRecord
from nemo_gym.server_runtime.supervisor.server_supervisor import ServerSpinupTimeoutError, ServerStartFailedError
from tests.unit_tests.rollouts.test_rollout_collection import FakeResponse, install_fake_server_client


HEAD = BaseServerConfig(host="127.0.0.1", port=4242)


@pytest.fixture(autouse=True)
def registry(monkeypatch: pytest.MonkeyPatch) -> ServerClient:
    client = ServerClient(head_server_config=HEAD, global_config_dict=OmegaConf.create({}))
    monkeypatch.setattr(rollout_collection, "setup_server_client_utils", lambda head_server_config: client)
    return client


@pytest.fixture(autouse=True)
def benchmarks_compose_their_own_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests name benchmark config files that do not exist; Harbor-backed ones are in test_in_process_harbor."""
    monkeypatch.setattr(planning, "resolve_harbor_benchmark", lambda benchmark: None)
    monkeypatch.setattr(serving, "resolve_harbor_benchmark", lambda benchmark: None)


def _row(task_id: str, prompt: str = "solve it") -> dict:
    return {
        "task_id": task_id,
        "agent_ref": {"name": "agent"},
        "responses_create_params": {"input": [{"role": "user", "content": prompt}]},
    }


def _collated_row(task_id: str) -> dict:
    """A row as plan_benchmark collates it: it names a task source, and Gym resolves its agent when it dispatches."""
    return {**{key: value for key, value in _row(task_id).items() if key != "agent_ref"}, "task_source": "agent"}


def _planned(*task_ids: str, prompt: str = "solve it", commit: str | None = "abc") -> PlannedBenchmark:
    rows = [_row(task_id, prompt) for task_id in task_ids]
    plan = build_eval_plan(
        rows,
        benchmark=PlanBenchmark(name="bench", config_paths=["benchmarks/bench/config.yaml"]),
        taskset="bench",
        gym=PlanGym(version="0.0.0", commit=commit),
    )
    return PlannedBenchmark(plan=plan, rows=rows)


class _Completions:
    """The completion iterator `run_outcomes` returns: awaitables to iterate, and an `aclose` that records the call."""

    def __init__(self, completions: list) -> None:
        self._completions = completions
        self.closed = False

    def __iter__(self):
        return iter(self._completions)

    async def aclose(self) -> None:
        self.closed = True


class _FakeRuns:
    """Stands in for `run_outcomes`: records what was sent and returns a reward per row."""

    def __init__(self, reward: float = 1.0, fail: bool = False) -> None:
        self.reward = reward
        self.fail = fail
        self.sent: list[list[dict]] = []
        self.bounds: dict = {}
        self.completions: _Completions | None = None

    def __call__(self, rows, head_server_config, **bounds):
        self.sent.append(rows)
        self.bounds = bounds
        assert head_server_config == HEAD

        async def completed(row):
            if self.fail:
                raise RuntimeError("rollout failed")
            return {**row, "agent_ref": {"name": "agent"}}, {"reward": self.reward, "row_task_id": row["task_id"]}

        self.completions = _Completions([completed(row) for row in rows])
        return self.completions


class _FakeResults:
    """Stands in for `run_outcomes`: returns the given `/run` result for the one row."""

    def __init__(self, result) -> None:
        self.result = result

    def __call__(self, rows, head_server_config, **bounds):
        async def completed(row):
            return {**row, "agent_ref": {"name": "agent"}}, self.result

        return _Completions([completed(row) for row in rows])


class TestOutcomes:
    @pytest.mark.parametrize(
        "raw, outcome",
        [
            (
                {
                    "reward": 1.0,
                    "responses_create_params": {"input": [{"role": "user", "content": "solve it"}]},
                    "response": {"output": [{"type": "message", "content": "done"}]},
                },
                RolloutOutcome(
                    reward=1.0,
                    prompt='[{"role": "user", "content": "solve it"}]',
                    output='[{"type": "message", "content": "done"}]',
                ),
            ),
            (
                {"reward": 0.0, "failure_kind": "judge_failed", "failure_reason": "no verdict"},
                RolloutOutcome(
                    reward=0.0,
                    failure=TaskFailure(
                        kind="judge_failed", source="environment", delivery="delivered", reason="no verdict"
                    ),
                ),
            ),
            (
                {"reward": 0.0, "failure_kind": "session_lost"},
                RolloutOutcome(
                    reward=0.0,
                    failure=TaskFailure(kind="session_lost", source="environment", delivery="delivered"),
                ),
            ),
            ({"reward": 0.0, "mask_sample": True}, RolloutOutcome(reward=0.0, masked=True)),
            (
                {"reward": 0.0, "mask_sample": True, "failure_kind": "session_lost"},
                RolloutOutcome(
                    reward=0.0,
                    masked=True,
                    failure=TaskFailure(kind="session_lost", source="environment", delivery="delivered"),
                ),
            ),
        ],
    )
    async def test_the_outcome_is_typed_and_the_raw_result_stays_beside_it(
        self, monkeypatch: pytest.MonkeyPatch, raw: dict, outcome: RolloutOutcome
    ) -> None:
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        monkeypatch.setattr(RolloutCollectionHelper, "run_outcomes", _FakeResults(raw))

        result = await runner.run_task("a")

        assert result == outcome
        assert result.raw == raw

    @pytest.mark.parametrize(
        "raw, attribution, masked",
        [
            ({"reward": 0.0, "failure_kind": "model_context_limit"}, FailureClass.MODEL, False),
            ({"reward": 0.0, "failure_kind": "provider_unavailable"}, FailureClass.EVALUATION, False),
            ({"reward": 0.0, "mask_sample": True, "failure_kind": "session_lost"}, FailureClass.EVALUATION, True),
            # The saved stage reaches the classification: an OOM in the agent's turn is the model's.
            (
                {"reward": 0.0, "failure_kind": "provider_oom_killed", "_ng_failure_stage": "agent"},
                FailureClass.MODEL,
                False,
            ),
            # The failure event the row selects supplies the kind and status: a model server's 503 is the evaluation's.
            (
                {
                    "reward": 0.0,
                    "failure_kind": "model_request_error",
                    "_ng_failure_id": "e",
                    "_ng_failure_events": {
                        "e": {"event_id": "e", "failure_kind": "model_request_error", "http_status": 503}
                    },
                },
                FailureClass.EVALUATION,
                False,
            ),
            # An agent timeout whose window held a sandbox failure is the evaluation's, as `gym eval` recovery reads it.
            (
                {
                    "reward": 0.0,
                    "failure_kind": "agent_timeout",
                    "_ng_failure_events": {
                        "s": {"event_id": "s", "boundary": "harness", "failure_kind": "provider_unavailable"}
                    },
                },
                FailureClass.EVALUATION,
                False,
            ),
            ({"reward": 0.0, "failure_kind": "agent_timeout"}, FailureClass.MODEL, False),
            # An attribution the environment applied wins over the kind's default, as it does in `gym eval` recovery.
            (
                {
                    "reward": 0.0,
                    "mask_sample": True,
                    "failure_kind": "session_lost",
                    "failure_outcome_action": "fail",
                    "failure_outcome_attribution": "unknown",
                },
                FailureClass.UNKNOWN,
                True,
            ),
        ],
    )
    async def test_a_reported_failure_says_whose_it_is(
        self, monkeypatch: pytest.MonkeyPatch, raw: dict, attribution: FailureClass, masked: bool
    ) -> None:
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        monkeypatch.setattr(RolloutCollectionHelper, "run_outcomes", _FakeResults(raw))

        result = await runner.run_task("a")

        assert result.failure is not None
        assert result.failure.attribution == attribution
        assert result.masked is masked


def _record(
    *,
    source: str = "collector",
    delivery: str = "delivered",
    kind: str | None = None,
    stage: str | None = None,
    terminal: bool = False,
    http_status: int | None = 500,
    exception_type: str | None = "ClientResponseError",
) -> RolloutFailureRecord:
    return RolloutFailureRecord(
        episode_id=EpisodeId(rollout_id="r-r0"),
        run_id="run",
        source=source,
        delivery=delivery,
        failure=EpisodeFailure(failure_reason="boom", terminal=terminal, failure_kind=kind, stage=stage),
        http_status=http_status,
        exception_type=exception_type,
    )


class TestTaskFailure:
    @pytest.mark.parametrize(
        "kind, domain",
        [
            ("judge_failed", "judge"),
            ("agent_timeout", "agent"),
            ("provider_unavailable", "provider"),
            ("model_context_limit", "model"),
            ("myenv:bad_input", "myenv"),
            ("cancelled", "cancelled"),
        ],
    )
    def test_the_domain_is_the_part_of_the_kind_before_the_first_underscore_or_colon(
        self, kind: str, domain: str
    ) -> None:
        assert TaskFailure(kind=kind, source="environment", delivery="delivered").domain == domain

    @pytest.mark.parametrize(
        "kind, stage, http_status, attribution",
        [
            # The evaluated system caused these: a caller counts them against it.
            ("model_context_limit", None, None, FailureClass.MODEL),
            ("agent_timeout", None, None, FailureClass.MODEL),
            ("malformed_answer", None, None, FailureClass.MODEL),
            ("model_request_error", None, 400, FailureClass.MODEL),
            # The evaluation's infrastructure caused these, though `domain` is `model` for the first two.
            ("model_transport_error", None, None, FailureClass.EVALUATION),
            ("model_request_error", None, 503, FailureClass.EVALUATION),
            ("agent_request_failed", None, None, FailureClass.EVALUATION),
            ("provider_unavailable", None, None, FailureClass.EVALUATION),
            # The stage decides an OOM: in the agent's turn the model's work ran out of memory, during seed Gym's did.
            ("provider_oom_killed", "agent", None, FailureClass.MODEL),
            ("provider_oom_killed", "seed", None, FailureClass.EVALUATION),
            ("provider_oom_killed", None, None, FailureClass.UNKNOWN),
            ("myenv:bad_input", None, None, FailureClass.UNKNOWN),
            ("not_a_kind", None, None, FailureClass.UNKNOWN),
        ],
    )
    def test_attribution_says_whose_failure_it_is_from_kind_stage_and_status(
        self, kind: str, stage: str | None, http_status: int | None, attribution: FailureClass
    ) -> None:
        failure = TaskFailure(
            kind=kind, source="environment", delivery="delivered", stage=stage, http_status=http_status
        )

        assert failure.attribution == attribution

    def test_an_attribution_the_reporter_applied_is_kept(self) -> None:
        failure = TaskFailure(
            kind="agent_timeout", source="environment", delivery="delivered", attribution=FailureClass.EVALUATION
        )

        assert failure.attribution == FailureClass.EVALUATION

    def test_an_attribution_given_as_text_becomes_a_failure_class_and_an_unknown_one_is_refused(self) -> None:
        failure = TaskFailure(kind="agent_timeout", source="environment", delivery="delivered", attribution="model")

        assert type(failure.attribution) is FailureClass
        with pytest.raises(ValueError):
            TaskFailure(kind="agent_timeout", source="environment", delivery="delivered", attribution="bogus")


class _ReplyWithHeaders(FakeResponse):
    """A `/run` reply whose headers carry the failure report a native environment server forwards."""

    def __init__(self, payload: dict, headers: dict[str, str]) -> None:
        super().__init__(200, payload)
        self.headers = headers


def _forwarded_report(*, kind: str, selected: bool, http_status: int | None = None) -> dict[str, str]:
    report = failure_report_for(
        NgFailureEvent(boundary="model", failure_kind=kind, failure_reason="observed", http_status=http_status)
    )
    return FailureHeader.encode(report if selected else report.model_copy(update={"failure_id": None}))


class TestFailureReportsThroughCollection:
    """The failure report travels in the `/run` reply's headers, beside the result, as native servers send it."""

    @pytest.mark.parametrize(
        "result, headers, attribution, http_status",
        [
            # The reply selects a model server's 503: the evaluation's failure, though the kind alone is the model's.
            (
                {"reward": 0.0, "response": {"output": []}, "failure_kind": "model_request_error"},
                _forwarded_report(kind="model_request_error", selected=True, http_status=503),
                FailureClass.EVALUATION,
                503,
            ),
            # An agent timeout whose window held a sandbox provider failure is the evaluation's.
            (
                {"reward": 0.0, "response": {"output": []}, "failure_kind": "agent_timeout"},
                _forwarded_report(kind="provider_unavailable", selected=False),
                FailureClass.EVALUATION,
                None,
            ),
            # Without such evidence the same timeout is the model's.
            (
                {"reward": 0.0, "response": {"output": []}, "failure_kind": "agent_timeout"},
                {},
                FailureClass.MODEL,
                None,
            ),  # The same evidence on an episode that failed: the reply is a 200 whose body names the failure, which
            # collection turns into a failure record.
            (
                {"_ng_failure_class": "environment_server_failed", "_ng_failure_kind": "model_request_error"},
                _forwarded_report(kind="model_request_error", selected=True, http_status=503),
                FailureClass.EVALUATION,
                503,
            ),
            (
                {"_ng_failure_class": "environment_server_failed", "_ng_failure_kind": "agent_timeout"},
                _forwarded_report(kind="provider_unavailable", selected=False),
                FailureClass.EVALUATION,
                None,
            ),
            (
                {"_ng_failure_class": "environment_server_failed", "_ng_failure_kind": "agent_timeout"},
                {},
                FailureClass.MODEL,
                None,
            ),
        ],
    )
    async def test_the_attribution_reads_the_report_the_reply_forwarded(
        self,
        monkeypatch: pytest.MonkeyPatch,
        result: dict,
        headers: dict[str, str],
        attribution: FailureClass,
        http_status: int | None,
    ) -> None:
        install_fake_server_client(
            monkeypatch, AsyncMock(return_value=_ReplyWithHeaders(result, headers)), agent_names=("agent",)
        )
        runner = TaskRunner([_row("a")], registry_server=HEAD)

        outcome = await runner.run_task("a")

        assert outcome.failure is not None
        assert outcome.failure.attribution == attribution
        assert outcome.failure.http_status == http_status
        # The report is read beside the result; the result the caller gets back is the reply's own.
        assert "_ng_failure_events" not in outcome.raw


class TestEpisodeReplyFailureReports:
    """An environment server's episode reply carries its failure report in its body, beside the failure it names."""

    @pytest.mark.parametrize(
        "body_report, attribution, http_status",
        [
            # The body selects a model server's 503: the evaluation's failure, though the kind alone is the model's.
            (
                failure_report_for(
                    NgFailureEvent(
                        boundary="model", failure_kind="model_request_error", failure_reason="503", http_status=503
                    )
                ).model_dump(mode="json"),
                FailureClass.EVALUATION,
                503,
            ),
            (None, FailureClass.MODEL, None),
        ],
    )
    async def test_a_failed_episode_is_classified_from_the_report_in_its_body(
        self,
        monkeypatch: pytest.MonkeyPatch,
        body_report: dict | None,
        attribution: FailureClass,
        http_status: int | None,
    ) -> None:
        # The header carries only an observation the reply did not select.
        observation = _forwarded_report(kind="transport_peer_drop", selected=False)

        async def reply(*_args, **kwargs) -> _ReplyWithHeaders:
            body = kwargs["json"]
            failure = {"failure_kind": "model_request_error", "failure_reason": "refused", "stage": "agent"}
            envelope = {"episode_id": body["episode_id"], "task_id": body["task"]["task_id"], "failure": failure}
            if body_report is not None:
                envelope["failure_report"] = body_report
            return _ReplyWithHeaders(envelope, observation)

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=reply))
        client.global_config_dict = OmegaConf.create(
            {
                "resources": {"resources_servers": {"impl": {"allowed_agents": ["impl"]}}},
                "agent": {
                    "responses_api_agents": {
                        "impl": {"resources_server": {"type": "resources_servers", "name": "resources"}}
                    }
                },
                "environment": {
                    "environment_servers": {
                        "single_agent": {
                            "agent_server": {"type": "responses_api_agents", "name": "agent"},
                            "resources_server": {"type": "resources_servers", "name": "resources"},
                        }
                    }
                },
                "environment_server_routes": {"bench": "environment"},
            }
        )
        task = {
            "task_id": {"taskset": "bench", "task_id": "a"},
            "task_input": {"responses_create_params": {"input": []}, "task_data": {}},
        }
        runner = TaskRunner([task], registry_server=HEAD)

        outcome = await runner.run_task("a")

        assert outcome.reward is None
        assert outcome.failure is not None
        assert outcome.failure.kind == "model_request_error"
        assert outcome.failure.attribution == attribution
        assert outcome.failure.http_status == http_status


class TestFailedRuns:
    async def test_a_failed_run_comes_back_as_an_outcome(self, monkeypatch: pytest.MonkeyPatch) -> None:
        record = _record(kind="model_request_error", stage="agent", terminal=True)
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        monkeypatch.setattr(RolloutCollectionHelper, "run_outcomes", _FakeResults(record))

        result = await runner.run_task("a")

        assert result.raw == record.model_dump(mode="json")
        assert result == RolloutOutcome(
            reward=None,
            failure=TaskFailure(
                kind="model_request_error",
                source="collector",
                delivery="delivered",
                stage="agent",
                terminal=True,
                reason="boom",
                http_status=500,
                exception_type="ClientResponseError",
            ),
        )

    @pytest.mark.parametrize(
        "source, delivery, kind",
        [
            ("environment", "delivered", "environment_server_failed"),
            ("collector", "delivered", "agent_request_failed"),
            ("collector", "possibly_delivered", "agent_request_failed"),
            ("collector", "not_sent", "agent_request_failed"),
        ],
    )
    async def test_a_failure_that_names_no_cause_gets_the_kind_for_who_reported_it(
        self, monkeypatch: pytest.MonkeyPatch, source: str, delivery: str, kind: str
    ) -> None:
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        record = _record(source=source, delivery=delivery, http_status=None, exception_type=None)
        monkeypatch.setattr(RolloutCollectionHelper, "run_outcomes", _FakeResults(record))

        failure = (await runner.run_task("a")).failure

        assert failure is not None
        assert (failure.kind, failure.source, failure.delivery) == (kind, source, delivery)
        assert failure.http_status is None
        assert failure.exception_type is None

    @pytest.mark.parametrize(
        "record, attribution",
        [
            # The `/run` call itself failed (here, the agent never answered): Gym's fault, so retry it.
            (
                _record(delivery="possibly_delivered", http_status=None, exception_type="ServerDisconnectedError"),
                FailureClass.EVALUATION,
            ),
            # The environment named the model's own cause in the agent's turn: count it against the model.
            (
                _record(source="environment", kind="model_context_limit", stage="agent", http_status=None),
                FailureClass.MODEL,
            ),
            # A model server's 5xx is the evaluation's failure, though the kind alone is the model's.
            (_record(source="environment", kind="model_request_error", http_status=502), FailureClass.EVALUATION),
        ],
    )
    async def test_a_failed_run_says_whose_failure_it_is(
        self, monkeypatch: pytest.MonkeyPatch, record: RolloutFailureRecord, attribution: FailureClass
    ) -> None:
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        monkeypatch.setattr(RolloutCollectionHelper, "run_outcomes", _FakeResults(record))

        result = await runner.run_task("a")

        assert result.reward is None
        assert result.failure is not None
        assert result.failure.attribution == attribution


class TestRolloutMetrics:
    @pytest.fixture
    def recorded(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
        calls: list[tuple] = []

        def completed(*args, **kwargs):
            calls.append(("completed", args, kwargs))

        def rewarded(*args, **kwargs):
            calls.append(("reward", args, kwargs))

        monkeypatch.setattr(task_runner, "record_rollout_completed", completed)
        monkeypatch.setattr(task_runner, "record_rollout_reward", rewarded)
        return calls

    @pytest.mark.parametrize(
        "raw, expected",
        [
            (
                {"reward": 1.0},
                [
                    ("completed", ("scored",), {"dispatch_name": "agent"}),
                    ("reward", (1.0,), {"dispatch_name": "agent", "masked": False}),
                ],
            ),
            (
                {"reward": 0.0, "mask_sample": True},
                [
                    ("completed", ("scored",), {"dispatch_name": "agent"}),
                    ("reward", (0.0,), {"dispatch_name": "agent", "masked": True}),
                ],
            ),
            (
                _record(delivery="possibly_delivered", http_status=502, exception_type="ClientResponseError"),
                [
                    (
                        "completed",
                        ("failed",),
                        {
                            "dispatch_name": "agent",
                            "failure_kind": "agent_request_failed",
                            "failure_type": "ClientResponseError",
                        },
                    ),
                ],
            ),
            (
                {"reward": 0.0, "mask_sample": True, "failure_kind": "judge_failed"},
                [
                    (
                        "completed",
                        ("failed",),
                        {"dispatch_name": "agent", "failure_kind": "judge_failed", "failure_type": None},
                    ),
                ],
            ),
            (
                {"response": {"output": []}, "execute_only": True},
                [("completed", ("unscored",), {"dispatch_name": "agent"})],
            ),
        ],
    )
    async def test_a_failure_makes_the_rollout_failed_and_a_reward_without_one_makes_it_scored(
        self, monkeypatch: pytest.MonkeyPatch, recorded: list[tuple], raw, expected: list[tuple]
    ) -> None:
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        monkeypatch.setattr(RolloutCollectionHelper, "run_outcomes", _FakeResults(raw))

        await runner.run_task("a")

        assert recorded == expected

    async def test_the_dispatch_name_is_that_of_the_row_gym_resolved(
        self, monkeypatch: pytest.MonkeyPatch, recorded: list[tuple]
    ) -> None:
        runner = TaskRunner([_collated_row("a")], registry_server=HEAD)
        monkeypatch.setattr(RolloutCollectionHelper, "run_outcomes", _FakeResults({"reward": 1.0}))

        await runner.run_task("a")

        assert recorded[0] == ("completed", ("scored",), {"dispatch_name": "agent"})

    async def test_a_scored_rollout_never_carries_a_failure_label(
        self, monkeypatch: pytest.MonkeyPatch, recorded: list[tuple]
    ) -> None:
        raws = [
            {"reward": 1.0},
            {"reward": 0.0, "mask_sample": True},
            {"reward": 0.0, "failure_kind": "judge_failed"},
            {"response": {"output": []}, "execute_only": True},
            _record(delivery="possibly_delivered", http_status=502, exception_type="ClientResponseError"),
        ]
        for raw in raws:
            runner = TaskRunner([_row("a")], registry_server=HEAD)
            monkeypatch.setattr(RolloutCollectionHelper, "run_outcomes", _FakeResults(raw))
            await runner.run_task("a")

        counted = [call for call in recorded if call[0] == "completed"]
        assert [call[1][0] for call in counted] == ["scored", "scored", "failed", "unscored", "failed"]
        for _, (outcome,), labels in counted:
            assert outcome == "failed" or set(labels) == {"dispatch_name"}

    async def test_a_failed_rollout_adds_nothing_to_the_reward_count(
        self, monkeypatch: pytest.MonkeyPatch, recorded: list[tuple]
    ) -> None:
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        monkeypatch.setattr(
            RolloutCollectionHelper,
            "run_outcomes",
            _FakeResults({"reward": 0.0, "mask_sample": True, "failure_kind": "judge_failed"}),
        )

        await runner.run_task("a")

        assert [call[0] for call in recorded] == ["completed"]

    async def test_a_row_without_an_agent_or_environment_server_is_counted_under_unknown(
        self, monkeypatch: pytest.MonkeyPatch, recorded: list[tuple]
    ) -> None:
        async def completed(row):
            return row, {"reward": 1.0}

        runner = TaskRunner([_collated_row("a")], registry_server=HEAD)
        monkeypatch.setattr(
            RolloutCollectionHelper,
            "run_outcomes",
            lambda self, rows, head_server_config, **bounds: _Completions([completed(row) for row in rows]),
        )

        outcome = await runner.run_task("a")

        assert outcome.reward == 1.0
        assert recorded[0] == ("completed", ("scored",), {"dispatch_name": "unknown"})

    async def test_a_reward_that_is_not_finite_is_counted_but_not_ranged(
        self, monkeypatch: pytest.MonkeyPatch, recorded: list[tuple]
    ) -> None:
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        monkeypatch.setattr(RolloutCollectionHelper, "run_outcomes", _FakeResults({"reward": float("nan")}))

        await runner.run_task("a")

        assert recorded == [("completed", ("scored",), {"dispatch_name": "agent"})]


class TestTaskRunner:
    def test_indexes_each_task_once(self) -> None:
        runner = TaskRunner([_row("a"), _row("a"), _row("b")], registry_server=HEAD)

        assert runner.task_ids() == ["a", "b"]

    def test_refuses_rows_without_ids_and_conflicting_rows(self) -> None:
        with pytest.raises(ConfigError, match="no task id"):
            TaskRunner([_row("a"), {"responses_create_params": {"input": []}}], registry_server=HEAD)
        with pytest.raises(ConfigError, match="share a task id"):
            TaskRunner([_row("a", "x"), _row("a", "y")], registry_server=HEAD)

    async def test_runs_one_task_under_the_given_rollout_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        runner = TaskRunner([_row("a"), _row("b")], registry_server=HEAD)
        runs = _FakeRuns(reward=1.0)
        monkeypatch.setattr(
            RolloutCollectionHelper,
            "run_outcomes",
            lambda self, rows, head_server_config, **bounds: runs(rows, head_server_config, **bounds),
        )

        result = await runner.run_task("b", rollout_id="trial-7")

        assert result.reward == 1.0
        assert [row["task_id"] for row in runs.sent[0]] == ["b"]
        assert [row["_ng_rollout_id"] for row in runs.sent[0]] == ["trial-7"]

    @staticmethod
    def _serve_replies(registry: ServerClient, monkeypatch: pytest.MonkeyPatch, *replies: dict) -> None:
        registry.global_config_dict.update(
            {
                "agent": {"responses_api_agents": {"impl": {}}},
                "env": {"environment_servers": {"legacy_agent": {"agent_server": {"name": "agent"}}}},
            }
        )
        responses = [
            Mock(ok=True, status=200, headers={}, read=AsyncMock(return_value=json.dumps(reply).encode()))
            for reply in replies
        ]
        monkeypatch.setattr(ServerClient, "post", AsyncMock(side_effect=responses))

    async def test_looping_assesses_retained_generations_before_failure_normalization_discards_them(
        self, registry: ServerClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry.global_config_dict.update({"assess_looping": True, "looping_workers": 1})
        repeated = {"output": [{"content": "loop " * 600}], "status": "incomplete"}
        self._serve_replies(
            registry,
            monkeypatch,
            {"reward": 0.75, "mask_sample": True, "response": repeated},
            {"reward": 0, "response": {"output": [{"content": "answer"}]}},
            {"_ng_failure_class": "judge_failed", "_ng_failure_kind": "judge_unparseable", "response": repeated},
            {"_ng_failure_class": "environment_server_failed", "response": repeated},
        )
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        masked, incorrect, judge_failed, failed = [await runner.run_task("a") for _ in range(4)]
        assert masked.masked and masked.reward == 0.75 and masked.raw["is_looping"] is True
        assert incorrect.reward == 0 and incorrect.raw["is_looping"] is False
        assert judge_failed.failure is not None and judge_failed.reward is None
        assert judge_failed.raw["is_looping"] is True
        assert failed.failure is not None and failed.raw["is_looping"] is None

    @pytest.mark.parametrize("options", [{}, {"assess_looping": "false", "looping_workers": 0}])
    async def test_disabled_assessment_leaves_the_result_unchanged(
        self, registry: ServerClient, monkeypatch: pytest.MonkeyPatch, options: dict
    ) -> None:
        registry.global_config_dict.update(options)
        self._serve_replies(registry, monkeypatch, {"reward": 1.0, "response": {"output": []}})
        factory = Mock()
        monkeypatch.setattr(task_runner, "LoopingAssessor", factory)
        result = await TaskRunner([_row("a")], registry_server=HEAD).run_task("a")
        factory.assert_not_called()
        assert "is_looping" not in result.raw

    def test_looping_workers_are_shared_only_within_a_registry_and_event_loop(
        self, registry: ServerClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry.global_config_dict.update({"assess_looping": True, "looping_workers": 2})
        assessors = [Mock(assess=AsyncMock(return_value=False)) for _ in range(3)]
        factory = Mock(side_effect=assessors)
        monkeypatch.setattr(task_runner, "LoopingAssessor", factory)
        self._serve_replies(registry, monkeypatch, *[{"reward": 1.0, "response": {"output": []}}] * 4)

        async def run_together() -> TaskRunner:
            first = TaskRunner([_row("a")], registry_server=HEAD)
            second = TaskRunner([_row("b")], registry_server=HEAD)
            await asyncio.gather(first.run_task("a"), second.run_task("b"))
            factory.assert_called_once_with(max_workers=2)
            assert assessors[0].assess.await_count == 2
            other = TaskRunner([_row("a")], registry_server=HEAD.model_copy())
            await other.run_task("a")
            assessors[1].assess.assert_awaited_once()
            return second

        second = asyncio.run(run_together())
        assessors[0].close.assert_not_called()
        assessors[1].close.assert_called_once()
        asyncio.run(second.run_task("b"))
        assessors[2].assess.assert_awaited_once()
        assessors[0].close.assert_called_once()
        del second
        assessors[2].close.assert_called_once()

    @staticmethod
    def _serve(monkeypatch: pytest.MonkeyPatch, runs: _FakeRuns) -> None:
        monkeypatch.setattr(
            RolloutCollectionHelper,
            "run_outcomes",
            lambda self, rows, head_server_config, **bounds: runs(rows, head_server_config, **bounds),
        )

    async def test_bounds_the_connection_retries_as_gym_eval_run_does(self, monkeypatch: pytest.MonkeyPatch) -> None:
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        runs = _FakeRuns()
        self._serve(monkeypatch, runs)

        await runner.run_task("a")

        assert runs.bounds == {
            "max_num_tries": 2,
            "connect_grace_s": 60.0,
            "looping_assessor": None,
            "include_failure_report": True,
        }

    async def test_calls_without_a_rollout_id_get_different_ones(self, monkeypatch: pytest.MonkeyPatch) -> None:
        runner = TaskRunner([_row("a"), _row("b")], registry_server=HEAD)
        runs = _FakeRuns()
        self._serve(monkeypatch, runs)

        await asyncio.gather(runner.run_task("a"), runner.run_task("b"), runner.run_task("a"))

        ids = [row["_ng_rollout_id"] for sent in runs.sent for row in sent]
        assert len(ids) == 3
        assert len(set(ids)) == 3

    async def test_closes_the_completions_when_a_rollout_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        runs = _FakeRuns(fail=True)
        self._serve(monkeypatch, runs)

        with pytest.raises(RuntimeError, match="rollout failed"):
            await runner.run_task("a")

        assert runs.completions.closed

    async def test_closes_the_completions_when_the_task_is_cancelled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        release = asyncio.Event()
        hung = []

        async def never_finishes():
            await release.wait()

        def run_outcomes(self, rows, head_server_config, **bounds):
            hung.append(_Completions([never_finishes()]))
            return hung[0]

        monkeypatch.setattr(RolloutCollectionHelper, "run_outcomes", run_outcomes)
        task = asyncio.ensure_future(runner.run_task("a"))
        await asyncio.sleep(0)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert hung[0].closed

    async def test_ignores_the_command_line_of_the_calling_program(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["trainer", "--help"])
        runner = TaskRunner([_row("a")], registry_server=HEAD)
        self._serve(monkeypatch, _FakeRuns())

        result = await runner.run_task("a")

        assert result.reward == 1.0

    @staticmethod
    def _typed_row(task_id: str) -> dict:
        return {
            "task_id": {"taskset": "bench", "task_id": task_id},
            "task_input": {"responses_create_params": {"input": []}, "task_data": {}},
        }

    @staticmethod
    def _registry_config(monkeypatch: pytest.MonkeyPatch, config: dict) -> list:
        reads: list = []

        def setup_server_client(head_server_config=None):
            reads.append(head_server_config)
            return type("Client", (), {"global_config_dict": OmegaConf.create(config)})()

        monkeypatch.setattr(rollout_collection, "setup_server_client_utils", setup_server_client)
        return reads

    async def test_runs_a_materialized_task_on_the_environment_server_its_taskset_routes_to(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runner = TaskRunner([self._typed_row("a")], registry_server=HEAD)
        runs = _FakeRuns()
        self._serve(monkeypatch, runs)
        self._registry_config(monkeypatch, {"environment_server_routes": {"bench": "bench_env"}})

        result = await runner.run_task("a", rollout_id="trial-1")

        assert result.reward == 1.0
        (sent,) = runs.sent[0]
        assert sent["task_id"] == {"taskset": "bench", "task_id": "a"}
        assert sent["_ng_environment_server"] == "bench_env"
        assert sent["_ng_rollout_id"] == "trial-1"

    async def test_selects_flat_and_materialized_tasks_by_id_and_shares_one_registry_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runner = TaskRunner([_row("flat"), self._typed_row("typed")], registry_server=HEAD)
        runs = _FakeRuns()
        self._serve(monkeypatch, runs)
        reads = self._registry_config(monkeypatch, {"environment_server_routes": {"bench": "bench_env"}})

        await runner.run_task("flat")
        assert reads == [HEAD]
        await runner.run_task("typed")
        await runner.run_task("typed")

        assert runner.task_ids() == ["flat", "typed"]
        assert "_ng_environment_server" not in runs.sent[0][0]
        assert [sent[0].get("_ng_environment_server") for sent in runs.sent[1:]] == ["bench_env", "bench_env"]
        assert reads == [HEAD]

    async def test_a_materialized_task_keeps_its_dataset_label_and_gains_no_agent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runner = TaskRunner([{**self._typed_row("a"), "task_source": "bench"}], registry_server=HEAD)
        runs = _FakeRuns()
        self._serve(monkeypatch, runs)
        self._registry_config(monkeypatch, {"environment_server_routes": {"bench": "bench_env"}})

        await runner.run_task("a")

        (sent,) = runs.sent[0]
        assert sent["task_source"] == "bench"
        assert sent["_ng_environment_server"] == "bench_env"
        assert "agent_ref" not in sent

    async def test_a_route_given_as_an_interpolation_is_resolved(self, monkeypatch: pytest.MonkeyPatch) -> None:
        runner = TaskRunner([self._typed_row("a")], registry_server=HEAD)
        runs = _FakeRuns()
        self._serve(monkeypatch, runs)
        self._registry_config(
            monkeypatch,
            {
                "environment_server_name": "bench_env",
                "environment_server_routes": {"bench": "${environment_server_name}"},
            },
        )

        await runner.run_task("a")

        assert runs.sent[0][0]["_ng_environment_server"] == "bench_env"

    async def test_a_materialized_task_without_a_route_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        runner = TaskRunner([self._typed_row("a")], registry_server=HEAD)
        self._serve(monkeypatch, _FakeRuns())
        self._registry_config(monkeypatch, {})

        with pytest.raises(ValueError, match="No environment server route is configured for taskset 'bench'"):
            await runner.run_task("a")

    async def test_unknown_task_is_a_config_error(self) -> None:
        with pytest.raises(ConfigError, match="No input rows for task ids"):
            await TaskRunner([_row("a")], registry_server=HEAD).run_task("z")


class TestPlannedBenchmark:
    def test_task_digests_map_each_task_id_to_the_digest_of_its_input(self) -> None:
        planned = _planned("a", "b")

        digests = planned.task_digests()

        assert list(digests) == planned.task_ids() == ["a", "b"]
        assert digests == {task.task_id.task_id: task.digest for task in planned.plan.tasks}

    def test_a_changed_input_changes_the_digest(self) -> None:
        assert _planned("a", prompt="one").task_digests() != _planned("a", prompt="two").task_digests()

    def test_gym_commit_is_the_commit_the_plan_was_made_with(self) -> None:
        assert _planned("a", commit="abc").gym_commit == "abc"
        assert _planned("a", commit=None).gym_commit is None

    def test_json_carries_a_plan_to_another_process_unchanged(self) -> None:
        planned = _planned("a", "b")

        restored = PlannedBenchmark.from_json(planned.to_json())

        assert restored == planned
        assert restored.task_digests() == planned.task_digests()

    def test_json_carries_the_required_images(self) -> None:
        planned = dataclasses.replace(_planned("a"), required_images=("model-sidecar",))

        assert PlannedBenchmark.from_json(planned.to_json()) == planned

    def test_json_refuses_a_row_it_cannot_represent(self) -> None:
        planned = _planned("a")
        planned.rows[0]["score"] = float("nan")

        with pytest.raises(ValueError):
            planned.to_json()


class TestPlanBenchmark:
    def test_plans_and_collates_without_touching_process_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen = {}

        def fake_config(config_path, overrides):
            seen["config_path"], seen["overrides"] = config_path, overrides
            return {"config_paths": [config_path]}

        def fake_plan(global_config_dict, prepare_config, task_ids):
            seen["task_ids"] = task_ids
            return "the plan"

        monkeypatch.setattr(planning, "_benchmark_config", fake_config)
        monkeypatch.setattr("nemo_gym.environment.in_process.planning.plan_for_config", fake_plan)
        monkeypatch.setattr(
            "nemo_gym.environment.in_process.planning.PrepareBenchmarkConfig.model_validate", lambda config: "prepare"
        )
        monkeypatch.setattr(
            "nemo_gym.environment.in_process.planning.asset_config_path",
            lambda flag, name: f"benchmarks/{name}/config.yaml",
        )
        monkeypatch.setattr(planning, "_collated_rows", lambda config, directory: [_row("a"), _row("b"), _row("a")])

        planned = plan_benchmark("bench", task_ids=["a"], overrides={"x": 1}, work_dir=Path("/unused"))

        assert seen == {"config_path": "benchmarks/bench/config.yaml", "overrides": {"x": 1}, "task_ids": ["a"]}
        assert planned.plan == "the plan"
        assert [row["task_id"] for row in planned.rows] == ["a", "a"]
        assert maybe_get_global_config_dict() is None

    @pytest.mark.parametrize(
        ("servers", "required_images"),
        [
            ({"responses_api_agents": {"agent": {"model_sidecar": None}}}, ()),
            # An alias counts by what it points to, so one to null asks for no sidecar.
            ({"responses_api_agents": {"agent": {"model_sidecar": "${no_sidecar}"}}}, ()),
            ({"responses_api_agents": {"agent": {"model_sidecar": "${sidecar}"}}}, ("model-sidecar",)),
            (
                {"responses_api_agents": {"agent": {"model_sidecar": {"image": "${oc.env:UNSET_SIDECAR_IMAGE}"}}}},
                ("model-sidecar",),
            ),
            ({"environment_servers": {"env": {"model_sidecar": "${sidecar}"}}}, ("model-sidecar",)),
            ({"resources_servers": {"res": {"tool_sidecar": None}}}, ()),
            ({"resources_servers": {"res": {"tool_sidecar": "${no_sidecar}"}}}, ()),
            ({"resources_servers": {"res": {"tool_sidecar": "${sidecar}"}}}, ("tool-sidecar",)),
            (
                {"resources_servers": {"res": {"tool_sidecar": {"image": "${oc.env:UNSET_SIDECAR_IMAGE}"}}}},
                ("tool-sidecar",),
            ),
            # Both are named, the model sidecar first, whichever server comes first in the config.
            (
                {
                    "resources_servers": {"res": {"tool_sidecar": "${sidecar}"}},
                    "environment_servers": {"env": {"model_sidecar": "${sidecar}"}},
                },
                ("model-sidecar", "tool-sidecar"),
            ),
        ],
    )
    def test_the_plan_names_the_images_the_servers_ask_for(
        self, monkeypatch: pytest.MonkeyPatch, servers: dict, required_images: tuple
    ) -> None:
        # The sidecar's image comes from the runtime environment, which planning does not have.
        config = OmegaConf.create(
            {"sidecar": {"image": "${oc.env:UNSET_SIDECAR_IMAGE}"}, "no_sidecar": None, "bench_server": servers}
        )
        monkeypatch.setattr(planning, "_benchmark_config", lambda path, overrides: config)
        monkeypatch.setattr("nemo_gym.environment.in_process.planning.plan_for_config", lambda *args: "the plan")
        monkeypatch.setattr(
            "nemo_gym.environment.in_process.planning.PrepareBenchmarkConfig.model_validate", lambda config: "prepare"
        )
        monkeypatch.setattr(
            "nemo_gym.environment.in_process.planning.asset_config_path", lambda flag, name: "bench.yaml"
        )
        monkeypatch.setattr(planning, "_collated_rows", lambda config, directory: [])

        assert plan_benchmark("bench").required_images == required_images

    def test_the_prepare_step_sees_the_given_config_and_the_previous_one_comes_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from nemo_gym.config.global_config import get_global_config_dict

        monkeypatch.setattr(sys, "argv", ["trainer", "--help", "++host_only=1"])
        seen = {}

        def fake_plan(global_config_dict, prepare_config, task_ids):
            seen["config"] = get_global_config_dict()
            return "the plan"

        monkeypatch.setattr(planning, "_benchmark_config", lambda path, overrides: {"hf_token": "given"})
        monkeypatch.setattr("nemo_gym.environment.in_process.planning.plan_for_config", fake_plan)
        monkeypatch.setattr(
            "nemo_gym.environment.in_process.planning.PrepareBenchmarkConfig.model_validate", lambda config: "prepare"
        )
        monkeypatch.setattr(
            "nemo_gym.environment.in_process.planning.asset_config_path", lambda flag, name: "bench.yaml"
        )
        monkeypatch.setattr(planning, "_collated_rows", lambda config, directory: [])

        plan_benchmark("bench")

        assert seen["config"] == {"hf_token": "given"}
        assert maybe_get_global_config_dict() is None

    def test_the_benchmark_config_leaves_the_active_exporters_alone(self, monkeypatch: pytest.MonkeyPatch) -> None:
        parsed = []

        def parse(self, parser_config):
            parsed.append(parser_config)
            return {}

        monkeypatch.setattr(planning.GlobalConfigDictParser, "parse", parse)

        planning._benchmark_config("benchmarks/bench/config.yaml", None)

        assert parsed[0].skip_exporters


class TestScopedGlobalConfig:
    def test_restores_the_previous_config_even_when_the_block_fails(self) -> None:
        with scoped_global_config_dict({"outer": 1}):
            with pytest.raises(RuntimeError):
                with scoped_global_config_dict({"inner": 2}):
                    assert maybe_get_global_config_dict() == {"inner": 2}
                    raise RuntimeError("boom")

            assert maybe_get_global_config_dict() == {"outer": 1}

        assert maybe_get_global_config_dict() is None


DOTTED_OVERRIDES = [
    {"judge.model": "x"},
    {"judge": {"a.b": 1}},
    {"items": [{"a.b": 1}]},
]


class TestDottedOverrides:
    @pytest.mark.parametrize("overrides", DOTTED_OVERRIDES)
    def test_planning_refuses_a_dotted_key(self, monkeypatch: pytest.MonkeyPatch, overrides: dict) -> None:
        monkeypatch.setattr(
            "nemo_gym.environment.in_process.planning.asset_config_path", lambda flag, name: f"{flag}/{name}.yaml"
        )

        with pytest.raises(ConfigError, match="dotted"):
            plan_benchmark("bench", overrides=overrides)

    def test_nested_keys_are_accepted(self) -> None:
        assert override_checks._checked_overrides({"judge": {"model": "x"}, "items": [{"a": 1}]}) == {
            "judge": {"model": "x"},
            "items": [{"a": 1}],
        }

    def test_no_overrides_are_an_empty_dict(self) -> None:
        assert override_checks._checked_overrides(None) == {}


class _FakeServerSupervisor:
    """Stands in for `ServerSupervisor`: records the config it is started with and whether it was shut down."""

    started_with = None
    shut_down = 0
    start_error = None
    registry_port = None

    def start(self, parser_config) -> None:
        type(self).started_with = parser_config
        head = parser_config.initial_global_config_dict.get("head_server") or {}
        type(self).registry_port = head.get("port")
        if type(self).start_error is not None:
            raise type(self).start_error

    def shutdown(self) -> None:
        type(self).shut_down += 1


class TestServeBenchmark:
    @pytest.fixture(autouse=True)
    def fakes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _FakeServerSupervisor.started_with = None
        _FakeServerSupervisor.shut_down = 0
        _FakeServerSupervisor.start_error = None
        _FakeServerSupervisor.registry_port = None
        monkeypatch.setattr("nemo_gym.environment.in_process.serving.ServerSupervisor", _FakeServerSupervisor)
        monkeypatch.setattr(
            "nemo_gym.environment.in_process.serving.asset_config_path",
            lambda flag, name: f"{'benchmarks' if flag == 'benchmark' else 'responses_api_models'}/{name}.yaml",
        )
        monkeypatch.setattr(
            ServerClient,
            "load_head_server_config",
            classmethod(
                lambda cls: BaseServerConfig(host=HEAD.host, port=_FakeServerSupervisor.registry_port or HEAD.port)
            ),
        )

    def test_serves_from_a_config_dict_and_stops_on_exit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["gym", "unrelated=1"])
        overrides = {"judge": {"model": "x"}, "policy_base_url": "http://model/v1"}

        with serve_benchmark("bench", overrides=overrides) as registry_server:
            assert registry_server == HEAD
            assert _FakeServerSupervisor.shut_down == 0

        parser_config = _FakeServerSupervisor.started_with
        assert parser_config.skip_load_from_cli
        assert parser_config.initial_global_config_dict == {
            "config_paths": ["benchmarks/bench.yaml", "responses_api_models/openai_model.yaml"],
            "judge": {"model": "x"},
            "policy_base_url": "http://model/v1",
        }
        assert _FakeServerSupervisor.shut_down == 1
        assert sys.argv == ["gym", "unrelated=1"]

    def test_an_artifacts_dir_is_refused_for_a_benchmark_without_a_harbor_target(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="artifacts_dir applies to a Harbor-backed benchmark"):
            with serve_benchmark("bench", artifacts_dir=tmp_path):
                pass

        assert _FakeServerSupervisor.started_with is None

    def test_the_registry_port_is_set_in_the_config(self) -> None:
        with serve_benchmark("bench", registry_port=5555):
            pass

        assert _FakeServerSupervisor.started_with.initial_global_config_dict["head_server"] == {"port": 5555}

    def test_the_registry_port_keeps_the_rest_of_the_registry_server_config(self) -> None:
        with serve_benchmark("bench", overrides={"head_server": {"host": "0.0.0.0"}}, registry_port=5555):
            pass

        assert _FakeServerSupervisor.started_with.initial_global_config_dict["head_server"] == {
            "host": "0.0.0.0",
            "port": 5555,
        }

    def test_gym_chooses_the_registry_port_by_default(self) -> None:
        with serve_benchmark("bench"):
            pass

        assert "head_server" not in _FakeServerSupervisor.started_with.initial_global_config_dict

    @pytest.mark.parametrize("port", [0, -1, 65536, 70000])
    def test_a_registry_port_that_is_not_a_port_is_refused_before_anything_starts(self, port: int) -> None:
        with pytest.raises(ConfigError, match="registry_port"):
            with serve_benchmark("bench", registry_port=port):
                pass

        assert _FakeServerSupervisor.started_with is None

    def test_the_model_type_is_a_parameter(self) -> None:
        with serve_benchmark("bench", model_type="vllm_model"):
            pass

        assert _FakeServerSupervisor.started_with.initial_global_config_dict["config_paths"][1] == (
            "responses_api_models/vllm_model.yaml"
        )

    def test_overrides_may_replace_the_config_paths(self) -> None:
        with serve_benchmark("bench", overrides={"config_paths": ["mine.yaml"]}):
            pass

        assert _FakeServerSupervisor.started_with.initial_global_config_dict["config_paths"] == ["mine.yaml"]

    @pytest.mark.parametrize("overrides", DOTTED_OVERRIDES)
    def test_serving_refuses_a_dotted_key_before_starting_anything(self, overrides: dict) -> None:
        with pytest.raises(ConfigError, match="dotted"):
            with serve_benchmark("bench", overrides=overrides):
                pytest.fail("the body must not run")

        assert _FakeServerSupervisor.started_with is None

    def test_stops_the_servers_when_the_caller_fails(self) -> None:
        with pytest.raises(RuntimeError, match="boom"):
            with serve_benchmark("bench"):
                raise RuntimeError("boom")

        assert _FakeServerSupervisor.shut_down == 1

    def test_a_failed_start_raises_and_leaves_the_clean_up_to_start(self) -> None:
        _FakeServerSupervisor.start_error = ConfigError("model endpoint never answered")

        with pytest.raises(ConfigError, match="never answered"):
            with serve_benchmark("bench"):
                pytest.fail("the body must not run")

        assert _FakeServerSupervisor.shut_down == 0

    def test_a_registry_port_in_use_stops_the_servers_and_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            ServerClient,
            "load_head_server_config",
            classmethod(lambda cls: BaseServerConfig(host="127.0.0.1", port=6000)),
        )

        with pytest.raises(ConfigError, match="registry_port 5555 is in use"):
            with serve_benchmark("bench", registry_port=5555):
                pytest.fail("the body must not run")

        assert _FakeServerSupervisor.shut_down == 1

    @pytest.mark.parametrize(
        "error",
        [ServerSpinupTimeoutError("too slow"), ServerStartFailedError("it exited", server_name="agent", errno=None)],
    )
    def test_a_server_that_does_not_start_is_a_config_error_with_the_cause(self, error: RuntimeError) -> None:
        _FakeServerSupervisor.start_error = error

        with pytest.raises(ConfigError, match="did not start") as raised:
            with serve_benchmark("bench"):
                pytest.fail("the body must not run")

        assert raised.value.__cause__ is error

    def test_ignores_the_command_line_of_the_calling_program(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["trainer", "--help"])

        with serve_benchmark("bench"):
            pass

        assert _FakeServerSupervisor.started_with.skip_exporters


class TestReadJsonlRows:
    def test_a_row_with_unicode_line_separators_is_read_whole(self, tmp_path: Path) -> None:
        from nemo_gym.environment.benchmark_preparation import read_jsonl_rows

        text = "a b\u0085c\x0bd\x0ce"
        path = tmp_path / "rows.jsonl"
        path.write_text(
            "".join(json.dumps({"q": text, "n": n}, ensure_ascii=False) + "\n" for n in range(2)), encoding="utf-8"
        )

        assert read_jsonl_rows(path) == [{"q": text, "n": 0}, {"q": text, "n": 1}]

    def test_blank_lines_are_skipped(self, tmp_path: Path) -> None:
        from nemo_gym.environment.benchmark_preparation import read_jsonl_rows

        path = tmp_path / "rows.jsonl"
        path.write_text('{"a": 1}\n\n{"a": 2}\n   \n', encoding="utf-8")

        assert read_jsonl_rows(path) == [{"a": 1}, {"a": 2}]
