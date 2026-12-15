# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A strict run re-judges its saved judge failures before its completion check can reject it.

``require_complete`` (on by default for ``gym eval submit``) makes ``run_from_config`` raise
``IncompleteEvaluationError`` when completed is below expected, and a masked judge failure is not completed. The
re-judge pass used to run only after ``run_from_config`` returned, so a strict run that ended with a due judge failure
was rejected before its judge was ever asked again. Both built-in collection entry points now run the pass first.

Not covered: a benchmark with a custom ``rollout_collection_driver`` runs neither the pass nor this ordering; its
driver owns collection and completion. These tests make no claim about such drivers.
"""

import pytest

from nemo_gym import rollout_reverification
from nemo_gym.cli import eval as eval_cli
from nemo_gym.rollouts.rollout_collection import RolloutCollectionHelper
from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError
from nemo_gym.rollouts.rollout_store import RolloutStore
from tests.unit_tests.eval.test_rejudge_saved_judge_failures import ANSWER, _run, _settle


@pytest.fixture
def strict_cli(tmp_path, monkeypatch):
    """``gym eval collect`` around a collection that saves one judge failure and is rejected by its real check."""
    output = tmp_path / "rollouts.jsonl"
    state = {"failures": None, "rejection": None, "failed_marks": 0, "reverify_passes": 0}

    async def collect(self, config):
        _, state["failures"] = _run(tmp_path, judge_failures=1)
        coverage = RolloutStore.read(output, import_legacy=False).coverage()
        try:
            config.check_completion(
                expected=coverage["expected"],
                results=[],
                completed=coverage["successful"] + coverage["final_zeros"],
                intentionally_omitted=coverage["intentionally_omitted"],
                retryable=coverage["retryable"] > 0,
                made_progress=True,
            )
        except IncompleteEvaluationError as error:
            state["rejection"] = error
            raise
        return []

    def configure(*, strict: bool, judge_answers: bool) -> None:
        async def reverify(self, config):
            state["reverify_passes"] += 1
            if judge_answers:
                _settle(output, state["failures"][0], 1.0)

        monkeypatch.setattr(RolloutCollectionHelper, "run_from_config", collect)
        monkeypatch.setattr(rollout_reverification.RolloutReverificationHelper, "run_from_config", reverify)
        monkeypatch.setattr(
            eval_cli,
            "get_global_config_dict",
            lambda: {
                "input_jsonl_fpath": str(tmp_path / "input.jsonl"),
                "output_jsonl_fpath": str(output),
                "require_complete": strict,
                "disable_aggregation": True,
            },
        )

    def mark_failed():
        state["failed_marks"] += 1

    monkeypatch.setattr(eval_cli, "mark_run_failed", mark_failed)
    monkeypatch.setattr(eval_cli, "_interrupt_on_sigterm", lambda: None)
    monkeypatch.setattr(eval_cli, "_finalize_live_exporters", lambda output: None)
    monkeypatch.setattr("nemo_gym.artifacts.resolved_config.write_resolved_config", lambda *args, **kwargs: None)
    for name in ("configure_telemetry_env", "init_telemetry", "shutdown_telemetry"):
        monkeypatch.setattr(f"nemo_gym.telemetry.setup.{name}", lambda *args, **kwargs: None)
    return output, state, configure


def test_a_strict_run_whose_judge_answers_on_the_pass_completes(strict_cli) -> None:
    output, state, configure = strict_cli
    configure(strict=True, judge_answers=True)

    eval_cli.collect_rollouts()

    assert state["rejection"] is not None  # the collection's own check did reject it first
    assert state["reverify_passes"] == 1 and state["failed_marks"] == 0
    coverage = RolloutStore.read(output, import_legacy=False).coverage()
    assert (coverage["successful"], coverage["expected"]) == (3, 3)


def test_a_strict_run_whose_judge_stays_down_keeps_its_original_rejection(strict_cli) -> None:
    output, state, configure = strict_cli
    configure(strict=True, judge_answers=False)

    with pytest.raises(SystemExit) as raised:
        eval_cli.collect_rollouts()

    assert state["reverify_passes"] == 1  # the pass ran before the rejection
    assert raised.value.code == state["rejection"].exit_code and state["failed_marks"] == 1
    coverage = RolloutStore.read(output, import_legacy=False).coverage()
    assert (coverage["successful"], coverage["expected"]) == (2, 3)  # the judge failure stays masked


def test_a_non_strict_rejection_is_raised_as_before_without_a_pass(strict_cli, monkeypatch) -> None:
    output, state, configure = strict_cli
    configure(strict=False, judge_answers=True)

    async def reject(self, config):
        _, state["failures"] = _run(output.parent, judge_failures=3)
        state["rejection"] = IncompleteEvaluationError("none of the dispatched rollouts produced a result")
        raise state["rejection"]

    monkeypatch.setattr(RolloutCollectionHelper, "run_from_config", reject)
    with pytest.raises(SystemExit) as raised:
        eval_cli.collect_rollouts()

    assert raised.value.code == state["rejection"].exit_code
    assert state["reverify_passes"] == 0 and state["failed_marks"] == 1


def test_the_e2e_entry_point_uses_the_same_ordering_and_the_custom_driver_branch_does_not() -> None:
    import inspect

    # The e2e entry point (what a submitted run executes) cannot run in a unit test: it starts the run's servers.
    # Its built-in branch calls the same ordered helper as `gym eval collect`; its custom-driver branch calls neither.
    e2e = inspect.getsource(eval_cli.e2e_rollout_collection)
    driver_call = e2e.index("asyncio.run(driver_fn(")
    driver = e2e[e2e.index("module_name, _, fn_name = driver_path") : driver_call]
    assert "_rejudge" not in driver
    built_in = e2e[driver_call : e2e.index("collection_completed = True", driver_call)]
    assert "_collect_and_rejudge(rch, rollout_collection_config, global_config_dict, output_fpath)" in built_in
    assert "_collect_and_rejudge(rch, config, " in inspect.getsource(eval_cli.collect_rollouts)


@pytest.mark.parametrize(
    "outcome, with_manifest",
    [
        ("complete", True),
        ("complete", False),
        ("first-score", False),
        ("first-score", True),
        ("partial", False),
        ("partial", True),
        ("retryable", True),
        ("provider-stop", True),
    ],
)
def test_a_rejected_run_recomputes_its_aggregate_and_keeps_its_batch_status_in_line_with_completion(
    tmp_path, monkeypatch, with_manifest, outcome
) -> None:
    """A saved answer's new grade reaches the aggregate, while an unfinished run's status stays pending."""
    import orjson

    import nemo_gym.rollouts.rollout_collection as collection
    from nemo_gym.rollouts.batch_status import observe_materialized_rows
    from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig
    from nemo_gym.utils.path_utils import aggregate_metrics_path_for
    from tests.unit_tests.rollouts.test_rollout_collection import (
        AsyncMock,
        FakeResponse,
        compute_aggregate_metrics,
        install_fake_server_client,
    )

    monkeypatch.setattr(collection, "get_global_config_dict", lambda: {})
    input_fpath = tmp_path / "input.jsonl"
    input_fpath.write_text(
        "".join(
            orjson.dumps(
                {
                    "responses_create_params": {"input": []},
                    "agent_ref": {"name": "my_agent"},
                    "x": i,
                    "task_source": "src",
                }
            ).decode()
            + "\n"
            for i in range(3 if outcome == "partial" else 2)
        )
    )
    output = tmp_path / "rollouts.jsonl"
    manifest_fpath = tmp_path / "batch_manifest.json"
    run_config = {
        "input_jsonl_fpath": str(input_fpath),
        "output_jsonl_fpath": str(output),
        "batch_manifest_fpath": str(manifest_fpath),
        "route_failures_to_sidecar": True,
        "disable_health_check": True,
        "require_complete": True,
        "allow_incomplete_aggregate": outcome != "complete",
    }
    if not with_manifest:
        run_config.pop("batch_manifest_fpath")
    config = RolloutCollectionConfig(**run_config)
    rows = collection.RolloutCollectionHelper._preprocess_rows_from_config(None, config)
    [(agent, observed)] = observe_materialized_rows(rows).items()
    manifest_fpath.write_bytes(
        orjson.dumps(
            {
                "schema_version": "1",
                "members": {
                    "bench": {
                        "agent_name": agent,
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
    judge_down = {
        "_ng_failure_id": "judge-0",
        "reward": 0.0,
        "mask_sample": True,
        "failure_kind": "judge_failed",
        "_ng_failure_class": "judge_failed",
        "response": ANSWER,
    }

    async def post(server_name, url_path, json, **kwargs):
        if url_path == "/run":
            if json["x"] == 0:
                return FakeResponse(200, judge_down)
            if outcome != "complete" and json["x"] == (2 if outcome == "partial" else 1):
                return FakeResponse(
                    200,
                    {
                        "failure_kind": "provider_credentials_rejected"
                        if outcome == "provider-stop"
                        else "agent_run_error",
                        "_ng_failure_class": "agent_run_error",
                        "_ng_failure_terminal": outcome != "retryable",
                    },
                )
            return FakeResponse(200, {"reward": 1.0, "response": {}})
        return FakeResponse(200, compute_aggregate_metrics([dict(r) for r in json.verify_responses]).model_dump())

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    exported = []
    monkeypatch.setattr(collection, "export_metrics", lambda *args, **kwargs: exported.append(args))
    # The export guard reads the strict run's saved configuration.
    (tmp_path / "rollouts_resolved_config.yaml").write_text("require_complete: true\n")
    aggregate = aggregate_metrics_path_for(output)
    aggregate.write_text("[]")  # an earlier segment's aggregate, which the rejected run removes

    async def judge_answers(self, config):
        failure = RolloutStore.read(output, import_legacy=False).failures()[0]
        _settle(output, failure, 1.0 if outcome == "complete" else 0.0)
        # The pass starts from the rejected run: no score published, aggregation still pending.
        if outcome == "first-score":
            assert not aggregate.exists()
        pending = orjson.loads(status_path.read_bytes())
        assert pending["members"][agent]["aggregation_status"] == "pending"

    monkeypatch.setattr(rollout_reverification.RolloutReverificationHelper, "run_from_config", judge_answers)

    status_path = tmp_path / ("batch_status.json" if with_manifest else "rollouts_batch_status.json")
    if outcome == "complete":
        eval_cli._collect_and_rejudge(collection.RolloutCollectionHelper(), config, run_config, output)
    else:
        with pytest.raises(IncompleteEvaluationError):
            eval_cli._collect_and_rejudge(collection.RolloutCollectionHelper(), config, run_config, output)

    if outcome in {"retryable", "provider-stop"}:
        assert not aggregate.exists()
        assert not exported
        return

    metrics = orjson.loads(aggregate.read_bytes())
    assert metrics[0]["key_metrics"]["mean/reward"] == {"complete": 1.0, "first-score": 0.0, "partial": 0.5}[outcome]
    status = orjson.loads(status_path.read_bytes())
    assert status["members"][agent]["aggregation_status"] == ("complete" if outcome == "complete" else "pending")
    assert status["members"][agent]["completed_rollout_count"] == (1 if outcome == "first-score" else 2)
    coverage = RolloutStore.read(output, import_legacy=False).coverage()
    assert coverage["retryable"] == 0
    assert (coverage["settled"] == coverage["expected"]) is (outcome == "complete")
    assert bool(exported) is (outcome == "complete")


@pytest.mark.parametrize(
    ("replies", "regrade", "dispatched", "kind"),
    [
        pytest.param("ddddddd", "", 3, "provider_credentials_rejected", id="still-refused"),
        pytest.param("ddddddd", "ggg", 3, "provider_credentials_rejected", id="graded-by-the-pass"),
        pytest.param("ddddddd", "dgd", 3, "provider_credentials_rejected", id="refusals-between-grades"),
        pytest.param("ddddddd", "qqq", 3, "provider_credentials_rejected", id="refused-then-spent"),
        pytest.param("Qdddddd", "d", 1, "provider_quota_exhausted", id="spent-then-refused"),
        pytest.param("Qdddddd", "g", 1, "provider_quota_exhausted", id="spent-then-graded"),
    ],
)
def test_a_strict_run_keeps_the_collections_provider_stop_after_the_saved_answer_pass(
    tmp_path, monkeypatch, capsys, replies, regrade, dispatched, kind
) -> None:
    """A provider stop the collection raised stands after the saved-answer pass, whatever the pass grades: exit 76,
    its diagnosis, and its kind for the chain guard, as on a run that is not strict. A provider that answers again
    continues with gym eval resubmit --recover, as the stop's message says.

    Replies, from the collector or the pass: d = judge 403, q = spent judge quota with a reset ahead (not graded again
    before it), Q = spent quota without a reset time (graded again by the pass). The pass acts on the saved failures
    in order: g = graded, any other letter = failed again with that reply; failures past the string stay as they were."""
    from datetime import datetime, timedelta, timezone

    import orjson

    import nemo_gym.rollouts.rollout_collection as collection
    from nemo_gym.core.failure_transport import FailureReportRow
    from nemo_gym.core.typed_exceptions import failure_report_for
    from nemo_gym.eval.recovery.markers import DRIVER_FAILURE_ENV, GUARDED_DRIVER_FAILURE_KINDS, record_failure_kind
    from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig
    from nemo_gym.rollouts.rollout_records import logical_rollout_id
    from nemo_gym.verification.judge import judge_provider_stopped
    from tests.unit_tests.rollouts.test_rollout_collection import AsyncMock, FakeResponse, install_fake_server_client
    from tests.unit_tests.rollouts.test_rollout_recovery import _judge_failed_row

    reset = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d %H:%M UTC")

    def spent_row(*, resets: bool = True) -> dict:
        reason = f"grading quota exhausted, resets at {reset}" if resets else "grading quota exhausted"
        stop = judge_provider_stopped(reason, failure_kind="provider_quota_exhausted", operation="judge.request")
        fields = FailureReportRow.fields(failure_report_for(stop))
        return fields | {
            "_ng_failure_class": "judge_failed",
            "failure_kind": "provider_quota_exhausted",
            "failure_reason": reason,
            "mask_sample": True,
            "reward": 0.0,
        }

    rows = {"d": lambda: _judge_failed_row(403), "q": spent_row, "Q": lambda: spent_row(resets=False)}
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: {})
    input_fpath = tmp_path / "input.jsonl"
    input_fpath.write_text(
        "".join(
            orjson.dumps(
                {
                    "responses_create_params": {"input": []},
                    "agent_ref": {"name": "my_agent"},
                    "x": i,
                    "task_source": "src",
                }
            ).decode()
            + "\n"
            for i in range(len(replies))
        )
    )
    output = tmp_path / "rollouts.jsonl"
    run_config = {
        "input_jsonl_fpath": str(input_fpath),
        "output_jsonl_fpath": str(output),
        "route_failures_to_sidecar": True,
        "disable_health_check": True,
        "disable_aggregation": True,
        "require_complete": True,
        "num_samples_in_parallel": 1,
    }
    config = RolloutCollectionConfig(**run_config)
    calls = []

    async def post(**kwargs):
        calls.append(kwargs["json"])
        return FakeResponse(200, rows[replies[len(calls) - 1]]() | {"response": ANSWER})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

    def failed_again(failure: dict, fields: dict) -> None:
        """What the pass saves when a re-grade fails again: the re-judgment's own judge failure."""
        with RolloutStore.open_for_rejudgment(output) as store:
            pending = store.admit_rejudgment(failure)
            # A re-grade keeps the saved answer; only its grading changes.
            result = {k: v for k, v in failure.items() if not k.startswith("_ng_failure")}
            result |= {k: v for k, v in fields.items() if k != "response"}
            result |= {
                "_ng_rejudged_failure_id": failure["_ng_failure_id"],
                "_ng_rejudge_operation_id": pending.operation_id,
                "_ng_rejudge_admitted_at": pending.admitted_at,
            }
            assert store.record_rejudgment(failure, result)
            store.close_rejudgment(logical_rollout_id(failure), pending.operation_id)

    async def saved_answer_pass(self, config):
        for action, failure in zip(regrade, RolloutStore.read(output, import_legacy=False).failures(), strict=False):
            if action == "g":
                _settle(output, failure, 1.0)
            else:
                failed_again(failure, rows[action]())

    monkeypatch.setattr(rollout_reverification.RolloutReverificationHelper, "run_from_config", saved_answer_pass)
    marker = tmp_path / ".gym_driver_failure.1"
    monkeypatch.setenv(DRIVER_FAILURE_ENV, str(marker))

    with pytest.raises(IncompleteEvaluationError) as raised:
        eval_cli._collect_and_rejudge(collection.RolloutCollectionHelper(), config, run_config, output)
    record_failure_kind(raised.value)  # what the CLI's exit handler leaves for the next segment's guard

    assert "were not re-judged" not in capsys.readouterr().out  # the pass saved every grade it was given
    assert len(calls) == dispatched and RolloutStore.read(output, import_legacy=False).coverage()["retryable"] > 0
    assert raised.value.exit_code == 76 and raised.value.failure_kind == kind
    assert kind in GUARDED_DRIVER_FAILURE_KINDS and marker.read_text() == f"{kind}\n"
    assert "gym eval resubmit --recover" in str(raised.value)
    if kind == "provider_quota_exhausted":
        assert "quota is exhausted (provider_quota_exhausted)" in str(raised.value)
    else:
        assert "denied access (HTTP 403)" in str(raised.value) and "Fix the key" in str(raised.value)


@pytest.mark.parametrize(
    ("refused_by", "pass_grades"),
    [
        pytest.param("agent", False, id="model-key-spent"),
        pytest.param("judge", False, id="judge-key-spent"),
        pytest.param("judge", True, id="judge-key-graded-by-the-pass"),
    ],
)
def test_a_strict_run_keeps_the_collections_quota_stop_after_the_saved_answer_pass(
    tmp_path, monkeypatch, refused_by, pass_grades
) -> None:
    """One task refused for a spent key and two never sent: the strict run still stops with exit 76, the quota reason
    and its kind for the chain guard, whatever the pass grades. The two untouched tasks alone would make it exit 75."""
    import orjson

    import nemo_gym.rollouts.rollout_collection as collection
    from nemo_gym.core.failure_transport import FailureReportRow
    from nemo_gym.core.typed_exceptions import failure_report_for
    from nemo_gym.eval.recovery.markers import DRIVER_FAILURE_ENV, record_failure_kind
    from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig
    from nemo_gym.verification.judge import judge_provider_stopped
    from tests.unit_tests.rollouts.test_rollout_collection import AsyncMock, FakeResponse, install_fake_server_client

    if refused_by == "agent":
        refused = {
            "_ng_failure_class": "provider_quota_exhausted",
            "_ng_failure_kind": "provider_quota_exhausted",
            "_ng_failure_stage": "agent",
            "_ng_failure_message": "Model HTTP 429: insufficient_quota",
        }
    else:
        stop = judge_provider_stopped(
            "grading quota exhausted", failure_kind="provider_quota_exhausted", operation="judge.request"
        )
        refused = FailureReportRow.fields(failure_report_for(stop)) | {
            "_ng_failure_class": "judge_failed",
            "failure_kind": "provider_quota_exhausted",
            "failure_reason": "grading quota exhausted",
            "mask_sample": True,
            "reward": 0.0,
            "response": ANSWER,
        }
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: {})
    input_fpath = tmp_path / "input.jsonl"
    input_fpath.write_text(
        "".join(
            orjson.dumps(
                {"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i}
            ).decode()
            + "\n"
            for i in range(3)
        )
    )
    output = tmp_path / "rollouts.jsonl"
    run_config = {
        "input_jsonl_fpath": str(input_fpath),
        "output_jsonl_fpath": str(output),
        "route_failures_to_sidecar": True,
        "disable_health_check": True,
        "disable_aggregation": True,
        "require_complete": True,
        "num_samples_in_parallel": 1,
    }
    calls = []

    async def post(**kwargs):
        calls.append(kwargs["json"])
        return FakeResponse(200, refused)

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

    async def saved_answer_pass(self, config):
        if pass_grades:
            for failure in RolloutStore.read(output, import_legacy=False).failures():
                _settle(output, failure, 1.0)

    monkeypatch.setattr(rollout_reverification.RolloutReverificationHelper, "run_from_config", saved_answer_pass)
    marker = tmp_path / ".gym_driver_failure.1"
    monkeypatch.setenv(DRIVER_FAILURE_ENV, str(marker))

    with pytest.raises(IncompleteEvaluationError) as raised:
        eval_cli._collect_and_rejudge(
            collection.RolloutCollectionHelper(), RolloutCollectionConfig(**run_config), run_config, output
        )
    record_failure_kind(raised.value)  # what the CLI's exit handler leaves for the next segment's guard

    assert len(calls) == 1 and RolloutStore.read(output, import_legacy=False).coverage()["retryable"] > 0
    assert raised.value.exit_code == 76 and raised.value.failure_kind == "provider_quota_exhausted"
    assert "quota is exhausted (provider_quota_exhausted)" in str(raised.value)
    assert marker.read_text() == "provider_quota_exhausted\n"


def test_a_strict_resume_after_quota_is_restored_keeps_the_spent_attempts_stop(tmp_path, monkeypatch) -> None:
    """Cap one: task 0 is refused for a spent model key. Once quota is restored, a strict resume scores tasks 1 and 2,
    and the saved-answer pass keeps the collection's stop, which names the spent attempts and their remedy."""
    import orjson

    import nemo_gym.rollouts.rollout_collection as collection
    from tests.unit_tests.rollouts.test_rollout_collection import AsyncMock, FakeResponse, install_fake_server_client

    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "1")
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: {})
    input_fpath = tmp_path / "input.jsonl"
    input_fpath.write_text(
        "".join(
            orjson.dumps(
                {"responses_create_params": {"input": []}, "agent_ref": {"name": "my_agent"}, "x": i}
            ).decode()
            + "\n"
            for i in range(3)
        )
    )
    output = tmp_path / "rollouts.jsonl"
    run_config = {
        "input_jsonl_fpath": str(input_fpath),
        "output_jsonl_fpath": str(output),
        "route_failures_to_sidecar": True,
        "disable_health_check": True,
        "disable_aggregation": True,
        "require_complete": True,
        "num_samples_in_parallel": 1,
    }

    def strict_run(**overrides) -> None:
        config = run_config | overrides
        eval_cli._collect_and_rejudge(
            RolloutCollectionHelper(), collection.RolloutCollectionConfig(**config), config, output
        )

    refused = {
        "_ng_failure_class": "provider_quota_exhausted",
        "_ng_failure_kind": "provider_quota_exhausted",
        "_ng_failure_stage": "agent",
        "_ng_failure_message": "Model HTTP 429: insufficient_quota",
    }
    install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, refused)))
    with pytest.raises(IncompleteEvaluationError, match="quota is exhausted") as stopped:
        strict_run()
    assert stopped.value.exit_code == 76 and stopped.value.failure_kind == "provider_quota_exhausted"

    dispatched = []

    async def restored(**kwargs):
        dispatched.append(kwargs["json"]["x"])
        return FakeResponse(200, {"reward": 1.0, "response": {}})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=restored))
    with pytest.raises(IncompleteEvaluationError) as resumed:
        strict_run(resume_from_cache=True)

    assert sorted(dispatched) == [1, 2]
    # Exit 76 without the quota kind: the chain stops, but does not read it as a quota stop.
    assert resumed.value.exit_code == 76 and resumed.value.failure_kind is None
    assert "1 rollout(s) the model provider refused" in str(resumed.value)
    assert "gym eval resubmit --recover --extend-attempts 1" in str(resumed.value)
