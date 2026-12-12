# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A strict run needs completeness or the explicit opt-in before saved-answer rejudging recomputes its metrics.
Its per-agent completion files still require a complete run."""

import json
from types import SimpleNamespace

import pytest

from nemo_gym.cli import eval as eval_cli


@pytest.fixture
def pass_settles_one_row(monkeypatch):
    aggregations = []

    async def rejudge(run_config, output, *, helper):
        return 1

    class Helper:
        async def run_from_config(self, config):
            aggregations.append(config)

    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.rejudge_saved_judge_failures", rejudge)
    monkeypatch.setattr("nemo_gym.rollouts.rollout_collection.RolloutAggregationHelper", Helper)
    monkeypatch.setattr(
        "nemo_gym.rollouts.rollout_collection.RolloutAggregationConfig",
        SimpleNamespace(model_validate=lambda values: values),
    )
    return aggregations


@pytest.mark.parametrize(
    "complete_only, run_is_complete, aggregate_written, recomputed",
    [
        pytest.param(True, False, False, 0, id="rejected-and-still-incomplete"),
        # A stale aggregate does not authorize publishing without the opt-in.
        pytest.param(True, False, True, 0, id="rejected-and-still-incomplete-with-stale-aggregate"),
        pytest.param(True, True, False, 1, id="rejected-and-completed-by-the-pass"),
        pytest.param(False, False, False, 1, id="not-a-rejection"),
    ],
)
def test_metrics_are_recomputed_only_for_a_run_that_may_publish_them(
    tmp_path, monkeypatch, pass_settles_one_row, complete_only, run_is_complete, aggregate_written, recomputed
) -> None:
    reads = []
    monkeypatch.setattr(eval_cli, "_saved_run_complete", lambda output: reads.append(output) or run_is_complete)
    if aggregate_written:
        (tmp_path / "rollouts_aggregate_metrics.json").write_text("[]")

    returned = eval_cli._rejudge_saved_judge_failures(
        {},
        tmp_path / "rollouts.jsonl",
        SimpleNamespace(disable_aggregation=False, allow_incomplete_aggregate=False),
        complete_only=complete_only,
    )

    assert len(pass_settles_one_row) == recomputed
    # Completeness is read once, after the pass, and returned; a non-rejection never reads it.
    assert len(reads) == (1 if complete_only else 0)
    assert returned is (complete_only and run_is_complete)


@pytest.mark.parametrize(
    "complete_only, run_is_complete, recomputed",
    [
        pytest.param(True, False, 0, id="rejected-and-still-incomplete"),
        pytest.param(True, True, 1, id="rejected-and-completed-before-the-pass-raised"),
        pytest.param(False, True, 0, id="not-a-rejection-keeps-log-and-return"),
    ],
)
def test_a_pass_that_raises_still_lets_a_completed_strict_run_publish_its_metrics(
    tmp_path, monkeypatch, pass_settles_one_row, complete_only, run_is_complete, recomputed
) -> None:
    async def rejudge(run_config, output, *, helper):
        raise OSError("disk full")

    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.rejudge_saved_judge_failures", rejudge)
    monkeypatch.setattr(eval_cli, "_saved_run_complete", lambda output: run_is_complete)

    eval_cli._rejudge_saved_judge_failures(
        {},
        tmp_path / "rollouts.jsonl",
        SimpleNamespace(disable_aggregation=False, allow_incomplete_aggregate=False),
        complete_only=complete_only,
    )

    assert len(pass_settles_one_row) == recomputed


def test_disabled_aggregation_is_still_respected_when_the_pass_raised(
    tmp_path, monkeypatch, pass_settles_one_row
) -> None:
    async def rejudge(run_config, output, *, helper):
        raise OSError("disk full")

    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.rejudge_saved_judge_failures", rejudge)
    monkeypatch.setattr(eval_cli, "_saved_run_complete", lambda output: True)

    eval_cli._rejudge_saved_judge_failures(
        {}, tmp_path / "rollouts.jsonl", SimpleNamespace(disable_aggregation=True), complete_only=True
    )

    assert pass_settles_one_row == []


@pytest.mark.parametrize("failing_step", [None, "recompute", "refresh"])
def test_completion_files_follow_the_recomputed_metrics_or_are_removed(
    tmp_path, monkeypatch, pass_settles_one_row, failing_step
) -> None:
    """Completion files written during collection never keep the scores from before the re-judge pass."""
    output = tmp_path / "rollouts.jsonl"
    complete_dir = tmp_path / "rollouts_agent_complete"
    complete_dir.mkdir()
    (complete_dir / "alpha.json").write_text("{}")
    refreshed = []

    class Helper:
        async def run_from_config(self, config):
            if failing_step == "recompute":
                raise OSError("disk full")

    def refresh(path, global_config_dict):
        if failing_step == "refresh":
            raise OSError("disk full")
        refreshed.append(path)

    monkeypatch.setattr("nemo_gym.rollouts.rollout_collection.RolloutAggregationHelper", Helper)
    monkeypatch.setattr("nemo_gym.rollouts.rollout_collection.refresh_agent_complete_files", refresh)

    eval_cli._rejudge_saved_judge_failures(
        {}, output, SimpleNamespace(disable_aggregation=False, allow_incomplete_aggregate=False)
    )

    assert refreshed == ([output] if failing_step is None else [])
    assert complete_dir.exists() is (failing_step is None)


def _completion_files(tmp_path, agents=("alpha_agent", "beta_agent")):
    """One completion file per agent, named after the agent, as the collector names it with one environment server
    per agent, and naming that server inside."""
    complete_dir = tmp_path / "rollouts_agent_complete"
    complete_dir.mkdir()
    for agent in agents:
        server = agent.replace("_agent", "_environment_server")
        (complete_dir / f"{agent}.json").write_text(
            json.dumps({"agent_ref": {"name": agent}, "_ng_environment_server": server})
        )
    return complete_dir


@pytest.mark.parametrize(
    "settled, left",
    [
        ({"alpha-rollout": "alpha_environment_server"}, ["beta_agent.json"]),
        ({}, ["alpha_agent.json", "beta_agent.json"]),
        ({"alpha-rollout": None}, None),
    ],
    ids=["regraded", "nothing-saved", "unstamped"],
)
def test_a_strict_run_left_incomplete_by_the_pass_removes_the_files_it_regraded(
    tmp_path, monkeypatch, pass_settles_one_row, settled, left
) -> None:
    """No run-wide metrics follow the pass, so the files of the environment servers whose outcomes it saved would keep
    their old scores; the other files stand. A saved outcome that names no environment server leaves no file."""
    complete_dir = _completion_files(tmp_path)

    async def rejudge(run_config, output, *, helper):
        helper.settled_environment_servers.update(settled)
        raise OSError("disk full")  # what the pass saved before it raised still counts

    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.rejudge_saved_judge_failures", rejudge)
    monkeypatch.setattr(eval_cli, "_saved_run_complete", lambda output: False)
    monkeypatch.setattr(eval_cli, "_refresh_settled_source", lambda *args, **kwargs: {})

    eval_cli._rejudge_saved_judge_failures(
        {},
        tmp_path / "rollouts.jsonl",
        SimpleNamespace(disable_aggregation=False, allow_incomplete_aggregate=False),
        complete_only=True,
    )

    assert pass_settles_one_row == []
    if left is None:
        assert not complete_dir.exists()
    else:
        assert sorted(path.name for path in complete_dir.iterdir()) == left


@pytest.mark.parametrize("retryable, recomputed", [(0, 1), (1, 0)], ids=["eligible", "still-retryable"])
def test_an_incomplete_aggregate_keeps_the_completion_files_the_pass_did_not_regrade(
    tmp_path, monkeypatch, pass_settles_one_row, retryable, recomputed
) -> None:
    """An opted-in strict run with nothing left to retry writes its aggregate without a complete run, so the files of
    the outcomes the pass saved are removed and the others stand beside it, unrefreshed."""
    complete_dir = _completion_files(tmp_path)
    refreshed = []
    store = SimpleNamespace(coverage=lambda: {"retryable": retryable}, failures=lambda: [])

    async def rejudge(run_config, output, *, helper):
        helper.settled_environment_servers["alpha-rollout"] = "alpha_environment_server"
        return 1

    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.rejudge_saved_judge_failures", rejudge)
    monkeypatch.setattr(eval_cli, "_saved_run_complete", lambda output: False)
    monkeypatch.setattr(eval_cli, "_refresh_settled_source", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        "nemo_gym.rollouts.rollout_store.RolloutStore", SimpleNamespace(read=lambda *args, **kwargs: store)
    )
    monkeypatch.setattr(
        "nemo_gym.rollouts.rollout_collection.refresh_agent_complete_files",
        lambda output, global_config_dict: refreshed.append(output),
    )

    eval_cli._rejudge_saved_judge_failures(
        {},
        tmp_path / "rollouts.jsonl",
        SimpleNamespace(disable_aggregation=False, allow_incomplete_aggregate=True),
        complete_only=True,
    )

    assert len(pass_settles_one_row) == recomputed
    assert sorted(path.name for path in complete_dir.iterdir()) == ["beta_agent.json"]
    assert refreshed == []


def test_a_strict_pass_that_saves_one_regrade_and_then_disconnects_keeps_the_other_servers_file(
    tmp_path, monkeypatch
) -> None:
    """The real pass saves LMArena's re-grade, then the other verifier disconnects. The agents and their environment
    servers have different names, each file is named after its agent, and the local config holds only collector
    options (as with --no-serve), so only the server stamped on the saved re-grade can name the file to remove."""
    import asyncio

    from aiohttp import ServerDisconnectedError

    from nemo_gym.rollouts.rollout_recovery import RunManifest
    from nemo_gym.rollouts.rollout_store import RolloutStore
    from tests.unit_tests.eval.test_rejudge_saved_judge_failures import ANSWER, _verifier

    agents = ("lmarena_v2_benchmark_agent", "aime_benchmark_agent")
    rows = [
        {"_ng_task_index": i, "_ng_rollout_index": 0, "agent_ref": {"name": agent}} for i, agent in enumerate(agents)
    ]
    source = tmp_path / "source.jsonl"
    source.write_text("".join(f"{json.dumps(row)}\n" for row in rows))
    output = tmp_path / "rollouts.jsonl"
    with RolloutStore.start_or_resume(
        output,
        lambda: (rows, RunManifest.create(source, rows, {}, {name: {"responses_api_agents": {}} for name in agents})),
        resume=False,
    ) as store:
        for row in store.pending():
            store.record_dispatch(row)
            store.record_outcome(
                row
                | {
                    "_ng_environment_server": row["agent_ref"]["name"].replace("_agent", "_environment_server"),
                    "_ng_failure_class": "judge_failed",
                    "_ng_failure_id": f"judge-{row['_ng_task_index']}",
                    "failure_kind": "judge_failed",
                    "mask_sample": True,
                    "reward": 0.0,
                    "response": ANSWER,
                }
            )
    complete_dir = _completion_files(tmp_path, agents)

    async def reply(task, payload):
        if task == 1:
            await asyncio.sleep(0.05)  # LMArena's re-grade has answered by then
            raise ServerDisconnectedError()
        return payload | {"reward": 1.0}

    _verifier(monkeypatch, reply)
    monkeypatch.setattr(
        "nemo_gym.eval.rollout_reverification._build_agent_to_resources_server_mapping",
        lambda _: {agent: f"{agent}_resources_server" for agent in agents},
    )
    monkeypatch.setattr(eval_cli, "_refresh_settled_source", lambda *args, **kwargs: {})

    eval_cli._rejudge_saved_judge_failures(
        {"num_samples_in_parallel": 4},
        output,
        SimpleNamespace(disable_aggregation=False, allow_incomplete_aggregate=False),
        complete_only=True,
    )

    scored = {
        row["_ng_task_index"]: row["reward"]
        for row in RolloutStore.read(output, import_legacy=False).selected("success")
    }
    assert scored == {0: 1.0}  # LMArena's re-grade was saved; the other rollout is still a judge failure
    assert sorted(path.name for path in complete_dir.iterdir()) == ["aime_benchmark_agent.json"]


@pytest.mark.parametrize(
    "complete_only, run_is_complete, rows_settled, refreshed",
    [
        pytest.param(True, False, 3, 1, id="incomplete-strict-run-describes-the-settled-rows"),
        pytest.param(True, False, 0, 0, id="nothing-settled-leaves-the-summary-as-written"),
        pytest.param(True, True, 3, 0, id="completed-run-gets-it-from-the-aggregation"),
        pytest.param(False, False, 3, 0, id="not-a-rejection-gets-it-from-the-aggregation"),
    ],
)
def test_an_incomplete_strict_run_refreshes_its_quality_summary_without_publishing_metrics(
    tmp_path, monkeypatch, pass_settles_one_row, complete_only, run_is_complete, rows_settled, refreshed
) -> None:
    async def rejudge(run_config, output, *, helper):
        return rows_settled

    calls = []
    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.rejudge_saved_judge_failures", rejudge)
    monkeypatch.setattr(eval_cli, "_saved_run_complete", lambda output: run_is_complete)
    monkeypatch.setattr(eval_cli, "_refresh_settled_source", lambda *args, **kwargs: calls.append(kwargs) or {})

    eval_cli._rejudge_saved_judge_failures(
        {},
        tmp_path / "rollouts.jsonl",
        SimpleNamespace(disable_aggregation=False, allow_incomplete_aggregate=False),
        complete_only=complete_only,
    )

    assert len(calls) == refreshed
    assert all(call["metrics"] is False and call["workdir"] == tmp_path for call in calls)
    # An incomplete strict run still publishes no score.
    assert len(pass_settles_one_row) == (1 if run_is_complete or not complete_only else 0)


@pytest.mark.parametrize(
    "complete_only, run_is_complete, refreshed",
    [
        pytest.param(True, False, 1, id="incomplete-strict-run-describes-the-rows-settled-before-the-disconnect"),
        pytest.param(True, True, 0, id="completed-run-gets-it-from-the-aggregation"),
        pytest.param(False, False, 0, id="not-a-rejection-keeps-log-and-return"),
    ],
)
def test_a_pass_that_settled_rows_and_then_disconnected_refreshes_the_quality_summary(
    tmp_path, monkeypatch, pass_settles_one_row, complete_only, run_is_complete, refreshed
) -> None:
    from aiohttp import ServerDisconnectedError

    async def rejudge(run_config, output, *, helper):
        raise ServerDisconnectedError()  # an earlier re-judgment was saved, the count is never returned

    calls = []
    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.rejudge_saved_judge_failures", rejudge)
    monkeypatch.setattr(eval_cli, "_saved_run_complete", lambda output: run_is_complete)
    monkeypatch.setattr(eval_cli, "_refresh_settled_source", lambda *args, **kwargs: calls.append(kwargs) or {})

    eval_cli._rejudge_saved_judge_failures(
        {},
        tmp_path / "rollouts.jsonl",
        SimpleNamespace(disable_aggregation=False, allow_incomplete_aggregate=False),
        complete_only=complete_only,
    )

    assert len(calls) == refreshed
    assert all(call["metrics"] is False and call["workdir"] == tmp_path for call in calls)
    # An incomplete strict run still publishes no score.
    assert len(pass_settles_one_row) == (1 if run_is_complete else 0)


@pytest.mark.parametrize(
    "appended, refreshed",
    [
        pytest.param(True, 1, id="a-pass-that-saved-new-judge-failures-refreshes-the-summary"),
        pytest.param(False, 0, id="a-pass-that-saved-nothing-leaves-it"),
    ],
)
def test_a_pass_that_returns_zero_but_saved_evidence_refreshes_the_quality_summary(
    tmp_path, monkeypatch, appended, refreshed
) -> None:
    output = tmp_path / "rollouts.jsonl"
    output.write_text('{"_ng_task_index": 0}\n')
    failures = tmp_path / "rollouts_failures.jsonl"
    failures.write_text('{"_ng_failure_class": "judge_failed"}\n')

    async def rejudge(run_config, output_fpath, *, helper):
        if appended:  # every re-grade failed again: the failure is saved, no result was settled
            with failures.open("a") as handle:
                handle.write('{"_ng_failure_class": "judge_failed"}\n')
        return 0

    calls = []
    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.rejudge_saved_judge_failures", rejudge)
    monkeypatch.setattr(eval_cli, "_saved_run_complete", lambda path: False)
    monkeypatch.setattr(eval_cli, "_refresh_settled_source", lambda *args, **kwargs: calls.append(kwargs) or {})

    eval_cli._rejudge_saved_judge_failures(
        {}, output, SimpleNamespace(disable_aggregation=False, allow_incomplete_aggregate=False), complete_only=True
    )

    assert len(calls) == refreshed
    assert all(call["metrics"] is False for call in calls)


@pytest.mark.parametrize("form", ["model_call_failed", ["model_call_failed"], "model_call_failed,model_call_failed"])
def test_the_settled_health_settings_accept_every_form_of_the_ignored_checks(form) -> None:
    from nemo_gym.rollouts.rollout_health import normalize_ignored_checks

    settings = eval_cli._SettledHealthSettings.model_validate({"health_check_ignored_checks": form})

    assert settings.health_check_ignored_checks == list(normalize_ignored_checks(["model_call_failed"]))
    assert settings.health_check_ignored_checks, "the check name is kept, not dropped"
