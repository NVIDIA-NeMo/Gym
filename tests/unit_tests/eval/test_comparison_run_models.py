# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`gym eval compare` notes when the compared runs configure different models besides the policy model.

Each run here records its provenance with `write_run_provenance` from its config, and rollout collection names the
policy server on each record, so the comparison reads what a real run leaves beside its rollouts.
"""

from pathlib import Path

import orjson
import pytest
from omegaconf import OmegaConf

from nemo_gym.config.global_config import ENVIRONMENT_SERVER_STAMP_KEY_NAME, ROLLOUT_INDEX_KEY_NAME
from nemo_gym.eval.comparison import rollout_rows
from nemo_gym.eval.comparison.report import _markdown_text, render_markdown, write_reports
from nemo_gym.eval.comparison.runner import build_comparison_result
from nemo_gym.eval.comparison.schema import ComparisonConfig, ComparisonResult
from nemo_gym.metrics.reward_profile import compute_aggregate_metrics
from nemo_gym.rollouts.provenance import TOP_LEVEL_PATH, RunProvenance, write_run_provenance
from nemo_gym.rollouts.rollout_collection import NG_POLICY_MODEL_SERVER_KEY, _record_policy_model_server
from nemo_gym.utils.path_utils import aggregate_metrics_path_for, materialized_path_for, provenance_path_for


def _config(
    policy: str,
    *,
    judge: str,
    simulator: str,
    policy_server: str,
    pinned: bool,
    agent_judge: str | None = None,
    judge_agent: bool = False,
    agent: str = "bench_agent",
    other_agent_judge: str | None = None,
    judge_on_vllm: bool = False,
) -> dict:
    """A run of an agent that drives ``policy_server``, talks to a user simulator, and is graded by a judge.

    Like many shipped configs, the agent and the resources server repeat the policy's name in settings of their own.
    With ``pinned``, the run also names its judge at the top level, as FinanceBench's `judge_model_name` does, and its
    user simulator in a setting of the resources server, outside any model server. With ``agent_judge``, the agent
    grades its answers itself with that judge, as VCQA's `judge_model_name` does. With ``judge_agent``, a second agent,
    `judge_agent`, drives the judge's model server as its policy. The compared agent is called ``agent``. With
    ``other_agent_judge``, another agent, `other_agent`, drives the same policy and grades its answers with that judge.
    With ``judge_on_vllm``, the judge's model server serves it through `vllm_model` rather than `openai_model`.
    """

    def model_server(**settings: str) -> dict:
        kind = "vllm_model" if "model" in settings else "openai_model"
        return {"responses_api_models": {kind: {"entrypoint": "app.py", **settings}}}

    config = {
        "policy_model_name": policy,
        policy_server: model_server(model=policy),
        "judge_model": model_server(model=judge) if judge_on_vllm else model_server(openai_model=judge),
        "user_simulator": model_server(openai_model=simulator),
        agent: {
            "responses_api_agents": {
                "harness_agent": {
                    "entrypoint": "app.py",
                    "model_server": {"type": "responses_api_models", "name": policy_server},
                    "user_model_server": {"type": "responses_api_models", "name": "user_simulator"},
                    "agent_kwargs": {"model": f"openai/{policy}"},
                }
            }
        },
        "bench": {
            "resources_servers": {
                "bench": {
                    "entrypoint": "app.py",
                    "judge_model_server": {"type": "responses_api_models", "name": "judge_model"},
                    "execution": {"model_name": policy},
                }
            }
        },
    }
    if agent_judge is not None:
        config[agent]["responses_api_agents"]["harness_agent"]["judge_model_name"] = agent_judge
    if judge_agent:
        config["judge_agent"] = {
            "responses_api_agents": {
                "harness_agent": {
                    "entrypoint": "app.py",
                    "model_server": {"type": "responses_api_models", "name": "judge_model"},
                }
            }
        }
    if other_agent_judge is not None:
        config["other_agent"] = {
            "responses_api_agents": {
                "harness_agent": {
                    "entrypoint": "app.py",
                    "model_server": {"type": "responses_api_models", "name": policy_server},
                    "judge_model_name": other_agent_judge,
                }
            }
        }
    if pinned:
        config["judge_model_name"] = judge
        config["bench"]["resources_servers"]["bench"]["user_simulation"] = {"model_name": simulator}
    return config


def _run(
    tmp_path: Path,
    name: str,
    policy: str = "policy-a",
    *,
    judge: str = "judge-j",
    simulator: str = "simulator-s",
    policy_server: str = "policy_model",
    records_name_the_policy_server: bool = True,
    pinned: bool = False,
    agent_judge: str | None = None,
    judge_agent: bool = False,
    agent: str = "bench_agent",
    other_agent_judge: str | None = None,
    judge_on_vllm: bool = False,
    repeats: int = 1,
) -> Path:
    """Write a run's rollouts, aggregate metrics and provenance as collection does, and return its rollouts path.

    With more than one of ``repeats``, the aggregate holds the repeat statistics a pooled side needs.
    """
    run_dir = tmp_path / name
    run_dir.mkdir()
    rollouts = run_dir / "rollouts.jsonl"
    config = OmegaConf.create(
        _config(
            policy,
            judge=judge,
            simulator=simulator,
            policy_server=policy_server,
            pinned=pinned,
            agent_judge=agent_judge,
            judge_agent=judge_agent,
            agent=agent,
            other_agent_judge=other_agent_judge,
            judge_on_vllm=judge_on_vllm,
        )
    )
    agents = [agent, *(["judge_agent"] if judge_agent else []), *(["other_agent"] if other_agent_judge else [])]
    # Collection writes the materialized inputs before it records provenance from them.
    materialized_path_for(rollouts).write_bytes(
        b"".join(orjson.dumps({"responses_create_params": {"input": f"task {n}"}}) + b"\n" for n in range(2))
    )
    write_run_provenance(rollouts, config)
    records = []
    for name in agents:
        for task_index in range(2):
            for repeat in range(repeats):
                record = {"_ng_task_index": task_index, "agent_ref": {"name": name}, "reward": 1.0}
                if repeats > 1:
                    record[ROLLOUT_INDEX_KEY_NAME] = repeat
                _record_policy_model_server(record, config, name)
                if not records_name_the_policy_server:
                    # A run collected before records named their policy server.
                    del record[NG_POLICY_MODEL_SERVER_KEY]
                records.append(record)
    rollouts.write_bytes(b"".join(orjson.dumps(record) + b"\n" for record in records))
    entries = [
        {
            "agent_ref": {"name": name},
            "agent_metrics": {"mean/reward": 1.0},
            "key_metrics": {"mean/reward": 1.0},
            "group_level_metrics": [],
            "repeat_level_metrics": [],
        }
        if repeats == 1
        else {
            "agent_ref": {"name": name},
            **compute_aggregate_metrics(
                [record for record in records if record["agent_ref"]["name"] == name]
            ).model_dump(mode="json"),
        }
        for name in agents
    ]
    aggregate_metrics_path_for(rollouts).write_bytes(orjson.dumps(entries))
    return rollouts


def _compare(baseline: Path | list[Path], candidate: Path | list[Path], **selection: object) -> ComparisonResult:
    """Compare the runs; a list on a side pools its runs."""
    sides = {
        "baseline_rollouts_jsonl_fpaths" if isinstance(baseline, list) else "baseline_rollouts_jsonl_fpath": (
            [str(path) for path in baseline] if isinstance(baseline, list) else str(baseline)
        ),
        "pooled_candidate_rollouts_jsonl_fpaths"
        if isinstance(candidate, list)
        else "candidate_rollouts_jsonl_fpaths": (
            [str(path) for path in candidate] if isinstance(candidate, list) else [str(candidate)]
        ),
    }
    return build_comparison_result(ComparisonConfig.model_validate(sides | selection), "gym eval compare")


def _differ(differences: str, *, baseline: str = "baseline", candidate: str = "candidate") -> str:
    """The note that the two sides configure ``differences`` besides the policy model."""
    return (
        "Configured model references besides the policy model, such as a judge or a user simulator, differ between "
        f"the baseline ({baseline}) and the candidate ({candidate}): {differences}. Could not verify which models "
        "were used; if they differ, a change in score may come from them rather than from the policy model."
    )


def _mixed(role: str, models: str, *, label: str = "pooled (2 sources)") -> str:
    """The note that the runs one side pools configure ``models`` besides the policy model."""
    return (
        "Configured model references besides the policy model, such as a judge or a user simulator, differ among the "
        f"runs the {role} ({label}) pools: {models}. Could not verify which models were used; if they differ, its "
        "score mixes them."
    )


def _model_notes(result: ComparisonResult) -> list[str]:
    """The result's notes; a difference of configured models is never a warning."""
    assert result.warnings == []
    return result.notes


def test_runs_that_used_the_same_models_compare_without_a_warning_or_a_note(tmp_path) -> None:
    result = _compare(_run(tmp_path, "baseline"), _run(tmp_path, "candidate"))

    assert result.warnings == []
    assert result.notes == []


def test_each_screened_checkpoint_is_checked_for_the_models_it_used(tmp_path) -> None:
    """Several candidates are screened as checkpoints; each one compared has its models checked."""
    baseline = _run(tmp_path, "baseline")
    same = _run(tmp_path, "same", "policy-b")
    judged = _run(tmp_path, "judged", "policy-c", judge="judge-k")
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=str(baseline),
        candidate_rollouts_jsonl_fpaths=[str(same), str(judged)],
        all_candidates=True,
    )
    assert config.candidate_groups is not None

    result = build_comparison_result(config, "gym eval compare")

    assert _model_notes(result) == [
        _differ("`judge_model`: `judge-j` in the baseline, `judge-k` in the candidate", candidate="judged")
    ]


@pytest.mark.parametrize("change", ["judge", "missing provenance"])
def test_a_model_note_numbers_a_screened_checkpoint_whose_label_another_shares(tmp_path, change) -> None:
    """`ckpt1/bench` and `ckpt2/bench` are both labelled `bench`; only the second is configured with another judge, or
    has no provenance file. The note names it by its number too, as the report's headings do."""
    for checkpoint in ("ckpt1", "ckpt2"):
        (tmp_path / checkpoint).mkdir()
    baseline = _run(tmp_path, "baseline")
    first = _run(tmp_path, "ckpt1/bench", "policy-b")
    second = _run(tmp_path, "ckpt2/bench", "policy-c", judge="judge-k")
    if change == "missing provenance":
        provenance_path_for(second).unlink()
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=str(baseline),
        candidate_rollouts_jsonl_fpaths=[str(first), str(second)],
        all_candidates=True,
    )

    result = build_comparison_result(config, "gym eval compare")

    (message,) = _model_notes(result)
    if change == "judge":
        assert message == _differ(
            "`judge_model`: `judge-j` in the baseline, `judge-k` in the candidate", candidate="bench, #2"
        )
    else:
        assert message == (
            "Could not check that the baseline (baseline) and the candidate (bench, #2) used the same models besides "
            "the policy model, such as a judge or a user simulator: the candidate has no provenance file "
            f"({provenance_path_for(second)})."
        )
    markdown, report = write_reports(result, tmp_path / "reports", "both")
    assert f"- {_markdown_text(message)}" in markdown.read_text()
    assert message in orjson.loads(report.read_bytes())["notes"]


def test_a_baseline_note_is_given_once_for_all_candidates(tmp_path) -> None:
    """A baseline pooled from runs graded by `judge-j` and `judge-k`, against three checkpoints graded by `judge-j`:
    the baseline mixes judges whichever checkpoint it is compared with, and each checkpoint lacks `judge-k`."""
    baseline = [_run(tmp_path, f"baseline_{judge}", judge=judge, repeats=2) for judge in ("judge-j", "judge-k")]
    candidates = []
    for number in range(1, 4):
        (tmp_path / f"ckpt{number}").mkdir()
        candidates.append(str(_run(tmp_path, f"ckpt{number}/bench", f"policy-{number}")))
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpaths=[str(path) for path in baseline],
        candidate_rollouts_jsonl_fpaths=candidates,
        all_candidates=True,
    )

    result = build_comparison_result(config, "gym eval compare")

    expected = [
        _mixed("baseline", "`judge_model`: `judge-j`, `judge-k`"),
        *(
            _differ(
                "`judge_model`: `judge-j`, `judge-k` in the baseline, `judge-j` in the candidate",
                baseline="pooled (2 sources)",
                candidate=f"bench, #{number}",
            )
            for number in range(1, 4)
        ),
    ]
    assert sorted(_model_notes(result)) == sorted(expected)
    markdown, report = write_reports(result, tmp_path / "reports", "both")
    assert sorted(orjson.loads(report.read_bytes())["notes"]) == sorted(expected)
    text = markdown.read_text()
    for note in expected:
        assert text.count(f"- {_markdown_text(note)}\n") == 1


@pytest.mark.parametrize(
    ("changed", "server", "expected"),
    [
        ({"judge": "judge-k"}, "judge_model", "`judge_model`: `judge-j` in the baseline, `judge-k` in the candidate"),
        (
            {"simulator": "simulator-t"},
            "user_simulator",
            "`user_simulator`: `simulator-s` in the baseline, `simulator-t` in the candidate",
        ),
    ],
)
def test_a_different_judge_or_user_simulator_is_reported(tmp_path, changed, server, expected) -> None:
    result = _compare(_run(tmp_path, "baseline"), _run(tmp_path, "candidate", **changed))

    (note,) = _model_notes(result)
    assert note == _differ(expected)
    # The report shows it with the run's other notes, not as a warning.
    markdown = render_markdown(result)
    assert f"## Notes\n\n- {_markdown_text(note)}" in markdown
    assert "## Warnings" not in markdown


@pytest.mark.parametrize("records_name_the_policy_server", [True, False])
def test_a_different_policy_is_what_the_comparison_varies(tmp_path, records_name_the_policy_server) -> None:
    """The policy server, `policy_model_name`, and the agent's and resources server's copies of the policy's name."""
    baseline = _run(tmp_path, "baseline", "policy-a", records_name_the_policy_server=records_name_the_policy_server)
    candidate = _run(tmp_path, "candidate", "policy-b", records_name_the_policy_server=records_name_the_policy_server)

    result = _compare(baseline, candidate)

    assert result.warnings == []
    assert result.notes == []


SMALL, LARGE = "qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct"


def _policies(shared_by: str) -> dict[str, str]:
    """Each side's policy model, the ``shared_by`` side's being SMALL, the model its judge and simulator use."""
    other = "candidate" if shared_by == "baseline" else "baseline"
    return {shared_by: SMALL, other: LARGE}


@pytest.mark.parametrize("shared_by", ["baseline", "candidate"])
def test_a_judge_set_to_one_sides_policy_model_is_not_taken_for_that_sides_policy(tmp_path, shared_by) -> None:
    """FinanceBench with `judge_model_name` set to one model on both sides and only the policy changed: the judge
    shares one side's policy model. Set on both sides, it is compared on both and matches, whichever side's policy it shares.
    So does a user simulator set outside model servers."""
    policies = _policies(shared_by)
    baseline, candidate = (
        _run(tmp_path, side, policies[side], judge=SMALL, simulator=SMALL, pinned=True)
        for side in ("baseline", "candidate")
    )

    result = _compare(baseline, candidate)

    assert result.warnings == []
    assert result.notes == []


@pytest.mark.parametrize("shared_by", ["baseline", "candidate"])
@pytest.mark.parametrize(
    ("changed", "settings"),
    [("judge", ["judge_model", "judge_model_name"]), ("simulator", ["bench", "user_simulator"])],
)
def test_a_judge_or_simulator_that_shares_one_sides_policy_model_still_reports_a_change(
    tmp_path, shared_by, changed, settings
) -> None:
    """A side whose judge or simulator shares its policy model, against one that uses another model, names both."""
    policies = _policies(shared_by)
    models = {side: SMALL if side == shared_by else "other-model" for side in ("baseline", "candidate")}
    baseline, candidate = (
        _run(tmp_path, side, policies[side], pinned=True, **{changed: models[side]})
        for side in ("baseline", "candidate")
    )

    differences = "; ".join(
        f"`{setting}`: `{models['baseline']}` in the baseline, `{models['candidate']}` in the candidate"
        for setting in settings
    )
    assert _model_notes(_compare(baseline, candidate)) == [_differ(differences)]


def test_a_default_judge_that_follows_the_policy_is_reported(tmp_path) -> None:
    """FinanceBench without `judge_model_name` grades with the policy model, so changing the policy changes the
    judge."""
    baseline = _run(tmp_path, "baseline", SMALL, judge=SMALL)
    candidate = _run(tmp_path, "candidate", LARGE, judge=LARGE)

    assert _model_notes(_compare(baseline, candidate)) == [
        _differ(f"`judge_model`: `{SMALL}` in the baseline, `{LARGE}` in the candidate")
    ]


@pytest.mark.parametrize("order", ["judge-j first", "judge-k first"])
def test_a_judge_the_agent_grades_with_is_compared(tmp_path, order) -> None:
    """VCQA grades with the agent's own `judge_model_name`; with the policy kept, a change of that judge is
    reported."""
    judges = ["judge-j", "judge-k"] if order == "judge-j first" else ["judge-k", "judge-j"]
    baseline, candidate = (
        _run(tmp_path, side, "policy-a", agent_judge=judge) for side, judge in zip(("baseline", "candidate"), judges)
    )

    assert _model_notes(_compare(baseline, candidate)) == [
        _differ(
            f"the compared agent's `judge_model_name`: `{judges[0]}` in the baseline, `{judges[1]}` in the candidate"
        )
    ]
    # The agent's other settings still name the model it drives: a changed policy alone is not reported.
    same_judge = _run(tmp_path, "same_judge", "policy-b", agent_judge=judges[0])
    assert _model_notes(_compare(baseline, same_judge)) == []


def test_another_agents_policy_server_is_compared_as_the_judge_it_is(tmp_path) -> None:
    """Another agent of the run drives the judge's model server; for the compared agent that server is still its
    judge."""
    baseline = _run(tmp_path, "baseline", judge="judge-j", judge_agent=True)
    candidate = _run(tmp_path, "candidate", judge="judge-k", judge_agent=True)

    assert _model_notes(_compare(baseline, candidate, agent_name="bench_agent")) == [
        _differ("`judge_model`: `judge-j` in the baseline, `judge-k` in the candidate")
    ]
    # For `judge_agent` that server is the policy, so the same runs compare it freely.
    assert _model_notes(_compare(baseline, candidate, agent_name="judge_agent")) == []


def test_the_policy_is_the_model_server_the_records_name(tmp_path) -> None:
    """An agent whose policy server has another name than `policy_model` still compares its policy freely."""
    baseline = _run(tmp_path, "baseline", "policy-a", policy_server="served_checkpoint")
    candidate = _run(tmp_path, "candidate", "policy-b", policy_server="served_checkpoint")

    assert _model_notes(_compare(baseline, candidate)) == []

    # Without the records naming it, `served_checkpoint` is a model like any other.
    for rollouts in (baseline, candidate):
        rows = [orjson.loads(line) for line in rollouts.read_bytes().splitlines()]
        rollouts.write_bytes(
            b"".join(
                orjson.dumps({k: v for k, v in row.items() if k != NG_POLICY_MODEL_SERVER_KEY}) + b"\n" for row in rows
            )
        )
    (note,) = _model_notes(_compare(baseline, candidate))
    assert "`served_checkpoint`: `policy-a` in the baseline, `policy-b` in the candidate" in note


def test_a_record_cut_off_mid_write_does_not_hide_the_policy_server(tmp_path) -> None:
    """A run stopped while writing its last record still names its policy server on the complete ones."""
    baseline = _run(tmp_path, "baseline", "policy-a", policy_server="served_checkpoint")
    candidate = _run(tmp_path, "candidate", "policy-b", policy_server="served_checkpoint")
    with candidate.open("ab") as lines:
        lines.write(orjson.dumps({NG_POLICY_MODEL_SERVER_KEY: "served_checkpoint", "reward": 0.0})[:-12])

    result = _compare(baseline, candidate)

    assert result.warnings == []
    assert result.notes == []


def test_a_run_kept_without_its_rollouts_still_has_its_models_checked(tmp_path) -> None:
    """With no records to name the policy server, the `policy_model` convention tells the policy model apart."""
    baseline = _run(tmp_path, "baseline", "policy-a")
    candidate = _run(tmp_path, "candidate", "policy-b", judge="judge-k")
    candidate.unlink()

    assert _model_notes(_compare(baseline, candidate)) == [
        _differ("`judge_model`: `judge-j` in the baseline, `judge-k` in the candidate")
    ]


@pytest.mark.parametrize(
    ("provenance", "reason"),
    [
        (None, "the candidate has no provenance file ({path})"),
        (
            RunProvenance(status="unavailable", error_type="ValueError"),
            "the candidate recorded no provenance ({path} has status `unavailable`)",
        ),
        (b"{not json", "the candidate has an unreadable provenance file ({path})"),
        (b"{}", "the candidate recorded the settings of no model server ({path})"),
        (
            # A collection that could not reach the head server for its model servers records only its own settings.
            RunProvenance(
                models={TOP_LEVEL_PATH: {"policy_model_name": "policy-a"}},
                served_models_unknown_reason="HeadServerUnreachableError",
            ),
            "the candidate recorded the settings of no model server ({path})",
        ),
    ],
    ids=["missing", "unavailable", "unreadable", "empty", "no-model-server"],
)
def test_a_run_whose_provenance_cannot_say_gets_a_note_not_a_warning(tmp_path, provenance, reason) -> None:
    baseline = _run(tmp_path, "baseline")
    candidate = _run(tmp_path, "candidate", judge="judge-k")
    path = provenance_path_for(candidate)
    if provenance is None:
        path.unlink()
    elif isinstance(provenance, RunProvenance):
        path.write_text(provenance.model_dump_json())
    else:
        path.write_bytes(provenance)

    result = _compare(baseline, candidate)

    assert result.warnings == []
    (note,) = result.notes
    assert note == (
        "Could not check that the baseline (baseline) and the candidate (candidate) used the same models besides the "
        f"policy model, such as a judge or a user simulator: {reason.format(path=path)}."
    )
    assert f"## Notes\n\n- {_markdown_text(note)}" in render_markdown(result)
    # The saved reports say the same.
    markdown, report = write_reports(result, tmp_path / "reports", "both")
    assert (
        "## Warnings" not in markdown.read_text() and f"## Notes\n\n- {_markdown_text(note)}" in markdown.read_text()
    )
    assert (orjson.loads(report.read_bytes())["warnings"], orjson.loads(report.read_bytes())["notes"]) == ([], [note])


def test_runs_whose_config_names_only_the_policy_compare_without_a_note(tmp_path) -> None:
    """A run whose only model server is its policy's is complete: it used no judge or user simulator."""
    baseline, candidate = _run(tmp_path, "baseline", "policy-a"), _run(tmp_path, "candidate", "policy-b")
    for rollouts, policy in ((baseline, "policy-a"), (candidate, "policy-b")):
        provenance_path_for(rollouts).write_text(
            RunProvenance(models={"policy_model.responses_api_models.vllm_model": {"model": policy}}).model_dump_json()
        )

    result = _compare(baseline, candidate)

    assert (result.warnings, result.notes) == ([], [])


@pytest.mark.parametrize("candidate_order", ["readable first", "unreadable first"])
@pytest.mark.parametrize("judge", ["judge-k", "judge-j"])
def test_a_model_a_readable_source_names_is_reported_beside_one_that_cannot_say(
    tmp_path, candidate_order, judge
) -> None:
    """A complete baseline against a pooled candidate with one source graded by ``judge`` and one without
    provenance."""
    baseline = [_run(tmp_path, f"baseline_{n}", repeats=2) for n in range(2)]
    readable = _run(tmp_path, "readable", judge=judge, repeats=2)
    unreadable = _run(tmp_path, "unreadable", judge="judge-k", repeats=2)
    provenance_path_for(unreadable).unlink()
    candidate = [readable, unreadable] if candidate_order == "readable first" else [unreadable, readable]

    result = _compare(baseline, candidate)

    *differences, note = _model_notes(result)
    assert f"the candidate has no provenance file ({provenance_path_for(unreadable)})" in note
    if judge == "judge-j":
        assert differences == []
    else:
        # The readable source shows the candidate configures a judge the baseline does not; the other may name any.
        pooled = "pooled (2 sources)"
        assert differences == [
            _differ(
                "`judge_model`: `judge-j` in the baseline, `judge-k` in the candidate",
                baseline=pooled,
                candidate=pooled,
            )
        ]


def test_a_pooled_side_that_mixes_judges_is_reported_even_when_both_sides_name_the_same_ones(tmp_path) -> None:
    """Each side pools a run graded by `judge-j` and one by `judge-k`: both name both judges, and both mix them."""
    baseline = [_run(tmp_path, f"baseline_{judge}", judge=judge, repeats=2) for judge in ("judge-j", "judge-k")]
    candidate = [_run(tmp_path, f"candidate_{judge}", judge=judge, repeats=2) for judge in ("judge-k", "judge-j")]

    result = _compare(baseline, candidate)

    assert _model_notes(result) == [
        _mixed(role, "`judge_model`: `judge-j`, `judge-k`") for role in ("baseline", "candidate")
    ]
    # Pooled runs that all used one judge do not mix them.
    same = [_run(tmp_path, f"same_{n}", repeats=2) for n in range(2)]
    assert _model_notes(_compare(same, [_run(tmp_path, f"other_{n}", repeats=2) for n in range(2)])) == []


@pytest.mark.parametrize("candidate_judges", [("judge-k", "judge-j"), ("judge-j", "judge-j")])
def test_a_pooled_side_that_mixes_judges_across_adapters_is_reported(tmp_path, candidate_judges) -> None:
    """Each side pools a run whose judge server serves its model through `openai_model` and one through `vllm_model`.
    Each adapter's setting names one model, but the baseline's runs name `judge-j` and `judge-k` for one server. The
    candidate's runs mix them too, unless both adapters serve `judge-j`."""
    baseline = [
        _run(tmp_path, f"baseline_{n}", judge=judge, judge_on_vllm=n == 1, repeats=2)
        for n, judge in enumerate(("judge-j", "judge-k"))
    ]
    candidate = [
        _run(tmp_path, f"candidate_{n}", judge=judge, judge_on_vllm=n == 0, repeats=2)
        for n, judge in enumerate(candidate_judges)
    ]

    notes = _model_notes(_compare(baseline, candidate))

    mixed = [_mixed("baseline", "`judge_model`: `judge-j`, `judge-k`")]
    if candidate_judges == ("judge-k", "judge-j"):
        assert notes == [*mixed, _mixed("candidate", "`judge_model`: `judge-j`, `judge-k`")]
    else:
        pooled = "pooled (2 sources)"
        differences = "`judge_model`: `judge-j`, `judge-k` in the baseline, `judge-j` in the candidate"
        assert notes == [_differ(differences, baseline=pooled, candidate=pooled), *mixed]


def test_another_agents_judge_is_not_the_compared_agents(tmp_path) -> None:
    """The run's other agent grades with another judge in the candidate; the compared agent's judge is unchanged."""
    baseline = _run(tmp_path, "baseline", agent_judge="judge-j", other_agent_judge="judge-j")
    candidate = _run(tmp_path, "candidate", agent_judge="judge-k", other_agent_judge="judge-j")

    assert _model_notes(_compare(baseline, candidate, agent_name="other_agent")) == []


def test_the_compared_agents_judge_is_compared_across_agents_of_one_run(tmp_path) -> None:
    """Two agents of one run drive one policy and grade with different judges: comparing one with the other names
    both."""
    run = _run(tmp_path, "run", agent_judge="judge-j", other_agent_judge="judge-k")

    result = _compare(run, run, baseline_agent_name="bench_agent", candidate_agent_names=["other_agent"])

    assert _model_notes(result) == [
        _differ(
            "the compared agent's `judge_model_name`: `judge-j` in the baseline, `judge-k` in the candidate",
            baseline="run",
            candidate="run",
        )
    ]


def test_the_compared_agents_judge_is_compared_whatever_the_agent_is_called(tmp_path) -> None:
    """The compared agent is called otherwise in the candidate and grades with the same judge."""
    baseline = _run(tmp_path, "baseline", agent_judge="judge-j")
    candidate = _run(tmp_path, "candidate", agent="renamed_agent", agent_judge="judge-j")

    result = _compare(baseline, candidate, baseline_agent_name="bench_agent", candidate_agent_names=["renamed_agent"])

    assert _model_notes(result) == []


@pytest.mark.parametrize("stale_alias_provenance", [False, True])
def test_a_rollouts_alias_reads_the_provenance_of_the_run_it_points_to(tmp_path, stale_alias_provenance) -> None:
    baseline = _run(tmp_path, "baseline")
    candidate = _run(tmp_path, "candidate", judge="judge-k")
    alias = tmp_path / "latest.jsonl"
    alias.symlink_to(candidate)
    if stale_alias_provenance:
        # A provenance file beside the alias is not the run's.
        provenance_path_for(alias).write_bytes(provenance_path_for(baseline).read_bytes())

    result = _compare(baseline, alias)

    assert _model_notes(result) == [
        # An alias is labelled by the folder that holds it.
        _differ("`judge_model`: `judge-j` in the baseline, `judge-k` in the candidate", candidate=tmp_path.name)
    ]


@pytest.mark.parametrize(
    "missing",
    [(), ("baseline",), ("candidate",), ("baseline", "candidate")],
    ids=["none", "baseline", "candidate", "both"],
)
def test_each_rollouts_file_is_decoded_once_for_every_compared_agent(tmp_path, monkeypatch, missing) -> None:
    """Comparing both agents of two runs reads each record of each run once, not once per agent, and leaves the
    records of a run without a provenance file unread: the check cannot use them."""
    runs = {side: _run(tmp_path, side, judge_agent=True) for side in ("baseline", "candidate")}
    for side in missing:
        provenance_path_for(runs[side]).unlink()
    decoded = []
    loads = rollout_rows.orjson.loads
    monkeypatch.setattr(rollout_rows.orjson, "loads", lambda data: (decoded.append(data), loads(data))[1])

    result = _compare(runs["baseline"], runs["candidate"])

    records = [
        line
        for side, rollouts in runs.items()
        if side not in missing
        for line in rollouts.read_bytes().splitlines(keepends=True)
    ]
    assert sorted(line for line in decoded if b'"_ng_task_index"' in line) == sorted(records)
    if not missing:
        assert result.notes == []
        return
    # The reports still say which runs have no provenance file.
    (note,) = result.notes
    for side in missing:
        assert f"the {side} has no provenance file ({provenance_path_for(runs[side])})" in note
    markdown, report = write_reports(result, tmp_path / "reports", "both")
    assert f"## Notes\n\n- {_markdown_text(note)}" in markdown.read_text()
    assert orjson.loads(report.read_bytes())["notes"] == [note]


@pytest.mark.parametrize("baseline_server", ["env_a", "env_b"])
def test_aggregates_of_one_rollouts_file_each_group_its_records_by_their_own_entries(
    tmp_path, baseline_server
) -> None:
    """One agent, which grades its answers with `judge-j`, is fronted by two environment servers, `env_a` and `env_b`,
    whose records share one rollouts file and whose results are aggregated into a file each. Comparing one aggregate
    with the other finds each entry's records, and so the same judge, on both sides."""
    rollouts = _run(tmp_path, "run", agent_judge="judge-j")
    servers = ("env_a", "env_b")
    rows = [orjson.loads(line) for line in rollouts.read_bytes().splitlines()]
    rollouts.write_bytes(
        b"".join(
            orjson.dumps({**row, ENVIRONMENT_SERVER_STAMP_KEY_NAME: server}) + b"\n"
            for server in servers
            for row in rows
        )
    )
    (entry,) = orjson.loads(aggregate_metrics_path_for(rollouts).read_bytes())
    aggregates = {server: rollouts.with_name(f"{server}_aggregate_metrics.json") for server in servers}
    for server, path in aggregates.items():
        path.write_bytes(
            orjson.dumps([{**entry, "agent_ref": {"name": server}, ENVIRONMENT_SERVER_STAMP_KEY_NAME: server}])
        )
    (candidate_server,) = set(servers) - {baseline_server}
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=str(rollouts),
        baseline_aggregate_metrics_fpath=str(aggregates[baseline_server]),
        baseline_agent_name=baseline_server,
        candidate_rollouts_jsonl_fpaths=[str(rollouts)],
        candidate_aggregate_metrics_fpaths=[str(aggregates[candidate_server])],
        candidate_agent_names=[candidate_server],
    )

    result = build_comparison_result(config, "gym eval compare")

    assert (result.warnings, result.notes) == ([], [])


def test_a_model_note_for_some_of_the_compared_agents_names_them(tmp_path) -> None:
    """`judge_agent` drives the judge's model server as its policy, so a change of judge concerns `bench_agent`
    only."""
    baseline = _run(tmp_path, "baseline", judge="judge-j", judge_agent=True)
    candidate = _run(tmp_path, "candidate", judge="judge-k", judge_agent=True)

    result = _compare(baseline, candidate)

    (note,) = _model_notes(result)
    assert (
        note == f"For `bench_agent`: {_differ('`judge_model`: `judge-j` in the baseline, `judge-k` in the candidate')}"
    )
    markdown, report = write_reports(result, tmp_path / "reports", "both")
    assert f"- {_markdown_text(note)}" in markdown.read_text()
    assert orjson.loads(report.read_bytes())["notes"] == [note]


@pytest.mark.parametrize("order", ["A first", "B first"])
def test_a_judge_that_follows_the_policy_model_is_reported_when_the_policy_changes(tmp_path, order) -> None:
    """SWE Atlas QA passes a top-level `judge_model_name` to its evaluator, with no judge model server: with policy and
    judge A in one run and both B in the other, the judge changed with the policy, and the note says so."""
    models = ["model-a", "model-b"] if order == "A first" else ["model-b", "model-a"]
    runs = []
    for side, model in zip(("baseline", "candidate"), models, strict=True):
        rollouts = _run(tmp_path, side, model)
        provenance_path_for(rollouts).write_text(
            RunProvenance(
                models={
                    TOP_LEVEL_PATH: {"policy_model_name": model, "judge_model_name": model},
                    "policy_model.responses_api_models.vllm_model": {"model": model},
                }
            ).model_dump_json()
        )
        runs.append(rollouts)

    assert _model_notes(_compare(*runs)) == [
        _differ(
            f"`judge_model_name`: `{models[0]}` in the baseline, `{models[1]}` in the candidate "
            "(the judge follows the policy model)"
        )
    ]


def test_an_agents_default_judge_that_follows_the_policy_model_is_reported_when_the_policy_changes(tmp_path) -> None:
    """VCQA's agent grades with `judge_model_name: ${policy_model_name}` by default: changing only the policy model
    changes its judge too."""
    baseline = _run(tmp_path, "baseline", "policy-a", agent_judge="policy-a")
    candidate = _run(tmp_path, "candidate", "policy-b", agent_judge="policy-b")

    assert _model_notes(_compare(baseline, candidate)) == [
        _differ(
            "the compared agent's `judge_model_name`: `policy-a` in the baseline, `policy-b` in the candidate "
            "(the judge follows the policy model)"
        )
    ]
