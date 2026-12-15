# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`gym eval compare` warns when a task it pairs by task index is not one task in the two runs.

Each run here is collated from its own dataset file, its results are stamped by rollout collection, and its aggregate
entry records their tasks as aggregation does, so the task IDs and digests the comparison reads are the ones a real
run records.
"""

from pathlib import Path

import orjson
from omegaconf import OmegaConf

from nemo_gym.config.global_config import (
    ENVIRONMENT_SERVER_STAMP_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    TASK_DIGEST_KEY_NAME,
    TASK_DIGESTS_KEY_NAME,
    TASK_ID_STAMP_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    GlobalConfigDictParser,
)
from nemo_gym.data.dataset_preparation import TrainDataProcessor
from nemo_gym.eval.comparison.loading import load_agg_metrics_file
from nemo_gym.eval.comparison.report import render_markdown
from nemo_gym.eval.comparison.runner import build_comparison_result
from nemo_gym.eval.comparison.schema import ComparisonConfig
from nemo_gym.eval.comparison.task_digests import (
    TaskPairCheck,
    check_task_pairs,
    read_task_digests,
    task_pair_messages,
)
from nemo_gym.metrics.reward_profile import compute_aggregate_metrics
from nemo_gym.rollouts.rollout_collection import (
    RolloutCollectionConfig,
    RolloutCollectionHelper,
    _CompletedRollout,
    _stamp_collector_fields,
)
from nemo_gym.rollouts.rollout_records import task_digest_entries
from nemo_gym.utils.path_utils import aggregate_metrics_path_for


QUESTIONS = [{"question": f"What is {n}+{n}?", "expected_answer": str(2 * n)} for n in range(3)]


def _run(
    tmp_path: Path,
    name: str,
    rows: list[dict],
    *,
    template: str = "Q: {question}",
    taskset: str = "math",
    digests: bool = True,
) -> str:
    """Collate ``rows`` as a benchmark of ``taskset``, record a result for each, and write the run's files."""
    run_dir = tmp_path / name
    run_dir.mkdir()
    source = run_dir / "source.jsonl"
    source.write_text("".join(orjson.dumps(row).decode() + "\n" for row in rows))
    prompt = run_dir / "prompt.yaml"
    prompt.write_text(f"user: '{template}'\n")
    dataset = {
        "name": "math",
        "type": "benchmark",
        "jsonl_fpath": str(source),
        "prepare_script": "prepare.py",
        "prompt_config": str(prompt),
        "taskset": taskset,
    }
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(
            {
                "resources": {
                    "resources_servers": {"math": {"entrypoint": "app.py", "domain": "math", "datasets": [dataset]}}
                }
            }
        )
    )
    (collated,) = TrainDataProcessor()._collate_samples_single_type(
        "benchmark", configs, task_data_validation="off", output_dir=run_dir / "prepared"
    )
    loaded = RolloutCollectionHelper()._preprocess_rows_from_config(
        RolloutCollectionConfig(input_jsonl_fpath=str(collated), output_jsonl_fpath="unused")
    )
    records = []
    for row in loaded:
        record = {"reward": 1.0}
        _stamp_collector_fields(_CompletedRollout(row=row, result=record, rollout_latency_ms=None), record)
        records.append(record)
    # A run aggregated before aggregates recorded the tasks has an entry without them.
    return _write_run(run_dir, records, [_entry("agent", records if digests else [])])


def _entry(agent: str, records: list[dict], **fields: object) -> dict:
    """An aggregate entry of ``agent`` that records the tasks of ``records`` as aggregation does."""
    tasks = task_digest_entries(records)
    return {
        "agent_ref": {"name": agent},
        "agent_metrics": {"mean/reward": 1.0},
        "key_metrics": {"mean/reward": 1.0},
        "group_level_metrics": [],
        "repeat_level_metrics": [],
        **({TASK_DIGESTS_KEY_NAME: tasks} if tasks else {}),
        **fields,
    }


def _write_run(run_dir: Path, records: list[dict], entries: list[dict]) -> str:
    rollouts = run_dir / "rollouts.jsonl"
    rollouts.write_bytes(b"".join(orjson.dumps(record) + b"\n" for record in records))
    aggregate_metrics_path_for(rollouts).write_bytes(orjson.dumps(entries))
    return str(rollouts)


def _agents_run(tmp_path: Path, name: str, runs_by_agent: dict[str, str]) -> str:
    """One run whose agents each recorded the results of one of ``runs_by_agent``, behind its own Environment Server."""
    run_dir = tmp_path / name
    run_dir.mkdir()
    records_by_agent = {
        agent: [
            orjson.loads(line)
            | {"agent_ref": {"name": agent}, ENVIRONMENT_SERVER_STAMP_KEY_NAME: f"{agent}_environment"}
            for line in Path(rollouts).read_bytes().splitlines()
        ]
        for agent, rollouts in runs_by_agent.items()
    }
    entries = [
        _entry(agent, records, **{ENVIRONMENT_SERVER_STAMP_KEY_NAME: f"{agent}_environment"})
        for agent, records in records_by_agent.items()
    ]
    return _write_run(run_dir, [record for records in records_by_agent.values() for record in records], entries)


def _poolable(rollouts: str) -> str:
    """Record each of the run's results as two repeats of agent `agent` and aggregate them, so the run can be pooled."""
    records = [
        orjson.loads(line) | {"agent_ref": {"name": "agent"}, ROLLOUT_INDEX_KEY_NAME: repeat}
        for line in Path(rollouts).read_bytes().splitlines()
        for repeat in range(2)
    ]
    entry = {
        "agent_ref": {"name": "agent"},
        **compute_aggregate_metrics(records).model_dump(mode="json"),
        TASK_DIGESTS_KEY_NAME: task_digest_entries(records),
    }
    return _write_run(Path(rollouts).parent, records, [entry])


def _compare(baseline: str | list[str], candidate: str | list[str], **agents: object) -> tuple[list[str], list[str]]:
    """The digest warnings and notes of comparing the runs; a list on a side pools its runs."""
    sides = {
        "baseline_rollouts_jsonl_fpaths" if isinstance(baseline, list) else "baseline_rollouts_jsonl_fpath": baseline,
        "pooled_candidate_rollouts_jsonl_fpaths"
        if isinstance(candidate, list)
        else "candidate_rollouts_jsonl_fpaths": (candidate if isinstance(candidate, list) else [candidate]),
    }
    result = build_comparison_result(ComparisonConfig.model_validate(sides | agents), "gym eval compare")
    return (
        [warning for warning in result.warnings if TASK_DIGEST_KEY_NAME in warning],
        [note for note in result.notes if TASK_DIGEST_KEY_NAME in note],
    )


def _digest_warnings(baseline: str | list[str], candidate: str | list[str], **agents: object) -> list[str]:
    """The digest warnings of comparing the runs; a list on a side pools its runs."""
    return _compare(baseline, candidate, **agents)[0]


def _prompts(rollouts: str) -> list[object]:
    collated = Path(rollouts).parent / "prepared" / "source_prepare.jsonl"
    return [orjson.loads(line)["responses_create_params"]["input"] for line in collated.read_bytes().splitlines()]


def test_one_task_under_another_prompt_template_is_the_same_task(tmp_path) -> None:
    baseline = _run(tmp_path, "baseline", QUESTIONS, template="Q: {question}")
    candidate = _run(tmp_path, "candidate", QUESTIONS, template="Answer briefly. {question}")

    assert _prompts(baseline) != _prompts(candidate)
    assert _digest_warnings(baseline, candidate) == []


def test_a_reordered_file_without_task_ids_is_reported(tmp_path) -> None:
    """Rows without an ID of their own are numbered by their line, so after reordering an ID names another task."""
    baseline = _run(tmp_path, "baseline", QUESTIONS)
    candidate = _run(tmp_path, "candidate", [QUESTIONS[1], QUESTIONS[0], QUESTIONS[2]])

    [warning] = _digest_warnings(baseline, candidate)
    assert warning.startswith("2 task ID(s) name more than one task content")
    assert "(baseline) and the candidate (candidate)" in warning
    assert "'0' of 'math', '1' of 'math'." in warning


def test_a_fixed_answer_is_reported(tmp_path) -> None:
    """The digest covers the answer key: a task whose answer was fixed keeps its ID and changes its content."""
    rows = [question | {"task_id": f"q{n}"} for n, question in enumerate(QUESTIONS)]
    baseline = _run(tmp_path, "baseline", rows)
    candidate = _run(tmp_path, "candidate", [rows[0], rows[1] | {"expected_answer": "3"}, rows[2]])

    assert _prompts(baseline) == _prompts(candidate)
    [warning] = _digest_warnings(baseline, candidate)
    assert warning.startswith("1 task ID(s) name more than one task content") and "'q1' of 'math'." in warning


def test_a_run_without_digests_is_not_checked(tmp_path) -> None:
    """A run aggregated before aggregates recorded the tasks gives no warning, even against a changed dataset."""
    baseline = _run(tmp_path, "baseline", QUESTIONS, digests=False)
    candidate = _run(tmp_path, "candidate", [QUESTIONS[1], QUESTIONS[0], QUESTIONS[2]])

    assert _digest_warnings(baseline, candidate) == []
    assert _digest_warnings(candidate, baseline) == []


def test_reordered_tasks_with_their_own_ids_are_reported(tmp_path) -> None:
    """The comparison pairs tasks by task index, so reordered tasks pair different tasks, however each one's ID and
    digest stayed."""
    rows = [question | {"task_id": f"q{n}"} for n, question in enumerate(QUESTIONS)]
    baseline = _run(tmp_path, "baseline", rows)
    candidate = _run(tmp_path, "candidate", [rows[1], rows[0], rows[2]])

    [warning] = _digest_warnings(baseline, candidate)
    assert warning.startswith("2 task index(es) pair tasks whose task IDs and contents (`_ng_digest`) both differ")
    assert "index 0 ('q0' of 'math' vs 'q1' of 'math'), index 1 ('q1' of 'math' vs 'q0' of 'math')." in warning


def test_renamed_tasks_are_noted_and_not_warned_about(tmp_path) -> None:
    """Tasks under another ID with the same content still compare one task: one note counts them."""
    baseline = _run(tmp_path, "baseline", QUESTIONS, taskset="math")
    candidate = _run(tmp_path, "candidate", QUESTIONS, taskset="arithmetic")

    warnings, [note] = _compare(baseline, candidate)
    assert warnings == []
    assert note.startswith("3 task index(es) carry different task IDs across the baseline (baseline) and the")
    assert note.endswith(
        ": index 0 ('0' of 'math' vs '0' of 'arithmetic'), index 1 ('1' of 'math' vs '1' of 'arithmetic'), "
        "index 2 ('2' of 'math' vs '2' of 'arithmetic')."
    )
    config = {"baseline_rollouts_jsonl_fpath": baseline, "candidate_rollouts_jsonl_fpaths": [candidate]}
    report = render_markdown(build_comparison_result(ComparisonConfig.model_validate(config), "gym eval compare"))
    assert f"## Notes\n\n- {note}\n" in report and "## Warnings" not in report


def test_renamed_tasks_whose_content_also_changed_are_reported(tmp_path) -> None:
    """A task under another ID whose digest changed too cannot be told from another task, so it is warned about.

    Harbor results name each task's folder digest, which a change of how tasks are named leaves as it is.
    """

    def entry(task_id: str, digest: str) -> dict:
        record = {
            TASK_INDEX_KEY_NAME: 0,
            TASK_ID_STAMP_KEY_NAME: {"taskset": "terminal-bench", "task_id": task_id},
            TASK_DIGEST_KEY_NAME: digest,
        }
        return _entry("agent", [record])

    runs = {}
    for name, task_id, digest in (
        ("before", "fix-git", "a" * 64),
        ("renamed", "terminal-bench/fix-git", "a" * 64),
        ("renamed_and_changed", "terminal-bench/fix-git", "b" * 64),
    ):
        (tmp_path / name).mkdir()
        runs[name] = _write_run(tmp_path / name, [], [entry(task_id, digest)])

    warnings, [note] = _compare(runs["before"], runs["renamed"])
    assert warnings == [] and note.startswith("1 task index(es) carry different task IDs")
    [warning], notes = _compare(runs["before"], runs["renamed_and_changed"])
    assert notes == []
    assert "index 0 ('fix-git' of 'terminal-bench' vs 'terminal-bench/fix-git' of 'terminal-bench')" in warning


def test_tasks_the_comparison_does_not_pair_are_not_checked(tmp_path) -> None:
    """A task only one side ran has nothing to pair with."""
    rows = [question | {"task_id": f"q{n}"} for n, question in enumerate(QUESTIONS)]
    baseline = _run(tmp_path, "baseline", rows[:2])
    candidate = _run(tmp_path, "candidate", rows[:2] + [rows[2] | {"expected_answer": "5"}])

    assert _compare(baseline, candidate) == ([], [])


def test_the_check_reads_the_aggregate_not_the_rollouts(tmp_path) -> None:
    """The tasks are those of the results the metrics were computed from: a rollouts file that differs from them, as
    a kept destination file can, or one that is gone, changes nothing."""
    rows = [question | {"task_id": f"q{n}"} for n, question in enumerate(QUESTIONS)]
    baseline = _run(tmp_path, "baseline", rows)
    fixed = _run(tmp_path, "fixed", [rows[0], rows[1] | {"expected_answer": "3"}, rows[2]])
    stale = _run(tmp_path, "stale", rows)
    # The candidate's aggregate is the fixed run's, beside the rollouts file of the unfixed one.
    aggregate_metrics_path_for(Path(stale)).write_bytes(aggregate_metrics_path_for(Path(fixed)).read_bytes())

    [warning] = _digest_warnings(baseline, stale)
    assert "'q1' of 'math'." in warning
    aggregate_metrics_path_for(Path(fixed)).write_bytes(aggregate_metrics_path_for(Path(baseline)).read_bytes())
    assert _digest_warnings(baseline, fixed) == []
    Path(stale).unlink()
    assert len(_digest_warnings(baseline, stale)) == 1


def test_records_that_name_no_task_and_its_digest_are_skipped(tmp_path) -> None:
    """Only a well-formed record of a task index, task ID and digest counts; the rest of the entry is still read."""
    rollouts = _run(tmp_path, "run", QUESTIONS)
    metrics = aggregate_metrics_path_for(Path(rollouts))
    [entry] = orjson.loads(metrics.read_bytes())
    digests = read_task_digests([load_agg_metrics_file(rollouts, role="baseline")], ["agent"])
    assert {index: {task_id for _, task_id, _ in versions} for index, versions in digests.items()} == {
        0: {"0"},
        1: {"1"},
        2: {"2"},
    }

    entry[TASK_DIGESTS_KEY_NAME] += [
        {TASK_INDEX_KEY_NAME: 3, TASK_DIGEST_KEY_NAME: "f" * 64},
        {
            TASK_INDEX_KEY_NAME: "4",
            TASK_ID_STAMP_KEY_NAME: {"taskset": "math", "task_id": "4"},
            TASK_DIGEST_KEY_NAME: "f",
        },
        {TASK_INDEX_KEY_NAME: 5, TASK_ID_STAMP_KEY_NAME: {"taskset": "math"}, TASK_DIGEST_KEY_NAME: "f" * 64},
        [TASK_DIGEST_KEY_NAME],
    ]
    metrics.write_bytes(orjson.dumps([entry]))
    assert read_task_digests([load_agg_metrics_file(rollouts, role="baseline")], ["agent"]) == digests
    metrics.write_bytes(orjson.dumps([entry | {TASK_DIGESTS_KEY_NAME: {"not": "a list"}}]))
    assert read_task_digests([load_agg_metrics_file(rollouts, role="baseline")], ["agent"]) == {}


def test_agents_of_one_run_are_compared_by_their_own_records(tmp_path) -> None:
    """Two agents of one run that ran different versions of a task are reported, in either order."""
    rows = [question | {"task_id": f"q{n}"} for n, question in enumerate(QUESTIONS)]
    first = _run(tmp_path, "first", rows)
    fixed = _run(tmp_path, "fixed", [rows[0], rows[1] | {"expected_answer": "3"}, rows[2]])
    both = _agents_run(tmp_path, "both", {"a": first, "b": fixed})

    for baseline_agent, candidate_agent in (("a", "b"), ("b", "a")):
        [warning] = _digest_warnings(
            both, both, baseline_agent_name=baseline_agent, candidate_agent_names=[candidate_agent]
        )
        assert warning.startswith("1 task ID(s) name more than one task content") and "'q1' of 'math'." in warning
    assert _digest_warnings(both, both, baseline_agent_name="a", candidate_agent_names=["a"]) == []


def test_an_agent_that_is_not_compared_is_not_checked(tmp_path) -> None:
    """Another agent of the baseline run that ran another version of a task does not make the compared agent warn."""
    rows = [question | {"task_id": f"q{n}"} for n, question in enumerate(QUESTIONS)]
    first = _run(tmp_path, "first", rows)
    fixed = _run(tmp_path, "fixed", [rows[0], rows[1] | {"expected_answer": "3"}, rows[2]])
    baseline = _agents_run(tmp_path, "baseline", {"a": first, "c": fixed})
    candidate = _agents_run(tmp_path, "candidate", {"a": first})

    assert _digest_warnings(baseline, candidate, agent_name="a") == []


def test_pooled_runs_of_two_dataset_versions_are_reported(tmp_path) -> None:
    """Both sides pool runs of the same two versions of a task; their results mix the versions, so they warn."""
    rows = [question | {"task_id": f"q{n}"} for n, question in enumerate(QUESTIONS)]
    versions = [("first", rows), ("fixed", [rows[0], rows[1] | {"expected_answer": "3"}, rows[2]])]
    baseline = [_poolable(_run(tmp_path, f"baseline_{name}", version)) for name, version in versions]
    candidate = [_poolable(_run(tmp_path, f"candidate_{name}", version)) for name, version in versions]

    [warning] = _digest_warnings(baseline, candidate)
    assert warning.startswith("1 task ID(s) name more than one task content") and "'q1' of 'math'." in warning
    assert "pools runs of different dataset versions" in warning
    again = [_poolable(_run(tmp_path, f"{side}_first_again", rows)) for side in ("baseline", "candidate")]
    assert _digest_warnings([baseline[0], again[0]], [candidate[0], again[1]]) == []


def test_a_task_one_side_records_under_two_digests_is_changed() -> None:
    """Equal sets of versions still mix two versions of the task, so the task counts; tasks of indexes the other side
    does not record are not paired."""
    both = {0: {("math", "0", "a"), ("math", "0", "b")}}

    assert check_task_pairs(both, both) == TaskPairCheck(changed={("math", "0")})
    assert check_task_pairs({0: {("math", "0", "a")}}, {0: {("math", "0", "a")}}) == TaskPairCheck()
    assert check_task_pairs(both, {1: {("math", "0", "a")}}) == TaskPairCheck()


def test_the_messages_name_a_few_tasks_and_count_the_rest() -> None:
    baseline = {n: {("math", str(n), "a")} for n in range(5)} | {5: {("math", "5", "a")}}
    candidate = {n: {("math", str(n), "b")} for n in range(5)} | {5: {("math", "6", "b")}, 6: {("math", "6", "c")}}

    [changed, mismatched], note = task_pair_messages(
        check_task_pairs(baseline, candidate), baseline_label="b", candidate_label="c"
    )

    assert note is None
    assert changed.startswith("5 task ID(s)")
    assert "'0' of 'math', '1' of 'math', '2' of 'math' and 2 more." in changed
    assert mismatched.startswith("1 task index(es)") and "index 5 ('5' of 'math' vs '6' of 'math')." in mismatched
