# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`gym eval compare` pairs tasks by task ID when both runs record them, and warns when a task it pairs is not one
task in the two runs.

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
from nemo_gym.eval.comparison.loading import build_loaded_run, load_agg_metrics_file
from nemo_gym.eval.comparison.pooling import pool_loaded_runs
from nemo_gym.eval.comparison.report import render_markdown, summary_lines
from nemo_gym.eval.comparison.runner import build_comparison_result
from nemo_gym.eval.comparison.schema import ComparisonConfig, ComparisonResult, FlipSummary
from nemo_gym.eval.comparison.task_digests import TaskPairCheck, check_task_pairs, task_pair_messages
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
    """One run whose agents each recorded the results of one of ``runs_by_agent``, each behind its own Environment
    Server."""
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


def _poolable(rollouts: str, rewards: list[float] | None = None, *, digests: bool = True) -> str:
    """Record each of the run's results as two repeats of agent `agent`, rewarded ``rewards`` in the run's order, and
    aggregate them, so the run has per-task results and can be pooled."""
    results = [orjson.loads(line) for line in Path(rollouts).read_bytes().splitlines()]
    records = [
        result
        | {"agent_ref": {"name": "agent"}, ROLLOUT_INDEX_KEY_NAME: repeat}
        | ({"reward": rewards[position]} if rewards is not None else {})
        for position, result in enumerate(results)
        for repeat in range(2)
    ]
    entry = {
        "agent_ref": {"name": "agent"},
        **compute_aggregate_metrics(records).model_dump(mode="json"),
        **({TASK_DIGESTS_KEY_NAME: task_digest_entries(records)} if digests else {}),
    }
    return _write_run(Path(rollouts).parent, records, [entry])


def _result(baseline: str | list[str], candidate: str | list[str]) -> ComparisonResult:
    """The comparison of the runs; a list on a side pools its runs."""
    sides = {
        "baseline_rollouts_jsonl_fpaths" if isinstance(baseline, list) else "baseline_rollouts_jsonl_fpath": baseline,
        "pooled_candidate_rollouts_jsonl_fpaths"
        if isinstance(candidate, list)
        else "candidate_rollouts_jsonl_fpaths": (candidate if isinstance(candidate, list) else [candidate]),
    }
    return build_comparison_result(ComparisonConfig.model_validate(sides), "gym eval compare")


def _flips(baseline: str | list[str], candidate: str | list[str]) -> FlipSummary:
    [comparison] = _result(baseline, candidate).comparisons
    [flips] = comparison.flips
    return flips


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


def test_each_screened_checkpoint_is_checked_against_the_baseline(tmp_path) -> None:
    """Several candidates are screened as checkpoints; each one compared has its tasks checked."""
    rows = [question | {"task_id": f"q{n}"} for n, question in enumerate(QUESTIONS)]
    baseline = _run(tmp_path, "baseline", rows)
    same = _run(tmp_path, "same", rows)
    fixed = _run(tmp_path, "fixed", [rows[0], rows[1] | {"expected_answer": "3"}, rows[2]])
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=baseline, candidate_rollouts_jsonl_fpaths=[same, fixed], all_candidates=True
    )
    assert config.candidate_groups is not None

    result = build_comparison_result(config, "gym eval compare")

    [warning] = [warning for warning in result.warnings if TASK_DIGEST_KEY_NAME in warning]
    assert warning.startswith("1 task ID(s) name more than one task content")
    assert "the baseline (baseline) and the candidate (fixed)" in warning and "'q1' of 'math'." in warning


def test_a_run_without_digests_is_not_checked(tmp_path) -> None:
    """A run aggregated before aggregates recorded the tasks gives no warning, even against a changed dataset."""
    baseline = _run(tmp_path, "baseline", QUESTIONS, digests=False)
    candidate = _run(tmp_path, "candidate", [QUESTIONS[1], QUESTIONS[0], QUESTIONS[2]])

    assert _digest_warnings(baseline, candidate) == []
    assert _digest_warnings(candidate, baseline) == []


def test_reordered_tasks_with_their_own_ids_are_matched_by_task_id(tmp_path) -> None:
    """A passes and B fails in both runs, which order them differently: matched by task ID, the two tasks are unchanged
    and nothing flips, and nothing is warned about."""
    rows = [question | {"task_id": name} for name, question in zip("AB", QUESTIONS, strict=False)]
    baseline = _poolable(_run(tmp_path, "baseline", rows), [1.0, 0.0])
    candidate = _poolable(_run(tmp_path, "candidate", [rows[1], rows[0]]), [0.0, 1.0])

    flips = _flips(baseline, candidate)
    assert (flips.mode, flips.matched_by, flips.common_task_count) == ("binary", "task_id", 2)
    assert (flips.pass_to_fail_count, flips.fail_to_pass_count, flips.unchanged_count, flips.flips) == (0, 0, 2, [])
    assert _compare(baseline, candidate) == ([], [])


def test_pooled_runs_that_order_their_tasks_differently_pool_each_task_by_its_id(tmp_path) -> None:
    """Pooling gathers a task's repeats by its task ID, under the first source's task index."""
    rows = [question | {"task_id": name} for name, question in zip("AB", QUESTIONS, strict=False)]
    first = _poolable(_run(tmp_path, "first", rows), [1.0, 0.0])
    reordered = _poolable(_run(tmp_path, "reordered", [rows[1], rows[0]]), [0.0, 1.0])
    runs = [build_loaded_run(load_agg_metrics_file(path, role="baseline"), "agent") for path in (first, reordered)]

    pooled = pool_loaded_runs(runs, source_labels=["first", "reordered"])
    assert pooled.flip_unavailable_reason is None
    means = {group[TASK_INDEX_KEY_NAME]: group["mean/reward"] for group in pooled.group_level_metrics}
    assert means == {0: 1.0, 1: 0.0}
    assert {index: {task_id for _, task_id, _ in versions} for index, versions in pooled.task_records.items()} == {
        0: {"A"},
        1: {"B"},
    }
    candidate = [
        _poolable(_run(tmp_path, name, order), rewards)
        for name, order, rewards in (("again", rows, [1.0, 0.0]), ("again_reordered", [rows[1], rows[0]], [0.0, 1.0]))
    ]
    flips = _flips([first, reordered], candidate[::-1])
    assert (flips.matched_by, flips.unchanged_count, flips.flips) == ("task_id", 2, [])


def _drop_digests(rollouts: str, task_ids: set[str]) -> str:
    """Remove the digest from the run's results of ``task_ids``, as a supplied episode request that brought none."""
    path = Path(rollouts)
    results = [orjson.loads(line) for line in path.read_bytes().splitlines()]
    for result in results:
        if result[TASK_ID_STAMP_KEY_NAME]["task_id"] in task_ids:
            del result[TASK_DIGEST_KEY_NAME]
    path.write_bytes(b"".join(orjson.dumps(result) + b"\n" for result in results))
    return rollouts


def test_tasks_without_digests_are_matched_by_task_id(tmp_path) -> None:
    """Results that record a task ID but no digest still pair by task ID: reordered, A passes and B fails in both runs,
    so nothing flips, pooling keeps each task's mean, and a missing digest is never read as changed content."""
    rows = [question | {"task_id": name} for name, question in zip("AB", QUESTIONS, strict=False)]

    def run(name: str, order: list[dict], rewards: list[float], undigested: set[str]) -> str:
        return _poolable(_drop_digests(_run(tmp_path, name, order), undigested), rewards)

    baseline = run("baseline", rows, [1.0, 0.0], {"A", "B"})
    candidate = run("candidate", [rows[1], rows[0]], [0.0, 1.0], {"A", "B"})
    flips = _flips(baseline, candidate)
    assert (flips.matched_by, flips.unchanged_count, flips.flips) == ("task_id", 2, [])
    assert _compare(baseline, candidate) == ([], [])

    loaded = [
        build_loaded_run(load_agg_metrics_file(path, role="baseline"), "agent") for path in (baseline, candidate)
    ]
    pooled = pool_loaded_runs(loaded, source_labels=["baseline", "candidate"])
    assert pooled.flip_unavailable_reason is None
    assert {group[TASK_INDEX_KEY_NAME]: group["mean/reward"] for group in pooled.group_level_metrics} == {
        0: 1.0,
        1: 0.0,
    }

    # A digest for A on one side and for B on the other: one task ID each, nothing to compare, nothing warned about.
    only_a = run("only_a", rows, [1.0, 0.0], {"B"})
    only_b = run("only_b", [rows[1], rows[0]], [0.0, 1.0], {"A"})
    flips = _flips(only_a, only_b)
    assert (flips.matched_by, flips.unchanged_count, flips.flips) == ("task_id", 2, [])
    assert _compare(only_a, only_b) == ([], [])


def test_runs_without_task_ids_match_tasks_by_task_index(tmp_path) -> None:
    """When a run records no task IDs, as one aggregated before aggregates recorded them, tasks are matched by task
    index as before, so reordered tasks flip; a run that records them matches an older run the same way. Both reports
    say the tasks were matched by task index and which run records no task IDs."""
    rows = [question | {"task_id": name} for name, question in zip("AB", QUESTIONS, strict=False)]
    old = {
        name: _poolable(_run(tmp_path, name, order), rewards, digests=False)
        for name, order, rewards in (("old_ab", rows, [1.0, 0.0]), ("old_ba", [rows[1], rows[0]], [0.0, 1.0]))
    }
    new = _poolable(_run(tmp_path, "new_ba", [rows[1], rows[0]]), [0.0, 1.0])

    for baseline, candidate, reason in (
        (old["old_ab"], old["old_ba"], "neither run records task IDs"),
        (old["old_ab"], new, "only the candidate records task IDs"),
        (new, old["old_ab"], "only the baseline records task IDs"),
    ):
        flips = _flips(baseline, candidate)
        assert (flips.matched_by, flips.pass_to_fail_count, flips.fail_to_pass_count) == ("task_index", 1, 1)
        assert flips.index_matching_reason == reason
        assert all(flip.task_id is None for flip in flips.flips)
        result = _result(baseline, candidate)
        assert f"Tasks are matched by `_ng_task_index`, because {reason}; this assumes" in render_markdown(result)
        assert (
            f"Sample flips: 1 fail→pass, 1 pass→fail over 2 common tasks (matched by task index: {reason})"
            in summary_lines(result, [])
        )
    # Tasks matched by task ID need no such remark.
    result = _result(new, new)
    assert _flips(new, new).index_matching_reason is None
    assert "Sample flips: 0 fail→pass, 0 pass→fail over 2 common tasks" in summary_lines(result, [])


def test_tasks_that_cannot_be_matched_by_task_id_make_the_flips_unavailable(tmp_path) -> None:
    """One task ID at two task indexes, more than one task ID at one task index, a scored task without a task ID, or
    pooled sources of which only some record task IDs: the flips are unavailable, and the metrics are still
    compared."""
    rows = [question | {"task_id": name} for name, question in zip("AB", QUESTIONS, strict=False)]
    baseline = _poolable(_run(tmp_path, "baseline", rows), [1.0, 0.0])
    metrics = aggregate_metrics_path_for(Path(baseline))
    [entry] = orjson.loads(metrics.read_bytes())

    def candidate(name: str, task_digests: list[dict] | None) -> str:
        (tmp_path / name).mkdir()
        changed = {key: value for key, value in entry.items() if key != TASK_DIGESTS_KEY_NAME}
        return _write_run(
            tmp_path / name, [], [changed | ({TASK_DIGESTS_KEY_NAME: task_digests} if task_digests else {})]
        )

    [a, b] = entry[TASK_DIGESTS_KEY_NAME]
    cases = {
        "the candidate records task ID 'A' of 'math' at task indexes 0 and 1": [
            a,
            b | {TASK_ID_STAMP_KEY_NAME: a[TASK_ID_STAMP_KEY_NAME]},
        ],
        "the candidate records more than one task ID at task index 0: 'A' of 'math', 'B' of 'math'": [
            a,
            b,
            b | {TASK_INDEX_KEY_NAME: 0},
        ],
        "the candidate records no task ID for 1 of its scored tasks": [a],
    }

    # A run aggregated before aggregates recorded task IDs, of the same tasks in the same order.
    old = _poolable(_run(tmp_path, "old", rows), [1.0, 0.0], digests=False)
    for reason, task_digests in cases.items():
        inconsistent = candidate(f"case{len(reason)}", task_digests)
        # Against a run that records every task ID, and in both orders against one that records none: the side that
        # records task IDs records them inconsistently, so neither task ID nor task index can match the tasks.
        for first, second, side in (
            (baseline, inconsistent, "candidate"),
            (old, inconsistent, "candidate"),
            (inconsistent, old, "baseline"),
        ):
            result = _result(first, second)
            [comparison] = result.comparisons
            assert comparison.flips[0].mode == "unavailable"
            assert comparison.flips[0].reason == (
                f"tasks cannot be matched by task ID: {reason.replace('candidate', side)}."
            )
            assert any(row.metric == "mean/reward" and row.candidates[0] is not None for row in comparison.metrics)

    # The task IDs at one task index conflict whether or not each records a digest.
    undigested = {key: value for key, value in b.items() if key != TASK_DIGEST_KEY_NAME} | {TASK_INDEX_KEY_NAME: 0}
    flips = _flips(baseline, candidate("undigested", [a, b, undigested]))
    assert flips.mode == "unavailable"
    assert "more than one task ID at task index 0: 'A' of 'math', 'B' of 'math'" in flips.reason

    flips = _flips([baseline, old], _poolable(_run(tmp_path, "other", rows), [1.0, 0.0]))
    assert flips.mode == "unavailable"
    assert "some pooled sources record task IDs and others do not" in flips.reason


def test_flips_matched_by_task_id_name_the_task_in_the_report(tmp_path) -> None:
    """The flip table shows each task's ID and taskset, escaped, and says how tasks were matched."""
    rows = [question | {"task_id": name} for name, question in zip(["a|b_*1*", "B"], QUESTIONS, strict=False)]
    baseline = _poolable(_run(tmp_path, "baseline", rows), [1.0, 0.0])
    candidate = _poolable(_run(tmp_path, "candidate", [rows[1], rows[0]]), [0.0, 0.0])

    result = _result(baseline, candidate)
    [flip] = result.comparisons[0].flips[0].flips
    assert (flip.task_index, flip.task_id.task_id, flip.task_id.taskset) == (0, "a|b_*1*", "math")
    report = render_markdown(result)
    assert "| 0 | a\\|b\\_\\*1\\* \\(math\\) | pass→fail |" in report
    assert "Tasks are matched by task ID (`_ng_task_id`, shown with its taskset)." in report
    assert "When the dataset provides stable IDs, task order does not matter." in report
    payload = orjson.loads(result.model_dump_json())
    assert payload["comparisons"][0]["flips"][0]["matched_by"] == "task_id"


def test_renamed_tasks_are_noted_and_not_warned_about(tmp_path) -> None:
    """Tasks under another ID with the same content still compare one task: one note counts them."""
    baseline = _run(tmp_path, "baseline", QUESTIONS, taskset="math")
    candidate = _run(tmp_path, "candidate", QUESTIONS, taskset="arithmetic")

    warnings, [note] = _compare(baseline, candidate)
    assert warnings == []
    assert note.startswith("3 task pair(s) carry different task IDs across the baseline (baseline) and the")
    assert note.endswith(
        ": index 0 ('0' of 'math' vs '0' of 'arithmetic'), index 1 ('1' of 'math' vs '1' of 'arithmetic'), "
        "index 2 ('2' of 'math' vs '2' of 'arithmetic')."
    )
    config = {"baseline_rollouts_jsonl_fpath": baseline, "candidate_rollouts_jsonl_fpaths": [candidate]}
    report = render_markdown(build_comparison_result(ComparisonConfig.model_validate(config), "gym eval compare"))
    # The report shows the note as literal text: its Markdown punctuation is escaped.
    assert "## Notes\n\n- 3 task pair\\(s\\) carry different task IDs across the baseline \\(baseline\\)" in report
    assert "index 2 \\('2' of 'math' vs '2' of 'arithmetic'\\)\\.\n" in report and "## Warnings" not in report


def test_task_ids_are_literal_text_in_the_markdown_report(tmp_path) -> None:
    """A task ID is dataset text: the Markdown report shows it as written, never as an image, a link or other markup,
    in a warning, a note and the reason sample flips are not available. The JSON report keeps the text as it is."""
    probe = "![probe](https://example.invalid/probe)"

    def run(name: str, tasks: list[tuple[str, str]]) -> str:
        records = [
            {
                TASK_INDEX_KEY_NAME: index,
                TASK_ID_STAMP_KEY_NAME: {"taskset": "math", "task_id": task_id},
                TASK_DIGEST_KEY_NAME: digest,
            }
            for index, (task_id, digest) in enumerate(tasks)
        ]
        (tmp_path / name).mkdir()
        return _write_run(tmp_path / name, [], [_entry("agent", records)])

    baseline = run("baseline", [(probe, "a" * 64), ("q1", "c" * 64)])
    candidates = {
        "changed": (run("changed", [(probe, "b" * 64), ("q1", "c" * 64)]), ["- 1 task ID\\(s\\) name more"]),
        "renamed": (run("renamed", [("q0", "a" * 64), ("q1", "c" * 64)]), ["- 1 task pair\\(s\\) carry"]),
        "duplicate": (
            run("duplicate", [(probe, "a" * 64), (probe, "d" * 64)]),
            ["Not available: tasks cannot be matched by task ID", "- 1 task index\\(es\\) pair"],
        ),
    }
    for name, (candidate, starts) in candidates.items():
        result = _result(baseline, candidate)
        lines = [line for line in render_markdown(result).splitlines() if "probe" in line]
        assert all(line.startswith(start) for line, start in zip(lines, starts, strict=True)), name
        assert all("'\\!\\[probe\\]\\(https://example\\.invalid/probe\\)' of 'math'" in line for line in lines), name
        assert any(repr(probe) in message for message in [*result.warnings, *result.notes]), name


def test_renamed_tasks_are_matched_by_their_content(tmp_path) -> None:
    """A task under another ID whose content stayed is matched by its digest, wherever each run ordered it."""
    baseline = _poolable(_run(tmp_path, "baseline", QUESTIONS[:2], taskset="math"), [1.0, 0.0])
    candidate = _poolable(_run(tmp_path, "candidate", [QUESTIONS[1], QUESTIONS[0]], taskset="arithmetic"), [1.0, 0.0])

    flips = _flips(baseline, candidate)
    assert (flips.matched_by, flips.common_task_count, flips.pass_to_fail_count, flips.fail_to_pass_count) == (
        "task_id",
        2,
        1,
        1,
    )
    warnings, [note] = _compare(baseline, candidate)
    assert warnings == []
    assert "index 0 vs 1 ('0' of 'math' vs '1' of 'arithmetic')" in note


def test_renamed_tasks_whose_content_also_changed_are_reported(tmp_path) -> None:
    """A task under another ID whose digest changed too cannot be told from another task, so it is warned about.

    Harbor results name each task's folder digest, which a change of how tasks are named leaves as it is.
    """

    def entry(task_id: str, digest: str | None, taskset: str = "terminal-bench") -> dict:
        record = {
            TASK_INDEX_KEY_NAME: 0,
            TASK_ID_STAMP_KEY_NAME: {"taskset": taskset, "task_id": task_id},
            **({TASK_DIGEST_KEY_NAME: digest} if digest else {}),
        }
        return _entry("agent", [record])

    runs = {}
    for name, task_id, digest, taskset in (
        ("before", "fix-git", "a" * 64, "terminal-bench"),
        ("renamed", "terminal-bench/fix-git", "a" * 64, "terminal-bench"),
        ("renamed_and_changed", "terminal-bench/fix-git", "b" * 64, "terminal-bench"),
        ("undigested", "fix-git", None, "terminal-bench"),
        ("undigested_other_taskset", "fix-git", None, "terminal-bench-2"),
    ):
        (tmp_path / name).mkdir()
        runs[name] = _write_run(tmp_path / name, [], [entry(task_id, digest, taskset)])

    warnings, [note] = _compare(runs["before"], runs["renamed"])
    assert warnings == [] and note.startswith("1 task pair(s) carry different task IDs")
    [warning], notes = _compare(runs["before"], runs["renamed_and_changed"])
    assert notes == []
    assert warning.startswith(
        "1 task(s) of the baseline and 1 of the candidate could not be paired by task ID or a unique recorded digest"
    )
    assert "Baseline 'fix-git' of 'terminal-bench', candidate 'terminal-bench/fix-git' of 'terminal-bench'." in warning
    # The same task under a renamed taskset, with no digest on either side: one warning, which does not claim that
    # the content differs, and no rename note.
    [warning], notes = _compare(runs["undigested"], runs["undigested_other_taskset"])
    assert notes == []
    assert "could not be paired" in warning and "or missing or ambiguous digests." in warning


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


def _task_records(rollouts: str) -> dict:
    return build_loaded_run(load_agg_metrics_file(rollouts, role="baseline"), "agent").task_records


def test_records_that_name_no_task_and_its_digest_are_skipped(tmp_path) -> None:
    """Only a well-formed record of a task index, task ID and digest counts; the rest of the entry is still read."""
    rollouts = _run(tmp_path, "run", QUESTIONS)
    metrics = aggregate_metrics_path_for(Path(rollouts))
    [entry] = orjson.loads(metrics.read_bytes())
    digests = _task_records(rollouts)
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
    assert _task_records(rollouts) == digests
    metrics.write_bytes(orjson.dumps([entry | {TASK_DIGESTS_KEY_NAME: {"not": "a list"}}]))
    assert _task_records(rollouts) == {}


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
    """Equal sets of versions still mix two versions of the task, so the task counts, wherever the other side ran it;
    tasks that pair with none on the other side are counted on each side."""
    both = {0: frozenset({("math", "0", "a"), ("math", "0", "b")})}

    assert check_task_pairs(both, both) == TaskPairCheck(changed={("math", "0")})
    assert check_task_pairs({0: frozenset({("math", "0", "a")})}, {0: frozenset({("math", "0", "a")})}) == (
        TaskPairCheck()
    )
    assert check_task_pairs(both, {1: frozenset({("math", "0", "a")})}) == TaskPairCheck(changed={("math", "0")})
    assert check_task_pairs(both, {1: frozenset({("math", "1", "c")})}) == TaskPairCheck(
        baseline_only={("math", "0")}, candidate_only={("math", "1")}
    )


def test_the_messages_name_a_few_tasks_and_count_the_rest() -> None:
    """A side that records one task ID at two task indexes pairs tasks by task index, which can join different
    tasks."""
    baseline = {n: frozenset({("math", str(n), "a")}) for n in range(6)}
    candidate = {n: frozenset({("math", str(n), "b")}) for n in range(5)} | {
        5: frozenset({("math", "6", "b")}),
        6: frozenset({("math", "6", "c")}),
    }

    [changed, mismatched], note = task_pair_messages(
        check_task_pairs(baseline, candidate), baseline_label="b", candidate_label="c"
    )

    assert note is None
    assert changed.startswith("5 task ID(s)")
    assert "'0' of 'math', '1' of 'math', '2' of 'math' and 2 more." in changed
    assert mismatched.startswith("1 task index(es)") and "index 5 ('5' of 'math' vs '6' of 'math')." in mismatched
