# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from resources_servers.bird_sql import majority_vote
from resources_servers.bird_sql.majority_vote import (
    RESULT_DIGEST_KEY,
    RESULT_ROW_COUNT_KEY,
    RESULT_VALUE_COUNTS_KEY,
    compute_majority_vote_metrics,
    result_similarity,
    summarize_result,
)
from resources_servers.bird_sql.tests.test_app import (
    _make_verify_request,
    server_with_mocked_dbs,  # noqa: F401 - fixture
    tiny_db,  # noqa: F401 - fixture
)


def _accuracy(r: dict) -> float:
    return float(r["reward"] > 0)


def _rollout(rows: list[tuple] | None, correct: bool, index: int = 0, difficulty: str = "simple") -> dict:
    """A rollout whose query returned ``rows``; ``None`` for one whose query failed or that had no SQL."""
    summary = (
        summarize_result(rows)
        if rows is not None
        else {RESULT_DIGEST_KEY: None, RESULT_ROW_COUNT_KEY: None, RESULT_VALUE_COUNTS_KEY: None}
    )
    return {
        "reward": 1.0 if correct else 0.0,
        "difficulty": difficulty,
        "extracted_sql": f"SELECT {index}",
        "failure_reason": "none" if correct else ("result_mismatch" if rows is not None else "execution_error"),
        "_ng_rollout_index": index,
        **summary,
    }


def _task(*rollouts: tuple[list[tuple] | None, bool]) -> list[dict]:
    return [_rollout(rows, correct, index=i) for i, (rows, correct) in enumerate(rollouts)]


def _votes(tasks: list[list[dict]], k: int) -> dict[str, float]:
    metrics = compute_majority_vote_metrics(tasks, _accuracy)
    return {vote: metrics[f"pass@1[{vote}-of-{k}]/accuracy"] for vote in majority_vote.VOTES}


class TestSummarizeResult:
    def test_digest_ignores_row_order_and_duplicates(self):
        assert (
            summarize_result([(1, "a"), (2, "b")])[RESULT_DIGEST_KEY]
            == summarize_result([(2, "b"), (1, "a"), (2, "b")])[RESULT_DIGEST_KEY]
        )

    def test_digest_equates_integral_float_and_int_like_bird_set_comparison(self):
        assert summarize_result([(3.0,)])[RESULT_DIGEST_KEY] == summarize_result([(3,)])[RESULT_DIGEST_KEY]
        assert summarize_result([(3.5,)])[RESULT_DIGEST_KEY] != summarize_result([(3,)])[RESULT_DIGEST_KEY]

    def test_digest_distinguishes_text_from_number_and_column_order(self):
        assert summarize_result([("1",)])[RESULT_DIGEST_KEY] != summarize_result([(1,)])[RESULT_DIGEST_KEY]
        assert summarize_result([(1, 2)])[RESULT_DIGEST_KEY] != summarize_result([(2, 1)])[RESULT_DIGEST_KEY]

    def test_value_counts_are_per_column_by_position(self):
        summary = summarize_result([(1, "a"), (1, "b"), (2, "a")])
        assert summary[RESULT_ROW_COUNT_KEY] == 3
        assert sorted(summary[RESULT_VALUE_COUNTS_KEY][0].values()) == [1, 2]
        assert sorted(summary[RESULT_VALUE_COUNTS_KEY][1].values()) == [1, 2]

    def test_empty_result(self):
        summary = summarize_result([])
        assert summary[RESULT_ROW_COUNT_KEY] == 0
        assert summary[RESULT_VALUE_COUNTS_KEY] == []
        assert summary[RESULT_DIGEST_KEY] is not None

    def test_large_result_records_only_its_digest(self, monkeypatch):
        monkeypatch.setattr(majority_vote, "MAX_RECORDED_VALUES", 3)
        assert summarize_result([(1,), (2,), (3,)])[RESULT_VALUE_COUNTS_KEY] is not None
        big = summarize_result([(1,), (2,), (3,), (4,)])
        assert big[RESULT_VALUE_COUNTS_KEY] is None and big[RESULT_ROW_COUNT_KEY] == 4


class TestResultSimilarity:
    def test_equal_row_sets_are_identical(self):
        assert result_similarity(summarize_result([(1,), (2,)]), summarize_result([(2,), (1,), (1,)])) == 1.0

    def test_partial_overlap_is_value_count_overlap(self):
        # Shared value 1 once; values 2 and 3 once each on one side only: 1 / 3.
        assert result_similarity(summarize_result([(1,), (2,)]), summarize_result([(1,), (3,)])) == pytest.approx(
            1 / 3
        )

    def test_columns_are_summed_before_dividing(self):
        # Column 0 agrees on 2 of 2, column 1 on 0 of 4 (four distinct values): 2 / 6.
        a = summarize_result([(1, "x"), (2, "y")])
        b = summarize_result([(1, "p"), (2, "q")])
        assert result_similarity(a, b) == pytest.approx(2 / 6)

    def test_extra_column_counts_as_disagreement(self):
        # Column 0 agrees on 1 of 1; column 1 exists on one side only and adds 1 possible: 1 / 2.
        assert result_similarity(summarize_result([(7,)]), summarize_result([(7, 8)])) == pytest.approx(1 / 2)

    def test_disjoint_and_empty(self):
        assert result_similarity(summarize_result([(1,)]), summarize_result([(2,)])) == 0.0
        assert result_similarity(summarize_result([]), summarize_result([(1,)])) == 0.0
        assert result_similarity(summarize_result([]), summarize_result([])) == 1.0

    def test_unrecorded_value_counts_only_match_equal_row_sets(self, monkeypatch):
        monkeypatch.setattr(majority_vote, "MAX_RECORDED_VALUES", 1)
        a, b = summarize_result([(1,), (2,)]), summarize_result([(1,), (3,)])
        assert result_similarity(a, b) == 0.0
        assert result_similarity(a, summarize_result([(2,), (1,)])) == 1.0


class TestComputeMajorityVoteMetrics:
    def test_failed_queries_do_not_vote(self):
        # String majority over the SQL would pick a failing query; the execution vote only sees the one that ran.
        votes = _votes([_task((None, False), (None, False), ([(1,)], True))], k=3)
        assert votes == {vote: 100.0 for vote in majority_vote.VOTES}

    def test_largest_result_group_wins(self):
        votes = _votes([_task(([(2,)], False), ([(1,)], True), ([(2,)], False))], k=3)
        assert votes["mv"] == 0.0 and votes["weighted-mv"] == 0.0

    def test_empty_results_vote_only_in_the_variants_that_keep_them(self):
        votes = _votes([_task(([], False), ([], False), ([(1,)], True))], k=3)
        assert votes == {"mv": 0.0, "mv-nonempty": 100.0, "weighted-mv": 0.0, "weighted-mv-nonempty": 100.0}

    def test_weighted_vote_rewards_near_agreement(self):
        # Two identical wrong answers outvote three distinct ones, but the correct answer is closest to the others.
        correct = [(1,), (2,), (3,), (4,)]
        votes = _votes(
            [
                _task(
                    ([(9,)], False),
                    ([(9,)], False),
                    (correct, True),
                    ([*correct, (5,)], False),
                    ([*correct, (6,)], False),
                )
            ],
            k=5,
        )
        assert votes["mv"] == 0.0
        assert votes["weighted-mv"] == 100.0

    def test_tie_counts_mean_accuracy_of_tied_choices(self):
        votes = _votes([_task(([(1,)], True), ([(2,)], False))], k=2)
        assert votes == {vote: 50.0 for vote in majority_vote.VOTES}

    def test_task_without_candidates_scores_zero(self):
        votes = _votes([_task((None, False), (None, False)), _task(([(1,)], True), ([(1,)], True))], k=2)
        assert votes == {vote: 50.0 for vote in majority_vote.VOTES}

    def test_k_takes_the_first_rollouts_by_rollout_index(self):
        task = _task(([(1,)], True), ([(2,)], False), ([(2,)], False))
        votes_by_k = [_votes([list(reversed(task))], k) for k in (1, 2, 3)]
        assert [v["mv"] for v in votes_by_k] == [100.0, 50.0, 0.0]

    def test_rollouts_without_result_fields_report_nothing(self):
        assert compute_majority_vote_metrics([[{"reward": 1.0, "extracted_sql": "SELECT 1"}]], _accuracy) == {}


@pytest.mark.asyncio
async def test_verify_records_the_result_summary(server_with_mocked_dbs, tiny_db):  # noqa: F811
    resp = await server_with_mocked_dbs.verify(
        _make_verify_request("```sql\nSELECT x FROM t WHERE x > 1\n```", gt_sql="SELECT x FROM t")
    )
    assert resp.reward == 0.0
    assert resp.pred_result_row_count == 2
    assert resp.pred_result_digest == summarize_result([(2,), (3,)])[RESULT_DIGEST_KEY]
    assert len(resp.pred_result_value_counts) == 1

    broken = await server_with_mocked_dbs.verify(
        _make_verify_request("```sql\nSELECT nope FROM t\n```", gt_sql="SELECT x FROM t")
    )
    assert broken.pred_result_digest is None and broken.pred_result_row_count is None

    no_sql = await server_with_mocked_dbs.verify(_make_verify_request("no query", gt_sql="SELECT x FROM t"))
    assert no_sql.pred_result_digest is None


@pytest.mark.asyncio
async def test_compute_metrics_reports_votes_overall_and_per_difficulty(server_with_mocked_dbs, tiny_db):  # noqa: F811
    """Rows verified for real, then aggregated: the vote ignores the failing query that string majority would pick."""
    answers = ["SELECT nope FROM t", "SELECT nope FROM t", "SELECT x FROM t", "SELECT x FROM t WHERE x > 1"]
    tasks = []
    for difficulty in ("simple", "challenging"):
        task = []
        for index, sql in enumerate(answers):
            resp = await server_with_mocked_dbs.verify(
                _make_verify_request(f"```sql\n{sql}\n```", gt_sql="SELECT x FROM t", difficulty=difficulty)
            )
            task.append({**resp.model_dump(mode="json"), "_ng_rollout_index": index})
        tasks.append(task)

    metrics = server_with_mocked_dbs.compute_metrics(tasks)

    assert metrics["majority@4/accuracy"] == 0.0  # the existing vote over SQL text is unchanged
    assert metrics["pass@4/accuracy"] == 100.0
    # Two executed candidates with different results: a tie between a right and a wrong answer.
    assert metrics["pass@1[mv-of-4]/accuracy"] == 50.0
    # {1, 2, 3} and {2, 3} share two of three values: equal weighted scores, also a tie.
    assert metrics["pass@1[weighted-mv-of-4]/accuracy"] == 50.0
    assert metrics["pass@1[mv-of-2]/accuracy"] == 0.0  # only failing queries among the first two
    assert metrics["simple/pass@1[mv-of-4]/accuracy"] == 50.0
    assert metrics["challenging/pass@1[weighted-mv-nonempty-of-4]/accuracy"] == 50.0

    key = server_with_mocked_dbs.get_key_metrics(metrics)
    for vote in majority_vote.VOTES:
        assert key[f"pass@1[{vote}-of-4]/accuracy"] == 50.0
    assert "pass@1[mv-of-2]/accuracy" not in key
