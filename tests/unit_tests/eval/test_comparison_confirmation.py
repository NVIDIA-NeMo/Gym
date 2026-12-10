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

from collections.abc import Callable
from pathlib import Path
from statistics import mean

import orjson
import pytest
from scipy.stats import ttest_ind

from nemo_gym.cli.main import main
from nemo_gym.config.config_types import ConfigError
from nemo_gym.eval.comparison.runner import run_comparison
from nemo_gym.eval.comparison.schema import ComparisonConfig
from nemo_gym.rollouts.rollout_records import journal_path_for
from nemo_gym.utils.path_utils import aggregate_metrics_path_for
from tests.unit_tests.eval.test_compare import AGENT, _entry, _screening_score_entry, _write_run
from tests.unit_tests.eval.test_comparison_pooling_cli import _write_source


def _compare(baseline: Path, winner: Path, output: Path, **options) -> Path:
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=str(baseline),
        candidate_rollouts_jsonl_fpaths=[str(winner)],
        output_dirpath=str(output),
        **options,
    )
    run_comparison(config, "gym eval compare")
    return output / "compare_report.json"


def _score_run(root: Path, name: str, scores: tuple[float, ...], metrics: dict[str, float]) -> Path:
    values = {"score": mean(scores), "mean_across_repeats/score": mean(scores), **metrics}
    entry = _entry(
        agent_metrics=values,
        key_metrics={"score": mean(scores)},
        repeat_level_metrics=[{"_ng_rollout_index": i, "score": score} for i, score in enumerate(scores)],
    )
    return _write_run(root, name, [entry])


@pytest.mark.parametrize("marked", [False, True], ids=["ordinary-report", "screening-report"])
def test_confirmation_uses_archived_screen_and_fresh_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], marked: bool
) -> None:
    old_baseline = _score_run(tmp_path, "original/b", (10, 12), {"latency": 40, "flat": 0, "screen_only": 7})
    # The extra fraction vanishes in the rendered table but must survive the JSON round trip.
    fraction = 2**-18
    old_winner = _score_run(
        tmp_path, "original/w", (14 + fraction, 16 + fraction), {"latency": 20, "flat": 0, "screen_only": 9}
    )
    screen = _compare(
        old_baseline, old_winner, tmp_path / "saved report", **({"num_other_candidates": 6} if marked else {})
    )
    original = orjson.loads(screen.read_bytes())
    original_rows = original["comparisons"][0]["metrics"]
    assert all("confirmation" not in row for row in original_rows)
    if not marked:
        assert "selection" not in original
    (tmp_path / "original").rename(tmp_path / "archive")

    fresh_baseline = _score_run(tmp_path, "fresh/b", (3, 5, 7), {"fresh_only": 5, "flat": 10, "latency": 80})
    fresh_winner = _score_run(tmp_path, "fresh/w", (5, 9, 10), {"fresh_only": 4, "flat": 10, "latency": 75})
    output = tmp_path / "confirmation"
    monkeypatch.setattr(
        "sys.argv",
        [
            "gym",
            "eval",
            "compare",
            "--baseline",
            str(fresh_baseline),
            "--candidates",
            str(fresh_winner),
            "--screening-report",
            str(screen),
            "--output-dir",
            str(output),
        ],
    )
    main()

    confirmed = orjson.loads((output / "compare_report.json").read_bytes())
    selection = confirmed["selection"]
    assert selection["stage"] == "confirmation"
    assert selection["screening_report"] == str(screen)
    if marked:
        assert selection["k"] == 7
    else:
        assert "k" not in selection
    rows = {row["metric"]: row for row in confirmed["comparisons"][0]["metrics"]}
    expected = {
        "score": (4 + fraction, 3, 1 + fraction),
        "latency": (-20, -5, -15),
        "flat": (0, 0, 0),
        "screen_only": (2, None, None),
        "fresh_only": (None, -1, None),
    }
    for metric, (screening, fresh, drop) in expected.items():
        assert rows[metric]["confirmation"] == {
            "screening_delta": screening,
            "confirmation_delta": fresh,
            "drop": drop,
        }
    assert rows["screen_only"]["baseline"] is None
    assert rows["screen_only"]["candidates"] == [None]
    score = rows["score"]["candidates"][0]
    interval = ttest_ind((5, 9, 10), (3, 5, 7), equal_var=False).confidence_interval()
    assert (score["delta_ci_low"], score["delta_ci_high"]) == pytest.approx((interval.low, interval.high))
    assert rows["latency"]["candidates"][0]["delta_ci_low"] is None

    markdown = (output / "compare_report.md").read_text()
    assert "| Screening Δ | Confirmation Δ | Drop (screening − confirmation) |" in markdown
    cells = {
        parts[0]: parts[1:4]
        for line in markdown.splitlines()
        if line.startswith("| `")
        for parts in [line.strip("| ").split(" | ")]
    }
    assert cells["`score`"] == ["+4.0000", "+3.0000", "+1.0000"]
    assert cells["`flat`"] == ["+0.0000", "+0.0000", "+0.0000"]
    assert cells["`fresh_only`"] == ["—", "-1.0000", "—"]
    assert cells["`screen_only`"] == ["+2.0000", "—", "—"]
    terminal = capsys.readouterr().out
    assert "Screening Δ" in terminal and "Confirmation Δ" in terminal and "Drop" in terminal
    terminal_row = next(line for line in terminal.splitlines() if "score" in line and "+4.0000" in line)
    assert terminal_row.index("+4.0000") < terminal_row.index("+3.0000") < terminal_row.index("+1.0000")


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--num-other-candidates", "0"), ("--num-other-candidates", "3"), ("--other-candidate-runs", "x")],
)
def test_confirmation_cli_rejects_screening_options_before_opening_files(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str, value: str
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "gym",
            "eval",
            "compare",
            "--baseline",
            "missing-b",
            "--candidates",
            "missing-w",
            "--screening-report",
            "missing-report",
            flag,
            value,
        ],
    )
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 2
    diagnostic = capsys.readouterr().err.split("gym eval compare: error:")[-1]
    assert "--screening-report" in diagnostic and flag in diagnostic


def test_archived_screen_remains_usable_after_a_recovery_journal_appears_at_an_alias(tmp_path: Path) -> None:
    old_b, old_w, other, fresh_b, fresh_w = [
        _score_run(tmp_path, name, (score - 1, score + 1), {})
        for name, score in (
            ("original/b", 3),
            ("original/w", 8),
            ("original/other", 4),
            ("fresh/b", 7),
            ("fresh/w", 9),
        )
    ]
    alias = tmp_path / "other.jsonl"
    alias.symlink_to(other)
    screen = _compare(old_b, old_w, tmp_path / "screen", other_candidate_runs=[str(alias)])
    (tmp_path / "original").rename(tmp_path / "archive")
    journal_path_for(alias).touch()

    report = _compare(fresh_b, fresh_w, tmp_path / "confirmation", screening_report=str(screen))
    rows = orjson.loads(report.read_bytes())["comparisons"][0]["metrics"]
    assert next(row["confirmation"] for row in rows if row["metric"] == "score") == {
        "screening_delta": 5,
        "confirmation_delta": 2,
        "drop": 3,
    }


@pytest.mark.parametrize("source", ["second pooled baseline", "second pooled winner", "loser aggregate"])
def test_confirmation_names_reused_screening_source(tmp_path: Path, source: str) -> None:
    old = [_write_source(tmp_path / name, [0.2, 0.4]) for name in ("b1", "b2", "w1", "w2", "loser")]
    screen_dir = tmp_path / "screen"
    run_comparison(
        ComparisonConfig(
            baseline_rollouts_jsonl_fpaths=list(map(str, old[:2])),
            pooled_candidate_rollouts_jsonl_fpaths=list(map(str, old[2:4])),
            other_candidate_runs=[str(old[4])],
            output_dirpath=str(screen_dir),
        ),
        "gym eval compare",
    )
    fresh = [_write_source(tmp_path / name, [0.3, 0.5]) for name in ("fresh-b1", "fresh-b2", "fresh-w")]
    if source == "loser aggregate":
        reused = aggregate_metrics_path_for(old[4])
        alias = aggregate_metrics_path_for(fresh[1])
    else:
        reused = old[1 if source == "second pooled baseline" else 3]
        alias = fresh[1]
    alias.unlink()
    if source == "second pooled baseline":
        alias.hardlink_to(reused)
    else:
        alias.symlink_to(reused)
    output = tmp_path / "confirmation"
    with pytest.raises(ConfigError) as caught:
        run_comparison(
            ComparisonConfig(
                baseline_rollouts_jsonl_fpaths=list(map(str, fresh[:2])),
                # The two original runs have their own recovery sidecars. Use the specified
                # aggregates so confirmation checks the reused input, independent of sidecar resolution.
                baseline_aggregate_metrics_fpaths=[str(aggregate_metrics_path_for(path)) for path in fresh[:2]],
                candidate_rollouts_jsonl_fpaths=[str(fresh[2])],
                output_dirpath=str(output),
                screening_report=str(screen_dir / "compare_report.json"),
            ),
            "gym eval compare",
        )
    assert str(reused) in str(caught.value)
    assert str(alias) in str(caught.value)
    assert not (output / "compare_report.json").exists()


def test_repointed_screening_alias_names_the_recorded_path_and_fresh_input(tmp_path: Path) -> None:
    old_b, old_w, fresh_b, fresh_w = [
        _write_run(tmp_path, name, [_screening_score_entry(AGENT, (1, 2))])
        for name in ("b", "w", "fresh_b", "fresh_w")
    ]
    baseline_alias = tmp_path / "baseline.jsonl"
    baseline_alias.symlink_to(old_b)
    screen = _compare(baseline_alias, old_w, tmp_path / "screen")

    baseline_alias.unlink()
    baseline_alias.symlink_to(fresh_b)
    with pytest.raises(ConfigError) as caught:
        _compare(fresh_b, fresh_w, tmp_path / "confirmation", screening_report=str(screen))
    assert str(baseline_alias) in str(caught.value)
    assert str(fresh_b) in str(caught.value)


@pytest.mark.parametrize("create_link", [Path.symlink_to, Path.hardlink_to], ids=["symlink", "hardlink"])
def test_confirmation_protects_the_prior_report(tmp_path: Path, create_link: Callable[[Path, Path], None]) -> None:
    old_b, old_w, fresh_b, fresh_w = [
        _write_run(tmp_path, name, [_screening_score_entry(AGENT, (1, 2))])
        for name in ("old_b", "old_w", "fresh_b", "fresh_w")
    ]
    screen = _compare(old_b, old_w, tmp_path / "screen")
    saved = screen.read_bytes()
    output = tmp_path / "confirmation"
    output.mkdir()
    create_link(output / "compare_report.json", screen)
    with pytest.raises(ConfigError, match="overwrite"):
        _compare(fresh_b, fresh_w, output, screening_report=str(screen))
    assert screen.read_bytes() == saved
    assert not (output / "compare_report.md").exists()


def test_markdown_only_confirmation_preserves_the_screening_markdown(tmp_path: Path) -> None:
    old_b, old_w, fresh_b, fresh_w = [
        _write_run(tmp_path, name, [_screening_score_entry(AGENT, (1, 2))])
        for name in ("b", "w", "fresh_b", "fresh_w")
    ]
    screen = _compare(old_b, old_w, tmp_path / "screen")
    markdown = screen.with_suffix(".md")
    saved = markdown.read_bytes()
    with pytest.raises(ConfigError, match="overwrite") as caught:
        _compare(fresh_b, fresh_w, screen.parent, screening_report=str(screen), report_format="md")
    assert str(markdown) in str(caught.value)
    assert markdown.read_bytes() == saved


def test_disjoint_metric_names_show_both_phases_and_explain_missing_drops(tmp_path: Path) -> None:
    def run(name: str, metric: str, value: float) -> Path:
        scores = {metric: value}
        return _write_run(tmp_path, name, [_entry(agent_metrics=scores, key_metrics=scores)])

    screen = _compare(run("b", "latency", 50), run("w", "latency", 40), tmp_path / "screen")
    result = _compare(
        run("fresh_b", "accuracy", 60),
        run("fresh_w", "accuracy", 65),
        tmp_path / "fresh",
        screening_report=str(screen),
    )
    comparison = orjson.loads(result.read_bytes())["comparisons"][0]
    assert {row["metric"]: row["confirmation"] for row in comparison["metrics"]} == {
        "latency": {"screening_delta": -10, "confirmation_delta": None, "drop": None},
        "accuracy": {"screening_delta": None, "confirmation_delta": 5, "drop": None},
    }
    note = next(note for note in comparison["notes"] if "drop" in note.lower())
    assert "metric" in note.lower()
    assert note in result.with_suffix(".md").read_text()


def test_confirmation_matches_agents_by_name_in_reordered_screen(tmp_path: Path) -> None:
    def run(name: str, a: float, b: float) -> Path:
        return _write_run(
            tmp_path,
            name,
            [
                _screening_score_entry("agent_a", (a - 1, a + 1)),
                _screening_score_entry("agent_b", (b - 1, b + 1)),
            ],
        )

    screen = _compare(run("b", 1, 50), run("w", 3, 80), tmp_path / "screen")
    saved = orjson.loads(screen.read_bytes())
    saved["comparisons"].reverse()
    screen.write_bytes(orjson.dumps(saved))
    output = _compare(
        run("fresh_b", 3, 10), run("fresh_w", 4, 6), tmp_path / "confirmation", screening_report=str(screen)
    )

    drops = {
        comp["baseline_agent"]: next(m["confirmation"]["drop"] for m in comp["metrics"] if m["metric"] == "score")
        for comp in orjson.loads(output.read_bytes())["comparisons"]
    }
    assert drops == {"agent_a": 1, "agent_b": 34}


@pytest.mark.parametrize(
    ("invalid", "diagnostic"),
    [
        ("prior confirmation", "confirmation report"),
        ("multiple candidates", "exactly one"),
        ("different agent pair", "no comparison"),
        ("invalid JSON", "JSON"),
        ("missing file", "Cannot read"),
        ("directory", "Cannot read"),
        ("duplicate metric", "duplicate.*metric"),
        ("duplicate agent pair", "duplicate.*agent pair"),
        ("missing candidate slot", "one candidate"),
        ("empty candidate agents", "one candidate"),
    ],
)
def test_confirmation_rejects_an_unusable_screen(tmp_path: Path, invalid: str, diagnostic: str) -> None:
    old_b, old_w, fresh_b, fresh_w = [
        _write_run(tmp_path, name, [_screening_score_entry(AGENT, (1, 2))])
        for name in ("b", "w", "fresh_b", "fresh_w")
    ]
    screen = _compare(old_b, old_w, tmp_path / "screen")
    saved = orjson.loads(screen.read_bytes())
    comparison = saved["comparisons"][0]
    if invalid == "prior confirmation":
        saved["selection"] = {"stage": "confirmation", "screening_report": str(tmp_path / "earlier.json")}
    elif invalid == "multiple candidates":
        saved["candidates"].append(saved["candidates"][0])
    elif invalid == "different agent pair":
        comparison["candidate_agents"] = ["different_winner"]
    elif invalid == "duplicate metric":
        comparison["metrics"].append(comparison["metrics"][0])
    elif invalid == "duplicate agent pair":
        saved["comparisons"].append(comparison)
    elif invalid == "missing candidate slot":
        comparison["metrics"][0]["candidates"] = []
    elif invalid == "empty candidate agents":
        comparison["candidate_agents"] = []
    if invalid == "missing file":
        screen.unlink()
    elif invalid == "directory":
        screen = screen.parent
    else:
        screen.write_bytes(b"not JSON" if invalid == "invalid JSON" else orjson.dumps(saved))
    output = tmp_path / "confirmation"
    with pytest.raises(ConfigError, match=diagnostic) as caught:
        _compare(fresh_b, fresh_w, output, screening_report=str(screen))
    assert str(screen) in str(caught.value)
    assert not (output / "compare_report.json").exists()
