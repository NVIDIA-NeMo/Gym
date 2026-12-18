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

import re
from pathlib import Path

import orjson
import pytest

from nemo_gym.config.config_types import ConfigError
from nemo_gym.eval.comparison.runner import run_comparison
from nemo_gym.eval.comparison.schema import ComparisonConfig
from nemo_gym.utils.path_utils import aggregate_metrics_path_for
from tests.unit_tests.eval.test_compare import _entry, _selection_entry, _write_run


def _score_run(root: Path, name: str, score: float, *, agent: str = "fresh") -> str:
    return str(_write_run(root, name, [_selection_entry(agent, (score - 1, score + 1))]))


def _screen(tmp_path: Path, *, direction: str = "minimize", all_candidates: bool = False) -> Path:
    base = _score_run(tmp_path, "screen-base", 20, agent="original")
    other = _score_run(tmp_path, "screen-other", 20, agent="other")
    offset = 12 + 1 / 256  # Displays as 12.00, but the drop must retain the full precision.
    selected = _score_run(
        tmp_path, "screen-selected", 20 + (-offset if direction == "minimize" else offset), agent="selected"
    )
    output = tmp_path / "screen"
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=base,
        candidate_rollouts_jsonl_fpaths=[other, selected],
        output_dirpath=str(output),
        all_candidates=all_candidates,
        **{direction: "score"},
    )
    run_comparison(config, "gym eval compare")
    return output / "compare_report.json"


@pytest.mark.parametrize(
    ("direction", "show_all", "sign", "saved_bias"),
    [
        ("minimize", True, -1, -0.123456789),
        ("maximize", False, 1, 0.123456789),
        ("maximize", True, 1, 0.0),
        ("minimize", False, -1, None),
    ],
)
def test_confirmation_compares_the_selected_metric_on_fresh_repeats(
    tmp_path, monkeypatch, capsys, direction, show_all, sign, saved_bias
):
    from nemo_gym.cli.main import main

    screen = _screen(tmp_path, direction=direction, all_candidates=show_all)
    # The second checkpoint won, so its comparison is last in both layouts. Supply a
    # recorded estimate that differs from one calculated using this fixture's standard errors.
    snapshot = orjson.loads(screen.read_bytes())
    winner = snapshot["comparisons"][-1]
    score = next(row for row in winner["metrics"] if row["metric"] == "score")["candidates"][0]
    if saved_bias is None:
        del score["expected_selection_bias"]
    else:
        score["expected_selection_bias"] = saved_bias
    screen.write_bytes(orjson.dumps(snapshot))
    # Each fresh pool has four repeat observations and a different baseline from screening.
    bases = [_score_run(tmp_path, "base-a", 20, agent="base1"), _score_run(tmp_path, "base-b", 24, agent="base2")]
    candidates = [
        _score_run(tmp_path, "fixed-a", 20 + 5 * sign, agent="candidate1"),
        _score_run(tmp_path, "fixed-b", 24 + 5 * sign, agent="candidate2"),
    ]
    output = tmp_path / "confirm"
    monkeypatch.setenv("COLUMNS", "160")
    monkeypatch.setattr(
        "sys.argv",
        [
            "gym",
            "eval",
            "compare",
            "--baseline-runs",
            ",".join(bases),
            "--candidate-runs",
            ",".join(candidates),
            "--screening-report",
            str(screen),
            "--output-dir",
            str(output),
        ],
    )
    main()

    report = orjson.loads((output / "compare_report.json").read_bytes())
    confirmation = report["confirmation"]
    assert Path(confirmation["screening_report"]) == screen
    assert confirmation["metric"] == "score"
    deltas = [(12 + 1 / 256) * sign, 5 * sign, (7 + 1 / 256) * sign]
    assert [confirmation[key] for key in ("screening_delta", "confirmation_delta", "drop")] == deltas
    assert confirmation["expected_selection_bias"] == saved_bias
    assert "selection" not in report
    note = "The drop comes from one confirmation run. It can differ in size and sign from the expected screening bias."
    markdown = (output / "compare_report.md").read_text()
    assert f"**{note}**" in markdown
    for rendered in (capsys.readouterr().out, markdown):
        assert "Screening delta" in rendered and "Confirmation delta" in rendered and "Drop" in rendered
        text = " ".join(rendered.split())
        assert "Worst-case expected bias" in rendered and note in text
        assert "all checkpoints have the same true score and noise alone determines which one wins" in text
        assert text.index(note) < text.index("averaged across repeated screens")
        # Check the displayed values share the metric row in both formats.
        rows = [line for line in rendered.splitlines() if "score" in line]
        bias_cell = "—" if saved_bias is None else f"{saved_bias:+.4g}"
        printed = [f"{12 * sign:+.2f}", f"{5 * sign:+.4f}", f"{7.0039 * sign:+.4f}", bias_cell]
        assert any(re.findall(r"[+-]\d+(?:\.\d+)?|—", line) == printed for line in rows)


@pytest.fixture
def moved_latest(tmp_path: Path) -> tuple[ComparisonConfig, Path, Path]:
    original = Path(_score_run(tmp_path, "original", 12))
    fresh = Path(_score_run(tmp_path, "fresh", 14))
    original_aggregate = aggregate_metrics_path_for(original).rename(original.with_name("custom.json"))
    aggregate_metrics_path_for(fresh).rename(fresh.with_name("custom.json"))
    latest = tmp_path / "latest"
    latest.symlink_to(original.parent, target_is_directory=True)
    inputs = {
        "candidate_rollouts_jsonl_fpaths": [str(latest / original.name)],
        "candidate_aggregate_metrics_fpaths": [str(latest / original_aggregate.name)],
    }
    screen_dir = tmp_path / "screen"
    run_comparison(
        ComparisonConfig(
            baseline_rollouts_jsonl_fpath=_score_run(tmp_path, "screen-base", 10),
            maximize="score",
            output_dirpath=str(screen_dir),
            **inputs,
        ),
        "gym eval compare",
    )
    latest.unlink()
    latest.symlink_to(fresh.parent, target_is_directory=True)
    screening_alias = tmp_path / "latest-screening"
    screening_alias.symlink_to(screen_dir, target_is_directory=True)
    confirmation = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=_score_run(tmp_path, "fresh-base", 10),
        screening_report=screening_alias / "compare_report.json",
        output_dirpath=str(tmp_path / "confirm"),
        **inputs,
    )
    return confirmation, original, original_aggregate


def test_confirmation_accepts_fresh_targets_of_moved_symlink(tmp_path: Path, moved_latest) -> None:
    config, _, _ = moved_latest
    result, _ = run_comparison(config, "gym eval compare")
    assert result.confirmation.screening_delta == 2
    assert result.confirmation.confirmation_delta == 4
    screening_report = tmp_path / "latest-screening" / "compare_report.json"
    assert result.confirmation.screening_report == screening_report
    screening = orjson.loads(screening_report.read_bytes())
    confirmation = orjson.loads((Path(config.output_dirpath) / "compare_report.json").read_bytes())
    rollout = str(tmp_path / "latest" / "rollouts.jsonl")
    aggregate = str(tmp_path / "latest" / "custom.json")
    for report in (screening, confirmation):
        candidate = report["candidates"][0]
        assert candidate["label"] == "latest"
        assert candidate["rollouts_jsonl_fpath"] == rollout
        assert candidate["aggregate_metrics_fpath"] == aggregate
    ranked = screening["selection"]["candidates"][0]
    assert ranked["run_paths"] == [rollout]
    assert ranked["aggregate_metrics_paths"] == [aggregate]


@pytest.mark.parametrize("reuse_rollout", [True, False], ids=["rollout", "aggregate"])
def test_confirmation_rejects_original_target_after_symlink_moves(
    tmp_path: Path, moved_latest, reuse_rollout: bool
) -> None:
    config, original, original_aggregate = moved_latest
    independent = Path(_score_run(tmp_path, "independent", 15))
    rollout = original if reuse_rollout else independent
    aggregate = aggregate_metrics_path_for(independent) if reuse_rollout else original_aggregate
    config = config.model_copy(
        update={
            "candidate_rollouts_jsonl_fpaths": [str(rollout)],
            "candidate_aggregate_metrics_fpaths": [str(aggregate)],
        }
    )
    with pytest.raises(ConfigError, match="reuses screening input") as error:
        run_comparison(config, "gym eval compare")
    assert str(rollout if reuse_rollout else aggregate) in str(error.value)


def test_confirmation_output_cannot_overwrite_original_screening_aggregate(tmp_path: Path, moved_latest) -> None:
    config, _, target = moved_latest
    output = Path(config.output_dirpath)
    output.mkdir()
    before = target.read_bytes()
    (output / "compare_report.json").symlink_to(target)
    # Use independent fresh inputs so the output guard is the only possible rejection.
    independent = _score_run(tmp_path, "independent", 15)
    config = config.model_copy(
        update={"candidate_rollouts_jsonl_fpaths": [independent], "candidate_aggregate_metrics_fpaths": None}
    )
    with pytest.raises(ConfigError, match="overwrite"):
        run_comparison(config, "gym eval compare")
    assert target.read_bytes() == before
    assert not (output / "compare_report.md").exists()


@pytest.mark.parametrize("recorded_paths", [True, False], ids=["with-recorded-paths", "without-recorded-paths"])
def test_confirmation_rejects_reuse_of_unreported_competitor_aggregate(tmp_path: Path, recorded_paths: bool) -> None:
    screen = _screen(tmp_path)
    if not recorded_paths:
        report = orjson.loads(screen.read_bytes())
        del report["resolved_input_paths"]
        screen.write_bytes(orjson.dumps(report))
    # Winner-only screening metadata retains the losing candidate even though its table is absent.
    alias = tmp_path / "alias.json"
    alias.symlink_to(aggregate_metrics_path_for(tmp_path / "screen-other" / "rollouts.jsonl"))
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=_score_run(tmp_path, "base", 10),
        candidate_rollouts_jsonl_fpaths=[_score_run(tmp_path, "fresh", 9)],
        candidate_aggregate_metrics_fpaths=[str(alias)],
        screening_report=screen,
        candidate_agent_names=["other"],
    )
    with pytest.raises(ConfigError, match="Confirmation reuses screening input"):
        run_comparison(config, "gym eval compare")


def test_confirmation_rejects_same_fresh_run_on_both_sides(tmp_path):
    fresh_run = _score_run(tmp_path, "fresh", 10)
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=fresh_run,
        candidate_rollouts_jsonl_fpaths=[fresh_run],
        screening_report=_screen(tmp_path),
    )
    with pytest.raises(ConfigError, match=r"reused by baseline\[0\] and candidate\[0\]"):
        run_comparison(config, "gym eval compare")


def test_confirmation_protects_screening_report_from_overwrite(tmp_path: Path, moved_latest) -> None:
    config, _, _ = moved_latest
    screen = tmp_path / "screen" / "compare_report.json"
    original = screen.read_bytes()
    config = config.model_copy(update={"output_dirpath": str(screen.parent)})
    with pytest.raises(ConfigError, match="overwrite"):
        run_comparison(config, "gym eval compare")
    assert screen.read_bytes() == original


@pytest.mark.parametrize("invalid", ["ordinary-report", "missing-confirmation-metric"])
def test_confirmation_requires_a_selection_and_shared_metric(tmp_path, invalid):
    base = str(_write_run(tmp_path, "base", [_entry()]))
    candidate = str(_write_run(tmp_path, "candidate", [_entry()]))
    inputs = dict(baseline_rollouts_jsonl_fpath=base, candidate_rollouts_jsonl_fpaths=[candidate])
    if invalid == "ordinary-report":
        output = tmp_path / "ordinary"
        run_comparison(ComparisonConfig(**inputs, output_dirpath=str(output)), "gym eval compare")
        screen = output / "compare_report.json"
        ordinary_report = orjson.loads(screen.read_bytes())
        assert "confirmation" not in ordinary_report
        assert "resolved_input_paths" not in ordinary_report
        message = r"(?i)(selection|selected)"
    else:
        screen = _screen(tmp_path)
        message = "score"
    with pytest.raises(ConfigError, match=message):
        run_comparison(ComparisonConfig(**inputs, screening_report=screen), "gym eval compare")


def test_confirmation_requires_one_fixed_checkpoint():
    with pytest.raises(ValueError, match="--screening-report confirms one fixed candidate"):
        ComparisonConfig(
            baseline_rollouts_jsonl_fpath="base", candidate_rollouts_jsonl_fpaths=["a", "b"], screening_report="screen"
        )
