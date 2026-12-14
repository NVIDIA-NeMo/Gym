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


def test_confirmation_rejects_reuse_of_unreported_competitor_aggregate(tmp_path):
    screen = _screen(tmp_path)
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


def test_confirmation_protects_screening_report_from_overwrite(tmp_path):
    screen = _screen(tmp_path)
    original = screen.read_bytes()
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=_score_run(tmp_path, "base", 10),
        candidate_rollouts_jsonl_fpaths=[_score_run(tmp_path, "fresh", 9)],
        output_dirpath=str(screen.parent),
        screening_report=screen,
    )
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
        assert "confirmation" not in orjson.loads(screen.read_bytes())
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
