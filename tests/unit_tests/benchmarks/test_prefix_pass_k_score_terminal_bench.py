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
import json
import sys

import pytest

from benchmarks.prefix_pass_k import score_terminal_bench as score


def _stats(point, **extra):
    return json.dumps({"prefix_pass_k_id": {"task_id": "t", "point": point}, **extra})


def _rollouts(path, outcomes):
    """outcomes: {point: [reward or None for masked, ...]} for task `t`, as Gym writes rollouts: the agent's account
    in `response.metadata.prefix_pass_k`, the row's block not echoed."""
    with open(path, "w") as out:
        for point, rewards in outcomes.items():
            for reward in rewards:
                row = {"response": {"metadata": {"prefix_pass_k": _stats(point)}}, "reward": reward or 0.0}
                if reward is None:
                    row["mask_sample"] = True
                out.write(json.dumps(row) + "\n")
    return str(path)


def _score(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["score_terminal_bench", *args, "--json"])
    score.main()
    return json.loads(capsys.readouterr().out)


def test_an_unsupported_k_is_insufficient_not_relabelled(tmp_path, monkeypatch, capsys):
    # 8 graded rollouts on one point, 7 on the other (one masked).
    path = _rollouts(tmp_path / "r.jsonl", {"t@t1": [1, 0] * 4, "t@t2": [0] * 7 + [None]})
    result = _score(monkeypatch, capsys, path, "-k", "1", "8", "16")
    assert result["pass@1"] == pytest.approx(25.0)
    assert result["pass@8"] is None and result["pass@16"] is None
    assert result["pass@8_insufficient"] == "1 of 2 points have fewer than 8 graded rollouts"


def test_clip_k_reproduces_the_reference_convention(tmp_path, monkeypatch, capsys):
    path = _rollouts(tmp_path / "r.jsonl", {"t@t1": [1, 0] * 4, "t@t2": [0] * 7 + [None]})
    result = _score(monkeypatch, capsys, path, "-k", "8", "--clip-k")
    # pass@8 on t1 is 1 (four passes in eight); t2, at pass@7, never passes.
    assert result["pass@8"] == pytest.approx(50.0)


def test_clip_k_does_not_go_above_the_run_k(tmp_path, monkeypatch, capsys):
    # A K=8 run: clipping pass@16 to pass@8 everywhere would relabel pass@8.
    path = _rollouts(tmp_path / "r.jsonl", {"t@t1": [1, 0] * 4, "t@t2": [0] * 7 + [None]})
    result = _score(monkeypatch, capsys, path, "-k", "16", "--clip-k")
    assert result["pass@16"] is None
    assert result["pass@16_insufficient"] == "no point has 16 graded rollouts (at most 8); run K >= 16"


def test_a_point_with_every_rollout_masked_is_listed(tmp_path, monkeypatch, capsys):
    path = _rollouts(tmp_path / "r.jsonl", {"t@t1": [1, 1], "t@t2": [None, None]})
    result = _score(monkeypatch, capsys, path, "-k", "1")
    assert (result["points"], result["points_without_graded_rollouts"]) == (1, ["t@t2"])


def test_pass_at_k_refuses_more_than_n():
    assert score.pass_at_k(8, 4, 8) == 1.0
    with pytest.raises(ValueError):
        score.pass_at_k(7, 0, 8)


def test_the_point_comes_from_the_row_block_when_echoed_and_diagnostics_from_the_agent(tmp_path, monkeypatch, capsys):
    stats = _stats("ignored", forwards=4, unparsed_forwards=1, bg_wait={"waited_s": 12.0, "status": "quiet"})
    rows = [
        {"prefix_pass_k": {"task_id": "u", "point": "u@t3"}, "response": {"metadata": {"prefix_pass_k": stats}}},
        {"prefix_pass_k": {"task_id": "u", "point": "u@t3"}, "reward": 1.0},
    ]
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = _score(monkeypatch, capsys, str(path), "-k", "1")
    assert (result["points"], result["pass@1"]) == (1, pytest.approx(50.0))
    assert result["grade_wait"]["median_s"] == 12.0
    assert result["unparsed_forward_share"] == pytest.approx(0.25)


def test_a_rollout_without_a_point_fails(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps({"reward": 1.0}) + "\n")
    with pytest.raises(ValueError):
        score.load([str(path)])
