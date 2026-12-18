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
import math

import pandas as pd
import pytest

from resources_servers.kaggle_nooa_rl.metrics import score


def frame(**columns: list) -> pd.DataFrame:
    return pd.DataFrame({k: [str(v) for v in vals] for k, vals in columns.items()})


def one(metric: str, truth: list, pred: list) -> float:
    return score(metric, frame(y=truth), frame(y=pred), ["y"])


def test_ndcg_grouped_scores_each_query() -> None:
    truth = frame(y=[3, 0, 1, 0, 0, 0], _group=["a", "a", "a", "b", "b", "c"])
    perfect = frame(y=[0.9, 0.1, 0.5, 0.3, 0.2, 0.0])
    assert score("ndcg_grouped", truth, perfect, ["y"]) == pytest.approx(1.0)  # b: no relevant row
    worst = frame(y=[0.1, 0.9, 0.5, 0, 0, 0])
    assert score("ndcg_grouped", truth, worst, ["y"]) < 1.0


def test_crps_quantile_is_twice_the_mean_pinball_loss() -> None:
    truth = frame(**{"0.1": [10, 10], "0.9": [10, 10]})
    pred = frame(**{"0.1": [8, 12], "0.9": [12, 12]})
    # 0.1 column: losses 0.2, 1.8 -> 1.0; 0.9 column: 0.2, 0.2 -> 0.2
    assert score("crps_quantile", truth, pred, ["0.1", "0.9"]) == pytest.approx(2 * (1.0 + 0.2) / 2)


def test_winkler_adds_a_miss_penalty() -> None:
    truth = frame(lo=[5, 5], hi=[5, 5])
    pred = frame(lo=[4, 6], hi=[6, 7])  # row 1 covers (width 2); row 2 misses by 1: 1 + 20
    assert score("winkler", truth, pred, ["lo", "hi"]) == pytest.approx((2 + 21) / 2)


def test_dice_value_runs() -> None:
    # "0 2 1 2" = pixels 2, 3 on; "1 3" = pixels 0, 1, 2 on -> 2*1/5; empty vs empty -> 1
    assert one("dice_value_runs", ["0 2 1 2", "0 4"], ["1 3 0 1", "0 4"]) == pytest.approx((0.4 + 1) / 2)


def test_numeric_truth_with_na_and_currency() -> None:
    assert one("rmse", [1, "NA", 3], [2, 100, 3]) == pytest.approx(math.sqrt(0.5))
    assert one("mean_squared_error", ["$1,000.00", "$2.50"], [1000, 2.5]) == 0.0


def test_auc_accepts_hard_labels_spelled_like_the_truth() -> None:
    assert one("roc_auc", ["Yes", "No", "No", "Yes"], ["Yes", "No", "No", "Yes"]) == 1.0
    assert one("roc_auc", ["Yes", "No", "No", "Yes"], [0.9, 0.2, 0.1, 0.8]) == 1.0
    with pytest.raises(ValueError):
        one("roc_auc", ["Yes", "No"], ["maybe", "No"])


def test_the_truth_picks_the_boolean_spelling() -> None:
    # "no" is a class name here, not False: a constant "no" must match the truth "no".
    assert one("accuracy", ["no", "no", "maybe"], ["no", "no", "no"]) == pytest.approx(2 / 3)
    assert one("f1", ["TRUE", "FALSE"], ["1", "0"]) == 1.0


def test_fractional_class_labels() -> None:
    assert one("accuracy", ["0.5", "1.5", "2"], ["0.5", "1.5", "2.0"]) == 1.0
