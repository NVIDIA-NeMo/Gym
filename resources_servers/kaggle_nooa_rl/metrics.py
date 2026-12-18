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
"""Scorers for the canonical metric names in scripts/score_validation_against_leaderboard.py.

score(metric, truth, pred, targets) takes two DataFrames of strings aligned row by row and
returns a float in the metric's own direction (meta.json is_max says which way is better).
Several target columns: label metrics are averaged over columns; log_loss treats the columns
as one probability matrix. Numeric metrics skip rows whose true value is blank.
Unsupported metrics raise UnsupportedMetric.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn import metrics as skm


class UnsupportedMetric(Exception):
    pass


CURRENCY = re.compile(r"^\$[\d,]+(\.\d+)?$")
BOOLEAN = [
    ("true", "false"),
    ("yes", "no"),
    ("y", "n"),
    ("sim", "não"),
    ("sim", "nao"),
    ("si", "no"),
    ("sí", "no"),
    (">50k", "<=50k"),
    ("s", "b"),
    ("rich", "poor"),
]  # (positive, negative)
MISSING = {"", "na", "nan", "null", "none"}  # truth rows with these values are not scored


def labelled(column: pd.Series) -> np.ndarray:
    return (~column.astype(str).str.strip().str.lower().isin(MISSING)).to_numpy()


def as_float(column: pd.Series) -> np.ndarray:
    text = column.astype(str).str.strip()
    if text.str.match(CURRENCY).all():  # "$1,234.5"
        column = text.str.replace(r"[$,]", "", regex=True)
    values = pd.to_numeric(column, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("non-finite prediction")
    return values


def as_label(column: pd.Series) -> np.ndarray:
    """Labels as strings, with numeric spellings unified ("1" == "1.0")."""
    numeric = pd.to_numeric(column, errors="coerce")
    if numeric.notna().all():
        return np.array([repr(float(v)) for v in numeric])
    text = column.astype(str).str.strip()
    lower = text.str.lower()
    for pos, neg in BOOLEAN:  # TRUE/True/yes/sim all mean 1.0
        if set(lower) <= {pos, neg}:
            return np.where(lower == pos, repr(1.0), repr(0.0))
    return text.to_numpy()


def label_pair(truth: pd.Series, pred: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Truth and predicted labels spelled one way: numbers as "1.0" ("1" == "1.0"; whole numbers
    stay numeric so classes keep their order), and a boolean pair in the truth (yes/no,
    TRUE/FALSE, ...) as 1.0/0.0 on both sides. The truth alone picks the pair, so a constant
    "no" means the same thing in the truth and in the prediction."""
    t, p = truth.astype(str).str.strip(), pred.astype(str).str.strip()
    tn, pn = pd.to_numeric(t, errors="coerce"), pd.to_numeric(p, errors="coerce")
    if tn.notna().all() and pn.notna().all():
        tf, pf = tn.to_numpy(dtype=float), pn.to_numpy(dtype=float)
        if (tf % 1 == 0).all() and (pf % 1 == 0).all():  # finite whole numbers
            return tf, pf
    t = t.where(tn.isna(), tn.astype(float).astype(str))
    p = p.where(pn.isna(), pn.astype(float).astype(str))
    for pos, neg in BOOLEAN:
        if set(t.str.lower()) <= {pos, neg}:
            spelled = {pos: repr(1.0), neg: repr(0.0)}
            t, p = (s.str.lower().map(spelled).fillna(s) for s in (t, p))
            break
    return t.to_numpy(), p.to_numpy()


def _binary_pos(truth: np.ndarray):
    values = set(truth)
    for pos in (1.0, repr(1.0), "1", "True", "true", "yes", "Yes"):
        if pos in values and len(values) <= 2:
            return pos
    return None


def _probability(t: pd.Series, p: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(truth is positive, predicted probability of the positive class) over labelled rows.
    Hard labels spelled like the truth ("Yes"/"No") count as probabilities 1/0."""
    keep = labelled(t)
    t, p = t[keep], p[keep]
    labels, preds = label_pair(t, p)
    pos = _binary_pos(labels)
    if pos is None:
        raise UnsupportedMetric("needs a binary target per column")
    try:
        scores = as_float(p)
    except ValueError:
        if not set(preds) <= set(labels):
            raise
        scores = (preds == pos).astype(float)
    return labels == pos, scores


def _f1_like(fn, t: np.ndarray, p: np.ndarray, average: str | None) -> float:
    if average is None:
        pos = _binary_pos(t)
        if pos is not None:
            return fn(t, p, pos_label=pos, average="binary", zero_division=0)
        average = "macro"
    return fn(t, p, average=average, zero_division=0)


def _apk(actual: list[str], predicted: list[str], k: int) -> float:
    predicted = predicted[:k]
    hits, total = 0, 0.0
    for i, item in enumerate(predicted):
        if item in actual and item not in predicted[:i]:
            hits += 1
            total += hits / (i + 1)
    return total / min(len(actual), k) if actual else 0.0


def _ndcg(actual: list[str], predicted: list[str], k: int) -> float:
    # A repeated item earns gain only at its first rank (as in _apk), so repeats cannot exceed 1.
    gains = [
        1.0 / math.log2(i + 2) for i, item in enumerate(predicted[:k]) if item in actual and item not in predicted[:i]
    ]
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(set(actual)), k)))
    return sum(gains) / ideal if ideal else 0.0


def _recall_k(actual: list[str], predicted: list[str], k: int) -> float:
    return len(set(actual) & set(predicted[:k])) / len(set(actual)) if actual else 0.0


def _precision_k(actual: list[str], predicted: list[str], k: int) -> float:
    return len(set(actual) & set(predicted[:k])) / k


def _best_error_k(actual: list[str], predicted: list[str], k: int) -> float:
    return 0.0 if set(actual) & set(predicted[:k]) else 1.0


def _items(value: str) -> list[str]:
    """A ranked list: a JSON list ('["a", "b"]'), a bracketed list ("[1 2]") or space-separated items."""
    value = str(value).strip()
    if value.startswith("["):
        try:
            return [str(x) for x in json.loads(value)]
        except ValueError:
            return [x.strip("'\"") for x in value.strip("[]").replace(",", " ").split()]
    return value.split()


def _rank_metric(fn, t: pd.Series, p: pd.Series, k: int | None = None) -> float:
    actual = [_items(v) for v in t]
    predicted = [_items(v) for v in p]
    k = k or max(1, max(len(x) for x in predicted))
    return float(np.mean([fn(a, b, k) for a, b in zip(actual, predicted)]))


def _jaccard_words(t: pd.Series, p: pd.Series) -> float:
    def one(a: str, b: str) -> float:
        a, b = set(str(a).lower().split()), set(str(b).lower().split())
        return 1.0 if not a and not b else len(a & b) / len(a | b)

    return float(np.mean([one(a, b) for a, b in zip(t, p)]))


def _micro_f1_sets(t: np.ndarray, p: np.ndarray) -> float:
    """Micro F1 over space-separated label sets (Kaggle F-Score Beta (Micro), beta=1)."""
    tp = fp = fn = 0
    for a, b in zip(t, p):
        a, b = set(str(a).split()), set(str(b).split())
        tp, fp, fn = tp + len(a & b), fp + len(b - a), fn + len(a - b)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def _levenshtein(a: str, b: str) -> int:
    """Character edit distance; one numpy pass per character of a."""
    if not a or not b:
        return len(a) + len(b)
    codes = np.array([ord(c) for c in b])
    steps = np.arange(len(b) + 1)
    row = steps
    for char in a:
        new = np.empty_like(row)
        new[0] = row[0] + 1
        new[1:] = np.minimum(row[:-1] + (codes != ord(char)), row[1:] + 1)
        row = np.minimum.accumulate(new - steps) + steps  # insertions
    return int(row[-1])


def _levenshtein_mean(t: pd.Series, p: pd.Series) -> float:
    return float(np.mean([_levenshtein(str(a), str(b)) for a, b in zip(t, p)]))


def _gini(t: np.ndarray, p: np.ndarray) -> float:
    order = np.lexsort((np.arange(len(p)), -p))  # by prediction, descending, ties by row
    cum = np.cumsum(t[order]) / t.sum()
    return cum.sum() / len(t) - (len(t) + 1) / (2 * len(t))


def _capped_binomial_deviance(t: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 0.01, 0.99)
    return float(-np.mean(t * np.log10(p) + (1 - t) * np.log10(1 - p)))


def _rmspe(t: np.ndarray, p: np.ndarray) -> float:
    mask = t != 0
    return math.sqrt(np.mean(((t[mask] - p[mask]) / t[mask]) ** 2)) if mask.any() else 0.0


def _run_numbers(rle: str) -> list[tuple[int, int]]:
    """Pairs of non-negative integers ("12.0 3" too); anything else is an invalid mask (ValueError)."""
    values = [float(x) for x in str(rle).split()]
    if len(values) % 2 or any(not math.isfinite(v) or v < 0 or v != int(v) for v in values):
        raise ValueError("run-length mask needs pairs of non-negative integers")
    numbers = [int(v) for v in values]
    return list(zip(numbers[::2], numbers[1::2]))


def _merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Union of half-open [start, end) intervals, sorted and disjoint."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(iv for iv in intervals if iv[1] > iv[0]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _pixels(rle: str) -> list[tuple[int, int]]:
    """The mask of a "start length ..." run-length code, as disjoint pixel intervals (never expanded)."""
    return _merge([(start, start + length) for start, length in _run_numbers(rle)])


def _value_runs(rle: str) -> list[tuple[int, int]]:
    """Pixels set to 1 in a full-image run-length code of "value count" pairs ("0 5 1 3 0 2")."""
    on, position = [], 0
    for value, count in _run_numbers(rle):
        if value > 0:
            on.append((position, position + count))
        position += count
    return _merge(on)


def _size(mask: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in mask)


def _overlap(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _mask_dice(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> float:
    both = _size(a) + _size(b)
    return 2 * _overlap(a, b) / both if both else 1.0


def _dice_value_runs(t: pd.Series, p: pd.Series) -> float:
    """Mean per-row dice of "value count" run-length masks, empty vs empty = 1."""
    return float(np.mean([_mask_dice(_value_runs(x), _value_runs(y)) for x, y in zip(t, p)]))


def _dice(t: pd.Series, p: pd.Series) -> float:
    """Kaggle Dice: mean per-row dice of RLE masks ("start length ..."), empty vs empty = 1.
    A 0/1 value per row (one pixel per row) is scored as one global mask."""
    if t.str.strip().isin(["0", "1"]).all():
        a, b = as_float(t) > 0.5, as_float(p) > 0.5
        return 2 * (a & b).sum() / (a.sum() + b.sum()) if a.any() or b.any() else 1.0
    return float(np.mean([_mask_dice(_pixels(x), _pixels(y)) for x, y in zip(t, p)]))


_TOKEN = re.compile(r"[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff]|\w+|[^\w\s]")


def _bleu(t: pd.Series, p: pd.Series) -> float:
    """Corpus BLEU-4 in 0..100 (sacreBLEU style: exp smoothing; CJK split per character)."""
    match, total, ref_len, hyp_len = np.zeros(4), np.zeros(4), 0, 0
    for ref, hyp in zip(t, p):
        r, h = _TOKEN.findall(str(ref)), _TOKEN.findall(str(hyp))
        ref_len, hyp_len = ref_len + len(r), hyp_len + len(h)
        for n in range(1, 5):
            grams = Counter(tuple(h[i : i + n]) for i in range(len(h) - n + 1))
            ref_grams = Counter(tuple(r[i : i + n]) for i in range(len(r) - n + 1))
            match[n - 1] += sum((grams & ref_grams).values())
            total[n - 1] += max(len(h) - n + 1, 0)
    if not total.all():
        return 0.0
    smooth, logs = 1.0, []
    for m, n in zip(match, total):
        if m == 0:
            smooth *= 2
            m = 1 / smooth
        logs.append(math.log(m / n))
    penalty = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return 100 * penalty * math.exp(np.mean(logs))


def _answer(value: str) -> str:
    try:
        return repr(float(value))
    except ValueError:
        return str(value).strip().lower()


def _accuracy_multiple(t: pd.Series, p: pd.Series) -> float:
    """Right if the prediction equals the answer or any of its comma-separated options."""

    def right(a: str, b: str) -> bool:
        options = [a, *str(a).strip("[] ").split(",")]
        return _answer(b) in {_answer(o) for o in options}

    return float(np.mean([right(a, b) for a, b in zip(t, p)]))


def _haversine(truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str]) -> float:
    """Mean great-circle distance in km; target columns named lat* and lon*/lng*."""
    lat = next(c for c in targets if c.lower().startswith("lat"))
    lon = next(c for c in targets if c.lower().startswith(("lon", "lng")))
    lat1, lon1 = np.radians(as_float(truth[lat])), np.radians(as_float(truth[lon]))
    lat2, lon2 = np.radians(as_float(pred[lat])), np.radians(as_float(pred[lon]))
    h = np.sin((lat2 - lat1) / 2) ** 2
    h += np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(np.mean(2 * 6371.0 * np.arcsin(np.sqrt(h))))


def _vectors(column: pd.Series) -> np.ndarray:
    return np.array([np.array(str(v).strip("[] ").split(","), dtype=float) for v in column])


def _cosine(truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str]) -> float:
    """Mean row cosine similarity of comma-separated vectors; text targets are not scored."""
    sims = []
    for c in targets:
        try:
            a = _vectors(truth[c])
        except ValueError:
            continue
        b = _vectors(pred[c])
        norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        sims.append(np.mean(np.sum(a * b, 1) / norms))
    return float(np.mean(sims))


GROUP_COLUMN = "_group"  # private answers column: the query each row belongs to (grouped NDCG)


def _ndcg_grouped(truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str], k: int = 10) -> float:
    """Mean NDCG@10 per query of a per-row relevance score; ties count as random order.
    Queries with one row or no relevant row are skipped."""
    t, p = as_float(truth[targets[0]]), as_float(pred[targets[0]])
    scores = [
        skm.ndcg_score([t[rows]], [p[rows]], k=k)
        for rows in truth.groupby(GROUP_COLUMN).indices.values()
        if len(rows) > 1 and t[rows].max() > 0
    ]
    return float(np.mean(scores))


def _observed(truth: pd.DataFrame, targets: list[str]) -> np.ndarray:
    """Interval/quantile answers repeat the observed value in every target column."""
    y = as_float(truth[targets[0]])
    if any((as_float(truth[c]) != y).any() for c in targets):
        raise ValueError("answers must repeat the observed value in every target column")
    return y


def _crps_quantile(truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str]) -> float:
    """CRPS approximated by twice the mean pinball loss; column names are the quantile levels."""
    y = _observed(truth, targets)
    losses = [
        np.mean(np.maximum(float(c) * (y - q), (float(c) - 1) * (y - q)))
        for c, q in ((c, as_float(pred[c])) for c in targets)
    ]
    return float(2 * np.mean(losses))


def _winkler(truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str], alpha: float = 0.1) -> float:
    """Mean Winkler score of a (1 - alpha) prediction interval from two bound columns."""
    y = _observed(truth, targets)
    a, b = as_float(pred[targets[0]]), as_float(pred[targets[1]])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    return float(np.mean(hi - lo + 2 / alpha * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))))


def _per_column(fn, truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str]) -> float:
    return float(np.mean([fn(truth[c], pred[c]) for c in targets]))


def _num(fn):
    def scored(t: pd.Series, p: pd.Series) -> float:
        keep = labelled(t)
        return fn(as_float(t[keep]), as_float(p[keep]))

    return scored


def _lab(fn):
    return lambda t, p: fn(*label_pair(t, p))


def _rmsle(t: np.ndarray, p: np.ndarray) -> float:
    if (p < -1).any() or (t < -1).any():
        raise ValueError("rmsle needs values > -1")
    return math.sqrt(skm.mean_squared_log_error(t, p))


def _mape(t: np.ndarray, p: np.ndarray) -> float:
    mask = t != 0
    return float(np.mean(np.abs((t[mask] - p[mask]) / t[mask]))) * 100 if mask.any() else 0.0


def _smape(t: np.ndarray, p: np.ndarray) -> float:
    denom = np.abs(t) + np.abs(p)
    ratio = np.where(denom == 0, 0.0, 2 * np.abs(p - t) / np.where(denom == 0, 1, denom))
    return float(np.mean(ratio)) * 100


def _auc(t: pd.Series, p: pd.Series) -> float:
    return skm.roc_auc_score(*_probability(t, p))


def _ap(t: pd.Series, p: pd.Series) -> float:
    return skm.average_precision_score(*_probability(t, p))


def _corr(method: str):
    def fn(t: pd.Series, p: pd.Series) -> float:
        a, b = pd.Series(as_float(t)), pd.Series(as_float(p))
        if method == "spearman":
            a, b = a.rank(), b.rank()
        value = a.corr(b)
        return 0.0 if not np.isfinite(value) else float(value)

    return fn


def _log_loss(truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str]) -> float:
    if len(targets) == 1:  # one column: probability of the positive class
        y, p = _probability(truth[targets[0]], pred[targets[0]])
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    probs = np.clip(np.column_stack([as_float(pred[c]) for c in targets]), 1e-15, 1 - 1e-15)
    onehot = np.column_stack([as_label(truth[c]).astype(float) for c in targets])  # 1/0 or True/False
    probs = probs / probs.sum(axis=1, keepdims=True)
    return float(-np.mean(np.sum(onehot * np.log(probs), axis=1)))


LABEL = {
    "accuracy": _lab(skm.accuracy_score),
    "balanced_accuracy": _lab(skm.balanced_accuracy_score),
    "f1": _lab(lambda t, p: _f1_like(skm.f1_score, t, p, None)),
    "macro_f1": _lab(lambda t, p: _f1_like(skm.f1_score, t, p, "macro")),
    "micro_f1": _lab(lambda t, p: _f1_like(skm.f1_score, t, p, "micro")),
    "weighted_f1": _lab(lambda t, p: _f1_like(skm.f1_score, t, p, "weighted")),
    "precision": _lab(lambda t, p: _f1_like(skm.precision_score, t, p, None)),
    "recall": _lab(lambda t, p: _f1_like(skm.recall_score, t, p, None)),
    "matthews_correlation_coefficient": _lab(skm.matthews_corrcoef),
    "quadratic_weighted_kappa": _lab(lambda t, p: skm.cohen_kappa_score(t, p, weights="quadratic")),
    "rmse": _num(lambda t, p: math.sqrt(skm.mean_squared_error(t, p))),
    "mean_squared_error": _num(skm.mean_squared_error),
    "mean_absolute_error": _num(skm.mean_absolute_error),
    "rmsle": _num(_rmsle),
    "mape": _num(_mape),
    "smape": _num(_smape),
    "r2": _num(skm.r2_score),
    "pearson": _corr("pearson"),
    "correlation": _corr("pearson"),
    "spearman": _corr("spearman"),
    "roc_auc": _auc,
    "average_precision": _ap,
    "map_at_k": lambda t, p: _rank_metric(_apk, t, p),
    "ndcg": lambda t, p: _rank_metric(_ndcg, t, p),
    "jaccard": _jaccard_words,
    "cohen_kappa": _lab(skm.cohen_kappa_score),
    "adjusted_rand": _lab(skm.adjusted_rand_score),
    "fbeta_micro": _lab(_micro_f1_sets),
    "msle": _num(skm.mean_squared_log_error),
    "rmspe": _num(_rmspe),
    "brier": _num(lambda t, p: float(np.mean((p - t) ** 2))),
    "capped_binomial_deviance": _num(_capped_binomial_deviance),
    "normalized_gini": _num(lambda t, p: _gini(t, p) / _gini(t, t)),
    "levenshtein_mean": _levenshtein_mean,
    "dice": _dice,
    "dice_value_runs": _dice_value_runs,
    "bleu": _bleu,
    "accuracy_multiple_correct": _accuracy_multiple,
    "precision_at_k": lambda t, p: _rank_metric(_precision_k, t, p),
    "recall_at_3": lambda t, p: _rank_metric(_recall_k, t, p, 3),
    "mean_best_error_at_3": lambda t, p: _rank_metric(_best_error_k, t, p, 3),
}
MATRIX = {
    "log_loss": _log_loss,
    "cross_entropy": _log_loss,
    "haversine": _haversine,
    "cosine_similarity": _cosine,
    "ndcg_grouped": _ndcg_grouped,
    "crps_quantile": _crps_quantile,
    "winkler": _winkler,
}
SUPPORTED = set(LABEL) | set(MATRIX)


def score(metric: str | None, truth: pd.DataFrame, pred: pd.DataFrame, targets: list[str]) -> float:
    if metric in MATRIX:
        return MATRIX[metric](truth, pred, targets)
    if metric in LABEL:
        return _per_column(LABEL[metric], truth, pred, targets)
    raise UnsupportedMetric(f"no scorer for metric {metric!r}")
