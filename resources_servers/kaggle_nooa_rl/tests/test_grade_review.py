# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grader regressions: duplicate ranked items, equivalent numeric spellings, oversized inputs."""

import hashlib
import json
import time
import tracemalloc
from pathlib import Path

import pandas as pd
import pytest

from resources_servers.kaggle_nooa_rl.grade import file_value, grade, submission_limit
from resources_servers.kaggle_nooa_rl.metrics import score
from resources_servers.kaggle_nooa_rl.tests.test_app import (
    IDS,
    TRUTH,
    add_task,
    make_client,
    sandboxes,  # noqa: F401 (fixture)
    seed_body,
    submission,
)
from resources_servers.kaggle_nooa_rl.verifier_fixture import WORKDIR, HostSandbox


def task(
    root: Path, name: str, metric: str, ids: list[str], truth: list[str], anchors=(0.0, 1.0), is_max=True
) -> Path:
    path = root / name
    path.mkdir(parents=True)
    (path / "answers.csv").write_text("id,y\n" + "".join(f"{i},{y}\n" for i, y in zip(ids, truth)))
    meta = {"id_column": "id", "targets": ["y"], "metric": metric, "is_max": is_max}
    (path / "meta.json").write_text(json.dumps(meta))
    (path / "anchors.json").write_text(json.dumps({"z_triv": anchors[0], "z_ref": anchors[1]}))
    return path


def write(path: Path, ids: list[str], preds: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("id,y\n" + "".join(f'{i},"{p}"\n' for i, p in zip(ids, preds)))
    return path


# ---- #4: repeated relevant items


def test_ndcg_counts_a_repeated_item_once() -> None:
    truth, perfect = pd.DataFrame({"y": ["a b"]}), pd.DataFrame({"y": ["a b"]})
    assert score("ndcg", truth, perfect, ["y"]) == pytest.approx(1.0)
    for dup in ("a a", "b b", "a a b b", "a b a b"):
        assert score("ndcg", truth, pd.DataFrame({"y": [dup]}), ["y"]) <= 1.0 + 1e-12
    # A repeat keeps the first occurrence's rank: "a a b" ranks b third.
    assert score("ndcg", truth, pd.DataFrame({"y": ["a a b"]}), ["y"]) < 1.0
    # Unique rankings keep their scores.
    assert score("ndcg", truth, pd.DataFrame({"y": ["b a"]}), ["y"]) == pytest.approx(1.0)
    assert score("ndcg", truth, pd.DataFrame({"y": ["c a"]}), ["y"]) == pytest.approx(
        (1 / 1.584962500721156) / 1.6309297535714575
    )


def test_duplicate_only_edit_earns_no_reward_over_http(tmp_path: Path, sandboxes: list[HostSandbox]) -> None:
    ids = ["q1", "q2"]
    private = tmp_path / "private"
    task(private, "rank", "ndcg", ids, ["a b", "c d"])
    perfect = write(tmp_path / "perfect.csv", ids, ["a b", "c d"])
    dup = write(tmp_path / "dup.csv", ids, ["a a b b", "c c d d"])
    perfect_value = file_value(grade(perfect, private / "rank"))
    dup_grade = grade(dup, private / "rank")
    assert dup_grade.q <= 1.0 + 1e-12
    assert file_value(dup_grade) - perfect_value <= 1e-12  # the reward of the edit

    add_task(tmp_path / "bank", "rank", metric="ndcg", truth=["a b", "c d"])
    client = make_client(tmp_path / "bank")
    cookies = client.post("/seed_session", json=seed_body(task_id="rank")).cookies
    write(submission(sandboxes[0]), ["r0", "r1"], ["a b", "c d"])
    perfect_q = client.post("/grade_submission", cookies=cookies).json()["q"]
    write(submission(sandboxes[0]), ["r0", "r1"], ["a a b b", "c c d d"])
    graded = client.post("/grade_submission", cookies=cookies).json()
    assert graded["status"] == "credit" and graded["q"] <= perfect_q + 1e-12


# ---- #5: equivalent numeric spellings


def test_equivalent_numeric_spellings_get_the_same_grade(tmp_path: Path) -> None:
    ids = ["r0", "r1", "r2", "r3"]
    private = tmp_path / "private"
    brier = task(private, "brier", "brier", ids, ["0", "1", "0", "1"], anchors=(-0.25, -0.05), is_max=False)
    plain = write(tmp_path / "plain.csv", ids, ["0.5"] * 4)
    spelled = write(tmp_path / "spelled.csv", ids, ["0.5", "0.50", "0.500", "5e-1"])
    a, b = grade(plain, brier), grade(spelled, brier)
    assert (a.status, a.reason) == ("no_credit", "constant prediction")
    assert (b.status, b.reason, b.content) == (a.status, a.reason, a.content)
    assert file_value(a) == file_value(b) == pytest.approx(-0.2)
    varying = write(tmp_path / "varying.csv", ids, ["0.1", "0.9", "0.1", "0.9"])
    assert grade(varying, brier).status == "credit"


def test_text_labels_that_differ_only_in_spaces_are_constant(tmp_path: Path) -> None:
    ids = ["r0", "r1"]
    private = tmp_path / "private"
    acc = task(private, "acc", "accuracy", ids, ["cat", "dog"], anchors=(0.5, 1.0))
    assert grade(write(tmp_path / "s.csv", ids, ["cat", " cat"]), acc).reason == "constant prediction"


# ---- #15: run-length masks are scored without expanding them


@pytest.mark.parametrize(
    "metric,pred",
    [
        ("dice", "1 1000000000000"),  # huge run
        ("dice", "1 1000000 5 1000000"),  # overlapping huge runs
        ("dice", "-5 3"),  # negative start
        ("dice", "1.5 2"),  # fractional start
        ("dice", "1 -3"),  # negative length
        ("dice_value_runs", "1 1000000000000"),
        ("dice_value_runs", "1 -4"),
        ("dice_value_runs", "1 2.5"),
    ],
)
def test_hostile_run_lengths_finish_with_bounded_memory(metric: str, pred: str) -> None:
    truth = pd.DataFrame({"y": ["1 3", "2 2"]})
    tracemalloc.start()
    started = time.monotonic()
    try:
        value = score(metric, truth, pd.DataFrame({"y": [pred, "2 2"]}), ["y"])
    except ValueError:
        value = None  # invalid mask: no credit
    finally:
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert peak < 16 << 20 and time.monotonic() - started < 5
    if value is not None:
        assert 0.0 <= value <= 1.0


def test_invalid_mask_is_no_credit(tmp_path: Path) -> None:
    ids = ["r0", "r1"]
    private = tmp_path / "private"
    dice = task(private, "dice", "dice", ids, ["1 3", "2 2"], anchors=(0.0, 1.0))
    assert grade(write(tmp_path / "neg.csv", ids, ["-5 3", "2 2"]), dice).status == "no_credit"


def test_valid_and_empty_masks_keep_their_scores() -> None:
    def dice(t: list[str], p: list[str]) -> float:
        return score("dice", pd.DataFrame({"y": t}), pd.DataFrame({"y": p}), ["y"])

    assert dice(["1 3", ""], ["1 3", ""]) == pytest.approx(1.0)  # empty vs empty = 1
    assert dice(["1 4"], ["3 4"]) == pytest.approx(2 * 2 / 8)
    assert dice(["1 4"], ["1 2 3 2"]) == pytest.approx(1.0)  # adjacent runs
    assert dice(["12.0 3"], ["12 3"]) == pytest.approx(1.0)  # integral floats still parse
    assert dice(["1 3"], [""]) == 0.0
    assert score(
        "dice_value_runs", pd.DataFrame({"y": ["0 2 1 2", "0 4"]}), pd.DataFrame({"y": ["1 3 0 1", "0 4"]}), ["y"]
    ) == pytest.approx((0.4 + 1) / 2)


# ---- #16: the task's byte limit is enforced before and while copying


def _seeded(tmp_path: Path, sandboxes: list[HostSandbox]):
    private = add_task(tmp_path / "bank", "task-1")
    client = make_client(tmp_path / "bank")
    cookies = client.post("/seed_session", json=seed_body()).cookies
    return client, cookies, submission(sandboxes[0]), private


def _count_downloads(sandbox: HostSandbox, monkeypatch) -> list[int]:
    sizes: list[int] = []
    real = sandbox.download

    async def counting(remote_path: str, local_path) -> None:
        sizes.append(sandbox.host(remote_path).stat().st_size)
        await real(remote_path, local_path)

    monkeypatch.setattr(sandbox, "download", counting)
    return sizes


def test_oversized_file_is_not_copied_for_hash_or_grade(tmp_path: Path, sandboxes, monkeypatch) -> None:
    client, cookies, path, private = _seeded(tmp_path, sandboxes)
    limit = submission_limit(private)
    with path.open("wb") as stream:
        stream.truncate(limit + (1 << 20))  # sparse: large but cheap
    downloads = _count_downloads(sandboxes[0], monkeypatch)
    hashed = client.post("/submission_hash", cookies=cookies).json()["hash"]
    graded = client.post("/grade_submission", cookies=cookies).json()
    assert downloads == []
    assert hashed is not None and graded["hash"] == hashed
    assert (graded["status"], graded["reason"]) == ("no_credit", "submission too large")
    assert not list(sandboxes[0].host("/tmp").iterdir())  # no copy left in the sandbox
    # Another oversized file is a change.
    with path.open("ab") as stream:
        stream.truncate(limit + (2 << 20))
    assert client.post("/submission_hash", cookies=cookies).json()["hash"] != hashed


def test_a_file_that_grows_while_copied_stops_at_the_limit(tmp_path: Path, sandboxes, monkeypatch) -> None:
    client, cookies, path, private = _seeded(tmp_path, sandboxes)
    limit = submission_limit(private)
    path.write_bytes(b"id,y\n")
    sandbox = sandboxes[0]
    real_exec = sandbox.exec

    async def growing(command: str, **kwargs) -> object:
        # The agent appends 2 MiB past the limit after the size check and before the copy.
        grow = f"head -c {limit + (2 << 20)} /dev/zero >> {WORKDIR}/submission/submission.csv; "
        return await real_exec(command.replace('if [ "$size" -gt', f'{grow}if [ "$size" -gt'), **kwargs)

    monkeypatch.setattr(sandbox, "exec", growing)
    downloads = _count_downloads(sandbox, monkeypatch)
    graded = client.post("/grade_submission", cookies=cookies).json()
    assert (graded["status"], graded["reason"]) == ("no_credit", "submission too large")
    assert path.stat().st_size > limit and downloads == [limit + 1]


def test_normal_files_hash_and_grade_consistently(tmp_path: Path, sandboxes) -> None:
    client, cookies, path, _ = _seeded(tmp_path, sandboxes)
    path.write_text("id,y\n" + "".join(f"{i},{y}\n" for i, y in zip(IDS, TRUTH)))
    hashed = client.post("/submission_hash", cookies=cookies).json()["hash"]
    graded = client.post("/grade_submission", cookies=cookies).json()
    assert hashed == graded["hash"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert graded["status"] == "credit"
