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
import hashlib
import json
import os
from http.cookiejar import CookieJar
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from resources_servers.kaggle_nooa_rl.app import KaggleNOOARLConfig, KaggleNOOARLResourcesServer
from resources_servers.kaggle_nooa_rl.grade import Grade, file_value, grade


IDS = [f"r{i}" for i in range(100)]
TRUTH = ["1" if i % 4 else "0" for i in range(100)]  # 75% ones


class StatelessCookieJar(CookieJar):
    def extract_cookies(self, response: object, request: object) -> None:
        pass


def write_csv(path: Path, labels: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("id,y\n" + "".join(f"{i},{y}\n" for i, y in zip(IDS, labels)))


@pytest.fixture
def private_root(tmp_path: Path) -> Path:
    task = tmp_path / "private" / "task-1"
    write_csv(task / "answers.csv", TRUTH)
    (task / "meta.json").write_text(
        json.dumps({"id_column": "id", "targets": ["y"], "metric": "accuracy", "is_max": True})
    )
    # Trivial: all ones (0.75). Reference: 0.95.
    (task / "anchors.json").write_text(json.dumps({"z_triv": 0.75, "z_ref": 0.95}))
    return tmp_path / "private"


def make_client(tmp_path: Path, private_root: Path, **staging: str) -> TestClient:
    config = KaggleNOOARLConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        workspace_root=str(tmp_path / "workspaces"),
        private_root=str(private_root),
        **staging,
    )
    server = KaggleNOOARLResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    return TestClient(server.setup_webserver(), cookies=StatelessCookieJar())


def test_grade_q_is_relative_to_anchors(tmp_path: Path, private_root: Path) -> None:
    submission = tmp_path / "sub.csv"
    labels = list(TRUTH)
    labels[:10] = ["1" if y == "0" else "0" for y in labels[:10]]  # 90% accuracy
    write_csv(submission, labels)
    result = grade(submission, private_root / "task-1")
    assert result.status == "credit"
    assert result.q == pytest.approx((0.90 - 0.75) / (0.95 - 0.75))
    assert grade(tmp_path / "missing.csv", private_root / "task-1") == Grade("no_credit", reason="no submission file")
    assert grade(submission, tmp_path / "no-task").status == "infra_error"


def test_hash_changes_with_the_file_and_grade_scores_a_copy(tmp_path: Path, private_root: Path) -> None:
    client = make_client(tmp_path, private_root)
    seeded = client.post("/seed_session", json={"task_id": "task-1"})
    cookies = seeded.cookies
    assert client.post("/submission_hash", cookies=cookies).json() == {"hash": None}
    no_file = client.post("/grade_submission", cookies=cookies).json()
    assert (no_file["hash"], no_file["status"]) == (None, "no_credit")

    workspaces = list((tmp_path / "workspaces" / "episodes").iterdir())
    assert [str(workspaces[0])] == [seeded.json()["workspace"]]
    submission = workspaces[0] / "submission" / "submission.csv"
    write_csv(submission, TRUTH)
    first = client.post("/submission_hash", cookies=cookies).json()["hash"]
    graded = client.post("/grade_submission", cookies=cookies).json()
    assert graded == {
        "hash": first,
        "status": "credit",
        "q": pytest.approx(1.25),
        "reason": "",
        "content": graded["content"],
    }
    assert len(graded["content"]) == 64

    write_csv(submission, ["1"] * 100)
    second = client.post("/submission_hash", cookies=cookies).json()["hash"]
    assert second not in (None, first)
    assert client.post("/grade_submission", cookies=cookies).json()["status"] == "no_credit"  # constant

    verified = client.post(
        "/verify",
        cookies=cookies,
        json={
            "responses_create_params": {"input": "task"},
            "response": {
                "id": "r",
                "created_at": 0,
                "model": "m",
                "object": "response",
                "output": [],
                "parallel_tool_calls": False,
                "tool_choice": "none",
                "tools": [],
            },
        },
    ).json()
    assert verified["reward"] == pytest.approx(-0.2)


def test_grade_reads_the_configured_anchors_file(tmp_path: Path, private_root: Path) -> None:
    # v2 anchors live next to the old file under a new name; the old file stays the default.
    (private_root / "task-1" / "anchors-v2.json").write_text(json.dumps({"z_triv": 0.75, "z_ref": 0.85}))
    submission = tmp_path / "sub.csv"
    labels = list(TRUTH)
    labels[:10] = ["1" if y == "0" else "0" for y in labels[:10]]  # 90% accuracy
    write_csv(submission, labels)
    assert grade(submission, private_root / "task-1").q == pytest.approx(0.75)
    assert grade(submission, private_root / "task-1", "anchors-v2.json").q == pytest.approx(1.5)
    assert grade(submission, private_root / "task-1", "missing.json").status == "infra_error"

    client = make_client(tmp_path / "v2", private_root, anchors_file="anchors-v2.json")
    cookies = client.post("/seed_session", json={"task_id": "task-1"}).cookies
    workspace = next((tmp_path / "v2" / "workspaces" / "episodes").iterdir())
    write_csv(workspace / "submission" / "submission.csv", labels)
    graded = client.post("/grade_submission", cookies=cookies).json()
    assert (graded["status"], graded["q"]) == ("credit", pytest.approx(1.5))


def test_grade_without_seed_is_an_infra_error(tmp_path: Path, private_root: Path) -> None:
    client = make_client(tmp_path, private_root)
    assert client.post("/grade_submission").json()["status"] == "infra_error"


def test_seed_stages_task_data_once(tmp_path: Path, private_root: Path) -> None:
    public = tmp_path / "public" / "task-1"
    write_csv(public / "train.csv", TRUTH)
    write_csv(public / "SampleSub.csv", ["0"] * 100)
    (tmp_path / "descriptions").mkdir()
    (tmp_path / "descriptions" / "task-1.md").write_text("# task-1")
    meta = json.loads((private_root / "task-1" / "meta.json").read_text())
    (private_root / "task-1" / "meta.json").write_text(json.dumps(meta | {"sample_file": "SampleSub.csv"}))
    client = make_client(
        tmp_path,
        private_root,
        public_root=str(tmp_path / "public"),
        descriptions_root=str(tmp_path / "descriptions"),
        stage_root=str(tmp_path / "stage"),
    )
    first = client.post("/seed_session", json={"task_id": "task-1"}).json()
    second = client.post("/seed_session", json={"task_id": "task-1"}).json()
    data = Path(first["data_dir"])
    assert data == tmp_path / "stage" / "task-1" and second["data_dir"] == first["data_dir"]
    assert sorted(p.name for p in data.iterdir()) == [
        "SampleSub.csv",
        "description.md",
        "sample_submission.csv",
        "train.csv",
    ]
    assert (data / "train.csv").stat().st_ino == (public / "train.csv").stat().st_ino  # hard link, no new inode
    assert (data / "description.md").read_text() == "# task-1"
    workspace = Path(first["workspace"])
    assert first["runs_root"] == str(tmp_path / "workspaces") and first["stage_root"] == str(tmp_path / "stage")
    assert first["hide_paths"] == [str(private_root)]  # the sandbox masks the private bank
    assert (workspace / "data").resolve() == data and workspace != Path(second["workspace"])
    assert all((workspace / name).is_dir() for name in ("code", "submission", "logs", "task/tmp"))
    assert not list((tmp_path / "stage").glob(".*"))  # no temporary dirs left
    assert client.post("/seed_session", json={"task_id": "../task-1"}).status_code == 400


def test_sibling_sessions_of_one_task_are_isolated(tmp_path: Path, private_root: Path) -> None:
    """GRPO groups run 4 episodes of one task at once. Each session gets its own workspace
    (the sandbox's task root), grades only its own file, and so has its own GPU-queue key
    (isolate_episode.sh queue_key: sha256 of the resolved task root, first 16 hex digits)."""
    client = make_client(tmp_path, private_root)
    seeded = [client.post("/seed_session", json={"task_id": "task-1"}) for _ in range(4)]
    roots = [Path(seed.json()["workspace"]) for seed in seeded]
    assert len(set(roots)) == 4
    assert all(root.parent == tmp_path / "workspaces" / "episodes" for root in roots)
    keys = {hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16] for root in roots}
    assert len(keys) == 4
    write_csv(roots[0] / "submission" / "submission.csv", TRUTH)
    statuses = [client.post("/grade_submission", cookies=seed.cookies).json()["status"] for seed in seeded]
    assert statuses == ["credit", "no_credit", "no_credit", "no_credit"]


@pytest.mark.parametrize("plant", ["file_link", "dir_link", "fifo"])
def test_grader_never_follows_planted_links(tmp_path: Path, private_root: Path, plant: str) -> None:
    client = make_client(tmp_path, private_root)
    seeded = client.post("/seed_session", json={"task_id": "task-1"})
    workspace = Path(seeded.json()["workspace"])
    answers = private_root / "task-1" / "answers.csv"
    if plant == "file_link":
        (workspace / "submission" / "submission.csv").symlink_to(answers)
    elif plant == "dir_link":
        (workspace / "submission").rmdir()
        (workspace / "submission").symlink_to(answers.parent, target_is_directory=True)
        (answers.parent / "submission.csv").symlink_to(answers)
    else:
        os.mkfifo(workspace / "submission" / "submission.csv")
    assert client.post("/submission_hash", cookies=seeded.cookies).json() == {"hash": None}
    graded = client.post("/grade_submission", cookies=seeded.cookies).json()
    assert (graded["hash"], graded["status"]) == (None, "no_credit")


def test_episode_value_cap_matches_the_window_cap() -> None:
    assert file_value(Grade("credit", 2.5)) == pytest.approx(2.25)
    assert file_value(Grade("credit", 7.0)) == pytest.approx(2.75)
    assert file_value(Grade("credit", 0.06)) == pytest.approx(-0.19)  # continuous at MIN_Q


def test_content_key_ignores_formatting_but_not_predictions(tmp_path: Path, private_root: Path) -> None:
    """Same predictions with other bytes give the same key; another prediction changes it."""
    task = private_root / "task-1"
    labels = list(TRUTH)
    labels[:10] = ["1" if y == "0" else "0" for y in labels[:10]]
    plain = tmp_path / "plain.csv"
    write_csv(plain, labels)
    reformatted = tmp_path / "reformatted.csv"  # floats, other row order, extra spaces
    rows = [f"{i}, {float(y):.2f}\n" for i, y in zip(IDS, labels)]
    reformatted.write_text("id,y\n" + "".join(reversed(rows)))
    other = tmp_path / "other.csv"
    write_csv(other, ["1"] * 10 + labels[10:])
    a, b, c = (grade(path, task) for path in (plain, reformatted, other))
    assert a.status == b.status == "credit" and a.q == b.q
    assert a.content is not None and a.content == b.content != c.content
    # A constant file still gets a key; an unreadable one does not.
    write_csv(other, ["1"] * 100)
    assert grade(other, task).content is not None
    other.write_text("not,a\nvalid")
    assert grade(other, task).content is None
