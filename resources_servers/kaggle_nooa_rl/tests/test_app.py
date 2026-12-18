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
"""Seed, grade, verify and close with synthetic tasks, in sandboxes backed by host folders."""

import json
import os
from http.cookiejar import CookieJar
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.server_runtime import (
    ResourcesCloseSessionRequest,
    ResourcesSeedSessionRequest,
    check_resources_session_contract,
)
from nemo_gym.verification import exercise_verifier_fixture
from resources_servers.kaggle_nooa_rl.app import (
    VERIFIER_FIXTURE,
    KaggleNOOARLConfig,
    KaggleNOOARLResourcesServer,
)
from resources_servers.kaggle_nooa_rl.grade import Grade, file_value, grade
from resources_servers.kaggle_nooa_rl.verifier_fixture import WORKDIR, HostSandbox


IDS = [f"r{i}" for i in range(100)]
TRUTH = ["1" if i % 4 else "0" for i in range(100)]  # 75% ones
RESPONSE = {
    "id": "r",
    "created_at": 0,
    "model": "m",
    "object": "response",
    "output": [],
    "parallel_tool_calls": False,
    "tool_choice": "none",
    "tools": [],
}


class StatelessCookieJar(CookieJar):
    def extract_cookies(self, response: object, request: object) -> None:
        pass


def write_csv(path: Path, labels: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("id,y\n" + "".join(f"{i},{y}\n" for i, y in zip(IDS, labels)))


def add_task(bank: Path, task_id: str, *, metric: str = "accuracy", truth: list[str] = TRUTH) -> Path:
    """A synthetic task: public train.csv and SampleSub.csv, a description, and hidden answers."""
    write_csv(bank / "public" / task_id / "train.csv", truth)
    write_csv(bank / "public" / task_id / "SampleSub.csv", ["0"] * len(truth))
    (bank / "descriptions").mkdir(parents=True, exist_ok=True)
    (bank / "descriptions" / f"{task_id}.md").write_text(f"# {task_id}")
    private = bank / "private" / task_id
    write_csv(private / "answers.csv", truth)
    meta = {"id_column": "id", "targets": ["y"], "metric": metric, "is_max": True, "sample_file": "SampleSub.csv"}
    (private / "meta.json").write_text(json.dumps(meta))
    # Trivial: all ones (0.75). Reference: 0.95.
    (private / "anchors.json").write_text(json.dumps({"z_triv": 0.75, "z_ref": 0.95}))
    return private


@pytest.fixture
def bank(tmp_path: Path) -> Path:
    add_task(tmp_path / "bank", "task-1")
    return tmp_path / "bank"


@pytest.fixture
def sandboxes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[HostSandbox]:
    """Every sandbox the server lends, each a host folder; the provider config names Docker."""
    started: list[HostSandbox] = []

    def new_sandbox(provider_config: object) -> HostSandbox:
        started.append(HostSandbox(tmp_path / "sandboxes" / str(len(started))))
        return started[-1]

    named = {"sandbox": {"docker": {}}}
    monkeypatch.setattr("nemo_gym.server_runtime.sandbox_lending.AsyncSandbox", new_sandbox)
    monkeypatch.setattr("nemo_gym.server_runtime.sandbox_lending.get_global_config_dict", lambda: named)
    monkeypatch.setattr("resources_servers.kaggle_nooa_rl.app.get_global_config_dict", lambda: named)
    return started


def make_server(bank: Path, **overrides: object) -> KaggleNOOARLResourcesServer:
    config = KaggleNOOARLConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="kaggle_nooa_rl",
        public_root=str(bank / "public"),
        descriptions_root=str(bank / "descriptions"),
        private_root=str(bank / "private"),
        sandbox_config={"image": "unused"},
        sandbox_network_access="inherit",
        **overrides,
    )
    return KaggleNOOARLResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def make_client(bank: Path, **overrides: object) -> TestClient:
    return TestClient(make_server(bank, **overrides).setup_webserver(), cookies=StatelessCookieJar())


def seed_body(session_id: str = "s1", task_id: str = "task-1") -> dict:
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EpisodeId(rollout_id=f"rollout-{session_id}"),
        task_id=TaskId(taskset="kaggle", task_id=task_id),
        task_data={"task_id": task_id},
    ).model_dump(mode="json")


def submission(sandbox: HostSandbox) -> Path:
    return sandbox.host(f"{WORKDIR}/submission/submission.csv")


def verify(client: TestClient, cookies: object) -> dict:
    body = {"task_id": "task-1", "responses_create_params": {"input": "task"}, "response": RESPONSE}
    return client.post("/verify", cookies=cookies, json=body).json()


def test_grade_q_is_relative_to_anchors(tmp_path: Path, bank: Path) -> None:
    path = tmp_path / "sub.csv"
    labels = list(TRUTH)
    labels[:10] = ["1" if y == "0" else "0" for y in labels[:10]]  # 90% accuracy
    write_csv(path, labels)
    result = grade(path, bank / "private" / "task-1")
    assert result.status == "credit"
    assert result.q == pytest.approx((0.90 - 0.75) / (0.95 - 0.75))
    assert grade(tmp_path / "missing.csv", bank / "private" / "task-1") == Grade(
        "no_credit", reason="no submission file"
    )
    assert grade(path, tmp_path / "no-task").status == "infra_error"


def test_seed_lends_a_sandbox_with_the_public_data_only(bank: Path, sandboxes: list[HostSandbox]) -> None:
    client = make_client(bank)
    seeded = client.post("/seed_session", json=seed_body())
    assert seeded.status_code == 200, seeded.text
    assert seeded.json()["sandbox_access"]["workdir"] == WORKDIR
    assert "task-1" in seeded.json()["observation"] and "submission/submission.csv" in seeded.json()["observation"]
    again = client.post("/seed_session", json=seed_body())
    assert again.json() == seeded.json() and len(sandboxes) == 1  # a repeated seed reuses the sandbox

    data = sandboxes[0].host(f"{WORKDIR}/data")
    assert sorted(p.name for p in data.iterdir()) == [
        "SampleSub.csv",
        "description.md",
        "sample_submission.csv",
        "train.csv",
    ]
    assert (data / "description.md").read_text() == "# task-1"
    assert (data / "sample_submission.csv").read_text() == (data / "SampleSub.csv").read_text()
    assert submission(sandboxes[0]).parent.is_dir()
    # Nothing from the private bank reaches the sandbox.
    assert not [p for p in sandboxes[0].root.rglob("*") if p.name in ("answers.csv", "meta.json", "anchors.json")]


def test_hash_changes_with_the_file_and_grade_scores_a_copy(bank: Path, sandboxes: list[HostSandbox]) -> None:
    client = make_client(bank)
    cookies = client.post("/seed_session", json=seed_body()).cookies
    assert client.post("/submission_hash", cookies=cookies).json() == {"hash": None}
    no_file = client.post("/grade_submission", cookies=cookies).json()
    assert (no_file["hash"], no_file["status"]) == (None, "no_credit")

    write_csv(submission(sandboxes[0]), TRUTH)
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

    write_csv(submission(sandboxes[0]), ["1"] * 100)
    second = client.post("/submission_hash", cookies=cookies).json()["hash"]
    assert second not in (None, first)
    assert client.post("/grade_submission", cookies=cookies).json()["status"] == "no_credit"  # constant
    assert not list(sandboxes[0].host("/tmp").iterdir())  # no copy left in the sandbox


def test_verify_grades_the_final_file_and_releases_the_sandbox(bank: Path, sandboxes: list[HostSandbox]) -> None:
    client = make_client(bank)
    cookies = client.post("/seed_session", json=seed_body()).cookies
    write_csv(submission(sandboxes[0]), TRUTH)
    verified = verify(client, cookies)
    assert verified["reward"] == pytest.approx(file_value(Grade("credit", 1.25)))
    assert verified["grade"]["status"] == "credit" and not verified["mask_sample"]
    assert sandboxes[0].stopped
    # One result per episode: the session's state is gone, and a retried verify returns the same result.
    assert client.post("/grade_submission", cookies=cookies).json()["status"] == "infra_error"
    assert verify(client, cookies)["reward"] == verified["reward"]


def test_a_broken_task_is_masked_not_scored(bank: Path, sandboxes: list[HostSandbox]) -> None:
    client = make_client(bank)
    cookies = client.post("/seed_session", json=seed_body()).cookies
    write_csv(submission(sandboxes[0]), TRUTH)
    (bank / "private" / "task-1" / "anchors.json").unlink()
    verified = verify(client, cookies)
    assert (verified["reward"], verified["mask_sample"], verified["failure_kind"]) == (0.0, True, "verifier_error")
    assert verified["grade"]["status"] == "infra_error"


def test_grade_reads_the_configured_anchors_file(tmp_path: Path, bank: Path, sandboxes: list[HostSandbox]) -> None:
    # Another anchor set lives next to the default file under a new name; the default file stays anchors.json.
    private = bank / "private" / "task-1"
    (private / "anchors-v2.json").write_text(json.dumps({"z_triv": 0.75, "z_ref": 0.85}))
    path = tmp_path / "sub.csv"
    labels = list(TRUTH)
    labels[:10] = ["1" if y == "0" else "0" for y in labels[:10]]  # 90% accuracy
    write_csv(path, labels)
    assert grade(path, private).q == pytest.approx(0.75)
    assert grade(path, private, "anchors-v2.json").q == pytest.approx(1.5)
    assert grade(path, private, "missing.json").status == "infra_error"

    client = make_client(bank, anchors_file="anchors-v2.json")
    cookies = client.post("/seed_session", json=seed_body()).cookies
    write_csv(submission(sandboxes[0]), labels)
    graded = client.post("/grade_submission", cookies=cookies).json()
    assert (graded["status"], graded["q"]) == ("credit", pytest.approx(1.5))


def test_routes_without_a_seeded_session(bank: Path, sandboxes: list[HostSandbox]) -> None:
    client = make_client(bank)
    assert client.post("/grade_submission").json()["status"] == "infra_error"
    assert client.post("/submission_hash").status_code == 404
    verified = verify(client, None)
    assert (verified["mask_sample"], verified["failure_kind"]) == (True, "session_lost")


@pytest.mark.parametrize(
    "task_id,provider",
    [("missing-task", "docker"), ("task-1", "local")],
)
def test_seed_refuses_a_task_without_data_and_an_unisolated_provider(
    bank: Path, sandboxes: list[HostSandbox], monkeypatch: pytest.MonkeyPatch, task_id: str, provider: str
) -> None:
    named = {"sandbox": {provider: {}}}
    monkeypatch.setattr("resources_servers.kaggle_nooa_rl.app.get_global_config_dict", lambda: named)
    client = make_client(bank)
    assert client.post("/seed_session", json=seed_body(task_id=task_id)).status_code == 422
    assert sandboxes == []


def test_seed_refuses_a_bad_task_id(bank: Path, sandboxes: list[HostSandbox]) -> None:
    body = seed_body()
    body["task_data"]["task_id"] = "../task-1"
    assert make_client(bank).post("/seed_session", json=body).status_code == 422
    body = seed_body(task_id="task-1")
    body["task_data"]["task_id"] = "other-task"  # task_data must name the seed's task
    assert make_client(bank).post("/seed_session", json=body).status_code == 422
    assert sandboxes == []


def test_sibling_sessions_of_one_task_are_isolated(bank: Path, sandboxes: list[HostSandbox]) -> None:
    """A GRPO group runs several episodes of one task at once: each has its own sandbox and grade."""
    client = make_client(bank)
    seeded = [client.post("/seed_session", json=seed_body(f"s{i}")) for i in range(3)]
    assert len(sandboxes) == 3
    write_csv(submission(sandboxes[0]), TRUTH)
    statuses = [client.post("/grade_submission", cookies=seed.cookies).json()["status"] for seed in seeded]
    assert statuses == ["credit", "no_credit", "no_credit"]


def test_close_releases_the_sandbox_and_fences_the_session(bank: Path, sandboxes: list[HostSandbox]) -> None:
    server = make_server(bank)
    check_resources_session_contract(
        server.setup_webserver(),
        ResourcesSeedSessionRequest.model_validate(seed_body("contract")),
        keeps_state=True,
        holds_state=lambda session_id: server.has_session_state(session_id),
        verify_body={"task_id": "task-1", "responses_create_params": {"input": "task"}, "response": RESPONSE},
    )
    assert sandboxes and all(sandbox.stopped for sandbox in sandboxes)


def test_shutdown_stops_every_lent_sandbox(bank: Path, sandboxes: list[HostSandbox]) -> None:
    with TestClient(make_server(bank).setup_webserver()) as client:
        for session in ("a", "b"):
            assert client.post("/seed_session", json=seed_body(session)).status_code == 200
        close = ResourcesCloseSessionRequest(resources_session_id="a", episode_id=EpisodeId(rollout_id="rollout-a"))
        assert client.post("/close_session", json=close.model_dump(mode="json")).status_code == 200
        assert [sandbox.stopped for sandbox in sandboxes] == [True, False]
    assert all(sandbox.stopped for sandbox in sandboxes)


@pytest.mark.parametrize("plant", ["file_link", "dir_link", "fifo"])
def test_grader_never_follows_planted_links(bank: Path, sandboxes: list[HostSandbox], plant: str) -> None:
    client = make_client(bank)
    seeded = client.post("/seed_session", json=seed_body())
    target = submission(sandboxes[0])
    train = sandboxes[0].host(f"{WORKDIR}/data/train.csv")  # a regular file with the right columns
    if plant == "file_link":
        target.symlink_to(train)
    elif plant == "dir_link":
        target.parent.rmdir()
        target.parent.symlink_to(train.parent, target_is_directory=True)
        (train.parent / "submission.csv").symlink_to(train)
    else:
        os.mkfifo(target)
    assert client.post("/submission_hash", cookies=seeded.cookies).json() == {"hash": None}
    graded = client.post("/grade_submission", cookies=seeded.cookies).json()
    assert (graded["hash"], graded["status"]) == (None, "no_credit")


def test_file_value_is_capped_and_continuous() -> None:
    assert file_value(Grade("credit", 2.5)) == pytest.approx(2.25)
    assert file_value(Grade("credit", 7.0)) == pytest.approx(2.75)
    assert file_value(Grade("credit", 0.06)) == pytest.approx(-0.19)  # continuous at MIN_Q


def test_content_key_ignores_formatting_but_not_predictions(tmp_path: Path, bank: Path) -> None:
    """Same predictions with other bytes give the same key; another prediction changes it."""
    task = bank / "private" / "task-1"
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


@pytest.mark.asyncio
async def test_verifier_fixture() -> None:
    results = await exercise_verifier_fixture(
        VERIFIER_FIXTURE, reward_range=(-0.2, 2.75), higher_is_better=True, determinism="unknown"
    )
    assert {result.kind for result in results} == {"full_reward", "zero_reward", "malformed"}
