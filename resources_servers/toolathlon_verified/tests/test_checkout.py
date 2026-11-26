# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import tarfile

import pytest

from resources_servers.toolathlon_verified.checkout import PINNED_COMMIT, CheckoutError, ToolathlonCheckout
from resources_servers.toolathlon_verified.tests.conftest import TASK, make_checkout


def test_a_folder_without_the_harness_files_is_refused_with_setup_instructions(tmp_path) -> None:
    with pytest.raises(CheckoutError, match=f"Clone .*Toolathlon at {PINNED_COMMIT}"):
        ToolathlonCheckout(tmp_path)


def test_a_checkout_at_another_commit_is_refused_unless_allowed(tmp_path) -> None:
    root = make_checkout(tmp_path / "Toolathlon")
    git = ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run([*git, "add", "main.py"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "other"], check=True)
    with pytest.raises(CheckoutError, match="not the pinned"):
        ToolathlonCheckout(root)
    checkout = ToolathlonCheckout(root, require_pinned_commit=False)
    assert checkout.commit and checkout.commit != PINNED_COMMIT


def test_task_names_and_folders_come_from_the_task_collection(tmp_path) -> None:
    checkout = ToolathlonCheckout(make_checkout(tmp_path / "T", ("b-task", "a-task")), require_pinned_commit=False)
    assert checkout.task_names() == ["a-task", "b-task"]
    assert checkout.task_dir("a-task").name == "a-task"
    for name in ("missing", "../a-task", "a-task/docs", ""):
        with pytest.raises(CheckoutError):
            checkout.task_dir(name)


def test_the_project_archive_holds_the_harness_and_account_set_but_no_rotating_oauth_state(tmp_path) -> None:
    root = make_checkout(tmp_path / "T")
    (root / "utils" / "__pycache__").mkdir()
    (root / "utils" / "__pycache__" / "helper.pyc").write_bytes(b"x")
    checkout = ToolathlonCheckout(root, require_pinned_commit=False)
    archive = checkout.pack_project(tmp_path / "project.tar")
    assert archive.stat().st_mode & 0o777 == 0o600
    with tarfile.open(archive) as tar:
        names = set(tar.getnames())
    assert {"configs/token_key_session.py", "scripts/runner.sh", "utils/helper.py", "main.py"} <= names
    assert not any(".mcp-auth" in name or "__pycache__" in name or name.startswith("tasks") for name in names)


def test_the_task_archive_holds_one_task_at_its_path_in_the_container(tmp_path) -> None:
    checkout = ToolathlonCheckout(make_checkout(tmp_path / "T", (TASK, "other")), require_pinned_commit=False)
    with tarfile.open(checkout.pack_task(TASK, tmp_path / "task.tar")) as tar:
        names = tar.getnames()
    assert f"tasks/finalpool/{TASK}/evaluation/main.py" in names
    assert all(name.startswith(f"tasks/finalpool/{TASK}") for name in names)
