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

import subprocess
import tarfile

import pytest

from resources_servers.toolathlon_verified import checkout as checkout_module
from resources_servers.toolathlon_verified.checkout import (
    PINNED_COMMIT,
    CheckoutError,
    ToolathlonCheckout,
    binary_for_this_machine,
    clone_pinned_commit,
)
from resources_servers.toolathlon_verified.tests.conftest import TASK, make_checkout


def test_a_folder_without_the_harness_files_is_refused_with_setup_instructions(tmp_path) -> None:
    with pytest.raises(CheckoutError, match=f"Clone .*Toolathlon.git at {PINNED_COMMIT}"):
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


def upstream_repository(tmp_path, monkeypatch) -> str:
    """A local repository that stands in for the upstream one, with its head as the pinned commit."""
    origin = make_checkout(tmp_path / "origin")
    for credential in ("token_key_session.py", "global_configs.py"):
        (origin / "configs" / credential).unlink()  # upstream ships only examples of these
    (origin / "configs" / "mcp_servers" / "github.yaml").write_text("upstream")
    (origin / "local_binary").mkdir()
    (origin / "local_binary" / "github-mcp-server").write_text("x86_64 build")
    git = ["git", "-C", str(origin), "-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", "init", "-q", str(origin)], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "upstream"], check=True)
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    monkeypatch.setattr(checkout_module, "UPSTREAM_URL", f"file://{origin}")
    monkeypatch.setattr(checkout_module, "PINNED_COMMIT", commit)
    return commit


def account_set(root):
    root.mkdir()
    (root / "token_key_session.py").write_text("all_token_key_session = {'github': 'operator'}\n")
    (root / "global_configs.py").write_text("global_configs = {}\n")
    (root / ".mcp-auth").mkdir()
    (root / ".mcp-auth" / "tokens.json").write_text("{}")
    return root


def members(archive) -> dict[str, tarfile.TarInfo]:
    with tarfile.open(archive) as tar:
        return {member.name: member for member in tar.getmembers()}  # the last entry of a name wins, as on extraction


def test_the_pinned_commit_is_cloned_once_and_reused(tmp_path, monkeypatch) -> None:
    commit = upstream_repository(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    clone = clone_pinned_commit(cache)
    assert clone == cache / commit and (clone / "utils" / "helper.py").is_file()
    assert [path.name for path in cache.iterdir()] == [commit]  # nothing is left of the staging folder
    monkeypatch.setattr(checkout_module, "UPSTREAM_URL", "file:///nonexistent")
    assert clone_pinned_commit(cache) == clone


def test_a_clone_that_fails_leaves_nothing_behind_and_says_what_to_do(tmp_path, monkeypatch) -> None:
    upstream_repository(tmp_path, monkeypatch)
    monkeypatch.setattr(checkout_module, "UPSTREAM_URL", "file:///nonexistent")
    with pytest.raises(CheckoutError, match="(?s)git fetch failed.*set toolathlon_checkout"):
        clone_pinned_commit(tmp_path / "cache")
    assert list((tmp_path / "cache").iterdir()) == []


def test_without_a_checkout_the_clone_carries_the_operators_account_set(tmp_path, monkeypatch) -> None:
    commit = upstream_repository(tmp_path, monkeypatch)
    monkeypatch.setattr(checkout_module, "DEFAULT_CACHE_DIR", tmp_path / "cache")
    with pytest.raises(CheckoutError, match="not a Toolathlon account set.*set toolathlon_account_set"):
        ToolathlonCheckout()
    checkout = ToolathlonCheckout(account_set=account_set(tmp_path / "accounts"))
    assert checkout.commit == commit and checkout.root == tmp_path / "cache" / commit
    archive = checkout.pack_project(tmp_path / "project.tar")
    packed = members(archive)
    assert {"configs/token_key_session.py", "configs/mcp_servers/github.yaml", "utils/helper.py"} <= set(packed)
    assert not any(".mcp-auth" in name for name in packed)
    with tarfile.open(archive) as tar:
        assert b"operator" in tar.extractfile(packed["configs/token_key_session.py"]).read()


def test_an_account_set_folder_replaces_the_files_of_the_checkouts_own_configs(tmp_path) -> None:
    root = make_checkout(tmp_path / "T")
    checkout = ToolathlonCheckout(root, account_set=account_set(tmp_path / "accounts"), require_pinned_commit=False)
    archive = checkout.pack_project(tmp_path / "project.tar")
    with tarfile.open(archive) as tar:
        assert b"operator" in tar.extractfile(members(archive)["configs/token_key_session.py"]).read()
    (tmp_path / "accounts" / "global_configs.py").unlink()
    with pytest.raises(CheckoutError, match="no global_configs.py"):
        ToolathlonCheckout(root, account_set=tmp_path / "accounts", require_pinned_commit=False)


def test_a_github_mcp_server_binary_for_this_machine_replaces_the_checkouts(tmp_path, monkeypatch) -> None:
    root = make_checkout(tmp_path / "T")
    (root / "local_binary").mkdir()
    (root / "local_binary" / "github-mcp-server").write_text("x86_64 build")
    binary = tmp_path / "github-mcp-server-arm64"
    binary.write_text("aarch64 build")
    binary.chmod(0o600)
    monkeypatch.setattr(checkout_module.platform, "machine", lambda: "aarch64")
    assert binary_for_this_machine({"x86_64": "/other"}) is None
    chosen = binary_for_this_machine({"aarch64": str(binary)})
    archive = ToolathlonCheckout(root, github_mcp_server=chosen, require_pinned_commit=False).pack_project(
        tmp_path / "project.tar"
    )
    with tarfile.open(archive) as tar:
        entries = [member for member in tar.getmembers() if member.name == "local_binary/github-mcp-server"]
        assert [tar.extractfile(entry).read() for entry in entries] == [b"aarch64 build"]
    assert entries[0].mode == 0o755
    with pytest.raises(CheckoutError, match="does not exist"):
        ToolathlonCheckout(root, github_mcp_server=tmp_path / "missing", require_pinned_commit=False)
