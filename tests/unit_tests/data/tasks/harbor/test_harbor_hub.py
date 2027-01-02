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

"""Unit tests for Harbor registry fetches in ``nemo_gym.data.tasks.harbor.hub``."""

import argparse
import json
import subprocess
from pathlib import Path

import pytest

import nemo_gym.data.tasks.harbor.entries as entries_module
import nemo_gym.data.tasks.harbor.hub as hub_module
import nemo_gym.data.tasks.harbor.manifest as manifest_module
from nemo_gym.data.tasks.harbor.hub import REGISTRY_SOURCE, HubError, RegistryDataset, RegistryTask, fetch_dataset
from nemo_gym.data.tasks.harbor.manifest import MANIFEST_FILE, Manifest, ManifestError, check_manifest
from nemo_gym.data.tasks.harbor.prepare import prepare_target, pull_dataset, pull_target


@pytest.fixture(autouse=True)
def _git_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep local git operations offline without implicit hostname/DNS identity lookups."""
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Test")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "test@example.com")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Test")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "test@example.com")


def _write_task(folder: Path, instruction: str = "Create hello.txt.\n") -> Path:
    (folder / "environment").mkdir(parents=True, exist_ok=True)
    (folder / "tests").mkdir(exist_ok=True)
    (folder / "task.toml").write_text('version = "1.0"\n\n[environment]\ndocker_image = "ubuntu:24.04"\n')
    (folder / "instruction.md").write_text(instruction)
    (folder / "tests" / "test.sh").write_text("#!/usr/bin/env bash\necho 1 > /logs/verifier/reward.txt\n")
    return folder


def _init_registry_repo(repo: Path, task_names: tuple[str, ...] = ("a", "b")) -> Path:
    for name in task_names:
        _write_task(repo / "tasks" / name, f"Solve task {name}.\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)
    return repo


def _commit_repo(repo: Path, message: str = "update") -> str:
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", message], cwd=repo, check=True)
    return _repo_head(repo)


def _repo_head(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def _dataset(repo: Path, task_names: tuple[str, ...], *, version: str = "1.0") -> RegistryDataset:
    return RegistryDataset(
        "ds",
        version,
        "",
        tuple(RegistryTask(name, repo.as_uri(), "HEAD", f"tasks/{name}") for name in task_names),
    )


def _record_git(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    git_calls: list[tuple[str, ...]] = []
    original_git = hub_module._git

    def wrapped(*args: str, cwd: Path | None = None) -> str:
        git_calls.append(args)
        return original_git(*args, cwd=cwd)

    monkeypatch.setattr(hub_module, "_git", wrapped)
    return git_calls


def _record_manifest_writes(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    writes: list[Path] = []
    original_write = Manifest.write

    def wrapped(self: Manifest, folder: Path, *, exclusive: bool = False) -> Path:
        writes.append(Path(folder))
        return original_write(self, folder, exclusive=exclusive)

    monkeypatch.setattr(Manifest, "write", wrapped)
    return writes


def _setup_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str = "harbor:ds@1.0") -> tuple[Path, Path]:
    workspace = tmp_path / "workspace"
    entry = workspace / "environments" / "harbor" / "ds_entry"
    entry.mkdir(parents=True)
    (entry / "dataset.toml").write_text(f'[gym]\nsource = "{source}"\n')
    monkeypatch.setattr(entries_module, "_roots", lambda: [workspace])
    monkeypatch.setenv("NEMO_GYM_DATASETS_DIR", str(tmp_path / "shared"))
    monkeypatch.chdir(workspace)
    destination = (tmp_path / "shared" / "ds_entry").resolve()
    return workspace, destination


def _setup_default_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str = "harbor:ds@1.0"
) -> tuple[Path, Path]:
    """Set up a committed entry under the working root with NEMO_GYM_DATASETS_DIR unset."""
    workspace = tmp_path / "workspace"
    entry = workspace / "environments" / "harbor" / "ds_entry"
    entry.mkdir(parents=True)
    (entry / "README.md").write_text("# ds_entry\n")
    (entry / "ds_entry.yaml").write_text("sandbox: {}\n")
    (entry / "dataset.toml").write_text(f'[gym]\nsource = "{source}"\n')
    monkeypatch.setattr(entries_module, "_roots", lambda: [workspace])
    monkeypatch.setattr(entries_module, "WORKING_DIR", workspace)
    monkeypatch.setattr(hub_module, "WORKING_DIR", workspace)
    monkeypatch.delenv("NEMO_GYM_DATASETS_DIR", raising=False)
    monkeypatch.chdir(workspace)
    return workspace, entry.resolve()


class TestInPlaceDroppedTasks:
    @pytest.mark.parametrize("version", ["1.0", ""], ids=["versioned", "unversioned"])
    def test_fetch_dataset_refuses_dropped_folder_and_rewrites_manifest_when_same_version_drops_task(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
    ) -> None:
        repo = _init_registry_repo(tmp_path / "repo", ("a", "b"))
        root = tmp_path / "datasets"
        initial = _dataset(repo, ("a", "b"), version=version)
        folder = fetch_dataset(initial, root)
        first = Manifest.read(folder)
        assert first is not None
        assert first.ref == initial.reference and sorted(first.tasks) == ["a", "b"]
        assert check_manifest(folder) == first

        git_calls = _record_git(monkeypatch)

        revised = _dataset(repo, ("a",), version=version)
        before_bytes = (folder / MANIFEST_FILE).read_bytes()
        with pytest.raises(HubError) as exc:
            fetch_dataset(revised, root)
        message = str(exc.value)
        assert exc.value.keep_manifest is True
        assert f"Task folder(s) b in {folder}" in message
        assert "a previous fetch" in message
        assert "for another version" not in message
        assert f"{revised.reference} does not list them" in message
        assert "move only those task folder(s) aside" in message
        assert "keep manifest.toml" in message
        assert message.endswith("run the fetch again")
        assert "clone" not in [args[0] for args in git_calls]
        assert (folder / MANIFEST_FILE).read_bytes() == before_bytes
        assert (folder / "a" / "task.toml").is_file() and (folder / "b" / "task.toml").is_file()

        # Once the dropped task folder is moved aside, re-running updates manifest.toml without cloning.
        (folder / "b").rename(tmp_path / "b-aside")
        assert fetch_dataset(revised, root) == folder
        second = Manifest.read(folder)
        assert second is not None
        assert second.ref == revised.reference
        assert sorted(second.tasks) == ["a"]
        assert second.tasks["a"] == first.tasks["a"]
        assert "clone" not in [args[0] for args in git_calls]
        assert check_manifest(folder) == second

        # A subsequent unchanged rerun remains a fast no-op: no manifest rewrite and no rehashing.
        hashed: list[str] = []
        real_hash = manifest_module.content_hash

        def record_hash(path: Path) -> str:
            hashed.append(path.name)
            return real_hash(path)

        monkeypatch.setattr(hub_module, "content_hash", record_hash)
        monkeypatch.setattr(manifest_module, "content_hash", record_hash)
        writes = _record_manifest_writes(monkeypatch)
        after_bytes = (folder / MANIFEST_FILE).read_bytes()
        assert fetch_dataset(revised, root) == folder
        assert writes == []
        assert hashed == []
        assert (folder / MANIFEST_FILE).read_bytes() == after_bytes
        after_rerun = Manifest.read(folder)
        assert after_rerun is not None
        assert len(after_rerun.tasks) == 1 and after_rerun.digest == second.digest

    def test_fetch_dataset_refuses_stray_folder_and_hand_edit_before_dropping_pin(self, tmp_path: Path) -> None:
        repo = _init_registry_repo(tmp_path / "repo", ("a", "b"))
        root = tmp_path / "datasets"
        folder = fetch_dataset(_dataset(repo, ("a", "b")), root)
        (folder / "b").rename(tmp_path / "b-aside")
        before_bytes = (folder / MANIFEST_FILE).read_bytes()
        revised = _dataset(repo, ("a",))

        # A stray unrecorded task folder must not be tolerated when rewriting the manifest to drop `b`.
        _write_task(folder / "evil")
        with pytest.raises(HubError, match="evil.*not in the registry"):
            fetch_dataset(revised, root)
        assert (folder / MANIFEST_FILE).read_bytes() == before_bytes
        (folder / "evil").rename(tmp_path / "evil-aside")

        # A local edit to a kept task must not be blessed when rewriting the manifest to drop `b`.
        original_instruction = (folder / "a" / "instruction.md").read_text()
        (folder / "a" / "instruction.md").write_text("edited locally\n")
        with pytest.raises(HubError, match="edited by hand"):
            fetch_dataset(revised, root)
        assert (folder / MANIFEST_FILE).read_bytes() == before_bytes

        # Once the kept task is restored, dropping the pin rewrites manifest.toml cleanly.
        (folder / "a" / "instruction.md").write_text(original_instruction)
        assert fetch_dataset(revised, root) == folder
        rewritten = Manifest.read(folder)
        assert rewritten is not None
        assert sorted(rewritten.tasks) == ["a"]
        assert check_manifest(folder) == rewritten

    def test_pull_dataset_refuses_and_recovers_when_declared_version_drops_task_in_place(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _init_registry_repo(tmp_path / "repo", ("a", "b"))
        _, destination = _setup_entry(tmp_path, monkeypatch)

        registry = [_dataset(repo, ("a", "b"), version="1.0")]
        monkeypatch.setattr(hub_module, "load_registry", lambda cache_dir, *, refresh=False: list(registry))

        first_pull = pull_dataset("ds_entry")
        assert first_pull.folder == destination
        assert sorted(first_pull.manifest.tasks) == ["a", "b"] and first_pull.manifest.ref == "harbor:ds@1.0"

        # Revise the declared version in place in the registry to drop task `b`.
        registry[:] = [_dataset(repo, ("a",), version="1.0")]
        git_calls = _record_git(monkeypatch)

        with pytest.raises(HubError, match=r"Task folder\(s\) b in .* harbor:ds@1\.0 does not list them") as exc:
            pull_dataset("ds_entry")
        assert exc.value.keep_manifest is True
        assert "keep manifest.toml" in str(exc.value)
        assert str(exc.value).endswith("run `gym dataset pull ds_entry` again")
        assert "clone" not in [args[0] for args in git_calls]
        after_refusal = Manifest.read(destination)
        assert after_refusal is not None
        assert sorted(after_refusal.tasks) == ["a", "b"]

        (destination / "b").rename(tmp_path / "b-aside")
        second_pull = pull_dataset("ds_entry")
        assert not second_pull.unchanged
        assert second_pull.task_count == 1
        assert sorted(second_pull.manifest.tasks) == ["a"]
        assert second_pull.manifest.ref == "harbor:ds@1.0"
        assert "clone" not in [args[0] for args in git_calls]

        prepared = prepare_target("ds_entry", output_root=tmp_path / "out")
        assert [task.path.name for task in prepared.tasks] == ["a"]
        assert prepared.dataset_digest == second_pull.manifest.digest

        writes = _record_manifest_writes(monkeypatch)
        third_pull = pull_dataset("ds_entry")
        assert third_pull.unchanged
        assert writes == []
        assert third_pull.task_count == 1
        assert third_pull.manifest.digest == second_pull.manifest.digest

    def test_interrupted_repair_unverified_folder_is_refused_and_restored_from_pin(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An interrupted repair leaves a pinned task with no digest in a content-recording manifest.

        Even if that task folder landed on disk and was edited locally, a subsequent fetch or in-place
        drop of another task must refuse it instead of hashing the unverified bytes as pinned content;
        moving the unverified folder aside restores the original pinned Git commit.
        """
        repo = _init_registry_repo(tmp_path / "repo", ("a", "b", "c"))
        old_head = _repo_head(repo)
        _, destination = _setup_entry(tmp_path, monkeypatch)

        registry = [_dataset(repo, ("a", "b", "c"), version="1.0")]
        monkeypatch.setattr(hub_module, "load_registry", lambda cache_dir, *, refresh=False: list(registry))

        first_pull = pull_dataset("ds_entry")
        assert sorted(first_pull.manifest.tasks) == ["a", "b", "c"]
        assert {pin["git_commit_id"] for pin in first_pull.manifest.pins.values()} == {old_head}

        # Advance upstream HEAD after the initial pin so recovery must restore old_head, not new HEAD.
        (repo / "tasks" / "c" / "instruction.md").write_text("New upstream instruction.\n")
        assert _commit_repo(repo, "move head") != old_head

        # Remove b and c, then interrupt manifest publication on the second repair checkpoint (for c)
        # after b's checkpoint has already written records_content=True with c pinned without a digest.
        (destination / "b").rename(tmp_path / "b-removed")
        (destination / "c").rename(tmp_path / "c-removed")
        original_replace = manifest_module.os.replace
        publish_count = 0

        def fail_second_publish(src: Path | str, dst: Path | str) -> None:
            nonlocal publish_count
            if Path(dst) == destination / MANIFEST_FILE:
                publish_count += 1
                if publish_count == 2:
                    raise OSError("interrupted manifest publication for c")
            original_replace(src, dst)

        monkeypatch.setattr(manifest_module.os, "replace", fail_second_publish)
        with pytest.raises(OSError, match="interrupted manifest publication for c"):
            pull_dataset("ds_entry")
        monkeypatch.setattr(manifest_module.os, "replace", original_replace)

        interrupted = Manifest.read(destination)
        assert interrupted is not None and interrupted.records_content
        assert interrupted.task_digests["c"] is None
        assert interrupted.pins["c"]["git_commit_id"] == old_head
        assert (destination / "c" / "task.toml").is_file()

        # Tamper with c locally after the interrupted publication.
        (destination / "c" / "instruction.md").write_text("LOCAL EDIT ONLY\n")
        before_bytes = (destination / MANIFEST_FILE).read_bytes()

        # Both check_manifest and prepare_target reject the interrupted folder.
        with pytest.raises(ManifestError, match=r"interrupted .*tasks not yet recorded: c"):
            check_manifest(destination)
        with pytest.raises(ManifestError, match=r"interrupted .*tasks not yet recorded: c"):
            prepare_target("ds_entry", output_root=tmp_path / "out_before")

        # Revise ds@1.0 in place to drop b (leaving a, c) and move b aside.
        registry[:] = [_dataset(repo, ("a", "c"), version="1.0")]
        (destination / "b").rename(tmp_path / "b-aside")
        git_calls = _record_git(monkeypatch)

        with pytest.raises(HubError) as drop_exc:
            pull_dataset("ds_entry")
        msg = str(drop_exc.value)
        assert drop_exc.value.keep_manifest is True
        assert "c" in msg and str(destination / "c") in msg
        assert "interrupted" in msg and "keep manifest.toml" in msg
        assert "run `gym dataset pull ds_entry` again" in msg
        assert "delete, or move aside" not in msg
        assert "clone" not in [args[0] for args in git_calls]
        assert (destination / MANIFEST_FILE).read_bytes() == before_bytes

        # Even if the task list had not changed (a, b, c), pull_dataset still refuses unverified c.
        (tmp_path / "b-aside").rename(destination / "b")
        registry[:] = [_dataset(repo, ("a", "b", "c"), version="1.0")]
        with pytest.raises(HubError) as same_exc:
            pull_dataset("ds_entry")
        assert "c" in str(same_exc.value) and str(destination / "c") in str(same_exc.value)
        assert (destination / MANIFEST_FILE).read_bytes() == before_bytes
        (destination / "b").rename(tmp_path / "b-aside")
        registry[:] = [_dataset(repo, ("a", "c"), version="1.0")]

        # Because the manifest was untouched, prepare_target still refuses the unverified folder.
        with pytest.raises(ManifestError, match=r"interrupted .*tasks not yet recorded: c"):
            prepare_target("ds_entry", output_root=tmp_path / "out_refused")

        # Moving c aside and re-pulling restores c from its original pinned commit and drops b.
        (destination / "c").rename(tmp_path / "c-aside")
        recovered = pull_dataset("ds_entry")
        assert not recovered.unchanged
        assert recovered.task_count == 2
        assert sorted(recovered.manifest.tasks) == ["a", "c"]
        assert recovered.manifest.pins["c"]["git_commit_id"] == old_head
        assert (destination / "c" / "instruction.md").read_text() == "Solve task c.\n"
        assert check_manifest(destination) == recovered.manifest

        prepared = prepare_target("ds_entry", output_root=tmp_path / "out_recovered")
        assert [task.path.name for task in prepared.tasks] == ["a", "c"]
        assert prepared.dataset_digest == recovered.manifest.digest
        rows = [json.loads(line) for line in prepared.rows_path.read_text().splitlines()]
        by_id = {row["task_id"]["task_id"]: row for row in rows}
        assert sorted(by_id) == ["a", "c"]
        row_c = by_id["c"]
        assert row_c["task_input"]["task_data"]["_ng_digest"] == recovered.manifest.task_digests["c"]
        prompt_c = row_c["task_input"]["responses_create_params"]["input"][0]["content"]
        assert "Solve task c." in prompt_c
        assert "LOCAL EDIT ONLY" not in prompt_c
        assert "New upstream instruction." not in prompt_c

    def test_legacy_pin_only_manifest_upgrades_and_drops_removed_task(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _init_registry_repo(tmp_path / "repo", ("a", "b"))
        head = _repo_head(repo)
        root = tmp_path / "datasets"
        folder = fetch_dataset(_dataset(repo, ("a", "b")), root)

        # Replace manifest.toml with a pre-digest, pin-only registry manifest.
        (folder / MANIFEST_FILE).write_text(
            '[dataset]\nname = "ds"\nversion = "1.0"\nsource = "harbor-registry"\n\n'
            f'[tasks."a"]\ngit_url = "{repo.as_uri()}"\ngit_commit_id = "{head}"\npath = "tasks/a"\n\n'
            f'[tasks."b"]\ngit_url = "{repo.as_uri()}"\ngit_commit_id = "{head}"\npath = "tasks/b"\n'
        )
        legacy = Manifest.read(folder)
        assert legacy is not None and not legacy.records_content

        git_calls = _record_git(monkeypatch)
        revised = _dataset(repo, ("a",))
        with pytest.raises(HubError, match=r"Task folder\(s\) b in .* does not list them"):
            fetch_dataset(revised, root)

        (folder / "b").rename(tmp_path / "b-aside")
        assert fetch_dataset(revised, root) == folder
        upgraded = Manifest.read(folder)
        assert upgraded is not None and upgraded.records_content
        assert upgraded.ref == revised.reference
        assert sorted(upgraded.tasks) == ["a"]
        assert upgraded.task_digests["a"] is not None
        assert "clone" not in [args[0] for args in git_calls]
        assert check_manifest(folder) == upgraded

    def test_interrupted_repair_dropped_task_pin_is_removed_when_folder_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _init_registry_repo(tmp_path / "repo", ("a", "b", "c"))
        root = tmp_path / "datasets"
        initial = _dataset(repo, ("a", "b", "c"))
        folder = fetch_dataset(initial, root)

        # Remove b and c, interrupt repair before c is copied so c stays pinned without a digest and absent on disk.
        (folder / "b").rename(tmp_path / "b-removed")
        (folder / "c").rename(tmp_path / "c-removed")
        original_copytree = hub_module.shutil.copytree

        def fail_c(source: Path, *args: object, **kwargs: object) -> object:
            if source.name == "c":
                raise OSError("interrupted before copying c")
            return original_copytree(source, *args, **kwargs)

        monkeypatch.setattr(hub_module.shutil, "copytree", fail_c)
        with pytest.raises(OSError, match="interrupted before copying c"):
            fetch_dataset(initial, root)
        monkeypatch.setattr(hub_module.shutil, "copytree", original_copytree)

        interrupted = Manifest.read(folder)
        assert interrupted is not None and interrupted.records_content
        assert interrupted.task_digests["c"] is None and not (folder / "c").exists()

        # Registry revises ds@1.0 in place to drop c: pin is removed cleanly without error.
        assert fetch_dataset(_dataset(repo, ("a", "b")), root) == folder
        updated = Manifest.read(folder)
        assert updated is not None and sorted(updated.tasks) == ["a", "b"]
        assert check_manifest(folder) == updated

    def test_fetch_dataset_refuses_unknown_source_and_handles_incomplete_manifest_record(self, tmp_path: Path) -> None:
        repo = _init_registry_repo(tmp_path / "repo", ("a", "b"))
        root = tmp_path / "datasets"
        folder = fetch_dataset(_dataset(repo, ("a", "b")), root)
        revised = _dataset(repo, ("a",))

        # Unknown source must be refused with manifest untouched instead of silently rewritten to harbor-registry.
        (folder / "b").rename(tmp_path / "b-aside")
        good_text = (folder / MANIFEST_FILE).read_text()
        unknown_text = good_text.replace('source = "harbor-registry"', 'source = "gym-hub"', 1)
        (folder / MANIFEST_FILE).write_text(unknown_text)
        with pytest.raises(HubError, match="names source 'gym-hub'"):
            fetch_dataset(revised, root)
        assert (folder / MANIFEST_FILE).read_text() == unknown_text
        with pytest.raises(ManifestError, match="names source 'gym-hub'"):
            check_manifest(folder)

        # Incomplete digest-only record for a removed task b (missing git pin):
        # refused while b sits on disk, cleaned up once b is absent.
        (folder / MANIFEST_FILE).write_text(good_text)
        good_manifest = Manifest.read(folder)
        assert good_manifest is not None and good_manifest.task_digests["b"] is not None
        incomplete_text = (
            good_text.split('[tasks."b"]')[0] + f'[tasks."b"]\ndigest = "{good_manifest.task_digests["b"]}"\n'
        )
        (folder / MANIFEST_FILE).write_text(incomplete_text)
        (tmp_path / "b-aside").rename(folder / "b")
        with pytest.raises(HubError, match="b.*not in the registry"):
            fetch_dataset(revised, root)
        assert (folder / MANIFEST_FILE).read_text() == incomplete_text

        (folder / "b").rename(tmp_path / "b-aside")
        assert fetch_dataset(revised, root) == folder
        cleaned = Manifest.read(folder)
        assert cleaned is not None and sorted(cleaned.tasks) == ["a"]
        assert check_manifest(folder) == cleaned

    def test_unchanged_multi_task_rerun_avoids_quadratic_task_digests_and_still_refuses_missing_digest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fast-path unchanged reruns must stay O(N) without rebuilding Manifest.task_digests per task."""
        task_count = 50
        commit = "a" * 40
        git_url = "https://example.invalid/repo.git"
        root = tmp_path / "datasets"
        folder = (root / "ds-1.0").resolve()
        tasks = []
        pins = {}
        for index in range(task_count):
            name = f"task-{index:02d}"
            _write_task(folder / name, f"Solve {name}.\n")
            tasks.append(RegistryTask(name, git_url, commit, f"tasks/{name}"))
            pins[name] = {"git_url": git_url, "git_commit_id": commit, "path": f"tasks/{name}"}
        dataset = RegistryDataset("ds", "1.0", "", tuple(tasks))
        Manifest.build(folder, source=REGISTRY_SOURCE, pins=pins, ref=dataset.reference).write(folder)
        initial = check_manifest(folder)

        task_digests_calls = 0
        original_fget = Manifest.task_digests.fget
        assert original_fget is not None

        def counted_task_digests(self: Manifest) -> dict[str, str | None]:
            nonlocal task_digests_calls
            task_digests_calls += 1
            return original_fget(self)

        monkeypatch.setattr(Manifest, "task_digests", property(counted_task_digests))

        hashed: list[str] = []
        real_hash = manifest_module.content_hash

        def record_hash(path: Path) -> str:
            hashed.append(path.name)
            return real_hash(path)

        monkeypatch.setattr(hub_module, "content_hash", record_hash)
        monkeypatch.setattr(manifest_module, "content_hash", record_hash)
        writes = _record_manifest_writes(monkeypatch)
        git_calls = _record_git(monkeypatch)
        before_bytes = (folder / MANIFEST_FILE).read_bytes()

        assert fetch_dataset(dataset, root) == folder
        assert task_digests_calls == 0
        assert hashed == []
        assert writes == []
        assert git_calls == []
        assert (folder / MANIFEST_FILE).read_bytes() == before_bytes

        # Removing the digest from the last task must still be detected and refused without hashing or writing.
        last_name = f"task-{task_count - 1:02d}"
        broken_tasks = {
            name: ({k: v for k, v in entry.items() if k != "digest"} if name == last_name else dict(entry))
            for name, entry in initial.tasks.items()
        }
        Manifest(
            source=initial.source,
            digest=initial.digest,
            dataset_toml_digest=initial.dataset_toml_digest,
            dataset_files_digest=initial.dataset_files_digest,
            tasks=broken_tasks,
            ref=initial.ref,
        ).write(folder)
        writes.clear()
        task_digests_calls = 0
        broken_bytes = (folder / MANIFEST_FILE).read_bytes()

        with pytest.raises(HubError) as exc:
            fetch_dataset(dataset, root)
        assert exc.value.keep_manifest is True
        assert last_name in str(exc.value)
        assert "keep manifest.toml" in str(exc.value)
        assert task_digests_calls <= 1
        assert hashed == []
        assert writes == []
        assert git_calls == []
        assert (folder / MANIFEST_FILE).read_bytes() == broken_bytes

    def test_default_entry_pull_target_preserves_manifest_and_restores_pinned_commit_after_head_moves(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """When pulling into a committed entry's own folder (NEMO_GYM_DATASETS_DIR unset), refusing a
        same-reference dropped task or an unverified kept task must not tell the user to delete or move
        aside manifest.toml, so moving only the named task folders aside restores the original pinned
        commit even after upstream HEAD moves."""
        repo = _init_registry_repo(tmp_path / "repo", ("a", "b", "c"))
        old_head = _repo_head(repo)
        _, entry_dir = _setup_default_entry(tmp_path, monkeypatch)

        registry = [_dataset(repo, ("a", "b", "c"), version="1.0")]
        monkeypatch.setattr(hub_module, "load_registry", lambda cache_dir, *, refresh=False: list(registry))

        first_pull = pull_dataset("ds_entry")
        assert first_pull.folder == entry_dir
        assert {pin["git_commit_id"] for pin in first_pull.manifest.pins.values()} == {old_head}

        # Advance upstream HEAD on both a and c after the initial pull.
        (repo / "tasks" / "a" / "instruction.md").write_text("NEW UPSTREAM a\n")
        (repo / "tasks" / "c" / "instruction.md").write_text("NEW UPSTREAM c\n")
        assert _commit_repo(repo, "advance head") != old_head

        # Interrupt repair after b publishes and c lands on disk without a recorded digest.
        (entry_dir / "b").rename(tmp_path / "b-removed")
        (entry_dir / "c").rename(tmp_path / "c-removed")
        original_replace = manifest_module.os.replace
        publish_count = 0

        def fail_second_publish(src: Path | str, dst: Path | str) -> None:
            nonlocal publish_count
            if Path(dst) == entry_dir / MANIFEST_FILE:
                publish_count += 1
                if publish_count == 2:
                    raise OSError("interrupted manifest publication for c")
            original_replace(src, dst)

        monkeypatch.setattr(manifest_module.os, "replace", fail_second_publish)
        with pytest.raises(OSError, match="interrupted manifest publication for c"):
            pull_dataset("ds_entry")
        monkeypatch.setattr(manifest_module.os, "replace", original_replace)

        (entry_dir / "c" / "instruction.md").write_text("LOCAL EDIT ONLY\n")
        registry[:] = [_dataset(repo, ("a", "c"), version="1.0")]
        before_bytes = (entry_dir / MANIFEST_FILE).read_bytes()
        git_calls = _record_git(monkeypatch)
        parser = argparse.ArgumentParser(prog="gym dataset pull")

        # While dropped task b is still on disk, both pull_dataset and pull_target refuse b,
        # instruct keeping manifest.toml, and never suggest deleting/moving manifest.toml aside.
        with pytest.raises(HubError) as dropped_exc:
            pull_dataset("ds_entry")
        assert dropped_exc.value.keep_manifest is True
        dropped_msg = str(dropped_exc.value)
        assert f"Task folder(s) b in {entry_dir}" in dropped_msg
        assert "a previous fetch" in dropped_msg
        assert "for another version" not in dropped_msg
        assert "move only those task folder(s) aside" in dropped_msg
        assert "keep manifest.toml" in dropped_msg
        assert dropped_msg.endswith("run `gym dataset pull ds_entry` again")
        assert "delete, or move aside" not in dropped_msg
        assert "only the pulled task folders and manifest.toml" not in dropped_msg
        assert (entry_dir / MANIFEST_FILE).read_bytes() == before_bytes
        assert git_calls == []

        capsys.readouterr()
        with pytest.raises(SystemExit) as dropped_exit:
            pull_target(argparse.Namespace(target="ds_entry", _parser=parser), [])
        assert dropped_exit.value.code == 2
        dropped_err = capsys.readouterr().err
        assert f"Task folder(s) b in {entry_dir}" in dropped_err
        assert "move only those task folder(s) aside" in dropped_err
        assert "keep manifest.toml" in dropped_err
        assert "run `gym dataset pull ds_entry` again" in dropped_err
        assert "delete, or move aside" not in dropped_err
        assert "only the pulled task folders and manifest.toml" not in dropped_err
        assert "Traceback" not in dropped_err
        assert (entry_dir / MANIFEST_FILE).read_bytes() == before_bytes
        assert (entry_dir / "b" / "task.toml").is_file()
        assert git_calls == []

        # After moving only b aside, both pull_dataset and pull_target refuse unverified c
        # while still preserving manifest.toml.
        (entry_dir / "b").rename(tmp_path / "b-aside")

        with pytest.raises(HubError) as exc:
            pull_dataset("ds_entry")
        assert exc.value.keep_manifest is True
        msg = str(exc.value)
        assert str(entry_dir / "c") in msg
        assert "keep manifest.toml" in msg
        assert "run `gym dataset pull ds_entry` again" in msg
        assert "delete, or move aside" not in msg
        assert "only the pulled task folders and manifest.toml" not in msg
        assert git_calls == []

        capsys.readouterr()
        with pytest.raises(SystemExit) as exit_exc:
            pull_target(argparse.Namespace(target="ds_entry", _parser=parser), [])
        assert exit_exc.value.code == 2
        err = capsys.readouterr().err
        assert str(entry_dir / "c") in err
        assert "keep manifest.toml" in err
        assert "run `gym dataset pull ds_entry` again" in err
        assert "delete, or move aside" not in err
        assert "only the pulled task folders and manifest.toml" not in err
        assert "Traceback" not in err
        assert (entry_dir / MANIFEST_FILE).read_bytes() == before_bytes
        assert git_calls == []

        # Move only the named unverified task folder aside, keeping manifest.toml and committed entry files.
        (entry_dir / "c").rename(tmp_path / "c-aside")
        pull_target(argparse.Namespace(target="ds_entry", _parser=parser), [])
        out = capsys.readouterr().out
        assert f"Pulled harbor:ds@1.0 into {entry_dir} (entry ds_entry)" in out
        assert "2 task(s)" in out

        recovered = Manifest.read(entry_dir)
        assert recovered is not None
        assert sorted(recovered.tasks) == ["a", "c"]
        assert {pin["git_commit_id"] for pin in recovered.pins.values()} == {old_head}
        assert (entry_dir / "a" / "instruction.md").read_text() == "Solve task a.\n"
        assert (entry_dir / "c" / "instruction.md").read_text() == "Solve task c.\n"
        assert check_manifest(entry_dir) == recovered
        assert (entry_dir / "README.md").read_text() == "# ds_entry\n"
        assert (entry_dir / "ds_entry.yaml").read_text() == "sandbox: {}\n"

        prepared = prepare_target("ds_entry", output_root=tmp_path / "out_default")
        assert prepared.folder == entry_dir
        assert prepared.dataset_digest == recovered.digest
        jsonl_text = prepared.rows_path.read_text()
        assert "LOCAL EDIT ONLY" not in jsonl_text
        assert "NEW UPSTREAM a" not in jsonl_text
        assert "NEW UPSTREAM c" not in jsonl_text
        rows = [json.loads(line) for line in jsonl_text.splitlines()]
        by_id = {row["task_id"]["task_id"]: row for row in rows}
        assert sorted(by_id) == ["a", "c"]
        for name in ("a", "c"):
            row = by_id[name]
            assert row["task_input"]["task_data"]["_ng_digest"] == recovered.task_digests[name]
            prompt = row["task_input"]["responses_create_params"]["input"][0]["content"]
            assert f"Solve task {name}." in prompt

    def test_default_entry_complete_cache_in_place_drop_preserves_manifest_and_pin(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """On a complete default-entry cache (no interruption, no local edits), an in-place same-ref
        drop refuses the dropped folder without suggesting manifest.toml removal; moving only the
        dropped folder aside re-records the manifest with zero Git calls and keeps the pinned commit."""
        repo = _init_registry_repo(tmp_path / "repo", ("a", "b", "c"))
        old_head = _repo_head(repo)
        _, entry_dir = _setup_default_entry(tmp_path, monkeypatch)

        registry = [_dataset(repo, ("a", "b", "c"), version="1.0")]
        monkeypatch.setattr(hub_module, "load_registry", lambda cache_dir, *, refresh=False: list(registry))

        first_pull = pull_dataset("ds_entry")
        assert first_pull.folder == entry_dir
        assert sorted(first_pull.manifest.tasks) == ["a", "b", "c"]
        assert {pin["git_commit_id"] for pin in first_pull.manifest.pins.values()} == {old_head}
        assert check_manifest(entry_dir) == first_pull.manifest

        # Advance upstream HEAD on both a and c after the initial pull.
        (repo / "tasks" / "a" / "instruction.md").write_text("NEW UPSTREAM a\n")
        (repo / "tasks" / "c" / "instruction.md").write_text("NEW UPSTREAM c\n")
        assert _commit_repo(repo, "advance head") != old_head

        # Revise the declared version in place to drop only b.
        registry[:] = [_dataset(repo, ("a", "c"), version="1.0")]
        before_bytes = (entry_dir / MANIFEST_FILE).read_bytes()
        git_calls = _record_git(monkeypatch)
        parser = argparse.ArgumentParser(prog="gym dataset pull")

        with pytest.raises(HubError) as exc:
            pull_dataset("ds_entry")
        assert exc.value.keep_manifest is True
        msg = str(exc.value)
        assert f"Task folder(s) b in {entry_dir}" in msg
        assert "a previous fetch" in msg
        assert "for another version" not in msg
        assert "move only those task folder(s) aside" in msg
        assert "keep manifest.toml" in msg
        assert msg.endswith("run `gym dataset pull ds_entry` again")
        assert "delete, or move aside" not in msg
        assert "only the pulled task folders and manifest.toml" not in msg
        assert (entry_dir / MANIFEST_FILE).read_bytes() == before_bytes
        assert git_calls == []

        capsys.readouterr()
        with pytest.raises(SystemExit) as exit_exc:
            pull_target(argparse.Namespace(target="ds_entry", _parser=parser), [])
        assert exit_exc.value.code == 2
        err = capsys.readouterr().err
        assert f"Task folder(s) b in {entry_dir}" in err
        assert "move only those task folder(s) aside" in err
        assert "keep manifest.toml" in err
        assert "run `gym dataset pull ds_entry` again" in err
        assert "delete, or move aside" not in err
        assert "only the pulled task folders and manifest.toml" not in err
        assert "Traceback" not in err
        assert (entry_dir / MANIFEST_FILE).read_bytes() == before_bytes
        assert git_calls == []

        # Move only b aside, keeping manifest.toml: re-pulling makes zero Git calls and retains old_head.
        (entry_dir / "b").rename(tmp_path / "b-aside")
        pull_target(argparse.Namespace(target="ds_entry", _parser=parser), [])
        out = capsys.readouterr().out
        assert f"Pulled harbor:ds@1.0 into {entry_dir} (entry ds_entry)" in out
        assert "2 task(s)" in out
        assert git_calls == []

        updated = Manifest.read(entry_dir)
        assert updated is not None
        assert updated.ref == "harbor:ds@1.0"
        assert sorted(updated.tasks) == ["a", "c"]
        assert {pin["git_commit_id"] for pin in updated.pins.values()} == {old_head}
        assert updated.tasks["a"] == first_pull.manifest.tasks["a"]
        assert updated.tasks["c"] == first_pull.manifest.tasks["c"]
        assert check_manifest(entry_dir) == updated
        assert (entry_dir / "README.md").read_text() == "# ds_entry\n"
        assert (entry_dir / "ds_entry.yaml").read_text() == "sandbox: {}\n"

        prepared = prepare_target("ds_entry", output_root=tmp_path / "out_complete")
        assert prepared.folder == entry_dir
        assert prepared.dataset_digest == updated.digest
        jsonl_text = prepared.rows_path.read_text()
        assert "NEW UPSTREAM a" not in jsonl_text
        assert "NEW UPSTREAM c" not in jsonl_text
        rows = [json.loads(line) for line in jsonl_text.splitlines()]
        by_id = {row["task_id"]["task_id"]: row for row in rows}
        assert sorted(by_id) == ["a", "c"]
        for name in ("a", "c"):
            row = by_id[name]
            assert row["task_input"]["task_data"]["_ng_digest"] == updated.task_digests[name]
            prompt = row["task_input"]["responses_create_params"]["input"][0]["content"]
            assert f"Solve task {name}." in prompt
