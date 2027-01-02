# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runtime packs the programs that the pinned Hermes requires, and Hermes finds and runs them."""

import json
import os
import platform
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from nemo_gym.sandbox import SandboxPlatform
from responses_api_agents.hermes_agent import runtime, sandbox_runner
from responses_api_agents.hermes_agent.runtime import HERMES_EXCLUDED_PROGRAMS, host_python, source_checkout
from responses_api_agents.hermes_agent.sandbox import _HERMES_RUNTIME


def _pack(prefix: Path, sandbox: SandboxPlatform, excluded: tuple[str, ...] = HERMES_EXCLUDED_PROGRAMS) -> dict:
    programs = prefix / "hermes-programs"
    runtime.stage_programs(source_checkout(), programs, platform=sandbox, excluded=excluded)
    return json.loads((programs / "programs.json").read_text())


def _hermes(code: str, *, prefix: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run ``code`` with the pinned Hermes, as if its interpreter were installed at ``prefix``."""
    code = f"import sys; sys.prefix = {str(prefix)!r}\n{code}" if prefix else code
    return subprocess.run([str(host_python()), "-c", code], capture_output=True, text=True, timeout=120)


@pytest.fixture(scope="module")
def packed(tmp_path_factory) -> Path:
    """A prefix for a Linux task image. Only execute its programs on a matching host."""
    prefix = tmp_path_factory.mktemp("prefix")
    arch = "aarch64" if platform.machine() in {"aarch64", "arm64"} else "x86_64"
    _pack(prefix, SandboxPlatform(arch, "gnu"))
    return prefix


def test_every_program_hermes_installs_is_packed_or_excluded(packed) -> None:
    """A Hermes upgrade that adds a program packs it. One that drops an excluded program fails here."""
    selection = _hermes(
        "import json; from pm.registry import all_packages, tool_roots; print(json.dumps(tool_roots(all_packages())))"
    )
    selected = set(json.loads(selection.stdout))
    names = set(json.loads((packed / "hermes-programs/programs.json").read_text()))
    assert names | set(HERMES_EXCLUDED_PROGRAMS) == selected
    assert names and names.isdisjoint(HERMES_EXCLUDED_PROGRAMS)


def test_every_exclusion_says_why() -> None:
    assert all(reason.strip() for reason in runtime._RUNTIME["excluded-programs"].values())


def test_an_exclusion_that_another_hermes_release_lacks_is_ignored(tmp_path) -> None:
    """``hermes_version`` can select a release without one of the programs that the pinned release has."""
    sandbox = SandboxPlatform("x86_64", "gnu")
    assert _pack(tmp_path, sandbox, excluded=(*HERMES_EXCLUDED_PROGRAMS, "not-in-this-release"))


def test_programs_are_packed_from_a_cache_behind_a_symbolic_link(tmp_path) -> None:
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache/source").symlink_to(source_checkout())
    (tmp_path / "link").symlink_to("cache")
    programs = tmp_path / "programs"
    runtime.stage_programs(
        tmp_path / "link/source",
        programs,
        platform=SandboxPlatform("x86_64", "gnu"),
        excluded=HERMES_EXCLUDED_PROGRAMS,
    )
    packed = json.loads((programs / "programs.json").read_text())
    assert packed and all((programs / path).is_dir() for program in packed.values() for path in program["path"])


@pytest.mark.parametrize(("arch", "libc"), [("x86_64", "gnu"), ("aarch64", "gnu"), ("aarch64", "musl")])
def test_programs_are_packed_for_the_sandbox_not_this_machine(tmp_path, arch, libc) -> None:
    packed = _pack(tmp_path, SandboxPlatform(arch, libc))
    assert packed
    for program in packed.values():
        assert all((tmp_path / "hermes-programs" / directory).is_dir() for directory in program["path"])
        machine = {"x86_64": 62, "aarch64": 183}[arch]  # e_machine of the ELF header.
        executables = [path for path in (tmp_path / "hermes-programs" / program["entry"]).rglob("*") if path.is_file()]
        headers = [path.read_bytes()[:20] for path in executables]
        assert [header[18] for header in headers if header[:4] == b"\x7fELF"] == [machine]


def test_changing_the_exclusions_builds_another_runtime() -> None:
    assert replace(_HERMES_RUNTIME, excluded_programs=()).directory != _HERMES_RUNTIME.directory


def _break_packed_program(prefix: Path) -> str:
    programs = prefix / "hermes-programs"
    name, program = next(iter(json.loads((programs / "programs.json").read_text()).items()))
    for path in (programs / program["path"][0]).iterdir():
        if path.is_file() and os.access(path, os.X_OK):
            path.write_text("#!/bin/sh\nexit 1\n")
    return name


@pytest.mark.skipif(platform.system() != "Linux", reason="The packed programs are Linux executables")
def test_the_sandbox_check_runs_each_packed_program(packed, tmp_path) -> None:
    assert _hermes(runtime.PROGRAM_CHECK, prefix=packed).returncode == 0

    broken = tmp_path / "prefix"
    shutil.copytree(packed, broken)
    name = _break_packed_program(broken)
    result = _hermes(runtime.PROGRAM_CHECK, prefix=broken)
    assert result.returncode != 0 and f"Hermes cannot run its {name}" in result.stderr


@pytest.mark.skipif(platform.system() != "Linux", reason="The portable worker requires a Linux task image")
def test_portable_worker_rejects_a_broken_packed_program(packed, tmp_path, monkeypatch) -> None:
    """A prebuilt worker runs in the task image without the sandbox installer's import check."""
    venv = host_python().parent.parent
    prefix = tmp_path / "hermes-runtime"
    shutil.copytree(packed, prefix)
    (prefix / "bin").mkdir()
    (prefix / "bin/python3").symlink_to(venv / "bin/python")
    (prefix / "lib").symlink_to(venv / "lib")
    shutil.copyfile(venv / "pyvenv.cfg", prefix / "pyvenv.cfg")
    (prefix / "hermes-source").write_text(
        json.dumps({"default": runtime.HERMES_DEFAULT_SOURCE, "source": runtime.HERMES_SOURCE})
    )
    monkeypatch.setattr(runtime.sys, "prefix", str(tmp_path))
    assert runtime._host_python.__wrapped__() == prefix / "bin/python3"

    name = _break_packed_program(prefix)
    with pytest.raises(RuntimeError, match=f"Hermes cannot run its {name}"):
        runtime._host_python.__wrapped__()


def test_packed_programs_follow_the_tasks_own_tools_on_path(packed, monkeypatch) -> None:
    monkeypatch.setenv("PATH", "/task/bin")
    monkeypatch.setattr(sandbox_runner.sys, "prefix", str(packed))
    entries = sandbox_runner._add_packed_programs_to_path()
    packed_entries = json.loads((packed / "hermes-programs/programs.json").read_text()).values()
    assert entries == [program["entry"] for program in packed_entries]
    first, *rest = os.environ["PATH"].split(os.pathsep)
    assert first == "/task/bin" and rest and all(Path(directory).is_dir() for directory in rest)


def test_hermes_without_packed_programs_keeps_path(tmp_path, monkeypatch) -> None:
    """Hermes installed on the agent server's host has none."""
    monkeypatch.setenv("PATH", "/task/bin")
    monkeypatch.setattr(sandbox_runner.sys, "prefix", str(tmp_path))
    assert sandbox_runner._add_packed_programs_to_path() == []
    assert os.environ["PATH"] == "/task/bin"
