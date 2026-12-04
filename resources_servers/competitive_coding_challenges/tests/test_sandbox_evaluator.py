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
"""Tests for grading competitive-coding submissions in a provider sandbox."""

import asyncio
import fcntl
import importlib.util
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from nemo_gym.core import VERIFIER_ERROR
from nemo_gym.sandbox import CPU_CAP_ENV_VARS, AsyncSandbox, SandboxExecResult, SandboxHandle, SandboxSpec
from nemo_gym.sandbox.providers import create_provider
from nemo_gym.server_runtime import OwnedSandboxes, borrow
from nemo_gym.server_runtime.attempt_sandbox import VerifierSandboxConfig
from nemo_gym.verification import RUNNER_FILE, SandboxVerificationError
from resources_servers.competitive_coding_challenges.ccc_eval import SANDBOX_KILLS_KEY, _load_metadata_file
from resources_servers.competitive_coding_challenges.sandbox_evaluator import (
    _HARNESS_FILES,
    _RUNNER,
    DEFAULT_WORK_DIR,
    CCCSandboxConfig,
    evaluate_in_lent_sandbox,
    evaluate_in_sandbox,
    problem_file,
)
from resources_servers.competitive_coding_challenges.split_problem_metadata import split_problem_metadata


_REPO_ROOT = Path(__file__).resolve().parents[3]
_CCC_DIR = Path(__file__).resolve().parents[1]
# One test at a time: the runner refuses a sandbox with fewer CPUs than test_batch_size, and the tests that run it on
# this host must pass on a one-CPU machine.
_EVALUATOR_CONFIG = {"test_batch_size": 1, "time_scale": 1.0, "run_all_tests": False}
# A runner that hangs fails its test in a minute instead of the default hour.
_RUNNER_DEADLINE_S = 60
_RESULT = {"test_case_results": {"01-a": {"score": 5.0, "outputs": [{"test_name": "t1", "score": 1.0}]}}}


def _toy_metadata(compile_script: str, run_script: str, task_type: str = "Batch") -> dict:
    """One problem, two subtasks; tests carry their expected output for run.sh to compare."""
    return {
        "competition_id": "comp",
        "metadata": {
            "toy": {
                "name": "toy",
                "compile": compile_script,
                "run": run_script,
                "grader_files": [["graders/grader_config.json", json.dumps({"task_type": task_type})]],
                "subtasks": {
                    "01-a": {"aggregation": "min", "score": 5.0, "score_precision": 0, "test_names": ["t1", "t2"]},
                    "02-b": {"aggregation": "min", "score": 7.0, "score_precision": 0, "test_names": ["t3"]},
                },
                "all_tests": {
                    "t1": {"input": "2 3\n", "output": "5\n"},
                    "t2": {"input": "10 20\n", "output": "30\n"},
                    "t3": {"input": "1 1\n", "output": "2\n"},
                },
            }
        },
    }


def _entry(code: str, subtask: str = "01-a") -> dict:
    return {
        "competition_id": "comp",
        "name": "toy",
        "problem_id": "toy",
        "subtask": subtask,
        "generation": f"Here you go.\n```cpp\n{code}\n```",
    }


class _FakeProvider:
    """Records what the sandbox path asks of a provider and returns a canned result file."""

    name = "fake"

    def __init__(self, *, result_json=json.dumps(_RESULT)) -> None:
        self._result_json = result_json
        self.specs, self.uploads, self.execs, self.closed = [], [], [], 0

    async def create(self, spec):
        self.specs.append(spec)
        return SandboxHandle(sandbox_id="fake-1", provider_name=self.name, raw={})

    async def upload_file(self, handle, source_path, target_path):
        self.uploads.append((target_path, Path(source_path).read_text()))

    async def exec(self, handle, command, *, cwd=None, env=None, timeout_s=None, user=None):
        self.execs.append((command, timeout_s))
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    async def download_file(self, handle, source_path, target_path):
        Path(target_path).write_text(self._result_json)

    async def close(self, handle):
        self.closed += 1

    async def aclose(self):
        pass


async def _grade_with(provider, config=None, entry=None):
    return await evaluate_in_sandbox(
        entry or _entry("int main() {}"),
        evaluator_config=_EVALUATOR_CONFIG,
        provider=provider,
        config=config or CCCSandboxConfig(image="ccc-verifier:test", resources={"cpu": 4}),
        metadata={"benchmark": "ioi"},
    )


class TestSandboxLifecycle:
    async def test_request_spec_and_problem_file(self) -> None:
        provider = _FakeProvider()
        result = await _grade_with(provider)

        assert result == _RESULT
        (spec,) = provider.specs
        assert spec.image == "ccc-verifier:test"
        assert spec.env["OMP_NUM_THREADS"] == "4"
        uploads = dict(provider.uploads)
        # Each verification gets its own directory under the default work dir.
        call_dir = next(iter(uploads)).removeprefix("/tmp/ccc_verify/").split("/")[0]
        assert set(uploads) == {
            f"/tmp/ccc_verify/{call_dir}/ccc_eval.py",
            f"/tmp/ccc_verify/{call_dir}/sandbox_runner.py",
            f"/tmp/ccc_verify/{call_dir}/request.json",
        }
        request = json.loads(uploads[f"/tmp/ccc_verify/{call_dir}/request.json"])
        # Only identifiers travel with the request; test data stays in problem_data_dir.
        assert request["problem_file"] == "/data/ccc/comp/toy.jsonl"
        assert request["config"] == _EVALUATOR_CONFIG
        (command, timeout_s), *_ = provider.execs
        assert "sandbox_runner.py request.json result.json" in command
        assert timeout_s == 3600
        assert spec.ttl_s > spec.ready_timeout_s + timeout_s
        assert provider.closed == 1

    async def test_result_without_subtask_scores_is_verifier_error(self) -> None:
        provider = _FakeProvider(result_json='{"test_case_results": {"01-a": {"outputs": []}}}')
        with pytest.raises(SandboxVerificationError) as info:
            await _grade_with(provider)
        assert info.value.failure_kind == VERIFIER_ERROR
        assert provider.closed == 1


class TestLentSandbox:
    """The verifier group lent to /verify gets the same runner and request, in a directory of its own."""

    async def test_delivers_the_runner_and_request_into_a_new_directory_and_leaves_the_group(self) -> None:
        provider = _FakeProvider()
        sandbox = AsyncSandbox(provider)
        await sandbox.start(SandboxSpec(image="ccc-verifier:test"))
        config = CCCSandboxConfig(image="ccc-verifier:test", resources={"cpu": 4}, env={"EXTRA": "1"})

        result = await evaluate_in_lent_sandbox(
            sandbox, _entry("int main() {}"), evaluator_config=_EVALUATOR_CONFIG, config=config
        )

        assert result == _RESULT
        uploads = dict(provider.uploads)
        call_dir = next(iter(uploads)).rsplit("/", 1)[0]
        assert call_dir.startswith(f"{DEFAULT_WORK_DIR}/") and "/" not in call_dir.removeprefix(f"{DEFAULT_WORK_DIR}/")
        assert set(uploads) == {f"{call_dir}/{name}" for name in ("ccc_eval.py", RUNNER_FILE, "request.json")}
        assert uploads[f"{call_dir}/{RUNNER_FILE}"] == _RUNNER.read_text()
        assert json.loads(uploads[f"{call_dir}/request.json"]) == {
            "entry": _entry("int main() {}"),
            "problem_file": "/data/ccc/comp/toy.jsonl",
            "config": _EVALUATOR_CONFIG,
            # Every runner in the group locks it, so grades in one group never overlap.
            "lock_path": f"{DEFAULT_WORK_DIR}/.grade.lock",
            # The runner sets these from the group's own CPUs.
            "cpu_cap_env_vars": list(CPU_CAP_ENV_VARS),
        }
        command, timeout_s = provider.execs[-1]
        # The runner runs in the grade's own directory, with the image's python, under the server's deadline.
        assert command.startswith(f"cd {call_dir} && python3 {RUNNER_FILE} request.json result.json")
        assert timeout_s == config.exec_timeout_s
        # The grade started nothing and stopped nothing: the group is its owner's.
        assert len(provider.specs) == 1 and provider.closed == 0

    async def test_the_runner_gets_the_configured_env_but_no_thread_caps_from_this_servers_cpus(self) -> None:
        """A lent group's CPUs are its owner's, so the thread caps a fresh sandbox of config.resources gets are not
        sent; the runner sets them from the group's own CPUs (see TestThreadCaps)."""
        envs = []

        class _EnvProvider(_FakeProvider):
            async def exec(self, handle, command, *, cwd=None, env=None, timeout_s=None, user=None):
                envs.append(env)
                return await super().exec(handle, command, cwd=cwd, env=env, timeout_s=timeout_s, user=user)

        provider = _EnvProvider()
        sandbox = AsyncSandbox(provider)
        await sandbox.start(SandboxSpec(image="ccc-verifier:test"))
        config = CCCSandboxConfig(image="ccc-verifier:test", resources={"cpu": 4}, env={"EXTRA": "1"})

        await evaluate_in_lent_sandbox(
            sandbox, _entry("int main() {}"), evaluator_config=_EVALUATOR_CONFIG, config=config
        )

        assert envs[-1] == {"EXTRA": "1"}

    async def test_the_real_runner_grades_in_a_held_local_sandbox_as_in_a_fresh_one(self, tmp_path: Path) -> None:
        test_file = tmp_path / "metadata.json"
        test_file.write_text(json.dumps(_toy_metadata(_TOY_COMPILE, _TOY_RUN)))
        split_problem_metadata(str(test_file), tmp_path / "problems")
        config = CCCSandboxConfig(
            python=sys.executable, problem_data_dir=str(tmp_path / "problems"), exec_timeout_s=_RUNNER_DEADLINE_S
        )
        sandbox = AsyncSandbox({"local": {}})
        await sandbox.start(SandboxSpec())
        results = {}
        try:
            for code in ("// answer=5 answer=30", "// answer=5"):
                lent = await evaluate_in_lent_sandbox(
                    sandbox,
                    _entry(code),
                    evaluator_config=_EVALUATOR_CONFIG,
                    config=config,
                    work_dir=str(tmp_path / "group"),
                )
                fresh = await evaluate_in_sandbox(
                    _entry(code),
                    evaluator_config=_EVALUATOR_CONFIG,
                    provider={"local": {}},
                    config=config,
                    metadata={},
                    work_dir=str(tmp_path / "work"),
                )
                results[code] = (lent, fresh)
        finally:
            await sandbox.stop()

        for lent, fresh in results.values():
            assert {name: subtask["score"] for name, subtask in lent["test_case_results"].items()} == {
                name: subtask["score"] for name, subtask in fresh["test_case_results"].items()
            }
            assert lent["num_tests_run"] == fresh["num_tests_run"]
        assert results["// answer=5 answer=30"][0]["test_case_results"]["01-a"]["score"] == 5.0
        assert results["// answer=5"][0]["test_case_results"]["01-a"]["score"] == 0.0
        assert (tmp_path / "group" / ".grade.lock").exists()

    @pytest.mark.skipif(
        not Path("/proc/locks").exists(), reason="reads the runner's wait for the lock from /proc/locks"
    )
    def test_a_runner_waits_for_the_runner_that_holds_the_lock(self, tmp_path: Path) -> None:
        """In a group that stays up, a runner an earlier grade left running finishes before the next one's tests start
        their wall-clock limits."""
        test_file = tmp_path / "metadata.json"
        test_file.write_text(json.dumps(_toy_metadata(_TOY_COMPILE, _TOY_RUN)))
        split_problem_metadata(str(test_file), tmp_path / "problems")
        work = tmp_path / "work"
        work.mkdir()
        shutil.copy(_RUNNER, work / RUNNER_FILE)
        for name in _HARNESS_FILES:
            shutil.copy(_CCC_DIR / name, work / name)
        lock_path = tmp_path / ".grade.lock"
        request = {
            "entry": _entry("// answer=5 answer=30"),
            "problem_file": problem_file(str(tmp_path / "problems"), "comp", "toy"),
            "config": _EVALUATOR_CONFIG,
            "lock_path": str(lock_path),
        }
        (work / "request.json").write_text(json.dumps(request))
        # A shared hold: a runner that took only a shared lock would not wait for it, and two such runners would grade
        # at once.
        holder = os.open(lock_path, os.O_RDWR | os.O_CREAT)
        fcntl.flock(holder, fcntl.LOCK_SH)
        process = subprocess.Popen(
            [sys.executable, "-S", "-E", RUNNER_FILE, "request.json", "result.json"],
            cwd=work,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            deadline = time.monotonic() + 30
            while process.poll() is None and not _waits_for_flock(process.pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert process.poll() is None, "the runner graded while another runner held the group's lock"
            assert _waits_for_flock(process.pid)
            # It waits before it starts: no work directory and no result yet.
            assert not (work / "work").exists() and not (work / "result.json").exists()
            os.close(holder)  # the earlier runner exits
            holder = None
            assert process.wait(timeout=_RUNNER_DEADLINE_S) == 0
        finally:
            if holder is not None:
                os.close(holder)
            if process.poll() is None:
                process.kill()
                process.wait()
        assert json.loads((work / "result.json").read_text())["test_case_results"]["01-a"]["score"] == 5.0


def _waits_for_flock(pid: int) -> bool:
    """Whether process ``pid`` is blocked on an flock: /proc/locks lists such a waiter as ``N: -> FLOCK ... <pid> ...``."""
    return any(
        "->" in fields and "FLOCK" in fields and str(pid) in fields
        for fields in (line.split() for line in Path("/proc/locks").read_text().splitlines())
    )


def _load_runner():
    """sandbox_runner.py as a module, with the real ccc_eval beside it as in the sandbox, even when another test module
    registered a stand-in ``ccc_eval`` (test_app.py does)."""
    evaluator_spec = importlib.util.spec_from_file_location("ccc_eval", _CCC_DIR / "ccc_eval.py")
    evaluator = importlib.util.module_from_spec(evaluator_spec)
    evaluator_spec.loader.exec_module(evaluator)
    saved = sys.modules.get("ccc_eval")
    sys.modules["ccc_eval"] = evaluator
    try:
        spec = importlib.util.spec_from_file_location("ccc_sandbox_runner", _RUNNER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if saved is None:
            sys.modules.pop("ccc_eval", None)
        else:
            sys.modules["ccc_eval"] = saved
    return module


class TestUsableCpus:
    """Tests run test_batch_size at a time under wall-clock limits, so the runner checks the CPUs it may use."""

    _HOST = float(len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else float(os.cpu_count())

    @pytest.mark.parametrize(
        ("proc", "files", "expected"),
        [
            ("0::/\n", {"cpu.max": "200000 100000\n"}, 2.0),
            ("0::/\n", {"cpu.max": "150000 100000\n"}, 1.5),
            ("0::/\n", {"cpu.max": "max 100000\n"}, None),
            # Docker --cgroupns=host: the mount shows the host's tree, and the limit is on the container's own cgroup.
            ("0::/system.slice/docker-abc.scope\n", {"system.slice/docker-abc.scope/cpu.max": "200000 100000\n"}, 2.0),
            # A pod-level limit on a parent cgroup; the container's own sets none.
            (
                "0::/kubepods/pod1/ctr\n",
                {"kubepods/pod1/cpu.max": "200000 100000\n", "kubepods/pod1/ctr/cpu.max": "max 100000\n"},
                2.0,
            ),
            # The smallest quota on the way up wins.
            (
                "0::/kubepods/pod1/ctr\n",
                {"kubepods/pod1/cpu.max": "400000 100000\n", "kubepods/pod1/ctr/cpu.max": "150000 100000\n"},
                1.5,
            ),
            ("4:cpu,cpuacct:/\n", {"cpu/cpu.cfs_quota_us": "300000\n", "cpu/cpu.cfs_period_us": "100000\n"}, 3.0),
            (
                "4:cpu,cpuacct:/docker/abc\n",
                {"cpu/docker/abc/cpu.cfs_quota_us": "300000\n", "cpu/docker/abc/cpu.cfs_period_us": "100000\n"},
                3.0,
            ),
            # cgroup v1 in Docker: the mount is the container's own cgroup, which /proc names from the host's root.
            (
                "4:cpu,cpuacct:/docker/abc\n",
                {"cpu/cpu.cfs_quota_us": "300000\n", "cpu/cpu.cfs_period_us": "100000\n"},
                3.0,
            ),
            ("4:cpu,cpuacct:/\n", {"cpu/cpu.cfs_quota_us": "-1\n", "cpu/cpu.cfs_period_us": "100000\n"}, None),
            # No /proc: the mount's own quota still counts.
            (None, {"cpu.max": "200000 100000\n"}, 2.0),
            ("0::/\n", {}, None),
        ],
        ids=[
            "v2-quota",
            "v2-fraction",
            "v2-unlimited",
            "v2-host-cgroupns",
            "v2-parent-limit",
            "v2-smallest",
            "v1-quota",
            "v1-nested",
            "v1-mount-is-own",
            "v1-unlimited",
            "no-proc",
            "none",
        ],
    )
    def test_the_smallest_cgroup_quota_from_its_own_cgroup_up_caps_the_affinity(
        self, tmp_path: Path, proc: str | None, files: dict, expected: float | None
    ) -> None:
        mount = tmp_path / "cgroup"
        mount.mkdir()
        for name, text in files.items():
            (mount / name).parent.mkdir(parents=True, exist_ok=True)
            (mount / name).write_text(text)
        proc_cgroup = tmp_path / "proc_self_cgroup"
        if proc is not None:
            proc_cgroup.write_text(proc)
        usable = _load_runner().usable_cpus(mount, proc_cgroup)
        assert usable == (self._HOST if expected is None else min(self._HOST, expected))

    @pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="CPU affinity is Linux-only")
    def test_the_cpu_affinity_bounds_the_cpus_on_a_host_with_more(self, tmp_path: Path, monkeypatch) -> None:
        """A process pinned to fewer CPUs than the host has (taskset, a cpuset) may use only those."""
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
        mount = tmp_path / "cgroup"
        mount.mkdir()
        assert _load_runner().usable_cpus(mount, tmp_path / "no_proc_cgroup") == 1.0

    @pytest.mark.parametrize("lent", [False, True], ids=["fresh", "lent"])
    @pytest.mark.parametrize("cpus", [2.0, 3.5, 4.0, 8.0])
    def test_the_runner_grades_only_with_at_least_test_batch_size_cpus(
        self, tmp_path: Path, monkeypatch, cpus: float, lent: bool
    ) -> None:
        runner = _load_runner()
        monkeypatch.setattr(runner, "usable_cpus", lambda: cpus)
        request = tmp_path / "request.json"
        problem = str(tmp_path / "absent.jsonl")
        payload = {"entry": {"problem_id": "toy"}, "problem_file": problem, "config": {"test_batch_size": 4}}
        if lent:
            # A lent group's CPUs are its owner's, which this server's config does not know.
            payload["lock_path"] = str(tmp_path / ".grade.lock")
        request.write_text(json.dumps(payload))

        if cpus < 4:
            with pytest.raises(SystemExit, match=rf"the sandbox has {cpus:g} CPUs, fewer than test_batch_size \(4\)"):
                runner.main(request, tmp_path / "result.json")
            assert not (tmp_path / "work").exists()
        else:
            # Past the check it starts grading, and stops here only because the problem file is absent.
            with pytest.raises(FileNotFoundError, match="does not exist"):
                runner.main(request, tmp_path / "result.json")
        assert not (tmp_path / "result.json").exists()


class TestCgroupKills:
    """OOM kills and refused forks during a grade: counted on the runner's own cgroup, and reported with the grade,
    which stands."""

    @pytest.mark.parametrize(
        "proc, files, expected",
        [
            (
                "0::/\n",
                {"memory.events": "low 0\nhigh 0\nmax 0\noom 1\noom_kill 1\n", "pids.events": "max 2\n"},
                {"memory.events oom_kill": 1, "pids.events max": 2},
            ),
            # Docker's --cgroupns=host: the own cgroup sits under the host's root; an ancestor's counters are others'.
            (
                "0::/system.slice/docker-abc.scope\n",
                {
                    "system.slice/docker-abc.scope/memory.events": "oom_kill 1\n",
                    "system.slice/memory.events": "oom_kill 5\n",
                },
                {"memory.events oom_kill": 1},
            ),
            (
                "9:memory:/docker/abc\n8:pids:/docker/abc\n",
                {
                    "memory/docker/abc/memory.oom_control": "oom_kill_disable 0\nunder_oom 0\noom_kill 2\n",
                    "pids/docker/abc/pids.events": "max 1\n",
                },
                {"memory.oom_control oom_kill": 2, "pids.events max": 1},
            ),
            # cgroup v1 in Docker: the mount is the container's own cgroup, which /proc names from the host's root.
            (
                "9:memory:/docker/abc\n",
                {"memory/memory.oom_control": "oom_kill 4\n"},
                {"memory.oom_control oom_kill": 4},
            ),
            ("0::/\n", {}, {}),
        ],
        ids=["v2", "v2-host-cgroupns", "v1-nested", "v1-mount-is-own", "none"],
    )
    def test_kills_are_counted_on_the_own_cgroup_only(self, tmp_path: Path, proc: str, files: dict, expected) -> None:
        mount = tmp_path / "cgroup"
        mount.mkdir()
        for name, text in files.items():
            (mount / name).parent.mkdir(parents=True, exist_ok=True)
            (mount / name).write_text(text)
        proc_cgroup = tmp_path / "proc_self_cgroup"
        proc_cgroup.write_text(proc)
        assert _load_runner().cgroup_kills(mount, proc_cgroup) == expected

    @pytest.mark.parametrize("killed", [False, True])
    def test_a_grade_the_sandbox_killed_in_stands_and_carries_the_counts_that_rose(
        self, tmp_path: Path, monkeypatch, killed: bool
    ) -> None:
        """The official judge scores a submission that forks or allocates until refused 0, so the grade stands; the
        server warns from the counts, since a sandbox too small for the grade fails correct code the same way."""
        runner = _load_runner()
        monkeypatch.setattr(runner, "usable_cpus", lambda: 8.0)
        before = {"memory.events oom_kill": 2, "pids.events max": 3}
        after = {**before, "pids.events max": 5} if killed else before
        counts = iter([before, after])
        monkeypatch.setattr(runner, "cgroup_kills", lambda: next(counts))

        class _Evaluator:
            pool = None

            def __init__(self, *_args, **_kwargs) -> None:
                pass

            async def eval_single(self, _entry: dict) -> dict:
                return {"score": 0.0}  # what a killed compile or test scores

        monkeypatch.setattr(runner, "CCCEvaluator", _Evaluator)
        request = tmp_path / "request.json"
        request.write_text(
            json.dumps({"entry": {"problem_id": "toy"}, "problem_file": "unused", "config": {"test_batch_size": 1}})
        )
        result = tmp_path / "result.json"

        runner.main(request, result)

        reported = {SANDBOX_KILLS_KEY: {"pids.events max": 2}} if killed else {}
        assert json.loads(result.read_text()) == {"score": 0.0, **reported}

    def test_the_kill_baseline_is_read_once_this_runner_holds_the_sandbox(self, tmp_path: Path, monkeypatch) -> None:
        """A runner an earlier /verify left in a lent group may still be grading: what it is killed for before this
        runner takes the grade lock is not this grade's."""
        runner = _load_runner()
        monkeypatch.setattr(runner, "usable_cpus", lambda: 8.0)
        order = []
        monkeypatch.setattr(runner.fcntl, "flock", lambda *_args: order.append("lock"))

        def kills() -> dict[str, int]:
            order.append("kills")
            return {}

        monkeypatch.setattr(runner, "cgroup_kills", kills)

        class _Evaluator:
            pool = None

            def __init__(self, *_args, **_kwargs) -> None:
                pass

            async def eval_single(self, _entry: dict) -> dict:
                return {"score": 1.0}

        monkeypatch.setattr(runner, "CCCEvaluator", _Evaluator)
        request = tmp_path / "request.json"
        request.write_text(
            json.dumps(
                {
                    "entry": {"problem_id": "toy"},
                    "problem_file": "unused",
                    "config": {"test_batch_size": 1},
                    "lock_path": str(tmp_path / ".grade.lock"),
                }
            )
        )

        runner.main(request, tmp_path / "result.json")

        assert order == ["lock", "kills", "kills"]


class TestThreadCaps:
    """In a lent group, the runner sets the thread caps a fresh sandbox gets, from the group's own CPUs."""

    def test_the_runner_caps_threads_at_its_cpus_and_keeps_what_the_sandbox_sets(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        runner = _load_runner()
        monkeypatch.setattr(runner, "usable_cpus", lambda: 3.5)
        # Recorded first, so the value the runner sets in this process is removed after the test.
        monkeypatch.setenv("OMP_NUM_THREADS", "")
        monkeypatch.delenv("OMP_NUM_THREADS")
        monkeypatch.setenv("GOMAXPROCS", "1")
        request = tmp_path / "request.json"
        request.write_text(
            json.dumps(
                {
                    "entry": {"problem_id": "toy"},
                    "problem_file": str(tmp_path / "absent.jsonl"),
                    "config": {"test_batch_size": 2},
                    "cpu_cap_env_vars": ["OMP_NUM_THREADS", "GOMAXPROCS"],
                }
            )
        )

        # The caps are set before grading starts, which stops here only because the problem file is absent.
        with pytest.raises(FileNotFoundError):
            runner.main(request, tmp_path / "result.json")

        assert os.environ["OMP_NUM_THREADS"] == "3"
        assert os.environ["GOMAXPROCS"] == "1"


def test_problem_file_sanitizes_identifiers() -> None:
    assert problem_file("/data", "ioi 26", "a/b") == "/data/ioi_26/a_b.jsonl"
    assert problem_file("/data", None, "toy") == "/data/_/toy.jsonl"


def test_split_problem_metadata_round_trips(tmp_path: Path) -> None:
    test_file = tmp_path / "metadata.json"
    test_file.write_text(json.dumps(_toy_metadata("true", "echo 1")))

    assert split_problem_metadata(str(test_file), tmp_path / "problems") == 1
    by_competition, _ = _load_metadata_file(problem_file(str(tmp_path / "problems"), "comp", "toy"))
    original, _ = _load_metadata_file(str(test_file))
    assert by_competition == original


def test_split_problem_metadata_streams_like_the_evaluator_load(tmp_path: Path) -> None:
    # Several lines, two competitions, and one problem repeated: the later line must win, as it
    # does when the evaluator loads the whole file.
    first = _toy_metadata("true", "echo 1")
    other = {"competition_id": "other", "metadata": {"toy2": _toy_metadata("true", "echo 2")["metadata"]["toy"]}}
    replaced = _toy_metadata("true", "echo 3")
    test_file = tmp_path / "metadata.jsonl"
    test_file.write_text("\n".join(json.dumps(entry) for entry in (first, other, replaced)) + "\n\n")

    assert split_problem_metadata(str(test_file), tmp_path / "problems") == 2
    original, _ = _load_metadata_file(str(test_file))
    for competition_id, problem_id in (("comp", "toy"), ("other", "toy2")):
        split, _ = _load_metadata_file(problem_file(str(tmp_path / "problems"), competition_id, problem_id))
        assert split == {competition_id: {problem_id: original[competition_id][problem_id]}}
    assert original["comp"]["toy"]["run"] == "echo 3"


def test_uploaded_harness_imports_with_the_standard_library_only(tmp_path: Path) -> None:
    # The image has only Python's standard library, and the runner imports the uploaded ccc_eval as a top-level module.
    shutil.copy(_RUNNER, tmp_path / RUNNER_FILE)
    for name in _HARNESS_FILES:
        shutil.copy(_CCC_DIR / name, tmp_path / name)
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); import sandbox_runner",
            tmp_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


class TestProcessSandbox:
    """The executor that replaces the NeMo Skills sandbox inside the verification sandbox."""

    @pytest.fixture(scope="class")
    def process_sandbox(self):
        return _load_runner().ProcessSandbox()

    def _run(self, sandbox, command: str, **kwargs) -> dict:
        return asyncio.run(sandbox.execute_code(command, language="shell", **kwargs))[0]

    def test_status_follows_exit_code(self, process_sandbox) -> None:
        assert self._run(process_sandbox, "echo ok", timeout=10) == {
            "process_status": "completed",
            "stdout": "ok\n",
            "stderr": "",
        }
        assert self._run(process_sandbox, "echo bad >&2; exit 3", timeout=10)["process_status"] == "error"

    def test_timeout_kills_the_process_group(self, process_sandbox, tmp_path: Path) -> None:
        marker = tmp_path / "survived"
        result = self._run(process_sandbox, f"(sleep 2; touch {marker}) & sleep 30", timeout=0.5)
        assert result == {
            "process_status": "timeout",
            "stdout": "",
            "stderr": "Execution timed out after 0.5 seconds\n",
        }
        # The background child was in bash's process group, so it died before touching the marker.
        time.sleep(2.5)
        assert not marker.exists()

    @pytest.mark.skipif(shutil.which("timeout") is None, reason="needs GNU timeout")
    def test_timeout_does_not_wait_for_processes_outside_the_group(self, process_sandbox) -> None:
        # run.sh's `timeout` moves the submission into its own process group, which killpg does not reach.
        start = time.monotonic()
        result = self._run(process_sandbox, "timeout 3 sleep 3", timeout=0.5)
        assert result["process_status"] == "timeout"
        assert time.monotonic() - start < 2.5

    def test_output_is_cut_like_the_skills_sandbox(self, process_sandbox) -> None:
        result = self._run(process_sandbox, "printf '%05000d' 0", timeout=10, max_output_characters=10)
        assert result["stdout"] == "0" * 10 + "<output cut>"

    def test_applies_the_skills_memory_rlimits(self, process_sandbox) -> None:
        result = self._run(process_sandbox, "ulimit -v; ulimit -d", timeout=10)
        assert result["stdout"].split() == [str(50 * 1024 * 1024)] * 2


# compile.sh/run.sh in the shape the IOI scripts use, without needing a compiler on the test host:
# the "binary" is the submitted source, and a test passes if it contains the expected sum.
_TOY_COMPILE = "#!/bin/bash\ncp graders/toy.cpp compiled_solution\n"
_TOY_RUN = (
    "#!/bin/bash\n"
    'expected=$(tr -d "\\n" < correct_output.txt)\n'
    'if grep -q "answer=$expected" compiled_solution; then echo 1; else echo 0; fi\n'
)


class TestLocalProvider:
    """The real runner and evaluator through the unisolated `local` provider."""

    async def _grade_locally(
        self, tmp_path: Path, code: str, subtask: str = "01-a", run_script: str = _TOY_RUN
    ) -> dict:
        test_file = tmp_path / "metadata.json"
        test_file.write_text(json.dumps(_toy_metadata(_TOY_COMPILE, run_script)))
        split_problem_metadata(str(test_file), tmp_path / "problems")
        config = CCCSandboxConfig(
            python=sys.executable, problem_data_dir=str(tmp_path / "problems"), exec_timeout_s=_RUNNER_DEADLINE_S
        )
        return await evaluate_in_sandbox(
            _entry(code, subtask),
            evaluator_config=_EVALUATOR_CONFIG,
            provider={"local": {}},
            config=config,
            metadata={},
            work_dir=str(tmp_path / "work"),
        )

    async def test_passing_submission_scores_the_target_subtask(self, tmp_path: Path) -> None:
        result = await self._grade_locally(tmp_path, "// answer=5 answer=30")
        subtask = result["test_case_results"]["01-a"]
        assert subtask["score"] == 5.0
        assert sorted(output["test_name"] for output in subtask["outputs"]) == ["t1", "t2"]
        # Only the target subtask's tests run.
        assert result["test_case_results"]["02-b"]["outputs"] == []

    async def test_first_failure_stops_a_min_subtask(self, tmp_path: Path) -> None:
        result = await self._grade_locally(tmp_path, "// answer=5")
        subtask = result["test_case_results"]["01-a"]
        assert subtask["score"] == 0.0
        assert {output["test_name"]: output["score"] for output in subtask["outputs"]}["t2"] == 0.0

    async def test_code_that_cannot_be_written_as_utf8_fails_to_compile(self, tmp_path: Path) -> None:
        # A lone surrogate comes from the model. A runner failure would be masked and drop the penalty.
        result = await self._grade_locally(tmp_path, "// \ud800 answer=5 answer=30")
        subtask = result["test_case_results"]["01-a"]
        assert subtask["score"] == 0.0
        assert subtask["outputs"][0]["compile_success"] is False
        assert "surrogates not allowed" in subtask["outputs"][0]["compile_stderr"]

    @pytest.mark.skipif(not Path("/proc/self/limits").exists(), reason="reads /proc/self/limits")
    @pytest.mark.skipif(
        resource.getrlimit(resource.RLIMIT_CORE)[1] == 0,
        reason="the hard RLIMIT_CORE is 0, so the runner cannot set it to one byte",
    )
    async def test_submissions_cannot_dump_core(self, tmp_path: Path) -> None:
        # A one-byte RLIMIT_CORE keeps piped core dumps from stalling a crashing submission past its time limit.
        run_script = "#!/bin/bash\n[ \"$(awk '/^Max core file size/ {print $5, $6}' /proc/self/limits)\" = '1 1' ] && echo 1 || echo 0\n"
        result = await self._grade_locally(tmp_path, "// any", run_script=run_script)
        assert result["test_case_results"]["01-a"]["score"] == 5.0

    async def test_missing_problem_data_is_verifier_error(self, tmp_path: Path) -> None:
        config = CCCSandboxConfig(
            python=sys.executable, problem_data_dir=str(tmp_path / "absent"), exec_timeout_s=_RUNNER_DEADLINE_S
        )
        with pytest.raises(SandboxVerificationError) as info:
            await evaluate_in_sandbox(
                _entry("// answer=5"),
                evaluator_config=_EVALUATOR_CONFIG,
                provider={"local": {}},
                config=config,
                metadata={},
                work_dir=str(tmp_path / "work"),
            )
        assert info.value.failure_kind == VERIFIER_ERROR
        assert "does not exist" in str(info.value)


_DOCKER_IMAGE = os.environ.get("CCC_SANDBOX_IMAGE")
# A real compile and run with the image's g++, under a wall-clock limit like the IOI run.sh.
_GPP_COMPILE = "#!/bin/bash\ng++ -std=gnu++20 -O2 -pipe -o graders/toy graders/toy.cpp\n"
_GPP_RUN = (
    "#!/bin/bash\n"
    "timeout --preserve-status 1 ./graders/toy < input.txt > out.txt\n"
    "if [ $? -ne 0 ]; then echo 0; exit 0; fi\n"
    "diff -bq out.txt correct_output.txt > /dev/null && echo 1 || echo 0\n"
)


@pytest.mark.skipif(
    shutil.which("docker") is None or not _DOCKER_IMAGE,
    reason="needs docker and CCC_SANDBOX_IMAGE built from sandbox/",
)
class TestDockerProvider:
    async def _grade(
        self,
        tmp_path: Path,
        code: str,
        cpu: float = 2,
        evaluator_config: dict = _EVALUATOR_CONFIG,
        run_args: tuple[str, ...] = (),
    ) -> dict:
        test_file = tmp_path / "metadata.json"
        test_file.write_text(json.dumps(_toy_metadata(_GPP_COMPILE, _GPP_RUN)))
        split_problem_metadata(str(test_file), tmp_path / "problems")
        docker_config = yaml.safe_load(
            (_REPO_ROOT / "nemo_gym/sandbox/providers/docker/configs/docker.yaml").read_text()
        )["sandbox"]["docker"]
        config = CCCSandboxConfig(
            image=_DOCKER_IMAGE,
            resources={"cpu": cpu, "memory_mib": 4096},
            provider_options={"volumes": [f"{tmp_path / 'problems'}:/data/ccc:ro"], "run_args": list(run_args)},
            exec_timeout_s=_RUNNER_DEADLINE_S,
        )
        return await evaluate_in_sandbox(
            _entry(code),
            evaluator_config=evaluator_config,
            provider={"docker": docker_config},
            config=config,
            metadata={},
        )

    async def test_compiles_and_runs_with_the_image_toolchain(self, tmp_path: Path) -> None:
        result = await self._grade(tmp_path, "int main() { long long a, b; cin >> a >> b; cout << a + b << endl; }")
        assert result["test_case_results"]["01-a"]["score"] == 5.0

    async def test_wall_clock_limit_fails_the_test(self, tmp_path: Path) -> None:
        result = await self._grade(tmp_path, "int main() { while (true) {} }")
        assert result["test_case_results"]["01-a"]["score"] == 0.0

    @pytest.mark.parametrize("cgroupns", ["private", "host"])
    async def test_a_container_with_fewer_cpus_than_the_test_batch_is_not_graded(
        self, tmp_path: Path, cgroupns: str
    ) -> None:
        # Docker's --cpus is a cgroup quota; nproc in the container still counts the host's CPUs. With the host's
        # cgroup namespace the quota sits on the container's cgroup deep in the host's tree, not at the mount.
        with pytest.raises(SandboxVerificationError) as info:
            await self._grade(
                tmp_path,
                "int main() {}",
                cpu=1,
                evaluator_config={**_EVALUATOR_CONFIG, "test_batch_size": 2},
                run_args=(f"--cgroupns={cgroupns}",),
            )
        assert info.value.failure_kind == VERIFIER_ERROR
        assert "the sandbox has 1 CPUs, fewer than test_batch_size (2)" in str(info.value)

    async def test_grades_in_a_borrowed_verifier_group_with_no_network(self, tmp_path: Path) -> None:
        """A group started as the Environment Server starts the verifier's (no network, problem data mounted), borrowed
        and graded in as /verify does, and left running for its owner."""
        test_file = tmp_path / "metadata.json"
        test_file.write_text(json.dumps(_toy_metadata(_GPP_COMPILE, _GPP_RUN)))
        split_problem_metadata(str(test_file), tmp_path / "problems")
        docker_config = yaml.safe_load(
            (_REPO_ROOT / "nemo_gym/sandbox/providers/docker/configs/docker.yaml").read_text()
        )["sandbox"]["docker"]
        named_configs = {"sandbox": {"docker": docker_config}}
        owned = OwnedSandboxes(
            create_provider({"docker": docker_config}),
            state_dir=None,
            server_name="ccc_test_environment_server",
            provider_config_ref="sandbox",
            owns_provider=True,
            global_config=named_configs,
        )
        verifier = VerifierSandboxConfig(
            provider="sandbox",
            ttl_s=600,
            resources={"cpu": 2, "memory_mib": 4096},
            provider_options={"volumes": [f"{tmp_path / 'problems'}:/data/ccc:ro"]},
        )
        config = CCCSandboxConfig(image=_DOCKER_IMAGE, exec_timeout_s=_RUNNER_DEADLINE_S)
        key = f"ccc-test-{os.getpid()}"
        try:
            group = await owned.create(key, owned.spec(verifier, image=_DOCKER_IMAGE, workdir=DEFAULT_WORK_DIR))
            await group.exec(f"mkdir -p {DEFAULT_WORK_DIR}", cwd="/")
            sandbox = await borrow(await owned.access(key, workdir=DEFAULT_WORK_DIR), named_configs=named_configs)
            try:
                right = await evaluate_in_lent_sandbox(
                    sandbox,
                    _entry("int main() { long long a, b; cin >> a >> b; cout << a + b << endl; }"),
                    evaluator_config=_EVALUATOR_CONFIG,
                    config=config,
                )
                wrong = await evaluate_in_lent_sandbox(
                    sandbox,
                    _entry("int main() { cout << 0 << endl; }"),
                    evaluator_config=_EVALUATOR_CONFIG,
                    config=config,
                )
                # Only loopback: a host without internet would also fail a connection, but its containers have eth0.
                interfaces = await sandbox.exec("ls /sys/class/net", timeout_s=30)
            finally:
                await sandbox.disconnect()
            # The borrower released its client; the group is still up for its owner to stop.
            assert (await group.exec("true", cwd="/")).return_code == 0
        finally:
            await owned.stop(key)
            await owned.aclose()
        assert right["test_case_results"]["01-a"]["score"] == 5.0
        assert wrong["test_case_results"]["01-a"]["score"] == 0.0
        assert interfaces.stdout.split() == ["lo"]
