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

"""Entry point that runs inside the verification sandbox.

Usage: ``python sandbox_runner.py REQUEST_JSON RESULT_JSON``

Grades one submission with ``CCCEvaluator``. ``ProcessSandbox`` runs each of its shell
commands the way the NeMo Skills sandbox's ``execute_shell`` does, which is what the
competitive-coding baselines were scored with. The per-test time and memory limits come
from each problem's ``run.sh``.

``REQUEST_JSON`` holds ``entry``, ``problem_file``, ``config`` and, in a sandbox that stays up
(the verifier group an Environment Server lends), ``lock_path``: a file every runner in it
locks first, so one grade runs at a time, and ``cpu_cap_env_vars``: the thread-cap variables to
set from this sandbox's own CPUs where its environment does not set them.
"""

import asyncio
import fcntl
import json
import os
import resource
import signal
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

from ccc_eval import SANDBOX_KILLS_KEY, CCCEvaluator


# NeMo Skills sandbox default RLIMIT_AS/RLIMIT_DATA (NEMO_SKILLS_SANDBOX_MEM_LIMIT, 50 GiB).
# run.sh lowers the address-space limit to the problem's memory limit.
_MEM_LIMIT_KB = 50 * 1024 * 1024
_CGROUP_ROOT = Path("/sys/fs/cgroup")
_PROC_SELF_CGROUP = Path("/proc/self/cgroup")


class ProcessSandbox:
    """``ccc_eval``'s shell executor inside the grading sandbox.

    Like the NeMo Skills sandbox's ``execute_shell``: runs ``/bin/bash`` on a script file in a new session
    with the memory rlimits above, reports ``completed`` only for exit code 0, and cuts
    stdout/stderr at ``max_output_characters``. On a timeout it returns without waiting for
    processes that left bash's process group, such as a submission under run.sh's ``timeout``.
    Unlike Skills, a timeout kills bash's whole process group instead of only bash, and output
    that is not valid UTF-8 is decoded with ``errors="replace"`` where Skills fails the command.
    """

    async def execute_code(
        self,
        generated_code: str,
        std_input: str = "",
        language: str = "shell",
        timeout: float = 10.0,
        max_output_characters: int = 1000,
        session_id: object = None,
        traceback_verbosity: str = "plain",
    ) -> tuple[dict[str, str], None]:
        if language != "shell" or session_id is not None:
            raise ValueError("ProcessSandbox only runs stateless shell commands")
        with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, encoding="utf-8") as script:
            script.write(f"ulimit -v {_MEM_LIMIT_KB}\nulimit -d {_MEM_LIMIT_KB}\n{generated_code}")
        try:
            process = subprocess.Popen(
                ["/bin/bash", script.name],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                # Reap bash without waiting for its pipes, as Skills' subprocess.run does: run.sh's `timeout` puts
                # the submission in its own process group, out of killpg's reach, and it may still hold them open.
                process.wait()
                process.stdout.close()
                process.stderr.close()
                return {
                    "process_status": "timeout",
                    "stdout": "",
                    "stderr": f"Execution timed out after {timeout} seconds\n",
                }, None
        finally:
            os.unlink(script.name)

        result = {
            "process_status": "completed" if process.returncode == 0 else "error",
            "stdout": stdout.decode("utf-8", errors="replace"),
            "stderr": stderr.decode("utf-8", errors="replace"),
        }
        for key in ("stdout", "stderr"):
            if len(result[key]) > max_output_characters:
                result[key] = result[key][:max_output_characters] + "<output cut>"
        return result, None

    async def close(self) -> None:
        pass


def usable_cpus(cgroup_root: Path = _CGROUP_ROOT, proc_cgroup: Path = _PROC_SELF_CGROUP) -> float:
    """CPUs this process may run on: its CPU affinity, capped by the smallest CPU quota on its cgroup or an ancestor.

    A container's CPU limit is a cgroup quota (v2 ``cpu.max``, v1 ``cpu.cfs_quota_us``), and ``nproc`` still counts
    the host's CPUs. The quota can sit on a parent cgroup, such as a pod's, and the cgroup mount can show the host's
    whole tree (Docker's ``--cgroupns=host``) instead of starting at the container's cgroup, so every cgroup from this
    process's own (``/proc/self/cgroup``) up to the mount is read.
    """
    affinity = getattr(os, "sched_getaffinity", None)
    cpus = float(len(affinity(0)) if affinity else os.cpu_count() or 1)
    return min([cpus, *_cgroup_cpu_quotas(cgroup_root, proc_cgroup)])


def _cgroup_paths(proc_cgroup: Path) -> dict[str, str]:
    """This process's cgroup paths from ``/proc/self/cgroup``: ``""`` for cgroup v2, else each v1 controller's."""
    try:
        lines = proc_cgroup.read_text().splitlines()
    except OSError:
        lines = []  # Without /proc, the mount's own files are all there is to read.
    paths: dict[str, str] = {}
    for line in lines:
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, path = fields
        if hierarchy == "0" and not controllers:
            paths[""] = path
        for controller in controllers.split(","):
            if controller:
                paths[controller] = path
    return paths


def _cgroup_cpu_quotas(cgroup_root: Path, proc_cgroup: Path) -> list[float]:
    """The CPU quotas, in CPUs, set on this process's cgroup and its ancestors up to the cgroup mount."""
    paths = _cgroup_paths(proc_cgroup)
    unified_path, cpu_path = paths.get("", "/"), paths.get("cpu", "/")
    quotas = []
    for directory in _up_to_mount(cgroup_root, unified_path):
        try:
            quota, period = (directory / "cpu.max").read_text().split()[:2]
            if quota != "max":
                quotas.append(int(quota) / int(period))
        except (OSError, ValueError):
            continue
    for directory in _up_to_mount(cgroup_root / "cpu", cpu_path):
        try:
            quota = int((directory / "cpu.cfs_quota_us").read_text())
            if quota > 0:
                quotas.append(quota / int((directory / "cpu.cfs_period_us").read_text()))
        except (OSError, ValueError):
            continue
    return quotas


def cgroup_kills(cgroup_root: Path = _CGROUP_ROOT, proc_cgroup: Path = _PROC_SELF_CGROUP) -> dict[str, int]:
    """OOM kills and refused forks counted on this process's own cgroup, by counter (``"<file> <field>"``).

    cgroup v2 counts them in ``memory.events`` (``oom_kill``, its descendants included) and ``pids.events`` (``max``);
    v1 in the memory controller's ``memory.oom_control`` and the pids controller's ``pids.events``. Only the own cgroup
    is read: with Docker's ``--cgroupns=host`` an ancestor's counters include other containers. A counter that is not
    there is 0. Since Linux 6.11, cgroup v2 counts a refused fork only on the cgroup whose ``pids.max`` refused it and
    on that cgroup's ancestors, so a refusal by a parent's limit (for example a Kubernetes pod limit) is not seen here;
    Docker's ``--pids-limit`` is the container's own.
    """
    paths = _cgroup_paths(proc_cgroup)
    counters = (
        (cgroup_root, paths.get("", "/"), "memory.events", "oom_kill"),
        (cgroup_root, paths.get("", "/"), "pids.events", "max"),
        (cgroup_root / "memory", paths.get("memory", "/"), "memory.oom_control", "oom_kill"),
        (cgroup_root / "pids", paths.get("pids", "/"), "pids.events", "max"),
    )
    kills: dict[str, int] = {}
    for mount, cgroup_path, name, field in counters:
        # The own cgroup, or the mount itself when it is the own cgroup (cgroup v1 in Docker, see _up_to_mount).
        levels = _up_to_mount(mount, cgroup_path)
        own = levels[0] if levels[0].is_dir() else levels[-1]
        try:
            for line in (own / name).read_text().splitlines():
                key, _, value = line.partition(" ")
                if key == field:
                    kills[f"{name} {field}"] = kills.get(f"{name} {field}", 0) + int(value)
        except (OSError, ValueError):
            continue
    return kills


def _up_to_mount(mount: Path, cgroup_path: str) -> list[Path]:
    """The directory of ``cgroup_path`` under ``mount`` and each of its parents, down to ``mount`` itself.

    In a cgroup namespace the process's own cgroup is ``/``, the mount. On cgroup v1 the mount can be the process's
    own cgroup while ``/proc/self/cgroup`` names it from the host's root, so a directory that is not there is skipped
    and the mount is read anyway.
    """
    parts = [part for part in PurePosixPath(cgroup_path).parts if part not in ("/", ".", "..")]
    return [mount.joinpath(*parts[:depth]) for depth in range(len(parts), -1, -1)]


def _disable_core_dumps() -> None:
    # Hosts that pipe core dumps to a handler such as systemd-coredump ignore a zero RLIMIT_CORE, and a dump can
    # take seconds: long enough to turn a crashing submission into a timeout. The kernel skips piped dumps when the
    # limit is exactly one byte. Submissions inherit it.
    if resource.getrlimit(resource.RLIMIT_CORE)[1] != 0:
        resource.setrlimit(resource.RLIMIT_CORE, (1, 1))


def main(request_path: Path, result_path: Path) -> None:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    test_batch_size = int(request["config"].get("test_batch_size") or 1)
    cpus = usable_cpus()
    if cpus < test_batch_size:
        # Tests run test_batch_size at a time under wall-clock limits: on fewer CPUs they share them, and correct
        # submissions fail on time. Fail the grade, which the server masks, instead of scoring them 0.
        sys.exit(
            f"the sandbox has {cpus:g} CPUs, fewer than test_batch_size ({test_batch_size}): give the grading "
            f"sandbox at least {test_batch_size} CPUs or lower test_batch_size"
        )
    for name in request.get("cpu_cap_env_vars") or ():
        # Thread caps for what the tests run, from this sandbox's own CPUs: a lent group's are its owner's, which this
        # server's config does not know. A value the sandbox's environment already sets is kept.
        os.environ.setdefault(name, str(max(1, int(cpus))))
    if request.get("lock_path"):
        # One grade at a time in a sandbox that stays up: a runner left by an earlier /verify (whose client went away,
        # or that ran on another worker) finishes before this one's tests start their wall-clock limits. The lock is
        # held until this process exits; the tests do not inherit it.
        fcntl.flock(os.open(request["lock_path"], os.O_RDWR | os.O_CREAT, 0o600), fcntl.LOCK_EX)
    # Counted once this runner holds the sandbox, so what a runner an earlier /verify left behind is killed for is not
    # counted for this grade.
    kills_before = cgroup_kills()
    # Absolute: ccc_eval cds into per-test directories and exports TMPDIR relative to this path.
    work_dir = request_path.resolve().parent / "work"
    work_dir.mkdir(exist_ok=True)
    evaluator = CCCEvaluator(
        {
            **request["config"],
            "test_file": request["problem_file"],
            "shared_dir": str(work_dir),
        },
        sandbox_factory=ProcessSandbox,
    )
    try:
        result = asyncio.run(evaluator.eval_single(request["entry"]))
    finally:
        if evaluator.pool is not None:
            evaluator.pool.shutdown(wait=True)
    rose = {
        name: count - kills_before.get(name, 0)
        for name, count in cgroup_kills().items()
        if count > kills_before.get(name, 0)
    }
    if rose:
        # A compile or test the sandbox killed for its memory, or whose fork it refused, failed, and the grade stands:
        # the official judge scores a submission that forks or allocates until refused 0 too. The server warns, since a
        # sandbox too small for the grade fails correct code the same way (a test's own memory limit is its ulimit,
        # which fails the test without a kill).
        result[SANDBOX_KILLS_KEY] = rose
    # Publish atomically so the server never reads a partially written result.
    pending = result_path.with_name(result_path.name + ".pending")
    pending.write_text(json.dumps(result), encoding="utf-8")
    os.replace(pending, result_path)


if __name__ == "__main__":
    _disable_core_dumps()
    main(Path(sys.argv[1]), Path(sys.argv[2]))
