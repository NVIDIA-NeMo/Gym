# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The real isolate_episode.sh: extra_env (thread caps) and the CPU slot reach every process.

Runs the sandbox as an episode does (user/PID/mount/net namespaces, own run dir only, Landlock)
and reads the environment and CPU affinity of a grandchild process, the way a code cell's shell
command runs. Needs unprivileged user namespaces and Landlock.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from responses_api_agents.nooa_agent.config import NOOASandboxConfig
from responses_api_agents.nooa_agent.local_sandbox_runner import SANDBOX_DIR, SandboxedNOOARunner


CAPS = {name: "2" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT")}
# Outside /tmp: the sandbox gets a private /tmp, so a venv interpreter under /tmp would vanish.
PYTHON = str(Path(sys.base_prefix) / "bin" / "python3")
# A code cell's shell command: the worker -> bash -> python.
PROBE = 'import subprocess, sys; subprocess.run(["bash", "-c", sys.executable + " code/child.py"], check=True)'
CHILD = f"""import json, os
names = {sorted(CAPS)!r}
oom = int(open("/proc/self/oom_score_adj").read())
print(json.dumps({{"env": {{k: os.environ.get(k) for k in names}}, "cpus": sorted(os.sched_getaffinity(0)), "oom": oom}}))
"""


def userns_available() -> bool:
    probe = ["unshare", "--user", "--map-root-user", "--mount", "--pid", "--fork", "true"]
    return subprocess.run(probe, capture_output=True).returncode == 0


@pytest.mark.skipif(not userns_available(), reason="needs unprivileged user namespaces")
@pytest.mark.parametrize("pinned", [True, False])
def test_thread_caps_and_cpu_slot_reach_a_grandchild_in_the_sandbox(pinned: bool) -> None:
    # Not under /tmp, which the sandbox covers (episode dirs live on shared storage).
    with tempfile.TemporaryDirectory(dir="/var/tmp") as base:
        run_probe(Path(base) / "runs", pinned)


def run_probe(runs: Path, pinned: bool) -> None:
    workspace = runs / "episodes" / "e1"
    for sub in ("logs", "task/tmp", "code", "submission"):
        (workspace / sub).mkdir(parents=True)
    (workspace / "code" / "child.py").write_text(CHILD)
    sandbox = NOOASandboxConfig(python=PYTHON, landlock_read_only=[sys.base_prefix], extra_env=CAPS)
    runner = SandboxedNOOARunner(sandbox=sandbox, server_client=None, model_server_name="policy", max_policy_calls=1)
    cpu = min(os.sched_getaffinity(0))
    env = runner.environment(
        {"workspace": str(workspace), "runs_root": str(runs)},
        "/tmp/nooa-relay-test/none.sock",  # never connected: the probe makes no model call
        cpu_list=str(cpu) if pinned else None,
    )

    result = subprocess.run(
        [str(SANDBOX_DIR / "isolate_episode.sh"), PYTHON, "-c", PROBE],
        env=env,
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    seen = json.loads(result.stdout.strip().splitlines()[-1])
    assert seen["env"] == CAPS
    assert seen["cpus"] == ([cpu] if pinned else sorted(os.sched_getaffinity(0)))
    assert seen["oom"] == 500  # agent code is the OOM killer's first choice
