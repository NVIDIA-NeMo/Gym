# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run compute-eval's grader in the verifier sandbox, and tell "could not grade" apart from a wrong answer.

prepare.py copies this file into every task's tests/ folder and points tests/test.sh at it. compute-eval's grader
writes a reward for every outcome, so a sandbox without a usable GPU, or a problem the sandbox cannot run, would
score 0 like a wrong answer. Here both exit 75 (EX_TEMPFAIL) with no reward file, which Gym's harbor environment
server masks as `harbor:verifier_unavailable` for a separate verifier:

- before grading, when no GPU is usable (nvidia-smi lists none, or the CUDA driver finds no device);
- after grading, when the grader reports the problem as skipped (GPU or CUDA Toolkit too old for it).

A pass and a fail stay as compute-eval reports them. The submitted code runs as the grader's user, so it could write a
reward and kill the grader. The grader writes its reward last and then exits 0, so after any other exit the reward
files are removed, and Gym scores the missing reward 0. This does not stop code that attacks this script too; only
running the submitted code as another user would. Standard library only: it runs with the grader image's Python.
"""

import ctypes
import json
import shutil
import subprocess
import sys
from pathlib import Path


VERIFIER_UNAVAILABLE_EXIT_CODE = 75
GRADE_SCRIPT = Path(__file__).resolve().parent / "grade.sh"
REWARD_PATH = Path("/logs/verifier/reward.json")
# compute-eval's exporter gives the verifier 60 s on top of the grader's own time, and the GPU checks spend from it.
# Each answers in a few seconds on a healthy node, so short limits leave the rest to the grader.
NVIDIA_SMI_TIMEOUT_S = 20
CUDA_CHECK_TIMEOUT_S = 20
CUDA_CHECK_FLAG = "--check-cuda"


def cuda_problem() -> str | None:
    """Why the CUDA driver finds no device here, or None when it finds one."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError as error:
        return f"the CUDA driver library did not load: {error}"
    count = ctypes.c_int(0)
    status = cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count))
    if status != 0:
        return f"the CUDA driver did not start (CUresult {status})"
    if count.value < 1:
        return "the CUDA driver found no device"
    return None


def gpu_problem() -> str | None:
    """Why this sandbox has no usable GPU, or None when it has one."""
    try:
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"nvidia-smi -L did not run: {error}"
    if listed.returncode != 0 or "GPU " not in listed.stdout:
        return f"nvidia-smi -L listed no GPU (exit {listed.returncode}): {(listed.stdout + listed.stderr).strip()}"
    # In its own process, so a driver that hangs is a missing GPU and not a verifier timeout, which Gym scores 0.
    try:
        checked = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), CUDA_CHECK_FLAG],
            capture_output=True,
            text=True,
            timeout=CUDA_CHECK_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as error:
        return f"the CUDA driver did not answer: {error}"
    if checked.returncode != 0:
        return (checked.stdout + checked.stderr).strip() or f"the CUDA check exited {checked.returncode}"
    return None


def remove_rewards() -> None:
    """Remove every reward Gym would read: reward.json, and reward.txt, which it reads when there is no JSON file."""
    for path in (REWARD_PATH, REWARD_PATH.with_suffix(".txt")):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def graded_as_skipped(reward_path: Path) -> bool:
    try:
        reward = json.loads(reward_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(reward, dict) and bool(reward.get("skipped"))


def main() -> int:
    problem = gpu_problem()
    if problem is not None:
        print(f"compute-eval verifier: no usable GPU, so nothing was graded: {problem}", file=sys.stderr)
        return VERIFIER_UNAVAILABLE_EXIT_CODE
    graded = subprocess.run(["bash", str(GRADE_SCRIPT)])
    if graded.returncode != 0:
        remove_rewards()
        print(f"compute-eval verifier: the grader did not finish (exit {graded.returncode})", file=sys.stderr)
        # Never 75: a grader that broke while running submitted code must not mask the rollout.
        return 1
    if graded_as_skipped(REWARD_PATH):
        remove_rewards()
        print(
            "compute-eval verifier: the grader skipped this problem (this sandbox cannot run it), so no reward "
            "was kept. See graded_solution.json.",
            file=sys.stderr,
        )
        return VERIFIER_UNAVAILABLE_EXIT_CODE
    return 0


if __name__ == "__main__":
    # sys.exit prints a string and exits 1; None exits 0.
    sys.exit(cuda_problem() if CUDA_CHECK_FLAG in sys.argv[1:] else main())
