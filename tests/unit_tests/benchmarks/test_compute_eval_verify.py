# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""benchmarks/compute_eval/verify.py: exit 75 with no reward when grading is not possible, else the grader's result."""

import json
import subprocess
from pathlib import Path

import pytest

from benchmarks.compute_eval import verify
from environment_servers.harbor.verifier import VERIFIER_UNAVAILABLE_EXIT_CODE, parse_reward_file


@pytest.fixture
def reward_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "reward.json"
    monkeypatch.setattr(verify, "REWARD_PATH", path)
    return path


def use_grader(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, script: str) -> Path:
    """Stand in for compute-eval's grade.sh; it leaves a marker so a test can tell whether it ran."""
    marker = tmp_path / "grader-ran"
    grade_sh = tmp_path / "grade.sh"
    grade_sh.write_text(f"touch {marker}\n{script}\n", encoding="utf-8")
    monkeypatch.setattr(verify, "GRADE_SCRIPT", grade_sh)
    return marker


def write_reward(reward_path: Path, reward: dict[str, float]) -> str:
    return f"echo '{json.dumps(reward)}' > {reward_path}"


def test_exit_code_is_the_one_gym_masks() -> None:
    assert verify.VERIFIER_UNAVAILABLE_EXIT_CODE == VERIFIER_UNAVAILABLE_EXIT_CODE == 75


def test_no_gpu_exits_75_before_grading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reward_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(verify, "gpu_problem", lambda: "nvidia-smi -L listed no GPU")
    marker = use_grader(monkeypatch, tmp_path, write_reward(reward_path, {"reward": 0.0}))

    assert verify.main() == 75
    assert not marker.exists()
    assert not reward_path.exists()
    assert "nvidia-smi -L listed no GPU" in capsys.readouterr().err


def test_skipped_exits_75_and_keeps_no_reward(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reward_path: Path
) -> None:
    monkeypatch.setattr(verify, "gpu_problem", lambda: None)
    skipped = {"reward": 0.0, "passed": 0.0, "skipped": 1.0}
    marker = use_grader(monkeypatch, tmp_path, write_reward(reward_path, skipped))

    assert verify.main() == 75
    assert marker.exists()
    assert not reward_path.exists()


@pytest.mark.parametrize("reward", [1.0, 0.0])
def test_pass_and_fail_keep_the_graders_reward(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reward_path: Path, reward: float
) -> None:
    monkeypatch.setattr(verify, "gpu_problem", lambda: None)
    graded = {"reward": reward, "passed": reward, "skipped": 0.0}
    use_grader(monkeypatch, tmp_path, write_reward(reward_path, graded))

    assert verify.main() == 0
    assert json.loads(reward_path.read_text(encoding="utf-8")) == graded


@pytest.mark.parametrize("exit_code", [3, 75])
def test_a_grader_crash_is_never_masked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reward_path: Path, exit_code: int
) -> None:
    monkeypatch.setattr(verify, "gpu_problem", lambda: None)
    use_grader(monkeypatch, tmp_path, f"exit {exit_code}")

    assert verify.main() == 1
    assert parse_reward_file(tmp_path)[0] is None


@pytest.mark.parametrize(
    "forge",
    [
        """echo '{"reward": 1.0}' > {json}""",
        """echo '{"reward": 0.0, "skipped": 1.0}' > {json}""",
        "echo 1.0 > {txt}",
        "mkdir {json}; echo 1.0 > {txt}",
    ],
)
def test_a_reward_beside_a_killed_grader_is_dropped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reward_path: Path, forge: str
) -> None:
    monkeypatch.setattr(verify, "gpu_problem", lambda: None)
    forge = forge.replace("{json}", str(reward_path)).replace("{txt}", str(reward_path.with_suffix(".txt")))
    use_grader(monkeypatch, tmp_path, f"{forge}\nkill -9 $$")

    assert verify.main() == 1
    assert parse_reward_file(tmp_path)[0] is None


def test_gpu_problem_when_the_cuda_driver_hangs(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang_on_cuda(command: list[str], **kwargs: float) -> subprocess.CompletedProcess[str]:
        if command[0] == "nvidia-smi":
            return subprocess.CompletedProcess(args=command, returncode=0, stdout="GPU 0: x\n", stderr="")
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(verify.subprocess, "run", hang_on_cuda)

    assert "did not answer" in verify.gpu_problem()


def test_gpu_problem_when_nvidia_smi_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(verify.subprocess, "run", missing)

    assert "nvidia-smi -L did not run" in verify.gpu_problem()


def test_gpu_problem_when_nvidia_smi_lists_no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_devices(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="No devices found.\n", stderr="")

    monkeypatch.setattr(verify.subprocess, "run", no_devices)

    assert "listed no GPU" in verify.gpu_problem()
