# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task prompt states where gpu.run commands start and that there is no internet."""

import importlib.util
import sys
from pathlib import Path


SANDBOX_DIR = Path(__file__).resolve().parents[1] / "sandbox"


def _load(name: str):
    sys.path.insert(0, str(SANDBOX_DIR))  # remote_gpu_shell imports its sibling modules
    spec = importlib.util.spec_from_file_location(f"gym_sandbox_{name}", SANDBOX_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


TASK = "Data is in /home/data. Your working directory is /home. Write /home/submission/submission.csv."


def test_gpu_prompt_names_the_working_directory_and_offline_limits() -> None:
    prompt = _load("workspace_prompt")
    text = prompt.rewrite_workspace_paths(TASK, Path("/runs/episodes/e1"), gpu=True)
    assert "Your working directory is /runs/episodes/e1." in text
    assert "There is no `/task` directory" in text and "`python code/train.py`" in text
    assert "no internet access" in text and "ResNet-18 and ResNet-50" in text
    assert "/home/" not in text


def test_cpu_only_prompt_does_not_mention_gpu_run() -> None:
    prompt = _load("workspace_prompt")
    text = prompt.rewrite_workspace_paths(TASK, Path("/runs/episodes/e1"))
    assert "self.gpu.run" not in text and "no internet access" in text


def test_gpu_tool_doc_names_the_start_directory() -> None:
    doc = _load("remote_gpu_shell").RemoteGpuShell.__doc__
    assert "task's working directory (there is no ``/task``)" in doc and "no internet access" in doc
