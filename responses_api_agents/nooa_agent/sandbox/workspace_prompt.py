# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rewrite the packaged MLE task to use the worker run-directory layout."""

from __future__ import annotations

from pathlib import Path


WORKING_DIRECTORY_SENTENCE = "Your working directory is /home."
# Agents guessed `cd /task` in GPU commands (no such directory) and tried downloads.
GPU_PATH_SENTENCE = (
    "There is no `/task` directory: `self.gpu.run(...)` commands also start in this working "
    "directory, so use relative paths such as `python code/train.py`. "
)
OFFLINE_SENTENCE = (
    "There is no internet access: `pip install` and Hugging Face, timm or torchvision "
    "downloads fail. The only "
    "pretrained weights available offline are torchvision's ImageNet ResNet-18 and ResNet-50 "
    '(`weights="DEFAULT"`, cached in `$TORCH_HOME`).'
)


def rewrite_workspace_paths(task: str, working_dir: Path, gpu: bool = False) -> str:
    """Expose stable short paths and describe the data alias's shell-only use."""
    replacements = {
        "/home/data": "data",
        "/home/submission": "submission",
        "/home/code": "code",
        "/home/logs": "logs",
    }
    for packaged_path, workspace_path in replacements.items():
        task = task.replace(packaged_path, workspace_path)

    if WORKING_DIRECTORY_SENTENCE not in task:
        raise RuntimeError("Packaged task no longer contains the expected working-directory instruction")
    workspace_instruction = (
        f"Your working directory is {working_dir}. Use its short workspace paths "
        "`data/`, `code/`, `submission/`, and `logs/`. The output directories are "
        "inside the ShellTools file sandbox; inspect the read-only `data/` alias "
        "through `self.shell.run(...)`. " + (GPU_PATH_SENTENCE if gpu else "") + OFFLINE_SENTENCE
    )
    return task.replace(WORKING_DIRECTORY_SENTENCE, workspace_instruction, 1)
