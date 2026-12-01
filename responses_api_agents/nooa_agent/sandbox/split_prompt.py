# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prompt contract for CPU-local work and routed remote-GPU execution."""

from __future__ import annotations


LOCAL_EXECUTION_INSTRUCTION = (
    "Run all data inspection, feature engineering, training, validation, plotting,\n"
    "  and prediction through ``await self.shell.run(...)``."
)
GPU_PROBE_INSTRUCTION = (
    "- Confirm accelerator support from inside ``self.shell`` before choosing a GPU\n"
    "  framework; fall back cleanly to efficient CPU models when necessary."
)


def _replace_required(task: str, old: str, new: str, label: str) -> str:
    if old not in task:
        raise RuntimeError(f"Packaged task no longer contains the expected {label}")
    return task.replace(old, new, 1)


def rewrite_split_execution_instructions(task: str) -> str:
    """Replace local-GPU assumptions with the remote GPU router contract."""
    task = _replace_required(
        task,
        LOCAL_EXECUTION_INSTRUCTION,
        "Run inspection, feature engineering, validation, and CPU models through "
        "``await self.shell.run(...)``. Run only CUDA-beneficial training or prediction "
        "through ``await self.gpu.run(...)``. GPU calls are stateless: write scripts and "
        "artifacts to the shared task directories.",
        "local execution instruction",
    )
    task = _replace_required(
        task,
        GPU_PROBE_INSTRUCTION,
        "- ``self.shell`` intentionally has no GPU, and the remote worker already passed "
        "its CUDA startup gate. Do not run GPU diagnostics such as ``nvidia-smi`` or "
        "``torch.cuda.is_available()``; the GPU router rejects diagnostic-only calls. "
        "Use ``self.gpu.run(...)`` only for actual CUDA training or prediction, and use "
        "CPU when the workload will not benefit from CUDA.",
        "accelerator instruction",
    )
    return (
        task
        + """

SPLIT EXECUTION CONTRACT
========================
- `self.shell.run(...)` executes persistently in the CPU allocation.
- `self.gpu.run(...)` queues one stateless command to one GPU in the paired allocation.
- The GPU worker has already validated CUDA. Do not spend a GPU call on diagnostics;
  submit an actual CUDA training or prediction command directly.
- Queue wait time counts against the GPU command timeout, but is measured and
  excluded from the cumulative active-time budget.
- All durable task files are shared between the CPU and GPU environments.
- Shell state such as `cd`, activated environments, and exports does not cross GPU calls.

COMMAND AND ARTIFACT CHECK
==========================
- A shell command is successful only when its `returncode` is zero. Print
  `result.text` after each command so stderr and the exit code remain visible;
  blank stdout is not evidence of success.
- Write a reproducible script with `await self.shell.write_file("code/solution.py", content)`.
  Run that file through `self.shell.run` or `self.gpu.run`; avoid inline heredoc
  training scripts that leave no durable solution.
- Before `return_result`, verify that `code/solution.py` is nonempty, rerun it
  if needed, verify `submission/submission.csv` was regenerated from that code,
  and run the official submission checker. A valid preinstalled fallback
  submission alone does not complete the task.
"""
    )
