<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# BrokenArXiv October 2026

[MathArena's October release](https://huggingface.co/datasets/MathArena/brokenarxiv-1026)
contains 54 false mathematical statements refuted by October 2026 arXiv
papers. The solver receives the October proof request and the statement.
`prompts/with_system.yaml` adds Gym's June-style system prompt to the same user
message. The true reference statement is for grading.

## Data preparation

From the Gym checkout, run `python benchmarks/brokenarxiv_1026/prepare.py`
in the Gym Python environment. The script downloads the upstream `train`
split at the revision pinned in `prepare.py` and writes
`data/brokenarxiv_1026_benchmark.jsonl`. It keeps `problem_idx` as the string
`task_id`, preserves `problem` as `question` and `original_problem` as the
true reference, and checks that every task has a maximum of 3 points.

The upstream data is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The [`user_message` field in the published October rollouts](https://huggingface.co/datasets/MathArena/brokenarxiv-1026_outputs)
records the solver wording and the attempt-specific deadline.
