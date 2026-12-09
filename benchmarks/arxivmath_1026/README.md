<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ArXivMath October 2026

[MathArena's October release](https://huggingface.co/datasets/MathArena/arxivmath-1026)
contains 47 research-level mathematics problems. The solver receives the
problem and the October instructions, including the request to put its final
answer in `\boxed{...}`. `prompts/with_system.yaml` adds Gym's June-style
system prompt to the same user message.

## Data preparation

From the Gym checkout, run `python benchmarks/arxivmath_1026/prepare.py`
in the Gym Python environment. The script downloads the upstream `train`
split at the revision pinned in `prepare.py` and writes
`data/arxivmath_1026_benchmark.jsonl`. It keeps `problem_idx` as the string
`task_id` and preserves `problem` and `answer` as `question` and
`expected_answer` respectively. The reference answer is for grading.

The upstream data is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The [`user_message` field in the published October rollouts](https://huggingface.co/datasets/MathArena/arxivmath-1026_outputs)
records the solver wording and the attempt-specific deadline.
