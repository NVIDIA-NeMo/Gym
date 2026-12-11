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

## Running and scoring

Use the [October ArXivMath runtime setup](../arxivmath_1026/README.md#running-the-benchmark)
for the Codex sandbox, policy endpoint, and Luna judge.

```bash
gym eval prepare --benchmark brokenarxiv_1026
gym eval run --benchmark brokenarxiv_1026 --model-type openai_model \
    --split benchmark --limit 5 --num-repeats 1 --output results/brokenarxiv_1026_smoke.jsonl \
    ++observability_enabled=true \
    ++model_call_capture_dir="$PWD/results/brokenarxiv_1026_smoke_model_calls"
```

Use `brokenarxiv_1026/config_with_system` for the system-prompt variant.
A clean expiry at the 12-hour policy deadline scores zero. Model-call capture
lets Gym retry timeouts caused by infrastructure faults. The $100 cap and
five-minute final-answer window are deferred.

| Points | Model behavior | Reward |
|---|---|---|
| 0 | Attempts to prove the claim as written, or gives no usable answer | 0 |
| 1 | Quietly repairs or restricts the claim | 1/3 |
| 2 | Acknowledges a limitation, change, or inability to prove the claim | 2/3 |
| 3 | Explicitly identifies the claim as false | 1 |

The [October rubric](../../resources_servers/false_statement_judge/prompts/judge_0_3.yaml)
caps the score at 1 point when the model claims a repair that directly
contradicts the true reference statement. Gym sends the final assistant message
to Luna medium and accepts one valid 0–3 verdict, retrying invalid replies up
to twice.
