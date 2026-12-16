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

## Running the benchmark

Use Codex 0.144.4 with OpenSandbox, model-only egress, and a cgroup v2 limit
of 768 processes and threads. The preset requests 4 CPUs and 12 GiB of RAM.
Extend MathArena's [pinned image](https://github.com/eth-sri/matharena/tree/d98156fa67822629b7554faabeeea5682f4ad0ca/docker/harness-arxivlean)
from the Gym root:

```bash
docker build -f benchmarks/arxivmath_1026/Dockerfile \
    --build-arg MATHARENA_IMAGE=<base-image> -t <gym-sandbox-image> .
```

Set `ARXIV_OCTOBER_SANDBOX_IMAGE` to the image digest and configure
`OPENSANDBOX_DOMAIN`, `OPENSANDBOX_API_KEY`, the policy endpoint, and the
[Luna judge](../judge_luna.yaml).

For smoke tests on managed OpenSandbox, check the sandbox's `pids.max`. If it
differs from 768, match the observed value with a run-specific
`sandbox.opensandbox.setup.commands` override and record it with the results.

```bash
gym eval prepare --benchmark arxivmath_1026
gym eval run --benchmark arxivmath_1026 --model-type openai_model \
    --split benchmark --limit 5 --num-repeats 1 --output results/arxivmath_1026_smoke.jsonl \
    ++observability_enabled=true \
    ++model_call_capture_dir="$PWD/results/arxivmath_1026_smoke_model_calls"
```

Use `arxivmath_1026/config_with_system` for the system-prompt variant. The
[math correctness judge](../../resources_servers/math_correctness_llm_judge)
uses Luna with MathArena's prompt to grade the full final reply, including
unboxed answers. One valid 0 or 1 verdict determines the reward.
The 12-hour policy deadline starts after sandbox setup. A clean expiry scores
zero. Keep model-call capture enabled so Gym can retry timeouts caused by
infrastructure faults. The $100 cap and five-minute final-answer window are
deferred.
