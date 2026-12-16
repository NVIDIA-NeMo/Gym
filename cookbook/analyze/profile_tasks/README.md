# Profile Tasks

## What it shows

- How to use `gym eval profile` to calculate each task's pass rate and variance.
- Install NeMo Gym first: see [Installation](https://docs.nvidia.com/nemo/gym/main/get-started/installation).
- Runs on a laptop. No API key, GPU or Docker needed.

## When to use it

- Use it on a run collected by `gym eval run` with `--num-repeats` greater than 1, so each task has more than one rollout.
- Use it to find tasks that pass on some rollouts and fail on others.
  - These tasks are the most useful to diagnose. Comparing a rollout that passed with one that failed points at the cause.
  - To find why tasks failed and what to fix, see [Diagnose Results](https://docs.nvidia.com/nemo/gym/main/evaluation/diagnose-results).
- Use it before RL training to choose tasks. Group-based RL, such as GRPO, learns from the differences between rollouts of the same task. A task that gets the same reward on every rollout teaches the model nothing.
- To check whether a change, such as a new model or prompt, made results better, use `gym eval compare` instead. It compares the run before the change (the baseline) with the run after it (the candidate).

## How it works

- `gym eval profile` reads two files from the run: its materialized inputs and its rollouts. It makes no model calls.
- It writes one row per task, with the `mean`, `max`, `min`, `median`, and `std` of every numeric field, such as the reward and the token counts.
- When rewards are 0 or 1:
  - Reward 1 on every rollout: the task always passes.
  - Reward 0 on every rollout: the task never passes.
  - Reward varies: the task sometimes passes.

## Files

- `data/rollouts.jsonl`: the shipped run, as `gym eval run` wrote it.
  - `gpt-5.4-nano` answered multiple-choice questions:
    - 20 tasks: one task is one question.
    - 8 repeats (`--num-repeats 8`): in each repeat, the model answers all 20 tasks once.
    - 160 rollouts in total (20 × 8): one rollout is one answer to one task in one repeat.
  - The `mcqa` resources server, which verifies the answers, scored each rollout:
    - Reward 1: the answer matched the expected answer.
    - Reward 0: it didn't.
  - Model-call capture was on, so each row also records every request to the model and its response, token usage, and latency.
- `data/rollouts_materialized_inputs.jsonl`: the run's 160 input rows, one per rollout.
- `test_recipe.py`: checks that the numbers on this page match what `gym eval profile` writes for the shipped files. CI runs it on every change, so the page stays correct as Gym changes. You don't need it to follow the recipe.

## Run

- Run these commands from the root of the Gym repository.
- `gym eval profile` writes its output files in the same folder as the rollouts file. To keep the recipe folder unchanged, first copy the recipe's two data files into `results/profile_tasks/`:

```bash
mkdir -p results/profile_tasks
cp cookbook/analyze/profile_tasks/data/rollouts.jsonl \
  cookbook/analyze/profile_tasks/data/rollouts_materialized_inputs.jsonl \
  results/profile_tasks/
```

- Run `gym eval profile` on the two copied files:

```bash
gym eval profile \
  --inputs results/profile_tasks/rollouts_materialized_inputs.jsonl \
  --rollouts results/profile_tasks/rollouts.jsonl
```

- `--inputs` takes the run's materialized inputs: the input rows the run used, one per rollout.
- `--rollouts` takes the run's rollouts, as `gym eval run` wrote them.

## Check the result

- `gym eval profile` prints:

```text
Profiling outputs:
Reward profile completion: 160/160 rollout rows (100.00%)
Input rows: 20 total; 20 complete; 0 partial; 0 without rollouts dropped from output.
Masked from quality metrics: 0 rollout rows (kept in completion accounting above).
Reward profiling outputs: results/profile_tasks/rollouts_reward_profiling.jsonl
Agent-level metrics: results/profile_tasks/rollouts_agent_metrics.json
Repeat-level metrics: results/profile_tasks/rollouts_repeat_level_metrics.json
```

- What the output tells you:
  - `Reward profile completion`: how many of the planned rollouts were saved. `160/160` means every task got all 8 rollouts. The count is checked against the materialized inputs, so it shows the run's real coverage.
  - `Input rows`: how many tasks have all, some, or none of their rollouts saved. Here all 20 are complete.
  - `Masked from quality metrics`: rollouts the environment marked as not a valid measurement (`mask_sample`), for example when a judge was unavailable. They are left out of the statistics. Here there are none.
- The last three lines name the files it writes to `results/profile_tasks/`:
  - `rollouts_reward_profiling.jsonl`: one row per task.
  - `rollouts_agent_metrics.json`: statistics for the whole run, one entry per agent. This run used one agent (`mcqa_simple_agent`), so it has one entry.
  - `rollouts_repeat_level_metrics.json`: one entry per repeat: statistics across every task's first rollout, then every task's second, and so on.
- In `rollouts_reward_profiling.jsonl`, read these fields in each row:
  - `_ng_task_index`: the task, numbered from 0.
  - `mean/reward`, `min/reward`, and `max/reward`: the task's average, lowest, and highest reward across its rollouts.
  - `std/reward`: how much the reward varies across rollouts (the standard deviation).
  - Each row also holds the task's input row (`sample`), which includes the question, and each rollout's reward (`rollout_infos`).
- Task 2's row, shortened to these fields and spread over several lines (in the file, each row is one line):

```text
{
  "_ng_task_index": 2,
  "mean/reward": 0.625,
  ...
  "max/reward": 1.0,
  ...
  "min/reward": 0.0,
  ...
  "std/reward": 0.5175491695067657,
  ...
  "sample": {...},
  ...
  "rollout_infos": [
    {"rollout_id": "2:0", "reward": 1.0, ...},
    {"rollout_id": "2:1", "reward": 1.0, ...},
    {"rollout_id": "2:2", "reward": 0.0, ...},
    {"rollout_id": "2:3", "reward": 0.0, ...},
    {"rollout_id": "2:4", "reward": 1.0, ...},
    {"rollout_id": "2:5", "reward": 0.0, ...},
    {"rollout_id": "2:6", "reward": 1.0, ...},
    {"rollout_id": "2:7", "reward": 1.0, ...}
  ]
}
```

- Three tasks from the shipped run:

| Task | `mean/reward` | `min/reward` | `max/reward` | Result |
|---|---|---|---|---|
| 0 | 1.0 | 1.0 | 1.0 | Always passes |
| 6 | 0.0 | 0.0 | 0.0 | Never passes |
| 7 | 0.5 | 0.0 | 1.0 | Sometimes passes (4 of 8 rollouts) |

- All 20 tasks from the shipped run:
  - Always pass: 0, 1, 5, 10, 11, 12, 16, 18, 19.
  - Sometimes pass: 2, 4, 7, 9, 13, 14, 15, 17.
  - Never pass: 3, 6, 8.

## Adapt it

- To profile your own run, pass its two files to `--inputs` and `--rollouts`. `gym eval run --output <dir>/rollouts.jsonl` writes the rollouts there and the materialized inputs in the same folder, as `<dir>/rollouts_materialized_inputs.jsonl`.
- Check the printed lines first: `Reward profile completion` should show every planned rollout, and `Input rows` should show every task as complete.
- The steps are the same for any model's run, such as Nemotron, Qwen, Claude or GPT.
- If some rollouts failed or are missing, `gym eval profile` stops with `Missing rollout results`. Add `++allow_partial_rollouts=True` to the command to profile the rollouts that were saved.
  - A task with no saved rollout still gets a row, with `num_rollouts: 0`. Its `missing_num_rollouts` shows how many rollouts are missing.
