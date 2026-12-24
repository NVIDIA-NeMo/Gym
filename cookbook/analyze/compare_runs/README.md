# Compare Runs

## What it shows

- How to use `gym eval compare` to check whether a change made results better.
- How to read its output:
  - How much each metric went up or down.
  - Whether that difference is real or just chance (the confidence interval).
  - Which tasks went from passing to failing, or from failing to passing.
- Install NeMo Gym first: see [Installation](https://docs.nvidia.com/nemo/gym/main/get-started/installation).
- Runs on a laptop. No API key, GPU or Docker needed.

## When to use it

- Use it when you have two runs of `gym eval run` on the same tasks, with one change between them, such as a new model, quantization method, prompt or harness:
  - The baseline: the run before the change.
  - The candidate: the run after the change.
  - Keep everything else the same: the benchmark, dataset split, task order, task limit (`--limit`) and verifier settings.
- Collect both runs with `--num-repeats` of 2 or more:
  - A repeat evaluates every task once.
  - The confidence interval needs at least two repeats in each run.
- To see each task's pass rate and variance in one run, use `gym eval profile` instead.

## How it works

- `gym eval compare` reads the `rollouts_aggregate_metrics.json` file that `gym eval run` wrote for each run. It makes no model calls and needs no servers running.
- It subtracts the baseline's score from the candidate's to get the difference.
- It looks at how much each run's score varied from one repeat to the next. From that, it calculates a confidence interval that shows whether the difference is real or just chance.
- It marks each task as passing or failing in each run, and lists the tasks that changed between the two runs.
- The terminal shows the key metrics. `compare_report.md` lists every metric and the tasks that changed.

## Files

- `data/gpt54_nano/rollouts_aggregate_metrics.json`: the baseline run for model `gpt-5.4-nano`.
- `data/gpt54/rollouts_aggregate_metrics.json`: the candidate run for model `gpt-5.4`.
  - In both runs, the model answered the same multiple-choice questions:
    - 20 tasks: one task is one question.
    - 8 repeats (`--num-repeats 8`): in each repeat, the model answers all 20 tasks once.
    - 160 rollouts per run (20 × 8): one rollout is one answer to one task in one repeat.
  - The `mcqa` resources server, which verifies the answers, scored each rollout:
    - Reward 1: the answer matched the expected answer.
    - Reward 0: it didn't.
  - Only the model changed between the two runs. Both used `reasoning_effort: medium`.
- `test_recipe.py`: checks that the numbers on this page match what `gym eval compare` reports for the shipped files. CI runs it on every change, so the page stays correct as Gym changes. You don't need it to follow the recipe.

## Run

- Run this command from the root of the Gym repository:

```bash
gym eval compare \
  --baseline cookbook/analyze/compare_runs/data/gpt54_nano/rollouts.jsonl \
  --candidates cookbook/analyze/compare_runs/data/gpt54/rollouts.jsonl \
  --agent mcqa_simple_agent \
  --output-dir results/compare_runs \
  --report-format both
```

- `--baseline` and `--candidates` take the path of each run's `rollouts.jsonl`. `gym eval compare` uses the path only to find `rollouts_aggregate_metrics.json` in the same folder, so the recipe ships only that file.
- `--agent` selects the agent to compare. Both runs used `mcqa_simple_agent`.
- `--output-dir` sets the folder for the reports, `results/compare_runs/`, so the recipe folder stays unchanged. Without it, the reports are written to the candidate's folder, `cookbook/analyze/compare_runs/data/gpt54/`.
- `--report-format both` writes both reports: `compare_report.md` to read, and `compare_report.json` for scripts.

## Check the result

- `gym eval compare` prints:

```text
                                                      Key metrics — mcqa_simple_agent
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┓
┃ Metric                     ┃  Δ (cand − base) ┃ 95% CI for Δ (cand − base) ┃ Baseline ┃ Baseline 95% CI  ┃ Candidate ┃ Candidate 95% CI ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━┩
│ mean/reward                │  +0.0062 (+0.9%) │ [-0.0578, +0.0703]         │   0.6625 │ [0.6044, 0.7206] │    0.6687 │ [0.6305, 0.7070] │
│ pass@1[avg-of-8]/accuracy  │  +0.6250 (+0.9%) │ —                          │    66.25 │ —                │     66.88 │ —                │
│ pass@1[avg-of-8]/no_answer │    +0.0000 (n/a) │ —                          │   0.0000 │ —                │    0.0000 │ —                │
│ pass@8/no_answer           │    +0.0000 (n/a) │ —                          │   0.0000 │ —                │    0.0000 │ —                │
│ majority@8/accuracy        │  -5.0000 (-6.9%) │ —                          │    72.50 │ —                │     67.50 │ —                │
│ pass@1/accuracy            │  +0.6250 (+0.9%) │ —                          │    66.25 │ —                │     66.88 │ —                │
│ mean_completion_tokens     │ +104.79 (+13.3%) │ [-2.6611, +212.24]         │   787.31 │ [704.35, 870.27] │    892.09 │ [807.54, 976.65] │
│ mean_tokens_per_turn       │ +104.79 (+13.3%) │ [-2.6611, +212.24]         │   787.31 │ [704.35, 870.27] │    892.09 │ [807.54, 976.65] │
└────────────────────────────┴──────────────────┴────────────────────────────┴──────────┴──────────────────┴───────────┴──────────────────┘
Baseline:  cookbook/analyze/compare_runs/data/gpt54_nano/rollouts_aggregate_metrics.json
Candidate: cookbook/analyze/compare_runs/data/gpt54/rollouts_aggregate_metrics.json
Agents compared: mcqa_simple_agent
Sample flips: 1 fail→pass, 2 pass→fail over 20 common tasks
Wrote: results/compare_runs/compare_report.md
Wrote: results/compare_runs/compare_report.json
```

- **Start with the `mean/reward` row**, the table's first row. It tells you whether the change made results better:

| Column | Value | What it means |
|---|---|---|
| `Baseline` | `0.6625` | `gpt-5.4-nano`'s score: 106 of 160 answers right. |
| `Candidate` | `0.6687` | `gpt-5.4`'s score: 107 of 160 answers right. |
| `Δ (cand − base)` | `+0.0062 (+0.9%)` | The candidate's score minus the baseline's, then the same difference relative to the baseline's score. |
| `95% CI for Δ (cand − base)` | `[-0.0578, +0.0703]` | The confidence interval for the difference. It shows whether the difference goes beyond the variation you'd see from answering the same tasks again. |

- **Rows with `—`:** they have no confidence interval. Gym calculates one only for metrics that have a value for each repeat, such as `mean/reward`.
- **The score:** `mean/reward` is the average reward per rollout. Here the `mcqa` resources server gives a reward of 1 for a right answer and 0 for a wrong one. Other benchmarks can use other reward values.
- **The confidence interval decides, not the difference.** A higher score alone doesn't show that the candidate is better:

| The confidence interval | What it shows |
|---|---|
| Entirely above 0 | The result supports an improvement. |
| Includes 0 | Neither an improvement nor a decline. It also doesn't show that the two runs are equal. |
| Entirely below 0 | The result supports a decline. |

- **This result:** the confidence interval includes 0, so these runs can't tell which model scores higher on these 20 questions.
  - In right answers out of 160:
    - Low end: −0.0578 × 160 = −9.248, about 9 fewer right answers.
    - High end: +0.0703 × 160 = +11.248, about 11 more right answers.
- **Why these runs can't tell:** the confidence interval is far wider than the difference.
  - The confidence interval's width: 0.0703 − (−0.0578) = 0.1281.
  - The difference: 0.6687 − 0.6625 = 0.0062.
- **Why the confidence interval is wide:** each run's score varies from repeat to repeat, and Gym calculates the confidence interval from that variation.
  - `gpt-5.4-nano` got between 12 and 16 of 20 right in its 8 repeats.
- **To detect a smaller difference:** collect a new pair of runs with more repeats. More repeats make the confidence interval narrower.
  - Choose the number of repeats before you collect the runs: see [Plan Repeats](https://docs.nvidia.com/nemo/gym/main/evaluation/plan-repeats).
  - If a comparison you planned can't tell the runs apart, keep that result. Don't add repeats to the same runs and rerun `gym eval compare` to see whether the confidence interval no longer includes 0.
- **What the result covers:** these 20 questions only. It doesn't tell you how the models compare on other questions.
- **Decide with the `95% CI for Δ (cand − base)` column.** The `Baseline 95% CI` and `Candidate 95% CI` columns show how precise each run's own score is. Whether those two overlap doesn't tell you whether the runs differ.
- **Sample flips:** the score moved by one right answer (106 to 107), but on some of the same 20 questions, `gpt-5.4-nano` and `gpt-5.4` got very different results. The flips show which questions, so you know which ones to look into.
  - The `Sample flips` line below the table: `1 fail→pass, 2 pass→fail over 20 common tasks`.
  - A task passes in a run when it's right in more than half of its 8 repeats: 5 or more.
  - A flip is a task that passes in one run and fails in the other.
  - `results/compare_runs/compare_report.md` lists the flips in its "Sample flips" section, with tasks numbered from 0:

```text
**20 common tasks · 2 pass→fail · 1 fail→pass · net -1 · 15 unchanged · 2 tied**

| Task | Direction | Baseline | Candidate | Δ | Baseline per-repeat | Candidate per-repeat |
|---:|---|---:|---:|---:|---|---|
| 11 | pass→fail | 1.0000 | 0.0000 | -1.0000 | 1, 1, 1, 1, 1, 1, 1, 1 | 0, 0, 0, 0, 0, 0, 0, 0 |
| 15 | pass→fail | 0.6250 | 0.1250 | -0.5000 | 1, 1, 0, 1, 1, 0, 0, 1 | 0, 0, 0, 0, 0, 0, 1, 0 |
| 13 | fail→pass | 0.1250 | 0.7500 | +0.6250 | 0, 0, 0, 0, 0, 0, 0, 1 | 1, 0, 1, 1, 0, 1, 1, 1 |
```

- The per-repeat columns show each task's reward in each of the 8 repeats:
  - Task 11: right in 8 of 8 repeats, then in 0 of 8.
  - Task 15: right in 5 of 8, then in 1 of 8.
  - Task 13: right in 1 of 8, then in 6 of 8.
- A flip on a task that's right in some repeats in both runs, such as tasks 13 and 15, is usually repeat noise. Task 11 changed in every repeat.
- A flip doesn't by itself show that the model got better or worse.
- **For the details:** read `results/compare_runs/compare_report.md`. It lists every metric, not only the key ones, and explains how Gym calculated the values, the confidence intervals and the sample flips.

## Adapt it

- Collect each run into its own folder. `gym eval run --output <folder>/rollouts.jsonl` writes `rollouts_aggregate_metrics.json` in the same folder.
- Pass each run's `rollouts.jsonl` to `--baseline` and `--candidates`.
- Before you read the result, check that both runs completed every task:
  - `compare_report.md` shows each run's number of tasks and repeats at the top.
  - `gym eval compare` warns in the terminal when some of a run's repeats are missing tasks, but it still shows a confidence interval.
- The steps are the same for any change you compare, such as a new model (Nemotron, Qwen, Claude or GPT), quantization method, prompt or harness.
- `--candidates` takes one run, despite its plural name. To compare a third run, run the command again with the same baseline.
- If the two runs use different agent names, select each side with `--baseline-agent` and `--candidate-agents` instead of `--agent`.
- If a run was collected with `--disable-aggregation`, it has no `rollouts_aggregate_metrics.json`. Run `gym eval aggregate` on it first.
- If the aggregate file is in a different folder from `rollouts.jsonl`, pass it with `--baseline-agg-metrics` or `--candidates-agg-metrics`.
- To check that the candidate is no worse than the baseline by more than a margin, choose the margin before you look at the result. See [Compare Results](https://docs.nvidia.com/nemo/gym/main/evaluation/compare-results).
