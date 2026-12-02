# BioProBench test tasks

This Harbor integration evaluates three task types from the BioProBench public
test release. The preparation script uses revision
`dec67450c8040250ea7751c7a3e77b3ac1e2e853` and exports every question in the
ORD, ERR, and PQA test files by default.
The source data is CC BY-NC 4.0,
attributed to the BioProBench authors. Generated task folders stay outside Git.
Scores describe these three tasksets from the pinned public test release.

| Taskset | Policy input and expected answer | Source-style headline |
| --- | --- | --- |
| `bioprobench_ord` | Title and shuffled steps. Return a tagged list of zero-based positions. | Pooled Kendall's tau |
| `bioprobench_err` | Candidate step and its context. Return a tagged True or False verdict. | Accuracy |
| `bioprobench_pqa` | Fill-in-the-blank question and choices. Return the tagged verbatim choice and confidence. | Accuracy |

[Pinned dataset](https://huggingface.co/datasets/BioProBench/BioProBench/tree/dec67450c8040250ea7751c7a3e77b3ac1e2e853) ·
[Benchmark paper](https://arxiv.org/abs/2505.07889)

## Prepare tasks

Run preparation from the repository root without `--limit` to export all
3,561 questions:

| Taskset | Questions | Policy rollouts with five repeats |
| --- | ---: | ---: |
| Ordering steps (`bioprobench_ord`) | 1,161 | 5,805 |
| Error detection (`bioprobench_err`) | 1,200 | 6,000 |
| Protocol question answering (`bioprobench_pqa`) | 1,200 | 6,000 |
| Total | 3,561 | 17,805 |

```bash
python -m benchmarks.bioprobench.prepare \
    --output-dir benchmarks/bioprobench/data/test_full
```

For a smaller smoke run, prepare one question from each taskset with a separate
output directory.

```bash
python -m benchmarks.bioprobench.prepare --limit 1 \
    --output-dir benchmarks/bioprobench/data/test_smoke
```

`--limit N` caps the number of questions **per taskset**. Preparation
reads each pinned test file and applies the limit when writing task folders.
The default output directory, when `--output-dir` is omitted, is
`benchmarks/bioprobench/data/test`. Preparation requires a fresh output path
and leaves existing data untouched. The examples below use `data/test_full`;
set `task_root` to your own prepared directory if it differs. The smoke
directory contains three questions and schedules 15 policy rollouts at five
repeats.

## Run and score five repeats

Configure `policy_base_url`, `policy_api_key`, and `policy_model_name` in the
repository's `env.yaml`. The loop checks each taskset's reference answers,
runs the configured policy five times per question, and prints that taskset's
metrics.

Use `uv >=0.13.4` and a running Docker daemon. On ARM Docker workers, append
`++builds.platform=linux/arm64` to both `gym dataset validate` and
`gym eval run` in the examples below.

```bash
task_root=benchmarks/bioprobench/data/test_full
mkdir -p results/bioprobench
run_root=$(mktemp -d results/bioprobench/eval.XXXXXX)
printf 'Run output: %s\n' "$run_root"

for task in ord err pqa; do
    taskset="$task_root/bioprobench_$task"
    rollouts="$run_root/$task/policy/rollouts.jsonl"
    gym dataset validate "$taskset" --sandbox docker \
        --output "$run_root/$task/oracle/rollouts.jsonl" || break

    gym eval run "$taskset" \
        --agent direct_text_agent --model-type openai_model --sandbox docker \
        --num-repeats 5 --output "$rollouts" || break

    task_type=$(printf '%s' "$task" | tr '[:lower:]' '[:upper:]')
    python -m benchmarks.bioprobench.report "$task_type" "$rollouts" || break
done
```

The complete loop schedules 17,805 policy rollouts. Reference validation runs
each question's solution once and makes no policy model calls.

The Harbor Environment Server manages the sandbox and runs a deterministic
Python verifier after the agent closes. The `direct_text_agent` harness sends
`instruction.md` as the sole user message in one policy call with tools disabled.
The verifier receives the reference separately. Oracle answers live in each
task's `solution/`.

## Run one taskset

Choose one of the following assignments, then run the block below it:

```bash
task=ord  # Ordering steps: 1,161 questions, 5,805 policy rollouts.
```

```bash
task=err  # Error detection: 1,200 questions, 6,000 policy rollouts.
```

```bash
task=pqa  # Protocol question answering: 1,200 questions, 6,000 policy rollouts.
```

This validates and evaluates only the selected taskset, with five repeats and
16 concurrent policy tasks. Each invocation creates a fresh result directory.

```bash
task_root=benchmarks/bioprobench/data/test_full
taskset="$task_root/bioprobench_$task"
mkdir -p results/bioprobench
run_root=$(mktemp -d "$PWD/results/bioprobench/${task}.XXXXXX")
printf 'Run output: %s\n' "$run_root"

gym dataset validate "$taskset" --sandbox docker --concurrency 8 \
    --output "$run_root/oracle/rollouts.jsonl" \
    +harbor_output_root="$run_root/oracle-prepared" &&
gym eval run "$taskset" \
    --agent direct_text_agent --model-type openai_model --sandbox docker \
    --num-repeats 5 --concurrency 16 \
    --output "$run_root/policy/rollouts.jsonl" \
    +harbor_output_root="$run_root/policy-prepared" \
    +require_complete=true ++observability_enabled=true \
    ++model_call_capture_dir="$run_root/policy/model-calls" &&
python -m benchmarks.bioprobench.report \
    "$(printf '%s' "$task" | tr '[:lower:]' '[:upper:]')" \
    "$run_root/policy/rollouts.jsonl"
```

Rollouts are saved in `policy/rollouts.jsonl`, raw model calls in
`policy/model-calls/`, and Harbor verifier logs and `trajectory.json` files in
`policy-prepared/bioprobench_<task>/verifier/session-*/`. Paths in
`policy/rollouts_run_summary.json` identify the artifacts for each attempt.

### Select questions within a taskset

To run the first five questions from an already prepared taskset, add
`--limit 5` to **both** Gym commands above. With `--num-repeats 5`, this runs
five reference solutions and 25 policy rollouts. This is a subset run.

To select questions by task-folder name instead, add the same `--only-tasks`
argument to both Gym commands. For example, for `task=ord`:

```bash
--only-tasks 'TEST-ORD-000000,TEST-ORD-000001'
```

This selects two questions and schedules ten policy rollouts. Quoted glob
patterns are also supported:

```bash
--only-tasks 'TEST-ORD-00000*'
```

Use `--exclude-tasks 'TEST-ORD-000000'` to omit a question. Use `TEST-ERR-...`
or `TEST-PQA-...` names with the corresponding taskset. Create a fresh
`run_root` for each selection so independent runs retain their artifacts.

## Scoring

The Gym reward is 1 for correct answers and 0 for incorrect or malformed
answers. The report pools the verifier's per-rollout metrics across repeats
and computes upstream-style aggregates over parsed answers. It reports parse
failures, verifier failures, and masked attempts separately. Check the Harbor
run summary and failures sidecar for attempted episodes that produced no
rollout row.

ORD reports exact match and Kendall's tau pooled across step pairs. ERR also
reports precision, recall, and F1 with False as the positive class. PQA also
reports Brier score for confidence against correctness.

The verifier is an independent implementation. It requires a JSON permutation
for ORD and an explicit `&` with integer confidence for PQA. ERR accepts a
standalone Boolean verdict inside the tags or on the last line. The upstream
scorers accept some additional malformed formats. The task prompts preserve the
public fields and expected answer structure with independently written wording.
