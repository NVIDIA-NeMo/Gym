# BioProBench test tasks

Evaluate ordering steps (ORD), error detection (ERR), and protocol question
answering (PQA) from the BioProBench public test release using Harbor task
folders and the `direct_text_agent` harness.

| Taskset | Questions | Headline metric | Rollouts at five repeats |
| --- | ---: | --- | ---: |
| `bioprobench_ord` | 1,161 | Pooled Kendall's tau | 5,805 |
| `bioprobench_err` | 1,200 | Accuracy | 6,000 |
| `bioprobench_pqa` | 1,200 | Accuracy | 6,000 |
| Total | 3,561 | Report each taskset separately | 17,805 |

[Dataset](https://huggingface.co/datasets/BioProBench/BioProBench/tree/dec67450c8040250ea7751c7a3e77b3ac1e2e853) ·
[Paper](https://arxiv.org/abs/2505.07889)

The source data is **CC BY-NC 4.0**, attributed to the BioProBench authors.
Generated task folders remain outside Git. The verifier is independently
implemented; prompt and parsing differences from the upstream evaluation are
listed under [Scoring](#scoring).

## 1. Set up

Use a [development checkout](../../CONTRIBUTING.md#development-setup) with
Python 3.13.14 or newer, `uv >=0.13.4`, and a running Docker daemon. Run the
commands below in Bash from the repository root, with the Gym environment
activated:

```bash
source .venv/bin/activate
uv --version
docker info
```

If you use Colima and Docker is stopped, run `colima start` first.

Configure these fields in the gitignored root `env.yaml`, using your endpoint's
actual values. The endpoint must support Chat Completions:

```yaml
policy_base_url: https://your-endpoint.example/v1
policy_api_key: your-api-key
policy_model_name: your-served-model-name
```

The agent server and model server start automatically during evaluation.

## 2. Prepare data

For a ten-question demo, prepare the first ten questions from each taskset:

```bash
task_root="$PWD/benchmarks/bioprobench/data/demo_10"
python -m benchmarks.bioprobench.prepare --limit 10 --output-dir "$task_root"
```

This creates 30 task folders in total. Selecting ERR below evaluates only its
ten questions. For the full dataset instead, omit `--limit`:

```bash
task_root="$PWD/benchmarks/bioprobench/data/test_full"
python -m benchmarks.bioprobench.prepare --output-dir "$task_root"
```

Choose **one** preparation block. The output path must not already exist;
choose a fresh name for another copy, or point `task_root` at an existing
prepared dataset. Preparation never overwrites existing data. `--limit N`
limits questions per taskset. With no `--output-dir`, the default is
`benchmarks/bioprobench/data/test`.

Every download is pinned to Hugging Face commit
`dec67450c8040250ea7751c7a3e77b3ac1e2e853`, rather than `main`. Each generated
`dataset.toml` records its pinned source URL. Its `version = "0.1.0"` is the
exported taskset version, separate from the upstream dataset revision. Updating
the source requires changing `REVISION` in `prepare.py` and preparing a fresh
copy.

## 3. Choose the taskset and repeats

For the ten-question ERR demo:

```bash
task=err
repeats=1
concurrency=4
```

Use `task=ord` for ordering steps or `task=pqa` for protocol question answering.
For the full ERR evaluation, prepare all data above and select:

```bash
task=err
repeats=5
concurrency=4
```

The demo schedules 10 policy rollouts. Full ERR schedules 6,000, full ORD
5,805, and full PQA 6,000 at five repeats. Reference validation additionally
runs one solution per selected question, without calling the policy model.

## 4. Validate, run, and report

Run this same block after either setup above. It creates a fresh output
directory, checks the reference answers, calls the configured model, and writes
the taskset's metrics. Commands stop on a failure before proceeding to the next
stage. Select the platform of your Docker worker:

```bash
platform=linux/arm64  # Use linux/amd64 for an x86 Docker worker.
taskset="$task_root/bioprobench_$task"
mkdir -p results/bioprobench
run_root=$(mktemp -d "$PWD/results/bioprobench/${task}.XXXXXX")
printf 'Run output: %s\n' "$run_root"

(
    set -euo pipefail

    gym dataset validate "$taskset" --sandbox docker --concurrency "$concurrency" \
        --output "$run_root/oracle/rollouts.jsonl" \
        ++builds.platform="$platform" \
        +harbor_output_root="$run_root/oracle-prepared" \
        2>&1 | tee "$run_root/oracle.log"

    gym eval run "$taskset" \
        --agent direct_text_agent --model-type openai_model --sandbox docker \
        --num-repeats "$repeats" --concurrency "$concurrency" \
        --output "$run_root/policy/rollouts.jsonl" \
        ++builds.platform="$platform" \
        +harbor_output_root="$run_root/policy-prepared" \
        +require_complete=true ++observability_enabled=true \
        ++model_call_capture_dir="$run_root/policy/model-calls" \
        2>&1 | tee "$run_root/policy.log"

    task_type=$(printf '%s' "$task" | tr '[:lower:]' '[:upper:]')
    python -m benchmarks.bioprobench.report "$task_type" \
        "$run_root/policy/rollouts.jsonl" | tee "$run_root/metrics.json"
)
```

To evaluate another taskset, change `task` and rerun this block. Each run keeps
its own artifacts. No existing `results/` directory, helper script, or prior
local run is required.

### Select individual questions

To evaluate only the first five questions from prepared data, add `--limit 5`
to **both** `gym dataset validate` and `gym eval run` above. At five repeats,
this validates five solutions and schedules 25 policy rollouts.

To choose named questions, add the same selector to both Gym commands. For
example, with `task=ord`:

```bash
--only-tasks 'TEST-ORD-000000,TEST-ORD-000001'
```

Quoted glob patterns such as `--only-tasks 'TEST-ORD-00000*'` and exclusions
such as `--exclude-tasks 'TEST-ORD-000000'` are supported. Use `TEST-ERR-...` or
`TEST-PQA-...` IDs with the corresponding taskset. These are subset results;
create a fresh `run_root` for each selection.

## 5. Inspect results

The [example rollouts](data/example_rollouts.jsonl) show one GPT-5 mini
rollout each for ERR, PQA, and ORD. Each row contains the task ID, final
assistant answer, token counts, and verifier result. All three scored 1.0.

All outputs of the run block are under the printed `run_root`:

| Path relative to `run_root` | Contents |
| --- | --- |
| `oracle.log`, `oracle/rollouts_run_summary.json` | Reference-validation log and per-question outcomes |
| `policy.log` | Evaluation progress and server diagnostics |
| `policy/rollouts.jsonl` | Saved policy responses and per-attempt rewards |
| `policy/rollouts_materialized_inputs.jsonl` | Task and repeat inputs used by the collector |
| `policy/rollouts_resolved_config.yaml` | Saved evaluation configuration |
| `policy/rollouts_batch_status.json` | Current completed and expected rollout counts |
| `policy/rollouts_coverage.json` | Final measured, failed, masked, and missing counts |
| `policy/rollouts_failures.jsonl` | Failed attempts, separate from wrong model answers |
| `policy/model-calls/` | Raw model-call captures |
| `policy/rollouts_run_summary.json` | Per-attempt results and paths to verifier logs and trajectories |
| `policy/quality_summary.json` | Run accounting, evidence gaps, and health findings |
| `policy-prepared/bioprobench_<task>/verifier/session-*/` | Harbor verifier logs and `trajectory.json` files |
| `metrics.json` | BioProBench taskset report |

Read coverage and failure counts alongside the score. A parsable wrong answer
scores zero; a missing or failed attempt is not interchangeable with a wrong
answer. The harness declares Evaluation capability and lacks invocation-level
evidence, so some quality checks are `unobserved`. Complete coverage does not
establish the grading-evidence acceptance gate.

Existing local folders such as `ord_full_*`, `pqa_full_*`, `err_full_*`, and
`err_demo_*` are earlier evaluations or demos. `results/harbor/` contains
artifacts from commands that used Gym's default output roots. These folders
are gitignored run outputs, not source files or prerequisites.

### Example full-dataset scores

These GPT-5 mini scores come from replaying saved policy answers with the
current verifier. The original runs used five repeats per task on the pinned
test split. Policy metrics are computed over parsed answers.

| Taskset | References passed | Parsed policy answers | Policy metrics |
| --- | ---: | ---: | --- |
| ERR | 1,200/1,200 | 5,956/6,000 | Accuracy 69.88%, precision 70.53%, recall 67.77%, F1 69.12% |
| PQA | 1,200/1,200 | 5,994/6,000 | Accuracy 68.10%, Brier score 0.238642 |
| ORD | 1,161/1,161 | 5,665/5,805 | Exact match 47.80%, pooled Kendall's tau 0.776272 |

The policy runs had zero masked, failed, or missing rollouts.

## Scoring

The Harbor environment server owns the sandbox and runs the deterministic
verifier after the agent closes. `direct_text_agent` sends `instruction.md` as
one user message with tools disabled. Reference answers stay separate in
`task_data.json` and `solution/`.

Gym reward is 1 for a correct answer and 0 for an incorrect or malformed
answer. The taskset report excludes masked results, reports verifier and parse
failures separately, and computes source-style metrics over **parsed answers**.
For example, nine correct answers and one refusal give overall Gym mean reward
0.9, but parsed-answer accuracy 1.0 over nine answers. Report both the metric
and its denominator.

ORD reports exact match and pooled Kendall's tau. ERR reports accuracy,
precision, recall, and F1, with `False` as the positive class. PQA reports
accuracy and Brier score. The agent's default output budget is 4,096 tokens and
its model-request timeout is 600 seconds; task folders set a 600-second agent
budget and 60-second verifier budget.

ERR and PQA use the official metric formulas on the same parsed answers. ORD
uses the same pooled Kendall's tau formula. Gym matches repeated steps by
occurrence, and the official ORD script uses the last position for each step
text.

Gym requires a JSON permutation for ORD, a standalone Boolean for ERR, and
integer confidence after the final ampersand for PQA. The official parsers
accept additional formats. [Official scoring scripts](https://github.com/YuyangSunshine/bioprotocolbench/tree/cf00fecd62583b98350cc48e26a29c92d3f21e5d/Metrics)

`gym eval reverify` currently requires a resources server. Use the taskset
report above to aggregate saved Harbor verifier scores.

## Tests

The benchmark tests live in the core CI test tree:

```bash
pytest tests/unit_tests/benchmarks/test_bioprobench.py -q
pytest --collect-only tests/unit_tests/benchmarks/test_bioprobench.py -q
```

The agent server has its own component suite:

```bash
pytest responses_api_agents/direct_text_agent/tests/ -q
```
