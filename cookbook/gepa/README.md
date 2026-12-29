# Optimize a prompt with GEPA

## What it shows

Use [GEPA](https://gepa.dev/), an optimizer that uses model-generated reflection on
scored attempts, to improve an agent's instructions without changing model weights.
GEPA can optimize text such as prompts, skills, and configurations. This recipe
optimizes a single system prompt and saves it as a reusable prompt config.

GEPA manages prompt search and selection. NeMo Gym executes the tasks, verifies
the answers, and provides model server access for evaluation and reflection.

The [house-style dates benchmark](../../benchmarks/house_style_dates/README.md)
provides a small example: normalize dates using a hidden day-first convention.
The baseline prompt specifies the output format but omits that convention. GEPA
uses feedback from attempts to propose clearer instructions, then compares their
validation scores.

## When to use it

Use this pattern when you can edit the agent's instructions and have representative
tasks with a meaningful verifier. [GEPA's guide](https://gepa.dev/guides/#when-to-use-gepa)
highlights these use cases:

- **Expensive or slow rollouts:** use feedback from attempts to guide prompt revisions
when evaluating many alternatives is costly.
- **Limited data:** search with a small task set when you lack enough examples for
fine-tuning. This recipe still requires tasks and feedback for optimization, plus
separate validation and test tasks to assess the result.
- **API-only model access:** improve instructions when model weights are unavailable.
- **Readable changes:** inspect the revised instructions and reflection feedback
alongside measured scores.
- **Before or alongside training:** improve the prompt first, then consider supervised
fine-tuning or reinforcement learning for further gains when you can update weights.

Compare prompts by hand when you already have a few alternatives to test. Consider
training when prompt changes are insufficient and you have the data, compute, and
weight access it requires. These approaches can complement prompt optimization.

## How it works

The recipe connects GEPA to NeMo Gym through an evaluator in [optimize.py](optimize.py):

1. **Setup.** Load a baseline prompt and separate train and validation

   tasks with `plan_benchmark`. Test tasks stay held out.
2. In a loop:
   1. **Evaluate a candidate prompt** Place the candidate in each task's system message and submit

      it through `TaskRunner`. The agent server calls the policy model, and the resources
        server verifies the answer. Return the reward, input, and output to GEPA as
        Actionable Side Information (ASI), its term for diagnostic feedback.
   2. **Reflect and select.** GEPA uses that feedback to request a revised prompt through

      `ModelServerClient` and the `reflection_model` model server. This recipe allows up to three
        proposals; GEPA selects the result using validation scores.
3. **Save the selection.** Export `best_prompt.yaml` and the search history for inspection

   and a separate held-out comparison.

To reuse the pattern, supply an evaluator that places candidates in your task input
and returns scores and useful feedback. NeMo Gym runs the tasks; GEPA controls the search.
To use an existing Gym benchmark, load its tasks with `plan_benchmark(...)`, define
separate train/validation/test sets, and adapt baseline and candidate placement and
evaluator feedback to that benchmark.

Finite, unmasked graded rewards pass through unchanged, including wrong-answer zero;
zero is never retried. As a recipe convention, explicitly identified policy context-limit,
confirmed policy-response timeout, budget-limit, and malformed-output failures count as
wrong (zero), with their kind and reason in reflection feedback. Setup/authentication errors,
unsupported parameters, provider outages, judge faults, and ambiguous failures are not model zeros.
Masked, missing, nonfinite, or conflicting grades stop the search with diagnostics.
Stage-less policy-specific kinds rely on correct producer tagging: the outcome adapter
may omit stage and other evidence.

Only a nonterminal collector refused-connection or connect-timeout failure confirmed
`not_sent` is retried, once after one second, with the same candidate and task.
DNS, TLS, and unidentified connector faults stop. Each `TaskRunner` call already retries
refused connections for up to 60 seconds and dropped calls twice; the extra attempt can
therefore add another 60-second connection window. Delivered or possibly delivered failures
(including provider 503s) stop; replay could duplicate an episode. Judge failures need
saved-answer regrading, which this recipe does not implement. Retry history stays in feedback
or the final error. Adapt these explicit boundaries when using another benchmark; reporting
classification alone does not authorize scoring or replay. GEPA's evaluation cache is
disabled because version 0.1.4 can reuse train entries during validation. Use a
fresh output directory for each search; resuming a partial search is not supported.
An aborted search does not export `best_prompt.yaml` or `search_history.json`.

## Run

From the repository root, activate your NeMo Gym environment.
Choose a policy model to answer tasks and a reflection model to propose prompt
revisions. They can use the same model or different providers supported by Gym's
model servers. The commands below use OpenAI as an example; for this configuration,
set `openai_api_key` in local `env.yaml` with access to `gpt-6.1-terra` (policy) and
`gpt-6.1-sol` (reflection). To use another provider, update the policy CLI flags and
the reflection model configuration in [config.yaml](config.yaml).

Install GEPA and prepare the [date benchmark](../../benchmarks/house_style_dates/README.md):

```sh
uv pip install 'gepa==0.1.4'
gym eval prepare --benchmark house_style_dates
```

In terminal 1, start NeMo Gym using [config.yaml](config.yaml):

```sh
gym env start --config cookbook/gepa/config.yaml \
  --model-type openai_model --model gpt-6.1-terra --model-url https://api.openai.com/v1 \
  --model-api-key '${openai_api_key}'
```

The flags configure the policy model; change the reflection model in `config.yaml`.
If the head server starts on an address other than `127.0.0.1:11000`, update
`registry_server` at the bottom of [optimize.py](optimize.py) to match.

In terminal 2, run the optimizer:

```sh
python -m cookbook.gepa.optimize
```

Results go to `results/gepa-house-style-dates/search/`.

## Check the result

The run writes to `results/gepa-house-style-dates/search/`:

- `best_prompt.yaml`: the selected prompt config, rendered into held-out rows as shown below.
- `search_history.json`: GEPA's candidates and validation scores.

The command prints the path to `best_prompt.yaml`. A successful search may select
the baseline; the output files alone do not establish an improvement.

### Compare on held-out tasks

Compare the baseline prompt and GEPA's selected best prompt on the same held-out
test tasks. Keep NeMo Gym running.

The Python block below prepares both versions. It works around
[#7445](https://github.com/NVIDIA-NeMo/Gym/issues/7445) by inserting the prompts
before building episode requests. Once fixed, `gym eval run --prompt-config`
should handle prompt insertion during evaluation.

```sh
python - <<'PY'
import json
from pathlib import Path

from nemo_gym.data import apply_prompt_to_row, load_prompt_config, materialize_task

rows = [json.loads(line) for line in Path("benchmarks/house_style_dates/data/test.jsonl").read_text().splitlines()]
prompts = {
    "baseline": "benchmarks/house_style_dates/prompt.yaml",
    "candidate": "results/gepa-house-style-dates/search/best_prompt.yaml",
}
for name, prompt_path in prompts.items():
    prompt = load_prompt_config(prompt_path)
    tasks = [materialize_task(apply_prompt_to_row(row, prompt), taskset="house_style_dates") for row in rows]
    output = Path("results/gepa-house-style-dates") / name / "input.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(task) + "\n" for task in tasks))
PY
```

Evaluate the baseline prompt on the held-out test tasks (this makes model calls):

```sh
gym eval run --no-serve --config cookbook/gepa/config.yaml \
  --model-type openai_model --model gpt-6.1-terra \
  --model-url https://api.openai.com/v1 --model-api-key '${openai_api_key}' \
  --agent house_style_dates_simple_agent \
  --input results/gepa-house-style-dates/baseline/input.jsonl \
  --output results/gepa-house-style-dates/baseline/rollouts.jsonl --num-repeats 2
```

Evaluate GEPA's selected best prompt on the same tasks (this also makes model calls):

```sh
gym eval run --no-serve --config cookbook/gepa/config.yaml \
  --model-type openai_model --model gpt-6.1-terra \
  --model-url https://api.openai.com/v1 --model-api-key '${openai_api_key}' \
  --agent house_style_dates_simple_agent \
  --input results/gepa-house-style-dates/candidate/input.jsonl \
  --output results/gepa-house-style-dates/candidate/rollouts.jsonl --num-repeats 2
```

Compare their scores:

```sh
gym eval compare \
  --baseline results/gepa-house-style-dates/baseline/rollouts.jsonl \
  --candidates results/gepa-house-style-dates/candidate/rollouts.jsonl \
  --output-dir results/gepa-house-style-dates/comparison
```

If the registry address is nondefault, append
`++head_server.host=<host> ++head_server.port=<port>` to both collections.
See NeMo Gym's [comparison guide](https://github.com/NVIDIA-NeMo/Gym/blob/main/fern/versions/latest/pages/evaluation/compare-results.mdx)
for interpreting the report and choosing repeat counts.

<details>
<summary>After #7445 is fixed (expected workflow; not yet validated)</summary>

Once [#7445](https://github.com/NVIDIA-NeMo/Gym/issues/7445) is fixed, the
benchmark-aware commands below should replace the Python preparation block and the
current evaluation commands. Gym will prepare the held-out test tasks, apply each
prompt, and manage the evaluation servers. Stop the deployment from the earlier
Run section first; this version starts its own. These commands use the same OpenAI
policy example as above.

Evaluate the baseline prompt on the held-out test tasks:

```sh
gym eval run --benchmark house_style_dates --split benchmark \
  --model-type openai_model --model gpt-6.1-terra \
  --model-url https://api.openai.com/v1 --model-api-key '${openai_api_key}' \
  --prompt-config benchmarks/house_style_dates/prompt.yaml --num-repeats 2 \
  --output results/gepa-house-style-dates/baseline/rollouts.jsonl
```

Evaluate GEPA's selected best prompt on the same tasks:

```sh
gym eval run --benchmark house_style_dates --split benchmark \
  --model-type openai_model --model gpt-6.1-terra \
  --model-url https://api.openai.com/v1 --model-api-key '${openai_api_key}' \
  --prompt-config results/gepa-house-style-dates/search/best_prompt.yaml --num-repeats 2 \
  --output results/gepa-house-style-dates/candidate/rollouts.jsonl
```

Compare their scores:

```sh
gym eval compare \
  --baseline results/gepa-house-style-dates/baseline/rollouts.jsonl \
  --candidates results/gepa-house-style-dates/candidate/rollouts.jsonl \
  --output-dir results/gepa-house-style-dates/comparison
```

</details>

### Recorded results

A fresh run of the current cache-disabled recipe used `gpt-6.1-terra` as the
policy and `gpt-6.1-sol` for reflection, with GEPA 0.1.4. Search used the full
48-task train and 48-task validation sets. GEPA made three proposals and 114
evaluator calls: two full 48-task validation evaluations and 18 train evaluations
in three-task minibatches (nine distinct train tasks, each evaluated for the
parent and proposal). It selected the first proposal, which explicitly adds the
day-first rule; validation accuracy rose from 25% to 100%.

The selected prompt was frozen before comparing both prompts on the same 48
held-out test tasks, with two repeats each (96 outcomes per prompt). Baseline
accuracy was **24/96 (25%)**, versus **96/96 (100%)** for the selection: a
**75 percentage point** gain. Both arms used the same deployment and default
sampling settings. The saved `gym eval compare` output was:

```text
Metric        Baseline  Candidate  Delta
mean/reward   0.2500    1.0000     +0.7500 (+300.0%)
Sample flips: 36 fail→pass, 0 pass→fail over 48 common tasks
```

The comparison reported a 95% interval of [0.7500, 0.7500] for the reward delta:
both repeats had identical accuracy. This degenerate interval describes repeat
variation on these fixed tasks, not uncertainty over other tasks; SciPy also
warned about precision loss for nearly identical values. Each collection had 96
healthy rollout verdicts, zero unhealthy and zero unobserved, with no failed,
masked, unscored or missing outcomes.

An initial search was interrupted to enable model-call capture explicitly;
its partial state was not resumed or used for selection. The shorter held-out
commands failed before model calls because collection needed the complete config
and policy definition. The commands above include the flags used successfully.

This is a deliberately constructed synthetic example: the baseline prompt omits
the day-first rule used by the verifier, and 36 of the 48 test tasks are ambiguous
slash dates. Recovering that missing convention can therefore produce a large
gain. This run demonstrates the current optimization workflow; it does not
establish general performance.

## Next steps

TODO: Add links to related cookbook recipes as more recipes become available.
