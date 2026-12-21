# Optimize a prompt with GEPA

## What it shows

- Use GEPA, a prompt optimizer that uses model-generated reflection on scored attempts,
  to improve an agent's prompt without changing model weights.
- Run [optimize.py](optimize.py) to propose a system prompt for the
  [house-style dates benchmark](../../benchmarks/house_style_dates/README.md).
  The task is to normalize dates using a hidden day-first convention.
- Evaluate candidates through NeMo Gym, give GEPA the verifier's reward and attempt
  feedback, and export the selected prompt as a reusable `best_prompt.yaml`.

## When to use it

- Use this approach when you can change the prompt, have representative tasks and a
  meaningful verifier, and want to search for instructions that improve the score.
  It also works when you cannot update the model's weights, such as with a hosted model.
- Compare prompts by hand when you have only a few known alternatives to evaluate.
  GEPA is useful when you want a reflection model to propose revisions from feedback.
- Consider training when you can update model weights and need behavior that prompt
  changes alone do not achieve. Keep a held-out evaluation for either approach.

## How it works

- `plan_benchmark("house_style_dates/search")` prepares train and validation tasks.
  GEPA's `optimize_anything` evaluates the baseline, requests one candidate proposal
  from `reflection_model`, and selects a prompt using validation scores.
- `place_candidate` replaces the planned task's system message while preserving its
  identity, other inputs, and verifier settings. The test split stays held out.
- Graded rewards pass through unchanged. Model failures score zero with error feedback
  for reflection. Masked outcomes and other ungraded results are attempted up to three
  times, then raise so infrastructure failures do not become scores.
- Evaluation and reflection run sequentially (`parallel=False`). Both use NeMo Gym's
  model servers; the reflection client and HTTP pools close on success or failure.

## Files

- [optimize.py](optimize.py): candidate placement, evaluation, reflection, and prompt export.
- [config.yaml](config.yaml): benchmark configuration plus the reflection model server.
- [House-style dates](../../benchmarks/house_style_dates/README.md): data preparation,
  baseline prompt, task wiring, and scoring contract.
- [best_prompt.yaml](best_prompt.yaml): frozen reference prompt from a historical run.
- [test_recipe.py](test_recipe.py): CPU checks of the optimizer and client integration.

## Run

Run these commands from the repository root with the environment containing NeMo Gym
activated. This recipe depends on
[PR #7450](https://github.com/NVIDIA-NeMo/Gym/pull/7450), which provides
`ModelServerClient`; use a checkout that includes it until it merges.

Install the recipe dependency:

```sh
uv pip install 'gepa==0.1.4'
```

Prepare the [date benchmark](../../benchmarks/house_style_dates/README.md):

```sh
gym eval prepare --benchmark house_style_dates
```

Start Gym in terminal 1:

<details>
<summary>Model server setup</summary>

Put your API key in local `env.yaml` as `openai_api_key`, then run:

```sh
gym env start --config cookbook/gepa/config.yaml \
  --model-type openai_model --model gpt-6.1-terra --model-url https://api.openai.com/v1 \
  --model-api-key '${openai_api_key}'
```

These model flags override `env.yaml` defaults. Check the head server's unprefixed
`Uvicorn running on ...` line for its address; 11000 is the default, but can change.

</details>

The policy model is Terra (`gpt-6.1-terra`). The recipe's `config.yaml` also starts
`reflection_model` with Sol (`gpt-6.1-sol`) and the same key. Both use the model
server's default sampling and output budget. Your API key needs access to both aliases.
Change the reflection server's model, endpoint or key in Gym config as needed;
the policy model flags above apply to `policy_model`.

Match `registry_server` at the bottom of `optimize.py` to that running server.
In terminal 2, run the optimizer:

```sh
python -m cookbook.gepa.optimize
```

Stop NeMo Gym with Ctrl-C in terminal 1 when finished.

## Cost and budget

- Preparation and the CPU tests below make no paid model calls. Optimization and
  held-out rollout collection make model calls and can incur provider charges.
- The script permits one candidate proposal with `max_candidate_proposals=1` in
  `optimize.py`. This limits proposals, not total model calls or spend: evaluating
  prompts runs policy calls over tasks, reflection makes additional calls, and retries
  can add calls. Held-out collection below requests 192 rollout outcomes.
- For an independent search, choose a fresh `output_dir`. To resume an interrupted
  search, rerun with the same directory and unchanged benchmark, policy, prompt, and
  search settings. GEPA saves checkpoints and caches completed evaluations there.

## Check the result

The run writes to `results/gepa-house-style-dates/search/`:

- `best_prompt.yaml`: the selected prompt config, rendered into held-out rows as shown below.
- `search_history.json`: GEPA's candidates and validation scores.

The command prints the path to `best_prompt.yaml`. A successful search may select
the baseline; the output files alone do not establish an improvement.

Run the CPU checks:

```sh
python -m pytest --pyargs cookbook.gepa -q -o addopts=''
```

These CPU tests use real GEPA, synthetic policy answers, and local reflection fixtures;
they make no paid calls. They check integration behavior rather than model quality.
For a separate held-out comparison, render each prompt into the flat test rows before
calling `materialize_task`. The taskset routes these tasks to `single_agent_turn`;
`plan_benchmark` already performs materialization for the optimizer, so `place_candidate`
updates its planned inputs directly. Avoid `--prompt-config` on materialized rows:
[#7445](https://github.com/NVIDIA-NeMo/Gym/issues/7445) tracks its failure to find
template fields nested under `task_input`.

After preparation and optimization, create both held-out inputs without model calls:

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

Then collect each input against the running deployment (these commands make model calls):

```sh
for name in baseline candidate; do
  gym eval run --no-serve --agent house_style_dates_simple_agent \
    --input "results/gepa-house-style-dates/$name/input.jsonl" \
    --output "results/gepa-house-style-dates/$name/rollouts.jsonl" --num-repeats 2
done
gym eval compare \
  --baseline results/gepa-house-style-dates/baseline/rollouts.jsonl \
  --candidates results/gepa-house-style-dates/candidate/rollouts.jsonl \
  --output-dir results/gepa-house-style-dates/comparison
```

If the registry address is nondefault, append
`++head_server.host=<host> ++head_server.port=<port>` to both collections.
See Gym's [comparison guide](https://github.com/NVIDIA-NeMo/Gym/blob/main/fern/versions/latest/pages/evaluation/compare-results.mdx)
for interpreting the report and choosing repeat counts.

With Terra as the policy and Sol as the reflector, one proposal improved held-out
test accuracy from **12/48 (25%)** for the baseline to **48/48 (100%)** for the selected
prompt: a **75 percentage point** gain.
There were zero failed, masked, unscored or missing outcomes. This run used 48 test
tasks and one repeat per prompt; the commands above request two repeats for a fresh
comparison. GEPA reused three train-cache entries during validation; those validation
tasks were checked separately and all passed. The held-out collections used fresh
calls throughout. A single run on this synthetic task does not establish general performance.

The saved `gym eval compare` output for that one-repeat run was:

```text
Metric        Baseline  Candidate  Delta
mean/reward   0.2500    1.0000     +0.7500 (+300.0%)
Sample flips: 36 fail→pass, 0 pass→fail over 48 common tasks
```

Confidence intervals were unavailable with one repeat. Both collections had 48 healthy
rollout verdicts, zero unhealthy and zero unobserved. Raw artifacts remain local.

In a historical held-out comparison, the bundled [reference prompt](best_prompt.yaml)
scored **95/96**, versus **29/96** for the baseline with GPT-4.1 mini (48 tasks,
two repeats per prompt).
That comparison predates the updated recipe and does not validate its reflection/client
integration. A fresh search may retain the baseline; results vary.

## Adapt it

- Select your benchmark with `plan_benchmark(...)`, load its baseline prompt, and
  partition its tasks into separate train, validation, and held-out test sets.
- This recipe covers JSONL rows today. Its `place_candidate` assumes a system message
  at `task_input.responses_create_params.input`. Task folders need the candidate
  placed in each task's input instead; changing only the benchmark name does not
  implement that adaptation. See [#7448](https://github.com/NVIDIA-NeMo/Gym/issues/7448).
- Change candidate placement and feedback to match your task input and verifier.
  Preserve task identity and verifier settings, keep expected answers out of the
  policy model's input, and leave GEPA's example rows unchanged for cache reuse.
- Configure the policy and reflection model servers in NeMo Gym config. Adjust the
  proposal budget in `optimize.py` and use a fresh output directory when changing the
  benchmark or search settings.
- Check your candidate-placement and scoring behavior with CPU tests, then evaluate
  the baseline and frozen selection on the same held-out tasks. Inspect failures,
  masks, and coverage alongside reward before claiming a gain.

Code and fixture data: Apache-2.0.
