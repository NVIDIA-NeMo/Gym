# Improve an agent prompt with GEPA

This recipe uses GEPA's `optimize_anything` API to improve a system prompt, with
NeMo Gym running and scoring house-style date tasks. Policy calls go through
NeMo Gym's model server; GEPA calls the reflection provider directly through its
LiteLLM integration. The complete loop is checked on CPU with a synthetic policy
and stub reflection model. The bundled optimized prompt scored 95/96 against a
baseline of 29/96 with GPT-4.1 mini across two repeats of 48 held-out tasks.

The measured GPT-4.1 mini selection is bundled as [best_prompt.yaml](best_prompt.yaml), a frozen
reference you can inspect or use with `--prompt-config cookbook/gepa/best_prompt.yaml`.
Each fresh optimization run writes its own `best_prompt.yaml` in the chosen output directory.

This recipe optimizes a system prompt using existing NeMo Gym APIs.

## Tasks and baseline

Numeric dates follow a hidden day-first convention. The baseline prompt omits it.
Train, validation, and test each contain 48 fixed rows: 36 ambiguous numeric dates
and 12 ISO/month-name dates. Splits use disjoint decades.
Keep test out of candidate selection and reflection. For a quick smoke test, use
`--split train --limit 5`.

The existing `string_match` resources server grades all assistant text exactly after
trimming surrounding whitespace. Rows select `extraction_mode: full_response` and
`case_sensitive: true`; no custom resources server or judge is needed.

Activate the Python environment that has Gym and this recipe available. Use a
writable working directory for outputs and an `env.yaml` containing `openai_api_key`.
Gym resolves the `cookbook/gepa/...` config, prompt and input paths from its install
root when it ships the recipe. For a checkout, use the Gym development environment.
Collect a baseline:

```sh
gym eval run --config cookbook/gepa/config.yaml \
  --model-type openai_model --model gpt-4.1-mini --model-url https://api.openai.com/v1 \
  --model-api-key '${openai_api_key}' --agent house_style_dates_simple_agent \
  --split train --prompt-config cookbook/gepa/prompt.yaml \
  --output results/gepa-house-style-dates/train/rollouts.jsonl \
  --num-repeats 1 --temperature 0 --max-output-tokens 128 --concurrency 8
```

Repeat with `--split validation` and a fresh output directory. These are raw JSONL
tasks; only `date_text` goes into the user message. References remain verifier metadata.

## Evaluate one candidate

Start the existing servers in one terminal:

```sh
gym env start --config cookbook/gepa/config.yaml \
  --model-type openai_model --model gpt-4.1-mini --model-url https://api.openai.com/v1 \
  --model-api-key '${openai_api_key}' \
  +policy_model.responses_api_models.openai_model.request_overrides.temperature=0 \
  +policy_model.responses_api_models.openai_model.request_overrides.max_output_tokens=128
```

In another terminal, evaluate a manually supplied prompt:

```sh
python - <<'PY'
import json
from pathlib import Path

from cookbook import gepa
from cookbook.gepa.utils import date_evaluator
from nemo_gym.config import BaseServerConfig
from nemo_gym.data import load_prompt_config

recipe = Path(gepa.__file__).resolve().parent
example = json.loads((recipe / "data/train.jsonl").read_text().splitlines()[0])
prompt = load_prompt_config(str(recipe / "prompt.yaml"))
candidate = {"system_prompt": prompt.system + " Interpret numeric dates as DD/MM/YY (day-first)."}
registry = BaseServerConfig(host="127.0.0.1", port=11000)
with date_evaluator(registry_server=registry, user_template=prompt.user) as evaluate:
    score, info = evaluate(candidate, example)
    print(score, info["output"])
PY
```

Use the registry's actual host and port if different. Leave the servers running for
the search and held-out comparison, then stop them.

`utils.py` owns the small execution bridge. Its reusable
`candidate_evaluator(registry_server=..., prepare_row=...)` takes an environment
function that applies the candidate and returns one complete Gym row, including its
identity and routing. It runs `TaskRunner` and returns the verifier's finite,
unmasked reward plus public task ID, prompt, and output. Other environments supply
their own preparation and diagnostics; candidate injection must be verified for
each environment and harness.

The date helper uses the same user template throughout search and export. The bundled
template is `Date: {date_text}`. It inserts the system candidate literally. Its GEPA
feedback record contains `task_id`, `input`, `output`,
`expected_answer`, `reward`, and `feedback`. Here `output` is the assistant's text,
not the full response JSON. For example:

```json
{
  "task_id": "train-11-0000",
  "input": "05/11/02",
  "output": "2002-05-11",
  "expected_answer": "2002-11-05",
  "reward": 0.0,
  "feedback": "Exact-match verifier reward: 0. Surrounding whitespace is ignored."
}
```

Assistant text is capped at 2,000 characters, including an explicit truncation
marker. Missing or malformed public output adds a diagnostic while preserving the
verifier's score. The recipe summarizes that reward and grading rule in `feedback`;
it does not claim to reproduce a verifier-authored message, which `TaskRunner`'s
public outcome does not expose. Reference answers remain outside policy input;
the feedback record omits the full policy prompt. Wrong answers keep their verifier
score. Reported failures, masked results, and missing/non-finite rewards raise
rather than becoming optimization scores.

Use this synchronous helper in a standalone process on its owning thread, with all
calls inside the context. It owns one event loop and closes the data HTTP client
it uses. It must not share that client with unrelated work. The verified GEPA
version is `gepa==0.1.4`; `optimize.py` sets
`EngineConfig(parallel=False, raise_on_exception=True)`. GEPA is optional and is not
needed to evaluate a manually supplied candidate.

## Optimize the prompt

Install the optional dependencies into the active Python environment:

```sh
uv pip install --python "$(python -c 'import sys; print(sys.executable)')" \
  'gepa==0.1.4' 'litellm>=1.83.0,<1.92'
```

The base GEPA wheel plus LiteLLM is sufficient; the recipe does not need GEPA's
datasets or experiment-tracking extras.

Use the running servers from the previous step. Set `OPENAI_API_KEY` in the optimizer
process for OpenAI reflection. Replace `<reflection-model>` with a model available
to your account and choose a fresh `run_dir` for each search:

```sh
export GEPA_REFLECTION_MODEL='openai/<reflection-model>'
run_dir=results/gepa-house-style-dates/run-001
python -m cookbook.gepa.optimize \
  --reflection-model "$GEPA_REFLECTION_MODEL" \
  --max-evals 49 --max-proposals 1 \
  --output-dir "$run_dir/search"
```

Use a different LiteLLM model identifier and its provider's credential environment
variables to try another reflector. The optimizer does not read
reflection credentials from Gym's `env.yaml`; that file configures the policy model
server separately. `--registry-host` and `--registry-port` attach to a different
running deployment. `--help` works without the optional GEPA installation.

The baseline system prompt seeds the search. Training rows supply reflection
minibatches; validation rows select candidates. Validation therefore participates
in optimization. The test split is held back for the separate frozen-prompt comparison.

The defaults are seed 0, a 160-metric-call stopping threshold, and at most three
candidate proposals. **The metric threshold is not a hard call or spending cap.**
GEPA first evaluates all 48 validation rows and checks stopping conditions between
complete iterations/batches, which can overshoot the threshold. Reflection calls
are additional provider calls. The recipe requires `--max-evals` above 48 so there
is room to attempt a proposal. Choose budgets before starting a paid run.

Each run needs a fresh output directory: an existing path is rejected rather than
silently resuming GEPA state or overwriting evidence. A completed run writes:

- `best_prompt.yaml`: a prompt config for later `gym eval run --prompt-config` use.
  Literal candidate braces are escaped for Gym's template renderer; the user template
  stays fixed. The rendered system text is the candidate GEPA selected.
- `search_history.json`: retained candidates, lineage, validation scores, discovery
  counts, metric-call count, seed, and best index. This is not every rejected proposal.
- GEPA's own `gepa_state.bin`, `run_log.json`, `candidates.json`, and text/visual logs.
  An interrupted/failed run may leave partial evidence, without a final best prompt.

This command performs real policy and reflection calls.

## Compare on held-out tasks

Use the same running policy model and sampling settings for both prompts. Use the
`run_dir` from the search and leave the exported prompt frozen while evaluating
the 48 test tasks twice per prompt:

```sh
selected_prompt="$run_dir/search/best_prompt.yaml"
comparison_dir="$run_dir/heldout"

collect_test() {
  gym eval run --no-serve --input cookbook/gepa/data/test.jsonl \
    --agent house_style_dates_simple_agent --prompt-config "$1" --output "$2" \
    --num-repeats 2 --temperature 0 --max-output-tokens 128 --concurrency 8
}

collect_test cookbook/gepa/prompt.yaml "$comparison_dir/baseline/rollouts.jsonl" &&
collect_test "$selected_prompt" "$comparison_dir/optimized/rollouts.jsonl" &&
gym eval compare \
  --baseline "$comparison_dir/baseline/rollouts.jsonl" \
  --candidates "$comparison_dir/optimized/rollouts.jsonl" \
  --agent house_style_dates_simple_agent --output-dir "$comparison_dir/comparison"
```

The comparison reports mean rewards and their difference. If GEPA retained the
baseline, both evaluations use the same prompt and any observed difference comes
from policy variation.

## Check the result

### CPU checks

Run the CPU checks with `pytest` in the active environment, without model credentials:

```sh
python -m pytest --pyargs cookbook.gepa -q -o addopts=''
```

The checks independently parse and verify all 144 references, test strict grading,
literal prompt injection/reference isolation, multiple task schemas and nonbinary
scores, failure handling, and actual HTTP-session cleanup across contexts. Feedback
checks cover text display, diagnostics, and truncation. With optional `gepa==0.1.4`
installed, tests also run the actual optimizer with mocked Gym dispatch and a stub
reflection model, using the existing verifier endpoint. They check proposal
application/selection, saved history, agreement between the adapted user template
and exported prompt, literal braces, budget-threshold behavior, and propagation of
ungraded outcomes. Install `gepa==0.1.4` to run the full CPU check. Its cases skip
visibly when GEPA is absent. No external model or reflection-provider calls occur.

The deterministic CPU scenario starts with an always-wrong synthetic policy and
lets the reflection stub propose an improved instruction. It selects that candidate
with validation scores `0.0 -> 1.0`, retaining two candidates and one reflection call.
Its 49-call threshold finishes at 102 metric calls because the complete candidate
evaluation overshoots. These values demonstrate plumbing, not measured model quality.

### Reference check for scheduled and pre-release runs

Use the OpenAI server and optimization commands above. The policy is `gpt-4.1-mini`
at `https://api.openai.com/v1`, served through `openai_model` with temperature 0
and maximum output 128. The recorded policy responses identified
`gpt-4.1-mini-2025-04-14`. Use GEPA 0.1.4 and pin `litellm==1.91.5` in the
install command for this check. Record the chosen `GEPA_REFLECTION_MODEL` with
the run's settings. The search uses seed 0, a minibatch of 3, a 49-metric-call
stopping threshold and at most one proposal. Search completion is checked separately
from the frozen reference prompt's quality, so the quality bounds do not depend on
which reflection model is available.

- **Search.** The seed's 48 validation tasks and any later evaluations should all
  return finite, unmasked rewards. Expect a completed reflection call, `best_prompt.yaml`,
  and `search_history.json` whose selected validation score is at least the seed's score.
  A rejected proposal and a retained seed are valid outcomes. Prompt text and scores
  can vary across runs, even at policy temperature 0.
- **Frozen reference comparison.** Replace the first two assignments in the comparison block with
  `selected_prompt=cookbook/gepa/best_prompt.yaml` and
  `comparison_dir="$run_dir/reference-heldout"` to check the bundled mini-policy
  prompt independently of the new reflection proposal. Require all 96 outcomes per
  prompt to be graded, with zero failed, masked or missing outcomes. Expect the
  bundled prompt to score at least 90/96, including at least 23/24 unambiguous dates,
  and at least 48 more correct answers than the baseline. Changes outside these
  bounds require review before release. These are acceptance bounds for this fixed
  task set. The measured mini-policy run scored 29/96 and 95/96.

### Measured results

The bundled prompt was evaluated with policy model `gpt-4.1-mini-2025-04-14`,
temperature 0 and maximum output 128 on all 48 held-out tasks with two repeats:

| Prompt | Correct | Ambiguous dates | Unambiguous dates |
| --- | --- | --- | --- |
| Baseline | 29/96 (30.21%) | 5/72 | 24/24 |
| Bundled optimized prompt | 95/96 (98.96%) | 71/72 | 24/24 |

All 192 evaluations completed with zero failed, masked or missing outcomes.
The gain was 68.75 percentage points, with no paired regressions. The remaining
optimized-prompt error interpreted `10/12/27` as `2010-12-27` instead of `2027-12-10`.
Model-call capture was disabled, so detailed model-call health checks were unavailable.
These results describe this fixed toy task set; they do not establish performance
across environments, and hosted model scores can vary between runs.

## Optional Codex comparison

Docker is only for Codex's runtime. On Docker Desktop, enable host networking so
the sandbox can reach the model server on localhost:

```sh
gym eval run --config cookbook/gepa/codex.yaml \
  --model-type openai_model --model gpt-4.1-mini --model-url https://api.openai.com/v1 \
  --model-api-key '${openai_api_key}' --agent codex_agent --split validation \
  --prompt-config cookbook/gepa/prompt.yaml \
  --output results/gepa-house-style-dates/codex/rollouts.jsonl \
  --limit 4 --num-repeats 1 --concurrency 2 +server_shutdown_timeout_seconds=30
```

Codex receives system text as developer instructions. Its config sets sampling at
the model server because its task requests reject temperature/output-limit fields.

Code and fixture data: Apache-2.0. No data downloads or judge calls are needed.
