# Arena Resources Server

Evaluate a model's chat capabilities on diverse conversational prompts. An LLM judge compares each response with a saved baseline in both answer orderings to reduce positional bias. Only the policy's final answer is sent to the judge.

## Choose a benchmark

| Benchmark | Prompts | Main differences |
|---|---:|---|
| [`lmarena_v4`](../../benchmarks/lmarena_v4/README.md) | 2,328 | Recommended. Gemini 3.8 Flash judge, upper-length-only style control. |
| `lmarena_v3` | 3,713 | Legacy/deprecated. Exact human-battle opponents, equal verdict weights, `both bad` as a tie, reference-length style control. |
| ↳ Subset of Super3.5's difficulty level | 2,328 | `config_super35_gemini38flash_judge.yaml`; Gemini 3.8 Flash judge. |
| ↳ Subset of Nano3.5's difficulty level | 1,371 | `config_nano35_gemini38flash_judge.yaml`; Gemini 3.8 Flash judge. |
| `lmarena_v2` | 1,475 | Legacy/deprecated. Synthetic baselines, strong verdict weight 3, `both bad` excluded, Bradley-Terry style control. |
| `vision_arena_v1` | 486 | Fixed subset of 500 upstream prompts; 14 lack usable baseline answers. Multimodal judge, no style control. |

Subset configs live in `benchmarks/lmarena_v3/`; use
`config_super35_glm53_judge.yaml` or `config_nano35_glm53_judge.yaml` for GLM-5.3.

Note, you can override the judge in your config or on the CLI with
`++judge_model.responses_api_models.vllm_model.model=<judge-model-id>`.

## Setup

Run commands from the repository root with the project environment active. Add your endpoint settings to `env.yaml`:

```yaml
policy_base_url: https://YOUR_MODEL_ENDPOINT/v1
policy_api_key: YOUR_MODEL_API_KEY
policy_model_name: YOUR_MODEL_ID
judge_api_key: YOUR_JUDGE_API_KEY
```

Gym loads these values automatically, so evaluation commands do not need endpoint, model, or API-key flags. The benchmark's dummy judge key only allows dataset preparation without credentials; `env.yaml` overrides it during evaluation.

The benchmark config defines the judge and generation settings. Both LMArena versions use policy reasoning, `temperature: 1.0`, and `top_p: 0.95`.

Download the validation data from the internal GitLab registry:

```bash
gym eval prepare --config benchmarks/lmarena_v3/config.yaml
```

This creates `benchmarks/lmarena_v3/data/lmarena_v3_validation.jsonl` with 3,713 rows.

For a subset, replace `config.yaml` with its config in both preparation and evaluation commands.

## Run the benchmark

This command generates responses, judges them, and reports scores:

```bash
mkdir -p results/lmarena_v3/my-model

gym eval run \
    --config benchmarks/lmarena_v3/config.yaml \
    --agent lmarena_v3_benchmark_agent \
    --output results/lmarena_v3/my-model/rollouts.jsonl \
    --split benchmark \
    --resume \
    --concurrency 64 \
    ++reuse_existing_data_preparation=true
```

Replace the output path as needed. Use `--limit 3` for a smoke test. For concurrent runs, add a distinct `++head_server.port=<port>` to each command.

## Validation data

Each JSONL row contains:

```json
{
  "category": "lmarena_v3",
  "responses_create_params": {"input": [{"role": "user", "content": "<message>"}]},
  "question_id": "<question ID>",
  "question": "<judge-visible conversation>",
  "baseline_answer": "<baseline answer>",
  "baseline_model": "<baseline model name>",
  "other_answer": "<other model answer>",
  "other_model": "<other model name>",
  "winner": "<human verdict>",
  "style_reference_token_count": "<reference token count>",
  "is_lmarena_v2_prompt": "<whether the prompt is derived from lmarena_v2>",
  "metadata": "<prompt metadata>"
}
```

`responses_create_params.input` contains the complete conversation sent to the policy model. `question` is the same user message for single-turn prompts and a flattened conversation for multi-turn prompts. The `other_*`, `winner`, and style-reference fields are lmarena_v3 metadata.

## Scoring

| Metric | Meaning |
|---|---|
| `mean/reward` | Arithmetic mean of rewards returned by Arena verification; empty responses receive zero; a failed judge call returns a masked `judge_failed` response containing the existing answer, rather than a zero-valued game; a row whose judge game still has no verdict after `judge_max_attempts_per_game` calls receives zero (see below). `[[BB]]` is assigned a 0.5 reward. No bootstrap is applied. |
| `win_rate_no_SC` | Raw judge score computed from valid judgments, excluding failures. |
| `win_rate` | Style-controlled win rate. |
| `*_ci95_lower`, `*_ci95_upper` | Bootstrap 95% confidence interval, resampling individual judge games. |
| `verbosity_acceptance_rate` | Fraction of valid lmarena_v3 responses accepted by reference-length style control. |
| `max_token_reached_rate` | Fraction of lmarena_v3 responses that generated to the policy output limit. They receive score 0 and do not count as rollout failures. |
| `context_window_exceeded_rate` | Fraction of lmarena_v3 policy requests where prompt tokens plus requested output exceeded the model context window. They receive score 0 and do not count as rollout failures. |
| `answer_too_long_for_judge_rate` | Fraction of responses scored zero because the judge refused them as too long for its context window (see below). They do not count as rollout failures. |
| `rollout_failure_rate` | Fraction of main-output rows excluded because judgments were missing or unparseable, including judge games with no verdict. Scoring fails when it exceeds `max_rollout_failure_rate` (1% for LMArena, 5% for Vision Arena). Judge call outages are not counted here: they go to the failures sidecar, not the main metrics. |
| `response_tokens/*`, `reasoning_tokens/*` | Response and reasoning length statistics. |
| `arena/*`, `taxonomy-language/*`, `taxonomy-task-type/*` | Prompt count and ON/OFF scores for slices with at least 50 prompts. |

Each benchmark config also sets `health_check_max_not_final_failure_fraction` and `health_check_max_final_failure_fraction` to the same limit; an outage counts as final once its retries are used up. When judge outages exceed that share of expected rollouts, the run health check reports the run as unhealthy, but the score is still published. Withholding the score of an unhealthy run is a separate shared-health follow-up; these limits do not yet replace Arena's aggregation-time protection.

A judge game without a verdict (output cut at its token cap, blocked by the provider's content filter, empty or without a label) is asked again, up to `judge_max_attempts_per_game` calls per game (default 3). If it still has no verdict, the row stays in the main output with reward 0, `failure_kind: judge_no_verdict`, a `failure_reason` naming the game and both games. The win rates leave it out and count it in `rollout_failure_rate`, so `max_rollout_failure_rate` bounds how many such rows a run accepts; `mean/reward` counts it as zero.

`lmarena_v3` keeps the judge score when `0.5 < response length / reference length < 1.75`; otherwise it assigns zero. The reference length is the median length from reference models. For short references (at most 100 tokens), responses from 0 to 175 tokens are accepted.

When the judge refuses a request because it does not fit its context window, a response over that length limit scores zero in `win_rate`, as any response over the limit does, and also in `win_rate_no_SC` and `mean/reward`. The row is marked `answer_too_long_for_judge`. Any other failed judge call, and a refusal of a response within the limit, leaves the row to be judged again.

`lmarena_v2` instead uses fixed Bradley-Terry style coefficients and excludes `[[BB]]` from its `win_rate*` metrics.

## Generate and judge separately

Generate responses without calling the judge:

```bash
mkdir -p results/lmarena_v3/my-model

gym eval run \
    --config benchmarks/lmarena_v3/config.yaml \
    --agent lmarena_v3_benchmark_agent \
    --output results/lmarena_v3/my-model/responses.jsonl \
    --split benchmark \
    --resume \
    --concurrency 64 \
    ++reuse_existing_data_preparation=true \
    ++lmarena_v3_benchmark_resources_server.resources_servers.arena.generation_only=true
```

No judge calls are made during generation-only runs; only `response_tokens/*` and `reasoning_tokens/*` metrics are reported.

Judge the saved responses without calling the policy model:

```bash
gym eval reverify \
    --config benchmarks/lmarena_v3/config.yaml \
    --inputs results/lmarena_v3/my-model/responses_materialized_inputs.jsonl \
    --rollouts results/lmarena_v3/my-model/responses.jsonl \
    --output results/lmarena_v3/my-model/judged.jsonl \
    --concurrency 64
```

Both files are produced by the generation-only run. Reverification sends each saved response directly to the Arena verifier.

## Rejudge existing responses

Arena supports Gym's native stateless reverification, so saved responses can be rejudged without calling the policy model.

Use the rollout and materialized-input files from the original run:

```bash
gym eval reverify \
    --config benchmarks/lmarena_v3/config.yaml \
    --inputs results/old-run/rollouts_materialized_inputs.jsonl \
    --rollouts results/old-run/rollouts.jsonl \
    --output results/old-run/rejudged.jsonl \
    --concurrency 64
```

To recover only judge failures from a run's failure sidecar:

```bash
gym eval reverify --judge-failed-only \
    --config benchmarks/lmarena_v3/config.yaml \
    --inputs results/old-run/rollouts_materialized_inputs.jsonl \
    --rollouts results/old-run/rollouts.jsonl \
    --output results/old-run/recovered.jsonl \
    --concurrency 64
```

## Recompute scores

No model calls are needed:

```bash
resources_servers/arena/.venv/bin/python resources_servers/arena/scripts/compute_rollout_scores.py \
    results/lmarena_v4/my-model/judged.jsonl \
    --version lmarena_v4
```

## Scripts

Run these scripts with `resources_servers/arena/.venv/bin/python` so Arena-specific dependencies are available.

| Script | When to use it |
|---|---|
| `compute_rollout_scores.py` | Recompute standard Arena metrics from saved rollouts. |
| `compute_rollout_scores_by_custom_taxonomy.py` | Score saved rollouts using a supplied question-to-label taxonomy. |
| `count_rollout_tokens.py` | Inspect response, reasoning, and baseline token lengths in one rollout file. |
| `count_rollout_tokens_directory.py` | Run the token-length report across matching rollout files in a directory. |
| `create_replay_validation_from_arena_eval.py` | Convert human Arena evaluation records into prompts for replaying model responses; use OFF scores because its reference length is only a placeholder. |
| `fit_anchored_elo.py` | Estimate one model's Elo while holding opponent Elo values fixed. |
| `remove_failed_rollouts.py` | Remove failed rollouts so `--resume` regenerates and rejudges them. |
| `summarize_prompt_blend.py` | Report prompt lengths, turn counts, and taxonomy distribution for a benchmark. |

## Tests

```bash
gym env test --resources-server arena
```
