# Non-Agentic Instruction Following

The private release contains 571 historical regression cases and 686 atomic
criteria. Every case is evaluation-only and development-exposed. One case was
excluded before launch because its criterion could not be resolved reliably.
Historical grades retain their original judge model and protocol.

## Prepare and run

Obtain read access to the approved private registry through your organization's
access process. Install Gym with the `mlflow` extra and set the approved
`mlflow_tracking_uri` and `mlflow_tracking_token` in your private configuration.
Preparation verifies the release and every artifact before producing dataset
rows. The prepared rows contain case identifiers with empty inputs. The
rollout driver reads the exact messages from the verified private cache.
Use the standard server-starting `gym eval run` path to invoke that driver.
Supply owner-only cache and capture directories outside Git using
`NON_AGENTIC_IF_DATA_DIR` and `NON_AGENTIC_IF_CAPTURE_DIR`.

```bash
gym eval prepare --benchmark non_agentic_if
gym eval run --benchmark non_agentic_if \
  --limit 5 --output /path/to/owner-only-run/rollouts.jsonl
```

Use the standard vLLM model server with an endpoint that supplies its context
length, tokenizer count, token IDs and log probabilities. The model server preserves named
participants, multipart text and adjacent assistant turns. The benchmark
uses seed 17, temperature 0.7 and context-bounded
caps of 32,768, 65,536 and 131,072 tokens. The verified upstream stream, full
Responses output, and visible judge projection are stored separately. Tool
calls stay inert. This benchmark fixes the request controls, so run without
additional overrides or repeats.

Gym collects each turn through `RolloutCollectionHelper.run_examples`,
`single_agent_turn_legacy`, `simple_agent` and `vllm_model`. The
[resources server](../../resources_servers/non_agentic_if/README.md)
verifies the captured request and grades the visible answer in `verify()`.
Gym forwards aggregation to the same server. The benchmark driver records the
selected inventory, schedules the next cap only for a verified incomplete
delivery, and resumes pending judgments without regenerating policy answers.
A failing grade never advances the cap.

For new EFB scores, select `NON_AGENTIC_IF_JUDGE_PROFILE=inference_hub_v1` and
supply `NON_AGENTIC_IF_JUDGE_API_KEY` through your runtime secret configuration.
The profile uses `openai/openai/gpt-6.2-sol` with medium reasoning and strict JSON
over NVIDIA Inference Hub. The default standalone profile, `direct_codex_v1`,
requires an authenticated Codex CLI. Start a fresh run directory when switching
profiles. Each run records the active judge profile alongside the release.

The judge receives the frozen criteria and applicable delivery-specific rubric.
Every criterion must pass for a scored pass. A valid
violation fails the item. Unresolved assessments and technical problems are
reported as unscored. The complete accuracy metric requires valid grades for
all 571 cases. Scores from bounded smoke runs carry the selected and scored
denominators.

## Real rollout results

A deployed GLM-5.3 smoke run selected 5 of 571 cases with seed 17,
temperature 0.7 and eager execution. The judge used GPT-6.2 Sol through
Inference Hub (`inference_hub_v1`). These generations predate the migration
to the shipped single-turn environment.

| Stage | Generated | Pass | Fail | Unscored | Missing |
|---|---:|---:|---:|---:|---:|
| Initial run (`c94c5468`) | 5 | 0 | 4 | 1 | 0 |
| After recovery (`10c50ca2`) | 5 | 0 | 5 | 0 | 0 |

The first run rejected one multipart text observation before grading. Recovery
reused all five answers and four valid grades and made one additional judge
call. One of six criteria passed and five failed. All five rollouts passed
Gym's health checks. Accuracy among scored cases was 0/5. The other 566 cases
were outside this run, so complete accuracy is undefined.

An offline replay through the resources verifier reproduced all five case
grades and all six criterion decisions. It checked the original generation
binding and the separate recovery binding, preserved reasoning, token IDs and
log probabilities, and made zero model calls. This replay checks verification
against saved answers. It does not measure fresh generation on the new path.

The archived GLM-5.3 run on this cohort has 256 passes, 315 failures and zero
unscored cases out of 571, for a mean binary reward of 0.4483. It used seed 17
and temperature 0.7. These grades describe the historical evaluation. They use a
separate scoring protocol from the smoke run.

Keep rollout artifacts and judge receipts private. A new provider, judge model,
or scoring protocol needs a separate run. Resume can reuse a verified response
or retry a connection that failed before dispatch. Reconcile ambiguous policy
dispatches in the private run directory before resuming.

See the [review audit](validation.md) for the Agentic IF reviewer findings
and how they were checked against this benchmark.

## Recovery

Use the same private output path and add `--resume` after a transient outage.
A judge server error can leave an answer waiting for grading while unrelated
tasks finish. The command reports the interruption after publishing settled
rows. Compare these rows against the materialized inventory before interpreting
coverage. The selected count comes from the inventory. Missing counts selected
tasks with no published result, including answers awaiting judgment. Unscored
counts published results without a grade. Unattempted counts the rest of the
frozen cohort outside this selection. A policy disconnect with
uncertain delivery, an interrupted judge dispatch or a changed receipt requires
reconciliation before continuing. Preserve the original run directory.

Keep observability enabled for deployed runs. Each output cap has a separate
attempt ID. Gym attaches the selected policy call to the rollout. The frozen
history stays in assistant content even when it contains reasoning delimiters.
Keep the run root, dataset and upstream stream cache owner-only. Under Slurm,
the driver also restricts its staged artifacts and model calls to the owner
because the container may see only the benchmark directory.
