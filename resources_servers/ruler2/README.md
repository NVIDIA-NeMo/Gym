# RULER v2 (`ruler2`) resources server

Verifier for the RULER v2 long-context benchmark suite. Ports the
verification logic from
[`nemo_skills.evaluation.evaluator.ruler.eval_ruler2`](https://github.com/NVIDIA-NeMo/Skills/blob/main/nemo_skills/evaluation/evaluator/ruler.py)
and the multichoice extractor from
[`nemo_skills.evaluation.evaluator.mcq.eval_mcq`](https://github.com/NVIDIA-NeMo/Skills/blob/main/nemo_skills/evaluation/evaluator/mcq.py),
and adds an opt-in strict exact route (`eval_type=ruler2_exact`) for harder
stress-extension tasks.

## Routing

A single server handles three evaluator types, dispatched by the per-row
`eval_type` field on the verify request (unknown or misspelled `eval_type`
values and mismatched `(task, eval_type, match_type)` combinations raise
`ValueError` instead of falling back to soft matching):

- `eval_type=ruler2`: continuous reward in `[0, 1]` from
  `max(substring_match, 1 - WER)`, aggregated across the reference list
  according to the per-row `match_type`:
  - `match_type=all` — average soft-match across all references.
  - `match_type=part` — max soft-match across references after stripping
    `Document N:` document-prefix headers.
  - `match_type=2steps` — same aggregation as `all`, but only the last
    paragraph (`preds.split("\n\n")[-1]`) is matched.
- `eval_type=multichoice`: exact-match against a single uppercase letter
  extracted from `\boxed{}` (with relaxed regex fallback). Reward is 1.0
  or 0.0.
- `eval_type=ruler2_exact` (`match_type=exact_single`): strict single-answer
  exact verifier for opt-in stress extensions (`perturbation_niah_v1`,
  `temporal_retraction_v1`, `abstention_qa_v1`, `multihop_chain_v1`).
  Requires one anchored final-answer field and rejects negation clauses,
  hedged or multiple answers, prior-line or inline competing answer-shaped
  values, and buried abstention tokens. Validated in `task_data.py` by
  `Ruler2ExactSingleTaskData`, which restricts `task` to the four extension
  sub-tasks while forbidding extension tasks on `ruler2`/`multichoice`.

All routes normalize the prediction by replacing ASCII control
characters (`[\x00-\x1f]`) with newlines and stripping. This mirrors
`eval_ruler2.default_parse`.

## Companion diagnostic metrics

Canonical-only `compute_metrics()` output keys (`pass@k`, `<task>/*`, and
`ruler2_suite_avg/*`) remain unchanged by default. In mixed runs, overall
`pass@k` spans all evaluated rows while suite aggregates enforce strict
`(task, eval_type)` isolation:

- `ruler2_ext_avg/<rest>` and `ruler2_ext_harmonic/<rest>`: arithmetic mean
  and fail-loud harmonic mean emitted only when all 4 `eval_type=ruler2_exact`
  opt-in extension tasks are present (never folded into `ruler2_suite_avg`).
- Paired extension tasks (`perturbation_niah_v1`, `abstention_qa_v1`): pooled
  binomial Wilson CIs are suppressed over correlated paired rows; instead,
  `compute_metrics()` enforces complete unique matched-pair cohort integrity
  (raising `ValueError` on missing rewards, missing `pair_id`, duplicate arms,
  or incomplete pairs) and emits arm-specific rates (`clean_accuracy`/`perturbed_accuracy`
  or `answerable_accuracy`/`unanswerable_accuracy`), `paired_delta`, and `n_pairs`
  from the same complete matched-pair cohort.
- Independent binary extension tasks (`temporal_retraction_v1`,
  `multihop_chain_v1`): `<ext_task>/wilson_ci95_low`,
  `<ext_task>/wilson_ci95_high`, and `<ext_task>/n` emit 95% Wilson score CIs
  (approximate binomial interval for independent binary trials) strictly for
  single-rollout binary `{0, 1}` rewards (never applied to canonical continuous
  `1 - WER` scores, correlated paired rows, or averaged multi-rollout rewards).
- `ruler2_suite_harmonic/<rest>`: opt-in fail-loud harmonic mean across all 12
  canonical `RULER2_SUBTASKS`, enabled by setting
  `enable_suite_diagnostics: true` on `Ruler2ResourcesServerConfig`.
- Standalone helpers in `metrics_ext.py` (re-exported from `app.py`):
  `compute_fail_loud_harmonic_mean` (validates finite `[0, 1]` cells, returns
  `0.0` if any cell is `0.0`, and `None` if any required cell is missing),
  `wilson_ci95` / `wilson_ci95_from_binary_rewards` (strict binary `{0, 1}`
  inputs), `compute_paired_arm_metrics`, and
  `compute_effective_length(scores_by_length, baseline_length, rung_grid=..., retention_threshold=0.90)`
  requiring an explicit ascending rung grid without skipping missing intermediate rungs.

## Why a separate server (not an extension of `ruler`)

The existing `ruler` server implements RULER **v1**, whose scoring is
substring-only (no WER fallback), supports only two match types
(`all`, `part`), and has no document-header stripping or per-row
multichoice route. RULER v2's verification is incompatible at every one
of those points, so v1 and v2 live as separate servers.

## Reasoning models

For reasoning models, start the model server with a reasoning parser
(e.g. `--reasoning-parser deepseek_r1`) so `<think>...</think>` blocks
are stripped before verification. The verifier itself does not strip
reasoning — if the prediction begins with a `<think>` preamble, soft
matching will still mostly work for `match_type=all`/`2steps` but
multichoice extraction may fail if the boxed answer falls inside a
truncated reasoning trace.

## Running servers

```bash
gym env start \
    --resources-server ruler2 \
    --model-type vllm_model
```

## Collecting rollouts

```bash
gym eval run --no-serve \
    --agent ruler2_simple_agent \
    --input resources_servers/ruler2/data/example.jsonl \
    --output results/ruler2_rollouts.jsonl \
    --num-repeats 1
```

For the full benchmark run see
[`benchmarks/ruler2/README.md`](../../benchmarks/ruler2/README.md).

## Licensing

- Code: Apache 2.0
- `editdistance`: MIT
