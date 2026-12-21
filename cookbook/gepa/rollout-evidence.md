# Rollout evidence

## Terra policy / Sol reflection — December 21, 2026

The current recipe ran with policy `gpt-6.1-terra` and reflection `gpt-6.1-sol`,
both through Gym model servers at `https://api.openai.com/v1`, using the same
`openai_api_key` configuration reference. No temperature, reasoning, or output-token
limit override was supplied; model-server defaults applied. This differs from the
128-token, temperature-zero GPT-4.1 mini runs below. The source revision was
`0c6009497a40ad4c69599c15ace939441e7a6908` with the existing working-tree recipe
and benchmark changes; the run saved that diff before the model documentation update.

Search used all 48 train and 48 validation examples, with GEPA 0.1.4's one-proposal
budget and evaluation cache enabled. One real Sol reflection call proposed explicit
DD/MM/YY and DD/MM/YYYY parsing, preserving ISO dates and expanding two-digit years
as 2000 + YY. GEPA selected this proposal. Test examples were absent from search.

| Population | Baseline | Selected prompt |
| --- | ---: | ---: |
| GEPA-reported validation | 12/48 (25%) | 48/48 (100%) |
| Held-out test, one repeat | 12/48 (25%) | 48/48 (100%) |
| Held-out ambiguous slash dates | 0/36 | 36/36 |
| Held-out ISO/ordinal controls | 12/12 | 12/12 |

The held-out gain was **36 successes / 75 percentage points**. Both collections
have 48 expected, measured and scored outcomes, complete and reconciled coverage,
verified task identities, and zero failed, masked, unscored, omitted or missing
outcomes. Both quality reports record **48 healthy, zero unhealthy and zero
unobserved rollout verdicts**. Each records 48 observed HTTP attempts, zero transport
failures and zero retry wait. All saved held-out responses identify `gpt-6.1-terra`.
An independent audit recomputed rewards from assistant text and checked completed
verifier invocations with matching grading records for all 96 held-out outcomes
and all 99 recorded search outcomes. Search had no failed or masked outcomes.

Search-validation caveat: GEPA's engine cache keys evaluations by candidate and
loader-local example ID. Its train and validation loaders share integer IDs. The
search recorded 48 baseline validation calls, three baseline train calls, three
candidate train calls and only 45 candidate validation calls: candidate train
positions 1, 28 and 43 supplied cached scores at those validation positions.
Thus the search's reported candidate validation score alone does not establish
48 independently evaluated validation answers. The three omitted validation tasks
were subsequently checked separately with the frozen selected prompt; their raw
outcomes are saved in `validation-checks.jsonl`. The held-out collections above
use fresh collection calls and are independent of GEPA's evaluation cache.

This is one search and one held-out repeat on a synthetic task, with no confidence
interval or generalization claim. Search uses TaskRunner and has no collection
quality-summary file. The separate reflection input/output is saved; no independent
reflection HTTP-retry accounting is claimed. No failure-budget threshold was set.

### Reproduce and inspect

Local ignored artifacts are under
`results/gepa-house-style-dates/terra-sol-20261221/`. They include `run.py`,
`metadata.json`, `source-diff.patch`, `search.log`, `search-outcomes.jsonl`,
`reflection.jsonl`, `search/`, `baseline-input.jsonl`, `baseline/`, `candidate/`,
`model-calls/`, `audit.py`, `audit-summary.json` and `artifact-sha256.json`.
The selected prompt is `search/best_prompt.yaml`; the bundled historical
`cookbook/gepa/best_prompt.yaml` was not replaced.

Start the deployment using the recipe's current command, with observation enabled:

```sh
gym env start --config cookbook/gepa/config.yaml \
  --model-type openai_model --model gpt-6.1-terra --model-url https://api.openai.com/v1 \
  --model-api-key '${openai_api_key}' \
  +skip_venv_if_present=true +server_shutdown_timeout_seconds=30 \
  ++observability_enabled=true \
  ++model_call_capture_dir="$PWD/results/gepa-house-style-dates/terra-sol-20261221/model-calls"
```

The recorded run also passed
`++reflection_model.responses_api_models.openai_model.openai_model=gpt-6.1-sol`
because the model was selected before this config update. Its `run.py` first made
one real policy smoke call, then invoked the recipe with auditing subclasses that
saved real TaskRunner and reflection results without substituting answers or scores.
It used `output_dir=results/gepa-house-style-dates/terra-sol-20261221/search` and
materialized all test inputs with the baseline and exported prompt. Each held-out
collection used the same config and model flags, plus:

```sh
gym eval run --no-serve --config cookbook/gepa/config.yaml \
  --model-type openai_model --model gpt-6.1-terra --model-url https://api.openai.com/v1 \
  --model-api-key '${openai_api_key}' --agent house_style_dates_simple_agent \
  --input <materialized-input.jsonl> --output <collection-dir>/rollouts.jsonl \
  --num-repeats 1 --concurrency 8 +require_complete=true ++observability_enabled=true \
  ++model_call_capture_dir="$PWD/results/gepa-house-style-dates/terra-sol-20261221/model-calls"
```

The baseline input was `baseline-input.jsonl`; the selected-prompt input was
`candidate/input.jsonl`. Original raw artifacts remain local; these links and
hashes do not make them downloadable.

| Artifact | SHA-256 |
| --- | --- |
| Baseline held-out rollouts | `ec86bda5ea1f3f8700c004fa6fbc32bf9d2d236ae901871c9dd0f11e23c45243` |
| Selected-prompt held-out rollouts | `ba946c382ccc26f55facd2cab8cd4b13be3d8af93f560609db4be73c0068502e` |
| Selected prompt | `72b9c7d5555cb30ee456060c1c39f81579ab189e6662bba98c7ca400bcb07d19` |
| Audit summary | `228272017c77afd06d7d5f4530584132d12da8116ad2d18de8e94c00aacd1fd7` |

CPU regression checks after updating the recipe models:
`.venv/bin/python -m pytest benchmarks/house_style_dates/tests cookbook/gepa/test_recipe.py -q -o addopts='' -o log_cli=false`
— **32 passed**, four GEPA warnings about falling back from cloudpickle to pickle.

## Updated recipe live smoke — December 21, 2026

The updated recipe completed a real OpenAI-backed smoke on working tree revision
`0c6009497a40ad4c69599c15ace939441e7a6908` (dirty). Policy: `gpt-4.1-mini`
(`gpt-4.1-mini-2025-04-14` in saved responses), temperature 0, maximum output tokens
128. Reflection: `gpt-4.1`, through the recipe's `ModelServerClient`, with the
server's default sampling. Both used `https://api.openai.com/v1`.

This run used the current `single_agent_turn` environment server, `simple_agent`
agent server, and `string_match` resources server. Startup exposed a missing required
`cleanup_timeout_seconds` in the benchmark config; it was set to the exemplar's
180 seconds before the successful run. A stale environment-server virtual environment
also required refreshing core Gym dependencies (including aiohttp 3.14.5 and the
OpenAI client). No verifier, prompt, or scoring changes were made for the smoke.

### Scope and observed results

The smoke selected the first six train and first six validation rows from
`plan_benchmark("house_style_dates/search")`. The recipe ran unchanged except for
an in-process planner wrapper selecting those rows and auditing subclasses that
saved real TaskRunner outcomes and the real reflector's input/output. Neither
subclass substituted model responses or rewards. GEPA retained its one-proposal
budget and sequential evaluation. Test rows were absent from search.

| Stage | Outcomes | Correct / graded | Failed / masked / unscored |
| --- | ---: | ---: | --- |
| Baseline validation | 6 | 3/6 | 0 / 0 / 0 |
| Baseline train minibatch | 3 | 1/3 | 0 / 0 / 0 |
| Proposed prompt, same train minibatch | 3 | 1/3 | 0 / 0 / 0 |
| Held-out baseline | 5 | 1/5 | 0 / 0 / 0 |
| Held-out selected prompt | 5 | 1/5 | 0 / 0 / 0 |

One live reflection call completed. Its proposal prescribed month-first dates;
GEPA rejected it because its train minibatch score did not improve. The exported
prompt is semantically identical to the baseline. There was no proposal validation
pass, as rejection happened before it. GEPA's saved validation score is 0.5.
This smoke establishes execution of reflection, candidate placement, scoring and
selection, with **no observed prompt improvement**.

Held-out collections used test IDs `test-37-0000` through `test-37-0004`, one repeat
and concurrency 1. Both aggregates report `mean/reward: 0.2` for
`house_style_dates_simple_agent` / `house_style_dates_environment_server`.
Both coverage files report 5 expected/measured/scored, complete and reconciled,
identity verified, no missing or omitted outcomes, and exactly five attempts.
Both quality reports have **5 healthy, 0 unhealthy, 0 unobserved rollout verdicts**;
each records five HTTP attempts, no transport failures, and no retry wait.
Model-call capture was enabled at server startup and collection.

An independent audit read all 22 saved policy outputs, recomputed exact-match
rewards from assistant text, and checked completed responses and completed verifier
invocations with matching scores. Held-out identities are unique, all at attempt 0.
For example, test-37-0001 expected `2025-08-03` but returned `2025-03-08` (reward 0);
test-37-0002 returned the expected `2026-05-14` (reward 1), for both prompts.
The zeros are graded wrong answers, not infrastructure failures. Search outcomes
were audited directly; TaskRunner does not emit collection quality-summary files.
Reflection input/output was saved separately; no rollout-correlated reflection
capture or independent reflection HTTP-retry accounting is claimed. Per-task
consistency checks lack repeated observations, and no failure-budget threshold was
configured. These small smoke results are not a benchmark baseline or a refresh of
the historical improvement claim below.

### Commands and saved artifacts

Local ignored artifacts live at `results/gepa-house-style-dates/live-smoke-20261221/`:
`commands.sh`, `run_smoke.py`, `audit.py`, `metadata.json`, `deployment-settings.json`,
`source-diff.patch`, `source-sha256.json`, `search-inputs.jsonl`,
`search-outcomes.jsonl`, `reflection.jsonl`, `search/`, `model-calls/`,
`baseline/`, `candidate/`, and `audit-summary.json`. The collection folders include
raw outputs, materialized inputs, coverage, resolved config, aggregate metrics and
quality reports. Artifacts remain local; hashes do not make them downloadable.

The server command was:

```sh
.venv/bin/gym env start --config cookbook/gepa/config.yaml \
  --model-type openai_model --model gpt-4.1-mini --model-url https://api.openai.com/v1 \
  --model-api-key '${openai_api_key}' \
  +policy_model.responses_api_models.openai_model.request_overrides.temperature=0 \
  +policy_model.responses_api_models.openai_model.request_overrides.max_output_tokens=128 \
  +skip_venv_if_present=true +server_shutdown_timeout_seconds=30 \
  ++observability_enabled=true \
  ++model_call_capture_dir=/Users/hwolff/dev/Gym/results/gepa-house-style-dates/live-smoke-20261221/model-calls
```

With those servers ready, `PYTHONPATH=. .venv/bin/python
results/gepa-house-style-dates/live-smoke-20261221/run_smoke.py` ran search and
materialized the first five test rows with baseline and exported prompt configs.
Each collection used:

```sh
for name in baseline candidate; do
  .venv/bin/gym eval run --no-serve --config cookbook/gepa/config.yaml \
    --model-type openai_model --model gpt-4.1-mini --model-url https://api.openai.com/v1 \
    --model-api-key '${openai_api_key}' --agent house_style_dates_simple_agent \
    --input "results/gepa-house-style-dates/live-smoke-20261221/$name/input.jsonl" \
    --output "results/gepa-house-style-dates/live-smoke-20261221/$name/rollouts.jsonl" \
    --num-repeats 1 --concurrency 1 +require_complete=true ++observability_enabled=true \
    ++model_call_capture_dir=/Users/hwolff/dev/Gym/results/gepa-house-style-dates/live-smoke-20261221/model-calls
done
```

An initial collection invocation with `--config` but without policy model flags
failed config validation before collection; the commands above include the fix.
The audit was `PYTHONPATH=. .venv/bin/python
results/gepa-house-style-dates/live-smoke-20261221/audit.py`.
CPU regression checks after the config fix:
`.venv/bin/python -m pytest benchmarks/house_style_dates/tests cookbook/gepa/test_recipe.py
-q -o addopts='' -o log_cli=false` — **32 passed**, four GEPA cloudpickle warnings.

| Artifact | SHA-256 |
| --- | --- |
| Search outcomes | `e608c4732b8c7e58f40ddff081f2ab454ebf5ed0c894ff68906a73cd0101ced5` |
| Reflection input/output | `8d8da2cf7bd07b47457e393ab4c9938b2a985c5f85fdab080a0b297019d76d2d` |
| Baseline held-out rollouts | `681086824b77241cd5c09945edd2e90d4e9a3403a6c647474dbf81d43a959c77` |
| Selected-prompt held-out rollouts | `744ecc64061c3aba6b2a9cde0b13a4cd74ce915df432f7340ef737cbbdf31ad7` |
| Audit summary | `ac0a0e0e902c3d966d76feb4111e34d2dac7b65c6e5dcb8a264aae156dd981e7` |

## Historical held-out comparison

This record supports the **95/96 reference versus 29/96 baseline** claim in the
[recipe](README.md) and [PR #7374 review](https://github.com/NVIDIA-NeMo/Gym/pull/7374#discussion_r4865461209).
It documents the saved comparison from December 5, 2026 (December 6 UTC), not a
run of the subsequently updated recipe. No evaluation was rerun to prepare this record.

## Measured setup and provenance

The fixed test split contained 48 tasks, evaluated twice per prompt, using OpenAI
`gpt-4.1-mini`, temperature 0, maximum output tokens 128, and concurrency 8.
The deployment used the simple agent, `single_agent_turn_legacy` environment server,
and `string_match` resources server. The reference prompt was frozen before this
held-out comparison; this comparison performed no reflection or prompt search.
The saved collection provenance records Gym `0.7.0rc0` and working tree revision
`cba78f0d560300bdb68e61f6a78c30c46f64913e-dirty`. A dirty revision is not a fully
reconstructible source snapshot. These measurements do not validate the later
`ModelServerClient` integration or the updated benchmark/task wiring.

The evidence directory is local and ignored by Git:
`results/gepa-house-style-dates/heldout-baseline-vs-gepa/`.
Its `control/commands.json` records the sanitized commands below, with only the
machine-specific executable path shortened to `gym`. Historical input/config paths
are preserved: the data and baseline prompt have since moved into
`benchmarks/house_style_dates/`. Use the current README for a fresh collection.
The historical optimized input was the saved selection below; its bytes match the
bundled `cookbook/gepa/best_prompt.yaml`.

```sh
gym env start --config cookbook/gepa/config.yaml --model-type openai_model --model gpt-4.1-mini --model-url https://api.openai.com/v1 --model-api-key '${openai_api_key}' +policy_model.responses_api_models.openai_model.request_overrides.temperature=0 +policy_model.responses_api_models.openai_model.request_overrides.max_output_tokens=128 +skip_venv_if_present=true +server_shutdown_timeout_seconds=30

gym eval run --no-serve --input cookbook/gepa/data/test.jsonl --output results/gepa-house-style-dates/heldout-baseline-vs-gepa/baseline/rollouts.jsonl --agent house_style_dates_simple_agent --prompt-config cookbook/gepa/prompt.yaml --num-repeats 2 --concurrency 8 --temperature 0 --max-output-tokens 128 ++head_server.host=127.0.0.1 ++head_server.port=11000

gym eval run --no-serve --input cookbook/gepa/data/test.jsonl --output results/gepa-house-style-dates/heldout-baseline-vs-gepa/optimized/rollouts.jsonl --agent house_style_dates_simple_agent --prompt-config results/gepa-house-style-dates/live-gepa-sol-reflection-one-proposal/best_prompt.yaml --num-repeats 2 --concurrency 8 --temperature 0 --max-output-tokens 128 ++head_server.host=127.0.0.1 ++head_server.port=11000

gym eval compare --baseline results/gepa-house-style-dates/heldout-baseline-vs-gepa/baseline/rollouts.jsonl --candidates results/gepa-house-style-dates/heldout-baseline-vs-gepa/optimized/rollouts.jsonl --agent house_style_dates_simple_agent --output-dir results/gepa-house-style-dates/heldout-baseline-vs-gepa/comparison
```

The API key argument is a Gym configuration reference, not a credential value.
These are model-calling collection commands recorded as evidence, not commands
executed during this documentation update. The historical config started only the
components needed for collection; the current config also starts a reflection model server.

## Saved comparison output

The following is the saved `comparison/command.log`, including its numerical warning.
It has not been regenerated; trailing whitespace was trimmed. Full Markdown and JSON reports remain in
`comparison/compare_report.md` and `comparison/compare_report.json` under the evidence directory.

```text
/Users/hwolff/dev/Gym/.venv/lib/python3.13/site-packages/scipy/stats/_axis_nan_policy.py:601: RuntimeWarning: Precision loss occurred in moment calculation due to catastrophic cancellation. This occurs when the data are nearly identical. Results may be unreliable.
  res = hypotest_fun_out(*samples, **kwds)
                                            Key metrics — house_style_dates_simple_agent
┏━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┓
┃ Metric             ┃   Δ (cand − base) ┃ 95% CI for Δ (cand − base) ┃ Baseline ┃ Baseline 95% CI  ┃ Candidate ┃ Candidate 95% CI ┃
┡━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━┩
│ mean/reward        │ +0.6875 (+227.6%) │ [+0.6241, +0.7509]         │   0.3021 │ [0.1697, 0.4344] │    0.9896 │ [0.8572, 1.1219] │
│ mean/input_tokens  │  +51.00 (+103.6%) │ [+51.00, +51.00]           │    49.25 │ [49.25, 49.25]   │    100.25 │ [100.25, 100.25] │
│ mean/output_tokens │   +0.0000 (+0.0%) │ [+0.0000, +0.0000]         │   7.0000 │ [7.0000, 7.0000] │    7.0000 │ [7.0000, 7.0000] │
│ mean/total_tokens  │   +51.00 (+90.7%) │ [+51.00, +51.00]           │    56.25 │ [56.25, 56.25]   │    107.25 │ [107.25, 107.25] │
└────────────────────┴───────────────────┴────────────────────────────┴──────────┴──────────────────┴───────────┴──────────────────┘
Baseline:  /Users/hwolff/dev/Gym/results/gepa-house-style-dates/heldout-baseline-vs-gepa/baseline/rollouts_aggregate_metrics.json
Candidate: /Users/hwolff/dev/Gym/results/gepa-house-style-dates/heldout-baseline-vs-gepa/optimized/rollouts_aggregate_metrics.json
Agents compared: house_style_dates_simple_agent
Sample flips: 32 fail→pass, 0 pass→fail over 48 common tasks
Wrote: /Users/hwolff/dev/Gym/results/gepa-house-style-dates/heldout-baseline-vs-gepa/comparison/compare_report.md
Wrote: /Users/hwolff/dev/Gym/results/gepa-house-style-dates/heldout-baseline-vs-gepa/comparison/compare_report.json
```

| Prompt | Repeat 0 | Repeat 1 | Total successes | Failed / masked / unscored / missing |
| --- | ---: | ---: | ---: | --- |
| Baseline | 14/48 | 15/48 | 29/96 (30.21%) | 0 / 0 / 0 / 0 |
| Frozen reference | 48/48 | 47/48 | 95/96 (98.96%) | 0 / 0 / 0 / 0 |

The observed gain is 66 successes, or 68.75 percentage points. The comparison
joins 48 common task indices; its task-level strict-majority summary has 32
fail-to-pass, zero pass-to-fail, 14 unchanged and two tied tasks. This differs from
counting the 192 individual rollout outcomes. The reported Welch interval uses
only two repeat means per side on the same fixed task set; it does not establish
generalization to other tasks. The candidate interval above 1 is an unbounded
mathematical interval, not a calibrated probability bound.

## Failure, mask, and identity audit

Both saved coverage files report 96 expected, measured and scored outcomes,
complete and reconciled with identity verified. Both failure sidecars are empty.
An independent read of all 192 saved outputs confirmed unique task/rollout keys,
48 task indices per side, attempt index 0, completed responses, no masks or failure
kinds, and exact-match rewards recomputed from actual assistant output text.
Baseline zeros (67) and the reference zero (1) are graded wrong answers.
The reference error is task `test-37-0016`, repeat 1: expected `2027-12-10`,
actual `2010-12-27`. The other reference repeat passed.

The original `control/input_provenance_audit.json` records matching task IDs,
order and metadata, and confirms that only the system text differs between the
saved inputs. All 192 responses identify `gpt-4.1-mini-2025-04-14`.
The `--no-serve` collection provenance nevertheless retains an unrelated top-level
Nemotron model default and `HTTPError` for served-model discovery. The saved
`control/component_policy_preflight.json` records the actual running model server's
OpenAI model, endpoint and sampling settings. Preserve this discrepancy when
sharing the evidence; the top-level provenance alone does not establish model identity.

Model-call capture was disabled. Each quality summary has **96 unobserved health
verdicts**, with no captures. Coverage and stored-output grading were checked;
detailed model-call and trajectory conformance were not observed. Provider HTTP
retries were not independently counted. No complete trajectory-health claim is made.

SHA-256 identities (raw file bytes):

| Artifact | SHA-256 |
| --- | --- |
| Historical test JSONL | `5c7a5e53c6354f8a56019cab9e45ff7f9540e44e08bb583e2edcef49258d91ea` |
| Historical baseline YAML | `531b6110cc022fcd1b239c4fe105c8152239138a709efd5ba13e19e475529c13` |
| Frozen reference YAML (also bundled) | `6b3d78455139e116b24fc3dd4042e8ca770a6f6a6e83f2b1ee79a33bea31f9ae` |
| Baseline rollouts JSONL | `d6b07714cf271c70197ca192b63d604a29e7ecb54e81d50e385f09ab365b8be7` |
| Reference rollouts JSONL | `3dc66c4ed466f435893760f6561caee60687904f631b6e3b4b3bc438b5b261b6` |

The historical input hashes come from `control/protected_hashes.json`; rollout
hashes and bundled reference identity were checked against the saved bytes during
this documentation update. The baseline YAML now includes an SPDX header, so its
raw-file hash differs. The original artifacts remain local; these hashes identify
them but do not make them downloadable. Share the sanitized evidence directory as
a review attachment before treating raw-output availability as resolved.

## PR Rollouts replacement

Replace the PR's `n/a` with the following when integrating this workstream:

> Historical held-out evaluation: frozen reference 95/96 versus baseline 29/96
> with GPT-4.1 mini, 48 tasks and two repeats per prompt; gain +68.75 percentage
> points. Each side has zero failed, masked, unscored or missing outcomes.
> Commands, saved `gym eval compare` output, artifact identities and limitations
> are documented in `cookbook/gepa/rollout-evidence.md`. Model-call capture was
> disabled (96 unobserved health verdicts per side), and the saved collection
> provenance has a model-discovery discrepancy documented there. These results
> predate the updated recipe and do not validate its reflection/client integration.
> Raw artifacts are local under
> `results/gepa-house-style-dates/heldout-baseline-vs-gepa/`; a shared evidence
> attachment is still needed for independent raw-output review.
