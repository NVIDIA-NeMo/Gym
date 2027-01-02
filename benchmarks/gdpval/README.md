# GDPVal benchmark

[GDPVal](https://huggingface.co/datasets/openai/gdpval) — 220 professional
knowledge-work tasks scored by an LLM judge against per-task rubrics. This
benchmark wires the Stirrup-based agent (`responses_api_agents/stirrup_agent`)
to the GDPVal resources server (`resources_servers/gdpval`).

## How it works

```
┌──────────────────────┐  1. seed session        ┌─────────────────────────────┐
│  Environment server  │  4. /verify             │   GDPVal resources server   │
│                      │ ──────────────────────► │ reference files, task tools,│
└──────────┬───────────┘                         │ judging                     │
           │ 2. seed agent session               └──────┬───────────────▲──────┘
           │    (sandbox + tool access)                 │ owns          │ task tools
           ▼                                            ▼               │
┌──────────────────────┐  3. installs Stirrup,   ┌──────────────────────┴──────┐
│    Stirrup agent     │     runs the episode    │        Task sandbox         │
│                      │ ──────────────────────► │ /root, Stirrup loop,        │
└──────────────────────┘                         │ code_exec                   │
                                                 └──────────────┬──────────────┘
                                                                │ model calls
                                                                ▼
                                                 ┌─────────────────────────────┐
                                                 │        Model server         │
                                                 └─────────────────────────────┘
```

1. The environment server seeds a resources session: the resources server downloads the task's reference files,
   starts a sandbox from the image built from `resources_servers/gdpval/containers/Dockerfile` and uploads the files under `/root`.
2. The environment server seeds the Stirrup agent with access to that sandbox and to the resources server's task tools.
3. The agent installs Stirrup in the sandbox and runs the episode there. Shell commands (`code_exec`) run in the
   sandbox; the task tools (`finish`, `abandon_task_finish`, `web_search`, `fetch_web_page`) are calls to the
   resources server, and `finish` checks the submitted files exist.
4. `/verify` copies the submitted files to `task_<id>/repeat_<n>/` under `persist_deliverables_dir`, stops the sandbox
   and judges the files, against the rubric or a reference model's deliverables.

Each output line holds `responses_create_params`, the agent's `response`, the `reward` and the `judge_response`.

## Prepare data

Downloads `openai/gdpval` from HuggingFace and writes
`data/gdpval_benchmark.jsonl`:

```bash
gym eval prepare --benchmark gdpval
```

## Run rubric mode (default)

Each deliverable is scored 0–1 against the task rubric.

```bash
gym eval run \
    --model-type vllm_model \
    --benchmark gdpval \
    --output results/gdpval_rubric.jsonl \
    --split benchmark \
    --model-url <vllm_base_url> \
    --model-api-key <vllm_api_key> \
    --model <served_model_name>
```

Required environment variables for the judge:

- `JUDGE_API_KEY` — API key for the judge inference endpoint
- `JUDGE_BASE_URL` — OpenAI-compatible judge endpoint
- `JUDGE_MODEL_NAME` — the single-judge fallback model (used only when the
  [multi-judge panel](#multi-judge-panel) is disabled); defaults to
  `gcp/google/gemini-3.1-pro-preview`
- `HF_TOKEN` — for downloading reference files (avoids HF anonymous rate limits)

The task sandbox runs on OpenSandbox:

- `OPENSANDBOX_DOMAIN` and `OPENSANDBOX_API_KEY` — the OpenSandbox endpoint and key
- `GDPVAL_SANDBOX_IMAGE` — the sandbox image (see `resources_servers/gdpval/README.md`)
- `TAVILY_API_KEY` — for the `web_search` and `fetch_web_page` tools
- For `--output results/model-a.jsonl`, deliverables default to `results/gdpval/model-a.jsonl/deliverables_cache/`.
  Set `PERSIST_DELIVERABLES_DIR` to an absolute path to override this or reuse a previous cache.
  Give each run its own output directory. Standalone servers without an output path require an explicit directory.

The agent runs inside the sandbox and calls the model and resources servers from there, so pass
`++use_absolute_ip=true` when the servers' default addresses are not reachable from the sandbox. With a model sidecar
(see `resources_servers/gdpval/README.md`) it calls only the resources server.

By default deliverables are graded by a **panel** of judges (GPT-5.5, Gemini 3.1
Pro Preview, Claude Opus 4.8), one sampled per call. See
[Multi-judge panel](#multi-judge-panel) for how it works, the per-member
environment variables, and how to configure or disable it.

## Run comparison mode (pairwise ELO vs. a reference model)

Each deliverable is judged against a reference model's deliverable for the
same `task_id`; aggregate metrics include ELO relative to a configurable
anchor (default 1000).

```bash
gym eval run \
    --model-type vllm_model \
    --benchmark gdpval \
    --output results/gdpval_compare.jsonl \
    --split benchmark \
    ++gdpval_resources_server.resources_servers.gdpval.reward_mode=comparison \
    ++gdpval_resources_server.resources_servers.gdpval.reference_deliverables_dir=/path/to/reference/output
```

The reference directory must be laid out as
`<reference_deliverables_dir>/task_<task_id>/` with `finish_params.json` and
the deliverable files (the same layout the Stirrup agent persists).

A reference directory can also be an `s3://bucket/prefix` URI with that layout. `/verify` then downloads only the
task it judges, skipping `history.json` and `history.pkl`, into `reference_cache_dir` (default: a directory under
the temp dir), using the server's AWS credentials. It does not download a cached task again, so after adding files to
a task in the bucket, delete that task from the cache.

## Run multi-stage adaptive ELO (Best Practice - AA v2 Benchmark Method)

Multi-stage ELO estimates the eval model's rating in a sequence of *stages*
instead of judging every task against every reference. Each stage samples `T`
tasks (`T` is configurable per stage and **defaults to the full task set** — all
220 GDPVal tasks) and assigns **each task a single reference model** from the
stage's adaptively-chosen set. The default is an independent uniform draw;
partial-completion stages use a seeded balanced assignment so every selected
reference gets nearly the same number of planned tasks. It then fits an anchored
Bradley-Terry MLE ELO — pooling each reference's win/loss/tie counts over the
tasks assigned to it — and uses that estimate to pick the references for the
next stage (typically narrowing to fewer references closest to the estimate, and growing `T`, so each
reference gets a larger share of tasks as the estimate sharpens). Within each
judged comparison a panel judge is still sampled per trial with equal
probability. It runs through the **same** `gym eval run` pipeline and emits the
**same** artifacts as a normal run, so MLflow/nemo-evaluator picks it up
unchanged.

### Prerequisite

Comparison mode with two or more **`reference_models`**, each with an `elo`
anchor (the ratings the MLE is fit against). For example, in a config overlay:

```yaml
gdpval_resources_server:
  resources_servers:
    gdpval:
      reward_mode: comparison
      reference_models:
        deepseek_v4_pro:    {deliverables_dir: /gdpval/refs/deepseek_v4_pro,    elo: 1299}
        glm51_fp8:          {deliverables_dir: /gdpval/refs/glm51_fp8,          elo: 1250}
        kimi_k26:           {deliverables_dir: /gdpval/refs/kimi_k26,           elo: 1191}
        nemotron3_ultra:    {deliverables_dir: /gdpval/refs/nemotron3_ultra,    elo: 1160}
        qwen36_35b:         {deliverables_dir: /gdpval/refs/qwen36_35b,         elo: 1045}
        qwen35_397b:        {deliverables_dir: /gdpval/refs/qwen35_397b,        elo: 960}
        gptoss_120b:        {deliverables_dir: /gdpval/refs/gptoss_120b,        elo: 775}
        gemma4_26b:         {deliverables_dir: /gdpval/refs/gemma4_26b,         elo: 752}
        qwen3_30b_thinking: {deliverables_dir: /gdpval/refs/qwen3_30b_thinking, elo: 267}
```

(or the equivalent `++gdpval_resources_server.resources_servers.gdpval.reference_models.<id>.{deliverables_dir,elo}=...`
CLI overrides — see `config.yaml`).

### Enable it

Add two overrides to your comparison-mode run:

```bash
gym eval run \
    --model-type vllm_model \
    --benchmark gdpval \
    --output results/gdpval_multistage.jsonl \
    --split benchmark \
    ++gdpval_resources_server.resources_servers.gdpval.reward_mode=comparison \
    ++multistage.enabled=true \
    ++multistage.stages='[{num_tasks: 45}, {num_tasks: 220, num_models: 4}]'
```

The example above runs two stages:

- **Stage 1** — `num_tasks: 45`, no `num_models` ⇒ sample **45** tasks and
  include **all 9** references; each task is judged against **one** randomly-assigned reference for a rough ELO.
- **Stage 2** — `num_tasks: 220` and `num_models: 4` ⇒ the **full 220-task set** against only the **4 references closest** to the stage-1 ELO; each task is judged against one of those four, concentrating the larger task budget on the nearest anchors for a tight final estimate.

For example, if Stage 1 places the eval model near **1170**,
Stage 2 zooms in on the four nearest anchors — `nemotron3_ultra` (1160), `kimi_k26` (1191),
`glm51_fp8` (1250), and `qwen36_35b` (1045) — spending
the full task budget on those instead of distant references like
`gptoss_120b` (775) or `qwen3_30b_thinking` (267).

`num_tasks` is optional per stage; omit it to judge the full task distribution
(the default). Every task is still compared against a single sampled reference.

### Stage completion

Without a `partial_completion` policy (next section), a non-final stage
completes only when every planned row has a usable judged battle (at least one
win, loss or tie against its assigned reference) and the stage's ELO fit is
finite. Until then the next stage is not planned:

- If a row is still retryable or was never dispatched, the run writes its
  rollouts and aggregate metrics (degraded, with no `comparison/eval_elo`), logs
  that it stopped, and exits 0. Continue with `--resume`, or set
  `++multistage.retry_inprocess=true` to retry rows the environment server
  reports as retryable in the same process, up to `NEMO_GYM_MAX_ROLLOUT_ATTEMPTS`
  (default 3) attempts per row.
- If no row is left to retry (the rest are terminal or out of attempts), the run
  writes its rollouts and then fails, without aggregate metrics. That needs a
  `partial_completion` policy or a data fix first; a resume alone does not help.

An agent timeout (`agent_timeout`) that kept the agent's answer is the model's
result: it is never run again, in process or on `--resume`, and it holds no
battle. In a stage without `partial_completion`, one such row therefore leaves
the stage short of evidence with nothing to retry, and the run fails as above.

Single-stage runs and the final stage are not held open this way: the run
reports whatever final-stage rows succeeded and withholds the headline
`comparison/eval_elo` if any are missing (see [Aggregate metrics](#aggregate-metrics)).

### Accepting partial calibration after timeouts

Calibration stages retry incomplete work by default. To advance after a bounded
number of persisted task timeouts, opt in on that non-final stage and set both
overall and per-reference evidence floors:

```bash
++multistage.stages='[{num_tasks: 45, partial_completion: {min_success_fraction: 0.9, min_per_reference_success_fraction: 0.5, min_successful_rows_per_reference: 1}}, {num_tasks: 220, num_models: 4}]'
```

This example requires at least 90% of all planned calibration rows, at least 50%
of each selected reference's assigned rows, and at least one judged row for every
selected reference. The ELO fit must be finite and include every selected
reference. A row that could still be retried is waived only when its latest
persisted failure is an agent timeout (`agent_timeout`) or an environment-server
failure outside the agent stage, such as a dependency outage. A crash in the
agent stage is never retried in process, and is waived only with
`tolerate_unresolved: true`, which waives any persisted failure class, including
agent-server outages (`agent_request_failed`), so set the coverage floors tight.
A missing reference deliverable (`reference_missing`) is terminal: the row is an
omission from the first launch, with or without `tolerate_unresolved`, and its
`failure_reason` names the reference. Until a policy accepts the stage without the row,
add the deliverable and `--resume` judges the saved answer again, if the row has
attempts left (`NEMO_GYM_MAX_ROLLOUT_ATTEMPTS`).
`transport_assignment_repair` with `reference_availability_only: true` avoids the failure
when a stage is planned. Set it from the first launch, because adding it on a resume
starts the run fresh.
Undispatched or drained rows always keep the stage open. Terminal and
max-attempt omissions still count against every coverage floor.

For a freshly planned policy-enabled stage, task-to-reference assignments are
balanced before dispatch. When the policy is added while resuming an existing
strict run, the recorded assignment remains authoritative so the successful
rows are reused exactly as collected.

A stage's accepted row set and omitted keys are frozen in the stage journal, so
resume cannot absorb late rows and silently change downstream reference
selection. Enabling this policy while resuming an incomplete stage reuses its
successful rollout evidence instead of invalidating the rollout cache.

### Accepting a partial final stage

The same `partial_completion` block may be set on the final stage. There it sets
the coverage floor for the headline: a final stage the policy accepts reports
`comparison/final_stage_partial_accepted: 1` and `comparison/final_stage_degraded: 0`,
and emits the flat `comparison/eval_elo` / `comparison/normalized_elo`, even when
`comparison/observed_final_stage_row_count` is below the expected count.
`comparison/final_stage_complete` stays exact. A final stage below the floor is
still scored, but reports `final_stage_degraded: 1` and no flat headline.

```bash
++multistage.stages='[{num_tasks: 45, partial_completion: {...}}, {num_tasks: 220, num_models: 4, partial_completion: {min_success_fraction: 0.95, min_per_reference_success_fraction: 0.5, min_successful_rows_per_reference: 1}}]'
```

### Deliverables and re-judging

`/verify` persists each deliverable to `task_<id>/repeat_<n>/` under the GDPVal
resources server's `persist_deliverables_dir` (`PERSIST_DELIVERABLES_DIR` to override). Use
an absolute path; `transport_assignment_repair` requires one. A task that recurs
in a later stage is judged from its persisted deliverable instead of re-running
the policy.

To judge a finished run's deliverables again, for example with a different judge
panel, judge settings or references, use `gym eval reverify` on its output. It
starts only the resources server and its judges, without the policy or a
sandbox; each row's `deliverables_dir` names its persisted deliverable. A
multi-stage run writes `<output stem>_materialized_inputs.jsonl` with every
stage's rows, so each stage is judged again against the references it was
assigned; the adaptive reference selection is not re-run.

```bash
gym eval reverify \
    --benchmark gdpval \
    ++gdpval_resources_server.resources_servers.gdpval.reward_mode=comparison \
    --inputs results/gdpval_multistage_materialized_inputs.jsonl \
    --rollouts results/gdpval_multistage.jsonl \
    --output results/gdpval_multistage_reverified.jsonl
```

In rubric mode, a verification without a usable judgement goes to the failures
file as `judge_failed`, and `gym eval reverify --judge-failed-only` judges it
again. In comparison mode a judging failure is a retryable environment-server
failure. In a multi-stage run, a retry (in process with
`multistage.retry_inprocess`, or on `--resume`) judges the persisted deliverable
again without the policy. A single-pass `--resume` does not judge or run a row
again if its failure kept the answer, and `--judge-failed-only` does not cover
comparison mode.

To collect deliverables without judging them, for example for a reference set,
set `++gdpval_resources_server.resources_servers.gdpval.judge_deliverables=false`.
`/verify` still persists each deliverable, then returns `reward: 0.0`,
`mask_sample: true`, and `failure_kind: gdpval:judging_disabled`. The rows stay
in the output with their `deliverables_dir`, and aggregation skips them.

### Full run as a single stage

For a targeted run, `task_ids` restricts the sampling pool before each stage. A first-stage
`num_models` cap selects the anchors closest to the median reference ELO, breaking ties by ID.
For single-pass comparison, set `default_reference_ids` on the GDPVal resources server to
limit the references. An explicit request list takes precedence, including an empty list.
An ID that is not configured counts as a missing reference.

The default (no `multistage.*`) is unchanged: all tasks vs. all references (each
deliverable judged against every configured reference). A single **multi-stage**
stage differs — it samples `T` tasks (defaulting to the full set) but assigns
each task just one reference — so it is *not* equivalent to the non-multistage
full run:

```bash
    ++multistage.enabled=true ++multistage.stages='[{num_tasks: 220}]'
```

### `multistage.*` options

| Key | Default | Meaning |
|-----|---------|---------|
| `stages` | *(required)* | List of `{num_tasks?, num_models?, seed?, partial_completion?}` (or `"[num_tasks]:[num_models]:seed"` strings). `num_tasks` omitted ⇒ full task set; `num_models` omitted ⇒ all references. `partial_completion` is an opt-in policy with overall/per-reference success floors (see [above](#accepting-partial-calibration-after-timeouts)); on the final stage it sets the floor below which the headline is reported as degraded. Keys: `min_success_fraction` (default `1.0`), `min_per_reference_success_fraction` (`1.0`), `min_successful_rows_per_reference` (`1`) and `tolerate_unresolved` (`false`). |
| `column` | `[occupation]` | Dataset column(s) the task sample is drawn proportionally over. |
| `distribution_path` | *(auto)* | Reuse/write the task-distribution JSON here; built from the dataset when absent. |
| `dataset_path` | *(prepared dataset)* | Dataset the distribution is built from. |
| `nested_tasks` | `false` | `true` makes each stage's task sample a superset of the previous; default samples each stage independently. |
| `seed` | *(none)* | Seed for reproducible task sampling, per-task reference assignment, and reference selection. |
| `reuse_cached_deliverables` | `true` | Judge a task's cached deliverable in later stages instead of re-running the policy. |
| `retry_inprocess` | `false` | Retry rows the environment server reports as retryable in the same process, up to `NEMO_GYM_MAX_ROLLOUT_ATTEMPTS`; other retryable rows wait for `--resume`. |
| `replace_transport_ineligible_tasks` | `false` | In strict, sampled non-final stages, replace a task rejected by every judge's deterministic transport preflight with an unused task from the same distribution bucket. The replacement keeps the same reference assignment. Full/final stages are unchanged. |
| `transport_assignment_repair` | unset | Reassign tasks between a stage's references before dispatch; see [Transport-aware reference assignment](#transport-aware-reference-assignment). |

### Transport-aware reference assignment

`multistage.transport_assignment_repair` moves tasks between a newly planned
stage's selected references so that fewer candidate/reference pairs exceed the
comparison judge's attachment limits. It keeps each reference's task count and
changes as few tasks as possible, and never moves a task to a reference that has
no `finish_params.json` for it. Turn it on with `enabled: true`:

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `false` | Run the repair when each stage is planned. |
| `max_file_bytes`, `max_raw_bytes`, `max_wire_bytes`, `max_section_raw_bytes` | the comparison judge limits (`GDPVAL_MAX_FILE_BYTES_FOR_JUDGE`, `GDPVAL_MAX_TOTAL_RAW_ATTACHMENT_BYTES_FOR_JUDGE`, `GDPVAL_MAX_TOTAL_SERIALIZED_REQUEST_BYTES_FOR_JUDGE`, `GDPVAL_MAX_SECTION_RAW_ATTACHMENT_BYTES_FOR_JUDGE`) | A pair is incompatible if a PDF, image, audio or video file (ZIP members included) exceeds `max_file_bytes`, or if either side's total size of such files exceeds `max_section_raw_bytes`. A pair with audio or video must also keep its combined size within `max_raw_bytes`, and that size base64-encoded plus `framing_reserve_bytes` under `max_wire_bytes`. |
| `framing_reserve_bytes` | `4194304` | Request overhead added to the base64 size of an audio/video pair. |
| `reference_availability_only` | `false` | Skip the size checks and only move tasks away from references with no `finish_params.json` for the task. |

- Without `reference_availability_only`, only a task whose candidate
  deliverable already exists under the GDPVal resources server's
  `persist_deliverables_dir` (which must be absolute) when its stage is planned
  can move. On a fresh run that is only a task an earlier stage already
  produced.
- `reference_availability_only: true` needs no candidate deliverable, so it also
  works on a fresh run.
- A task it cannot place keeps its reference and is listed in the stage's plan
  record in the journal, under `transport_assignment_repair`:
  `unrepairable_tasks` (no candidate deliverable) or `unroutable_tasks` (no
  compatible reference). If no count-preserving assignment exists, the whole
  stage keeps its draw and `infeasible` gives the reason. An incompatible pair
  left in place fails at dispatch as it would without the repair.
- A plan already in the journal is replayed unchanged. The repair settings are
  part of the resume fingerprint, so changing them starts the run fresh.

### Resuming an interrupted multi-stage run

Use the same output path and original run arguments and pass `--resume` to reuse
the rollout file, failure sidecar, and multi-stage journal. Add the
`partial_completion` policy shown below when recovering a strict calibration
stage that ended with bounded timeouts:

```bash
gym eval run \
    --resume \
    --model-type vllm_model --benchmark gdpval --split benchmark \
    --output results/gdpval_multistage.jsonl \
    ++gdpval_resources_server.resources_servers.gdpval.reward_mode=comparison \
    ++multistage.enabled=true \
    ++multistage.stages='[{num_tasks: 45, partial_completion: {min_success_fraction: 0.9, min_per_reference_success_fraction: 0.5, min_successful_rows_per_reference: 1}}, {num_tasks: 220, num_models: 4}]'
```

A resume dispatches the rows that did not finish again. A row that failed during
verification, or that a later stage was reusing, is judged again from its
persisted deliverable. Comparison retries and later stages that reuse an answer keep a recorded empty submission
too, including when the agent never called `finish`. A missing cache or the loss of all submitted files still
causes the policy to run again.
Each stage's sampled tasks and per-task
reference assignment are recorded in the stage journal (and re-derived deterministically
from the stage seed for older plans), so they replay identically on resume. Use
the same `multistage.seed` so an unplanned stage draws the same tasks.

The journal (`<output stem>_multistage_state.jsonl`, next to the output file)
is tied to a fingerprint of the dataset rows and task distribution; the stage
list, seeds, `nested_tasks`, `column`, `reuse_cached_deliverables` and
`transport_assignment_repair`; the reference ids and ELOs (not the contents of
their deliverable directories); `num_repeats` and the other result-affecting
rollout settings; and every server setting except endpoints, API keys, headers
and `concurrency`. A changed fingerprint, or a run without
`--resume`, starts fresh and renames the old rollouts, failure sidecar, journal
and aggregate metrics to `<file>.stale.<ns>`. A stage restart moves the rows it
drops to `<file>.pruned.<ns>`. Neither is deleted; remove them by hand.
`partial_completion`, `retry_inprocess` and `NEMO_GYM_MAX_ROLLOUT_ATTEMPTS` are
not fingerprinted, so they can be added or changed on a resume (except a
policy already accepted as partial; see below).

After a stage has been accepted as partial, its policy, included evidence, and
omitted keys are frozen. Changing or removing that policy on `--resume` fails
closed; start a fresh output path if you intentionally want a different
calibration decision.

## GDPval-AA v2.1

`gdpval/aa_v2_1` (`aa_v2_1/config.yaml`) is GDPVal scored as an Elo against the models of Artificial Analysis's
[GDPval-AA v2.1 leaderboard](https://artificialanalysis.ai/evaluations/gdpval-aa). Its Elo is Gym's estimate
anchored to that leaderboard's ratings, not Artificial Analysis's own computation: their judge panel and Elo fitting
have changed over time. Its runs record the taskset `gdpval/aa_v2_1`, so they are never mixed with `gdpval`'s
rubric scores. It keeps `config.yaml`'s tasks, prompt, Stirrup agent, time limit and judge panel, and sets:

- `reward_mode: comparison` against 17 `reference_models`, each with its leaderboard Elo as the anchor.
- `strict_comparison_trials: true`: a row counts only when every matchup it asks for returned all
  `num_comparison_trials` (4) valid votes. `/verify` fails a row with fewer, the multi-stage driver judges its saved
  deliverable again, and a row that stays incomplete is left out under its stage's `partial_completion` floors
  instead of entering the Elo fit on fewer votes (see [How sampling works](#how-sampling-works)).
- Multi-stage Elo: 45 tasks against all references, then all 220 against the 4 closest, with `retry_inprocess` and
  a `partial_completion` policy on both stages (overall floors 0.9 and 0.95, per reference 0.5,
  `tolerate_unresolved: true`).
- `judge_sampling_seed: 42`.

The reference deliverables are not in the repository. Set `GDPVAL_REFS_ROOT` to a folder (or
`s3://` prefix) with one subfolder per reference id in `aa_v2_1/config.yaml`, each laid out as in
[comparison mode](#run-comparison-mode-pairwise-elo-vs-a-reference-model):

```bash
export GDPVAL_REFS_ROOT=/path/to/references
export PERSIST_DELIVERABLES_DIR=$PWD/output/gdpval_aa_v2_1/deliverables
gym eval prepare --benchmark gdpval/aa_v2_1
gym eval run \
    --model-type vllm_model \
    --benchmark gdpval/aa_v2_1 \
    --split benchmark \
    --output results/gdpval_aa_v2_1.jsonl \
    --model-url <vllm_base_url> \
    --model-api-key <vllm_api_key> \
    --model <served_model_name>
```

The headline is `comparison/eval_elo`, the eval model's Elo with the references' ratings held fixed (see
[Aggregate metrics](#aggregate-metrics)). It is on the leaderboard's scale only while the anchors match the
leaderboard, so update the `elo` values and the references together.

The reference deliverables are part of the score: each task is judged against them. The entry does not pin which
copy of each reference model's deliverables a run uses, so two runs with different copies can get different Elos
under the same name. Compare only runs that used the same reference set.

## Agent settings

The benchmark config sets these Stirrup agent keys on
`gdpval_stirrup_agent.responses_api_agents.stirrup_agent` and leaves
`prompt_estimator_truncate_history_thinking` unset. Override them with
`++gdpval_stirrup_agent.responses_api_agents.stirrup_agent.<key>=...`.

| Key | GDPVal | Stirrup default | Meaning |
|-----|--------|-----------------|---------|
| `context_window_tokens` | `262144` | `262144` | Model context window used to size each call's `max_completion_tokens` and to decide when Stirrup compacts the context. It replaces the window Stirrup derived from the request's `max_output_tokens`, which now only lowers the per-call cap `max_completion_tokens_cap` (default `64000`). |
| `min_completion_tokens` | `8192` | `1024` | Floor on each call's `max_completion_tokens`. GDPVal tasks routinely need multi-thousand-token scripts: a 1,024-token completion cannot hold a useful tool call and can start a sticky `code_exec({})` loop after long reasoning turns. `max_completion_tokens_cap` always applies. |
| `prompt_estimator_truncate_history_thinking` | unset | unset | Prompt estimator only; never sent to the model. Set it to `true` for checkpoints whose chat template drops reasoning from assistant turns before the last user turn, so the estimate matches. |
| `min_compaction_summary_words` | `50` | `1` | Minimum words in a context-compaction summary, which rejects near-empty summaries that would erase progress on long sessions. After 3 rejected attempts the agent raises an error instead of replacing its history. |
| `truncation_recovery` | `true` | `false` | After a call spends its whole completion budget without a usable tool call, run the next call with thinking disabled and a one-time instruction to act now. The budget is unchanged and the instruction is not recorded in the trajectory. Disabling thinking needs a model server that forwards request `chat_template_kwargs` (`forward_request_chat_template_kwargs: true` on `vllm_model`); otherwise only the instruction is sent. |
| `sandbox_runner_timeout_seconds` | `12600` | `12600` | GDPVal's time limit per task: how long the run may take after Stirrup's install. Every preset uses the same limit (see [Run another harness](#run-another-harness)). |

## Run another harness

Every preset gives a task the same time limit, 12,600 s for the harness run, so that scores under `gdpval` differ
only by the harness. Stirrup and Hermes set `sandbox_runner_timeout_seconds`. Codex, NOOA (`nooa.yaml` and
`atom.yaml`, which loads it), OpenClaw, OpenCode, OpenHands and Pi set `timeout`. The environment server's
`default_episode_timeout_seconds` (18,000 s) bounds the whole episode, so the remaining 5,400 s cover starting the
sandbox, the harness install before the run and the judging after it.

`benchmarks/gdpval/pi.yaml` runs [Pi](../../responses_api_agents/pi_agent/README.md) in place of Stirrup, with the
same resources server, judges and multi-stage driver as `config.yaml`:

```bash
export PERSIST_DELIVERABLES_DIR=$PWD/output/gdpval_pi/deliverables
gym eval prepare --benchmark gdpval/pi
gym eval run \
    --model-type vllm_model \
    --benchmark gdpval/pi \
    --split benchmark \
    --output results/gdpval_pi.jsonl \
    --model-url <vllm_base_url> \
    --model-api-key <vllm_api_key> \
    --model <served_model_name> \
    ++policy_model.responses_api_models.vllm_model.propagate_context_overflow_errors=true \
    '++policy_model.responses_api_models.vllm_model.sampling_overrides={temperature: 1.0, top_p: 0.95}'
```

- Pi runs in the task sandbox the resources server lends it, with `/root` as its working directory. It installs
  Node.js and Pi there at the start of each episode, from nodejs.org and the npm registry.
- It calls `finish`, `abandon_task_finish`, `web_search` and `fetch_web_page` over MCP: the resources server sets
  `expose_tools_over_mcp: true` and the environment server sets `resources_tool_transports: [mcp]`. The model sees
  them as `gdpval_resources_server_<tool>`, and rollouts record the calls as `mcp__gdpval_resources_server__<tool>`.
- The rows come from `data/gdpval_benchmark_harness_neutral.jsonl`, written by `prepare_harness_neutral.py`: the rows
  `prepare.py` writes, without the tool list, and rendered with `prompts/harness-neutral.yaml`. Stirrup takes its tools
  from that list, while Pi and Codex get them over the MCP grant and reject a tool list in the request. It is a
  separate script because a dataset cannot pass its own arguments to its prepare script: `gym eval prepare` gives
  every dataset the same top-level `prepare_script_args`, and the file the script writes must be the dataset's
  `jsonl_fpath`.
- `propagate_context_overflow_errors=true` passes the model server's context-length error to Pi, which then compacts
  its context and continues. By default `vllm_model` returns an empty, length-capped completion instead, and the
  episode ends at the context limit without a submission. With `openai_model`, set
  `propagate_upstream_http_status_codes: [400]` (by default it returns HTTP 500).
- Pi sends no temperature or top_p, so the engine's defaults apply unless the model server sets them.
  `sampling_overrides` above pins the Stirrup agent's values; with `openai_model`, put them in `extra_body`.
- Pi rejects sampling and output limits in the request, so every row fails if `gym eval run` gets `--temperature`,
  `--top-p` or `--max-output-tokens`. Change Pi's own settings, such as `max_output_tokens`, with
  `++gdpval_pi_agent.responses_api_agents.pi_agent.<key>=<value>`.
- If you override the default, give each run its own `PERSIST_DELIVERABLES_DIR`, for example
  by changing `gdpval_pi` in the export above. A run into another run's directory replaces that run's files, and
  re-judging the earlier run then judges the later one's.
- A Pi run that reaches its `timeout` while still working, before a successful `finish` or `abandon_task_finish`,
  reports `stop_reason: wall_time`, as Stirrup does, so GDPVal masks it as `agent_timeout`; the answer it kept is the
  model's result, so `--resume` does not rerun it.
  A run that reaches its `timeout` after such a call, or after a last reply that ended the run without a tool call, is
  judged as usual. Pi has no turn limit like Stirrup's `agent_max_turns`, so a Pi run that keeps
  calling tools without submitting runs until its `timeout` and stays out of the score, where Stirrup would stop and
  be judged. In rubric mode, `+count_failure_classes_as_zero=[agent_timeout]` counts such runs as 0.
- The prompt and the harness differ from the certified Stirrup setup, so these are not AA v2 scores.

`benchmarks/gdpval/codex.yaml` runs [Codex](../../responses_api_agents/codex_agent/README.md) the same way. Codex sends
no sampling or output limit to a Gym model server, so set them on the model server, for example on `openai_model` in
front of vLLM:

```bash
export PERSIST_DELIVERABLES_DIR=$PWD/output/gdpval_codex/deliverables
gym eval prepare --benchmark gdpval/codex
gym eval run \
    --model-type openai_model \
    --benchmark gdpval/codex \
    --split benchmark \
    --output results/gdpval_codex.jsonl \
    --model-url <vllm_base_url> \
    --model-api-key <vllm_api_key> \
    --model <served_model_name> \
    '++policy_model.responses_api_models.openai_model.extra_body={temperature: 1.0, top_p: 0.95, max_output_tokens: 32768}' \
    '++policy_model.responses_api_models.openai_model.propagate_upstream_http_status_codes=[400]'
```

- The rows, the task tools and the deliverables directory work as for Pi, and these are not AA v2 scores either.
  Codex installs Node.js and Codex in the task sandbox at the start of each episode, from nodejs.org and the npm
  registry (about 190 MB). The model sees the tools as `mcp__gdpval_resources_server__<tool>`, and rollouts record
  the calls by the tool name alone, such as `finish`. Codex keeps about 12 KB of each tool result, so the model sees
  only the start and end of a long `fetch_web_page` result.
- `extra_body` pins the Stirrup agent's temperature and top_p and limits each model call to 32,768 output tokens.
- To run Codex with `--model-type vllm_model`, replace **both** `openai_model` overrides at the end of the command
  above. For a model that reads images, use these two lines to send the image in the tool message and keep the same
  sampling settings and output limit.

  ```bash
      ++policy_model.responses_api_models.vllm_model.inline_tool_output_images=true \
      '++policy_model.responses_api_models.vllm_model.sampling_overrides={temperature: 1.0, top_p: 0.95, max_tokens: 32768}'
  ```

  For a text-only model, use `++policy_model.responses_api_models.vllm_model.drop_unrepresentable_request_fields=true`
  as the first override to send a text placeholder. With both image settings off, the Responses-to-Chat conversion
  rejects the image when Codex uses `view_image` to inspect a chart. The episode fails with a retryable
  `environment_server_failed` and skips grading.
- Codex checks `model_auto_compact_token_limit` after each reply that calls a tool, so the context can pass it by
  about a reply and its tool output before Codex compacts, and the compaction call reserves 32,768 tokens for its own
  reply. So keep the limit at about the window minus twice the output limit or lower: `codex.yaml` uses 196,608 for
  a 262,144-token window. A near-full reply with a large tool result can still overflow the compaction call.
- Codex does not compact on a context-length error, so the run ends there. With
  `propagate_upstream_http_status_codes: [400]` it ends within seconds with vLLM's message, and the environment
  server's default `agent_outcome_policy` sends a run that failed with HTTP 400 to `/verify`: the run is judged on its
  last `finish` or `abandon_task_finish`, or as an empty submission without one. By default `openai_model` returns
  HTTP 500 instead; Codex sends the request 30 times and fails with a "high demand" error. That run is not judged: it
  is a failure that `--resume` runs again.
- `finish` does not end a Codex run: Codex continues until the model replies without a tool call, and a later
  `finish` or `abandon_task_finish` replaces the recorded call. The files are collected when the run ends, so they are
  judged as they are then.
- Codex sets no `stop_reason: wall_time`, so GDPVal's `agent_timeout` mask does not apply to it. A Codex run that
  reaches its `timeout` is judged on its last `finish` or `abandon_task_finish`, with the files as they are when it
  stops, or as an empty submission without one. It is not retried, unless Codex also reported an error during the
  run, which makes it a failure that `--resume` runs again; the `Reconnecting...` notices Codex prints while it
  retries a model call do not count. So a Codex run that times out before `finish` scores as an empty submission,
  where a Pi or Stirrup run is masked.
- The Codex agent rejects sampling and output limits in the request, so every row fails if `gym eval run` gets
  `--temperature`, `--top-p` or `--max-output-tokens`. Change Codex's own settings, such as `model_context_window`
  and `model_auto_compact_token_limit` for another window, with
  `++gdpval_codex_agent.responses_api_agents.codex_agent.<key>=<value>`.

`benchmarks/gdpval/opencode.yaml` and `benchmarks/gdpval/openclaw.yaml` run
[OpenCode](../../responses_api_agents/opencode_agent/README.md) and
[OpenClaw](../../responses_api_agents/openclaw_agent/README.md) the same way. Neither sends sampling settings, so set
them on the model server as for Pi:

```bash
export PERSIST_DELIVERABLES_DIR=$PWD/output/gdpval_opencode/deliverables
gym eval prepare --benchmark gdpval/opencode
gym eval run \
    --model-type vllm_model \
    --benchmark gdpval/opencode \
    --split benchmark \
    --output results/gdpval_opencode.jsonl \
    --model-url <vllm_base_url> \
    --model-api-key <vllm_api_key> \
    --model <served_model_name> \
    '++policy_model.responses_api_models.vllm_model.sampling_overrides={temperature: 1.0, top_p: 0.95}'
```

Replace `opencode` with `openclaw` for OpenClaw.

- The rows, the task tools and the deliverables directory work as for Pi, and these are not AA v2 scores either.
  Each harness installs its pinned runtime in the task sandbox at the start of each episode (OpenCode 1.17.11,
  OpenClaw 2026.11.5 on Node.js 24.22.3).
- The model sees the task tools as `gdpval_resources_server_<tool>` in OpenCode and
  `gdpval_resources_server__<tool>` in OpenClaw. Their built-in web tools are off, and the task's `web_search` and
  `fetch_web_page` are provided instead; the sandbox still has egress, so shell commands can reach the web too.
- Each model call may use up to `max_output_tokens` (32,768). OpenClaw compacts against `context_window`, the served
  model's context length (262,144), and lowers a call's output request when the input leaves less room. OpenCode
  always asks for `max_output_tokens`, so its `context_window` is the served length minus that (229,376).
- The resources server's MCP tools must connect before the model runs. OpenCode checks them before its first model
  call and OpenClaw probes them with `openclaw mcp probe` before it starts; if they do not connect, the episode fails
  instead of running without `finish`.
- As for Codex, `finish` does not end the run, a later `finish` or `abandon_task_finish` replaces the recorded call,
  and the files are collected when the run ends.
- A run stopped by its `timeout` has no `stop_reason: wall_time`, so it is judged on its last `finish` (or as an
  empty submission) and `--resume` does not rerun it, unlike a Stirrup timeout. If the task tools do not connect,
  the episode fails with HTTP 502, and `--resume` reruns it.
- Neither agent accepts sampling or output limits in the request, so every row fails with HTTP 422 if
  `gym eval run` gets `--temperature`, `--top-p` or `--max-output-tokens`.
- The installs need egress from the task sandbox (GitHub releases, nodejs.org and the npm registry, and
  `apt-get install ripgrep` for OpenCode), so the agents' shell commands can reach the web too.
- OpenCode applies `mcp_tool_timeout_seconds` (900) to each task-tool call, but OpenCode 1.17.11 stops a call
  after about 300 seconds, Bun's default `fetch` timeout, so a slower `fetch_web_page` fails at about 300 s.
- Change a harness setting with `++gdpval_opencode_agent.responses_api_agents.opencode_agent.<key>=<value>` or
  `++gdpval_openclaw_agent.responses_api_agents.openclaw_agent.<key>=<value>`.

`benchmarks/gdpval/nooa.yaml` runs [NOOA](../../responses_api_agents/nooa_agent/README.md) in the task sandbox the
resources server lends it. Follow the [NOOA GDPval tutorial](../../fern/versions/latest/pages/evaluation-tutorials/nooa-gdpval.mdx)
to configure the policy model, prepare the data, and run the benchmark.
NOOA calls the task tools as methods in its Python cell, such as `await self.task_tools.finish(reason=..., paths=[...])`, through
the resources server's HTTP routes.

- NOOA's own task instruction ends a run with `return_result(TaskResult(...))`, which submits no files. The rows
  therefore use `prompts/nooa.yaml`: `prompts/harness-neutral.yaml` plus one sentence that names `self.task_tools.finish` and says
  to call it before `return_result`. A run that ends with `return_result` alone is judged as an empty submission.
- As for the other harnesses, the prompt and the harness differ from the certified Stirrup setup, so these are not
  AA v2 scores.

`benchmarks/gdpval/openhands.yaml` runs [OpenHands](../../responses_api_agents/openhands_agent/README.md) (the
OpenHands Software Agent SDK) the same way:

```bash
export PERSIST_DELIVERABLES_DIR=$PWD/output/gdpval_openhands/deliverables
gym eval prepare --benchmark gdpval/openhands
gym eval run \
    --model-type vllm_model \
    --benchmark gdpval/openhands \
    --split benchmark \
    --output results/gdpval_openhands.jsonl \
    --model-url <vllm_base_url> \
    --model-api-key <vllm_api_key> \
    --model <served_model_name>
```

- The rows, the task tools and the deliverables directory work as for Pi. The model sees the task tools as
  `finish`, `abandon_task_finish`, `web_search` and `fetch_web_page`, next to OpenHands' own `terminal`,
  `file_editor`, `task_tracker` and `think`.
- A successful `finish` or `abandon_task_finish` ends the run (`finish_tool_names`), and OpenHands' own `finish` is
  not offered. A reply without a tool call also ends the run, and so do the `timeout` and `max_iterations` limits.
  Those endings submit nothing. The files are collected when the run ends.
- The agent server builds the OpenHands runtime with uv on its own host at the first seed and uploads it, so the task
  sandbox needs no egress for the install.
- The request's `temperature`, `top_p` and `max_output_tokens` reach OpenHands (the last as a per-call limit), so
  `gym eval run` may set them; otherwise the model server's settings apply.
- OpenHands reports a run that reaches its `timeout` as `stop_reason: timeout`, so GDPVal's `agent_timeout` rule
  (which requires `wall_time`) does not apply, as for Codex. A timed-out run that reaches verification without
  submitting is judged as an empty submission, and so is a run that reaches `max_iterations` (250 here).
- OpenHands stops each task-tool call after 300 seconds, its own fixed limit, so a slower `web_search` or
  `fetch_web_page` returns a tool error at 300 s; `mcp_tool_timeout_seconds` (300) can only lower it.
- Change a harness setting with `++gdpval_openhands_agent.responses_api_agents.openhands_agent.<key>=<value>`.

`benchmarks/gdpval/hermes.yaml` runs [Hermes](../../responses_api_agents/hermes_agent/README.md) the same way. Hermes
sends no top_p, and no temperature unless the request sets one, so set them on the model server as for Pi:

```bash
export PERSIST_DELIVERABLES_DIR=$PWD/output/gdpval_hermes/deliverables
gym eval prepare --benchmark gdpval/hermes
gym eval run \
    --model-type vllm_model \
    --benchmark gdpval/hermes \
    --split benchmark \
    --output results/gdpval_hermes.jsonl \
    --model-url <vllm_base_url> \
    --model-api-key <vllm_api_key> \
    --model <served_model_name> \
    '++policy_model.responses_api_models.vllm_model.sampling_overrides={temperature: 1.0, top_p: 0.95}'
```

- The rows, the task tools and the deliverables directory work as for Pi, and these are not AA v2 scores either.
  The model sees the task tools as `mcp__gdpval_resources_server__<tool>`, next to Hermes' `terminal`, `file` and
  `code_execution` toolsets.
- As for Codex, `finish` does not end the run: Hermes continues until the model replies without a tool call or
  reaches `max_turns` (250). A later `finish` or `abandon_task_finish` replaces the recorded call, and the files are
  collected when the run ends.
- A run that reaches its timeout (`sandbox_runner_timeout_seconds`) reports `stop_reason: wall_time`, as a Pi run
  does, so GDPVal treats it as `agent_timeout`, even after a `finish`.
- The agent server builds the Hermes runtime on its own host at the first seed and uploads it, so the task sandbox
  needs no egress for the install.
- Hermes stops each task-tool call after 300 seconds, its default, so a slower `web_search` or `fetch_web_page`
  returns a tool error.
- Hermes rejects `top_p` and `max_output_tokens` in the request, so every row fails if `gym eval run` gets `--top-p`
  or `--max-output-tokens`. Change a harness setting with
  `++gdpval_hermes_agent.responses_api_agents.hermes_agent.<key>=<value>`.

## Multi-judge panel

By default every GDPVal deliverable is graded by a **panel** of frontier LLM
judges rather than a single model. For each scoring call one panel member is
sampled, so the reward pools verdicts across leading labs instead of trusting one
judge. The panel applies to **every** judge mode — rubric (text / visual /
structured) *and* pairwise comparison, including multi-stage ELO.

The default panel (see `benchmarks/gdpval/config.yaml`) is:

| Member | Model (default) | Reasoning |
|--------|-----------------|-----------|
| `gpt-5.5` | `openai/openai/gpt-5.5` | medium |
| `gemini-3.1-pro` | `gcp/google/gemini-3.1-pro-preview` | high (reads audio + video) |
| `claude-opus-4.8` | `aws/anthropic/bedrock-claude-opus-4-8` | adaptive thinking, high effort (no temperature) |

Each member has its own fixed-model proxy (`gdpval_gpt55_judge_model`,
`gdpval_gemini31_judge_model`, `gdpval_claude48_judge_model`). All three point
at the same OpenAI-compatible endpoint (`JUDGE_BASE_URL`, `JUDGE_API_KEY`), so
one judge endpoint is still enough. `gdpval_judge_model` remains the
single-judge endpoint used when the panel is disabled.

| Variable | Default | Meaning |
|----------|---------|---------|
| `JUDGE_GPT_MODEL`, `JUDGE_GEMINI_MODEL`, `JUDGE_CLAUDE_MODEL` | see the table above | Upstream model id for each member. |
| `JUDGE_GEMINI_API_KEY` | `JUDGE_API_KEY` | Separate key for the Gemini proxy. |
| `GDPVAL_GEMINI_MAX_CONCURRENT_REQUESTS` | `2` | Concurrent requests through the Gemini proxy. |
| `JUDGE_SAMPLING_SEED` | unset | Shifts judge sampling (see [Reproducibility](#reproducibility)). |

### How sampling works

- **Rubric (text/visual):** one member is sampled per task and grades the
  deliverable. Its label is recorded on the judge response as `judge_name`.
- **Structured rubric:** a member is sampled *per trial*, so the averaged score
  pools the panel across `rubric_structured_num_trials` trials
  (`metadata.trial_judges` records which graded each trial).
- **Comparison / multi-stage ELO:** a member is sampled *per pairwise trial*
  (`num_comparison_trials`), alternating position swaps as before. The response
  carries `judge_panel` (the panel that graded the rollout), `per_judge` (pooled
  eval-perspective win/loss/tie/trial counts per member), and each matchup's
  `trial_judges`.

For final/reportable ELO runs, enable `strict_comparison_trials`. The resources
server then rejects a comparison row unless every planned reference matchup
returns exactly `num_comparison_trials` valid votes, with no skipped matchup or
invalid verdict. The option defaults to `false` for backward compatibility; set
it with
`++gdpval_resources_server.resources_servers.gdpval.strict_comparison_trials=true`.
In a multi-stage run, a row rejected for its votes remains retryable with the normal
`--resume` workflow instead of silently contributing fewer votes to the ELO fit.

Strict mode also fails a row as `reference_missing`, before any judge call, if any of its
references has no finished deliverable; `failure_reason` names them. A multi-stage
`--resume` judges the saved answer once the deliverable is added, but a single-pass run
cannot judge a failed row again. If the reference set of a single-pass run may have gaps,
collect without strict mode: each row is judged against the references it has, and
`judge_response.ref_errors` lists the missing ones. Then add those and run
`gym eval reverify` with strict mode, which judges every scored row again without the
policy. A row with no reference at all fails in either mode, and reverify leaves it out.

### Reproducibility

Judge selection is seeded from a stable identity so a rerun of the same task
draws the same judges: `(task_id, "rubric")` for rubric mode and
`(task_id, ref_id, ref_repeat)` for comparison. Set `JUDGE_SAMPLING_SEED` (or
`++gdpval_resources_server.resources_servers.gdpval.judge_sampling_seed=<int>`)
to additionally shift the whole stream. This makes multi-stage ELO reruns
replayable per stage: `gym eval reverify` draws the same panel members for each
task and reference as the original run.

### Audio / video routing

Audio and video capability is tracked **per modality** — a judge may read one but
not the other (e.g. MiniMax-M3 reads video but has no audio tower). Tasks whose
deliverables or references contain media (detected by extension, including inside
`.zip` archives) are routed accordingly:

- **Video**: routed to the member(s) flagged `handles_video: true` — Gemini 3.1
  Pro Preview by default, which reads video natively. If no member reads video,
  `on_missing_av_judge` decides: `warn` (default) grades with the full,
  video-blind panel and logs that the scores are unreliable; `error` fails the
  task hard.
- **Audio**: routed to the member(s) flagged `handles_audio: true`. Audio is
  always best-effort — if no routed judge reads audio (e.g. any task graded solely
  by MiniMax-M3), the audio files are **dropped with a warning** and the rest of
  the deliverable (video / images / text) is still graded. Never fatal.

Only Gemini among the frontier judges reads audio/video; GPT and Claude read
neither.

### Configuring the panel

Each member accepts:

| Field | Default | Meaning |
|-------|---------|---------|
| `name` | `model` | Label used in logs and the per-judge metrics breakdown. |
| `model` | *(legacy default)* | Upstream model id the judge endpoint expects. |
| `model_server` | `judge_model_server` | Point a member at a distinct endpoint instead of the shared proxy. |
| `create_params_overrides` | `{}` | Generation/reasoning knobs merged into `chat.completions.create` (e.g. `{reasoning_effort: high}`, `{extra_body: {...}}`). A `null` value drops a default. |
| `weight` | `1.0` | Relative sampling weight. |
| `handles_audio` | `false` | Member reads audio natively (eligible to grade audio tasks — see above). |
| `handles_video` | `false` | Member reads video natively (eligible to grade video tasks — see above). |
| `media_mode` | `judge_media_mode` | Comparison only: `native_pdf`, `images_and_text`, or `native_pdf_overflow_images` (see below). |
| `max_native_pdf_pages`, `max_native_pdf_documents`, `max_native_pdf_bytes` | unset (no limit) | Comparison only: provider limits on the native PDFs in one request. |
| `max_native_pdf_bytes_per_document` | unset | Comparison only: largest single native PDF. Required, with `max_native_pdf_pages`, for `native_pdf_overflow_images`. |
| `max_image_base64_bytes`, `max_total_image_base64_bytes` | unset | Comparison only: per-image and per-request encoded image limits. |
| `max_video_files` | unset | Comparison only: videos per request. |
| `raster_dpi_tiers` | `[judge_pdf_render_dpi]` | Comparison only: DPIs tried in order for `images_and_text`; the first that fits the limits is used. |
| `max_serialized_request_bytes` | unset | Comparison only: size cap on the serialized request. |

The removed `handles_audio_video` flag is still accepted: it sets both
`handles_audio` and `handles_video` and logs a deprecation warning. Setting it
together with either new flag is an error. Member names (`name`, or `model` when
`name` is unset) must be unique.

### Judge transport per member (comparison mode)

In comparison mode each member receives PDFs and rendered Office files in its own
representation:

- `native_pdf`: PDFs are sent as `application/pdf` data URLs (Claude by default).
- `images_and_text`: each page is rasterized to PNG and the extracted text is
  attached (GPT-5.5 by default), trying `raster_dpi_tiers` in order.
- `native_pdf_overflow_images`: PDFs are sent natively, and documents above the
  member's native caps are rasterized instead (Gemini by default).

Before trials are sampled, a deterministic preflight removes any member that
cannot carry the matchup within its limits; `images_and_text` members are also
removed when the matchup's pages and images exceed `judge_max_images_per_request`.
If every member is removed for every reference matchup, the row fails with the
terminal class `transport_ineligible`, which `--resume` does not retry.

Rubric mode samples from the same panel but sends every member the server-level
`judge_media_mode` (`native_pdf` by default). It ignores the per-member
`media_mode` and limits and runs no preflight. A member that rejects the payload
yields an invalid judge response (or a terminal failure for size and
context-length errors), and because rubric sampling is seeded per task, a retry
draws the same member.

To grade with a **single judge** instead of the panel, set `judge_panel` to
`null` — the lone judge is then taken from `judge_model_server` +
`judge_responses_create_params_overrides`:

```bash
    ++gdpval_resources_server.resources_servers.gdpval.judge_panel=null
```

## Judge input options

Fields on `gdpval_resources_server.resources_servers.gdpval`:

| Field | Default | Meaning |
|-------|---------|---------|
| `judge_media_mode` | `native_pdf` | Server-level representation, `native_pdf` or `images_and_text`. Used by every rubric judge and by panel members without their own `media_mode`. |
| `judge_pdf_render_dpi` | `144` | Raster DPI for `images_and_text`. |
| `judge_pdf_max_pages` | `50` (the benchmark config sets `1000`) | Pages rasterized per file. In comparison mode `images_and_text` judges use `max(judge_pdf_max_pages, judge_max_images_per_request)`, and `native_pdf_overflow_images` members rasterize overflow documents up to `judge_pdf_max_pages`. |
| `judge_pdf_include_text` | `true` | Attach the extracted text copy next to the page images. |
| `judge_max_images_per_request` | `450` | Comparison only: request-wide image budget. An `images_and_text` member is not used for a matchup that needs more images, and overflow members rasterize within it. |
| `judge_reference_files_recursive` | `false` | Comparison only: include files in subdirectories of the task's `reference_files/`. Submission directories stay shallow. |
| `judge_reference_files_from_eval` | `false` | Comparison only: read `reference_files/` from the eval task directory instead of each reference model's directory. Enable only after validating those prepared inputs. |
| `strict_comparison_trials` | `false` | Fail a row unless every planned comparison is judged, including when any of its references is missing. See [How sampling works](#how-sampling-works). |
| `count_eval_missing_as_loss`, `missing_eval_task_ids` | `false`, `[]` | Comparison, multi-stage `stage_index` 1 only (indices start at 0): a listed task whose eval deliverable has no `finish_params.json` is scored as a loss against every reference instead of failing. |
| `judge_handles_audio`, `judge_handles_video` | `false` | Audio/video capability of the single judge when `judge_panel` is `null`. |
| `on_missing_av_judge` | `warn` | See [Audio / video routing](#audio--video-routing). |

Comparison requests are also bounded by these environment variables (defaults in
MiB): `GDPVAL_MAX_FILE_BYTES_FOR_JUDGE` (250),
`GDPVAL_MAX_SECTION_RAW_ATTACHMENT_BYTES_FOR_JUDGE` (96),
`GDPVAL_MAX_SECTION_ENCODED_ATTACHMENT_CHARS_FOR_JUDGE` (128),
`GDPVAL_MAX_TOTAL_RAW_ATTACHMENT_BYTES_FOR_JUDGE` (300),
`GDPVAL_MAX_TOTAL_ENCODED_ATTACHMENT_CHARS_FOR_JUDGE` (400) and
`GDPVAL_MAX_TOTAL_SERIALIZED_REQUEST_BYTES_FOR_JUDGE` (420). An attachment
left out because of a byte limit is replaced by an omission marker the judge can
see; ZIP members skipped by the archive limits are only logged.

## Judge timeouts and retries

| Layer | Setting | Behavior |
|-------|---------|----------|
| Judge proxy, per upstream request | `max_http_attempts` on each `openai_model` judge proxy | `1800` in the benchmark config (Gym's default is 3). Retries 404, 408, 429, 500, 502, 503, 504 and 520 responses 0.5 s apart, about 15 minutes in total. A spent quota or invalid key (by error code) stops at once. |
| GDPVal judge call | `GDPVAL_JUDGE_REQUEST_TIMEOUT_SECONDS` | 300 s in comparison mode, 1800 s in rubric mode. A comparison call that times out is not retried and its reference matchup is dropped. Time queued behind a proxy's `max_concurrent_requests` counts toward it. |
| GDPVal retry | built in | Errors that name throttling or a 502/503/504 are retried: 5 attempts with 5–60 s backoff in comparison mode, and 6 attempts with doubling backoff from 2 s for the text and visual rubric. The structured rubric makes `rubric_structured_formatting_retries` (default 3) attempts per trial, shared with unparseable replies, with backoff doubling from 5 s, and also retries an error whose message contains "timeout". Request-size and context-length errors are terminal. |
| Claude gateway | `timeout` and `request_timeout` in the Claude proxy's `extra_body` | 900 s. Gateway-side keys for the default `JUDGE_BASE_URL`; they are sent in every Claude request body, so remove them if your endpoint rejects unknown fields. |

The proxy window is longer than the comparison timeout, so a comparison call the
resources server has given up on can keep retrying at the proxy until the window
closes, and a persistent 404 (for example an unknown model route) takes the whole
window to surface. Lower the window per proxy if you want faster failures:

```bash
    ++gdpval_gpt55_judge_model.responses_api_models.openai_model.max_http_attempts=60
```

## Local multimodal judge (MiniMax-M3)

By default the judges are frontier models hosted on a third-party inference
API. You can instead judge with a **local, open,
multimodal** model — MiniMax-M3, which reads images **and video** (it has no audio
tower — see below), so it scores most GDPVal deliverable modalities with no
third-party inference API. You host MiniMax-M3 yourself; the only twist is that
**gym does not spawn it** — gym connects to your vLLM server over its
OpenAI-compatible `/v1` endpoint.

Two pieces make this work:

1. **`judge_media_mode: images_and_text`** — a VLM can't decode a raw
   `application/pdf` data URL, so each PDF/Office-doc **page is rasterized to a
   PNG** (via PyMuPDF) and the **extracted text is attached** alongside. This
   applies to every judge mode (rubric text/visual/structured and pairwise
   comparison). See `resources_servers/gdpval/media_conversion.py`. Knobs:
   `judge_pdf_render_dpi` (default 144), `judge_pdf_max_pages` (cap per file),
   `judge_pdf_include_text` (attach the text copy); see
   [Judge input options](#judge-input-options) for how comparison mode caps
   pages. The text copy is extracted with pdfminer.six, which needs
   `cryptography`; without it the text copy is empty and a warning is logged.
   Because MiniMax-M3 reads
   video, `judge_handles_video: true` keeps video deliverables as native media
   instead of filename-only stubs. It has **no audio tower**, so
   `judge_handles_audio` stays false and audio deliverables are dropped with a
   warning (everything else is still graded).
2. **A self-hosted MiniMax-M3 endpoint** — you serve the model from the vendor's
   `vllm/vllm-openai:minimax-m3` container and gym connects to its
   OpenAI-compatible `/v1` endpoint. See
   `resources_servers/gdpval/configs/gdpval_minimax_selfhosted_judge.yaml`.

> **Why self-host instead of letting gym spawn it?** The bundled
> `vllm/models/minimax_m3/nvidia/` plugin hardcodes FlashInfer CuTe-DSL kernels
> (`gemma_rmsnorm`, fused MoE, MLA) with no fallback. On Blackwell/GB200 those
> hit the `nvidia-cutlass-dsl` 4.5.2 JIT bug (`Expected an MLIR object (got
> OpResultList)`, [vllm#45392](https://github.com/vllm-project/vllm/issues/45392))
> and abort engine startup during the profiling pass. The plugin is designed to
> run inside the vendor container, where the FlashInfer/cutlass-dsl/CUDA combo is
> matched. Gym does not currently ship a MiniMax-M3 `local_vllm_model` config for
> this path; use the self-hosted overlay instead.

### Run it

Serve MiniMax-M3 from the public vLLM image `vllm/vllm-openai:minimax-m3` and
expose its OpenAI-compatible `/v1` endpoint. In our testing, a **single-node
TP=4** instance worked, as did independent single-node TP=4 replicas for
data-parallel throughput. Do NOT form one TP=8 group across two nodes unless
you have validated that stack: the cross-node MXFP8 all-reduce path can produce
*garbage logits that still start cleanly*.

```bash
# Verify the self-hosted endpoint from the gym host:
curl -s http://<judge-host>:5000/v1/models
```

Then point gym at that endpoint in repo-root `env.yaml` (the port and
served-model name must match your deployment):

```yaml
MINIMAX_BASE_URL: http://<judge-host>:5000/v1
MINIMAX_MODEL: minimax-m3
MINIMAX_API_KEY: unused
```

```bash
gym eval run \
    --config benchmarks/gdpval/config.yaml \
    --config responses_api_models/vllm_model/configs/vllm_model.yaml \
    --config resources_servers/gdpval/configs/gdpval_minimax_selfhosted_judge.yaml \
    --split benchmark \
    --output results/gdpval_minimax_judge.jsonl \
    ++gdpval_resources_server.resources_servers.gdpval.reward_mode=comparison \
    ++gdpval_resources_server.resources_servers.gdpval.reference_deliverables_dir=/path/to/reference/output
```

The overlay repoints the benchmark's existing `gdpval_judge_model` proxy at your
endpoint (a thin HTTP proxy — no GPU used by gym for the judge), sets
`judge_panel: null`, selects `judge_media_mode: images_and_text`, and sets
`judge_handles_video: true` / `judge_handles_audio: false`.

Notes:

- **Endpoint config**: `MINIMAX_BASE_URL` (must include `/v1`), `MINIMAX_MODEL`
  (defaults to `MiniMaxAI/MiniMax-M3`; match the container's
  `--served-model-name`), and `MINIMAX_API_KEY` (any non-empty string; vLLM
  ignores it).
- **Context budget**: high-DPI page images consume context faster than a
  frontier judge; the overlay caps `judge_pdf_max_pages: 30` per file in rubric
  mode. In comparison mode lower `judge_max_images_per_request` instead (see
  [Judge input options](#judge-input-options)). Lower the DPI or these caps if
  you hit `finish_reason: length`.
- **Idle proxies**: the benchmark's three panel proxies still start (no GPU).
  For a fully clean run, set them to null with `++gdpval_gpt55_judge_model=null
  ++gdpval_gemini31_judge_model=null ++gdpval_claude48_judge_model=null`. A `~name`
  deletion fails here: command-line overrides apply before the `--config` files load.
- **Video**: MiniMax-M3 reads video natively, so video deliverables are passed as
  native `video_url` media blocks (not filename stubs) via
  `judge_handles_video: true`.
- **Audio**: MiniMax-M3 has **no audio tower** (its `config.json` is an
  image+video VLM with no audio config), so `judge_handles_audio` stays false —
  audio deliverables are dropped with a warning and the rest of the deliverable
  (video/images/text) is still graded. Route audio tasks to an audio-capable
  judge (e.g. Gemini) if you need them scored.

### Gym-spawned Kimi-K2.6 judge

`resources_servers/gdpval/configs/gdpval_kimi_local_judge.yaml` has gym spawn a
Kimi-K2.6 vLLM engine with its vision tower as the single judge
(`gdpval_judge_model_local`), with `judge_panel: null` and
`judge_media_mode: images_and_text`. Its serving settings mirror
`responses_api_models/local_vllm_model/configs/moonshotai/Kimi-K2.6.yaml`
(TP=8, which spans two 4-GPU nodes). Set `KIMI_CHECKPOINT_PATH` to use a local
copy of the weights instead of `moonshotai/Kimi-K2.6`.

```bash
gym eval run --model-type vllm_model \
    --config benchmarks/gdpval/config.yaml \
    --config resources_servers/gdpval/configs/gdpval_kimi_local_judge.yaml \
    --split benchmark --output results/gdpval_kimi_judge.jsonl \
    ++gdpval_resources_server.resources_servers.gdpval.reward_mode=comparison \
    ++gdpval_resources_server.resources_servers.gdpval.reference_deliverables_dir=/path/to/reference/output
```

With `KIMI_CHECKPOINT_PATH` set, the model server sends that path as the request's `model`, so add it to the
engine's served model names as well, or vLLM answers 404 to every judge request:

```bash
    "++gdpval_judge_model_local.responses_api_models.local_vllm_model.vllm_serve_kwargs.served_model_name=[moonshotai/Kimi-K2.6,$KIMI_CHECKPOINT_PATH]"
```

Pass the benchmark config with `--config` before the overlay, as above, not with `--benchmark gdpval`. `gym eval run`
loads `--config` files before `--benchmark` files, so with `--benchmark gdpval` the benchmark's `judge_panel`,
`judge_model_server` and `judge_pdf_max_pages` replace the overlay's: the frontier panel grades, and the Kimi engine
starts but is not used. The same holds for the other judge overlays in `resources_servers/gdpval/configs/`.

The same page-cap notes apply as for MiniMax-M3. The benchmark's four OpenAI
judge proxies start idle; for a clean run, set them to null as above, plus
`++gdpval_judge_model=null`.

## Aggregate metrics

After `gym eval run` returns, the resources server's
`/aggregate_metrics` endpoint emits headline scores in
`results/<output>_metrics.json`:

- Rubric mode: `mean/reward` (pass@1 equivalent), computed over rows with a
  usable judge response. The others go to the failures file as `judge_failed`;
  `gym eval reverify --judge-failed-only` judges them again.
- Comparison mode: `comparison/wins`, `comparison/losses`, `comparison/ties`,
  `comparison/judged`, `comparison/win_rate` (omitted when no vote was judged),
  `comparison/eval_elo`, `comparison/normalized_elo`
- Multi-stage mode: each stage is reported as `comparison/stage_<k>/eval_elo`
  (plus `.../normalized_elo`, `.../num_tasks`, `.../num_references`,
  `.../judged_tasks`, `.../judged_votes`, `.../imputed_loss_tasks` and
  `.../imputed_loss_votes`), alongside `comparison/num_stages`. When rows record
  the run's final stage (`expected_final_stage_index`), the headline
  `comparison/eval_elo` is that stage's fit and `comparison/headline_stage_index`
  names it. If that stage is missing, incomplete or has no finite fit, the
  headline is withheld and `comparison/final_stage_degraded` is `1`. Rows without
  the field keep the **last** observed stage as the headline.

## Migrating from earlier versions

The task sandbox, the task tools, the deliverables and the failure labels moved from the Stirrup agent to the
GDPVal resources server, so configs and commands written for the previous version need changes.

**Do not `--resume` or re-judge outputs written before this change.** Multi-stage rows now offset the task index
by stage, and failures use new labels (see below), so old rows and failure files do not pair with new ones. Rerun
the benchmark, or use `gym eval reverify` on new output only.

Regenerate the prepared data with `gym eval prepare --benchmark gdpval`. The prompt now comes from
`prompts/default-stirrup.yaml` and rows carry a `reference_files_str` field, so an old
`data/gdpval_benchmark.jsonl` fails with a missing-field error.

### Removed Stirrup options

Passing any of these to the Stirrup agent now fails at startup. Remove them from configs, overrides and
scripts.

| Removed | Replacement |
|---------|-------------|
| `judge_only` / `JUDGE_ONLY` | `gym eval reverify`, see [Deliverables and re-judging](#deliverables-and-re-judging) |
| `execute_only` / `EXECUTE_ONLY` | `judge_deliverables: false` on the GDPVal resources server |
| `rerun_incomplete` / `RERUN_INCOMPLETE` | `--resume`, then `gym eval reverify --judge-failed-only` for failed judgements |
| `persist_deliverables_dir` | `persist_deliverables_dir` on the resources server (`PERSIST_DELIVERABLES_DIR`) |
| `tavily_api_key`, `tavily_max_sweeps` | the same keys on the resources server |
| `gdpval_container_path` / `GDPVAL_CONTAINER_PATH` | `GDPVAL_SANDBOX_IMAGE`, see below |
| `system_prompt_template`, `user_prompt_template` / `SYSTEM_PROMPT_TEMPLATE`, `USER_PROMPT_TEMPLATE` | `prompt_config` on the dataset (`prompts/`) |

The environment variables above are no longer read by the benchmark config. Setting one does nothing, so a run
that used to skip the policy (`JUDGE_ONLY=true`) now runs it.

### Other changes

- **Sandbox:** the resources server starts an OpenSandbox sandbox and the agent runs inside it, instead of
  Apptainer. Set `OPENSANDBOX_DOMAIN`, `OPENSANDBOX_API_KEY` and `GDPVAL_SANDBOX_IMAGE`.
- **Tavily:** `TAVILY_API_KEY` is required and read by the resources server. Without a key the agent used to fall
  back to Stirrup's built-in web tools; now startup fails.
- **Deliverables directory:** use a separate output file per run, or set `PERSIST_DELIVERABLES_DIR` explicitly.
- **Timeouts:** `STIRRUP_PER_TASK_TIMEOUT_S` is no longer read; the agent's `sandbox_runner_timeout_seconds`
  (default 12600) replaces it. The environment server also sets `default_episode_timeout_seconds: 18000`,
  `max_concurrent_episodes: 32` and `queue_timeout_seconds: 86400`.
- **Rollout options:** the benchmark config no longer sets `retry_terminal_timeouts` or
  `retry_invalid_judge_responses`. `+retry_invalid_judge_responses` no longer exists in core; passing it to `gym eval run` or `gym eval reverify` fails.
- **Failure labels:** a rubric verification without a usable judgement is reported as `judge_failed` (it was
  `judge_invalid`), and `gym eval reverify --judge-failed-only` recovers it.
- **Multi-stage runs:** a reused deliverable is now judged through the resources server's `/verify` instead of
  by the agent.
