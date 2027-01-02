# Real-world Agentic Instruction Following

This is a private, inspected, failure-conditioned evaluation benchmark: 969 tasks
and 2,803 frozen atomic checks. The original view has 912 tasks / 1,805 checks;
the supplemental view has 57 tasks / 998 checks. Subtypes overlap.
All tasks remain development-exposed and evaluation-only. Original split names
do not authorize training, prompt examples, threshold selection or rubric tuning.

## Private data

Gym contains runtime code, the portable validator, source hashes and independently
constructed synthetic fixtures. Real inputs, per-item criteria, provenance,
historical answers, original rubric and judge prompt remain in the central
GitLab Model Registry on the organization's internal network. Registry access
requires that network; Gym preparation also uses a registry token. A project's
"public" setting on that internal instance does not publish its data to GitHub.
None of those contents may be committed or uploaded
publicly. Registry preparation verifies the original artifact hashes; it has no
public dataset fallback and requires no separate benchmark-repository checkout.

Obtain access and the approved tracking URI through your organization's private
access process. Supply it through `MLFLOW_TRACKING_URI`; there is no public
endpoint default. Before making a registry request, the loader checks the URI
against its fixed SHA-256 allowlist pin. Supply
`MLFLOW_TRACKING_TOKEN` securely in the process environment. For questions about
the public implementation, use [Gym maintainer issues](https://github.com/NVIDIA-NeMo/Gym/issues/new/choose).

The registry location changed without changing release `1.0.0` or any artifact
hash. Existing verified caches remain valid. For new downloads, use the current
approved tracking URI with this revision; older runtime pins retain their
original registry binding.

Use uv 0.13.4 or newer. Install Gym with
`uv sync --locked --extra dev --extra mlflow`, then install the frozen
validator dependency with
`uv pip install -r resources_servers/agentic_if_realworld/benchmark/policy/requirements.txt`.
Gym installs the resource and model servers from their committed `pyproject.toml`
and `uv.lock` files. The nested policy requirements file remains frozen.
Set `AGENTIC_IF_DATA_DIR` to an existing private release/cache, or use the default
`~/.cache/nemo-gym/agentic_if_realworld/1.0.0`. Preparation checks every original
artifact hash and makes the entire ignored `data/` directory a symlink to the
private prepared-file directory. Gym's adjacent collation and metrics files
therefore stay outside the checkout as well. Set `AGENTIC_IF_PREPARED_PATH` for
another private output, including a custom basename; an external `prepared.jsonl`
alias preserves the configured dataset path. Collation sidecar names are reserved.
Existing real directories, different directory targets and conflicting private
`prepared.jsonl` files are rejected before writing prepared data.

For an older file-only symlink layout, stop writers and inspect the ignored
`benchmarks/agentic_if_realworld/data/` directory. Preserve its generated files
outside Git, unlink only its old `prepared.jsonl` symlink, and remove the empty
directory with `rmdir` before preparing again. To switch a current directory
symlink, inspect and unlink that directory symlink itself; do not remove files
through it. Preparation never deletes or migrates existing artifacts.

Registry credentials, prepared inputs, model-call captures, rollouts, judge
receipts and analysis all remain private. Keep capture/output directories outside
Git; they contain the input traces. Leave `upload_rollouts` disabled. Published
code or review evidence may contain synthetic cases and aggregate statistics only.

The adaptive driver writes its result files (`rollouts.jsonl`, its summary, run
record, aggregate metrics, `resolved-config.yaml` and
`rollouts_materialized_inputs.jsonl`) readable by their owner only. When other
accounts must read a run, for example to validate it, set the Resources Server's
`output_permissions: umask`: the process umask then decides who else can read
those files; only the owner can write them. A new output directory follows the
umask as well, and an existing one keeps its permissions. Receipts and the judge cache
stay private. Choose a umask and a parent directory that admit only people
cleared for the input traces.

When other accounts need only the scores, set `output_permissions: reports_umask`
instead. The umask then applies to the summary and the aggregate metrics, which
hold scores and counts but no rollout or input text. Every other result file stays
readable by its owner only. A new output directory follows the umask, so those two
files can be reached. The aggregate metrics carry every numeric field of a record,
so in this mode a prepared row may hold only `task_id`, `verifier_metadata`,
`responses_create_params` and the `task_source` routing field that `gym eval run
--split benchmark` adds; the run refuses any other field before it starts.

Two directories next to the result files hold prompts as well. `gym eval run` keeps
its prepared copy of the inputs, `rollouts/preprocessed_datasets/`, open to its owner
only from before the first row is written (`private_prepared_data: true`, set for
every profile). The driver does the same for `model_call_capture_dir` before the first model
call, except with `output_permissions: umask`, which shares the rollouts anyway. With
`reports_umask`, keep the output outside the capture directory.

## Measurement contract

The policy receives the exact frozen single-user-message wrapper containing the
complete captured prefix and embedded tool definitions. There are 817 nonempty
and 152 empty registries. Generate one assistant turn without native tool
execution. Do not truncate history, change roles, regenerate criteria, or send
historical answers or criteria to the policy model.

The Resources Server preserves strict-v2.2 validation and frozen criteria.
Real runs use the original hash-verified private judge prompt. The public
synthetic prompt is separately identified and is only for plumbing checks;
it does not replace the benchmark's prompt or establish judge quality. Original
source hashes remain distinct from public packaging hashes.
All checks passing yields reward 1; an established violation yields reward 0.
In the adaptive profile, a task whose every scheduled attempt the model answered
without completing one (a length stop, repetition, an empty or reasoning-only
answer, or a tool call, which the request never offers) also yields reward 0:
it is a scored failure of all its checks with
reason `no_complete_model_delivery`, it is never judged, and the summary counts
such tasks as `undelivered`. A task with an attempt the model did not end itself
(a provider or transport error, a generation the provider cancelled or filtered,
a request refused before generation, such as one beyond the context window, or,
with `raw_receipt.yaml`, a reply that ends in a finish reason other than `stop`,
`length`, `repetition`, `tool_calls` or `function_call`) and an unresolved
delivered review are unscored with `mask_sample: true`, a failure kind and a
reason. The native profile makes one attempt and leaves an incomplete answer
unscored. The numeric placeholder is
excluded from quality metrics. Set an approved judge model and endpoint through
`AGENTIC_IF_JUDGE_MODEL` and `AGENTIC_IF_JUDGE_ENDPOINT`; credentials come from
`AGENTIC_IF_JUDGE_API_KEY`. The reasoning setting is medium. A model or settings
change defines a separate run.

The provider schema leaves `support_quote` as text because structured-output
providers may reject quoted or multiline enum literals. The exact allowed-quote
enum remains in the local bounded schema and is enforced before accepting any
grade. Both schemas and the request are bound to the private judge cache; this
transport adaptation does not change the frozen prompt, criteria or validator.

The `adaptive_first_complete_v1` schedule uses temperature 0.7 and these
(seed, maximum-output-token) attempts:
`(17,32768), (17,65536), (17,131072), (29,131072), (43,131072)`.
Advance after an incomplete delivery, or after a policy call the endpoint answered
with HTTP 408 or 5xx (see [Model clients](#model-clients)). Keep the first complete answer regardless
of its grade. Judge recovery never regenerates that answer. Two HTTP 2xx judge
deliveries are allowed across resumes, with bounded transport retries and the
existing timeouts. Malformed reviews consume that budget; failed connections and
non-2xx judge responses do not. HTTP 401 or 403 stops admission until an operator fixes the judge credentials.
Other retryable judge transport failures defer only the affected
task: `/verify` answers 503 with the judge's HTTP status, the other tasks keep
running, their rows are published, and the run then fails so a resume judges the
saved answer again. An auto-resume job chain does that resume itself, one infra
retry per follow-up job. Received non-2xx headers allow this recovery even if the error body is
truncated. Interrupted 2xx bodies and requests without a known delivery outcome
still require reconciliation. After two delivered reviews, unresolved scoring
stays unscored. Judge endpoint, model and credential presence are checked before
policy generation.

To run a vLLM-backed model at a reasoning effort, set
`policy_model.responses_api_models.vllm_model.chat_template_kwargs.reasoning_effort` to
`medium`, `high` or `max` in the run configuration. The stock model server sends
`chat_template_kwargs.reasoning_effort`, using the same wire field as Gym's vLLM adapter.
Each effort selects its own profile: `adaptive_first_complete_medium_effort_v1`,
`adaptive_first_complete_high_effort_v1` or `adaptive_first_complete_max_effort_v1`.
Leaving the setting unset omits that field and retains the original request. Temperature 0.7,
the delivery schedule, wrapper, criteria and judge settings stay unchanged. Use a new run
directory; resuming across these effort settings is rejected. This parameter requires an
endpoint that honors vLLM chat-template kwargs; an endpoint accepting the JSON
alone does not establish that it applied the effort. Any other effort is refused before any work.

An endpoint that refuses `chat_template_kwargs`, such as a hosted API behind an
OpenAI-compatible gateway, reads the request's own `reasoning_effort` field. For such an
endpoint set `policy_model.responses_api_models.vllm_model.extra_body.reasoning_effort`
instead; the same three efforts and profiles apply. Set the effort in one of the two places,
not in both. The request still carries temperature 0.7 and the schedule's seed; whether a
hosted API applies them is its own behavior, so record it with the run.

A model whose own output-token limit is below the schedule's 131072 refuses those attempts.
Set the Resources Server's `policy_output_token_limit` to that limit: every attempt then asks
for at most that many tokens, for example `(17,32768), (17,65536), (17,128000), (29,128000),
(43,128000)` at 128000. The seeds and the number of attempts stay unchanged, so a limit at or
below 65536 repeats one request in consecutive attempts. The run record keeps the limit and a
resume across a different limit is rejected. A limit below 131072 changes the schedule, so the
profile's name carries it, for example `adaptive_first_complete_max_effort_output_limit_128000_v1`;
a limit at or above 131072 leaves the schedule and the name unchanged. A run at a limit differs from the unlimited
schedule only for answers longer than the limit. Only the adaptive driver of the `config.yaml`
profile reads the setting: the driver refuses it with `raw_receipt.yaml`, and `native.yaml`
does not use it.

Every run fingerprints model settings, source bytes and dependencies. Resume
requires matching settings and rejects ambiguous in-flight receipts. A resume that
stops before reaching every task preserves the saved output and reports. Use a new run directory for changed
settings. Historical grades and recovery waves
remain historical; this adaptive protocol does not reproduce them.
The runtime identity records the running Gym revision and hashes its agent/core
source and live judge schema separately from the historical source pin. It ignores
the checkout-wide `-dirty` suffix and hidden checkout/cache trees prepared by other
components: unrelated generated outputs must not invalidate resume. Visible
Python-source, judge-schema, revision, dependency and configuration changes still
reject resume. Older journals without the live schema hash, with a `-dirty`
revision, or with generated hidden-source entries are not compatible with this
identity; start a new run directory rather than migrating them. Older journals
from before the recovery fix are also rejected.
Each delivery attempt has its own Gym capture identity. The main rollout retains
the selected attempt's actual request settings and trajectory; all earlier
attempts remain in the private journal and capture sidecars.
Gym's attempt index counts dispatches, including explicit connection retries;
it is independent of the seed/token-limit schedule phase. A connection retry
keeps that phase's settings and the same logical task/repeat inventory row.
Completed resume also revalidates the saved policy and judge HTTP bytes and the
derived grade. Fresh request-local verifier observations are excluded from grade
comparison; the original saved observations remain attached to the result.
It cannot generate a missing cached judgement. Both execution
profiles reject judge receipt directories inside Git.

The adaptive driver saves the actual resolved configuration beside the output
as `resolved-config.yaml`, with secrets masked and the result files' permissions. Resume
preserves that original snapshot, including when changed settings are rejected.
Keep it with `.run.json`: Gym's generic redactor also masks token-named budget
fields, whose fixed schedule remains in the run fingerprint and this contract.

Before dispatch, the driver atomically saves the selected logical task inventory
as `rollouts_materialized_inputs.jsonl` beside the output, with the result
files' permissions. Adaptive delivery attempts do not add inventory rows. Health reports
use this inventory for expected and missing counts; the benchmark summary still
uses the full declared dataset denominator. Resume requires the identical saved
inventory and never replaces it. Older runs without one require a new run directory.

`rollouts.summary.json` reports both views, subtype overlap, expected tasks,
pass/fail/unscored counts, the `undelivered` count among the fails and coverage. It also reports
`endpoint_error_attempts`, the attempts the policy endpoint's HTTP errors used up, and
`endpoint_error_tasks`, the tasks they belong to; each such row carries its own
`endpoint_error_attempts`. `rollouts_aggregate_metrics.json` exposes
`composite/complete_accuracy`, which stays null until every declared task has a
valid grade or is an undelivered failure. The driver calls the Resources Server's standard aggregation
endpoint and saves Gym's task/repeat metrics, baseline statistics and environment
identity alongside the benchmark metrics. Native collection and reverification
use that same endpoint, including masked and unattempted tasks. Never substitute
resolved-only mean reward for complete accuracy.

## Model clients

`config.yaml` uses Gym's standard `vllm_model` for the frozen seeded adaptive
schedule. Select it with `--model-type vllm_model`, just like other benchmarks.
The driver supplies each seed through the client's existing `metadata.extra_body`
interface. Configure a reasoning effort through `chat_template_kwargs`, or through
`extra_body` for an endpoint that refuses that field; reasoning
stays in Responses reasoning items, separate from the final answer.

The `single_agent_turn_legacy` Environment Server accepts the existing flat rows
and runs the typed Resources and agent-session lifecycle. It grants no tools,
keeps `execute_tools: false`, skips inline verification, and closes both sessions
after each attempt. The adaptive driver selects the first complete answer and
judges it separately.

This profile pins the policy client to one upstream attempt, disables the agent's
model retries and both output-budget refitting options, and rejects sampling
overrides. The collector does not replay a disconnected `/run`. A policy call that
the endpoint answered with HTTP 408 or 5xx is a used attempt: its receipt records the
status, the task advances to its next scheduled attempt and the run continues. Nothing
is sent again, and a task that completes no later attempt stays unscored.
`raw_receipt.yaml`'s transport advances the same way after HTTP 429 or 5xx, once its
three tries are spent. The driver logs a warning for each attempt lost this way, and the
summary counts them (`endpoint_error_attempts`, `endpoint_error_tasks`), so a run shows
how many of its tasks were judged on a later attempt or left unscored for the endpoint's
errors. A gateway that answers HTTP 408 or 504 when a generation outlasts its timeout
takes those attempts from the longest answers: set that timeout, and the policy client's,
above the longest generation the schedule allows, and treat a run with many lost
attempts as an endpoint problem, not as the model's result. When the endpoint's errors
use up every attempt of one task, the driver takes the endpoint to be down: that task
stays unscored, tasks already running settle, no further task is started and the run
fails, so a resume once the endpoint serves again takes the remaining tasks. An outage
therefore leaves at most twice the run's concurrency in unscored tasks in each run or
resume that meets it: the tasks that had already used an attempt when it began, and the
tasks running when it is detected. A task whose every attempt outlasts a gateway's
timeout stops the run the same way: raise the timeout, then resume. Any other policy
dispatch with no observed response requires reconciliation before resume; it cannot
advance the schedule or generate another answer automatically.

The full Responses output, including token IDs and log probabilities when enabled
by the model server, passes unchanged through verification and saved rollouts.
Only a separate copy is projected for judging. These are explicitly marked Gym
Responses receipts, not raw upstream HTTP receipts. Model-call and token capture
remain owned by the standard client. This changes delivery transport and its
proof format; it is not a claim of historical score reproduction. Transport failures with no Responses delivery
and no HTTP 408 or 5xx answer from the endpoint
remain uncertain and require reconciliation; the driver does not resend them.

`native.yaml` uses ordinary single-turn Gym collection and any compatible standard
model client, including `openai_model`. It does not implement the seeded adaptive
schedule: a native Responses provider without seed support cannot reproduce that
protocol. Select the model client and its normal settings in the usual Gym way.
Client interoperability does not authorize training on this evaluation-only data.

`raw_receipt.yaml` retains the former `agentic_if_text` configuration for the raw
streaming transport. Existing EFB pins and historical run directories retain their
original runtime, configuration and receipt format. Start a new run directory for
this refactor; do not migrate journals between profiles or runtime revisions.

## Run

Replace these placeholders with approved values supplied through private channels:

```bash
export MLFLOW_TRACKING_URI=https://your-approved-registry.example/api/v4/projects/PROJECT_ID/ml/mlflow
export AGENTIC_IF_POLICY_BASE_URL=https://your-approved-provider/v1
export AGENTIC_IF_POLICY_MODEL=your-policy-model
export AGENTIC_IF_JUDGE_ENDPOINT=https://your-approved-judge.example/v1/chat/completions
export AGENTIC_IF_JUDGE_MODEL=your-approved-judge-model
# Supply AGENTIC_IF_POLICY_API_KEY, AGENTIC_IF_JUDGE_API_KEY and registry token securely.
export AGENTIC_IF_RECEIPT_DIR=/private/agentic-if/run-01/receipts

gym eval prepare --benchmark agentic_if_realworld
gym env validate agentic_if_realworld
gym env test agentic_if_realworld
gym eval run --benchmark agentic_if_realworld --model-type vllm_model --split benchmark --num-repeats 1 \
  ++policy_base_url=$AGENTIC_IF_POLICY_BASE_URL ++policy_model_name=$AGENTIC_IF_POLICY_MODEL \
  ++policy_api_key='${oc.env:AGENTIC_IF_POLICY_API_KEY}' \
  --concurrency 1 --output /private/agentic-if/run-01/rollouts.jsonl \
  ++observability_enabled=true ++model_call_capture_dir=/private/agentic-if/run-01/captures
```

Repeat the final command with `--resume` and the same paths to resume generation
and judging independently. Preserve saved response hashes and receipts.
`--concurrency N` runs up to N tasks at once, each with its own journal. A returned incomplete Responses delivery advances the bounded schedule.
So does a policy call the endpoint answered with HTTP 408 or 5xx; a task that loses every
attempt this way stops the admission of further tasks until a resume. Any other failed
agent/model call without a response has an uncertain dispatch outcome: preserve
its receipt and reconcile it before resume. There is no automatic regeneration
of a saved complete answer. The older SSE-specific transport and connection
recovery behavior applies only to `raw_receipt.yaml`.

### Private YAML configuration

Use the same model settings as other Gym benchmarks. Save credentials and a run
configuration outside Git, for example `/private/agentic-if/run-01/config.yaml`:

```yaml
policy_base_url: https://your-approved-provider/v1
policy_model_name: your-policy-model
policy_api_key: ${oc.env:AGENTIC_IF_POLICY_API_KEY}
policy_model:
  responses_api_models:
    vllm_model:
      # Enable only when the serving engine supplies validated token information.
      return_token_id_information: true
agentic_if_realworld_resources:
  resources_servers:
    agentic_if_realworld:
      judge_endpoint: https://your-approved-judge.example/v1/chat/completions
      judge_model: your-approved-judge-model
      receipt_dir: /private/agentic-if/run-01/receipts
```

Compose it after the benchmark configuration:

```bash
gym eval run --config benchmarks/agentic_if_realworld/config.yaml --model-type vllm_model \
  --config /private/agentic-if/run-01/config.yaml --split benchmark \
  --num-repeats 1 --concurrency 1 --output /private/agentic-if/run-01/rollouts.jsonl \
  ++observability_enabled=true ++model_call_capture_dir=/private/agentic-if/run-01/captures
```

Keep credentials in the process environment. Preparation still reads
`MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_TOKEN`, `AGENTIC_IF_DATA_DIR`,
`AGENTIC_IF_PREPARED_PATH` and `AGENTIC_IF_SYNTHETIC` from the environment;
the run override file does not configure the preparation subprocess. Retain the
same data paths for preparation and execution. Resume with the same YAML and
paths plus `--resume`; changing settings requires a new run directory.

For a platform deployment, pin the approved merged Gym commit and keep model-call
capture on. Resolve credentials securely on the compute node. Keep exact platform
bindings and access instructions in private configuration. Agree the reference
score, tolerance, runtime and coverage/health gates with the platform owner;
synthetic tests are not certification evidence.

The `agentic_if_realworld/native` profile retains the stock Gym model server,
agent, collector and response/reward interface. It is a distinct run protocol,
without the adaptive recovery schedule. No trainer or training-data authorization
is supplied. Native saved responses can use
`resources_servers/agentic_if_realworld/configs/reverify_native.yaml` for Gym
reverification without policy generation.
For a local native run, also save a redacted config using `gym env resolve` with
the same config and overrides, or use `gym eval submit`, which saves the config
and job record. Keep all native outputs, captures and judge receipts outside Git.

To recompute metrics from saved adaptive rollouts without policy or judge calls,
start the native profile's servers with the same private dataset configuration,
then aggregate through its standard environment route:

```bash
gym env start --config benchmarks/agentic_if_realworld/native.yaml --model-type vllm_model \
  --model policy --model-url http://localhost:8000/v1
# In another terminal with the same private data/judge environment:
gym eval aggregate --config benchmarks/agentic_if_realworld/native.yaml \
  --config responses_api_models/vllm_model/configs/vllm_model.yaml \
  --input-glob /private/agentic-if/run-01/rollouts.jsonl \
  --output /private/agentic-if/run-01/rollouts.jsonl \
  ++policy_model_name=policy ++policy_base_url=http://localhost:8000/v1
```

Aggregation reads saved results only. Keep the judge configuration available for
server startup validation. The stock model config satisfies Gym's reference
validation; aggregation never calls its placeholder endpoint. The adaptive profile's legacy relay remains unchanged;
use the native profile above for the standalone aggregation command.

## Architecture review

The [Gym benchmark guide](https://docs.nvidia.com/nemo/gym/latest/contribute/environments/adding-a-benchmark)
supports external rollout drivers. The documented `gym eval run` command already
uses this supported hook and the standard SimpleAgent for generation. The hook
handles adaptive delivery selection, independent judging and saved-run accounting;
it does not replace the CLI entrypoint. The adaptive driver now consumes standard Responses deliveries; it has no dependency
on the recorded streaming model adapter. Stock repeat/resume alone does not
preserve the frozen first-complete schedule and independent judge recovery. The stock native profile is a separate protocol.
`app.py` delegates scoring to the verifier module. Verifier semantic metadata is
checked against the frozen dataset; extra Gym trajectory/row fields pass through
the transport model. Maintainers should confirm that metadata contract and the
applicable conformance registry/probes before platform acceptance.

The two Python files in `benchmark/policy/` are frozen source artifacts:
`validate_response_judge.py` and `test_contract.py`. Only those files are excluded
from automatic lint/format edits, which would change their recorded hashes.
`test_frozen_assets_are_unchanged` checks their original bodies; the surrounding
runtime and other policy-directory files use the normal repository checks.
Their headers record the [frozen source provenance](validation.md#frozen-code-provenance),
original filenames and Apache-2.0 license. Packaging headers are checked exactly
and removed only for the original-body hash comparison.

## Synthetic smoke without registry credentials or paid inference

Use a new private directory outside Git. If the ignored `data/` directory symlink
already points to another run, inspect and deliberately unlink that symlink first.

```bash
export AGENTIC_IF_DATA_DIR=/private/agentic-if/smoke/data
export AGENTIC_IF_PREPARED_PATH=/private/agentic-if/smoke/prepared.jsonl
export AGENTIC_IF_RECEIPT_DIR=/private/agentic-if/smoke/receipts
export AGENTIC_IF_SYNTHETIC=1
export AGENTIC_IF_POLICY_MODEL=synthetic-policy
export AGENTIC_IF_JUDGE_MODEL=synthetic-judge
export AGENTIC_IF_POLICY_BASE_URL=http://127.0.0.1:19291/v1
export AGENTIC_IF_JUDGE_ENDPOINT=$AGENTIC_IF_POLICY_BASE_URL/chat/completions
export AGENTIC_IF_POLICY_API_KEY=synthetic
export AGENTIC_IF_JUDGE_API_KEY=synthetic
python -c 'import os; from pathlib import Path; from resources_servers.agentic_if_realworld.benchmark.synthetic import create; create(Path(os.environ["AGENTIC_IF_DATA_DIR"]))'
python -m resources_servers.agentic_if_realworld.benchmark.mock_endpoint &
MOCK_PID=$!
trap 'kill "$MOCK_PID"' EXIT

gym eval prepare --benchmark agentic_if_realworld
gym env validate agentic_if_realworld
gym env test agentic_if_realworld
gym eval run --benchmark agentic_if_realworld --model-type vllm_model --split benchmark --limit 1 \
  ++policy_base_url=$AGENTIC_IF_POLICY_BASE_URL ++policy_model_name=$AGENTIC_IF_POLICY_MODEL \
  ++policy_api_key='${oc.env:AGENTIC_IF_POLICY_API_KEY}' \
  --num-repeats 1 --concurrency 1 --output /private/agentic-if/smoke/rollouts.jsonl \
  ++observability_enabled=true ++model_call_capture_dir=/private/agentic-if/smoke/captures \
  ++overwrite_metrics_conflicts=true
gym eval health-check /private/agentic-if/smoke
python scripts/inspect_harness_conformance.py --bundle /private/agentic-if/smoke/rollouts.jsonl \
  --no-tools --output /private/agentic-if/smoke/evidence
```

Run component tests with `python -m pytest resources_servers/agentic_if_realworld/tests`.
The synthetic command refreshes Gym's ignored input-metrics cache when switching
between the one-task and five-task fixtures. Frozen real-data hashes are still
checked independently; this flag does not change the dataset or scoring policy.
These exercise the production verifier, cache concurrency, recovery, frozen policy,
private registry integrity and blocked external destinations. They use synthetic
fixtures only. Inspect `quality_summary.json` and trajectory evidence as well as
the exit status. A full paid benchmark and a new reference score are separate
validation steps; no such result is claimed by the synthetic smoke.
The evidence check uses `--no-tools` because this benchmark never executes tools;
embedded historical tool definitions remain plain input text.

Public CI also runs the Resources Server's legacy data validator. Its five
independent synthetic tasks and recorded rollouts are documented in the
[server README](../../resources_servers/agentic_if_realworld/README.md#public-ci-examples).
They are separate from the 969 private tasks and need no registry or inference
credentials. Only the three named example artifacts are allowed through Git's
data ignore rules.
