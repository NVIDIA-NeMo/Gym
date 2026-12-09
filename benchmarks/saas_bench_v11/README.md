# SaaS Bench v1.1 with wrapper harness v2

This integration accepts **flat Gym JSONL and typed episode requests** through
the dedicated `environment_servers/saas_bench` environment server. It seeds an
agent session, activates `/v1/responses`, and closes the session before the GRPO
judge runs. The v1.1 agent exposes no deprecated `/run` endpoint. The v1.0
integration from [PR5969](https://github.com/NVIDIA-NeMo/Gym/pull/5969) retains
its existing compatibility path.
Applications run in node-local Enroot containers within a Slurm allocation.
No OpenSandbox service or Harbor task folders are required.

The OpenCode launcher delegates once to a complete Browser-Use episode through
MCP. Browser-Use owns the policy conversation, screenshots and browser actions.
Gym receives every policy model request and records the serving response.
The isolated episode worker owns app startup, its slot and cleanup, including
cancellation. Evaluation grades the final app state before cleanup. GRPO instead
runs the frozen-rubric LLM judge against saved rollout evidence after cleanup.
The GRPO judge does not query the collected app-state API adapters.

The agent and environment servers must share the configured `output_root` and
capture directory; deploy both on the same Gym worker or mount the same storage.
The agent returns policy output through Responses; the environment reads the
worker's saved result and then performs final reward projection. Session close
cancels unfinished worker execution and waits for cleanup. Partial-rollout
checkpoints restart this custom protocol rather than resuming a browser process.

The session migration requires fresh real-model evaluation and GRPO validation.
Historical smoke results below qualify the earlier execution path, not this
migration. The PR remains a draft until the new path is qualified.

For the current ARM smoke procedure, see [evaluation and async qualification](qualification.md).

For another cluster, use the [GRPO agent handoff](grpo-agent-handoff.md) and
[separate pilot38 dataset/preparation handoff](grpo-dataset-handoff.md). The
pilot dataset is distributed as a checksummed S3 asset, outside the Git tree.

## Wrapper harness v2

Version `wrapper-2.0.0` (Gym identity `opencode-browser-use-mcp-2.0.0`) retains
OpenCode 1.17.11 delegating once through MCP and upgrades Browser-Use to 0.13.8.
The default `teammate` evaluation profile uses 65536 context, 4096 output tokens
including reasoning, temperature 0.2, frequency penalty 0.3 and no explicit top-p.
Its operating instructions match the teammate reference. Browser-Use owns
compaction (40000 history characters, 25-step cadence, six recent items and
6000-character summaries). Install `runtime-image/requirements-worker-v11.txt`;
the child refuses Browser-Use 0.13.7 rather than silently changing behavior.

`max_steps` caps both requested action entries and model steps. A bundled action
list can cross the action cap on its final step, matching the reference's
step-end accounting. The four-repeat watchdog and SDG DOM recovery are off.
Evaluation permits one raw parser refetch after malformed output; output-token
limits and provider failures do not trigger this refetch. API-forced JSON-schema
decoding stays off. Output decoration normalization remains the existing strict
parser, rather than the teammate's more permissive text extraction/action rewrite.
Qualified isolated Chromium startup and exact local-origin checks remain in place.
This is an alignment of behavior, not a claim of byte-identical teammate execution.

A confirmed model stop is `incomplete` with an explicit termination and model
attribution. MCP reports that the one actor invocation finished; it does not claim
task success. Evaluation runs the unchanged task verifier against live state
**before cleanup**, retaining measured zero or partial credit. Unknown runtime,
app, provider, delegation, cancellation and verifier faults remain unscored;
401/403/429/5xx responses never become measured model zeros. Typed model request
rejections 400/413/422 proceed to verification, consistent with Gym's policy.

GRPO uses the same action accounting and gradeable model-stop contract, but scores
saved evidence with the configured frozen-rubric judge. Framework temperature=1,
top_p=1, capture-bound response identities, no parser regeneration, no SDK retries,
and no compaction/history rewriting remain required. A pending, failed or missing
judge/capture is masked, including after a model stop. Evaluation and GRPO therefore
share the harness protocol with explicitly different sampling/capture profiles.

This is a behavior-changing release: prepare fresh bundles and datasets. Historical
wrapper-1.0.1 results stay unchanged and must not be relabeled as v2. The alignment
reference is `ads/cua_projects` fe5833b7609d5beebba945db59ce10839a952c9f,
which pins official SaaS-Bench aaa042140b585f80ad531bc8c9af296581426873.
Tasks, graders and app payloads retain the existing v1.1 pins in this PR.

## Configuration presets

| Purpose | Profile | Config | Actor context / output | Actor compaction |
|---|---|---|---|---|
| Evaluation | teammate (default) | `benchmarks/saas_bench_v11/config.yaml` | 65536 / 4096 | Browser-Use SDK defaults |
| Evaluation | legacy | `benchmarks/saas_bench_v11/legacy.yaml` | 65536 / 16384 | Named evaluation policy |
| Evaluation | experimental | `benchmarks/saas_bench_v11/experimental.yaml` | 131072 / 32768 | Named evaluation policy |
| GRPO | legacy | `responses_api_agents/saas_bench_agent/configs/saas_v11_grpo.yaml` | 65536 / 16384 | Off |
| GRPO | experimental | `responses_api_agents/saas_bench_agent/configs/saas_v11_grpo_experimental.yaml` | 131072 / 32768 | Off |

The launcher always uses 65536 context / 16384 output with reasoning,
compaction and pruning off. Actor reasoning is on. GRPO also disables pruning,
history trimming, context recovery and actor SDK retries. Framework sampling
must be temperature 1, top-p 1, with an output cap at least the actor output
budget; the gateway refuses mismatched calls. Use the same context/output caps
in the serving engine and learner. These presets do not change NeMo-RL source.

Evaluation retains the named compaction policies: legacy triggers at 40000
history characters and caps visible summaries at 6000 characters; experimental
triggers at an estimated 65536 prompt tokens and caps visible summaries at 16384
tokens. Both allow 16384 generated summary tokens including reasoning, retain
six recent items and use a 25-step cadence. The prompt estimate includes an
8192-token image/template/state reserve. Complete leading reasoning is removed
before visible-size checks; empty, malformed, incomplete and capped summaries
preserve the existing memory and history. Evaluation preserves unrelated SDK
retry settings.

## External inputs and preparation

Supply the official pinned v1.1 task-data tree, application `.sqsh` files and
`image-map.json`, the raw-image directory used by the Enroot transport, browser
runtime, and model endpoint separately. `benchmark_v11/` ships runtime code and
manifests; it contains no evaluation descriptions, custom training tasks,
checkpoints or credentials. Preparation fully hashes all 31 mapped images
covering 23 apps, verifies code/data, and publishes a fresh bundle. Workers
recheck source hashes, image-map identity and image size/mtime before app startup.

Run from the Gym checkout, using fresh paths on project storage:

```bash
python -m benchmarks.saas_bench_v11.prepare \
  --data-dir "$SAAS_V11_RELEASE_DATA" \
  --image-dir "$SAAS_BENCH_APP_IMAGES" \
  --raw-images-dir "$SAAS_V11_RAW_IMAGES" \
  --bundle-root "$SAAS_BENCH_V11_RUNTIME" \
  --output-fpath "$SAAS_BENCH_V11_DATASET"
```

The complete evaluation inventory must contain 106 tasks. `--task-selector`
can select task IDs or categories for qualification. Preparation refuses existing
bundles/output files rather than editing a prior campaign.

For GRPO, supply separate task folders with `description.md`, `meta.json` and any
referenced inputs. Task-specific `verify.py` is optional because the reward comes
from the frozen rubric. Preserve relative input paths in metadata and the task
folder basename; preparation does not rewrite task contents or rubric hashes.

```bash
python -m benchmarks.saas_bench_v11.prepare \
  --data-dir "$SAAS_V11_RELEASE_DATA" \
  --image-dir "$SAAS_BENCH_APP_IMAGES" \
  --raw-images-dir "$SAAS_V11_RAW_IMAGES" \
  --bundle-root "$SAAS_BENCH_V11_RUNTIME" \
  --output-fpath "$SAAS_GRPO_DATASET" \
  --purpose grpo --training-tasks "$SAAS_GRPO_TASK_SOURCE"
```

Set `SAAS_GRPO_TASKS_DIR` to that source folder's basename. Training rows use the
same `responses_create_params` and `verifier_metadata` shape as evaluation,
with explicit `benchmark_version`, `purpose`, harness identity and task-source
hash. Evaluation rows cannot be submitted to a GRPO-configured agent.

## Slurm runtime

Retain the site's Slurm/Enroot job launcher. The existing
[image builder, worker requirements and helper provisioner](../../responses_api_agents/saas_bench_agent/runtime-image/)
provide the runtime prerequisites from PR5969. Inside each allocation, configure:

- `SAAS_BENCH_V11_RUNTIME`, `SAAS_BENCH_V11_DATASET` and a fresh
  `SAAS_BENCH_RUN_ROOT`; keep `SAAS_BENCH_CACHE_ROOT` on project storage.
- `SAAS_BENCH_WORKER_PYTHON`: Python environment with Browser-Use 0.13.8 and the
  MCP/browser dependencies. `SAAS_BENCH_OPENCODE`: OpenCode executable 1.17.11.
- `SAAS_BENCH_APP_IMAGES`, `SAAS_BENCH_ENROOT_HELPERS` (including static BusyBox),
  optional `SAAS_BENCH_ENROOT_PLATFORM_ROOT`, `SAAS_BENCH_CHROMIUM`,
  `SAAS_BENCH_BROWSER_LIBS` and `PLAYWRIGHT_BROWSERS_PATH`.
- `SAAS_BENCH_POLICY_BASE_URL`, `SAAS_BENCH_POLICY_MODEL` and optional
  `SAAS_BENCH_MODEL_API_KEY`. Evaluation's task graders additionally require
  their configured `LLM_BASE_URL` or `MINDRA_BASE_URL` judge endpoint.

Compose the selected preset with the site's model/server/Slurm configuration
using Gym's standard config loader. Start the servers and submit the prepared
rows through `saas_bench_environment_server`. The existing SaaS evaluation
presets and default agent entrypoint remain compatible.

For GRPO also set `SAAS_GRPO_DATASET`,
`SAAS_GRPO_TASKS_DIR`, `SAAS_GRPO_CAPTURE_ROOT`, `SAAS_GRPO_RUBRIC_MANIFEST` and
`SAAS_GRPO_JUDGE_CONFIG`; optionally reference a read-only
`SAAS_GRPO_JUDGE_SECRET_FILE`. A rubric-manifest entry contains its `path`,
`sha256` and matching task `source_sha256`. Private rubrics, judge settings and
capture-store paths are removed from worker configuration; judge credentials
are removed from its environment. Keep all supplied secrets outside artifacts.
Set the training dataset license to its actual Gym license value in your site
YAML (for example `Apache 2.0`); the generic preset uses `TBD` because custom
training data is supplied separately. This is the existing trusted-code Slurm runtime, not a credential-isolating
sandbox for adversarial host code.

## GRPO reward and capture

The judge scores saved model-call journals, Browser-Use steps and screenshots
against a frozen task-specific rubric. Legitimate zero and fractional rewards
remain unmasked. Unavailable judgments, malformed/provider failures, missing
captures and mismatched inner response witnesses are masked. Judge artifacts
are retained beside the saved episode; retries do not regenerate the actor.

The gateway retains the original and served completion representations, role,
rollout ID and framework sampling. Inner HTTP witnesses must match served
response IDs, content and tool IDs. Returned training selections include only
Browser-Use actor calls and their terminal response; launcher calls are excluded.
Gym owns token IDs, log probabilities and image tensors; this adapter does not
retokenize outputs or reconstruct log probabilities. New screenshots and prompt
changes are represented as separate captured model requests.

Historical official-branch smoke references used sync 8 nodes / async 16 nodes,
4 prompts × 2 generations, global batch 8, microbatch 1, six actor steps and
learning rate 1e-6. They used a different environment/profile and do **not**
qualify these presets. A site run package must additionally supply the requested
NeMo-RL revision, checkpoint, dataset, API settings, placement and serving/learner
budgets. Earlier smokes required a separate Megatron Bridge vision
`cu_seqlens` device correction; this Gym contribution does not include or
supersede that dependency. Sync and async use the same Gym episode contract;
optimizer/refit qualification of this exact package remains pending.

## Provenance and qualification

`responses_api_agents/saas_bench_agent/benchmark_v11/runtime-manifest.json`
records each shipped code file, source and SHA. `task-data-manifest.json` pins
external data; `image-map.json` pins the application release. Preserve the
included Apache-2.0 and CC-BY-4.0 notices. NVIDIA adaptations include eleven
benchmark graders and profile/first-response corrections; do not claim byte
identity with unmodified upstream graders or corrected historical scores.

The integration is under qualification. Unit tests and bundle checks are not
model-rollout or GRPO-training qualification. Record fresh exact-source model
rollouts for all four presets and official-branch capture/optimizer evidence
before marking the PR ready for review. Existing frozen campaigns are untouched.

The December 8 review fixes require a freshly prepared runtime bundle. Verifier
credit now requires exactly one valid score summary; ordinary failed task checks
retain their measured partial score unless separate runtime or judge evidence
makes grading unavailable. Browser-state failures and runs without policy
activity are unavailable for scoring. Cancellation keeps wrapper-owned browser
cleanup, and fallback Enroot removal restores the worker's recorded storage
directories and retains its journal when removal fails.

Software-025 has one scoring correction: a SQL NULL in `Captured At` now fails
the required-date check. A previously credited blank date loses that check's
point; valid matching dates keep their credit. The required date, point weight,
task inputs and other checks are unchanged. SQL regression cases cover blank,
wrong and matching dates. Historical scores have not been recomputed, and these
review fixes have not yet received fresh model-rollout or optimizer qualification.

Preparation also rejects malformed or incomplete task declarations and requires
the deployed image map's unique tags and SHA256 image IDs, in addition to the
pinned image bytes. The deployed image directory supplies that complete runtime
map; the shipped `benchmark_v11/image-map.json` pins the image content hashes.
The Browser-Use worker requirements include the image
builder's PDF dependency. Served model-call records bind to their actual model
outputs, including initial navigation and parsing retries; unattributed calls
remain in the top-level ledger rather than being assigned by history position.

The `grpo/sync.yaml` and `grpo/async.yaml` templates target the official
`nt4-posttraining` revision `1c53d377725981b969e6fbd0da24eba4d92bd261`.
They select experimental actor budgets by default and retain the full-batch
admission guard. In an already provisioned Slurm/Ray allocation, use the official
runner with the selected absolute config path:

```bash
cd "$NEMO_RL_ROOT"
python examples/run_grpo_single_controller.py \
  --config "$NEMO_GYM_ROOT/benchmarks/saas_bench_v11/grpo/sync.yaml"
```

The async template uses `ready_first` admission with at most one policy version
of staleness. The sync template uses ordered admission with zero lookahead.
Supply `NEMO_RL_ROOT`, `NEMO_GYM_ROOT`, `SAAS_GRPO_MODEL`,
`SAAS_GRPO_NATIVE_CHECKPOINT`, `SAAS_GRPO_RUN` and the Gym variables above.
The model/checkpoint must correspond. For the legacy profile, compose the legacy
Gym GRPO preset and change **all three** budgets together: policy context to
65536, generation output to 16384, and Gym `policy_max_input_tokens` to 65536.
Keep the site's checked container, Bridge dependency correction, Ray/Slurm
bootstrap, cache relocation and GPU-idle guard. These templates do not submit
jobs or provision that site infrastructure.
