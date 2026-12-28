# SaaS Bench v1.1 with OpenCode and Browser-Use

This benchmark uses Gym's existing `single_agent_turn_legacy` environment server
for flat JSONL tasks. It seeds the SaaS agent session, activates Responses, closes
the harness, and asks the SaaS resources server to verify the returned evidence.
There is no benchmark-specific environment server and the v1.1 agent exposes no
deprecated `/run` endpoint. The v1.0 compatibility path remains available.

OpenCode 1.17.11 delegates once through MCP to Browser-Use 0.13.8, which owns
the policy conversation, screenshots and browser actions. The isolated worker
owns node-local Enroot applications and cleanup. Evaluation verifies live state
before cleanup. GRPO judges saved actor evidence after the session closes.
Applications and task/rubric assets are external to Git. No OpenSandbox service
or Harbor task folders are required. See [vendoring](../../responses_api_agents/saas_bench_agent/benchmark_v11/VENDORING.md)
for source revisions and licenses.

## Runtime and asset preparation

Install the pinned OpenCode executable and a matching Chromium build. Install
`responses_api_agents/saas_bench_agent/runtime-image/requirements-worker-v11.txt`
in a separate Python worker environment; it includes PyYAML and PyMuPDF.
Build the optional worker image with its matching requirements file.
Provision the official v1.1 task data and pinned squashfs image release using
`benchmark_v11/task-data-manifest.json` and `benchmark_v11/image-map.json`.
The actual runtime image map must include unique tags, SHA256 image identities,
size, checksum, matching `mtime_ns`, and `allow_pristine_verification: true`.
Squashfs files must be read-only and stay immutable during a run.

Prepare a fresh bundle and JSONL:

```bash
python -m benchmarks.saas_bench_v11.prepare \
  --data-dir "$SAAS_BENCH_TASK_DATA" \
  --image-dir "$SAAS_BENCH_APP_IMAGES" \
  --raw-images-dir "$SAAS_BENCH_RAW_IMAGES" \
  --bundle-root "$SAAS_BENCH_V11_RUNTIME" \
  --output-fpath "$SAAS_BENCH_V11_DATASET"
```

Preparation checks all official task declarations and image hashes. Rows carry
a durable `task_id`, `verifier_metadata`, and the `agent` participant's context,
so standard session orchestration can seed the harness. Custom training tasks
remain separate from the 106 official evaluation tasks.

## Evaluation configuration

Set these externally; keep credentials out of committed YAML:

- `SAAS_BENCH_V11_RUNTIME`, `SAAS_BENCH_V11_DATASET`, `SAAS_BENCH_RUN_ROOT`.
- `SAAS_BENCH_APP_IMAGES`, `SAAS_BENCH_ENROOT_HELPERS`,
  `SAAS_BENCH_CACHE_ROOT`, and `SAAS_BENCH_WORKER_PYTHON`.
- `SAAS_BENCH_POLICY_BASE_URL`, `SAAS_BENCH_POLICY_MODEL`, and optional
  `SAAS_BENCH_MODEL_API_KEY`.
- **`JUDGE_MODEL`, `JUDGE_BASE_URL`, `JUDGE_API_KEY`**, each non-blank. The
  evaluation judge must accept images. Keep all three fixed across compared runs;
  they are independent of the policy model. For a keyless local judge, use a
  non-empty placeholder key. Missing judge settings are rejected before an episode.
- Optional `SAAS_BENCH_OPENCODE`, `SAAS_BENCH_CHROMIUM`,
  `SAAS_BENCH_ENROOT_PLATFORM_ROOT`, `SAAS_BENCH_BROWSER_LIBS`, and
  `PLAYWRIGHT_BROWSERS_PATH`. Runtime directories must fit node-local socket limits.

Use `benchmarks/saas_bench_v11/config.yaml` through Gym's normal environment
start, validate and evaluation commands. Use `legacy.yaml` or `experimental.yaml`
for the alternative named token budgets. The model gateway is a separate
`saas_v11_policy_model` copy; other agents retain the ordinary `policy_model`.

| Profile | Actor context / output tokens | Purpose |
|---|---|---|
| teammate | 65536 / 4096 | Evaluation default |
| legacy | 65536 / 16384 | Evaluation or GRPO |
| experimental | 131072 / 32768 | Evaluation or GRPO |

The launcher uses 65536 / 16384. In release `wrapper-2.0.0`, evaluation permits
Browser-Use compaction; GRPO disables history rewriting and requires framework
temperature 1, top-p 1 and a per-call output cap at least the actor budget.
OpenCode auto-compaction and pruning stay off. `max_steps` limits model steps
and cumulative actions, with step-end accounting for bundled actions. An actor
that reaches its own time budget after policy activity remains gradeable; the
outer episode deadline leaves time for state verification and cleanup.

## GRPO configuration

Use `responses_api_agents/saas_bench_agent/configs/saas_v11_grpo.yaml` or its
experimental variant. Also set `SAAS_GRPO_DATASET`, `SAAS_GRPO_TASKS_DIR`,
`SAAS_GRPO_CAPTURE_ROOT`, `SAAS_GRPO_RUBRIC_MANIFEST`, and `SAAS_GRPO_JUDGE_CONFIG`.
An optional read-only `SAAS_GRPO_JUDGE_SECRET_FILE` is loaded by the verifier,
not the actor worker. The agent, model gateway and verifier must share capture
and evidence storage. Freeze rubric files and their SHA256 manifest.

Model calls go through Gym's capture path. The activation returns only the
captured inner actor calls as training output. Its close receipt supplies a
valid actor-only trajectory in call order. Missing actor capture and unusable
rollouts return retryable dependency failures instead of a successful row with
no training history. Model-caused task failures keep their measured reward.
Judge or verifier outages remain masked with an explicit failure kind. Failed
judge calls are not cached as permanent zero rewards.

Training algorithms, launcher recipes and cluster handoffs belong in NeMo RL;
this repository supplies the environment integration and Gym presets.

## Scoring compatibility and qualification

Software-025 treats NULL Captured At dates as incorrect. Healthcare-045 scores
missing form/spreadsheet entities as failed checkpoints and no longer recurses
while formatting exceptions. Goals and checkpoint weights stay unchanged. These
corrections can change scores relative to the pinned upstream graders; record
the runtime revision and do not relabel historical results. Prepare fresh bundles
after changing any hash-bound runtime or grader.

The shared v1.0 aggregator now computes pass rate from `reward == 1.0`; tool-call
and tool-error totals are emitted only when every input row reports them.

Follow the [qualification procedure](qualification.md) for ten real evaluation
rows and a two-update GRPO smoke. Unit and config tests do not qualify a model
rollout. Record source pins, sample rows, finite rewards/gradients and cleanup
evidence; publish only sanitized evidence.

The evaluation preset has portable local path defaults so catalog and offline
verifier checks can resolve its configuration without cluster credentials. Live
runs still require a prepared bundle, admitted images, installed worker and
Enroot helpers, reachable policy endpoint and all three `JUDGE_*` settings. Set
the `SAAS_BENCH_*` variables above to override the local defaults.
