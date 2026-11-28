# Toolathlon-Verified

[Toolathlon](https://github.com/hkust-nlp/Toolathlon) measures long-horizon tool use: 108 tasks that act on local
files and on real services (Google Workspace and Cloud, GitHub, Notion, Hugging Face, W&B, Snowflake and others)
through 33 MCP servers. Each task's own evaluation script checks the resulting workspace and account state.

- Integration profile: `custom-gym-verifier`
- Scorer: [`resources_servers/toolathlon_verified`](../../resources_servers/toolathlon_verified/README.md), which
  runs each rollout in its own task container
- Agent: `simple_agent`, 100 model calls per task
- Source: `hkust-nlp/Toolathlon` at commit `9be8d8fe07a497b18ee61e3f2ae694e9797f39eb`
- Reward: 1 when the task's evaluation script passes, else 0. Headline metric: `toolathlon_verified/pass_rate`
- License: the upstream repository has no license file, so Gym ships none of its tasks, prompts, tool
  descriptions or code. `prepare.py` builds the rows on your machine from your own checkout.

## Status

Experimental. Smoke rollouts have run end to end on the enroot provider: three tasks that need no external
account and one Google Cloud task, each graded by its own evaluation script. No score has been compared with the
upstream harness yet, so do not report numbers from it as Toolathlon results.

## What you need

| Item | Notes |
|---|---|
| A Toolathlon checkout at the pinned commit | Its `configs/` folder is the run's account set. Fill it in as the upstream README describes (`configs/token_key_session.py`, the Google OAuth and service-account files, `configs/global_configs.py`). |
| The Toolathlon task image | Upstream publishes `lockon0927/toolathlon-task-image:1016beta` for amd64. For the enroot provider pass a `.sqsh` file. |
| A sandbox provider that runs that image with root in the container | Run so far: enroot with `create.remap_root: true`. |
| Outbound internet from the task container | The MCP servers call the real services. |
| A model endpoint with tool calling | The upstream settings are up to 65,536 output tokens per call and parallel tool calls. |

Credentials stay in the checkout. Gym reads the folder's path from config, copies the folder into each task
container, and never writes a credential to a rollout or a log of its own.

## Prepare

```bash
export TOOLATHLON_CHECKOUT=/path/to/Toolathlon

# 1. Capture the tool catalog from the task image (about 5 minutes; starts one container).
python resources_servers/toolathlon_verified/export_tool_catalog.py \
    --checkout "$TOOLATHLON_CHECKOUT" --image /path/to/toolathlon-task-image.sqsh \
    --sandbox-config /path/to/sandbox-provider.yaml

# 2. Build the rows.
python benchmarks/toolathlon_verified/prepare.py
```

The catalog (`data/tool_catalog.json`) lists every MCP server's tools as the model sees them. A server that does
not connect on your host is reported, and the tasks that need it are left out of the rows.

`prepare.py` writes `data/toolathlon_verified_benchmark.jsonl` and prints every task it leaves out with the
reason. Which tasks it prepares:

| Rows | How | Use |
|---|---|---|
| 73 tasks | Default | Tasks that need no service beside the task container. |
| 108 tasks | `TOOLATHLON_INCLUDE_LOCAL_SERVICE_TASKS=1` | Adds the 35 tasks that need a mail server, Canvas, WooCommerce or Kubernetes, which the upstream harness deploys with Docker. Not run through Gym yet. |
| A subset | `TOOLATHLON_TASKS=<file>`, one task name per line | A smoke subset, for example the tasks that need no external account. |

Report 73-task and 108-task results separately; they are different benchmarks.

## Run

Put the settings in `env.yaml` (or pass them as `+key=value`):

```yaml
toolathlon_checkout: /path/to/Toolathlon
toolathlon_task_image: /path/to/toolathlon-task-image.sqsh
# Optional: a directory on a filesystem shared by every run that uses this account set.
toolathlon_account_lock_dir: /shared/toolathlon-locks
policy_base_url: https://your-endpoint/v1
policy_api_key: ...
policy_model_name: your-model
```

```bash
ENROOT_MOUNT_HOME=no gym eval run --benchmark toolathlon_verified --model-type vllm_model \
    --config nemo_gym/sandbox/providers/enroot/configs/enroot.yaml \
    ++sandbox.enroot.create.remap_root=true \
    --split benchmark --limit 3 --num-repeats 1 --max-output-tokens 65536 \
    --output results/toolathlon_verified_smoke/rollouts.jsonl
```

`ENROOT_MOUNT_HOME=no` keeps your home directory out of the task containers. Rollout concurrency is bounded by
`max_active_sandboxes` (default 8) in `resources_servers/toolathlon_verified/configs/toolathlon_verified.yaml`.

Before a run, check the account set, because its failures otherwise surface as masked rollouts hours later:
refresh the Google OAuth token (it expires after about 7 days while the OAuth app is in testing mode), confirm
the web-search key has credits, and confirm the model endpoint answers.

## Reading the result

- `toolathlon_verified/pass_rate` covers unmasked rollouts only. Read it with `coverage/masked_rollouts` and
  the `failure_kind` of the masked rows: a run with many masked rollouts measured the accounts, not the model.
- A model that overflows its context window fails the rollout, and that row is absent from the pass rate. Count
  those failures before comparing with the upstream harness, whose context tools let the model continue.
- Run-to-run variance is large on this benchmark. Use the mean of at least three runs for a decision.

## Known gaps

- No parity run against the upstream harness yet.
- The context tools of the upstream scaffold (`manage_context`, `history`, `handle_overlong_tool_outputs`) are
  not offered; see the resources server README.
- The 35 local-service tasks need those services deployed for the task container. Gym does not deploy them.
- There is no preflight command; the account checks above are manual.
- `gym env publish` refuses the manifest's `licensing: unknown`, which stays until upstream states a license.
- Nothing limits the request rate of a shared account across runs.
