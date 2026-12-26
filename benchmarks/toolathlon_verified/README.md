# Toolathlon-Verified

[Toolathlon](https://github.com/hkust-nlp/Toolathlon) measures long-horizon tool use: 108 tasks that act on local
files and on real services (Google Workspace and Cloud, GitHub, Notion, Hugging Face, W&B, Snowflake and others)
through 33 MCP servers. Each task's own evaluation script checks the resulting workspace and account state.

- Integration profile: `custom-gym-verifier`
- Scorer: [`resources_servers/toolathlon_verified`](../../resources_servers/toolathlon_verified/README.md), which
  runs each rollout in its own task container
- Agent: `simple_agent`, 100 model calls per task
- Source: `hkust-nlp/Toolathlon` at commit `0a14f4ef43e77f9611ad95bcd88dc5df6fc15c34`
- Reward: 1 when the task's evaluation script passes, else 0. Headline metric: `toolathlon_verified/pass_rate`
- License: MIT, stated by the upstream repository from the pinned commit on. Gym ships none of its tasks,
  prompts, tool descriptions or code: it clones the pinned commit on first use, and `prepare.py` builds the rows
  on your machine from that clone.

## Status

Experimental. One parity run exists, on the 73 default tasks with the enroot provider: three repeats through
Gym and three through the checkout's own harness, with one model, endpoint, checkout and account set.

| | Passes of 73, per repeat | Mean |
|---|---|---|
| Gym | 43, 44, 46 | 44.3 |
| Checkout's harness | 45, 45, 43 | 44.3 |

A Gym repeat and a harness repeat agree on 56 to 62 of the 73 tasks, and two repeats of the same side on 58 to
61. That is one model on one host: rerun the comparison before relying on parity for another model or sandbox
provider.

## What you need

| Item | Notes |
|---|---|
| An account set | A folder with the files the upstream README has you create in `configs/`: `token_key_session.py`, `global_configs.py`, the Google OAuth and service-account files, the Snowflake keys. Gym places them in the `configs/` of every task container. |
| The Toolathlon task image | Upstream publishes `lockon0927/toolathlon-task-image:1016beta` for amd64. For the enroot provider pass a `.sqsh` file. |
| A sandbox provider that runs that image with root in the container | Run so far: enroot with `create.remap_root: true`. |
| Outbound internet from the task container | The MCP servers call the real services. |
| A model endpoint with tool calling | The upstream settings are up to 65,536 output tokens per call and parallel tool calls. |
| `git` and access to github.com on the host | For the first run only, which clones the pinned commit (about 600 MB) into `resources_servers/toolathlon_verified/.toolathlon/`. |

Credentials stay in the account set folder. Gym reads the folder's path from config, copies the folder into each
task container, and never writes a credential to a rollout or a log of its own.

**Your own checkout.** To run a Toolathlon checkout of your own instead of Gym's clone, set `toolathlon_checkout`
(and `TOOLATHLON_CHECKOUT` for `prepare.py`, `--checkout` for the catalog). Without an account set folder, its
`configs/` is the account set. It must be at the pinned commit unless `require_pinned_commit: false`.

**Other architectures.** Upstream ships its GitHub MCP server binary for x86_64 only. On another architecture,
name a build for it under `toolathlon_github_mcp_server_binaries`, keyed by the host's `uname -m`; without one the
GitHub MCP server cannot start. The task image must match the architecture as well.

## Prepare

```bash
# 1. Capture the tool catalog from the task image (about 5 minutes; starts one container).
python resources_servers/toolathlon_verified/export_tool_catalog.py \
    --account-set /path/to/account-set --image /path/to/toolathlon-task-image.sqsh \
    --sandbox-config /path/to/sandbox-provider.yaml

# 2. Build the rows.
python benchmarks/toolathlon_verified/prepare.py
```

The catalog (`data/tool_catalog.json`) lists every MCP server's tools as the model sees them. A server that does
not connect on your host is reported, and the tasks that need it are left out of the rows. A server name in a
task that the checkout has no configuration for is dropped from that task, as the upstream harness does.

`prepare.py` writes `data/toolathlon_verified_benchmark.jsonl` and prints every task it leaves out with the
reason. It refuses a checkout that is not at the pinned commit and a catalog captured at another commit than the
checkout. `TOOLATHLON_ALLOW_OTHER_COMMIT=1` lifts both checks; the rows then record the commit they came from,
and the resources server refuses rows from another commit than its own checkout. Which tasks it prepares:

| Rows | How | Use |
|---|---|---|
| 73 tasks | Default | Tasks that need no service beside the task container. |
| 108 tasks | `TOOLATHLON_INCLUDE_LOCAL_SERVICE_TASKS=1` | Adds the 35 tasks that need a mail server, Canvas, WooCommerce or Kubernetes, which the upstream harness deploys with Docker. Not run through Gym yet. |
| A subset | `TOOLATHLON_TASKS=<file>`, one task name per line | A smoke subset, for example the tasks that need no external account. |

Report 73-task and 108-task results separately; they are different benchmarks.

## Run

Put the settings in `env.yaml` (or pass them as `+key=value`):

```yaml
toolathlon_account_set: /path/to/account-set
toolathlon_task_image: /path/to/toolathlon-task-image.sqsh
# Optional: a directory on a filesystem shared by every run that uses this account set.
toolathlon_account_lock_dir: /shared/toolathlon-locks
# Needed by the Notion tasks: the account set's rotating Notion sign-in, shared with every task container.
toolathlon_sandbox_config:
  provider_options:
    mounts:
    - /path/to/account-set/.mcp-auth:/workspace/configs/.mcp-auth
  # Needed where the sandbox provider's default is below a few GB of memory, such as OpenSandbox (2048 MiB).
  # resources:
  #   cpu: 4
  #   memory_mib: 8192
# Only on a host that is not x86_64: a GitHub MCP server build for it.
# toolathlon_github_mcp_server_binaries:
#   aarch64: /path/to/github-mcp-server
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

- Parity with the upstream harness has been measured for one model, on the 73 default tasks and enroot only.
- The context tools of the upstream scaffold (`manage_context`, `history`, `handle_overlong_tool_outputs`) are
  not offered; see the resources server README.
- The 35 local-service tasks need those services deployed for the task container. Gym does not deploy them.
- There is no preflight command; the account checks above are manual.
- Nothing limits the request rate of a shared account across runs.
