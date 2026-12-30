# toolathlon_verified resources server

Runs [Toolathlon](https://github.com/hkust-nlp/Toolathlon) tasks: long-horizon tool use over real MCP servers,
local files and external accounts (Google, GitHub, Notion, and others). Each rollout gets its own task container,
and the task's own evaluation script decides the reward by checking the workspace and the accounts.

Gym ships no Toolathlon task, harness code or credential. The server clones Toolathlon at the pinned commit on
first use, or reads a checkout the operator names; the operator supplies the account set and the Toolathlon task
image. See
[`benchmarks/toolathlon_verified/README.md`](../../benchmarks/toolathlon_verified/README.md) for setup and run
commands.

## What a rollout does

The steps are those of the checkout's own decoupled runner (`scripts/run_single_decoupled.sh`), with a Gym agent in
place of its host loop.

| Step | Where | What happens |
|---|---|---|
| Seed | resources server | Takes the task's account lock and a sandbox slot, then starts a sandbox from the task image. |
| Copy | task container | Receives the checkout's harness code, the account set as its `configs/`, and the task folder. |
| Preprocess | task container | The checkout's `scripts.decoupled.container_preprocess` builds the workspace and resets the task's external state. |
| Hide grading files | task container, then host | The task's preprocess, evaluation and ground-truth files are packed, downloaded to a private host folder and deleted from the container. |
| Tool bridge | task container | `sandbox_scripts/bridge.py` connects the task's MCP servers and serves their tools, and the task's local tools, on a Unix socket. |
| Tool calls | agent, resources server, bridge | `POST /{tool_name}` is relayed to the bridge through `exec`. `local_claim_done` ends the rollout. |
| Verify | task container | The host's copies of the harness code and the grading files replace the container's, the rollout is written as the checkout's trajectory log, and the checkout's `scripts.decoupled.container_eval` runs the task's evaluation script. The sandbox then stops. |

The bridge builds each tool with the checkout's own wrappers. Tool names (`<server>_<tool>`, `local_<tool>`),
schemas, output text and the 100,000-character truncation are therefore those of the upstream harness.

Every command reaches the container through the sandbox API's `exec`. No port is opened, so concurrent containers
on one host do not collide and any sandbox provider that runs the task image works. Only the enroot provider has
been run so far.

## Differences from the upstream harness

- **No context tools.** `manage_context`, `history` and `handle_overlong_tool_outputs` edit the upstream scaffold's
  own conversation state, which `simple_agent` does not have. The rows do not offer them, as the checkout's own
  decoupled host loop does not. A model that fills its context window fails its rollout instead of compacting.
- **Static prompts.** The system prompt is rendered when the rows are prepared, so the one task that puts the
  current time in its prompt (`course-assistant`) sees the preparation time.
- **Time zone.** Every command in the task container, the tool bridge and the MCP servers run with
  `TZ=Etc/GMT`: UTC offset zero, as in the upstream reference image. The harness records the launch time
  without a zone, and the evaluation scripts of `live-transactions`, `ab-testing` and `academic-warning` at the
  pinned commit label it as UTC when they filter cloud logs. In another zone they miss the rollout's own log
  entries and fail a correct rollout. The zone is not named `UTC` because enroot mounts the host's zone file
  over the image's `Etc/UTC` file, so `UTC` reads as the host's zone there. `sandbox_config.env` cannot change
  the zone.
- **Notion schema.** When the checkout has `configs/notion-mcp-patches/notion-openapi.json`, setup copies it over
  the schema of the image's Notion MCP server, as the checkout's containerized runner does with a mount.
- **Steps.** `simple_agent` counts model calls (`max_steps: 100`), as the upstream single-turn mode does.

## Scoring and failures

The reward is 1.0 when the task's evaluation script passes and 0.0 otherwise. The evaluation runs only when the
agent ended the task itself: its last reply called no tool, or called `local_claim_done`.

| Outcome | `reward` | `mask_sample` | `failure_kind` |
|---|---|---|---|
| Evaluation passed | 1 | false | |
| Evaluation failed | 0 | false | |
| Ran out of steps, or the last reply was cut off (`agent_status: max_turns_reached`) | 0 | false | |
| The rollout ran past `task_time_limit_s`: a tool call arrived after it, or the last reply did | 0 | false | `toolathlon_verified:task_time_limit` |
| Sandbox did not start in `sandbox_start_attempts` tries, or no slot or account lock in time | 0 | true | `toolathlon_verified:sandbox_start_failed`, `sandbox_queue_timeout`, `account_lock_timeout` |
| Checkout could not be copied, or grading files could not be hidden | 0 | true | `toolathlon_verified:sandbox_setup_failed` |
| Preprocess failed | 0 | true | `toolathlon_verified:preprocess_failed`, or the account failure its log names |
| An MCP server of the task did not connect, or a tool the row offers is not served | 0 | true | `toolathlon_verified:tools_unavailable` |
| The container stopped answering during a tool call | 0 | true | `toolathlon_verified:sandbox_unreachable` |
| A tool output showed the account set failing | 0 | true | `toolathlon_verified:google_oauth_expired`, `search_credits_exhausted`, `github_rate_limited` |
| The evaluation could not run or left no result | 0 | true | `toolathlon_verified:evaluation_failed` |
| The evaluation failed because an account rate-limited the evaluation script's own requests | 0 | true | `toolathlon_verified:evaluation_rate_limited` |
| No session at verify | 0 | true | `session_lost` |

A rollout that is going to be masked ends at its next tool call, so it spends at most one more model call.

Account failures are recognised by `account_error_markers`: a text and the prefix of the tools whose output is
searched for it. The defaults are the three failures seen in practice. Set `mask_account_errors: false` to score
such rollouts anyway; `account_errors` in the verify response still lists them.

An evaluation script reads the accounts too. Several rollouts graded at once on one Google account can exceed its
per-minute read quota, and the upstream retry (3 tries, 5 s apart) ends inside that window, so the script fails
without having checked anything. A failed evaluation whose reason contains one of `evaluation_rate_limit_markers`
runs again after each wait in `evaluation_rate_limit_backoff_s` (15, 30, 60, 60, 60 and 60 s by default, which
outlasts a per-minute quota window). The first rerun that is not rate limited gives the score; if the last one is
rate limited too, the rollout is masked as `evaluation_rate_limited`. The task container and the account lock
stay held during the waits. Lower `max_active_sandboxes`, or the number of runs on the account set,
when these appear.

The aggregate metrics are `toolathlon_verified/pass_rate`, `scored_rollouts`, `ran_out_of_steps` and
`ran_out_of_time`, all over unmasked rollouts. Gym reports the masked ones as `coverage/masked_rollouts`; their
`failure_kind` is in each row.

**Grading path.** The resources server grades: `/verify` runs the task's evaluation script and sends no model
request, so the shared verifier record binds the reward to the response. `REVERIFY_MODE` is `unsupported`: the
grade depends on the container and the accounts as the rollout left them.

**Time limits.** `task_time_limit_s` (default 5400) runs on the resources server's monotonic clock from the end of
setup. A tool call after it is refused, verify reads the clock again for a last reply that arrived after it, and
either way the rollout scores 0 unmasked without running the evaluation. Setup, each tool call and the evaluation have their
own limits (`setup_timeout_s`, `preprocess_timeout_s`, `bridge_ready_timeout_s`, `tool_call_timeout_s`,
`evaluation_timeout_s`); exceeding one of those masks the rollout.

## Account sets and concurrency

The files in `configs/` are one account set (`account_set_dir`, or the `configs/` of your own checkout). Many tasks create fixed names in those accounts, and the
task's preprocess deletes and recreates them, so two rollouts of such a task on one account set corrupt each
other and are scored as model failures.

- Each prepared row names an `account_lock`: the task's upstream conflict group, or the task itself when it uses
  a server that changes an external account, otherwise none.
- Rollouts with the same lock never overlap inside one server.
- With `account_lock_dir` set to a directory on a shared filesystem, they also never overlap across runs that
  use the same directory. A lock is a folder there, and each acquisition creates a numbered folder inside it
  (`gen-00000001`, ...). The latest one holds the lock until it is marked released; a holder that died is taken
  over after `account_lock_stale_after_s`. Folder creation decides between rollouts that find the lock free
  together, so the filesystem needs no file locking.
- `max_active_sandboxes` bounds the containers of one server. Each holds several GB of disk and memory and
  several thousand open files; a host with a low system-wide limit (`fs.file-max`) fails to start containers
  (`sandbox_start_failed`) well before it runs out of memory.

The account lock does not limit the request rate of an account. GitHub's secondary rate limit counts all content
creation by one account, across tasks and runs; reduce the number of concurrent runs when rows masked as
`github_rate_limited` or `preprocess_failed` appear.

**Task container size.** A task container runs the task's MCP servers, and for some tasks a browser, so it needs
several GB of memory. `sandbox_config.resources` sets `cpu`, `memory_mib` and `disk_gib` for every task container,
for example `{cpu: 4, memory_mib: 8192}`. It is unset by default, which leaves the size to the sandbox provider. Set
it on a provider whose default is smaller: OpenSandbox gives a sandbox 1 CPU and 2048 MiB, and a task container
that exceeds its memory limit is killed, which ends the rollout with a verifier error.

**Notion sign-in.** The Notion tasks' preprocess signs in through `.mcp-auth` in the account set. Its refresh
token changes on every use, so a copy would go stale and would invalidate the account set's own. The folder is
therefore never copied: bind-mount it at `/workspace/configs/.mcp-auth` in every task container with the sandbox
provider's own mount option, for example `sandbox_config.provider_options.mounts` on the enroot provider.
Without the mount, the preprocess of a Notion task waits for a sign-in until `preprocess_timeout_s` and the rollout
is masked as `preprocess_failed`.

## Isolation

The agent's tools run as root in the task container, as they do upstream, and the container holds the account
set's credentials, because the MCP servers need them. This server adds no network policy: the tasks need the
public internet.

The evaluation runs in that same container, as it does upstream. What protects the grade:

- The task's grading files and the task bundle are on the host while the agent runs.
- Before the evaluation, the host's copies replace the container's harness code (`scripts/`, `utils/`,
  `main.py`), the grading files and any file of the task folder that is gone, and the paths of the trajectory
  log and the result are cleared.
- Verify waits for running tool calls and refuses later ones.

What does not: the evaluation uses the container's Python environment and files outside those paths, and a
process the agent left running keeps running. An agent that sets out to tamper with its own grading as root can
therefore still do so. Do not use the reward as a training signal for a policy that may learn to; grading in a
separate container would be needed for that.

## Files

| File | Purpose |
|---|---|
| `app.py` | Session lifecycle, tool route, verify, metrics. |
| `sandbox.py` | The steps run in one task container. |
| `checkout.py` | Clones the pinned commit, validates the checkout and the account set, and packs what a container needs. |
| `account_lock.py` | The shared-directory lock. |
| `task_data.py` | The schema of a prepared row's task fields. |
| `trajectory.py` | Turns a Gym response into the checkout's trajectory log and agent status. |
| `export_tool_catalog.py` | Captures the tool catalog the dataset is built from. |
| `sandbox_scripts/` | Scripts that run inside the task container. They import the checkout's modules and copy none of its code. |

## Tests

```bash
gym env test --resources-server toolathlon_verified
```

The tests use a stand-in task container and need no sandbox, checkout or credentials.
