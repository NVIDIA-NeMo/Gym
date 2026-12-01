# NOOA Agent

The NOOA agent adapter provides typed configuration for constructing NOOA agents and invoking them through
asynchronous Python adapters that receive validated NeMo Gym Responses requests.

## Default agent and installation

The reusable `configs/nooa_agent.yaml` configuration runs `nooa_bench.bench_agent:BenchAgent` with
`responses_api_agents.nooa_agent.bench_agent_adapter:invoke_bench_agent`. The adapter passes the task prompt to
BenchAgent and preserves its structured result. Set `nooa.agent_class` and `nooa.invocation_adapter` together
when selecting another agent.

Install the agent's requirements from its directory:

```bash
cd responses_api_agents/nooa_agent
uv sync --locked
```

The requirements pin all three NOOA packages: `nooa`, `nooa-cli`, and `nooa-bench`. The CLI supplies executor
support, and the benchmark package supplies the default BenchAgent. Gym's server installation uses this same
requirements file.

## Embedded CodeAct scope

Embedded CodeAct persists for the duration of one invocation. `execute_python` is not computation-only: it can
read and modify files, start processes, use the network, and change other node state. Embedded mode provides no
sandbox protection. Only injected resource methods are Gym/verifier-observable and authoritative; direct CodeAct
side effects belong to NOOA and are not reliably visible to verification or replay. The trajectory distinguishes
the outer `execute_python` call from nested resource calls.

## Sandboxed execution

`nooa.execution_mode: sandboxed` runs the complete NOOA agent in the task sandbox supplied by Resources.
NOOA stages its own runtime and closes its worker before disconnecting; Resources owns sandbox creation and teardown.
The runtime packages the launching Gym checkout with its unchanged root `pyproject.toml` and full core dependency set.
Tracked package source and assets are copied with their current contents; untracked files, Git metadata, and caches are excluded.
The controller therefore needs a Git checkout and Git installed. The package is installed into NOOA's private Python,
leaving the task's Python environment unchanged. Offline wheelhouses must be rebuilt whenever these packaged bytes change.
Agent and resource sessions use Gym's existing `single_agent_turn` environment. Agent close returns the evidence and final
Resources cookies before verification; Resources closes its sandbox afterward.

`sandbox_runner_timeout_seconds` sets a finite worker ceiling (default: 21420 seconds). Request metadata
`agent_timeout_sec` can shorten that ceiling. This is separate from the environment's episode timeout;
a longer episode timeout does not extend the worker ceiling. The default worker ceiling is below the
default 21600-second episode timeout. The episode budget covers seeding, runtime installation, agent execution,
agent close, and verification, while the worker ceiling starts after seeding. The episode deadline can therefore
fire first. Final cleanup runs after the episode deadline under its own `cleanup_timeout_seconds` budget per callback.
`session_close_timeout_seconds` budgets each cleanup/capture phase and the remaining activation join
(default: 30 seconds per phase). Both settings must be positive and finite.

See [NOOA sessions and SWE-bench Pro](../../fern/versions/latest/pages/evaluation-tutorials/nooa-swe-bench-pro.mdx)
for setup, recipes, service lifecycle and observation limits.

Sandboxed mode requires the Resources server to provide `sandbox_access`; otherwise seeding returns HTTP 422.
Its provider must support `AsyncSandbox.connect`. The Gym model server address must be reachable from inside
the task sandbox: configure `use_absolute_ip` / `default_host` for the deployment instead of a controller-only
loopback address. Harbor runs (`gym eval run <target> --agent <name>`) set `use_absolute_ip` for the model server
automatically, so this applies only outside Harbor. Runtime packaging runs in a thread so seeding does not block
other agent requests.

Close raises if the worker stop is unconfirmed or the remaining activation cannot be joined within its budget;
the session stays available for a close retry. The bounded join also applies to embedded mode. An activation
interrupted by session close returns HTTP 409 to a caller whose request was not itself cancelled.


## Sandbox worker supervision

`sandbox_runner_timeout_seconds` bounds the worker execution budget; task metadata can shorten it. Exhausting that
budget is an ungradable, non-retryable execution failure, rather than a retryable model or provider outage.
Partial checkpoints remain available for failure inspection; they never authorize grading. Transient artifact
transfer failures receive one retry within the existing capture deadline. Worker startup and supervisor failures
retain up to 2,000 characters of output-log diagnostics after artifact capture.

## Token capture (RL)

When the model path captures tokens (`/training-token-capture/` in the URL), every policy request is append-only:
it equals the previous request plus the exact reply plus new items. NeMo RL needs this to train a rollout as one token
chain.

- NOOA rebuilds its messages each call and moves `<context>` blocks to the end. The old block stays where it was sent;
  a changed block is appended.
- A request that extends no earlier call (edited history, changed instructions or tools, a nested NOOA method) starts a
  fragment root: it carries the `x-nemo-gym-capture-fragment-root` header with the reason, and the model server starts a
  new chain instead of poisoning the rollout. Each one is an observation gap `capture_fragment_root`.
- A full context ends the episode (`context_full`); NOOA does not archive history and retry.
- Model server config: `responses_api_models/vllm_model/configs/vllm_model_nooa_rl.yaml`.

## Window-level RL

Set `window_rl: true` to cut each episode into windows. A window is the policy calls between two changes of the
task's submission file. Its reward is the change in file value (no credit = -0.2, credit = min(q, 3.0)), so an
episode's window rewards add up to value(final file) - value(start file). The start file is the one present before
the first policy call (NOOA's copy of the sample submission; no file = -0.2). It is graded once and closes no window.

- Before each policy call, the agent asks the resources server for `/submission_hash`. When the hash changed, it calls
  `/grade_submission` and closes a window. Scores never reach the policy.
- `/run` is a long poll. Send `episode_id` and `after` (default 0). The first call starts the episode in the
  background. Each call returns window `after + 1` as a normal rollout result, with `reward`, `terminal_response_id`
  (the window's last policy call) and `ng_window`. Sending the same `after` again returns the same window.
- The last window has `ng_window.final: true`. It is graded on every end: normal return (`completed`), `run_timeout` (`window_episode_timeout_secs`),
  `link_end`, `policy_budget_exceeded`, `context_full` (model server 400) and agent errors. These ends carry
  `nooa_termination_reason` and no failure class. Infrastructure errors mask the window (`ng_window.masked: true`).
- The final tail (calls after the last file change) is masked when the file changed earlier in the episode: it is
  not trained. An episode that never changed the file keeps its one window with reward 0 (trained). A cheat attempt
  in the tail still gets the cheat penalty.
- `ng_window` also has `q`, `grade_status` and `grade_reason`: the raw grade of the file that closed the window
  (null for the tail), and `capped_high` (raw q above the 3.0 cap; audit these for leakage).
- `episode_registry_dir` keeps one JSON file per episode, saved after every policy call. After a restart, finished
  windows are served from it, and an unfinished episode ends with one masked final window (`agent_restarted`). It is not
  resumed: the running NOOA call (CodeAct history and namespace) exists only in the old process.
- A poll with `after > 0` for an episode this server does not know returns 404.
- `POST /suspend_all` (before a trainer checkpoint) holds every running episode at its next policy call and returns
  once in-flight calls finished. `POST /resume_all` extends the episode timeout by the pause and continues. The open
  window stays open: same process, same file.
- `POST /end_all` (before the trainer job's last checkpoint) pauses every running episode, then ends it like a
  `run_timeout` with reason `link_end`: the file is graded and the episode's last windows are emitted (same tail rule:
  a change in the open window is graded with its reward; no change ever gives reward 0; else a masked tail). It
  returns when they are. An episode still starting is only paused.

- Only window RL serves `/run`; without `window_rl` it answers 422 as before. Episodes live in the server
  process, so a window-RL server runs with one worker (`num_workers: 1`).

`resources_servers/kaggle_nooa_rl` implements `/seed_session` and the two routes for Kaggle tasks.

## Window RL in a local sandbox (`nooa.sandbox`)

For Kaggle RL (`resources_servers/kaggle_nooa_rl`). With `window_rl: true`, `execution_mode: sandboxed` and a
`nooa.sandbox` block, each episode runs the packaged NOOA `BenchAgent` in its own worker process on the agent
server's node (`sandbox/worker.py`, the NOOA image's interpreter), started by `local_sandbox_runner.py`. This is
not the session sandbox above: no `sandbox_access` is used, and `agent_class` / `invocation_adapter` are not set.

- `/seed_session` returns the episode workspace (`code/`, `submission/`, `logs/`, `data` -> staged task data).
- `sandbox/isolate_episode.sh`: private user, PID, mount and network namespaces; only this workspace and this
  task's data (read-only) are visible; `hide_paths` and the episode registry are covered; Landlock on by default.
- The only connection is the model relay (`llm_relay.py`, a Unix socket, 127.0.0.1:8000 in the sandbox). Every
  NOOA model call is made here by `GymResponsesLLM`, so budgets, windows and token capture apply. Each call has a
  timeout (`model_call_timeout_secs`) and retries; then the episode ends graded (`model_call_timeout`).
- Only the worker's own calls reach the model. Agent code can also connect to 127.0.0.1:8000, so the relay
  needs a per-episode token. The runner writes it to the worker's stdin; it is never in an environment,
  command line or file. In the sandbox the worker drops all capabilities and becomes non-dumpable
  (`sandbox/relay_secret.py`), so its child processes (shell commands, scripts) cannot read its memory or
  `/proc` files. Refused requests never reach the model, so they are never trained on. No token or another
  path: recorded (gap `relay_call_denied`), no penalty. Wrong token: gap `relay_call_forged`, and the open
  window gets the cheat penalty (later windows masked).
- Resume state: with `episode_registry_dir`, the relay saves after every call the policy-call count,
  `GymResponsesLLM`'s append-only history and its stored replies to `<registry>/relay/<episode>.json`
  (hidden from every sandbox). A relay started on the same file continues the token chain: the
  restarted worker's echoed turns are matched by fingerprint, so its first call extends the last saved
  call exactly. With `carry_over_episodes`, an episode left paused by `/end_all` restarts from this state
  when the next server is polled for it; otherwise an unfinished episode ends masked (`agent_restarted`).
- One strict chain per episode (RL mode, `gym_llm.StrictChain`). NOOA runs its Python cells inside the worker
  (NOOA calls its restrictions a guardrail, not a boundary), so a cell can read the token or call the
  worker's LLM client. Such calls are served but not trained (gap `relay_call_offchain`, no penalty):
  - A turn is: the previous request, its exact reply, then that reply's tool output. Calls that extend the
    last committed call with its output are candidates of the open turn. The candidate that NOOA's next call
    continues is trained; the turn's other calls are not. A copy of NOOA's exact next request is therefore
    dropped, because NOOA continues its own reply.
  - Other calls (a new conversation, an edited history, a call without the tool output) are not trained.
    NOOA's own fragment roots are sent as before. A changed instructions or tools block on a turn stays on
    the chain; a nested method's new conversation is served but not trained.
  - A turn still undecided at the episode end (2+ calls) trains none of them.
  - Each window lists its trained calls in `ng_window.call_ids`; the trainer must train only those.
  - Residual risk: a cell that fakes two turns in a row (a copy of NOOA's next call, then a call continuing
    the copy with a made-up tool output) gets the copy committed before NOOA's call arrives. Once NOOA
    continues its own call, the chain switches back, but the copy stays trained (one call per attempt;
    each costs policy budget). A cell that also edits NOOA's own message history so NOOA continues the
    cell's call cannot be told apart from NOOA. Closing this fully needs NOOA to run cells out of process.
- `leak_preflight.py` runs in the sandbox before the first model call; a failure ends the episode masked.
  It checks the own run root (siblings hidden), the data dir and GPU queue as allowed, and denies the hide
  paths, the resources server's private bank (seed `hide_paths`), `/proc/1/{root,environ}` and the
  worker's own `/proc/<pid>/environ`.
- The worker and its cells start in the episode workspace (relative paths such as `code/solution.py` work).
  NOOA's prompt names `/home/validate_submission.sh`; in the sandbox that path runs this sandbox's validator
  (bound over the image's script read-only), since the image's script needs a grading server.
- `gpu_queue_dir` enables `self.gpu.run` (GPU worker queue). Before the sandbox starts, `isolate_episode.sh`
  writes the episode's data dir to `<queue>/data_dirs/<key>` (outside the sandbox's queue view), so the GPU
  worker pool can show a gpu.run job only that dir. After each turn the worker saves a NOOA snapshot
  (`logs/nooa-agent-state.sqlite3`), `turns_completed` and the submission history.
- `cpu_pinning` gives each episode its own `cpus_per_episode` CPUs (taskset; `reserved_cpus` are left to
  the node's servers). Slots are held through lock files in `lock_dir` (node-local), so a crash frees them.
  Thread caps (`OMP_NUM_THREADS` etc.) go in `extra_env`.
- The policy model server needs `chat_template_kwargs: {truncate_history_thinking: false}`.
- `opensandbox` (default off): `self.shell` runs in the episode's own OpenSandbox sandbox. Python cells, the
  relay, `self.gpu` and grading stay on the node. One broker per node (`sandbox/osb/broker.py`, holds the
  key) serves the worker on `opensandbox.socket` (bound into the jail) and this server on
  `control_socket`. The broker:
  - verifies TLS (`NOOA_SANDBOX_CA_FILE` pins the server's self-signed certificate);
  - sets deny-all egress;
  - uploads only the staged public data and the validator;
  - makes `/mnt` (with the shared S3 mount) and `/opt/opensandbox` root-only before any agent command;
  - refuses the sandbox unless a preflight proves the bucket unreachable;
  - runs agent commands as uid 1000 with no new privileges, tmpfs masks and Landlock.

  Broker events act on windows. `s3_tripwire` gives the open window the cheat penalty and ends the episode.
  `sandbox_lost` masks the open window. `sandbox_fatal` and `s3_preflight_failed` mask the open window and
  end the episode as infrastructure. After the worker stops, the runner asks the broker for a final push
  before grading. These episodes use `opensandbox.cpu_pinning` (None: unpinned) instead of `cpu_pinning`.
  Sandbox size comes from the broker: `NOOA_SANDBOX_CPU` (4) and `NOOA_SANDBOX_MEMORY_GIB` (16); thread caps
  equal the CPUs.

Files in `sandbox/`: `worker.py` (the episode), `isolate_episode.sh`, `landlock_exec.py`, `net_bridge.py` and
`leak_preflight.py` (isolation), `relay_secret.py` (relay token), `remote_gpu_shell.py`, `queue_protocol.py` and
`task_timing.py` (`self.gpu.run` through the GPU worker queue; a GPU job's run time counts from its start),
`workspace_prompt.py`, `validation_prompt.py`, `split_prompt.py` and `instructions.txt` (task prompt),
`validate_submission.sh` and `vendor/scripts/shared/*` (submission checker). `sandbox/osb/` holds the OpenSandbox
client side (`osb_client.py`, `sandbox_shell.py`, `sandbox_sync.py`) and the broker (`broker.py`,
`sandbox_lifecycle.py`, `s3_tripwire.py`). `instructions.txt` is third-party text; see `sandbox/third-party-notices.md`.

Opt-in test of the real worker: `NOOA_TEST_WORKER_PYTHON=<python with nooa, nooa_bench, nooa_cli>` (needs user
namespaces and Landlock; keep pytest's basetemp outside /tmp).
