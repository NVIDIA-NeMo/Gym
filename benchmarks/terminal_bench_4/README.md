# Terminal-Bench 4.1

[Official Terminal-Bench 4.1 benchmark](https://www.tbench.ai/news/terminal-bench-4-1) (66 tasks).
Terminal-Bench 4.1 keeps the 66 tasks of
[Terminal-Bench 4.0](https://www.tbench.ai/news/terminal-bench-4-0) and replaces their verifiers.

The directory and profile names retain `terminal_bench_4` for compatibility with existing commands and
configuration paths. These profiles run TB4.1 and declare the dataset name `terminal_bench_4_1`; Harbor
rollouts also emit `terminal_bench_4_1` as their `task_source`. The retained path does not select TB4.0.

Terminal-Bench 4.1 scores and `partial_credit` are not comparable with 4.0: the new
verifiers use harbor-rewardkit criteria, which changes the meaning of test counts.

## Profiles

- `terminal_bench_4/miniswe`: mini-SWE **2.4.6** `DefaultAgent`, with upstream
  `mini.yaml` prompts, native bash tool calls through Gym's Responses model
  adapter, and task-local MCP CLI, in
  [`mini_swe_agent`](../../responses_api_agents/mini_swe_agent/README.md#agent-sessions)
  agent sessions. It runs the task folders of
  [`environments/harbor/terminal_bench_4`](../../environments/harbor/terminal_bench_4/README.md)
  through the Harbor environment server (`harbor_target` in `miniswe.yaml`).
- `terminal_bench_4/opencode`: OpenCode in
  [`opencode_agent`](../../responses_api_agents/opencode_agent/README.md) agent sessions, on the same task
  folders and Harbor environment server, with the episode bound and setup allowance of `terminal_bench_4/miniswe`
  and OpenCode's run limit raised to the tasks' 8-hour agent budget. A run that died while its sandbox still
  runs is graded as it stands (`verify_after_agent_error`), as a killed mini-SWE run is. OpenCode installs itself
  in the task sandbox with the image's package manager, which it cannot do in the three tasks whose image runs as a non-root user
  (`fp8-rmsnorm-gemm`, `risk-scorer-replay`, `rs-archive-clone`): leave them out with `--exclude-tasks`, or
  compare harnesses on the 63 other tasks with `++task_ids_fpath=benchmarks/terminal_bench_4/root_image_tasks.txt`.
  It has no step limit, so its scores are not comparable with the Artificial Analysis settings of
  `terminal_bench_4/miniswe`.
- `terminal_bench_4/hermes`: Hermes in
  [`hermes_agent`](../../responses_api_agents/hermes_agent/README.md) agent sessions, on the same task folders and
  Harbor environment server, with the episode bound of `terminal_bench_4/miniswe`, Hermes's run limit raised to the
  tasks' 8-hour agent budget and its turn limit set by `tb4_max_steps` (500 by default, as mini-SWE's step limit).
  A task's own MCP servers and skills directory reach Hermes through its configuration.
  A Hermes process that was killed before it wrote its output is graded on the sandbox as it left it
  (`agent_outcome_policy` maps `agent_run_error` to `verify`), as `terminal_bench_4/opencode` grades a run that died.
- `terminal_bench_4/nooa`: NOOA's BenchAgent in
  [`nooa_agent`](../../responses_api_agents/nooa_agent/README.md) agent sessions, on the same task folders and
  Harbor environment server, with the episode bound and setup allowance of `terminal_bench_4/miniswe` and NOOA's run
  limit raised to the tasks' 8-hour agent budget. NOOA installs its runtime under `/opt/nemo-gym-nooa`, which the
  three tasks whose image runs as a non-root user do not allow (leave them out as for `terminal_bench_4/opencode`).
  A task's own MCP servers are tool objects on the agent, and its skills directory is named in the prompt. Set
  `NOOA_SWE_RUNTIME_WHEELHOUSE` to an offline bundle of the runtime built for the checkout to install without the
  package index.
  A NOOA worker that ran and then died is graded on the sandbox as it left it (`agent_outcome_policy` maps
  `agent_run_error` to `verify`), as `terminal_bench_4/opencode` grades a run that died.
- `terminal_bench_4/openclaw`: OpenClaw in
  [`openclaw_agent`](../../responses_api_agents/openclaw_agent/README.md) agent sessions, on the same task folders
  and Harbor environment server, with the episode bound and setup allowance of `terminal_bench_4/miniswe` and
  OpenClaw's run limit raised to the tasks' 8-hour agent budget. The Agent Server uploads OpenClaw's runtime to
  each task sandbox (`sandbox_runtime_upload`). A task's own MCP servers and skills directory reach OpenClaw
  through its configuration.
- `terminal_bench_4/pi`: Pi in [`pi_agent`](../../responses_api_agents/pi_agent/README.md) agent sessions, on the
  same task folders and Harbor environment server, with the episode bound and setup allowance of
  `terminal_bench_4/miniswe` and Pi's run limit raised to the tasks' 8-hour agent budget. Pi installs Node.js and
  its CLI in the task sandbox from the network. Pi has no step limit. A task's own MCP servers reach Pi through the
  agent's MCP extension, and its skills directory through Pi's `--skill` option.
- `terminal_bench_4/claude_code`: Claude Code in
  [`claude_code_agent`](../../responses_api_agents/claude_code_agent/README.md) agent sessions, on the same task
  folders and Harbor environment server, with the episode bound and setup allowance of `terminal_bench_4/miniswe`,
  Claude Code's run limit raised to the tasks' 8-hour agent budget and its turn limit set by `tb4_max_steps` (500 by
  default, as mini-SWE's step limit). Claude Code calls the policy model through the model server's Anthropic
  Messages route, so the run needs no Anthropic credential. The Agent Server uploads Claude Code's binary to each
  task sandbox. A task's own MCP servers reach Claude Code through its MCP configuration, and its skills directory
  as a copy in the session's Claude Code configuration. Every tool is in each request (`ENABLE_TOOL_SEARCH` is
  off): the model server cannot answer a request that follows a call of Claude Code's tool search.
- `terminal_bench_4/codex`: Codex in [`codex_agent`](../../responses_api_agents/codex_agent/README.md) agent
  sessions, on the same task folders and Harbor environment server, with the episode bound and setup allowance of
  `terminal_bench_4/miniswe` and Codex's run limit raised to the tasks' 8-hour agent budget. Codex installs Node.js
  and its CLI in the task sandbox from the network. Codex has no step limit; it compacts the conversation at 90% of
  a 262,144-token context window. A task's own MCP servers reach Codex through its `config.toml` (an SSE server
  through a stdio relay the Agent Server uploads), and its skills directory as a copy in the session's `CODEX_HOME`.
- `terminal_bench_4/deepagents`: deepagents in
  [`langchain_deepagents_agent`](../../responses_api_agents/langchain_deepagents_agent/README.md) agent sessions
  (the `builtin` tool profile), on the same task folders and Harbor environment server, with the episode bound and
  setup allowance of `terminal_bench_4/miniswe` and the run limit raised to the tasks' 8-hour agent budget. The
  Agent Server installs a private Python with deepagents in each task sandbox, so the sandbox needs no package
  index. deepagents summarizes the conversation against a 262,144-token context window. A task's own MCP servers
  reach the graph as tools named `<server>_<tool>`, and its skills directory as a deepagents skills source.
- `terminal_bench_4/miniswe_legacy_agent` (deprecated): the same mini-SWE version in
  `miniswe_sandboxed_agent`, over the legacy `/run` relay of the TB4 resources server. It stays for comparison until that
  server is retired; "The `/run` profile" and its subsections describe this path.

## Artificial Analysis comparison

The prompts, 500-step limit, and 30-second command timeout follow
[Artificial Analysis's Terminal-Bench 4.0 methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking)
(checked September 16, 2026). That methodology names Terminal-Bench 4.0; this profile runs 4.1, which keeps the
4.0 tasks and agent environments and changes only the verifiers. Prompts and command environment defaults are loaded
from the pinned package's `mini.yaml`, not copied into this repository.

The following choices remain intentional differences:

- **Repeats:** keep `num_repeats: 1` in this profile. Clients must explicitly set
  `++num_repeats=3` to reproduce AA's repetition protocol and average pass@1 over
  all three attempts, rather than reporting pass@3.

Long command output keeps the upstream template's first/last 5,000-character
truncation, as the pinned `mini.yaml` ships it (both profiles load it unchanged).
No history compaction or summarization is applied.

The adapter also keeps `cost_limit=0` and unattended `DefaultAgent` execution.
Task MCP schemas and CLI invocation instructions are added to the prompt; MCP
calls run through native bash. These adaptations mean this profile is not an
exact reproduction of AA's evaluation.

The benchmark defaults can be overridden with `++tb4_max_steps=...` and
`++tb4_step_timeout_sec=...`. An explicit `++tb4_max_steps=0` disables the step cap.
The generic Python adapter retains its 600-second command timeout default; the
benchmark supplies 30 seconds. Task-specific overall deadlines remain separate.

## Run

```sh
gym dataset pull terminal_bench_4
gym eval run --benchmark terminal_bench_4/miniswe --sandbox opensandbox \
  --config environments/harbor/terminal_bench_4/harbor_sandbox.yaml \
  --config DEPLOYMENT_OVERLAY.yaml \
  --model-type vllm_model --model-url http://MODEL_HOST:8000/v1 \
  --model MODEL_NAME --output results/tb4/rollouts.jsonl --concurrency 8
```

The Harbor environment server starts each task's sandbox and Compose group,
lends the sandbox to `mini_swe_agent`'s agent session, closes the agent, and then
grades in the task's separate verifier. Each row carries the official instruction
and the task's 8-hour agent budget; mini-SWE renders the instruction with its
`mini.yaml` templates. A task's MCP servers and skills directory reach mini-SWE
in `/tmp/.nemo-gym/task.json`. The agent server builds mini-SWE's runtime and
uploads it at seed, so the task sandbox needs no PyPI access; it needs glibc 2.28
or newer (or musl) and about 450 MB under `/tmp`. mini-SWE runs as the image's
default user, and the response metadata reports its exit as
`mini_swe_termination`. The episode bound (54,000 seconds,
`++tb4_episode_timeout_sec`) covers harness setup, the agent budget and the
slowest verifier.

`DEPLOYMENT_OVERLAY.yaml` holds the deployment's settings: Compose networking
and runtime labels in the `sandbox` block, and a `sandbox_gpu` block named by
`harbor_environment_server.environment_servers.harbor.gpu_sandbox_provider` for
the three H100 tasks (see "Run on OpenSandbox" in
`fern/versions/latest/pages/data/task-folders/compose-tasks.mdx`). The `/run`
profile also labels every sandbox `nemo.nvidia.com/resources: custom` and
`nemo.nvidia.com/oom-kill: process` and waits up to 1,200 seconds for a sandbox
to be ready; on this path they are deployment settings too, under
`harbor_environment_server.environment_servers.harbor` (`sandbox_metadata` and
`sandbox_ready_timeout_s`, whose default is 900). The OOM label changes scoring:
with a process kill, the agent's own memory blowup is graded; with a whole-sandbox
kill (the deployment's default without the label), the row is lost and rerun.

Select tasks with `--only-tasks` and `--exclude-tasks`. `--agent-type` runs
another harness on the same tasks with its own shipped limits, not the Artificial
Analysis settings: `hermes_agent`, for example, keeps 30 turns and a
21,600-second runner, below the tasks' 28,800-second agent budget. Only the
episode bound carries over, so those scores are not comparable with this
profile's. `++tb4_max_steps`, `++tb4_step_timeout_sec` and
`++tb4_agent_max_timeout_sec` apply to mini-SWE only.

### Scoring

The separate verifier grades every episode the agent finishes, however it ends:
mini-SWE's time limit, step limit, its own kill and a repeated format error are
graded like a submission, and a verifier that runs past its timeout is a
measured zero. Infrastructure endings are retried or masked, never scored zero:
a model-server error or transport failure, a sandbox or provider failure, a lost
sandbox, and an episode that runs past its bound (`harbor:task_deadline`).

### From the `/run` commands

`terminal_bench_4/miniswe` keeps its name but no longer reads the `/run`
profile's keys, and `++` keys merge without an error, so map them:

- `++tb4_split_sandbox_endpoints=true`: a `sandbox_gpu` provider block named by
  `gpu_sandbox_provider`, as above.
- `++use_absolute_ip` and `tb4_sandbox_model_base_url`: not read; mini-SWE in
  the sandbox calls Gym's model server at the address the run's servers listen
  on, so set `default_host` to one the sandboxes can reach.
- `++prepare_script_args.task_names` and `.category`: `--only-tasks` and
  `--exclude-tasks` on `gym eval run`.
- `tb4_jobs_dir` and `tb4_agent_artifacts_dir`: the run's output directory
  (`results/harbor/terminal_bench_4/`).
- `tb4_concurrency`: `--concurrency`.

The old commands still run under `terminal_bench_4/miniswe_legacy_agent`.

## The `/run` profile

```sh
gym eval prepare --benchmark terminal_bench_4/miniswe_legacy_agent
gym eval run --benchmark terminal_bench_4/miniswe_legacy_agent \
  --model-type vllm_model --model-url http://MODEL_HOST:8000/v1 \
  --model MODEL_NAME --output results/tb4/rollouts.jsonl --concurrency 8 \
  ++use_absolute_ip=true ++tb4_split_sandbox_endpoints=true
```

mini-SWE's loop runs in the resources process, using its existing sandbox and
calling the Gym model server. The agent endpoint forwards the collector's run
request and returns the result; it does not manage task environments.
MCP tasks also need package-index access from the sandbox (Python venv/pip) for
its pinned task-local `mcp==1.29.0` client.

Select tasks during preparation:

```sh
gym eval prepare --benchmark terminal_bench_4/miniswe_legacy_agent \
  '++prepare_script_args.task_names=[formal-crypto,interleaved-vigenere,ks-solver-cpp]'
```

Preparation also accepts `++prepare_script_args.category=cpu`, `compose`, or `gpu`.
Prepare again without filters for all tasks. The profile defaults to one attempt;
AA reproduction requires explicitly setting `++num_repeats=3` (the official
Terminal-Bench leaderboard uses a separate five-attempt protocol). Scheduler allocations must cover
setup, the full official agent budget, and verification.

### Failure scoring

A verifier that exhausts its own time budget scores zero and stays in the
pass-rate denominator (`failure_kind: verifier_error`, `mask_sample: false`).
It retains `evaluation_completed: false` because no official reward was produced.
Provider/socket timeouts and sandbox startup failures remain infrastructure
failures; an earlier agent infrastructure failure also keeps that classification.

mini-SWE's `LimitsExceeded` means its step or cost budget was reached. This
profile permits 500 steps and disables the cost budget. The official verifier
still grades the artifacts after this exit. It does not indicate a filesystem
kill. Explicit provider reports that the sandbox exceeded its memory or local
ephemeral-storage allocation score zero, with `sandbox_resource_limit` recording
the resource. See the [resource server's failure contract](../../resources_servers/terminal_bench_4/README.md#contract).

### Sandbox request timeouts

OpenSandbox SDK requests use a five-minute timeout for both freshly created
sandboxes and reconnected agent handles (`create.request_timeout_s` and
`connection.request_timeout_s`). The created handle retains its creation
connection settings, so both values must be set. Status polls keep their separate
20-second cap. These transport budgets do not extend task, command, or verifier
execution limits; an exhausted transport timeout still reports an infrastructure
failure, and an uncertain command submission is not replayed.

### Dataset and deployment

The dataset is `terminal-bench/terminal-bench@4.1.0`, pinned to
`sha256:5881c1b1c74a96f07baef00a7c869e09802704bc0dc912c870e7acccc11440da`
(upstream tag `v4.1.0`, commit `4070d6cef56a7d20cb5dc98d5e10ada88a6b9440`).
`manifest.json` retains all 52 CPU, 11 CPU Compose, and 3 H100 tasks and their
individual package digests. Preparation writes identities only; the resources
server validates the dataset and task digests before allocation.

Set `OPENSANDBOX_DOMAIN` and `OPENSANDBOX_API_KEY` for one deployment. For the
established split deployment, set `OPENSANDBOX_DOMAIN_CPU`,
`OPENSANDBOX_API_KEY_CPU`, `OPENSANDBOX_DOMAIN_GPU`, and
`OPENSANDBOX_API_KEY_GPU`, then use `++tb4_split_sandbox_endpoints=true`.
The resources server resolves credentials and returns the sandbox descriptor and
connection configuration to the agent server, which reconnects for execution.
Keep resolved configs and internal seed responses private.

Agent and verifier select the endpoint independently from their official GPU
requirements. The selected GPU deployment must supply H100s; its unsupported
`gpu_type` filter is disabled explicitly. Each task retains its CPU, memory,
storage, GPU count, build budget, agent budget, and verifier deadline.

New agent, verifier, and Compose sandboxes request process-level OOM handling
with `nemo.nvidia.com/oom-kill: process`. A memory-limit breach can kill a task
process while leaving the sandbox available for subsequent commands. The agent
itself can still be selected as the OOM victim. Set this metadata value to `pod`
to restore whole-sandbox OOM handling.

Compose uses the digest-verified `compose-images.json`, recorded from the 4.1.0 images. It preserves
startup commands, users, dependency health checks, shared-memory requirements,
and sidecar artifact collection. Declared-port TCP forwarding for shared-network
mode is not full Linux namespace sharing. Required capabilities and privileged
setup must be supplied by the deployment. The explicit `nextjs-performance`
overlay `CIRCLE_NODE_TOTAL=3` matches its two-CPU allocation; disclose this runtime
adaptation in comparisons. No official task package or grader is edited.

The OpenSandbox adapter maps separate-verifier `no-network` policies to deny-all
egress. The deployment must enforce that policy for hostname and direct-IP
traffic. Dynamic allowlists and offline Compose are not supported by this adapter.

### Sandbox startup

Each OpenSandbox creation attempt has a 1,530-second client budget
(`environment.sandbox_provider.opensandbox.create.timeout_s`): 300 seconds for
the creation request, 1,200 seconds for readiness, and 30 seconds for endpoint
lookups. Reconnect attempts retain their five-minute budget
(`connect_attempt_timeout_s`). The task package's overall environment build
budget still bounds provisioning, including retries and Compose services.

### Infra validation

For capped smoke runs, add `++tb4_max_steps=3` and
`++tb4_agent_max_timeout_sec=900`. The cap can only shorten the task's official
agent budget. Default benchmark runs allow 500 steps and 30 seconds per command,
with no override of the task's overall agent timeout. Installation
uses the separate 360-second harness-setup budget. Provider renewal keeps
resources alive without extending agent execution.

Validate CPU, then Compose, then GPU. A grade of zero can be a healthy smoke
outcome; absent setup, model execution, grading, or required artifacts is not a
successful model run.
Infrastructure failures carry `infrastructure_error` and `_ng_failure_class` and
must be excluded from model-negative aggregates.

The standalone smoke runner starts real Gym HTTP agent, resources, and model
servers on loopback. The agent runs mini-SWE and calls the Gym model server;
resources owns task provisioning, grading, and cleanup.
It requires the existing sandbox endpoint credentials and `OPENAI_API_KEY`.

```sh
PYTHONPATH=. python benchmarks/terminal_bench_4/smoke.py \
  --harness miniswe --category cpu --env-file /path/to/private.env \
  --output results/tb4-smoke/cpu
```

Repeat for the Compose and GPU categories. `health.json`
requires both model-output evidence and an official grade. Inspect trajectories,
verifier output, and resource cleanup before promoting coverage. Capped runs are
not benchmark scores; missing submissions can exit grading before deeper tests.
