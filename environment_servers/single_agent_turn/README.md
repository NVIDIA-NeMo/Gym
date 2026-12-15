# Single-agent-turn environment server

This Environment Server runs one agent turn against one Resources Server.
It seeds the Resources and agent sessions, plus a session on each configured tool server, grants configured task-scoped tool access and any sandbox access returned by Resources to the agent, invokes `/v1/responses` once, verifies the response, and closes every session it seeded.

`resources_server` is required and belongs to the Environment Server. Configuration resolution follows an unambiguous top-level `_inherit_from` rename of that Resources Server. Copies and multiple destinations require an explicit binding in the child Environment Server; the agent's own binding does not choose it. See the [configuration migration guide](../../fern/versions/latest/pages/troubleshooting/configuration.mdx#move-a-simple_agent-off-the-relay).

Use this server when one agent turn produces the response that Resources verifies.
Other interaction patterns should define their own task input, episode result, and Environment Server implementation.

When the Resources seed returns an `observation` (see [Initial Observation for a Single Agent Turn](../../fern/versions/latest/pages/environment-tutorials/resources-server-apis.mdx#initial-observation-for-a-single-agent-turn)), `seed_observation` sets what the agent receives. The default, `append_to_input`, sends the row's `responses_create_params.input` followed by the observation as one more user message. `replace_input` sends the observation alone, as one user message, in place of every item of the row's input. Use it for a Resources Server that builds the episode's whole prompt at the seed and whose agent accepts only one user message. Its rows can then carry a nonempty input, which another tool that reads the dataset can require. In both modes the Resources seed and `/verify` receive the row's input, and so does the agent when the seed returns no observation.

```yaml
environment_servers:
  single_agent_turn:
    seed_observation: replace_input
```

`/verify` receives the Resources Server's own flat verify body, the same one an Agent's `/run` sends: the task's `task_data` fields, `responses_create_params`, and the agent's `response`. The request carries the Resources session cookie from seeding, which identifies the episode, so an existing Resources Server verifies these episodes without changes. The verify response becomes the episode result, with the agent's session observations added as `ng_agent_observations`.

### Verifier timeouts

`verifier_timeout_seconds` sets a wall-clock limit on each complete `/verify` call for any bound resources server.
The limit is disabled by default. When it expires, the environment records `verifier_timeout` at the verification
stage. A resources server can also report its own confirmed timeout by selecting its `verifier_timeout` event
(operation `verify`, stage `verification`) in its `failure_report`. Observations from a recovered attempt do not
select a timeout. Transport, provider and episode deadlines keep their own causes.

```yaml
environment_servers:
  single_agent_turn:
    verifier_timeout_seconds: 120
    verifier_retries: 1
    outcome_policy:
      by_stage:
        verification:
          by_failure_kind:
            verifier_timeout: retry
```

With `retry`, the environment retries the same answer up to `verifier_retries` additional times (default one)
when the resources server declares verification replayable at session seed. Otherwise it sends the allowance in the
`X-NG-Verifier-Timeout-Retries` request header. A verifier that can safely retry inside one call may spend that
allowance on the same answer. Zero requests no internal timeout retries. On a replayable HTTP call the header
is always zero, so both boundaries cannot spend the same budget. If verification still times out, the environment returns a retryable episode failure.
Collection can then start a fresh rollout within its own attempt budget. If a managed run exhausts that budget
on the verifier timeout, the rollout health check records one unhealthy verdict. A timeout followed by a
successful retry still contributes an occurrence to `observed_events`.

Use `fail` to stop ungraded or `count_as_zero` to score zero. The environment uses this policy for its own timer and for unresolved timeouts returned by the resources server.
A resources server that already chose `count_as_zero` or `fail` owns that outcome and its attribution.
The environment retains the verifier invocation records it receives across retries.

Set `forward_agent_evidence: true` when the Resources verifier needs execution evidence, such as tool-use reward shaping. It defaults to `false`. When enabled, `/verify` also receives the available `ng_trajectory` and `ng_agent_observations`. This setting only controls the verifier request; saved episode results retain that evidence with either value.

```yaml
environment_servers:
  single_agent_turn:
    forward_agent_evidence: true
```

Set `skip_verification: true` to return `skip_verification_reward` (default `0.0`) without calling `/verify`, for example for data generation or infrastructure-only runs. The result keeps the flat shape: the verify body, the fixed `reward`, and `verification_skipped: true`, so anything reading the result can tell it from a measured reward. Every session is still closed, and `/aggregate_metrics` skips the Resources Server and reports performance metrics only: `perf_summary`, per-repeat token statistics, and their across-repeat statistics, with confidence intervals for two or more repeats, computed from each rollout's `ng_perf`. Quality metrics such as `mean/reward` are omitted. When the Environment Server leaves either field unset, it uses the bound agent's value, which Gym fills from the global `skip_verification` and `skip_verification_reward` flags. A pairing moved off the `legacy_agent` relay therefore keeps the setting its agent's `/run` honored. This applies to every bound agent, so the global flag also skips verification for agents whose own `/run` never read it:

```yaml
environment_servers:
  single_agent_turn:
    skip_verification: true
    skip_verification_reward: 1.0
```

Resources tool access is opt-in. Set `resources_tool_transports` on the Environment Server deployment to any combination of `direct_http` and `mcp`. Leave it empty when the agent should receive no Resources tools:

```yaml
environment_servers:
  single_agent_turn:
    resources_tool_transports:
      - direct_http
      - mcp
```

`direct_http` grants the Agent Server scoped HTTP access to the Resources Server. `mcp` requires the Resources seed response to provide HTTP MCP connection metadata. Selecting neither transport grants no tools from the episode's Resources Server; `tool_servers` can still add MCP grants. When neither source adds a grant, the Environment Server sends `tool_accesses=[]` when the agent session is seeded.

To grant tools from other Resources servers as well, such as a search server, list them in `tool_servers`. Each episode seeds its own session on every listed server, with the episode's task data, grants that server's MCP tools as a required `MCPToolAccess`, and closes the session at cleanup. A listed server must be a Resources server that exposes its tools over MCP (`expose_tools_over_mcp: true`), and it cannot be the episode's own Resources server, whose tools `resources_tool_transports: [mcp]` grants. The Environment Server does not start otherwise. Unset, `tool_servers` falls back to the bound agent's own `tool_servers`, so an agent moved off the `legacy_agent` relay keeps the tool servers its `/run` seeded; set it to `[]` to grant none:

```yaml
environment_servers:
  single_agent_turn:
    tool_servers:
      - type: resources_servers
        name: tavily
```

When the tools served to an episode come from several MCP endpoints, each endpoint lists itself under its server's `mcp_server_name`, or else its server's name, and the harness names the endpoint's tools after that name in its own way: Pi and mini-SWE as `mcp__<name>__<tool>`, OpenCode as `<name>_<tool>` (each agent's README says how). The Environment Server does not start when two granted endpoints list themselves under one name, since their tools would collide in every harness. Distinct names can still collide in a harness's own naming, which that harness's agent refuses: the OpenCode agent refuses `company` beside `company_files`, whose tools `files_list` and `list` would both be `company_files_list`.

### Driving the agent one step at a time

By default the agent runs its own loop in the episode's one activation. Set `max_episode_steps` to drive it one step per activation instead (one model call and the tool calls it makes), up to that many steps in the episode, and `end_on_task_state` to end the episode once the Resources Server reports that the task ended. This suits a Resources Server whose task ends through its state, such as a task row that several operations can close, rather than through one tool's call:

```yaml
environment_servers:
  single_agent_turn:
    resources_tool_transports: [direct_http]
    max_episode_steps: 50
    end_on_task_state: true
```

Each activation sends the whole conversation, with every step before it, numbers the step in `x-ng-agent-activation`, and carries the episode's step limit in the `x-ng-agent-episode-step-limit` header. The agent then takes one step, whatever its own step limit, records one invocation for the episode, as its own loop would, and counts a step as incomplete only at the episode's limit. The simple agent also keeps the model server's cookies from step to step, so the episode keeps one model server session. The episode ends after the first step in which the model called no tool or that did not complete (a reply without a status counts as completed), and with `end_on_task_state` after the step that ended the task: between steps, though not after the last, the server reads `GET /task_state` on the episode's Resources session, which answers `ResourcesTaskState` (`{"task_ended": ...}`). A 404 whose body names `failure_kind: session_lost` (`ResourcesSessionLostError`) counts as the task's end: the episode goes on to `/verify`, where the lost session gets a masked sample, as when a tool call finds the session gone. Any other failed read fails the episode. The reply carries every step's output and their summed usage, as one activation's would, and each step's failure report is kept. When every step called a tool and the episode ran out of steps, only the reply's metadata says so (`ng_termination_reason: max_episode_steps`): its status stays the last step's. A failure after a step completed keeps the steps before it as the failure's `partial_response`.

The agent must be of a type that takes one step per such activation, listed in `STEP_DRIVEN_AGENT_TYPES` (`nemo_gym.config`; today the simple agent), since keeping an agent session is not enough, and it must run the tools it calls. The server checks that at startup, since a step taken after the task ended, within one activation, would count. A Resources Server whose pairing needs this agent can set `allowed_agents`, so that `gym env resolve` refuses another `--agent-type` template composed in place of its agent before anything starts. `single_agent_turn_legacy` takes these settings too, for flat rows as well as episode requests. The step loop records no checkpoint boundary between steps, so its episodes take part in checkpoints as restarts.

### Stopping an agent's own loop when its task ends

An agent that runs its own loop, such as a harness in a sandbox, cannot be stopped between steps. With `end_on_task_state` and no `max_episode_steps`, the server watches the episode's Resources session while the agent runs, and stops the run once the task has ended:

```yaml
environment_servers:
  single_agent_turn:
    resources_tool_transports: [mcp]
    end_on_task_state: true
```

Before the agent runs, the server reads `GET /task_state?watch=true`, and from then on the Resources Server holds its answer to the call that ends the task. If that first read already says the task has ended, or that the session is lost, the agent does not run: the episode goes on to verification with a reply that has no output (`ng_termination_reason: task_ended_before_run`). While the agent runs, the server reads the state again, each read waiting up to 30 s for the end (`wait_s`). Watch requests use a separate connection pool so active runs cannot stall them and they leave control connections available for stop and release. Once the task has ended, it stops the run with `POST /rollouts/{rollout_id}/stop` and `{"reason": "task_ended", "completed": true}`, allows up to 120 s in total for the stop request and activation to answer, and only then releases the held call (`POST /task_state/release`). The stop and the release go over the reserved control connection pool, so they never wait for a connection that a running activation holds. The harness never reads that call's answer while its run could go on, so no model call follows the call that ended the task. The stopped run answers as completed, and its metadata's `ng_rollout_stop` says `"completed": true`. If the activation still runs when the 120 s end, the server logs a warning, releases the call, and the reply's metadata says `ng_task_end_stop: unconfirmed`, because the run may have gone on. A run that ends first is not stopped. A lost session (404 naming `failure_kind: session_lost`) counts as the task's end; any other failed read, or a failed stop, fails the episode.

The agent must be of a type whose run `POST /rollouts/{rollout_id}/stop` can end in flight, listed in `ROLLOUT_STOP_AGENT_TYPES` (`nemo_gym.config`); the server checks that at startup. The stop writes a marker the harness's supervisor watches, so the sandbox provider must let an upload run while the harness's command does (`uploads_independent_of_execs`): Docker, bwrap and the local provider do, and OpenSandbox does with `operations.background_exec: true`, which Gym's OpenSandbox config sets. On Apptainer, Daytona, E2B, ECS Fargate, Enroot and OpenShell, and on OpenSandbox in foreground mode, the stop answers HTTP 501 and the episode fails, without a retry, since every attempt would fail the same way.

With partial-rollout checkpointing on, the agent of an episode that grants `mcp` access or any tool server holds an MCP session token that names the episode's attempt, and the Resources Server refuses that token once a restore replaces the attempt. An episode that grants any tool server restarts from its input after a crash instead of continuing from a checkpoint. One that grants only `mcp` access continues from a checkpoint only if its agent borrows the sandbox the Resources seed lent (`sandbox_access`) and re-binds restored sessions to new tool grants (`rebinds_tool_accesses`, as the OpenCode agent does). Otherwise it restarts from its input.

When the Resources Server exports a sandbox it lent to the agent, a restore forks that sandbox under a new ID. When the replacement attempt continues an episode whose agent had not closed yet, it first seeds the Resources and agent sessions again: the Resources Server returns the restored sandbox, and the agent re-binds its restored session to that sandbox and to the replacement attempt's tool grants, such as a new MCP session token. Seeding again is idempotent, so a checkpoint does not wait for it, and a crash during it seeds again after the next restore. An episode without a borrowed sandbox seeds nothing again.

The server supports `num_workers > 1`. Episode state and cleanup remain local to the worker handling that request. `max_concurrent_episodes` and queue admission are also enforced independently by each worker, so the deployment-wide concurrency limit is approximately `num_workers * max_concurrent_episodes`.

## A sandbox for each attempt

Set both `sandbox_provider` and `sandbox_config` to have the Environment Server start a sandbox group for every attempt and lend it to the agent. The agent must accept the borrowed group at seed. This also applies to a Simple Agent that only calls the model. With both settings omitted, the Environment Server can provision just the verifier using `verifier_sandbox` (below). With all three omitted, the existing path can pass through a sandbox the Resources Server lends at seed.

The Resources Server selects the verifier's placement through `verifier_mode`. A declaration that requires the Environment Server to start a group fails at seed when no provider is configured. For a harness that installs software in a sandbox with restricted egress, include its dependencies in the image or make its package sources reachable under the configured rule.

```yaml
environment_servers:
  single_agent_turn:
    sandbox_provider: attempt_sandboxes  # a top-level sandbox provider block
    sandbox_config:
      image: python:3.13-slim
      workdir: /workspace
      ttl_s: 25200  # allow for the episode, cleanup and checkpoint pauses
      network: model_only
      model_server: policy_model  # the agent's model server
```

For OpenSandbox, the example requires packet-level egress enforcement on the deployment.
Set `networking.enforces_network_policy: true` in the OpenSandbox provider block once it enforces that policy.

With the example configuration, each attempt follows these steps.

| Step | What happens |
|------|--------------|
| Seed | After the Resources and tool server seeds, the server starts the sandbox through its `OwnedSandboxes` with the typed network rule, then seeds the agent with operate-scope `sandbox_access` to it. A Resources seed that lends a sandbox of its own fails the attempt (not retried): one attempt has one sandbox owner. |
| Agent turn | Simple Agent runs its whole loop in the borrowed group. Each harness chooses which operations to run through the borrowed handle. `model_only` limits connections from the sandbox to the model server's host. Operations the harness runs on the agent host use that host's network policy. |
| Verify | After the agent closes, `/verify` runs where the Resources Server's `verifier_mode` says. When it is lent a group, it receives `ng_sandbox_access` (`NG_SANDBOX_ACCESS_KEY`), operate-scope access to it. A verifier that grades in it declares the field on its own verify request model, excluded from dumps, and borrows it with `borrow()`. Every other verifier ignores it, and this server drops it from the verify reply, so it never reaches the stored result, even from a verifier that echoes its request. |
| Cleanup | The server stops every group after its last borrower and retries failed stops during episode cleanup. Providers that enforce `ttl_s` also reclaim groups left running after a crash. |

`sandbox_config` requires a network rule (`network`) and a positive, finite lifetime in seconds (`ttl_s`). With an episode timeout configured, `ttl_s` must exceed `default_episode_timeout_seconds` plus `cleanup_timeout_seconds`. Allow extra time for checkpoint pauses, because the provider's clock keeps running while the episode deadline is paused. With no episode deadline, size the lifetime for the longest expected run, including cleanup. Enroot, Apptainer, bwrap and OpenShell ignore `ttl_s` and log a warning at sandbox creation. If the Environment Server crashes, clean up any groups it left on those providers.

A network rule allows each named server's whole host, so `model_only` also reaches other servers on the model server's node. An episode that grants tools (`resources_tool_transports` or `tool_servers`) needs `network: model_and_tools` with those servers in `sandbox_config.tool_servers`, since a harness in the sandbox calls them from there.

At startup the server builds the provider and refuses one that cannot apply the rule, such as Docker for `model_only`, or that no other process can connect to, such as the `local` provider, which runs commands on this host. Invalid sandbox settings and missing provider dependencies fail the attempt permanently. If the provider cannot start the sandbox, its working directory cannot be created, or a verifier that requires a sandbox cannot borrow its group, the attempt fails as a retryable infrastructure failure and records no reward. The agent harness determines which operations it runs through the borrowed handle. Simple Agent runs its whole loop in the lent sandbox and requires sandbox-reachable addresses for the model and any granted direct HTTP tools. A subclass using Simple Agent's seed must explicitly opt in to the standard loop.

A shared verifier uses the agent group's original network rule, and processes the agent left running stay alive until that group stops. A separate verifier gets a fresh group with `no_network`.

### A sandbox only for grading

Use `verifier_sandbox` when the agent turn consists of model calls and the grader needs to execute code. This is an
alternative to the `sandbox_provider` and `sandbox_config` pair. With that pair, the agent still receives a group
at seed, and a `separate` grader receives a second group at verification.

```yaml
environment_servers:
  single_agent_turn:
    verifier_sandbox:
      provider: sandbox
      ttl_s: 25200
      resources: {cpu: 1, memory_mib: 2048}
```

The Resources Server must declare `verifier_mode = "separate"`. Supply the verifier's image and working directory
in `verifier_sandbox` or the Resources seed's group declaration. The seed can supply grader files, but must omit a
lent sandbox, sidecars and task preparation.

The agent runs on its host with inline messages, a configured Model Server and no tools, tool grants or agent seed
context. Verifier-only placement accepts these built-in entrypoints under `responses_api_agents/`:

- `simple_agent/app.py`
- `langgraph_agent/orchestrator_agent.py`
- `langgraph_agent/parallel_thinking_agent.py`
- `langgraph_agent/reflection_agent.py`
- `langgraph_agent/rewoo_agent.py`

For a native OpenCode or Pi harness with its own sandbox profile, set `require_agent_owned_sandbox: true` alongside
`verifier_sandbox`. The Environment Server requires a configured agent provider and the live sandbox ID from the
agent seed before it dispatches the first activation. This lets an offline science harness use its own image.

A Resources Server can declare `verifier_group` for a separate grader with its own image and workdir. The grader
receives that group's declared files and environment. With an Environment Server–owned agent group, the agent
keeps its own image, working directory and inputs. Without a `verifier_group`, the fresh grader reuses the declared
initial files, environment and provider options. Declare a `verifier_group` when the agent configuration includes
agent-only credentials or mounts.

The Environment Server checks the pairing before the agent activates. After the agent closes, it starts one fresh
group with `no_network`, lends it only to the verifier and releases it after grading. If provisioning or lending
fails, the attempt records an infrastructure failure and receives no reward. Keep the agent-group configuration for
tasks that need tools or a working environment during the turn.

### What the Resources Server declares

At seed, the Resources Server may declare what the group holds, as `sandbox_group` (`SandboxGroupSpec`) on its seed reply, and where its verifier runs, as `verifier_mode`. The group starts from `sandbox_config` (provider, network rule, `ttl_s`, resources) with the declared fields over it. A server that inherits `SimpleResourcesServer.seed_session` declares through class hooks; one that builds its own seed reply passes the declaration on with `ResourcesSeedSessionResponse(..., **self.sandbox_declaration(body))`. A reply that sets no `verifier_mode` still carries the class's.

| Hook on the Resources Server | Declares |
|------|------|
| `sandbox_group(body)` | The task's `image`, `workdir`, `env`, text `files` delivered before anyone borrows the group, and `sidecars` that serve its environment tools. `image` and `workdir` fall back to `sandbox_config`. Each sidecar gets its own egress, never the main container's: only its `egress_hosts` (`hosts_only`), or none (`no_network`). `tools_port` names the port on which it serves the Resources Server's HTTP tools; an Environment Server that does not grant those tools to the agent (`grants_tool_sidecars`) refuses such a sidecar; this one grants them (see "Tools in a sidecar"). Sidecars need a provider that starts them and applies those rules. |
| `verifier_mode = "separate"` or `"shared"` | Where `/verify` runs, fresh first and shared last. Left at `"none"`, it runs in the Resources Server with no sandbox, which fits only a verifier that executes nothing (rules, a judge call). `separate`, the choice for any verifier that executes something (unit tests, an evaluating parser such as SymPy's), borrows a fresh group with `no_network` that gets the response, not the agent's files. `shared`, the last resort, borrows the agent's group, only when a check must run a command in the environment the agent configured, which the agent can change before grading. |
| `prepare_sandbox(body)` | Serves `/prepare_sandbox`: once the group has started, this server sends the seed's `task_data` and operate-scope access to the group, and the Resources Server prepares the task through `borrow()`, such as starting a sidecar's tool service, before the agent borrows it. |

A seed reply lends a sandbox (`sandbox_access`) or declares one (`sandbox_group`), never both. The Environment Server deliberately marks episodes using its groups for restart at seed. After a crash the replacement attempt starts from its input with a fresh group.

For SWE environments that currently checkpoint a Resources-owned task sandbox, moving to an Environment Server group means losing mid-episode continuation until this lifecycle exports and restores its groups. On the existing Resources-owned path, `OwnedSandboxes` restores the main sandbox from its snapshot with the saved environment. A fork starts each sidecar from its image, with fresh process state.

### Tools in a sidecar

A Resources Server whose config sets `tool_sidecar` serves its HTTP tools from a sidecar of the group instead of its
own process (`ToolSidecarResources` in `nemo_gym.environment`). Its seed declares the sidecar, and at
`/prepare_sandbox` it starts the tool host with the session ID and the task data its tools need. Three roles
share the attempt: the Resources Server (seed, session lifecycle, copying the tool state back), its tool host (the
tools, in the sidecar) and the verifier (`/verify`, where the verifier mode says). This server then:

| Step | What it does |
|------|------|
| Grant | Grants the provider's address for the sidecar's tool port (`sidecar(name).url(port)`, `http://<name>:<port>` on OpenSandbox) as `direct_http`. The agent sends the Resources session's cookies with each tool call. A provider with a shared loopback can use its local tool port when it independently confirms the named tool sidecar's address from the live group. The agent checks that binding on its borrowed group before using the grant. |
| Check | Probes that address from the main container before the agent is seeded, with `python3` or else `bash`; an agent image with neither fails the attempt for good. |
| Import state | For a tool that exports state, after the agent closes and before `/verify`, asks the Resources Server to copy the session's tool state out of the sidecar (`/tool_sidecar/import_state`), so the grader reads the final state. It runs before the group stops, whatever the verifier mode, so a verifier that executes nothing keeps `none`. Verification before import returns HTTP 409. If the Resources Server loses the imported state after a worker restart, it returns HTTP 503 so Gym can retry the attempt. |

The tool endpoint and its operations run together when a per-attempt service owns mutable state, as in
AutomationBench. The agent can call that service with `model_only` egress. The Resources Server keeps the rubric
and grades a snapshot after the agent finishes. A tool that needs host-held credentials can instead expose its
trusted endpoint through `BaseEnvironmentServerWithTools` and delegate individual operations to the sandbox.

The pairing needs `sandbox_provider`, `sandbox_config`, `resources_tool_transports: [direct_http]` and a provider
that runs sidecars; startup refuses anything else. Since the tools run in the group,
`network: model_only` is enough for the main container. A group without the declared sidecar fails the attempt for
good. Invalid Python requirements or missing imports during runtime installation reject preparation with HTTP 422.
Filesystem errors, provider failures, setup timeouts and a tool host that exits after launch allow a fresh attempt.
Failures to reach the host or copy its state also allow a retry.

The tool host exposes readiness and the FastAPI tool routes tagged `sidecar-tool`. It receives the attempt's session
ID and the task fields selected by `tool_host_task_data` at startup. A Resources Server can list extra config
fields its tools need in `tool_host_config_fields`. Choose values suitable for the provider's isolation.
For stateful tools, the Resources Server finishes the tool host over the provider handle and downloads its final
snapshot. The tool host publishes the snapshot after in-flight tool calls finish. A retried collection uses the same
snapshot. Tools whose grader needs no tool state skip collection entirely.
A tool sidecar currently requires the stock `simple_agent` with no agent-local `tools` configured. Its
direct HTTP tools remain available, including AutomationBench's SaaS APIs. Startup rejects other pairings. If a task
first declares its tool sidecar at seed, the Environment Server checks the agent before creating the sandbox group.
