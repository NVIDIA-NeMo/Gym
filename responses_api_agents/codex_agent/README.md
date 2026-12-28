# Codex Agent

Runs the OpenAI Codex CLI (`codex exec`) as a NeMo Gym agent server.

## Configure and run

[configs/codex_agent.yaml](configs/codex_agent.yaml) is the default harness definition.
The benchmark owns task data, preparation, verification, and task sandbox settings.
The harness owns its runtime and model/tool loop. The Environment Server binds the two
and closes the agent before verification. Codex borrows the task sandbox and runs its CLI
and shell/file tools inside it.

Run from the Gym repository root with Gym and the benchmark's preparation dependencies
installed. For SWE-bench Pro, save this composition as `run.yaml`:

```yaml
config_paths:
  - resources_servers/swebench_pro/configs/swebench_pro.yaml
  - responses_api_agents/codex_agent/configs/codex_agent.yaml
  - environment_servers/single_agent_turn_legacy/configs/single_agent_turn_legacy.yaml

single_agent_turn_legacy:
  environment_servers:
    single_agent_turn_legacy:
      resources_server:
        name: swebench_pro_resources_server
      agent_server:
        name: codex_agent
      resources_tool_transports: []
```

Supply the `policy_model` Gym Model Server, `policy_model_name`, and `sandbox` provider in
`model-provider.yaml`. The agent's `model` defaults to `${policy_model_name}` and remains
overridable. The sandbox must be able to reach the Model Server. Keep model sampling and
per-call output limits on the Model Server.

```bash
python benchmarks/swebench/pro/prepare.py

gym env start --config run.yaml --config model-provider.yaml

gym eval run --no-serve \
  --config run.yaml --config model-provider.yaml \
  --agent codex_agent \
  -i benchmarks/swebench/data/swebench_pro_benchmark.jsonl \
  -o rollouts.jsonl --limit 3 --concurrency 3
```

Environment Server is the default entry point for rollout execution. With the single-agent
session-based configuration, the collector calls Environment Server `/run`: seed Resources,
seed the agent, call its rollout-prefixed `/v1/responses`, close the agent, verify, then close Resources. Prepared
flat rows use `single_agent_turn_legacy`, an input/output adapter over `single_agent_turn`.
This composition is benchmark-independent: Environment Server owns the episode sequence.
For tasks with a Resources-owned sandbox, the harness borrows that sandbox.
The adapter converts row formats; execution uses Resources/Agent session APIs. Collection
does not call the agent's compatibility `/run`. No additional materializer is needed.
Pass the same configuration to startup and `--no-serve` collection; collection does not
inherit routing settings from the running servers.

### Switch harness or benchmark

To change a compatible harness, replace its config import, harness-specific settings,
the Environment Server's `agent_server.name`, and the collection command's `--agent`.
Keep benchmark data, preparation, and verifier settings unchanged. To change a compatible
benchmark, replace its Resources config/reference and prepared input, keeping the harness
definition unchanged. Check tool grants, task-image/runtime support, model API, and the
benchmark's declared `allowed_agents` before running a new pairing.

Use this explicit composition for now. `--agent` selects a configured agent; it does not
install or rebind one. The existing `--agent-type` swap and automatic benchmark-data lookup
still depend on legacy Agent-to-Resources bindings; they are not equivalent to this workflow.
A new pairing does not need another combined preset.

`configs/profiles/benchmark.yaml` is a swappable profile for benchmarks whose Resources server supplies no sandbox,
such as HLE. It leaves `resources_server.name` unset (`???`), so Gym composes this agent onto the benchmark's own
agent instance, and each session creates its own sandbox through the `sandbox` provider. That sandbox must reach the
model server by address, so the profile sets `use_absolute_ip: true` and keeps the head server and the agent itself
on `127.0.0.1`: the head server's config endpoint is unauthenticated, and an unseeded request to the agent runs the
harness on the Gym host. The profile sets the sandbox's lifetime (`ttl_s`), which OpenSandbox otherwise ends after
10 minutes. Supply the image in `sandbox_config.image`; set other `sandbox_config` keys under the profile's own
instance name, `codex_agent.responses_api_agents.codex_agent.sandbox_config`.
It sets `network_access: model_only`, so the sandbox reaches only the model server; a search preset
overrides it with `model_and_tools`. A restricted sandbox cannot download Codex, so supply
`sandbox_runtime_dir`.

HLE, HLE Diamond, GPQA and APEX Shortlist need no Environment Server setting: their judges serve no tools, so their
Environment Servers grant the agent none. This agent rejects a required `direct_http` grant with a 422, so a
benchmark whose Resources server serves its tools over direct HTTP does not pair with it.

## Runtime and model requirements

Use a pinned `codex_version` (default **0.144.4**), direct `SandboxAccess`,
and an absolute task workdir disjoint from the adapter directories under `/tmp` (`/` is accepted: a task
image without `WORKDIR` runs there, as Harbor starts it). Codex supplies its own shell and
file tools. Sessions also accept MCP tool grants (see [Gym MCP tools](#gym-mcp-tools)); required
direct HTTP grants are rejected. The task sandbox supplies isolation, so `sandbox_mode` must be
`danger-full-access`. No Codex CLI is required on the agent-server host.
With several agent workers, session routing sends each session's requests to the worker that seeded it.

The installer accepts Linux x86_64/aarch64 glibc and x86_64 musl/Alpine images; the task image needs bash
but no Python. POSIX sh installs a missing bash using apt-get or apk when running as root,
before invoking the Bash runtime installer; otherwise the image must provide it.
The pinned Node 22.19.0 build has no arm64 musl binary.
Older Alpine images use a checksum-verified private C++ library for Node. Runtime files live
under `/tmp/nemo-gym-codex-node-*`, and private `CODEX_HOME` configuration lives under
`/tmp/nemo-gym-codex-sessions/*`. Task HOME, XDG directories, Python, Node, libraries,
and PATH are preserved. The installer makes `apply_patch` available to the shell so a single command
can apply a patch and run tests. Rebuild preinstalled runtimes that lack this helper with the same installer.
By default Codex gets only `PATH`, `LANG`, `LC_ALL`, `HOME` and the XDG directories from the
sandbox. `inherit_sandbox_environment: true` instead passes the sandbox's whole environment,
as a harness started in the task container sees it (task variables such as `VIRTUAL_ENV` or
`OMP_NUM_THREADS`), keeping only `CODEX_HOME` and the Gym provider key private. Use it only with
remote providers, where that environment is the task's own. The local provider, and Apptainer
without `--cleanenv` or `--containall`, pass the agent host's environment instead, so Codex's shell
commands would also see the host's own `OPENAI_API_KEY`.
In both cases `SandboxAccess.env` is forwarded over the sandbox's values. A seed is rejected
with HTTP 422, before the agent connects to the sandbox, when an entry's name begins with
`CODEX_`, `OPENAI_` or `NEMO_GYM_` or is not a shell variable name, or when its value holds a
NUL character: see
[Check the environment variables of a borrowed sandbox](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#check-the-environment-variables-of-a-borrowed-sandbox).
Codex's shell commands inherit Codex's environment, and Gym sets no `OPENAI_*` variable in it.
The Gym model provider takes its address from the generated `config.toml` and its placeholder key
`gym` from `NEMO_GYM_CODEX_API_KEY`. A task's own `OPENAI_API_KEY` and `OPENAI_BASE_URL` (from the
sandbox environment with `inherit_sandbox_environment: true`) therefore reach those commands
unchanged and never change where Codex sends its model calls.
Codex sends those calls to the loopback forwarder that `sandbox_launcher.mjs` runs on `127.0.0.1`.
When Codex's environment holds a proxy variable (`HTTP_PROXY`, `HTTPS_PROXY` or `ALL_PROXY`, in
either case), the launcher adds `127.0.0.1` to both `NO_PROXY` and `no_proxy`, so a task's proxy
carries its commands' traffic and not Codex's model calls. Each of the two keeps its own entries,
or takes the other one's when it has none, and a `no_proxy` whose whole value is `*` stays
unchanged.
Installation errors retain the command, exit status, stdout, and stderr. Runtime compatibility
must still be checked on actual task images; a mocked installer test is not image validation.

Codex 0.144.4 uses the streaming **Responses API**. Use a sandbox-reachable Gym Model Server;
Gym adapts Responses to Chat Completions where supported. Requests retain the rollout capture
key, reasoning, and tool history. Codex sends `prompt_cache_key`, which some hosted NIM Chat
endpoints reject. A deployment that removes that option is a separate compatibility bridge,
not evidence of direct endpoint compatibility.

For custom models, set `model_context_window` to the served limit and optionally
`model_auto_compact_token_limit` below it. Both must be positive integers; an explicit
compaction threshold must not exceed 90% of the explicit window. The pinned CLI also clamps
unknown-model metadata to a 272,000-token context and 90% compaction threshold. These are
context-management controls, not generation budgets.

### Subagents

Codex offers its subagent tools as the `collaboration` namespace when the catalog entry of the
model states `multi_agent_version: v2` (see `model_catalog_json` and `agents_enabled` under
[Configuration](#configuration)). A Gym model server carries them on the streaming Responses path:

- The model server offers each tool to the engine as a function named `collaboration__<name>`, and
  it returns a call to Codex with the namespace and the tool name.
- Codex sends each message that an agent gets from another agent as an `agent_message` input
  item: the task of a spawned subagent, a message to a running agent, and a subagent's final answer
  to its parent. The model server converts the item into a user message with the same text.
- By default a subagent's first request holds its parent's conversation, then developer messages,
  then the task. `vllm_model` sends those developer messages with the `developer` role, which a
  chat template may not render: the chat template of `Qwen/Qwen3-8B` renders no message of that
  role. With `replace_developer_role_with_system: true` it sends them as system messages, which a
  chat template that admits a system message only at the start refuses. With
  `fold_nonleading_system_messages: true`, with or without the replacement, it sends them as user
  messages.
- Training token capture delivers one chain of model calls per rollout (see
  [Training on External Agent Harnesses](https://docs.nvidia.com/nemo/gym/main/tutorials/training-tutorials/external-agent-harnesses)).
  By default a subagent's first call continues the call of its parent that spawned it, so the
  subagent's calls form a branch of the parent's chain and are not delivered. Capture delivers
  the parent's calls under two conditions. First, the scored response is attributed to the
  parent's last call. Second, the engine's prompt for the request that carries the subagent's
  answer starts with the tokens of the parent's earlier calls. Otherwise the rollout is masked.
  The second condition fails with an engine that renders every request anew by a chat template
  that leaves out the reasoning of the assistant turns before the last user message, because the
  answer reaches the engine as a user message. A developer message that Codex adds later in a
  conversation has the same effect when `fold_nonleading_system_messages` sends it as a user
  message.

These request forms are those of Codex 0.172.0.

## Requests, results, and lifecycle

Input is a string or one user message with text and base64 data-URI `input_image` parts, optionally preceded by a text system/developer message.
Configured `system_prompt`, request `instructions`, and that preceding message become Codex
developer instructions in that order. Unsupported conversation input, other media, required
direct HTTP tools, provider overrides, and extra host config are rejected before activation.

The adapter stages prompt images at `/tmp/nemo-gym-media/<sha256>.<ext>` and passes each occurrence with
`codex exec --image`. Codex shows these paths beside the images; content-based names keep them stable across
rollouts of a task. Staged files remain in borrowed sandboxes after close. Codex 0.144.4 puts images in their
supplied order before all prompt text, uses `detail: high` regardless of the requested detail, and resizes images
over 2048 px on a side or 2,500 tiles of 32 px. For example, a 2400x2400 PNG becomes 1600x1600. GIF is re-encoded
as PNG. These native processing limits cannot be disabled. Image-only prompts are supported in sessions;
local execution rejects images with HTTP 422. Exported conversations retain images as data URIs. When the native
transcript shows fewer images than supplied, completed, output-limit and context-limit runs fail with HTTP 502
instead of scoring an answer made without all prompt images. Wall-time limits and other reported model failures
keep their existing outcomes.

Request `max_output_tokens`, `temperature`, `top_p`, reasoning controls, and unsupported tool
policies are rejected rather than ignored. Codex cannot enforce these request-level controls
for a custom Gym provider. Set per-call generation settings on the Model Server and inspect
captured requests to verify the effective values. A configured `reasoning_effort` is likewise
rejected in sandbox sessions unless `model_server_forwards_reasoning_effort: true` records the
operator's check that the Model Server forwards Codex's `reasoning` field unchanged to a
backend that honors it, for example a Model Server that relays Codex's Responses requests
unchanged to an OpenAI Responses endpoint. Confirm `reasoning.effort` in captured model calls.
An explicit request model must match the configured model.

Session identity, immutable seed binding, seed and close locks, and fences use Gym's
shared agent-session implementation. Setup returns a session cookie only after installation
succeeds. Failed setup with failed cleanup retains cleanup-only state through
`AgentSessionSetupError`: activation/reseeding are rejected, and close can retry.

Each session supports one logical activation. Identical requests join the running invocation
or replay its result/error; changed requests are rejected. A disconnected HTTP waiter does
not cancel the invocation. Session close owns cancellation. The shared fence and saved reply of a successful close
last `session_close_retry_window_seconds` (default 300 seconds) without renewal on retries.
Stale cookies never fall back to host execution. State is process-local; Resources/provider
own sandbox expiry and crash recovery. There is no separate per-agent session-expiry timer.

Harness execution uses `nemo_gym.agents.utils.sandbox_session.SandboxSession`, shared with Hermes.
The adapter stages its worker input and collects its own output. The shared session
uploads the supervisor at activation and owns its control files and log access; the common lifecycle
confirms process cleanup, captures artifacts, then releases the provider connection or
owned sandbox. Concurrent closes share that work; missing evidence or failed release remains retryable,
and interrupted activations keep captured observations after session files are removed.
`supervisor_client.py` handles controller-side launch/stop commands; `process_supervisor.sh`
runs inside the sandbox. Benchmark Resources session identity/verdict state stays separate.
Missing worker identity or exit diagnostics become `runtime_info_unavailable` or
`worker_exit_code_unavailable` observation gaps. When Codex fails before it starts a turn, the end
of its stderr (MCP grant headers redacted) is added to the error and kept as an `agent_startup_failed`
gap. Positive cleanup confirmation remains
required; the adapter validates the captured terminal events without inventing an exit code.

One shared Linux supervisor per activation fences delayed launches.
The supervisor stops live harness-group processes. On timeout or close it also kills, within
the cleanup deadline, the harness's descendants in other process groups (typically tools in
their own sessions) and processes that inherited the harness's `NEMO_GYM_SUPERVISOR`
environment marker, such as services a tool daemonizes during the stop. Processes that left
the harness before the stop, typically services from completed tools, remain for the sandbox
owner to stop later.
Natural CLI exit cannot distinguish unfinished tools in other sessions from services;
those processes may still change task files. The stop-time cutoff also has PID races and
cannot classify later service forks. It is not a security boundary.
Services must use task-owned files rather than the temporary agent session directory.
Close confirms the receipt before cancelling provider execution,
then removes adapter-owned files and disconnects. Missing/negative termination evidence
blocks verification. Missing evidence stays retryable; a final negative receipt releases
the borrowed connection without making the failed activation gradable. The borrowing
agent never destroys the sandbox.
Cleanup coordinates lifecycle; it is not a security boundary against hostile task code.
The supervisor and the shared `harness_runner.sh` are bash scripts, and `sandbox_launcher.mjs` runs on
the runtime's private Node, so a task agent's `pkill -f python3`, `pkill python3` or `killall python3`
does not end Codex, as it would not under Harbor.

### Tool commands versus the harness

The model's tool commands run as the same user as the harness. By default they also share its
pid namespace, so `pkill -f python`, `pkill -f node` or `kill -9 -1` can end the episode.
Three layers keep that apart:

- **`tool_pid_namespace: true`** (off by default) runs every tool command (`exec_command` and
  `write_stdin` sessions, the shell tool, `apply_patch`, file reads) in a nested pid namespace.
  Codex 0.144 reaches it through `$CODEX_HOME/environments.toml`: one stdio exec-server
  environment and no local one. The exec-server is the native Codex binary, linked as
  `nemo-gym-tool-host` and started as pid 1 by an uploaded bwrap (`tool_pid_namespace_bwrap_path`,
  default the bwrap provider's `bwrap_path`). The namespace has the same filesystem, `/dev` and
  network as the sandbox and a fresh `/proc`: tools see only each other. As pid 1, the tool host
  ignores SIGKILL from inside, and `kill -1` skips it. Tools also keep managing their own
  processes, because they share one namespace. Seed fails if the namespace cannot be created.
  A sandboxed root needs the bwrap provider's `allow_nested_userns: true`. The generated
  config disables the orchestrator `skills` tools, so the model sees the same tools as before.
  Validated with Codex 0.144.4 (`codex_version`); `codex exec-server` is marked experimental
  upstream and `environments.toml` rejects unknown fields, so test a new version before
  using the flag with it.
  **Validated on the bwrap provider only.** There each exec already has its own pid
  namespace and no capabilities, so the nested namespace changes little else. On another
  provider (`tool_pid_namespace_bwrap_path` set, a bwrap that runs in the task image, and
  unprivileged user namespaces): tools lose root's capabilities (`--cap-drop ALL`, so
  `apt-get` or `chown` fail), cannot see or signal services the image or the seed started,
  and every process a tool daemonizes dies when Codex exits (pid 1 with `--die-with-parent`).
- **Process names.** The supervisor and runner are bash scripts, so their command lines
  contain neither `python` nor `python3 -`.
- **Stop signals.** The supervisor counts a SIGTERM/SIGINT/SIGHUP as a stop only once
  `stop.request` exists; controllers stop it through that file. Others are ignored and
  reported in the `harness_signals_ignored` gap.

If a harness process dies anyway and nobody stopped it, the error and gaps say
`harness_killed`: the supervisor left no receipt after the launch shell was signalled, or the
runner exited with 128+N, N up to 64 (it or Codex ended by signal N; 137 is also an OOM kill).
The label is `agent_killed_harness` only with positive evidence that tools signalled the
supervisor: at some point in the turn, the supervisor ignored a stop signal, and `tool_pid_namespace`
is off. It does not say that such a signal ended Codex: another kill, such as an OOM kill (137), may
have done that. With
`failure_artifacts_dir` set, `failure.json` records the evidence beside the session's logs.

`responses_api_agents/codex_agent/tests/tool_namespace_check.py` checks all of this end to end against a
real bwrap. Its optional mode runs the real Codex CLI. See
`responses_api_agents/codex_agent/tests/test_bwrap_tool_namespace.py`.

Responses and close observations preserve text, reasoning, tool events, partial output,
CLI aggregate usage, and sandbox hostname/PID/version. Wall-time and the pinned CLI's explicit
model-output-limit event yield incomplete, potentially gradable work. Reported provider failures retain partial output and classified cause; the Environment Server decides grading and episode retries. Worker and cleanup failures remain execution errors. Only Resources determines reward.

A turn that ended on a model request above the model's context window is returned `incomplete`,
without an error, with the cause `model_context_limit` in `metadata.ng_agent_outcome`.
`SimpleResponsesAPIAgent.report_context_limit` writes that cause: see
[Report a cause; let the environment decide](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#report-a-cause-let-the-environment-decide).
The Environment Server verifies an `incomplete` response under every outcome policy. The invocation in
the close observations is `incomplete` with the error type `context_limit`. The agent reads this
ending from Codex's final error. Codex 0.144.4 and 0.172.0 have their own message for the error
code `context_length_exceeded`: `Codex ran out of room in the model's context window. Start a new
thread or clear earlier history before retrying.` Both report it when the code arrives in a
`response.failed` event. Codex 0.172.0 also reports it when the code arrives with the HTTP status
400. Codex 0.144.4 reports the body of that answer instead, and the agent reads the code from the
body. The response keeps the usage of the turn's answered requests. When Codex reports its own
message for this ending, the last token total in its session file is the size of the context window
that Codex assumes. The agent does not read that total as usage. `vllm_model` sends the code when
`propagate_context_overflow_errors` is true and the engine's refusal names the context window. It
sends the code in a `response.failed` event when `stream_keepalive_s` had already opened the
stream. Without `propagate_context_overflow_errors` it answers such a request with an empty
response at the output limit, and the turn ends as at the output cap. A request that was refused
with the status 400 without that code stays `failed` with `model_request_error`. The agent does not
read the engine's message. `vllm_model` also sends the code when the engine names the context
window because the request's own output budget exceeds it. `refit_output_budget_to_window`, on by
default, first sends such a request once more with a lower budget. A turn that still ends on that
refusal is returned `incomplete` too.

`verify_after_agent_error: true` grades a failed run the way Harbor grades after any agent
exit: a nonzero or signalled Codex exit, a failed turn, or a missing `turn.completed` returns a
`failed` response (`incomplete` if the run also hit its time limit; the error is in
`metadata.graded_agent_error`) with no classified cause instead of an execution error, so the
Environment Server still verifies it. It applies only when Codex started a turn, the supervisor
confirmed cleanup, the Codex error that ended the run names no model-endpoint transport or
429/5xx failure, and the sandbox still reports running and answers a probe command. A lost or
unresponsive sandbox, an unconfirmed cleanup, and an endpoint outage stay execution errors, so
the episode is retried. A reported provider failure keeps its classified cause, so the
Environment Server's outcome policy decides it as before, and a run that failed before its first
turn stays an execution error that carries Codex's stderr.

The endpoint check reads only the failure that ended the run, after its last model output:
`turn.failed` and the last error event before it, or the last event when Codex was killed while
it still retried or waited for the network. A retry followed by model output was recovered, so
a later unrelated failure (an OOM kill, say) is still graded. It knows Codex 0.154.0's messages:
`unexpected status` 429, 500, 502, 503 or 504, its `high demand` message for a 500, `exceeded
retry limit, last status: 429`, `Reconnecting... waiting for network`, and a stream disconnect
from a transport error, a closed stream, a failed send or the SSE idle timeout. The output
cap's `stream disconnected before completion: Incomplete response returned, reason:
max_output_tokens` is not an endpoint failure, and neither is Codex 0.163.0's text for the
cap, the same message without the `stream disconnected before completion: ` prefix. A run
that completed or hit its time limit is not a failed run, so the check never applies to it.

`raise_oom_score_adj: true` raises the score of Codex and everything it starts to 1000 (to 0
when the sandbox starts it below zero), so a memory-cgroup OOM kill picks agent work rather
than the sandbox's exec daemon or the supervisor. Docker's equivalent daemon runs outside the
container's memory cgroup. The runner records the change in the supervisor's `output.log`.

`report_agent_sandbox_oom: true` returns a `failed` response of the failure kind
`provider_oom_killed` for a run whose whole sandbox the provider reports killed at its memory
limit while Codex ran. The Environment Server's `agent_outcome_policy` then decides the episode.
`SimpleResponsesAPIAgent` builds that response for every adapter whose sandbox session it finds:
see [Report a sandbox killed at its memory limit](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#report-a-sandbox-killed-at-its-memory-limit).
With the default `false`, the provider's failure is raised as the run's error. The episode is
then not verified.

Sessions build `response.output` from Codex's session record, so it shows the model's own tool calls. `codex exec
--json` reports each tool as the command Codex executed: `/bin/bash -lc '<cmd>'` with the shell's own quoting, without the
model's other arguments (`workdir`, `yield_time_ms`), `write_stdin` polls merged into the first command's result, calls
listed by completion rather than by when the model made them, and display IDs (`item_0`) for call IDs. The record holds
each `function_call` and `custom_tool_call` as the model sent it, with its `name`, `namespace`, arguments (for
`exec_command`, the `cmd` and `workdir` as written) and `call_id`, in the model's order, with each result under its call's ID,
and the assistant messages and reasoning text between them. Results are the text the model read, including Codex's
`Chunk ID` / `Process exited with code` envelope. Encrypted reasoning is left in the observations.

The Harbor Environment Server exports these items to `/logs/agent/trajectory.json` for a task folder's verifier. For a call
whose arguments are JSON, the name, arguments, call ID, order and result are those Harbor's own Codex agent exports from the
same record: an MCP call keeps its bare tool name (the namespace is in `extra.nemo_gym.namespace`), a free-form
`apply_patch` call (a `custom_tool_call`) has its text as the argument `input`, and a web search is a `web_search_call` call
with the arguments `action_type` and the action's `query`, `queries` or `url`. The rest of the trajectory differs from
Harbor's:

- An assistant message is a step of its own, not grouped with the calls of the same model request.
- Steps carry no timestamps or per-request metrics.
- Reasoning that has both text and a summary exports the text; Harbor exports the summary.
- Arguments that are not JSON export as `{}`, with the raw text in `extra.nemo_gym.raw_arguments`; Harbor exports
  `{"input": <raw text>}`.
- An image result is `[image]`, not an image part.
- A web search has an empty result; Harbor's has no content.

Only the record's `response_item` lines hold what the model produced and the results Codex gave it. Lines of every other
kind are left out: the runtime events, turn settings, compaction summary and world state, inter-agent delivery, and the
`token_usage_record` (one per model response), `retained_context`, `security_risk_score` and `realtime_item` lines that
0.154.0 and 0.155.1 also write. A line of a kind none of the checked versions (0.144.4, 0.154.0, 0.155.1) writes is
left out as well, because Codex adds such kinds between releases; the observations then carry an
`unknown_session_records_skipped` gap that counts them by kind, and the agent server logs a warning.
The observations' tool calls and their timing, in sessions and local `/run` execution alike, are read from the same
`response_item` lines and leave out the same other lines, so a 0.154.0 or 0.155.1 record keeps its tool timing. A line
that is not a JSON object, has no kind, or is a `response_item` that is not a Responses item could have held a call: the
observations then carry an `agent_artifact_record_unparseable` gap for it and a `tool_timing_unavailable` gap.

`response.output` falls back to the CLI events when the record cannot stand in for them: it is missing or unreadable
(including a line whose values have a shape Codex does not write, or one nested too deeply to decode), holds a second
session, a line with no kind, or a `response_item` with no payload or an item type with no mapping, has a call with a
blank ID or name (the export of the trajectory rejects one), or has a result without an open call or a call ID used
twice. When that output has tool calls, the observations carry a `tool_calls_in_executed_form` gap naming the reason, and
the agent server logs a warning with it. The exported trajectory does not mark the fallback. Local `/run` execution
still builds its output from the CLI events.

The record also cannot stand in when it is behind the CLI events. Codex hands each record line to a writer task, so a
run that is killed, for example at its time limit, can end with lines unwritten for work the CLI has already reported,
and output built from that record would end before the run did. The CLI and the record do not match item for item, so
three kinds that do are compared:
- the CLI's `agent_message` items against the record's assistant messages, by count;
- the CLI's finished `command_execution` items of the form `<shell> -lc '<cmd>'` (or `-c`) against the record's
  `exec_command` calls, by the command's text: each call stands for one finished command of the same `cmd`;
- the CLI's finished `mcp_tool_call` items against the record's calls in an `mcp__` namespace, by count.

When the CLI shows a finished command that no call is left for, or more messages or MCP calls than the record holds,
`response.output` is the CLI's, and the `tool_calls_in_executed_form` gap says what the record lacks, for example
`the session record is behind the CLI events: it lacks 1 finished command, 1 agent message`. A command or MCP call
that had not ended is not compared (the next paragraphs say what result its call gets), and a record that holds more
than the CLI shows is used as it is. Commands and MCP calls are not compared when the record has a call of a tool
other than `exec_command`, `write_stdin`, `update_plan`, `apply_patch`, `view_image`, a web search or an MCP tool,
such as another shell tool: the CLI can show that call's work as commands or MCP calls of its own.

The CLI prints a command as its argv joined with shell quoting, which parses back to the call's `cmd` exactly, so a
finished command of a complete record always has the text of its call.

What this does not notice:
- A missing finished command whose text is also that of a call the CLI shows no finished command for (the same
  command called twice, one of them still running).
- A missing MCP call, when the record also holds an MCP call that had not ended.
- A missing message, when Codex compacted the context itself earlier in the run: it records its summary as an
  assistant message that the CLI does not show.
- A missing call of a tool that is not compared, such as a final `apply_patch`, `update_plan` or web search.

Codex starts each call while the model's response streams and runs the calls of a batch at once where the tool
allows it, but writes their results to the record only after the response ends, in call order; the CLI reports each
tool when it ends. A run stopped before a result was written can therefore have it in the CLI events but not in the
record. A call the record leaves without a result then takes the CLI's result for it (a command's output with its exit
code when not 0, or an MCP tool's text or error) when both show the same call and no other call or CLI item, finished
or not, matches it:
- an `exec_command` call whose `cmd` is the command the CLI shows finished;
- an MCP call whose namespace is `mcp__<server>` and whose name and arguments are the tool and arguments the CLI
  shows, with each character of the server and tool names other than a letter, digit or `_` written as `_`, as Codex
  names them for the model.

Display IDs are never matched to calls by position. The observations carry a `tool_results_from_cli_events` gap
naming those calls. An `apply_patch` or `update_plan` call stays without a result: the CLI shows the first only as the
paths it changed, which does not identify the call, and the second without a result.

A command the CLI shows still running, under the same rule, takes the output of the CLI's latest `item.updated` for it
as a result with the status `incomplete`: the output so far, which the model never read. The gap marks its call
`(partial)`, and the exported trajectory sets the result's `extra.nemo_gym.status` to `incomplete`. A command that showed
no output stays without a result. Codex 0.144.4, 0.154.0 and 0.155.1 send `item.updated` only for the plan, not for a
running command or MCP call, so with them a command that had not ended stays without a result, as does an MCP call.

Native session transcripts supply tool-call IDs and outcomes. Codex disables its native HTTP 429 retries, so `sandbox_launcher.mjs` runs it behind a loopback forwarder on the runtime's Node that retries a 429 twice, honoring `Retry-After` up to 30 seconds. The forwarder retains request statuses and invocation correlation across retries; the cumulative totals in Codex's session files supplement CLI totals when a failed turn omits them. A turn stopped at its output or wall-time limit reports unknown usage, because neither total covers every call: Codex records no usage for an output-limited response and writes a call's token count only after the call's tools finish. A run stopped before any model call reports zero. Missing/default-zero cache and reasoning details remain unknown, with observation gaps.
Compare CLI totals with captured model calls; do not interpret unavailable usage as zero.
Under training token capture, the response's `id` is the served response ID of the root thread's last model call, which the forwarder reads from each response stream, so terminal attribution can match the scored response to that call. A compaction summary request and a child thread's calls are skipped: after a compaction, the last call after the summary is the scored one. When no relayed call names one served response, the `id` stays a fresh `resp_` ID, as it is without capture. It also stays fresh when the last root call's stream named nothing because one of its SSE events was over the forwarder's 8 MiB read limit: that event may have named the scored call, so an earlier call is not named.

Session transcripts remain separate per Codex thread. The root keeps the episode invocation
ID; children use `<episode-invocation-id>.<codex-thread-id>`. The request forwarder applies
the same mapping to capture headers, without changing the rollout route or request body.
Parent links come from session metadata, and spawning tool references come from the parent's
`spawn_agent` result. A child's completion status comes from its own terminal events, not
the root process exit. Unsupported or incomplete hierarchy metadata remains an observation
gap; it must not be treated as a fully attributed training trajectory. This mapping is tested
with Codex 0.144.4, including child compaction.
Known model-metadata/compaction warnings remain visible as gaps after clean completion or a gradable model/wall-time limit.
So does the deprecation notice of the `multi_agent` key of `[features]`, with the gap code `config_key_deprecated` (see `features` under [Configuration](#configuration)).

`sandbox_install_timeout_seconds` defaults to 600 and `session_close_timeout_seconds` to 60;
both must be finite and positive. Measure setup time, supervisor process/memory cost, and close
latency before scaling. Inference support does not establish training token-ID/logprob support.

## Legacy direct-agent quick start

### env.yaml

For the OpenAI API:

```yaml
openai_api_key: sk-...
```

For any endpoint that serves the OpenAI Responses API over SSE:

```yaml
openai_api_key: EMPTY
```

and set `openai_base_url` (must include `/v1`; Codex appends `/responses` itself).

### Launch

For a quick eval against OpenAI (or any Responses endpoint set via `openai_base_url`), pass the resources server config, which includes the agent server config:

```bash
gym env start --resources-server reasoning_gym/reasoning_gym_codex_agent
```

#### Against a Gym model server

Every Gym model server serves the streaming Responses dialect Codex speaks on `POST /v1/responses` (`SimpleResponsesAPIModel` sanitizes the request and synthesizes the SSE stream), so Codex can run against any backend Gym serves — vLLM, OpenAI, an inference provider. Set the agent's `model_server` ref to that server (it takes precedence over `openai_base_url`); the harness resolves the provider `base_url` to it.

`reasoning_gym_codex_agent_model_server.yaml` wires the agent's `model_server` ref to `policy_model`. Compose it with any model server (here a vLLM serving `policy_model`):

```bash
gym env start \
  --resources-server reasoning_gym/reasoning_gym_codex_agent_model_server \
  --model-type vllm_model
```

This path needs only the model server's `policy_base_url`, `policy_api_key`, and `policy_model_name` (in `env.yaml` or as `+` overrides) — no `openai_*` vars.

### Run the agent

```bash
gym eval run --no-serve \
    --agent reasoning_gym_codex_agent \
    --input resources_servers/reasoning_gym/data/example.jsonl \
    --output codex_rollout.jsonl \
    --limit 1
```

For the model-server config above, use `--agent reasoning_gym_codex_agent_model_server`.

### Smoke test

Check the streaming `/v1/responses` dialect and the real-CLI seam without a full rollout. Launch a model server, then take its URL from the `gym env start` log (`'url': 'http://127.0.0.1:<port>'`):

```bash
gym env start --model-type vllm_model \
  +policy_base_url=https://integrate.api.nvidia.com/v1 \
  '+policy_api_key=${oc.env:NVIDIA_API_KEY}' +policy_model_name=meta/llama-3.1-8b-instruct

# 1. the endpoint speaks the streaming Responses dialect:
curl -N $URL/v1/responses -H 'content-type: application/json' \
  -d '{"model":"x","stream":true,"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"2+2?"}]}]}'

# 2. the real Codex CLI runs against it:
mkdir -p /tmp/codex_home && cat > /tmp/codex_home/config.toml <<EOF
model_provider = "gym"
[model_providers.gym]
name = "gym"
base_url = "$URL/v1"
env_key = "OPENAI_API_KEY"
wire_api = "responses"
EOF
CODEX_HOME=/tmp/codex_home OPENAI_API_KEY=local \
  codex exec --json --ephemeral --skip-git-repo-check "What is 2+2?" < /dev/null
```

## Description

The agent runs `codex exec --json` as an async subprocess for each request. Codex handles all tool execution (shell commands, file edits, MCP tool calls) internally in a per-rollout scratch working directory. The agent parses the JSONL event stream into NeMoGym output items and forwards the response to a resources server for verification.

Codex talks to the model via the OpenAI Responses API over SSE (`wire_api = "chat"` was removed from Codex). This means it can connect to OpenAI directly, to any endpoint implementing the streaming Responses API, or — via the agent's `model_server` ref — to any NeMo Gym model server, since every Gym model server serves the streaming Responses dialect by sanitizing the request (extra bookkeeping fields, `namespace` tool specs are flattened to plain functions) and re-emitting its complete response as a synthesized SSE stream (see `nemo_gym/models/responses_streaming.py`).

Each request gets a fresh `CODEX_HOME` with a generated `config.toml` that pins a Gym-owned model provider (no `codex login` needed — the `openai_api_key` config value is handed to the subprocess as `OPENAI_API_KEY`, the provider's `env_key`), sets `approval_policy = "never"`, and disables everything that would make a rollout depend on ambient host state or phone home: analytics, update checks, on-disk history, server-side web search, and the multi-agent tool (`features`). Session persistence is disabled via `--ephemeral`. The `CODEX_HOME` and scratch working directory are removed after the run, so rollouts cannot contaminate one another.

For legacy callers, Codex is auto-installed lazily on the first local invocation via npm or a local Node.js binary if not already on PATH.

## Configuration

```yaml
codex_agent:
  responses_api_agents:
    codex_agent:
      entrypoint: app.py
      resources_server:
        type: resources_servers
        name: my_verifier
      concurrency: 32
      model: null
      openai_api_key: ${openai_api_key}
      openai_base_url: null
      sandbox_mode: danger-full-access
      timeout: 600
      system_prompt: null
      reasoning_effort: null
      codex_version: 0.144.4
      cwd: null
      stream_idle_timeout_ms: null
      request_max_retries: null
      stream_max_retries: null
      extra_config: {}
      features:
        multi_agent: false
        code_mode: false
```

- `concurrency`: max simultaneous `run()` calls
- `model`: model name written into the generated config. `null` uses the Codex CLI's own default; Gym model servers substitute their configured model anyway, so this mainly matters for direct endpoints
- `openai_api_key`: API key for the endpoint, or any non-empty string for local endpoints
- `openai_base_url`: if set, used as the provider `base_url` (include `/v1`; Codex appends `/responses`). Leave null for the real OpenAI API
- `sandbox_mode`: Codex sandbox policy for model-generated shell commands (`read-only`, `workspace-write`, `danger-full-access`). The default is `danger-full-access` because Gym environments are expected to provide their own isolation (mirroring the Claude Code agent's skip-permissions default); OS-level sandboxing (Landlock/seccomp) is unavailable in many containers
- `timeout`: per-request wall-clock seconds
- `model_context_window`: optional served context window for Codex's context accounting
- `model_auto_compact_token_limit`: optional compaction threshold, at most 90% of an explicit context window
- `tool_output_token_limit` sets the token budget for each tool result in Codex history, including sandbox sessions. Omit it to keep the Codex default. Individual tool calls can still request less.
- `system_prompt`: inserted as a `developer` role message via Codex's `developer_instructions` config. The data's system message (if any) is appended after this
- `reasoning_effort`: passed as `model_reasoning_effort` (e.g. `low`, `medium`, `high`)
- `codex_version`: **required** — npm version pinned on auto-install. Every config must pin an explicit version so runs are reproducible and cannot silently drift as new Codex releases land; version bumps become explicit, tested changes
- `cwd`: working root handed to `codex exec --cd`. `null` creates a fresh temp dir per request and removes it afterwards
- `stream_idle_timeout_ms`: provider stream idle budget. Gym model servers emit the synthesized SSE only once the full response is computed, so this must cover an entire generation; `null` defaults it to `timeout * 1000`
- `request_max_retries`, `stream_max_retries`: the provider's resends of a request that fails before its stream starts, and reconnects after a stream drops. `null` (the default) leaves Codex's own defaults. Unlike `extra_config`, they also apply to sandbox sessions
- `extra_config`: extra `config.toml` content deep-merged over the generated base config — add MCP servers, feature flags, `model_verbosity`, etc. Per-rollout Gym MCP entries take precedence on name collisions
- `features`: the generated `[features]` table. The defaults turn off `multi_agent` and `code_mode`, whose tools reach an engine only through a model server that carries them ([Subagents](#subagents) states what the subagent tools need). A `null` entry is left out, so the CLI uses its own default, as a launch without a Gym config does; set that only for such a model server or for one that relays Codex's requests unchanged. Codex 0.168.0 to 0.172.0 mark `multi_agent` as deprecated and print a notice for the key before the turn starts. The notice says that the key keeps its effect, so a sandbox session reports it as an observation gap and does not fail the turn. A deprecation notice with another text fails the turn. Codex 0.172.0 prints no notice and offers no subagent tools with `multi_agent: null` and `agents_enabled: false`. Unlike `extra_config`, it also applies to sandbox sessions
- `model_catalog_json`: absolute path of a model catalog file, written into the generated config under the same name. Codex then takes its model catalog from that file instead of its bundled one, so a `model` the bundled catalog does not list gets the metadata of the file's entry with that `slug` (for example its tool set and base instructions) rather than Codex's fallback metadata. The entry decides the tool set ahead of `features`: with an entry copied from a bundled code-mode model, Codex offers the free-form `exec` tool although `features` sets `code_mode: false`, so name such a catalog only when the model server can carry that tool. `codex debug models --bundled` prints the bundled catalog in the file's format, `{"models": [...]}`. The file must exist where Codex runs (in a sandbox session, inside the sandbox) and be in the format of `codex_version`; the adapter does not write it, and Codex stops before its first model call when it cannot read the file. Codex resolves a relative path against its per-run `CODEX_HOME`, so only an absolute path is accepted. `null` (the default) leaves the key out. Unlike `extra_config`, it also applies to sandbox sessions
- `agents_enabled`: the `enabled` key of the generated `[agents]` table. `true` writes `enabled = true`, `false` writes `enabled = false`, and `null` (the default) leaves the table out, so the CLI uses its own default. `false` removes Codex's subagent tools (the `collaboration` namespace), which a catalog entry with a `multi_agent_version` adds to the request even when `features` turns `multi_agent` off; an entry without that key adds none. The setting needs a Codex version that knows the key, and it is verified with Codex 0.163.0. Codex 0.144.4, the `codex_version` that `configs/codex_agent.yaml` pins, does not know the key and stops with a configuration error. Configuration validation therefore refuses `true` or `false` together with a `codex_version` of 0.144.4 or older. An older version is assumed not to know the key. A version between 0.144.4 and 0.163.0 is unverified and is not refused. Only a `codex_version` of three numbers, such as `0.144.4`, is compared; another form, such as `latest`, is not refused. Unlike `extra_config`, it also applies to sandbox sessions
- `sandbox_logs_dir`: sandbox sessions only. After Codex stops, copy its session rollouts (`CODEX_HOME/sessions/**/rollout-*.jsonl`, with per-call token counts and timestamps, also for a run stopped at its time limit) to `<sandbox_logs_dir>/sessions` before the session directory is removed, as Harbor does with `/logs/agent`. The copy runs under `timeout`, which the sandbox image must provide. For the copy's time limit and for where a failed copy is recorded, see [Keep harness records in a sandbox log directory](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#keep-harness-records-in-a-sandbox-log-directory). Default `null` (not copied)
- `tool_pid_namespace`, `tool_pid_namespace_bwrap_path`: task-sandbox sessions only (ignored on the local `/run` path). Run Codex's tool commands in a nested bwrap pid namespace; see [Tool commands versus the harness](#tool-commands-versus-the-harness). The bwrap path defaults to the bwrap sandbox provider's `bwrap_path` and must be an executable on the agent host
- `failure_artifacts_dir`: task-sandbox sessions only. An agent-host directory where a failed activation (or one whose supervisor left no receipt) keeps the session's supervisor and Codex logs and a `failure.json` before the sandbox is released. Default `null` (off)
- `mcp_tool_timeout_seconds`: per-call timeout for Gym MCP tools, written as `tool_timeout_sec`; a call that runs longer returns an error to the model. At most `timeout`. `null` leaves the pinned CLI's default of 300 seconds

For the full set of Codex config options see the [Codex configuration reference](https://developers.openai.com/codex/config).

## Gym MCP tools

When the resources server exposes Gym-owned MCP tools (an `MCPResourcesServer` returning MCP metadata from `/seed_session`), the agent writes a per-rollout `mcp_servers` entry into the generated config.toml: a streamable HTTP server pointing at the resources server's `/mcp` endpoint, with the per-rollout session token carried on a custom header via `http_headers`. Codex advertises these tools to the model as a `namespace` tool spec named `mcp__<server>` (Codex writes `-` in a server name as `_`); the Gym model server flattens them to plain `mcp__<server>__<tool>` functions on the way in and splits the names back on the way out, so third-party models can call them. Codex also adds its MCP resource helper tools (`list_mcp_resources`, `list_mcp_resource_templates`, `read_mcp_resource`) whenever an MCP server is configured. Responses record an MCP call by its bare tool name, such as `finish`, so `/verify` sees the same names as over `direct_http`.

Sessions use the same entries for each MCP tool grant. To pass one, set `expose_tools_over_mcp: true` on the Resources Server and `resources_tool_transports: [mcp]` on the Environment Server. A required grant is written with `required = true`: if its server does not connect, Codex stops before the first model call. The activation then fails with the cause in an `agent_startup_failed` observation gap (see above). An optional grant that does not connect is left out of the tool list without a gap; only Codex's stderr shows it. Codex starts only MCP servers whose names use letters, digits, `-` and `_`: a required grant with another name is rejected at seed time, and an optional one is left out and recorded as an `mcp_server_skipped` observation gap. The sandbox must reach the granted URL, usually the Resources Server's `/mcp` endpoint. The session token in each grant is readable inside the sandbox and gives access only to that episode's tools.

Set `mcp_tool_timeout_seconds` above the slowest call the Resources Server can make. Codex runs no other tool, its shell included, while an MCP call is in flight. A call that times out keeps running on the server, and Codex does not send the next call to that server until the earlier one returns, so a later call (such as a benchmark's `finish`) can time out behind it. Codex's 30-second limit for connecting to an MCP server is not configurable here.

## Skills evaluation

Skills are evaluated as a run-level variable, not a dataset field — point `skills.path` at a directory of [Agent Skills standard](https://agentskills.io/specification) skill directories on `gym eval run`, and the agent stages them into each request's `CODEX_HOME/skills/`, where Codex's built-in skill discovery picks them up:

```bash
gym eval run --agent reasoning_gym_codex_agent \
    --input resources_servers/reasoning_gym/data/example.jsonl \
    --output rollouts_variant_a.jsonl \
    +skills.path=skills/variant_a/
```

Each rollout result is stamped with a `skills_ref` for provenance and grouping during reward profiling, exactly as for the Claude Code agent (see its README for the full workflow).

## Legacy direct-agent limitations

- Training token-ID capture works as in agent sessions when `model_server` is set. A direct
  `openai_base_url` endpoint bypasses Gym capture.
- Token counts come from Codex's own usage reporting (`turn.completed`).
- `turns_used` counts assistant messages right now, not tool calls.
- Codex has no `--max-turns` equivalent; runaway rollouts are bounded by `timeout`.
- Multi-turn dataset inputs are collapsed to a single prompt: only the first `system` message (as `developer_instructions`) and the last `user` message are passed to `codex exec`; any earlier user/assistant/tool turns in `responses_create_params.input` are dropped. This matches the Claude Code agent and is fine for single-turn datasets like reasoning_gym, but datasets that encode prior conversation turns in `input` will not see that history.

Without `sandbox_access`, configure `sandbox_provider` and `sandbox_config`
(`SandboxSpec` fields such as `image`, `workdir`, and `ttl_s`) on the agent.
It creates a sandbox, runs there, and destroys it on close; the default workdir is
`/app`. A supplied access always wins, including its workdir; connection failure
never triggers a replacement or host execution. With neither access nor a usable
provider, setup fails. Verifiers that inspect task files must keep using a
Resources-owned sandbox, since agent-owned sandboxes are gone before verification.

`network_access: model_only` limits an agent-owned sandbox's egress to the model server's host;
`model_and_tools` also allows the host of each MCP grant. Each allowed host is open on every port. The
OpenSandbox policy is set when the sandbox is created, so a session that borrows a task sandbox rejects any value
other than `inherit` (the default, the provider's network), and it cannot be combined with
`sandbox_config.provider_options.network_policy`. Such a sandbox cannot download the runtime: set
`sandbox_runtime_dir` to an absolute sandbox path that holds `node/` and `codex/` as the installer lays them out.
Build it into the image with `bash install_codex_runtime.sh <dir> <codex_version>`. The image also needs `bash`,
since the session prepare step would otherwise run `apt-get` or `apk`, which a restricted sandbox cannot reach.
Task-image Python is not required. Setup checks that the directory reports `codex-cli <codex_version>` (an exact match)
instead of installing, and refuses the seed with a 422 when it does not. `sandbox_runtime_dir` applies to a borrowed
sandbox too: it is checked there in the same way, and a borrowed sandbox is never stopped.

Under `model_only`, a required MCP grant is refused at seed with a 422, since the policy would block its host; under
`model_and_tools`, a grant at an address the sandbox cannot reach, such as loopback, refuses the seed. A borrowed
sandbox relies on its owner's network policy. The policy is only as strong as the OpenSandbox server's egress mode:
in `dns` mode only name resolution is filtered, so a hard-coded IP bypasses it; `dns+nft` also enforces it at the IP
layer and is needed for full isolation.
